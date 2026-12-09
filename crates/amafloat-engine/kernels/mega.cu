// AmaFloat megakernel: one persistent cooperative launch per decode step.
//
// The host builds a table of ops (GEMVs, DeltaNet, attention; lm_head ends in argmax). Every block
// walks the table; a grid barrier separates ops. Before waiting at a barrier each
// warp warms L2 with the start of its rows of the next GEMV. (Loading them into
// registers instead is no faster: the barrier's release then waits for those loads.)
// GEMV rows beyond each warp's first pair come from an atomic work queue.
//
// Data written inside the kernel (activations, states, KV cache) is read with
// ld.global.cg (L2, never a stale L1 line); weights use the read-only path.
//
// Built with -DHZ, every GEMV's weights are Huffman-coded (layout: amafloat-core
// hgemv.rs): op.W points to an HMat and gemv_hz decodes them in registers, four
// independent bit streams per lane, multiplying in dot8's order (bit-identical
// results). The IN_EMBED row is decoded from the compressed embedding (op.x).

#include "common.cuh"

#define NT 256      // threads per block
#define WPB (NT / 32)
#define ROWS 2      // GEMV rows per warp
#define UNROLL 4    // 16-byte loads in flight per row per lane
#define WARM 4      // 512-byte slices per row warmed into L2 before a barrier

enum { OP_GEMV = 0, OP_DELTA = 1, OP_ATTN = 2, OP_ATTN_STD = 3, OP_CONV = 4, OP_NOP = 5, OP_ATTN_G = 6, OP_PLE = 7 };
enum { IN_PLAIN = 0, IN_RMS = 1, IN_SWIGLU = 2, IN_GATED = 3, IN_EMBED = 4, IN_SANDWICH = 5, IN_GEGLU = 6 };
enum { OUT_BF16 = 0, OUT_RES = 1, OUT_LOGITS = 2 };
#ifdef Q4  // Qwen4 MoE (q4.cuh)
enum { OP_HCNORM = 8, OP_MOE_UP = 9, OP_MOE_DOWN = 10, OP_QSA = 11, OP_QSA_SEL = 12, OP_QSA_ATTN = 13, OP_PLE4 = 14 };
enum { IN_HCMIX = 7, IN_HCUP = 8 };
#endif

struct Op {
    int type, in_mode, out_mode, N, K, i0, i1, i2;
    float f0, f1;
    const bf16* W;
    const void* x;
    void* y;
    const void* p[7];
    int i3, i4;
    const void* s[3];  // IN_SANDWICH: residual in, residual out, post-norm weight
    // GEMV split-K: sp slices over the column blocks v = g * nu + u (K % 256 == 0, row groups
    // of HR rows, nu = K / 256); 0 = off. part: SPLIT_GMAX counters, then partial sums.
    int sp, sp_pad;
    float* part;
};
#define SPLIT_GMAX 4096
#define SPLIT_CMAX 64

// A Huffman-coded matrix (layout: amafloat-core hgemv.rs).
struct HMat {
    const unsigned* stream;
    const unsigned* off;  // slice word offsets
    const unsigned char* lo;
    const unsigned short* lut;
    int S, N;
    // Embedding only: bit offsets of every HZ_EVERY-th group, [group / HZ_EVERY][stream].
    const unsigned short* goff;
};
#define HZ_EVERY 4

__device__ __forceinline__ int hz_g0(int s, int G, int S) { return (int)((long long)s * G / S); }
// Split-K: first column block of slice s of S over V blocks, and the slice holding block x.
__device__ __forceinline__ int sp_v0(int s, int V, int S) { return (int)((long long)s * V / S); }
__device__ __forceinline__ int sp_slice(int x, int V, int S) { return (int)(((long long)(x + 1) * S + V - 1) / V) - 1; }

__device__ __forceinline__ unsigned long long gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

#ifdef HZ_TRACE  // per op and block: entry, x staged, first and last warp done
__shared__ unsigned long long* s_trace;
#endif

__device__ __forceinline__ float ldf(const bf16* p) { return bf2f(__ldcg(p)); }

// The MLP input is staged as packed bf16 (bf16-exact, half the smem) for IN_GEGLU, and for
// IN_SWIGLU in the _pk builds (intermediate size > 12288: f32 would not fit in 64 KB).
// Not in every build: the packed loads make the HZ GEMV loops spill.
#ifdef SWIGLU_PK
#define PACKED(IN) ((IN) == IN_GEGLU || (IN) == IN_SWIGLU)
#else
#define PACKED(IN) ((IN) == IN_GEGLU)
#endif
// Staged input chunk c (8 values): f32, or packed bf16 if PACKED (see stage_x).
template <bool PK>
__device__ __forceinline__ void load_x8(const float* xs, int c, float4& xa, float4& xb) {
    if (PK) {
        const uint4 v = reinterpret_cast<const uint4*>(xs)[c];
        xa = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
        xb = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u), __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
    } else {
        xa = reinterpret_cast<const float4*>(xs)[2 * c];
        xb = reinterpret_cast<const float4*>(xs)[2 * c + 1];
    }
}

__device__ __forceinline__ void grid_sync(unsigned long long* bar, unsigned long long target) {
    __syncthreads();
    if (threadIdx.x == 0) {
#ifdef BARRIER_FENCE
        __threadfence();
        atomicAdd(bar, 1ULL);
        while (*(volatile unsigned long long*)bar < target) {
        }
        __threadfence();
#else
        // Release our block's writes with the arrival, acquire everyone's with the poll.
        asm volatile("red.release.gpu.global.add.u64 [%0], 1;" ::"l"(bar) : "memory");
        unsigned long long v;
        do {
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(bar) : "memory");
        } while (v < target);
#endif
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// GEMV
// ---------------------------------------------------------------------------
__device__ __forceinline__ int first_row() { return (blockIdx.x * WPB + (threadIdx.x >> 5)) * ROWS; }

// S column slice of a DeltaNet work item: rows w*16..w*16+15, column g*32 + lane.
__device__ __forceinline__ const float* delta_col(const Op& op, int item) {
    int h = item >> 2, g = item & 3;
    return (const float*)op.W + (size_t)h * DH * DH + (size_t)((threadIdx.x >> 5) * 16) * DH + g * 32 + (threadIdx.x & 31);
}

// Before a barrier: prefetch into L2 the first WARM * 32 chunks of each row of
// this warp's first row pair of the next op, if it is a GEMV.
__device__ __forceinline__ void l2_warm(const Op& op) {
    if (op.type != OP_GEMV) return;
#ifdef HZ
    {
        // Compressed: the start of this warp's first slice, low bytes (4 rows x 512 B,
        // lanes 0..15) and stream (8 rows of words = 32 lines).
        const HMat* mp = (const HMat*)op.W;
        const int s = blockIdx.x * WPB + (threadIdx.x >> 5), S = __ldg(&mp->S), lane = threadIdx.x & 31;
        if (s >= S) return;
        const int G = op.N / 4, g0 = op.sp ? sp_v0(s, G * (op.K >> 8), S) / (op.K >> 8) : hz_g0(s, G, S);
        const unsigned char* lo = (const unsigned char*)__ldg((const unsigned long long*)&mp->lo);
        if (lane < 16) asm volatile("prefetch.global.L2 [%0];" ::"l"(lo + ((size_t)g0 * 4 + (lane >> 2)) * op.K + (lane & 3) * 128));
        const unsigned* st = (const unsigned*)__ldg((const unsigned long long*)&mp->stream) + __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->off) + s);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(st + lane * 32));
        return;
    }
#endif
    int base = first_row(), lane = threadIdx.x & 31, kc = op.K >> 3;
    if (base >= op.N) return;
#pragma unroll
    for (int u = 0; u < WARM; u++) {
        int c = lane + u * 32;
#pragma unroll
        for (int r = 0; r < ROWS; r++)
            if (c < kc) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const uint4*>(op.W + (size_t)min(base + r, op.N - 1) * op.K) + c));
    }
}

__device__ __forceinline__ void unpack8(uint4 w, float* f) {
    f[0] = __uint_as_float(w.x << 16); f[1] = __uint_as_float(w.x & 0xffff0000u);
    f[2] = __uint_as_float(w.y << 16); f[3] = __uint_as_float(w.y & 0xffff0000u);
    f[4] = __uint_as_float(w.z << 16); f[5] = __uint_as_float(w.z & 0xffff0000u);
    f[6] = __uint_as_float(w.w << 16); f[7] = __uint_as_float(w.w & 0xffff0000u);
}

// ---------------------------------------------------------------------------
// Huffman-coded matrices (see hgemv.rs): row groups of HR rows, slices of groups;
// per lane and row of a group one stream, stored as word columns (stride 32 HR).
// Codes are <= 8 bits; LUT entry = len | sym << 8.
// ---------------------------------------------------------------------------
#define HR 4        // rows per group = streams per lane
#define HGS 4       // codes per refill check (4 x 8 bits <= 32)
#ifndef HNEXT
#define HNEXT 1     // stream words loaded ahead (1 or 2; 2 spills in the HZ build)
#endif


// One bit stream: 64-bit left-aligned buffer hi:lo with cnt valid bits; the next
// HNEXT words of its column are already loaded. col = its column, stride 32 * HR.
struct HzStream {
    unsigned hi, lo, n0, n1, wi;
    int cnt;
};

__device__ __forceinline__ void hz_init(HzStream& s, const unsigned* col) {
    s.hi = __ldg(col);
    s.lo = __ldg(col + 32 * HR);
    s.n0 = __ldg(col + 64 * HR);
    s.n1 = HNEXT > 1 ? __ldg(col + 96 * HR) : 0;
    s.wi = 2 + HNEXT;
    s.cnt = 64;
}

// Two bf16 = (sym:lo) pairs packed as dot8 expects: bytes [lo0, sym0, lo1, sym1].
__device__ __forceinline__ unsigned hz_pair(unsigned lw, unsigned e0, unsigned e1, int p) {
    const unsigned t = __byte_perm(e0, e1, 0x5010);  // byte 1 = sym0, byte 3 = sym1
    return __byte_perm(lw, t, 0x7050 | ((2 * p + 1) << 8) | (2 * p));
}

// f32 of the bf16 (sym of LUT entry en : byte e of lw).
__device__ __forceinline__ float hz_val(unsigned lw, unsigned en, int e) {
    return __uint_as_float(__byte_perm(lw, en, 0x5066 | (e << 8)));
}

// Four codes from each of the HR streams of a lane, interleaved across streams so
// the HR dependency chains overlap, multiplied into f[r] in dot8's order (FIRST:
// elements 0..3 of a chunk, f = x1 w1 first; else elements 4..7). sb = this lane's
// column of stream 0; lw[r] = the four low bytes.
template <bool FIRST>
__device__ __forceinline__ void hz_half(HzStream (&st)[HR], const unsigned* sb, const unsigned short* lut, const unsigned (&lw)[HR],
                                        float4 x, float (&f)[HR]) {
#pragma unroll
    for (int r = 0; r < HR; r++) {
        HzStream& t = st[r];
        if (t.cnt < HGS * 8) {
            t.hi |= t.n0 >> t.cnt;
            t.lo |= __funnelshift_r(0u, t.n0, t.cnt);  // n0 << (32 - cnt), 0 if cnt == 0
            t.cnt += 32;
            const unsigned nx = __ldg(sb + (t.wi * (32u * HR) + r * 32u));
            if (HNEXT > 1) {
                t.n0 = t.n1;
                t.n1 = nx;
            } else {
                t.n0 = nx;
            }
            t.wi++;
        }
    }
    // The 4 codes (<= 32 bits) lie in hi: code h's 8-bit window, times 2 (u16 LUT byte
    // offset), is hi rotated left by 9 + the lengths before it, & 0x1fe (rotation: the
    // window may end at bit 32). used = 9 + sum of entries (len | sym << 8: the rotation
    // and & 0xff see only the lengths). hi:lo shifts once, by the group's length.
    unsigned used[HR], e0[HR];
    const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int h = 0; h < 4; h++)
#pragma unroll
        for (int r = 0; r < HR; r++) {
            const unsigned o = h ? __funnelshift_l(st[r].hi, st[r].hi, used[r]) & 0x1feu : (st[r].hi >> 23) & 0x1feu;
            const unsigned e = *reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(lut) + o);
            used[r] = h ? used[r] + e : e + 9;
            const float v = hz_val(lw[r], e, h);
            if (!FIRST) f[r] = __fmaf_rn(v, xv[h], f[r]);
            else if (h == 0) e0[r] = e;
            else if (h == 1) f[r] = __fmaf_rn(hz_val(lw[r], e0[r], 0), xv[0], __fmul_rn(v, xv[1]));
            else f[r] = __fmaf_rn(v, xv[h], f[r]);
        }
#pragma unroll
    for (int r = 0; r < HR; r++) {
        const unsigned len = (used[r] & 0xff) - 9;  // <= 32
        st[r].hi = __funnelshift_lc(st[r].lo, st[r].hi, len);
        st[r].lo = __funnelshift_lc(0u, st[r].lo, len);
        st[r].cnt -= len;
    }
}


// Row t of a compressed matrix into ebuf (K bf16 in shared memory), by the whole
// block: start at the nearest group offset (goff) before the row, load the stream
// words up to the row into shared memory (wb), then warp 0 decodes from there,
// skipping < HZ_EVERY groups. Shared memory past ebuf: wb, then the LUT.
__device__ void hz_row(const HMat* mp, int K, unsigned t, bf16* ebuf) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int G = __ldg(&mp->N) / HR, S = __ldg(&mp->S), g = t / HR, r = t % HR, kc = K >> 3;
    int s = (int)((long long)g * S / G);
    while (s + 1 < S && hz_g0(s + 1, G, S) <= g) s++;
    while (s > 0 && hz_g0(s, G, S) > g) s--;
    const int g0 = hz_g0(s, G, S), a = max(g / HZ_EVERY * HZ_EVERY, g0);
    const unsigned short* goff = (const unsigned short*)__ldg((const unsigned long long*)&mp->goff);
    const unsigned bo = a == g0 ? 0u : __ldg(goff + (size_t)(a / HZ_EVERY) * (32 * HR) + r * 32 + lane);
    // Stream words of this lane from the one holding bit bo: <= 2 per chunk it owns
    // (+ 1 dummy chunk), + 3.
    const int nwords = (((g - a + 1) * kc + 31) >> 5) * 2 + 5;
    const unsigned* col = (const unsigned*)__ldg((const unsigned long long*)&mp->stream) +
                          __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->off) + s) + (bo >> 5) * (32u * HR) + r * 32 + lane;
    unsigned* wb = (unsigned*)(ebuf + K);
    unsigned short* lut = (unsigned short*)(wb + 32 * (((HZ_EVERY * kc + 31) >> 5) * 2 + 5));
    for (int i = w; i < nwords; i += WPB) wb[i * 32 + lane] = __ldg(col + i * (32u * HR));
    if (threadIdx.x < 128) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->lut) + threadIdx.x);
    __syncthreads();
    if (w != 0) return;
    // Bit-aligned view: word j of the stream from bit bo.
    const unsigned sh = bo & 31;
    auto word = [&](int j) { return __funnelshift_l(wb[(j + 1) * 32 + lane], wb[j * 32 + lane], sh); };
    unsigned hi = word(0), lo = word(1);
    int cnt = 64, j = 2;
    auto four = [&](unsigned (&en)[4]) {
        if (cnt < 32) {
            const unsigned n = word(j++);
            hi |= n >> cnt;
            lo |= __funnelshift_r(0u, n, cnt);
            cnt += 32;
        }
        unsigned used = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            en[h] = lut[hi >> 24];
            hi = __funnelshift_l(lo, hi, en[h]);
            lo = __funnelshift_l(0u, lo, en[h]);
            used += en[h];
        }
        cnt -= used & 0xff;
    };
    unsigned ea[4], eb[4];
    // Skip this lane's chunks j in [from, g * kc), j % 32 == lane (2 x four each); a slice's
    // streams start at its first 32-chunk window, with dummy chunks before g0 * kc.
    const int from = a == g0 ? (g0 * kc) & ~31 : a * kc;
    for (int i = (((g * kc + 31 - lane) >> 5) - ((from + 31 - lane) >> 5)) * 2; i > 0; i--) four(ea);
    const unsigned char* lob = (const unsigned char*)__ldg((const unsigned long long*)&mp->lo) + (size_t)t * K;
    for (int c = (lane - ((g * kc) & 31)) & 31; c < kc; c += 32) {
        const uint2 l = __ldg(reinterpret_cast<const uint2*>(lob) + c);
        four(ea);
        four(eb);
        reinterpret_cast<uint4*>(ebuf)[c] = make_uint4(hz_pair(l.x, ea[0], ea[1], 0), hz_pair(l.x, ea[2], ea[3], 1),
                                                       hz_pair(l.y, eb[0], eb[1], 0), hz_pair(l.y, eb[2], eb[3], 1));
    }
}

#define XCH 2  // 16-byte chunks of x per thread: K <= NT * 8 * XCH = 4096

// Stage the GEMV input into shared memory as f32. All loads are 16-byte vectors
// issued up front: this runs right after a grid barrier, on the critical path.
template <int IN>
__device__ void stage_x(const Op& op, float* xs, float* red) {
    const int K = op.K, kc = K >> 3, t = threadIdx.x;
    const float eps = op.f0;
    const uint4* x = (const uint4*)op.x;
#ifdef Q4
    if (IN == IN_HCMIX) {
        // Hyper-connection input mix: x = raw mix logits u [i0 streams][K], s0 = normed streams;
        // xs = bf16(sum_s bf16(bf16(sigmoid(u_s)) * xn_s) * f1); block 0 also stores it to s1.
        const bf16* u = (const bf16*)op.x;
        const bf16* xn = (const bf16*)op.s[0];
        bf16* mo = (bf16*)op.s[1];
        for (int i = t; i < K; i += NT) {
            float a = 0.0f;
            for (int j = 0; j < op.i0; j++) a += bfr(bfr(sigm(ldf(u + (size_t)j * K + i))) * ldf(xn + (size_t)j * K + i));
            const float m = bfr(a * op.f1);
            xs[i] = m;
            if (mo && blockIdx.x == 0) mo[i] = f2bf(m);
        }
        __syncthreads();
        return;
    }
    if (IN == IN_HCUP) {  // xs = bf16(silu(bf16(x * f1)))
        for (int i = t; i < K; i += NT) xs[i] = bfr(silu(bfr(ldf((const bf16*)op.x + i) * op.f1)));
        __syncthreads();
        return;
    }
#endif
    if (IN == IN_PLAIN || IN == IN_SWIGLU || IN == IN_GEGLU) {
        // No reduction: any K, NT * XCH chunks at a time, each chunk's loads issued together.
        for (int c0 = 0; c0 < kc; c0 += NT * XCH) {
            uint4 a[XCH], b[XCH];
#pragma unroll
            for (int j = 0; j < XCH; j++) {
                int c = c0 + t + j * NT;
                if (c < kc) {
                    a[j] = __ldcg(x + c);
                    if (IN == IN_SWIGLU || IN == IN_GEGLU) b[j] = __ldcg(x + kc + c);
                }
            }
#pragma unroll
            for (int j = 0; j < XCH; j++) {
                int c = c0 + t + j * NT;
                if (c < kc) {
                    float f[8], u[8];
                    unpack8(a[j], f);
                    if (IN == IN_SWIGLU || IN == IN_GEGLU) unpack8(b[j], u);
                    if constexpr (PACKED(IN)) {  // bf16-exact values, kept packed: half the smem
                        unsigned pk[4];
#pragma unroll
                        for (int e = 0; e < 8; e += 2) {
                            float g0 = IN == IN_GEGLU ? gelu_t(f[e]) : silu(f[e]), g1 = IN == IN_GEGLU ? gelu_t(f[e + 1]) : silu(f[e + 1]);
                            pk[e / 2] = (unsigned)f2bf(bfr(g0) * u[e]) | (unsigned)f2bf(bfr(g1) * u[e + 1]) << 16;
                        }
                        reinterpret_cast<uint4*>(xs)[c] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
                    } else {
#pragma unroll
                        for (int e = 0; e < 8; e++) xs[c * 8 + e] = IN == IN_SWIGLU ? bfr(bfr(silu(f[e])) * u[e]) : f[e];
                    }
                }
            }
        }
        __syncthreads();
        return;
    }
    // RMS / EMBED / GATED / SANDWICH: K <= NT * 8 * XCH, all loads up front.
    uint4 a[XCH], b[XCH];
#ifdef HZ
    const bool ehz = true;
#else
    const bool ehz = false;
#endif
    if (IN == IN_EMBED) {
        const unsigned tok = __ldcg((const unsigned*)op.p[0]);
        if (ehz) {
            // The row is decoded into shared memory past xs (the host sizes it).
            bf16* ebuf = (bf16*)(xs + K);
            hz_row((const HMat*)op.x, K, tok, ebuf);
            __syncthreads();
            x = (const uint4*)ebuf;
        } else {
            x += (size_t)tok * kc;
        }
    }
#pragma unroll
    for (int j = 0; j < XCH; j++) {
        int c = t + j * NT;
        if (c < kc) {
            a[j] = IN == IN_EMBED ? (ehz ? x[c] : __ldg(x + c)) : __ldcg(x + c);
            if (IN == IN_GATED) b[j] = __ldcg((const uint4*)op.p[0] + c);
            if (IN == IN_SANDWICH) b[j] = __ldcg((const uint4*)op.s[0] + c);
        }
    }
    if (IN == IN_SANDWICH) {
        // Sandwich norm: x = an operator's output t, s0 = residual h; h' = bf16(h + norm(t) * s2)
        // replaces a (block 0 stores it to s1), then the RMS path below normalizes h'.
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            if (t + j * NT < kc) {
                float f[8];
                unpack8(a[j], f);
#pragma unroll
                for (int e = 0; e < 8; e++) ss += f[e] * f[e];
            }
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)(op.i0 ? op.i0 : K) + eps);
        const float* w2 = (const float*)op.s[2];
        const bool rw = op.i1 & 1;
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            const int c = t + j * NT;
            if (c < kc) {
                float f[8], h[8];
                unpack8(a[j], f);
                unpack8(b[j], h);
                unsigned u[4];
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float n0 = rw ? bfr(bfr(f[e] * inv) * w2[c * 8 + e]) : bfr(f[e] * inv * w2[c * 8 + e]);
                    float n1 = rw ? bfr(bfr(f[e + 1] * inv) * w2[c * 8 + e + 1]) : bfr(f[e + 1] * inv * w2[c * 8 + e + 1]);
                    float v0 = bfr(h[e] + n0), v1 = bfr(h[e + 1] + n1);
#ifdef SW
                    if (op.f1 != 0.0f) v0 = bfr(v0 * op.f1), v1 = bfr(v1 * op.f1);  // Gemma 4 layer_scalar
#endif
                    u[e / 2] = (unsigned)f2bf(v0) | (unsigned)f2bf(v1) << 16;
                }
                a[j] = make_uint4(u[0], u[1], u[2], u[3]);
                if (blockIdx.x == 0) ((uint4*)op.s[1])[c] = a[j];
            }
        }
    }
    if (IN == IN_EMBED && op.f1 != 0.0f) {
        // Gemma: the embedding row times sqrt(hidden), rounded (f1).
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            if (t + j * NT < kc) {
                float f[8];
                unpack8(a[j], f);
                unsigned u[4];
#pragma unroll
                for (int e = 0; e < 8; e += 2)
                    u[e / 2] = (unsigned)f2bf(f[e] * op.f1) | (unsigned)f2bf(f[e + 1] * op.f1) << 16;
                a[j] = make_uint4(u[0], u[1], u[2], u[3]);
            }
        }
    }
    if (IN == IN_EMBED && blockIdx.x == 0)  // the embedding row also seeds the residual stream
#pragma unroll
        for (int j = 0; j < XCH; j++)
            if (t + j * NT < kc) ((uint4*)op.p[1])[t + j * NT] = a[j];

    if (IN == IN_RMS || IN == IN_EMBED || IN == IN_SANDWICH) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            if (t + j * NT < kc) {
                float f[8];
                unpack8(a[j], f);
#pragma unroll
                for (int e = 0; e < 8; e++) ss += f[e] * f[e];
            }
        }
        // i0: true K when K is zero-padded; i1 bit 0: transformers RMSNorm (round, then * w);
        // i1 >> 8: groups normed separately (K2 Horizon), 0 = one.
        float inv = rsqrtf(block_sum(ss, red) / (float)(op.i0 ? op.i0 : K) + eps);
        const float* w1 = (const float*)op.p[2];
        const bool rw = op.i1 & 1;
        const int ng = op.i1 >> 8;
        __shared__ float g_inv[8];
        if (ng > 1) {
            const int gc = (op.i0 ? op.i0 : K) / 8 / ng;  // chunks per group
            for (int g = 0; g < ng; g++) {
                float gs = 0.0f;
#pragma unroll
                for (int j = 0; j < XCH; j++) {
                    const int c = t + j * NT;
                    if (c < kc && c / gc == g) {
                        float f[8];
                        unpack8(a[j], f);
#pragma unroll
                        for (int e = 0; e < 8; e++) gs += f[e] * f[e];
                    }
                }
                gs = block_sum(gs, red);
                if (t == 0) g_inv[g] = rsqrtf(gs / (float)(gc * 8) + eps);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            int c = t + j * NT;
            if (c < kc) {
                float f[8];
                unpack8(a[j], f);
#ifdef SW
                if (!w1) {  // no norm weight: the (sandwiched / embedded) input as is
#pragma unroll
                    for (int e = 0; e < 8; e++) xs[c * 8 + e] = f[e];
                    continue;
                }
#endif
                const float iv = ng > 1 ? g_inv[min(c / ((op.i0 ? op.i0 : K) / 8 / ng), ng - 1)] : inv;
#pragma unroll
                for (int e = 0; e < 8; e++) xs[c * 8 + e] = rw ? bfr(bfr(f[e] * iv) * w1[c * 8 + e]) : bfr(f[e] * iv * w1[c * 8 + e]);
            }
        }
    } else if (IN == IN_GATED) {
        // Gated RMSNorm per 128-wide head (16 chunks = 16 lanes): x = o, p0 = z, p1 = weight (f32).
        const float* w = (const float*)op.p[1];
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            int c = t + j * NT;
            float f[8], z[8], ss = 0.0f;
            if (c < kc) {
                unpack8(a[j], f);
                unpack8(b[j], z);
#pragma unroll
                for (int e = 0; e < 8; e++) ss += f[e] * f[e];
            }
#pragma unroll
            for (int m = 8; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
            float inv = rsqrtf(ss / 128.0f + eps);
            if (c < kc)
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    int i = c * 8 + e;
#ifdef Q4  // transformers: bf16(bf16(w * bf16(norm)) * sigmoid(z))
                    xs[i] = bfr(bfr(bfr(f[e] * inv) * w[i & 127]) * sigm(z[e]));
#else
                    xs[i] = bfr(bfr(f[e] * inv) * w[i & 127] * silu(z[e]));
#endif
                }
        }
    }
    __syncthreads();
}

// One finished row: bf16 out (+ f32 bias p6), residual add, or logit (tracking this warp's argmax).
template <int OUT>
__device__ __forceinline__ void store_row(const Op& op, int row, float a, float& best, int& bi) {
    if (OUT == OUT_LOGITS) {
        float l = bfr(a);
#ifdef SW
        if (op.i4) l = bfr(bfr(tanhf(bfr(l / (float)op.i4))) * (float)op.i4);  // final logit softcap
#endif
        if ((threadIdx.x & 31) == 0) ((float*)op.y)[row] = l;
        if (l > best || (l == best && row < bi)) { best = l; bi = row; }
    } else if ((threadIdx.x & 31) == 0) {
        bf16* y = (bf16*)op.y;
        if (OUT == OUT_BF16) {
            const float* bias = (const float*)op.p[6];
            y[row] = f2bf(bias ? a + __ldg(bias + row) : a);
        }
        else y[row] = f2bf(ldf(y + row) + bfr(a));
    }
}

// Split-K: the sums a[r] (warp-uniform) of row group g over the column blocks slice s holds.
// A group within one slice is stored; else every slice parks its partials and the last to
// arrive adds them in slice order (deterministic, the same in the BF16 and Huffman builds).
#ifdef SPLIT_INLINE
#define SPLIT_ROWS_ATTR __forceinline__
#else
#define SPLIT_ROWS_ATTR __noinline__  // inlined, it makes the Huffman builds spill
#endif
template <int OUT>
__device__ SPLIT_ROWS_ATTR void split_rows(const Op& op, int g, int s, int nu, const float (&a)[HR], float& best, int& bi) {
    const int S = op.sp, V = op.N / HR * nu;
    const int s0 = sp_slice(g * nu, V, S), s1 = sp_slice(g * nu + nu - 1, V, S);
    if (s0 == s1) {
#pragma unroll
        for (int r = 0; r < HR; r++) store_row<OUT>(op, g * HR + r, a[r], best, bi);
        return;
    }
    unsigned* cnt = (unsigned*)op.part;
    float* pp = op.part + SPLIT_GMAX + (size_t)g * SPLIT_CMAX * HR;
    unsigned last = 0;
    if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int r = 0; r < HR; r++) pp[(s - s0) * HR + r] = a[r];
        __threadfence();
        last = atomicAdd(cnt + g, 1u) == (unsigned)(s1 - s0);
    }
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
#pragma unroll
    for (int r = 0; r < HR; r++) {
        float t = __ldcg(pp + r);
        for (int i = 1; i <= s1 - s0; i++) t += __ldcg(pp + i * HR + r);
        store_row<OUT>(op, g * HR + r, t, best, bi);
    }
    if ((threadIdx.x & 31) == 0) cnt[g] = 0;
}

// Per-block argmax partial: p3 = values, p4 = indices; the last block reduces.
__device__ void logits_tail(const Op& op, float best, int bi) {
    const int lane = threadIdx.x & 31;
    __shared__ float sv[WPB];
    __shared__ int si[WPB];
    int w = threadIdx.x >> 5;
    if (lane == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < WPB; k++)
            if (sv[k] > best || (sv[k] == best && si[k] < bi)) { best = sv[k]; bi = si[k]; }
        ((float*)op.p[3])[blockIdx.x] = best;
        ((int*)op.p[4])[blockIdx.x] = bi;
        // The last block to finish reduces the partials: p5 = counter, p0 = tok, p1 = pos.
        __threadfence();
        unsigned* cnt = (unsigned*)op.p[5];
        if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
            __threadfence();
            const float* pv = (const float*)op.p[3];
            const int* pi = (const int*)op.p[4];
            for (int k = 0; k < gridDim.x; k++) {
                float v = __ldcg(pv + k);
                int i = __ldcg(pi + k);
                if (v > best || (v == best && i < bi)) { best = v; bi = i; }
            }
            *(unsigned*)op.p[0] = (unsigned)bi;
            *(int*)op.p[1] += 1;
            *cnt = 0;
        }
    }
}

#ifdef SPLIT
// BF16 GEMV summing like the Huffman split-K layout (split_rows), without splitting: a warp
// per row group, a warp sum at every slice boundary, the slice sums added in order.
template <int IN, int OUT>
__device__ __forceinline__ void gemv_split(const Op& op, float* xs, float* red, unsigned* cnt) {
    stage_x<IN>(op, xs, red);
    const int N = op.N, K = op.K, lane = threadIdx.x & 31, nw = gridDim.x * WPB;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    const int nu = K >> 8, S = op.sp, V = N / HR * nu;
    for (int g = blockIdx.x * WPB + (threadIdx.x >> 5); g < N / HR; g += nw) {
        // Without split-K (S == 0) the group is one slice.
        int nb = S ? sp_v0(sp_slice(g * nu, V, S) + 1, V, S) - g * nu : nu;
        bool first = true;
        float acc[HR], tot[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) acc[r] = 0.0f, tot[r] = 0.0f;
        const uint4* wp = reinterpret_cast<const uint4*>(op.W + (size_t)g * HR * K) + lane;
        uint4 wn[HR];  // the next column block's loads are issued before this one's sums
#pragma unroll
        for (int r = 0; r < HR; r++) wn[r] = __ldg(wp + r * (K >> 3));
        for (int u = 0; u < nu; u++) {
            const int c = lane + 32 * u;
            uint4 w[HR];
#pragma unroll
            for (int r = 0; r < HR; r++) {
                w[r] = wn[r];
                if (u + 1 < nu) wn[r] = __ldg(wp + r * (K >> 3) + 32 * (u + 1));
            }
            float4 xv[2];
            load_x8<PACKED(IN)>(xs, c, xv[0], xv[1]);
            const float* xp = reinterpret_cast<const float*>(xv);
#pragma unroll
            for (int r = 0; r < HR; r++) acc[r] += dot8(w[r], xp);
            if (u + 1 == nb || u + 1 == nu) {
#pragma unroll
                for (int r = 0; r < HR; r++) {
                    const float t = warp_sum(acc[r]);
                    tot[r] = first ? t : tot[r] + t;
                    acc[r] = 0.0f;
                }
                first = false;
                if (u + 1 == nb && S) nb = sp_v0(sp_slice(g * nu + u + 1, V, S) + 1, V, S) - g * nu;
            }
        }
#pragma unroll
        for (int r = 0; r < HR; r++) store_row<OUT>(op, g * HR + r, tot[r], best, bi);
    }
    if (OUT == OUT_LOGITS) logits_tail(op, best, bi);
}

#endif

template <int IN, int OUT>
__device__ void gemv_op(const Op& op, float* xs, float* red, unsigned* cnt) {
    stage_x<IN>(op, xs, red);
    const int N = op.N, K = op.K, kc = K >> 3, lane = threadIdx.x & 31;
    const int nw = gridDim.x * WPB;
    float best = -INFINITY;
    int bi = 0x7fffffff;

    // Row pairs: the first one per warp is static (it may be prefetched); the rest are
    // handed out by an atomic counter so blocks that run ahead take more work.
    for (int base = first_row(); base < N;) {
        unsigned nx = 0;
        if (lane == 0) nx = atomicAdd(cnt, 1u);  // result only needed after this row pair
        const uint4* wr[ROWS];
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            wr[r] = reinterpret_cast<const uint4*>(op.W + (size_t)min(base + r, N - 1) * K);
            acc[r] = 0.0f;
        }
        // Lane of chunk c of a row in group g = base / 4: (g * kc + c) % 32, as in the
        // Huffman layout (hgemv.rs), so both builds sum in the same order; i2: the Huffman
        // build pads K to a multiple of 256 (lane = c % 32).
        for (int c0 = (lane - (op.i2 ? 0 : ((base >> 2) * kc) & 31)) & 31; c0 < kc; c0 += 32 * UNROLL) {
            uint4 v[UNROLL][ROWS];
#pragma unroll
            for (int u = 0; u < UNROLL; u++) {
                int c = c0 + u * 32;
#pragma unroll
                for (int r = 0; r < ROWS; r++)
                    if (c < kc) v[u][r] = __ldg(wr[r] + c);
            }
#pragma unroll
            for (int u = 0; u < UNROLL; u++) {
                int c = c0 + u * 32;
                if (c < kc) {
                    float4 xv[2];
                    load_x8<PACKED(IN)>(xs, c, xv[0], xv[1]);
                    const float* xp = reinterpret_cast<const float*>(xv);
#pragma unroll
                    for (int r = 0; r < ROWS; r++) acc[r] += dot8(v[u][r], xp);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++)
            if (base + r < N) store_row<OUT>(op, base + r, warp_sum(acc[r]), best, bi);
        base = (__shfl_sync(0xffffffffu, nx, 0) + nw) * ROWS;
    }
    if (OUT == OUT_LOGITS) logits_tail(op, best, bi);
}

// Huffman-coded weights: slices from the work queue (the first one per warp is static).
template <int IN, int OUT>
__device__ void gemv_hz(const Op& op, float* xs, float* red, unsigned* cnt) {
    __shared__ __align__(16) unsigned short lut[256];
#ifdef HZ_ANYK
    __shared__ __align__(16) float xzero[8];
    if (threadIdx.x < 8) xzero[threadIdx.x] = 0.0f;  // visible after stage_x's __syncthreads
#endif
#ifdef HZ_TRACE
    unsigned long long* tr = s_trace;
    if (tr && threadIdx.x == 0) { tr[0] = gtime(); tr[2] = ~0ull; tr[3] = 0; }
#endif
    const HMat* mp = (const HMat*)op.W;
    const unsigned* stream = (const unsigned*)__ldg((const unsigned long long*)&mp->stream);
    const unsigned* off = (const unsigned*)__ldg((const unsigned long long*)&mp->off);
    const unsigned char* lo = (const unsigned char*)__ldg((const unsigned long long*)&mp->lo);
    if (threadIdx.x < 128) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->lut) + threadIdx.x);
    stage_x<IN>(op, xs, red);  // ends with __syncthreads
#ifdef HZ_TRACE
    if (tr && threadIdx.x == 0) tr[1] = gtime();
#endif
    const int N = op.N, K = op.K, lane = threadIdx.x & 31;
#ifdef HZ_ANYK
    const int kc = K >> 3;
#else
    const int nu = K >> 8;
#endif
    const int G = N / HR, S = __ldg(&mp->S), nw = gridDim.x * WPB;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int s = blockIdx.x * WPB + (threadIdx.x >> 5); s < S;) {
        unsigned nx = 0;
        if (lane == 0) nx = atomicAdd(cnt, 1u);  // result only needed after this slice
#ifdef HZ_ANYK  // any K % 8 == 0, K >= 256 (hgemv.rs); a separate build: it costs registers
        // The slice's chunks j = g * kc + p, g in [g0, g1), in windows of 32 (lane = j % 32)
        // from j0 = g0 * kc rounded down; lanes < skip decode dummy chunks in the first
        // window (contribution masked). Lane cursor (lg, lp) = group and in-row chunk of j.
        const int g0 = hz_g0(s, G, S), g1 = hz_g0(s + 1, G, S);
        int skip = (g0 * kc) & 31;
        const int nwin = ((g1 - g0) * kc + skip + 31) >> 5;
        const unsigned* sb = stream + __ldg(off + s) + lane;
        HzStream st[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) hz_init(st[r], sb + r * 32);
        int lg = g0, lp = lane - skip;  // kc >= 32
        if (lp < 0) { lp += kc; lg--; }
        uint2 lb[HR];  // low bytes one window ahead
        {
            const unsigned char* pb = lo + (size_t)lg * HR * K + lp * 8;
#pragma unroll
            for (int r = 0; r < HR; r++)
                if (nwin > 0) lb[r] = __ldg(reinterpret_cast<const uint2*>(pb + (unsigned)r * K));
        }
        float acc[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) acc[r] = 0.0f;
        int rem = kc + skip, row = g0 * HR;  // chunks of the current row from the window start (warp-uniform)
        for (int w = 0; w < nwin; w++) {
            int np = lp + 32, ng = lg;
            if (np >= kc) { np -= kc; ng++; }
            uint2 cl[HR];
            const unsigned char* pb = lo + (size_t)ng * HR * K + np * 8;
#pragma unroll
            for (int r = 0; r < HR; r++) {
                cl[r] = lb[r];
                if (ng < g1) lb[r] = __ldg(reinterpret_cast<const uint2*>(pb + (unsigned)r * K));
            }
            // Dummy chunks (first window, lanes < skip) multiply by zeros: their weights are
            // finite (dummy symbol = the most common high byte), so they add exactly +-0.
            // Lanes past the slice end (last window) decode garbage that is never stored.
            float4 xa, xb;  // xzero: 8 zero floats, also zero as packed bf16
            if (lane < skip) load_x8<false>(xzero, 0, xa, xb);
            else load_x8<PACKED(IN)>(xs, lp, xa, xb);
            skip = 0;
            unsigned lw[HR];
            float f[HR];
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = cl[r].x;
            hz_half<true>(st, sb, lut, lw, xa, f);
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = cl[r].y;
            hz_half<false>(st, sb, lut, lw, xb, f);
            if (rem <= 32) {
                // Rows end inside this window: lanes < rem still hold their chunk.
                const bool mine = lane < rem;
#pragma unroll
                for (int r = 0; r < HR; r++) {
                    store_row<OUT>(op, row + r, warp_sum(mine ? acc[r] + f[r] : acc[r]), best, bi);
                    acc[r] = mine ? 0.0f : __fadd_rn(0.0f, f[r]);
                }
                row += HR;
                rem += kc - 32;
            } else {
#pragma unroll
                for (int r = 0; r < HR; r++) acc[r] += f[r];
                rem -= 32;
            }
            lp = np;
            lg = ng;
        }
#else  // K % 256 == 0: a lane holds chunks lane + 32 u of every row
        // Column blocks v = g * nu + u in [v0, v1): whole row groups, or with split-K
        // (op.sp) equal shares that may start and end inside a group.
        const int V = G * nu;
        const int v0 = op.sp ? sp_v0(s, V, S) : hz_g0(s, G, S) * nu;
        const int total = (op.sp ? sp_v0(s + 1, V, S) : hz_g0(s + 1, G, S) * nu) - v0;
        const int g0 = v0 / nu;
        const unsigned* sb = stream + __ldg(off + s) + lane;
        HzStream st[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) hz_init(st[r], sb + r * 32);
        // Low bytes one chunk ahead; cursor (pb, pu) = next chunk to load.
        int u = v0 - g0 * nu, pu = u;
        const unsigned char* pb = lo + (size_t)g0 * HR * K + lane * 8;
        uint2 lb[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) lb[r] = __ldg(reinterpret_cast<const uint2*>(pb + ((unsigned)r * K + (unsigned)pu * 256u)));
        if (++pu == nu) { pu = 0; pb += (size_t)HR * K; }
        float acc[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) acc[r] = 0.0f;
        int row = g0 * HR;
        for (int it = 0; it < total; it++) {
            uint2 cl[HR];
#pragma unroll
            for (int r = 0; r < HR; r++) {
                cl[r] = lb[r];
                if (it + 1 < total) lb[r] = __ldg(reinterpret_cast<const uint2*>(pb + ((unsigned)r * K + (unsigned)pu * 256u)));
            }
            if (++pu == nu) { pu = 0; pb += (size_t)HR * K; }
            float4 xa, xb;
            load_x8<PACKED(IN)>(xs, lane + 32 * u, xa, xb);
            unsigned lw[HR];
            float f[HR];
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = cl[r].x;
            hz_half<true>(st, sb, lut, lw, xa, f);
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = cl[r].y;
            hz_half<false>(st, sb, lut, lw, xb, f);
#pragma unroll
            for (int r = 0; r < HR; r++) acc[r] += f[r];
            if (op.sp) {
                if (++u == nu || it + 1 == total) {
                    float a[HR];
#pragma unroll
                    for (int r = 0; r < HR; r++) a[r] = warp_sum(acc[r]), acc[r] = 0.0f;
                    split_rows<OUT>(op, row / HR, s, nu, a, best, bi);
                    if (u == nu) u = 0, row += HR;
                }
            } else if (++u == nu) {
                u = 0;
#pragma unroll
                for (int r = 0; r < HR; r++) {
                    store_row<OUT>(op, row + r, warp_sum(acc[r]), best, bi);
                    acc[r] = 0.0f;
                }
                row += HR;
            }
        }
#endif
        s = __shfl_sync(0xffffffffu, nx, 0) + nw;
    }
#ifdef HZ_TRACE
    if (tr && lane == 0) { const unsigned long long t = gtime(); atomicMin(tr + 2, t); atomicMax(tr + 3, t); }
#endif
    if (OUT == OUT_LOGITS) logits_tail(op, best, bi);
}

// ---------------------------------------------------------------------------
// Gated DeltaNet. Work item = (head, group of 32 value columns): 4 items per head.
// x = proj [qkv | z | b | a]; y = core output o (bf16, gated norm happens in out_proj);
// W = S state f32 [nh][128][128]; p0 = conv ring [conv_dim][4] (slot = pos % 4);
// p1 = conv weight [conv_dim][4]; p2 = -exp(A_log); p3 = dt_bias; p4 = pos; i0 = nh.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ring_at(float4 v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// st: this channel's 4 slots (16-byte aligned), one vector load.
__device__ __forceinline__ float conv_ring(float x, float* st, const float* w, int pos, bool write) {
    const float4 r = __ldcg(reinterpret_cast<const float4*>(st));
    float o = w[0] * ring_at(r, (pos + 1) & 3) + w[1] * ring_at(r, (pos + 2) & 3) +
              w[2] * ring_at(r, (pos + 3) & 3) + w[3] * x;
    if (write) st[pos & 3] = x;
    return bfr(silu(bfr(o)));
}

// i0 = value heads, i1 = key heads (value head h uses q / k of key head h / (i0 / i1)).
// proj = [q (i1 heads) | k (i1) | v (i0) | z (i0) | b (i0) | a (i0)].
__device__ void delta_op(const Op& op, float* sm, float* red) {
    const int nh = op.i0, rep = nh / op.i1, kd = op.i1 * DH, vd = nh * DH, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const bf16* proj = (const bf16*)op.x;
    float* ring = (float*)op.p[0];
    const float* cw = (const float*)op.p[1];
    const int pos = __ldcg((const int*)op.p[4]);
    float* qs = sm;            // 128
    float* ks = sm + 128;      // 128
    float* vs = sm + 256;      // 32
    float* part = sm + 288;    // 8 x 32
    float* sc = sm + 544;      // decay, beta

    for (int item = blockIdx.x; item < nh * 4; item += gridDim.x) {
        const int h = item >> 2, g = item & 3;
        float s[16];
        {
            const float* S0 = delta_col(op, item);
#pragma unroll
            for (int r = 0; r < 16; r++) s[r] = __ldcg(S0 + r * DH);
        }
        // q (threads 0..127) and k (128..255) channels of key head kh; group 0 of its first
        // value head owns their ring slots (the slot written is never one read).
        const int kh = h / rep;
        int c = t < 128 ? kh * DH + t : kd + kh * DH + (t - 128);
        float val = conv_ring(ldf(proj + c), ring + c * 4, cw + c * 4, pos, g == 0 && h % rep == 0);
        float ss = warp_sum(val * val);
        if (lane == 0) part[w] = ss;
        if (t < 32) {
            int cv = 2 * kd + h * DH + g * 32 + t;  // v of value head h
            vs[t] = conv_ring(ldf(proj + cv), ring + cv * 4, cw + cv * 4, pos, true);
        }
        if (t == 0) {
            const bf16* ba = proj + 2 * kd + 2 * vd;
            float b = ldf(ba + h), a = ldf(ba + nh + h);
            float x = a + ((const float*)op.p[3])[h];
            float sp = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
            sc[0] = expf(((const float*)op.p[2])[h] * sp);
            sc[1] = bfr(sigm(b));
        }
        __syncthreads();
        float tot = t < 128 ? part[0] + part[1] + part[2] + part[3] : part[4] + part[5] + part[6] + part[7];
        if (t < 128) qs[t] = val * rsqrtf(tot + 1e-6f) * rsqrtf((float)DH);
        else ks[t - 128] = val * rsqrtf(tot + 1e-6f);
        __syncthreads();
        const float decay = sc[0], beta = sc[1];

        // Warp w holds rows w*16 .. w*16+15 of columns g*32 + lane, in registers.
        float* S = (float*)op.W + (size_t)h * DH * DH + g * 32 + lane;
        float kvp = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; r++) {
            int i = w * 16 + r;
            s[r] *= decay;
            kvp += s[r] * ks[i];
        }
        part[w * 32 + lane] = kvp;
        __syncthreads();
        float kv = 0.0f;
#pragma unroll
        for (int k = 0; k < WPB; k++) kv += part[k * 32 + lane];
        float delta = (vs[lane] - kv) * beta;
        __syncthreads();
        float op_ = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; r++) {
            int i = w * 16 + r;
            s[r] += ks[i] * delta;
            S[i * DH] = s[r];
            op_ += s[r] * qs[i];
        }
        part[w * 32 + lane] = op_;
        __syncthreads();
        if (w == 0) {
            float o = 0.0f;
#pragma unroll
            for (int k = 0; k < WPB; k++) o += part[k * 32 + lane];
            ((bf16*)op.y)[h * DH + g * 32 + lane] = f2bf(o);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Gated attention, one work item per q head h (blockDim == head_dim == 256):
// q norm + rope; k norm + rope and v for kv head h / (nh / nkv) at position pos,
// written to the cache (blocks sharing a kv head write identical values); then
// online-softmax attention over 0..pos and the sigmoid output gate.
// x = proj [q|gate per head | k | v]; y = out; p0 = q 1+w; p1 = k 1+w; p2 = inv_freq;
// p3 = pos; p4 = kc; p5 = vc; i0 = nh, i1 = nkv, i2 = rotary dim; N = max context;
// f0 = eps, f1 = scale.
// ---------------------------------------------------------------------------
#ifdef HZ  // inlined, it makes the HZ build spill
__device__ __noinline__
#else
__device__
#endif
void attn_op(const Op& op, float* sm, float* red) {
    const int nh = op.i0, nkv = op.i1, rd = op.i2, hd = NT, maxt = op.N, t = threadIdx.x;
    const int lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[3]), T = pos + 1;
    const bf16* proj = (const bf16*)op.x;
    float* qs = sm;              // 256
    float* buf = sm + 256;       // 256 (rms_rope scratch)
    float* wm = sm + 512;        // WPB
    float* ws = wm + WPB;        // WPB
    float* wacc = ws + WPB;      // WPB x 256
    bf16* kc = (bf16*)op.p[4];
    bf16* vc = (bf16*)op.p[5];
    for (int h = blockIdx.x; h < nh; h += gridDim.x) {
        const int kh = h / (nh / nkv);
        float qx = ldf(proj + h * 2 * hd + t), gate = ldf(proj + h * 2 * hd + hd + t);
        const bf16* kp = proj + nh * 2 * hd;
        float kx = ldf(kp + kh * hd + t);
        bf16 vx = __ldcg(kp + nkv * hd + kh * hd + t);
        qs[t] = bfr(rms_rope(qx, (const float*)op.p[0], op.f0, t, hd, rd, (const float*)op.p[2], pos, buf, red));
        __syncthreads();
        float kr = rms_rope(kx, (const float*)op.p[1], op.f0, t, hd, rd, (const float*)op.p[2], pos, buf, red);
        size_t o = ((size_t)kh * maxt + pos) * hd + t;
        kc[o] = f2bf(kr);
        vc[o] = vx;
        __syncthreads();  // our cache writes (and q) are visible to the whole block

        const int d0 = lane * 8;
        float qf[8];
#pragma unroll
        for (int j = 0; j < 8; j++) qf[j] = qs[d0 + j];
        const bf16* K = kc + (size_t)kh * maxt * hd + d0;
        const bf16* V = vc + (size_t)kh * maxt * hd + d0;
        float m = -INFINITY, s = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int j = w; j < T; j += WPB) {
            uint4 kk = __ldcg(reinterpret_cast<const uint4*>(K + (size_t)j * hd));
            uint4 vv = __ldcg(reinterpret_cast<const uint4*>(V + (size_t)j * hd));
            float sc = warp_sum(dot8(kk, qf)) * op.f1;
            float mn = fmaxf(m, sc), corr = expf(m - mn), p = expf(sc - mn);
            s = s * corr + p;
            const unsigned* vw = reinterpret_cast<const unsigned*>(&vv);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                acc[2 * k] = acc[2 * k] * corr + p * __uint_as_float(vw[k] << 16);
                acc[2 * k + 1] = acc[2 * k + 1] * corr + p * __uint_as_float(vw[k] & 0xffff0000u);
            }
            m = mn;
        }
        if (lane == 0) { wm[w] = m; ws[w] = s; }
#pragma unroll
        for (int j = 0; j < 8; j++) wacc[w * hd + d0 + j] = acc[j];
        __syncthreads();
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < WPB; k++) M = fmaxf(M, wm[k]);
        float S = 0.0f, ov = 0.0f;
#pragma unroll
        for (int k = 0; k < WPB; k++) {
            float e = expf(wm[k] - M);
            S += ws[k] * e;
            ov += wacc[k * hd + t] * e;
        }
        ((bf16*)op.y)[h * hd + t] = f2bf(bfr(ov / S) * bfr(sigm(gate)));
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Standard attention (Llama-like), one work item per q head h; hd in {64, 128, 256},
// threads t < hd hold one channel. Optional per-head RMSNorm of q and k (transformers
// rounding: bf16(x * inv) * w), rotate-half RoPE over the whole head, k/v of kv head
// h / (nh / nkv) at pos written to the cache (blocks sharing a kv head write the same
// values); then online-softmax attention over max(0, T - window) .. pos: a key takes
// hd / 8 lanes, so a warp scores 256 / hd keys at once.
// x = proj [q | k | v (| gate: nh)]; y = out; p0 / p1 = q / k norm weight (f32, or null);
// p2 = inv_freq (hd / 2; zeros = partial rotary); p3 = pos; p4 = kc; p5 = vc; i0 = nh,
// i1 = nkv, i2 = hd; i3: q/k norm rounds once (bf16(x * inv * w)); i4: per-head output
// gate (LFM3: out = bf16(bf16(o) * bf16(sigmoid(gate)))); N = max context; K = window
// (0: none); f0 = eps, f1 = scale.
// ---------------------------------------------------------------------------
__device__ float norm_rope(float x, const float* w, float eps, int t, int hd, const float* inv_freq, int pos, float* buf, float* red,
                          bool once) {
    float n = x;  // x == 0 for t >= hd
    if (w) {
        float inv = rsqrtf(block_sum(x * x, red) / (float)hd + eps);
        n = t < hd ? (once ? bfr(x * inv * w[t]) : bfr(bfr(x * inv) * w[t])) : 0.0f;
    }
    if (t < hd) buf[t] = n;
    __syncthreads();
    if (t < hd) {
        int half = hd / 2, f = t % half;
        float ang = (float)pos * inv_freq[f];
        float c = bfr(cosf(ang)), s = bfr(sinf(ang));
        float other = t < half ? -buf[t + half] : buf[t - half];
        n = bfr(bfr(n * c) + bfr(other * s));
    }
    __syncthreads();  // buf is reused by the next call
    return n;
}

#ifdef HZ  // as attn_op: inlined, it makes the HZ build spill
__device__ __noinline__
#else
__device__
#endif
void attn_std_op(const Op& op, float* sm, float* red) {
    const int nh = op.i0, nkv = op.i1, hd = op.i2, maxt = op.N, t = threadIdx.x;
    const int lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[3]), T = pos + 1;
    const int j0 = op.K > 0 ? max(0, T - op.K) : 0;
    const int L = hd >> 3, KPW = 32 / L, sub = lane / L, d0 = (lane % L) * 8;
    const bf16* proj = (const bf16*)op.x;
    float* qs = sm;              // 256
    float* buf = sm + 256;       // 256
    float* wm = sm + 512;        // 32 slots (warp, key lane group)
    float* ws = wm + 32;         // 32
    float* wacc = ws + 32;       // 32 slots x hd = 2048
    bf16* kc = (bf16*)op.p[4];
    bf16* vc = (bf16*)op.p[5];
    for (int h = blockIdx.x; h < nh; h += gridDim.x) {
        const int kh = h / (nh / nkv);
        const bf16* kp = proj + nh * hd;
        const float qx = t < hd ? ldf(proj + h * hd + t) : 0.0f;
        const float kx = t < hd ? ldf(kp + kh * hd + t) : 0.0f;
        const bf16 vx = t < hd ? __ldcg(kp + nkv * hd + kh * hd + t) : (bf16)0;
        const float qn = norm_rope(qx, (const float*)op.p[0], op.f0, t, hd, (const float*)op.p[2], pos, buf, red, op.i3);
        if (t < hd) qs[t] = qn;
        const float kr = norm_rope(kx, (const float*)op.p[1], op.f0, t, hd, (const float*)op.p[2], pos, buf, red, op.i3);
        if (t < hd) {
            size_t o = ((size_t)kh * maxt + pos) * hd + t;
            kc[o] = f2bf(kr);
            vc[o] = vx;
        }
        __syncthreads();  // our cache writes (and q) are visible to the whole block

        float qf[8];
#pragma unroll
        for (int j = 0; j < 8; j++) qf[j] = qs[d0 + j];
        const bf16* Kc = kc + (size_t)kh * maxt * hd + d0;
        const bf16* Vc = vc + (size_t)kh * maxt * hd + d0;
        float m = -INFINITY, s = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int jb = j0 + w * KPW; jb < T; jb += WPB * KPW) {
            const int j = jb + sub;
            const bool ok = j < T;
            float sc = 0.0f;
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (ok) {
                uint4 kk = __ldcg(reinterpret_cast<const uint4*>(Kc + (size_t)j * hd));
                vv = __ldcg(reinterpret_cast<const uint4*>(Vc + (size_t)j * hd));
                sc = dot8(kk, qf);
            }
            for (int o = L >> 1; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
            if (ok) {
                sc *= op.f1;
                float mn = fmaxf(m, sc), corr = expf(m - mn), p = expf(sc - mn);
                s = s * corr + p;
                const unsigned* vw = reinterpret_cast<const unsigned*>(&vv);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    acc[2 * k] = acc[2 * k] * corr + p * __uint_as_float(vw[k] << 16);
                    acc[2 * k + 1] = acc[2 * k + 1] * corr + p * __uint_as_float(vw[k] & 0xffff0000u);
                }
                m = mn;
            }
        }
        const int slot = w * KPW + sub, ns = WPB * KPW;
        if (lane % L == 0) { wm[slot] = m; ws[slot] = s; }
#pragma unroll
        for (int j = 0; j < 8; j++) wacc[slot * hd + d0 + j] = acc[j];
        __syncthreads();
        if (t < hd) {
            float M = -INFINITY;
            for (int k = 0; k < ns; k++) M = fmaxf(M, wm[k]);
            float S = 0.0f, ov = 0.0f;
            for (int k = 0; k < ns; k++) {
                float e = expf(wm[k] - M);
                S += ws[k] * e;
                ov += wacc[k * hd + t] * e;
            }
            const float o = ov / S;
            ((bf16*)op.y)[h * hd + t] = op.i4 ? f2bf(bfr(o) * bfr(sigm(ldf(proj + (nh + 2 * nkv) * hd + h)))) : f2bf(o);
        }
        __syncthreads();
    }
}

#ifdef SW
// ---------------------------------------------------------------------------
// Gemma 4 attention, head_dim = 256 * CH (one or two dims per thread), single-rounded
// RMSNorms: q / k with weight, v without (i3 & 2); i3 & 4: KV shared with an earlier layer
// (proj = [q] only, the caches p4 / p5 are the donor's and are only read). Otherwise as
// attn_std_op: x = proj [q | k | v]; p0 / p1 = q / k norm weight; p2 = inv_freq (hd / 2);
// p3 = pos; i0 = nh, i1 = nkv; N = max context; K = window; f0 = eps, f1 = scale.
// ---------------------------------------------------------------------------
template <int CH>
__device__ void norm_rope_g(float (&x)[CH], const float* w, bool rope, float eps, int hd, const float* inv_freq, int pos, float* buf,
                            float* red) {
    const int t = threadIdx.x;
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < CH; c++) ss += x[c] * x[c];
    const float inv = rsqrtf(block_sum(ss, red) / (float)hd + eps);
#pragma unroll
    for (int c = 0; c < CH; c++) x[c] = bfr(w ? x[c] * inv * w[t + c * NT] : x[c] * inv);
    if (!rope) return;
#pragma unroll
    for (int c = 0; c < CH; c++) buf[t + c * NT] = x[c];
    __syncthreads();
    const int half = hd / 2;
#pragma unroll
    for (int c = 0; c < CH; c++) {
        const int d = t + c * NT, f = d % half;
        const float ang = (float)pos * inv_freq[f];
        const float cs = bfr(cosf(ang)), sn = bfr(sinf(ang));
        const float other = d < half ? -buf[d + half] : buf[d - half];
        x[c] = bfr(bfr(x[c] * cs) + bfr(other * sn));
    }
    __syncthreads();  // buf is reused by the next call
}

template <int CH>
__device__ __noinline__ void attn_g_op(const Op& op, float* sm, float* red) {
    constexpr int hd = NT * CH, DL = 8 * CH;  // dims per lane: a warp holds one key
    const int nh = op.i0, nkv = op.i1, maxt = op.N, t = threadIdx.x;
    const int lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[3]), T = pos + 1;
    const int j0 = op.K > 0 ? max(0, T - op.K) : 0, d0 = lane * DL;
    const bool shared = op.i3 & 4, vnorm = op.i3 & 2;
    const bf16* proj = (const bf16*)op.x;
    float* qs = sm;            // hd
    float* buf = sm + 512;     // hd
    float* wm = sm + 1024;     // WPB
    float* ws = wm + 32;       // WPB
    float* wacc = ws + 32;     // WPB x hd
    bf16* kc = (bf16*)op.p[4];
    bf16* vc = (bf16*)op.p[5];
    const float* inv_freq = (const float*)op.p[2];
    for (int h = blockIdx.x; h < nh; h += gridDim.x) {
        const int kh = h / (nh / nkv);
        float q[CH];
#pragma unroll
        for (int c = 0; c < CH; c++) q[c] = ldf(proj + h * hd + t + c * NT);
        norm_rope_g<CH>(q, (const float*)op.p[0], true, op.f0, hd, inv_freq, pos, buf, red);
#pragma unroll
        for (int c = 0; c < CH; c++) qs[t + c * NT] = q[c];
        if (!shared) {
            const bf16* kp = proj + nh * hd;
            float k[CH], v[CH];
#pragma unroll
            for (int c = 0; c < CH; c++) {
                k[c] = ldf(kp + kh * hd + t + c * NT);
                v[c] = ldf(kp + nkv * hd + kh * hd + t + c * NT);
            }
            norm_rope_g<CH>(k, (const float*)op.p[1], true, op.f0, hd, inv_freq, pos, buf, red);
            if (vnorm) norm_rope_g<CH>(v, nullptr, false, op.f0, hd, inv_freq, pos, buf, red);
#pragma unroll
            for (int c = 0; c < CH; c++) {
                const size_t o = ((size_t)kh * maxt + pos) * hd + t + c * NT;
                kc[o] = f2bf(k[c]);
                vc[o] = f2bf(v[c]);
            }
        }
        __syncthreads();  // cache writes and q visible to the whole block

        float qf[DL];
#pragma unroll
        for (int j = 0; j < DL; j++) qf[j] = qs[d0 + j];
        const bf16* Kc = kc + (size_t)kh * maxt * hd + d0;
        const bf16* Vc = vc + (size_t)kh * maxt * hd + d0;
        float m = -INFINITY, s = 0.0f, acc[DL];
#pragma unroll
        for (int j = 0; j < DL; j++) acc[j] = 0.0f;
        for (int j = j0 + w; j < T; j += WPB) {
            uint4 kk[CH], vv[CH];
            float sc = 0.0f;
#pragma unroll
            for (int c = 0; c < CH; c++) {
                kk[c] = __ldcg(reinterpret_cast<const uint4*>(Kc + (size_t)j * hd) + c);
                vv[c] = __ldcg(reinterpret_cast<const uint4*>(Vc + (size_t)j * hd) + c);
                sc += dot8(kk[c], qf + 8 * c);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, o);
            sc *= op.f1;
            const float mn = fmaxf(m, sc), corr = expf(m - mn), p = expf(sc - mn);
            s = s * corr + p;
#pragma unroll
            for (int c = 0; c < CH; c++) {
                const unsigned* vw = reinterpret_cast<const unsigned*>(&vv[c]);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    acc[8 * c + 2 * k] = acc[8 * c + 2 * k] * corr + p * __uint_as_float(vw[k] << 16);
                    acc[8 * c + 2 * k + 1] = acc[8 * c + 2 * k + 1] * corr + p * __uint_as_float(vw[k] & 0xffff0000u);
                }
            }
            m = mn;
        }
        if (lane == 0) { wm[w] = m; ws[w] = s; }
#pragma unroll
        for (int j = 0; j < DL; j++) wacc[w * hd + d0 + j] = acc[j];
        __syncthreads();
        float M = -INFINITY;
        for (int k = 0; k < WPB; k++) M = fmaxf(M, wm[k]);
        float S = 0.0f, ov[CH];
#pragma unroll
        for (int c = 0; c < CH; c++) ov[c] = 0.0f;
        for (int k = 0; k < WPB; k++) {
            const float e = wm[k] == -INFINITY ? 0.0f : expf(wm[k] - M);
            S += ws[k] * e;
#pragma unroll
            for (int c = 0; c < CH; c++) ov[c] += wacc[k * hd + t + c * NT] * e;
        }
#pragma unroll
        for (int c = 0; c < CH; c++) ((bf16*)op.y)[h * hd + t + c * NT] = f2bf(ov[c] / S);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Gemma 4 per-layer inputs, one token: x = per_layer_model_projection(embedding) (i0 layers
// x NT), p0 = embed_tokens_per_layer [vocab][i0 x NT] bf16 (host memory, mapped), p1 = tok,
// p2 = per_layer_projection_norm (f32, NT); y = [i0][2 NT], the inputs go to the upper half
// (the lower half takes the layer's gate GEMV, the pair is its GeGLU input).
// out = bf16(bf16(norm(bf16(x * f1)) + bf16(row * sqrt(NT))) * 2^-0.5).
// ---------------------------------------------------------------------------
__device__ void ple_op(const Op& op, float* red) {
    const int nl = op.i0, t = threadIdx.x;
    const unsigned tok = __ldcg((const unsigned*)op.p[1]);
    const bf16* row = (const bf16*)op.p[0] + (size_t)tok * nl * NT;
    const float* w = (const float*)op.p[2];
    for (int l = blockIdx.x; l < nl; l += gridDim.x) {
        const float a = bfr(ldf((const bf16*)op.x + l * NT + t) * op.f1);
        const float inv = rsqrtf(block_sum(a * a, red) / (float)NT + op.f0);
        const float n = bfr(a * inv * w[t]);
        const float e = bfr(bf2f(row[l * NT + t]) * sqrtf((float)NT));
        ((bf16*)op.y)[l * 2 * NT + NT + t] = f2bf(bfr(n + e) * 0.70710678f);
    }
}
#endif

// ---------------------------------------------------------------------------
// LFM3 short convolution, one token: x = proj [B | C | xv] (i0 channels each), y = out;
// g = bf16(B * xv); out = bf16(bf16(sum_tap w[tap] * g(pos - (i1 - 1 - tap))) * C), taps in
// order, the last one the current token; p0 = ring of g, f32 [i0][8] (slot = pos & 7, zero
// before the sequence); p1 = weights f32 [i0][8]; p4 = pos; i1 = width (<= 8).
// ---------------------------------------------------------------------------
__device__ void conv_op(const Op& op) {
    const int hc = op.i0, wd = op.i1, pos = __ldcg((const int*)op.p[4]);
    const bf16* proj = (const bf16*)op.x;
    float* ring = (float*)op.p[0];
    const float* cw = (const float*)op.p[1];
    for (int c = blockIdx.x * NT + threadIdx.x; c < hc; c += gridDim.x * NT) {
        const float g = bfr(ldf(proj + c) * ldf(proj + 2 * hc + c));
        float sum = 0.0f;
        for (int tap = 0; tap < wd; tap++) {
            const int back = wd - 1 - tap;
            const float v = back == 0 ? g : __ldcg(ring + c * 8 + ((pos - back) & 7));
            sum = __fadd_rn(sum, __fmul_rn(v, cw[c * 8 + tap]));
        }
        ring[c * 8 + (pos & 7)] = g;
        ((bf16*)op.y)[c] = f2bf(bfr(sum) * ldf(proj + hc + c));
    }
}

// p3/p4 = per-block partials of the lm_head GEMV, N = their count; p0 = tok; p1 = pos.
__device__ void argmax_op(const Op& op) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const float* pv = (const float*)op.p[3];
    const int* pi = (const int*)op.p[4];
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int k = 0; k < op.N; k++) {
        float v = __ldcg(pv + k);
        int i = __ldcg(pi + k);
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    *(unsigned*)op.p[0] = (unsigned)bi;
    *(int*)op.p[1] += 1;
}


#ifdef Q4
#include "q4.cuh"
#endif

// times (optional): block 0 stores the global timer at start and after each op's barrier.
extern "C" __global__ void __launch_bounds__(NT, 2) mega_step(const Op* ops, int nops, unsigned long long* bar,
                                                          unsigned long long bar_base, unsigned long long* times,
                                                          unsigned* cnts) {
    if (times && blockIdx.x == 0 && threadIdx.x == 0) times[0] = gtime();
    extern __shared__ float sm[];
    __shared__ float red[32];
    l2_warm(ops[0]);
    for (int i = 0; i < nops; i++) {
        const Op& op = ops[i];
        // Every block has passed the barrier after op i - 1: nobody touches its counter any more.
        if (blockIdx.x == 0 && threadIdx.x == 0) cnts[i == 0 ? nops - 1 : i - 1] = 0;
#ifdef HZ_TRACE
        if (threadIdx.x == 0) s_trace = times ? times + 4096 + ((size_t)i * gridDim.x + blockIdx.x) * 4 : nullptr;
        __syncthreads();
#endif
        switch (op.type) {
            case OP_GEMV:
#ifdef SW  // sandwich-norm models (LFM3, Gemma): their own build, it would make the others spill
#define GEMV_CASES(F)                                                                                         \
    switch (op.in_mode * 4 + op.out_mode) {                                                               \
        case IN_EMBED * 4 + OUT_BF16: F<IN_EMBED, OUT_BF16>(op, sm, red, cnts + i); break;               \
        case IN_SANDWICH * 4 + OUT_BF16: F<IN_SANDWICH, OUT_BF16>(op, sm, red, cnts + i); break;         \
        case IN_PLAIN * 4 + OUT_BF16: F<IN_PLAIN, OUT_BF16>(op, sm, red, cnts + i); break;               \
        case IN_SWIGLU * 4 + OUT_BF16: F<IN_SWIGLU, OUT_BF16>(op, sm, red, cnts + i); break;             \
        case IN_SANDWICH * 4 + OUT_LOGITS: F<IN_SANDWICH, OUT_LOGITS>(op, sm, red, cnts + i); break;     \
        case IN_RMS * 4 + OUT_BF16: F<IN_RMS, OUT_BF16>(op, sm, red, cnts + i); break;                   \
        case IN_GEGLU * 4 + OUT_BF16: F<IN_GEGLU, OUT_BF16>(op, sm, red, cnts + i); break;               \
        default: __trap();                                                                                \
    }
#elif defined(Q4)
#define GEMV_CASES(F)                                                                                         \
    switch (op.in_mode * 4 + op.out_mode) {                                                               \
        case IN_PLAIN * 4 + OUT_BF16: F<IN_PLAIN, OUT_BF16>(op, sm, red, cnts + i); break;               \
        case IN_HCUP * 4 + OUT_BF16: F<IN_HCUP, OUT_BF16>(op, sm, red, cnts + i); break;                 \
        case IN_HCMIX * 4 + OUT_BF16: F<IN_HCMIX, OUT_BF16>(op, sm, red, cnts + i); break;               \
        case IN_GATED * 4 + OUT_BF16: F<IN_GATED, OUT_BF16>(op, sm, red, cnts + i); break;               \
        case IN_HCMIX * 4 + OUT_LOGITS: F<IN_HCMIX, OUT_LOGITS>(op, sm, red, cnts + i); break;           \
        default: __trap();                                                                                \
    }
#else
#define GEMV_CASES(F)                                                                                         \
    switch (op.in_mode * 4 + op.out_mode) {                                                               \
        case IN_EMBED * 4 + OUT_BF16: F<IN_EMBED, OUT_BF16>(op, sm, red, cnts + i); break;               \
        case IN_RMS * 4 + OUT_BF16: F<IN_RMS, OUT_BF16>(op, sm, red, cnts + i); break;                   \
        case IN_GATED * 4 + OUT_RES: F<IN_GATED, OUT_RES>(op, sm, red, cnts + i); break;                 \
        case IN_PLAIN * 4 + OUT_RES: F<IN_PLAIN, OUT_RES>(op, sm, red, cnts + i); break;                 \
        case IN_SWIGLU * 4 + OUT_RES: F<IN_SWIGLU, OUT_RES>(op, sm, red, cnts + i); break;               \
        case IN_RMS * 4 + OUT_LOGITS: F<IN_RMS, OUT_LOGITS>(op, sm, red, cnts + i); break;               \
        default: __trap();                                                                                \
    }
#endif
#ifdef HZ  // both paths in one kernel spill: a build has one or the other
                GEMV_CASES(gemv_hz)
#elif defined(SPLIT)  // all GEMVs: in one kernel with gemv_op it spills
                GEMV_CASES(gemv_split)
#else
                GEMV_CASES(gemv_op)
#endif
                break;
#ifdef SW
            case OP_CONV: conv_op(op); break;
            case OP_ATTN_G: if (op.i2 == 512) attn_g_op<2>(op, sm, red); else attn_g_op<1>(op, sm, red); break;
            case OP_PLE: ple_op(op, red); break;
#else
            case OP_DELTA: delta_op(op, sm, red); break;
            case OP_ATTN: attn_op(op, sm, red); break;
#endif
#ifdef Q4
            case OP_HCNORM: hcnorm_op(op, sm, red); break;
            case OP_PLE4: ple4_op(op, sm, red); break;
            case OP_MOE_UP: moe_up_op(op, sm, red); break;
            case OP_MOE_DOWN: moe_down_op(op, sm, red); break;
            case OP_QSA: qsa_op(op, sm, red); break;
            case OP_QSA_SEL: qsa_sel_op(op, sm, red); break;
            case OP_QSA_ATTN: qsa_attn_op(op, sm, red); break;
#endif
            case OP_ATTN_STD: attn_std_op(op, sm, red); break;
            case OP_NOP: break;
            default: __trap();
        }
        if (i + 1 < nops) {
            l2_warm(ops[i + 1]);
            grid_sync(bar, bar_base + (unsigned long long)(i + 1) * gridDim.x);
        }
        if (times && blockIdx.x == 0 && threadIdx.x == 0) times[i + 1] = gtime();
    }
}
