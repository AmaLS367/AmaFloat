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
#include "op.cuh"
#ifdef SPEC
#define SPEC_T SPEC  // tokens per verify step
#ifndef SPEC_UNROLL
#define SPEC_UNROLL 2  // BF16 GEMV loads in flight per row (registers: 2 blocks per SM)
#endif
#endif
#include "kvz.cuh"

#define NT 256      // threads per block
#define WPB (NT / 32)
#define ROWS 2      // GEMV rows per warp
#define UNROLL 4    // 16-byte loads in flight per row per lane
#define WARM 4      // 512-byte slices per row warmed into L2 before a barrier

enum { OP_GEMV = 0, OP_DELTA = 1, OP_ATTN = 2, OP_ATTN_STD = 3, OP_CONV = 4, OP_NOP = 5, OP_ATTN_G = 6, OP_PLE = 7 };
// Prefill: replaces the lm_head of a prompt token that is not the last (p0 = tok, p1 = pos,
// p2 = prompt ids by position, i0 = their count): pos += 1, tok = ids[pos].
enum { OP_FEED = 15 };
// Nanbeige loops (between passes over the layer stack): y = RMSNorm(x) * p2 over i0 of K
// (i1 bit 0: transformers rounding), or with i2 = 1 a copy y = x. Block 0 only.
enum { OP_NORM = 16 };
// SenseNova-Loop hyper-connections (mhc_op): one block per token.
enum { OP_MHC = 17 };
enum { IN_PLAIN = 0, IN_RMS = 1, IN_SWIGLU = 2, IN_GATED = 3, IN_EMBED = 4, IN_SANDWICH = 5, IN_GEGLU = 6 };
enum { OUT_BF16 = 0, OUT_RES = 1, OUT_LOGITS = 2 };
#ifdef Q4  // Qwen4 MoE (q4.cuh)
enum { OP_HCNORM = 8, OP_MOE_UP = 9, OP_MOE_DOWN = 10, OP_QSA = 11, OP_QSA_SEL = 12, OP_QSA_ATTN = 13, OP_PLE4 = 14, OP_ASK = 18, OP_PEEK = 19, OP_TELL = 20, OP_COLLECT = 21, OP_QSA_GET = 22 };
enum { IN_HCMIX = 7, IN_HCUP = 8 };
#define ASK_NAP 10000  // ns between polls while the host fetches experts
#endif
#ifdef DORY  // Dory 2.0 (dory.cuh)
enum { OP_GDP = 8, OP_SEAM = 9, OP_EMBED = 10 };
enum { IN_RELU2 = 7 };
#define IS_RELU2(IN) ((IN) == IN_RELU2)
#else
#define IS_RELU2(IN) false
#endif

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
#ifdef BS
    const unsigned char* ext;  // k > 3: one more bit per weight
#endif
#ifdef BG
    const unsigned char* step;  // biased exponent of each row's step
    const unsigned* roff;       // [N + 1] first word of each row's correction; split-K: then
                                // [S][HR] the bit of it at which a slice starts
#endif
};
#define HZ_EVERY 4

// Raw low bytes of a chunk of 8 weights: LowC as loaded, low_w0 / low_w1 the bytes of its
// weights 0..3 / 4..7. LO_AT(v): byte offset of value v (v % 8 == 0) in HMat.lo.
#if defined(BS) || defined(BG)
#define BSPLIT
#if !defined(HZ2) || defined(SPEC) || (defined(BS) && defined(BG))
#error "bit split: draft builds only, over the HZ2 layout"
#endif
#endif
// Huffman tables: longest code, bytes per entry in shared memory (log2).
#ifdef BG
#define HLB 9
#define HSH 2
typedef unsigned HLut;
#else
#define HLB 8
#define HSH 1
typedef unsigned short HLut;
#endif
#define HMASK (((1u << HLB) - 1) << HSH)
#ifdef BG
// Grid builds (--bit-split grid; amafloat-core gridsplit.rs): a code's symbol is the high 7 bits
// of the weight's level b, HMat.lo holds its 2 low bits. A weight is computed as the float
// f = 1 + b / 512, put together by one byte_perm, and is worth (f - BG_MID) * 512 * step: gemv_hz
// takes the constant out of every chunk's sum and scales a row's sum once.
#define BG_HALF 256
#define BG_MID (1.5f - 1.0f / 1024)
#define LO_AT(v) ((v) >> 2)
typedef unsigned LowC;  // the raw bits of weights 0..3 at the top of its bytes, of 4..7 four bits lower
#define LOW_ARGS
#define LOW_PASS
__device__ __forceinline__ LowC low_ld(const unsigned char* p) {
    const unsigned v = __ldg(reinterpret_cast<const unsigned short*>(p));
    return v | v << 18;
}
__device__ __forceinline__ unsigned low_w0(LowC c) { return c & 0xc0c0c0c0u; }
__device__ __forceinline__ unsigned low_w1(LowC c) { return c << 4 & 0xc0c0c0c0u; }
// The level of a symbol and weight e's raw bits in lw.
__device__ __forceinline__ unsigned bg_level(unsigned sym, unsigned lw, int e) { return sym << 2 | (lw >> (8 * e + 6) & 3u); }
__device__ __forceinline__ float bg_scale(const unsigned char* step, int row) { return __uint_as_float((__ldg(step + row) + 9u) << 23); }
#define ROW_SCALE(a, row) ((a) * bg_scale(step, row))
// A shared memory entry of the stored one (len | sym << 8).
__device__ __forceinline__ unsigned bg_entry(unsigned t) { return (t & 0xffu) | (t & 0xff00u) << 8 | 0x3f800000u; }
#else
#define ROW_SCALE(a, row) (a)
#endif
#ifdef BS
// Bit-split builds (--bit-split, k = BS; amafloat-core bitsplit.rs): HMat.lo holds the high
// nibbles of the low bytes, `ext` one more bit per weight for k = 4. The 7 - k lowest mantissa
// bits are not in VRAM: the draft model has the middle of their range instead.
#if BS != 3 && BS != 4
#error "BS: k = 3 or 4"
#endif
#define LO_AT(v) ((v) >> 1)
#define LOW_MID ((1u << (6 - BS)) * 0x01010101u)
// Bits 0..3 of x to bit 0 of each byte.
__device__ __forceinline__ unsigned bit_bytes(unsigned x) { return ((x & 15u) * 0x00204081u) & 0x01010101u; }
#if BS == 3
typedef unsigned LowC;
#define LOW_ARGS
#define LOW_PASS
__device__ __forceinline__ LowC low_ld(const unsigned char* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }
__device__ __forceinline__ unsigned low_top(LowC c, int half) { return (half ? c << 4 : c) & 0xf0f0f0f0u; }
#else
typedef uint2 LowC;
#define LOW_ARGS , const unsigned char* lo, const unsigned char* ext
#define LOW_PASS , lo, ext
__device__ __forceinline__ LowC low_ld(const unsigned char* p LOW_ARGS) {
    return make_uint2(__ldg(reinterpret_cast<const unsigned*>(p)), __ldg(ext + ((p - lo) >> 2)));
}
__device__ __forceinline__ unsigned low_top(LowC c, int half) {
    return ((half ? c.x << 4 : c.x) & 0xf0f0f0f0u) | bit_bytes(half ? c.y >> 4 : c.y) << 3;
}
#endif
__device__ __forceinline__ unsigned low_w0(LowC c) { return low_top(c, 0) | LOW_MID; }
__device__ __forceinline__ unsigned low_w1(LowC c) { return low_top(c, 1) | LOW_MID; }
// The host bits of chunk c of `low`, a byte per weight (0..3, 4..7).
__device__ __forceinline__ uint2 low_rest(const unsigned char* low, size_t c) {
#if BS == 3
    const unsigned v = *reinterpret_cast<const unsigned*>(low + c * 4);
    return make_uint2(v & 0x0f0f0f0fu, (v >> 4) & 0x0f0f0f0fu);
#else
    uint2 r = make_uint2(0u, 0u);
#pragma unroll
    for (int b = 0; b < 7 - BS; b++) {
        const unsigned v = low[c * (7 - BS) + b];
        r.x |= bit_bytes(v) << b;
        r.y |= bit_bytes(v >> 4) << b;
    }
    return r;
#endif
}
#elif !defined(BG)
#define LO_AT(v) (v)
typedef uint2 LowC;
#define LOW_ARGS
#define LOW_PASS
__device__ __forceinline__ LowC low_ld(const unsigned char* p) { return __ldg(reinterpret_cast<const uint2*>(p)); }
__device__ __forceinline__ unsigned low_w0(LowC c) { return c.x; }
__device__ __forceinline__ unsigned low_w1(LowC c) { return c.y; }
#endif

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


// The MLP input is staged as packed bf16 (bf16-exact, half the smem) for IN_GEGLU, and for
// IN_SWIGLU in the _pk builds (intermediate size > 12288: f32 would not fit in 64 KB).
// Not in every build: the packed loads make the HZ GEMV loops spill.
#if defined(SPEC)  // verify builds: every input packed (SPEC_T tokens' inputs share the smem)
#define PACKED(IN) true
#elif defined(SWIGLU_PK)
#define PACKED(IN) ((IN) == IN_GEGLU || (IN) == IN_SWIGLU)
#else
#define PACKED(IN) ((IN) == IN_GEGLU || IS_RELU2(IN))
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

// Store 8 staged (bf16-exact) values of chunk c: f32, or packed bf16 if PK.
template <bool PK>
__device__ __forceinline__ void put8(float* xs, int c, const float (&v)[8]) {
    if (PK) {
        unsigned pk[4];
#pragma unroll
        for (int e = 0; e < 8; e += 2) pk[e / 2] = (__float_as_uint(v[e]) >> 16) | (__float_as_uint(v[e + 1]) & 0xffff0000u);
        reinterpret_cast<uint4*>(xs)[c] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    } else {
#pragma unroll
        for (int e = 0; e < 8; e++) xs[c * 8 + e] = v[e];
    }
}

// Verify builds: token tk's copy of a per-token activation pointer (regions op.ts bytes apart).
#ifdef SPEC
#define TOKP(T, p, tk) ((T)((const char*)(p) + (size_t)(tk) * op.ts))
#else
#define TOKP(T, p, tk) ((T)(p))
#endif

// Pascal (sm_6x) has no acquire / release instructions.
#if !defined(BARRIER_FENCE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define BARRIER_FENCE
#endif

// nap: ns between polls (0: none), for a wait known to be long.
__device__ __forceinline__ void grid_sync(unsigned long long* bar, unsigned long long target, unsigned nap = 0) {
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
        while (true) {
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(bar) : "memory");
            if (v >= target) break;
            if (nap) __nanosleep(nap);
        }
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
        if (lane < 16) asm volatile("prefetch.global.L2 [%0];" ::"l"(lo + LO_AT(((size_t)g0 * 4 + (lane >> 2)) * op.K) + (lane & 3) * 128));
#ifdef HZ2
        const uint2 region = __ldg((const uint2*)__ldg((const unsigned long long*)&mp->off) + s);
        const unsigned* st = (const unsigned*)__ldg((const unsigned long long*)&mp->stream) + region.x;
        // Rows of 32 words (one line each) of both pairs: H0 + H1.
        if (lane >= 2u * (region.y & 0xffffu) + (unsigned)((int)(region.y << 5) >> 27)) return;
#else
        const unsigned* st = (const unsigned*)__ldg((const unsigned long long*)&mp->stream) + __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->off) + s);
#endif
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

// Stream word loads with an L2 prefetch-size hint (sm_75+): an L2 miss fetches the whole
// 128 B line from DRAM instead of one 32 B sector (lanes reach a row at different times).
// T4 (ECC GDDR6): DRAM reads per token -5 %, decode +2 %; RTX 3050 +0.5 %. HZ_L2B=0 disables.
// (256 needs sm_80.)
#if !defined(HZ_L2B) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define HZ_L2B 128
#endif
#if defined(HZ_L2B) && HZ_L2B > 0
#define HZ_STR2(x) #x
#define HZ_STR(x) HZ_STR2(x)
__device__ __forceinline__ unsigned ldg_s(const unsigned* p) {
    unsigned v;
    asm("ld.global.nc.L2::" HZ_STR(HZ_L2B) "B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
#else
#define ldg_s __ldg
#endif

// Weights that the host may replace while the kernel runs (LIVE: q4.cuh `ask_op`) are read past
// the L1, which could still hold what was there before.
template <bool LIVE, class T>
__device__ __forceinline__ T ldw(const T* p) {
    return LIVE ? __ldcg(p) : __ldg(p);
}

template <bool LIVE = false>
__device__ __forceinline__ void hz_init(HzStream& s, const unsigned* col) {
    s.hi = ldw<LIVE>(col);
    s.lo = ldw<LIVE>(col + 32 * HR);
    s.n0 = ldw<LIVE>(col + 64 * HR);
    s.n1 = HNEXT > 1 ? ldw<LIVE>(col + 96 * HR) : 0;
    s.wi = 2 + HNEXT;
    s.cnt = 64;
}

#ifdef HZ2
// v2: wi = absolute word index of the next load; row r odd = backward (step -32, bit-reversed).
template <int RR>
__device__ __forceinline__ void hz2_init(HzStream& s, const unsigned* stream, unsigned i0) {
    constexpr int st = (RR & 1) ? -32 : 32;
    unsigned a = ldg_s(stream + i0), b = ldg_s(stream + i0 + st), c = ldg_s(stream + i0 + 2 * st);
    // Backward streams stay as stored: hz_half reads them LSB-first.
    s.hi = a;
    s.lo = b;
    s.n0 = c;
    s.n1 = 0;
    s.wi = i0 + 3 * st;
    s.cnt = 64;
}
// First word index of stream r of this lane in slice s (packed offset, heights and
// rotations: H0 | rot0 << 16 | (H1 - H0) << 22 | rot1 << 27). Pair p is a region of 32
// columns, H_p rows; returns H0 | H1 << 16.
__device__ __forceinline__ unsigned hz2_start(const unsigned* off, int s, int lane, unsigned (&i0)[HR]) {
    const uint2 m = __ldg(reinterpret_cast<const uint2*>(off) + s);
    const unsigned h0 = m.y & 0xffffu, h1 = h0 + (unsigned)((int)(m.y << 5) >> 27);
    const unsigned p1 = m.x + (h0 << 5);  // pair 1's region
    i0[0] = m.x + lane;
    i0[1] = p1 - 32u + ((lane + (m.y >> 16)) & 31u);  // B: last row of the pair
    i0[2] = p1 + lane;
    i0[3] = p1 + (h1 << 5) - 32u + ((lane + (m.y >> 27)) & 31u);
    return h0 | h1 << 16;
}
#endif

// Two bf16 = (sym:lo) pairs packed as dot8 expects: bytes [lo0, sym0, lo1, sym1].
__device__ __forceinline__ unsigned hz_pair(unsigned lw, unsigned e0, unsigned e1, int p) {
    const unsigned t = __byte_perm(e0, e1, 0x5010);  // byte 1 = sym0, byte 3 = sym1
    return __byte_perm(lw, t, 0x7050 | ((2 * p + 1) << 8) | (2 * p));
}

// f32 of the bf16 (sym of LUT entry en : byte e of lw).
__device__ __forceinline__ float hz_val(unsigned lw, unsigned en, int e) {
#ifdef BG
    return __uint_as_float(__byte_perm(lw, en, 0x7605 | (e << 4)));
#endif
    return __uint_as_float(__byte_perm(lw, en, 0x5066 | (e << 8)));
}


// Four codes from each of the HR streams of a lane, interleaved across streams so
// the HR dependency chains overlap, multiplied into f[r] in dot8's order (FIRST:
// elements 0..3 of a chunk, f = x1 w1 first; else elements 4..7). sb = this lane's
// column of stream 0; lw[r] = the four low bytes.
template <bool FIRST, bool LIVE = false>
__device__ __forceinline__ void hz_half(HzStream (&st)[HR], const unsigned* sb, const HLut* lut, const unsigned (&lw)[HR],
                                        float4 x, float (&f)[HR]) {
#pragma unroll
    for (int r = 0; r < HR; r++) {
        HzStream& t = st[r];
        if (t.cnt < HGS * 8) {
#ifdef HZ2
            if (r & 1) {
                // Backward stream, read LSB-first: hi = low word (consumed first), lo = high word.
                t.lo |= __funnelshift_l(t.n0, 0u, t.cnt);  // n0 >> (32 - cnt), 0 if cnt == 0
                t.hi |= t.n0 << t.cnt;
            } else {
                t.hi |= t.n0 >> t.cnt;
                t.lo |= __funnelshift_r(0u, t.n0, t.cnt);
            }
#else
            t.hi |= t.n0 >> t.cnt;
            t.lo |= __funnelshift_r(0u, t.n0, t.cnt);  // n0 << (32 - cnt), 0 if cnt == 0
#endif
            t.cnt += 32;
#ifdef HZ2
            t.n0 = ldg_s(sb + t.wi);  // sb = stream base
            t.wi += (r & 1) ? -32 : 32;
#else
            const unsigned nx = ldw<LIVE>(sb + (t.wi * (32u * HR) + r * 32u));
            if (HNEXT > 1) {
                t.n0 = t.n1;
                t.n1 = nx;
            } else {
                t.n0 = nx;
            }
            t.wi++;
#endif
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
#ifdef HZ2
            // Backward streams (LSB-first): window = hi rotated right by (lengths before - 1),
            // looked up in the bit-reversed-index table at lut + 256; used starts at 31 (= -1).
            const bool rev = r & 1;
            // (HLB-bit codes and entries of 1 << HSH bytes: the constants are for 8 and 1.)
            const unsigned o = rev ? (h ? __funnelshift_r(st[r].hi, st[r].hi, used[r]) & HMASK : (st[r].hi << HSH) & HMASK)
                                   : (h ? __funnelshift_l(st[r].hi, st[r].hi, used[r]) & HMASK : (st[r].hi >> (32 - HLB - HSH)) & HMASK);
            const unsigned e = *reinterpret_cast<const HLut*>(reinterpret_cast<const char*>(lut) + (rev ? 1 << (HLB + HSH) : 0) + o);
            used[r] = h ? used[r] + e : e + (rev ? 32 - HSH : HLB + HSH);
#else
            const unsigned o = h ? __funnelshift_l(st[r].hi, st[r].hi, used[r]) & 0x1feu : (st[r].hi >> 23) & 0x1feu;
            const unsigned e = *reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(lut) + o);
            used[r] = h ? used[r] + e : e + 9;
#endif
            const float v = hz_val(lw[r], e, h);
            if (!FIRST) f[r] = __fmaf_rn(v, xv[h], f[r]);
            else if (h == 0) e0[r] = e;
            else if (h == 1) f[r] = __fmaf_rn(hz_val(lw[r], e0[r], 0), xv[0], __fmul_rn(v, xv[1]));
            else f[r] = __fmaf_rn(v, xv[h], f[r]);
        }
#pragma unroll
    for (int r = 0; r < HR; r++) {
#ifdef HZ2
        if (r & 1) {
            const unsigned len = (used[r] & 0xff) - (32 - HSH);  // <= 32
            st[r].hi = __funnelshift_rc(st[r].hi, st[r].lo, len);
            st[r].lo = __funnelshift_rc(st[r].lo, 0u, len);
            st[r].cnt -= len;
            continue;
        }
#endif
        const unsigned len = (used[r] & 0xff) - (HLB + HSH);  // <= 32
        st[r].hi = __funnelshift_lc(st[r].lo, st[r].hi, len);
        st[r].lo = __funnelshift_lc(0u, st[r].lo, len);
        st[r].cnt -= len;
    }
}


// Row t of a compressed matrix into ebuf (K bf16 in shared memory), by the whole
// block: start at the nearest group offset (goff) before the row, load the stream
// words up to the row into shared memory (wb), then warp 0 decodes from there,
// skipping < HZ_EVERY groups. Shared memory past ebuf: wb, then the LUT.
// Grid builds: the draft's values, or with LEVELS the levels.
template <bool LEVELS = false>
__device__ void hz_row(const HMat* mp, int K, unsigned t, bf16* ebuf) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int G = __ldg(&mp->N) / HR, S = __ldg(&mp->S), g = t / HR, r = t % HR, kc = K >> 3;
    int s = (int)((long long)g * S / G);
    while (s + 1 < S && hz_g0(s + 1, G, S) <= g) s++;
    while (s > 0 && hz_g0(s, G, S) > g) s--;
    const int g0 = hz_g0(s, G, S), a = max(g / HZ_EVERY * HZ_EVERY, g0);
    const unsigned short* goff = (const unsigned short*)__ldg((const unsigned long long*)&mp->goff);
    const size_t anchor = (size_t)(a / HZ_EVERY) * HR + r;
    unsigned bo = 0;
    if (a != g0) {
#ifdef HZ2
        if (__ldg(mp->off + 2 * s + 1) & (1u << 21)) {
            const size_t rows = (size_t)((G + HZ_EVERY - 1) / HZ_EVERY) * HR;
            const unsigned base = __ldg(goff + 16 * rows + anchor);
            bo = (base & 0x8000u) ? __ldg(goff + 17 * rows + (base & 0x7fffu) * 32 + lane)
                                  : base + __ldg((const unsigned char*)goff + 32 * anchor + lane);
        } else
#endif
        bo = __ldg(goff + 32 * anchor + lane);
    }
    // Stream words of this lane from the one holding bit bo: <= 2 per chunk it owns
    // (+ 1 dummy chunk), + 3.
    const int nwords = (((g - a + 1) * kc + 31) >> 5) * 2 + 5;
    unsigned* wb = (unsigned*)(ebuf + K);
    unsigned short* lut = (unsigned short*)(wb + 32 * (((HZ_EVERY * kc + 31) >> 5) * 2 + 5));
#ifdef HZ2
    {
        const unsigned* stream = (const unsigned*)__ldg((const unsigned long long*)&mp->stream);
        unsigned i0[HR];
        const unsigned hs = hz2_start((const unsigned*)__ldg((const unsigned long long*)&mp->off), s, lane, i0);
        const unsigned height = r < 2 ? hs & 0xffffu : hs >> 16;
        const int st = (r & 1) ? -32 : 32;
        const unsigned c0 = (r == 0 ? i0[0] : r == 1 ? i0[1] : r == 2 ? i0[2] : i0[3]) + (int)(bo >> 5) * st;
        for (int i = w; i < nwords; i += WPB) {
            // nwords is a worst-case estimate, potentially much larger than the region.
            const unsigned v = (bo >> 5) + i < height ? __ldg(stream + c0 + i * st) : 0u;
            wb[i * 32 + lane] = (r & 1) ? __brev(v) : v;
        }
    }
#else
    const unsigned* col = (const unsigned*)__ldg((const unsigned long long*)&mp->stream) +
                          __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->off) + s) + (bo >> 5) * (32u * HR) + r * 32 + lane;
    for (int i = w; i < nwords; i += WPB) wb[i * 32 + lane] = __ldg(col + i * (32u * HR));
#endif
    if (threadIdx.x < 1 << (HLB - 1)) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->lut) + threadIdx.x);
    __syncthreads();
    if (w != 0) return;
    // Bit-aligned view: word j of the stream from bit bo.
    const unsigned sh = bo & 31;
    auto word = [&](int j) { return __funnelshift_l(wb[(j + 1) * 32 + lane], wb[j * 32 + lane], sh); };
    unsigned hi = word(0), lw = word(1);
    int cnt = 64, j = 2;
    auto four = [&](unsigned (&en)[4]) {
        if (cnt < 32) {
            const unsigned n = word(j++);
            hi |= n >> cnt;
            lw |= __funnelshift_r(0u, n, cnt);
            cnt += 32;
        }
        unsigned used = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            en[h] = lut[hi >> (32 - HLB)];
            hi = __funnelshift_l(lw, hi, en[h]);
            lw = __funnelshift_l(0u, lw, en[h]);
            used += en[h];
        }
        cnt -= used & 0xff;
    };
    unsigned ea[4], eb[4];
    // Skip this lane's chunks j in [from, g * kc), j % 32 == lane (2 x four each); a slice's
    // streams start at its first 32-chunk window, with dummy chunks before g0 * kc.
    const int from = a == g0 ? (g0 * kc) & ~31 : a * kc;
    for (int i = (((g * kc + 31 - lane) >> 5) - ((from + 31 - lane) >> 5)) * 2; i > 0; i--) four(ea);
#ifdef BSPLIT
    const unsigned char* lo = (const unsigned char*)__ldg((const unsigned long long*)&mp->lo);
#if defined(BS) && BS > 3
    const unsigned char* ext = (const unsigned char*)__ldg((const unsigned long long*)&mp->ext);
#endif
    const unsigned char* lob = lo + LO_AT((size_t)t * K);
#else
    const unsigned char* lob = (const unsigned char*)__ldg((const unsigned long long*)&mp->lo) + (size_t)t * K;
#endif
#ifdef BG
    const float unit = __uint_as_float((unsigned)__ldg((const unsigned char*)__ldg((const unsigned long long*)&mp->step) + t) << 23);
#endif
    for (int c = (lane - ((g * kc) & 31)) & 31; c < kc; c += 32) {
#ifdef BG
        const LowC lc = low_ld(lob + LO_AT((size_t)c * 8));
        four(ea);
        four(eb);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const unsigned b = bg_level((i < 4 ? ea[i & 3] : eb[i & 3]) >> 8 & 0x7fu, i < 4 ? low_w0(lc) : low_w1(lc), i & 3);
            ebuf[c * 8 + i] = LEVELS ? (bf16)b : f2bf(((float)((int)b - BG_HALF) + 0.5f) * unit);
        }
#else
#ifdef BS
        const LowC lc = low_ld(lob + LO_AT((size_t)c * 8) LOW_PASS);
        const uint2 l = make_uint2(low_w0(lc), low_w1(lc));
#else
        const uint2 l = __ldg(reinterpret_cast<const uint2*>(lob) + c);
#endif
        four(ea);
        four(eb);
        reinterpret_cast<uint4*>(ebuf)[c] = make_uint4(hz_pair(l.x, ea[0], ea[1], 0), hz_pair(l.x, ea[2], ea[3], 1),
                                                       hz_pair(l.y, eb[0], eb[1], 0), hz_pair(l.y, eb[2], eb[3], 1));
#endif
    }
}

#define XCH 2  // 16-byte chunks of x per thread: K <= NT * 8 * XCH = 4096 (else stage_wide)

#ifdef SW
// The RMS / EMBED / SANDWICH input stage for K > NT * 8 * XCH (Muse Glimmer: hidden 6656),
// without the row in registers: every pass recomputes a position's value from its sources
// (L2 / shared memory). Same arithmetic as stage_x's; K-wide norms have one group.
template <int IN, bool ALL>
__device__ __noinline__ void stage_wide(const Op& op, float* xs, float* red, int tk) {
    const int K = op.K, t = threadIdx.x, Kt = op.i0 ? op.i0 : K;
    const float eps = op.f0;
    const bool rw = op.i1 & 1;
    const bf16* x;
    bool smem = false;  // x is the Huffman-decoded embedding row in shared memory
    if (IN == IN_EMBED) {
        const unsigned tok = __ldcg((const unsigned*)op.p[0] + tk);
#ifdef HZ
#ifdef SPEC
        bf16* ebuf = (bf16*)(xs + (SPEC_T - tk) * (K >> 1));
#else
        bf16* ebuf = (bf16*)(xs + K);
#endif
        hz_row((const HMat*)op.x, K, tok, ebuf);
        __syncthreads();
        x = ebuf;
        smem = true;
#else
        x = (const bf16*)op.x + (size_t)tok * K;
#endif
    } else {
        x = TOKP(const bf16*, op.x, tk);
    }
    const bf16* hres = IN == IN_SANDWICH ? TOKP(const bf16*, op.s[0], tk) : nullptr;
    const float* w2 = (const float*)op.s[2];
    float inv2 = 0.0f, inve = 0.0f;
    if (IN == IN_SANDWICH || (IN == IN_EMBED && (op.i1 & 2))) {
        float ss = 0.0f;
        for (int i = t; i < K; i += NT) {
            const float f = smem ? bf2f(x[i]) : ldf(x + i);
            ss += f * f;
        }
        const float iv = rsqrtf(block_sum(ss, red) / (float)Kt + (IN == IN_SANDWICH && op.f2 != 0.0f ? op.f2 : eps));
        if (IN == IN_SANDWICH) inv2 = iv;
        else inve = iv;
    }
    // The value to be normed: the sandwich sum / the (normed, scaled) embedding row.
    auto val = [&](int i) -> float {
        float f = smem ? bf2f(x[i]) : ldf(x + i);
        if (IN == IN_SANDWICH) {
            const float n = rw ? bfr(bfr(f * inv2) * w2[i]) : bfr(f * inv2 * w2[i]);
            f = bfr(ldf(hres + i) + n);
            if (op.f1 != 0.0f) f = bfr(f * op.f1);  // Gemma 4 layer_scalar
        }
        if (IN == IN_EMBED) {
            if (op.i1 & 2) f = bfr(f * inve);
            if (op.f1 != 0.0f) f = bfr(f * op.f1);
        }
        return f;
    };
    bf16* out = IN == IN_SANDWICH ? TOKP(bf16*, op.s[1], tk) : IN == IN_EMBED ? TOKP(bf16*, op.p[1], tk) : nullptr;
    float ss = 0.0f;
    for (int i = t; i < K; i += NT) {
        const float v = val(i);
        ss += v * v;
        if (IN != IN_RMS && (ALL || blockIdx.x == 0)) out[i] = f2bf(v);
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)Kt + eps);
    const float* w1 = (const float*)op.p[2];
    for (int i = t; i < K; i += NT) {
        const float v = val(i);
        const float n = !w1 ? v : rw ? bfr(bfr(v * inv) * w1[i]) : bfr(v * inv * w1[i]);
        if (PACKED(IN)) ((bf16*)xs)[i] = f2bf(n);
        else xs[i] = n;
    }
    __syncthreads();
}
#endif

// Stage the GEMV input into shared memory as f32. All loads are 16-byte vectors
// issued up front: this runs right after a grid barrier, on the critical path.
// ALL: every block writes the side outputs (prefill: one block per token), not just block 0.
// tk (verify builds): the token; its inputs are op.ts bytes past token 0's (the embedding
// row's id: tk ints past p0), and xs is its slot of SPEC_T packed slots of K bf16.
template <int IN, bool ALL = false>
__device__ void stage_x(const Op& op, float* xs, float* red, int tk = 0) {
    const int K = op.K, kc = K >> 3, t = threadIdx.x;
    const float eps = op.f0;
    const uint4* x = IN == IN_EMBED ? (const uint4*)op.x : TOKP(const uint4*, op.x, tk);
#ifdef Q4
    if (IN == IN_HCMIX) {
        // Hyper-connection input mix: x = raw mix logits u [i0 streams][K], s0 = normed streams;
        // xs = bf16(sum_s bf16(bf16(sigmoid(u_s)) * xn_s) * f1); block 0 also stores it to s1.
        const bf16* u = TOKP(const bf16*, op.x, tk);
        const bf16* xn = TOKP(const bf16*, op.s[0], tk);
        bf16* mo = op.s[1] ? TOKP(bf16*, op.s[1], tk) : nullptr;
        for (int i = t; i < K; i += NT) {
            float a = 0.0f;
            for (int j = 0; j < op.i0; j++) a += bfr(bfr(sigm(ldf(u + (size_t)j * K + i))) * ldf(xn + (size_t)j * K + i));
            const float m = bfr(a * op.f1);
            if (PACKED(IN)) ((bf16*)xs)[i] = f2bf(m);  // verify builds
            else xs[i] = m;
            if (mo && (ALL || blockIdx.x == 0)) mo[i] = f2bf(m);
        }
        __syncthreads();
        return;
    }
    if (IN == IN_HCUP) {  // xs = bf16(silu(bf16(x * f1)))
        for (int i = t; i < K; i += NT) {
            const float v = bfr(silu(bfr(ldf(TOKP(const bf16*, op.x, tk) + i) * op.f1)));
            if (PACKED(IN)) ((bf16*)xs)[i] = f2bf(v);  // verify builds
            else xs[i] = v;
        }
        __syncthreads();
        return;
    }
#endif
    if (IN == IN_PLAIN || IN == IN_SWIGLU || IN == IN_GEGLU || IS_RELU2(IN)) {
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
#ifdef DORY
                    if (IN == IN_PLAIN && op.p[2])  // the loop adapter's gate
#pragma unroll
                        for (int e = 0; e < 8; e++) f[e] = bfr(f[e] * ((const float*)op.p[2])[c * 8 + e]);
                    if (IS_RELU2(IN))
#pragma unroll
                        for (int e = 0; e < 8; e++) f[e] = f[e] > 0.0f ? bfr(f[e] * f[e]) : 0.0f;
#endif
                    if constexpr (PACKED(IN) && (IN == IN_PLAIN || IS_RELU2(IN))) {  // verify builds, Dory
                        put8<true>(xs, c, f);
                    } else if constexpr (PACKED(IN)) {  // bf16-exact values, kept packed: half the smem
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
#ifdef SW
    if ((IN == IN_RMS || IN == IN_EMBED || IN == IN_SANDWICH) && kc > NT * XCH) {
        stage_wide<IN, ALL>(op, xs, red, tk);
        return;
    }
#endif
    // RMS / EMBED / GATED / SANDWICH: K <= NT * 8 * XCH, all loads up front.
    uint4 a[XCH], b[XCH];
#ifdef HZ
    const bool ehz = true;
#else
    const bool ehz = false;
#endif
    if (IN == IN_EMBED) {
        const unsigned tok = __ldcg((const unsigned*)op.p[0] + tk);
        if (ehz) {
            // The row is decoded into shared memory past xs (the host sizes it).
#ifdef SPEC
            bf16* ebuf = (bf16*)(xs + (SPEC_T - tk) * (K >> 1));
#else
            bf16* ebuf = (bf16*)(xs + K);
#endif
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
            if (IN == IN_GATED) b[j] = __ldcg(TOKP(const uint4*, op.p[0], tk) + c);
            if (IN == IN_SANDWICH) b[j] = __ldcg(TOKP(const uint4*, op.s[0], tk) + c);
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
        const float inv = rsqrtf(block_sum(ss, red) / (float)(op.i0 ? op.i0 : K) + (op.f2 != 0.0f ? op.f2 : eps));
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
                if (ALL || blockIdx.x == 0) TOKP(uint4*, op.s[1], tk)[c] = a[j];
            }
        }
    }
#ifdef SW
    if (IN == IN_EMBED && (op.i1 & 2)) {
        // Muse Glimmer: the embedding row through a weightless RMSNorm, bf16(x * inv) (eps f0).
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
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            if (t + j * NT < kc) {
                float f[8];
                unpack8(a[j], f);
                unsigned u[4];
#pragma unroll
                for (int e = 0; e < 8; e += 2) u[e / 2] = (unsigned)f2bf(f[e] * inv) | (unsigned)f2bf(f[e + 1] * inv) << 16;
                a[j] = make_uint4(u[0], u[1], u[2], u[3]);
            }
        }
    }
#endif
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
    if (IN == IN_EMBED && (ALL || blockIdx.x == 0))  // the embedding row also seeds the residual stream
#pragma unroll
        for (int j = 0; j < XCH; j++)
            if (t + j * NT < kc) TOKP(uint4*, op.p[1], tk)[t + j * NT] = a[j];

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
                    put8<PACKED(IN)>(xs, c, f);
                    continue;
                }
#endif
                const float iv = ng > 1 ? g_inv[min(c / ((op.i0 ? op.i0 : K) / 8 / ng), ng - 1)] : inv;
                float v[8];
#pragma unroll
                for (int e = 0; e < 8; e++) v[e] = rw ? bfr(bfr(f[e] * iv) * w1[c * 8 + e]) : bfr(f[e] * iv * w1[c * 8 + e]);
#ifdef DORY
                if (op.s[1]) {  // the pass's shift; the row also goes to s2 (the adapter adds to it)
#pragma unroll
                    for (int e = 0; e < 8; e++) v[e] = bfr(f[e] * iv * w1[c * 8 + e] + ((const float*)op.s[1])[c * 8 + e]);
                    if (ALL || blockIdx.x == 0) put8<true>(TOKP(float*, op.s[2], tk), c, v);
                }
#endif
                put8<PACKED(IN)>(xs, c, v);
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
            if (c < kc) {
                float v[8];
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    int i = c * 8 + e;
#ifdef Q4  // transformers: bf16(bf16(w * bf16(norm)) * sigmoid(z))
                    v[e] = bfr(bfr(bfr(f[e] * inv) * w[i & 127]) * sigm(z[e]));
#else
                    v[e] = bfr(bfr(f[e] * inv) * w[i & 127] * silu(z[e]));
#endif
                }
                put8<PACKED(IN)>(xs, c, v);
            }
        }
    }
    __syncthreads();
}

// One finished row: bf16 out (+ f32 bias p6), residual add, or logit (tracking this warp's argmax).
template <int OUT>
__device__ __forceinline__ void store_row(const Op& op, int row, float a, float& best, int& bi, int tk = 0) {
    if (OUT == OUT_LOGITS) {
        float l = bfr(a);
#ifdef SW
        if (op.f3 != 0.0f) l = bfr(l * op.f3);  // Muse Glimmer output_multiplier
        if (op.i4) l = bfr(bfr(tanhf(bfr(l / (float)op.i4))) * (float)op.i4);  // final logit softcap
#endif
        if ((threadIdx.x & 31) == 0) TOKP(float*, op.y, tk)[row] = l;
        if (l > best || (l == best && row < bi)) { best = l; bi = row; }
    } else if ((threadIdx.x & 31) == 0) {
        bf16* y = TOKP(bf16*, op.y, tk);
        if (OUT == OUT_BF16) {
            const float* bias = (const float*)op.p[6];
            y[row] = f2bf(bias ? a + __ldg(bias + row) : a);
        }
#ifdef DORY
        else if (op.p[6]) y[row] = f2bf(ldf(y + row) + a * __ldg((const float*)op.p[6] + row));
#endif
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
// Verify builds (tk = token): every token has its own counters and partials, SPLIT_PART
// floats apart.
#define SPLIT_PART (SPLIT_GMAX * (1 + SPLIT_CMAX * HR))
#ifdef SPEC
#define SPLIT_TK , int tk
#else
#define SPLIT_TK
#define tk 0
#endif
template <int OUT>
__device__ SPLIT_ROWS_ATTR void split_rows(const Op& op, int g, int s, int nu, const float (&a)[HR], float& best, int& bi SPLIT_TK) {
    const int S = op.sp, V = op.N / HR * nu;
    const int s0 = sp_slice(g * nu, V, S), s1 = sp_slice(g * nu + nu - 1, V, S);
    if (s0 == s1) {
#pragma unroll
        for (int r = 0; r < HR; r++) store_row<OUT>(op, g * HR + r, a[r], best, bi, tk);
        return;
    }
    float* part = op.part + (size_t)tk * SPLIT_PART;
    unsigned* cnt = (unsigned*)part;
    float* pp = part + SPLIT_GMAX + (size_t)g * SPLIT_CMAX * HR;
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
        store_row<OUT>(op, g * HR + r, t, best, bi, tk);
    }
    if ((threadIdx.x & 31) == 0) cnt[g] = 0;
}
#ifndef SPEC
#undef tk
#endif

// Per-block argmax partial: p3 = values, p4 = indices; the last block reduces.
// tk (verify builds): the token; partials and counter op.ts bytes apart, tok and pos tk ints.
__device__ void logits_tail(const Op& op, float best, int bi, int tk = 0) {
    const int lane = threadIdx.x & 31;
    __shared__ float sv[WPB];
    __shared__ int si[WPB];
    int w = threadIdx.x >> 5;
    if (lane == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < WPB; k++)
            if (sv[k] > best || (sv[k] == best && si[k] < bi)) { best = sv[k]; bi = si[k]; }
        float* pv = TOKP(float*, op.p[3], tk);
        int* pi = TOKP(int*, op.p[4], tk);
        pv[blockIdx.x] = best;
        pi[blockIdx.x] = bi;
        // The last block to finish reduces the partials: p5 = counter, p0 = tok, p1 = pos.
        __threadfence();
        unsigned* cnt = TOKP(unsigned*, op.p[5], tk);
        if (atomicAdd(cnt, 1u) == gridDim.x - 1) {
            __threadfence();
            for (int k = 0; k < gridDim.x; k++) {
                float v = __ldcg(pv + k);
                int i = __ldcg(pi + k);
                if (v > best || (v == best && i < bi)) { best = v; bi = i; }
            }
            ((unsigned*)op.p[0])[tk] = (unsigned)bi;
            ((int*)op.p[1])[tk] += 1;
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

#if defined(HZ2) && !defined(HZ2_LOCAL_LUT)
// All GEMV specializations use the same block scratch. The grid barrier
// separates ops, and stage_x publishes the next LUT before use.
__shared__ __align__(16) HLut hz2_lut[2 << HLB];
#endif
#if !defined(HZ2) && !defined(BG)
__shared__ __align__(16) unsigned short hz1_lut[256];
#endif

// Huffman-coded weights: slices from the work queue (the first one per warp is static).
template <int IN, int OUT>
__device__ void gemv_hz(const Op& op, float* xs, float* red, unsigned* cnt) {
#ifdef HZ2
#ifdef HZ2_LOCAL_LUT
    __shared__ __align__(16) HLut lut[2 << HLB];
#else
    HLut* const lut = hz2_lut;
#endif
#else
    unsigned short* const lut = hz1_lut;
#endif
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
#if defined(BS) && BS > 3
    const unsigned char* ext = (const unsigned char*)__ldg((const unsigned long long*)&mp->ext);
#endif
#ifdef BG
    const unsigned char* step = (const unsigned char*)__ldg((const unsigned long long*)&mp->step);
    {
        const uint2 v = __ldg((const uint2*)__ldg((const unsigned long long*)&mp->lut) + threadIdx.x);
        reinterpret_cast<uint4*>(lut)[threadIdx.x] = make_uint4(bg_entry(v.x & 0xffffu), bg_entry(v.x >> 16), bg_entry(v.y & 0xffffu), bg_entry(v.y >> 16));
    }
#elif defined(HZ2)
    if (threadIdx.x < 256) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->lut) + threadIdx.x);
#else
    if (threadIdx.x < 128) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->lut) + threadIdx.x);
#endif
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
#ifdef HZ2
        const unsigned* sb = stream;
        HzStream st[HR];
        {
            unsigned i0[HR];
            hz2_start(off, s, lane, i0);
            hz2_init<0>(st[0], stream, i0[0]);
            hz2_init<1>(st[1], stream, i0[1]);
            hz2_init<2>(st[2], stream, i0[2]);
            hz2_init<3>(st[3], stream, i0[3]);
        }
#else
        const unsigned* sb = stream + __ldg(off + s) + lane;
        HzStream st[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) hz_init(st[r], sb + r * 32);
#endif
#ifdef HZ_ANYK  // any K % 8 == 0, K >= 256 (hgemv.rs); a separate build: it costs registers
        // The slice's chunks j = g * kc + p, g in [g0, g1), in windows of 32 (lane = j % 32)
        // from j0 = g0 * kc rounded down; lanes < skip decode dummy chunks in the first
        // window (contribution masked). Lane cursor (lg, lp) = group and in-row chunk of j.
        const int g0 = hz_g0(s, G, S), g1 = hz_g0(s + 1, G, S);
        int skip = (g0 * kc) & 31;
        const int nwin = ((g1 - g0) * kc + skip + 31) >> 5;
        int lg = g0, lp = lane - skip;  // kc >= 32
        if (lp < 0) { lp += kc; lg--; }
        LowC lb[HR];  // low bytes one window ahead
        {
            const unsigned char* pb = lo + LO_AT((size_t)lg * HR * K + lp * 8);
#pragma unroll
            for (int r = 0; r < HR; r++)
                if (nwin > 0) lb[r] = low_ld(pb + LO_AT((unsigned)r * K) LOW_PASS);
        }
        float acc[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) acc[r] = 0.0f;
        int rem = kc + skip, row = g0 * HR;  // chunks of the current row from the window start (warp-uniform)
        for (int w = 0; w < nwin; w++) {
            int np = lp + 32, ng = lg;
            if (np >= kc) { np -= kc; ng++; }
            LowC cl[HR];
            const unsigned char* pb = lo + LO_AT((size_t)ng * HR * K + np * 8);
#pragma unroll
            for (int r = 0; r < HR; r++) {
                cl[r] = lb[r];
                if (ng < g1) lb[r] = low_ld(pb + LO_AT((unsigned)r * K) LOW_PASS);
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
            for (int r = 0; r < HR; r++) lw[r] = low_w0(cl[r]);
            hz_half<true>(st, sb, lut, lw, xa, f);
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = low_w1(cl[r]);
            hz_half<false>(st, sb, lut, lw, xb, f);
#ifdef BG
            const float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
            for (int r = 0; r < HR; r++) f[r] = __fmaf_rn(-BG_MID, sx, f[r]);
#endif
            if (rem <= 32) {
                // Rows end inside this window: lanes < rem still hold their chunk.
                const bool mine = lane < rem;
#pragma unroll
                for (int r = 0; r < HR; r++) {
                    store_row<OUT>(op, row + r, ROW_SCALE(warp_sum(mine ? acc[r] + f[r] : acc[r]), row + r), best, bi);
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
        // Low bytes one chunk ahead; cursor (pb, pu) = next chunk to load.
        int u = v0 - g0 * nu, pu = u;
        const unsigned char* pb = lo + LO_AT((size_t)g0 * HR * K + lane * 8);
        LowC lb[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) lb[r] = low_ld(pb + LO_AT((unsigned)r * K + (unsigned)pu * 256u) LOW_PASS);
        if (++pu == nu) { pu = 0; pb += LO_AT((size_t)HR * K); }
        float acc[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) acc[r] = 0.0f;
        int row = g0 * HR;
        for (int it = 0; it < total; it++) {
            LowC cl[HR];
#pragma unroll
            for (int r = 0; r < HR; r++) {
                cl[r] = lb[r];
                if (it + 1 < total) lb[r] = low_ld(pb + LO_AT((unsigned)r * K + (unsigned)pu * 256u) LOW_PASS);
            }
            if (++pu == nu) { pu = 0; pb += LO_AT((size_t)HR * K); }
            float4 xa, xb;
            load_x8<PACKED(IN)>(xs, lane + 32 * u, xa, xb);
            unsigned lw[HR];
            float f[HR];
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = low_w0(cl[r]);
            hz_half<true>(st, sb, lut, lw, xa, f);
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = low_w1(cl[r]);
            hz_half<false>(st, sb, lut, lw, xb, f);
#ifdef BG
            const float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
#pragma unroll
            for (int r = 0; r < HR; r++) f[r] = __fmaf_rn(-BG_MID, sx, f[r]);
#endif
#pragma unroll
            for (int r = 0; r < HR; r++) acc[r] += f[r];
            if (op.sp) {
                if (++u == nu || it + 1 == total) {
                    float a[HR];
#pragma unroll
                    for (int r = 0; r < HR; r++) a[r] = ROW_SCALE(warp_sum(acc[r]), row + r), acc[r] = 0.0f;
                    split_rows<OUT>(op, row / HR, s, nu, a, best, bi);
                    if (u == nu) u = 0, row += HR;
                }
            } else if (++u == nu) {
                u = 0;
#pragma unroll
                for (int r = 0; r < HR; r++) {
                    store_row<OUT>(op, row + r, ROW_SCALE(warp_sum(acc[r]), row + r), best, bi);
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

#ifdef SPEC
// ---------------------------------------------------------------------------
// Verify builds: every GEMV runs SPEC_T tokens. The weights are read (and decoded) once;
// each token's sums take exactly the decode GEMVs' order, so its results are bit-identical
// to a decode step. Inputs are staged as packed bf16, token t at xs + t * K / 2; outputs
// and per-token inputs are op.ts bytes apart (TOKP). Split-K (op.sp): Huffman builds only.
// ---------------------------------------------------------------------------
// Token t's staged input: shared memory, or with XG (op.xg) for t >= op.xg_t this block's
// slot in global memory (written and read by this block only, after __syncthreads).
template <bool XG>
__device__ __forceinline__ float* xtok(const Op& op, float* xs, int t) {
    if (!XG || t < op.xg_t) return xs + t * (op.K >> 1);
#ifdef DF8
    return (float*)((const bf16*)op.x + (size_t)t * op.K);
#endif
    return (float*)((char*)op.xg + ((size_t)blockIdx.x * (SPEC_T - op.xg_t) + (t - op.xg_t)) * (size_t)op.K * 2);
}

// All SPEC_T tokens' inputs: loads issued together, one reduction pass for all RMSNorms
// (each token's sum in block_sum's order). Other modes: stage_x token by token.
// XG (IN_PLAIN / IN_SWIGLU only): some tokens staged in global memory (xtok).
template <int IN, bool XG = false>
__device__ __forceinline__ void stage_all(const Op& op, float* xs, float* red) {
    static_assert(!XG || IN == IN_PLAIN || IN == IN_SWIGLU || IS_RELU2(IN), "global staging: IN_PLAIN / IN_SWIGLU / IN_RELU2 only");
    const int K = op.K, kc = K >> 3, t = threadIdx.x, xst = K >> 1;
    const bool batched = IN == IN_PLAIN || IN == IN_SWIGLU || IS_RELU2(IN) || IN == IN_GATED || (IN == IN_RMS && (op.i1 >> 8) <= 1 && kc <= NT * XCH);
    if (!batched) {
#pragma unroll 1
        for (int tk = 0; tk < SPEC_T; tk++) stage_x<IN>(op, xs + tk * xst, red, tk);
        return;
    }
    if (IN == IN_PLAIN || IN == IN_SWIGLU || IS_RELU2(IN)) {
        for (int c = t; c < kc; c += NT) {
            uint4 a[SPEC_T], b[SPEC_T];
#pragma unroll
            for (int tk = 0; tk < SPEC_T; tk++) {
#ifdef DF8  // the rows of x are K values apart; what is not staged is read from there (xtok)
                a[tk] = !XG || tk < op.xg_t ? __ldcg((const uint4*)op.x + (size_t)tk * kc + c) : make_uint4(0, 0, 0, 0);
                continue;
#endif
                const uint4* x = TOKP(const uint4*, op.x, tk);
                a[tk] = __ldcg(x + c);
                if (IN == IN_SWIGLU) b[tk] = __ldcg(x + kc + c);
            }
#pragma unroll
            for (int tk = 0; tk < SPEC_T; tk++) {
#ifdef DF8
                if (XG && tk >= op.xg_t) continue;
#endif
                float f[8], u[8];
                unpack8(a[tk], f);
                if (IN == IN_SWIGLU) {
                    unpack8(b[tk], u);
#pragma unroll
                    for (int e = 0; e < 8; e++) f[e] = bfr(bfr(silu(f[e])) * u[e]);
                }
#ifdef DORY  // as stage_x
                if (IN == IN_PLAIN && op.p[2])
#pragma unroll
                    for (int e = 0; e < 8; e++) f[e] = bfr(f[e] * ((const float*)op.p[2])[c * 8 + e]);
                if (IS_RELU2(IN))
#pragma unroll
                    for (int e = 0; e < 8; e++) f[e] = f[e] > 0.0f ? bfr(f[e] * f[e]) : 0.0f;
#endif
                put8<true>(xtok<XG>(op, xs, tk), c, f);
            }
        }
        __syncthreads();
        return;
    }
    // RMS / GATED: K <= NT * 8 * XCH. Few live registers (2 blocks per SM): GATED token by
    // token; RMS stages the raw rows, reduces every token's sum (block_sum's order), then
    // normalizes the staged values in place.
    const float eps = op.f0;
    if (IN == IN_GATED) {
        const float* w = (const float*)op.p[1];
#pragma unroll 1
        for (int tk = 0; tk < SPEC_T; tk++)
#pragma unroll
            for (int j = 0; j < XCH; j++) {
                const int c = t + j * NT;
                float f[8], z[8], ss = 0.0f;
                if (c < kc) {
                    unpack8(__ldcg(TOKP(const uint4*, op.x, tk) + c), f);
                    unpack8(__ldcg(TOKP(const uint4*, op.p[0], tk) + c), z);
#pragma unroll
                    for (int e = 0; e < 8; e++) ss += f[e] * f[e];
                }
#pragma unroll
                for (int m = 8; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
                const float inv = rsqrtf(ss / 128.0f + eps);
                if (c < kc) {
                    float v[8];
#pragma unroll
                    for (int e = 0; e < 8; e++)
#ifdef Q4  // as stage_x
                        v[e] = bfr(bfr(bfr(f[e] * inv) * w[(c * 8 + e) & 127]) * sigm(z[e]));
#else
                        v[e] = bfr(bfr(f[e] * inv) * w[(c * 8 + e) & 127] * silu(z[e]));
#endif
                    put8<true>(xs + tk * xst, c, v);
                }
            }
        __syncthreads();
        return;
    }
    static_assert(SPEC_T * WPB <= 64, "red holds max(32, SPEC_T * WPB) floats");
    const int lane = t & 31, w = t >> 5;
    float ss[SPEC_T];
#pragma unroll
    for (int tk = 0; tk < SPEC_T; tk++) {
        ss[tk] = 0.0f;
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            const int c = t + j * NT;
            if (c < kc) {
                const uint4 v = __ldcg(TOKP(const uint4*, op.x, tk) + c);
                reinterpret_cast<uint4*>(xs + tk * xst)[c] = v;  // raw bf16, normalized below
                float f[8];
                unpack8(v, f);
#pragma unroll
                for (int e = 0; e < 8; e++) ss[tk] += f[e] * f[e];
            }
        }
    }
#pragma unroll
    for (int tk = 0; tk < SPEC_T; tk++) ss[tk] = warp_sum(ss[tk]);
    __syncthreads();
    if (lane == 0)
#pragma unroll
        for (int tk = 0; tk < SPEC_T; tk++) red[tk * WPB + w] = ss[tk];
    __syncthreads();
    const float* w1 = (const float*)op.p[2];
    const bool rw = op.i1 & 1;
#pragma unroll 1
    for (int tk = 0; tk < SPEC_T; tk++) {
        const float inv = rsqrtf(warp_sum(lane < WPB ? red[tk * WPB + lane] : 0.0f) / (float)(op.i0 ? op.i0 : K) + eps);
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            const int c = t + j * NT;
            if (c < kc) {
                float f[8], v[8];
                unpack8(reinterpret_cast<const uint4*>(xs + tk * xst)[c], f);
#pragma unroll
                for (int e = 0; e < 8; e++) v[e] = rw ? bfr(bfr(f[e] * inv) * w1[c * 8 + e]) : bfr(f[e] * inv * w1[c * 8 + e]);
#ifdef DORY  // as stage_x
                if (op.s[1]) {
#pragma unroll
                    for (int e = 0; e < 8; e++) v[e] = bfr(f[e] * inv * w1[c * 8 + e] + ((const float*)op.s[1])[c * 8 + e]);
                    if (blockIdx.x == 0) put8<true>(TOKP(float*, op.s[2], tk), c, v);
                }
#endif
                put8<true>(xs + tk * xst, c, v);
            }
        }
    }
    __syncthreads();
}

template <int OUT>
__device__ __forceinline__ void tail_all(const Op& op, const float (&best)[SPEC_T], const int (&bi)[SPEC_T]) {
    if (OUT == OUT_LOGITS)
#pragma unroll
        for (int t = 0; t < SPEC_T; t++) {
            logits_tail(op, best[t], bi[t], t);
            __syncthreads();  // thread 0 has read the block's partials (shared) before the next token's
        }
}

template <int IN, int OUT, bool XG = false>
__device__ void gemv_op_t(const Op& op, float* xs, float* red, unsigned* cnt) {
    stage_all<IN, XG>(op, xs, red);
    const int N = op.N, K = op.K, kc = K >> 3, lane = threadIdx.x & 31;
    const int nw = gridDim.x * WPB;
    float best[SPEC_T];
    int bi[SPEC_T];
#pragma unroll
    for (int t = 0; t < SPEC_T; t++) best[t] = -INFINITY, bi[t] = 0x7fffffff;
    for (int base = first_row(); base < N;) {
        unsigned nx = 0;
        if (lane == 0) nx = atomicAdd(cnt, 1u);
        const uint4* wr[ROWS];
        float acc[SPEC_T][ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) wr[r] = reinterpret_cast<const uint4*>(op.W + (size_t)min(base + r, N - 1) * K);
#pragma unroll
        for (int t = 0; t < SPEC_T; t++)
#pragma unroll
            for (int r = 0; r < ROWS; r++) acc[t][r] = 0.0f;
        for (int c0 = (lane - (op.i2 ? 0 : ((base >> 2) * kc) & 31)) & 31; c0 < kc; c0 += 32 * SPEC_UNROLL) {
            uint4 v[SPEC_UNROLL][ROWS];
#pragma unroll
            for (int u = 0; u < SPEC_UNROLL; u++) {
                int c = c0 + u * 32;
#pragma unroll
                for (int r = 0; r < ROWS; r++)
                    if (c < kc) v[u][r] = __ldg(wr[r] + c);
            }
#pragma unroll
            for (int u = 0; u < SPEC_UNROLL; u++) {
                int c = c0 + u * 32;
                if (c < kc) {
#pragma unroll
                    for (int t = 0; t < SPEC_T; t++) {
                        float4 xv[2];
                        load_x8<true>(xtok<XG>(op, xs, t), c, xv[0], xv[1]);
                        const float* xp = reinterpret_cast<const float*>(xv);
#pragma unroll
                        for (int r = 0; r < ROWS; r++) acc[t][r] += dot8(v[u][r], xp);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < SPEC_T; t++)
#pragma unroll
            for (int r = 0; r < ROWS; r++)
                if (base + r < N) store_row<OUT>(op, base + r, warp_sum(acc[t][r]), best[t], bi[t], t);
        base = (__shfl_sync(0xffffffffu, nx, 0) + nw) * ROWS;
    }
    tail_all<OUT>(op, best, bi);
}

#ifdef SPLIT
// gemv_split for SPEC_T tokens (the _sp builds: BF16 on wide GPUs, sums in split-K order).
template <int IN, int OUT, bool XG = false>
__device__ void gemv_split_t(const Op& op, float* xs, float* red, unsigned* cnt) {
    stage_all<IN, XG>(op, xs, red);
    const int N = op.N, K = op.K, lane = threadIdx.x & 31, nw = gridDim.x * WPB;
    float best[SPEC_T];
    int bi[SPEC_T];
#pragma unroll
    for (int t = 0; t < SPEC_T; t++) best[t] = -INFINITY, bi[t] = 0x7fffffff;
    const int nu = K >> 8, S = op.sp, V = N / HR * nu;
    for (int g = blockIdx.x * WPB + (threadIdx.x >> 5); g < N / HR; g += nw) {
        int nb = S ? sp_v0(sp_slice(g * nu, V, S) + 1, V, S) - g * nu : nu;
        bool first = true;
        float acc[SPEC_T][HR], tot[SPEC_T][HR];
#pragma unroll
        for (int t = 0; t < SPEC_T; t++)
#pragma unroll
            for (int r = 0; r < HR; r++) acc[t][r] = 0.0f, tot[t][r] = 0.0f;
        const uint4* wp = reinterpret_cast<const uint4*>(op.W + (size_t)g * HR * K) + lane;
        for (int u = 0; u < nu; u++) {
            const int c = lane + 32 * u;
            uint4 w[HR];
#pragma unroll
            for (int r = 0; r < HR; r++) w[r] = __ldg(wp + r * (K >> 3) + 32 * u);
#pragma unroll
            for (int t = 0; t < SPEC_T; t++) {
                float4 xv[2];
                load_x8<true>(xtok<XG>(op, xs, t), c, xv[0], xv[1]);
                const float* xp = reinterpret_cast<const float*>(xv);
#pragma unroll
                for (int r = 0; r < HR; r++) acc[t][r] += dot8(w[r], xp);
            }
            if (u + 1 == nb || u + 1 == nu) {
#pragma unroll
                for (int t = 0; t < SPEC_T; t++)
#pragma unroll
                    for (int r = 0; r < HR; r++) {
                        const float a = warp_sum(acc[t][r]);
                        tot[t][r] = first ? a : tot[t][r] + a;
                        acc[t][r] = 0.0f;
                    }
                first = false;
                if (u + 1 == nb && S) nb = sp_v0(sp_slice(g * nu + u + 1, V, S) + 1, V, S) - g * nu;
            }
        }
#pragma unroll
        for (int t = 0; t < SPEC_T; t++)
#pragma unroll
            for (int r = 0; r < HR; r++) store_row<OUT>(op, g * HR + r, tot[t][r], best[t], bi[t], t);
    }
    tail_all<OUT>(op, best, bi);
}
#endif  // SPLIT

#ifdef HZ
// hz_half for SPEC_T tokens: each decoded weight times every token's input.
template <bool FIRST>
__device__ __forceinline__ void hz_half_t(HzStream (&st)[HR], const unsigned* sb, const unsigned short* lut, const unsigned (&lw)[HR],
                                          const float4 (&x)[SPEC_T], float (&f)[SPEC_T][HR]) {
#pragma unroll
    for (int r = 0; r < HR; r++) {
        HzStream& t = st[r];
        if (t.cnt < HGS * 8) {
#ifdef HZ2
            if (r & 1) {
                t.lo |= __funnelshift_l(t.n0, 0u, t.cnt);
                t.hi |= t.n0 << t.cnt;
            } else {
                t.hi |= t.n0 >> t.cnt;
                t.lo |= __funnelshift_r(0u, t.n0, t.cnt);
            }
#else
            t.hi |= t.n0 >> t.cnt;
            t.lo |= __funnelshift_r(0u, t.n0, t.cnt);
#endif
            t.cnt += 32;
#ifdef HZ2
            t.n0 = ldg_s(sb + t.wi);
            t.wi += (r & 1) ? -32 : 32;
#else
            t.n0 = __ldg(sb + (t.wi * (32u * HR) + r * 32u));
            t.wi++;
#endif
        }
    }
    unsigned used[HR], e0[HR];
#pragma unroll
    for (int h = 0; h < 4; h++)
#pragma unroll
        for (int r = 0; r < HR; r++) {
#ifdef HZ2
            const bool rev = r & 1;
            const unsigned o = rev ? (h ? __funnelshift_r(st[r].hi, st[r].hi, used[r]) & 0x1feu : (st[r].hi << 1) & 0x1feu)
                                   : (h ? __funnelshift_l(st[r].hi, st[r].hi, used[r]) & 0x1feu : (st[r].hi >> 23) & 0x1feu);
            const unsigned e = *reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(lut) + (rev ? 512 : 0) + o);
            used[r] = h ? used[r] + e : e + (rev ? 31 : 9);
#else
            const unsigned o = h ? __funnelshift_l(st[r].hi, st[r].hi, used[r]) & 0x1feu : (st[r].hi >> 23) & 0x1feu;
            const unsigned e = *reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(lut) + o);
            used[r] = h ? used[r] + e : e + 9;
#endif
            const float v = hz_val(lw[r], e, h);
            if (FIRST && h == 0) {
                e0[r] = e;
                continue;
            }
            const float v0 = FIRST && h == 1 ? hz_val(lw[r], e0[r], 0) : 0.0f;
#pragma unroll
            for (int t = 0; t < SPEC_T; t++) {
                const float xv = h == 0 ? x[t].x : h == 1 ? x[t].y : h == 2 ? x[t].z : x[t].w;
                if (FIRST && h == 1) f[t][r] = __fmaf_rn(v0, x[t].x, __fmul_rn(v, xv));
                else f[t][r] = __fmaf_rn(v, xv, f[t][r]);
            }
        }
#pragma unroll
    for (int r = 0; r < HR; r++) {
#ifdef HZ2
        if (r & 1) {
            const unsigned len = (used[r] & 0xff) - 31;
            st[r].hi = __funnelshift_rc(st[r].hi, st[r].lo, len);
            st[r].lo = __funnelshift_rc(st[r].lo, 0u, len);
            st[r].cnt -= len;
            continue;
        }
#endif
        const unsigned len = (used[r] & 0xff) - 9;
        st[r].hi = __funnelshift_lc(st[r].lo, st[r].hi, len);
        st[r].lo = __funnelshift_lc(0u, st[r].lo, len);
        st[r].cnt -= len;
    }
}

template <int IN, int OUT, bool XG = false>
__device__ void gemv_hz_t(const Op& op, float* xs, float* red, unsigned* cnt) {
#ifdef HZ2
    unsigned short* const lut = hz2_lut;
#else
    unsigned short* const lut = hz1_lut;
#endif
#ifdef HZ_ANYK
    __shared__ __align__(16) float xzero[8];
    if (threadIdx.x < 8) xzero[threadIdx.x] = 0.0f;
#endif
    const HMat* mp = (const HMat*)op.W;
    const unsigned* stream = (const unsigned*)__ldg((const unsigned long long*)&mp->stream);
    const unsigned* off = (const unsigned*)__ldg((const unsigned long long*)&mp->off);
    const unsigned char* lo = (const unsigned char*)__ldg((const unsigned long long*)&mp->lo);
#ifdef HZ2
    if (threadIdx.x < 256) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->lut) + threadIdx.x);
#else
    if (threadIdx.x < 128) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)__ldg((const unsigned long long*)&mp->lut) + threadIdx.x);
#endif
    stage_all<IN, XG>(op, xs, red);  // ends with __syncthreads
    const int N = op.N, K = op.K, lane = threadIdx.x & 31;
#ifdef HZ_ANYK
    const int kc = K >> 3;
#else
    const int nu = K >> 8;
#endif
    const int G = N / HR, S = __ldg(&mp->S), nw = gridDim.x * WPB;
    float best[SPEC_T];
    int bi[SPEC_T];
#pragma unroll
    for (int t = 0; t < SPEC_T; t++) best[t] = -INFINITY, bi[t] = 0x7fffffff;
    for (int s = blockIdx.x * WPB + (threadIdx.x >> 5); s < S;) {
        unsigned nx = 0;
        if (lane == 0) nx = atomicAdd(cnt, 1u);
#ifdef HZ2
        const unsigned* sb = stream;
        HzStream st[HR];
        {
            unsigned i0[HR];
            hz2_start(off, s, lane, i0);
            hz2_init<0>(st[0], stream, i0[0]);
            hz2_init<1>(st[1], stream, i0[1]);
            hz2_init<2>(st[2], stream, i0[2]);
            hz2_init<3>(st[3], stream, i0[3]);
        }
#else
        const unsigned* sb = stream + __ldg(off + s) + lane;
        HzStream st[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) hz_init(st[r], sb + r * 32);
#endif
        float acc[SPEC_T][HR];
#pragma unroll
        for (int t = 0; t < SPEC_T; t++)
#pragma unroll
            for (int r = 0; r < HR; r++) acc[t][r] = 0.0f;
#ifdef HZ_ANYK
        const int g0 = hz_g0(s, G, S), g1 = hz_g0(s + 1, G, S);
        int skip = (g0 * kc) & 31;
        const int nwin = ((g1 - g0) * kc + skip + 31) >> 5;
        int lg = g0, lp = lane - skip;
        if (lp < 0) { lp += kc; lg--; }
        uint2 lb[HR];
        {
            const unsigned char* pb = lo + (size_t)lg * HR * K + lp * 8;
#pragma unroll
            for (int r = 0; r < HR; r++)
                if (nwin > 0) lb[r] = __ldg(reinterpret_cast<const uint2*>(pb + (unsigned)r * K));
        }
        int rem = kc + skip, row = g0 * HR;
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
            const bool dummy = lane < skip;
            skip = 0;
            unsigned lw[HR];
            float f[SPEC_T][HR];
            float4 xh[SPEC_T];
#pragma unroll
            for (int t = 0; t < SPEC_T; t++) {
                float4 xb;
                if (dummy) load_x8<false>(xzero, 0, xh[t], xb);
                else load_x8<true>(xtok<XG>(op, xs, t), lp, xh[t], xb);
            }
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = cl[r].x;
            hz_half_t<true>(st, sb, lut, lw, xh, f);
#pragma unroll
            for (int t = 0; t < SPEC_T; t++) {
                float4 xa;
                if (dummy) load_x8<false>(xzero, 0, xa, xh[t]);
                else load_x8<true>(xtok<XG>(op, xs, t), lp, xa, xh[t]);
            }
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = cl[r].y;
            hz_half_t<false>(st, sb, lut, lw, xh, f);
            if (rem <= 32) {
                const bool mine = lane < rem;
#pragma unroll
                for (int t = 0; t < SPEC_T; t++)
#pragma unroll
                    for (int r = 0; r < HR; r++) {
                        store_row<OUT>(op, row + r, warp_sum(mine ? acc[t][r] + f[t][r] : acc[t][r]), best[t], bi[t], t);
                        acc[t][r] = mine ? 0.0f : __fadd_rn(0.0f, f[t][r]);
                    }
                row += HR;
                rem += kc - 32;
            } else {
#pragma unroll
                for (int t = 0; t < SPEC_T; t++)
#pragma unroll
                    for (int r = 0; r < HR; r++) acc[t][r] += f[t][r];
                rem -= 32;
            }
            lp = np;
            lg = ng;
        }
#else
        // Column blocks as in gemv_hz: whole row groups, or split-K (op.sp) shares.
        const int V = G * nu;
        const int v0 = op.sp ? sp_v0(s, V, S) : hz_g0(s, G, S) * nu;
        const int total = (op.sp ? sp_v0(s + 1, V, S) : hz_g0(s + 1, G, S) * nu) - v0;
        const int g0 = v0 / nu;
        int u = v0 - g0 * nu, pu = u;
        const unsigned char* pb = lo + (size_t)g0 * HR * K + lane * 8;
#ifndef SPEC_NOLB
        uint2 lb[HR];
#pragma unroll
        for (int r = 0; r < HR; r++) lb[r] = __ldg(reinterpret_cast<const uint2*>(pb + ((unsigned)r * K + (unsigned)pu * 256u)));
        if (++pu == nu) { pu = 0; pb += (size_t)HR * K; }
#endif
        int row = g0 * HR;
        for (int it = 0; it < total; it++) {
            uint2 cl[HR];
#ifdef SPEC_NOLB  // low bytes loaded when used (fewer registers)
#pragma unroll
            for (int r = 0; r < HR; r++) cl[r] = __ldg(reinterpret_cast<const uint2*>(pb + ((unsigned)r * K + (unsigned)pu * 256u)));
#else
#pragma unroll
            for (int r = 0; r < HR; r++) {
                cl[r] = lb[r];
                if (it + 1 < total) lb[r] = __ldg(reinterpret_cast<const uint2*>(pb + ((unsigned)r * K + (unsigned)pu * 256u)));
            }
#endif
            if (++pu == nu) { pu = 0; pb += (size_t)HR * K; }
            unsigned lw[HR];
            float f[SPEC_T][HR];
            float4 xh[SPEC_T];
            const int c = lane + 32 * u;
#pragma unroll
            for (int t = 0; t < SPEC_T; t++) {  // elements 0..3 of the token's chunk c (packed bf16)
                const float4 w = reinterpret_cast<const float4*>(xtok<XG>(op, xs, t))[c];
                xh[t] = make_float4(__uint_as_float(__float_as_uint(w.x) << 16), __uint_as_float(__float_as_uint(w.x) & 0xffff0000u),
                                    __uint_as_float(__float_as_uint(w.y) << 16), __uint_as_float(__float_as_uint(w.y) & 0xffff0000u));
            }
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = cl[r].x;
            hz_half_t<true>(st, sb, lut, lw, xh, f);
#pragma unroll
            for (int t = 0; t < SPEC_T; t++) {
                const float4 w = reinterpret_cast<const float4*>(xtok<XG>(op, xs, t))[c];
                xh[t] = make_float4(__uint_as_float(__float_as_uint(w.z) << 16), __uint_as_float(__float_as_uint(w.z) & 0xffff0000u),
                                    __uint_as_float(__float_as_uint(w.w) << 16), __uint_as_float(__float_as_uint(w.w) & 0xffff0000u));
            }
#pragma unroll
            for (int r = 0; r < HR; r++) lw[r] = cl[r].y;
            hz_half_t<false>(st, sb, lut, lw, xh, f);
#pragma unroll
            for (int t = 0; t < SPEC_T; t++)
#pragma unroll
                for (int r = 0; r < HR; r++) acc[t][r] += f[t][r];
            if (op.sp) {
                if (++u == nu || it + 1 == total) {
#pragma unroll
                    for (int t = 0; t < SPEC_T; t++) {
                        float a[HR];
#pragma unroll
                        for (int r = 0; r < HR; r++) a[r] = warp_sum(acc[t][r]), acc[t][r] = 0.0f;
                        split_rows<OUT>(op, row / HR, s, nu, a, best[t], bi[t], t);
                    }
                    if (u == nu) u = 0, row += HR;
                }
            } else if (++u == nu) {
                u = 0;
#pragma unroll
                for (int t = 0; t < SPEC_T; t++)
#pragma unroll
                    for (int r = 0; r < HR; r++) {
                        store_row<OUT>(op, row + r, warp_sum(acc[t][r]), best[t], bi[t], t);
                        acc[t][r] = 0.0f;
                    }
                row += HR;
            }
        }
#endif
        s = __shfl_sync(0xffffffffu, nx, 0) + nw;
    }
    tail_all<OUT>(op, best, bi);
}
#endif  // HZ
#endif  // SPEC

// ---------------------------------------------------------------------------
// Gated DeltaNet. Work item = (head, group of 32 value columns): 4 items per head.
// x = proj [qkv | z | b | a]; y = core output o (bf16, gated norm happens in out_proj);
// W = S state f32 [nh][128][128]; p0 = conv ring [conv_dim][4] (slot = pos % 4);
// p1 = conv weight [conv_dim][4]; p2 = -exp(A_log); p3 = dt_bias; p4 = pos; i0 = nh.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float ring_at(float4 v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// The 4-tap conv with its rounding pinned (delta_op_t must match it bit for bit).
__device__ __forceinline__ float conv4(const float* w, float a, float b, float c, float x) {
    return __fmaf_rn(w[3], x, __fmaf_rn(w[2], c, __fmaf_rn(w[1], b, __fmul_rn(w[0], a))));
}

// st: this channel's 4 slots (16-byte aligned), one vector load.
__device__ __forceinline__ float conv_ring(float x, float* st, const float* w, int pos, bool write) {
    const float4 r = __ldcg(reinterpret_cast<const float4*>(st));
    float o = conv4(w, ring_at(r, (pos + 1) & 3), ring_at(r, (pos + 2) & 3), ring_at(r, (pos + 3) & 3), x);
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
            s[r] = __fmul_rn(s[r], decay);  // pinned: delta_op_t must round alike
            kvp = __fmaf_rn(s[r], ks[i], kvp);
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
            s[r] = __fmaf_rn(ks[i], delta, s[r]);
#if defined(Q4) && defined(HZ) && !defined(SPEC)
            if (!op.i2)  // a peek (q4.cuh peek_op) leaves the state as it is
#endif
                S[i * DH] = s[r];
            op_ = __fmaf_rn(s[r], qs[i], op_);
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

#ifdef SPEC
// Verify builds: delta_op over SPEC_T tokens (positions p4[0] + t, inputs / outputs op.ts
// bytes apart), each item's state slice carried in registers, every token's arithmetic
// delta_op's. The ring (p0) is only read: a token's conv inputs are the ring's slots before the
// first token and the earlier tokens' projections. After token t the state goes to s0 + t
// state sizes (the last token's to W) and the ring to s1 + t ring sizes, for the host to pick
// the one after the last accepted token.
__device__ void delta_op_t(const Op& op, float* sm, float* red) {
    const int nh = op.i0, rep = nh / op.i1, kd = op.i1 * DH, vd = nh * DH, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float* ring = (const float*)op.p[0];
    const float* cw = (const float*)op.p[1];
    const int pos0 = __ldcg((const int*)op.p[4]);
    const size_t sst = (size_t)nh * DH * DH, rst = (size_t)(2 * kd + vd) * 4;
    float* qs = sm;
    float* ks = sm + 128;
    float* vs = sm + 256;
    float* part = sm + 288;
    float* sc = sm + 544;
    for (int item = blockIdx.x; item < nh * 4; item += gridDim.x) {
        const int h = item >> 2, g = item & 3;
        float s[16];
        {
            const float* S0 = delta_col(op, item);
#pragma unroll
            for (int r = 0; r < 16; r++) s[r] = __ldcg(S0 + r * DH);
        }
        const int kh = h / rep;
        const int c = t < 128 ? kh * DH + t : kd + kh * DH + (t - 128);
        const int cv = 2 * kd + h * DH + g * 32 + lane;  // threads < 32: v of value head h
        const bool own = g == 0 && h % rep == 0;
        // Conv inputs at positions pos - 3 .. pos - 1 (oldest first), from the ring.
        float hq[3], hv[3];
#pragma unroll
        for (int i = 0; i < 3; i++) {
            hq[i] = __ldcg(ring + c * 4 + ((pos0 - 3 + i) & 3));
            hv[i] = t < 32 ? __ldcg(ring + cv * 4 + ((pos0 - 3 + i) & 3)) : 0.0f;
        }
        for (int tk = 0; tk < SPEC_T; tk++) {
            const int pos = pos0 + tk;
            const bf16* proj = TOKP(const bf16*, op.x, tk);
            const float* wq = cw + c * 4;
            const float xq = ldf(proj + c);
            const float oq = conv4(wq, hq[0], hq[1], hq[2], xq);
            const float val = bfr(silu(bfr(oq)));
            if (own) {  // the ring after this token: slot (p & 3) = input at p
                float* rr = (float*)op.s[1] + tk * rst + c * 4;
                rr[(pos - 3) & 3] = hq[0];
                rr[(pos - 2) & 3] = hq[1];
                rr[(pos - 1) & 3] = hq[2];
                rr[pos & 3] = xq;
            }
            hq[0] = hq[1], hq[1] = hq[2], hq[2] = xq;
            float ss = warp_sum(val * val);
            if (lane == 0) part[w] = ss;
            if (t < 32) {
                const float* wv = cw + cv * 4;
                const float xv = ldf(proj + cv);
                const float ov = conv4(wv, hv[0], hv[1], hv[2], xv);
                vs[t] = bfr(silu(bfr(ov)));
                float* rr = (float*)op.s[1] + tk * rst + cv * 4;
                rr[(pos - 3) & 3] = hv[0];
                rr[(pos - 2) & 3] = hv[1];
                rr[(pos - 1) & 3] = hv[2];
                rr[pos & 3] = xv;
                hv[0] = hv[1], hv[1] = hv[2], hv[2] = xv;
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
            float* S = (tk == SPEC_T - 1 ? (float*)op.W : (float*)op.s[0] + tk * sst) + (size_t)h * DH * DH + g * 32 + lane;
            float kvp = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; r++) {
                int i = w * 16 + r;
                s[r] = __fmul_rn(s[r], decay);
                kvp = __fmaf_rn(s[r], ks[i], kvp);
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
                s[r] = __fmaf_rn(ks[i], delta, s[r]);
                S[i * DH] = s[r];
                op_ = __fmaf_rn(s[r], qs[i], op_);
            }
            part[w * 32 + lane] = op_;
            __syncthreads();
            if (w == 0) {
                float o = 0.0f;
#pragma unroll
                for (int k = 0; k < WPB; k++) o += part[k * 32 + lane];
                TOKP(bf16*, op.y, tk)[h * DH + g * 32 + lane] = f2bf(o);
            }
            __syncthreads();
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Gated attention, one work item per q head h (blockDim == head_dim == 256):
// q norm + rope; k norm + rope and v for kv head h / (nh / nkv) at position pos,
// written to the cache (blocks sharing a kv head write identical values); then
// online-softmax attention over 0..pos and the sigmoid output gate.
// x = proj [q|gate per head | k | v]; y = out; p0 = q 1+w; p1 = k 1+w; p2 = inv_freq;
// p3 = pos; p4 = kc; p5 = vc; i0 = nh, i1 = nkv, i2 = rotary dim; N = max context;
// f0 = eps, f1 = scale.
// ---------------------------------------------------------------------------
// Parts the keys of a decode attention op are split into: the idle blocks per pair of a kv
// head's q heads (the KVZ builds' work items), at most op.sp. The rounding of the sums follows
// it, so plain and KVZ caches take the same number, and so do verify builds (smaller grid:
// sp_pad = the decode step's).
__device__ __forceinline__ int attn_parts(const Op& op) {
#ifdef SPEC
    if (op.sp_pad > 0) return op.sp_pad;
#endif
    return op.part ? max(1, min(op.sp, (int)gridDim.x / (op.i1 * ((op.i0 / op.i1 + 1) / 2)))) : 1;
}

// Split keys (as attn_std_head): leaves part S's (max M, sum Ssum, ov: CH of the head's NT * CH
// dims per thread) in op.part and returns true in the last part of head h to finish, with all
// parts combined.
template <int CH>
__device__ __forceinline__ bool split_combine(const Op& op, int h, int S, int NS, float& M, float& Ssum, float (&ov)[CH]) {
    constexpr int hd = NT * CH;
    const int t = threadIdx.x;
    unsigned* cnt = (unsigned*)op.part;
    float* p0 = op.part + op.i0 + (size_t)h * NS * (hd + 2);
    float* pt = p0 + S * (hd + 2);
#pragma unroll
    for (int c = 0; c < CH; c++) pt[2 + t + c * NT] = ov[c];
    if (t == 0) { pt[0] = M; pt[1] = Ssum; }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (t == 0) s_last = atomicAdd(cnt + h, 1u) == (unsigned)NS - 1;
    __syncthreads();
    if (!s_last) return false;
    __threadfence();
    if (t == 0) cnt[h] = 0;
    M = -INFINITY;
    for (int k = 0; k < NS; k++) M = fmaxf(M, __ldcg(p0 + k * (hd + 2)));
    Ssum = 0.0f;
#pragma unroll
    for (int c = 0; c < CH; c++) ov[c] = 0.0f;
    for (int k = 0; k < NS; k++) {
        const float mk = __ldcg(p0 + k * (hd + 2));
        if (mk == -INFINITY) continue;
        const float e = expf(mk - M);
        Ssum += __ldcg(p0 + k * (hd + 2) + 1) * e;
#pragma unroll
        for (int c = 0; c < CH; c++) ov[c] += __ldcg(p0 + k * (hd + 2) + 2 + t + c * NT) * e;
    }
    return true;
}

// MODE, S, NS: as attn_std_head. Z: KVZ caches (kvz.cuh).
template <int MODE, bool Z = false>
__device__ __forceinline__ void attn_head(const Op& op, float* sm, float* red, int h, int S = 0, int NS = 1) {
    const int nh = op.i0, nkv = op.i1, rd = op.i2, hd = NT, maxt = op.N, t = threadIdx.x;
    const int lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[3]);
    const int share = (pos + 1 + NS - 1) / NS, j0 = min(pos + 1, S * share), T = min(pos + 1, j0 + share);  // keys j0 .. T - 1
    const bf16* proj = (const bf16*)op.x;
    float* qs = sm;              // 256
    float* buf = sm + 256;       // 256 (rms_rope scratch)
    float* wm = sm + 512;        // WPB
    float* ws = wm + WPB;        // WPB
    float* wacc = ws + WPB;      // WPB x 256
    bf16* kc = (bf16*)op.p[4];
    bf16* vc = (bf16*)op.p[5];
    {
        const int kh = h / (nh / nkv);
        float gate = 0.0f;
        const bf16* kp = proj + nh * 2 * hd;
        if (MODE != 1) {
            float qx = ldf(proj + h * 2 * hd + t);
            gate = ldf(proj + h * 2 * hd + hd + t);
            qs[t] = bfr(rms_rope(qx, (const float*)op.p[0], op.f0, t, hd, rd, (const float*)op.p[2], pos, buf, red, op.f2));
            __syncthreads();
        }
        if (MODE != 2 && pos >= j0 && pos < T) {  // the part with key pos (all with MODE 1)
            float kx = ldf(kp + kh * hd + t);
            bf16 vx = __ldcg(kp + nkv * hd + kh * hd + t);
            float kr = rms_rope(kx, (const float*)op.p[1], op.f0, t, hd, rd, (const float*)op.p[2], pos, buf, red, op.f2);
            if (Z) {
                const size_t row = (size_t)kh * maxt + pos;
                kvz_store(kvz_at(kc, nkv, maxt, hd), row, f2bf(kr));
                kvz_store(kvz_at(vc, nkv, maxt, hd), row, vx);
            } else {
                size_t o = ((size_t)kh * maxt + pos) * hd + t;
                kc[o] = f2bf(kr);
                vc[o] = vx;
            }
        }
        __syncthreads();  // our cache writes (and q) are visible to the whole block
        if (MODE == 1) return;

        const int d0 = lane * 8;
        float qf[8];
#pragma unroll
        for (int j = 0; j < 8; j++) qf[j] = qs[d0 + j];
        const bf16* K = kc + (size_t)kh * maxt * hd + d0;
        const bf16* V = vc + (size_t)kh * maxt * hd + d0;
        float m = -INFINITY, s = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        // KVZ: the next key's raw words are loaded while this one is decoded.
        const Kvz kz = kvz_at(kc, nkv, maxt, hd), vz = kvz_at(vc, nkv, maxt, hd);
        KvzRaw rk = {}, rv = {};
        if (Z && j0 + w < T) {
            rk = kvz_fetch(kz, (size_t)kh * maxt + j0 + w, d0);
            rv = kvz_fetch(vz, (size_t)kh * maxt + j0 + w, d0);
        }
        for (int j = j0 + w; j < T; j += WPB) {
            uint4 kk, vv;
            if (Z) {
                const KvzRaw ck = rk, cv = rv;
                if (j + WPB < T) {
                    rk = kvz_fetch(kz, (size_t)kh * maxt + j + WPB, d0);
                    rv = kvz_fetch(vz, (size_t)kh * maxt + j + WPB, d0);
                }
                kk = kvz_unpack(ck, d0);
                vv = kvz_unpack(cv, d0);
            } else {
                kk = __ldcg(reinterpret_cast<const uint4*>(K + (size_t)j * hd));
                vv = __ldcg(reinterpret_cast<const uint4*>(V + (size_t)j * hd));
            }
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
        float Ssum = 0.0f, ov[1] = {0.0f};
        if (M != -INFINITY) {  // (a part can have no keys)
#pragma unroll
            for (int k = 0; k < WPB; k++) {
                float e = expf(wm[k] - M);
                Ssum += ws[k] * e;
                ov[0] += wacc[k * hd + t] * e;
            }
        }
        if (NS == 1 || split_combine<1>(op, h, S, NS, M, Ssum, ov))
            ((bf16*)op.y)[h * hd + t] = f2bf(bfr(ov[0] / Ssum) * bfr(sigm(gate)));
        __syncthreads();
    }
}

#ifdef HZ  // inlined, it makes the HZ build spill
__device__ __noinline__
#else
__device__
#endif
void attn_op(const Op& op, float* sm, float* red) {
    const int nh = op.i0, ns = attn_parts(op);
    for (int it = blockIdx.x; it < nh * ns; it += gridDim.x) attn_head<0>(op, sm, red, it % nh, it / nh, ns);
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
// i1 = nkv, i2 = hd; i3 bit 0: q/k norm rounds once (bf16(x * inv * w)); i3 >> 16 = rd != 0:
// Phi-3 RoPE, rotate-half on the first rd dims only (inv_freq rd / 2, cos / sin times
// inv_freq[hd / 2], longrope's attention factor); hd 96: a key on 16 lanes (12 used); i4: output gate,
// 1: per head (LFM3: out = bf16(bf16(o) * bf16(sigmoid(gate)))), 2: per channel (Muse Glimmer,
// gate rows nh * hd); N = max context (rows of a ring cache: kvz.cuh); K = window
// (0: none); f0 = eps, f1 = scale.
// ---------------------------------------------------------------------------
__device__ float norm_rope(float x, const float* w, float eps, int t, int hd, const float* inv_freq, int pos, float* buf, float* red,
                          int mode) {
    const bool once = mode & 1;
    const int rd = (mode >> 16) ? (mode >> 16) : hd;
    const float ms = (mode >> 16) ? inv_freq[hd / 2] : 1.0f;
    float n = x;  // x == 0 for t >= hd
    if (w) {
        float inv = rsqrtf(block_sum(x * x, red) / (float)hd + eps);
        n = t < hd ? (once ? bfr(x * inv * w[t]) : bfr(bfr(x * inv) * w[t])) : 0.0f;
    }
    if (t < hd) buf[t] = n;
    __syncthreads();
    if (t < rd) {
        int half = rd / 2, f = t % half;
        float ang = (float)pos * inv_freq[f];
        float c = bfr(cosf(ang) * ms), s = bfr(sinf(ang) * ms);
        float other = t < half ? -buf[t + half] : buf[t - half];
        n = bfr(bfr(n * c) + bfr(other * s));
    }
    __syncthreads();  // buf is reused by the next call
    return n;
}

// Lanes per key of the decode attention: hd / 8 rounded up to a power of two (hd 96: 16
// lanes, the last 4 idle).
__device__ __forceinline__ int key_lanes(int hd) { return hd == 96 ? 16 : hd >> 3; }

// MODE (prefill): 0 = write k / v at pos and attend (decode), 1 = only write k / v,
// 2 = only attend (k / v already in the cache). Z: KVZ caches (kvz.cuh).
// Split keys (blocks otherwise idle): part S of NS takes a contiguous share of the keys and
// leaves (max, sum, acc[hd]) in op.part [nh] counters | [nh][NS][hd + 2]; the last part of
// head h to finish combines them. NS == 1: the output directly, as before.
template <int MODE, bool Z = false>
__device__ __forceinline__ void attn_std_head(const Op& op, float* sm, float* red, int h, int S = 0, int NS = 1) {
    const int nh = op.i0, nkv = op.i1, hd = op.i2, maxt = op.N, t = threadIdx.x;
    const int lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[3]);
    const int jw = op.K > 0 ? max(0, pos + 1 - op.K) : 0, share = (pos + 1 - jw + NS - 1) / NS;
    const int j0 = min(pos + 1, jw + S * share), T = min(pos + 1, j0 + share);  // keys j0 .. T - 1
    const int L = key_lanes(hd), KPW = 32 / L, sub = lane / L, d0 = (lane % L) * 8;
    const bool dl = d0 < hd;  // a lane with dims (hd 96: 12 of 16)
    const bf16* proj = (const bf16*)op.x;
    float* qs = sm;              // 256
    float* buf = sm + 256;       // 256
    float* wm = sm + 512;        // 32 slots (warp, key lane group)
    float* ws = wm + 32;         // 32
    float* wacc = ws + 32;       // 32 slots x hd = 2048
    bf16* kc = (bf16*)op.p[4];
    bf16* vc = (bf16*)op.p[5];
    {
        const int kh = h / (nh / nkv);
        const bf16* kp = proj + nh * hd;
        if (MODE != 1) {
            const float qx = t < hd ? ldf(proj + h * hd + t) : 0.0f;
            const float qn = norm_rope(qx, (const float*)op.p[0], op.f0, t, hd, (const float*)op.p[2], pos, buf, red, op.i3);
            if (t < hd) qs[t] = qn;
        }
        if (MODE != 2 && pos >= j0 && pos < T) {  // the part with key pos (all with MODE 1)
            const float kx = t < hd ? ldf(kp + kh * hd + t) : 0.0f;
            const bf16 vx = t < hd ? __ldcg(kp + nkv * hd + kh * hd + t) : (bf16)0;
            const float kr = norm_rope(kx, (const float*)op.p[1], op.f0, t, hd, (const float*)op.p[2], pos, buf, red, op.i3);
            if (Z) {
                const size_t row = (size_t)kh * maxt + pos % maxt;
                kvz_store(kvz_at(kc, nkv, maxt, hd), row, f2bf(kr));
                kvz_store(kvz_at(vc, nkv, maxt, hd), row, vx);
            } else if (t < hd) {
                size_t o = ((size_t)kh * maxt + pos % maxt) * hd + t;
                kc[o] = f2bf(kr);
                vc[o] = vx;
            }
        }
        __syncthreads();  // our cache writes (and q) are visible to the whole block
        if (MODE == 1) return;

        float qf[8];
#pragma unroll
        for (int j = 0; j < 8; j++) qf[j] = dl ? qs[d0 + j] : 0.0f;
        const bf16* Kc = kc + (size_t)kh * maxt * hd + d0;
        const bf16* Vc = vc + (size_t)kh * maxt * hd + d0;
        const bool z = Z;
        const int rb = ring_base(jw, maxt);
        const Kvz kz = kvz_at(kc, nkv, maxt, hd), vz = kvz_at(vc, nkv, maxt, hd);
        float m = -INFINITY, s = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        // KVZ: the next key's raw words are loaded while this one is decoded.
        KvzRaw rk = {}, rv = {};
        if (z && dl && j0 + w * KPW + sub < T) {
            const int jr = ring_row(j0 + w * KPW + sub, rb, maxt);
            rk = kvz_fetch(kz, (size_t)kh * maxt + jr, d0);
            rv = kvz_fetch(vz, (size_t)kh * maxt + jr, d0);
        }
        for (int jb = j0 + w * KPW; jb < T; jb += WPB * KPW) {
            const int j = jb + sub;
            const bool ok = j < T && dl;
            float sc = 0.0f;
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (ok) {
                uint4 kk;
                if (z) {
                    const KvzRaw ck = rk, cv = rv;
                    const int jn = j + WPB * KPW;
                    if (jn < T) {
                        const int jnr = ring_row(jn, rb, maxt);
                        rk = kvz_fetch(kz, (size_t)kh * maxt + jnr, d0);
                        rv = kvz_fetch(vz, (size_t)kh * maxt + jnr, d0);
                    }
                    kk = kvz_unpack(ck, d0);
                    vv = kvz_unpack(cv, d0);
                } else {
                    kk = __ldcg(reinterpret_cast<const uint4*>(Kc + (size_t)ring_row(j, rb, maxt) * hd));
                    vv = __ldcg(reinterpret_cast<const uint4*>(Vc + (size_t)ring_row(j, rb, maxt) * hd));
                }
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
        if (dl)
#pragma unroll
            for (int j = 0; j < 8; j++) wacc[slot * hd + d0 + j] = acc[j];
        __syncthreads();
        float M = -INFINITY, Ssum = 0.0f, ov = 0.0f;
        if (t < hd) {
            for (int k = 0; k < ns; k++) M = fmaxf(M, wm[k]);
            if (M != -INFINITY) {  // (a part can have no keys)
                for (int k = 0; k < ns; k++) {
                    float e = expf(wm[k] - M);
                    Ssum += ws[k] * e;
                    ov += wacc[k * hd + t] * e;
                }
            }
        }
        bool fin = NS == 1;
        if (!fin) {
            unsigned* cnt = (unsigned*)op.part;
            float* pt = op.part + nh + ((size_t)h * NS + S) * (hd + 2);
            if (t < hd) pt[2 + t] = ov;
            if (t == 0) { pt[0] = M; pt[1] = Ssum; }
            __threadfence();
            __syncthreads();
            __shared__ int s_last;
            if (t == 0) s_last = atomicAdd(cnt + h, 1u) == (unsigned)NS - 1;
            __syncthreads();
            fin = s_last;
            if (fin) {
                __threadfence();
                if (t == 0) cnt[h] = 0;
                const float* p0 = op.part + nh + (size_t)h * NS * (hd + 2);
                M = -INFINITY;
                for (int k = 0; k < NS; k++) M = fmaxf(M, __ldcg(p0 + k * (hd + 2)));
                Ssum = 0.0f;
                ov = 0.0f;
                for (int k = 0; k < NS; k++) {
                    const float mk = __ldcg(p0 + k * (hd + 2));
                    if (mk == -INFINITY) continue;
                    const float e = expf(mk - M);
                    Ssum += __ldcg(p0 + k * (hd + 2) + 1) * e;
                    if (t < hd) ov += __ldcg(p0 + k * (hd + 2) + 2 + t) * e;
                }
            }
        }
        if (fin && t < hd) {
            const float o = ov / Ssum;
            ((bf16*)op.y)[h * hd + t] = op.i4 ? f2bf(bfr(o) * bfr(sigm(ldf(proj + (nh + 2 * nkv) * hd + (op.i4 == 2 ? h * hd + t : h))))) : f2bf(o);
        }
        __syncthreads();
    }
}

// KVZ decode attention of the q heads h0 .. h0 + n - 1 (n <= 2) that share kv head kh (pair
// c of its G = nh / nkv heads): every K / V row is fetched and decoded once for both. Per
// head the arithmetic is attn_std_head<0, true>'s. Split keys as there: counter h0, partials
// of head h at [h][NS][hd + 2]. GATED: attn_op's (Qwen3.5) op, q / k norms and output gate.
template <bool GATED>
__device__ __forceinline__ void attn_std_pair(const Op& op, float* sm, float* red, int kh, int c, int S, int NS) {
    const int nh = op.i0, nkv = op.i1, hd = GATED ? NT : op.i2, maxt = op.N, t = threadIdx.x;
    const int G = nh / nkv, h0 = kh * G + 2 * c, n = min(2, G - 2 * c);
    const int lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[3]);
    const int jw = op.K > 0 ? max(0, pos + 1 - op.K) : 0, share = (pos + 1 - jw + NS - 1) / NS;
    const int j0 = min(pos + 1, jw + S * share), T = min(pos + 1, j0 + share);  // keys j0 .. T - 1
    const int L = key_lanes(hd), KPW = 32 / L, sub = lane / L, d0 = (lane % L) * 8;
    const bool dl = d0 < hd;
    const bf16* proj = (const bf16*)op.x;
    float* qs = sm;              // 2 x hd (<= 512)
    float* buf = sm + 512;       // 256
    float* wm = sm + 768;        // 32 slots (warp, key lane group)
    float* ws = wm + 32;         // 32
    float* wacc = ws + 32;       // 32 slots x hd = 2048
    bf16* kc = (bf16*)op.p[4];
    bf16* vc = (bf16*)op.p[5];
    const bf16* kp = proj + nh * (GATED ? 2 : 1) * hd;
    for (int i = 0; i < n; i++) {
        float qn;
        if (GATED) {
            qn = bfr(rms_rope(ldf(proj + (h0 + i) * 2 * hd + t), (const float*)op.p[0], op.f0, t, hd, op.i2, (const float*)op.p[2], pos, buf, red, op.f2));
        } else {
            const float qx = t < hd ? ldf(proj + (h0 + i) * hd + t) : 0.0f;
            qn = norm_rope(qx, (const float*)op.p[0], op.f0, t, hd, (const float*)op.p[2], pos, buf, red, op.i3);
        }
        if (t < hd) qs[i * hd + t] = qn;
    }
    if (pos >= j0 && pos < T) {  // the part with key pos (every chunk of kh writes the same row)
        const float kx = t < hd ? ldf(kp + kh * hd + t) : 0.0f;
        const bf16 vx = t < hd ? __ldcg(kp + nkv * hd + kh * hd + t) : (bf16)0;
        const float kr = GATED ? rms_rope(kx, (const float*)op.p[1], op.f0, t, hd, op.i2, (const float*)op.p[2], pos, buf, red, op.f2)
                               : norm_rope(kx, (const float*)op.p[1], op.f0, t, hd, (const float*)op.p[2], pos, buf, red, op.i3);
        const size_t row = (size_t)kh * maxt + pos % maxt;
        kvz_store(kvz_at(kc, nkv, maxt, hd), row, f2bf(kr));
        kvz_store(kvz_at(vc, nkv, maxt, hd), row, vx);
    }
    __syncthreads();  // our cache writes (and q) are visible to the whole block

    const int rb = ring_base(jw, maxt);
    const Kvz kz = kvz_at(kc, nkv, maxt, hd), vz = kvz_at(vc, nkv, maxt, hd);
    float m[2] = {-INFINITY, -INFINITY}, s[2] = {0.0f, 0.0f}, acc[2][8];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    // The next key's raw words are loaded while this one is decoded.
    KvzRaw rk = {}, rv = {};
    if (dl && j0 + w * KPW + sub < T) {
        const int jr = ring_row(j0 + w * KPW + sub, rb, maxt);
        rk = kvz_fetch(kz, (size_t)kh * maxt + jr, d0);
        rv = kvz_fetch(vz, (size_t)kh * maxt + jr, d0);
    }
    for (int jb = j0 + w * KPW; jb < T; jb += WPB * KPW) {
        const int j = jb + sub;
        const bool ok = j < T && dl;
        float sc[2] = {0.0f, 0.0f};
        uint4 vv = make_uint4(0, 0, 0, 0);
        if (ok) {
            const KvzRaw ck = rk, cv = rv;
            const int jn = j + WPB * KPW;
            if (jn < T) {
                const int jnr = ring_row(jn, rb, maxt);
                rk = kvz_fetch(kz, (size_t)kh * maxt + jnr, d0);
                rv = kvz_fetch(vz, (size_t)kh * maxt + jnr, d0);
            }
            const uint4 kk = kvz_unpack(ck, d0);
            vv = kvz_unpack(cv, d0);
            sc[0] = dot8(kk, qs + d0);
            if (n > 1) sc[1] = dot8(kk, qs + hd + d0);
        }
        for (int o = L >> 1; o > 0; o >>= 1) {
            sc[0] += __shfl_xor_sync(0xffffffffu, sc[0], o);
            if (n > 1) sc[1] += __shfl_xor_sync(0xffffffffu, sc[1], o);
        }
        if (ok) {
            const unsigned* vw = reinterpret_cast<const unsigned*>(&vv);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if (i >= n) break;  // uniform
                const float x = sc[i] * op.f1;
                float mn = fmaxf(m[i], x), corr = expf(m[i] - mn), p = expf(x - mn);
                s[i] = s[i] * corr + p;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    acc[i][2 * k] = acc[i][2 * k] * corr + p * __uint_as_float(vw[k] << 16);
                    acc[i][2 * k + 1] = acc[i][2 * k + 1] * corr + p * __uint_as_float(vw[k] & 0xffff0000u);
                }
                m[i] = mn;
            }
        }
    }
    const int slot = w * KPW + sub, ns = WPB * KPW;
    float Ms[2], Ss[2], ovs[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        Ms[i] = -INFINITY;
        Ss[i] = ovs[i] = 0.0f;
        if (i >= n) continue;  // uniform
        if (lane % L == 0) { wm[slot] = m[i]; ws[slot] = s[i]; }
        if (dl)
#pragma unroll
            for (int j = 0; j < 8; j++) wacc[slot * hd + d0 + j] = acc[i][j];
        __syncthreads();
        if (t < hd) {
            float M = -INFINITY;
            for (int k = 0; k < ns; k++) M = fmaxf(M, wm[k]);
            if (M != -INFINITY) {  // (a part can have no keys)
                for (int k = 0; k < ns; k++) {
                    float e = expf(wm[k] - M);
                    Ss[i] += ws[k] * e;
                    ovs[i] += wacc[k * hd + t] * e;
                }
            }
            Ms[i] = M;
        }
        __syncthreads();  // wm / ws / wacc are reused
    }
    bool fin = NS == 1;
    if (!fin) {
        unsigned* cnt = (unsigned*)op.part;
        for (int i = 0; i < n; i++) {
            float* pt = op.part + nh + ((size_t)(h0 + i) * NS + S) * (hd + 2);
            if (t < hd) pt[2 + t] = ovs[i];
            if (t == 0) { pt[0] = Ms[i]; pt[1] = Ss[i]; }
        }
        __threadfence();
        __syncthreads();
        __shared__ int s_last;
        if (t == 0) s_last = atomicAdd(cnt + h0, 1u) == (unsigned)NS - 1;
        __syncthreads();
        fin = s_last;
        if (fin) {
            __threadfence();
            if (t == 0) cnt[h0] = 0;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if (i >= n) continue;
                const float* p0 = op.part + nh + (size_t)(h0 + i) * NS * (hd + 2);
                float M = -INFINITY, Ssum = 0.0f, ov = 0.0f;
                for (int k = 0; k < NS; k++) M = fmaxf(M, __ldcg(p0 + k * (hd + 2)));
                for (int k = 0; k < NS; k++) {
                    const float mk = __ldcg(p0 + k * (hd + 2));
                    if (mk == -INFINITY) continue;
                    const float e = expf(mk - M);
                    Ssum += __ldcg(p0 + k * (hd + 2) + 1) * e;
                    if (t < hd) ov += __ldcg(p0 + k * (hd + 2) + 2 + t) * e;
                }
                Ms[i] = M;
                Ss[i] = Ssum;
                ovs[i] = ov;
            }
        }
    }
    if (fin && t < hd) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            if (i >= n) continue;
            const int h = h0 + i;
            const float o = ovs[i] / Ss[i];
            if (GATED) ((bf16*)op.y)[h * hd + t] = f2bf(bfr(o) * bfr(sigm(ldf(proj + h * 2 * hd + hd + t))));
            else ((bf16*)op.y)[h * hd + t] = op.i4 ? f2bf(bfr(o) * bfr(sigm(ldf(proj + (nh + 2 * nkv) * hd + (op.i4 == 2 ? h * hd + t : h))))) : f2bf(o);
        }
    }
    __syncthreads();
}

// Work items of attn_std_op: (head, part).
#define ATTN_STD_ITEMS(F)                                                                       \
    {                                                                                           \
        const int nh_ = op.i0, ns_ = attn_parts(op);                                            \
        for (int it = blockIdx.x; it < nh_ * ns_; it += gridDim.x) F(op, sm, red, it % nh_, it / nh_, ns_); \
    }

#ifdef HZ  // as attn_op: inlined, it makes the HZ build spill
__device__ __noinline__
#else
__device__
#endif
void attn_std_op(const Op& op, float* sm, float* red) ATTN_STD_ITEMS(attn_std_head<0>)

// KVZ caches: work items (kv head, pair of its q heads, part), each key decoded once per pair
// (BF16 caches gain nothing: there the per-key math, not the load, is what costs). Own
// register budget (inlined into mega_step, the decode loop spills).
// Also OP_ATTN (Qwen3.5, GATED).
__device__ __noinline__ void attn_std_op_z(const Op& op, float* sm, float* red) {
    const int nkv = op.i1, nc = (op.i0 / nkv + 1) / 2, ng = nkv * nc;
    const int ns = attn_parts(op);
    for (int it = blockIdx.x; it < ng * ns; it += gridDim.x) {
#ifndef SW
        if (op.type == OP_ATTN) { attn_std_pair<true>(op, sm, red, it % ng / nc, it % ng % nc, it / ng, ns); continue; }
#endif
        attn_std_pair<false>(op, sm, red, it % ng / nc, it % ng % nc, it / ng, ns);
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
    const int lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[3]);
    const int jw = op.K > 0 ? max(0, pos + 1 - op.K) : 0, d0 = lane * DL, NS = attn_parts(op), share = (pos + 1 - jw + NS - 1) / NS;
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
    const int rb = ring_base(jw, maxt);
    for (int it = blockIdx.x; it < nh * NS; it += gridDim.x) {
        const int h = it % nh, S = it / nh, kh = h / (nh / nkv);
        const int j0 = min(pos + 1, jw + S * share), T = min(pos + 1, j0 + share);  // keys j0 .. T - 1
        float q[CH];
#pragma unroll
        for (int c = 0; c < CH; c++) q[c] = ldf(proj + h * hd + t + c * NT);
        norm_rope_g<CH>(q, (const float*)op.p[0], true, op.f0, hd, inv_freq, pos, buf, red);
#pragma unroll
        for (int c = 0; c < CH; c++) qs[t + c * NT] = q[c];
        if (!shared && pos >= j0 && pos < T) {  // the part with key pos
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
                if (KVZ_ON) {  // sub-row c of 256 (kvz_cache)
                    const size_t r = ((size_t)kh * maxt + pos % maxt) * CH + c;
                    kvz_store(kvz_cache(kc, nkv, maxt, hd), r, f2bf(k[c]));
                    kvz_store(kvz_cache(vc, nkv, maxt, hd), r, f2bf(v[c]));
                } else {
                    const size_t o = ((size_t)kh * maxt + pos % maxt) * hd + t + c * NT;
                    kc[o] = f2bf(k[c]);
                    vc[o] = f2bf(v[c]);
                }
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
                if (KVZ_ON) {
                    const Kvz kz = kvz_cache(kc, nkv, maxt, hd), vz = kvz_cache(vc, nkv, maxt, hd);
                    const size_t r = kvz_sub(kz, (size_t)kh * maxt + ring_row(j, rb, maxt), hd, d0 + 8 * c);
                    kk[c] = kvz_load8(kz, r, (d0 + 8 * c) % 256);
                    vv[c] = kvz_load8(vz, r, (d0 + 8 * c) % 256);
                } else {
                    const int r = ring_row(j, rb, maxt);
                    kk[c] = __ldcg(reinterpret_cast<const uint4*>(Kc + (size_t)r * hd) + c);
                    vv[c] = __ldcg(reinterpret_cast<const uint4*>(Vc + (size_t)r * hd) + c);
                }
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
        float Ssum = 0.0f, ov[CH];
#pragma unroll
        for (int c = 0; c < CH; c++) ov[c] = 0.0f;
        for (int k = 0; k < WPB; k++) {
            const float e = wm[k] == -INFINITY ? 0.0f : expf(wm[k] - M);
            Ssum += ws[k] * e;
#pragma unroll
            for (int c = 0; c < CH; c++) ov[c] += wacc[k * hd + t + c * NT] * e;
        }
        if (NS == 1 || split_combine<CH>(op, h, S, NS, M, Ssum, ov))
#pragma unroll
            for (int c = 0; c < CH; c++) ((bf16*)op.y)[h * hd + t + c * NT] = f2bf(ov[c] / Ssum);
        __syncthreads();
    }
}

// KVZ caches: attn_g_op as attn_std_pair, work items (kv head, pair of its q heads, part):
// every K / V row is fetched and decoded once per pair, the keys split over idle blocks
// (counter h0, partials of head h at op.part [h][NS][hd + 2]). A warp scores one key (lane:
// 8 * CH dims); rows of 512 are two sub-rows (kvz_cache).
template <int CH>
__device__ __forceinline__ void attn_g_pair(const Op& op, float* sm, float* red, int kh, int c2, int S, int NS) {
    constexpr int hd = NT * CH, DL = 8 * CH;
    const int nh = op.i0, nkv = op.i1, maxt = op.N, t = threadIdx.x;
    const int G = nh / nkv, h0 = kh * G + 2 * c2, n = min(2, G - 2 * c2);
    const int lane = t & 31, w = t >> 5, pos = __ldcg((const int*)op.p[3]);
    const int jw = op.K > 0 ? max(0, pos + 1 - op.K) : 0, share = (pos + 1 - jw + NS - 1) / NS;
    const int j0 = min(pos + 1, jw + S * share), T = min(pos + 1, j0 + share);  // keys j0 .. T - 1
    const int d0 = lane * DL;
    const bool shared = op.i3 & 4, vnorm = op.i3 & 2;
    const bf16* proj = (const bf16*)op.x;
    float* qs = sm;               // 2 x hd
    float* buf = sm + 2 * hd;     // hd
    float* wm = buf + hd;         // WPB
    float* ws = wm + 32;          // WPB
    float* wacc = ws + 32;        // WPB x hd
    const float* inv_freq = (const float*)op.p[2];
    const Kvz kz = kvz_cache(op.p[4], nkv, maxt, hd), vz = kvz_cache(op.p[5], nkv, maxt, hd);
    for (int i = 0; i < n; i++) {
        float q[CH];
#pragma unroll
        for (int c = 0; c < CH; c++) q[c] = ldf(proj + (h0 + i) * hd + t + c * NT);
        norm_rope_g<CH>(q, (const float*)op.p[0], true, op.f0, hd, inv_freq, pos, buf, red);
#pragma unroll
        for (int c = 0; c < CH; c++) qs[i * hd + t + c * NT] = q[c];
    }
    if (!shared && pos >= j0 && pos < T) {  // the part with key pos (every pair of kh writes the same row)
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
            const size_t r = ((size_t)kh * maxt + pos % maxt) * CH + c;
            kvz_store(kz, r, f2bf(k[c]));
            kvz_store(vz, r, f2bf(v[c]));
        }
    }
    __syncthreads();  // cache writes and q visible to the whole block

    // Sub-row of this lane's dims (CH == 2: lanes 0..15 the first, 16..31 the second).
    const int ld = d0 % 256, rb = ring_base(jw, maxt);
    auto sub = [&](int j) { return kvz_sub(kz, (size_t)kh * maxt + ring_row(j, rb, maxt), hd, d0); };
    float m[2] = {-INFINITY, -INFINITY}, s[2] = {0.0f, 0.0f}, acc[2][DL];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < DL; j++) acc[i][j] = 0.0f;
    // The next key's raw words are loaded while this one is decoded.
    KvzRaw rk[CH], rv[CH];
    if (j0 + w < T) {
#pragma unroll
        for (int c = 0; c < CH; c++) {
            rk[c] = kvz_fetch(kz, sub(j0 + w), ld + 8 * c);
            rv[c] = kvz_fetch(vz, sub(j0 + w), ld + 8 * c);
        }
    }
    for (int j = j0 + w; j < T; j += WPB) {
        uint4 kk[CH], vv[CH];
#pragma unroll
        for (int c = 0; c < CH; c++) {
            const KvzRaw ck = rk[c], cv = rv[c];
            if (j + WPB < T) {
                rk[c] = kvz_fetch(kz, sub(j + WPB), ld + 8 * c);
                rv[c] = kvz_fetch(vz, sub(j + WPB), ld + 8 * c);
            }
            kk[c] = kvz_unpack(ck, ld + 8 * c);
            vv[c] = kvz_unpack(cv, ld + 8 * c);
        }
        float sc[2] = {0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            if (i >= n) break;  // uniform
#pragma unroll
            for (int c = 0; c < CH; c++) sc[i] += dot8(kk[c], qs + i * hd + d0 + 8 * c);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], o);
            const float x = sc[i] * op.f1;
            const float mn = fmaxf(m[i], x), corr = expf(m[i] - mn), p = expf(x - mn);
            s[i] = s[i] * corr + p;
#pragma unroll
            for (int c = 0; c < CH; c++) {
                const unsigned* vw = reinterpret_cast<const unsigned*>(&vv[c]);
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    acc[i][8 * c + 2 * k] = acc[i][8 * c + 2 * k] * corr + p * __uint_as_float(vw[k] << 16);
                    acc[i][8 * c + 2 * k + 1] = acc[i][8 * c + 2 * k + 1] * corr + p * __uint_as_float(vw[k] & 0xffff0000u);
                }
            }
            m[i] = mn;
        }
    }
    float Ms[2], Ss[2], ovs[2][CH];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        Ms[i] = -INFINITY;
        Ss[i] = 0.0f;
#pragma unroll
        for (int c = 0; c < CH; c++) ovs[i][c] = 0.0f;
        if (i >= n) continue;  // uniform
        if (lane == 0) { wm[w] = m[i]; ws[w] = s[i]; }
#pragma unroll
        for (int j = 0; j < DL; j++) wacc[w * hd + d0 + j] = acc[i][j];
        __syncthreads();
        float M = -INFINITY;
        for (int k = 0; k < WPB; k++) M = fmaxf(M, wm[k]);
        for (int k = 0; k < WPB; k++) {
            const float e = wm[k] == -INFINITY ? 0.0f : expf(wm[k] - M);
            Ss[i] += ws[k] * e;
#pragma unroll
            for (int c = 0; c < CH; c++) ovs[i][c] += wacc[k * hd + t + c * NT] * e;
        }
        Ms[i] = M;
        __syncthreads();  // wm / ws / wacc are reused
    }
    bool fin = NS == 1;
    if (!fin) {
        unsigned* cnt = (unsigned*)op.part;
        for (int i = 0; i < n; i++) {
            float* pt = op.part + nh + ((size_t)(h0 + i) * NS + S) * (hd + 2);
#pragma unroll
            for (int c = 0; c < CH; c++) pt[2 + t + c * NT] = ovs[i][c];
            if (t == 0) { pt[0] = Ms[i]; pt[1] = Ss[i]; }
        }
        __threadfence();
        __syncthreads();
        __shared__ int s_last;
        if (t == 0) s_last = atomicAdd(cnt + h0, 1u) == (unsigned)NS - 1;
        __syncthreads();
        fin = s_last;
        if (fin) {
            __threadfence();
            if (t == 0) cnt[h0] = 0;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                if (i >= n) continue;
                const float* p0 = op.part + nh + (size_t)(h0 + i) * NS * (hd + 2);
                float M = -INFINITY, Ssum = 0.0f, ov[CH];
#pragma unroll
                for (int c = 0; c < CH; c++) ov[c] = 0.0f;
                for (int k = 0; k < NS; k++) M = fmaxf(M, __ldcg(p0 + k * (hd + 2)));
                for (int k = 0; k < NS; k++) {
                    const float mk = __ldcg(p0 + k * (hd + 2));
                    if (mk == -INFINITY) continue;
                    const float e = expf(mk - M);
                    Ssum += __ldcg(p0 + k * (hd + 2) + 1) * e;
#pragma unroll
                    for (int c = 0; c < CH; c++) ov[c] += __ldcg(p0 + k * (hd + 2) + 2 + t + c * NT) * e;
                }
                Ms[i] = M;
                Ss[i] = Ssum;
#pragma unroll
                for (int c = 0; c < CH; c++) ovs[i][c] = ov[c];
            }
        }
    }
    if (fin) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            if (i >= n) continue;
#pragma unroll
            for (int c = 0; c < CH; c++) ((bf16*)op.y)[(h0 + i) * hd + t + c * NT] = f2bf(ovs[i][c] / Ss[i]);
        }
    }
    __syncthreads();
}

template <int CH>
__device__ __noinline__ void attn_g_op_z(const Op& op, float* sm, float* red) {
    const int nkv = op.i1, nc = (op.i0 / nkv + 1) / 2, ng = nkv * nc;
    const int ns = attn_parts(op);
    for (int it = blockIdx.x; it < ng * ns; it += gridDim.x) attn_g_pair<CH>(op, sm, red, it % ng / nc, it % ng % nc, it / ng, ns);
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
// order, the last one the current token; p0 = ring of g, f32 [i0][16] (slot = pos & 15, zero
// before the sequence); p1 = weights f32 [i0][8]; p4 = pos; i1 = width (<= 8).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void conv_chan(const Op& op, int c) {
    const int hc = op.i0, wd = op.i1, pos = __ldcg((const int*)op.p[4]);
    const bf16* proj = (const bf16*)op.x;
    float* ring = (float*)op.p[0];
    const float* cw = (const float*)op.p[1];
    {
        const float g = bfr(ldf(proj + c) * ldf(proj + 2 * hc + c));
        float sum = 0.0f;
        for (int tap = 0; tap < wd; tap++) {
            const int back = wd - 1 - tap;
            const float v = back == 0 ? g : __ldcg(ring + c * 16 + ((pos - back) & 15));
            sum = __fadd_rn(sum, __fmul_rn(v, cw[c * 8 + tap]));
        }
        ring[c * 16 + (pos & 15)] = g;
        ((bf16*)op.y)[c] = f2bf(bfr(sum) * ldf(proj + hc + c));
    }
}

__device__ void norm_op(const Op& op, float* red) {
    if (blockIdx.x != 0) return;
    const bf16* x = (const bf16*)op.x;
    bf16* y = (bf16*)op.y;
    const int K = op.K;
    if (op.i2) {
        for (int i = threadIdx.x; i < K; i += NT) y[i] = __ldcg(x + i);
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < K; i += NT) {
        const float f = ldf(x + i);
        ss += f * f;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)(op.i0 ? op.i0 : K) + op.f0);
    const float* w = (const float*)op.p[2];
    const bool rw = op.i1 & 1;
    for (int i = threadIdx.x; i < K; i += NT) {
        const float f = ldf(x + i);
        y[i] = f2bf(rw ? bfr(f * inv) * w[i] : f * inv * w[i]);
    }
}

#if !defined(SW) && !defined(Q4)
// SenseNova-Loop mHC, two residual streams R of K values (bf16), before an attention or MLP block:
// finish the previous block, then route the next one's input. y = R [2][K], then the block
// input xb [K], then post [2] and mix [2][2] of the block being computed (padded to 8) and the
// router's logits l (8 f32); s0 = the block's
// output (zeroed here: its GEMV adds to it); x = the residual outside the mHC layers.
//   i2 & 1: enter, R = x twice; else merge, R_s = bf16(mix_s0 R_0 + mix_s1 R_1) + bf16(post_s out).
//   i2 & 2: leave, x = mean of the streams, and stop there.
// Routing: l = p0 [8][2 K] (f32) RMSNorm(R) + p1 [8]; pre = sigmoid(l0..1), post = 2 sigmoid(l2..3),
// mix = i3 Sinkhorn iterations on l4..7; xb = pre_0 R_0 + pre_1 R_1.
__device__ __forceinline__ float lse2(float a, float b) { return fmaxf(a, b) + log1pf(expf(-fabsf(a - b))); }

__device__ __noinline__ void mhc_op(const Op& op, float* red, int tk) {
    const int K = op.K, t = threadIdx.x;
    bf16* h = TOKP(bf16*, op.x, tk);
    bf16* R = TOKP(bf16*, op.y, tk);
    bf16* xb = R + 2 * K;
    bf16* co = xb + K;
    bf16* out = TOKP(bf16*, op.s[0], tk);
    if (op.i2 & 1) {
        for (int i = t; i < K; i += NT) R[i] = R[K + i] = __ldcg(h + i);
    } else {
        const float p0 = ldf(co), p1 = ldf(co + 1), m00 = ldf(co + 2), m01 = ldf(co + 3), m10 = ldf(co + 4), m11 = ldf(co + 5);
        for (int i = t; i < K; i += NT) {
            const float a = ldf(R + i), b = ldf(R + K + i), o = bf2f(__ldcg(out + i));
            const float r0 = bfr(bfr(fmaf(m01, b, m00 * a)) + bfr(p0 * o));
            const float r1 = bfr(bfr(fmaf(m11, b, m10 * a)) + bfr(p1 * o));
            if (op.i2 & 2) {
                h[i] = f2bf((r0 + r1) * 0.5f);
            } else {
                R[i] = f2bf(r0);
                R[K + i] = f2bf(r1);
            }
        }
    }
    if (op.i2 & 2) return;
    float ss = 0.0f;
    for (int i = t; i < 2 * K; i += NT) {
        const float f = ldf(R + i);
        ss += f * f;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)(2 * K) + 1e-6f);
    const float* w = (const float*)op.p[0];
    const float* bias = (const float*)op.p[1];
    // One logit at a time, kept in memory: few live registers in mega_step.
    float* l = (float*)(co + 8);
    float a0 = 0.0f, a1 = 0.0f;
    for (int m = 0; m < 8; m++) {
        float acc = 0.0f;
        for (int i = t; i < 2 * K; i += NT) acc = fmaf(ldf(R + i) * inv, w[(size_t)m * 2 * K + i], acc);
        acc = block_sum(acc, red) + bias[m];
        if (m == 0) a0 = bfr(sigm(acc));
        if (m == 1) a1 = bfr(sigm(acc));
        if (t == 0) l[m] = acc;
    }
    for (int i = t; i < K; i += NT) {
        xb[i] = f2bf(fmaf(a1, ldf(R + K + i), a0 * ldf(R + i)));
        out[i] = 0;
    }
    if (t == 0) {
        float a = l[4], b = l[5], c = l[6], d = l[7];
#pragma unroll 1
        for (int k = 0; k < op.i3; k++) {
            const float r0 = lse2(a, b), r1 = lse2(c, d);
            a -= r0; b -= r0; c -= r1; d -= r1;
            const float c0 = lse2(a, c), c1 = lse2(b, d);
            a -= c0; c -= c0; b -= c1; d -= c1;
        }
        co[0] = f2bf(2.0f * sigm(l[2]));
        co[1] = f2bf(2.0f * sigm(l[3]));
        co[2] = f2bf(expf(a)); co[3] = f2bf(expf(b)); co[4] = f2bf(expf(c)); co[5] = f2bf(expf(d));
    }
}

#ifndef SPEC
// Prefill: block t runs ops[t] (a chunk's tokens at once).
extern "C" __global__ void __launch_bounds__(NT) pf_mhc(const Op* ops) {
    __shared__ float red[32];
    mhc_op(ops[blockIdx.x], red, 0);
}
#endif
#endif

__device__ void conv_op(const Op& op) {
    for (int c = blockIdx.x * NT + threadIdx.x; c < op.i0; c += gridDim.x * NT) conv_chan(op, c);
}

// Prefill: the conv of T tokens (ops[t]), a thread per channel walks them in order.
extern "C" __global__ void pf_conv(const Op* ops, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ops[0].i0) return;
    for (int tt = 0; tt < T; tt++) conv_chan(ops[tt], c);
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
#ifdef DORY
#include "dory.cuh"
#endif

// times (optional): block 0 stores the global timer at start and after each op's barrier.
#ifndef SPEC_MINB
#define SPEC_MINB 2
#endif
#ifndef DF8
extern "C" __global__ void __launch_bounds__(NT, SPEC_MINB) mega_step(const Op* ops, int nops, unsigned long long* bar,
                                                          unsigned long long bar_base, unsigned long long* times,
                                                          unsigned* cnts) {
    if (times && blockIdx.x == 0 && threadIdx.x == 0) times[0] = gtime();
    extern __shared__ float sm[];
#if defined(SPEC) && SPEC_T * WPB > 32
    __shared__ float red[SPEC_T * WPB];  // stage_all: one RMS partial per token and warp
#else
    __shared__ float red[32];
#endif
    l2_warm(ops[0]);
    for (int i = 0; i < nops; i++) {
        const Op& op = ops[i];
#if defined(Q4) && defined(HZ) && !defined(SPEC)
        int skip = 0;  // OP_PEEK: ops after it to leave out
#endif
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
#elif defined(DORY)
#define GEMV_CASES(F)                                                                                         \
    switch (op.in_mode * 4 + op.out_mode) {                                                               \
        case IN_RMS * 4 + OUT_BF16: F<IN_RMS, OUT_BF16>(op, sm, red, cnts + i); break;                   \
        case IN_PLAIN * 4 + OUT_BF16: F<IN_PLAIN, OUT_BF16>(op, sm, red, cnts + i); break;               \
        case IN_PLAIN * 4 + OUT_RES: F<IN_PLAIN, OUT_RES>(op, sm, red, cnts + i); break;                 \
        case IN_RMS * 4 + OUT_RES: F<IN_RMS, OUT_RES>(op, sm, red, cnts + i); break;                     \
        case IN_RELU2 * 4 + OUT_RES: F<IN_RELU2, OUT_RES>(op, sm, red, cnts + i); break;                 \
        case IN_RMS * 4 + OUT_LOGITS: F<IN_RMS, OUT_LOGITS>(op, sm, red, cnts + i); break;               \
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
#if defined(SPEC) && defined(SPEC_XG) && !defined(SW) && !defined(Q4)
// Global staging (op.xg, the _xg verify builds): only the MLP down projection (IN_SWIGLU or
// Dory's IN_RELU2, OUT_RES) uses it; the other builds leave op.xg unread.
#ifdef DORY
#define IN_DOWN IN_RELU2
#else
#define IN_DOWN IN_SWIGLU
#endif
#define XG_CASE(F)                                                                    \
    if (op.xg) {                                                                      \
        if (op.in_mode == IN_DOWN && op.out_mode == OUT_RES) F<IN_DOWN, OUT_RES, true>(op, sm, red, cnts + i); \
        else __trap();                                                                \
    } else
#else
#define XG_CASE(F)
#endif
#if defined(SPEC) && defined(HZ)
                XG_CASE(gemv_hz_t)
                GEMV_CASES(gemv_hz_t)
#elif defined(SPEC) && defined(SPLIT)
                XG_CASE(gemv_split_t)
                GEMV_CASES(gemv_split_t)
#elif defined(SPEC)
                XG_CASE(gemv_op_t)
                GEMV_CASES(gemv_op_t)
#elif defined(HZ)  // both paths in one kernel spill: a build has one or the other
                GEMV_CASES(gemv_hz)
#elif defined(SPLIT)  // all GEMVs: in one kernel with gemv_op it spills
                GEMV_CASES(gemv_split)
#else
                GEMV_CASES(gemv_op)
#endif
                break;
#ifdef SW
            case OP_CONV: conv_op(op); break;
            case OP_ATTN_G:
                if (KVZ_ON) {
                    if (op.i2 == 512) attn_g_op_z<2>(op, sm, red); else attn_g_op_z<1>(op, sm, red);
                } else {
                    if (op.i2 == 512) attn_g_op<2>(op, sm, red); else attn_g_op<1>(op, sm, red);
                }
                break;
            case OP_PLE: ple_op(op, red); break;
#elif defined(DORY)
            case OP_GDP: gdp_op(op, sm); break;
            case OP_SEAM: if (blockIdx.x == 0) seam_op(op, red); break;
            case OP_EMBED: if (blockIdx.x == 0) embed_op(op, sm); break;
#else
#ifdef SPEC
            case OP_DELTA: if (op.ts) delta_op_t(op, sm, red); else delta_op(op, sm, red); break;
#else
            case OP_DELTA: delta_op(op, sm, red); break;
#endif
#if !defined(SW) && !defined(Q4)
            // Verify builds: every token in one op (op.ts), a block each.
#ifdef SPEC
            case OP_MHC: if (blockIdx.x < SPEC_T) mhc_op(op, red, blockIdx.x); break;
#else
            case OP_MHC: if (blockIdx.x == 0) mhc_op(op, red, 0); break;
#endif
#endif
            case OP_ATTN: if (KVZ_ON) attn_std_op_z(op, sm, red); else attn_op(op, sm, red); break;
#endif
#ifdef Q4
            case OP_HCNORM: hcnorm_op(op, sm, red); break;
            case OP_PLE4: ple4_op(op, sm, red); break;
            case OP_MOE_UP: moe_up_op(op, sm, red); break;
#ifndef SPEC
            case OP_ASK: ask_op(op, sm); break;
#ifdef HZ
            case OP_PEEK:
                skip = peek_op(op, sm);
                break;
            case OP_TELL: tell_op(op, sm); break;
            case OP_COLLECT: collect_op(op, sm); break;
#endif
#endif
            case OP_MOE_DOWN: moe_down_op(op, sm, red); break;
            case OP_QSA: qsa_op(op, sm, red); break;
            case OP_QSA_SEL: qsa_sel_op(op, sm, red); break;
            case OP_QSA_GET: qsa_get_op(op); break;
            case OP_QSA_ATTN: qsa_attn_op(op, sm, red); break;
#endif
            case OP_ATTN_STD: if (KVZ_ON) attn_std_op_z(op, sm, red); else attn_std_op(op, sm, red); break;
            case OP_NOP: break;
            case OP_NORM: norm_op(op, red); break;
            case OP_FEED:
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    const int p = *(int*)op.p[1] + 1;
                    *(int*)op.p[1] = p;
                    if (p < op.i0) *(unsigned*)op.p[0] = ((const unsigned*)op.p[2])[p];
                }
                break;
            default: __trap();
        }
        if (i + 1 < nops) {
            l2_warm(ops[i + 1]);
#if defined(Q4) && defined(HZ) && !defined(SPEC)
            if (skip) {  // arrive at the barriers of those ops too
                if (threadIdx.x == 0) atomicAdd(bar, (unsigned long long)skip);
                if (times && blockIdx.x == 0 && threadIdx.x == 0)
                    for (int j = 0; j < skip; j++) times[i + 1 + j] = gtime();
                i += skip;
            }
#endif
#if defined(Q4) && !defined(SPEC)
            // The host may be waiting for the SSD: no need to keep the GPU busy and hot.
            grid_sync(bar, bar_base + (unsigned long long)(i + 1) * gridDim.x, op.type == OP_ASK ? ASK_NAP : 0);
#else
            grid_sync(bar, bar_base + (unsigned long long)(i + 1) * gridDim.x);
#endif
        }
        if (times && blockIdx.x == 0 && threadIdx.x == 0) times[i + 1] = gtime();
    }
}
#else
// The matrices of a DFlash drafter with --hz (dflash.rs): SPEC_T rows of K values at x, op.ts bytes
// between the rows of y. op.xg_t rows staged in shared memory, the others read from x.
extern "C" __global__ void __launch_bounds__(NT) df_hz_gemm(const Op* op, unsigned* cnt) {
    extern __shared__ float sm[];
    __shared__ float red[SPEC_T * WPB > 32 ? SPEC_T * WPB : 32];
    if (op->xg_t < SPEC_T) gemv_hz_t<IN_PLAIN, OUT_BF16, true>(*op, sm, red, cnt);
    else gemv_hz_t<IN_PLAIN, OUT_BF16>(*op, sm, red, cnt);
}
#endif

#if defined(SPEC) && SPEC_T == 4 && defined(HZ) && !defined(KVZ) && !defined(DORY)
// A compressed lm_head times SPEC_T rows of another model (a drafter's: dflash.rs), one pass over
// its weights as in verify. op: the verify's lm_head op with IN_PLAIN, x / y / p of the caller.
extern "C" __global__ void __launch_bounds__(NT) hz_rows(const Op* op, unsigned* cnt) {
    extern __shared__ float sm[];
    __shared__ float red[SPEC_T * WPB > 32 ? SPEC_T * WPB : 32];
    gemv_hz_t<IN_PLAIN, OUT_LOGITS>(*op, sm, red, cnt);
}
#endif

#ifndef SPEC  // verify builds stage packed inputs: their prefill kernels would be wrong
// ---------------------------------------------------------------------------
// Batched prefill (separate kernels, not part of mega_step). The host keeps one copy of
// every op per prompt token (own activation buffers, tok and pos); a GEMV of T tokens is
// pf_stage (inputs as bf16 rows X[T][K]) -> cuBLAS GEMM -> pf_finish (outputs); the other
// ops run in mega_step, token by token.

template <int IN>
__device__ void pf_stage1(const Op& op, float* xs, float* red, bf16* X) {
    stage_x<IN, true>(op, xs, red);  // staged values are bf16-exact
    const int K = op.K;
    if (PACKED(IN)) {
        for (int i = threadIdx.x; i < K / 2; i += NT) ((unsigned*)X)[i] = ((const unsigned*)xs)[i];
    } else {
        for (int i = threadIdx.x; i < K; i += NT) X[i] = f2bf(xs[i]);
    }
}

// Block t stages ops[t] into X + t * K.
extern "C" __global__ void __launch_bounds__(NT) pf_stage(const Op* ops, bf16* X) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    const Op& op = ops[blockIdx.x];
    bf16* x = X + (size_t)blockIdx.x * op.K;
    switch (op.in_mode) {
#if defined(Q4)
        case IN_PLAIN: pf_stage1<IN_PLAIN>(op, sm, red, x); break;
        case IN_GATED: pf_stage1<IN_GATED>(op, sm, red, x); break;
        case IN_HCUP: pf_stage1<IN_HCUP>(op, sm, red, x); break;
        case IN_HCMIX: pf_stage1<IN_HCMIX>(op, sm, red, x); break;
#elif defined(DORY)
        case IN_RMS: pf_stage1<IN_RMS>(op, sm, red, x); break;
        case IN_PLAIN: pf_stage1<IN_PLAIN>(op, sm, red, x); break;
        case IN_RELU2: pf_stage1<IN_RELU2>(op, sm, red, x); break;
#elif defined(SW)
        case IN_EMBED: pf_stage1<IN_EMBED>(op, sm, red, x); break;
        case IN_SANDWICH: pf_stage1<IN_SANDWICH>(op, sm, red, x); break;
        case IN_PLAIN: pf_stage1<IN_PLAIN>(op, sm, red, x); break;
        case IN_SWIGLU: pf_stage1<IN_SWIGLU>(op, sm, red, x); break;
        case IN_RMS: pf_stage1<IN_RMS>(op, sm, red, x); break;
        case IN_GEGLU: pf_stage1<IN_GEGLU>(op, sm, red, x); break;
#else
        case IN_EMBED: pf_stage1<IN_EMBED>(op, sm, red, x); break;
        case IN_RMS: pf_stage1<IN_RMS>(op, sm, red, x); break;
        case IN_GATED: pf_stage1<IN_GATED>(op, sm, red, x); break;
        case IN_PLAIN: pf_stage1<IN_PLAIN>(op, sm, red, x); break;
        case IN_SWIGLU: pf_stage1<IN_SWIGLU>(op, sm, red, x); break;
#endif
        default: __trap();
    }
}

// Y[t][n] (f32, row stride ldy) -> the output of ops[t] (grid.y = t), as store_row does.
extern "C" __global__ void pf_finish(const Op* ops, const float* Y, int ldy) {
    const Op& op = ops[blockIdx.y];
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= op.N) return;
    const float a = Y[(size_t)blockIdx.y * ldy + n];
    bf16* y = (bf16*)op.y;
    if (op.out_mode == OUT_BF16) {
        const float* bias = (const float*)op.p[6];
        y[n] = f2bf(bias ? a + bias[n] : a);
    } else if (op.out_mode == OUT_RES) {
#ifdef DORY
        const float* gate = (const float*)op.p[6];
        y[n] = f2bf(ldf(y + n) + (gate ? a * gate[n] : bfr(a)));
#else
        y[n] = f2bf(ldf(y + n) + bfr(a));
#endif
    } else {
        __trap();
    }
}

// Huffman matrix (HMat, K columns, split = split-K layout) -> BF16 row-major W[N][K].
// One thread per stream (slice s, row r of the group, lane), as hgemv.rs decode().
#ifndef BG  // (bs_join below)
#ifdef BS
// The exact weights of the rows [r0, r1) into W; low: their host bits, from row r0 on.
__device__ __forceinline__ void dequant_hmat(const HMat* mp, int K, int split, bf16* W, int gid, const unsigned char* low, long long r0, long long r1) {
#if BS > 3
    const unsigned char* ext = mp->ext;
#endif
#else
__device__ __forceinline__ void dequant_hmat(const HMat* mp, int K, int split, bf16* W, int gid) {
#endif
    const int nc = 32 * HR;
    const int s = gid / nc, c = gid % nc;
    const int S = mp->S, N = mp->N;
    if (s >= S) return;
    const unsigned char* lo = mp->lo;
    const unsigned short* lut = mp->lut;
    const int r = c / 32, lane = c % 32, kc = K / 8;
#ifdef HZ2
    unsigned i0[HR];
    hz2_start(mp->off, s, lane, i0);
    const unsigned* sw = mp->stream;
    const unsigned ib = r == 0 ? i0[0] : r == 1 ? i0[1] : r == 2 ? i0[2] : i0[3];
    const int sd = (r & 1) ? -32 : 32;
    auto wd = [&](int j) { const unsigned v = sw[ib + j * sd]; return (r & 1) ? __brev(v) : v; };
    unsigned long long buf = (unsigned long long)wd(0) << 32 | wd(1);
#else
    const unsigned* st = mp->stream + mp->off[s];
    unsigned long long buf = (unsigned long long)st[c] << 32 | st[nc + c];
#endif
    int cnt = 64, next = 2;
    // One chunk of 8 values = two refill groups of 4 codes (code length <= 8).
    auto chunk = [&](long long base) {
        unsigned v[8];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            if (cnt < 32) {
#ifdef HZ2
                buf |= (unsigned long long)wd(next) << (32 - cnt);
#else
                buf |= (unsigned long long)st[(size_t)nc * next + c] << (32 - cnt);
#endif
                next++;
                cnt += 32;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const unsigned ent = lut[buf >> 56];
                const int len = ent & 0xff;
                buf <<= len;
                cnt -= len;
                v[h * 4 + e] = ent & 0xff00;
            }
        }
#ifdef BS
        if (base < r0 * K || base >= r1 * K) return;
        const LowC lc = low_ld(lo + LO_AT(base) LOW_PASS);
        base -= r0 * K;
        const uint2 l = low_rest(low, base / 8);
        const unsigned lw[2] = {low_top(lc, 0) | l.x, low_top(lc, 1) | l.y};
#else
        if (base < 0) return;
        const uint2 l = *(const uint2*)(lo + base);
        const unsigned lw[2] = {l.x, l.y};
#endif
        unsigned o[4];
#pragma unroll
        for (int e = 0; e < 8; e += 2)
            o[e / 2] = (v[e] | (lw[e / 4] >> (8 * (e & 3)) & 0xff)) | (v[e + 1] | (lw[e / 4] >> (8 * ((e + 1) & 3)) & 0xff)) << 16;
        *(uint4*)(W + base) = make_uint4(o[0], o[1], o[2], o[3]);
    };
    if (split) {
        const int nu = K / 256;
        const long long V = (long long)(N / HR) * nu;
        const long long v0 = s * V / S, v1 = (s + 1) * V / S;
        for (long long v = v0; v < v1; v++) chunk(((v / nu) * HR + r) * (long long)K + (lane + 32 * (v % nu)) * 8);
    } else {
        const long long G = N / HR, g0 = s * G / S, g1 = (s + 1) * G / S;
        for (long long j = ((g0 * kc) & ~31LL) + lane; j < g1 * kc; j += 32)
            chunk(j < g0 * kc ? -1 : ((j / kc) * HR + r) * (long long)K + (j % kc) * 8);
    }
}

#endif  // BG

#ifdef BG
// Bits of the corrections of a chunk's levels: a[i] = cell, nb[i] = bits.
__device__ __forceinline__ unsigned bg_fields(const unsigned (&b)[8], unsigned (&a)[8], unsigned (&nb)[8]) {
    unsigned tot = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int x = (int)b[i] - BG_HALF;
        a[i] = (unsigned)(x ^ (x >> 31));  // x < 0: -1 - x
        const int lg = 31 - __clz((int)a[i]);
        nb[i] = lg < 0 ? 10u : (unsigned)max(7 - lg, 0);
        tot += nb[i];
    }
    return tot;
}

// The exact weights of a chunk: its fields start at bit `at` of w.
__device__ __forceinline__ uint4 bg_weights(const unsigned (&b)[8], const unsigned (&a)[8], const unsigned (&nb)[8], const unsigned* w, unsigned at, unsigned step) {
    const unsigned* p = w + (at >> 5);
    unsigned w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];  // at most 80 bits, from any bit on
    w0 = __funnelshift_r(w0, w1, at), w1 = __funnelshift_r(w1, w2, at), w2 = __funnelshift_r(w2, w3, at);
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned f = w0 & ((1u << nb[i]) - 1);
        w0 = __funnelshift_r(w0, w1, nb[i]), w1 = __funnelshift_r(w1, w2, nb[i]), w2 >>= nb[i];
        unsigned mag;
        if (a[i] == 0) {
            const unsigned d = f >> 7, e = d == 7 || step < 1 + d ? 0u : step - 1 - d;
            mag = e << 7 | (f & 127u);
        } else {
            const int lg = 31 - __clz((int)a[i]);
            mag = ((step + lg) << 7) + (((a[i] << 8 >> (lg + 1)) & 127u) | f);
        }
        const unsigned x = (mag & 0x7fffu) | (b[i] < BG_HALF ? 0x8000u : 0u);
        if (i & 1) o[i >> 1] |= x << 16;
        else o[i >> 1] = x;
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

// One warp, after it wrote the weights [from, to) of a row: those the levels do not give back.
// w: the row's n correction words, the last one the count of the position | value << 16 before it.
__device__ __forceinline__ void bg_exceptions(const unsigned* w, unsigned n, bf16* row, unsigned from, unsigned to) {
    __syncwarp();
    const unsigned cnt = w[n - 1];
    for (unsigned i = threadIdx.x & 31; i < cnt; i += 32) {
        const unsigned e = w[n - 1 - cnt + i];
        if ((e & 0xffffu) >= from && (e & 0xffffu) < to) row[e & 0xffffu] = (bf16)(e >> 16);
    }
}

// bs_join's table entry of level b: bits 16.. the bits of its correction, below them the weight at
// step exponent 1 with a zero correction, a cell next to zero counted as the binade below cell 1.
__device__ __forceinline__ unsigned bg_join_entry(int b) {
    const int x = b - BG_HALF, a = x ^ (x >> 31);
    const unsigned fl = __float_as_uint((float)a);
    const unsigned mag = a ? (fl >> 16) - (126u << 7) : 0u, nb = a ? 134u - (fl >> 23) : 10u;
    return nb << 16 | (x < 0 ? 0x8000u : 0u) | mag;
}

// Exact rows [r0, r1) of a grid matrix, BF16 row-major from W on; low: their correction, from row
// r0 on. A block of 32 * HR threads per slice, from slice s0: a warp decodes the levels of one row
// of every group of its slice, 32 chunks side by side. A level gives the length of its correction,
// a scan over the warp the place of every chunk's.
extern "C" __global__ void __launch_bounds__(32 * HR) bs_join(const HMat* mp, int K, int split, bf16* W, const unsigned* low, int s0, long long r0, long long r1) {
    __shared__ unsigned lut[1 << HLB];       // code -> length | symbol << 10 (a level's high bits, << 8)
    __shared__ unsigned lev[2 * BG_HALF];    // bg_join_entry
    const int nc = 32 * HR;
    const int s = s0 + blockIdx.x, r = threadIdx.x / 32, lane = threadIdx.x % 32, kc = K / 8;
    const int S = mp->S, G = mp->N / HR;
    if (s >= S) return;
    const unsigned short* glut = mp->lut;
    for (int i = threadIdx.x; i < (1 << HLB); i += nc) {
        const unsigned t = __ldg(glut + i);
        lut[i] = (t & 0xffu) | (t & 0xff00u) << 2;
    }
    for (int i = threadIdx.x; i < 2 * BG_HALF; i += nc) lev[i] = bg_join_entry(i);
    __syncthreads();
    const unsigned char* lo = mp->lo;
    const unsigned* roff = mp->roff;
    unsigned i0[HR];
    hz2_start(mp->off, s, lane, i0);
    const unsigned ib = r == 0 ? i0[0] : r == 1 ? i0[1] : r == 2 ? i0[2] : i0[3];
    const bool back = r & 1;
    const long long sd = back ? -32 : 32;
    const unsigned* sw = mp->stream + ib;
    auto wd = [&]() { const unsigned v = __ldg(sw); sw += sd; return back ? __brev(v) : v; };
    unsigned hi = wd(), nx = wd();
    int cnt = 64;  // valid bits of hi:nx
    // The slice's chunks [js, je), group-major, in windows of 32 (lane = chunk % 32); before js
    // the first window holds dummy chunks.
    const long long V = (long long)G * (kc / 32);
    const long long js = split ? s * V / S * 32 : (long long)s * G / S * kc, je = split ? (s + 1) * V / S * 32 : (long long)(s + 1) * G / S * kc;
    if (js >= je) return;
    int g = (int)(js / kc);  // the row being decoded: row r of group g, its chunks from `from` on
    int from = (int)(js % kc);
    unsigned pos = split && from ? roff[mp->N + 1 + s * HR + r] : 0u;  // its bit at this window
    // Chunk numbers from the start of group g on: c0 = this window's lane 0, ce = the slice's end.
    int c0 = (int)((js & ~31LL) - (long long)g * kc), ce = (int)(je - (long long)g * kc);
    int cs = from;
    // Of the row's group and the next one: correction, step, output.
    const unsigned *cw0 = nullptr, *cw1 = nullptr;
    unsigned reb0 = 0, reb1 = 0;
    bf16 *out0 = W, *out1 = W;
    auto rows = [&](int gg, const unsigned*& cw, unsigned& reb, bf16*& out) {
        const long long row = (long long)gg * HR + r;
        const bool in = row >= r0 && row < r1;
        cw = in ? low + (roff[row] - roff[r0]) : nullptr;
        reb = in ? ((unsigned)__ldg(mp->step + row) - 1u) << 7 : 0u;
        out = W + (row - r0) * K;
    };
    rows(g, cw0, reb0, out0);
    rows(g + 1, cw1, reb1, out1);
    for (; c0 < ce; c0 += 32) {
        const int j = c0 + lane;
        const int end = min(kc, ce);
        const bool nxt = j >= end;  // the chunk belongs to the next row
        unsigned t[8], tot = 0;
#pragma unroll
        for (int e = 0; e < 8; e++) t[e] = 0;
        const int c = nxt ? j - kc : j;
        const bool mine = j >= cs && j < ce;
        if (j < ce) {
            unsigned v[8];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                // 4 codes take at most 32 bits: all of them are in hi, and hi is full here.
                unsigned at = HLB + 2;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const unsigned ent = *(const unsigned*)((const char*)lut + (__funnelshift_l(hi, hi, at) & (((1u << HLB) - 1) << 2)));
                    at += ent;
                    v[h * 4 + e] = ent;
                }
                const unsigned used = (at - (HLB + 2)) & 63u;
                cnt -= used;
                const unsigned long long b2 = ((unsigned long long)hi << 32 | nx) << used;
                hi = (unsigned)(b2 >> 32), nx = (unsigned)b2;
                if (cnt < 32) {
                    const unsigned w = wd();
                    hi |= __funnelshift_rc(w, 0u, cnt);
                    nx = __funnelshift_lc(0u, w, 32 - cnt);
                    cnt += 32;
                }
            }
            if (mine) {
                const LowC lc = low_ld(lo + LO_AT(((long long)(g + nxt) * HR + r) * K + c * 8));
                const unsigned l0 = low_w0(lc), l1 = low_w1(lc);
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const unsigned b = (v[e] >> 8 & 0x1fcu) | ((e < 4 ? l0 : l1) >> (8 * (e & 3) + 6) & 3u);
                    t[e] = lev[b];
                    tot += t[e] >> 16;
                }
            }
        }
        unsigned sum = tot;
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) {
            const unsigned x = __shfl_up_sync(0xffffffffu, sum, k);
            if (lane >= k) sum += x;
        }
        // Bits of this window that belong to the row.
        const int last = min(end - c0, 32) - 1;
        const unsigned mid = __shfl_sync(0xffffffffu, sum, last), all = __shfl_sync(0xffffffffu, sum, 31);
        const unsigned* cp = nxt ? cw1 : cw0;
        if (mine && cp) {
            const unsigned at = nxt ? sum - tot - mid : pos + sum - tot, rebase = nxt ? reb1 : reb0;
            const unsigned* p = cp + (at >> 5);
            unsigned w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];  // at most 80 bits, from any bit on
            w0 = __funnelshift_r(w0, w1, at), w1 = __funnelshift_r(w1, w2, at), w2 = __funnelshift_r(w2, w3, at);
            unsigned o[8], f[8], top = 0;
#pragma unroll
            for (int h = 0; h < 8; h += 4) {  // 4 fields: at most 40 bits, the last one from bit 30 on
                unsigned sh = 0;
#pragma unroll
                for (int i = h; i < h + 4; i++) {
                    const unsigned nb = t[i] >> 16;
                    f[i] = (i == h ? w0 : __funnelshift_r(w0, w1, sh)) & ((1u << nb) - 1);
                    sh += nb;
                    // Next to zero, bits 7.. of the field count binades down.
                    o[i] = t[i] + rebase + f[i] - ((f[i] & 0x380u) << 1);
                    top = max(top, f[i]);
                }
                if (h == 0) {
                    const bool far = sh >= 32;
                    const unsigned u0 = far ? w1 : w0, u1 = far ? w2 : w1, u2 = far ? 0u : w2;
                    w0 = __funnelshift_r(u0, u1, sh), w1 = __funnelshift_r(u1, u2, sh);
                }
            }
            if (top >= 0x380u || rebase < (7u << 7)) {  // rare: exponents that end at 0
#pragma unroll
                for (int i = 0; i < 8; i++)
                    if (t[i] >> 16 == 10u) {
                        const int d = f[i] >> 7;
                        o[i] = (t[i] & 0x8000u) | (d == 7 ? 0u : (unsigned)max((int)(rebase >> 7) - d, 0) << 7) | (f[i] & 127u);
                    }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) o[i] = __byte_perm(o[2 * i], o[2 * i + 1], 0x5410);
            reinterpret_cast<uint4*>(nxt ? out1 : out0)[c] = make_uint4(o[0], o[1], o[2], o[3]);
        }
        if (end > c0 + 32) {
            pos += all;
            continue;
        }
        if (cw0) {
            const long long row = (long long)g * HR + r;
            bg_exceptions(cw0, roff[row + 1] - roff[row], out0, cs * 8, (unsigned)end * 8);
        }
        pos = all - mid;
        cs = 0;
        g++;
        c0 -= kc, ce -= kc;
        if (c0 + 32 >= ce) break;
        cw0 = cw1, reb0 = reb1, out0 = out1;
        if (ce > kc) rows(g + 1, cw1, reb1, out1);
    }
}

// Exact embedding rows of toks[0 .. gridDim.x) into out, a block each; low: the correction of the
// whole matrix, mapped.
extern "C" __global__ void __launch_bounds__(NT) bs_embed(const HMat* mp, int K, const unsigned* toks, const unsigned* low, bf16* out) {
    extern __shared__ float sm[];
    const unsigned t = toks[blockIdx.x];
    hz_row<true>(mp, K, t, (bf16*)sm);
    __syncthreads();
    const int lane = threadIdx.x, kc = K >> 3;
    if (lane >= 32) return;
    const unsigned* w = low + mp->roff[t];
    const unsigned step = mp->step[t];
    out += (size_t)blockIdx.x * K;
    unsigned pos = 0;
    for (int c = lane; c < kc + lane; c += 32) {
        unsigned b[8], a[8], nb[8], tot = 0;
        if (c < kc) {
#pragma unroll
            for (int i = 0; i < 8; i++) b[i] = ((const bf16*)sm)[c * 8 + i];
            tot = bg_fields(b, a, nb);
        }
        unsigned sum = tot;
#pragma unroll
        for (int k = 1; k < 32; k <<= 1) {
            const unsigned x = __shfl_up_sync(0xffffffffu, sum, k);
            if (lane >= k) sum += x;
        }
        if (c < kc) reinterpret_cast<uint4*>(out)[c] = bg_weights(b, a, nb, w, pos + sum - tot, step);
        pos += __shfl_sync(0xffffffffu, sum, 31);
    }
    bg_exceptions(w, mp->roff[t + 1] - mp->roff[t], out, 0, K);
}
#endif

#ifdef BSPLIT
#ifdef BS
// Exact rows [r0, r1) of a bit-split matrix, BF16 row-major from W on: the VRAM bits joined with
// the host bits `low` (of row r0 on). 32 * HR threads per slice, from slice s0.
extern "C" __global__ void bs_join(const HMat* mp, int K, int split, bf16* W, const unsigned char* low, int s0, long long r0, long long r1) {
    dequant_hmat(mp, K, split, W, s0 * 32 * HR + blockIdx.x * blockDim.x + threadIdx.x, low, r0, r1);
}

// Exact embedding rows of toks[0 .. gridDim.x) into out, a block each; low: the host bits of
// the whole matrix, mapped.
extern "C" __global__ void __launch_bounds__(NT) bs_embed(const HMat* mp, int K, const unsigned* toks, const unsigned char* low, bf16* out) {
    extern __shared__ float sm[];
    const unsigned t = toks[blockIdx.x];
    const bf16* e = (const bf16*)sm;
    hz_row(mp, K, t, (bf16*)sm);
    __syncthreads();
    out += (size_t)blockIdx.x * K;
    const unsigned drop = (1u << (7 - BS)) - 1;
    for (int c = threadIdx.x; c < K / 8; c += NT) {
        const uint2 l = low_rest(low, (size_t)t * (K / 8) + c);
#pragma unroll
        for (int i = 0; i < 8; i++) out[c * 8 + i] = (bf16)((e[c * 8 + i] & ~drop) | (((i < 4 ? l.x : l.y) >> (8 * (i & 3))) & 0xff));
    }
}

#endif  // BS

// Greedy tokens of gridDim.x rows of n logits (`stride` bytes apart), chosen as logits_tail does.
extern "C" __global__ void __launch_bounds__(NT) bs_argmax(const float* logits, long long stride, int n, unsigned* out) {
    __shared__ float sv[NT];
    __shared__ int si[NT];
    const float* l = (const float*)((const char*)logits + blockIdx.x * stride);
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += NT)
        if (l[i] > best || (l[i] == best && i < bi)) { best = l[i]; bi = i; }
    sv[threadIdx.x] = best;
    si[threadIdx.x] = bi;
    __syncthreads();
    if (threadIdx.x) return;
    for (int k = 1; k < NT; k++)
        if (sv[k] > best || (sv[k] == best && si[k] < bi)) { best = sv[k]; bi = si[k]; }
    out[blockIdx.x] = (unsigned)bi;
}
#else
#ifdef HZ
// Row *tok of a compressed embedding, exact BF16 (a draft model's input: assist.rs).
extern "C" __global__ void __launch_bounds__(NT) hz_embed(const HMat* mp, int K, const unsigned* tok, bf16* out) {
    extern __shared__ float sm[];
    hz_row(mp, K, *tok, (bf16*)sm);
    __syncthreads();
    for (int c = threadIdx.x; c < K / 8; c += NT) reinterpret_cast<uint4*>(out)[c] = reinterpret_cast<const uint4*>(sm)[c];
}

#endif
extern "C" __global__ void pf_dequant(const HMat* mp, int K, int split, bf16* W) {
    dequant_hmat(mp, K, split, W, blockIdx.x * blockDim.x + threadIdx.x);
}

// Matrices mp[list[j]] (blockIdx.y = j, same shape and slices, no split) into W + j * stride.
extern "C" __global__ void pf_dequant_n(const HMat* mp, const int* list, int K, bf16* W, long long stride) {
    dequant_hmat(mp + list[blockIdx.y], K, 0, W + blockIdx.y * stride, blockIdx.x * blockDim.x + threadIdx.x);
}
#endif  // BSPLIT

#ifndef SW
// delta_op over T tokens (ops[t], token-major): block = work item (value head h, column
// group g), its 128 x 32 slice of S stays in registers across the tokens. The conv inputs
// of earlier tokens come from the ring (read once) and then from registers: the ring is
// not written here (pf_delta_ring does it after), so no block depends on another.
extern "C" __global__ void __launch_bounds__(NT) pf_delta(const Op* ops, int T) {
    const Op& op0 = ops[0];
    const int nh = op0.i0, rep = nh / op0.i1, kd = op0.i1 * DH, vd = nh * DH, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float* ring = (const float*)op0.p[0];
    const float* cw = (const float*)op0.p[1];
    __shared__ float qs[128], ks[128], vs[32], part[8 * 32], sc[2];
    const int item = blockIdx.x, h = item >> 2, g = item & 3, kh = h / rep;
    float s[16];
    {
        const float* S0 = delta_col(op0, item);
#pragma unroll
        for (int r = 0; r < 16; r++) s[r] = __ldcg(S0 + r * DH);
    }
    const int c = t < 128 ? kh * DH + t : kd + kh * DH + (t - 128);
    const int cv = 2 * kd + h * DH + g * 32 + (t & 31);
    const int pos0 = __ldcg((const int*)op0.p[4]);
    // Inputs at pos - 3, pos - 2, pos - 1 (ring slot (pos + i) & 3 holds pos - 4 + i).
    float hq[3], hv[3];
    {
        const float4 r = __ldcg(reinterpret_cast<const float4*>(ring + c * 4));
#pragma unroll
        for (int i = 0; i < 3; i++) hq[i] = ring_at(r, (pos0 + 1 + i) & 3);
        const float4 rv = __ldcg(reinterpret_cast<const float4*>(ring + cv * 4));
#pragma unroll
        for (int i = 0; i < 3; i++) hv[i] = ring_at(rv, (pos0 + 1 + i) & 3);
    }
    const float wq[4] = {cw[c * 4], cw[c * 4 + 1], cw[c * 4 + 2], cw[c * 4 + 3]};
    const float wv[4] = {cw[cv * 4], cw[cv * 4 + 1], cw[cv * 4 + 2], cw[cv * 4 + 3]};
    for (int tt = 0; tt < T; tt++) {
        const Op& op = ops[tt];
        const bf16* proj = (const bf16*)op.x;
        float x = ldf(proj + c);
        float val = bfr(silu(bfr(conv4(wq, hq[0], hq[1], hq[2], x))));
        hq[0] = hq[1]; hq[1] = hq[2]; hq[2] = x;
        float ss = warp_sum(val * val);
        if (lane == 0) part[w] = ss;
        if (t < 32) {
            float xv = ldf(proj + cv);
            vs[t] = bfr(silu(bfr(conv4(wv, hv[0], hv[1], hv[2], xv))));
            hv[0] = hv[1]; hv[1] = hv[2]; hv[2] = xv;
        }
        if (t == 0) {
            const bf16* ba = proj + 2 * kd + 2 * vd;
            float b = ldf(ba + h), a = ldf(ba + nh + h);
            float xx = a + ((const float*)op.p[3])[h];
            float sp = fmaxf(xx, 0.0f) + log1pf(expf(-fabsf(xx)));
            sc[0] = expf(((const float*)op.p[2])[h] * sp);
            sc[1] = bfr(sigm(b));
        }
        __syncthreads();
        float tot = t < 128 ? part[0] + part[1] + part[2] + part[3] : part[4] + part[5] + part[6] + part[7];
        if (t < 128) qs[t] = val * rsqrtf(tot + 1e-6f) * rsqrtf((float)DH);
        else ks[t - 128] = val * rsqrtf(tot + 1e-6f);
        __syncthreads();
        const float decay = sc[0], beta = sc[1];
        float kvp = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; r++) {
            s[r] = __fmul_rn(s[r], decay);  // pinned as in delta_op_t: --bit-split replays its tokens here
            kvp = __fmaf_rn(s[r], ks[w * 16 + r], kvp);
        }
        part[w * 32 + lane] = kvp;
        __syncthreads();
        float kv = 0.0f;
#pragma unroll
        for (int k = 0; k < WPB; k++) kv += part[k * 32 + lane];
        float delta = (vs[lane] - kv) * beta;
        __syncthreads();
        float o_ = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; r++) {
            s[r] = __fmaf_rn(ks[w * 16 + r], delta, s[r]);
            o_ = __fmaf_rn(s[r], qs[w * 16 + r], o_);
        }
        part[w * 32 + lane] = o_;
        __syncthreads();
        if (w == 0) {
            float o = 0.0f;
#pragma unroll
            for (int k = 0; k < WPB; k++) o += part[k * 32 + lane];
            ((bf16*)op.y)[h * DH + g * 32 + lane] = f2bf(o);
        }
        __syncthreads();
    }
    float* S = (float*)op0.W + (size_t)h * DH * DH + g * 32 + lane;
#pragma unroll
    for (int r = 0; r < 16; r++) S[(w * 16 + r) * DH] = s[r];
}

// After pf_delta: the conv ring of every channel gets the inputs of the last min(T, 4) tokens.
extern "C" __global__ void pf_delta_ring(const Op* ops, int T) {
    const Op& op0 = ops[0];
    const int conv = 2 * op0.i1 * DH + op0.i0 * DH;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv) return;
    float* ring = (float*)op0.p[0];
    for (int tt = max(0, T - 4); tt < T; tt++) {
        const int pos = __ldcg((const int*)ops[tt].p[4]);
        ring[c * 4 + (pos & 3)] = ldf((const bf16*)ops[tt].x + c);
    }
}
#endif

// Batched attention (after pf_attn_kq has cached every token's k / v and stored its scaled
// q in qbuf [T][nh][hd]). A block takes FQ queries (token, q head) of kv head blockIdx.x
// (tile blockIdx.y of the T * rep queries, token-major), QW per warp, and walks the keys in
// tiles of FKT staged in shared memory: lane j scores key j, then the warp accumulates p * v
// with each lane owning hd / 32 dims. GATED: attn_op (Qwen3.5), else attn_std_op. Same
// math, summed in another order.
// KIND: 0 = attn_std_op, 1 = attn_op (GATED), 2 = attn_g_op (Gemma 4, no output gate).
// QW queries per warp (2 for head_dim 512, and for 256 where 64 KB is the limit: shared memory).
#define FKT 32
template <int KIND, int HD, int QW>
__device__ void pf_flash(const Op* ops, const float* qbuf, int T, float* sm) {
    constexpr bool GATED = KIND == 1;
    constexpr int FQ = WPB * QW, DPL = HD / 32, KW = HD / 2 + 2;  // dims per lane; K row stride in words
    const Op& op0 = ops[0];
    const int nh = op0.i0, nkv = op0.i1, rep = nh / nkv, maxt = op0.N, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int kh = blockIdx.x, q0 = blockIdx.y * FQ, nq = min(FQ, T * rep - q0);
    float* qs = sm;                          // FQ x HD
    unsigned* ks = (unsigned*)(qs + FQ * HD);  // FKT x KW words
    unsigned* vs = ks + FKT * KW;            // FKT x HD / 2 words
    __shared__ int jlo[FQ], jhi[FQ];
    for (int i = t; i < nq * HD / 4; i += NT) {
        const int qi = i / (HD / 4), c = i % (HD / 4);
        const int tt = (q0 + qi) / rep, h = kh * rep + (q0 + qi) % rep;
        reinterpret_cast<float4*>(qs)[i] = __ldcg(reinterpret_cast<const float4*>(qbuf + ((size_t)tt * nh + h) * HD) + c);
    }
    if (t < nq) {
        const int tt = (q0 + t) / rep;
        const Op& op = ops[tt];
        const int pos = __ldcg((const int*)op.p[3]);
        jhi[t] = pos + 1;
        jlo[t] = (!GATED && op.K > 0) ? max(0, pos + 1 - op.K) : 0;
    }
    __syncthreads();
    int lo[QW], hi[QW];
#pragma unroll
    for (int e = 0; e < QW; e++) {
        const int qi = w * QW + e;
        lo[e] = qi < nq ? jlo[qi] : 0;
        hi[e] = qi < nq ? jhi[qi] : 0;
    }
    const bool any = w * QW < nq;
    const int jmin = jlo[0], jmax = jhi[nq - 1], rb = ring_base(jmin, maxt);
    const bf16* Kc = (const bf16*)op0.p[4] + (size_t)kh * maxt * HD;
    const bf16* Vc = (const bf16*)op0.p[5] + (size_t)kh * maxt * HD;
    float m[QW], ssum[QW], acc[QW][DPL];
#pragma unroll
    for (int e = 0; e < QW; e++) {
        m[e] = -INFINITY;
        ssum[e] = 0.0f;
#pragma unroll
        for (int k = 0; k < DPL; k++) acc[e][k] = 0.0f;
    }
    for (int j0 = jmin; j0 < jmax; j0 += FKT) {
        __syncthreads();  // the previous tile is consumed
        for (int i = t; i < FKT * HD / 8; i += NT) {
            const int r = i / (HD / 8), c = i % (HD / 8), j = j0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (j < jmax) {
                const int jr = ring_row(j, rb, maxt);
                if (KVZ_ON) {
                    const Kvz kz = kvz_cache(op0.p[4], nkv, maxt, HD), vz = kvz_cache(op0.p[5], nkv, maxt, HD);
                    const size_t sr = kvz_sub(kz, (size_t)kh * maxt + jr, HD, 8 * c);
                    kv = kvz_load8(kz, sr, 8 * c % kz.hd);
                    vv = kvz_load8(vz, sr, 8 * c % kz.hd);
                } else {
                    kv = __ldcg(reinterpret_cast<const uint4*>(Kc + (size_t)jr * HD) + c);
                    vv = __ldcg(reinterpret_cast<const uint4*>(Vc + (size_t)jr * HD) + c);
                }
            }
            reinterpret_cast<uint2*>(ks + r * KW)[2 * c] = make_uint2(kv.x, kv.y);
            reinterpret_cast<uint2*>(ks + r * KW)[2 * c + 1] = make_uint2(kv.z, kv.w);
            reinterpret_cast<uint4*>(vs + r * (HD / 2))[c] = vv;
        }
        __syncthreads();
        if (!any) continue;
        // Scores: lane = key, 4 dims per step.
        float sc[QW];
#pragma unroll
        for (int e = 0; e < QW; e++) sc[e] = 0.0f;
        const uint2* kr = reinterpret_cast<const uint2*>(ks + lane * KW);
#pragma unroll 4
        for (int c = 0; c < HD / 4; c++) {
            const uint2 u = kr[c];
            const float k0 = __uint_as_float(u.x << 16), k1 = __uint_as_float(u.x & 0xffff0000u);
            const float k2 = __uint_as_float(u.y << 16), k3 = __uint_as_float(u.y & 0xffff0000u);
#pragma unroll
            for (int e = 0; e < QW; e++) {
                const float4 q = reinterpret_cast<const float4*>(qs + (w * QW + e) * HD)[c];
                sc[e] = fmaf(k3, q.w, fmaf(k2, q.z, fmaf(k1, q.y, fmaf(k0, q.x, sc[e]))));
            }
        }
        const int j = j0 + lane;
        float p[QW];
#pragma unroll
        for (int e = 0; e < QW; e++) {
            const bool ok = j >= lo[e] && j < hi[e];
            const float x = ok ? sc[e] : -INFINITY;
            const float mn = fmaxf(m[e], warp_max(x));
            // A tile can hold no key of a query (window, causal): then mn may stay -inf.
            const float corr = mn == -INFINITY ? 1.0f : expf(m[e] - mn);
            p[e] = ok ? expf(x - mn) : 0.0f;
            ssum[e] = ssum[e] * corr + warp_sum(p[e]);
            m[e] = mn;
#pragma unroll
            for (int k = 0; k < DPL; k++) acc[e][k] *= corr;
        }
        // p * v: lane owns dims lane * DPL ..
        const int nk = min(FKT, jmax - j0);
        for (int r = 0; r < nk; r++) {
            float v[DPL];
            if (DPL % 2 == 0) {
                const unsigned* vr = vs + r * (HD / 2) + lane * (DPL / 2);
#pragma unroll
                for (int k = 0; k < DPL / 2; k++) {
                    const unsigned u = vr[k];
                    v[2 * k] = __uint_as_float(u << 16);
                    v[2 * k + 1] = __uint_as_float(u & 0xffff0000u);
                }
            } else {  // head_dim 96: 3 dims per lane
                const unsigned short* vr = reinterpret_cast<const unsigned short*>(vs + r * (HD / 2)) + lane * DPL;
#pragma unroll
                for (int k = 0; k < DPL; k++) v[k] = __uint_as_float((unsigned)vr[k] << 16);
            }
#pragma unroll
            for (int e = 0; e < QW; e++) {
                const float x = __shfl_sync(0xffffffffu, p[e], r);
#pragma unroll
                for (int k = 0; k < DPL; k++) acc[e][k] = fmaf(x, v[k], acc[e][k]);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < QW; e++) {
        const int qi = w * QW + e;
        if (qi >= nq) break;
        const int tt = (q0 + qi) / rep, h = kh * rep + (q0 + qi) % rep;
        const Op& op = ops[tt];
        const bf16* proj = (const bf16*)op.x;
        bf16* y = (bf16*)op.y + h * HD;
#pragma unroll
        for (int k = 0; k < DPL; k++) {
            const int d = lane * DPL + k;
            const float o = acc[e][k] / ssum[e];
            if (GATED) y[d] = f2bf(bfr(o) * bfr(sigm(ldf(proj + h * 2 * HD + HD + d))));
            else if (KIND == 2) y[d] = f2bf(o);
            else y[d] = op.i4 ? f2bf(bfr(o) * bfr(sigm(ldf(proj + (nh + 2 * nkv) * HD + (op.i4 == 2 ? h * HD + d : h))))) : f2bf(o);
        }
    }
}

// qw: queries per warp, 4 or 2 (head_dim 512 always 2), as the host sized the tiles.
extern "C" __global__ void __launch_bounds__(NT) pf_attn_q(const Op* ops, const float* qbuf, int T, int qw) {
    extern __shared__ float sm[];
#ifndef SW
    if (ops[0].type == OP_ATTN) {
        if (qw == 4) pf_flash<1, 256, 4>(ops, qbuf, T, sm); else pf_flash<1, 256, 2>(ops, qbuf, T, sm);
        return;
    }
#else
    if (ops[0].type == OP_ATTN_G) {
        if (ops[0].i2 == 512) pf_flash<2, 512, 2>(ops, qbuf, T, sm);
        else if (qw == 4) pf_flash<2, 256, 4>(ops, qbuf, T, sm);
        else pf_flash<2, 256, 2>(ops, qbuf, T, sm);
        return;
    }
#endif
    switch (ops[0].i2) {
        case 64: pf_flash<0, 64, 4>(ops, qbuf, T, sm); break;
        case 96: pf_flash<0, 96, 4>(ops, qbuf, T, sm); break;
        case 128: pf_flash<0, 128, 4>(ops, qbuf, T, sm); break;
        case 256:
            if (qw == 4) pf_flash<0, 256, 4>(ops, qbuf, T, sm); else pf_flash<0, 256, 2>(ops, qbuf, T, sm);
            break;
        default: __trap();
    }
}

#ifdef SW
// pf_attn_kq for Gemma 4 (attn_g_op's k / v and q, head_dim 256 * CH): block x < nkv
// caches k / v of kv head x (not with shared KV), else stores q of head x - nkv.
template <int CH>
__device__ void pf_kq_g(const Op& op, float* sm, float* red, float* qbuf) {
    constexpr int hd = NT * CH;
    const int nh = op.i0, nkv = op.i1, t = threadIdx.x, pos = __ldcg((const int*)op.p[3]);
    const bf16* proj = (const bf16*)op.x;
    float* buf = sm + 512;
    const float* inv_freq = (const float*)op.p[2];
    if ((int)blockIdx.x < nkv) {
        if (op.i3 & 4) return;  // shared KV: the donor's cache
        const int kh = blockIdx.x;
        const bf16* kp = proj + nh * hd;
        float k[CH], v[CH];
#pragma unroll
        for (int c = 0; c < CH; c++) {
            k[c] = ldf(kp + kh * hd + t + c * NT);
            v[c] = ldf(kp + nkv * hd + kh * hd + t + c * NT);
        }
        norm_rope_g<CH>(k, (const float*)op.p[1], true, op.f0, hd, inv_freq, pos, buf, red);
        if (op.i3 & 2) norm_rope_g<CH>(v, nullptr, false, op.f0, hd, inv_freq, pos, buf, red);
#pragma unroll
        for (int c = 0; c < CH; c++) {
            if (KVZ_ON) {  // sub-row c of 256 (kvz_cache)
                const size_t r = ((size_t)kh * op.N + pos % op.N) * CH + c;
                kvz_store(kvz_cache(op.p[4], nkv, op.N, hd), r, f2bf(k[c]));
                kvz_store(kvz_cache(op.p[5], nkv, op.N, hd), r, f2bf(v[c]));
            } else {
                const size_t o = ((size_t)kh * op.N + pos % op.N) * hd + t + c * NT;
                ((bf16*)op.p[4])[o] = f2bf(k[c]);
                ((bf16*)op.p[5])[o] = f2bf(v[c]);
            }
        }
        return;
    }
    const int h = blockIdx.x - nkv;
    float q[CH];
#pragma unroll
    for (int c = 0; c < CH; c++) q[c] = ldf(proj + h * hd + t + c * NT);
    norm_rope_g<CH>(q, (const float*)op.p[0], true, op.f0, hd, inv_freq, pos, buf, red);
#pragma unroll
    for (int c = 0; c < CH; c++) qbuf[((size_t)blockIdx.y * nh + h) * hd + t + c * NT] = q[c] * op.f1;
}
#endif

// Before pf_attn_q, block (x, token blockIdx.y): x < nkv caches k / v of kv head x; else
// stores the normed, rotated q of head x - nkv, times the score scale, to qbuf [T][nh][hd].
extern "C" __global__ void __launch_bounds__(NT) pf_attn_kq(const Op* ops, float* qbuf) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    const Op& op = ops[blockIdx.y];
    const int nh = op.i0, nkv = op.i1, t = threadIdx.x;
    float* buf = sm + 256;
    const bf16* proj = (const bf16*)op.x;
    const int pos = __ldcg((const int*)op.p[3]);
#ifdef SW
    if (op.type == OP_ATTN_G) {
        if (op.i2 == 512) pf_kq_g<2>(op, sm, red, qbuf); else pf_kq_g<1>(op, sm, red, qbuf);
        return;
    }
#endif
    if (blockIdx.x < nkv) {
        const int h = blockIdx.x * (nh / nkv);
#ifndef SW
        if (op.type == OP_ATTN) {
            if (KVZ_ON) attn_head<1, true>(op, sm, red, h); else attn_head<1>(op, sm, red, h);
            return;
        }
#endif
        if (KVZ_ON) attn_std_head<1, true>(op, sm, red, h); else attn_std_head<1>(op, sm, red, h);
        return;
    }
    const int h = blockIdx.x - nkv;
#ifndef SW
    if (op.type == OP_ATTN) {
        const int hd = NT;
        const float q = bfr(rms_rope(ldf(proj + h * 2 * hd + t), (const float*)op.p[0], op.f0, t, hd, op.i2, (const float*)op.p[2], pos, buf, red, op.f2));
        qbuf[((size_t)blockIdx.y * nh + h) * hd + t] = q * op.f1;
        return;
    }
#endif
    const int hd = op.i2;
    const float qx = t < hd ? ldf(proj + h * hd + t) : 0.0f;
    const float q = norm_rope(qx, (const float*)op.p[0], op.f0, t, hd, (const float*)op.p[2], pos, buf, red, op.i3);
    if (t < hd) qbuf[((size_t)blockIdx.y * nh + h) * hd + t] = q * op.f1;
}
#endif  // !SPEC
