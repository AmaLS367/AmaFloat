// AmaFloat megakernel: one persistent cooperative launch per decode step.
//
// The host builds a table of ops (GEMVs, DeltaNet, attention; lm_head ends in argmax). Every block
// walks the table; a grid barrier separates ops. Before waiting at a barrier each
// warp already loads the weights it will need in the next GEMV, so DRAM keeps
// streaming across op boundaries instead of draining and refilling ~150 times.
//
// Data written inside the kernel (activations, states, KV cache) is read with
// ld.global.cg (L2, never a stale L1 line); weights use the read-only path.

#include "common.cuh"

#define NT 256      // threads per block
#define WPB (NT / 32)
#define ROWS 2      // GEMV rows per warp
#define UNROLL 4    // 16-byte loads in flight per row per lane

enum { OP_GEMV = 0, OP_DELTA = 1, OP_ATTN = 2, OP_NOP = 5 };
enum { IN_PLAIN = 0, IN_RMS = 1, IN_SWIGLU = 2, IN_GATED = 3, IN_EMBED = 4 };
enum { OUT_BF16 = 0, OUT_RES = 1, OUT_LOGITS = 2 };

struct Op {
    int type, in_mode, out_mode, N, K, i0, i1, i2;
    float f0, f1;
    const bf16* W;
    const void* x;
    void* y;
    const void* p[7];
};

__device__ __forceinline__ float ldf(const bf16* p) { return bf2f(__ldcg(p)); }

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

// Register-array views without taking addresses (which would force local memory).
// Float r (0..15) of DeltaNet item k lives in v[2k + (r >> 3)][(r >> 2) & 1], component r & 3.
__device__ __forceinline__ unsigned& comp(uint4& q, int e) { return e == 0 ? q.x : e == 1 ? q.y : e == 2 ? q.z : q.w; }

// Before a barrier: load what the next op will need that cannot change meanwhile.
// GEMV: the first UNROLL chunks of this warp's first row pair (weights).
// DeltaNet: the S columns of this block's first two work items (S is only written
// by that op). Returns what was loaded: 0 nothing, 1 GEMV, 2 + n DeltaNet items.
__device__ __forceinline__ int prefetch(const Op& op, uint4 (&v)[UNROLL][ROWS]) {
    if (op.type == OP_DELTA) {
        int n = 0;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int item = blockIdx.x + k * gridDim.x;
            if (item < op.i0 * 4) {
                const float* S = delta_col(op, item);
#pragma unroll
                for (int r = 0; r < 16; r++) comp(v[2 * k + (r >> 3)][(r >> 2) & 1], r & 3) = __float_as_uint(__ldcg(S + r * DH));
                n++;
            }
        }
        return 2 + n;
    }
    if (op.type != OP_GEMV) return 0;
    int base = first_row(), lane = threadIdx.x & 31, kc = op.K >> 3;
    if (base >= op.N) return 0;
#pragma unroll
    for (int u = 0; u < UNROLL; u++) {
        int c = lane + u * 32;
#pragma unroll
        for (int r = 0; r < ROWS; r++)
            if (c < kc) v[u][r] = __ldg(reinterpret_cast<const uint4*>(op.W + (size_t)min(base + r, op.N - 1) * op.K) + c);
    }
    return 1;
}

__device__ __forceinline__ void unpack8(uint4 w, float* f) {
    f[0] = __uint_as_float(w.x << 16); f[1] = __uint_as_float(w.x & 0xffff0000u);
    f[2] = __uint_as_float(w.y << 16); f[3] = __uint_as_float(w.y & 0xffff0000u);
    f[4] = __uint_as_float(w.z << 16); f[5] = __uint_as_float(w.z & 0xffff0000u);
    f[6] = __uint_as_float(w.w << 16); f[7] = __uint_as_float(w.w & 0xffff0000u);
}

#define XCH 2  // 16-byte chunks of x per thread: K <= NT * 8 * XCH = 4096

// Stage the GEMV input into shared memory as f32. All loads are 16-byte vectors
// issued up front: this runs right after a grid barrier, on the critical path.
template <int IN>
__device__ void stage_x(const Op& op, float* xs, float* red) {
    const int K = op.K, kc = K >> 3, t = threadIdx.x;
    const float eps = op.f0;
    const uint4* x = (const uint4*)op.x;
    uint4 a[XCH], b[XCH];
    if (IN == IN_EMBED) x += (size_t)__ldcg((const unsigned*)op.p[0]) * kc;
#pragma unroll
    for (int j = 0; j < XCH; j++) {
        int c = t + j * NT;
        if (c < kc) {
            a[j] = IN == IN_EMBED ? __ldg(x + c) : __ldcg(x + c);
            if (IN == IN_SWIGLU) b[j] = __ldcg(x + kc + c);
            if (IN == IN_GATED) b[j] = __ldcg((const uint4*)op.p[0] + c);
        }
    }
    if (IN == IN_EMBED && blockIdx.x == 0)  // the embedding row also seeds the residual stream
#pragma unroll
        for (int j = 0; j < XCH; j++)
            if (t + j * NT < kc) ((uint4*)op.p[1])[t + j * NT] = a[j];

    if (IN == IN_RMS || IN == IN_EMBED) {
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
        float inv = rsqrtf(block_sum(ss, red) / (float)K + eps);
        const float* w1 = (const float*)op.p[2];
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            int c = t + j * NT;
            if (c < kc) {
                float f[8];
                unpack8(a[j], f);
#pragma unroll
                for (int e = 0; e < 8; e++) xs[c * 8 + e] = bfr(f[e] * inv * w1[c * 8 + e]);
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
                    xs[i] = bfr(bfr(f[e] * inv) * w[i & 127] * silu(z[e]));
                }
        }
    } else {
#pragma unroll
        for (int j = 0; j < XCH; j++) {
            int c = t + j * NT;
            if (c < kc) {
                float f[8], u[8];
                unpack8(a[j], f);
                if (IN == IN_SWIGLU) unpack8(b[j], u);
#pragma unroll
                for (int e = 0; e < 8; e++) xs[c * 8 + e] = IN == IN_SWIGLU ? bfr(bfr(silu(f[e])) * u[e]) : f[e];
            }
        }
    }
    __syncthreads();
}

template <int IN, int OUT>
__device__ void gemv_op(const Op& op, uint4 (&v)[UNROLL][ROWS], int pre, float* xs, float* red) {
    bool have = pre == 1;
    stage_x<IN>(op, xs, red);
    const int N = op.N, K = op.K, kc = K >> 3, lane = threadIdx.x & 31;
    const int stride = gridDim.x * WPB * ROWS;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int base = first_row(); base < N; base += stride) {
        const uint4* wr[ROWS];
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            wr[r] = reinterpret_cast<const uint4*>(op.W + (size_t)min(base + r, N - 1) * K);
            acc[r] = 0.0f;
        }
        for (int c0 = lane; c0 < kc; c0 += 32 * UNROLL) {
            if (!have) {
#pragma unroll
                for (int u = 0; u < UNROLL; u++) {
                    int c = c0 + u * 32;
#pragma unroll
                    for (int r = 0; r < ROWS; r++)
                        if (c < kc) v[u][r] = __ldg(wr[r] + c);
                }
            }
            have = false;
#pragma unroll
            for (int u = 0; u < UNROLL; u++) {
                int c = c0 + u * 32;
                if (c < kc) {
                    const float* xp = xs + c * 8;
#pragma unroll
                    for (int r = 0; r < ROWS; r++) acc[r] += dot8(v[u][r], xp);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            float a = warp_sum(acc[r]);
            int row = base + r;
            if (row < N) {
                if (OUT == OUT_LOGITS) {
                    float l = bfr(a);
                    if (lane == 0) ((float*)op.y)[row] = l;
                    if (l > best) { best = l; bi = row; }  // rows increase per warp
                } else if (lane == 0) {
                    bf16* y = (bf16*)op.y;
                    if (OUT == OUT_BF16) y[row] = f2bf(a);
                    else y[row] = f2bf(ldf(y + row) + bfr(a));
                }
            }
        }
    }
    if (OUT == OUT_LOGITS) {  // per-block argmax partial: p3 = values, p4 = indices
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
}

// ---------------------------------------------------------------------------
// Gated DeltaNet. Work item = (head, group of 32 value columns): 4 items per head.
// x = proj [qkv | z | b | a]; y = core output o (bf16, gated norm happens in out_proj);
// W = S state f32 [nh][128][128]; p0 = conv ring [conv_dim][4] (slot = pos % 4);
// p1 = conv weight [conv_dim][4]; p2 = -exp(A_log); p3 = dt_bias; p4 = pos; i0 = nh.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float conv_ring(float x, float* st, const float* w, int pos, bool write) {
    float o = w[0] * __ldcg(st + ((pos + 1) & 3)) + w[1] * __ldcg(st + ((pos + 2) & 3)) +
              w[2] * __ldcg(st + ((pos + 3) & 3)) + w[3] * x;
    if (write) st[pos & 3] = x;
    return bfr(silu(bfr(o)));
}

__device__ void delta_op(const Op& op, uint4 (&pv)[UNROLL][ROWS], int pre, float* sm, float* red) {
    const int nh = op.i0, kd = nh * DH, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const bf16* proj = (const bf16*)op.x;
    float* ring = (float*)op.p[0];
    const float* cw = (const float*)op.p[1];
    const int pos = __ldcg((const int*)op.p[4]);
    float* qs = sm;            // 128
    float* ks = sm + 128;      // 128
    float* vs = sm + 256;      // 32
    float* part = sm + 288;    // 8 x 32
    float* sc = sm + 544;      // decay, beta

    for (int item = blockIdx.x, k = 0; item < nh * 4; item += gridDim.x, k++) {
        const int h = item >> 2, g = item & 3;
        float s[16];
        if (k == 0 && pre > 2) {
#pragma unroll
            for (int r = 0; r < 16; r++) s[r] = __uint_as_float(comp(pv[r >> 3][(r >> 2) & 1], r & 3));
        } else if (k == 1 && pre > 3) {
#pragma unroll
            for (int r = 0; r < 16; r++) s[r] = __uint_as_float(comp(pv[2 + (r >> 3)][(r >> 2) & 1], r & 3));
        } else {
            const float* S0 = delta_col(op, item);
#pragma unroll
            for (int r = 0; r < 16; r++) s[r] = __ldcg(S0 + r * DH);
        }
        // q (threads 0..127) and k (128..255) channels of head h; group 0 owns their ring slots.
        int c = t < 128 ? h * DH + t : kd + h * DH + (t - 128);
        float val = conv_ring(ldf(proj + c), ring + c * 4, cw + c * 4, pos, g == 0);
        float ss = warp_sum(val * val);
        if (lane == 0) part[w] = ss;
        if (t < 32) {
            int cv = 2 * kd + h * DH + g * 32 + t;
            vs[t] = conv_ring(ldf(proj + cv), ring + cv * 4, cw + cv * 4, pos, true);
        }
        if (t == 0) {
            const bf16* ba = proj + 4 * kd;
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
__device__ void attn_op(const Op& op, float* sm, float* red) {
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

__device__ __forceinline__ unsigned long long gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}

// times (optional): block 0 stores the global timer at start and after each op's barrier.
extern "C" __global__ void __launch_bounds__(NT) mega_step(const Op* ops, int nops, unsigned long long* bar,
                                                          unsigned long long bar_base, unsigned long long* times) {
    if (times && blockIdx.x == 0 && threadIdx.x == 0) times[0] = gtime();
    extern __shared__ float sm[];
    __shared__ float red[32];
    uint4 v[UNROLL][ROWS];
    int pre = prefetch(ops[0], v);
    for (int i = 0; i < nops; i++) {
        const Op& op = ops[i];
        switch (op.type) {
            case OP_GEMV:
                switch (op.in_mode * 4 + op.out_mode) {
                    case IN_EMBED * 4 + OUT_BF16: gemv_op<IN_EMBED, OUT_BF16>(op, v, pre, sm, red); break;
                    case IN_RMS * 4 + OUT_BF16: gemv_op<IN_RMS, OUT_BF16>(op, v, pre, sm, red); break;
                    case IN_GATED * 4 + OUT_RES: gemv_op<IN_GATED, OUT_RES>(op, v, pre, sm, red); break;
                    case IN_PLAIN * 4 + OUT_RES: gemv_op<IN_PLAIN, OUT_RES>(op, v, pre, sm, red); break;
                    case IN_SWIGLU * 4 + OUT_RES: gemv_op<IN_SWIGLU, OUT_RES>(op, v, pre, sm, red); break;
                    case IN_RMS * 4 + OUT_LOGITS: gemv_op<IN_RMS, OUT_LOGITS>(op, v, pre, sm, red); break;
                    default: __trap();
                }
                break;
            case OP_DELTA: delta_op(op, v, pre, sm, red); break;
            case OP_ATTN: attn_op(op, sm, red); break;
            case OP_NOP: break;
            default: __trap();
        }
        if (i + 1 < nops) {
            pre = prefetch(ops[i + 1], v);
            grid_sync(bar, bar_base + (unsigned long long)(i + 1) * gridDim.x);
        }
        if (times && blockIdx.x == 0 && threadIdx.x == 0) times[i + 1] = gtime();
    }
}
