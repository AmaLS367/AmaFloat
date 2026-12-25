// Dory 2.0 ops of the megakernel (-DDORY; host: fast/dory.rs). Also changed by the define, in
// mega.cu: IN_RMS adds a shift (s1) and stores the staged row (s2), IN_PLAIN takes a scale (p2),
// IN_RELU2, and OUT_RES a gate on the block's output (p6).
#pragma once

// The embedding row of token p0 -> y. Block 0 (prefill: a block per token).
__device__ __noinline__ void embed_op(const Op& op, float* sm) {
    const unsigned tok = __ldcg((const unsigned*)op.p[0]);
    bf16* y = (bf16*)op.y;
#ifdef HZ
    const bf16* row = (const bf16*)sm;
    hz_row((const HMat*)op.W, op.K, tok, (bf16*)sm);
    __syncthreads();
    for (int i = threadIdx.x; i < op.K; i += NT) y[i] = row[i];
#else
    const bf16* row = op.W + (size_t)tok * op.K;
    for (int i = threadIdx.x; i < op.K; i += NT) y[i] = __ldg(row + i);
#endif
}

// ---------------------------------------------------------------------------
// The seam around a pass over the recurrent layers. x = y = h, p0 = input block output e,
// p1 = loop state s, p2 = l = s + e (the next state update's input), p3 = u = proj(l) + bias of
// the pass that just ran, p4 = its softplus(alpha) * exit gate. i0: 0 = before the first pass
// (s = e = h, h = l), 1 = between passes (s += (h - s) * sigmoid(u) * p4, then
// h = rms(l) * p5 + p6 + e * s0), 2 = after the last (h = s).
// ---------------------------------------------------------------------------
__device__ __noinline__ void seam_op(const Op& op, float* red) {
    const int K = op.K;
    bf16 *h = (bf16*)op.y, *e = (bf16*)op.p[0], *st = (bf16*)op.p[1], *li = (bf16*)op.p[2];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < K; i += NT) {
        const float x = ldf(h + i);
        if (op.i0 == 0) {
            e[i] = st[i] = f2bf(x);
            h[i] = li[i] = f2bf(x + x);
            continue;
        }
        float s = ldf(st + i);
        s = bfr(s + (x - s) * sigm(ldf((const bf16*)op.p[3] + i)) * ((const float*)op.p[4])[i]);
        if (op.i0 == 2) {
            h[i] = f2bf(s);
            continue;
        }
        st[i] = f2bf(s);
        const float l = bfr(s + ldf(e + i));
        li[i] = f2bf(l);
        ss += l * l;
    }
    if (op.i0 != 1) return;
    const float inv = rsqrtf(block_sum(ss, red) / (float)K + op.f0);
    for (int i = threadIdx.x; i < K; i += NT)
        h[i] = f2bf(ldf(li + i) * inv * ((const float*)op.p[5])[i] + ((const float*)op.p[6])[i] + ldf(e + i) * ((const float*)op.s[0])[i]);
}

// ---------------------------------------------------------------------------
// Gated DeltaProduct. Work item = value head h of GHV, GM delta-rule writes per token.
// x = proj [v (GM x GHV x GSV) | k (GM x GHK x GSK) | q (GHK x GSK) | z | a (GHV) | b (GM x GHV)];
// y = o * silu(z); W = S state f32 [GHV][GSK][GSV]; p0 = conv ring [v | k | q][4]
// (slot = pos % 4); p1 = conv weight [..][4]; p2 = -exp(A_log); p3 = dt_bias; p4 = pos.
// ---------------------------------------------------------------------------
#define GM 3
#define GHV 96
#define GSV 32
#define GHK 8
#define GSK 64
#define GVD (GHV * GSV)
#define GKD (GHK * GSK)
#define GCONV (GM * GVD + (GM + 1) * GKD)
#define GSR (GSK / WPB)  // state rows per warp

struct GdpSm {
    float kq[(GM + 1) * GSK];  // k of every write, then q: one channel per thread
    float v[GM][GSV];
    float part[WPB][32];
    float sum[WPB];
    float decay, beta[GM];
};

// Channel of thread t: k (t / GSK < GM) or q of h's key head; and its v channel of write j.
__device__ __forceinline__ int gdp_ckq(int h, int t) { return GM * GVD + (t / GSK) * GKD + h / (GHV / GHK) * GSK + t % GSK; }
__device__ __forceinline__ int gdp_cv(int h, int j, int lane) { return j * GVD + h * GSV + lane; }

// One token of head h. kq = this thread's convolved k / q channel (m.v is written); s = state rows
// w * GSR .. of column `lane`. Stores the output.
__device__ __forceinline__ void gdp_token(const Op& op, GdpSm& m, int h, float kq, float (&s)[GSR]) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const bf16* proj = (const bf16*)op.x;
    const float ss = warp_sum(kq * kq);
    if (lane == 0) m.sum[w] = ss;
    if (t <= GM) {
        const bf16* ab = proj + GCONV + GVD;
        if (t < GM) {
            m.beta[t] = sigm(ldf(ab + GHV + t * GHV + h));
        } else {
            const float x = ldf(ab + h) + ((const float*)op.p[3])[h];
            m.decay = expf(((const float*)op.p[2])[h] * (fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)))));
        }
    }
    __syncthreads();
    const float n = kq * rsqrtf(m.sum[w & ~1] + m.sum[w | 1] + 1e-6f);
    m.kq[t] = t < GM * GSK ? n : n * rsqrtf((float)GSK);
    __syncthreads();
#pragma unroll
    for (int r = 0; r < GSR; r++) s[r] *= m.decay;
#pragma unroll
    for (int j = 0; j <= GM; j++) {  // the last round is the read
        const float* k = m.kq + j * GSK + w * GSR;
        float a = 0.0f;
#pragma unroll
        for (int r = 0; r < GSR; r++) a = __fmaf_rn(s[r], k[r], a);
        m.part[w][lane] = a;
        __syncthreads();
        a = 0.0f;
#pragma unroll
        for (int i = 0; i < WPB; i++) a += m.part[i][lane];
        if (j < GM) {
            const float d = (m.v[j][lane] - a) * m.beta[j];
#pragma unroll
            for (int r = 0; r < GSR; r++) s[r] = __fmaf_rn(k[r], d, s[r]);
        } else if (w == 0) {
            const int c = h * GSV + lane;
            ((bf16*)op.y)[c] = f2bf(a * silu(ldf(proj + GCONV + c)));
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float* gdp_state(const Op& op, int h) {
    return (float*)op.W + ((size_t)h * GSK + (threadIdx.x >> 5) * GSR) * GSV + (threadIdx.x & 31);
}

// The convolution of channel c; `write`: its ring slot (never one that is read).
__device__ __forceinline__ float gdp_conv(const Op& op, int c, int pos, bool write) {
    float* ring = (float*)op.p[0] + c * 4;
    const float x = ldf((const bf16*)op.x + c);
    const float4 r = __ldcg(reinterpret_cast<const float4*>(ring));
    if (write) ring[pos & 3] = x;
    return silu(conv4((const float*)op.p[1] + c * 4, ring_at(r, (pos + 1) & 3), ring_at(r, (pos + 2) & 3), ring_at(r, (pos + 3) & 3), x));
}

__device__ __noinline__ void gdp_op(const Op& op, float* sm) {
    GdpSm& m = *reinterpret_cast<GdpSm*>(sm);
    const int t = threadIdx.x, pos = __ldcg((const int*)op.p[4]);
    for (int h = blockIdx.x; h < GHV; h += gridDim.x) {
        float s[GSR], *S = gdp_state(op, h);
#pragma unroll
        for (int r = 0; r < GSR; r++) s[r] = __ldcg(S + r * GSV);
        // The first value head of a key head owns its ring slots.
        const float kq = gdp_conv(op, gdp_ckq(h, t), pos, h % (GHV / GHK) == 0);
        if (t < GM * GSV) m.v[t / GSV][t % GSV] = gdp_conv(op, gdp_cv(h, t / GSV, t % GSV), pos, true);
        gdp_token(op, m, h, kq, s);
#pragma unroll
        for (int r = 0; r < GSR; r++) S[r * GSV] = s[r];
    }
}

// Prefill: head blockIdx.x over T tokens (ops[t]), its state in registers. The ring is read
// once and written afterwards by pf_gdp_ring, so no block depends on another.
extern "C" __global__ void __launch_bounds__(NT) pf_gdp(const Op* ops, int T) {
    __shared__ GdpSm m;
    const Op& op0 = ops[0];
    const int h = blockIdx.x, t = threadIdx.x, pos = __ldcg((const int*)op0.p[4]);
    const bool hv = t < GM * GSV;
    const int c[2] = {gdp_ckq(h, t), hv ? gdp_cv(h, t / GSV, t % GSV) : 0};
    float s[GSR], *S = gdp_state(op0, h);
#pragma unroll
    for (int r = 0; r < GSR; r++) s[r] = __ldcg(S + r * GSV);
    float p[2][3], cw[2][4];  // the last three inputs, the taps
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const float4 r = __ldcg((const float4*)op0.p[0] + c[i]), w = __ldg((const float4*)op0.p[1] + c[i]);
#pragma unroll
        for (int b = 0; b < 3; b++) p[i][b] = ring_at(r, (pos + 1 + b) & 3);
        cw[i][0] = w.x, cw[i][1] = w.y, cw[i][2] = w.z, cw[i][3] = w.w;
    }
    for (int tt = 0; tt < T; tt++) {
        const Op& op = ops[tt];
        float o[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const float x = ldf((const bf16*)op.x + c[i]);
            o[i] = silu(conv4(cw[i], p[i][0], p[i][1], p[i][2], x));
            p[i][0] = p[i][1], p[i][1] = p[i][2], p[i][2] = x;
        }
        if (hv) m.v[t / GSV][t % GSV] = o[1];
        gdp_token(op, m, h, o[0], s);
    }
#pragma unroll
    for (int r = 0; r < GSR; r++) S[r * GSV] = s[r];
}

// The rings get the inputs of the last min(T, 4) tokens.
extern "C" __global__ void pf_gdp_ring(const Op* ops, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GCONV) return;
    for (int tt = max(0, T - 4); tt < T; tt++) {
        const Op& op = ops[tt];
        ((float*)op.p[0])[c * 4 + (__ldcg((const int*)op.p[4]) & 3)] = ldf((const bf16*)op.x + c);
    }
}

// Prefill: the embedding or seam op of token blockIdx.x.
extern "C" __global__ void __launch_bounds__(NT) pf_block(const Op* ops) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    const Op& op = ops[blockIdx.x];
    if (op.type == OP_EMBED) embed_op(op, sm);
    else seam_op(op, red);
}
