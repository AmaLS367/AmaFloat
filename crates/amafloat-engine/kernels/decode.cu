// AmaFloat decode kernels (one kernel per op): batch-1 token step for Qwen3.5, BF16 weights.
#include "common.cuh"

// ---------------------------------------------------------------------------
// GEMV: y[N] = W[N, K] @ xin[K], W row-major BF16, K % 8 == 0.
// IN : 0 = x as is, 1 = zero-centred RMSNorm(x) with w1 = 1 + weight (f32),
//      2 = SwiGLU: x[k] = bf(bf(silu(g[k])) * u[k]) with g = x[0..K], u = x[K..2K].
// OUT: 0 = bf16, 1 = bf16 residual add in place (y = bf(y + bf(acc))),
//      2 = f32 holding the bf16-rounded value (logits).
// Each warp computes ROWS rows; x is staged in shared memory as f32.
// ---------------------------------------------------------------------------
#define ROWS 4
#define UNROLL 4

template <int IN, int OUT>
__device__ void gemv(const bf16* __restrict__ W, const bf16* __restrict__ x, const float* __restrict__ w1,
                     float eps, void* y, int N, int K) {
    extern __shared__ float xs[];
    __shared__ float red[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wpb = blockDim.x >> 5;
    const int kc = K >> 3;
    const int stride = gridDim.x * wpb * ROWS;
    int base = (blockIdx.x * wpb + warp) * ROWS;

    // Weights do not depend on the previous kernel: issue the first group of loads
    // before staging x, so DRAM is busy while the block normalises its input.
    uint4 v[UNROLL][ROWS];
    if (base < N) {
#pragma unroll
        for (int u = 0; u < UNROLL; u++) {
            int c = lane + u * 32;
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                int row = min(base + r, N - 1);
                if (c < kc) v[u][r] = __ldg(reinterpret_cast<const uint4*>(W + (size_t)row * K) + c);
            }
        }
    }

    if (IN == 1) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float t = bf2f(x[i]);
            ss += t * t;
        }
        float inv = rsqrtf(block_sum(ss, red) / (float)K + eps);
        for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = bfr(bf2f(x[i]) * inv * w1[i]);
    } else if (IN == 2) {
        for (int i = threadIdx.x; i < K; i += blockDim.x)
            xs[i] = bfr(bfr(silu(bf2f(x[i]))) * bf2f(x[K + i]));
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = bf2f(x[i]);
    }
    __syncthreads();

    bool have = true;  // v[][] holds group c0 = lane of the current row pair
    for (; base < N; base += stride) {
        const uint4* wr[ROWS];
        float acc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            wr[r] = reinterpret_cast<const uint4*>(W + (size_t)min(base + r, N - 1) * K);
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
            if (lane == 0 && row < N) {
                if (OUT == 0) ((bf16*)y)[row] = f2bf(a);
                else if (OUT == 1) ((bf16*)y)[row] = f2bf(bf2f(((bf16*)y)[row]) + bfr(a));
                else ((float*)y)[row] = bfr(a);
            }
        }
    }
}

extern "C" __global__ void gemv_norm(const bf16* W, const bf16* x, const float* w1, float eps, bf16* y, int N, int K) {
    gemv<1, 0>(W, x, w1, eps, y, N, K);
}
extern "C" __global__ void gemv_norm_f32(const bf16* W, const bf16* x, const float* w1, float eps, float* y, int N, int K) {
    gemv<1, 2>(W, x, w1, eps, y, N, K);
}
extern "C" __global__ void gemv_res(const bf16* W, const bf16* x, bf16* y, int N, int K) {
    gemv<0, 1>(W, x, nullptr, 0.0f, y, N, K);
}
extern "C" __global__ void gemv_swiglu_res(const bf16* W, const bf16* x, bf16* y, int N, int K) {
    gemv<2, 1>(W, x, nullptr, 0.0f, y, N, K);
}

// ---------------------------------------------------------------------------
extern "C" __global__ void embed(const bf16* table, const unsigned* tok, bf16* h, int H) {
    const bf16* row = table + (size_t)tok[0] * H;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += gridDim.x * blockDim.x) h[i] = row[i];
}

// ---------------------------------------------------------------------------
// Gated DeltaNet mixer, one block per head, blockDim == dk == dv == 128.
// proj = [qkv (3 * nh * 128) | z (nh * 128) | b (nh) | a (nh)] (bf16, from one GEMV).
// conv_state: [conv_dim][3] f32 (oldest first); conv_w: [conv_dim][4] f32.
// S: [nh][dk][dv] f32. Output y (bf16, nh * dv) feeds out_proj.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float conv_step(float x, float* st, const float* w) {
    float o = w[0] * st[0] + w[1] * st[1] + w[2] * st[2] + w[3] * x;
    st[0] = st[1];
    st[1] = st[2];
    st[2] = x;
    return bfr(silu(bfr(o)));
}

extern "C" __global__ void delta_mix(const bf16* proj, float* conv_state, const float* conv_w, const float* neg_a,
                                     const float* dt_bias, const float* norm_w, float* S, bf16* y, int nh, float eps) {
    __shared__ float qs[DH], ks[DH];
    __shared__ float red[32];
    __shared__ float sh_decay, sh_beta;
    const int h = blockIdx.x, t = threadIdx.x;
    const int kd = nh * DH;

    int cq = h * DH + t, ck = kd + h * DH + t, cv = 2 * kd + h * DH + t;
    float q = conv_step(bf2f(proj[cq]), conv_state + cq * 3, conv_w + cq * 4);
    float k = conv_step(bf2f(proj[ck]), conv_state + ck * 3, conv_w + ck * 4);
    float v = conv_step(bf2f(proj[cv]), conv_state + cv * 3, conv_w + cv * 4);

    float qn = rsqrtf(block_sum(q * q, red) + 1e-6f);
    float kn = rsqrtf(block_sum(k * k, red) + 1e-6f);
    qs[t] = q * qn * rsqrtf((float)DH);
    ks[t] = k * kn;
    if (t == 0) {
        const bf16* zb = proj + 3 * kd + kd;
        float b = bf2f(zb[h]), a = bf2f(zb[nh + h]);
        float x = a + dt_bias[h];
        float sp = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
        sh_decay = expf(neg_a[h] * sp);
        sh_beta = bfr(sigm(b));
    }
    __syncthreads();
    const float decay = sh_decay, beta = sh_beta;

    // Thread t owns column j = t of S_h (coalesced across the block).
    float* Sh = S + (size_t)h * DH * DH + t;
    float kv = 0.0f;
#pragma unroll 8
    for (int i = 0; i < DH; i++) kv += (Sh[i * DH] * decay) * ks[i];
    float delta = (v - kv) * beta;
    float o = 0.0f;
#pragma unroll 8
    for (int i = 0; i < DH; i++) {
        float s = Sh[i * DH] * decay + ks[i] * delta;
        Sh[i * DH] = s;
        o += s * qs[i];
    }

    // Gated RMSNorm: n = bf(ob * rsqrt(mean(ob^2) + eps)); y = bf(n * w * silu(z)).
    float ob = bfr(o);
    float inv = rsqrtf(block_sum(ob * ob, red) / (float)DH + eps);
    float n = bfr(ob * inv);
    float z = bf2f(proj[3 * kd + h * DH + t]);
    y[h * DH + t] = f2bf(n * norm_w[t] * silu(z));
}

// ---------------------------------------------------------------------------
// Gated full attention. proj = [q|gate interleaved per head (nh * 2hd) | k (nkv * hd) | v (nkv * hd)].
// attn_qk: blocks 0..nh-1 normalise + rope q heads, blocks nh..nh+nkv-1 do k heads and copy v
// into the cache at position pos[0]. blockDim == hd.
// ---------------------------------------------------------------------------
extern "C" __global__ void attn_qk(const bf16* proj, const float* qw1, const float* kw1, const float* inv_freq,
                                   const int* pos_p, bf16* qbuf, bf16* kc, bf16* vc, int nh, int nkv, int rd,
                                   int maxt, float eps) {
    __shared__ float buf[512];
    __shared__ float red[32];
    const int hd = blockDim.x, t = threadIdx.x, b = blockIdx.x, pos = pos_p[0];
    if (b < nh) {
        float x = bf2f(proj[b * 2 * hd + t]);
        qbuf[b * hd + t] = f2bf(rms_rope(x, qw1, eps, t, hd, rd, inv_freq, pos, buf, red));
    } else {
        int kh = b - nh;
        const bf16* kp = proj + nh * 2 * hd;
        float x = bf2f(kp[kh * hd + t]);
        size_t o = ((size_t)kh * maxt + pos) * hd + t;
        kc[o] = f2bf(rms_rope(x, kw1, eps, t, hd, rd, inv_freq, pos, buf, red));
        vc[o] = kp[nkv * hd + kh * hd + t];
    }
}

// One block per q head, blockDim == hd == 256; scores for 0..pos staged in shared memory.
#define MAXT 8192
extern "C" __global__ void attn_decode(const bf16* qbuf, const bf16* proj, const bf16* kc, const bf16* vc,
                                       const int* pos_p, bf16* out, int nh, int nkv, int maxt, float scale) {
    __shared__ float sc[MAXT];
    __shared__ float qf[256];
    __shared__ float red[32];
    const int hd = blockDim.x, h = blockIdx.x, t = threadIdx.x;
    const int kh = h / (nh / nkv), T = pos_p[0] + 1;
    const int lane = t & 31, warp = t >> 5, nw = blockDim.x >> 5;
    qf[t] = bf2f(qbuf[h * hd + t]);
    __syncthreads();

    const bf16* K = kc + (size_t)kh * maxt * hd;
    const bf16* V = vc + (size_t)kh * maxt * hd;
    for (int j = warp; j < T; j += nw) {
        const bf16* kr = K + (size_t)j * hd;
        float a = 0.0f;
        for (int d = lane * 8; d < hd; d += 256) a += dot8(*reinterpret_cast<const uint4*>(kr + d), qf + d);
        a = warp_sum(a);
        if (lane == 0) sc[j] = a * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = t; j < T; j += blockDim.x) m = fmaxf(m, sc[j]);
    m = block_max(m, red);
    float s = 0.0f;
    for (int j = t; j < T; j += blockDim.x) {
        float e = expf(sc[j] - m);
        sc[j] = e;
        s += e;
    }
    float inv = 1.0f / block_sum(s, red);  // block_sum syncs, so sc[] is complete
    float acc = 0.0f;
    for (int j = 0; j < T; j++) acc += sc[j] * bf2f(V[(size_t)j * hd + t]);
    float o = bfr(acc * inv);
    float g = bfr(sigm(bf2f(proj[h * 2 * hd + hd + t])));
    out[h * hd + t] = f2bf(o * g);
}

// ---------------------------------------------------------------------------
// Greedy sampling: argmax with lowest index on ties, then advance the position.
// ---------------------------------------------------------------------------
extern "C" __global__ void argmax_partial(const float* x, int n, float* pv, int* pi) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = x[i];
        if (v > best) { best = v; bi = i; }  // indices increase per thread
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { sv[w] = best; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int)(blockDim.x >> 5); k++)
            if (sv[k] > best || (sv[k] == best && si[k] < bi)) { best = sv[k]; bi = si[k]; }
        pv[blockIdx.x] = best;
        pi[blockIdx.x] = bi;
    }
}

extern "C" __global__ void argmax_final(const float* pv, const int* pi, int parts, unsigned* tok, int* pos) {
    if (threadIdx.x != 0) return;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int k = 0; k < parts; k++)
        if (pv[k] > best || (pv[k] == best && pi[k] < bi)) { best = pv[k]; bi = pi[k]; }
    tok[0] = (unsigned)bi;
    pos[0] += 1;
}

// Bandwidth probe: streaming read of n uint4, result folded into out[0].
extern "C" __global__ void read_probe(const uint4* p, long long n, unsigned* out) {
    unsigned acc = 0;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        uint4 v = __ldg(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}
