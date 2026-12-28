// Gemma 4 assistant (assist.rs): the small draft model google/gemma-4-*-it-assistant. It has no
// KV cache of its own: its attention reads the target's. Weights are BF16; the values between the
// kernels are f32, since a draft only has to guess what the target checks.
#include "common.cuh"

#define NT 256
#define WPB (NT / 32)
#define HEAD_KEYS 512  // keys per attention part (assist.rs PART_KEYS)
#define TOP 32         // clusters scored per token (assist.rs TOP)

// y = W x, W [n][k] BF16 with k % 256 == 0. Input stage: x, or RMSNorm(x) * norm if `norm`, or
// (geglu) gelu(x[i]) * x[k + i].
extern "C" __global__ void __launch_bounds__(NT) as_lin(const bf16* W, int n, int k, const float* x, const bf16* norm, float eps, int geglu, float* y) {
    extern __shared__ float xs[];
    __shared__ float red[32];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float ss = 0.0f;
    for (int i = t; i < k; i += NT) {
        const float v = geglu ? gelu_t(x[i]) * x[k + i] : x[i];
        xs[i] = v;
        ss += v * v;
    }
    if (norm) {
        const float inv = rsqrtf(block_sum(ss, red) / (float)k + eps);
        for (int i = t; i < k; i += NT) xs[i] *= inv * bf2f(norm[i]);
    }
    __syncthreads();
    for (int r = blockIdx.x * WPB + w; r < n; r += gridDim.x * WPB) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)r * k);
        float a = 0.0f;
        for (int c = lane; c < k / 8; c += 32) a += dot8(__ldg(wr + c), xs + c * 8);
        a = warp_sum(a);
        if (lane == 0) y[r] = a;
    }
}

// The input of a pass: x = [e * scale | h, normed first if `norm`], both of n values.
extern "C" __global__ void __launch_bounds__(NT) as_input(const bf16* e, float scale, const float* hf, const bf16* hb, const float* norm, float eps, int n, float* x) {
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += NT) {
        x[i] = bfr(ldf(e + i) * scale);
        const float v = hb ? ldf(hb + i) : hf[i];
        ss += v * v;
    }
    const float inv = norm ? rsqrtf(block_sum(ss, red) / (float)n + eps) : 1.0f;
    for (int i = threadIdx.x; i < n; i += NT) x[n + i] = (hb ? ldf(hb + i) : hf[i]) * inv * (norm ? norm[i] : 1.0f);
}

// h = (h + RMSNorm(o) * norm) * scale.
extern "C" __global__ void __launch_bounds__(NT) as_res(float* h, const float* o, const bf16* norm, float eps, float scale, int n) {
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += NT) ss += o[i] * o[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += NT) h[i] = (h[i] + o[i] * inv * bf2f(norm[i])) * scale;
}

// y = RMSNorm(x) * norm.
extern "C" __global__ void __launch_bounds__(NT) as_norm(const float* x, const bf16* norm, float eps, int n, float* y) {
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += NT) ss += x[i] * x[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += NT) y[i] = x[i] * inv * bf2f(norm[i]);
}

// Head blockIdx.x over the target's keys [j0 + part * HEAD_KEYS, ..), at most up to j1: q_norm,
// RoPE at `pos`, softmax. Partials [head][part]: max, sum, then hd values.
extern "C" __global__ void __launch_bounds__(NT) as_attn(const float* q, const bf16* qnorm, float eps, const float* inv_freq, const bf16* kc, const bf16* vc, int nkv, int hd, int rows, int pos, int j0,
                                                         int j1, float* part) {
    __shared__ float qs[512], red[32], wm[WPB], ws[WPB], acc[WPB * 512];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, h = blockIdx.x, kh = h / (gridDim.x / nkv), half = hd / 2, dl = hd / 256;
    float ss = 0.0f;
    for (int i = t; i < hd; i += NT) ss += q[h * hd + i] * q[h * hd + i];
    const float inv = rsqrtf(block_sum(ss, red) / (float)hd + eps);
    auto qn = [&](int i) { return q[h * hd + i] * inv * bf2f(qnorm[i]); };
    for (int i = t; i < hd; i += NT) {
        const float ang = (float)pos * inv_freq[i % half];
        qs[i] = qn(i) * cosf(ang) + (i < half ? -qn(i + half) : qn(i - half)) * sinf(ang);
    }
    for (int i = t; i < WPB * hd; i += NT) acc[i] = 0.0f;
    __syncthreads();
    const uint4* K = reinterpret_cast<const uint4*>(kc + (size_t)kh * rows * hd);
    const uint4* V = reinterpret_cast<const uint4*>(vc + (size_t)kh * rows * hd);
    float m = -INFINITY, s = 0.0f, a[16];
    for (int i = 0; i < 16; i++) a[i] = 0.0f;
    const int from = j0 + blockIdx.y * HEAD_KEYS, to = min(from + HEAD_KEYS, j1);
    for (int j = from + w; j < to; j += WPB) {
        const size_t r = (size_t)(j % rows) * (hd / 8);
        float sc = 0.0f;
        uint4 v[2];
#pragma unroll
        for (int c = 0; c < 2; c++)
            if (c < dl) {
                sc += dot8(__ldcg(K + r + lane + 32 * c), qs + (lane + 32 * c) * 8);
                v[c] = __ldcg(V + r + lane + 32 * c);
            }
        sc = warp_sum(sc);
        const float mn = fmaxf(m, sc), corr = expf(m - mn), p = expf(sc - mn);
        s = s * corr + p;
        m = mn;
#pragma unroll
        for (int c = 0; c < 2; c++)
            if (c < dl) {
                const unsigned* u = reinterpret_cast<const unsigned*>(&v[c]);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    a[c * 8 + 2 * i] = a[c * 8 + 2 * i] * corr + p * __uint_as_float(u[i] << 16);
                    a[c * 8 + 2 * i + 1] = a[c * 8 + 2 * i + 1] * corr + p * __uint_as_float(u[i] & 0xffff0000u);
                }
            }
    }
    for (int c = 0; c < dl; c++)
        for (int i = 0; i < 8; i++) acc[w * hd + (lane + 32 * c) * 8 + i] = a[c * 8 + i];
    if (lane == 0) wm[w] = m, ws[w] = s;
    __syncthreads();
    float M = -INFINITY, S = 0.0f;
    for (int i = 0; i < WPB; i++) M = fmaxf(M, wm[i]);
    float* out = part + (h * gridDim.y + blockIdx.y) * (size_t)(hd + 2);
    for (int i = t; i < hd; i += NT) {
        float o = 0.0f;
        for (int k = 0; k < WPB; k++)
            if (ws[k] > 0.0f) o += acc[k * hd + i] * expf(wm[k] - M);
        out[2 + i] = o;
    }
    if (t == 0) {
        for (int k = 0; k < WPB; k++)
            if (ws[k] > 0.0f) S += ws[k] * expf(wm[k] - M);
        out[0] = M, out[1] = S;
    }
}

// The parts of head blockIdx.x into y [head][hd].
extern "C" __global__ void __launch_bounds__(NT) as_merge(const float* part, int parts, int hd, float* y) {
    const float* p = part + (size_t)blockIdx.x * parts * (hd + 2);
    float M = -INFINITY, S = 0.0f;
    for (int i = 0; i < parts; i++) M = fmaxf(M, p[i * (hd + 2)]);
    for (int i = 0; i < parts; i++) S += p[i * (hd + 2)] == -INFINITY ? 0.0f : p[i * (hd + 2) + 1] * expf(p[i * (hd + 2)] - M);
    for (int d = threadIdx.x; d < hd; d += NT) {
        float o = 0.0f;
        for (int i = 0; i < parts; i++)
            if (p[i * (hd + 2)] != -INFINITY) o += p[i * (hd + 2) + 2 + d] * expf(p[i * (hd + 2)] - M);
        y[blockIdx.x * hd + d] = S > 0.0f ? o / S : 0.0f;
    }
}

// The TOP largest of n scores (destroyed): their indices.
extern "C" __global__ void __launch_bounds__(NT) as_top(float* s, int n, int* top) {
    __shared__ float red[32];
    __shared__ int win;
    for (int j = 0; j < TOP; j++) {
        float m = -INFINITY;
        int at = -1;
        for (int i = threadIdx.x; i < n; i += NT)
            if (s[i] > m) m = s[i], at = i;
        const float M = block_max(m, red);
        __syncthreads();
        if (m == M && at >= 0) win = at;  // a tie: any of them
        __syncthreads();
        if (at == win) {
            top[j] = at;
            s[at] = -INFINITY;
        }
        __syncthreads();
    }
}

// Tokens of cluster top[blockIdx.x]: E holds their rows [cluster][per][k], ids their numbers.
// best[block]: the largest score, the sum of exp(score - largest), the token.
struct Best {
    float m, s;
    unsigned id, pad;
};
extern "C" __global__ void __launch_bounds__(NT) as_score(const bf16* E, const unsigned* ids, const int* top, int per, int k, const float* x, Best* best) {
    extern __shared__ float xs[];
    __shared__ Best wb[WPB];
    const int lane = threadIdx.x & 31, c = top[blockIdx.x];
    for (int i = threadIdx.x; i < k; i += NT) xs[i] = x[i];
    __syncthreads();
    float m = -INFINITY, s = 0.0f;
    unsigned id = 0;
    for (int r = threadIdx.x >> 5; r < per; r += WPB) {
        const uint4* e = reinterpret_cast<const uint4*>(E + ((size_t)c * per + r) * k);
        float a = 0.0f;
        for (int i = lane; i < k / 8; i += 32) a += dot8(__ldg(e + i), xs + i * 8);
        a = warp_sum(a);
        const float mn = fmaxf(m, a);
        s = s * expf(m - mn) + expf(a - mn);
        if (a > m) m = a, id = ids[c * per + r];
    }
    if (lane == 0) wb[threadIdx.x >> 5] = {m, s, id, 0u};
    __syncthreads();
    if (threadIdx.x) return;
    Best b = wb[0];
    for (int i = 1; i < WPB; i++) {
        const float mn = fmaxf(b.m, wb[i].m);
        b.s = b.s * expf(b.m - mn) + wb[i].s * expf(wb[i].m - mn);
        if (wb[i].m > b.m) b.id = wb[i].id;
        b.m = mn;
    }
    best[blockIdx.x] = b;
}

// The winner into tok (the next pass's input) and out: its id, and its probability among the
// tokens scored.
extern "C" __global__ void as_pick(const Best* best, unsigned* tok, unsigned* out) {
    if (threadIdx.x) return;
    Best b = best[0];
    for (int i = 1; i < TOP; i++) {
        const float mn = fmaxf(b.m, best[i].m);
        b.s = b.s * expf(b.m - mn) + best[i].s * expf(best[i].m - mn);
        if (best[i].m > b.m) b.id = best[i].id;
        b.m = mn;
    }
    *tok = out[0] = b.id;
    out[1] = __float_as_uint(1.0f / b.s);
}

// Row *tok of a BF16 embedding.
extern "C" __global__ void as_row(const bf16* E, const unsigned* tok, int k, bf16* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < k; i += gridDim.x * blockDim.x) out[i] = __ldg(E + (size_t)*tok * k + i);
}
