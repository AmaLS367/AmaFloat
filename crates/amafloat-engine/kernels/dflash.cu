// DFlash 2 draft model (dflash.rs): the small kernels between its cuBLAS GEMMs.
// Rounding follows the BF16 PyTorch reference (scripts/dflash2/ref_model.py): bf16 tensors
// between ops, fp32 inside reductions.
#include "common.cuh"

// Qwen3RMSNorm over rows of n: y = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))). Block per row.
extern "C" __global__ void df_rmsnorm(const bf16* x, bf16* y, const bf16* w, int n, float eps) {
    __shared__ float red[32];
    const bf16* xr = x + (size_t)blockIdx.x * n;
    bf16* yr = y + (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float f = bf2f(xr[i]);
        ss += f * f;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = f2bf(bf2f(w[i]) * bfr(bf2f(xr[i]) * inv));
}

// Embedding rows: out[r] = embed[ids[r]] (n values each). Block per row.
extern "C" __global__ void df_gather(const bf16* embed, int stride, const unsigned* ids, bf16* out, int n) {
    const bf16* src = embed + (size_t)ids[blockIdx.x] * stride;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t)blockIdx.x * n + i] = src[i];
}

// Grouped dynamic causal conv (GroupedDynamicCausalConv, kernel size 2) over the rows of one
// block: out[t][c] = sum_o (base[o][c] + dyn[t][o][c / gs]) * x[t - o][c], x[-1] = 0, in the
// reference's order and roundings. dyn row stride: dstride (the kernel_projection row, 2*2*G);
// `dyn` points at this conv's (pre or post) [2][G] slice. With res != 0: res[t] += out[t]
// (bf16), else y = out. Grid: rows, block: channels.
extern "C" __global__ void df_conv(const bf16* x, const bf16* base, const bf16* dyn, int dstride, bf16* y, bf16* res, int n,
                                   int gs) {
    const int t = blockIdx.x, groups = n / gs;
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float out = 0.0f;
        for (int o = 0; o < 2 && o <= t; o++) {
            const float v = bf2f(x[(size_t)(t - o) * n + c]);
            out = bfr(out + bfr(bf2f(base[o * n + c]) * v));
            out = bfr(out + bf2f(dyn[(size_t)t * dstride + o * groups + c / gs]) * v);
        }
        if (res) {
            bf16* r = res + (size_t)t * n + c;
            *r = f2bf(bf2f(*r) + out);
        } else {
            y[(size_t)t * n + c] = f2bf(out);
        }
    }
}

// Per head: RMSNorm over hd (weight w), then rotate-half RoPE at position pos0 + row
// (cos / sin rounded to bf16, every product and sum rounded, as transformers in BF16).
// x: [rows][nh][hd]. cache == 0: in place; else written to cache[head][pos0 + row][hd]
// (cap rows per head). norm == 0: a plain copy into the cache (values). Grid (rows, nh),
// block hd threads.
extern "C" __global__ void df_head_norm_rope(bf16* x, const bf16* w, const float* inv_freq, int nh, int hd, int pos0,
                                             float eps, bf16* cache, int cap, int norm) {
    __shared__ float red[32];
    __shared__ float buf[512];
    const int row = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    bf16* xr = x + ((size_t)row * nh + h) * hd;
    float v = bf2f(xr[d]);
    if (norm) {
        const float inv = rsqrtf(block_sum(v * v, red) / (float)hd + eps);
        v = bfr(bf2f(w[d]) * bfr(v * inv));
        buf[d] = v;
        __syncthreads();
        const int half = hd / 2, f = d % half;
        const float ang = (float)(pos0 + row) * inv_freq[f];
        const float c = bfr(cosf(ang)), s = bfr(sinf(ang));
        const float other = d < half ? -buf[d + half] : buf[d - half];
        v = bfr(bfr(v * c) + bfr(other * s));
    }
    if (cache)
        cache[((size_t)h * cap + pos0 + row) * hd + d] = f2bf(v);
    else
        xr[d] = f2bf(v);
}

// out = bf16(bf16(silu(g)) * u), n values (g, u: gate / up GEMM outputs).
extern "C" __global__ void df_silu_mul(const bf16* g, const bf16* u, bf16* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[i] = f2bf(bfr(silu(bf2f(g[i]))) * bf2f(u[i]));
}

#define DF_B 16      // most query rows (block size)
#define DF_CH 256    // keys per attention split (= block threads)
#define DF_HD 256    // largest head_dim

// Attention of nq query rows (q: [nq][nh][hd], normed + RoPE) over keys 0 .. nkeys of the
// caches ([nkv][cap][hd]), GQA. Query b sits at position qpos + b and sees key j unless
// causal and j is past it, or window > 0 and |qpos + b - j| >= window. Grid (nh, splits of
// DF_CH keys from key kbase), block DF_CH.
// Partials: m, l [nh][splits][nq], acc [nh][splits][nq][hd].
extern "C" __global__ void df_attn(const bf16* q, const bf16* kc, const bf16* vc, int nq, int nh, int nkv, int hd, int cap,
                                   int nkeys, float scale, float* pm, float* pl, float* pacc, int qpos, int causal, int window, int kbase) {
    __shared__ float qs[DF_B * DF_HD];
    __shared__ float p[DF_B * DF_CH];
    __shared__ float red[32];
    const int h = blockIdx.x, sp = blockIdx.y, ns = gridDim.y, t = threadIdx.x;
    const int kh = h / (nh / nkv), k0 = kbase + sp * DF_CH, nk = min(DF_CH, nkeys - k0);
    for (int i = t; i < nq * hd; i += blockDim.x) qs[i] = bf2f(q[((size_t)(i / hd) * nh + h) * hd + i % hd]);
    __syncthreads();
    const bf16* kb = kc + ((size_t)kh * cap + k0) * hd;
    const bf16* vb = vc + ((size_t)kh * cap + k0) * hd;
    for (int b = 0; b < nq; b++) p[b * DF_CH + t] = -INFINITY;
    if (t < nk) {
        const bf16* kr = kb + (size_t)t * hd;
        for (int b = 0; b < nq; b++) {
            const int q = qpos + b, j = k0 + t;
            if ((causal && j > q) || (window > 0 && (q - j >= window || j - q >= window))) continue;  // stays -inf
            float s = 0.0f;
            for (int d = 0; d < hd; d++) s += qs[b * hd + d] * bf2f(kr[d]);
            p[b * DF_CH + t] = s * scale;
        }
    }
    __syncthreads();
    for (int b = 0; b < nq; b++) {
        const float m = block_max(p[b * DF_CH + t], red);
        const float e = p[b * DF_CH + t] > -INFINITY ? expf(p[b * DF_CH + t] - m) : 0.0f;  // no NaN in a split with no visible key
        const float l = block_sum(e, red);
        p[b * DF_CH + t] = e;
        if (t == 0) {
            pm[((size_t)h * ns + sp) * nq + b] = m;
            pl[((size_t)h * ns + sp) * nq + b] = l;
        }
    }
    __syncthreads();
    for (int i = t; i < nq * hd; i += blockDim.x) {
        const int b = i / hd, d = i % hd;
        float a = 0.0f;
        for (int j = 0; j < nk; j++) a += p[b * DF_CH + j] * bf2f(vb[(size_t)j * hd + d]);
        pacc[(((size_t)h * ns + sp) * nq + b) * hd + d] = a;
    }
}

// df_attn for hd = 32 * LD: a block takes DF_CH keys of one K / V head for `hs` of the query heads
// that share it, a warp its DF_WR rows (row = head in the group * nq + b) in tiles of DF_TL keys.
// Scores: a lane has two keys of the tile, 8 dims per load; values: a lane has LD dims. Partials
// as df_attn's. Grid (nh / hs, splits), block 256; hs * nq <= 8 * DF_WR.
#define DF_TL 64
#define DF_WR 8
template <int LD>
__device__ __forceinline__ void df_attn_t(const bf16* q, const bf16* kc, const bf16* vc, int nq, int nh, int nkv, int cap, int nkeys,
                                          float scale, float* pm, float* pl, float* pacc, int qpos, int causal, int window, int kbase, int hs) {
    constexpr int hd = 32 * LD;
    extern __shared__ __align__(16) unsigned char sm[];
    const int rows = hs * nq, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    unsigned* qs = reinterpret_cast<unsigned*>(sm);  // [rows][hd / 2], packed bf16
    float* p = reinterpret_cast<float*>(sm + (size_t)rows * hd * 2) + warp * DF_WR * DF_TL;
    const int h0 = blockIdx.x * hs, sp = blockIdx.y, ns = gridDim.y;
    const int kh = h0 / (nh / nkv), k0 = kbase + sp * DF_CH, nk = min(DF_CH, nkeys - k0);
    for (int i = t; i < rows * (hd / 2); i += 256) {
        const int r = i / (hd / 2), c = i % (hd / 2);
        qs[i] = reinterpret_cast<const unsigned*>(q + ((size_t)(r % nq) * nh + h0 + r / nq) * hd)[c];
    }
    __syncthreads();
    const bf16* kb = kc + ((size_t)kh * cap + k0) * hd;
    const bf16* vb = vc + ((size_t)kh * cap + k0) * hd;
    const int r0 = warp * DF_WR, nr = min(DF_WR, rows - r0);
    float m[DF_WR], l[DF_WR], acc[DF_WR][LD];
#pragma unroll
    for (int r = 0; r < DF_WR; r++) {
        m[r] = -INFINITY, l[r] = 0.0f;
#pragma unroll
        for (int d = 0; d < LD; d++) acc[r][d] = 0.0f;
    }
    for (int j0 = 0; j0 < nk && nr > 0; j0 += DF_TL) {
#pragma unroll
        for (int i = 0; i < DF_TL / 32; i++) {
            const int j = j0 + i * 32 + lane;
            float s[DF_WR];
#pragma unroll
            for (int r = 0; r < DF_WR; r++) s[r] = 0.0f;
            if (j < nk) {
                for (int c = 0; c < hd / 8; c++) {
                    const uint4 kv = __ldcg(reinterpret_cast<const uint4*>(kb + (size_t)j * hd) + c);
                    const unsigned kw[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                    for (int r = 0; r < DF_WR; r++) {
                        if (r >= nr) continue;
                        const uint4 qv = reinterpret_cast<const uint4*>(qs + (size_t)(r0 + r) * (hd / 2))[c];
                        const unsigned qw[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            s[r] = fmaf(__uint_as_float(qw[e] << 16), __uint_as_float(kw[e] << 16), s[r]);
                            s[r] = fmaf(__uint_as_float(qw[e] & 0xffff0000u), __uint_as_float(kw[e] & 0xffff0000u), s[r]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < DF_WR; r++) {
                if (r >= nr) continue;
                const int qp = qpos + (r0 + r) % nq, jp = k0 + j;
                const bool hid = j >= nk || (causal && jp > qp) || (window > 0 && (qp - jp >= window || jp - qp >= window));
                p[r * DF_TL + i * 32 + lane] = hid ? -INFINITY : s[r] * scale;
            }
        }
        __syncwarp();
        // Softmax over the keys so far: a tile with a new maximum scales the sums down.
#pragma unroll
        for (int r = 0; r < DF_WR; r++) {
            if (r >= nr) continue;
            float* pr = p + r * DF_TL + lane;
            float mt = fmaxf(pr[0], pr[32]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float mn = fmaxf(m[r], mt), f = m[r] > -INFINITY ? expf(m[r] - mn) : 0.0f;
            const float e0 = pr[0] > -INFINITY ? expf(pr[0] - mn) : 0.0f, e1 = pr[32] > -INFINITY ? expf(pr[32] - mn) : 0.0f;
            pr[0] = e0, pr[32] = e1;
            m[r] = mn, l[r] = l[r] * f + warp_sum(e0 + e1);
#pragma unroll
            for (int d = 0; d < LD; d++) acc[r][d] *= f;
        }
        __syncwarp();
        const int tl = min(DF_TL, nk - j0);
        for (int j = 0; j < tl; j++) {
            float v[LD];
            const unsigned* vr = reinterpret_cast<const unsigned*>(vb + (size_t)(j0 + j) * hd) + lane * (LD / 2);
#pragma unroll
            for (int d = 0; d < LD / 2; d++) {
                const unsigned u = __ldcg(vr + d);
                v[2 * d] = __uint_as_float(u << 16), v[2 * d + 1] = __uint_as_float(u & 0xffff0000u);
            }
#pragma unroll
            for (int r = 0; r < DF_WR; r++) {
                if (r >= nr) continue;
                const float w = p[r * DF_TL + j];
#pragma unroll
                for (int d = 0; d < LD; d++) acc[r][d] = fmaf(w, v[d], acc[r][d]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int r = 0; r < DF_WR; r++) {
        if (r >= nr) continue;
        const int h = h0 + (r0 + r) / nq, b = (r0 + r) % nq;
        const size_t at = ((size_t)h * ns + sp) * nq + b;
        if (lane == 0) pm[at] = m[r], pl[at] = l[r];
#pragma unroll
        for (int d = 0; d < LD; d++) pacc[at * hd + lane * LD + d] = acc[r][d];
    }
}

extern "C" __global__ void __launch_bounds__(256) df_attn_tiled(const bf16* q, const bf16* kc, const bf16* vc, int nq, int nh, int nkv, int hd,
                                                                int cap, int nkeys, float scale, float* pm, float* pl, float* pacc, int qpos,
                                                                int causal, int window, int kbase, int hs) {
    if (hd == 64)
        df_attn_t<2>(q, kc, vc, nq, nh, nkv, cap, nkeys, scale, pm, pl, pacc, qpos, causal, window, kbase, hs);
    else  // 128
        df_attn_t<4>(q, kc, vc, nq, nh, nkv, cap, nkeys, scale, pm, pl, pacc, qpos, causal, window, kbase, hs);
}

// Merge the splits: out[b][h][d] (bf16). Grid (nh, nq), block hd.
extern "C" __global__ void df_attn_merge(const float* pm, const float* pl, const float* pacc, bf16* out, int nq, int nh, int hd,
                                         int ns) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    float m = -INFINITY;
    for (int s = 0; s < ns; s++) m = fmaxf(m, pm[((size_t)h * ns + s) * nq + b]);
    float l = 0.0f, a = 0.0f;
    for (int s = 0; s < ns; s++) {
        const float ms = pm[((size_t)h * ns + s) * nq + b];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - m);
        l += w * pl[((size_t)h * ns + s) * nq + b];
        a += w * pacc[(((size_t)h * ns + s) * nq + b) * hd + d];
    }
    out[((size_t)b * nh + h) * hd + d] = f2bf(a / l);
}

#define DF_TOPK 32
#define DF_TKT 128  // df_topk threads

// Top k (<= DF_TOPK) of each row of logits (f32, v values, rows `stride` apart, rounded to bf16
// as the BF16 reference's): largest first, ties by lower id. Grid (rows, parts), DF_TKT threads:
// a block takes every parts-th run of DF_TKT values; vals, ids [row][part][k], merged by
// df_topk_merge.
extern "C" __global__ void df_topk(const float* logits, long long stride, int v, int k, float* vals, unsigned* ids, float mult, float cap) {
    __shared__ float cv[DF_TKT * DF_TOPK];
    __shared__ unsigned ci[DF_TKT * DF_TOPK];
    __shared__ float rv[DF_TKT];
    __shared__ unsigned ri[DF_TKT];
    const float* lr = logits + blockIdx.x * stride;
    const int t = threadIdx.x;
    float lv[DF_TOPK];
    unsigned li[DF_TOPK];
    int n = 0;
    const int parts = gridDim.y, out = (blockIdx.x * parts + blockIdx.y) * k;
    for (int i = blockIdx.y * DF_TKT + t; i < v; i += parts * DF_TKT) {
        float x = bfr(lr[i]);
        if (mult != 1.0f) x = bfr(x * mult);
        if (cap > 0.0f) x = bfr(bfr(tanhf(bfr(x / cap))) * cap);
        if (n < k) {
            int j = n++;
            while (j > 0 && lv[j - 1] < x) lv[j] = lv[j - 1], li[j] = li[j - 1], j--;
            lv[j] = x, li[j] = i;
        } else if (x > lv[k - 1]) {
            int j = k - 1;
            while (j > 0 && lv[j - 1] < x) lv[j] = lv[j - 1], li[j] = li[j - 1], j--;
            lv[j] = x, li[j] = i;
        }
    }
    for (int j = 0; j < k; j++) {
        cv[t * k + j] = j < n ? lv[j] : -INFINITY;
        ci[t * k + j] = j < n ? li[j] : 0xffffffffu;
    }
    __syncthreads();
    // k rounds: each thread's best remaining candidate (its list is sorted), block argmax.
    int head = 0;
    for (int r = 0; r < k; r++) {
        rv[t] = head < k ? cv[t * k + head] : -INFINITY;
        ri[t] = head < k ? ci[t * k + head] : 0xffffffffu;
        __syncthreads();
        for (int s = DF_TKT / 2; s > 0; s >>= 1) {
            if (t < s && (rv[t + s] > rv[t] || (rv[t + s] == rv[t] && ri[t + s] < ri[t]))) rv[t] = rv[t + s], ri[t] = ri[t + s];
            __syncthreads();
        }
        const unsigned win = ri[0];
        if (t == 0) {
            vals[out + r] = rv[0];
            ids[out + r] = win;
        }
        if (head < k && ci[t * k + head] == win) head++;
        __syncthreads();
    }
}

// The top k of `n` candidates per row (df_topk's parts). Block per row, 256 threads.
extern "C" __global__ void df_topk_merge(const float* pv, const unsigned* pi, int n, int k, float* vals, unsigned* ids) {
    __shared__ float rv[256];
    __shared__ unsigned ri[256];
    const int t = threadIdx.x;
    const size_t at = (size_t)blockIdx.x * n;
    unsigned done = 0;  // bit i: candidate t + 256 i is out
    for (int r = 0; r < k; r++) {
        float v = -INFINITY;
        unsigned id = 0xffffffffu;
        int mine = -1;
        for (int j = t, i = 0; j < n; j += 256, i++) {
            if (done >> i & 1) continue;
            const float x = pv[at + j];
            const unsigned y = pi[at + j];
            if (mine < 0 || x > v || (x == v && y < id)) v = x, id = y, mine = i;
        }
        rv[t] = v, ri[t] = id;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (t < s && (rv[t + s] > rv[t] || (rv[t + s] == rv[t] && ri[t + s] < ri[t]))) rv[t] = rv[t + s], ri[t] = ri[t + s];
            __syncthreads();
        }
        const unsigned win = ri[0];
        if (t == 0) vals[(size_t)blockIdx.x * k + r] = rv[0], ids[(size_t)blockIdx.x * k + r] = win;
        if (mine >= 0 && id == win) done |= 1u << mine;
        __syncthreads();
    }
}

// Candidate selector, greedy walk (CandidateSelector.select, temperature 0): from pred =
// anchor, per row j: score_c = unary_c + bf16(sum_r bf16(pred_cb[pred][r] * g[j][r]) *
// succ_cb[cand_c][r]); pred = the best candidate. One block of 256 threads.
extern "C" __global__ void df_select(const float* vals, const unsigned* ids, const bf16* g, const bf16* pred_cb,
                                     const bf16* succ_cb, unsigned anchor, int rows, int k, int rank, unsigned* out) {
    __shared__ float red[32];
    __shared__ unsigned pred;
    if (threadIdx.x == 0) pred = anchor;
    __syncthreads();
    for (int j = 0; j < rows; j++) {
        float best = -INFINITY;
        unsigned bi = 0;
        for (int c = 0; c < k; c++) {
            const unsigned cand = ids[(size_t)j * k + c];
            float s = 0.0f;
            for (int r = threadIdx.x; r < rank; r += blockDim.x) {
                const float a = bfr(bf2f(pred_cb[(size_t)pred * rank + r]) * bf2f(g[(size_t)j * rank + r]));
                s += a * bf2f(succ_cb[(size_t)cand * rank + r]);
            }
            s = block_sum(s, red);
            const float sc = bfr(vals[(size_t)j * k + c] + bfr(s));
            if (sc > best) best = sc, bi = cand;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            pred = bi;
            out[j] = bi;
        }
        __syncthreads();
    }
}

// y[r][n] = sum_k x[r][k] * w[n][k] for rows <= DF_GR (the block pass and short appends):
// memory-bound, each weight read once (cuBLAS BF16 GEMMs on sm_75 have no tensor cores and
// run at a fraction of the bandwidth). x is staged by DF_GKC-column chunks in shared memory;
// a warp owns DF_GN outputs, its lanes 8 columns each, fp32 sums. y: bf16, or f32 if f32_out.
// Grid: ceil(N / (8 * DF_GN)), block 256. Needs K % 8 == 0.
#define DF_GR 8
#define DF_GN 4
#define DF_GKC 2048
extern "C" __global__ void __launch_bounds__(256) df_gemv(const bf16* x, const bf16* w, void* y, int rows, int N, int K, int f32_out) {
    __shared__ __align__(16) bf16 xs[DF_GR * DF_GKC];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * 8 + warp) * DF_GN;
    float acc[DF_GN][DF_GR];
#pragma unroll
    for (int j = 0; j < DF_GN; j++)
#pragma unroll
        for (int r = 0; r < DF_GR; r++) acc[j][r] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += DF_GKC) {
        const int kc = min(DF_GKC, K - k0), c8 = kc >> 3;
        __syncthreads();
        for (int i = threadIdx.x; i < DF_GR * c8; i += blockDim.x) {
            const int r = i / c8, c = i - r * c8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < rows) v = *reinterpret_cast<const uint4*>(x + (size_t)r * K + k0 + c * 8);
            reinterpret_cast<uint4*>(xs + r * DF_GKC)[c] = v;
        }
        __syncthreads();
        for (int c = lane; c < c8; c += 32) {
            uint4 wv[DF_GN];
#pragma unroll
            for (int j = 0; j < DF_GN; j++)
                wv[j] = n0 + j < N ? __ldcs(reinterpret_cast<const uint4*>(w + (size_t)(n0 + j) * K + k0) + c) : make_uint4(0, 0, 0, 0);
            float wf[DF_GN][8];
#pragma unroll
            for (int j = 0; j < DF_GN; j++) {
                const unsigned u[4] = {wv[j].x, wv[j].y, wv[j].z, wv[j].w};
#pragma unroll
                for (int e = 0; e < 4; e++) wf[j][2 * e] = __uint_as_float(u[e] << 16), wf[j][2 * e + 1] = __uint_as_float(u[e] & 0xffff0000u);
            }
#pragma unroll
            for (int r = 0; r < DF_GR; r++) {
                const uint4 xv = reinterpret_cast<const uint4*>(xs + r * DF_GKC)[c];
                const unsigned u[4] = {xv.x, xv.y, xv.z, xv.w};
                float xf[8];
#pragma unroll
                for (int e = 0; e < 4; e++) xf[2 * e] = __uint_as_float(u[e] << 16), xf[2 * e + 1] = __uint_as_float(u[e] & 0xffff0000u);
#pragma unroll
                for (int j = 0; j < DF_GN; j++)
#pragma unroll
                    for (int e = 0; e < 8; e++) acc[j][r] = fmaf(wf[j][e], xf[e], acc[j][r]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < DF_GN; j++)
#pragma unroll
        for (int r = 0; r < DF_GR; r++) {
            const float v = warp_sum(acc[j][r]);
            if (lane == 0 && r < rows && n0 + j < N) {
                if (f32_out) reinterpret_cast<float*>(y)[(size_t)r * N + n0 + j] = v;
                else reinterpret_cast<bf16*>(y)[(size_t)r * N + n0 + j] = f2bf(v);
            }
        }
}
