// Micro-benchmark: int4 GEMV (128-groups, f16 scale, zero point) on plain packed nibbles
// against the same GEMV on Huffman-coded nibble pairs (one table lookup per two weights).
//
//   nvcc -O3 -std=c++17 -arch=sm_86 -o int4_bench int4_bench.cu && ./int4_bench FILE.i4m...
//
// Both kernels add the same floats in the same order, so their outputs must be bit-identical.
// Weights enter as 1 + q/16 (bf16-like bits built without a conversion); the offset is undone
// together with the zero point: s * sum((q - z) x) = 16 s * (sum((1 + q/16) x) - (1 + z/16) sum(x)).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
typedef unsigned u32;
#define NT 256
#define WPB 8
#define R 4
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

__host__ __device__ inline void slice_of(int G, int S, int w, int& g0, int& g1) { g0 = (int)((long long)w * G / S); g1 = (int)((long long)(w + 1) * G / S); }

// Side data of a (row group, window of 256): f16 scales [half][row], then zeros, 4 bits each
// [half][row] plus 3-bit table ids: 6 words.
struct Side { u32 v[6]; };

__device__ __forceinline__ void stage(const float* x, float* xs, float* xg, int K) {
    for (int i = threadIdx.x; i < K; i += NT) xs[i] = x[i];
    // Sum of every lane's 8 inputs.
    for (int i = threadIdx.x; i < K / 8; i += NT) {
        float s = 0;
        for (int e = 0; e < 8; e++) s += x[8 * i + e];
        xg[i] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ void finish_window(float (&p)[R], float (&acc)[R], const uint2 sc, u32 zw, float xsum) {
#pragma unroll
    for (int r = 0; r < R; r++) {
        const u32 h = r & 1 ? (r & 2 ? sc.y : sc.x) >> 16 : (r & 2 ? sc.y : sc.x) & 0xffffu;
        const float s = __half2float(__ushort_as_half((unsigned short)h));
        const float z = __uint_as_float(0x3f800000u | ((zw >> (4 * r)) & 15u) << 19);
        acc[r] = fmaf(s, fmaf(-z, xsum, p[r]), acc[r]);
        p[r] = 0;
    }
}

__device__ __forceinline__ void store(float (&acc)[R], float* y, int row0) {
#pragma unroll
    for (int r = 0; r < R; r++) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((threadIdx.x & 31) == 0) y[row0 + r] = v * 16.0f;
        acc[r] = 0;
    }
}

// W: [row group][window][lane] uint4, one word (8 weights) per row.
template <int MINB>
__global__ void __launch_bounds__(NT, MINB) plain4(const uint4* __restrict__ W, const Side* __restrict__ side, const float* __restrict__ x, float* __restrict__ y, int G, int K, int S) {
    extern __shared__ __align__(16) float xs[];
    float* xg = xs + K;
    stage(x, xs, xg, K);
    const int lane = threadIdx.x & 31, nu = K >> 8;
    for (int w = blockIdx.x * WPB + (threadIdx.x >> 5); w < S; w += gridDim.x * WPB) {
        int g0, g1;
        slice_of(G, S, w, g0, g1);
        float acc[R] = {0, 0, 0, 0}, p[R] = {0, 0, 0, 0};
        const int end = g1 * nu;
        int it = g0 * nu, u = 0, g = g0;
        uint4 nx = __ldg(W + it * 32 + lane);
        for (; it < end; it++) {
            const uint4 q = nx;
            if (it + 1 < end) nx = __ldg(W + (it + 1) * 32 + lane);
            const uint2 sc = __ldg((const uint2*)(side[it].v + (lane >> 4) * 2));
            const u32 zw = __ldg(side[it].v + 4) >> (16 * (lane >> 4));
            const int c = lane + 32 * u;
            const float4 xa = *(const float4*)(xs + c * 8), xb = *(const float4*)(xs + c * 8 + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const u32 qv[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int e = 0; e < 8; e++)
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const u32 b = e < 5 ? qv[r] << (19 - 4 * e) : qv[r] >> (4 * e - 19);
                    p[r] = fmaf(__uint_as_float((b & 0x00780000u) | 0x3f800000u), xv[e], p[r]);
                }
            finish_window(p, acc, sc, zw, xg[c]);
            if (++u == nu) { u = 0; store(acc, y, g++ * R); }
        }
    }
}

// Table entry: (1 + q1/16) >> 19 at bit 19 | (1 + q0/16) >> 19 at bit 6 | code length.
template <int LB, int NB, int MINB, int V>
__global__ void __launch_bounds__(NT, MINB) huff4(const u32* __restrict__ stream, const u32* __restrict__ off, const u32* __restrict__ lutg, const Side* __restrict__ side, const float* __restrict__ x, float* __restrict__ y, int G, int K, int S) {
    extern __shared__ __align__(16) float xs[];
    float* xg = xs + K;
    u32* lut = (u32*)(xg + K / 8);
    for (int i = threadIdx.x; i < (NB << LB); i += NT) lut[i] = __ldg(lutg + i);
    stage(x, xs, xg, K);
    const int lane = threadIdx.x & 31, nu = K >> 8;
    for (int w = blockIdx.x * WPB + (threadIdx.x >> 5); w < S; w += gridDim.x * WPB) {
        int g0, g1;
        slice_of(G, S, w, g0, g1);
        const u32* sb = stream + off[w] + lane;
        u32 hi[R], lo[R], n0[R], n1[R];
        int cnt[R], wi[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            hi[r] = __ldg(sb + r * 32); lo[r] = __ldg(sb + r * 32 + 128); n0[r] = __ldg(sb + r * 32 + 256); n1[r] = __ldg(sb + r * 32 + 384);
            cnt[r] = 64; wi[r] = 4;
        }
        float acc[R] = {0, 0, 0, 0}, p[R] = {0, 0, 0, 0};
        const int end = g1 * nu;
        int u = 0, g = g0;
        for (int it = g0 * nu; it < end; it++) {
            const uint2 sc = __ldg((const uint2*)(side[it].v + (lane >> 4) * 2));
            const u32 zw = __ldg(side[it].v + 4) >> (16 * (lane >> 4));
            u32 base[R];
            if (NB > 1) {
                const u32 bw = __ldg(side[it].v + 5) >> (16 * (lane >> 4));
#pragma unroll
                for (int r = 0; r < R; r++) base[r] = ((bw >> (4 * r)) & 15u) << LB;
            }
            const int c = lane + 32 * u;
            const float4 xa = *(const float4*)(xs + c * 8), xb = *(const float4*)(xs + c * 8 + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int e = 0; e < 8; e += 4) {
                // V = 0: refill behind a branch, 64-bit shift per code. V = 1: one 64-bit shift per
                // two codes (both lie in hi). V = 2: also refill without branches.
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (V < 2) {
                        if (cnt[r] < 2 * LB) {
                            hi[r] |= n0[r] >> cnt[r];
                            lo[r] |= __funnelshift_r(0u, n0[r], cnt[r]);
                            cnt[r] += 32;
                            n0[r] = n1[r];
                            n1[r] = __ldg(sb + ((u32)wi[r]++ * 128u + r * 32u));
                        }
                    } else {
                        const bool f = cnt[r] < 2 * LB;
                        const u32 v = f ? n0[r] : 0u;
                        hi[r] |= __funnelshift_rc(v, 0u, cnt[r]);
                        lo[r] |= __funnelshift_r(0u, v, cnt[r]);
                        cnt[r] += f ? 32 : 0;
                        wi[r] += f ? 1 : 0;
                        n0[r] = __ldg(sb + ((u32)(wi[r] - 2) * 128u + r * 32u));
                    }
                }
                u32 used[R] = {0, 0, 0, 0};
#pragma unroll
                for (int h = 0; h < 4; h += 2)
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        const u32 win = V && h ? __funnelshift_l(0u, hi[r], used[r]) : hi[r];
                        const u32 i = win >> (32 - LB), en = lut[NB > 1 ? i | base[r] : i];
                        if (!V) {
                            hi[r] = __funnelshift_l(lo[r], hi[r], en);
                            lo[r] = __funnelshift_l(0u, lo[r], en);
                        }
                        used[r] += en;
                        p[r] = fmaf(__uint_as_float((en << 13) & 0xfff80000u), xv[e + h], p[r]);
                        p[r] = fmaf(__uint_as_float(en & 0xfff80000u), xv[e + h + 1], p[r]);
                    }
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (V) {
                        hi[r] = __funnelshift_l(lo[r], hi[r], used[r]);
                        lo[r] = __funnelshift_l(0u, lo[r], used[r]);
                    }
                    cnt[r] -= used[r] & 31;
                }
            }
            finish_window(p, acc, sc, zw, xg[c]);
            if (++u == nu) { u = 0; store(acc, y, g++ * R); }
        }
    }
}

// ---- host ----
struct Mat { int n, k; std::vector<unsigned char> q, z; std::vector<unsigned short> s; };
static Mat load(const char* path) {
    FILE* f = fopen(path, "rb"); char m[4]; u32 d[2]; Mat a;
    if (!f || fread(m, 1, 4, f) != 4 || memcmp(m, "I4M1", 4) || fread(d, 4, 2, f) != 2) { printf("bad file %s\n", path); exit(1); }
    a.n = d[0]; a.k = d[1]; size_t ng = (size_t)a.n * (a.k / 128);
    a.q.resize((size_t)a.n * a.k / 2); a.s.resize(ng); a.z.resize(ng);
    if (fread(a.q.data(), 1, a.q.size(), f) != a.q.size() || fread(a.s.data(), 2, ng, f) != ng || fread(a.z.data(), 1, ng, f) != ng) { printf("short file\n"); exit(1); }
    fclose(f); return a;
}
// Package-merge code lengths.
static std::vector<int> lengths(const std::vector<double>& c, int L) {
    typedef std::pair<double, std::vector<int>> It; std::vector<It> leaf, cur; std::vector<int> l(c.size(), 0);
    for (size_t i = 0; i < c.size(); i++) if (c[i] > 0) leaf.push_back({c[i], {(int)i}});
    if (leaf.size() == 1) { l[leaf[0].second[0]] = 1; return l; }
    auto less = [](const It& a, const It& b) { return a.first < b.first; };
    std::stable_sort(leaf.begin(), leaf.end(), less); cur = leaf;
    for (int d = 1; d < L; d++) {
        std::vector<It> m = leaf;
        for (size_t i = 0; i + 1 < cur.size(); i += 2) { It p = cur[i]; p.first += cur[i + 1].first; p.second.insert(p.second.end(), cur[i + 1].second.begin(), cur[i + 1].second.end()); m.push_back(p); }
        std::stable_sort(m.begin(), m.end(), less); cur = m;
    }
    for (size_t i = 0; i < 2 * leaf.size() - 2; i++) for (int s : cur[i].second) l[s]++;
    return l;
}
struct Enc { std::vector<u32> stream, off, lut; std::vector<Side> side; };
static Enc encode(const Mat& a, int S, int LB, int NB) {
    const int G = a.n / R, nu = a.k / 256, gk = a.k / 128;
    std::vector<int> book((size_t)a.n * gk, 0);
    auto byte_at = [&](int row, int b) { return a.q[(size_t)row * (a.k / 2) + b]; };
    std::vector<std::vector<double>> h(NB, std::vector<double>(256, 0));
    auto hist = [&] { for (auto& v : h) std::fill(v.begin(), v.end(), 0.0); for (int r = 0; r < a.n; r++) for (int g = 0; g < gk; g++) for (int b = 0; b < 64; b++) h[book[(size_t)r * gk + g]][byte_at(r, g * 64 + b)]++; };
    if (NB > 1) {  // k-means on coded size, started from the groups' spread and mean
        std::vector<std::pair<double, size_t>> o;
        for (int r = 0; r < a.n; r++) for (int g = 0; g < gk; g++) { double m = 0, v = 0; for (int b = 0; b < 64; b++) for (int q : {byte_at(r, g * 64 + b) & 15, byte_at(r, g * 64 + b) >> 4}) { m += q; v += q * q; } m /= 128; o.push_back({v / 128 - m * m, (size_t)r * gk + g}); }
        std::sort(o.begin(), o.end()); for (size_t i = 0; i < o.size(); i++) book[o[i].second] = (int)(i * NB / o.size());
        for (int t = 0; t < 5; t++) {
            hist(); std::vector<std::vector<float>> c(NB, std::vector<float>(256));
            for (int k = 0; k < NB; k++) { double s = 0; for (double v : h[k]) s += v; for (int i = 0; i < 256; i++) c[k][i] = (float)std::log2((s + 12.8) / (h[k][i] + .05)); }
            for (int r = 0; r < a.n; r++) for (int g = 0; g < gk; g++) { float best = 1e30f; for (int k = 0; k < NB; k++) { float s = 0; for (int b = 0; b < 64; b++) s += c[k][byte_at(r, g * 64 + b)]; if (s < best) { best = s; book[(size_t)r * gk + g] = k; } } }
        }
    }
    hist();
    Enc e; e.lut.assign((size_t)NB << LB, 0);
    std::vector<std::vector<int>> len(NB); std::vector<std::vector<u32>> code(NB, std::vector<u32>(256));
    for (int k = 0; k < NB; k++) {
        len[k] = lengths(h[k], LB); std::vector<int> o; for (int s = 0; s < 256; s++) if (len[k][s]) o.push_back(s);
        std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return len[k][x] < len[k][y]; });
        u32 c = 0; int pl = 0;
        for (int s : o) {
            int l = len[k][s]; c <<= l - pl; pl = l; code[k][s] = c;
            const u32 v0 = (0x3f800000u | (u32)(s & 15) << 19) >> 19, v1 = (0x3f800000u | (u32)(s >> 4) << 19);
            for (u32 i = c << (LB - l); i < (c + 1) << (LB - l); i++) e.lut[((size_t)k << LB) + i] = v1 | v0 << 6 | (u32)l;
            c++;
        }
    }
    e.off.push_back(0);
    for (int w = 0; w < S; w++) {
        int g0, g1; slice_of(G, S, w, g0, g1);
        std::vector<std::vector<u32>> col(128); size_t mx = 0;
        for (int c = 0; c < 128; c++) {
            const int r = c / 32, lane = c % 32; unsigned long long buf = 0; int nb = 0;
            for (int g = g0; g < g1; g++) for (int u = 0; u < nu; u++) for (int b = 0; b < 4; b++) {
                const int row = g * R + r, k = book[(size_t)row * gk + 2 * u + (lane >> 4)], s = byte_at(row, (lane + 32 * u) * 4 + b);
                buf = buf << len[k][s] | code[k][s]; nb += len[k][s];
                if (nb >= 32) { nb -= 32; col[c].push_back((u32)(buf >> nb)); buf &= (1ull << nb) - 1; }
            }
            if (nb) col[c].push_back((u32)(buf << (32 - nb)));
            mx = std::max(mx, col[c].size());
        }
        const size_t o = e.stream.size(); e.stream.resize(o + mx * 128, 0);
        for (int c = 0; c < 128; c++) for (size_t i = 0; i < col[c].size(); i++) e.stream[o + i * 128 + c] = col[c][i];
        e.off.push_back((u32)e.stream.size());
    }
    e.side.assign((size_t)G * nu, Side{});
    for (int g = 0; g < G; g++) for (int u = 0; u < nu; u++) for (int hf = 0; hf < 2; hf++) for (int r = 0; r < R; r++) {
        const size_t i = (size_t)(g * R + r) * gk + 2 * u + hf; Side& s = e.side[(size_t)g * nu + u];
        s.v[hf * 2 + r / 2] |= (u32)a.s[i] << (16 * (r & 1)); s.v[4] |= (u32)a.z[i] << (16 * hf + 4 * r); s.v[5] |= (u32)book[i] << (16 * hf + 4 * r);
    }
    return e;
}
template <class T> T* up(const std::vector<T>& v, size_t extra = 0) { T* p; CK(cudaMalloc(&p, (v.size() + extra) * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

template <class F> double timed(F run, int iters) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; i++) run(i);
    CK(cudaEventRecord(a)); for (int i = 0; i < iters; i++) run(i); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); return ms * 1e3 / iters;
}

int main(int argc, char** argv) {
    int dev = 0, sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    for (int fi = 1; fi < argc; fi++) {
        const Mat a = load(argv[fi]); const int G = a.n / R, K = a.k, nu = K / 256; const size_t nw = (size_t)a.n * K;
        const int M = 3, grid = sms * M, W = grid * WPB, S = std::min(G, W * std::max(1, (int)std::lround((double)G / (W * 16))));
        std::vector<uint4> pw((size_t)G * nu * 32);
        for (int g = 0; g < G; g++) for (int u = 0; u < nu; u++) for (int l = 0; l < 32; l++) { u32 v[4]; for (int r = 0; r < R; r++) memcpy(&v[r], &a.q[(size_t)(g * R + r) * (K / 2) + (l + 32 * u) * 4], 4); pw[((size_t)g * nu + u) * 32 + l] = {v[0], v[1], v[2], v[3]}; }
        std::vector<float> x(K); for (int i = 0; i < K; i++) x[i] = ((i * 7919) % 2001) / 1000.0f - 1.0f;
        std::vector<double> ref(a.n, 0), mag(a.n, 0);
        for (int r = 0; r < a.n; r++) for (int i = 0; i < K; i++) { const size_t g = (size_t)r * (K / 128) + i / 128; const int q = a.q[(size_t)r * (K / 2) + i / 2] >> (4 * (i & 1)) & 15; const double t = (double)__half2float(__ushort_as_half(a.s[g])) * (q - a.z[g]) * x[i]; ref[r] += t; mag[r] += std::fabs(t); }
        const int copies = (int)((48u << 20) / (nw / 2)) + 1; const int iters = nw > 30000000 ? 100 : 300;
        std::vector<uint4*> dp; for (int i = 0; i < copies; i++) dp.push_back(up(pw));
        float* dx = up(x); std::vector<float> yz(a.n, 0), yp(a.n), yh(a.n); float* dy = up(yz);
        const char* name = strrchr(argv[fi], '/') ? strrchr(argv[fi], '/') + 1 : argv[fi];
        printf("%s %dx%d slices %d grid %d\n", name, a.n, K, S, grid);
        const size_t side_b = (size_t)G * nu * 20;
        auto test = [&](auto kern, int LB, int NB, const char* label) {
            Enc e = encode(a, S, LB, NB); u32 *dof = up(e.off), *dl = up(e.lut); Side* ds = up(e.side); std::vector<u32*> dst;
            for (int i = 0; i < copies; i++) dst.push_back(up(e.stream, 1024));
            const size_t sp = (K + K / 8) * 4, sh = sp + ((size_t)NB << LB) * 4;
            auto rp = [&](int i) { plain4<M><<<grid, NT, sp>>>(dp[i % copies], ds, dx, dy, G, K, S); };
            auto rh = [&](int i) { kern<<<grid, NT, sh>>>(dst[i % copies], dof, dl, ds, dx, dy, G, K, S); };
            rp(0); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(yp.data(), dy, a.n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemset(dy, 0, a.n * 4)); rh(0); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(yh.data(), dy, a.n * 4, cudaMemcpyDeviceToHost));
            int bad = 0; double err = 0; for (int r = 0; r < a.n; r++) { bad += memcmp(&yp[r], &yh[r], 4) != 0; err = std::max(err, std::fabs(yp[r] - ref[r]) / mag[r]); }
            std::vector<double> tp, th; for (int k = 0; k < 4; k++) { tp.push_back(timed(rp, iters)); th.push_back(timed(rh, iters)); }
            std::sort(tp.begin(), tp.end()); std::sort(th.begin(), th.end());
            const double pb = nw / 2 + side_b, hb = e.stream.size() * 4.0 + e.off.size() * 4.0 + e.lut.size() * 4.0 + side_b + (NB > 1 ? (double)G * nu * 4 : 0);
            printf("  %-14s size %6.2f%%  plain %7.1f us (%5.1f GB/s)  huff %7.1f us  speed x%.3f [%.3f..%.3f]  mismatches %d  err %.1e\n", label, 100 * hb / pb, tp[1], pb / tp[1] / 1e3, th[1], tp[1] / th[1], tp[0] / th[3], tp[3] / th[0], bad, err);
            fflush(stdout); for (u32* p : dst) cudaFree(p); cudaFree(dof); cudaFree(dl); cudaFree(ds);
        };
        test(huff4<11, 1, M, 0>, 11, 1, "L11 v0");
        test(huff4<11, 1, M, 1>, 11, 1, "L11 v1");
        test(huff4<11, 1, M, 2>, 11, 1, "L11 v2");
        test(huff4<10, 1, M, 1>, 10, 1, "L10 v1");
        test(huff4<10, 4, M, 1>, 10, 4, "L10 v1 4 tables");
        for (auto p : dp) cudaFree(p); cudaFree(dx); cudaFree(dy);
    }
}
