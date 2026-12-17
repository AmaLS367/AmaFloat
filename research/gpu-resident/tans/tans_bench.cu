// Prototype: Huffman L8 (hi byte) vs tANS (hi byte, 2^RT states) GEMV, decoded in registers.
// One launch runs a "layer": every op (matrix) in order, like the megakernel without the
// grid barrier. Layout per segment: 128 columns (r * 32 + lane), word j of column c at
// base + j * 128 + c (as hgemv v1). Segment = slice (RESYNC, as today: every op pads every
// slice to its longest column) or warp (CONT: a column runs on through all the warp's slices
// of all ops; one pad per layer, one tANS state per column per layer).
// Checks: every op's y must equal pgemv's bit for bit (same slices and summation order).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <iterator>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include "hgemv.cu"

#ifndef RT
#define RT 11
#endif
#define TS (1 << RT)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

struct Op {
    const unsigned* stream; const unsigned* segoff; const unsigned char* lo; const unsigned* tab;  // tab: huf 128 words (u16 x256) / tans TS x (nb|sym<<8 | newbase<<16) packed
    const bf16* x; bf16* y; const bf16* w; int N, K, S; const unsigned* rot;  // rot[slice] = lane rot | row rot << 5 (ROT)
};

// MODE 0: Huffman L8, 1: tANS. CONT: streams continue across slices and ops.
template <int MODE, bool CONT, bool ROT = false>
__device__ __forceinline__ void layer(const Op* ops, int nops) {
    extern __shared__ float xs[];
    __shared__ __align__(16) uint2 tab[MODE ? TS : 1];
    __shared__ __align__(16) unsigned short lut[MODE ? 1 : 256];
    const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31, nwarp = gridDim.x * WPB;
    unsigned hi[R], lo_[R], nw0[R], st[R];
    int cnt[R];
    unsigned wi[R];
    const unsigned* sb = nullptr;
    bool live = false;
    for (int o = 0; o < nops; o++) {
        const Op op = ops[o];
        __syncthreads();
        if (MODE) {
            for (int i = threadIdx.x; i < TS; i += NT) {
                const unsigned e = __ldg(op.tab + i);
                tab[i] = make_uint2(e & 0xffffu, (e >> 16) << 3);
            }
        } else {
            for (int i = threadIdx.x; i < 128; i += NT) ((unsigned*)lut)[i] = __ldg(op.tab + i);
        }
        stage_x(op.x, xs, op.K);
        __syncthreads();
        const int N = op.N, K = op.K, S = op.S;
        for (int w = w0; w < S; w += nwarp) {
            int g0, g1;
            slice_of(N, S, w, g0, g1);
            const int nu = K >> 8, total = (g1 - g0) * nu;
            if (!CONT || !live) {
                sb = op.stream + op.segoff[CONT ? w0 : w] + lane;
                // CONT: the layer's first op passes the warp segment table in op 0.
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const unsigned* p = sb + r * 32;
                    hi[r] = __ldg(p);
                    lo_[r] = __ldg(p + 32 * R);
                    nw0[r] = __ldg(p + 64 * R);
                    cnt[r] = 64;
                    if (MODE) {
                        st[r] = (hi[r] >> (32 - RT)) << 3;
                        hi[r] = __funnelshift_l(lo_[r], hi[r], RT);
                        lo_[r] <<= RT;
                        cnt[r] -= RT;
                    }
                }
#pragma unroll
                for (int r = 0; r < R; r++) wi[r] = 3;
                live = true;
            }
            const unsigned rm = ROT ? __ldg(op.rot + w) : 0u, rl = rm & 31u, rr = (rm >> 5) & 3u;
            const int le = (lane + rl) & 31;  // chunk column this lane decodes
            unsigned roff[R];
#pragma unroll
            for (int r = 0; r < R; r++) roff[r] = (unsigned)((r + rr) & 3) * K;
            const unsigned char* pbase = op.lo + (size_t)g0 * R * K + le * 8;
            int pu = 0;
            uint2 lb[R];
#pragma unroll
            for (int r = 0; r < R; r++) lb[r] = __ldg(reinterpret_cast<const uint2*>(pbase + roff[r]));
            if (++pu == nu) { pu = 0; pbase += (size_t)R * K; }
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; r++) acc[r] = 0.0f;
            int u = 0, row0 = g0 * R;
            for (int it = 0; it < total; it++) {
                uint2 cl[R];
#pragma unroll
                for (int r = 0; r < R; r++) {
                    cl[r] = lb[r];
                    if (it + 1 < total) lb[r] = __ldg(reinterpret_cast<const uint2*>(pbase + (roff[r] + (unsigned)pu * 256u)));
                }
                if (++pu == nu) { pu = 0; pbase += (size_t)R * K; }
                const float* xp = xs + (le + 32 * u) * 8;
                const float4 xa = *reinterpret_cast<const float4*>(xp), xb = *reinterpret_cast<const float4*>(xp + 4);
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                constexpr int GSZ = (MODE && RT > 8) ? 2 : 4;  // symbols per refill check: GSZ x max bits <= 32
#pragma unroll
                for (int e = 0; e < 8; e += GSZ) {
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        if (cnt[r] < 32) {
                            hi[r] |= nw0[r] >> cnt[r];
                            lo_[r] |= __funnelshift_r(0u, nw0[r], cnt[r]);
                            cnt[r] += 32;
                            nw0[r] = __ldg(sb + (wi[r] * (32u * R) + r * 32u));
                            wi[r]++;
                        }
                    }
                    unsigned used[R];
#pragma unroll
                    for (int r = 0; r < R; r++) used[r] = 0;
#pragma unroll
                    for (int h = 0; h < GSZ; h++) {
                        const int ee = e + h;
#pragma unroll
                        for (int r = 0; r < R; r++) {
                            unsigned en;
                            if (MODE) {
                                const uint2 t = *reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(tab) + st[r]);
                                en = t.x;
                                const unsigned bits = __funnelshift_l(hi[r], 0u, en);  // top nb bits, 0 if nb == 0
                                st[r] = t.y + (bits << 3);
                            } else {
                                en = lut[hi[r] >> 24];
                            }
                            hi[r] = __funnelshift_l(lo_[r], hi[r], en);
                            lo_[r] = __funnelshift_l(0u, lo_[r], en);
                            used[r] += en;
                            const unsigned lw = ee < 4 ? cl[r].x : cl[r].y;
                            const float wv = __uint_as_float(__byte_perm(lw, en, 0x5066 | ((ee & 3) << 8)));
                            acc[r] = fmaf(wv, xv[ee], acc[r]);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; r++) cnt[r] -= used[r] & 0xff;
                }
                if (++u == nu) {
                    u = 0;
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        const float a = warp_sum(acc[r]);
                        if (lane == 0) op.y[row0 + ((r + rr) & 3)] = f2bf(a);
                        acc[r] = 0.0f;
                    }
                    row0 += R;
                }
            }
        }
    }
}

// BF16 reference over the same ops, slices and order (pgemv body).
__device__ __forceinline__ void layer_bf16(const Op* ops, int nops) {
    extern __shared__ float xs[];
    const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31, nwarp = gridDim.x * WPB;
    for (int o = 0; o < nops; o++) {
        const Op op = ops[o];
        __syncthreads();
        stage_x(op.x, xs, op.K);
        __syncthreads();
        const int N = op.N, K = op.K, S = op.S;
        for (int w = w0; w < S; w += nwarp) {
            int g0, g1;
            slice_of(N, S, w, g0, g1);
            const int nu = K >> 8, total = (g1 - g0) * nu;
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; r++) acc[r] = 0.0f;
            uint4 nx[R];
            auto wp = [&](int it, int r) { int g = g0 + it / nu, u = it % nu; return reinterpret_cast<const uint4*>(op.w + (size_t)(g * R + r) * K + (lane + 32 * u) * 8); };
#pragma unroll
            for (int r = 0; r < R; r++) nx[r] = __ldg(wp(0, r));
            for (int it = 0; it < total; it++) {
                const int u = it % nu;
                uint4 cw[R];
#pragma unroll
                for (int r = 0; r < R; r++) { cw[r] = nx[r]; if (it + 1 < total) nx[r] = __ldg(wp(it + 1, r)); }
                const float* xp = xs + (lane + 32 * u) * 8;
                const float4 xa = *reinterpret_cast<const float4*>(xp), xb = *reinterpret_cast<const float4*>(xp + 4);
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const unsigned q[4] = {cw[r].x, cw[r].y, cw[r].z, cw[r].w};
#pragma unroll
                    for (int e = 0; e < 8; e++) acc[r] = fmaf(__uint_as_float(e & 1 ? q[e >> 1] & 0xffff0000u : q[e >> 1] << 16), xv[e], acc[r]);
                }
                if (u == nu - 1) store_rows(acc, op.y, (g0 + it / nu) * R);
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(NT, MINB) k_bf16(const Op* ops, int n) { layer_bf16(ops, n); }
extern "C" __global__ void __launch_bounds__(NT, MINB) k_huf_rs(const Op* ops, int n) { layer<0, false>(ops, n); }
extern "C" __global__ void __launch_bounds__(NT, MINB) k_huf_ct(const Op* ops, int n) { layer<0, true>(ops, n); }
extern "C" __global__ void __launch_bounds__(NT, MINB) k_tans_rs(const Op* ops, int n) { layer<1, false>(ops, n); }
extern "C" __global__ void __launch_bounds__(NT, MINB) k_tans_ct(const Op* ops, int n) { layer<1, true>(ops, n); }
extern "C" __global__ void __launch_bounds__(NT, MINB) k_huf_cr(const Op* ops, int n) { layer<0, true, true>(ops, n); }
extern "C" __global__ void __launch_bounds__(NT, MINB) k_tans_cr(const Op* ops, int n) { layer<1, true, true>(ops, n); }

// ---------------------------------------------------------------- host
struct Mat { std::string name; int n, k; std::vector<uint16_t> w; };
static Mat load(const char* p) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    Mat m; m.name = p; int hk[2]; if (fread(hk, 4, 2, f) != 2) exit(1); m.n = hk[0]; m.k = hk[1];
    m.w.resize((size_t)m.n * m.k); if (fread(m.w.data(), 2, m.w.size(), f) != m.w.size()) exit(1); fclose(f); return m;
}
// Length-limited Huffman (package-merge, coin collector).
static std::vector<int> pm_lengths(const std::vector<uint64_t>& cnt, int L) {
    std::vector<int> syms; for (int i = 0; i < (int)cnt.size(); i++) if (cnt[i]) syms.push_back(i);
    std::vector<int> len(cnt.size(), 0);
    if (syms.size() == 1) { len[syms[0]] = 1; return len; }
    struct It { double w; std::vector<int> c; };
    std::vector<It> leaves; for (int s : syms) { leaves.push_back(It{(double)cnt[s], {}}); }
    for (size_t i = 0; i < syms.size(); i++) { leaves[i].c.assign(syms.size(), 0); leaves[i].c[i] = 1; }
    std::sort(leaves.begin(), leaves.end(), [](const It& a, const It& b) { return a.w < b.w; });
    std::vector<It> cur = leaves;
    for (int l = 1; l < L; l++) {
        std::vector<It> pk;
        for (size_t i = 0; i + 1 < cur.size(); i += 2) { It t{cur[i].w + cur[i + 1].w, cur[i].c}; for (size_t j = 0; j < t.c.size(); j++) t.c[j] += cur[i + 1].c[j]; pk.push_back(t); }
        std::vector<It> m; m.reserve(leaves.size() + pk.size());
        std::merge(leaves.begin(), leaves.end(), pk.begin(), pk.end(), std::back_inserter(m), [](const It& a, const It& b) { return a.w < b.w; });
        cur.swap(m);
    }
    for (size_t i = 0; i < 2 * syms.size() - 2; i++) for (size_t j = 0; j < syms.size(); j++) len[syms[j]] += cur[i].c[j];
    return len;
}
struct BitW { std::vector<uint32_t> w; uint64_t n = 0; void put(uint32_t v, int nb) { for (int i = nb - 1; i >= 0; i--) { if ((n & 31) == 0) w.push_back(0); if ((v >> i) & 1) w.back() |= 1u << (31 - (n & 31)); n++; } } };
struct Coder {  // per op
    int mode; std::vector<int> len; std::vector<uint32_t> code; std::vector<uint32_t> tabw;  // device table words
    std::vector<int> f; std::vector<std::vector<int>> enc;
};
static Coder make_coder(int mode, const Mat& m) {
    Coder c; c.mode = mode; std::vector<uint64_t> cnt(256, 0); for (auto v : m.w) cnt[v >> 8]++;
    if (mode == 0) {
        c.len = pm_lengths(cnt, 8); c.code.assign(256, 0);
        std::vector<int> ord(256); std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return c.len[a] != c.len[b] ? c.len[a] < c.len[b] : a < b; });
        uint32_t code = 0; int pl = 0; std::vector<uint16_t> lut(256, 0);
        for (int s : ord) { if (!c.len[s]) continue; code <<= (c.len[s] - pl); pl = c.len[s]; c.code[s] = code;
            for (uint32_t j = 0; j < (1u << (8 - pl)); j++) lut[(code << (8 - pl)) | j] = (uint16_t)(pl | s << 8); code++; }
        c.tabw.resize(128); memcpy(c.tabw.data(), lut.data(), 512);
    } else {
        // Normalized frequencies summing to TS, present symbols >= 1; fix the sum by least CE change.
        double tot = (double)m.w.size(); c.f.assign(256, 0);
        for (int s = 0; s < 256; s++) if (cnt[s]) c.f[s] = std::max(1, (int)std::floor(cnt[s] / tot * TS + 0.5));
        int sum = std::accumulate(c.f.begin(), c.f.end(), 0);
        while (sum != TS) {
            int best = -1; double bc = 1e300; int step = sum > TS ? -1 : 1;
            for (int s = 0; s < 256; s++) { if (!cnt[s] || (step < 0 && c.f[s] <= 1)) continue;
                double d = cnt[s] * (std::log2((double)c.f[s]) - std::log2((double)(c.f[s] + step))); if (d < bc) { bc = d; best = s; } }
            c.f[best] += step; sum += step;
        }
        std::vector<int> sym(TS); int pos = 0, stp = (TS >> 1) + (TS >> 3) + 3;
        for (int s = 0; s < 256; s++) for (int i = 0; i < c.f[s]; i++) { sym[pos] = s; pos = (pos + stp) & (TS - 1); }
        std::vector<int> nxt(c.f); c.enc.assign(256, {}); for (int s = 0; s < 256; s++) c.enc[s].assign(c.f[s], 0);
        c.tabw.resize(TS);
        for (int p = 0; p < TS; p++) { int s = sym[p], xsv = nxt[s]++; int nb = RT - (31 - __builtin_clz(xsv)); int nbase = (xsv << nb) - TS;
            c.enc[s][xsv - c.f[s]] = p; c.tabw[p] = (uint32_t)nb | (uint32_t)s << 8 | (uint32_t)nbase << 16; }
    }
    return c;
}
static int suggest_slices(int n, int warps, int gps) { int g = n / 4; long v = (long)warps * std::max(1L, std::lround((double)g / (warps * gps))); return (int)std::max(1L, std::min<long>(g, v)); }
static void slice_of_h(int N, int S, int w, int& g0, int& g1) { long long G = N / 4; g0 = (int)(w * G / S); g1 = (int)((w + 1) * G / S); }

struct Enc { std::vector<uint32_t> stream; std::vector<std::vector<uint32_t>> segoff, rot; size_t bits = 0; double drift = 0; };
// Encode a layer for one mode/cont. Segment lists: (op, slice) per segment in order.
static Enc encode(int mode, bool cont, bool rotate, const std::vector<Mat>& ms, const std::vector<Coder>& cs, const std::vector<int>& S, int nwarp) {
    Enc E; E.segoff.resize(ms.size());
    std::vector<std::vector<std::pair<int, int>>> segs;  // per segment: list of (op, slice)
    std::vector<std::pair<int, int>> segid;  // (op, slice) of segoff slot
    if (cont) { segs.resize(nwarp); for (size_t o = 0; o < ms.size(); o++) for (int s = 0; s < S[o]; s++) segs[s % nwarp].push_back({(int)o, s}); }
    else for (size_t o = 0; o < ms.size(); o++) for (int s = 0; s < S[o]; s++) segs.push_back({{(int)o, s}});
    E.rot.resize(ms.size());
    for (size_t o = 0; o < ms.size(); o++) { E.segoff[o].assign(cont ? nwarp : S[o], 0); E.rot[o].assign(S[o], 0); }
    // Approximate bit cost per symbol (for rotation choice): Huffman length or tANS -log2(f/T).
    auto cost = [&](int o, int sym) -> double { return mode == 0 ? cs[o].len[sym] : RT - std::log2((double)cs[o].f[sym]); };
    for (size_t sg = 0; sg < segs.size(); sg++) {
        std::vector<BitW> col(128);
        if (rotate) {
            std::vector<double> C(128, 0.0);
            for (auto [o, s] : segs[sg]) { const Mat& m = ms[o]; int g0, g1; slice_of_h(m.n, S[o], s, g0, g1); int nu = m.k / 256;
                double a[4][32] = {};  // bits of row-in-group q, chunk column cc
                for (int g = g0; g < g1; g++) for (int q = 0; q < 4; q++) for (int cc = 0; cc < 32; cc++) for (int u = 0; u < nu; u++) for (int e = 0; e < 8; e++)
                    a[q][cc] += cost(o, m.w[(size_t)(g * 4 + q) * m.k + (cc + 32 * u) * 8 + e] >> 8);
                double best = 1e300; int br = 0;
                static const int OBJ = getenv("ROT_OBJ") ? atoi(getenv("ROT_OBJ")) : 1;  // 0: min max, 1: min spread, 2: min sum of squares
                for (int rr = 0; rr < 4; rr++) for (int rl = 0; rl < 32; rl++) { double mx = -1e300, mn = 1e300, s1 = 0, s2 = 0;
                    double w2 = 0;  // within-row spread (coalescing) + small global term (end pad)
                    for (int r = 0; r < 4; r++) { double t1 = 0, t2 = 0; for (int l = 0; l < 32; l++) { double v = C[r * 32 + l] + a[(r + rr) & 3][(l + rl) & 31]; mx = std::max(mx, v); mn = std::min(mn, v); s1 += v; s2 += v * v; t1 += v; t2 += v * v; } w2 += t2 - t1 * t1 / 32; }
                    double sc = OBJ == 0 ? mx : OBJ == 1 ? mx - mn : OBJ == 2 ? s2 - s1 * s1 / 128 : w2 + 0.05 * (s2 - s1 * s1 / 128); if (sc < best) { best = sc; br = rl | rr << 5; } }
                E.rot[o][s] = br; int rl = br & 31, rr = br >> 5;
                for (int r = 0; r < 4; r++) for (int l = 0; l < 32; l++) C[r * 32 + l] += a[(r + rr) & 3][(l + rl) & 31];
                for (int r = 0; r < 4; r++) { double mn = *std::min_element(C.begin() + r * 32, C.begin() + r * 32 + 32), mx = *std::max_element(C.begin() + r * 32, C.begin() + r * 32 + 32); E.drift = std::max(E.drift, (mx - mn) / 32); }
            }
        }
        for (int c = 0; c < 128; c++) {
            int r = c / 32, lane = c % 32;
            std::vector<std::pair<int, int>> seq;  // (op, symbol)
            for (auto [o, s] : segs[sg]) { const Mat& m = ms[o]; int g0, g1; slice_of_h(m.n, S[o], s, g0, g1); int nu = m.k / 256;
                int rl = E.rot[o][s] & 31, rr = E.rot[o][s] >> 5, q = (r + rr) & 3, cc = (lane + rl) & 31;
                for (int g = g0; g < g1; g++) for (int u = 0; u < nu; u++) for (int e = 0; e < 8; e++) seq.push_back({o, m.w[(size_t)(g * 4 + q) * m.k + (cc + 32 * u) * 8 + e] >> 8}); }
            BitW& bw = col[c];
            if (mode == 0) { for (auto [o, sym] : seq) bw.put(cs[o].code[sym], cs[o].len[sym]); }
            else {
                std::vector<std::pair<uint32_t, int>> ch(seq.size()); uint32_t X = TS;
                for (long i = (long)seq.size() - 1; i >= 0; i--) { auto [o, s] = seq[i]; const Coder& cd = cs[o]; int nb = 0; while ((X >> nb) >= (uint32_t)(2 * cd.f[s])) nb++;
                    ch[i] = {X & ((1u << nb) - 1), nb}; X = cd.enc[s][(X >> nb) - cd.f[s]] + TS; }
                bw.put(X - TS, RT); for (auto& [v, nb] : ch) bw.put(v, nb);
            }
            E.bits += bw.n;
        }
        size_t H = 0; for (auto& b : col) H = std::max(H, b.w.size());
        uint32_t base = (uint32_t)E.stream.size();
        E.stream.resize(base + H * 128, 0);
        for (int c = 0; c < 128; c++) for (size_t j = 0; j < col[c].w.size(); j++) E.stream[base + j * 128 + c] = col[c].w[j];
        if (cont) { for (size_t o = 0; o < ms.size(); o++) E.segoff[o][sg] = base; }
        else E.segoff[segs[sg][0].first][segs[sg][0].second] = base;
    }
    E.stream.resize(E.stream.size() + 4 * 128 + 1024, 0);
    return E;
}

int main(int argc, char** argv) {
    std::vector<Mat> ms; for (int i = 1; i < argc; i++) ms.push_back(load(argv[i]));
    int dev = 0, sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    int kmax = 0; for (auto& m : ms) kmax = std::max(kmax, m.k);
    const size_t smem = (size_t)kmax * 4;
    const int NV = 7; void* ks[NV] = {(void*)k_bf16, (void*)k_huf_rs, (void*)k_huf_ct, (void*)k_tans_rs, (void*)k_tans_ct, (void*)k_huf_cr, (void*)k_tans_cr};
    const char* kn[NV] = {"bf16", "huf_resync", "huf_cont", "tans_resync", "tans_cont", "huf_cont_rot", "tans_cont_rot"};
    const int vmode[NV] = {0, 0, 0, 1, 1, 0, 1}; const bool vcont[NV] = {0, 0, 1, 0, 1, 1, 1}, vrot[NV] = {0, 0, 0, 0, 0, 1, 1};
    const char* only = getenv("VARIANTS");  // comma list of indices to run besides bf16
    int occ = 1 << 20;
    for (void* k : ks) { CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); int o; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, NT, smem)); occ = std::min(occ, o);
        cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, k)); fprintf(stderr, "regs %d local %zu static smem %zu\n", a.numRegs, a.localSizeBytes, a.sharedSizeBytes); }
    const int grid = sms * occ, nwarp = grid * WPB;
    std::vector<int> S; for (auto& m : ms) S.push_back(suggest_slices(m.n, nwarp, 16));
    printf("SMs %d blocks/SM %d warps %d RT %d\n", sms, occ, nwarp, RT);
    std::vector<Coder> ch, ct; for (auto& m : ms) { ch.push_back(make_coder(0, m)); ct.push_back(make_coder(1, m)); }
    double raw = 0; for (auto& m : ms) raw += 2.0 * m.n * m.k;
    // Device: weights (bf16 + lo), x, y per op.
    std::vector<bf16*> dw(ms.size()), dx(ms.size()), dy(ms.size()); std::vector<unsigned char*> dl(ms.size());
    for (size_t o = 0; o < ms.size(); o++) {
        auto& m = ms[o]; CK(cudaMalloc(&dw[o], m.w.size() * 2)); CK(cudaMemcpy(dw[o], m.w.data(), m.w.size() * 2, cudaMemcpyHostToDevice));
        std::vector<uint8_t> lo(m.w.size()); for (size_t i = 0; i < lo.size(); i++) lo[i] = (uint8_t)m.w[i];
        CK(cudaMalloc(&dl[o], lo.size())); CK(cudaMemcpy(dl[o], lo.data(), lo.size(), cudaMemcpyHostToDevice));
        std::vector<uint16_t> xh(m.k); for (int i = 0; i < m.k; i++) { float v = ((i * 7919 + o * 31) % 2001) / 1000.0f - 1.0f; uint32_t b; memcpy(&b, &v, 4); xh[i] = b >> 16; }
        CK(cudaMalloc(&dx[o], m.k * 2)); CK(cudaMemcpy(dx[o], xh.data(), m.k * 2, cudaMemcpyHostToDevice)); CK(cudaMalloc(&dy[o], m.n * 2));
    }
    auto mkops = [&](int mode, const Enc* E, unsigned* dstream, std::vector<unsigned*>& dseg, std::vector<unsigned*>& dtab, std::vector<unsigned*>& drot) {
        std::vector<Op> v(ms.size());
        for (size_t o = 0; o < ms.size(); o++) v[o] = Op{dstream, E ? dseg[o] : nullptr, dl[o], E ? dtab[o] : nullptr, dx[o], dy[o], dw[o], ms[o].n, ms[o].k, S[o], E ? drot[o] : nullptr};
        Op* d; CK(cudaMalloc(&d, v.size() * sizeof(Op))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(Op), cudaMemcpyHostToDevice)); return d;
    };
    std::vector<Op*> dops(NV, nullptr); std::vector<double> bytes(NV, raw); std::vector<int> run = {0};
    std::vector<unsigned*> none;
    dops[0] = mkops(0, nullptr, nullptr, none, none, none);
    double lobytes = raw / 2;
    for (int v = 1; v < NV; v++) {
        if (only && !strstr(only, std::to_string(v).c_str())) continue;
        run.push_back(v);
        int mode = vmode[v]; bool cont = vcont[v];
        auto& cs = mode ? ct : ch;
        Enc E = encode(mode, cont, vrot[v], ms, cs, S, nwarp);
        unsigned* ds; CK(cudaMalloc(&ds, E.stream.size() * 4)); CK(cudaMemcpy(ds, E.stream.data(), E.stream.size() * 4, cudaMemcpyHostToDevice));
        std::vector<unsigned*> dseg(ms.size()), dtab(ms.size()), drot(ms.size()); double meta = 0, tabb = 0;
        for (size_t o = 0; o < ms.size(); o++) {
            CK(cudaMalloc(&dseg[o], E.segoff[o].size() * 4)); CK(cudaMemcpy(dseg[o], E.segoff[o].data(), E.segoff[o].size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&dtab[o], cs[o].tabw.size() * 4)); CK(cudaMemcpy(dtab[o], cs[o].tabw.data(), cs[o].tabw.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&drot[o], E.rot[o].size() * 4)); CK(cudaMemcpy(drot[o], E.rot[o].data(), E.rot[o].size() * 4, cudaMemcpyHostToDevice)); if (vrot[v]) meta += E.rot[o].size();  // 7 bits per slice -> 1 B
            meta += cont ? (o == 0 ? E.segoff[o].size() * 4 : 0) : E.segoff[o].size() * 4; tabb += cs[o].tabw.size() * 4;
        }
        double sbytes = (E.stream.size() - 4 * 128 - 1024) * 4.0;
        bytes[v] = sbytes + lobytes + meta + tabb;
        printf("%-13s drift %5.1f w stream %.3f MB (payload bits %.3f MB, pad %.2f%%) meta %.1f KB tables %.1f KB -> saving %.3f%%\n", kn[v], E.drift, sbytes / 1e6, E.bits / 8e6, 100.0 * (sbytes * 8 - E.bits) / (sbytes * 8), meta / 1e3, tabb / 1e3, 100.0 * (1 - bytes[v] / raw));
        dops[v] = mkops(mode, &E, ds, dseg, dtab, drot);
    }
    const int nops = (int)ms.size();
    auto launch = [&](int v) { void* a[2] = {&dops[v], (void*)&nops}; CK(cudaLaunchKernel(ks[v], grid, NT, a, smem, 0)); };
    // Reference.
    launch(0); CK(cudaDeviceSynchronize());
    std::vector<std::vector<uint16_t>> yref(ms.size());
    for (size_t o = 0; o < ms.size(); o++) { yref[o].resize(ms[o].n); CK(cudaMemcpy(yref[o].data(), dy[o], ms[o].n * 2, cudaMemcpyDeviceToHost)); }
    for (int v : run) { if (!v) continue;
        for (size_t o = 0; o < ms.size(); o++) { std::vector<uint16_t> p(yref[o]); for (auto& q : p) q = ~q; CK(cudaMemcpy(dy[o], p.data(), p.size() * 2, cudaMemcpyHostToDevice)); }
        launch(v); CK(cudaDeviceSynchronize());
        long bad = 0; for (size_t o = 0; o < ms.size(); o++) { std::vector<uint16_t> yy(ms[o].n); CK(cudaMemcpy(yy.data(), dy[o], ms[o].n * 2, cudaMemcpyDeviceToHost)); for (int i = 0; i < ms[o].n; i++) bad += yy[i] != yref[o][i]; }
        printf("check %-12s mismatches %ld\n", kn[v], bad);
        if (bad) return 1;
    }
    // Timing: graphs of ITERS launches, ABBA-ish rounds, median of rounds.
    const int ITERS = 100, ROUNDS = 7;
    cudaStream_t st; CK(cudaStreamCreate(&st));
    std::vector<cudaGraphExec_t> gx(NV);
    for (int v : run) { cudaGraph_t g; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < ITERS; i++) { void* a[2] = {&dops[v], (void*)&nops}; CK(cudaLaunchKernel(ks[v], grid, NT, a, smem, st)); }
        CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&gx[v], g, 0)); CK(cudaGraphLaunch(gx[v], st)); }
    CK(cudaStreamSynchronize(st));
    std::vector<std::vector<double>> t(NV); const int nr = (int)run.size();
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int rd = 0; rd < ROUNDS; rd++) for (int i = 0; i < nr; i++) { int v = run[rd & 1 ? nr - 1 - i : i];
        CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(gx[v], st)); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1)); float ms_; CK(cudaEventElapsedTime(&ms_, e0, e1)); t[v].push_back(ms_ * 1e3 / ITERS); }
    double tb = 0;
    for (int v : run) { std::sort(t[v].begin(), t[v].end()); double med = t[v][ROUNDS / 2]; if (!v) tb = med;
        printf("%-13s %8.1f us/layer  saving %6.3f%%  vs bf16 x%.3f\n", kn[v], med, 100.0 * (1 - bytes[v] / raw), med / tb); }
    return 0;
}
