// GEMV over Huffman-coded BF16 (L8 on the high byte): the shipping HZ2 loop against one word queue per slice.
//   nvcc -O3 -std=c++17 -arch=sm_86 -DMINB=2 -I../../crates/amafloat-engine/kernels -Xcompiler -fopenmp -o queue_bench queue_bench.cu
//   ./queue_bench MATRIX.bin...            (extract.py; env ONLY=name,name  ROUNDS=9)
// Queue layout: a lane has RS streams (rows r, r + RS, .. of a group share stream r, alternating per half
// chunk of 4 weights); at every refill the lanes that need a word take the next ones in lane order.
// y must equal the plain BF16 GEMV bit for bit (same slices, same summation order).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "common.cuh"
#include "hz2_loop.cuh"
using std::vector; typedef long long ll;
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define NT 256
#define WPB (NT / 32)
#ifndef MINB
#define MINB 2
#endif
struct Op { const unsigned* stream; const unsigned* meta; const unsigned short* lut; const unsigned char* lo; const bf16* w; const bf16* x; bf16* y; int N, K, S; };

struct QS { unsigned hi, lo, n0; int cnt; };
__device__ __forceinline__ unsigned qpop(const unsigned* q, unsigned& p, bool need, unsigned below, unsigned old) {
    const unsigned m = __ballot_sync(0xffffffffu, need);
    if (need) old = ldg_s(q + (p + __popc(m & below)));
    p += __popc(m);
    return old;
}
template <int RS, bool FIRST>
__device__ __forceinline__ void q_half(QS (&st)[RS], const unsigned* q, unsigned& p, unsigned below, const unsigned short* lut, const unsigned (&lw)[HR], float4 x, float (&f)[HR]) {
    const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int r0 = 0; r0 < HR; r0 += RS) {
#pragma unroll
        for (int s = 0; s < RS; s++) {
            QS& t = st[s]; const bool need = t.cnt < 32;
            if (need) { t.hi |= t.n0 >> t.cnt; t.lo |= __funnelshift_r(0u, t.n0, t.cnt); t.cnt += 32; }
            t.n0 = qpop(q, p, need, below, t.n0);
        }
        unsigned used[RS], e0[RS];
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int s = 0; s < RS; s++) {
                const int r = r0 + s;
                const unsigned o = h ? __funnelshift_l(st[s].hi, st[s].hi, used[s]) & 0x1feu : (st[s].hi >> 23) & 0x1feu;
                const unsigned e = *reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(lut) + o);
                used[s] = h ? used[s] + e : e + 9;
                const float v = hz_val(lw[r], e, h);
                if (!FIRST) f[r] = __fmaf_rn(v, xv[h], f[r]);
                else if (h == 0) e0[s] = e;
                else if (h == 1) f[r] = __fmaf_rn(hz_val(lw[r], e0[s], 0), xv[0], __fmul_rn(v, xv[1]));
                else f[r] = __fmaf_rn(v, xv[h], f[r]);
            }
#pragma unroll
        for (int s = 0; s < RS; s++) {
            const unsigned len = (used[s] & 0xff) - 9;
            st[s].hi = __funnelshift_lc(st[s].lo, st[s].hi, len); st[s].lo = __funnelshift_lc(0u, st[s].lo, len); st[s].cnt -= len;
        }
    }
}
extern __shared__ float xs[];
// RS 0: plain BF16, -1: HZ2, else streams per lane of the queue layout.
template <int RS> __global__ void __launch_bounds__(NT, MINB) gemv(const Op op) {
    __shared__ __align__(16) unsigned short lut[512];
    if (RS) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)op.lut + threadIdx.x);
    for (int i = threadIdx.x; i < op.K; i += NT) xs[i] = bf2f(op.x[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31, K = op.K, nu = K >> 8, G = op.N / HR, S = op.S;
    for (int s = blockIdx.x * WPB + (threadIdx.x >> 5); s < S; s += gridDim.x * WPB) {
        const int g0 = (ll)s * G / S, g1 = (ll)(s + 1) * G / S, total = (g1 - g0) * nu;
        HzStream st[HR]; QS qs[RS > 0 ? RS : 1]; unsigned p = 0; const unsigned below = (1u << lane) - 1u;
        if (RS < 0) { unsigned i0[HR]; hz2_start(op.meta, s, lane, i0); hz2_init<0>(st[0], op.stream, i0[0]); hz2_init<1>(st[1], op.stream, i0[1]); hz2_init<2>(st[2], op.stream, i0[2]); hz2_init<3>(st[3], op.stream, i0[3]); }
        if (RS > 0) {
            p = __ldg(op.meta + s);
#pragma unroll
            for (int r = 0; r < RS; r++) { const unsigned* c = op.stream + (p + r * 32 + lane); qs[r].hi = ldg_s(c); qs[r].lo = ldg_s(c + 32 * RS); qs[r].n0 = ldg_s(c + 64 * RS); qs[r].cnt = 64; }
            p += 96 * RS;
        }
        const unsigned char* pb = op.lo + (size_t)g0 * HR * K + lane * 8; const uint4* wb = (const uint4*)(op.w + (size_t)g0 * HR * K + lane * 8);
        uint2 lb[HR]; uint4 nw[HR]; float acc[HR]; int u = 0, pu = 0, row = g0 * HR;
#pragma unroll
        for (int r = 0; r < HR; r++) { acc[r] = 0.0f; if (RS) lb[r] = __ldg((const uint2*)(pb + (unsigned)r * K)); else nw[r] = __ldg((const uint4*)((const char*)wb + 2u * r * K)); }
        if (++pu == nu) { pu = 0; pb += (size_t)HR * K; wb = (const uint4*)((const char*)wb + (size_t)2 * HR * K); }
        for (int it = 0; it < total; it++) {
            uint2 cl[HR]; uint4 cw[HR];
#pragma unroll
            for (int r = 0; r < HR; r++) {
                if (RS) { cl[r] = lb[r]; if (it + 1 < total) lb[r] = __ldg((const uint2*)(pb + ((unsigned)r * K + (unsigned)pu * 256u))); }
                else { cw[r] = nw[r]; if (it + 1 < total) nw[r] = __ldg((const uint4*)((const char*)wb + 2u * ((unsigned)r * K + (unsigned)pu * 256u))); }
            }
            if (++pu == nu) { pu = 0; pb += (size_t)HR * K; wb = (const uint4*)((const char*)wb + (size_t)2 * HR * K); }
            const float* xp = xs + (lane + 32 * u) * 8; const float4 xa = *(const float4*)xp, xb = *(const float4*)(xp + 4);
            float f[HR];
            if (RS) {
                unsigned lw[HR];
#pragma unroll
                for (int r = 0; r < HR; r++) lw[r] = cl[r].x;
                if constexpr (RS < 0) hz_half<true>(st, op.stream, lut, lw, xa, f); else if constexpr (RS > 0) q_half<RS, true>(qs, op.stream, p, below, lut, lw, xa, f);
#pragma unroll
                for (int r = 0; r < HR; r++) lw[r] = cl[r].y;
                if constexpr (RS < 0) hz_half<false>(st, op.stream, lut, lw, xb, f); else if constexpr (RS > 0) q_half<RS, false>(qs, op.stream, p, below, lut, lw, xb, f);
            } else {
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int r = 0; r < HR; r++) f[r] = dot8(cw[r], xv);
            }
#pragma unroll
            for (int r = 0; r < HR; r++) acc[r] += f[r];
            if (++u == nu) {
                u = 0;
#pragma unroll
                for (int r = 0; r < HR; r++) { const float a = warp_sum(acc[r]); if (lane == 0) op.y[row + r] = f2bf(a); acc[r] = 0.0f; }
                row += HR;
            }
        }
    }
}

// ---------------------------------------------------------------- host
static vector<int> lens(const vector<double>& c, int L) {  // package-merge
    typedef std::pair<double, vector<int>> It; vector<It> leaf, cur; vector<int> l(c.size(), 0);
    for (size_t i = 0; i < c.size(); i++) if (c[i] > 0) leaf.push_back({c[i], {(int)i}});
    auto less = [](const It& a, const It& b) { return a.first < b.first; };
    std::stable_sort(leaf.begin(), leaf.end(), less); cur = leaf;
    for (int d = 1; d < L; d++) { vector<It> m = leaf;
        for (size_t i = 0; i + 1 < cur.size(); i += 2) { It p = cur[i]; p.first += cur[i + 1].first; p.second.insert(p.second.end(), cur[i + 1].second.begin(), cur[i + 1].second.end()); m.push_back(p); }
        std::stable_sort(m.begin(), m.end(), less); cur = m; }
    for (size_t i = 0; i < 2 * leaf.size() - 2; i++) for (int s : cur[i].second) l[s]++;
    return l;
}
struct Bits { vector<uint32_t> w; ll n = 0; void put(uint32_t v, int b) { for (int i = b - 1; i >= 0; i--, n++) { if (!(n & 31)) w.push_back(0); w.back() |= (v >> i & 1) << (31 - (n & 31)); } } };
struct Enc { vector<uint32_t> stream, meta; size_t bytes; };
struct Mat { std::string name; int N, K, S; vector<uint16_t> w; vector<int> len; vector<uint32_t> code; vector<uint16_t> lut; };
static Enc encode(const Mat& m, int RS) {
    const int G = m.N / 4, nu = m.K / 256; vector<vector<uint32_t>> part(m.S); vector<uint32_t> hy(m.S, 0);
#pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < m.S; s++) {
        const int g0 = (ll)s * G / m.S, g1 = (ll)(s + 1) * G / m.S, SR = RS < 0 ? 4 : RS; vector<Bits> b(32 * SR); vector<uint8_t> gl;
        for (int g = g0; g < g1; g++) for (int u = 0; u < nu; u++) for (int e = 0; e < 8; e += 4) for (int r = 0; r < 4; r++) for (int l = 0; l < 32; l++) {
            const uint16_t* p = &m.w[(size_t)(g * 4 + r) * m.K + (l + 32 * u) * 8 + e]; int n = 0;
            for (int i = 0; i < 4; i++) { const int y = p[i] >> 8; b[(r % SR) * 32 + l].put(m.code[y], m.len[y]); n += m.len[y]; } gl.push_back(n); }
        auto& o = part[s];
        if (RS < 0) {
            int H[2], rot[2];
            for (int p = 0; p < 2; p++) { ll best = 1ll << 40; for (int t = 0; t < 32; t++) { ll h = 0; for (int l = 0; l < 32; l++) h = std::max(h, (b[p * 64 + (l + t) % 32].n + b[p * 64 + 32 + l].n + 31) / 32); if (h < best) best = h, rot[p] = t; } H[p] = best; }
            if (H[1] - H[0] > 15) H[0] = H[1] - 15; if (H[0] - H[1] > 16) H[1] = H[0] - 16;
            o.assign(32 * (H[0] + H[1]), 0);
            for (int p = 0; p < 2; p++) { uint32_t* base = o.data() + (p ? 32 * H[0] : 0);
                for (int l = 0; l < 32; l++) { const Bits &A = b[p * 64 + l], &B = b[p * 64 + 32 + l]; const int cb = (l + rot[p]) & 31;
                    // rotation above pairs column c = l + t of A with lane l of B
                    for (size_t j = 0; j < A.w.size(); j++) base[j * 32 + l] |= A.w[j];
                    for (size_t j = 0; j < B.w.size(); j++) { uint32_t v = B.w[j], q = 0; for (int i = 0; i < 32; i++) q |= (v >> i & 1) << (31 - i); base[(H[p] - 1 - j) * 32 + cb] |= q; } } }
            hy[s] = H[0] | rot[0] << 16 | ((H[1] - H[0]) & 31) << 22 | (uint32_t)rot[1] << 27;
        } else {
            const int C = 32 * RS; vector<int> cnt(C, 64), pos(C, 3); size_t last = 3 * C;
            auto word = [&](int c, int j) { return j < (int)b[c].w.size() ? b[c].w[j] : 0u; };
            for (int j = 0; j < 3; j++) for (int c = 0; c < C; c++) o.push_back(word(c, j));
            const size_t T = gl.size() / C;
            for (size_t t = 0; t < T; t++) for (int r = 0; r < RS; r++) {
                for (int l = 0; l < 32; l++) { const int c = r * 32 + l; if (cnt[c] < 32) { cnt[c] += 32; o.push_back(word(c, pos[c])); if (pos[c]++ < (int)b[c].w.size()) last = o.size(); } }
                for (int l = 0; l < 32; l++) cnt[r * 32 + l] -= gl[t * C + r * 32 + l]; }
            o.resize(last);  // later pops never matter: they may read the next slice's words
        }
    }
    Enc E; E.stream.assign(256, 0);
    for (int s = 0; s < m.S; s++) { E.meta.push_back(E.stream.size()); if (RS < 0) E.meta.push_back(hy[s]); E.stream.insert(E.stream.end(), part[s].begin(), part[s].end()); }
    E.bytes = (E.stream.size() - 256 + E.meta.size()) * 4 + m.w.size() + (RS < 0 ? 1024 : 512); E.stream.resize(E.stream.size() + 1024, 0); return E;
}
template <class T> static T* up(const vector<T>& v) { T* d; CK(cudaMalloc(&d, v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
typedef void (*Kern)(const Op);
int main(int ac, char** av) {
    const int NV = 5, rs[NV] = {0, -1, 4, 2, 1}; const char* nm[NV] = {"bf16", "hz2", "q4", "q2", "q1"}; Kern ks[NV] = {gemv<0>, gemv<-1>, gemv<4>, gemv<2>, gemv<1>};
    const char* only = getenv("ONLY"); const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 9; vector<int> run; for (int v = 0; v < NV; v++) if (!only || !v || strstr(only, nm[v])) run.push_back(v);
    int sms; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    for (int v : run) { cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, ks[v])); int o; CK(cudaFuncSetAttribute(ks[v], cudaFuncAttributeMaxDynamicSharedMemorySize, 16384)); CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, ks[v], NT, 12288)); printf("%-5s regs %d spill %zu blocks/SM %d (K 3072)\n", nm[v], a.numRegs, a.localSizeBytes, o); }
    const int grid = sms * MINB; vector<double> tt(NV, 0), tb(NV, 0); double raw = 0; bool ok = true; cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int a = 1; a < ac; a++) {
        Mat m; const char* b = strrchr(av[a], '/'); m.name = b ? b + 1 : av[a]; int h[2]; FILE* f = fopen(av[a], "rb"); if (!f || fread(h, 4, 2, f) != 2) return 1; m.N = h[0]; m.K = h[1]; m.w.resize((size_t)m.N * m.K); if (fread(m.w.data(), 2, m.w.size(), f) != m.w.size()) return 1; fclose(f);
        const int warps = grid * WPB, G = m.N / 4; m.S = std::max(1, std::min(G, warps * std::max(1, (int)lround((double)G / (warps * 16)))));
        vector<double> c(256, 0); for (auto x : m.w) c[x >> 8]++; m.len = lens(c, 8); m.code.assign(256, 0); m.lut.assign(512, 0); uint32_t nc = 0;
        for (int l = 1; l <= 8; l++) for (int y = 0; y < 256; y++) if (m.len[y] == l) { m.code[y] = nc >> (8 - l); for (int j = 0; j < 1 << (8 - l); j++) m.lut[nc + j] = l | y << 8; nc += 1 << (8 - l); }
        for (int i = 0; i < 256; i++) { int q = 0; for (int j = 0; j < 8; j++) q |= (i >> j & 1) << (7 - j); m.lut[256 + i] = m.lut[q]; }
        vector<uint8_t> lo(m.w.begin(), m.w.end()); vector<uint16_t> x(m.K); for (int i = 0; i < m.K; i++) { float v = ((i * 7919 + a * 31) % 2001) / 1000.0f - 1.0f; uint32_t q; memcpy(&q, &v, 4); x[i] = q >> 16; }
        Op base{}; base.lut = up(m.lut); base.lo = up(lo); base.w = up(m.w); base.x = up(x); bf16* y; CK(cudaMalloc(&y, m.N * 2)); base.y = y; base.N = m.N; base.K = m.K; base.S = m.S;
        vector<Op> ops(NV, base); vector<double> by(NV, 2.0 * m.w.size()); vector<uint16_t> ref; raw += by[0];
        for (int v : run) if (v) { Enc E = encode(m, rs[v]); ops[v].stream = up(E.stream); ops[v].meta = up(E.meta); by[v] = E.bytes; }
        auto go = [&](int v) { void* p[1] = {&ops[v]}; CK(cudaLaunchKernel((void*)ks[v], grid, NT, p, m.K * 4, 0)); };
        for (int v : run) { CK(cudaMemset(y, 0xff, m.N * 2)); go(v); vector<uint16_t> r(m.N); CK(cudaMemcpy(r.data(), y, m.N * 2, cudaMemcpyDeviceToHost)); if (!v) ref = r; else if (r != ref) { int n = 0; for (int i = 0; i < m.N; i++) n += r[i] != ref[i]; printf("%s %s MISMATCH %d / %d\n", m.name.c_str(), nm[v], n, m.N); ok = false; } }
        const int it = std::max(20, (int)(4e9 / (2.0 * m.w.size()))); vector<vector<double>> t(NV);
        for (int r = 0; r < rounds; r++) for (size_t i = 0; i < run.size(); i++) { const int v = run[r & 1 ? run.size() - 1 - i : i]; go(v); CK(cudaEventRecord(e0)); for (int j = 0; j < it; j++) go(v); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t[v].push_back(ms * 1e3 / it); }
        printf("%-18s %6dx%-5d", m.name.c_str(), m.N, m.K); for (int v : run) { std::sort(t[v].begin(), t[v].end()); const double md = t[v][rounds / 2]; tt[v] += md; tb[v] += by[v]; printf("  %s %.1f us %.2f%%", nm[v], md, 100 * (1 - by[v] / by[0])); } puts(""); fflush(stdout);
        for (int v : run) if (v) { CK(cudaFree((void*)ops[v].stream)); CK(cudaFree((void*)ops[v].meta)); } CK(cudaFree((void*)base.lut)); CK(cudaFree((void*)base.lo)); CK(cudaFree((void*)base.w)); CK(cudaFree((void*)base.x)); CK(cudaFree(y));
    }
    puts(""); for (int v : run) printf("%-5s %8.1f us  saving %6.3f%%  time vs bf16 x%.3f\n", nm[v], tt[v], 100 * (1 - tb[v] / raw), tt[v] / tt[0]);
    puts(ok ? "all bit-exact" : "MISMATCH"); return !ok;
}
