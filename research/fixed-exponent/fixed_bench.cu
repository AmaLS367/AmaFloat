// GEMV over BF16 with fixed-width 3-bit exponents (11 bits per weight + exceptions) against BF16 and HZ2.
//   nvcc -O3 -std=c++17 -arch=sm_86 -DMINB=2 -I../../crates/amafloat-engine/kernels -I../shared-queue -Xcompiler -fopenmp -o fixed_bench fixed_bench.cu
//   ./fixed_bench MATRIX.bin...            (../shared-queue/extract.py; env ONLY=name,name  ROUNDS=9  SUSTAIN=seconds)
// Layout "fx", K <= 4096. c = exponent - base in 0..7. Per weight: low byte (c0, m6..m0) as today, and (s, c2, c1) in
// three words per lane and 4 rows x 8 weights: rows 0..2 use bits 7,1,0 / 10,4,3 of each byte of their word (elements
// 0..3 / 4..7), row 3 the bits left over (5,6). The kernel ORs in a constant exponent field, so all products carry a
// factor 2^k that the row sum drops at the end (exact). Exceptions (exponent outside the window) are listed per row:
// u16 = column << 4 | index into 15 exponents (15 = look in the short side list); their dense weight
// is a known 'fake' value, so the exception pass adds x * (w - fake). Their (s, m) byte is in a second array next to the
// list (VAL8=1, 24 bits per exception) or stays in the low-byte plane (VAL8=0, 16 bits, scattered loads: slow).
// Summation order differs from the BF16 GEMV because of that pass: fx is checked against a CPU run of the same order.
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
#ifndef VAL8
#define VAL8 1  // exceptions carry their (s, m) byte in a second array (24 bits each); 0: it stays in the low-byte plane (16 bits)
#endif
#ifndef XR
#define XR 2  // exception rounds per row loaded ahead
#endif
#ifndef ABL
#define ABL 0  // timing only: 1 = no exception pass, 2 = without its low-byte loads
#endif
#ifndef MINB
#define MINB 2
#endif
struct Op { const unsigned* stream; const unsigned* meta; const unsigned short* lut; const unsigned char* lo; const bf16* w; const bf16* x; bf16* y; int N, K, S; const unsigned short* ent; const unsigned char* val; const unsigned short* cnt; const unsigned* side; int nside; unsigned C; float scale; unsigned tab[16]; };


__device__ __forceinline__ float fx_val(unsigned lw, unsigned q, int e, unsigned C) {  // e = 0..3: byte e of both words
    return __uint_as_float((__byte_perm(lw, q, 0x4000 | e << 12 | e << 8) & 0x83ff0000u) | C);
}
template <bool FIRST> __device__ __forceinline__ void fx_half(const unsigned (&lw)[HR], const unsigned (&q)[HR], unsigned C, float4 x, float (&f)[HR]) {
    const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int r = 0; r < HR; r++) {
        if (FIRST) f[r] = __fmaf_rn(fx_val(lw[r], q[r], 0, C), xv[0], __fmul_rn(fx_val(lw[r], q[r], 1, C), xv[1]));
#pragma unroll
        for (int e = FIRST ? 2 : 0; e < 4; e++) f[r] = __fmaf_rn(fx_val(lw[r], q[r], e, C), xv[e], f[r]);
    }
}
extern __shared__ float xs[];
// RS 0: plain BF16, -1: HZ2, 1: fx.
template <int RS> __global__ void __launch_bounds__(NT, MINB) gemv(const Op op) {
    __shared__ __align__(16) unsigned short lut[512];
    if (RS < 0) ((unsigned*)lut)[threadIdx.x] = __ldg((const unsigned*)op.lut + threadIdx.x);
    __shared__ unsigned tab[16];
    if (RS > 0 && threadIdx.x < 16) tab[threadIdx.x] = op.tab[threadIdx.x];
    for (int i = threadIdx.x; i < op.K; i += NT) xs[i] = bf2f(op.x[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31, K = op.K, nu = K >> 8, G = op.N / HR, S = op.S;
    for (int s = blockIdx.x * WPB + (threadIdx.x >> 5); s < S; s += gridDim.x * WPB) {
        const int g0 = (ll)s * G / S, g1 = (ll)(s + 1) * G / S, total = (g1 - g0) * nu;
        HzStream st[HR]; unsigned p = 0; const unsigned* qp = op.stream + (size_t)g0 * nu * 96 + lane; uint3 nq; uint2 nc; unsigned n4[HR], at[HR], ne[HR][XR], nb[HR][XR];
        if (RS < 0) { unsigned i0[HR]; hz2_start(op.meta, s, lane, i0); hz2_init<0>(st[0], op.stream, i0[0]); hz2_init<1>(st[1], op.stream, i0[1]); hz2_init<2>(st[2], op.stream, i0[2]); hz2_init<3>(st[3], op.stream, i0[3]); }
        if (RS > 0) { p = __ldg(op.meta + s); nc = __ldg((const uint2*)op.cnt + g0); nq = make_uint3(__ldg(qp), __ldg(qp + 32), __ldg(qp + 64)); qp += 96; }
        const unsigned char* pb = op.lo + (size_t)g0 * HR * K + lane * 8; const uint4* wb = (const uint4*)(op.w + (size_t)g0 * HR * K + lane * 8);
        uint2 lb[HR]; uint4 nw[HR]; float acc[HR]; int u = 0, pu = 0, row = g0 * HR;
#pragma unroll
        for (int r = 0; r < HR; r++) { acc[r] = 0.0f; if (RS) lb[r] = __ldg((const uint2*)(pb + (unsigned)r * K)); else nw[r] = __ldg((const uint4*)((const char*)wb + 2u * r * K)); }
        if (++pu == nu) { pu = 0; pb += (size_t)HR * K; wb = (const uint4*)((const char*)wb + (size_t)2 * HR * K); }
        for (int it = 0; it < total; it++) {
            // Exceptions of this row group, pipelined: counts one group ahead, the first XR entries of every lane at the
            // group's start, their low bytes before its last chunk (in L1 by then), the products after it.
            if (RS > 0 && ABL != 1 && u == 0) {
                n4[0] = nc.x & 0xffff; n4[1] = nc.x >> 16; n4[2] = nc.y & 0xffff; n4[3] = nc.y >> 16;
                if (it + nu < total) nc = __ldg((const uint2*)op.cnt + row / HR + 1);
#pragma unroll
                for (int r = 0; r < HR; r++) {
                    at[r] = p; p += n4[r];
#pragma unroll
                    for (int j = 0; j < XR; j++) if (lane + 32u * j < n4[r]) { ne[r][j] = __ldg(op.ent + (at[r] + 32 * j + lane)); if (VAL8) nb[r][j] = __ldg(op.val + (at[r] + 32 * j + lane)); }
                }
            }
            if (RS > 0 && !ABL && !VAL8 && u == nu - 1) {
#pragma unroll
                for (int r = 0; r < HR; r++)
#pragma unroll
                    for (int j = 0; j < XR; j++) if (lane + 32u * j < n4[r]) nb[r][j] = __ldg(op.lo + ((size_t)(row + r) * K + (ne[r][j] >> 4)));
            }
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
                unsigned lw[HR], qa[HR], qb[HR];
                if (RS > 0) {
                    const uint3 c = nq;
                    if (it + 1 < total) nq = make_uint3(__ldg(qp), __ldg(qp + 32), __ldg(qp + 64));
                    qp += 96;
                    qa[0] = c.x; qa[1] = c.y; qa[2] = c.z; qa[3] = ((c.x >> 5) & 0x03030303u) | ((c.z << 2) & 0x80808080u);
                    qb[0] = __funnelshift_r(c.x, c.x, 3); qb[1] = __funnelshift_r(c.y, c.y, 3); qb[2] = __funnelshift_r(c.z, c.z, 3); qb[3] = ((c.y >> 5) & 0x03030303u) | ((c.z << 1) & 0x80808080u);
                }
#pragma unroll
                for (int r = 0; r < HR; r++) lw[r] = cl[r].x;
                if constexpr (RS < 0) hz_half<true>(st, op.stream, lut, lw, xa, f); else if constexpr (RS > 0) fx_half<true>(lw, qa, op.C, xa, f);
#pragma unroll
                for (int r = 0; r < HR; r++) lw[r] = cl[r].y;
                if constexpr (RS < 0) hz_half<false>(st, op.stream, lut, lw, xb, f); else if constexpr (RS > 0) fx_half<false>(lw, qb, op.C, xb, f);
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
                for (int r = 0; r < HR; r++) {
                    if (RS > 0) {
                        auto add = [&](unsigned en, unsigned b) {  // b = s, m
                            const unsigned i = en & 15; unsigned w = (b & 0x80u) << 24 | (b & 0x7fu) << 16;
                            if (i < 15) w |= tab[i];
                            else for (int t = 0; t < op.nside; t++) if (__ldg(op.side + 3 * t) == (unsigned)(row + r) && __ldg(op.side + 3 * t + 1) == en >> 4) w = __ldg(op.side + 3 * t + 2);
                            acc[r] = __fmaf_rn(__uint_as_float(w) - __uint_as_float(VAL8 ? op.C : op.C | b << 16), xs[en >> 4], acc[r]);
                        };
                        if (ABL != 1) {
#pragma unroll
                            for (int j = 0; j < XR; j++) if (lane + 32u * j < n4[r]) add(ne[r][j], ABL ? ne[r][j] & 255 : nb[r][j]);
                            for (unsigned j = lane + 32u * XR; j < n4[r]; j += 32) { const unsigned en = __ldg(op.ent + (at[r] + j)); add(en, __ldg(VAL8 ? op.val + (at[r] + j) : op.lo + ((size_t)(row + r) * K + (en >> 4)))); }
                        }
                    }
                    float a = warp_sum(acc[r]); if (RS > 0) a *= op.scale; if (lane == 0) op.y[row + r] = f2bf(a); acc[r] = 0.0f;
                }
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
        }
    }
    Enc E; E.stream.assign(256, 0);
    for (int s = 0; s < m.S; s++) { E.meta.push_back(E.stream.size()); if (RS < 0) E.meta.push_back(hy[s]); E.stream.insert(E.stream.end(), part[s].begin(), part[s].end()); }
    E.bytes = (E.stream.size() - 256 + E.meta.size()) * 4 + m.w.size() + (RS < 0 ? 1024 : 512); E.stream.resize(E.stream.size() + 1024, 0); return E;
}

struct Fx { vector<uint32_t> q, start, side; vector<uint8_t> lo, val; vector<uint16_t> ent, cnt; uint32_t C, tab[16]; int base, k; float scale; size_t bytes, nesc; };
static Fx encode_fx(const Mat& m) {
    Fx F; const size_t n = m.w.size(); const int G = m.N / 4, nu = m.K / 256; vector<size_t> H(256, 0); for (auto x : m.w) H[x >> 7 & 255]++;
    size_t best = 0; F.base = 0; for (int b = 1; b + 8 < 255; b++) { size_t c = 0; for (int i = 0; i < 8; i++) c += H[b + i]; if (c > best) best = c, F.base = b; }
    const int field = (F.base + 4) / 8 * 8; F.k = field - F.base; F.C = (uint32_t)field << 23; F.scale = ldexpf(1.0f, -F.k); F.nesc = n - best;
    vector<std::pair<size_t, int>> o; for (int e = 0; e < 255; e++) if ((e < F.base || e > F.base + 7) && H[e] && e + F.k > 0 && e + F.k < 255 && e) o.push_back({H[e], e}); std::sort(o.rbegin(), o.rend());
    int idx[256]; std::fill(idx, idx + 256, 15); memset(F.tab, 0, 64); for (int i = 0; i < 15 && i < (int)o.size(); i++) idx[o[i].second] = i, F.tab[i] = (uint32_t)(o[i].second + F.k) << 23;
    F.q.assign((size_t)G * nu * 96, 0); F.lo.resize(n); F.cnt.assign(m.N, 0);
    for (int r = 0; r < m.N; r++) for (int c = 0; c < m.K; c++) {
        const uint16_t w = m.w[(size_t)r * m.K + c]; const int e = w >> 7 & 255, x = e - F.base; uint32_t t; uint8_t lo;
        if (x >= 0 && x < 8) lo = (x & 1) << 7 | (w & 127), t = (w >> 15) << 2 | x >> 1;
        else { lo = (w >> 15) << 7 | (w & 127); t = 0; F.ent.push_back(c << 4 | idx[e]); F.cnt[r]++; F.val.push_back(lo); if (VAL8) lo = 0;
            if (idx[e] == 15) { float v, z; uint32_t b = (uint32_t)w << 16; memcpy(&v, &b, 4); z = ldexpf(v, F.k); memcpy(&b, &z, 4); F.side.push_back(r); F.side.push_back(c); F.side.push_back(b); } }
        F.lo[(size_t)r * m.K + c] = lo; const int g = r / 4, q = r & 3, u = c >> 8, l = c >> 3 & 31, i = c & 7, b = 8 * (i & 3); uint32_t* p = &F.q[((size_t)g * nu + u) * 96 + l];
        const uint32_t s = t >> 2, h = t & 3;
        if (q < 3) p[32 * q] |= i < 4 ? h << b | s << (b + 7) : h << (b + 3) | s << ((b + 10) & 31);
        else p[i < 4 ? 0 : 32] |= h << (b + 5), p[64] |= s << (b + (i < 4 ? 5 : 6));
    }
    vector<uint32_t> at(m.N + 1, 0); for (int r = 0; r < m.N; r++) at[r + 1] = at[r] + F.cnt[r];
    for (int s = 0; s < m.S; s++) F.start.push_back(at[(ll)s * G / m.S * 4]);
    F.bytes = F.q.size() * 4 + n + F.ent.size() * (VAL8 ? 3 : 2) + F.cnt.size() * 2 + F.start.size() * 4 + F.side.size() * 4 + 64; if (F.side.empty()) F.side.push_back(0); if (F.ent.empty()) F.ent.push_back(0), F.val.push_back(0); return F;
}
// The kernel's arithmetic in the kernel's order, from the original weights; counts weights the layout does not give back.
static vector<uint16_t> cpu_fx(const Mat& m, const Fx& F, const vector<uint16_t>& xh, size_t& lost) {
    vector<uint16_t> y(m.N); vector<uint32_t> at(m.N + 1, 0); for (int r = 0; r < m.N; r++) at[r + 1] = at[r] + F.cnt[r]; auto fl = [](uint32_t u) { float f; memcpy(&f, &u, 4); return f; }; size_t bad = 0;
#pragma omp parallel for reduction(+ : bad)
    for (int r = 0; r < m.N; r++) {
        const uint16_t* w = &m.w[(size_t)r * m.K]; vector<float> v(m.K), x(m.K); float acc[32] = {};
        for (int c = 0; c < m.K; c++) { x[c] = fl((uint32_t)xh[c] << 16); const int e = (w[c] >> 7 & 255) - F.base; v[c] = e >= 0 && e < 8 ? ldexpf(fl((uint32_t)w[c] << 16), F.k) : fl(F.C | (uint32_t)F.lo[(size_t)r * m.K + c] << 16); }
        for (int c = 0; c < m.K; c += 8) { const float *a = &v[c], *b = &x[c]; float f = a[1] * b[1]; f = fmaf(a[0], b[0], f); for (int i = 2; i < 8; i++) f = fmaf(a[i], b[i], f); acc[c >> 3 & 31] += f; }
        for (uint32_t j = at[r]; j < at[r + 1]; j++) { const int c = F.ent[j] >> 4; const float t = ldexpf(fl((uint32_t)w[c] << 16), F.k); 
            const int i = F.ent[j] & 15; const uint8_t b = F.val[j]; uint32_t d = (b & 128u) << 24 | (b & 127u) << 16 | F.tab[i]; if (i < 15 && (fl(d) != t || ldexpf(fl(d), -F.k) != fl((uint32_t)w[c] << 16))) bad++;
            acc[(j - at[r]) & 31] = fmaf(t - v[c], x[c], acc[(j - at[r]) & 31]); }
        for (int o = 16; o; o >>= 1) { float n[32]; for (int l = 0; l < 32; l++) n[l] = acc[l] + acc[l ^ o]; memcpy(acc, n, sizeof n); }
        const float a = acc[0] * F.scale; uint32_t u; memcpy(&u, &a, 4); u += 0x7fff + (u >> 16 & 1); y[r] = u >> 16;
    }
    lost = bad; return y;
}
template <class T> static T* up(const vector<T>& v) { T* d; CK(cudaMalloc(&d, v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
typedef void (*Kern)(const Op);
int main(int ac, char** av) {
    const int NV = 3; const char* nm[NV] = {"bf16", "hz2", "fx"}; Kern ks[NV] = {gemv<0>, gemv<-1>, gemv<1>};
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
        Fx F; vector<uint16_t> want; size_t lost = 0;
        for (int v : run) if (v == 1) { Enc E = encode(m, -1); ops[v].stream = up(E.stream); ops[v].meta = up(E.meta); by[v] = E.bytes; }
            else if (v == 2) { F = encode_fx(m); want = cpu_fx(m, F, x, lost); Op& o = ops[v]; o.stream = up(F.q); o.meta = up(F.start); o.lo = up(F.lo); o.ent = up(F.ent); o.val = up(F.val); o.cnt = up(F.cnt); o.side = up(F.side); o.nside = F.side.size() / 3; o.C = F.C; o.scale = F.scale; memcpy(o.tab, F.tab, 64); by[v] = F.bytes; }
        auto go = [&](int v) { void* p[1] = {&ops[v]}; CK(cudaLaunchKernel((void*)ks[v], grid, NT, p, m.K * 4, 0)); };
        for (int v : run) { CK(cudaMemset(y, 0xff, m.N * 2)); go(v); vector<uint16_t> r(m.N); CK(cudaMemcpy(r.data(), y, m.N * 2, cudaMemcpyDeviceToHost)); if (!v) ref = r; if (v == 2) { int n = 0; for (int i = 0; i < m.N; i++) n += r[i] != ref[i]; printf("fx: exceptions %.2f%% side %d lost %zu, rows that round differently from bf16: %d / %d\n", 100.0 * F.nesc / m.w.size(), ops[v].nside, lost, n, m.N); ok &= !lost; } const vector<uint16_t>& ref_ = v == 2 ? want : ref; if (r != ref_) { int n = 0; for (int i = 0; i < m.N; i++) n += r[i] != ref_[i]; printf("%s %s MISMATCH %d / %d\n", m.name.c_str(), nm[v], n, m.N); ok = false; } }
        const int it = std::max(20, (int)(4e9 / (2.0 * m.w.size()))); vector<vector<double>> t(NV);
        // SUSTAIN=seconds: every variant alone for that long (clock at the power limit), the first third not counted.
        if (const char* su = getenv("SUSTAIN")) for (int v : run) { double el = 0; const double lim = atof(su) * 1e3; while (el < lim) { CK(cudaEventRecord(e0)); for (int j = 0; j < it; j++) go(v); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); el += ms; if (el > lim / 3) t[v].push_back(ms * 1e3 / it); } }
        else        for (int r = 0; r < rounds; r++) for (size_t i = 0; i < run.size(); i++) { const int v = run[r & 1 ? run.size() - 1 - i : i]; go(v); CK(cudaEventRecord(e0)); for (int j = 0; j < it; j++) go(v); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t[v].push_back(ms * 1e3 / it); }
        printf("%-18s %6dx%-5d", m.name.c_str(), m.N, m.K); for (int v : run) { std::sort(t[v].begin(), t[v].end()); const double md = t[v][t[v].size() / 2]; tt[v] += md; tb[v] += by[v]; printf("  %s %.1f us %.2f%%", nm[v], md, 100 * (1 - by[v] / by[0])); } puts(""); fflush(stdout);
        for (int v : run) if (v) { CK(cudaFree((void*)ops[v].stream)); CK(cudaFree((void*)ops[v].meta)); if (v == 2) { CK(cudaFree((void*)ops[v].lo)); CK(cudaFree((void*)ops[v].ent)); CK(cudaFree((void*)ops[v].val)); CK(cudaFree((void*)ops[v].cnt)); CK(cudaFree((void*)ops[v].side)); } } CK(cudaFree((void*)base.lut)); CK(cudaFree((void*)base.lo)); CK(cudaFree((void*)base.w)); CK(cudaFree((void*)base.x)); CK(cudaFree(y));
    }
    puts(""); for (int v : run) printf("%-5s %8.1f us  saving %6.3f%%  time vs bf16 x%.3f\n", nm[v], tt[v], 100 * (1 - tb[v] / raw), tt[v] / tt[0]);
    puts(ok ? "all checks passed" : "MISMATCH"); return !ok;
}
