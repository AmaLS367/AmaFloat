// Micro-benchmark: whole-tensor decode of Huffman-coded int8 weights (one table, max code length LB)
// into a dense buffer, with the stream layout of crates/amafloat-torch/kernels/flat.cu.
//   nvcc -O3 -std=c++17 -arch=sm_86 -o int8_bench int8_bench.cu && ./int8_bench FILE.bin...   (raw int8, size % 1024 == 0)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
typedef unsigned u32; typedef unsigned long long u64; typedef unsigned char u8; typedef unsigned short u16;
#define NC 128  // streams per slice: 4 rows of 256 x 32 lanes, 8 weights per stream and group
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

template <int NT, int LB>
__global__ void __launch_bounds__(NT) dec(const u32* __restrict__ stream, const u32* __restrict__ off, const u16* __restrict__ lutg, u8* __restrict__ out, int S, int G) {
    __shared__ u16 lut[1 << LB];
    for (int j = threadIdx.x; j < (1 << LB); j += NT) lut[j] = __ldg(lutg + j);
    __syncthreads();
    const int gid = blockIdx.x * NT + threadIdx.x, s = gid / NC, c = gid % NC, r = c / 32, lane = c % 32;
    if (s >= S) return;
    const u32* st = stream + off[s];
    const int g0 = (long long)s * G / S, g1 = (long long)(s + 1) * G / S;
    u32 hi = __ldg(st + c), lo = __ldg(st + NC + c); int cnt = 64; const u32* nxt = st + 2 * NC + c;
    u8* o = out + ((long long)g0 * 4 + r) * 256 + lane * 8;
    for (int g = g0; g < g1; g++, o += 1024) {
        u32 v[8];
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
            if (cnt < 32) {  // hi:lo holds cnt valid bits; 2 LB <= 32 are needed
                const u32 w = __ldg(nxt); nxt += NC;
                hi |= w >> cnt; lo = cnt ? w << (32 - cnt) : 0u; cnt += 32;
            }
            const u32 a = lut[hi >> (32 - LB)], la = a & 15;
            const u32 h2 = hi << la, b = lut[h2 >> (32 - LB)];
            // The second code may reach into lo only when la + LB > 32, impossible for LB <= 16.
            const u32 used = la + (b & 15);
            v[e] = a >> 8; v[e + 1] = b >> 8;
            hi = __funnelshift_l(lo, hi, used); lo <<= used; cnt -= used;
        }
        *(uint2*)o = make_uint2(v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24, v[4] | v[5] << 8 | v[6] << 16 | v[7] << 24);
    }
}

static std::vector<int> lengths(const std::vector<double>& c, int L) {  // package-merge
    typedef std::pair<double, std::vector<int>> It; std::vector<It> leaf, cur; std::vector<int> l(c.size(), 0);
    for (size_t i = 0; i < c.size(); i++) if (c[i] > 0) leaf.push_back({c[i], {(int)i}});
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
static double ms(cudaEvent_t a, cudaEvent_t b) { float t; CK(cudaEventElapsedTime(&t, a, b)); return t; }

template <int NT, int LB> static void bench(const char* name, const std::vector<u8>& q, const std::vector<double>& h, int gps) {
    const std::vector<int> len = lengths(h, LB); std::vector<u32> code(256); std::vector<u16> lut(1 << LB); u32 nc = 0;
    for (int l = 1; l <= LB; l++) for (int s = 0; s < 256; s++) if (len[s] == l) { code[s] = nc >> (LB - l); for (u32 k = 0; k < (1u << (LB - l)); k++) lut[nc + k] = l | s << 8; nc += 1u << (LB - l); }
    const int G = q.size() / 1024, S = (G + gps - 1) / gps; std::vector<u32> off(S + 1), str; str.reserve(q.size() / 4 + 1024);
    for (int s = 0; s < S; s++) {
        const int g0 = (long long)s * G / S, g1 = (long long)(s + 1) * G / S; std::vector<u32> w[NC]; size_t mx = 2; off[s] = str.size();
        for (int c = 0; c < NC; c++) {
            u64 b = 0; int n = 0;
            for (int g = g0; g < g1; g++) for (int e = 0; e < 8; e++) { const int y = q[((size_t)g * 4 + c / 32) * 256 + (c % 32) * 8 + e]; b = b << len[y] | code[y]; n += len[y]; if (n >= 32) { w[c].push_back((u32)(b >> (n - 32))); n -= 32; } }
            if (n) w[c].push_back((u32)(b << (32 - n)));
            mx = std::max(mx, w[c].size());
        }
        for (size_t k = 0; k < mx; k++) for (int c = 0; c < NC; c++) str.push_back(k < w[c].size() ? w[c][k] : 0);
    }
    off[S] = str.size(); const size_t bytes = str.size() * 4 + off.size() * 4 + lut.size() * 2; str.resize(str.size() + 2 * NC);
    u32 *ds, *dof; u16* dl; u8* o; CK(cudaMalloc(&ds, str.size() * 4)); CK(cudaMalloc(&dof, off.size() * 4)); CK(cudaMalloc(&dl, lut.size() * 2)); CK(cudaMalloc(&o, q.size()));
    CK(cudaMemcpy(ds, str.data(), str.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dof, off.data(), off.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dl, lut.data(), lut.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemset(o, 0, q.size()));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<double> t;
    for (int i = 0; i < 25; i++) { CK(cudaEventRecord(a)); dec<NT, LB><<<(S * NC + NT - 1) / NT, NT>>>(ds, dof, dl, o, S, G); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaGetLastError()); if (i > 4) t.push_back(ms(a, b)); }
    std::sort(t.begin(), t.end()); std::vector<u8> r(q.size()); CK(cudaMemcpy(r.data(), o, q.size(), cudaMemcpyDeviceToHost));
    printf("%-22s L%-2d NT%-3d gps%-3d size %.2f%%  %.2f ms  %.1f GB/s  %s\n", name, LB, NT, gps, 100.0 * bytes / q.size(), t[t.size() / 2], q.size() / t[t.size() / 2] / 1e6, r == q ? "bit-exact" : "MISMATCH"); fflush(stdout);
    CK(cudaFree(ds)); CK(cudaFree(dof)); CK(cudaFree(dl)); CK(cudaFree(o));
}
int main(int c, char** v) {
    for (int i = 1; i < c; i++) {
        FILE* f = fopen(v[i], "rb"); if (!f) { printf("cannot open %s\n", v[i]); return 1; } fseek(f, 0, SEEK_END); size_t n = ftell(f) / 1024 * 1024; rewind(f); std::vector<u8> q(n); if (fread(q.data(), 1, n, f) != n) return 1; fclose(f);
        std::vector<double> h(256, 0); for (u8 x : q) h[x]++; const char* nm = strrchr(v[i], '/') ? strrchr(v[i], '/') + 1 : v[i];
        bench<128, 10>(nm, q, h, 64); bench<128, 11>(nm, q, h, 64); bench<128, 12>(nm, q, h, 64);
        if (i == 1) { bench<64, 11>(nm, q, h, 64); bench<256, 11>(nm, q, h, 64); bench<128, 11>(nm, q, h, 32); bench<128, 11>(nm, q, h, 128); }
    }
}
