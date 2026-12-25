// Micro-benchmark: whole-tensor decode of Huffman-coded int8 weights into a dense buffer.
// A warp decodes 32 streams (one per lane) from ONE shared queue of words: at every refill the lanes
// that need a word take the next ones in lane order, so no stream is padded to the longest one.
// NTAB code tables, one picked per 256 consecutive weights.
//   nvcc -O3 -std=c++17 -arch=sm_86 -o int8_queue int8_queue.cu && ./int8_queue FILE.bin...   (raw int8, size % 1024 == 0)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
typedef unsigned u32; typedef unsigned long long u64; typedef unsigned char u8; typedef unsigned short u16;
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("%d %s\n", __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)


// Warp w decodes runs [w R / W, (w + 1) R / W) of 256 weights; lane l has weights 8 l .. 8 l + 7 of each run.
template <int NT, int LB, int NTAB>
__global__ void __launch_bounds__(NT) dec(const u32* __restrict__ stream, const u32* __restrict__ off, const u16* __restrict__ lutg, const u8* __restrict__ tab, u8* __restrict__ out, int W, int R) {
    __shared__ u16 lut[NTAB << LB];
    for (int j = threadIdx.x; j < (NTAB << LB); j += NT) lut[j] = __ldg(lutg + j);
    __syncthreads();
    const int w = (blockIdx.x * NT + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= W) return;
    const u32* p = stream + off[w]; const u32 below = (1u << lane) - 1;
    const int r0 = (long long)w * R / W, r1 = (long long)(w + 1) * R / W;
    u32 hi = 0, lo = 0; int cnt = 0;
    u8* o = out + (long long)r0 * 256 + lane * 8;
    for (int r = r0; r < r1; r++, o += 256) {
        const u16* L = lut;
        if (NTAB > 1) L += (tab[r >> 1] >> (4 * (r & 1)) & 15) << LB;
        u32 v[8];
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
            const bool need = cnt < 2 * LB;
            const u32 m = __ballot_sync(0xffffffffu, need);
            if (need) { const u32 x = __ldg(p + __popc(m & below)); hi |= x >> cnt; lo = cnt ? x << (32 - cnt) : 0u; cnt += 32; }
            p += __popc(m);
            const u32 a = L[hi >> (32 - LB)], la = a & 15, b = L[(hi << la) >> (32 - LB)], used = la + (b & 15);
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


template <int NT, int LB, int NTAB> static void bench(const char* name, const std::vector<u8>& q, int rpw) {
    const int R = q.size() / 256, W = (R + rpw - 1) / rpw; std::vector<u8> t(R, 0); std::vector<std::vector<int>> len(NTAB);
    std::vector<std::vector<double>> h(NTAB, std::vector<double>(256, 0));
    if (NTAB > 1) {  // start: runs sorted by their mean |q|, equal shares; then reassign by code length
        std::vector<std::pair<int, int>> k(R); for (int r = 0; r < R; r++) { int a = 0; for (int i = 0; i < 256; i++) a += abs((int)(signed char)q[(size_t)r * 256 + i]); k[r] = {a, r}; }
        std::sort(k.begin(), k.end()); for (int i = 0; i < R; i++) t[k[i].second] = (long long)i * NTAB / R;
    }
    for (int it = 0; it < (NTAB > 1 ? 9 : 1); it++) {
        for (auto& x : h) std::fill(x.begin(), x.end(), 0.01); // every table can code every symbol
        for (int r = 0; r < R; r++) for (int i = 0; i < 256; i++) h[t[r]][q[(size_t)r * 256 + i]]++;
        for (int k = 0; k < NTAB; k++) len[k] = lengths(h[k], LB);
        if (it == 8 || NTAB == 1) break;
#pragma omp parallel for
        for (int r = 0; r < R; r++) { int best = 1 << 30; for (int k = 0; k < NTAB; k++) { int b = 0; for (int i = 0; i < 256; i++) b += len[k][q[(size_t)r * 256 + i]]; if (b < best) best = b, t[r] = k; } }
    }
    std::vector<u16> lut(NTAB << LB); std::vector<std::vector<u32>> code(NTAB, std::vector<u32>(256));
    for (int k = 0; k < NTAB; k++) { u32 nc = 0; for (int l = 1; l <= LB; l++) for (int s = 0; s < 256; s++) if (len[k][s] == l) { code[k][s] = nc >> (LB - l); for (u32 j = 0; j < (1u << (LB - l)); j++) lut[(k << LB) + nc + j] = l | s << 8; nc += 1u << (LB - l); } }
    std::vector<u8> tab(NTAB > 1 ? (R + 1) / 2 : 1, 0); if (NTAB > 1) for (int r = 0; r < R; r++) tab[r >> 1] |= t[r] << (4 * (r & 1));
    std::vector<std::vector<u32>> part(W); double bits = 0;
#pragma omp parallel for reduction(+ : bits)
    for (int w = 0; w < W; w++) {
        const int r0 = (long long)w * R / W, r1 = (long long)(w + 1) * R / W; std::vector<u32> ws[32]; size_t pos[32] = {}; int cnt[32] = {};
        for (int c = 0; c < 32; c++) { u64 b = 0; int n = 0; for (int r = r0; r < r1; r++) for (int e = 0; e < 8; e++) { const int y = q[(size_t)r * 256 + c * 8 + e], l = len[t[r]][y]; b = b << l | code[t[r]][y]; n += l; bits += l; if (n >= 32) { ws[c].push_back((u32)(b >> (n - 32))); n -= 32; } } if (n) ws[c].push_back((u32)(b << (32 - n))); }
        for (int r = r0; r < r1; r++) for (int e = 0; e < 8; e += 2) {
            for (int c = 0; c < 32; c++) if (cnt[c] < 2 * LB) { part[w].push_back(pos[c] < ws[c].size() ? ws[c][pos[c]] : 0); pos[c]++; cnt[c] += 32; }
            for (int c = 0; c < 32; c++) for (int i = 0; i < 2; i++) cnt[c] -= len[t[r]][q[(size_t)r * 256 + c * 8 + e + i]];
        }
    }
    std::vector<u32> off(W + 1), str; for (int w = 0; w < W; w++) { off[w] = str.size(); str.insert(str.end(), part[w].begin(), part[w].end()); } off[W] = str.size();
    const size_t bytes = str.size() * 4 + off.size() * 4 + lut.size() * 2 + (NTAB > 1 ? tab.size() : 0);
    u32 *ds, *dof; u16* dl; u8 *o, *dt; CK(cudaMalloc(&ds, str.size() * 4)); CK(cudaMalloc(&dof, off.size() * 4)); CK(cudaMalloc(&dl, lut.size() * 2)); CK(cudaMalloc(&o, q.size())); CK(cudaMalloc(&dt, tab.size()));
    CK(cudaMemcpy(ds, str.data(), str.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dof, off.data(), off.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dl, lut.data(), lut.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dt, tab.data(), tab.size(), cudaMemcpyHostToDevice)); CK(cudaMemset(o, 0, q.size()));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); std::vector<double> tm;
    for (int i = 0; i < 25; i++) { CK(cudaEventRecord(a)); dec<NT, LB, NTAB><<<(W * 32 + NT - 1) / NT, NT>>>(ds, dof, dl, dt, o, W, R); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaGetLastError()); if (i > 4) tm.push_back(ms(a, b)); }
    std::sort(tm.begin(), tm.end()); std::vector<u8> r(q.size()); CK(cudaMemcpy(r.data(), o, q.size(), cudaMemcpyDeviceToHost));
    printf("%-18s L%-2d T%-2d NT%-3d runs/warp %-3d codes %.2f%% size %.2f%%  %.2f ms  %.1f GB/s  %s\n", name, LB, NTAB, NT, rpw, 100 * bits / 8 / q.size(), 100.0 * bytes / q.size(), tm[tm.size() / 2], q.size() / tm[tm.size() / 2] / 1e6, r == q ? "bit-exact" : "MISMATCH"); fflush(stdout);
    CK(cudaFree(ds)); CK(cudaFree(dof)); CK(cudaFree(dl)); CK(cudaFree(o)); CK(cudaFree(dt));
}
int main(int c, char** v) {
    for (int i = 1; i < c; i++) {
        FILE* f = fopen(v[i], "rb"); if (!f) { printf("cannot open %s\n", v[i]); return 1; } fseek(f, 0, SEEK_END); size_t n = ftell(f) / 1024 * 1024; rewind(f); std::vector<u8> q(n); if (fread(q.data(), 1, n, f) != n) return 1; fclose(f);
        const char* nm = strrchr(v[i], '/') ? strrchr(v[i], '/') + 1 : v[i];
        if (strstr(nm, "out_proj")) { bench<128, 11, 1>(nm, q, 128); bench<128, 10, 4>(nm, q, 128); bench<128, 11, 4>(nm, q, 128); bench<128, 10, 8>(nm, q, 128); bench<128, 10, 16>(nm, q, 128); }
        else { bench<128, 10, 1>(nm, q, 128); bench<128, 11, 1>(nm, q, 64); bench<128, 11, 1>(nm, q, 128); bench<128, 11, 1>(nm, q, 256); bench<64, 11, 1>(nm, q, 128); bench<256, 11, 1>(nm, q, 128); bench<128, 12, 1>(nm, q, 128); }
    }
}
