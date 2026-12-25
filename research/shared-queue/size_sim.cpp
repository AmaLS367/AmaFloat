// Exact in-VRAM size of the high-byte stream for several layouts (L8 Huffman, slices as the RTX 3050
// megakernel cuts them: 256 warps, 16 groups of 4 rows per slice).   g++ -O3 -fopenmp -march=native
//   hz2 : paired streams + rotation (the current layout)
//   qR  : one word queue per slice, R streams per lane (4 = one per row; 2 / 1 = rows share a stream),
//         one word of lookahead per stream; words popped past a stream's end stay in the queue
//   qRg : same, no load in the slice's last half chunk
//   qRn : same without lookahead (lower bound for the tail)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
using namespace std; typedef long long ll;
static vector<int> lens(const vector<double>& c, int L) {
    typedef pair<double, vector<int>> It; vector<It> leaf, cur; vector<int> l(c.size(), 0);
    for (size_t i = 0; i < c.size(); i++) if (c[i] > 0) leaf.push_back({c[i], {(int)i}});
    auto less = [](const It& a, const It& b) { return a.first < b.first; };
    stable_sort(leaf.begin(), leaf.end(), less); cur = leaf;
    for (int d = 1; d < L; d++) { vector<It> m = leaf;
        for (size_t i = 0; i + 1 < cur.size(); i += 2) { It p = cur[i]; p.first += cur[i + 1].first; p.second.insert(p.second.end(), cur[i + 1].second.begin(), cur[i + 1].second.end()); m.push_back(p); }
        stable_sort(m.begin(), m.end(), less); cur = m; }
    for (size_t i = 0; i < 2 * leaf.size() - 2; i++) for (int s : cur[i].second) l[s]++;
    return l;
}
// queue length in words; g[t][lane + 32 r] = bits of half chunk t; rows sharing a stream alternate per half chunk
static ll queue(const vector<uint8_t>& g, int T, int R, bool look, bool gate) {
    const int C = 32 * R, P = 4 / R; vector<ll> bits(C, 0); vector<int> cnt(C, 64), pop(C, look ? 3 : 2);
    for (int t = 0; t < T; t++) for (int i = 0; i < 128; i++) bits[i % C] += g[t * 128 + i];
    vector<ll> W(C); for (int c = 0; c < C; c++) W[c] = (bits[c] + 31) / 32;
    ll q = (look ? 3 : 2) * C, last = q; // initial words
    for (int t = 0; t < T; t++) for (int p = 0; p < P; p++) for (int r = 0; r < R; r++) {
        for (int l = 0; l < 32; l++) { int c = r * 32 + l; if (cnt[c] < 32) { cnt[c] += 32; if (gate && t == T - 1 && p == P - 1) continue; q++; if (pop[c]++ < W[c]) last = q; } }
        for (int l = 0; l < 32; l++) cnt[r * 32 + l] -= g[t * 128 + p * C + r * 32 + l];
    }
    return last;
}
int main(int ac, char** av) {
    const int warps = getenv("WARPS") ? atoi(getenv("WARPS")) : 256, gps = getenv("GPS") ? atoi(getenv("GPS")) : 16;
    const char* nm[] = {"ideal", "hz2", "q4", "q4g", "q4n", "q2", "q2g", "q1", "q1g"}; const int V = 9; vector<double> tot(V, 0); double raw = 0;
    printf("%-14s", "saving %"); for (auto n : nm) printf("%8s", n); puts("");
    for (int a = 1; a < ac; a++) {
        FILE* f = fopen(av[a], "rb"); int h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1; const int N = h[0], K = h[1]; vector<uint16_t> w((size_t)N * K); if (fread(w.data(), 2, w.size(), f) != w.size()) return 1; fclose(f);
        vector<double> c(256, 0); for (auto x : w) c[x >> 8]++; auto L = lens(c, 8);
        const int G = N / 4, S = max(1, min(G, warps * max(1, (int)lround((double)G / (warps * gps))))), nu = K / 256; vector<double> sz(V, 0);
        double* z = sz.data();
#pragma omp parallel for reduction(+ : z[:9]) schedule(dynamic)
        for (int s = 0; s < S; s++) {
            const int g0 = (ll)s * G / S, g1 = (ll)(s + 1) * G / S, T = (g1 - g0) * nu * 2; vector<uint8_t> g((size_t)T * 128); int t = 0;
            for (int q = g0; q < g1; q++) for (int u = 0; u < nu; u++) for (int e = 0; e < 8; e += 4, t++) for (int r = 0; r < 4; r++) for (int l = 0; l < 32; l++) { const uint16_t* p = &w[(size_t)(q * 4 + r) * K + (l + 32 * u) * 8 + e]; int b = 0; for (int i = 0; i < 4; i++) b += L[p[i] >> 8]; g[t * 128 + r * 32 + l] = b; }
            ll b[128] = {}, all = 0; for (int t = 0; t < T; t++) for (int i = 0; i < 128; i++) b[i] += g[t * 128 + i], all += g[t * 128 + i];
            z[0] += all / 32.0;
            ll H[2]; for (int p = 0; p < 2; p++) { H[p] = 1ll << 40; for (int o = 0; o < 32; o++) { ll m = 0; for (int l = 0; l < 32; l++) m = max(m, (b[p * 64 + l] + b[p * 64 + 32 + ((l - o) & 31)] + 31) / 32); H[p] = min(H[p], m); } }
            z[1] += 32 * (H[0] + H[1]) + 2;
            z[2] += queue(g, T, 4, true, false) + 1; z[3] += queue(g, T, 4, true, true) + 1; z[4] += queue(g, T, 4, false, false) + 1;
            z[5] += queue(g, T, 2, true, false) + 1; z[6] += queue(g, T, 2, true, true) + 1; z[7] += queue(g, T, 1, true, false) + 1; z[8] += queue(g, T, 1, true, true) + 1;
        }
        const char* b = strrchr(av[a], '/'); printf("%-14s", b ? b + 1 : av[a]); const double R = 2.0 * w.size(); raw += R;
        for (int v = 0; v < V; v++) { const double B = sz[v] * 4 + w.size() + 1024; tot[v] += B; printf("%8.3f", 100 * (1 - B / R)); } printf("  S %d\n", S);
    }
    printf("%-14s", "total"); for (int v = 0; v < V; v++) printf("%8.3f", 100 * (1 - tot[v] / raw)); puts("");
}
