// Size of fixed-width exponent codes with escapes.  g++ -O3 -fopenmp -march=native size_fixed.cpp && ./a.out MATRIX.bin...
// E bits code the 8-bit exponent as (exponent - base), one code is the escape; sign + mantissa (8 bits) stay raw.
// H4: the 4-bit code on the high byte (15 commonest + escape). An escape costs 8 bits (its position is known from the code).
// base per matrix (m), per row (r, +1 byte / row), per 4-row group (g, +1 byte).
// any32 / any128: share of 32 / 128 weight sets (3 bits, per row base) that hold an escape.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace std;
static size_t inside(const size_t* h, int win) { size_t s = 0, b = 0; for (int i = 0; i < 256; i++) { s += h[i]; if (i >= win) s -= h[i - win]; b = max(b, s); } return b; }
static int basew(const size_t* h, int win) { size_t s = 0, b = 0; int at = 0; for (int i = 0; i < 256; i++) { s += h[i]; if (i >= win) s -= h[i - win]; if (s > b) b = s, at = i - win + 1; } return at; }
int main(int ac, char** av) {
    double T[8] = {}, raw = 0; printf("%-18s %7s %7s %7s %7s %7s %7s %7s | esc%%(3r) any32 any128\n", "saving %", "H4 m", "E4 m", "E3 m", "E3 g", "E3 r", "E2 r", "ideal r");
    for (int a = 1; a < ac; a++) {
        FILE* f = fopen(av[a], "rb"); int h[2]; if (!f || fread(h, 4, 2, f) != 2) return 1; size_t N = h[0], K = h[1], n = N * K; vector<uint16_t> w(n); if (fread(w.data(), 2, n, f) != n) return 1; fclose(f);
        vector<size_t> H(256, 0), E(256, 0), R(N * 256, 0), Gs(N / 4 * 256, 0); for (auto x : w) H[x >> 8]++, E[x >> 7 & 255]++;
#pragma omp parallel for
        for (size_t r = 0; r < N; r++) for (size_t k = 0; k < K; k++) R[r * 256 + (w[r * K + k] >> 7 & 255)]++;
        for (size_t r = 0; r < N; r++) for (int i = 0; i < 256; i++) Gs[r / 4 * 256 + i] += R[r * 256 + i];
        vector<size_t> hs = H; sort(hs.rbegin(), hs.rend()); size_t in4 = 0; for (int i = 0; i < 15; i++) in4 += hs[i];
        size_t g3 = 0, r3 = 0, r2 = 0; double ent = 0; for (size_t g = 0; g < N / 4; g++) g3 += inside(&Gs[g * 256], 7); for (size_t r = 0; r < N; r++) r3 += inside(&R[r * 256], 7), r2 += inside(&R[r * 256], 3);
        for (size_t r = 0; r < N; r++) for (int i = 0; i < 256; i++) if (size_t c = R[r * 256 + i]) ent -= c * __builtin_log2((double)c / K);
        size_t a32 = 0, a128 = 0;
#pragma omp parallel for reduction(+ : a32, a128)
        for (size_t r = 0; r < N; r++) { int b = basew(&R[r * 256], 7); for (size_t k = 0; k + 128 <= K; k += 128) { bool any = false; for (int q = 0; q < 4; q++) { bool y = false; for (int i = 0; i < 32; i++) { int e = (w[r * K + k + q * 32 + i] >> 7 & 255) - b; y |= e < 0 || e > 6; } a32 += y; any |= y; } a128 += any; } }
        double B[7] = {n * 12.0 + (n - in4) * 8.0, n * 12.0 + (n - inside(E.data(), 15)) * 8.0, n * 11.0 + (n - inside(E.data(), 7)) * 8.0, n * 11.0 + (n - g3) * 8.0 + N * 2, n * 11.0 + (n - r3) * 8.0 + N * 8, n * 10.0 + (n - r2) * 8.0 + N * 8, n * 8.0 + ent};
        const char* s = strrchr(av[a], '/'); printf("%-18s", s ? s + 1 : av[a]); raw += 16.0 * n; for (int i = 0; i < 7; i++) T[i] += B[i], printf(" %7.2f", 100 * (1 - B[i] / (16.0 * n)));
        printf(" | %6.2f %5.2f %5.2f\n", 100.0 * (n - r3) / n, 32.0 * a32 / n, 128.0 * a128 / n);
    }
    printf("%-18s", "total"); for (int i = 0; i < 7; i++) printf(" %7.2f", 100 * (1 - T[i] / raw)); puts("");
}
