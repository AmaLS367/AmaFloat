// Formula search of amafloat-scan (patterns/formula.rs): rows of a matrix as short weighted
// sums of other rows. Mirrors Split::formulas; 256 threads per block.

#define TILE 16
#define CHUNK 64
#define MAX_TERMS 32

// Dot products of all pairs of rows over the first `fit` positions, one 16 x 16 tile of pairs
// per block, the lower half mirrored.
extern "C" __global__ void formula_gram(const float* x, float* gram, double* diagonal, int n, int len, int fit) {
    __shared__ float A[TILE][CHUNK], B[TILE][CHUNK];
    const int tiles = (n + TILE - 1) / TILE;
    const int a = blockIdx.x / tiles * TILE, b = blockIdx.x % tiles * TILE;
    if (b > a) return;
    const int t = threadIdx.x, r = a + t / TILE, c = b + t % TILE;
    double sum = 0;
    for (int p = 0; p < fit; p += CHUNK) {
        for (int e = t; e < TILE * CHUNK; e += 256) {
            const int i = e / CHUNK, k = e % CHUNK;
            const bool in = p + k < fit;
            A[i][k] = in && a + i < n ? x[(size_t)(a + i) * len + p + k] : 0.f;
            B[i][k] = in && b + i < n ? x[(size_t)(b + i) * len + p + k] : 0.f;
        }
        __syncthreads();
        float s = 0;
        for (int k = 0; k < CHUNK; k++) s += A[t / TILE][k] * B[t % TILE][k];
        sum += s;
        __syncthreads();
    }
    if (r >= n || c >= n) return;
    gram[(size_t)r * n + c] = (float)sum;
    gram[(size_t)c * n + r] = (float)sum;
    if (r == c) diagonal[r] = sum;
}

// Greedy selection for row first + block: fitted on `fit` positions, its length chosen on the
// next `choose`, scored on the rest. `left` is scratch, n per block. Writes the length (0: no
// formula), the terms and the two scores.
extern "C" __global__ void formula_select(const float* x, const float* gram, const double* diagonal, float* left, int* lengths,
                                          int* out_terms, double* scores, int n, int len, int fit, int choose, int first) {
    __shared__ double L[MAX_TERMS][MAX_TERMS], w[MAX_TERMS], kept[MAX_TERMS], part[256], part2[256];
    __shared__ int terms[MAX_TERMS], index[256], stop, best_k;
    __shared__ float weights[MAX_TERMS];
    __shared__ double best;
    const int t = threadIdx.x, target = first + blockIdx.x;
    const float* y = x + (size_t)target * len;
    const float* against = gram + (size_t)target * n;
    float* rest = left + (size_t)blockIdx.x * n;
    for (int c = t; c < n; c += 256) rest[c] = against[c];

    double sum = 0;
    for (int p = fit + t; p < fit + choose; p += 256) sum += (double)y[p] * y[p];
    part[t] = sum;
    __syncthreads();
    if (t == 0) {
        best = 0;
        for (int i = 0; i < 256; i++) best += part[i];
        best_k = 0;
        stop = 0;
    }
    __syncthreads();

    for (int k = 0; k < MAX_TERMS && k < n - 1; k++) {
        float top = -1;
        int at = -1;
        for (int c = t; c < n; c += 256) {
            if (c == target || !(diagonal[c] > 0)) continue;
            bool used = false;
            for (int i = 0; i < k; i++) used |= terms[i] == c;
            const float v = rest[c] * rest[c] / (float)diagonal[c];
            if (!used && v >= top) {
                top = v;
                at = c;
            }
        }
        part[t] = top;
        index[t] = at;
        __syncthreads();
        if (t == 0) {
            int next = -1;
            double v = -1;
            for (int i = 0; i < 256; i++) {
                if (index[i] >= 0 && (part[i] > v || (part[i] == v && index[i] > next))) {
                    v = part[i];
                    next = index[i];
                }
            }
            if (next < 0) {
                stop = 1;
            } else {
                // One more row of the Cholesky factor, then both triangular solves.
                double d = diagonal[next];
                for (int i = 0; i < k; i++) {
                    double s = gram[(size_t)next * n + terms[i]];
                    for (int j = 0; j < i; j++) s -= L[i][j] * L[k][j];
                    L[k][i] = s / L[i][i];
                    d -= L[k][i] * L[k][i];
                }
                if (d <= 1e-9 * diagonal[next]) {
                    stop = 1;
                } else {
                    L[k][k] = sqrt(d);
                    terms[k] = next;
                    for (int i = 0; i <= k; i++) {
                        double s = against[terms[i]];
                        for (int j = 0; j < i; j++) s -= L[i][j] * w[j];
                        w[i] = s / L[i][i];
                    }
                    for (int i = k; i >= 0; i--) {
                        double s = w[i];
                        for (int j = i + 1; j <= k; j++) s -= L[j][i] * w[j];
                        w[i] = s / L[i][i];
                        weights[i] = (float)w[i];
                    }
                }
            }
        }
        __syncthreads();
        if (stop) break;
        for (int c = t; c < n; c += 256) {
            // Single precision ranks the candidates; weights and scores are double.
            float s = against[c];
            for (int i = 0; i <= k; i++) s -= weights[i] * gram[(size_t)terms[i] * n + c];
            rest[c] = s;
        }
        sum = 0;
        for (int p = fit + t; p < fit + choose; p += 256) {
            double s = y[p];
            for (int i = 0; i <= k; i++) s -= w[i] * x[(size_t)terms[i] * len + p];
            sum += s * s;
        }
        part[t] = sum;
        __syncthreads();
        if (t == 0) {
            double e = 0;
            for (int i = 0; i < 256; i++) e += part[i];
            if (e < best) {
                best = e;
                best_k = k + 1;
                for (int i = 0; i <= k; i++) kept[i] = w[i];
            } else if (k + 1 >= 4 && k + 1 >= 2 * best_k) {
                stop = 1;
            }
        }
        __syncthreads();
        if (stop) break;
    }

    double with = 0, without = 0;
    for (int p = fit + choose + t; p < len; p += 256) {
        double s = y[p];
        without += s * s;
        for (int i = 0; i < best_k; i++) s -= kept[i] * x[(size_t)terms[i] * len + p];
        with += s * s;
    }
    __syncthreads();
    part[t] = with;
    part2[t] = without;
    if (t < best_k) out_terms[(size_t)blockIdx.x * MAX_TERMS + t] = terms[t];
    __syncthreads();
    if (t == 0) {
        with = without = 0;
        for (int i = 0; i < 256; i++) {
            with += part[i];
            without += part2[i];
        }
        lengths[blockIdx.x] = without > 0 && with < without ? best_k : 0;
        scores[2 * blockIdx.x] = with;
        scores[2 * blockIdx.x + 1] = without;
    }
}
