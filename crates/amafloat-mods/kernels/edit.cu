// The operations of src/ops.rs on the GPU. Every sum runs in the order and precision of the CPU
// executor (src/exec.rs) and the build sets --fmad=false, so both give the same bits.
//
// A part is `mats` matrices of `rows x cols`, `stride` values apart, inside the block `w`.
#include <cstdint>
#include <cuda_fp16.h>

struct Part {
    float *w;
    int64_t stride;
    int32_t mats, rows, cols;
    int32_t mat0, row0, col0;  // origin in the operands
    int32_t all_rows, all_cols; // size of the step's part, which the operands cover
};

#define ITEM (blockIdx.x * (int64_t)blockDim.x + threadIdx.x)

enum { BF16 = 0, F16 = 1, F32 = 2 };

extern "C" __global__ void edit_load(const void *src, float *w, int64_t n, int dtype) {
    int64_t i = ITEM;
    if (i >= n) return;
    if (dtype == BF16) w[i] = __int_as_float((uint32_t)((const uint16_t *)src)[i] << 16);
    else if (dtype == F16) w[i] = __half2float(((const __half *)src)[i]);
    else w[i] = ((const float *)src)[i];
}

// Rounds to nearest, ties to even. `bad` counts finite values that stopped being so.
extern "C" __global__ void edit_store(const float *w, void *dst, int64_t n, int dtype, uint32_t *bad) {
    int64_t i = ITEM;
    if (i >= n) return;
    float x = w[i];
    bool was, is;
    if (dtype == BF16) {
        uint16_t *d = (uint16_t *)dst + i;
        uint32_t b = __float_as_int(x);
        uint16_t v = isnan(x) ? 0x7fc0 : (uint16_t)((b + 0x7fff + ((b >> 16) & 1)) >> 16);
        was = (*d & 0x7f80) != 0x7f80, is = (v & 0x7f80) != 0x7f80;
        *d = v;
    } else if (dtype == F16) {
        uint16_t *d = (uint16_t *)dst + i;
        uint16_t v = __half_as_ushort(__float2half_rn(x));
        // As the `half` crate rounds a NaN is of no matter: it is an error unless it was one.
        was = (*d & 0x7c00) != 0x7c00, is = (v & 0x7c00) != 0x7c00;
        *d = v;
    } else {
        float *d = (float *)dst + i;
        was = isfinite(*d), is = isfinite(x);
        *d = x;
    }
    if (was && !is) atomicAdd(bad, 1);
}

extern "C" __global__ void edit_low_rank(Part p, const float *left, const float *right, int rank, int per_mat, float scale) {
    int64_t t = ITEM;
    if (t >= (int64_t)p.mats * p.rows * p.cols) return;
    int64_t j = t % p.cols, i = t / p.cols % p.rows, m = t / p.cols / p.rows;
    int64_t g = per_mat ? p.mat0 + m : 0;
    const float *l = left + (g * p.all_rows + p.row0 + i) * rank;
    const float *r = right + g * rank * p.all_cols + p.col0 + j;
    float acc = 0.0f;
    for (int k = 0; k < rank; k++) acc = fmaf(l[k], r[(int64_t)k * p.all_cols], acc);
    float *w = p.w + m * p.stride + i * p.cols + j;
    float d = scale * acc;
    *w = *w + d;
}

// c [mats, rank, cols] = basis^T W
extern "C" __global__ void edit_coords(Part p, const float *basis, int rank, float *c) {
    int64_t t = ITEM;
    if (t >= (int64_t)p.mats * rank * p.cols) return;
    int64_t j = t % p.cols, k = t / p.cols % rank, m = t / p.cols / rank;
    const float *w = p.w + m * p.stride + j;
    double s = 0.0;
    for (int64_t i = 0; i < p.rows; i++) s += (double)basis[i * rank + k] * (double)w[i * p.cols];
    c[t] = (float)s;
}

extern "C" __global__ void edit_project(Part p, const float *basis, int rank, const float *c, const float *alpha, int per_mat) {
    int64_t t = ITEM;
    if (t >= (int64_t)p.mats * p.rows * p.cols) return;
    int64_t j = t % p.cols, i = t / p.cols % p.rows, m = t / p.cols / p.rows;
    const float *b = basis + i * rank, *x = c + m * rank * p.cols + j;
    float acc = 0.0f;
    for (int k = 0; k < rank; k++) acc = fmaf(b[k], x[(int64_t)k * p.cols], acc);
    float *w = p.w + m * p.stride + i * p.cols + j;
    float d = alpha[per_mat ? p.mat0 + m : 0] * acc;
    *w = *w - d;
}

// n [mats, lines]: L2 norms of the rows (by_row) or columns, at least eps.
extern "C" __global__ void edit_norm(Part p, int by_row, float eps, float *n) {
    int64_t t = ITEM, lines = by_row ? p.rows : p.cols, len = by_row ? p.cols : p.rows, step = by_row ? 1 : p.cols;
    if (t >= p.mats * lines) return;
    int64_t l = t % lines, m = t / lines;
    const float *w = p.w + m * p.stride + (by_row ? l * p.cols : l);
    double s = 0.0;
    for (int64_t i = 0; i < len; i++) s += (double)w[i * step] * (double)w[i * step];
    n[t] = fmaxf((float)sqrt(s), eps);
}

// W *= target / norm (or target alone) per line; `target` per matrix of the part, or from the
// start of the step's data.
extern "C" __global__ void edit_scale(Part p, int by_row, const float *target, int saved, const float *norm) {
    int64_t t = ITEM;
    if (t >= (int64_t)p.mats * p.rows * p.cols) return;
    int64_t j = t % p.cols, i = t / p.cols % p.rows, m = t / p.cols / p.rows;
    int64_t lines = by_row ? p.rows : p.cols, l = by_row ? i : j;
    float f = saved ? target[m * lines + l] : target[(by_row ? p.row0 : p.col0) + l];
    if (norm) f = f / norm[m * lines + l];
    float *w = p.w + m * p.stride + i * p.cols + j;
    *w = *w * f;
}

// x packed as the part; mode 0: W += s * x, 1: W = x, 2: x = W, 3: W = x + s * (W - x)
extern "C" __global__ void edit_dense(Part p, float *x, float s, int mode) {
    int64_t t = ITEM;
    if (t >= (int64_t)p.mats * p.rows * p.cols) return;
    int64_t in = t % ((int64_t)p.rows * p.cols), m = t / ((int64_t)p.rows * p.cols);
    float *w = p.w + m * p.stride + in;
    if (mode == 0) { float d = s * x[t]; *w = *w + d; }
    else if (mode == 1) *w = x[t];
    else if (mode == 2) x[t] = *w;
    else { float d = *w - x[t]; d = s * d; *w = x[t] + d; }
}
