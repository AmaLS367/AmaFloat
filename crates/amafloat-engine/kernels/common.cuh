// Shared device helpers for AmaFloat kernels.
// Rounding mirrors the PyTorch reference (bf16 tensors between ops).
#pragma once

typedef unsigned short bf16;

__device__ __forceinline__ float bf2f(bf16 x) { return __uint_as_float(((unsigned)x) << 16); }

__device__ __forceinline__ bf16 f2bf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16)((u >> 16) | 0x40);  // NaN
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
    return (bf16)(u >> 16);
}

__device__ __forceinline__ float bfr(float f) { return bf2f(f2bf(f)); }
// bf16 written by an earlier kernel or op: L2 load (never a stale L1 line).
__device__ __forceinline__ float ldf(const bf16* p) { return bf2f(__ldcg(p)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
// GELU, tanh approximation (gelu_pytorch_tanh).
__device__ __forceinline__ float gelu_t(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Sum over the block; every thread gets the result. `red` needs 32 floats.
__device__ float block_sum(float v, float* red) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float r = lane < nw ? red[lane] : 0.0f;
    return warp_sum(r);
}

__device__ float block_max(float v, float* red) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float r = lane < nw ? red[lane] : -INFINITY;
    return warp_max(r);
}

// Fixed evaluation order (what nvcc emitted for the plain expression), so the
// Huffman GEMV can reproduce it value by value.
__device__ __forceinline__ float dot8(uint4 w, const float* x) {
    float f = __fmul_rn(__uint_as_float(w.x & 0xffff0000u), x[1]);
    f = __fmaf_rn(__uint_as_float(w.x << 16), x[0], f);
    f = __fmaf_rn(__uint_as_float(w.y << 16), x[2], f);
    f = __fmaf_rn(__uint_as_float(w.y & 0xffff0000u), x[3], f);
    f = __fmaf_rn(__uint_as_float(w.z << 16), x[4], f);
    f = __fmaf_rn(__uint_as_float(w.z & 0xffff0000u), x[5], f);
    f = __fmaf_rn(__uint_as_float(w.w << 16), x[6], f);
    f = __fmaf_rn(__uint_as_float(w.w & 0xffff0000u), x[7], f);
    return f;
}


#define DH 128

// Zero-centred RMSNorm over a head (blockDim == hd) then rotate-half RoPE on the first rd dims
// (cos and sin times ms: YaRN's attention factor).
__device__ float rms_rope(float x, const float* w1, float eps, int t, int hd, int rd, const float* inv_freq,
                          int pos, float* buf, float* red, float ms = 1.0f) {
    float inv = rsqrtf(block_sum(x * x, red) / (float)hd + eps);
    float n = bfr(x * inv * w1[t]);
    buf[t] = n;
    __syncthreads();
    if (t < rd) {
        int half = rd / 2, f = t % half;
        float ang = (float)pos * inv_freq[f];
        float c = bfr(cosf(ang) * ms), s = bfr(sinf(ang) * ms);
        float other = t < half ? -buf[t + half] : buf[t - half];
        n = bfr(bfr(n * c) + bfr(other * s));
    }
    return n;
}

