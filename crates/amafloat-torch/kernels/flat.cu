// Whole-tensor decode of Huffman-coded BF16 weights (amafloat-torch).
//
// A tensor of n BF16 values, zero-padded to N rows of K = 256 (N % 4 == 0), is an
// HgemvLayout (amafloat-core hgemv.rs) with rows = HR = 4, lb = 8, plain (not split):
// slice s covers row groups [s G / S, (s + 1) G / S). With K = 256 every row of a group
// has exactly one 8-value chunk per lane and slices start on a window, so there are no
// dummy chunks. One thread decodes one stream (slice s, row r of the group, lane): its
// chunk of row r of every group of the slice. A warp writes 512 contiguous bytes per group.

#include <cuda_fp16.h>

#define HR 4
#define NC (32 * HR)  // streams per slice

typedef unsigned long long u64;

struct Desc {
    const unsigned* stream;     // words, slice s at off[s]
    const unsigned* off;        // S + 1 word offsets
    const unsigned char* lo;    // low bytes, row-major
    const unsigned short* lut;  // 256 entries: len | sym << 8
    void* out;                  // N * 256 output values
    int S, G;
    int block0;  // first block of this tensor in the launch
    // Output, from the decoded 16-bit symbols:
    // 0 = the symbols as they are (BF16 or FP16 weights),
    // 1 = FP16 from BF16 symbols (rounded to nearest even, like a PyTorch cast),
    // 2 = F32 from BF16 symbols (exact: BF16 values stored as F32),
    // 3 = F32 from FP16 symbols (exact: FP16 values stored as F32).
    int fmt;
};

// Tensors d[0..nd) in one launch; blockIdx.x in [d[i].block0, d[i + 1].block0) decodes d[i].
// Small blocks (NT = 64) fit beside the GEMM blocks of a concurrent kernel on the same SM.
template <int NT>
__device__ __forceinline__ void decode_block(const Desc& d, int vb, const unsigned short* lut);

// A grid smaller than `blocks` loops over the virtual blocks (a few blocks per SM decode in the
// background beside other kernels).
template <int NT>
__device__ __forceinline__ void flat_decode(const Desc* __restrict__ descs, int nd, int blocks) {
    __shared__ unsigned short lut[256];
    __shared__ int s_i;
    int cur = -1;
    for (int vb = blockIdx.x; vb < blocks; vb += gridDim.x) {
        __syncthreads();
        if (threadIdx.x == 0) {
            int lo = 0, hi = nd - 1;
            while (lo < hi) {
                const int m = (lo + hi + 1) / 2;
                if (descs[m].block0 <= vb) lo = m; else hi = m - 1;
            }
            s_i = lo;
        }
        __syncthreads();
        const int i = s_i;
        const Desc& d = descs[i];
        if (i != cur) {
            for (int j = threadIdx.x; j < 256; j += NT) lut[j] = d.lut[j];
            __syncthreads();
            cur = i;
        }
        decode_block<NT>(d, vb, lut);
    }
}

template <int NT>
__device__ __forceinline__ void decode_block(const Desc& d, int vb, const unsigned short* lut) {
    const int gid = (vb - d.block0) * NT + threadIdx.x;
    const int s = gid / NC, c = gid % NC;
    if (s >= d.S) return;
    const unsigned* st = d.stream + d.off[s];
    const int r = c / 32, lane = c % 32;
    const long long g0 = (long long)s * d.G / d.S, g1 = (long long)(s + 1) * d.G / d.S;
    u64 buf = (u64)st[c] << 32 | st[NC + c];
    int cnt = 64;
    const unsigned* nxt = st + 2 * NC + c;
    for (long long g = g0; g < g1; g++) {
        const long long base = (g * HR + r) * 256 + lane * 8;
        const uint2 l = __ldg((const uint2*)(d.lo + base));
        unsigned v[8];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            if (cnt < 32) {
                buf |= (u64)__ldg(nxt) << (32 - cnt);
                nxt += NC;
                cnt += 32;
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const unsigned ent = lut[buf >> 56];
                const int len = ent & 0xff;
                buf <<= len;
                cnt -= len;
                v[h * 4 + e] = ent & 0xff00;
            }
        }
        unsigned o[4];
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
            const unsigned w = e < 4 ? l.x : l.y;
            o[e / 2] = (v[e] | (w >> (8 * (e & 3)) & 0xff)) | (v[e + 1] | (w >> (8 * ((e + 1) & 3)) & 0xff)) << 16;
        }
        if (d.fmt >= 2) {
            unsigned f[8];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                if (d.fmt == 2) {
                    f[2 * e] = o[e] << 16;
                    f[2 * e + 1] = o[e] & 0xffff0000u;
                } else {
                    f[2 * e] = __float_as_uint(__half2float(__ushort_as_half((unsigned short)(o[e] & 0xffff))));
                    f[2 * e + 1] = __float_as_uint(__half2float(__ushort_as_half((unsigned short)(o[e] >> 16))));
                }
            }
            uint4* dst = (uint4*)((unsigned*)d.out + base);
            dst[0] = make_uint4(f[0], f[1], f[2], f[3]);
            dst[1] = make_uint4(f[4], f[5], f[6], f[7]);
            continue;
        }
        if (d.fmt == 1) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const __half lo = __float2half_rn(__uint_as_float(o[e] << 16));
                const __half hi = __float2half_rn(__uint_as_float(o[e] & 0xffff0000u));
                o[e] = (unsigned)__half_as_ushort(lo) | (unsigned)__half_as_ushort(hi) << 16;
            }
        }
        *(uint4*)((unsigned short*)d.out + base) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

extern "C" __global__ void __launch_bounds__(64) flat_decode_64(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<64>(d, nd, blocks); }
extern "C" __global__ void __launch_bounds__(128) flat_decode_128(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<128>(d, nd, blocks); }
extern "C" __global__ void __launch_bounds__(256) flat_decode_256(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<256>(d, nd, blocks); }
