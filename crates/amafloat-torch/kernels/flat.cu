// Whole-tensor decode of Huffman-coded BF16 weights (amafloat-torch).
//
// A tensor of n BF16 values, zero-padded to N rows of K = 256 (N % 4 == 0), is an
// HgemvLayout (amafloat-core hgemv.rs) with rows = HR = 4, lb = 8, plain (not split):
// slice s covers row groups [s G / S, (s + 1) G / S). With K = 256 every row of a group
// has exactly one 8-value chunk per lane and slices start on a window, so there are no
// dummy chunks. One thread decodes one stream (slice s, row r of the group, lane): its
// chunk of row r of every group of the slice. A warp writes 512 contiguous bytes per group.

//
// Compiled by nvcc for NVIDIA GPUs (build.rs), and as HIP on the user's machine for AMD GPUs
// (HIPRTC, src/driver.rs): waves of 32 or 64 lanes.

#ifdef __HIP__
__device__ __forceinline__ unsigned half_to_float(unsigned h) {
    const union { unsigned short u; _Float16 f; } v = {(unsigned short)h};
    return __float_as_uint((float)v.f);
}
__device__ __forceinline__ unsigned float_to_half(unsigned f) {  // to nearest even
    union { _Float16 f; unsigned short u; } v;
    v.f = (_Float16)__uint_as_float(f);
    return v.u;
}
// The predicate over the 32 threads of a queue: a whole wave, or either half of one of 64 lanes.
__device__ __forceinline__ unsigned ballot32(bool p) { return (unsigned)((unsigned long long)__ballot(p) >> (__lane_id() & 32)); }
#else
#include <cuda_fp16.h>
__device__ __forceinline__ unsigned half_to_float(unsigned h) { return __float_as_uint(__half2float(__ushort_as_half((unsigned short)h))); }
__device__ __forceinline__ unsigned float_to_half(unsigned f) { return __half_as_ushort(__float2half_rn(__uint_as_float(f))); }
__device__ __forceinline__ unsigned ballot32(bool p) { return __ballot_sync(0xffffffffu, p); }
#endif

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
template <int NT>
__device__ __forceinline__ void decode_bytes(const Desc& d, int vb, const unsigned short* lut);

#define BYTE_LB 12  // code length limit of the 8-bit tensors (queue.rs LB)

// A grid smaller than `blocks` loops over the virtual blocks (a few blocks per SM decode in the
// background beside other kernels). BYTES: 8-bit tensors (queue.rs), else BF16 / FP16.
template <int NT, bool BYTES>
__device__ __forceinline__ void flat_decode(const Desc* __restrict__ descs, int nd, int blocks) {
    constexpr int LN = BYTES ? 1 << BYTE_LB : 256;
    __shared__ unsigned short lut[LN];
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
            for (int j = threadIdx.x; j < LN; j += NT) lut[j] = d.lut[j];
            __syncthreads();
            cur = i;
        }
        if (BYTES) decode_bytes<NT>(d, vb, lut);
        else decode_block<NT>(d, vb, lut);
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
                    f[2 * e] = half_to_float(o[e] & 0xffff);
                    f[2 * e + 1] = half_to_float(o[e] >> 16);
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
                o[e] = float_to_half(o[e] << 16) | float_to_half(o[e] & 0xffff0000u) << 16;
            }
        }
        *(uint4*)((unsigned short*)d.out + base) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

extern "C" __global__ void __launch_bounds__(64) flat_decode_64(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<64, false>(d, nd, blocks); }
extern "C" __global__ void __launch_bounds__(128) flat_decode_128(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<128, false>(d, nd, blocks); }
extern "C" __global__ void __launch_bounds__(256) flat_decode_256(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<256, false>(d, nd, blocks); }

// 8-bit tensors (queue.rs): S = warps, G = runs of 256 bytes, `off` = first word of every warp's
// queue. The 32 lanes of a warp take words from one queue: before every 2 symbols, those with
// fewer than 2 * BYTE_LB valid bits take the next words, in lane order.
template <int NT>
__device__ __forceinline__ void decode_bytes(const Desc& d, int vb, const unsigned short* lut) {
    const int w = ((vb - d.block0) * NT + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (w >= d.S) return;
    const unsigned* p = d.stream + d.off[w];
    const unsigned below = (1u << lane) - 1;
    const long long r0 = (long long)w * d.G / d.S, r1 = (long long)(w + 1) * d.G / d.S;
    unsigned hi = 0, lo = 0;  // hi:lo holds cnt valid bits, left-aligned, zeros below them
    int cnt = 0;
    unsigned char* o = (unsigned char*)d.out + r0 * 256 + lane * 8;
    for (long long r = r0; r < r1; r++, o += 256) {
        unsigned v[8];
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
            const bool need = cnt < 2 * BYTE_LB;
            const unsigned m = ballot32(need);
            if (need) {
                const unsigned x = __ldg(p + __popc(m & below));
                hi |= x >> cnt;
                lo = cnt ? x << (32 - cnt) : 0u;
                cnt += 32;
            }
            p += __popc(m);
            const unsigned a = lut[hi >> (32 - BYTE_LB)], la = a & 0xff;
            const unsigned b = lut[(hi << la) >> (32 - BYTE_LB)], used = la + (b & 0xff);
            v[e] = a >> 8;
            v[e + 1] = b >> 8;
            hi = __funnelshift_l(lo, hi, used);
            lo <<= used;
            cnt -= used;
        }
        *(uint2*)o = make_uint2(v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24, v[4] | v[5] << 8 | v[6] << 16 | v[7] << 24);
    }
}

extern "C" __global__ void __launch_bounds__(64) byte_decode_64(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<64, true>(d, nd, blocks); }
extern "C" __global__ void __launch_bounds__(128) byte_decode_128(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<128, true>(d, nd, blocks); }
extern "C" __global__ void __launch_bounds__(256) byte_decode_256(const Desc* __restrict__ d, int nd, int blocks) { flat_decode<256, true>(d, nd, blocks); }

// Grid weights (amafloat-core rowint): value = bf16_rne(v(sym) * scale[unit]), where v(sym) is
// sym + base (integer codebook; base = code_min or offset[unit]) or table[sym] (FP8 / FP4).
// Symbols are packed row-major, `bits` (2, 4 or 8) per weight. One thread per 8 weights.
struct GridDesc {
    const unsigned char* sym;   // packed symbols, row-major
    const float* scale;         // per unit
    const short* offset;        // per unit, or null (then code_min)
    const float* table;         // 256 values (float codebooks), or null (integer codes)
    void* out;
    long long n;                // weights
    int cols, th, tw, per_row;  // unit geometry: tiles of th x tw, per_row tiles per tile row
    int code_min;
    int neg_zero;               // symbol of -0.0, or -1
    int bits;
    int fmt;                    // 0 = BF16, 1 = FP16, 2 = F32
};

// One thread per 8 consecutive weights (cols % 8 == 0: all in one row; the host falls back
// to 1 weight per thread otherwise via `per` = 1). The unit is computed once and again only
// when the 8 weights cross into the next tile column.
template <int PER>
__device__ __forceinline__ void grid_run(const GridDesc& d, const float* table) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long i0 = t * PER;
    if (i0 >= d.n) return;
    const int r = (int)(i0 / d.cols), c0 = (int)(i0 - (long long)r * d.cols);
    const int tr = r / d.th;
    int tc = c0 / d.tw, next = (tc + 1) * d.tw;
    int u = tr * d.per_row + tc;
    float sc = d.scale[u];
    int base = d.offset ? (int)d.offset[u] : d.code_min;
    // PER weights' symbols in one load (bits * PER <= 64, aligned since i0 % PER == 0).
    unsigned long long w;
    const int nbits = d.bits * PER;
    const unsigned char* p = d.sym + (i0 * d.bits) / 8;
    if (nbits == 64) w = *(const unsigned long long*)p;
    else if (nbits == 32) w = *(const unsigned*)p;
    else if (nbits == 16) w = *(const unsigned short*)p;
    else w = (*p >> ((i0 * d.bits) % 8));
    const unsigned mask = (1u << d.bits) - 1;
    unsigned o[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        if (c0 + k == next) {
            tc++;
            next += d.tw;
            u++;
            sc = d.scale[u];
            base = d.offset ? (int)d.offset[u] : d.code_min;
        }
        const unsigned sym = (unsigned)(w >> (k * d.bits)) & mask;
        unsigned b;
        if (table) {
            const unsigned x = __float_as_uint(__fmul_rn(table[sym], sc));
            b = (x + 0x7fffu + ((x >> 16) & 1u)) >> 16;
        } else if ((int)sym == d.neg_zero) {
            b = 0x8000u;
        } else {
            const unsigned x = __float_as_uint(__fmul_rn((float)((int)sym + base), sc));
            b = (x + 0x7fffu + ((x >> 16) & 1u)) >> 16;
        }
        o[k] = b;
    }
    if (d.fmt == 2) {
        unsigned* out = (unsigned*)d.out + i0;
#pragma unroll
        for (int k = 0; k < PER; k++) out[k] = o[k] << 16;
        return;
    }
    if (d.fmt == 1) {
#pragma unroll
        for (int k = 0; k < PER; k++) o[k] = float_to_half(o[k] << 16);
    }
    if (PER == 8) {
        *(uint4*)((unsigned short*)d.out + i0) = make_uint4(o[0] | o[1] << 16, o[2] | o[3] << 16, o[4] | o[5] << 16, o[6] | o[7] << 16);
    } else {
#pragma unroll
        for (int k = 0; k < PER; k++) ((unsigned short*)d.out)[i0 + k] = (unsigned short)o[k];
    }
}

extern "C" __global__ void __launch_bounds__(256) grid_decode(GridDesc d) {
    __shared__ float table[256];
    if (d.table) {
        table[threadIdx.x] = d.table[threadIdx.x];
        __syncthreads();
    }
    if (d.cols % 8 == 0) grid_run<8>(d, d.table ? table : nullptr);
    else grid_run<1>(d, d.table ? table : nullptr);
}
