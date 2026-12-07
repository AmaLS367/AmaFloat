// GEMV on Huffman-coded BF16 weights, decoded in registers (layout: amafloat-core hgemv.rs).
//
// A warp walks slices of R-row groups. Lane l handles chunks c = l + 32u of 8 values
// and keeps one bit stream per row of the group, so it runs R independent decode
// chains (a chain is latency-bound: index -> LUT load -> shift). Per (group, u) it
// decodes R x 8 high bytes, joins them with the raw low bytes and accumulates
// against x (f32 in shared memory).
//
// A stream is a 64-bit left-aligned buffer (hi:lo) with cnt valid bits; before
// each group of GS codes (<= GS * LB bits) it appends one 32-bit word from its own
// word column if cnt < GS * LB, keeping the next NEXT words already loaded.
// The LUT (1 << LB entries len | sym << 8) lets a funnel shift take the length
// straight from the entry and a byte permute build the f32 from sym and low byte.
//
// pgemv is the same loop over plain BF16 weights (same slices, same summation
// order), so both produce bit-identical results.

#include "common.cuh"

#define NT 256
#define WPB (NT / 32)
#define FULL 0xffffffffu
#ifndef MINB
#define MINB 3      // resident blocks per SM (caps registers at 80)
#endif
#ifndef R
#define R 4         // rows per group = independent streams per lane
#endif
#ifndef NEXT
#define NEXT 2      // stream words loaded ahead per lane (1 or 2)
#endif
#ifndef LOD
#define LOD 1       // (group, u) iterations of weights loaded ahead
#endif
#ifndef LB
#define LB 8        // code length limit = LUT index bits (8 or 12)
#endif
#define GS (32 / LB)  // codes per refill check

__device__ __forceinline__ void slice_of(int N, int S, int w, int& g0, int& g1) {
    long long G = N / R;
    g0 = (int)(w * G / S);
    g1 = (int)((w + 1) * G / S);
}

__device__ __forceinline__ void stage_x(const bf16* x, float* xs, int K) {
    for (int i = threadIdx.x; i < K; i += NT) xs[i] = bf2f(x[i]);
}

// Row sums of a finished group.
__device__ __forceinline__ void store_rows(float (&acc)[R], bf16* y, int row0) {
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = warp_sum(acc[r]);
        if ((threadIdx.x & 31) == 0) y[row0 + r] = f2bf(a);
        acc[r] = 0.0f;
    }
}

extern "C" __global__ void __launch_bounds__(NT, MINB) hgemv(const unsigned* __restrict__ stream, const unsigned* __restrict__ off,
                                                       const unsigned char* __restrict__ lo, const unsigned short* __restrict__ lutg,
                                                       const bf16* __restrict__ x, bf16* __restrict__ y, int N, int K, int S) {
    extern __shared__ float xs[];
    // lut: 1 << LB entries len | sym << 8, indexed by the next LB bits.
    // Static, so the table address folds into the load.
    __shared__ __align__(16) unsigned short lut[1 << LB];
    for (int i = threadIdx.x; i < (1 << LB) / 2; i += NT) ((unsigned*)lut)[i] = __ldg((const unsigned*)lutg + i);
    stage_x(x, xs, K);
    __syncthreads();
    const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int w = w0; w < S; w += gridDim.x * WPB) {
        int g0, g1;
        slice_of(N, S, w, g0, g1);
        const int nu = K >> 8, total = (g1 - g0) * nu;

        // Per row r: stream r * 32 + lane, a 64-bit left-aligned buffer (hi:lo) with
        // cnt valid bits, plus the next NEXT words of its column already loaded.
        const unsigned* sb = stream + off[w] + lane;
        unsigned hi[R], lo_[R], nw0[R], nw1[R];
        int cnt[R], wi[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const unsigned* p = sb + r * 32;
            hi[r] = __ldg(p);
            lo_[r] = __ldg(p + 32 * R);
            nw0[r] = __ldg(p + 64 * R);
            nw1[r] = NEXT > 1 ? __ldg(p + 96 * R) : 0;
            cnt[r] = 64;
            wi[r] = NEXT + 2;  // next word index to load
        }

        // Low bytes, LOD iterations ahead; prefetch cursor (pbase, pu).
        const unsigned char* pbase = lo + (size_t)g0 * R * K + lane * 8;
        int pu = 0;
        uint2 lb[LOD][R];
#pragma unroll
        for (int j = 0; j < LOD; j++) {
#pragma unroll
            for (int r = 0; r < R; r++)
                if (j < total) lb[j][r] = __ldg(reinterpret_cast<const uint2*>(pbase + ((unsigned)r * K + (unsigned)pu * 256u)));
            if (++pu == nu) { pu = 0; pbase += (size_t)R * K; }
        }

        float acc[R];
#pragma unroll
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        int u = 0, row0 = g0 * R;

        for (int it0 = 0; it0 < total; it0 += LOD) {
#pragma unroll
            for (int j = 0; j < LOD; j++) {
                const int it = it0 + j;
                if (it >= total) break;
                uint2 cl[R];
#pragma unroll
                for (int r = 0; r < R; r++) {
                    cl[r] = lb[j][r];
                    if (it + LOD < total) lb[j][r] = __ldg(reinterpret_cast<const uint2*>(pbase + ((unsigned)r * K + (unsigned)pu * 256u)));
                }
                if (++pu == nu) { pu = 0; pbase += (size_t)R * K; }
                const float* xp = xs + (lane + 32 * u) * 8;
                const float4 xa = *reinterpret_cast<const float4*>(xp), xb = *reinterpret_cast<const float4*>(xp + 4);
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int e = 0; e < 8; e += GS) {
                    // Refill: a group of GS codes needs <= GS * LB bits.
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        if (cnt[r] < GS * LB) {
                            hi[r] |= nw0[r] >> cnt[r];  // cnt < 32
                            lo_[r] |= __funnelshift_r(0u, nw0[r], cnt[r]);  // nw0 << (32 - cnt), 0 if cnt == 0
                            cnt[r] += 32;
                            const unsigned nx = __ldg(sb + ((unsigned)wi[r] * (32u * R) + r * 32u));
                            if (NEXT > 1) {
                                nw0[r] = nw1[r];
                                nw1[r] = nx;
                            } else {
                                nw0[r] = nx;
                            }
                            wi[r]++;
                        }
                    }
                    unsigned used[R];
#pragma unroll
                    for (int r = 0; r < R; r++) used[r] = 0;
#pragma unroll
                    for (int h = 0; h < GS; h++) {
                        const int ee = e + h;
#pragma unroll
                        for (int r = 0; r < R; r++) {
                            const unsigned en = lut[hi[r] >> (32 - LB)];
                            // Shifts by en & 31 = len (the symbol sits in bits 8..15).
                            hi[r] = __funnelshift_l(lo_[r], hi[r], en);
                            lo_[r] = __funnelshift_l(0u, lo_[r], en);
                            used[r] += en;
                            // f32 bits of the bf16 sym:lo_byte = bytes [0, 0, lo, sym].
                            const unsigned lw = ee < 4 ? cl[r].x : cl[r].y;
                            const float wv = __uint_as_float(__byte_perm(lw, en, 0x5066 | ((ee & 3) << 8)));
                            acc[r] = fmaf(wv, xv[ee], acc[r]);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; r++) cnt[r] -= used[r] & 0xff;  // sum of lengths <= 32 < 256
                }
                if (++u == nu) {
                    u = 0;
                    store_rows(acc, y, row0);
                    row0 += R;
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(NT, MINB) pgemv(const bf16* __restrict__ W, const bf16* __restrict__ x, bf16* __restrict__ y,
                                                       int N, int K, int S) {
    extern __shared__ float xs[];
    stage_x(x, xs, K);
    __syncthreads();
    const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int w = w0; w < S; w += gridDim.x * WPB) {
    int g0, g1;
    slice_of(N, S, w, g0, g1);
    const int nu = K >> 8, total = (g1 - g0) * nu;
    uint4 lb[LOD][R];
    auto w_ptr = [&](int it, int r) {
        int g = g0 + it / nu, u = it - (it / nu) * nu;
        return reinterpret_cast<const uint4*>(W + (size_t)(g * R + r) * K + (lane + 32 * u) * 8);
    };
#pragma unroll
    for (int j = 0; j < LOD; j++)
#pragma unroll
        for (int r = 0; r < R; r++)
            if (j < total) lb[j][r] = __ldg(w_ptr(j, r));
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.0f;
    for (int it0 = 0; it0 < total; it0 += LOD) {
#pragma unroll
        for (int j = 0; j < LOD; j++) {
            const int it = it0 + j;
            if (it >= total) break;
            const int gi = it / nu, u = it - gi * nu;
            uint4 cw[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                cw[r] = lb[j][r];
                if (it + LOD < total) lb[j][r] = __ldg(w_ptr(it + LOD, r));
            }
            const float* xp = xs + (lane + 32 * u) * 8;
            const float4 xa = *reinterpret_cast<const float4*>(xp), xb = *reinterpret_cast<const float4*>(xp + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < R; r++) {
                const unsigned q[4] = {cw[r].x, cw[r].y, cw[r].z, cw[r].w};
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const float wv = __uint_as_float(e & 1 ? q[e >> 1] & 0xffff0000u : q[e >> 1] << 16);
                    acc[r] = fmaf(wv, xv[e], acc[r]);
                }
            }
            if (u == nu - 1) store_rows(acc, y, (g0 + gi) * R);
        }
    }
    }
}
