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

// x: 16-byte aligned, K a multiple of 8.
__device__ __forceinline__ void stage_x(const bf16* x, float* xs, int K) {
    for (int i = threadIdx.x; i < (K >> 3); i += NT) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(x) + i);
        float4* d = reinterpret_cast<float4*>(xs) + 2 * i;
        d[0] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
        d[1] = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u), __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
    }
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

// Experimental block-context variant (amafloat-core hgemv_cb.rs): NCB codebooks in
// shared memory (book b at b << LB; interleaving books causes bank conflicts). Book ids per
// (row group, block of 8 << CBS values): one word cid[g][K >> (3 + CBS)], byte r = 2 * id of
// row r (R == 4), loaded IDD iterations ahead (the first LUT load of an iteration needs it);
// a PRMT moves byte r to byte 1 = byte offset id << 9.
#ifndef NCB
#define NCB 16
#endif
// E8: the code is the full exponent, LUT entries u32 len | e << 23, raw byte = s << 7 | m7.
#ifdef E8
typedef unsigned cb_ent;
#define CB_SH 2
#else
typedef unsigned short cb_ent;
#define CB_SH 1
#endif
#ifndef IDD
#define IDD 2       // id words queued ahead (4, 8: no better)
#endif
#ifndef CBS
#define CBS 5       // log2(block / 8): 5 = 256-value blocks
#endif
extern "C" __global__ void __launch_bounds__(NT, MINB) hgemv_cb(const unsigned* __restrict__ stream, const unsigned* __restrict__ off,
                                                          const unsigned char* __restrict__ lo, const cb_ent* __restrict__ lutg,
                                                          const unsigned* __restrict__ cid, const bf16* __restrict__ x, bf16* __restrict__ y,
                                                          int N, int K, int S, int nbooks) {
    extern __shared__ float xs[];
    __shared__ __align__(16) cb_ent lut[NCB << LB];
    for (int i = threadIdx.x; i < (NCB << LB) * (int)sizeof(cb_ent) / 4; i += NT) ((unsigned*)lut)[i] = __ldg((const unsigned*)lutg + i);
    stage_x(x, xs, K);
    __syncthreads();
    const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int nbr = K >> (3 + CBS);  // blocks per row
    for (int w = w0; w < S; w += gridDim.x * WPB) {
        int g0, g1;
        slice_of(N, S, w, g0, g1);
        const int nu = K >> 8, total = (g1 - g0) * nu;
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
            wi[r] = NEXT + 2;
        }
        const unsigned char* pbase = lo + (size_t)g0 * R * K + lane * 8;
        // Book ids: cursor over (row group, u) like the low bytes.
        const unsigned* ibase = cid + (size_t)g0 * nbr;
        int pu = 0;
        uint2 lb[LOD][R];
#pragma unroll
        for (int j = 0; j < LOD; j++) {
#pragma unroll
            for (int r = 0; r < R; r++)
                if (j < total) lb[j][r] = __ldg(reinterpret_cast<const uint2*>(pbase + ((unsigned)r * K + (unsigned)pu * 256u)));
            if (++pu == nu) { pu = 0; pbase += (size_t)R * K; }
        }
        // Id queue: q[d] = word of iteration it + d; cursor (ibase, iu) at iteration it + IDD.
        unsigned q[IDD];
        int iu = 0;
#pragma unroll
        for (int d = 0; d < IDD; d++) {
            q[d] = d < total ? __ldg(ibase + (((unsigned)lane + 32u * iu) >> CBS)) : 0u;
            if (++iu == nu) { iu = 0; ibase += nbr; }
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
                unsigned base[R];
                const unsigned bw = q[0];
#pragma unroll
                for (int d = 0; d + 1 < IDD; d++) q[d] = q[d + 1];
                q[IDD - 1] = it + IDD < total ? __ldg(ibase + (((unsigned)lane + 32u * iu) >> CBS)) : 0u;
                if (++iu == nu) { iu = 0; ibase += nbr; }
#pragma unroll
                for (int r = 0; r < R; r++) {
                    cl[r] = lb[j][r];
                    base[r] = __byte_perm(bw, 0u, 0x4404 | (r << 4)) << (CB_SH - 1);
                    if (it + LOD < total) lb[j][r] = __ldg(reinterpret_cast<const uint2*>(pbase + ((unsigned)r * K + (unsigned)pu * 256u)));
                }
                if (++pu == nu) { pu = 0; pbase += (size_t)R * K; }
                const float* xp = xs + (lane + 32 * u) * 8;
                const float4 xa = *reinterpret_cast<const float4*>(xp), xb = *reinterpret_cast<const float4*>(xp + 4);
                const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int e = 0; e < 8; e += GS) {
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        if (cnt[r] < GS * LB) {
                            hi[r] |= nw0[r] >> cnt[r];
                            lo_[r] |= __funnelshift_r(0u, nw0[r], cnt[r]);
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
                            // Byte offset: one SHF + one LOP3 ((x & mask) | base), like the static-table index.
                            const unsigned en = *reinterpret_cast<const cb_ent*>(reinterpret_cast<const char*>(lut) + (((hi[r] >> (32 - LB - CB_SH)) & (((1u << LB) - 1) << CB_SH)) | base[r]));
                            hi[r] = __funnelshift_l(lo_[r], hi[r], en);
                            lo_[r] = __funnelshift_l(0u, lo_[r], en);
                            used[r] += en;
                            const unsigned lw = ee < 4 ? cl[r].x : cl[r].y;
#ifdef E8
                            // PRMT: byte 2 = raw (s m7), byte 3 = raw's sign replicated; then one LOP3
                            // mux takes sign + mantissa from it and the exponent (bits 30..23) from the entry.
                            const unsigned rb = __byte_perm(lw, 0u, 0x0044 | ((ee & 3) << 8) | ((8 | (ee & 3)) << 12));
                            const float wv = __uint_as_float((rb & 0x807f00ffu) | (en & ~0x807f00ffu));
#else
                            const float wv = __uint_as_float(__byte_perm(lw, en, 0x5066 | ((ee & 3) << 8)));
#endif
                            acc[r] = fmaf(wv, xv[ee], acc[r]);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; r++) cnt[r] -= used[r] & 0xff;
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

// Experimental layout v2 (amafloat-core hgemv2.rs): rows 2p (A, forward) and 2p + 1 (B,
// backward, words bit-reversed, column rotated by rot) share region p of the slice (32
// columns, its own height). meta: Hg2Layout::meta() (start, H0 | rot0 << 16 |
// (H1 - H0) << 22 | rot1 << 27).
// H2E8: the code is the full exponent (LUT entries len | e << 23, raw = s << 7 | m7).
// H2LB: code length limit (8..10). H2NT tables (per-slice books, or main + fallback L8 when
// H2LB > 8); rot bits 5..7 pick the slice's table.
#ifndef H2LB
#define H2LB 8
#endif
#ifndef H2NT
#define H2NT (H2LB > 8 ? 2 : 1)
#endif
#ifdef H2E8
typedef unsigned h2ent;
#define H2SH 2
#else
typedef unsigned short h2ent;
#define H2SH 1
#endif
extern "C" __global__ void __launch_bounds__(NT, MINB) hgemv2(const unsigned* __restrict__ stream, const uint2* __restrict__ meta,
                                                        const unsigned char* __restrict__ rot, const unsigned char* __restrict__ lo,
                                                        const unsigned* __restrict__ lutg, const bf16* __restrict__ x,
                                                        bf16* __restrict__ y, int N, int K, int S) {
    extern __shared__ float xs[];
    __shared__ __align__(16) h2ent lut[H2NT << H2LB];
    for (int i = threadIdx.x; i < (H2NT << H2LB); i += NT) lut[i] = (h2ent)__ldg(lutg + i);
    stage_x(x, xs, K);
    __syncthreads();
    const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int w = w0; w < S; w += gridDim.x * WPB) {
        int g0, g1;
        slice_of(N, S, w, g0, g1);
        const int nu = K >> 8, total = (g1 - g0) * nu;
        const uint2 m = __ldg(meta + w);
        const unsigned h0 = m.y & 0xffffu, h1 = h0 + (unsigned)((int)(m.y << 5) >> 27);
        const unsigned rw = __ldg(reinterpret_cast<const unsigned short*>(rot) + w);  // rot[2w] | rot[2w+1] << 8
        // Byte offset of the slice's table (rot bits 5..7).
        const unsigned lbase = H2NT > 1 ? ((rw >> 5) & 7u) << (H2LB + H2SH) : 0u;
        // Next word index of each stream; A steps +32, B steps -32.
        unsigned idx[R], hi[R], lo_[R], nw0[R];
        int cnt[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            // Pair p = r / 2: region of 32 columns, H_p rows; A from the top, B from the bottom.
            const unsigned rt = (rw >> (r < 2 ? 0 : 8)) & 31u;
            const unsigned base = r < 2 ? m.x : m.x + (h0 << 5), hp = r < 2 ? h0 : h1;
            unsigned i0;
            if (r & 1) i0 = base + ((hp - 1) << 5) + ((lane + rt) & 31u);
            else i0 = base + lane;
            const int st = (r & 1) ? -32 : 32;
            unsigned a = __ldg(stream + i0), b = __ldg(stream + i0 + st), c = __ldg(stream + i0 + 2 * st);
            if (r & 1) a = __brev(a), b = __brev(b);  // nw0 stays raw, reversed on use
            hi[r] = a;
            lo_[r] = b;
            nw0[r] = c;
            idx[r] = i0 + 3 * st;
            cnt[r] = 64;
        }
        const unsigned char* pbase = lo + (size_t)g0 * R * K + lane * 8;
        int pu = 0;
        uint2 lb[R];
#pragma unroll
        for (int r = 0; r < R; r++) lb[r] = __ldg(reinterpret_cast<const uint2*>(pbase + (unsigned)r * K));
        if (++pu == nu) { pu = 0; pbase += (size_t)R * K; }
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        int u = 0, row0 = g0 * R;
        for (int it = 0; it < total; it++) {
            uint2 cl[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                cl[r] = lb[r];
                if (it + 1 < total) lb[r] = __ldg(reinterpret_cast<const uint2*>(pbase + ((unsigned)r * K + (unsigned)pu * 256u)));
            }
            if (++pu == nu) { pu = 0; pbase += (size_t)R * K; }
            const float* xp = xs + (lane + 32 * u) * 8;
            const float4 xa = *reinterpret_cast<const float4*>(xp), xb = *reinterpret_cast<const float4*>(xp + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int e = 0; e < 8; e += 4) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (cnt[r] < 32) {
                        const unsigned n0 = (r & 1) ? __brev(nw0[r]) : nw0[r];
                        hi[r] |= n0 >> cnt[r];
                        lo_[r] |= __funnelshift_r(0u, n0, cnt[r]);
                        cnt[r] += 32;
                        nw0[r] = __ldg(stream + idx[r]);
                        idx[r] += (r & 1) ? -32 : 32;
                    }
                }
                unsigned used[R];
#pragma unroll
                for (int r = 0; r < R; r++) used[r] = 0;
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    const int ee = e + h;
#pragma unroll
                    for (int r = 0; r < R; r++) {
#ifdef H2_ROTATE
                        // The encoder bounds each quartet to 32 bits (fallback table).
                        // Wrapped suffix bits cannot change a prefix-code lookup.
                        const unsigned window = __funnelshift_l(hi[r], hi[r], used[r] + H2LB + H2SH);
                        const unsigned o = (window & (((1u << H2LB) - 1) << H2SH)) | lbase;
#else
                        const unsigned o = ((hi[r] >> (32 - H2LB - H2SH)) & (((1u << H2LB) - 1) << H2SH)) | lbase;
#endif
                        const unsigned en = *reinterpret_cast<const h2ent*>(reinterpret_cast<const char*>(lut) + o);
#ifndef H2_ROTATE
                        hi[r] = __funnelshift_l(lo_[r], hi[r], en);
                        lo_[r] = __funnelshift_l(0u, lo_[r], en);
#endif
                        used[r] += en;
                        const unsigned lw = ee < 4 ? cl[r].x : cl[r].y;
#ifdef H2E8
                        const unsigned rb = __byte_perm(lw, 0u, 0x0044 | ((ee & 3) << 8) | ((8 | (ee & 3)) << 12));
                        const float wv = __uint_as_float((rb & 0x807f00ffu) | (en & ~0x807f00ffu));
#else
                        const float wv = __uint_as_float(__byte_perm(lw, en, 0x5066 | ((ee & 3) << 8)));
#endif
                        acc[r] = fmaf(wv, xv[ee], acc[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const unsigned len = used[r] & 0xff;
#ifdef H2_ROTATE
                    hi[r] = __funnelshift_lc(lo_[r], hi[r], len);
                    lo_[r] = __funnelshift_lc(0u, lo_[r], len);
#endif
                    cnt[r] -= len;
                }
            }
            if (++u == nu) {
                u = 0;
                store_rows(acc, y, row0);
                row0 += R;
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

__device__ __forceinline__ void store_rows_mode(float (&acc)[R], void* y, const float* row_scale, int row0, int mode) {
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = warp_sum(acc[r]);
        if (row_scale != nullptr) a *= row_scale[row0 + r];
        if ((threadIdx.x & 31) == 0) {
            if (mode == 2) {
                reinterpret_cast<float*>(y)[row0 + r] = a;
            } else if (mode == 1) {
                bf16* yb = reinterpret_cast<bf16*>(y);
                yb[row0 + r] = f2bf(bf2f(yb[row0 + r]) + a);
            } else {
                reinterpret_cast<bf16*>(y)[row0 + r] = f2bf(a);
            }
        }
        acc[r] = 0.0f;
    }
}

// Templated 8-bit Huffman GEMV (T_LB = 8, 10 or 12) so 16-bit (LB=8) and 8-bit (LB=10/12)
// coexist in the same PTX and are selected dynamically at runtime.
// mode: 0 = store bf16, 1 = residual add into bf16, 2 = store f32.
template <int T_LB>
__device__ __forceinline__ void hgemv8_impl(
    const unsigned* __restrict__ stream, const unsigned* __restrict__ off,
    const unsigned short* __restrict__ lutg, const float* __restrict__ val_lutg,
    const float* __restrict__ row_scale, const bf16* __restrict__ x, void* __restrict__ y,
    int N, int K, int S, int mode) {
    constexpr int T_GS = 32 / T_LB;
    extern __shared__ float xs[];
    // Fused LUT: entry = bf16 bits of the decoded value << 16 | code length, so each weight
    // costs one shared load instead of lut -> val_lut. Exact: every 8-bit value
    // (E4M3, E5M2, I8, U8) is representable in bf16.
    __shared__ __align__(16) unsigned clut[1 << T_LB];
    for (int i = threadIdx.x; i < (1 << T_LB); i += NT) {
        const unsigned e = __ldg(lutg + i);
        clut[i] = (__float_as_uint(__ldg(val_lutg + (e >> 8))) & 0xffff0000u) | (e & 0xffu);
    }
    stage_x(x, xs, K);
    __syncthreads();
    const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int w = w0; w < S; w += gridDim.x * WPB) {
        int g0, g1;
        slice_of(N, S, w, g0, g1);
        const int nu = K >> 8, total = (g1 - g0) * nu;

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
            wi[r] = NEXT + 2;
        }

        float acc[R];
#pragma unroll
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        int u = 0, row0 = g0 * R;

        for (int it = 0; it < total; it++) {
            const float* xp = xs + (lane + 32 * u) * 8;
            const float4 xa = *reinterpret_cast<const float4*>(xp), xb = *reinterpret_cast<const float4*>(xp + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int e = 0; e < 8; e += T_GS) {
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (cnt[r] < T_GS * T_LB) {
                        hi[r] |= nw0[r] >> cnt[r];
                        lo_[r] |= __funnelshift_r(0u, nw0[r], cnt[r]);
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
                for (int h = 0; h < T_GS; h++) {
                    const int ee = e + h;
                    if (ee >= 8) break;  // T_GS = 3 (LB = 10): groups of 3, 3, 2
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        const unsigned en = clut[hi[r] >> (32 - T_LB)];
                        hi[r] = __funnelshift_l(lo_[r], hi[r], en);
                        lo_[r] = __funnelshift_l(0u, lo_[r], en);
                        used[r] += en;
                        const float wv = __uint_as_float(en & 0xffff0000u);
                        acc[r] = fmaf(wv, xv[ee], acc[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; r++) cnt[r] -= used[r] & 0xff;
            }
            if (++u == nu) {
                u = 0;
                store_rows_mode(acc, y, row_scale, row0, mode);
                row0 += R;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(NT, MINB) hgemv8_lb8(
    const unsigned* __restrict__ stream, const unsigned* __restrict__ off,
    const unsigned short* __restrict__ lutg, const float* __restrict__ val_lutg,
    const float* __restrict__ row_scale, const bf16* __restrict__ x, void* __restrict__ y,
    int N, int K, int S, int mode) {
    hgemv8_impl<8>(stream, off, lutg, val_lutg, row_scale, x, y, N, K, S, mode);
}

extern "C" __global__ void __launch_bounds__(NT, MINB) hgemv8_lb12(
    const unsigned* __restrict__ stream, const unsigned* __restrict__ off,
    const unsigned short* __restrict__ lutg, const float* __restrict__ val_lutg,
    const float* __restrict__ row_scale, const bf16* __restrict__ x, void* __restrict__ y,
    int N, int K, int S, int mode) {
    hgemv8_impl<12>(stream, off, lutg, val_lutg, row_scale, x, y, N, K, S, mode);
}

extern "C" __global__ void __launch_bounds__(NT, MINB) hgemv8_lb10(
    const unsigned* __restrict__ stream, const unsigned* __restrict__ off,
    const unsigned short* __restrict__ lutg, const float* __restrict__ val_lutg,
    const float* __restrict__ row_scale, const bf16* __restrict__ x, void* __restrict__ y,
    int N, int K, int S, int mode) {
    hgemv8_impl<10>(stream, off, lutg, val_lutg, row_scale, x, y, N, K, S, mode);
}

// Plain 8-bit reference GEMV with the same slice/summation order as `hgemv8`.
extern "C" __global__ void __launch_bounds__(NT, MINB) pgemv8(
    const unsigned char* __restrict__ W, const float* __restrict__ val_lutg,
    const float* __restrict__ row_scale, const bf16* __restrict__ x, void* __restrict__ y,
    int N, int K, int S, int mode) {
    extern __shared__ float xs[];
    __shared__ __align__(16) float val_lut[256];
    for (int i = threadIdx.x; i < 256; i += NT) val_lut[i] = __ldg(val_lutg + i);
    stage_x(x, xs, K);
    __syncthreads();
    const int w0 = blockIdx.x * WPB + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int w = w0; w < S; w += gridDim.x * WPB) {
        int g0, g1;
        slice_of(N, S, w, g0, g1);
        const int nu = K >> 8, total = (g1 - g0) * nu;
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        for (int it = 0; it < total; it++) {
            const int gi = it / nu, u = it - gi * nu;
            const float* xp = xs + (lane + 32 * u) * 8;
            const float4 xa = *reinterpret_cast<const float4*>(xp), xb = *reinterpret_cast<const float4*>(xp + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint2 cw = __ldg(reinterpret_cast<const uint2*>(W + (size_t)((g0 + gi) * R + r) * K + (lane + 32 * u) * 8));
                const unsigned q[2] = {cw.x, cw.y};
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const unsigned sym = (q[e >> 2] >> ((e & 3) * 8)) & 0xffu;
                    acc[r] = fmaf(val_lut[sym], xv[e], acc[r]);
                }
            }
            if (u == nu - 1) store_rows_mode(acc, y, row_scale, (g0 + gi) * R, mode);
        }
    }
}

// Helpers for standalone 8-bit CUDA graph inference (RMSNorm, SwiGLU, 8-bit embed).
extern "C" __global__ void rms_norm_bf16(const bf16* __restrict__ x, const float* __restrict__ w1, float eps, bf16* __restrict__ out, int K) {
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = bf2f(x[i]);
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss, red) / (float)K + eps);
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        out[i] = f2bf(bf2f(x[i]) * inv * w1[i]);
    }
}

extern "C" __global__ void swiglu_bf16(const bf16* __restrict__ gu, bf16* __restrict__ out, int inter) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < inter; i += gridDim.x * blockDim.x) {
        float g = bf2f(gu[i]);
        float u = bf2f(gu[inter + i]);
        out[i] = f2bf(silu(g) * u);
    }
}

extern "C" __global__ void embed_u8(const unsigned char* __restrict__ W, const float* __restrict__ val_lut,
                                    const float* __restrict__ row_scale, const int* __restrict__ tok, bf16* __restrict__ out, int K) {
    int t = *tok;
    float sc = row_scale != nullptr ? row_scale[t] : 1.0f;
    const unsigned char* row = W + (size_t)t * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        out[i] = f2bf(val_lut[row[i]] * sc);
    }
}

// Single-warp O(1) random row decode for compressed 8-bit embeddings (dynamic lb = 8, 10 or 12).
extern "C" __global__ void embed_hz8(
    const unsigned* __restrict__ stream, const unsigned* __restrict__ off,
    const unsigned short* __restrict__ lutg, const float* __restrict__ val_lut,
    const float* __restrict__ row_scale, const unsigned short* __restrict__ goff,
    const int* __restrict__ tok, bf16* __restrict__ out, int N, int K, int S, int lb, int every) {
    int lane = threadIdx.x & 31;
    if (threadIdx.x >= 32) return;
    int t = *tok;
    int g = t / R, r = t % R;
    long long G = N / R;
    int s = (int)(((long long)g * S + S - 1) / G);
    if (s >= S) s = S - 1;
    int g0, g1;
    slice_of(N, S, s, g0, g1);
    while (g < g0 && s > 0) { s--; slice_of(N, S, s, g0, g1); }
    while (g >= g1 && s + 1 < S) { s++; slice_of(N, S, s, g0, g1); }
    int a = (g / every) * every;
    if (a < g0) a = g0;
    int nc = 32 * R;
    int c = r * 32 + lane;
    int pos = (a == g0) ? 0 : (int)goff[(a / every) * nc + c];
    const unsigned* sb = stream + off[s] + c;
    auto next_sym = [&]() -> unsigned {
        int wi = pos >> 5, sh = pos & 31;
        unsigned long long v = ((unsigned long long)__ldg(sb + (size_t)nc * wi) << 32) | __ldg(sb + (size_t)nc * (wi + 1));
        unsigned top = (unsigned)((v << sh) >> 32);
        unsigned e = __ldg(lutg + (top >> (32 - lb)));
        pos += (int)(e & 0xffu);
        return e >> 8;
    };
    for (int gg = a; gg < g; gg++) {
        for (int i = 0; i < K / 32; i++) next_sym();
    }
    float sc = row_scale != nullptr ? row_scale[t] : 1.0f;
    for (int u = 0; u < K / 256; u++) {
        for (int e = 0; e < 8; e++) {
            int i = (lane + 32 * u) * 8 + e;
            out[i] = f2bf(val_lut[next_sym()] * sc);
        }
    }
}
