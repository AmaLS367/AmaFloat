// AmaFloat Metal kernels: the same kernel set, layout and arithmetic as
// shaders/amafloat.comp (Vulkan) and the CUDA kernels. A "warp" is a simdgroup
// (32 threads on Apple GPUs; the host checks threadExecutionWidth == 32). Row sums
// use the xor butterfly 16..1 (the CUDA order); outputs match reference.rs.
//
// Buffers 0..7 as in the Vulkan kernels, the params struct at buffer 8, and the
// x staging area as threadgroup memory 0 (K * 4 bytes, K * 2 with HX).
#include <metal_stdlib>
using namespace metal;

#define NT 256
#define WPB (NT / 32)
#define R 4
#define NEXT 2

// x staged as bf16 (HX) instead of f32.
constant bool HX [[function_constant(0)]];
constant bool HX_ = is_function_constant_defined(HX) && HX;

struct Params {
    int N;
    int K;
    int S;
    int mode;       // hgemv: 1 = add bias; hgemv8 / pgemv8: 0 bf16, 1 residual add, 2 f32
    int has_scale;  // row scales (8-bit) / scale (gather)
    int num_ids;
    float scale;
    int pad;
};

inline float bf2f(uint b) { return as_type<float>(b << 16); }

inline uint f2bf(float f) {
    uint u = as_type<uint>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;  // NaN
    u += 0x7fffu + ((u >> 16) & 1u);  // round to nearest even
    return u >> 16;
}

inline float warp_sum(float v) {
    for (ushort o = 16; o > 0; o >>= 1) v += simd_shuffle_xor(v, o);
    return v;
}

inline void slice_of(constant Params& p, int w, thread int& g0, thread int& g1) {
    long G = p.N / R;
    g0 = int(long(w) * G / p.S);
    g1 = int(long(w + 1) * G / p.S);
}

// LUT widened to 32 bits in threadgroup memory: len | sym << 24 (BF16 kernels,
// the symbol is the f32's top byte) or len | sym << 8 (SYM8: 8-bit kernels).
template <int LB, bool SYM8>
inline void load_lut(device const uint* lutw, threadgroup uint* lut, uint tid) {
    for (uint i = tid; i < (1u << LB) / 2u; i += NT) {
        uint p = lutw[i];
        if (SYM8) {
            lut[2 * i] = p & 0xffffu;
            lut[2 * i + 1] = p >> 16;
        } else {
            lut[2 * i] = (p & 0xffu) | ((p << 16) & 0xff000000u);
            lut[2 * i + 1] = ((p >> 16) & 0xffu) | (p & 0xff000000u);
        }
    }
}

inline void stage_x(constant Params& p, device const uint4* x8, threadgroup uint4* xs, uint tid) {
    for (uint i = tid; i < uint(p.K >> 3); i += NT) {
        uint4 v = x8[i];
        if (HX_) {
            xs[i] = v;
        } else {
            xs[2 * i] = uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u);
            xs[2 * i + 1] = uint4(v.z << 16, v.z & 0xffff0000u, v.w << 16, v.w & 0xffff0000u);
        }
    }
}

inline void load_x8(threadgroup const uint4* xs, uint c, thread float (&xv)[8]) {
    if (HX_) {
        uint4 q = xs[c];
        xv[0] = as_type<float>(q.x << 16); xv[1] = as_type<float>(q.x & 0xffff0000u);
        xv[2] = as_type<float>(q.y << 16); xv[3] = as_type<float>(q.y & 0xffff0000u);
        xv[4] = as_type<float>(q.z << 16); xv[5] = as_type<float>(q.z & 0xffff0000u);
        xv[6] = as_type<float>(q.w << 16); xv[7] = as_type<float>(q.w & 0xffff0000u);
    } else {
        float4 a = as_type<float4>(xs[2 * c]), b = as_type<float4>(xs[2 * c + 1]);
        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
        xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
    }
}

// Row sums of a finished group, written by lane 0 as 4 bf16.
inline void store_rows(constant Params& p, thread float (&acc)[R], device uint* yw, device const uint* bias, int row0, uint lane) {
    float s[R];
    for (int r = 0; r < R; r++) { s[r] = warp_sum(acc[r]); acc[r] = 0.0f; }
    if (lane == 0) {
        uint o[R];
        for (int r = 0; r < R; r++) o[r] = f2bf(s[r]);
        if (p.mode == 1) {
            uint b0 = bias[row0 >> 1], b1 = bias[(row0 >> 1) + 1];
            o[0] = f2bf(bf2f(o[0]) + bf2f(b0 & 0xffffu));
            o[1] = f2bf(bf2f(o[1]) + bf2f(b0 >> 16));
            o[2] = f2bf(bf2f(o[2]) + bf2f(b1 & 0xffffu));
            o[3] = f2bf(bf2f(o[3]) + bf2f(b1 >> 16));
        }
        yw[row0 >> 1] = o[0] | (o[1] << 16);
        yw[(row0 >> 1) + 1] = o[2] | (o[3] << 16);
    }
}

inline void store_rows_mode(constant Params& p, thread float (&acc)[R], device uint* yw, device const float* row_scale, int row0, uint lane) {
    float s[R];
    for (int r = 0; r < R; r++) { s[r] = warp_sum(acc[r]); acc[r] = 0.0f; }
    if (lane == 0) {
        if (p.has_scale != 0) {
            for (int r = 0; r < R; r++) s[r] *= row_scale[row0 + r];
        }
        if (p.mode == 2) {
            for (int r = 0; r < R; r++) yw[row0 + r] = as_type<uint>(s[r]);
        } else {
            uint o[R];
            if (p.mode == 1) {
                uint y0 = yw[row0 >> 1], y1 = yw[(row0 >> 1) + 1];
                o[0] = f2bf(bf2f(y0 & 0xffffu) + s[0]);
                o[1] = f2bf(bf2f(y0 >> 16) + s[1]);
                o[2] = f2bf(bf2f(y1 & 0xffffu) + s[2]);
                o[3] = f2bf(bf2f(y1 >> 16) + s[3]);
            } else {
                for (int r = 0; r < R; r++) o[r] = f2bf(s[r]);
            }
            yw[row0 >> 1] = o[0] | (o[1] << 16);
            yw[(row0 >> 1) + 1] = o[2] | (o[3] << 16);
        }
    }
}

// R bit streams of one lane: 64-bit left-aligned buffers (hi:lo) with cnt valid
// bits, and the next NEXT words of each column already loaded. LUT lengths are
// >= 1, so no shift below reaches 32.
template <int LB>
struct Streams {
    uint hi[R], lo[R], nw0[R], nw1[R];
    int cnt[R], wi[R];
    uint sb;

    void init(device const uint* stream, uint base) {
        sb = base;
        for (int r = 0; r < R; r++) {
            uint q = sb + uint(r) * 32u;
            hi[r] = stream[q];
            lo[r] = stream[q + 32u * R];
            nw0[r] = stream[q + 64u * R];
            nw1[r] = stream[q + 96u * R];
            cnt[r] = 64;
            wi[r] = NEXT + 2;
        }
    }

    // Before a group of GS = 32 / LB codes (<= GS * LB bits).
    void refill(device const uint* stream) {
        for (int r = 0; r < R; r++) {
            if (cnt[r] < (32 / LB) * LB) {
                hi[r] |= nw0[r] >> uint(cnt[r]);
                lo[r] |= cnt[r] == 0 ? 0u : nw0[r] << uint(32 - cnt[r]);
                cnt[r] += 32;
                uint nx = stream[sb + uint(wi[r]) * (32u * R) + uint(r) * 32u];
                nw0[r] = nw1[r];
                nw1[r] = nx;
                wi[r]++;
            }
        }
    }

    // Next LUT entry of stream r (len in bits 0..7).
    uint next(threadgroup const uint* lut, int r) {
        uint en = lut[hi[r] >> (32 - LB)];
        uint s = en & 31u;
        hi[r] = (hi[r] << s) | (lo[r] >> (32u - s));
        lo[r] <<= s;
        return en;
    }
};

#define GEMV_IDS                                                                                     \
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                \
        uint sgi [[simdgroup_index_in_threadgroup]], uint gid [[threadgroup_position_in_grid]],       \
        uint ngroups [[threadgroups_per_grid]]

// y = W x (+ bias), BF16 Huffman weights.
kernel void hgemv(device const uint* stream [[buffer(0)]], device const uint* off [[buffer(1)]],
                  device const uint2* lo2 [[buffer(2)]], device const uint* lutw [[buffer(3)]],
                  device const uint4* x8 [[buffer(4)]], device uint* yw [[buffer(5)]],
                  device const uint* bias [[buffer(6)]], constant Params& p [[buffer(8)]],
                  threadgroup uint4* xs [[threadgroup(0)]], GEMV_IDS) {
    constexpr int LB = 8, GS = 4;
    threadgroup uint lut[1 << LB];
    load_lut<LB, false>(lutw, lut, tid);
    stage_x(p, x8, xs, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int K = p.K, nu = K >> 8;
    const int wstep = int(ngroups) * WPB;
    for (int w = int(gid) * WPB + int(sgi); w < p.S; w += wstep) {
        int g0, g1;
        slice_of(p, w, g0, g1);
        const int total = (g1 - g0) * nu;
        Streams<LB> st;
        st.init(stream, off[w] + lane);
        // Low bytes one iteration ahead; cursor (prow, pu) = next chunk to load.
        uint prow = uint(g0) * R * uint(K), pu = 0u;
        uint2 lb[R];
        for (int r = 0; r < R; r++)
            if (total > 0) lb[r] = lo2[(prow + uint(r) * uint(K) + lane * 8u) >> 3];
        if (++pu == uint(nu)) { pu = 0u; prow += R * uint(K); }
        float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        int u = 0, row0 = g0 * R;
        for (int it = 0; it < total; it++) {
            uint2 cl[R];
            for (int r = 0; r < R; r++) {
                cl[r] = lb[r];
                if (it + 1 < total) lb[r] = lo2[(prow + uint(r) * uint(K) + pu * 256u + lane * 8u) >> 3];
            }
            if (++pu == uint(nu)) { pu = 0u; prow += R * uint(K); }
            float xv[8];
            load_x8(xs, lane + 32u * uint(u), xv);
            for (int e = 0; e < 8; e += GS) {
                st.refill(stream);
                uint used[R] = {0u, 0u, 0u, 0u};
                for (int h = 0; h < GS; h++) {
                    const int ee = e + h;
                    for (int r = 0; r < R; r++) {
                        uint en = st.next(lut, r);
                        used[r] += en;
                        // f32 bits of bf16 sym:lo_byte.
                        uint lwd = ee < 4 ? cl[r].x : cl[r].y;
                        float wv = as_type<float>((en & 0xff000000u) | (extract_bits(lwd, uint(ee & 3) * 8u, 8u) << 16));
                        acc[r] = fma(wv, xv[ee], acc[r]);
                    }
                }
                for (int r = 0; r < R; r++) st.cnt[r] -= int(used[r] & 0xffu);
            }
            if (++u == nu) {
                u = 0;
                store_rows(p, acc, yw, bias, row0, lane);
                row0 += R;
            }
        }
    }
}

// Plain BF16 GEMV with hgemv's slices and summation order. W (bf16) in buffer 2.
kernel void pgemv(device const uint2* w2 [[buffer(2)]], device const uint4* x8 [[buffer(4)]],
                  device uint* yw [[buffer(5)]], device const uint* bias [[buffer(6)]],
                  constant Params& p [[buffer(8)]], threadgroup uint4* xs [[threadgroup(0)]], GEMV_IDS) {
    stage_x(p, x8, xs, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int K = p.K, nu = K >> 8;
    const int wstep = int(ngroups) * WPB;
    for (int w = int(gid) * WPB + int(sgi); w < p.S; w += wstep) {
        int g0, g1;
        slice_of(p, w, g0, g1);
        const int total = (g1 - g0) * nu;
        float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int it = 0; it < total; it++) {
            const int gi = it / nu, u = it - gi * nu;
            float xv[8];
            load_x8(xs, lane + 32u * uint(u), xv);
            for (int r = 0; r < R; r++) {
                uint base = ((uint((g0 + gi) * R + r) * uint(K) + (lane + 32u * uint(u)) * 8u) * 2u) >> 3;
                uint2 a = w2[base], b = w2[base + 1u];
                uint q[4] = {a.x, a.y, b.x, b.y};
                for (int e = 0; e < 8; e++) {
                    float wv = as_type<float>((e & 1) != 0 ? q[e >> 1] & 0xffff0000u : q[e >> 1] << 16);
                    acc[r] = fma(wv, xv[e], acc[r]);
                }
            }
            if (u == nu - 1) store_rows(p, acc, yw, bias, (g0 + gi) * R, lane);
        }
    }
}

// 8-bit Huffman GEMV (LB = 8, 10 or 12): y = row_scale * (val_lut[W] x), out per p.mode.
template <int LB>
kernel void hgemv8(device const uint* stream [[buffer(0)]], device const uint* off [[buffer(1)]],
                   device const uint* lutw [[buffer(3)]], device const uint4* x8 [[buffer(4)]],
                   device uint* yw [[buffer(5)]], device const float* val_lutg [[buffer(6)]],
                   device const float* row_scale [[buffer(7)]], constant Params& p [[buffer(8)]],
                   threadgroup uint4* xs [[threadgroup(0)]], GEMV_IDS) {
    constexpr int GS = 32 / LB;
    threadgroup uint lut[1 << LB];
    threadgroup float val_lut[256];
    load_lut<LB, true>(lutw, lut, tid);
    for (uint i = tid; i < 256u; i += NT) val_lut[i] = val_lutg[i];
    stage_x(p, x8, xs, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nu = p.K >> 8;
    const int wstep = int(ngroups) * WPB;
    for (int w = int(gid) * WPB + int(sgi); w < p.S; w += wstep) {
        int g0, g1;
        slice_of(p, w, g0, g1);
        const int total = (g1 - g0) * nu;
        Streams<LB> st;
        st.init(stream, off[w] + lane);
        float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        int u = 0, row0 = g0 * R;
        for (int it = 0; it < total; it++) {
            float xv[8];
            load_x8(xs, lane + 32u * uint(u), xv);
            for (int e = 0; e < 8; e += GS) {
                st.refill(stream);
                uint used[R] = {0u, 0u, 0u, 0u};
                for (int h = 0; h < GS; h++) {
                    if (e + h >= 8) break;  // GS = 3 (LB = 10): groups of 3, 3, 2
                    for (int r = 0; r < R; r++) {
                        uint en = st.next(lut, r);
                        used[r] += en;
                        acc[r] = fma(val_lut[en >> 8], xv[e + h], acc[r]);
                    }
                }
                for (int r = 0; r < R; r++) st.cnt[r] -= int(used[r] & 0xffu);
            }
            if (++u == nu) {
                u = 0;
                store_rows_mode(p, acc, yw, row_scale, row0, lane);
                row0 += R;
            }
        }
    }
}

template [[host_name("hgemv8_lb8")]] kernel void hgemv8<8>(
    device const uint*, device const uint*, device const uint*, device const uint4*, device uint*,
    device const float*, device const float*, constant Params&, threadgroup uint4*, uint, uint, uint, uint, uint);
template [[host_name("hgemv8_lb10")]] kernel void hgemv8<10>(
    device const uint*, device const uint*, device const uint*, device const uint4*, device uint*,
    device const float*, device const float*, constant Params&, threadgroup uint4*, uint, uint, uint, uint, uint);
template [[host_name("hgemv8_lb12")]] kernel void hgemv8<12>(
    device const uint*, device const uint*, device const uint*, device const uint4*, device uint*,
    device const float*, device const float*, constant Params&, threadgroup uint4*, uint, uint, uint, uint, uint);

// Plain 8-bit GEMV with hgemv8's order. W (bytes) in buffer 2.
kernel void pgemv8(device const uint2* w2 [[buffer(2)]], device const uint4* x8 [[buffer(4)]],
                   device uint* yw [[buffer(5)]], device const float* val_lutg [[buffer(6)]],
                   device const float* row_scale [[buffer(7)]], constant Params& p [[buffer(8)]],
                   threadgroup uint4* xs [[threadgroup(0)]], GEMV_IDS) {
    threadgroup float val_lut[256];
    for (uint i = tid; i < 256u; i += NT) val_lut[i] = val_lutg[i];
    stage_x(p, x8, xs, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int K = p.K, nu = K >> 8;
    const int wstep = int(ngroups) * WPB;
    for (int w = int(gid) * WPB + int(sgi); w < p.S; w += wstep) {
        int g0, g1;
        slice_of(p, w, g0, g1);
        const int total = (g1 - g0) * nu;
        float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int it = 0; it < total; it++) {
            const int gi = it / nu, u = it - gi * nu;
            float xv[8];
            load_x8(xs, lane + 32u * uint(u), xv);
            for (int r = 0; r < R; r++) {
                uint2 cw = w2[(uint((g0 + gi) * R + r) * uint(K) + (lane + 32u * uint(u)) * 8u) >> 3];
                for (int e = 0; e < 8; e++) {
                    uint sym = extract_bits(e < 4 ? cw.x : cw.y, uint(e & 3) * 8u, 8u);
                    acc[r] = fma(val_lut[sym], xv[e], acc[r]);
                }
            }
            if (u == nu - 1) store_rows_mode(p, acc, yw, row_scale, (g0 + gi) * R, lane);
        }
    }
}

// Whole BF16 matrix (n * k) to out.
kernel void dequant(device const uint* stream [[buffer(0)]], device const uint* off [[buffer(1)]],
                    device const uint2* lo2 [[buffer(2)]], device const uint* lutw [[buffer(3)]],
                    device uint* yw [[buffer(5)]], constant Params& p [[buffer(8)]], GEMV_IDS) {
    constexpr int LB = 8, GS = 4;
    threadgroup uint lut[1 << LB];
    load_lut<LB, false>(lutw, lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int K = p.K, nu = K >> 8;
    const int wstep = int(ngroups) * WPB;
    for (int w = int(gid) * WPB + int(sgi); w < p.S; w += wstep) {
        int g0, g1;
        slice_of(p, w, g0, g1);
        const int total = (g1 - g0) * nu;
        Streams<LB> st;
        st.init(stream, off[w] + lane);
        uint prow = uint(g0) * R * uint(K), pu = 0u;
        uint2 lb[R];
        for (int r = 0; r < R; r++)
            if (total > 0) lb[r] = lo2[(prow + uint(r) * uint(K) + lane * 8u) >> 3];
        if (++pu == uint(nu)) { pu = 0u; prow += R * uint(K); }
        int u = 0, row0 = g0 * R;
        for (int it = 0; it < total; it++) {
            uint2 cl[R];
            for (int r = 0; r < R; r++) {
                cl[r] = lb[r];
                if (it + 1 < total) lb[r] = lo2[(prow + uint(r) * uint(K) + pu * 256u + lane * 8u) >> 3];
            }
            if (++pu == uint(nu)) { pu = 0u; prow += R * uint(K); }
            uint packed[R][4];
            for (int e = 0; e < 8; e += GS) {
                st.refill(stream);
                uint used[R] = {0u, 0u, 0u, 0u};
                for (int h = 0; h < GS; h++) {
                    const int ee = e + h;
                    for (int r = 0; r < R; r++) {
                        uint en = st.next(lut, r);
                        used[r] += en;
                        uint lwd = ee < 4 ? cl[r].x : cl[r].y;
                        uint v = ((en >> 16) & 0xff00u) | extract_bits(lwd, uint(ee & 3) * 8u, 8u);
                        if ((ee & 1) == 0) packed[r][ee >> 1] = v; else packed[r][ee >> 1] |= v << 16;
                    }
                }
                for (int r = 0; r < R; r++) st.cnt[r] -= int(used[r] & 0xffu);
            }
            const uint col = (lane + 32u * uint(u)) * 8u;
            for (int r = 0; r < R; r++) {
                uint o = (uint(row0 + r) * uint(K) + col) >> 1;
                yw[o] = packed[r][0]; yw[o + 1u] = packed[r][1]; yw[o + 2u] = packed[r][2]; yw[o + 3u] = packed[r][3];
            }
            if (++u == nu) { u = 0; row0 += R; }
        }
    }
}

// Rows ids (u32, buffer 6) to out (num_ids * k bf16), one simdgroup per id, x scale if has_scale.
kernel void gather(device const uint* stream [[buffer(0)]], device const uint* off [[buffer(1)]],
                   device const uint2* lo2 [[buffer(2)]], device const uint* lutw [[buffer(3)]],
                   device uint* yw [[buffer(5)]], device const uint* ids [[buffer(6)]],
                   constant Params& p [[buffer(8)]], GEMV_IDS) {
    constexpr int LB = 8, GS = 4;
    threadgroup uint lut[1 << LB];
    load_lut<LB, false>(lutw, lut, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int warp = int(gid) * WPB + int(sgi);
    if (warp >= p.num_ids) return;
    const int t = int(ids[warp]);
    if (t < 0 || t >= p.N) return;
    const int K = p.K, nu = K >> 8;
    const long G = p.N / R;
    const int g = t / R, r = t % R;
    const int s = int((long(g + 1) * p.S - 1) / G);
    const int g0 = int(long(s) * G / p.S);
    const uint sb = off[s] + uint(r) * 32u + lane;
    uint h = stream[sb], l = stream[sb + 32u * R], n0 = stream[sb + 64u * R], n1 = stream[sb + 96u * R];
    int c = 64, wix = NEXT + 2;
    const int skip = (g - g0) * nu;
    for (int it = 0; it < skip + nu; it++) {
        const int uu = it - skip;
        uint2 cl = uu >= 0 ? lo2[(uint(t) * uint(K) + uint(uu) * 256u + lane * 8u) >> 3] : uint2(0u);
        uint packed[4];
        for (int e = 0; e < 8; e += GS) {
            if (c < GS * LB) {
                h |= n0 >> uint(c);
                l |= c == 0 ? 0u : n0 << uint(32 - c);
                c += 32;
                uint nx = stream[sb + uint(wix) * (32u * R)];
                n0 = n1;
                n1 = nx;
                wix++;
            }
            uint used = 0u;
            for (int hh = 0; hh < GS; hh++) {
                uint en = lut[h >> (32 - LB)];
                uint sh = en & 31u;
                h = (h << sh) | (l >> (32u - sh));
                l <<= sh;
                used += en;
                const int ee = e + hh;
                uint lwd = ee < 4 ? cl.x : cl.y;
                uint v = ((en >> 16) & 0xff00u) | extract_bits(lwd, uint(ee & 3) * 8u, 8u);
                if ((ee & 1) == 0) packed[ee >> 1] = v; else packed[ee >> 1] |= v << 16;
            }
            c -= int(used & 0xffu);
        }
        if (uu >= 0) {
            if (p.has_scale != 0) {
                for (int i = 0; i < 4; i++) {
                    uint a = f2bf(bf2f(packed[i] & 0xffffu) * p.scale);
                    uint b = f2bf(bf2f(packed[i] >> 16) * p.scale);
                    packed[i] = a | (b << 16);
                }
            }
            uint o = (uint(warp) * uint(K) + (lane + 32u * uint(uu)) * 8u) >> 1;
            yw[o] = packed[0]; yw[o + 1u] = packed[1]; yw[o + 2u] = packed[2]; yw[o + 3u] = packed[3];
        }
    }
}
