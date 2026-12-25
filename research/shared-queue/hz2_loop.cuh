// Copied verbatim from crates/amafloat-engine/kernels/mega.cu (the HZ2 decode loop), for the A/B.
#pragma once
#define HZ2
#define HR 4
#define HGS 4
#define HNEXT 1
struct HzStream {
    unsigned hi, lo, n0, n1, wi;
    int cnt;
};

// Stream word loads with an L2 prefetch-size hint (sm_75+): an L2 miss fetches the whole
// 128 B line from DRAM instead of one 32 B sector (lanes reach a row at different times).
// T4 (ECC GDDR6): DRAM reads per token -5 %, decode +2 %; RTX 3050 +0.5 %. HZ_L2B=0 disables.
// (256 needs sm_80.)
#if !defined(HZ_L2B) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define HZ_L2B 128
#endif
#if defined(HZ_L2B) && HZ_L2B > 0
#define HZ_STR2(x) #x
#define HZ_STR(x) HZ_STR2(x)
__device__ __forceinline__ unsigned ldg_s(const unsigned* p) {
    unsigned v;
    asm("ld.global.nc.L2::" HZ_STR(HZ_L2B) "B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
#else
#define ldg_s __ldg
#endif

__device__ __forceinline__ void hz_init(HzStream& s, const unsigned* col) {
    s.hi = __ldg(col);
    s.lo = __ldg(col + 32 * HR);
    s.n0 = __ldg(col + 64 * HR);
    s.n1 = HNEXT > 1 ? __ldg(col + 96 * HR) : 0;
    s.wi = 2 + HNEXT;
    s.cnt = 64;
}

#ifdef HZ2
// v2: wi = absolute word index of the next load; row r odd = backward (step -32, bit-reversed).
template <int RR>
__device__ __forceinline__ void hz2_init(HzStream& s, const unsigned* stream, unsigned i0) {
    constexpr int st = (RR & 1) ? -32 : 32;
    unsigned a = ldg_s(stream + i0), b = ldg_s(stream + i0 + st), c = ldg_s(stream + i0 + 2 * st);
    // Backward streams stay as stored: hz_half reads them LSB-first.
    s.hi = a;
    s.lo = b;
    s.n0 = c;
    s.n1 = 0;
    s.wi = i0 + 3 * st;
    s.cnt = 64;
}
// First word index of stream r of this lane in slice s (packed offset, heights and
// rotations: H0 | rot0 << 16 | (H1 - H0) << 22 | rot1 << 27). Pair p is a region of 32
// columns, H_p rows; returns H0 | H1 << 16.
__device__ __forceinline__ unsigned hz2_start(const unsigned* off, int s, int lane, unsigned (&i0)[HR]) {
    const uint2 m = __ldg(reinterpret_cast<const uint2*>(off) + s);
    const unsigned h0 = m.y & 0xffffu, h1 = h0 + (unsigned)((int)(m.y << 5) >> 27);
    const unsigned p1 = m.x + (h0 << 5);  // pair 1's region
    i0[0] = m.x + lane;
    i0[1] = p1 - 32u + ((lane + (m.y >> 16)) & 31u);  // B: last row of the pair
    i0[2] = p1 + lane;
    i0[3] = p1 + (h1 << 5) - 32u + ((lane + (m.y >> 27)) & 31u);
    return h0 | h1 << 16;
}
#endif

// Two bf16 = (sym:lo) pairs packed as dot8 expects: bytes [lo0, sym0, lo1, sym1].
__device__ __forceinline__ unsigned hz_pair(unsigned lw, unsigned e0, unsigned e1, int p) {
    const unsigned t = __byte_perm(e0, e1, 0x5010);  // byte 1 = sym0, byte 3 = sym1
    return __byte_perm(lw, t, 0x7050 | ((2 * p + 1) << 8) | (2 * p));
}

// f32 of the bf16 (sym of LUT entry en : byte e of lw).
__device__ __forceinline__ float hz_val(unsigned lw, unsigned en, int e) {
    return __uint_as_float(__byte_perm(lw, en, 0x5066 | (e << 8)));
}

// Four codes from each of the HR streams of a lane, interleaved across streams so
// the HR dependency chains overlap, multiplied into f[r] in dot8's order (FIRST:
// elements 0..3 of a chunk, f = x1 w1 first; else elements 4..7). sb = this lane's
// column of stream 0; lw[r] = the four low bytes.
template <bool FIRST>
__device__ __forceinline__ void hz_half(HzStream (&st)[HR], const unsigned* sb, const unsigned short* lut, const unsigned (&lw)[HR],
                                        float4 x, float (&f)[HR]) {
#pragma unroll
    for (int r = 0; r < HR; r++) {
        HzStream& t = st[r];
        if (t.cnt < HGS * 8) {
#ifdef HZ2
            if (r & 1) {
                // Backward stream, read LSB-first: hi = low word (consumed first), lo = high word.
                t.lo |= __funnelshift_l(t.n0, 0u, t.cnt);  // n0 >> (32 - cnt), 0 if cnt == 0
                t.hi |= t.n0 << t.cnt;
            } else {
                t.hi |= t.n0 >> t.cnt;
                t.lo |= __funnelshift_r(0u, t.n0, t.cnt);
            }
#else
            t.hi |= t.n0 >> t.cnt;
            t.lo |= __funnelshift_r(0u, t.n0, t.cnt);  // n0 << (32 - cnt), 0 if cnt == 0
#endif
            t.cnt += 32;
#ifdef HZ2
            t.n0 = ldg_s(sb + t.wi);  // sb = stream base
            t.wi += (r & 1) ? -32 : 32;
#else
            const unsigned nx = __ldg(sb + (t.wi * (32u * HR) + r * 32u));
            if (HNEXT > 1) {
                t.n0 = t.n1;
                t.n1 = nx;
            } else {
                t.n0 = nx;
            }
            t.wi++;
#endif
        }
    }
    // The 4 codes (<= 32 bits) lie in hi: code h's 8-bit window, times 2 (u16 LUT byte
    // offset), is hi rotated left by 9 + the lengths before it, & 0x1fe (rotation: the
    // window may end at bit 32). used = 9 + sum of entries (len | sym << 8: the rotation
    // and & 0xff see only the lengths). hi:lo shifts once, by the group's length.
    unsigned used[HR], e0[HR];
    const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int h = 0; h < 4; h++)
#pragma unroll
        for (int r = 0; r < HR; r++) {
#ifdef HZ2
            // Backward streams (LSB-first): window = hi rotated right by (lengths before - 1),
            // looked up in the bit-reversed-index table at lut + 256; used starts at 31 (= -1).
            const bool rev = r & 1;
            const unsigned o = rev ? (h ? __funnelshift_r(st[r].hi, st[r].hi, used[r]) & 0x1feu : (st[r].hi << 1) & 0x1feu)
                                   : (h ? __funnelshift_l(st[r].hi, st[r].hi, used[r]) & 0x1feu : (st[r].hi >> 23) & 0x1feu);
            const unsigned e = *reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(lut) + (rev ? 512 : 0) + o);
            used[r] = h ? used[r] + e : e + (rev ? 31 : 9);
#else
            const unsigned o = h ? __funnelshift_l(st[r].hi, st[r].hi, used[r]) & 0x1feu : (st[r].hi >> 23) & 0x1feu;
            const unsigned e = *reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(lut) + o);
            used[r] = h ? used[r] + e : e + 9;
#endif
            const float v = hz_val(lw[r], e, h);
            if (!FIRST) f[r] = __fmaf_rn(v, xv[h], f[r]);
            else if (h == 0) e0[r] = e;
            else if (h == 1) f[r] = __fmaf_rn(hz_val(lw[r], e0[r], 0), xv[0], __fmul_rn(v, xv[1]));
            else f[r] = __fmaf_rn(v, xv[h], f[r]);
        }
#pragma unroll
    for (int r = 0; r < HR; r++) {
#ifdef HZ2
        if (r & 1) {
            const unsigned len = (used[r] & 0xff) - 31;  // <= 32
            st[r].hi = __funnelshift_rc(st[r].hi, st[r].lo, len);
            st[r].lo = __funnelshift_rc(st[r].lo, 0u, len);
            st[r].cnt -= len;
            continue;
        }
#endif
        const unsigned len = (used[r] & 0xff) - 9;  // <= 32
        st[r].hi = __funnelshift_lc(st[r].lo, st[r].hi, len);
        st[r].lo = __funnelshift_lc(0u, st[r].lo, len);
        st[r].cnt -= len;
    }
}


