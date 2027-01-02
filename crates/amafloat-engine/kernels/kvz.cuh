// KVZ: lossless compressed bf16 KV cache (fixed stride, random access).
//
// A cache of one layer (nkv heads x maxt positions, rows of hd bf16, hd % 16 == 0) is three
// planes in one buffer:
//   sm   [nkv][maxt][hd]     u8   mantissa << 1 | sign of every value
//   nib  [nkv][maxt][hd / 8] u32  4-bit exponent codes of 8 values: value k at bit
//                                 16 (k & 1) + 4 (k >> 1) (pairs land in 16-bit lanes)
//   meta [nkv][maxt]         u64  row header
// code c < 15: exponent = H - c (H = window top in meta bits 0..7, often emax, or lowered past
// up to three high outliers); c == 15: escape.
// meta bits 0..7 H, 8..55 up to three escapes (position 8 bits | exponent 8 bits << 8),
// bit 63 clear. A row with more than three escapes is stored raw in the overflow pool
// (g_kvz_pool, uint4 units, bump-allocated by g_kvz_cnt): meta = 1 << 63 | index << 8.
// The pool never wraps: when full, g_kvz_err is set (the host reports it; never silent loss).
// Size per row: 1.5 hd + 8 bytes (hd 128: 0.78x of bf16, 64: 0.81x, 256: 0.77x).
#pragma once

// Ring caches: a layer with an attention window can have fewer rows than the context (op.N); the
// row of position p is p % n (both plain and KVZ caches).
// ring_base(j0, n) once, then ring_row(j, base, n) for the positions j0 <= j < j0 + n.
static __device__ __forceinline__ int ring_base(int j0, int n) { return j0 - j0 % n; }
static __device__ __forceinline__ int ring_row(int j, int base, int n) {
    j -= base;
    return j >= n ? j - n : j;
}

__device__ uint4* g_kvz_pool;
__device__ unsigned g_kvz_cap;  // uint4 units
__device__ unsigned g_kvz_cnt;
__device__ unsigned g_kvz_err;
__device__ int g_kvz;           // nonzero: caches are KVZ

// The megakernel has KVZ builds of its own (-DKVZ: caches always KVZ); the BF16 builds carry
// no KVZ code (it costs their decode loop registers). Other modules test g_kvz.
#ifdef KVZ
#define KVZ_ON true
#else
#define KVZ_ON false
#endif

struct Kvz {
    unsigned char* sm;
    unsigned char* nib;
    unsigned long long* meta;
    int hd;
};

__device__ __forceinline__ Kvz kvz_at(const void* base, int nkv, int maxt, int hd) {
    const size_t n = (size_t)nkv * maxt;
    Kvz z;
    z.sm = (unsigned char*)const_cast<void*>(base);
    z.nib = z.sm + n * hd;
    z.meta = (unsigned long long*)(z.nib + n * (hd / 2));
    z.hd = hd;
    return z;
}

// Rows wider than 256 values (Gemma 4 global layers: head_dim 512) are stored as hd / 256
// sub-rows of 256 (escape positions are 8 bits): row r = kh * maxt + j of such a cache is
// sub-rows r * (hd / 256) ...; kvz_sub gives the sub-row of dim d, at dim d % z.hd in it.
__device__ __forceinline__ Kvz kvz_cache(const void* base, int nkv, int maxt, int hd) {
    const int sub = hd > 256 ? hd / 256 : 1;
    return kvz_at(base, nkv * sub, maxt, hd / sub);
}

__device__ __forceinline__ size_t kvz_sub(const Kvz& z, size_t r, int hd, int d) { return r * (size_t)(hd / z.hd) + d / z.hd; }

__device__ __forceinline__ unsigned kvz_code(unsigned nb, int k) { return nb >> (16 * (k & 1) + 4 * (k >> 1)) & 15u; }

// Slow path (a code 15 among the eight): every value from scratch.
__device__ __noinline__ uint4 kvz_slow(uint2 s, unsigned nb, unsigned long long m, int d0) {
    unsigned w[4] = {0, 0, 0, 0};
    for (int k = 0; k < 8; k++) {
        const unsigned b = ((k < 4 ? s.x : s.y) >> (8 * (k & 3))) & 0xffu, c = kvz_code(nb, k);
        unsigned e = ((unsigned)m - c) & 0xffu;
        if (c == 15u) {
            // Unused slots read as position 0: slot 0 last, it holds a real escape at position 0.
            for (int q = 2; q >= 0; q--) {
                const unsigned sl = (unsigned)(m >> (8 + 16 * q)) & 0xffffu;
                if ((sl & 0xffu) == (unsigned)(d0 + k)) e = sl >> 8;
            }
        }
        w[k >> 1] |= ((b & 1u) << 15 | e << 7 | b >> 1) << (16 * (k & 1));
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Raw words of eight values (kvz_fetch), decoded by kvz_unpack: split so that a loop can
// have the next key's loads in flight while it decodes this one.
struct KvzRaw {
    unsigned long long m;
    uint2 s;
    unsigned nb;
};

__device__ __forceinline__ KvzRaw kvz_fetch(const Kvz& z, size_t row, int d0) {
    KvzRaw r;
    r.m = __ldcg(z.meta + row);
    r.s = __ldcg(reinterpret_cast<const uint2*>(z.sm + row * z.hd + d0));
    r.nb = __ldcg(reinterpret_cast<const unsigned*>(z.nib + row * (z.hd / 2) + (d0 >> 1)));
    return r;
}

__device__ __forceinline__ uint4 kvz_unpack(const KvzRaw& r, int d0) {
    const unsigned long long m = r.m;
    const unsigned nb = r.nb;
    if (m >> 63) return __ldcg(g_kvz_pool + ((m >> 8) & 0xffffffffull) + (d0 >> 3));
    if (nb & nb >> 1 & nb >> 2 & nb >> 3 & 0x11111111u) return kvz_slow(r.s, nb, m, d0);
    // Two values per word, one per 16-bit lane: w = e << 8 | mantissa << 1 | sign, then
    // rotate each lane right by one. No code is 15, so emax - code never borrows.
    const unsigned em = ((unsigned)m & 0xffu) * 0x10001u;
    unsigned w[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned x = __byte_perm(i < 2 ? r.s.x : r.s.y, 0, (i & 1) ? 0x4342u : 0x4140u);
        const unsigned v = (em - (nb >> (4 * i) & 0x000f000fu)) << 8 | x;
        w[i] = (v >> 1 & 0x7fff7fffu) | (v << 15 & 0x80008000u);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// One value d of row `row`, as bf16 bits.
__device__ __forceinline__ unsigned kvz_load1(const Kvz& z, size_t row, int d) {
    const unsigned long long m = __ldcg(z.meta + row);
    if (m >> 63) return reinterpret_cast<const unsigned short*>(g_kvz_pool + ((m >> 8) & 0xffffffffull))[d];
    const unsigned b = __ldcg(z.sm + row * z.hd + d);
    const unsigned nb = __ldcg(reinterpret_cast<const unsigned*>(z.nib + row * (z.hd / 2)) + (d >> 3));
    const unsigned c = kvz_code(nb, d & 7);
    unsigned e = ((unsigned)m - c) & 0xffu;
    if (c == 15u) {
        for (int q = 2; q >= 0; q--) {  // as kvz_slow
            const unsigned sl = (unsigned)(m >> (8 + 16 * q)) & 0xffffu;
            if ((sl & 0xffu) == (unsigned)d) e = sl >> 8;
        }
    }
    return (b & 1u) << 15 | e << 7 | b >> 1;
}

// Eight values d0 .. d0 + 7 (d0 % 8 == 0) of row `row` (= kh * maxt + j) as packed bf16.
__device__ __forceinline__ uint4 kvz_load8(const Kvz& z, size_t row, int d0) { return kvz_unpack(kvz_fetch(z, row, d0), d0); }

// Store row `row` from a whole block: thread t < hd holds value v (bf16 bits), the others
// pass anything. Every thread must call (block-wide barriers). Ends with __syncthreads().
__device__ void kvz_store(const Kvz& z, size_t row, bf16 v) {
    __shared__ unsigned sh[32];
    __shared__ unsigned long long smeta;
    const int t = threadIdx.x, hd = z.hd, lane = t & 31, w = t >> 5, nw = (blockDim.x + 31) >> 5;
    const bool on = t < hd;
    const unsigned u = v, e = on ? (u >> 7) & 0xffu : 0u;
    // emax: max over the row.
    unsigned em = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) em = max(em, __shfl_xor_sync(0xffffffffu, em, o));
    __syncthreads();  // sh is free (an earlier call may still read it)
    if (lane == 0) sh[w] = em;
    __syncthreads();
    unsigned emax = 0;
    for (int k = 0; k < nw; k++) emax = max(emax, sh[k]);
    unsigned c = emax - e;
    bool esc = on && c > 14u;
    unsigned bal = __ballot_sync(0xffffffffu, esc);
    __syncthreads();  // everyone has read emax
    if (lane == 0) sh[w] = __popc(bal);
    __syncthreads();
    unsigned before = 0, total = 0;
    for (int k = 0; k < nw; k++) {
        const unsigned n = sh[k];
        if (k < w) before += n;
        total += n;
    }
    if (total > 3) {
        // Fallback: lower window top H past up to 3 high-exponent outliers to fit <= 3 escapes.
        unsigned cur = emax;
        for (int iter = 0; iter < 3 && cur > 0u; iter++) {
            unsigned ce = (on && e < cur) ? e : 0u;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ce = max(ce, __shfl_xor_sync(0xffffffffu, ce, o));
            __syncthreads();
            if (lane == 0) sh[w] = ce;
            __syncthreads();
            unsigned cand = 0u;
            for (int k = 0; k < nw; k++) cand = max(cand, sh[k]);
            const bool hi = on && e > cand;
            const bool es = hi || (on && (cand - e) > 14u);
            const unsigned ba = __ballot_sync(0xffffffffu, hi);
            const unsigned bt = __ballot_sync(0xffffffffu, es);
            __syncthreads();
            if (lane == 0) sh[w] = __popc(ba) | (__popc(bt) << 16);
            __syncthreads();
            unsigned above = 0u, tot = 0u;
            for (int k = 0; k < nw; k++) {
                const unsigned v = sh[k];
                above += v & 0xffffu;
                tot += v >> 16;
            }
            if (tot <= 3u) {
                emax = cand;
                esc = es;
                c = esc ? 15u : (emax - e);
                bal = bt;
                total = tot;
                __syncthreads();
                if (lane == 0) sh[w] = __popc(bal);
                __syncthreads();
                before = 0u;
                for (int k = 0; k < w; k++) before += sh[k];
                break;
            }
            if (above >= 3u) break;
            cur = cand;
        }
    }
    const unsigned rank = before + __popc(bal & ((1u << lane) - 1u));
    if (total > 3) {
        __syncthreads();  // everyone has read the counts
        if (t == 0) {
            const unsigned need = (unsigned)hd / 8u;
            unsigned idx = atomicAdd(&g_kvz_cnt, need);
            if (idx + need > g_kvz_cap) { atomicExch(&g_kvz_err, 1u); idx = 0xffffffffu; }
            sh[0] = idx;
        }
        __syncthreads();
        const unsigned idx = sh[0];
        if (idx != 0xffffffffu) {
            if (on) reinterpret_cast<bf16*>(g_kvz_pool + idx)[t] = (bf16)u;
            __threadfence();
            if (t == 0) z.meta[row] = 1ull << 63 | (unsigned long long)idx << 8;
        }
        __syncthreads();
        return;
    }
    if (on) {  // whole warps (hd % 32 == 0)
        z.sm[row * hd + t] = (unsigned char)((u & 0x7fu) << 1 | u >> 15);
        const int k = t & 7;
        unsigned nb = (esc ? 15u : c) << (16 * (k & 1) + 4 * (k >> 1));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) nb |= __shfl_xor_sync(0xffffffffu, nb, o);
        if (k == 0) reinterpret_cast<unsigned*>(z.nib + row * (hd / 2))[t >> 3] = nb;
    }
    // meta: emax and the escapes in rank order (unused slots: zero).
    unsigned long long part = esc ? (unsigned long long)((unsigned)t | e << 8) << (8 + 16 * rank) : 0ull;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) part |= __shfl_xor_sync(0xffffffffu, part, o);
    if (t == 0) smeta = 0ull;
    __syncthreads();
    if (lane == 0 && part) atomicOr(&smeta, part);
    __syncthreads();
    if (t == 0) z.meta[row] = smeta | emax;
    __syncthreads();
}
