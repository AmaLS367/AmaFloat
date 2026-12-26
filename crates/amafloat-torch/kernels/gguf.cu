// GPU decoders of amafloat-core's blockcodec (GGUF TQ1_0, Q2_K, Q3_K) and shared_dict.
//
// One thread decodes one stream of STREAM_BLOCKS native blocks into the bytes the blocks had
// in the file. `first` / `count` select a window of streams; `out` holds that window only.
// `tables` is Tables::words: (offset, bits) per table, the offset of the binomials, the data.
// Mirrors Tables::decode_streams.

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

#define STREAM_BLOCKS 16
#define N_TABLES 18
#define G 64

struct Bits {
    const u32* next;
    u64 buf;
    u32 cnt;
    // A word is loaded only when its bits are needed: never past the stream's own words.
    __device__ __forceinline__ u32 peek(u32 bits) {
        if (cnt < bits) {
            buf |= (u64)__ldg(next++) << cnt;
            cnt += 32;
        }
        return (u32)(buf & ((1ull << bits) - 1));
    }
    __device__ __forceinline__ void skip(u32 bits) {
        buf >>= bits;
        cnt -= bits;
    }
    __device__ __forceinline__ u32 get(u32 bits) {
        const u32 v = peek(bits);
        skip(bits);
        return v;
    }
    __device__ __forceinline__ u64 get64(u32 bits) {
        if (bits <= 32) return get(bits);
        const u64 lo = get(32);
        return lo | (u64)get(bits - 32) << 32;
    }
};

// Codes are at most 15 bits; the one padding word of a tensor covers the look-ahead.
__device__ __forceinline__ u32 symbol(Bits& r, const u32* tables, int t) {
    const u32 at = __ldg(tables + 2 * t), bits = __ldg(tables + 2 * t + 1);
    const u32 e = __ldg(tables + at + r.peek(bits));
    r.skip(e & 0xff);
    return e >> 8;
}

__device__ __forceinline__ u64 binom(const u32* b, int n, int k) {
    const u32* p = b + 2 * (n * (G + 1) + k);
    return (u64)__ldg(p) | (u64)__ldg(p + 1) << 32;
}

// TQ1: 48 bytes of 5 trits, then 4 bytes of 4 trits.
struct Trits {
    u8* out;
    u32 q, p;
    int byte;
    __device__ __forceinline__ void put(u32 t) {
        q += t * p;
        p /= 3;
        if (p < (byte < 48 ? 1u : 3u)) {
            out[byte++] = (u8)((q * 256 + 242) / 243);
            q = 0;
            p = 81;
        }
    }
};

__device__ __forceinline__ void tq1_block(Bits& r, const u32* tables, int zeros, u8* out) {
    const u32 scale = symbol(r, tables, 1);
    out[52] = (u8)scale;
    out[53] = (u8)(scale >> 8);
    const u32* c = tables + __ldg(tables + 2 * N_TABLES);
    Trits w = {out, 0, 81, 0};
    int left = zeros;
    for (int part = 0; part < 256 / G; part++) {
        const int z = part + 1 < 256 / G ? (int)symbol(r, tables, 0) : left;
        left -= z;
        const u64 ways = binom(c, G, z);
        u64 rank = r.get64(ways <= 1 ? 0 : 64 - __clzll(ways - 1));
        u64 ones = 0;
        for (int p = G - 1, need = z; need > 0 && p >= 0; p--) {
            const u64 b = binom(c, p, need);
            if (rank >= b) {
                rank -= b;
                need--;
                ones |= 1ull << p;
            }
        }
        u64 signs = r.get64(G - z);
        for (int p = 0; p < G; p++) {
            if (ones >> p & 1) {
                w.put(1);
            } else {
                w.put(2 * (u32)(signs & 1));
                signs >>= 1;
            }
        }
    }
}

__device__ __forceinline__ void q2_block(Bits& r, const u32* tables, int, u8* out) {
    u8 b[84] = {0};
    for (int i = 0; i < 16; i++) b[i] = (u8)symbol(r, tables, 16);
    const u32 scale = symbol(r, tables, 17), dmin = r.get(16);
    b[80] = (u8)scale;
    b[81] = (u8)(scale >> 8);
    b[82] = (u8)dmin;
    b[83] = (u8)(dmin >> 8);
    for (int n = 0; n < 2; n++)
        for (int k = 0; k < 4; k++)
            for (int h = 0; h < 2; h++) {
                const int off = 16 + 32 * n + 16 * h, sh = 2 * k, z = b[8 * n + 2 * k + h] >> 4;
                for (int q = 0; q < 4; q++) {
                    const u32 s = symbol(r, tables, z);
                    for (int i = 0; i < 4; i++) b[off + q * 4 + i] |= (u8)(((s >> (2 * i)) & 3) << sh);
                }
            }
    for (int i = 0; i < 84; i++) out[i] = b[i];
}

__device__ __forceinline__ void q3_block(Bits& r, const u32* tables, int, u8* out) {
    u8 b[110] = {0};
    const u32 scale = symbol(r, tables, 1);
    b[108] = (u8)scale;
    b[109] = (u8)(scale >> 8);
    for (int i = 96; i < 108; i++) b[i] = (u8)r.get(8);
    for (int g = 0; g < 16; g++) {
        const int mask = (g & 1) * 16, low = mask + 32 + (g >> 3) * 32, sh = g & 6;
        for (int q = 0; q < 4; q++) {
            const u32 s = symbol(r, tables, 0);
            for (int i = 0; i < 4; i++) {
                const u32 v = (s >> (3 * i)) & 7;
                const int j = q * 4 + i;
                b[low + j] |= (u8)((v & 3) << sh);
                b[mask + j] |= (u8)((v >> 2) << (g >> 1));
            }
        }
    }
    for (int i = 0; i < 110; i++) out[i] = b[i];
}

#define BLOCK_DECODER(name, bytes, block)                                                       \
    extern "C" __global__ void name(const u32* __restrict__ tables, const u32* __restrict__ words, \
                                    const u32* __restrict__ offsets, u8* __restrict__ out,      \
                                    int n_blocks, int zeros, int first, int count) {            \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                                    \
        if (i >= count) return;                                                                 \
        const int s = first + i;                                                                \
        const int blocks = min(n_blocks - s * STREAM_BLOCKS, STREAM_BLOCKS);                    \
        Bits r = {words + __ldg(offsets + s), 0, 0};                                            \
        u8* o = out + (size_t)i * STREAM_BLOCKS * bytes;                                        \
        for (int b = 0; b < blocks; b++) block(r, tables, zeros, o + b * bytes);                \
    }

BLOCK_DECODER(tq1_decode, 54, tq1_block)
BLOCK_DECODER(q2k_decode, 84, q2_block)
BLOCK_DECODER(q3k_decode, 110, q3_block)

// shared_dict: one F32 per thread from its fixed-width index.
extern "C" __global__ void dict_decode(const u32* __restrict__ dict, const u32* __restrict__ words,
                                       u32* __restrict__ out, long long n, int width) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64 bit = (u64)i * width;
    const u32 sh = bit & 31;
    u64 x = __ldg(words + (bit >> 5)) >> sh;
    if (sh + width > 32) x |= (u64)__ldg(words + (bit >> 5) + 1) << (32 - sh);
    out[i] = __ldg(dict + (u32)(x & ((1ull << width) - 1)));
}

// .amaf BF16 blocks: the high byte from its MSB-first 12-bit Huffman stream and the low
// byte either raw (`lo`) or coded by the high byte (lohi, when `tables` is set). One thread
// per block of `block` values. Mirrors codec::decode_bf16 and LoHi::decode.
#define TOP_BITS 5
#define RAW_BITS 3

extern "C" __global__ void lohi_decode(const unsigned short* __restrict__ hi_lut, const u32* __restrict__ hi_off,
                                       const u32* __restrict__ hi_stream, const u8* __restrict__ lo,
                                       const u32* __restrict__ tables, const u32* __restrict__ lo_off,
                                       const u32* __restrict__ lo_stream, const u32* __restrict__ raw,
                                       unsigned short* __restrict__ out, long long n, int block) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long first = b * block;
    if (first >= n) return;
    const long long last = min(n, first + block);
    const u32* h = hi_stream + __ldg(hi_off + b);
    u64 hbuf = 0;  // left-aligned
    u32 hcnt = 0;
    Bits low = {tables ? lo_stream + __ldg(lo_off + b) : 0, 0, 0};
    u64 rawbit = (u64)first * RAW_BITS;
    for (long long i = first; i < last; i++) {
        if (hcnt < 12) {
            hbuf |= (u64)__ldg(h++) << (32 - hcnt);
            hcnt += 32;
        }
        const u32 e = __ldg(hi_lut + (u32)(hbuf >> 52));
        hbuf <<= e >> 8;
        hcnt -= e >> 8;
        const u32 hi = e & 0xff;
        u32 v;
        if (!tables) {
            v = __ldg(lo + i);
        } else {
            const u32 at = __ldg(tables + hi);
            u32 top;
            if (at == 0) {
                top = low.get(TOP_BITS);
            } else {
                const u32 c = low.peek(8);
                const u32 t = (__ldg(tables + at + c / 2) >> (16 * (c & 1))) & 0xffff;
                low.skip(t & 0xff);
                top = t >> 8;
            }
            const u32 sh = rawbit & 31;
            u32 r = __ldg(raw + (rawbit >> 5)) >> sh;
            if (sh + RAW_BITS > 32) r |= __ldg(raw + (rawbit >> 5) + 1) << (32 - sh);
            rawbit += RAW_BITS;
            v = top << RAW_BITS | (r & ((1u << RAW_BITS) - 1));
        }
        out[i] = (unsigned short)(hi << 8 | v);
    }
}

#include "formula.cuh"
