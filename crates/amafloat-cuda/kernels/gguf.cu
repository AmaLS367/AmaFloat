// GPU decoders of amafloat-core's blockcodec (GGUF blocks and scalar weights) and shared_dict.
//
// One thread decodes one stream of native blocks into the bytes the blocks had
// in the file. `first` / `count` select a window of streams; `out` holds that window only.
// `tables` is Tables::words: (offset, bits) per table, the offset of the TQ1 rank transitions, the data.
// Mirrors Tables::decode_streams.

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

#define N_TABLES 19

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
    if (!bits) return r.get(at); // flat field
    const u32 e = __ldg(tables + at + r.peek(bits));
    r.skip(e & 0xff);
    return e >> 8;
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

__device__ __forceinline__ Bits at_bit(const u32* words, int pos) {
    Bits r = {words + pos / 32, 0, 0};
    r.get(pos % 32);
    return r;
}

// One thread per block. The fixed-length pairs allow direct access. The
// first thread in each stream also restores its short chain of FP16 scales.
extern "C" __global__ void tq1_decode(const u32* __restrict__ tables, const u32* __restrict__ words,
                                     const u32* __restrict__ offsets, u8* __restrict__ out,
                                     int n_blocks, int zeros, int first, int count, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * stride) return;
    const int s = first + i / stride, lane = i % stride;
    const int n = min(n_blocks - s * stride, stride);
    if (lane >= n) return;
    const u32* src = words + __ldg(offsets + s);
    const u32* t = tables + __ldg(tables + 2 * N_TABLES);
    const u32 radix = t[0], tail = t[1], pair = t[2] + 2 * tail;
    const int single = 32 - __clz(radix - 1);
    Bits r = at_bit(src, (lane / 2) * pair);
    const u64 heads = r.get64((lane ^ 1) < n ? t[2] : single);
    u32 head = (lane & 1) ? heads / radix : heads % radix;
    if (lane & 1) r = at_bit(src, (lane / 2) * pair + t[2] + tail);
    u8* b = out + (size_t)i * 54;
    Trits w = {b, 0, 81, 0};
    int k = zeros;
    for (int j = 255; j >= 0; j--) {
        const u32 e = __ldg(t + 3 + j * (zeros + 1) + k);
        const u32 split = e & 0xffffff;
        const bool z = head >= split;
        k -= z;
        const u32 shift = (e >> (z ? 28 : 24)) & 15;
        const u32 bits = r.get(shift + !z);
        head = ((head - (z ? split : 0)) << shift) | (bits & ((1u << shift) - 1));
        w.put(z ? 1 : 2 * (bits >> shift));
    }
    if (lane == 0) {
        Bits scales = at_bit(src, (n / 2) * pair + (n & 1) * (single + tail));
        u32 last = 0;
        for (int j = 0; j < n; j++) {
            last += symbol(scales, tables, j == 0);
            b[54 * j + 52] = (u8)last;
            b[54 * j + 53] = (u8)(last >> 8);
        }
    }
}

__device__ __forceinline__ void q2_block(Bits& r, const u32* tables, int, u8* out) {
    u8 b[84] = {0};
    for (int i = 0; i < 16; i++) b[i] = (u8)symbol(r, tables, 16);
    const u32 scale = symbol(r, tables, 17), dmin = symbol(r, tables, 18);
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

__device__ __forceinline__ u8 mask6(u32 pair, int shift) {
    return (u8)((((pair >> 8) & 3) | ((pair >> 10) << 4)) << shift);
}

__device__ __forceinline__ void q3_block(Bits& r, const u32* tables, int, u8* out) {
    u8 b[110] = {0};
    const u32 scale = symbol(r, tables, 1);
    b[108] = (u8)scale;
    b[109] = (u8)(scale >> 8);
    for (int j = 0; j < 8; j++) {
        const u32 pair = symbol(r, tables, 2);
        b[96 + j] = (u8)pair;
        b[104 + j % 4] |= mask6(pair, 2 * (j / 4));
    }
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

// FP16 magnitude in units of 2^-24. Mirrors zero_bucket, including for
// subnormals and special bit patterns (only the table selection uses it).
__device__ __forceinline__ u64 magnitude(u32 bits) {
    const int e = (bits >> 10) & 31;
    return (u64)((bits & 1023) | (e ? 1024 : 0)) << max(0, e - 1);
}

template<bool five>
__device__ __forceinline__ void affine_block(Bits& r, const u32* tables, int, u8* out) {
    constexpr int bytes = five ? 176 : 144;
    u8 b[bytes] = {0};
    for (int i = 0; i < 2; i++) {
        b[2 * i] = (u8)r.get(8);
        b[2 * i + 1] = (u8)symbol(r, tables, 16 + i);
    }
    const u64 d = magnitude(b[0] | b[1] << 8), dm = magnitude(b[2] | b[3] << 8);
    for (int g = 0; g < 8; g++) {
        const u32 sc = symbol(r, tables, 14), mn = symbol(r, tables, 15);
        if (g < 4) {
            b[4 + g] = sc;
            b[8 + g] = mn;
        } else {
            b[g] |= (sc >> 4) << 6;
            b[4 + g] |= (mn >> 4) << 6;
            b[8 + g] = (sc & 15) | (mn << 4);
        }
        const u64 step = d * sc;
        const u64 z = step ? (dm * mn << (five ? 0 : 1)) / step : 0;
        const int t = max(0, (int)min(z, 32ull) - (five ? 9 : 8));
        const int off = (five ? 48 : 16) + (g / 2) * 32;
        for (int j = 0; j < 32; j += 2) {
            const u32 pair = symbol(r, tables, min(t, 13));
            for (int k = 0; k < 2; k++) {
                const u32 v = pair >> (k * (five ? 5 : 4));
                b[off + j + k] |= (v & 15) << (4 * (g & 1));
                if (five) b[16 + j + k] |= ((v >> 4) & 1) << g;
            }
        }
    }
    for (int j = 0; j < bytes; j++) out[j] = b[j];
}

__device__ __forceinline__ void q6_block(Bits& r, const u32* tables, int, u8* out) {
    out[208] = (u8)r.get(8);
    out[209] = (u8)symbol(r, tables, 2);
    for (int i = 192; i < 208; i++) out[i] = (u8)symbol(r, tables, 1);
    for (int n = 0; n < 2; n++) {
        u8 high[32] = {0};
        for (int j = 0; j < 64; j++) {
            const u32 pair = symbol(r, tables, 0);
            out[n * 64 + j] = (u8)pair;
            high[j % 32] |= mask6(pair, 2 * (j / 32));
        }
        for (int j = 0; j < 32; j++) out[128 + n * 32 + j] = high[j];
    }
}

template<int bytes>
__device__ __forceinline__ void symmetric_block(Bits& r, const u32* tables, int, u8* out) {
    out[0] = (u8)r.get(8);
    out[1] = (u8)symbol(r, tables, 1);
    if (bytes == 22) {
        u32 high = 0;
        for (int j = 0; j < 16; j++) {
            const u32 pair = symbol(r, tables, 0);
            out[6 + j] = (u8)pair;
            high |= ((pair >> 8) & 1) << j | (pair >> 9) << (16 + j);
        }
        for (int j = 0; j < 4; j++) out[2 + j] = (u8)(high >> (8 * j));
    } else {
        for (int j = 2; j < bytes; j++) out[j] = (u8)symbol(r, tables, 0);
    }
}

__device__ __forceinline__ void half_value(Bits& r, const u32* tables, int, u8* out) {
    const u32 hi = symbol(r, tables, 16);
    out[1] = (u8)hi;
    out[0] = (u8)symbol(r, tables, hi & 15);
}

__device__ __forceinline__ void byte_value(Bits& r, const u32* tables, int, u8* out) {
    out[0] = (u8)symbol(r, tables, 0);
}

#define BLOCK_DECODER(name, bytes, block)                                                            \
    extern "C" __global__ void name(const u32* __restrict__ tables, const u32* __restrict__ words,   \
                                    const u32* __restrict__ offsets, u8* __restrict__ out,           \
                                    int n_blocks, int zeros, int first, int count, int stride) {     \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                                         \
        if (i >= count) return;                                                                      \
        const int s = first + i;                                                                     \
        const int blocks = min(n_blocks - s * stride, stride);                                       \
        Bits r = {words + __ldg(offsets + s), 0, 0};                                                 \
        u8* o = out + (size_t)i * stride * bytes;                                                    \
        for (int b = 0; b < blocks; b++) block(r, tables, zeros, o + b * bytes);                     \
    }

BLOCK_DECODER(q2k_decode, 84, q2_block)
BLOCK_DECODER(q3k_decode, 110, q3_block)
BLOCK_DECODER(q4k_decode, 144, affine_block<false>)
BLOCK_DECODER(q5k_decode, 176, affine_block<true>)
BLOCK_DECODER(q6k_decode, 210, q6_block)
BLOCK_DECODER(q4_0_decode, 18, symmetric_block<18>)
BLOCK_DECODER(q5_0_decode, 22, symmetric_block<22>)
BLOCK_DECODER(q8_0_decode, 34, symmetric_block<34>)
BLOCK_DECODER(half_decode, 2, half_value)
BLOCK_DECODER(byte_decode, 1, byte_value)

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

// blockcodec/ans.rs. Each refill consumes exactly one little-endian halfword.
struct Rans {
    const u32* tables;
    const unsigned short* next;
    u32 state, bits;
    __device__ __forceinline__ u32 get(int ctx) {
        const u32 e = __ldg(tables + __ldg(tables + ctx) + (state & ((1u << bits) - 1)));
        state = ((e >> 20) + 1) * (state >> bits) + ((e >> 8) & 4095);
        if (state < 32768) state = (state << 16) | __ldg(next++);
        return e & 255;
    }
};

template<int size>
__device__ __forceinline__ void rans_stream(Rans& r, int n, u8* out) {
    if constexpr (size <= 2) {
        for (int start = 0; start < n; start += 256) {
            const int ctx = r.get(16);
            for (int i = start; i < min(start + 256, n); i++) {
                const u32 top = r.get(ctx);
                if (size == 1) {
                    out[i] = (u8)top;
                } else {
                    const u32 rest = r.get(17 + (top & 7));
                    out[2 * i] = (rest & 127) | (top << 7);
                    out[2 * i + 1] = (rest & 128) | (top >> 1);
                }
            }
        }
    } else if constexpr (size == 210) {
        for (int block = 0; block < n; block++, out += size) {
            u8 b[210] = {0};
            b[208] = r.get(16);
            b[209] = r.get(17);
            for (int g = 0; g < 16; g++) {
                const int sc = r.get(18);
                b[192 + g] = sc;
                const int ctx = min(sc, 256 - sc) >> 4;
                for (int j = 0; j < 16; j++) {
                    const int i = 16 * g + j;
                    const u32 v = r.get(ctx);
                    b[(i / 128) * 64 + i % 64] |= (v & 15) << (4 * (g / 4 % 2));
                    b[128 + (i / 128) * 32 + i % 32] |= (v >> 4) << (g & 6);
                }
            }
            for (int i = 0; i < size; i++) out[i] = b[i];
        }
    } else {
        constexpr bool affine = size == 144 || size == 176;
        constexpr bool five = size == 22 || size == 176;
        for (int block = 0; block < n; block++, out += size) {
            u8 b[size] = {0};
            for (int i = 0; i < (affine ? 4 : 2); i++) b[i] = r.get(33 + i);
            for (int g = 0; g < (affine ? 8 : 1); g++) {
                int ctx = b[1] & 15;
                if constexpr (affine) {
                    const u32 sc = r.get(37), mn = r.get(38 + (sc >> 3));
                    if (g < 4) {
                        b[4 + g] = sc;
                        b[8 + g] = mn;
                    } else {
                        b[g] |= (sc >> 4) << 6;
                        b[4 + g] |= (mn >> 4) << 6;
                        b[8 + g] = (sc & 15) | (mn << 4);
                    }
                    const u64 step = magnitude(b[0] | b[1] << 8) * sc;
                    const u64 dm = magnitude(b[2] | b[3] << 8);
                    const u64 z = step ? (dm * mn << (five ? 0 : 1)) / step : 0;
                    ctx = min(13, max(0, (int)min(z, 32ull) - (five ? 9 : 8)));
                }
                const int pos = r.get(32);
                for (int j = 0; j < 32; j++) {
                    const u32 v = j != pos ? r.get(2 * ctx + (j > pos)) : (size == 34 ? r.get(35) : 0);
                    if constexpr (affine) {
                        b[size - 128 + (g / 2) * 32 + j] |= (v & 15) << (4 * (g & 1));
                        if (five) b[16 + j] |= (v >> 4) << g;
                    } else if constexpr (size == 34) {
                        b[2 + j] = v;
                    } else {
                        b[size - 16 + j % 16] |= (v & 15) << (4 * (j / 16));
                        if (five) b[2 + j / 8] |= (v >> 4) << (j % 8);
                    }
                }
            }
            for (int i = 0; i < size; i++) out[i] = b[i];
        }
    }
}

#define RANS_DECODER(name, bytes)                                                                  \
    extern "C" __global__ void name(const u32* tables, const u32* words, const u32* offsets,        \
                                    u8* out, int n, int, int first, int count, int stride) {       \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                                       \
        if (i >= count) return;                                                                    \
        const u32* p = words + __ldg(offsets + first + i);                                         \
        constexpr int bits = bytes == 18 || bytes == 22 || bytes == 144 || bytes == 176 ? 10 : 12; \
        Rans r = {tables, (const unsigned short*)(p + 1), __ldg(p), bits};                              \
        rans_stream<bytes>(r, min(stride, n - (first + i) * stride), out + (size_t)i * stride * bytes); \
    }

RANS_DECODER(byte_rans, 1)
RANS_DECODER(half_rans, 2)
RANS_DECODER(q4_0_rans, 18)
RANS_DECODER(q5_0_rans, 22)
RANS_DECODER(q8_0_rans, 34)
RANS_DECODER(q4k_rans, 144)
RANS_DECODER(q5k_rans, 176)
RANS_DECODER(q6k_rans, 210)
