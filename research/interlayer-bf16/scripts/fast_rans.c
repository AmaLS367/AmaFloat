/* Fast 32-bit rANS encoder/decoder for 8-bit symbols (M = 16384 = 1 << 14). */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define M_BITS 14
#define M_SIZE (1u << M_BITS)
#define M_MASK (M_SIZE - 1u)
#define RANS_L (1u << 16)

/*
 * Encodes `n` symbols in `sym` using `freqs[256]` (sum(freqs) == 16384).
 * Writes encoded bytes into `out_buf` (capacity `out_cap`) in forward-readable order.
 * Returns number of bytes written, or -1 if out_cap is too small.
 */
int64_t rans_encode_u8_c(
    const uint8_t *sym,
    size_t n,
    const uint16_t *freqs,
    uint8_t *out_buf,
    size_t out_cap
) {
    uint32_t cum[257];
    cum[0] = 0;
    for (int i = 0; i < 256; i++) {
        cum[i + 1] = cum[i] + (uint32_t)freqs[i];
    }
    if (cum[256] != M_SIZE) return -2;

    uint32_t x = RANS_L;
    size_t pos = out_cap;

    /* Encode backwards from n-1 down to 0 */
    for (size_t idx = n; idx > 0; idx--) {
        uint8_t s = sym[idx - 1];
        uint32_t f = freqs[s];
        if (f == 0) return -3;
        uint32_t c = cum[s];
        uint64_t x_max = ((uint64_t)(RANS_L >> M_BITS) << 16) * (uint64_t)f;
        while ((uint64_t)x >= x_max) {
            if (pos < 2) return -1;
            out_buf[--pos] = (uint8_t)(x & 0xFFu);
            out_buf[--pos] = (uint8_t)((x >> 8) & 0xFFu);
            x >>= 16;
        }
        x = ((x / f) << M_BITS) + (x % f) + c;
    }

    /* Flush final 32-bit state big-endian at the front */
    if (pos < 4) return -1;
    out_buf[--pos] = (uint8_t)(x & 0xFFu);
    out_buf[--pos] = (uint8_t)((x >> 8) & 0xFFu);
    out_buf[--pos] = (uint8_t)((x >> 16) & 0xFFu);
    out_buf[--pos] = (uint8_t)((x >> 24) & 0xFFu);

    size_t written = out_cap - pos;
    if (pos > 0) {
        memmove(out_buf, out_buf + pos, written);
    }
    return (int64_t)written;
}

int rans_decode_u8_c(
    const uint8_t *in_buf,
    size_t in_len,
    const uint16_t *freqs,
    uint8_t *out_sym,
    size_t n
) {
    if (in_len < 4) return -1;
    uint32_t cum[257];
    uint8_t lut[M_SIZE];
    cum[0] = 0;
    for (int i = 0; i < 256; i++) {
        cum[i + 1] = cum[i] + (uint32_t)freqs[i];
        if (freqs[i] > 0) {
            memset(lut + cum[i], (uint8_t)i, freqs[i]);
        }
    }
    if (cum[256] != M_SIZE) return -2;

    uint32_t x = ((uint32_t)in_buf[0] << 24) |
                 ((uint32_t)in_buf[1] << 16) |
                 ((uint32_t)in_buf[2] << 8)  |
                 ((uint32_t)in_buf[3]);
    size_t pos = 4;

    for (size_t i = 0; i < n; i++) {
        uint32_t slot = x & M_MASK;
        uint8_t s = lut[slot];
        out_sym[i] = s;
        x = (uint32_t)freqs[s] * (x >> M_BITS) + slot - cum[s];
        while (x < RANS_L && pos + 1 < in_len) {
            uint32_t w = ((uint32_t)in_buf[pos] << 8) | (uint32_t)in_buf[pos + 1];
            pos += 2;
            x = (x << 16) | w;
        }
    }
    return 0;
}
