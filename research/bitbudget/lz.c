// LZ codec: hi byte = canonical Huffman; lo byte = length L=bit_length(lo) (canonical Huffman, table chosen
// by hi symbol) + L-1 payload bits after the implicit leading one. MSB-first bit stream.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint8_t *b; size_t pos; uint64_t acc; int n; } BW;
static inline void put(BW *w, uint32_t v, int len) {
    if (!len) return;
    w->acc = (w->acc << len) | (v & ((1u << len) - 1)); w->n += len;
    while (w->n >= 8) { w->n -= 8; w->b[w->pos++] = (uint8_t)(w->acc >> w->n); }
}
static inline void flush(BW *w) { if (w->n) { w->b[w->pos++] = (uint8_t)(w->acc << (8 - w->n)); w->n = 0; } }

// canonical codes from lengths (nsym <= 256)
static void canon(const uint8_t *len, int nsym, uint32_t *code) {
    int cnt[33] = {0}; uint32_t next[33];
    for (int i = 0; i < nsym; i++) cnt[len[i]]++;
    cnt[0] = 0; uint32_t c = 0;
    for (int l = 1; l <= 32; l++) { c = (c + cnt[l - 1]) << 1; next[l] = c; }
    for (int i = 0; i < nsym; i++) if (len[i]) code[i] = next[len[i]]++;
}
static inline int bitlen8(int v) { int l = 0; while (v) { l++; v >>= 1; } return l; }

long lz_encode(const uint16_t *u, size_t n, const uint8_t *hl, const uint8_t *tab_of_hi, const uint8_t *Ll, uint8_t *out) {
    uint32_t hc[256]; canon(hl, 256, hc);
    int nt = 0; for (int i = 0; i < 256; i++) if (tab_of_hi[i] + 1 > nt) nt = tab_of_hi[i] + 1;
    uint32_t (*lc)[9] = malloc(sizeof(uint32_t) * 9 * nt);
    for (int t = 0; t < nt; t++) canon(&Ll[t * 9], 9, lc[t]);
    BW w = {out, 0, 0, 0};
    for (size_t i = 0; i < n; i++) {
        int hi = u[i] >> 8, lo = u[i] & 0xff, L = bitlen8(lo), t = tab_of_hi[hi];
        put(&w, hc[hi], hl[hi]);
        put(&w, lc[t][L], Ll[t * 9 + L]);
        if (L > 1) put(&w, lo & ((1u << (L - 1)) - 1), L - 1);
    }
    flush(&w); free(lc); return (long)w.pos;
}

typedef struct { const uint8_t *b; size_t len, pos; uint64_t acc; int n; } BR;
static inline void fill(BR *r) { while (r->n <= 56) { r->acc |= (uint64_t)(r->pos < r->len ? r->b[r->pos] : 0) << (56 - r->n); r->pos++; r->n += 8; } }
static inline uint32_t peek(BR *r, int k) { return (uint32_t)(r->acc >> (64 - k)); }
static inline void skip(BR *r, int k) { r->acc <<= k; r->n -= k; }

// slow-but-simple canonical decode: walk lengths (max 16)
typedef struct { int first[18]; int cnt[18]; int idx[18]; int sym[256]; int maxl; } Dec;
static void mkdec(const uint8_t *len, int nsym, Dec *d) {
    memset(d, 0, sizeof(*d));
    for (int i = 0; i < nsym; i++) if (len[i]) { d->cnt[len[i]]++; if (len[i] > d->maxl) d->maxl = len[i]; }
    int c = 0, k = 0;
    for (int l = 1; l <= 17; l++) { d->first[l] = c; d->idx[l] = k; k += d->cnt[l]; c = (c + d->cnt[l]) << 1; }
    int pos[18]; for (int l = 0; l < 18; l++) pos[l] = d->idx[l];
    for (int i = 0; i < nsym; i++) if (len[i]) d->sym[pos[len[i]]++] = i;
}
static inline int dsym(BR *r, const Dec *d) {
    fill(r); uint32_t code = 0;
    for (int l = 1; l <= d->maxl; l++) {
        code = peek(r, l);
        int o = (int)code - d->first[l];
        if (o >= 0 && o < d->cnt[l]) { skip(r, l); return d->sym[d->idx[l] + o]; }
    }
    return -1;
}
int lz_decode(const uint8_t *in, size_t len, size_t n, const uint8_t *hl, const uint8_t *tab_of_hi, const uint8_t *Ll, uint16_t *out) {
    Dec dh; mkdec(hl, 256, &dh);
    int nt = 0; for (int i = 0; i < 256; i++) if (tab_of_hi[i] + 1 > nt) nt = tab_of_hi[i] + 1;
    Dec *dl = malloc(sizeof(Dec) * nt);
    for (int t = 0; t < nt; t++) mkdec(&Ll[t * 9], 9, &dl[t]);
    BR r = {in, len, 0, 0, 0};
    for (size_t i = 0; i < n; i++) {
        int hi = dsym(&r, &dh); if (hi < 0) { free(dl); return -1; }
        int L = dsym(&r, &dl[tab_of_hi[hi]]); if (L < 0) { free(dl); return -2; }
        int lo = 0;
        if (L == 1) lo = 1;
        else if (L > 1) { fill(&r); lo = (1 << (L - 1)) | (int)peek(&r, L - 1); skip(&r, L - 1); }
        out[i] = (uint16_t)(hi << 8 | lo);
    }
    free(dl); return 0;
}
