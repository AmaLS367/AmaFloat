// Bitwise context-mixing coder for BF16 tensors (research, lossless).
// Each weight is binarized MSB-first as: e7..e0, m6..m0, sign (16 binary decisions).
// Every decision is predicted from the already-decoded prefix of the same number (tree node)
// combined with causal contexts from already-decoded neighbours (row/column magnitude),
// mixed in the logistic domain, refined by SSE, and coded with a 32-bit binary arithmetic coder.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NM 6          // number of models
#define NB 64         // context buckets per model
typedef struct {
    int use[NM];
    float lr;         // mixer learning rate
    int limit;        // counter adaptation limit
    int sse;          // enable SSE stage
    int order;        // 0: e,m,s ; 1: s,e,m
} Params;

typedef struct { uint32_t x1, x2, x; uint8_t *buf; size_t pos, cap; const uint8_t *in; size_t len; } AC;

static inline void enc_bit(AC *a, int bit, uint32_t p16) { // p16 = P(bit==1) in (0,65536)
    uint32_t xm = a->x1 + (uint32_t)(((uint64_t)(a->x2 - a->x1) * p16) >> 16);
    if (bit) a->x2 = xm; else a->x1 = xm + 1;
    while (((a->x1 ^ a->x2) & 0xff000000u) == 0) {
        if (a->pos < a->cap) a->buf[a->pos] = a->x2 >> 24;
        a->pos++;
        a->x1 <<= 8; a->x2 = (a->x2 << 8) | 255;
    }
}
static inline int dec_bit(AC *a, uint32_t p16) {
    uint32_t xm = a->x1 + (uint32_t)(((uint64_t)(a->x2 - a->x1) * p16) >> 16);
    int bit = a->x <= xm;
    if (bit) a->x2 = xm; else a->x1 = xm + 1;
    while (((a->x1 ^ a->x2) & 0xff000000u) == 0) {
        a->x1 <<= 8; a->x2 = (a->x2 << 8) | 255;
        a->x = (a->x << 8) | (a->pos < a->len ? a->in[a->pos] : 0); a->pos++;
    }
    return bit;
}

double g_poscost[16];
const float *g_rowS = 0, *g_colS = 0;
const uint8_t *g_gmax = 0; int g_G = 64; void set_gmax(const uint8_t *g, int G) { g_gmax = g; g_G = G; }
long g_hist[400]; int g_persist = 0; static void *g_Mv = 0;
void set_persist(int v) { g_persist = v; }
void set_side(const float *r, const float *c) { g_rowS = r; g_colS = c; }
static float st_tab[4096];   // stretch(p) for p in 12-bit
static int inited = 0;
static void init_tabs(void) {
    if (inited) return;
    for (int i = 0; i < 4096; i++) { double p = (i + 0.5) / 4096.0; st_tab[i] = (float)log(p / (1 - p)); }
    inited = 1;
}
static inline float squash(float x) { if (x > 20) x = 20; if (x < -20) x = -20; return 1.0f / (1.0f + expf(-x)); }

// adaptive probability counter: hi 22 bits prob, lo 10 bits count
static inline uint32_t cnt_p16(uint32_t s) { return s >> 16; }
static inline void cnt_upd(uint32_t *s, int bit, int limit) {
    uint32_t p = *s >> 10, n = *s & 1023;          // p: 22-bit
    uint32_t target = bit ? (1u << 22) - 1 : 0;
    int32_t d = (int32_t)target - (int32_t)p;
    p += d / (int32_t)(n + 2);
    if (n < (uint32_t)limit) n++;
    *s = (p << 10) | n;
}

typedef struct {
    Params P;
    uint32_t *t[NM];      // [65536 * NB]
    float *w;             // mixer weights [16 * 64 * (NM+1)]
    uint16_t *apm;        // [16 * 64 * 33]
    float *colL; int *colN;
    int cols;
} Model;

static void model_init(Model *M, const Params *P, int cols) {
    init_tabs();
    M->P = *P; M->cols = cols;
    for (int i = 0; i < NM; i++) {
        M->t[i] = NULL;
        if (!P->use[i]) continue;
        size_t sz = (size_t)65536 * NB;
        M->t[i] = (uint32_t *)malloc(sz * 4);
        for (size_t k = 0; k < sz; k++) M->t[i][k] = (1u << 31);   // p=0.5, n=0
    }
    M->w = (float *)malloc(sizeof(float) * 16 * 64 * (NM + 1));
    for (int i = 0; i < 16 * 64 * (NM + 1); i++) M->w[i] = 0.3f;
    M->apm = (uint16_t *)malloc(2 * 16 * 64 * 33);
    for (int c = 0; c < 16 * 64; c++)
        for (int j = 0; j < 33; j++) {
            float x = (j - 16) / 2.0f; M->apm[c * 33 + j] = (uint16_t)(squash(x) * 65535);
        }
    M->colL = (float *)calloc(cols, sizeof(float));
    M->colN = (int *)calloc(cols, sizeof(int));
}
static void model_free(Model *M) {
    for (int i = 0; i < NM; i++) free(M->t[i]);
    free(M->w); free(M->apm); free(M->colL); free(M->colN);
}

static inline float levelof(uint16_t u) { // log2|x| proxy: exponent + mantissa fraction
    int e = (u >> 7) & 0xff; int m = u & 0x7f;
    return (float)e + m / 128.0f;
}
static inline int qb(float v, float lo, float step) { int b = (int)floorf((v - lo) / step); return b < 0 ? 0 : (b >= NB ? NB - 1 : b); }

// code one tensor (rows x cols). mode 0 = encode (u16 in), 1 = decode (u16 out). returns bytes, bits_ideal.
static void run(int mode, uint16_t *u, int rows, int cols, const Params *P, AC *ac, double *bits) {
    Model M;
    if (g_persist && g_Mv) { M = *(Model *)g_Mv; free(M.colL); free(M.colN);
        M.colL = (float *)calloc(cols, sizeof(float)); M.colN = (int *)calloc(cols, sizeof(int)); M.cols = cols; }
    else model_init(&M, P, cols);
    double ib = 0;
    const int NI = NM + 1;
    for (int r = 0; r < rows; r++) {
        float rowRes = 0; int rowN = 0; float rowL = 0;
        uint16_t left = 0, left2 = 0; int seen = 0;
        for (int c = 0; c < cols; c++) {
            size_t idx = (size_t)r * cols + c;
            // causal features
            float cm = M.colN[c] ? M.colL[c] : 0.f;
            float rr = rowN ? rowRes / rowN : 0.f;
            float rl = rowN ? rowL / rowN : 0.f;
            float pred = M.colN[c] ? cm + rr : (rowN ? rl : 0.f);
            if (g_rowS) { pred = g_rowS[r] + g_colS[c]; cm = g_colS[c] + 12.f; }
            uint16_t above = r ? u[idx - cols] : 0;
            int ctx[NM];
            ctx[0] = 0;
            ctx[1] = (M.colN[c] || g_rowS) ? 1 + qb(cm, 96.f, 0.5f) % (NB - 1) : 0;
            ctx[2] = (M.colN[c] || rowN || g_rowS) ? 1 + qb(pred, 96.f, 0.5f) % (NB - 1) : 0;
            { int le = r || c ? ((left >> 7) & 0xff) : 0; int ae = (above >> 7) & 0xff;
              int a = le ? le - (int)pred + 4 : 0; int b = ae ? ae - (int)pred + 4 : 0;
              a = a < 0 ? 0 : (a > 7 ? 7 : a); b = b < 0 ? 0 : (b > 7 ? 7 : b); ctx[3] = a * 8 + b; }
            ctx[4] = rowN ? 1 + qb(rl, 96.f, 0.5f) % (NB - 1) : 0;
            if (g_gmax) { if (c % g_G == 0) seen = 0; int gm = g_gmax[idx]; int rel = gm - 106; rel = rel < 0 ? 0 : (rel > 20 ? 20 : rel);
                int last = (c % g_G == g_G - 1) || (c == cols - 1); int stt = seen ? 0 : (last ? 2 : 1); ctx[4] = rel * 3 + stt; }
            { int b = (M.colN[c] || rowN || g_rowS) ? qb(pred, 96.f, 0.125f) : 0; ctx[5] = b; }
            int msel = (M.colN[c] || rowN || g_rowS) ? qb(pred, 108.f, 0.5f) : 0;   // mixer/APM set
            uint16_t v = mode == 0 ? u[idx] : 0;
            // binarization order
            int perm[16];
            if (P->order == 0) { for (int k = 0; k < 8; k++) perm[k] = 14 - k; for (int k = 0; k < 7; k++) perm[8 + k] = 6 - k; perm[15] = 15; }
            else { perm[0] = 15; for (int k = 0; k < 15; k++) perm[1 + k] = 14 - k; }
            uint32_t node = 1; uint16_t outv = 0; double wcost = 0;
            for (int k = 0; k < 16; k++) {
                int bp = perm[k];
                float st[NM + 1]; uint32_t *sl[NM];
                int ni = 0;
                for (int i = 0; i < NM; i++) {
                    if (!P->use[i]) { sl[i] = NULL; continue; }
                    sl[i] = &M.t[i][(size_t)node * NB + ctx[i]];
                    uint32_t p16 = cnt_p16(*sl[i]);
                    st[ni++] = st_tab[p16 >> 4];
                }
                st[ni++] = 0.25f; // bias
                float *w = &M.w[((size_t)k * 64 + msel) * NI];
                float dot = 0; for (int i = 0; i < ni; i++) dot += w[i] * st[i];
                float pm = squash(dot);
                float pf = pm;
                int aj = 0; float af = 0; uint16_t *ap = NULL;
                if (P->sse) {
                    float x = dot; if (x > 7.99f) x = 7.99f; if (x < -7.99f) x = -7.99f;
                    float pos = (x + 8.f) * 2.f; aj = (int)pos; af = pos - aj;
                    ap = &M.apm[((size_t)k * 64 + msel) * 33];
                    float pa = (ap[aj] * (1 - af) + ap[aj + 1] * af) / 65535.f;
                    pf = 0.5f * pm + 0.5f * pa;
                }
                uint32_t p16 = (uint32_t)(pf * 65536.f);
                if (p16 < 32) p16 = 32; if (p16 > 65536 - 32) p16 = 65536 - 32;
                int bit;
                if (mode == 0) { bit = (v >> bp) & 1; enc_bit(ac, bit, p16); }
                else { bit = dec_bit(ac, p16); }
                { double cc = -log2(bit ? p16 / 65536.0 : 1 - p16 / 65536.0); ib += cc; g_poscost[k] += cc; wcost += cc; }
                outv |= (uint16_t)bit << bp;
                // updates
                float err = (float)bit - pm;
                for (int i = 0; i < ni; i++) w[i] += P->lr * err * st[i];
                if (P->sse) {
                    int t = bit ? 65535 : 0;
                    ap[aj] += (int)((t - ap[aj]) * (1 - af)) >> 6;
                    ap[aj + 1] += (int)((t - ap[aj + 1]) * af) >> 6;
                }
                for (int i = 0; i < NM; i++) if (sl[i]) cnt_upd(sl[i], bit, P->limit);
                node = (node << 1) | bit;
            }
            if (mode == 1) u[idx] = outv;
            if (g_gmax && ((outv >> 7) & 0xff) == g_gmax[idx]) seen = 1;
            { int hb = (int)(wcost * 10); g_hist[hb > 399 ? 399 : hb]++; }
            float L = levelof(outv);
            if (((outv >> 7) & 0xff) == 0) L = cm ? cm : 100.f;
            // update causal stats
            if (M.colN[c]) { rowRes += L - M.colL[c]; }
            else rowRes += 0;
            rowN++; rowL += L;
            int n = M.colN[c] < 32 ? ++M.colN[c] : 32;
            M.colL[c] += (L - M.colL[c]) / n;
            left2 = left; left = outv;
        }
    }

    *bits += ib;
    if (g_persist) { if (!g_Mv) g_Mv = malloc(sizeof(Model)); *(Model *)g_Mv = M; }
    else model_free(&M);
}

// API
long cm_encode(const uint16_t *u, int rows, int cols, const Params *P, uint8_t *out, size_t cap, double *bits) {
    AC a = {0, 0xffffffffu, 0, out, 0, cap, NULL, 0};
    run(0, (uint16_t *)u, rows, cols, P, &a, bits);
    // flush
    for (int i = 0; i < 4; i++) { if (a.pos < cap) out[a.pos] = a.x1 >> 24; a.pos++; a.x1 <<= 8; }
    return (long)a.pos;
}
int cm_decode(const uint8_t *in, size_t len, int rows, int cols, const Params *P, uint16_t *out) {
    AC a = {0, 0xffffffffu, 0, NULL, 0, 0, in, len};
    for (int i = 0; i < 4; i++) { a.x = (a.x << 8) | (a.pos < len ? in[a.pos] : 0); a.pos++; }
    double b = 0;
    run(1, out, rows, cols, P, &a, &b);
    return 0;
}
