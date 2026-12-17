// CM2: bitwise context-mixing coder on top of AM20 predictions.
// Each weight's ord (monotone BF16 index) is binarized MSB-first; every prefix is a contiguous ord
// interval, so AM20's predictive CDF gives P(bit | prefix) exactly. That probability is one mixer
// input; adaptive counters (indexed by AM20 confidence, interval position in sigma units, absolute
// ord prefix x scale) correct it. Model state persists across all streams of the archive.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TOT (268435456.0)          // 2^28, AM20 cdf scale
#define NONMIN (268435456.0 - 65536.0)

typedef struct {
    float lr; int limit; int use_b, use_c, use_d; int sse; float w0;
} P2;

typedef struct { uint32_t x1, x2, x; uint8_t *buf; size_t pos, cap; const uint8_t *in; size_t len; } AC;
static inline void enc_bit(AC *a, int bit, uint32_t p16) {
    uint32_t xm = a->x1 + (uint32_t)(((uint64_t)(a->x2 - a->x1) * p16) >> 16);
    if (bit) a->x2 = xm; else a->x1 = xm + 1;
    while (((a->x1 ^ a->x2) & 0xff000000u) == 0) {
        if (a->pos < a->cap) a->buf[a->pos] = a->x2 >> 24;
        a->pos++; a->x1 <<= 8; a->x2 = (a->x2 << 8) | 255;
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

static inline void cnt_upd(uint32_t *s, int bit, int limit) {
    uint32_t p = *s >> 10, n = *s & 1023;
    int32_t d = (int32_t)(bit ? (1u << 22) - 1 : 0) - (int32_t)p;
    p += d / (int32_t)(n + 2); if (n < (uint32_t)limit) n++;
    *s = (p << 10) | n;
}
static inline float stretchf(float p) { return logf(p / (1 - p)); }
static inline float squash(float x) { if (x > 30) x = 30; if (x < -30) x = -30; return 1.f / (1.f + expf(-x)); }

#define QA 64      // buckets of stretch(p_am)
#define QZ 64      // buckets of interval midpoint z
#define QW 16      // buckets of log2 interval width / sigma
#define QS 24      // buckets of log2 sigma (absolute)
#define NI 5
typedef struct {
    P2 P;
    uint32_t tA[16 * QA], tC[16 * QZ * QW], *tB, tD[16 * QA * 4];
    float w[16 * QW * NI];
    uint16_t apm[16 * QW * 33];
    AC ac;
    double bits_am, bits_cm;
    double pos_am[16], pos_cm[16];
} S2;

S2 *cm2_new(const P2 *P) {
    S2 *s = (S2 *)calloc(1, sizeof(S2));
    s->P = *P;
    for (int i = 0; i < 16 * QA; i++) s->tA[i] = 1u << 31;
    for (int i = 0; i < 16 * QZ * QW; i++) s->tC[i] = 1u << 31;
    for (int i = 0; i < 16 * QA * 4; i++) s->tD[i] = 1u << 31;
    s->tB = (uint32_t *)malloc(sizeof(uint32_t) * 65536 * QS);
    for (int i = 0; i < 65536 * QS; i++) s->tB[i] = 1u << 31;
    for (int i = 0; i < 16 * QW; i++) { float *w = &s->w[i * NI]; w[0] = P->w0; for (int j = 1; j < NI; j++) w[j] = 0.f; }
    for (int c = 0; c < 16 * QW; c++) for (int j = 0; j < 33; j++) s->apm[c * 33 + j] = (uint16_t)(squash((j - 16) / 2.f) * 65535);
    return s;
}
void cm2_free(S2 *s) { free(s->tB); free(s); }
void cm2_stats(S2 *s, double *out) { out[0] = s->bits_am; out[1] = s->bits_cm; for (int k = 0; k < 16; k++) { out[2 + k] = s->pos_am[k]; out[18 + k] = s->pos_cm[k]; } }

// AM20 cumulative (double, before integer rounding) — same formulas as fast_cdf_coder_v2.c
static inline double cdf_lut(double z, const double *ly, int n, double zm) {
    if (z <= -zm) return 0.0; if (z >= zm) return 1.0;
    double pos = (z + zm) * ((double)(n - 1) / (2.0 * zm)); int i = (int)pos;
    if (i >= n - 1) return ly[n - 1];
    double f = pos - i; return ly[i] + f * (ly[i + 1] - ly[i]);
}
static inline double cum(int o, double mu, double is, const double *E, const double *ly, int n, double zm) {
    if (o <= 0) return 0.0; if (o >= 65536) return TOT;
    double c = cdf_lut((E[o] - mu) * is, ly, n, zm);
    double v = (double)o + floor(c * NONMIN); if (v > TOT) v = TOT; return v;
}
static inline double cumb(int o, double mu, double is, const double *E, const double *ly, int n, double zm, double eb) {
    if (eb == 0.0 || (o & 1) == 0 || o <= 0 || o >= 65536) return cum(o, mu, is, E, ly, n, zm);
    double cp = cum(o - 1, mu, is, E, ly, n, zm), cn = cum(o + 1, mu, is, E, ly, n, zm), cm = cum(o, mu, is, E, ly, n, zm);
    double sg = o >= 32768 ? 1.0 : -1.0;
    double v = cm + floor(sg * eb * (cn - cp));   // AM20 truncates toward zero; close enough as a model input
    if (v <= cp) v = cp + 1; if (v >= cn) v = cn - 1; return v;
}

static int code(S2 *s, int mode, uint16_t *ord, size_t n, const float *mu, const float *sg,
                const double *E, const double *ly, int nl, double zm, double eb) {
    const P2 *P = &s->P;
    for (size_t i = 0; i < n; i++) {
        double m = mu[i], sig = sg[i] > 1e-12 ? sg[i] : 1e-12, is = 1.0 / sig;
        int lsg = (int)floor(log2(sig)) + 20; lsg = lsg < 0 ? 0 : (lsg >= QS ? QS - 1 : lsg);
        int o = mode == 0 ? ord[i] : 0;
        int lo = 0; double clo = 0.0, chi = TOT;
        uint32_t node = 1;
        for (int k = 0; k < 16; k++) {
            int half = 1 << (15 - k), mid = lo + half;
            double cmid = cumb(mid, m, is, E, ly, nl, zm, eb);
            double tot = chi - clo; double p1 = tot > 0 ? (chi - cmid) / tot : 0.5;
            if (p1 < 1e-6) p1 = 1e-6; if (p1 > 1 - 1e-6) p1 = 1 - 1e-6;
            // features
            float s0 = stretchf((float)p1); if (s0 > 13.8f) s0 = 13.8f; if (s0 < -13.8f) s0 = -13.8f;
            int qa = (int)((s0 + 8.f) * 4.f); qa = qa < 0 ? 0 : (qa >= QA ? QA - 1 : qa);
            double zmid = (E[mid] - m) * is;   // position of split point in sigma units
            int qz = (int)floor(zmid * 4.0 + 32); qz = qz < 0 ? 0 : (qz >= QZ ? QZ - 1 : qz);
            double wid = fabs(E[lo + 2 * half - 1 < 65535 ? lo + 2 * half - 1 : 65535] - E[lo]) * is;
            int qw = wid > 0 ? (int)floor(log2(wid)) + 8 : 0; qw = qw < 0 ? 0 : (qw >= QW ? QW - 1 : qw);
            uint32_t *cA = &s->tA[k * QA + qa];
            uint32_t *cC = &s->tC[(k * QZ + qz) * QW + qw];
            uint32_t *cB = &s->tB[(size_t)node * QS + lsg];
            float in[NI]; int ni = 0;
            in[ni++] = s0;
            in[ni++] = stretchf(((*cA >> 10) + 0.5f) / 4194304.f);
            in[ni++] = P->use_c ? stretchf(((*cC >> 10) + 0.5f) / 4194304.f) : 0.f;
            in[ni++] = P->use_b ? stretchf(((*cB >> 10) + 0.5f) / 4194304.f) : 0.f;
            in[ni++] = 0.3f;
            float *w = &s->w[(k * QW + qw) * NI];
            float dot = 0; for (int j = 0; j < NI; j++) dot += w[j] * in[j];
            float pm = squash(dot), pf = pm;
            int aj = 0; float af = 0; uint16_t *ap = 0;
            if (P->sse) {
                float x = dot; if (x > 7.99f) x = 7.99f; if (x < -7.99f) x = -7.99f;
                float pos = (x + 8.f) * 2.f; aj = (int)pos; af = pos - aj;
                ap = &s->apm[(k * QW + qw) * 33];
                pf = 0.75f * pm + 0.25f * (ap[aj] * (1 - af) + ap[aj + 1] * af) / 65535.f;
            }
            uint32_t p16 = (uint32_t)(pf * 65536.f);
            if (p16 < 16) p16 = 16; if (p16 > 65536 - 16) p16 = 65536 - 16;
            int bit;
            if (mode == 0) { bit = (o >> (15 - k)) & 1; enc_bit(&s->ac, bit, p16); }
            else bit = dec_bit(&s->ac, p16);
            double ca = -log2(bit ? p1 : 1 - p1), cc = -log2(bit ? p16 / 65536.0 : 1 - p16 / 65536.0);
            s->bits_am += ca; s->bits_cm += cc; s->pos_am[k] += ca; s->pos_cm[k] += cc;
            float err = (float)bit - pm;
            for (int j = 0; j < NI; j++) w[j] += P->lr * err * in[j];
            if (ap) { int t = bit ? 65535 : 0; ap[aj] += (int)((t - ap[aj]) * (1 - af)) >> 6; ap[aj + 1] += (int)((t - ap[aj + 1]) * af) >> 6; }
            cnt_upd(cA, bit, P->limit); if (P->use_c) cnt_upd(cC, bit, P->limit); if (P->use_b) cnt_upd(cB, bit, P->limit);
            if (bit) { lo = mid; clo = cmid; } else { chi = cmid; }
            node = (node << 1) | bit;
        }
        if (mode == 1) ord[i] = (uint16_t)lo;
    }
    return 0;
}

void cm2_enc_begin(S2 *s, uint8_t *buf, size_t cap) { AC a = {0, 0xffffffffu, 0, buf, 0, cap, 0, 0}; s->ac = a; }
int cm2_enc_push(S2 *s, uint16_t *ord, size_t n, const float *mu, const float *sg, const double *E, const double *ly, int nl, double zm, double eb) {
    return code(s, 0, ord, n, mu, sg, E, ly, nl, zm, eb);
}
long cm2_enc_finish(S2 *s) {
    for (int i = 0; i < 4; i++) { if (s->ac.pos < s->ac.cap) s->ac.buf[s->ac.pos] = s->ac.x1 >> 24; s->ac.pos++; s->ac.x1 <<= 8; }
    return s->ac.pos > s->ac.cap ? -1 : (long)s->ac.pos;
}
void cm2_dec_begin(S2 *s, const uint8_t *in, size_t len) {
    AC a = {0, 0xffffffffu, 0, 0, 0, 0, in, len}; s->ac = a;
    for (int i = 0; i < 4; i++) { s->ac.x = (s->ac.x << 8) | (s->ac.pos < len ? in[s->ac.pos] : 0); s->ac.pos++; }
}
int cm2_dec_pull(S2 *s, uint16_t *ord, size_t n, const float *mu, const float *sg, const double *E, const double *ly, int nl, double zm, double eb) {
    return code(s, 1, ord, n, mu, sg, E, ly, nl, zm, eb);
}
