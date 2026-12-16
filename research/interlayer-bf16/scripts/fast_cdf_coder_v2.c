/*
 * Streaming Carryless 64-bit Range Encoder & Independent Decoder (v2)
 * over all 65,536 sorted BF16 `ord` symbols.
 * Preserves exact TOT_SHIFT=28, RC_TOP, RC_BOT, eval_cdf_lut, eval_cum from v1,
 * adding RcEncState / RcDecState so multi-chunk 2D causal decoding shares a single stream.
 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#define TOT_SHIFT 28
#define TOT_FREQ (1ULL << TOT_SHIFT)
#define NON_MIN_FREQ (TOT_FREQ - 65536ULL)
#define RC_TOP (1ULL << 56)
#define RC_BOT (1ULL << 32)

static inline double eval_cdf_lut(
    double z,
    const double *lut_y,
    int n_lut,
    double z_max
) {
    if (z <= -z_max) return 0.0;
    if (z >= z_max) return 1.0;
    double pos = (z + z_max) * ((double)(n_lut - 1) / (2.0 * z_max));
    int idx = (int)pos;
    if (idx >= n_lut - 1) return lut_y[n_lut - 1];
    double frac = pos - (double)idx;
    return lut_y[idx] + frac * (lut_y[idx + 1] - lut_y[idx]);
}

static inline uint32_t eval_cum(
    int o,
    double mu,
    double inv_sigma,
    const double *edges_ord,
    const double *lut_y,
    int n_lut,
    double z_max
) {
    if (o <= 0) return 0u;
    if (o >= 65536) return (uint32_t)TOT_FREQ;
    double z = (edges_ord[o] - mu) * inv_sigma;
    double c = eval_cdf_lut(z, lut_y, n_lut, z_max);
    uint64_t val = (uint64_t)o + (uint64_t)(c * (double)NON_MIN_FREQ);
    if (val > TOT_FREQ) val = TOT_FREQ;
    return (uint32_t)val;
}

static inline uint32_t eval_cum_bias(
    int o,
    double mu,
    double inv_sigma,
    const double *edges_ord,
    const double *lut_y,
    int n_lut,
    double z_max,
    double even_bias
) {
    if (even_bias == 0.0 || (o & 1) == 0 || o <= 0 || o >= 65536) {
        return eval_cum(o, mu, inv_sigma, edges_ord, lut_y, n_lut, z_max);
    }
    uint32_t c_prev = eval_cum(o - 1, mu, inv_sigma, edges_ord, lut_y, n_lut, z_max);
    uint32_t c_next = eval_cum(o + 1, mu, inv_sigma, edges_ord, lut_y, n_lut, z_max);
    uint32_t c_mid = eval_cum(o, mu, inv_sigma, edges_ord, lut_y, n_lut, z_max);
    double sgn = (o >= 32768) ? 1.0 : -1.0;
    int64_t val = (int64_t)c_mid + (int64_t)(sgn * even_bias * (double)(c_next - c_prev));
    if (val <= (int64_t)c_prev) val = (int64_t)c_prev + 1;
    if (val >= (int64_t)c_next) val = (int64_t)c_next - 1;
    return (uint32_t)val;
}

typedef struct {
    uint64_t low;
    uint64_t range;
    uint8_t *out_buf;
    size_t out_cap;
    size_t out_pos;
} RcEncState;

void rc_enc_init(RcEncState *st, uint8_t *out_buf, size_t out_cap) {
    st->low = 0ULL;
    st->range = 0xFFFFFFFFFFFFFFFFULL;
    st->out_buf = out_buf;
    st->out_cap = out_cap;
    st->out_pos = 0;
}

int rc_enc_push(
    RcEncState *st,
    const uint16_t *ord_arr,
    size_t n,
    const float *mu_arr,
    const float *sigma_arr,
    const double *edges_ord,
    const double *lut_y,
    int n_lut,
    double z_max,
    double even_bias
) {
    uint64_t low = st->low;
    uint64_t range = st->range;
    uint8_t *out_buf = st->out_buf;
    size_t out_cap = st->out_cap;
    size_t out_pos = st->out_pos;

    for (size_t i = 0; i < n; i++) {
        int o = (int)ord_arr[i];
        double mu = (double)mu_arr[i];
        double sig = (double)sigma_arr[i];
        double inv_s = 1.0 / (sig > 1e-12 ? sig : 1e-12);

        uint32_t c_lo = eval_cum_bias(o, mu, inv_s, edges_ord, lut_y, n_lut, z_max, even_bias);
        uint32_t c_hi = eval_cum_bias(o + 1, mu, inv_s, edges_ord, lut_y, n_lut, z_max, even_bias);
        uint64_t freq = (uint64_t)(c_hi - c_lo);
        if (freq == 0) freq = 1;

        uint64_t r_step = range >> TOT_SHIFT;
        low += (uint64_t)c_lo * r_step;
        range = freq * r_step;

        while ((low ^ (low + range)) < RC_TOP || range < RC_BOT) {
            if ((low ^ (low + range)) >= RC_TOP) {
                range = ((uint64_t)(-(int64_t)low)) & (RC_BOT - 1ULL);
            }
            if (out_pos >= out_cap) {
                st->low = low;
                st->range = range;
                st->out_pos = out_pos;
                return -1;
            }
            out_buf[out_pos++] = (uint8_t)(low >> 56);
            low <<= 8;
            range <<= 8;
        }
    }

    st->low = low;
    st->range = range;
    st->out_pos = out_pos;
    return 0;
}

int64_t rc_enc_finish(RcEncState *st) {
    uint64_t low = st->low;
    for (int k = 0; k < 8; k++) {
        if (st->out_pos >= st->out_cap) return -1;
        st->out_buf[st->out_pos++] = (uint8_t)(low >> 56);
        low <<= 8;
    }
    st->low = low;
    return (int64_t)st->out_pos;
}

typedef struct {
    uint64_t low;
    uint64_t range;
    uint64_t code;
    const uint8_t *in_buf;
    size_t in_len;
    size_t in_pos;
} RcDecState;

int rc_dec_init(RcDecState *st, const uint8_t *in_buf, size_t in_len) {
    if (in_len < 8) return -1;
    uint64_t code = 0ULL;
    for (int k = 0; k < 8; k++) {
        code = (code << 8) | (uint64_t)in_buf[k];
    }
    st->low = 0ULL;
    st->range = 0xFFFFFFFFFFFFFFFFULL;
    st->code = code;
    st->in_buf = in_buf;
    st->in_len = in_len;
    st->in_pos = 8;
    return 0;
}

int rc_dec_pull(
    RcDecState *st,
    size_t n,
    const float *mu_arr,
    const float *sigma_arr,
    const double *edges_ord,
    const double *lut_y,
    int n_lut,
    double z_max,
    double even_bias,
    uint16_t *out_ord
) {
    uint64_t low = st->low;
    uint64_t range = st->range;
    uint64_t code = st->code;
    const uint8_t *in_buf = st->in_buf;
    size_t in_len = st->in_len;
    size_t in_pos = st->in_pos;

    for (size_t i = 0; i < n; i++) {
        double mu = (double)mu_arr[i];
        double sig = (double)sigma_arr[i];
        double inv_s = 1.0 / (sig > 1e-12 ? sig : 1e-12);

        uint64_t r_step = range >> TOT_SHIFT;
        uint64_t target = (code - low) / r_step;
        if (target >= TOT_FREQ) target = TOT_FREQ - 1ULL;

        int lo = 0, hi = 65535;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            uint32_t cm = eval_cum_bias(mid, mu, inv_s, edges_ord, lut_y, n_lut, z_max, even_bias);
            if ((uint64_t)cm <= target) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        int o = lo;
        out_ord[i] = (uint16_t)o;

        uint32_t c_lo = eval_cum_bias(o, mu, inv_s, edges_ord, lut_y, n_lut, z_max, even_bias);
        uint32_t c_hi = eval_cum_bias(o + 1, mu, inv_s, edges_ord, lut_y, n_lut, z_max, even_bias);
        uint64_t freq = (uint64_t)(c_hi - c_lo);
        if (freq == 0) freq = 1;

        low += (uint64_t)c_lo * r_step;
        range = freq * r_step;

        while ((low ^ (low + range)) < RC_TOP || range < RC_BOT) {
            if ((low ^ (low + range)) >= RC_TOP) {
                range = ((uint64_t)(-(int64_t)low)) & (RC_BOT - 1ULL);
            }
            uint8_t b = (in_pos < in_len) ? in_buf[in_pos++] : 0;
            code = (code << 8) | (uint64_t)b;
            low <<= 8;
            range <<= 8;
        }
    }

    st->low = low;
    st->range = range;
    st->code = code;
    st->in_pos = in_pos;
    return 0;
}
