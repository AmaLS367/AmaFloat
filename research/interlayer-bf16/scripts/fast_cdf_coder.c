/*
 * Carryless 64-bit Range Encoder & Independent Decoder over all 65,536 sorted BF16 `ord` symbols.
 * Uses a 4096-entry piecewise-linear standardized CDF LUT on [-z_max, +z_max].
 * Total frequency T = 1 << 28; every symbol o in [0..65535] has freq >= 1 by construction:
 *   cum(o) = o + (uint32_t)((double)(T - 65536) * eval_lut((edge[o] - mu) / sigma))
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

/*
 * ord_arr: sorted BF16 ordinal symbols [0..65535] of length n.
 * edges_ord: length 65537 array of exact BF16 Voronoi bin boundaries in ord order.
 */
int64_t cdf_range_encode_c(
    const uint16_t *ord_arr,
    size_t n,
    const float *mu_arr,
    const float *sigma_arr,
    const double *edges_ord,
    const double *lut_y,
    int n_lut,
    double z_max,
    uint8_t *out_buf,
    size_t out_cap
) {
    uint64_t low = 0ULL;
    uint64_t range = 0xFFFFFFFFFFFFFFFFULL;
    size_t out_pos = 0;

    for (size_t i = 0; i < n; i++) {
        int o = (int)ord_arr[i];
        double mu = (double)mu_arr[i];
        double sig = (double)sigma_arr[i];
        double inv_s = 1.0 / (sig > 1e-12 ? sig : 1e-12);

        uint32_t c_lo = eval_cum(o, mu, inv_s, edges_ord, lut_y, n_lut, z_max);
        uint32_t c_hi = eval_cum(o + 1, mu, inv_s, edges_ord, lut_y, n_lut, z_max);
        uint64_t freq = (uint64_t)(c_hi - c_lo);
        if (freq == 0) freq = 1;

        uint64_t r_step = range >> TOT_SHIFT;
        low += (uint64_t)c_lo * r_step;
        range = freq * r_step;

        while ((low ^ (low + range)) < RC_TOP || range < RC_BOT) {
            if ((low ^ (low + range)) >= RC_TOP) {
                range = ((uint64_t)(-(int64_t)low)) & (RC_BOT - 1ULL);
            }
            if (out_pos >= out_cap) return -1;
            out_buf[out_pos++] = (uint8_t)(low >> 56);
            low <<= 8;
            range <<= 8;
        }
    }

    for (int k = 0; k < 8; k++) {
        if (out_pos >= out_cap) return -1;
        out_buf[out_pos++] = (uint8_t)(low >> 56);
        low <<= 8;
    }
    return (int64_t)out_pos;
}

int cdf_range_decode_c(
    const uint8_t *in_buf,
    size_t in_len,
    size_t n,
    const float *mu_arr,
    const float *sigma_arr,
    const double *edges_ord,
    const double *lut_y,
    int n_lut,
    double z_max,
    uint16_t *out_ord
) {
    if (in_len < 8) return -1;
    uint64_t code = 0ULL;
    size_t in_pos = 0;
    for (int k = 0; k < 8; k++) {
        code = (code << 8) | (uint64_t)in_buf[in_pos++];
    }
    uint64_t low = 0ULL;
    uint64_t range = 0xFFFFFFFFFFFFFFFFULL;

    for (size_t i = 0; i < n; i++) {
        double mu = (double)mu_arr[i];
        double sig = (double)sigma_arr[i];
        double inv_s = 1.0 / (sig > 1e-12 ? sig : 1e-12);

        uint64_t r_step = range >> TOT_SHIFT;
        uint64_t target = (code - low) / r_step;
        if (target >= TOT_FREQ) target = TOT_FREQ - 1ULL;

        /* 16-step binary search on o in [0..65535] */
        int lo = 0, hi = 65535;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            uint32_t cm = eval_cum(mid, mu, inv_s, edges_ord, lut_y, n_lut, z_max);
            if ((uint64_t)cm <= target) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        int o = lo;
        out_ord[i] = (uint16_t)o;

        uint32_t c_lo = eval_cum(o, mu, inv_s, edges_ord, lut_y, n_lut, z_max);
        uint32_t c_hi = eval_cum(o + 1, mu, inv_s, edges_ord, lut_y, n_lut, z_max);
        uint64_t freq = (uint64_t)(c_hi - c_lo);
        if (freq == 0) freq = 1;

        low += (uint64_t)c_lo * r_step;
        range = freq * r_step;

        while ((low ^ (low + range)) < RC_TOP || range < RC_BOT) {
            if ((low ^ (low + range)) >= RC_TOP) {
                range = ((uint64_t)(-(int64_t)low)) & (RC_BOT - 1ULL);
            }
            uint8_t b = (in_pos < in_len) ? in_buf[in_pos++] : 0;
            low <<= 8;
            range <<= 8;
            code = (code << 8) | (uint64_t)b;
        }
    }
    return 0;
}
