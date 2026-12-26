//! Statistics shared by the detectors; the formulas are AmaBits' `stats.ts`.

pub(crate) const MIN_Z: f64 = 4.5;
/// What a real entropy coder loses against the entropy, bits per symbol.
pub(crate) const RANS_LOSS: f64 = 0.015;

pub(crate) fn entropy(counts: &[u32], total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let inv = 1.0 / total as f64;
    counts.iter().filter(|&&c| c > 0).fold(0.0, |h, &c| {
        let p = f64::from(c) * inv;
        h - p * p.log2()
    })
}

pub(crate) fn binary_entropy(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 { 0.0 } else { -(p * p.log2() + (1.0 - p) * (1.0 - p).log2()) }
}

pub(crate) struct Joint {
    pub mi: f64,
    pub h_y_given_x: f64,
}

/// Mutual information of a `rows x cols` contingency table.
pub(crate) fn joint(table: &[u32], rows: usize, cols: usize, total: u64) -> Joint {
    if total == 0 {
        return Joint { mi: 0.0, h_y_given_x: 0.0 };
    }
    let inv = 1.0 / total as f64;
    let term = |h: f64, c: u32| {
        if c == 0 {
            return h;
        }
        let p = f64::from(c) * inv;
        h - p * p.log2()
    };
    let (mut row_sums, mut col_sums) = (vec![0u32; rows], vec![0u32; cols]);
    let mut h_xy = 0.0;
    for r in 0..rows {
        for c in 0..cols {
            let v = table[r * cols + c];
            row_sums[r] += v;
            col_sums[c] += v;
            h_xy = term(h_xy, v);
        }
    }
    let h_x = row_sums.into_iter().fold(0.0, term);
    let h_y = col_sums.into_iter().fold(0.0, term);
    Joint { mi: (h_x + h_y - h_xy).max(0.0), h_y_given_x: (h_xy - h_x).max(0.0) }
}

/// Likelihood-ratio G statistic to an equivalent Z score (Wilson-Hilferty).
pub(crate) fn chi_to_z(g: f64, df: f64) -> f64 {
    if !g.is_finite() || g <= 0.0 || df <= 0.0 {
        return 0.0;
    }
    if df == 1.0 {
        return g.sqrt();
    }
    let k = 2.0 / (9.0 * df);
    (((g / df).cbrt() - (1.0 - k)) / k.sqrt()).max(0.0)
}

fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let v = poly * (-z * z).exp();
    if x >= 0.0 { v } else { 2.0 - v }
}

pub(crate) fn log10_p(z: f64) -> f64 {
    let z = z.abs();
    if z == 0.0 {
        0.0
    } else if z <= 8.0 {
        erfc(z / std::f64::consts::SQRT_2).max(1e-300).log10()
    } else {
        (-(z * z) / 2.0 - (z * (2.0 * std::f64::consts::PI).sqrt()).ln() + std::f64::consts::LN_2) / std::f64::consts::LN_10
    }
}

pub(crate) fn p_display(log10: f64) -> String {
    if log10 >= -0.001 {
        "p = 1.0".into()
    } else if log10 >= -3.0 {
        format!("p = {:.3}", 10f64.powf(log10))
    } else if log10 >= -12.0 {
        let e = log10.floor();
        format!("p = {:.1}e{e}", 10f64.powf(log10 - e))
    } else {
        format!("p ≈ 10^{}", log10.round())
    }
}

/// `Math.round`: halves go up.
pub(crate) fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// Table, header and 4 bytes of framing per 64 KiB of stream.
pub(crate) fn overhead(symbols: usize, stream: f64, header: f64, per_entry: f64) -> f64 {
    header + symbols as f64 * per_entry + 16.0 + (stream.max(1.0) / 65536.0).ceil() * 4.0
}

/// Two 32-bit hashes of `bytes`, independent of where the slice comes from.
/// A metric rounded as AmaBits shows it.
pub(crate) fn fx(x: f64, places: usize) -> f64 {
    fixed(x, places).parse().unwrap_or(x)
}

/// JS `toFixed`: exact ties round away from zero, where Rust's formatting rounds them to even.
pub(crate) fn fixed(x: f64, places: usize) -> String {
    // A tie at `places` decimals is exactly an odd multiple of 2^-(places + 1).
    let y = x * 2f64.powi(places as i32 + 1);
    let x = match y.fract() == 0.0 && y.rem_euclid(2.0) == 1.0 {
        true if x > 0.0 => x.next_up(),
        true => x.next_down(),
        false => x,
    };
    format!("{x:.places$}")
}

/// `12,345`.
pub(crate) fn commas(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub(crate) fn hash_pair(bytes: &[u8]) -> u64 {
    let (mut a, mut b) = (0x811c_9dc5u32, 0x9e37_79b9u32);
    for (i, &x) in bytes.iter().enumerate() {
        a = (a ^ u32::from(x)).wrapping_mul(0x0100_0193);
        b ^= u32::from(x).wrapping_add(i as u32);
        b = (b ^ (b >> 16)).wrapping_mul(0x85eb_ca6b);
    }
    a = (a ^ (a >> 15)).wrapping_mul(0x2c1b_3c6d);
    b = (b ^ (b >> 13)).wrapping_mul(0xc2b2_ae35);
    u64::from(a) << 32 | u64::from(b)
}

/// Up to `wanted` of `total` positions, one at a pseudo-random place in each equal stretch.
///
/// A constant step would keep to one column whenever it is a multiple of the row length. The
/// places depend only on the arguments, so tensors of one size are read at the same positions.
pub(crate) fn spread(total: usize, wanted: usize, salt: u64) -> impl Iterator<Item = usize> {
    let n = wanted.min(total);
    (0..n).map(move |k| {
        let at = |k: usize| (k as u128 * total as u128 / n as u128) as usize;
        let (from, to) = (at(k), at(k + 1));
        // splitmix64
        let mut x = (k as u64 ^ salt << 32).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ x >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ x >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        from + ((x ^ x >> 31) % (to - from) as u64) as usize
    })
}

/// Order-preserving map of binary16 bits to `u16`.
pub(crate) fn ordered_f16(h: u16) -> u16 {
    if h & 0x8000 != 0 { !h } else { h ^ 0x8000 }
}

pub(crate) fn zigzag(n: i32) -> u16 {
    (if n >= 0 { n * 2 } else { -n * 2 - 1 }) as u16
}

pub(crate) fn f16_to_f32(h: u16) -> f64 {
    let (e, m) = (h >> 10 & 31, f64::from(h & 0x3ff));
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    match e {
        0 => sign * m * 2f64.powi(-24),
        31 if m == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        _ => sign * (1024.0 + m) * 2f64.powi(i32::from(e) - 25),
    }
}

#[cfg(test)]
mod fixed_tests {
    #[test]
    fn rounds_ties_like_js() {
        assert_eq!(super::fixed(65.625, 2), "65.63");
        assert_eq!(super::fixed(31.25, 1), "31.3");
        assert_eq!(super::fixed(-2.5, 0), "-3");
        assert_eq!(super::fixed(1.005, 2), "1.00"); // not a tie in binary
    }
}

#[cfg(test)]
mod spread_tests {
    use super::spread;

    #[test]
    fn covers_the_columns_of_a_matrix() {
        for (rows, cols) in [(14336usize, 4096usize), (4096, 4096), (4864, 896)] {
            let at: Vec<usize> = spread(rows * cols, 256, 1).collect();
            assert!(at.windows(2).all(|w| w[0] < w[1]) && at[255] < rows * cols);
            let columns: std::collections::HashSet<usize> = at.iter().map(|i| i % cols).collect();
            assert!(columns.len() > 200, "{rows}x{cols}: {} columns", columns.len());
        }
        assert_eq!(spread(5, 256, 1).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        assert_eq!(spread(0, 256, 1).count(), 0);
    }
}
