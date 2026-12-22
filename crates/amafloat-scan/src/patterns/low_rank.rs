//! A tile as a low-rank product plus a lossless residual (AmaBits `lowRank.ts`).

use serde_json::json;

use super::arith::{ALPHABET, Matrix, payload, residual, zero_bits};
use super::dtype::{Arith, round_f16};
use super::finding::Draft;
use super::stats::fixed;
use super::stats::{fx, overhead};

/// `±1` from a 32-bit xorshift.
fn signs(n: usize) -> Vec<f64> {
    let mut s = 0x51a7_b3c9u32;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            if s & 1 != 0 { 1.0 } else { -1.0 }
        })
        .collect()
}

/// Modified Gram-Schmidt on the columns of a row-major matrix.
fn orthonormalize(a: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        for k in 0..j {
            let dot = (0..rows).fold(0.0, |d, i| d + a[i * cols + k] * a[i * cols + j]);
            (0..rows).for_each(|i| a[i * cols + j] -= dot * a[i * cols + k]);
        }
        let norm = (0..rows).fold(0.0, |d, i| d + a[i * cols + j] * a[i * cols + j]).sqrt();
        let inverse = if norm > 1e-12 { 1.0 / norm } else { 0.0 };
        (0..rows).for_each(|i| a[i * cols + j] *= inverse);
    }
}

/// Cyclic Jacobi: eigenvalues (descending) and column eigenvectors of a symmetric `l × l`.
fn eigen(a: &[f64], l: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v = vec![0.0; l * l];
    (0..l).for_each(|i| v[i * l + i] = 1.0);
    for _ in 0..50 {
        let mut largest = 0f64;
        for p in 0..l.saturating_sub(1) {
            for q in p + 1..l {
                let apq = m[p * l + q];
                largest = largest.max(apq.abs());
                if apq.abs() <= 1e-10 {
                    continue;
                }
                let (app, aqq) = (m[p * l + p], m[q * l + q]);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                m[p * l + p] = app - t * apq;
                m[q * l + q] = aqq + t * apq;
                m[p * l + q] = 0.0;
                m[q * l + p] = 0.0;
                for r in (0..l).filter(|&r| r != p && r != q) {
                    let (arp, arq) = (m[r * l + p], m[r * l + q]);
                    m[r * l + p] = c * arp - s * arq;
                    m[p * l + r] = m[r * l + p];
                    m[r * l + q] = s * arp + c * arq;
                    m[q * l + r] = m[r * l + q];
                }
                for r in 0..l {
                    let (vrp, vrq) = (v[r * l + p], v[r * l + q]);
                    v[r * l + p] = c * vrp - s * vrq;
                    v[r * l + q] = s * vrp + c * vrq;
                }
            }
        }
        if largest <= 1e-10 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..l).collect();
    order.sort_by(|&a, &b| m[b * l + b].total_cmp(&m[a * l + a]));
    let values = order.iter().map(|&s| m[s * l + s].max(0.0)).collect();
    let mut vectors = vec![0.0; l * l];
    for (j, &src) in order.iter().enumerate() {
        (0..l).for_each(|r| vectors[r * l + j] = v[r * l + src]);
    }
    (values, vectors)
}

struct Tile {
    a: Vec<f32>,
    m: usize,
    n: usize,
}

impl Tile {
    /// `Q^T * A` (`cols × n`).
    fn project(&self, q: &[f64], cols: usize) -> Vec<f64> {
        let mut b = vec![0.0; cols * self.n];
        for (r, row) in self.a.chunks_exact(self.n).enumerate() {
            for j in 0..cols {
                let w = q[r * cols + j];
                if w == 0.0 {
                    continue;
                }
                b[j * self.n..(j + 1) * self.n].iter_mut().zip(row).for_each(|(o, &v)| *o += w * f64::from(v));
            }
        }
        b
    }

    /// `A * X` (`m × cols`).
    fn times(&self, x: &[f64], cols: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.m * cols];
        for (row, o) in self.a.chunks_exact(self.n).zip(out.chunks_exact_mut(cols)) {
            for (c, &v) in row.iter().enumerate() {
                let v = f64::from(v);
                if v == 0.0 {
                    continue;
                }
                o.iter_mut().zip(&x[c * cols..(c + 1) * cols]).for_each(|(o, &x)| *o += v * x);
            }
        }
        out
    }

    /// `A^T * Q` (`n × cols`).
    fn transposed_times(&self, q: &[f64], cols: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.n * cols];
        for (r, row) in self.a.chunks_exact(self.n).enumerate() {
            for (c, &v) in row.iter().enumerate() {
                let v = f64::from(v);
                if v == 0.0 {
                    continue;
                }
                out[c * cols..(c + 1) * cols].iter_mut().zip(&q[r * cols..(r + 1) * cols]).for_each(|(o, &q)| *o += v * q);
            }
        }
        out
    }
}

struct Best {
    k: usize,
    residual_bytes: f64,
    factor_bytes: f64,
    unique: usize,
    net_stored: f64,
    net_order0: f64,
    energy: f64,
}

pub(crate) fn detect(s: &Matrix) -> Option<Draft> {
    if s.sample_rows() < 32 || s.width < 32 {
        return None;
    }
    let block = s.longest().filter(|b| b.rows >= 32)?;
    let (m, n) = (block.rows.min(128), s.width.min(256));
    let mn = m * n;
    let mut tile = Tile { a: vec![0.0; mn], m, n };
    let mut bits = vec![0u32; mn];
    let (mut non_finite, mut frob) = (0usize, 0f64);
    for r in 0..m {
        for c in 0..n {
            let at = (block.sample + r) * s.width + c;
            let v = s.values[at];
            bits[r * n + c] = s.bits[at];
            if !v.is_finite() {
                non_finite += 1;
                continue;
            }
            let v64 = f64::from(v);
            if v64.abs() > 1e18 {
                return None;
            }
            tile.a[r * n + c] = v;
            frob += v64 * v64;
        }
    }
    if non_finite as f64 > mn as f64 * 0.02 || frob <= 1e-24 {
        return None;
    }

    // A cheap spectral probe first.
    let l0 = 6.min(m.min(n));
    let mut q = tile.times(&signs(n * l0), l0);
    orthonormalize(&mut q, m, l0);
    let z = tile.transposed_times(&q, l0);
    q = tile.times(&z, l0);
    orthonormalize(&mut q, m, l0);
    let probe = tile.project(&q, l0).iter().fold(0.0, |a, &v| a + v * v);
    if m.min(n) >= 64 && probe / frob < 0.22 {
        return None;
    }

    // Randomized SVD with two power iterations.
    let max_rank = 16.min(m.min(n) / 4);
    if max_rank < 1 {
        return None;
    }
    let l = m.min(n).min(max_rank + 8);
    let mut q = tile.times(&signs(n * l), l);
    orthonormalize(&mut q, m, l);
    for _ in 0..2 {
        let mut z = tile.transposed_times(&q, l);
        orthonormalize(&mut z, n, l);
        q = tile.times(&z, l);
        orthonormalize(&mut q, m, l);
    }
    let b = tile.project(&q, l);
    let mut gram = vec![0.0; l * l];
    for i in 0..l {
        for j in i..l {
            let dot = (0..n).fold(0.0, |d, c| d + b[i * n + c] * b[j * n + c]);
            (gram[i * l + j], gram[j * l + i]) = (dot, dot);
        }
    }
    let (values, vectors) = eigen(&gram, l);
    let sigma: Vec<f64> = values[..max_rank].iter().map(|v| v.sqrt()).collect();

    // Roy-Vetterli effective rank.
    let (mut used, mut spread) = (0.0, 0.0);
    for &x in &sigma {
        let p = x * x / frob;
        used += p;
        if p > 1e-12 {
            spread -= p * p.ln();
        }
    }
    let rest = (1.0 - used).max(0.0);
    if rest > 1e-12 {
        spread -= rest * (rest / (m.min(n) - max_rank).max(1) as f64).ln();
    }
    let effective = spread.exp();

    let factor_elem = if s.format == Arith::F32 { 4 } else { 2 };
    let quantize = |v: f64| if s.format == Arith::F32 { v as f32 } else { round_f16(v) };
    let mut u_hat = vec![0f32; m * max_rank];
    let mut v_hat = vec![0f32; n * max_rank];
    for j in 0..max_rank {
        if sigma[j] <= 1e-12 {
            continue;
        }
        let root = sigma[j].sqrt();
        let inverse = 1.0 / root;
        for r in 0..m {
            let acc = (0..l).fold(0.0, |a, t| a + q[r * l + t] * vectors[t * l + j]);
            u_hat[r * max_rank + j] = quantize(acc * root);
        }
        for c in 0..n {
            let acc = (0..l).fold(0.0, |a, t| a + b[t * n + c] * vectors[t * l + j]);
            v_hat[c * max_rank + j] = quantize(acc * inverse);
        }
    }

    let order0 = zero_bits(s.format, &bits) / 8.0;
    let stored = (0..m).fold(0.0, |a, r| a + s.row_stored[block.sample + r] * (n as f64 / s.width as f64));
    let mut recon = vec![0f32; mn];
    let mut built = 0;
    let mut best: Option<Best> = None;
    for k in [1, 2, 4, 8, 12, 16].into_iter().filter(|&k| k <= max_rank) {
        for j in built..k {
            for r in 0..m {
                let u = f64::from(u_hat[r * max_rank + j]);
                if u == 0.0 {
                    continue;
                }
                for (c, o) in recon[r * n..(r + 1) * n].iter_mut().enumerate() {
                    *o = (f64::from(*o) + u * f64::from(v_hat[c * max_rank + j])) as f32;
                }
            }
        }
        built = k;
        let mut hist = [0; ALPHABET];
        let extra = bits.iter().zip(&recon).map(|(&b, &r)| residual(s.format, b, s.format.round(f64::from(r)), &mut hist)).sum();
        let (total_bits, unique) = payload(&hist, mn, extra);
        let residual_bytes = total_bits / 8.0;
        let factor_bytes = (k * (m + n) * factor_elem) as f64;
        let table = overhead(unique, residual_bytes, 32.0, 2.0);
        let net_stored = stored - residual_bytes - factor_bytes - table;
        let net_order0 = order0 - residual_bytes - factor_bytes - table;
        if net_stored >= 16.0 && net_order0 >= 16.0 && best.as_ref().is_none_or(|b| net_stored > b.net_stored) {
            let energy = sigma[..k].iter().fold(0.0, |a, &x| a + x * x / frob).min(1.0);
            best = Some(Best { k, residual_bytes, factor_bytes, unique, net_stored, net_order0, energy });
        }
    }
    let best = best?;

    let full_total = (s.full_height * s.full_width) as f64;
    let tiles = full_total / mn as f64;
    let full_residual = best.residual_bytes * tiles;
    let full_table = overhead(best.unique, full_residual, 32.0, 2.0);
    let per_weight = |bytes: f64| bytes * 8.0 / mn as f64;
    let (res_bpw, factor_bpw, order0_bpw, base_bpw) = (per_weight(best.residual_bytes), per_weight(best.factor_bytes), per_weight(order0), per_weight(stored));
    let detector = "float_low_rank";
    let k = best.k;
    let energy = best.energy * 100.0;
    let total = s.stored_bytes as f64;
    Some(Draft {
        id: format!("{}:low_rank", s.tensor),
        family: format!("{detector}:{}:r{k}", s.encoding),
        partition: format!("{}:all", s.tensor),
        detector,
        category: "structure",
        title: format!("{} low-rank W ≈ U_{k}V_{k}ᵀ ({}% energy, r_eff={})", s.encoding, fixed(energy, 1), fixed(effective, 1)),
        description: format!(
            "Rank-{k} SVD tile ({m}×{n}) captures {}% of Frobenius energy. Lossless residual ({} b/w) + factors ({} b/w) beats order-0 ({} b/w) and stored ({} b/w).",
            fixed(energy, 1),
            fixed(res_bpw, 2),
            fixed(factor_bpw, 2),
            fixed(order0_bpw, 2),
            fixed(base_bpw, 2)
        ),
        location: format!("{} · tile ({}, 0) {m}×{n}", s.tensor, block.full),
        baseline: total,
        gross: (total - full_residual).max(0.0),
        overhead: best.factor_bytes * tiles + full_table,
        overhead_note: format!("Rank-{k} U/V factors ({} b/w) + {}-symbol table", fixed(factor_bpw, 2), best.unique),
        codec_hint: format!("Rank-{k} SVD + lossless residual rANS"),
        z: (best.net_order0 * 8.0 * 2.0 * std::f64::consts::LN_2).max(0.0).sqrt(),
        samples: mn as u64,
        coverage: (mn as f64 / full_total).min(1.0),
        method: "Randomized SVD + lossless W−UVᵀ residual vs stored & order-0",
        metrics: json!({ "rank": k, "tileRows": m, "tileCols": n, "energyCapturedPct": fx(energy, 2), "top1EnergyPct": fx(100.0 * sigma[0] * sigma[0] / frob, 2),
            "effectiveRank": fx(effective, 2), "residualBitsPerWeight": fx(res_bpw, 4), "factorBitsPerWeight": fx(factor_bpw, 4), "order0BitsPerWeight": fx(order0_bpw, 4),
            "baselineBitsPerWeight": fx(base_bpw, 4) }),
        target: json!({ "tensorName": s.tensor, "viewMode": { "kind": "exp_value" }, "row": block.full, "col": 0,
            "region": { "row": block.full, "col": 0, "height": m, "width": n } }),
        rounded_gross: true,
        ..Draft::default()
    })
}
