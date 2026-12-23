//! A tensor stored as a rank-1 edit of a base tensor plus the values the edit misses.
//!
//! Every decoder (CPU and GPU) repeats the same arithmetic per element:
//! `p = fma(u[i], v[j], base[i][j])` in f32, `q = round_bf16(p)` (nearest even),
//! `w = unord(ord(q) + r)`. What this cannot express (`-0.0`, non-finite predictions,
//! differences beyond `i16`) is stored as raw bits.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::hgemv::bf16_to_f32;

/// Sign-magnitude BF16 bits as an ordered integer (`-0.0` and `0.0` are both 0).
#[inline]
pub fn ord(b: u16) -> i32 {
    let m = i32::from(b & 0x7fff);
    if b & 0x8000 != 0 { -m } else { m }
}

/// Inverse of [`ord`] for `|o| <= 0x7fff`.
#[inline]
pub fn unord(o: i32) -> u16 {
    if o < 0 { (-o) as u16 | 0x8000 } else { o as u16 }
}

/// f32 to BF16, nearest even. Finite inputs only.
#[inline]
fn round_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(((b >> 16) & 1) + 0x7fff) >> 16) as u16
}

/// The BF16 value the rank-1 edit predicts for one element.
#[inline]
pub fn predict(base: u16, u: f32, v: f32) -> u16 {
    round_bf16(u.mul_add(v, bf16_to_f32(base)))
}

/// `Some(r)` with `unord(ord(predict) + r) == target`, `None` when only raw bits will do.
#[inline]
fn residual(base: u16, u: f32, v: f32, target: u16) -> Option<i16> {
    let p = u.mul_add(v, bf16_to_f32(base));
    // NaN payloads are not the same on every GPU.
    if !p.is_finite() {
        return None;
    }
    let q = round_bf16(p);
    let r = i16::try_from(ord(target) - ord(q)).ok()?;
    (unord(ord(q) + i32::from(r)) == target).then_some(r)
}

/// An `n x k` BF16 matrix relative to its base. Indices are row-major and ascending.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorDelta {
    pub n: usize,
    pub k: usize,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    /// Elements with a nonzero residual, and the residual.
    pub idx: Vec<u32>,
    pub val: Vec<i16>,
    /// Elements stored as raw bits.
    pub exc: Vec<(u32, u16)>,
}

fn diff(base: u16, target: u16) -> f32 {
    let d = bf16_to_f32(target) - bf16_to_f32(base);
    if d.is_finite() { d } else { 0.0 }
}

/// Weight of an element in the fit: an error matters relative to the target's ulp.
fn weight(target: u16) -> f64 {
    let e = i32::from((target >> 7) & 0xff).max(1);
    f64::powi(2.0, 2 * (134 - e))
}

/// Least squares of `target - base` over one side of the factors, each error counted in
/// ulps of its target. Plain least squares is ruled by the rounding of the large values
/// and leaves the small ones off by one.
fn refine(base: &[u16], target: &[u16], k: usize, u: &mut [f64], v: &mut [f64]) {
    for _ in 0..3 {
        u.par_iter_mut().enumerate().for_each(|(i, u)| {
            let (mut a, mut b) = (0.0, 0.0);
            for (j, &v) in v.iter().enumerate() {
                let at = i * k + j;
                let w = weight(target[at]);
                a += w * f64::from(diff(base[at], target[at])) * v;
                b += w * v * v;
            }
            if b > 0.0 {
                *u = a / b;
            }
        });
        v.par_iter_mut().enumerate().for_each(|(j, v)| {
            let (mut a, mut b) = (0.0, 0.0);
            for (i, &u) in u.iter().enumerate() {
                let at = i * k + j;
                let w = weight(target[at]);
                a += w * f64::from(diff(base[at], target[at])) * u;
                b += w * u * u;
            }
            if b > 0.0 {
                *v = a / b;
            }
        });
    }
}

/// Rank-1 approximation of `target - base`: power iteration, then [`refine`].
fn rank1(base: &[u16], target: &[u16], n: usize, k: usize) -> (Vec<f32>, Vec<f32>) {
    let row = |i: usize| (&base[i * k..(i + 1) * k], &target[i * k..(i + 1) * k]);
    let norm = |i: usize| {
        let (b, t) = row(i);
        b.iter().zip(t).map(|(&b, &t)| f64::from(diff(b, t)).powi(2)).sum::<f64>()
    };
    let start = (0..n).into_par_iter().map(|i| (norm(i), i)).reduce(|| (0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
    if start.0 == 0.0 {
        return (vec![0.0; n], vec![0.0; k]);
    }
    let (b, t) = row(start.1);
    let mut v: Vec<f64> = b.iter().zip(t).map(|(&b, &t)| f64::from(diff(b, t))).collect();
    let mut u = vec![0.0f64; n];
    for _ in 0..8 {
        let vv: f64 = v.iter().map(|x| x * x).sum();
        u.par_iter_mut().enumerate().for_each(|(i, u)| {
            let (b, t) = row(i);
            *u = b.iter().zip(t).zip(&v).map(|((&b, &t), v)| f64::from(diff(b, t)) * v).sum::<f64>() / vv;
        });
        let uu: f64 = u.iter().map(|x| x * x).sum();
        v = (0..n)
            .into_par_iter()
            .fold(
                || vec![0.0f64; k],
                |mut acc, i| {
                    let (b, t) = row(i);
                    for ((a, &b), &t) in acc.iter_mut().zip(b).zip(t) {
                        *a += f64::from(diff(b, t)) * u[i];
                    }
                    acc
                },
            )
            .reduce(|| vec![0.0f64; k], |a, b| a.iter().zip(&b).map(|(a, b)| a + b).collect());
        for x in &mut v {
            *x /= uu;
        }
    }
    refine(base, target, k, &mut u, &mut v);
    (u.iter().map(|&x| x as f32).collect(), v.iter().map(|&x| x as f32).collect())
}

impl TensorDelta {
    pub fn encode(base: &[u16], target: &[u16], n: usize, k: usize) -> Result<Self> {
        ensure!(base.len() == n * k && target.len() == n * k, "delta: {n} x {k} needs {} values", n * k);
        ensure!(u32::try_from(n * k).is_ok(), "delta: tensor too large");
        let (u, v) = rank1(base, target, n, k);
        type Rows = (Vec<u32>, Vec<i16>, Vec<(u32, u16)>);
        let rows: Vec<Rows> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut out: Rows = Default::default();
                for (j, &vj) in v.iter().enumerate() {
                    let at = i * k + j;
                    match residual(base[at], u[i], vj, target[at]) {
                        Some(0) => {}
                        Some(r) => {
                            out.0.push(at as u32);
                            out.1.push(r);
                        }
                        None => out.2.push((at as u32, target[at])),
                    }
                }
                out
            })
            .collect();
        let mut d = Self { n, k, u, v, idx: Vec::new(), val: Vec::new(), exc: Vec::new() };
        for (idx, val, exc) in rows {
            d.idx.extend(idx);
            d.val.extend(val);
            d.exc.extend(exc);
        }
        Ok(d)
    }

    /// Rebuild the target from its base.
    pub fn apply(&self, base: &[u16], out: &mut [u16]) -> Result<()> {
        let len = self.n * self.k;
        ensure!(base.len() == len && out.len() == len, "delta: {} x {} needs {len} values", self.n, self.k);
        ensure!(self.u.len() == self.n && self.v.len() == self.k && self.idx.len() == self.val.len(), "delta: damaged");
        ensure!(self.idx.iter().chain(self.exc.iter().map(|(i, _)| i)).all(|&i| (i as usize) < len), "delta: index out of range");
        out.par_chunks_mut(self.k.max(1)).enumerate().for_each(|(i, row)| {
            for (j, w) in row.iter_mut().enumerate() {
                *w = predict(base[i * self.k + j], self.u[i], self.v[j]);
            }
        });
        for (&i, &r) in self.idx.iter().zip(&self.val) {
            let o = ord(out[i as usize]) + i32::from(r);
            ensure!(o.abs() <= 0x7fff, "delta: damaged residual");
            out[i as usize] = unord(o);
        }
        for &(i, w) in &self.exc {
            out[i as usize] = w;
        }
        Ok(())
    }
}

/// Lanes of a GPU row walk.
const LANES: usize = 32;
/// Residual byte of an entry followed by the raw weight.
const RAW: i8 = -128;

/// The residual in the order the `hgemv2` kernel reads a row: lane `l` owns the 8-value
/// chunks `l + 32 c`, and `p = 8 c + e` is the position of a value in that sequence.
#[derive(Debug, Clone)]
pub struct DeltaLayout {
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    /// First entry of each row.
    pub row_base: Vec<u32>,
    /// `[n][33]`: lane `l` of row `i` reads `row_base[i] + rel[i * 33 + l] ..  + rel[.. + 1]`.
    pub rel: Vec<u16>,
    /// `p | (residual as u8) << 8`; residual -128: the next entry is the raw BF16 weight.
    pub ent: Vec<u16>,
}

/// GPU layout of `d`; `base` supplies the predictions of the values stored raw.
pub fn layout(d: &TensorDelta, base: &[u16]) -> Result<DeltaLayout> {
    let (n, k) = (d.n, d.k);
    ensure!(k.is_multiple_of(256) && k > 0 && k <= LANES * 256, "delta layout: K = {k} (a multiple of 256, at most {})", LANES * 256);
    ensure!(base.len() == n * k, "delta layout: base size");
    let mut res = vec![0i16; n * k];
    let mut raw = std::collections::HashMap::new();
    for (&i, &r) in d.idx.iter().zip(&d.val) {
        *res.get_mut(i as usize).ok_or_else(|| anyhow::anyhow!("delta: index out of range"))? = r;
    }
    for &(i, w) in &d.exc {
        ensure!((i as usize) < n * k, "delta: index out of range");
        raw.insert(i as usize, w);
    }
    let mut l = DeltaLayout { u: d.u.clone(), v: d.v.clone(), row_base: Vec::with_capacity(n), rel: Vec::with_capacity(n * (LANES + 1)), ent: Vec::new() };
    for i in 0..n {
        let first = l.ent.len();
        l.row_base.push(u32::try_from(first)?);
        for lane in 0..LANES {
            l.rel.push(u16::try_from(l.ent.len() - first)?);
            for c in 0..k / 256 {
                for e in 0..8 {
                    let at = i * k + (lane + LANES * c) * 8 + e;
                    let p = (c * 8 + e) as u16;
                    let r = res[at];
                    let full = raw
                        .get(&at)
                        .copied()
                        .or_else(|| (!(-127..=127).contains(&r)).then(|| unord(ord(predict(base[at], d.u[i], d.v[at - i * k])) + i32::from(r))));
                    if let Some(w) = full {
                        l.ent.push(p | u16::from(RAW as u8) << 8);
                        l.ent.push(w);
                    } else if r != 0 {
                        l.ent.push(p | u16::from(r as i8 as u8) << 8);
                    }
                }
            }
        }
        l.rel.push(u16::try_from(l.ent.len() - first)?);
    }
    Ok(l)
}

/// Decode one row the way the kernel walks it (one cursor per lane).
pub fn decode_row(l: &DeltaLayout, base: &[u16], k: usize, row: usize, out: &mut [u16]) {
    for lane in 0..LANES {
        let at = |x: usize| l.row_base[row] as usize + l.rel[row * (LANES + 1) + x] as usize;
        let (mut cur, end) = (at(lane), at(lane + 1));
        for p in 0..k / 256 * 8 {
            let col = (lane + LANES * (p / 8)) * 8 + p % 8;
            let mut w = predict(base[row * k + col], l.u[row], l.v[col]);
            if cur < end && (l.ent[cur] & 0xff) as usize == p {
                let r = (l.ent[cur] >> 8) as u8 as i8;
                cur += 1;
                if r == RAW {
                    w = l.ent[cur];
                    cur += 1;
                } else {
                    w = unord(ord(w) + i32::from(r));
                }
            }
            out[col] = w;
        }
    }
}
