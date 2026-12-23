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

fn put_varint(out: &mut Vec<u8>, mut x: u32) {
    while x >= 0x80 {
        out.push(x as u8 | 0x80);
        x >>= 7;
    }
    out.push(x as u8);
}

fn varints(b: &[u8]) -> Result<Vec<u32>> {
    let (mut out, mut x, mut shift) = (Vec::new(), 0u64, 0);
    for &byte in b {
        ensure!(shift < 35, "delta: damaged residual stream");
        x |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            out.push(u32::try_from(x)?);
            (x, shift) = (0, 0);
        } else {
            shift += 7;
        }
    }
    ensure!(shift == 0, "delta: residual stream ends inside a number");
    Ok(out)
}

/// The residual as two byte streams for an entropy coder: gaps between the ascending
/// indices and zigzag values, both LEB128.
pub fn pack_residual(idx: &[u32], val: &[i16]) -> (Vec<u8>, Vec<u8>) {
    let (mut gaps, mut vals) = (Vec::new(), Vec::new());
    let mut prev = 0;
    for &i in idx {
        put_varint(&mut gaps, i - prev);
        prev = i;
    }
    for &v in val {
        let v = i32::from(v);
        put_varint(&mut vals, ((v << 1) ^ (v >> 31)) as u32);
    }
    (gaps, vals)
}

/// Inverse of [`pack_residual`].
pub fn unpack_residual(gaps: &[u8], vals: &[u8]) -> Result<(Vec<u32>, Vec<i16>)> {
    let mut at = 0u32;
    let idx = varints(gaps)?
        .into_iter()
        .map(|g| {
            at = at.checked_add(g)?;
            Some(at)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| anyhow::anyhow!("delta: index overflow"))?;
    let val = varints(vals)?.into_iter().map(|z| i16::try_from((z >> 1) as i32 ^ -((z & 1) as i32))).collect::<Result<Vec<_>, _>>()?;
    ensure!(idx.len() == val.len(), "delta: residual streams differ in length");
    Ok((idx, val))
}
