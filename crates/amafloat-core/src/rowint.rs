//! Grid codec for BF16 tensors that are integer codes times a shared scale.
//!
//! Quantization-aware-trained or post-quantized weights are often shipped as BF16
//! although every value is `bf16(code · scale)` with a small integer `code` and one
//! scale per *unit* of weights (Gemma 4 E2B: the audio tower is int2/int4 per row, the
//! vision tower int8 per row). The byte-plane codec sees ~10.5 bits/weight there;
//! storing the codes, the `f32` scales and the few values that do not fit costs about
//! the entropy of the codes (1.8 bits for int2, 6.3 for int8).
//!
//! A unit is one of three [`Layout`]s, tried on every tensor; the cheapest that fits wins:
//! - [`Layout::Row`]: one scale per row (per output channel);
//! - [`Layout::Col`]: one scale per column (per input channel);
//! - [`Layout::Group`]: one scale per `unit_len` consecutive weights of a row (32/64/128).
//!
//! Sections: `codes` (`code − code_min`, one byte per element in unit order, coded with
//! [`crate::varbit`]), `scales` (`f32` per unit), exceptions (row-major element index
//! `u32` and original BF16 bits `u16`).
//!
//! Decoding is `bf16_rne((code as f32) · scale)` per element (IEEE `f32` multiply, then
//! round to nearest even), then the exceptions are written over it. The encoder rebuilds
//! every value with exactly that rule and records each mismatch, so the result is
//! bit-exact whatever the fit.

use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::varbit::{self, EncodedVarBit};

/// Largest `|code|` the fitter accepts (int8 range).
pub const MAX_CODE: i64 = 128;
/// Group sizes tried for [`Layout::Group`].
pub const GROUP_SIZES: [usize; 3] = [32, 64, 128];
/// A layout is used only if at most this share of the values are exceptions.
const MAX_EXCEPTION_SHARE: f64 = 0.01;
/// Units sampled before fitting a whole tensor.
const SAMPLE_UNITS: usize = 16;

/// Which weights share one scale.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    Row,
    Col,
    Group,
}

pub struct EncodedRowInt {
    pub layout: Layout,
    pub rows: u64,
    pub cols: u64,
    /// Weights per unit: `cols` (row), `rows` (column) or the group size.
    pub unit_len: u64,
    pub code_min: i32,
    pub scales: Vec<f32>,
    pub codes: EncodedVarBit,
    pub exc_idx: Vec<u32>,
    pub exc_val: Vec<u16>,
}

impl EncodedRowInt {
    /// Bytes of all sections.
    pub fn encoded_bytes(&self) -> u64 {
        self.codes.encoded_bytes() + self.scales.len() as u64 * 4 + self.exc_idx.len() as u64 * 6
    }
}

/// `f32` to BF16 bits, round to nearest even (finite inputs).
#[inline]
pub fn bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

#[inline]
fn bf16_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

struct UnitFit {
    scale: f32,
    codes: Vec<i32>,
    misses: Vec<u32>,
}

/// Values that round to the BF16 value `b` lie within `±half` of it (half an ULP).
#[inline]
fn half_ulp(b: u16) -> Option<f64> {
    let e = ((b >> 7) & 0xff) as i32;
    (e != 0 && e != 0xff).then(|| 2f64.powi(e - 127 - 8))
}

fn fit_unit(unit: &[u16]) -> UnitFit {
    let finite = |b: u16| (b >> 7) & 0xff != 0xff;
    let s0 = unit.iter().filter(|&&b| b & 0x7fff != 0 && finite(b)).map(|&b| bf16_f32(b).abs()).fold(f32::INFINITY, f32::min);
    if !s0.is_finite() {
        // No usable non-zero value: every code is 0 and anything but +0 is an exception.
        let misses = unit.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(i, _)| i as u32).collect();
        return UnitFit { scale: 0.0, codes: vec![0; unit.len()], misses };
    }
    let mut best: Option<UnitFit> = None;
    // The smallest |value| is code ±d for some small d when code ±1 is absent (likely in
    // short groups). It is itself rounded to BF16, so the scale is then refined: each
    // value with its code allows an interval of scales (its BF16 rounding interval / code);
    // the scale is put where most intervals overlap, so stray values become exceptions
    // instead of dragging the fit, and the codes are recomputed until nothing improves.
    'd: for d in 1..=8 {
        let mut s = s0 as f64 / d as f64;
        let mut ends: Vec<(f64, i32)> = Vec::with_capacity(unit.len() * 2);
        for _ in 0..4 {
            let mut codes = Vec::with_capacity(unit.len());
            ends.clear();
            let mut wide = 0usize;
            for &b in unit {
                let v = bf16_f32(b) as f64;
                let mut c = if finite(b) { (v / s).round() as i64 } else { 0 };
                if c.abs() > MAX_CODE {
                    // Off the grid: code 0, so it becomes an exception.
                    wide += 1;
                    c = 0;
                }
                if c != 0
                    && let Some(h) = half_ulp(b)
                {
                    let (a, z) = ((v - h) / c as f64, (v + h) / c as f64);
                    ends.push((a.min(z), 1));
                    ends.push((a.max(z), -1));
                }
                codes.push(c as i32);
            }
            if wide as f64 > unit.len() as f64 * MAX_EXCEPTION_SHARE {
                break 'd; // larger d only makes the codes wider
            }
            // Sweep for the segment covered by the most intervals (starts before ends on ties).
            ends.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(y.1.cmp(&x.1)));
            let (mut cover, mut top, mut seg) = (0i32, 0i32, (s, s));
            for (k, &(x, e)) in ends.iter().enumerate() {
                cover += e;
                if e > 0 && cover > top {
                    top = cover;
                    seg = (x, ends.get(k + 1).map_or(x, |n| n.0));
                }
            }
            let next = (seg.0 + seg.1) / 2.0;
            let scale = next as f32;
            let misses: Vec<u32> =
                unit.iter().zip(&codes).enumerate().filter(|&(_, (&b, &c))| bf16_rne(c as f32 * scale) != b).map(|(i, _)| i as u32).collect();
            let done = misses.is_empty();
            let improved = best.as_ref().is_none_or(|f| misses.len() < f.misses.len());
            if improved {
                best = Some(UnitFit { scale, codes, misses });
            }
            if done {
                break 'd;
            }
            if !improved || next == s {
                break;
            }
            s = next;
        }
    }
    best.unwrap_or_else(|| UnitFit { scale: 0.0, codes: vec![0; unit.len()], misses: (0..unit.len() as u32).collect() })
}

/// Unit `u` of a BF16 `rows × cols` row-major tensor, read straight from its bytes.
fn unit_of(data: &[u8], layout: Layout, rows: usize, cols: usize, len: usize, u: usize) -> Vec<u16> {
    let at = |i: usize| u16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
    match layout {
        Layout::Row | Layout::Group => (u * len..(u + 1) * len).map(at).collect(),
        Layout::Col => (0..rows).map(|r| at(r * cols + u)).collect(),
    }
}

/// Fit every unit of one layout, giving up after a sample when it is not a grid.
/// Nothing the size of the tensor is allocated before the sample passes.
fn fit_units(data: &[u8], layout: Layout, rows: usize, cols: usize, len: usize) -> Option<Vec<UnitFit>> {
    let units = rows * cols / len;
    let step = units.div_ceil(SAMPLE_UNITS).max(1);
    let (mut sm, mut sn) = (0usize, 0usize);
    for u in (0..units).step_by(step) {
        sm += fit_unit(&unit_of(data, layout, rows, cols, len, u)).misses.len();
        sn += len;
    }
    if sm as f64 > sn as f64 * MAX_EXCEPTION_SHARE * 2.0 {
        return None;
    }
    let fits: Vec<UnitFit> = (0..units).into_par_iter().map(|u| fit_unit(&unit_of(data, layout, rows, cols, len, u))).collect();
    let misses: usize = fits.iter().map(|f| f.misses.len()).sum();
    (misses as f64 <= (rows * cols) as f64 * MAX_EXCEPTION_SHARE).then_some(fits)
}

fn build(layout: Layout, rows: usize, cols: usize, len: usize, fits: &[UnitFit], data: &[u8], block_size: u32) -> Result<Option<EncodedRowInt>> {
    let (cmin, cmax) = fits.iter().flat_map(|f| f.codes.iter()).fold((i32::MAX, i32::MIN), |(a, b), &c| (a.min(c), b.max(c)));
    if cmax - cmin > 255 {
        return Ok(None);
    }
    let mut syms = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(fits.len());
    let mut exc_idx = Vec::new();
    for (u, f) in fits.iter().enumerate() {
        scales.push(f.scale);
        syms.extend(f.codes.iter().map(|&c| (c - cmin) as u8));
        // Unit coordinates back to the row-major element index.
        exc_idx.extend(f.misses.iter().map(|&j| match layout {
            Layout::Row | Layout::Group => (u * len + j as usize) as u32,
            Layout::Col => (j as usize * cols + u) as u32,
        }));
    }
    exc_idx.sort_unstable();
    let exc_val = exc_idx.iter().map(|&i| u16::from_le_bytes([data[2 * i as usize], data[2 * i as usize + 1]])).collect();
    let codes = varbit::encode_bytes(&syms, 8, block_size)?;
    Ok(Some(EncodedRowInt { layout, rows: rows as u64, cols: cols as u64, unit_len: len as u64, code_min: cmin, scales, codes, exc_idx, exc_val }))
}

/// Fit `data` (BF16, `rows × cols`, row-major) as integer codes times shared scales,
/// trying every [`Layout`]. `None` if no layout fits.
pub fn encode(data: &[u8], rows: usize, cols: usize, block_size: u32) -> Result<Option<EncodedRowInt>> {
    ensure!(data.len() == rows * cols * 2, "rowint: size mismatch");
    let n = rows * cols;
    if rows == 0 || cols < 2 || n > u32::MAX as usize {
        return Ok(None);
    }
    let mut candidates = vec![(Layout::Row, cols)];
    candidates.extend(GROUP_SIZES.iter().filter(|&&g| g < cols && cols.is_multiple_of(g)).map(|&g| (Layout::Group, g)));
    if rows >= 2 {
        candidates.push((Layout::Col, rows));
    }
    let mut best: Option<EncodedRowInt> = None;
    for (layout, len) in candidates {
        let Some(fits) = fit_units(data, layout, rows, cols, len) else { continue };
        if let Some(e) = build(layout, rows, cols, len, &fits, data, block_size)?
            && best.as_ref().is_none_or(|b| e.encoded_bytes() < b.encoded_bytes())
        {
            best = Some(e);
        }
    }
    Ok(best)
}

/// Shape of an encoded tensor, as stored in the container.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub layout: Layout,
    pub rows: usize,
    pub cols: usize,
    pub unit_len: usize,
}

impl Shape {
    /// Check the fields against each other; returns the number of units.
    pub fn units(&self) -> Result<usize> {
        let n = self.rows.checked_mul(self.cols).ok_or_else(|| anyhow::anyhow!("rowint: shape overflow"))?;
        let want = match self.layout {
            Layout::Row => self.cols,
            Layout::Col => self.rows,
            Layout::Group => self.unit_len,
        };
        ensure!(self.unit_len > 0 && self.unit_len == want, "rowint: bad unit length {}", self.unit_len);
        ensure!(n.is_multiple_of(self.unit_len), "rowint: unit length does not divide the tensor");
        if self.layout == Layout::Group {
            ensure!(self.cols.is_multiple_of(self.unit_len), "rowint: group crosses a row");
        }
        Ok(n / self.unit_len)
    }
}

/// Rebuild the BF16 bytes from decoded code symbols, scales and exceptions.
pub fn decode(shape: Shape, syms: &[u8], code_min: i32, scales: &[f32], exc_idx: &[u32], exc_val: &[u16], out: &mut [u8]) -> Result<()> {
    let units = shape.units()?;
    let (n, len) = (shape.rows * shape.cols, shape.unit_len);
    ensure!(syms.len() == n && scales.len() == units, "rowint: section sizes do not match the shape");
    ensure!(out.len() == n * 2, "rowint: output size mismatch");
    ensure!(exc_idx.len() == exc_val.len(), "rowint: exception tables differ in length");
    let value = |sym: u8, scale: f32| bf16_rne((sym as i32 + code_min) as f32 * scale);
    match shape.layout {
        Layout::Row | Layout::Group => {
            out.par_chunks_mut(len * 2).zip(syms.par_chunks(len)).zip(scales.par_iter()).for_each(|((o, s), &scale)| {
                for (dst, &sym) in o.as_chunks_mut::<2>().0.iter_mut().zip(s) {
                    *dst = value(sym, scale).to_le_bytes();
                }
            });
        }
        Layout::Col => {
            let (rows, cols) = (shape.rows, shape.cols);
            out.par_chunks_mut(cols * 2).enumerate().for_each(|(r, o)| {
                for (c, dst) in o.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    *dst = value(syms[c * rows + r], scales[c]).to_le_bytes();
                }
            });
        }
    }
    for (&i, &v) in exc_idx.iter().zip(exc_val) {
        let i = i as usize;
        ensure!(i < n, "rowint: exception index {i} out of range");
        out[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::DEFAULT_BLOCK_SIZE;

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    /// `rows × cols` BF16 bytes: codes in `lo..=hi` times a random per-row scale.
    /// `rows × cols` BF16 bytes: codes in `lo..=hi` times a random scale per unit,
    /// where `unit(r, c)` names the unit of element (r, c).
    fn grid(rows: usize, cols: usize, lo: i64, hi: i64, seed: u64, unit: impl Fn(usize, usize) -> usize) -> Vec<u8> {
        let mut r = rng(seed);
        let scales: Vec<f32> = (0..rows * cols).map(|_| 1e-3 * (1.0 + (r() % 1000) as f32 / 37.0)).collect();
        let mut out = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows {
            for j in 0..cols {
                let c = lo + (r() % (hi - lo + 1) as u64) as i64;
                out.extend(bf16_rne(c as f32 * scales[unit(i, j)]).to_le_bytes());
            }
        }
        out
    }

    fn roundtrip(data: &[u8], rows: usize, cols: usize) -> EncodedRowInt {
        let e = encode(data, rows, cols, DEFAULT_BLOCK_SIZE).unwrap().expect("should fit");
        let mut syms = vec![0u8; rows * cols];
        varbit::decode_packed(&e.codes.view(), &mut syms).unwrap();
        let mut out = vec![0u8; data.len()];
        let shape = Shape { layout: e.layout, rows, cols, unit_len: e.unit_len as usize };
        decode(shape, &syms, e.code_min, &e.scales, &e.exc_idx, &e.exc_val, &mut out).unwrap();
        assert_eq!(out, data);
        e
    }

    #[test]
    fn int2_grid_is_exact_and_small() {
        let (rows, cols) = (64, 512);
        let data = grid(rows, cols, -2, 1, 7, |r, _| r);
        let e = roundtrip(&data, rows, cols);
        assert_eq!(e.layout, Layout::Row);
        assert!(e.exc_idx.is_empty());
        assert!(e.encoded_bytes() * 8 < (rows * cols * 3) as u64, "int2 should cost < 3 bits/weight");
    }

    #[test]
    fn int8_grid_with_exceptions_roundtrips() {
        let (rows, cols) = (32, 1024);
        let mut data = grid(rows, cols, -127, 127, 11, |r, _| r);
        // A few values off the grid: -0.0, a stray value, a NaN.
        for (i, v) in [(5usize, 0x8000u16), (777, 0x3f81), (4000, 0x7fc1)] {
            data[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        let e = roundtrip(&data, rows, cols);
        assert_eq!(e.layout, Layout::Row);
        assert!(!e.exc_idx.is_empty() && e.exc_idx.len() <= 8, "exceptions {:?}", e.exc_idx);
    }

    #[test]
    fn column_scales_are_detected() {
        let (rows, cols) = (256, 48);
        let mut data = grid(rows, cols, -8, 7, 21, |_, c| c);
        data[2 * 1000..2 * 1001].copy_from_slice(&0x8000u16.to_le_bytes());
        let e = roundtrip(&data, rows, cols);
        assert_eq!(e.layout, Layout::Col);
        assert_eq!(e.scales.len(), cols);
    }

    #[test]
    fn group_scales_are_detected() {
        let (rows, cols) = (16, 1024);
        let data = grid(rows, cols, -8, 7, 33, |r, c| r * (cols / 64) + c / 64);
        let e = roundtrip(&data, rows, cols);
        assert_eq!(e.layout, Layout::Group);
        assert_eq!(e.unit_len, 64);
    }

    #[test]
    fn ordinary_weights_are_rejected() {
        let mut r = rng(3);
        let data: Vec<u8> = (0..64 * 256).flat_map(|_| bf16_rne(((r() % 20001) as f32 - 10000.0) * 1.37e-6 + 1e-9).to_le_bytes()).collect();
        assert!(encode(&data, 64, 256, DEFAULT_BLOCK_SIZE).unwrap().is_none());
    }

    #[test]
    fn all_zero_rows() {
        let data = vec![0u8; 8 * 64 * 2];
        let e = roundtrip(&data, 8, 64);
        assert!(e.exc_idx.is_empty());
    }
}
