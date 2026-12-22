//! Grid codec for BF16 tensors that are codes of a small codebook times a shared scale.
//!
//! Quantization-aware-trained or post-quantized weights are often shipped as BF16
//! although every value is `bf16(code · scale)` with a small integer `code` and one
//! scale per *unit* of weights (Gemma 4 E2B: the audio tower is int2/int4 per row, the
//! vision tower int8 per row). The byte-plane codec sees ~10.5 bits/weight there;
//! storing the codes, the `f32` scales and the few values that do not fit costs about
//! the entropy of the codes (1.8 bits for int2, 6.3 for int8).
//!
//! A unit (the weights sharing one scale) is a tile of the matrix, by [`Layout`]; the
//! layouts and [`Codebook`]s are tried on every tensor and the cheapest fit wins:
//! - [`Layout::Row`]: one scale per row (per output channel);
//! - [`Layout::Col`]: one scale per column (per input channel);
//! - [`Layout::Group`]: one scale per `unit_len` consecutive weights of a row (32/64/128);
//!   the last group of a row is shorter when `unit_len` does not divide it (GPTQ);
//! - [`Layout::Tile`]: one scale per `tile_h × unit_len` tile (FP8 blocks of 128 × 128,
//!   MXFP4 groups of 32 down a column); edge tiles are smaller.
//!
//! Units are numbered row-major over the tiles; a unit's elements are row-major within it.
//!
//! Codebooks: [`Codebook::Int`] (integer codes, value `code · scale`), [`Codebook::E4m3`]
//! (FP8 E4M3, FP8 checkpoints dequantized to BF16) and [`Codebook::E2m1`] (FP4, MXFP4 /
//! NVFP4). For the float codebooks the symbol is the FP8 / FP4 bit pattern.
//!
//! `-0.0` (which `code · scale` cannot produce) gets its own symbol when it occurs, so
//! fake-quantized tensors full of negative zeros need no exceptions for them.
//!
//! Codes are stored as one byte per element, `code − code_min`, or `code − offset[unit]`
//! when the units' code ranges differ too much for one byte (asymmetric GPTQ: each group
//! has its own zero point). Symbol 255 stands for `-0.0` when the tensor has any.
//!
//! Sections: `codes` (the code bytes in unit order, coded with
//! [`crate::varbit`]), `scales` (`f32` per unit), exceptions (row-major element index
//! `u32` and original BF16 bits `u16`).
//!
//! Decoding is `bf16_rne(value(code) · scale)` per element (IEEE `f32` multiply, then
//! round to nearest even), then the exceptions are written over it. The encoder rebuilds
//! every value with exactly that rule and records each mismatch, so the result is
//! bit-exact whatever the fit.

use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::varbit::{self, EncodedVarBit};

/// Largest `|code|` the fitter accepts (int8 range).
pub const MAX_CODE: i64 = 255;
/// Code symbol of `-0.0`.
pub const NEG_ZERO_SYM: u8 = 255;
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
    Tile,
}

/// What a code stands for.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Codebook {
    /// The integer `code` (stored as `code − code_min` or `code − offset[unit]`).
    #[default]
    Int,
    /// FP8 E4M3 (OCP "fn": no infinities, NaN at 0x7f / 0xff, max 448).
    E4m3,
    /// FP4 E2M1: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}.
    E2m1,
}

impl Codebook {
    pub fn is_int(&self) -> bool {
        *self == Codebook::Int
    }

    /// Value of float-codebook symbol `sym` (NaN for NaN patterns).
    pub fn value(self, sym: u8) -> f32 {
        match self {
            Codebook::Int => sym as f32,
            Codebook::E4m3 => {
                let (s, e, m) = (sym >> 7, ((sym >> 3) & 0xf) as i32, (sym & 7) as f32);
                if e == 15 && m == 7.0 {
                    return f32::NAN;
                }
                let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
                if s == 1 { -v } else { v }
            }
            Codebook::E2m1 => {
                const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let v = V[(sym & 7) as usize];
                if sym & 8 != 0 { -v } else { v }
            }
        }
    }

    /// Symbols (index) of a float codebook and their values: 256 for E4M3, 16 for E2M1.
    fn table(self) -> Vec<f32> {
        let n = if self == Codebook::E2m1 { 16 } else { 256 };
        (0..n).map(|i| self.value(i as u8)).collect()
    }
}

pub struct EncodedRowInt {
    pub layout: Layout,
    pub codebook: Codebook,
    pub rows: u64,
    pub cols: u64,
    /// Unit width: `cols` (row), `rows` (column), the group size or the tile width.
    pub unit_len: u64,
    /// Tile height ([`Layout::Tile`] only, else 0).
    pub tile_h: u64,
    pub code_min: i32,
    /// Per-unit code offsets, used instead of `code_min` when one byte cannot span all units.
    pub offsets: Option<Vec<i16>>,
    /// Whether symbol [`NEG_ZERO_SYM`] stands for `-0.0`.
    pub neg_zero: Option<u8>,
    pub scales: Vec<f32>,
    pub codes: EncodedVarBit,
    pub exc_idx: Vec<u32>,
    pub exc_val: Vec<u16>,
}

/// What a fit is judged by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Bytes as stored in a file (codes entropy-coded).
    Coded,
    /// Bytes in VRAM: codes packed at a fixed 2, 4 or 8 bits by the largest symbol.
    Packed,
}

/// Bits per code when packed at a fixed width, by the largest symbol.
pub fn packed_bits(syms_max: u8) -> u32 {
    if syms_max < 4 {
        2
    } else if syms_max < 16 {
        4
    } else {
        8
    }
}

impl EncodedRowInt {
    /// Bytes of a fit by `metric` (`syms_max`: largest code symbol, for [`Metric::Packed`]).
    pub fn bytes_by(&self, metric: Metric, syms_max: u8) -> u64 {
        match metric {
            Metric::Coded => self.encoded_bytes(),
            Metric::Packed => {
                let n = self.rows * self.cols;
                let offs = self.offsets.as_ref().map_or(0, |o| o.len() as u64 * 2);
                (n * packed_bits(syms_max) as u64).div_ceil(8) + self.scales.len() as u64 * 4 + offs + self.exc_idx.len() as u64 * 6
            }
        }
    }

    /// Bytes of all sections.
    pub fn encoded_bytes(&self) -> u64 {
        let offs = self.offsets.as_ref().map_or(0, |o| o.len() as u64 * 2);
        self.codes.encoded_bytes() + self.scales.len() as u64 * 4 + offs + self.exc_idx.len() as u64 * 6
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

/// Code of a `-0.0` value in a [`UnitFit`].
const NEG_ZERO: i32 = i32::MIN;
const NEG_ZERO_BITS: u16 = 0x8000;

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

fn fit_unit(unit: &[u16], cb: Codebook) -> UnitFit {
    if cb.is_int() { fit_unit_int(unit) } else { fit_unit_float(unit, cb) }
}

/// Fit a float codebook: `bf16_rne(value(sym) · scale)`. The largest |value| is the
/// value of some symbol times the scale; every positive codebook value is tried for it,
/// largest first (dequantizers usually map the block maximum to the largest one), then the
/// scale is refined like the integer fit.
fn fit_unit_float(unit: &[u16], cb: Codebook) -> UnitFit {
    let finite = |b: u16| (b >> 7) & 0xff != 0xff;
    let table = cb.table();
    // Sorted (value, symbol) of the finite non-negative values, for nearest lookups.
    let mut pos: Vec<(f32, u8)> = table.iter().enumerate().filter(|(_, v)| v.is_finite() && v.is_sign_positive()).map(|(i, &v)| (v, i as u8)).collect();
    pos.sort_by(|a, b| a.0.total_cmp(&b.0));
    pos.dedup_by(|a, b| a.0 == b.0);
    let neg_bit = if cb == Codebook::E2m1 { 8u8 } else { 0x80 };
    let nearest = |x: f64| -> u8 {
        let a = x.abs() as f32;
        let i = pos.partition_point(|p| p.0 < a);
        let sym = match (i.checked_sub(1).map(|j| pos[j]), pos.get(i)) {
            (Some(l), Some(h)) => {
                if a - l.0 <= h.0 - a {
                    l.1
                } else {
                    h.1
                }
            }
            (Some(l), None) => l.1,
            (None, Some(h)) => h.1,
            (None, None) => 0,
        };
        if x.is_sign_negative() { sym | neg_bit } else { sym }
    };
    let vmax = unit.iter().filter(|&&b| finite(b)).map(|&b| bf16_f32(b).abs()).fold(0f32, f32::max);
    let check = |codes: &[u8], scale: f32| -> Vec<u32> {
        unit.iter().zip(codes).enumerate().filter(|&(_, (&b, &c))| bf16_rne(table[c as usize] * scale) != b).map(|(i, _)| i as u32).collect()
    };
    if vmax == 0.0 {
        let codes: Vec<u8> = unit.iter().map(|&b| if b == NEG_ZERO_BITS { neg_bit } else { 0 }).collect();
        let misses = check(&codes, 0.0);
        return UnitFit { scale: 0.0, codes: codes.into_iter().map(i32::from).collect(), misses };
    }
    let mut best: Option<(Vec<u8>, f32, Vec<u32>)> = None;
    let mut ends: Vec<(f64, i32)> = Vec::with_capacity(unit.len() * 2);
    'c: for &(c, _) in pos.iter().rev().filter(|p| p.0 > 0.0) {
        let mut s = vmax as f64 / c as f64;
        for _ in 0..3 {
            let codes: Vec<u8> = unit.iter().map(|&b| if finite(b) { nearest(bf16_f32(b) as f64 / s) } else { 0 }).collect();
            let scale = s as f32;
            let misses = check(&codes, scale);
            let done = misses.is_empty();
            let improved = best.as_ref().is_none_or(|b| misses.len() < b.2.len());
            if improved {
                best = Some((codes.clone(), scale, misses));
            }
            if done {
                break 'c;
            }
            if !improved {
                break;
            }
            // Refine: the scale where most values' allowed intervals overlap.
            ends.clear();
            for (&b, &k) in unit.iter().zip(&codes) {
                let q = table[k as usize] as f64;
                if q != 0.0
                    && let Some(h) = half_ulp(b)
                {
                    let v = bf16_f32(b) as f64;
                    let (a, z) = ((v - h) / q, (v + h) / q);
                    ends.push((a.min(z), 1));
                    ends.push((a.max(z), -1));
                }
            }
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
            if next == s {
                break;
            }
            s = next;
        }
    }
    let (codes, scale, misses) = best.expect("at least one candidate");
    UnitFit { scale, codes: codes.into_iter().map(i32::from).collect(), misses }
}

fn fit_unit_int(unit: &[u16]) -> UnitFit {
    let finite = |b: u16| (b >> 7) & 0xff != 0xff;
    let s0 = unit.iter().filter(|&&b| b & 0x7fff != 0 && finite(b)).map(|&b| bf16_f32(b).abs()).fold(f32::INFINITY, f32::min);
    if !s0.is_finite() {
        // No usable non-zero value: every code is 0 and anything but +0 is an exception.
        let misses = unit.iter().enumerate().filter(|&(_, &b)| b != 0 && b != NEG_ZERO_BITS).map(|(i, _)| i as u32).collect();
        let codes = unit.iter().map(|&b| if b == NEG_ZERO_BITS { NEG_ZERO } else { 0 }).collect();
        return UnitFit { scale: 0.0, codes, misses };
    }
    let mut best: Option<(f64, UnitFit)> = None;
    // The smallest |value| is code ±d for some small d when code ±1 is absent (likely in
    // short groups). It is itself rounded to BF16, so the scale is then refined: each
    // value with its code allows an interval of scales (its BF16 rounding interval / code);
    // the scale is put where most intervals overlap, so stray values become exceptions
    // instead of dragging the fit, and the codes are recomputed until nothing improves.
    // Second family of starting points: the smallest gap between distinct values, which is
    // one code step whenever two neighbouring codes occur (asymmetric grids rarely hold ±1).
    let mut vals: Vec<f32> = unit.iter().filter(|&&b| finite(b)).map(|&b| bf16_f32(b)).collect();
    vals.sort_unstable_by(f32::total_cmp);
    vals.dedup();
    let gap = vals.windows(2).map(|w| w[1] - w[0]).filter(|&g| g > 0.0).fold(f32::INFINITY, f32::min);
    let starts = (1..=8).map(|d| s0 as f64 / d as f64).chain(gap.is_finite().then_some(gap as f64));
    // A finer grid never misses more (code 2c at half the scale), so fits are ranked by
    // their cost in bits: an exception costs 48, a code about log2 of the codes' range.
    let cost = |codes: &[i32], misses: usize| {
        let (lo, hi) = codes.iter().fold((0, 0), |(a, b), &c| (a.min(c), b.max(c)));
        // A unit's codes must fit one byte.
        if hi - lo > 255 { f64::INFINITY } else { misses as f64 * 48.0 + unit.len() as f64 * ((hi - lo + 1) as f64).log2() }
    };
    'd: for start in starts {
        let mut s = start;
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
                continue 'd; // too many values off this grid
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
            let misses: Vec<u32> = unit
                .iter()
                .zip(&codes)
                .enumerate()
                .filter(|&(_, (&b, &c))| bf16_rne(c as f32 * scale) != b && !(b == NEG_ZERO_BITS && c == 0))
                .map(|(i, _)| i as u32)
                .collect();
            let done = misses.is_empty();
            let c = cost(&codes, misses.len());
            let improved = c.is_finite() && best.as_ref().is_none_or(|(bc, _)| c < *bc);
            if improved {
                best = Some((c, UnitFit { scale, codes, misses }));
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
    let mut f = best.map(|(_, f)| f).unwrap_or_else(|| UnitFit { scale: 0.0, codes: vec![0; unit.len()], misses: (0..unit.len() as u32).collect() });
    for (c, &b) in f.codes.iter_mut().zip(unit) {
        if b == NEG_ZERO_BITS && *c == 0 {
            *c = NEG_ZERO;
        }
    }
    f
}

/// Geometry of the units of a tensor: tiles of `th × tw` over a `rows × cols` matrix.
#[derive(Clone, Copy, Debug)]
struct Tiles {
    rows: usize,
    cols: usize,
    th: usize,
    tw: usize,
}

impl Tiles {
    fn new(layout: Layout, rows: usize, cols: usize, unit_len: usize, tile_h: usize) -> Tiles {
        let (th, tw) = match layout {
            Layout::Row => (1, cols),
            Layout::Col => (rows, 1),
            Layout::Group => (1, unit_len),
            // A taller tile than the tensor covers the same rows, and `th * cols` cannot overflow.
            Layout::Tile => (tile_h.min(rows), unit_len),
        };
        // A tile ends at the matrix: a larger one (a damaged file) must not overflow the sizes.
        Tiles { rows, cols, th: th.min(rows.max(1)), tw: tw.min(cols.max(1)) }
    }

    fn per_row(&self) -> usize {
        self.cols.div_ceil(self.tw)
    }

    fn count(&self) -> usize {
        self.rows.div_ceil(self.th) * self.per_row()
    }

    /// Top-left element, height and width of unit `u`.
    fn unit(&self, u: usize) -> (usize, usize, usize, usize) {
        let (tr, tc) = (u / self.per_row(), u % self.per_row());
        let (r0, c0) = (tr * self.th, tc * self.tw);
        (r0, c0, self.th.min(self.rows - r0), self.tw.min(self.cols - c0))
    }

    /// Row-major element index of element `j` of unit `u`.
    fn index(&self, u: usize, j: usize) -> usize {
        let (r0, c0, _, w) = self.unit(u);
        (r0 + j / w) * self.cols + c0 + j % w
    }
}

/// Unit `u` of a BF16 `rows × cols` row-major tensor, read straight from its bytes.
fn unit_of(data: &[u8], t: &Tiles, u: usize) -> Vec<u16> {
    let at = |i: usize| u16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
    let (r0, c0, h, w) = t.unit(u);
    (r0..r0 + h).flat_map(|r| (c0..c0 + w).map(move |c| r * t.cols + c)).map(at).collect()
}

/// Number of distinct values in a unit is at most what the codebook can tell apart.
fn few_enough(unit: &[u16], cb: Codebook) -> bool {
    let limit = if cb == Codebook::E2m1 { 16 } else { 256 };
    let mut v = unit.to_vec();
    v.sort_unstable();
    v.dedup();
    v.len() <= limit + 2 // -0.0 and a stray value or two are exceptions at worst
}

/// Fit every unit of one layout, giving up after a sample when it is not a grid.
/// Nothing the size of the tensor is allocated before the sample passes.
fn fit_units(data: &[u8], t: &Tiles, cb: Codebook) -> Option<Vec<UnitFit>> {
    let units = t.count();
    let step = units.div_ceil(SAMPLE_UNITS).max(1);
    let (mut sm, mut sn) = (0usize, 0usize);
    for u in (0..units).step_by(step) {
        let unit = unit_of(data, t, u);
        if !few_enough(&unit, cb) {
            return None;
        }
        sm += fit_unit(&unit, cb).misses.len();
        sn += unit.len();
    }
    if sm as f64 > sn as f64 * MAX_EXCEPTION_SHARE * 2.0 {
        return None;
    }
    let fits: Vec<UnitFit> = (0..units).into_par_iter().map(|u| fit_unit(&unit_of(data, t, u), cb)).collect();
    let misses: usize = fits.iter().map(|f| f.misses.len()).sum();
    (misses as f64 <= (t.rows * t.cols) as f64 * MAX_EXCEPTION_SHARE).then_some(fits)
}

#[allow(clippy::too_many_arguments)]
fn build(
    layout: Layout,
    cb: Codebook,
    t: &Tiles,
    unit_len: usize,
    tile_h: usize,
    fits: &[UnitFit],
    data: &[u8],
    block_size: u32,
) -> Result<Option<(EncodedRowInt, u8)>> {
    let mut syms = Vec::with_capacity(t.rows * t.cols);
    let mut scales = Vec::with_capacity(fits.len());
    let mut exc_idx = Vec::new();
    let (mut cmin, mut offsets, mut neg_zero) = (0, None, None);
    if cb.is_int() {
        let real = |f: &UnitFit| f.codes.iter().copied().filter(|&c| c != NEG_ZERO).fold((0, 0), |(a, b), c| (a.min(c), b.max(c)));
        let has_neg_zero = fits.iter().any(|f| f.codes.contains(&NEG_ZERO));
        let ranges: Vec<(i32, i32)> = fits.iter().map(real).collect();
        let (lo, hi) = ranges.iter().fold((0, 0), |(a, b), &(lo, hi)| (a.min(lo), b.max(hi)));
        cmin = lo;
        // Symbol 255 means -0.0 unless the codes need all 256 symbols; then -0.0 values
        // become exceptions.
        let full = |span: i32| span > 254;
        offsets = if hi - lo <= 254 || (!has_neg_zero && hi - lo == 255) { None } else { Some(ranges.iter().map(|&(lo, _)| lo as i16).collect::<Vec<_>>()) };
        let wide = offsets.as_ref().map_or(full(hi - lo), |_| ranges.iter().any(|&(lo, hi)| full(hi - lo)));
        neg_zero = (has_neg_zero && !wide).then_some(NEG_ZERO_SYM);
        for (u, f) in fits.iter().enumerate() {
            let base = offsets.as_ref().map_or(cmin, |o: &Vec<i16>| o[u] as i32);
            syms.extend(f.codes.iter().map(|&c| match c {
                NEG_ZERO if neg_zero.is_some() => NEG_ZERO_SYM,
                NEG_ZERO => (-base) as u8,
                c => (c - base) as u8,
            }));
            if has_neg_zero && neg_zero.is_none() {
                exc_idx.extend(f.codes.iter().enumerate().filter(|&(_, &c)| c == NEG_ZERO).map(|(j, _)| t.index(u, j) as u32));
            }
        }
    } else {
        for f in fits {
            syms.extend(f.codes.iter().map(|&c| c as u8));
        }
    }
    for (u, f) in fits.iter().enumerate() {
        scales.push(f.scale);
        exc_idx.extend(f.misses.iter().map(|&j| t.index(u, j as usize) as u32));
    }
    exc_idx.sort_unstable();
    let exc_val = exc_idx.iter().map(|&i| u16::from_le_bytes([data[2 * i as usize], data[2 * i as usize + 1]])).collect();
    let codes = varbit::encode_bytes(&syms, 8, block_size)?;
    let top = syms.iter().copied().max().unwrap_or(0);
    let e = EncodedRowInt {
        layout,
        codebook: cb,
        rows: t.rows as u64,
        cols: t.cols as u64,
        unit_len: unit_len as u64,
        tile_h: tile_h as u64,
        code_min: cmin,
        offsets,
        neg_zero,
        scales,
        codes,
        exc_idx,
        exc_val,
    };
    Ok(Some((e, top)))
}

/// Fit `data` (BF16, `rows × cols`, row-major) as codebook codes times shared scales,
/// trying every [`Layout`] and [`Codebook`]. `None` if nothing fits.
pub fn encode(data: &[u8], rows: usize, cols: usize, block_size: u32) -> Result<Option<EncodedRowInt>> {
    encode_by(data, rows, cols, block_size, Metric::Coded).map(|r| r.map(|(e, _)| e))
}

/// [`encode`], keeping the fit that is smallest by `metric`; also returns the largest code
/// symbol.
pub fn encode_by(data: &[u8], rows: usize, cols: usize, block_size: u32, metric: Metric) -> Result<Option<(EncodedRowInt, u8)>> {
    ensure!(data.len() == rows * cols * 2, "rowint: size mismatch");
    let n = rows * cols;
    if rows == 0 || cols < 2 || n > u32::MAX as usize {
        return Ok(None);
    }
    // (layout, codebook, unit_len, tile_h)
    let mut candidates = vec![(Layout::Row, Codebook::Int, cols, 0)];
    candidates.extend(GROUP_SIZES.iter().filter(|&&g| g < cols).map(|&g| (Layout::Group, Codebook::Int, g, 0)));
    if rows >= 2 {
        candidates.push((Layout::Col, Codebook::Int, rows, 0));
    }
    // FP8 checkpoints: one scale per 128 × 128 block, per row, or per tensor-like rows.
    candidates.push((Layout::Row, Codebook::E4m3, cols, 0));
    if rows > 1 && cols > 1 {
        candidates.push((Layout::Tile, Codebook::E4m3, 128.min(cols), 128.min(rows)));
    }
    // FP4: MXFP4 / NVFP4 groups of 32 or 16 along a row, or down a column.
    for g in [16, 32] {
        if g < cols {
            candidates.push((Layout::Group, Codebook::E2m1, g, 0));
        }
        if g < rows {
            candidates.push((Layout::Tile, Codebook::E2m1, 1, g));
        }
    }
    let mut best: Option<(EncodedRowInt, u8, u64)> = None;
    for (layout, cb, len, th) in candidates {
        let t = Tiles::new(layout, rows, cols, len, th);
        let Some(fits) = fit_units(data, &t, cb) else { continue };
        if let Some((e, top)) = build(layout, cb, &t, len, th, &fits, data, block_size)? {
            let b = e.bytes_by(metric, top);
            if best.as_ref().is_none_or(|x| b < x.2) {
                best = Some((e, top, b));
            }
        }
    }
    Ok(best.map(|(e, t, _)| (e, t)))
}

/// Shape of an encoded tensor, as stored in the container.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub layout: Layout,
    pub codebook: Codebook,
    pub rows: usize,
    pub cols: usize,
    pub unit_len: usize,
    /// Tile height ([`Layout::Tile`] only).
    pub tile_h: usize,
}

impl Shape {
    fn tiles(&self) -> Tiles {
        Tiles::new(self.layout, self.rows, self.cols, self.unit_len, self.tile_h)
    }

    /// Check the fields against each other; returns the number of units.
    pub fn units(&self) -> Result<usize> {
        let n = self.rows.checked_mul(self.cols).ok_or_else(|| anyhow::anyhow!("rowint: shape overflow"))?;
        let want = match self.layout {
            Layout::Row => self.cols,
            Layout::Col => self.rows,
            Layout::Group | Layout::Tile => self.unit_len,
        };
        ensure!(n > 0 && self.unit_len > 0 && self.unit_len == want, "rowint: bad unit length {}", self.unit_len);
        ensure!((self.layout == Layout::Tile) == (self.tile_h > 0), "rowint: tile height {} with layout {:?}", self.tile_h, self.layout);
        Ok(self.tiles().count())
    }
}

impl Shape {
    /// Tile height and width of the units, and tiles per tile row (unit of element (r, c):
    /// `(r / th) · per_row + c / tw`).
    pub fn geometry(&self) -> (usize, usize, usize) {
        let t = self.tiles();
        (t.th, t.tw, t.per_row())
    }

    /// Code symbols (in unit order, as stored) rearranged into row-major element order.
    pub fn row_major(&self, syms: &[u8]) -> Result<Vec<u8>> {
        let t = self.tiles();
        ensure!(syms.len() == t.rows * t.cols, "rowint: symbol count mismatch");
        let mut out = vec![0u8; syms.len()];
        let mut k = 0;
        for u in 0..t.count() {
            let (r0, c0, h, w) = t.unit(u);
            for r in r0..r0 + h {
                out[r * t.cols + c0..r * t.cols + c0 + w].copy_from_slice(&syms[k..k + w]);
                k += w;
            }
        }
        Ok(out)
    }
}

/// Rebuild the BF16 bytes from decoded code symbols, scales and exceptions.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    shape: Shape,
    syms: &[u8],
    code_min: i32,
    offsets: Option<&[i16]>,
    neg_zero: Option<u8>,
    scales: &[f32],
    exc_idx: &[u32],
    exc_val: &[u16],
    out: &mut [u8],
) -> Result<()> {
    let units = shape.units()?;
    let n = shape.rows * shape.cols;
    ensure!(syms.len() == n && scales.len() == units, "rowint: section sizes do not match the shape");
    ensure!(out.len() == n * 2, "rowint: output size mismatch");
    ensure!(exc_idx.len() == exc_val.len(), "rowint: exception tables differ in length");
    if let Some(o) = offsets {
        ensure!(o.len() == units, "rowint: offset table size mismatch");
    }
    let cb = shape.codebook;
    ensure!(cb.is_int() || (offsets.is_none() && neg_zero.is_none()), "rowint: offsets or a -0.0 symbol with a float codebook");
    let table: Vec<f32> = if cb.is_int() { Vec::new() } else { (0..=255u8).map(|s| cb.value(s)).collect() };
    let base = |u: usize| offsets.map_or(code_min, |o| o[u] as i32);
    let value = |sym: u8, u: usize| -> u16 {
        if cb.is_int() {
            if Some(sym) == neg_zero { NEG_ZERO_BITS } else { bf16_rne((sym as i32 + base(u)) as f32 * scales[u]) }
        } else {
            bf16_rne(table[sym as usize] * scales[u])
        }
    };
    let t = shape.tiles();
    let (cols, per_row) = (t.cols, t.per_row());
    // One band of tile rows per task: band `tr` covers rows tr·th.. and symbols tr·th·cols..
    out.par_chunks_mut(t.th * cols * 2).zip(syms.par_chunks(t.th * cols)).enumerate().for_each(|(tr, (o, s))| {
        let bh = s.len() / cols;
        // Rows of the band in parallel too (a column layout is a single band).
        o.par_chunks_mut(cols * 2).enumerate().for_each(|(i, row)| {
            let row = row.as_chunks_mut::<2>().0;
            for tc in 0..per_row {
                let u = tr * per_row + tc;
                let (c0, w) = (tc * t.tw, t.tw.min(cols - tc * t.tw));
                let us = &s[bh * c0 + i * w..bh * c0 + (i + 1) * w];
                for (dst, &sym) in row[c0..c0 + w].iter_mut().zip(us) {
                    *dst = value(sym, u).to_le_bytes();
                }
            }
        });
    });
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

    /// A manifest may claim a tile far taller than the tensor.
    #[test]
    fn oversized_tile_height_does_not_overflow() {
        let shape = Shape { layout: Layout::Tile, codebook: Codebook::Int, rows: 4, cols: 4, unit_len: 2, tile_h: usize::MAX };
        let units = shape.units().unwrap();
        let mut out = [0u8; 32];
        decode(shape, &[1; 16], 0, None, None, &vec![1.0; units], &[], &[], &mut out).unwrap();
        assert_eq!(out, *[0x80u8, 0x3f].repeat(16));
    }

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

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
        let shape = Shape { layout: e.layout, codebook: e.codebook, rows, cols, unit_len: e.unit_len as usize, tile_h: e.tile_h as usize };
        decode(shape, &syms, e.code_min, e.offsets.as_deref(), e.neg_zero, &e.scales, &e.exc_idx, &e.exc_val, &mut out).unwrap();
        assert_eq!(out, data);
        e
    }

    /// A tile larger than the matrix (only a damaged manifest says so) is the whole matrix.
    #[test]
    fn oversized_tiles_decode_like_full_ones() {
        let syms: Vec<u8> = (0..8).collect();
        let decode_as = |layout, unit_len, tile_h| {
            let sh = Shape { layout, codebook: Codebook::E4m3, rows: 2, cols: 4, unit_len, tile_h };
            let mut out = vec![0u8; 16];
            let scales = vec![1.0; sh.units().unwrap()];
            decode(sh, &syms, 0, None, None, &scales, &[], &[], &mut out).unwrap();
            out
        };
        let whole = decode_as(Layout::Tile, 4, 2);
        assert_eq!(decode_as(Layout::Tile, 4, usize::MAX / 2), whole);
        assert_eq!(decode_as(Layout::Tile, usize::MAX / 2, usize::MAX), whole);
        assert_eq!(decode_as(Layout::Group, usize::MAX / 2, 0), decode_as(Layout::Group, 4, 0));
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

    #[test]
    fn gptq_like_partial_groups_and_negative_zeros() {
        // 320 columns, groups of 128 (the last one 64 wide), int4, many -0.0.
        let (rows, cols, g) = (40usize, 320usize, 128usize);
        let per_row = cols.div_ceil(g);
        let mut data = grid(rows, cols, -8, 7, 44, |r, c| r * per_row + c / g);
        let mut r = rng(5);
        for v in data.as_chunks_mut::<2>().0 {
            if u16::from_le_bytes(*v) == 0 && r().is_multiple_of(2) {
                *v = NEG_ZERO_BITS.to_le_bytes();
            }
        }
        let e = roundtrip(&data, rows, cols);
        assert_eq!((e.layout, e.unit_len), (Layout::Group, 128));
        assert!(e.neg_zero.is_some());
        assert!(e.exc_idx.is_empty(), "{} exceptions", e.exc_idx.len());
    }

    #[test]
    fn asymmetric_int8_groups_use_offsets() {
        // GPTQ asymmetric int8: (q - z) * s with q in 0..=255 and a zero point per group.
        let (rows, cols, g) = (32usize, 512usize, 128usize);
        let mut r = rng(77);
        let mut data = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows * cols / g {
            let s = 1e-4 * (1.0 + (r() % 300) as f32 / 10.0);
            // Weights centred on 0, but the zero point near one end of 0..=254 (lopsided
            // groups), so the code ranges of different groups do not fit one byte together.
            let z = if r().is_multiple_of(2) { 20 + (r() % 40) as i64 } else { 195 + (r() % 40) as i64 };
            for _ in 0..g {
                let bell: i64 = (0..4).map(|_| (r() % 101) as i64).sum::<i64>() - 200;
                let q = (z + bell).clamp(0, 254);
                data.extend(bf16_rne((q - z) as f32 * s).to_le_bytes());
            }
        }
        let e = roundtrip(&data, rows, cols);
        assert_eq!((e.layout, e.unit_len), (Layout::Group, 128));
        assert!(e.offsets.is_some());
        assert!(e.exc_idx.len() < rows * cols / 200, "{} exceptions", e.exc_idx.len());
    }

    /// BF16 of `value(sym) · scale[unit]` for random float-codebook symbols.
    fn float_grid(rows: usize, cols: usize, cb: Codebook, seed: u64, unit: impl Fn(usize, usize) -> usize, scale: impl Fn(usize) -> f32) -> Vec<u8> {
        let mut r = rng(seed);
        let nsym = if cb == Codebook::E2m1 { 16 } else { 256 };
        let mut out = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows {
            for j in 0..cols {
                let v = loop {
                    let v = cb.value((r() % nsym) as u8);
                    if v.is_finite() {
                        break v;
                    }
                };
                out.extend(bf16_rne(v * scale(unit(i, j))).to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn fp8_blocks_of_128_are_detected() {
        // FP8 E4M3 with an arbitrary f32 scale per 128 × 128 block (DeepSeek / Qwen FP8).
        let (rows, cols) = (256usize, 384usize);
        let data = float_grid(rows, cols, Codebook::E4m3, 21, |r, c| (r / 128) * 3 + c / 128, |u| 1.3e-4 * (1.0 + u as f32 * 0.137));
        let e = roundtrip(&data, rows, cols);
        assert_eq!((e.layout, e.codebook, e.tile_h, e.unit_len), (Layout::Tile, Codebook::E4m3, 128, 128));
        assert!(e.exc_idx.len() < rows * cols / 1000, "{} exceptions", e.exc_idx.len());
    }

    #[test]
    fn mxfp4_column_groups_are_detected() {
        // MXFP4: E2M1 times a power of two per 32 weights down a column (gpt-oss experts).
        let (rows, cols) = (128usize, 96usize);
        let data = float_grid(rows, cols, Codebook::E2m1, 22, |r, c| (r / 32) * cols + c, |u| 2f32.powi(-10 + (u % 7) as i32));
        let e = roundtrip(&data, rows, cols);
        assert_eq!((e.layout, e.codebook, e.tile_h, e.unit_len), (Layout::Tile, Codebook::E2m1, 32, 1));
        assert!(e.exc_idx.is_empty(), "{} exceptions", e.exc_idx.len());
        assert!(e.encoded_bytes() * 8 < (rows * cols * 6) as u64, "FP4 should cost < 6 bits/weight");
    }

    #[test]
    fn codebook_values() {
        assert_eq!(Codebook::E4m3.value(0x7e), 448.0);
        assert_eq!(Codebook::E4m3.value(0x01), 2f32.powi(-9));
        assert!(Codebook::E4m3.value(0xff).is_nan());
        assert_eq!(Codebook::E4m3.value(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(Codebook::E2m1.value(0x7), 6.0);
        assert_eq!(Codebook::E2m1.value(0xb), -1.5);
    }
}
