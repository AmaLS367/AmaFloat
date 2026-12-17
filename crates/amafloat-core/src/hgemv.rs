//! GPU layout for a GEMV that decodes Huffman-coded BF16 weights on the fly.
//!
//! The matrix `W[N][K]` (K % 8 == 0, K >= 256, N % R == 0) is split into `slices`
//! of consecutive row groups of `R` rows; a warp decodes a slice. Number the
//! 8-value chunks of row `r` of every group `g` as `j = g * K / 8 + p` (`p` = chunk
//! in the row): lane `j % 32` owns chunk `j`, and keeps, for each row `r` of the
//! group, a separate bit stream (canonical Huffman, MSB-first) of the high bytes
//! of its chunks in increasing `j` (then the chunk's 8 values), so each lane
//! decodes `R` independent streams in parallel. A warp walks a slice in 32-chunk
//! windows from `j0 = g0 * K / 8` rounded down to a multiple of 32; a lane whose
//! first-window chunk lies before `j0` starts its streams with 8 dummy symbols
//! ([`dummy_sym`], decoded and dropped). With K % 256 == 0 there are none and a
//! lane holds chunks `p = l + 32 u` of every row. Low bytes stay raw in `lo`, in
//! natural row-major order.
//!
//! The `32 R` streams of a slice are stored as columns: word `i` of stream
//! `r * 32 + l` is at `slice_off[s] + 32 R i + 32 r + l`, every stream zero-padded
//! to the longest. A stream refills from its own column:
//!
//! * a left-aligned 64-bit buffer with `cnt` valid bits, starting with words 0, 1;
//! * codes are at most `lb` bits (8, 10 or 12); before every group of `32 / lb`
//!   symbols (4, 3 or 2), if `cnt < 32 / lb * lb` it appends its next word. A group
//!   needs at most that many bits, and `cnt` stays < 64. Groups restart at every
//!   8-weight chunk (`lb = 10`: 3, 3, 2); the stream itself does not depend on it.
//!
//! LUT entries (`1 << lb`, by the next `lb` bits) are `len | sym << 8`.
//!
//! Split layout ([`encode_split`], K % 256 == 0): number the 256-wide column blocks of
//! every row group `v = g * K / 256 + u`; slice `s` covers `v` in [`split_range`] (equal
//! shares), so a row group may be spread over several slices (split-K, for matrices with
//! fewer row groups than warps). Lane `l` owns chunks `l + 32 u`; its streams list the
//! chunks of the slice in increasing `v`.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::bits::BitWriter;
use crate::codec::hi_histogram;
use crate::huffman::{Codebook, code_lengths};

/// Numerical interpretation of compressed weights for on-the-fly GEMV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightDtype {
    /// 8-bit OCP FP8 E4M3FN (1 sign, 4 exp, 3 mant, bias 7, NaN=0x7F/0xFF).
    F8E4M3,
    /// 8-bit IEEE/OCP FP8 E5M2 (1 sign, 5 exp, 2 mant, bias 15).
    F8E5M2,
    /// Signed 8-bit integer (`i8 as f32`).
    I8,
    /// Unsigned 8-bit integer (`u8 as f32`).
    U8,
    /// 16-bit bfloat16.
    Bf16,
    /// 16-bit IEEE float16.
    F16,
    /// 32-bit IEEE float32.
    F32,
}

impl WeightDtype {
    pub fn bit_width(self) -> u8 {
        match self {
            Self::F8E4M3 | Self::F8E5M2 | Self::I8 | Self::U8 => 8,
            Self::Bf16 | Self::F16 => 16,
            Self::F32 => 32,
        }
    }

    /// Build the 256-entry `u8 -> f32` decode LUT for 8-bit weight formats.
    pub fn lut_256(self) -> Option<[f32; 256]> {
        let f: fn(u8) -> f32 = match self {
            Self::F8E4M3 => f8_e4m3_to_f32,
            Self::F8E5M2 => f8_e5m2_to_f32,
            Self::I8 => |b| (b as i8) as f32,
            Self::U8 => |b| b as f32,
            _ => return None,
        };
        let mut lut = [0.0f32; 256];
        for i in 0..256 {
            lut[i] = f(i as u8);
        }
        Some(lut)
    }
}

/// Convert OCP FP8 E4M3FN byte to `f32`.
#[inline]
pub fn f8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) as u32;
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let v = (mant as f32) * (1.0 / 512.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let f_exp = (exp as u32) + (127 - 7);
    f32::from_bits((sign << 31) | (f_exp << 23) | ((mant as u32) << 20))
}

/// Convert IEEE/OCP FP8 E5M2 byte to `f32`.
#[inline]
pub fn f8_e5m2_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) as u32;
    let exp = (b >> 2) & 0x1F;
    let mant = b & 0x03;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let v = (mant as f32) * (1.0 / 65536.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits((sign << 31) | (0xFF << 23));
        }
        return f32::NAN;
    }
    let f_exp = (exp as u32) + (127 - 15);
    f32::from_bits((sign << 31) | (f_exp << 23) | ((mant as u32) << 21))
}

/// Convert IEEE 754 binary16 (`F16`) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | (0xFF << 23));
        }
        return f32::NAN;
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Convert `BF16` bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Symbols per refill check for code length limit `lb`.
pub fn group(lb: u32) -> usize {
    (32 / lb) as usize
}

/// Automatically choose the best code length limit (`8`, `10` or `12`) for a symbol
/// histogram.
///
/// Picks `8` (smaller 256-entry LUT, 4 symbols/refill) when it is within 2% of
/// `12` (true for BF16 high bytes). Dense alphabets (8-bit FP8/INT8, where `lb = 8`
/// would collapse to 8 bits/symbol under the Kraft inequality) get `10`
/// (1024-entry LUT, 3 symbols/refill, ~15% faster GPU decode) unless `12`
/// (4096-entry LUT, 2 symbols/refill) saves another > 2%.
pub fn choose_lb(hist: &[u64; 256]) -> u32 {
    let total: u64 = hist.iter().sum();
    if total == 0 {
        return 8;
    }
    let bits = |lb: u32| -> u64 { hist.iter().zip(&code_lengths(hist, lb)).map(|(&f, &l)| f * l as u64).sum() };
    let (c8, c10, c12) = (bits(8), bits(10), bits(12));
    // Prefer lb=8 unless lb=12 saves > 2% bits; then lb=10 (3 symbols per refill instead
    // of 2) unless lb=12 saves another > 2%.
    if c12 * 100 >= c8 * 98 {
        8
    } else if c12 * 100 < c10 * 98 {
        12
    } else {
        10
    }
}
/// Minimum zero words appended to the stream so a decoder may read a little past the end.
/// The actual pad is `stream_pad(rows)`: the CPU decoder loads a refill word speculatively,
/// up to two interleaved rows (`2 * 32 * rows` words) past the last slice.
pub const STREAM_PAD: usize = 512;

/// Zero words appended after the last slice for row group `rows`.
pub fn stream_pad(rows: usize) -> usize {
    STREAM_PAD.max(2 * 32 * rows)
}

pub struct HgemvLayout {
    pub n: usize,
    pub k: usize,
    pub rows: usize,
    pub slices: usize,
    /// Split layout (see the module docs): slices are equal ranges of column blocks.
    pub split: bool,
    /// Code length limit = LUT index bits.
    pub lb: u32,
    pub lengths: [u8; 256],
    /// `len | symbol << 8`, indexed by the next `lb` bits.
    pub lut: Vec<u16>,
    /// `slices + 1` word offsets into `stream`.
    pub slice_off: Vec<u32>,
    pub stream: Vec<u32>,
    /// Low bytes, row-major `[N][K]`.
    pub lo: Vec<u8>,
}

impl HgemvLayout {
    /// Bytes a GEMV reads: stream, low bytes, offsets and LUT.
    pub fn bytes(&self) -> usize {
        *self.slice_off.last().unwrap() as usize * 4 + self.lo.len() + self.slice_off.len() * 4 + self.lut.len() * 2
    }
}

/// Column-block range `[v0, v1)` of slice `s` of a split layout (`v = g * K / 256 + u`).
pub fn split_range(n: usize, k: usize, rows: usize, slices: usize, s: usize) -> (usize, usize) {
    let v = n / rows * (k / 256);
    (s * v / slices, (s + 1) * v / slices)
}

/// First element of every chunk of stream `r * 32 + lane` (`c`) of slice `s`, in order
/// (`None`: dummy chunk), for a plain or a split layout.
pub(crate) fn slice_chunks(n: usize, k: usize, rows: usize, slices: usize, split: bool, s: usize, c: usize) -> Vec<Option<usize>> {
    if split {
        let (r, lane, nu) = (c / 32, c % 32, k / 256);
        let (v0, v1) = split_range(n, k, rows, slices, s);
        (v0..v1).map(|v| Some(((v / nu) * rows + r) * k + (lane + 32 * (v % nu)) * 8)).collect()
    } else {
        let (g0, g1) = slice_groups(n, rows, slices, s);
        stream_chunks(k, rows, g0, g1, c).collect()
    }
}

/// Row groups `[g0, g1)` of slice `s`.
pub fn slice_groups(n: usize, rows: usize, slices: usize, s: usize) -> (usize, usize) {
    let g = n / rows;
    (s * g / slices, (s + 1) * g / slices)
}

/// Symbol of the dummy chunks: the shortest code (lowest symbol on ties).
pub fn dummy_sym(lengths: &[u8; 256]) -> u8 {
    (0..256).filter(|&i| lengths[i] > 0).min_by_key(|&i| lengths[i]).unwrap_or(0) as u8
}

/// First chunk index (a multiple of 32) of a slice starting at group `g0`.
pub fn slice_window0(k: usize, g0: usize) -> usize {
    (g0 * (k / 8)) & !31
}

/// Decode work of a GEMV on `warps` warps, in 32-chunk windows: max(total / warps,
/// longest slice). A slice walks `ceil((g1 * K / 8 - slice_window0) / 32)` windows.
pub fn gemv_windows(n: usize, k: usize, rows: usize, slices: usize, warps: usize) -> usize {
    let w = (0..slices).map(|s| {
        let (g0, g1) = slice_groups(n, rows, slices, s);
        if g0 == g1 { 0 } else { (g1 * (k / 8)).div_ceil(32) - slice_window0(k, g0) / 32 }
    });
    let (sum, max) = w.fold((0, 0), |(a, b), x| (a + x, b.max(x)));
    sum.div_ceil(warps.max(1)).max(max)
}

/// Slice count for about `want` slices on `warps` warps: with K % 256 != 0, the count
/// in `[3/4 want, want]` with the least [`gemv_windows`] (the larger on ties).
pub fn best_slices(n: usize, k: usize, rows: usize, want: usize, warps: usize) -> usize {
    if k.is_multiple_of(256) {
        return want;
    }
    (want * 3 / 4..=want).filter(|&s| s > 0).rev().min_by_key(|&s| gemv_windows(n, k, rows, s, warps)).unwrap_or(want)
}

/// Number of chunks `j` in `[0, x)` with `j % 32 == lane`.
pub fn lane_chunks(x: usize, lane: usize) -> usize {
    (x + 31 - lane) / 32
}

/// First element of every chunk of stream `r * 32 + lane` of a slice of groups `[g0, g1)`,
/// in order; `None` for a dummy chunk (before the slice, in its first window).
pub fn stream_chunks(k: usize, rows: usize, g0: usize, g1: usize, c: usize) -> impl Iterator<Item = Option<usize>> {
    let (r, lane, kc) = (c / 32, c % 32, k / 8);
    (slice_window0(k, g0) + lane..g1 * kc).step_by(32).map(move |j| (j >= g0 * kc).then(|| ((j / kc) * rows + r) * k + (j % kc) * 8))
}

/// Elements of stream `r * 32 + lane` of a slice of groups `[g0, g1)`, in order (`None`: dummy).
fn stream_elems(k: usize, rows: usize, g0: usize, g1: usize, c: usize) -> impl Iterator<Item = Option<usize>> {
    stream_chunks(k, rows, g0, g1, c).flat_map(|b| (0..8).map(move |e| b.map(|b| b + e)))
}

/// Chunks `p` (in the row) of row group `g` that `lane` owns, in order.
pub fn row_chunks(k: usize, g: usize, lane: usize) -> impl Iterator<Item = usize> {
    let kc = k / 8;
    ((lane + 32 - g * kc % 32) % 32..kc).step_by(32)
}

/// `w`: BF16 bits, row-major `[n][k]`. Pass `lb = 0` to auto-select `8` or `12`.
pub fn encode(w: &[u16], n: usize, k: usize, rows: usize, slices: usize, lb: u32) -> Result<HgemvLayout> {
    Ok(encode_with_offsets(w, n, k, rows, slices, lb, 0)?.0)
}

/// [`encode`] into the split layout (module docs): K % 256 == 0, `slices` <= the number
/// of 256-wide column blocks.
pub fn encode_split(w: &[u16], n: usize, k: usize, rows: usize, slices: usize, lb: u32) -> Result<HgemvLayout> {
    ensure!(k.is_multiple_of(256), "split layout needs K % 256 == 0");
    ensure!(slices <= n / rows * (k / 256), "more slices than column blocks");
    ensure!(w.len() == n * k, "size mismatch");
    let hist = hi_histogram(bytemuck::cast_slice(w));
    let enc = encode_streams(&hist, n, k, rows, slices, true, lb, 0, |e| (w[e] >> 8) as u8)?;
    let lo = w.par_iter().map(|&v| v as u8).collect();
    Ok(HgemvLayout { n, k, rows, slices, split: true, lb: enc.lb, lengths: enc.lengths, lut: enc.lut, slice_off: enc.slice_off, stream: enc.stream, lo })
}

/// [`encode`] that also returns the random-access group offsets of
/// [`group_offsets`] (`every` groups apart), recorded while encoding.
/// `every = 0`: no offsets (empty vector).
pub fn encode_with_offsets(w: &[u16], n: usize, k: usize, rows: usize, slices: usize, lb: u32, every: usize) -> Result<(HgemvLayout, Vec<u16>)> {
    ensure!(w.len() == n * k, "size mismatch");
    let hist = hi_histogram(bytemuck::cast_slice(w));
    let enc = encode_sym_streams(&hist, n, k, rows, slices, lb, every, |e| (w[e] >> 8) as u8)?;
    let mut lo = vec![0u8; w.len()];
    lo.par_chunks_mut(1 << 16).zip(w.par_chunks(1 << 16)).for_each(|(d, s)| {
        for (d, &v) in d.iter_mut().zip(s) {
            *d = v as u8;
        }
    });
    let l = HgemvLayout { n, k, rows, slices, split: false, lb: enc.lb, lengths: enc.lengths, lut: enc.lut, slice_off: enc.slice_off, stream: enc.stream, lo };
    Ok((l, enc.goff))
}

/// CPU replica of the warp decoder: returns the BF16 matrix.
pub fn decode(h: &HgemvLayout) -> Vec<u16> {
    let mut out = vec![0u16; h.n * h.k];
    let mut put: Vec<(usize, u16)> = Vec::new();
    for s in 0..h.slices {
        let st = &h.stream[h.slice_off[s] as usize..];
        let nc = 32 * h.rows;
        let gs = group(h.lb);
        for c in 0..nc {
            let mut buf = (st[c] as u64) << 32 | st[nc + c] as u64;
            let mut cnt = 64u32;
            let mut next = 2usize;
            let elems: Vec<Option<usize>> =
                slice_chunks(h.n, h.k, h.rows, h.slices, h.split, s, c).into_iter().flat_map(|b| (0..8).map(move |e| b.map(|b| b + e))).collect();
            for grp in elems.chunks(gs) {
                if cnt < (gs as u32) * h.lb {
                    buf |= (st[nc * next + c] as u64) << (32 - cnt);
                    next += 1;
                    cnt += 32;
                }
                for &e in grp {
                    let ent = h.lut[(buf >> (64 - h.lb)) as usize];
                    let len = (ent & 0xff) as u32;
                    buf <<= len;
                    cnt -= len;
                    if let Some(e) = e {
                        put.push((e, ent & 0xff00 | h.lo[e] as u16));
                    }
                }
            }
        }
        for (e, v) in put.drain(..) {
            out[e] = v;
        }
    }
    out
}

/// Random access to rows: for every `every`-th row group `a`, the bit offset at
/// which group `a` starts in each of the `32 * rows` streams of its slice
/// (`[a / every][stream]`). A group's offset is 0 when it starts its slice; a
/// decoder starts at `max(a, g0)` with `a = g / every * every` and skips at most
/// `every - 1` groups. `w` must be the matrix `h` was encoded from.
pub fn group_offsets(w: &[u16], h: &HgemvLayout, every: usize) -> Result<Vec<u16>> {
    let (rows, k) = (h.rows, h.k);
    let (g_all, nc) = (h.n / rows, 32 * rows);
    ensure!(every > 0 && w.len() == h.n * k, "bad arguments");
    let hi = |i: usize| (w[i] >> 8) as usize;
    let anchors = g_all.div_ceil(every);
    let mut out = vec![0u16; anchors * nc];
    let per: Vec<Vec<(usize, Vec<u16>)>> = (0..h.slices)
        .into_par_iter()
        .map(|s| {
            let (g0, g1) = slice_groups(h.n, rows, h.slices, s);
            let mut bits = dummy_bits(k, g0, nc, h.lengths[dummy_sym(&h.lengths) as usize]);
            let mut res = Vec::new();
            for g in g0..g1 {
                if g % every == 0 {
                    res.push((g / every, bits.iter().map(|&b| b as u16).collect()));
                }
                // Stream r * 32 + lane holds row g * rows + r, chunks of 8 at lane + 32 u.
                for r in 0..rows {
                    let row = (g * rows + r) * k;
                    for i in 0..k {
                        bits[r * 32 + (g * k / 8 + i / 8) % 32] += h.lengths[hi(row + i)] as u64;
                    }
                }
            }
            let ok = bits.iter().all(|&b| b <= u16::MAX as u64);
            if ok { res } else { vec![(usize::MAX, Vec::new())] }
        })
        .collect();
    for (a, v) in per.into_iter().flatten() {
        ensure!(a != usize::MAX, "slice longer than 65535 bits per stream");
        out[a * nc..(a + 1) * nc].copy_from_slice(&v);
    }
    Ok(out)
}

/// CPU replica of the kernel's random row access (`group_offsets`): row `t`.
pub fn decode_row(h: &HgemvLayout, goff: &[u16], every: usize, t: usize) -> Vec<u16> {
    let (rows, k) = (h.rows, h.k);
    let nc = 32 * rows;
    let (g, r) = (t / rows, t % rows);
    let s = (0..h.slices).find(|&s| slice_groups(h.n, rows, h.slices, s).1 > g).unwrap();
    let g0 = slice_groups(h.n, rows, h.slices, s).0;
    let a = (g / every * every).max(g0);
    let mut row = vec![0u16; k];
    for lane in 0..32 {
        let c = r * 32 + lane;
        let bo = if a == g0 { 0 } else { goff[a / every * nc + c] as usize };
        let word = |i: usize| h.stream[h.slice_off[s] as usize + nc * i + c];
        let mut pos = bo;
        let mut next = || {
            let (wi, sh) = (pos / 32, pos % 32);
            let v = ((word(wi) as u64) << 32 | word(wi + 1) as u64) << sh >> 32;
            let e = h.lut[(v >> (32 - h.lb)) as usize];
            pos += (e & 0xff) as usize;
            e >> 8
        };
        let from = if a == g0 { slice_window0(k, g0) } else { a * k / 8 };
        for _ in 0..8 * (lane_chunks(g * k / 8, lane) - lane_chunks(from, lane)) {
            next();
        }
        for p in row_chunks(k, g, lane) {
            for e in 0..8 {
                let i = p * 8 + e;
                row[i] = next() << 8 | h.lo[t * k + i] as u16;
            }
        }
    }
    row
}

/// Bits of the dummy chunks at the start of each of the `nc` streams of a slice from group `g0`.
fn dummy_bits(k: usize, g0: usize, nc: usize, len: u8) -> Vec<u64> {
    let skip = g0 * (k / 8) - slice_window0(k, g0);
    (0..nc).map(|c| if c % 32 < skip { 8 * len as u64 } else { 0 }).collect()
}

/// Output of [`encode_sym_streams`].
struct SymStreams {
    lb: u32,
    lengths: [u8; 256],
    lut: Vec<u16>,
    slice_off: Vec<u32>,
    stream: Vec<u32>,
    /// Group bit offsets (see [`group_offsets`]); empty when `every == 0`.
    goff: Vec<u16>,
}

/// Shared warp-interleaved Huffman stream builder for any symbol plane `sym_at(idx) -> u8`.
/// Pass `lb = 0` to auto-select `8`, `10` or `12` via [`choose_lb`]. With `every > 0` it also
/// records the bit offset of every `every`-th row group in each stream.
#[allow(clippy::too_many_arguments)]
fn encode_sym_streams(
    hist: &[u64; 256],
    n: usize,
    k: usize,
    rows: usize,
    slices: usize,
    lb: u32,
    every: usize,
    sym_at: impl Fn(usize) -> u8 + Sync,
) -> Result<SymStreams> {
    encode_streams(hist, n, k, rows, slices, false, lb, every, sym_at)
}

#[allow(clippy::too_many_arguments)]
fn encode_streams(
    hist: &[u64; 256],
    n: usize,
    k: usize,
    rows: usize,
    slices: usize,
    split: bool,
    lb: u32,
    every: usize,
    sym_at: impl Fn(usize) -> u8 + Sync,
) -> Result<SymStreams> {
    ensure!(!split || every == 0, "split layout: no group offsets");
    ensure!(lb == 0 || lb == 8 || lb == 10 || lb == 12, "code length limit must be 0 (auto), 8, 10 or 12");
    ensure!(k.is_multiple_of(8) && k >= 256, "K must be a multiple of 8 and at least 256");
    ensure!(rows > 0 && n.is_multiple_of(rows), "N must be a multiple of the row group");
    ensure!(slices > 0, "need at least one slice");
    let lb = if lb == 0 { choose_lb(hist) } else { lb };

    let lengths = code_lengths(hist, lb);
    let cb = Codebook::from_lengths(&lengths)?;
    // Codebook's table uses the 12-bit index; keep its top `lb` bits.
    let lut: Vec<u16> = (0..1usize << lb)
        .map(|i| {
            let e = cb.lut[i << (12 - lb)];
            e >> 8 | (e & 0xff) << 8
        })
        .collect();
    // Expected bits per symbol, to size the writers.
    let total: u64 = hist.iter().sum::<u64>().max(1);
    let avg_bits = hist.iter().zip(&lengths).map(|(&f, &l)| f * l as u64).sum::<u64>() as f64 / total as f64;

    let (g_all, nc) = (n / rows, 32 * rows);
    // Per slice: interleaved words, and (anchor, bit offsets of its nc streams).
    type Part = (Vec<u32>, Vec<(usize, Vec<u16>)>);
    let parts: Vec<Result<Part>> = (0..slices)
        .into_par_iter()
        .map(|s| {
            let (g0, g1) = if split { (0, 0) } else { slice_groups(n, rows, slices, s) };
            let elems = if split {
                let (v0, v1) = split_range(n, k, rows, slices, s);
                (v1 - v0) * 64 + 8
            } else {
                (g1 - g0) * k / 32 + 8
            };
            let cap = (elems as f64 * avg_bits * 1.05 / 32.0) as usize + 4;
            let anchors: Vec<usize> = if every > 0 { (g0..g1).filter(|g| g % every == 0).collect() } else { Vec::new() };
            let mut offs: Vec<Vec<u16>> = vec![vec![0u16; nc]; anchors.len()];
            let mut words: Vec<Vec<u32>> = Vec::with_capacity(nc);
            for c in 0..nc {
                let mut bw = BitWriter::with_capacity(cap);
                let mut ai = 0;
                // Every lane owns >= 1 chunk of each row (K / 8 >= 32): anchors land on a group's first.
                let ds = dummy_sym(&lengths) as usize;
                for b in slice_chunks(n, k, rows, slices, split, s, c) {
                    let Some(base) = b else {
                        for _ in 0..8 {
                            bw.put(cb.codes[ds] as u32, cb.lengths[ds] as u32);
                        }
                        continue;
                    };
                    let g = base / k / rows;
                    if ai < anchors.len() && anchors[ai] == g {
                        let b = bw.bits();
                        ensure!(b <= u16::MAX as usize, "slice longer than 65535 bits per stream");
                        offs[ai][c] = b as u16;
                        ai += 1;
                    }
                    for e in base..base + 8 {
                        let sym = sym_at(e) as usize;
                        bw.put(cb.codes[sym] as u32, cb.lengths[sym] as u32);
                    }
                }
                words.push(bw.finish());
            }
            let h = words.iter().map(Vec::len).max().unwrap_or(0).max(2);
            let mut out = vec![0u32; nc * h];
            for (c, ws) in words.iter().enumerate() {
                for (i, &x) in ws.iter().enumerate() {
                    out[nc * i + c] = x;
                }
            }
            Ok((out, anchors.into_iter().map(|a| a / every).zip(offs).collect()))
        })
        .collect();

    let mut slice_off = Vec::with_capacity(slices + 1);
    let mut goff = if every > 0 { vec![0u16; g_all.div_ceil(every) * nc] } else { Vec::new() };
    let mut words = Vec::with_capacity(slices);
    for p in parts {
        let (w, anchors) = p?;
        for (a, v) in anchors {
            goff[a * nc..(a + 1) * nc].copy_from_slice(&v);
        }
        words.push(w);
    }
    let mut stream = Vec::with_capacity(words.iter().map(Vec::len).sum::<usize>() + stream_pad(rows));
    for p in &words {
        slice_off.push(stream.len() as u32);
        stream.extend_from_slice(p);
    }
    ensure!(stream.len() <= u32::MAX as usize, "stream exceeds 16 GiB");
    slice_off.push(stream.len() as u32);
    stream.resize(stream.len() + stream_pad(rows), 0);
    Ok(SymStreams { lb, lengths, lut, slice_off, stream, goff })
}

fn group_offsets_sym(
    n: usize,
    k: usize,
    rows: usize,
    slices: usize,
    lengths: &[u8; 256],
    every: usize,
    sym_at: impl Fn(usize) -> u8 + Sync,
) -> Result<Vec<u16>> {
    let (g_all, nc) = (n / rows, 32 * rows);
    ensure!(every > 0, "every must be > 0");
    let anchors = g_all.div_ceil(every);
    let mut out = vec![0u16; anchors * nc];
    let per: Vec<Vec<(usize, Vec<u16>)>> = (0..slices)
        .into_par_iter()
        .map(|s| {
            let (g0, g1) = slice_groups(n, rows, slices, s);
            let mut bits = dummy_bits(k, g0, nc, lengths[dummy_sym(lengths) as usize]);
            let mut res = Vec::new();
            for g in g0..g1 {
                if g % every == 0 {
                    res.push((g / every, bits.iter().map(|&b| b as u16).collect()));
                }
                for r in 0..rows {
                    let row = (g * rows + r) * k;
                    for i in 0..k {
                        bits[r * 32 + (g * k / 8 + i / 8) % 32] += lengths[sym_at(row + i) as usize] as u64;
                    }
                }
            }
            let ok = bits.iter().all(|&b| b <= u16::MAX as u64);
            if ok { res } else { vec![(usize::MAX, Vec::new())] }
        })
        .collect();
    for (a, v) in per.into_iter().flatten() {
        ensure!(a != usize::MAX, "slice longer than 65535 bits per stream");
        out[a * nc..(a + 1) * nc].copy_from_slice(&v);
    }
    Ok(out)
}

/// GPU/CPU warp-interleaved Huffman layout for 8-bit weights (`FP8 E4M3`, `FP8 E5M2`, `I8`, `U8`).
///
/// The entire 8-bit weight is Huffman-coded directly in `stream` — there is no
/// separate raw `lo` plane.
pub struct Hgemv8Layout {
    pub n: usize,
    pub k: usize,
    pub rows: usize,
    pub slices: usize,
    pub lb: u32,
    pub dtype: WeightDtype,
    pub lengths: [u8; 256],
    /// `len | symbol << 8`, indexed by the next `lb` bits.
    pub lut: Vec<u16>,
    /// `slices + 1` word offsets into `stream`.
    pub slice_off: Vec<u32>,
    pub stream: Vec<u32>,
}

impl Hgemv8Layout {
    /// Bytes a GEMV reads: stream, offsets, LUT, and 256-entry `f32` value LUT.
    pub fn bytes(&self) -> usize {
        *self.slice_off.last().unwrap() as usize * 4 + self.slice_off.len() * 4 + self.lut.len() * 2 + 256 * 4
    }

    /// 256-entry `u8 -> f32` decode table for this layout's 8-bit dtype.
    pub fn value_lut(&self) -> [f32; 256] {
        self.dtype.lut_256().expect("Hgemv8Layout always has an 8-bit dtype")
    }
}

/// Encode 8-bit weights (`[n][k]`, row-major) into [`Hgemv8Layout`].
pub fn encode_u8(w: &[u8], dtype: WeightDtype, n: usize, k: usize, rows: usize, slices: usize, lb: u32) -> Result<Hgemv8Layout> {
    Ok(encode_u8_with_offsets(w, dtype, n, k, rows, slices, lb, 0)?.0)
}

/// [`encode_u8`] that also returns the group offsets of [`group_offsets_u8`]
/// (`every` groups apart; `every = 0`: none).
#[allow(clippy::too_many_arguments)]
pub fn encode_u8_with_offsets(
    w: &[u8],
    dtype: WeightDtype,
    n: usize,
    k: usize,
    rows: usize,
    slices: usize,
    lb: u32,
    every: usize,
) -> Result<(Hgemv8Layout, Vec<u16>)> {
    ensure!(dtype.bit_width() == 8, "encode_u8 requires an 8-bit WeightDtype, got {dtype:?}");
    ensure!(w.len() == n * k, "size mismatch");
    let hist = w
        .par_chunks(1 << 20)
        .map(|c| {
            let mut h = [0u64; 256];
            for &b in c {
                h[b as usize] += 1;
            }
            h
        })
        .reduce(
            || [0u64; 256],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        );
    let e = encode_sym_streams(&hist, n, k, rows, slices, lb, every, |e| w[e])?;
    Ok((Hgemv8Layout { n, k, rows, slices, lb: e.lb, dtype, lengths: e.lengths, lut: e.lut, slice_off: e.slice_off, stream: e.stream }, e.goff))
}

/// CPU replica of the warp decoder for 8-bit weights.
pub fn decode_u8(h: &Hgemv8Layout) -> Vec<u8> {
    let mut out = vec![0u8; h.n * h.k];
    for s in 0..h.slices {
        let (g0, g1) = slice_groups(h.n, h.rows, h.slices, s);
        let st = &h.stream[h.slice_off[s] as usize..];
        let nc = 32 * h.rows;
        let gs = group(h.lb);
        for c in 0..nc {
            let mut buf = (st[c] as u64) << 32 | st[nc + c] as u64;
            let mut cnt = 64u32;
            let mut next = 2usize;
            let elems: Vec<Option<usize>> = stream_elems(h.k, h.rows, g0, g1, c).collect();
            for grp in elems.chunks(gs) {
                if cnt < (gs as u32) * h.lb {
                    buf |= (st[nc * next + c] as u64) << (32 - cnt);
                    next += 1;
                    cnt += 32;
                }
                for &e in grp {
                    let ent = h.lut[(buf >> (64 - h.lb)) as usize];
                    let len = (ent & 0xff) as u32;
                    buf <<= len;
                    cnt -= len;
                    if let Some(e) = e {
                        out[e] = (ent >> 8) as u8;
                    }
                }
            }
        }
    }
    out
}

/// Random-access group bit offsets for [`Hgemv8Layout`].
pub fn group_offsets_u8(w: &[u8], h: &Hgemv8Layout, every: usize) -> Result<Vec<u16>> {
    ensure!(w.len() == h.n * h.k, "size mismatch");
    group_offsets_sym(h.n, h.k, h.rows, h.slices, &h.lengths, every, |e| w[e])
}

/// Random-access single-row decode for [`Hgemv8Layout`].
pub fn decode_row_u8(h: &Hgemv8Layout, goff: &[u16], every: usize, t: usize) -> Vec<u8> {
    let (rows, k) = (h.rows, h.k);
    let nc = 32 * rows;
    let (g, r) = (t / rows, t % rows);
    let s = (0..h.slices).find(|&s| slice_groups(h.n, rows, h.slices, s).1 > g).unwrap();
    let g0 = slice_groups(h.n, rows, h.slices, s).0;
    let a = (g / every * every).max(g0);
    let mut row = vec![0u8; k];
    for lane in 0..32 {
        let c = r * 32 + lane;
        let bo = if a == g0 { 0 } else { goff[a / every * nc + c] as usize };
        let word = |i: usize| h.stream[h.slice_off[s] as usize + nc * i + c];
        let mut pos = bo;
        let mut next = || {
            let (wi, sh) = (pos / 32, pos % 32);
            let v = ((word(wi) as u64) << 32 | word(wi + 1) as u64) << sh >> 32;
            let e = h.lut[(v >> (32 - h.lb)) as usize];
            pos += (e & 0xff) as usize;
            (e >> 8) as u8
        };
        let from = if a == g0 { slice_window0(k, g0) } else { a * k / 8 };
        for _ in 0..8 * (lane_chunks(g * k / 8, lane) - lane_chunks(from, lane)) {
            next();
        }
        for p in row_chunks(k, g, lane) {
            for e in 0..8 {
                let i = p * 8 + e;
                row[i] = next();
            }
        }
    }
    row
}

/// Warp-interleaved Huffman layout for 32-bit `F32` weights: top byte (sign +
/// top 7 exponent bits) Huffman-coded in `stream`, low 3 bytes stored raw in `lo`.
pub struct Hgemv32Layout {
    pub n: usize,
    pub k: usize,
    pub rows: usize,
    pub slices: usize,
    pub lb: u32,
    pub lengths: [u8; 256],
    pub lut: Vec<u16>,
    pub slice_off: Vec<u32>,
    pub stream: Vec<u32>,
    /// Low 24 bits (3 little-endian bytes) per element, row-major `[N][K][3]`.
    pub lo: Vec<u8>,
}

impl Hgemv32Layout {
    pub fn bytes(&self) -> usize {
        *self.slice_off.last().unwrap() as usize * 4 + self.lo.len() + self.slice_off.len() * 4 + self.lut.len() * 2
    }
}

/// Encode `F32` weights (`[n][k]`, row-major) into [`Hgemv32Layout`].
pub fn encode_f32(w: &[f32], n: usize, k: usize, rows: usize, slices: usize, lb: u32) -> Result<Hgemv32Layout> {
    ensure!(w.len() == n * k, "size mismatch");
    let hist = w
        .par_chunks(1 << 18)
        .map(|c| {
            let mut h = [0u64; 256];
            for &v in c {
                h[(v.to_bits() >> 24) as usize] += 1;
            }
            h
        })
        .reduce(
            || [0u64; 256],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        );
    let e = encode_sym_streams(&hist, n, k, rows, slices, lb, 0, |e| (w[e].to_bits() >> 24) as u8)?;
    let mut lo = vec![0u8; w.len() * 3];
    lo.par_chunks_mut(3 << 16).zip(w.par_chunks(1 << 16)).for_each(|(d, s)| {
        for (d, &v) in d.as_chunks_mut::<3>().0.iter_mut().zip(s) {
            d.copy_from_slice(&v.to_bits().to_le_bytes()[..3]);
        }
    });
    Ok(Hgemv32Layout { n, k, rows, slices, lb: e.lb, lengths: e.lengths, lut: e.lut, slice_off: e.slice_off, stream: e.stream, lo })
}

/// CPU replica of the warp decoder for 32-bit `F32` weights.
pub fn decode_f32(h: &Hgemv32Layout) -> Vec<f32> {
    let mut out = vec![0.0f32; h.n * h.k];
    for s in 0..h.slices {
        let (g0, g1) = slice_groups(h.n, h.rows, h.slices, s);
        let st = &h.stream[h.slice_off[s] as usize..];
        let nc = 32 * h.rows;
        let gs = group(h.lb);
        for c in 0..nc {
            let mut buf = (st[c] as u64) << 32 | st[nc + c] as u64;
            let mut cnt = 64u32;
            let mut next = 2usize;
            let elems: Vec<Option<usize>> = stream_elems(h.k, h.rows, g0, g1, c).collect();
            for grp in elems.chunks(gs) {
                if cnt < (gs as u32) * h.lb {
                    buf |= (st[nc * next + c] as u64) << (32 - cnt);
                    next += 1;
                    cnt += 32;
                }
                for &e in grp {
                    let ent = h.lut[(buf >> (64 - h.lb)) as usize];
                    let len = (ent & 0xff) as u32;
                    buf <<= len;
                    cnt -= len;
                    if let Some(e) = e {
                        let lo = &h.lo[e * 3..e * 3 + 3];
                        out[e] = f32::from_le_bytes([lo[0], lo[1], lo[2], (ent >> 8) as u8]);
                    }
                }
            }
        }
    }
    out
}

/// Random-access group bit offsets for [`Hgemv32Layout`].
pub fn group_offsets_f32(w: &[f32], h: &Hgemv32Layout, every: usize) -> Result<Vec<u16>> {
    ensure!(w.len() == h.n * h.k, "size mismatch");
    group_offsets_sym(h.n, h.k, h.rows, h.slices, &h.lengths, every, |e| (w[e].to_bits() >> 24) as u8)
}

/// Random-access single-row decode for [`Hgemv32Layout`].
pub fn decode_row_f32(h: &Hgemv32Layout, goff: &[u16], every: usize, t: usize) -> Vec<f32> {
    let (rows, k) = (h.rows, h.k);
    let nc = 32 * rows;
    let (g, r) = (t / rows, t % rows);
    let s = (0..h.slices).find(|&s| slice_groups(h.n, rows, h.slices, s).1 > g).unwrap();
    let g0 = slice_groups(h.n, rows, h.slices, s).0;
    let a = (g / every * every).max(g0);
    let mut row = vec![0.0f32; k];
    for lane in 0..32 {
        let c = r * 32 + lane;
        let bo = if a == g0 { 0 } else { goff[a / every * nc + c] as usize };
        let word = |i: usize| h.stream[h.slice_off[s] as usize + nc * i + c];
        let mut pos = bo;
        let mut next = || {
            let (wi, sh) = (pos / 32, pos % 32);
            let v = ((word(wi) as u64) << 32 | word(wi + 1) as u64) << sh >> 32;
            let e = h.lut[(v >> (32 - h.lb)) as usize];
            pos += (e & 0xff) as usize;
            (e >> 8) as u8
        };
        let from = if a == g0 { slice_window0(k, g0) } else { a * k / 8 };
        for _ in 0..8 * (lane_chunks(g * k / 8, lane) - lane_chunks(from, lane)) {
            next();
        }
        for p in row_chunks(k, g, lane) {
            for e in 0..8 {
                let i = p * 8 + e;
                let lo = &h.lo[(t * k + i) * 3..(t * k + i) * 3 + 3];
                row[i] = f32::from_le_bytes([lo[0], lo[1], lo[2], next()]);
            }
        }
    }
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(n: usize, seed: u64) -> Vec<u16> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 11) as f64 / (1u64 << 53) as f64;
                let g = (u - 0.5) * 0.06 * (1.0 + 30.0 * (u - 0.5).powi(4));
                ((g as f32).to_bits() >> 16) as u16
            })
            .collect()
    }

    #[test]
    fn roundtrip_shapes() {
        for (n, k, rows, slices) in [
            (64, 256, 2, 4),
            (70, 512, 2, 7),
            (36, 768, 4, 9),
            (8, 256, 2, 4),
            (6, 256, 2, 5),
            (64, 960, 4, 5),
            (72, 896, 4, 9),
            (40, 264, 4, 3),
            (96, 1000, 4, 2),
        ] {
            let w = weights(n * k, (n * k) as u64);
            for lb in [8, 10, 12] {
                let h = encode(&w, n, k, rows, slices, lb).unwrap();
                assert_eq!(decode(&h), w, "{n}x{k} rows {rows} slices {slices} lb {lb}");
            }
        }
    }

    #[test]
    fn roundtrip_split() {
        // Slices that start and end inside row groups, one column block each, uneven shares.
        for (n, k, slices) in [(16, 256, 4), (16, 768, 5), (32, 1024, 32), (8, 512, 3), (64, 3072, 37)] {
            let w = weights(n * k, (n * 3 + k) as u64);
            for lb in [8, 10, 12] {
                let h = encode_split(&w, n, k, 4, slices, lb).unwrap();
                assert!(h.split);
                assert_eq!(decode(&h), w, "{n}x{k} split slices {slices} lb {lb}");
            }
        }
        assert!(encode_split(&weights(8 * 264, 1), 8, 264, 4, 2, 8).is_err());
    }

    #[test]
    fn random_rows() {
        for (n, k, slices, every) in [(64, 256, 3, 4), (72, 512, 5, 3), (36, 768, 9, 1), (40, 256, 1, 4), (128, 960, 3, 4), (96, 264, 2, 3)] {
            let w = weights(n * k, (n + k) as u64);
            let h = encode(&w, n, k, 4, slices, 8).unwrap();
            let go = group_offsets(&w, &h, every).unwrap();
            let (h2, go2) = encode_with_offsets(&w, n, k, 4, slices, 8, every).unwrap();
            assert_eq!(go2, go, "offsets recorded while encoding");
            assert_eq!(h2.stream, h.stream);
            for t in 0..n {
                assert_eq!(decode_row(&h, &go, every, t), w[t * k..(t + 1) * k], "{n}x{k} slices {slices} every {every} row {t}");
            }
            if k % 256 != 0 {
                continue; // the CPU decoder needs K % 256 == 0
            }
            let ids: Vec<u32> = (0..n as u32).collect();
            let mut out = vec![0u16; n * k];
            crate::cpu::decode_rows_with_offsets(&h, &go, every, &ids, &mut out).unwrap();
            assert_eq!(out, w, "cpu::decode_rows_with_offsets {n}x{k} every {every}");
        }
    }

    #[test]
    fn roundtrip_extremes() {
        // A single symbol (1-bit codes) and a flat alphabet (long codes).
        let one = vec![0x3f80u16; 32 * 512];
        for lb in [8, 10, 12] {
            assert_eq!(decode(&encode(&one, 32, 512, 2, 3, lb).unwrap()), one);
            let flat: Vec<u16> = (0..64 * 1024).map(|i| (i as u16).wrapping_mul(40503)).collect();
            assert_eq!(decode(&encode(&flat, 64, 1024, 2, 5, lb).unwrap()), flat);
        }
    }

    #[test]
    fn fp8_and_f16_conversions() {
        assert_eq!(f8_e4m3_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(f8_e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f8_e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(f8_e4m3_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(f8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(f8_e4m3_to_f32(0xB8), -1.0);
        assert_eq!(f8_e4m3_to_f32(0x7E), 448.0);
        assert!(f8_e4m3_to_f32(0x7F).is_nan());
        assert!(f8_e4m3_to_f32(0xFF).is_nan());

        assert_eq!(f8_e5m2_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(f8_e5m2_to_f32(0x3C), 1.0);
        assert_eq!(f8_e5m2_to_f32(0x7B), 57344.0);
        assert!(f8_e5m2_to_f32(0x7C).is_infinite() && f8_e5m2_to_f32(0x7C).is_sign_positive());
        assert!(f8_e5m2_to_f32(0xFC).is_infinite() && f8_e5m2_to_f32(0xFC).is_sign_negative());
        assert!(f8_e5m2_to_f32(0x7D).is_nan());

        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn roundtrip_hgemv8_and_random_rows() {
        for (n, k, rows, slices) in [(64, 256, 4, 4), (72, 512, 4, 5), (36, 768, 4, 9)] {
            let w: Vec<u8> = weights(n * k, (n * 17 + k) as u64).into_iter().map(|b| (b >> 8) as u8).collect();
            for lb in [8, 10, 12] {
                let h = encode_u8(&w, WeightDtype::F8E4M3, n, k, rows, slices, lb).unwrap();
                assert_eq!(decode_u8(&h), w, "u8 decode mismatch {n}x{k} lb={lb}");
                let go = group_offsets_u8(&w, &h, 4).unwrap();
                let (h2, go2) = encode_u8_with_offsets(&w, WeightDtype::F8E4M3, n, k, rows, slices, lb, 4).unwrap();
                assert_eq!((go2, h2.stream), (go.clone(), h.stream.clone()));
                for t in [0, 1, n / 2, n - 1] {
                    assert_eq!(decode_row_u8(&h, &go, 4, t), w[t * k..(t + 1) * k]);
                }
            }
        }
    }

    #[test]
    fn roundtrip_hgemv32_and_random_rows() {
        for (n, k, rows, slices) in [(64, 256, 4, 4), (36, 512, 4, 5)] {
            let w: Vec<f32> =
                weights(n * k, (n * 29 + k) as u64).into_iter().enumerate().map(|(i, b)| f32::from_bits(((b as u32) << 16) | (i as u32 & 0xFFFF))).collect();
            for lb in [8, 10, 12] {
                let h = encode_f32(&w, n, k, rows, slices, lb).unwrap();
                let dec = decode_f32(&h);
                assert_eq!(dec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),);
                let go = group_offsets_f32(&w, &h, 4).unwrap();
                for t in [0, 1, n / 2, n - 1] {
                    let row = decode_row_f32(&h, &go, 4, t);
                    assert_eq!(row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), w[t * k..(t + 1) * k].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),);
                }
            }
        }
    }
}
