//! Grid split of BF16 (`--bit-split grid`): a uniform quantization of each weight for VRAM, and
//! the bits that turn it back into the exact weight for host RAM.
//!
//! Every row has a step `2^(s - 127)`, a power of two near `c` times the row's RMS. With
//! `a = floor(|w| / step)`, VRAM holds the level `b = 256 + (a, or -1 - a if w < 0)`:
//!
//! * its high 7 bits, Huffman-coded in the hgemv2 layout (codes up to [`LB`] bits);
//! * its [`RAW`] low bits as they are ([`RAW_SHIFTS`]): nearly random at these steps.
//!
//! The draft computes with the middle of the cell, `(b - 256 + 0.5) * step`.
//!
//! **Correction.** The step is a power of two, so a cell lies within one exponent and holds
//! exactly `2^r` BF16 values, where `r` follows from `a` alone ([`field_bits`]). The correction of
//! a weight is its `r` lowest mantissa bits. The cells next to zero (`a == 0`) hold thousands of
//! values: they take [`ZERO_BITS`], 3 bits of exponent distance and the mantissa. A row is its
//! fields packed LSB-first, padded to a u32, then a list of exceptions `position | w << 16` (every
//! weight the rules above do not give back: tiny ones, Inf, NaN, levels changed by the encoder),
//! then their count. `off` holds the first word of each row, so rows are read on their own.
//!
//! mega.cu (`BG` builds) mirrors this file.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::huffman::code_lengths;

/// Longest Huffman code.
pub const LB: u32 = 9;
/// Bits of a level stored as they are.
pub const RAW: u32 = 2;
/// Bit position of weight `i`'s raw bits in the u16 of its chunk of 8.
pub const RAW_SHIFTS: [u32; 8] = [6, 14, 4, 12, 2, 10, 0, 8];
/// Levels on each side of zero.
const HALF: u32 = 64 << RAW;
/// Correction bits of a weight in a cell next to zero.
pub const ZERO_BITS: u32 = 10;
/// Words a reader may touch past the end of a correction.
pub const PAD_WORDS: usize = 4;
/// Largest step exponent: keeps the draft's numbers finite.
const MAX_STEP: u8 = 240;
/// Rows per block of [`Grid::corr`].
const BLOCK: usize = 64;

/// A matrix cut into a grid and its correction. The Huffman symbols stay in the caller's buffer.
#[derive(Clone, Debug, Default)]
pub struct Grid {
    pub n: usize,
    pub k: usize,
    /// Biased exponent of each row's step.
    pub step: Vec<u8>,
    /// The raw bits of every level, 2 bytes per chunk of 8 weights, row-major.
    pub raw: Vec<u8>,
    /// Code lengths of the symbols.
    pub lengths: Vec<u8>,
    /// First word of each row's correction; `n + 1` entries.
    pub off: Vec<u32>,
    /// The correction words, in consecutive pieces.
    pub corr: Vec<Vec<u32>>,
    /// Weights in exception lists.
    pub exceptions: usize,
}

/// `(sign, a)` of level `b`.
fn cell(b: u32) -> (u16, u32) {
    if b < HALF { (0x8000, HALF - 1 - b) } else { (0, b - HALF) }
}

/// Correction bits of a weight at level `b`.
pub fn field_bits(b: u32) -> u32 {
    match cell(b).1 {
        0 => ZERO_BITS,
        a => 7u32.saturating_sub(a.ilog2()),
    }
}

/// The weight of level `b` (step exponent `s`) with correction `field`.
pub fn restore(b: u32, s: u8, field: u32) -> u16 {
    let (sign, a) = cell(b);
    let s = s as u32;
    let mag = if a == 0 {
        let d = field >> 7;
        let e = if d == 7 { 0 } else { (s - 1).saturating_sub(d) };
        e << 7 | (field & 127)
    } else {
        let l = a.ilog2();
        let mant = if l <= 7 { a << (7 - l) } else { a >> (l - 7) };
        ((s + l) << 7) + (mant & 127 | field)
    };
    sign | (mag & 0x7fff) as u16
}

/// The value the draft computes with.
pub fn draft_value(b: u32, s: u8) -> f32 {
    (b as f32 - HALF as f32 + 0.5) * f32::from_bits((s as u32) << 23)
}

/// Level of `w` and the correction [`restore`] needs (exact unless `w` must be an exception).
fn level(w: u16, s: u8) -> (u32, u32) {
    let s = s as u32;
    let (e, mant) = ((w >> 7 & 255) as u32, (w & 127) as u32);
    let (a, field) = if e == 255 {
        // Inf: the largest level; NaN: zero.
        (if mant == 0 { HALF - 1 } else { 0 }, 0)
    } else if e < s {
        let d = if e == 0 { 7 } else { (s - 1 - e).min(7) };
        (0, d << 7 | mant)
    } else {
        let (sh, v) = (e - s, 128 | mant);
        let a = if sh <= 7 { v >> (7 - sh) } else { v << (sh - 7).min(16) };
        (a.min(HALF - 1), if sh < 7 { v & ((1 << (7 - sh)) - 1) } else { 0 })
    };
    (if w & 0x8000 != 0 { HALF - 1 - a } else { HALF + a }, field)
}

/// Step exponent of a row: the power of two nearest to `c * rms`, larger if the row's largest
/// weight would not have a level.
fn row_step(w: &[u16], c: f64) -> u8 {
    let (mut ss, mut top, mut cnt) = (0f64, 0u32, 0usize);
    for &v in w {
        let e = (v >> 7 & 255) as u32;
        if e < 255 {
            let x = f32::from_bits((v as u32) << 16) as f64;
            ss += x * x;
            top = top.max(e);
            cnt += 1;
        }
    }
    let rms = (ss / cnt.max(1) as f64).sqrt();
    let near = if rms > 0.0 { (c * rms).log2().round() + 127.0 } else { 1.0 };
    near.max(top as f64 - (5 + RAW) as f64).clamp(1.0, MAX_STEP as f64) as u8
}

/// Cut the matrix `w` (`[n][k]`) at step `c * rms`. `w` becomes the Huffman symbols, in the high
/// bytes, for `hgemv2::encode_symbols` with [`Grid::lengths`] and [`LB`].
pub fn split(w: &mut [u16], n: usize, k: usize, c: f32) -> Result<Grid> {
    ensure!(c > 0.0 && c.is_finite(), "grid split: step {c}");
    ensure!(n.checked_mul(k) == Some(w.len()) && n > 0 && (8..=1 << 16).contains(&k) && k.is_multiple_of(8), "grid split: bad shape {n} x {k}");
    let step: Vec<u8> = w.par_chunks(k).map(|r| row_step(r, c as f64)).collect();
    // (On the heap: rayon nests one per split, too much for a worker's stack in debug builds.)
    let hist = w
        .par_chunks(k)
        .zip(&step)
        .fold(
            || Box::new([0u64; 256]),
            |mut h, (r, &s)| {
                r.iter().for_each(|&v| h[(level(v, s).0 >> RAW) as usize] += 1);
                h
            },
        )
        .reduce(
            || Box::new([0; 256]),
            |mut a, b| {
                a.iter_mut().zip(b.iter()).for_each(|(x, y)| *x += y);
                a
            },
        );
    let len = code_lengths(&hist, LB);
    // Nearest symbol with a code of at most 8 bits: takes the place of one with a longer code
    // where 4 codes would pass 32 bits.
    let short: Vec<u8> = (0..256usize).map(|x| (0..256).filter(|&y| (1..=8).contains(&len[y])).min_by_key(|&y| x.abs_diff(y)).unwrap_or(x) as u8).collect();

    let rb = k / 4;
    let mut raw = vec![0u8; n * rb];
    let blocks: Vec<(Vec<u32>, Vec<u32>, usize)> = w
        .par_chunks_mut(BLOCK * k)
        .zip(raw.par_chunks_mut(BLOCK * rb))
        .zip(step.par_chunks(BLOCK))
        .map(|((w, raw), step)| {
            let (mut out, mut ends, mut exc, mut total) = (Vec::with_capacity(w.len() / 5 + BLOCK), Vec::with_capacity(BLOCK), Vec::new(), 0);
            for ((w, raw), &s) in w.chunks_exact_mut(k).zip(raw.chunks_exact_mut(rb)).zip(step) {
                exc.clear();
                let (mut acc, mut have) = (0u64, 0u32);
                for (g, w) in w.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let mut lv = w.map(|v| level(v, s));
                    let bits = |lv: &[(u32, u32); 4]| lv.iter().map(|b| len[(b.0 >> RAW) as usize] as u32).sum::<u32>();
                    let mut i = 0;
                    while bits(&lv) > 32 {
                        lv[i].0 = (short[(lv[i].0 >> RAW) as usize] as u32) << RAW | (lv[i].0 & 3);
                        i += 1;
                    }
                    for (i, (w, (b, field))) in w.iter_mut().zip(lv).enumerate() {
                        let nb = field_bits(b);
                        let field = field & ((1 << nb) - 1);
                        acc |= (field as u64) << have;
                        have += nb;
                        if have >= 32 {
                            out.push(acc as u32);
                            acc >>= 32;
                            have -= 32;
                        }
                        let at = g * 4 + i;
                        if restore(b, s, field) != *w {
                            exc.push(at as u32 | (*w as u32) << 16);
                        }
                        let bit = RAW_SHIFTS[at % 8] as usize;
                        raw[at / 8 * 2 + bit / 8] |= ((b & 3) << (bit % 8)) as u8;
                        *w = ((b >> RAW) << 8) as u16;
                    }
                }
                if have > 0 {
                    out.push(acc as u32);
                }
                out.extend_from_slice(&exc);
                out.push(exc.len() as u32);
                total += exc.len();
                ends.push(out.len() as u32);
            }
            (out, ends, total)
        })
        .collect();
    let mut off = Vec::with_capacity(n + 1);
    off.push(0u32);
    let (mut base, mut exceptions) = (0usize, 0);
    let mut corr = Vec::with_capacity(blocks.len());
    for (words, ends, e) in blocks {
        ensure!(base + words.len() <= u32::MAX as usize - PAD_WORDS, "grid split: correction too large");
        off.extend(ends.iter().map(|&x| base as u32 + x));
        base += words.len();
        exceptions += e;
        corr.push(words);
    }
    Ok(Grid { n, k, step, raw, lengths: len.to_vec(), off, corr, exceptions })
}

impl Grid {
    /// Bytes of the correction.
    pub fn corr_bytes(&self) -> usize {
        self.off[self.n] as usize * 4
    }

    /// Level of weight `i`; `syms`: the high bytes as [`split`] left them.
    fn level_at(&self, syms: &[u16], i: usize) -> u16 {
        let bit = RAW_SHIFTS[i % 8] as usize;
        (syms[i] >> 8) << RAW | (self.raw[i / 8 * 2 + bit / 8] >> (bit % 8)) as u16 & 3
    }

    /// Level of every weight.
    pub fn levels(&self, syms: &[u16]) -> Vec<u16> {
        (0..syms.len()).map(|i| self.level_at(syms, i)).collect()
    }

    /// Split-K layouts: the bit of its row's correction at which each of the 4 rows of a slice
    /// starts, `[slice * 4 + row]` (slices may start inside a row).
    pub fn slice_starts(&self, syms: &[u16], slices: usize) -> Vec<u32> {
        let nu = self.k / 256;
        (0..slices * 4)
            .into_par_iter()
            .map(|i| {
                let v = crate::hgemv::split_range(self.n, self.k, 4, slices, i / 4).0;
                let row = (v / nu * 4 + i % 4) * self.k;
                (row..row + v % nu * 256).map(|j| field_bits(self.level_at(syms, j) as u32)).sum()
            })
            .collect()
    }

    /// The exact weights from [`Grid::levels`] and the correction.
    pub fn join(&self, levels: &[u16]) -> Vec<u16> {
        let words = self.corr.concat();
        let mut out = Vec::with_capacity(levels.len());
        for (r, lv) in levels.chunks_exact(self.k).enumerate() {
            let words = &words[self.off[r] as usize..self.off[r + 1] as usize];
            let mut pos = 0;
            for &b in lv {
                let nb = field_bits(b as u32) as usize;
                let word = |i: usize| words.get(i).copied().unwrap_or(0) as u64;
                let field = (word(pos / 32) | word(pos / 32 + 1) << 32) >> (pos % 32) & ((1 << nb) - 1);
                out.push(restore(b as u32, self.step[r], field as u32));
                pos += nb;
            }
            for e in &words[pos.div_ceil(32)..words.len() - 1] {
                out[r * self.k + (e & 0xffff) as usize] = (e >> 16) as u16;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hgemv2;

    fn round_trip(w: &[u16], n: usize, k: usize, c: f32) -> Grid {
        let mut v = w.to_vec();
        let g = split(&mut v, n, k, c).unwrap();
        let len: [u8; 256] = g.lengths.clone().try_into().unwrap();
        let slices = (n / 64).max(1);
        let (h, _) = hgemv2::encode_symbols(&v, n, k, slices, &len, LB, 4, false).unwrap();
        assert!(h.lo.is_empty());
        let mut h = h;
        h.lo = vec![0; w.len()];
        let back = hgemv2::decode(&h);
        assert!(back == v, "symbols c {c}");
        assert!(g.join(&g.levels(&back)) == w, "weights c {c}");
        g
    }

    #[test]
    fn every_bf16_value_survives() {
        for c in [0.02, 0.1, 0.3] {
            for shift in [0u16, 3] {
                // Every pattern in one matrix, rows of like magnitude and rows of all of them.
                let a: Vec<u16> = (0..=u16::MAX).map(|v| v.wrapping_add(shift)).collect();
                let b: Vec<u16> = (0..=u16::MAX).map(|v| v.wrapping_mul(40_503).wrapping_add(shift)).collect();
                round_trip(&a, 256, 256, c);
                round_trip(&b, 256, 256, c);
            }
        }
    }

    #[test]
    fn every_value_at_every_step() {
        // The rule itself, without the encoder's choice of steps: what `restore` gives back
        // differs only for the documented exceptions.
        for s in 1..=MAX_STEP {
            for w in 0..=u16::MAX {
                let (b, f) = level(w, s);
                let e = (w >> 7 & 255) as u32;
                let tiny = e > 0 && e + 7 < s as u32;
                let large = e >= s as u32 + 6 + RAW;
                assert!(b < 2 * HALF, "{w:04x} step {s}");
                if !tiny && !large {
                    assert!(f < 1 << field_bits(b), "{w:04x} step {s}");
                    assert_eq!(restore(b, s, f), w, "{w:04x} step {s}");
                }
            }
        }
    }

    #[test]
    fn cell_edges() {
        // A level changes exactly at multiples of the step, on both sides of zero.
        let s = 120u8;
        let step = f32::from_bits((s as u32) << 23);
        for q in 1..256u32 {
            let edge = (q as f32 * step).to_bits() >> 16;
            assert_eq!((edge << 16, f32::from_bits(edge << 16)), ((q as f32 * step).to_bits(), q as f32 * step));
            let (at, below) = (edge as u16, edge as u16 - 1);
            assert_eq!((level(at, s).0, level(below, s).0), (256 + q, 255 + q));
            assert_eq!((level(at | 0x8000, s).0, level(below | 0x8000, s).0), (255 - q, 256 - q));
            let v = draft_value(256 + q, s);
            assert_eq!(v, (q as f32 + 0.5) * step);
            assert_eq!(draft_value(255 - q, s), -v);
        }
        assert_eq!((level(0, s).0, level(0x8000, s).0), (256, 255));
    }

    #[test]
    fn long_codes_are_replaced() {
        // Rare symbols side by side: 4 codes of 9 bits would not fit a refill.
        let mut w: Vec<u16> = (0..1u32 << 18).map(|i| ((0.01 * ((i.wrapping_mul(0x9e37_79b9) >> 24) as f32 / 256.0 - 0.5)).to_bits() >> 16) as u16).collect();
        for (r, row) in w.as_chunks_mut::<512>().0.iter_mut().enumerate() {
            if r % 8 == 0 {
                for i in 0..4 {
                    row[64 + i] = ((0.02 + 0.0007 * (r / 8 * 4 + i) as f32).to_bits() >> 16) as u16;
                }
            }
        }
        assert!(round_trip(&w, 512, 512, 0.1).exceptions > 0);
    }

    #[test]
    fn zeros_cost_no_exceptions() {
        let mut w = vec![0u16; 64 * 256];
        w[256..512].fill(0x8000);
        for (i, v) in w[512..].iter_mut().enumerate() {
            *v = if i % 3 == 0 { 0x3c00 + (i % 128) as u16 } else { (i as u16 % 2) << 15 };
        }
        assert_eq!(round_trip(&w, 64, 256, 0.1).exceptions, 0);
        let mut nan = vec![0x7fc0u16; 64 * 256];
        nan[5] = 0xff80;
        round_trip(&nan, 64, 256, 0.2);
    }

    #[test]
    fn slices_start_inside_rows() {
        let mut v: Vec<u16> = (0..8 * 1024u32).map(|i| ((0.01 * (i as f32 * 0.7).sin()).to_bits() >> 16) as u16).collect();
        let g = split(&mut v, 8, 1024, 0.1).unwrap();
        // 2 row groups of 4 column blocks each, 4 slices: every other one starts at block 2.
        let at = g.slice_starts(&v, 4);
        let lv = g.levels(&v);
        for (i, &x) in at.iter().enumerate() {
            let row = (i / 8 * 4 + i % 4) * 1024;
            let want: u32 = lv[row..row + if i / 4 % 2 == 1 { 512 } else { 0 }].iter().map(|&b| field_bits(b as u32)).sum();
            assert_eq!(x, want, "{i}");
        }
        assert!(at[4] > 0);
    }

    #[test]
    fn bad_arguments() {
        let mut w = vec![0u16; 1024];
        assert!(split(&mut w, 4, 256, 0.0).is_err() && split(&mut w, 4, 256, f32::NAN).is_err());
        assert!(split(&mut w, 3, 256, 0.1).is_err() && split(&mut w, 256, 4, 0.1).is_err());
    }
}
