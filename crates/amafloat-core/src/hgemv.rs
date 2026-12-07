//! GPU layout for a GEMV that decodes Huffman-coded BF16 weights on the fly.
//!
//! The matrix `W[N][K]` (K % 256 == 0, N % R == 0) is split into `slices` of
//! consecutive row groups of `R` rows; a warp decodes a slice. In a slice, lane
//! `l` handles 8-value chunks `c = l + 32 u` of every row; for row `r` of the
//! group it keeps a separate bit stream (canonical Huffman, MSB-first) of the
//! high bytes it visits (groups ascending, then `u`, then the chunk's 8 values),
//! so each lane decodes `R` independent streams in parallel. Low bytes stay raw
//! in `lo`, in natural row-major order.
//!
//! The `32 R` streams of a slice are stored as columns: word `i` of stream
//! `r * 32 + l` is at `slice_off[s] + 32 R i + 32 r + l`, every stream zero-padded
//! to the longest. A stream refills from its own column:
//!
//! * a left-aligned 64-bit buffer with `cnt` valid bits, starting with words 0, 1;
//! * codes are at most `lb` bits (8 or 12); before every group of `32 / lb`
//!   symbols (4 or 2), if `cnt < 32 / lb * lb` it appends its next word. A group
//!   needs at most that many bits, and `cnt` stays < 64.
//!
//! LUT entries (`1 << lb`, by the next `lb` bits) are `len | sym << 8`.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::bits::BitWriter;
use crate::codec::hi_histogram;
use crate::huffman::{Codebook, code_lengths};

/// Symbols per refill check for code length limit `lb`.
pub fn group(lb: u32) -> usize {
    (32 / lb) as usize
}
/// Zero words appended to the stream so a decoder may read a little past the end.
pub const STREAM_PAD: usize = 512;

pub struct HgemvLayout {
    pub n: usize,
    pub k: usize,
    pub rows: usize,
    pub slices: usize,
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
        (self.stream.len() - STREAM_PAD) * 4 + self.lo.len() + self.slice_off.len() * 4 + self.lut.len() * 2
    }
}

/// Row groups `[g0, g1)` of slice `s`.
pub fn slice_groups(n: usize, rows: usize, slices: usize, s: usize) -> (usize, usize) {
    let g = n / rows;
    (s * g / slices, (s + 1) * g / slices)
}

/// Elements of stream `r * 32 + lane` of a slice of groups `[g0, g1)`, in order.
fn stream_elems(k: usize, rows: usize, g0: usize, g1: usize, c: usize) -> impl Iterator<Item = usize> {
    let (r, lane) = (c / 32, c % 32);
    let nu = k / 256;
    (g0..g1).flat_map(move |g| {
        (0..nu).flat_map(move |u| {
            let base = (g * rows + r) * k + (lane + 32 * u) * 8;
            base..base + 8
        })
    })
}

/// `w`: BF16 bits, row-major `[n][k]`.
pub fn encode(w: &[u16], n: usize, k: usize, rows: usize, slices: usize, lb: u32) -> Result<HgemvLayout> {
    ensure!(lb == 8 || lb == 12, "code length limit must be 8 or 12");
    ensure!(w.len() == n * k, "size mismatch");
    ensure!(k % 256 == 0, "K must be a multiple of 256");
    ensure!(rows > 0 && n % rows == 0, "N must be a multiple of the row group");
    ensure!(slices > 0, "need at least one slice");
    let bytes: &[u8] = bytemuck::cast_slice(w);
    let lengths = code_lengths(&hi_histogram(bytes), lb);
    let cb = Codebook::from_lengths(&lengths)?;
    // Codebook's table uses the 12-bit index; keep its top `lb` bits.
    let lut: Vec<u16> = (0..1usize << lb).map(|i| {
        let e = cb.lut[i << (12 - lb)];
        e >> 8 | (e & 0xff) << 8
    }).collect();

    let parts: Vec<Vec<u32>> = (0..slices)
        .into_par_iter()
        .map(|s| {
            let (g0, g1) = slice_groups(n, rows, slices, s);
            let nc = 32 * rows;
            let mut words: Vec<Vec<u32>> = Vec::with_capacity(nc);
            for c in 0..nc {
                let mut bw = BitWriter::default();
                for e in stream_elems(k, rows, g0, g1, c) {
                    let sym = (w[e] >> 8) as usize;
                    bw.put(cb.codes[sym] as u32, cb.lengths[sym] as u32);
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
            out
        })
        .collect();

    let mut slice_off = Vec::with_capacity(slices + 1);
    let mut stream = Vec::with_capacity(parts.iter().map(Vec::len).sum::<usize>() + STREAM_PAD);
    for p in &parts {
        slice_off.push(stream.len() as u32);
        stream.extend_from_slice(p);
    }
    ensure!(stream.len() <= u32::MAX as usize, "stream exceeds 16 GiB");
    slice_off.push(stream.len() as u32);
    stream.resize(stream.len() + STREAM_PAD, 0);
    let lo = w.iter().map(|&v| v as u8).collect();
    Ok(HgemvLayout { n, k, rows, slices, lb, lengths, lut, slice_off, stream, lo })
}

/// CPU replica of the warp decoder: returns the BF16 matrix.
pub fn decode(h: &HgemvLayout) -> Vec<u16> {
    let mut out = vec![0u16; h.n * h.k];
    let mut put: Vec<(usize, u16)> = Vec::new();
    for s in 0..h.slices {
        let (g0, g1) = slice_groups(h.n, h.rows, h.slices, s);
        let st = &h.stream[h.slice_off[s] as usize..];
        let nc = 32 * h.rows;
        let gs = group(h.lb);
        for c in 0..nc {
            let mut buf = (st[c] as u64) << 32 | st[nc + c] as u64;
            let mut cnt = 64u32;
            let mut next = 2usize;
            let elems: Vec<usize> = stream_elems(h.k, h.rows, g0, g1, c).collect();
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
                    put.push((e, ent & 0xff00 | h.lo[e] as u16));
                }
            }
        }
        for (e, v) in put.drain(..) {
            out[e] = v;
        }
    }
    out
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
        for (n, k, rows, slices) in [(64, 256, 2, 4), (70, 512, 2, 7), (36, 768, 4, 9), (8, 256, 2, 4), (6, 256, 2, 5)] {
            let w = weights(n * k, (n * k) as u64);
            for lb in [8, 12] {
                let h = encode(&w, n, k, rows, slices, lb).unwrap();
                assert_eq!(decode(&h), w, "{n}x{k} rows {rows} slices {slices} lb {lb}");
            }
        }
    }

    #[test]
    fn roundtrip_extremes() {
        // A single symbol (1-bit codes) and a flat alphabet (long codes).
        let one = vec![0x3f80u16; 32 * 512];
        for lb in [8, 12] {
            assert_eq!(decode(&encode(&one, 32, 512, 2, 3, lb).unwrap()), one);
        let flat: Vec<u16> = (0..64 * 1024).map(|i| (i as u16).wrapping_mul(40503)).collect();
        assert_eq!(decode(&encode(&flat, 64, 1024, 2, 5, lb).unwrap()), flat);
        }
    }
}
