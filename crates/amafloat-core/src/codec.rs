//! BF16 codec v1: byte-plane split.
//!
//! A BF16 value is `s eeeeeee | e mmmmmmm`. The high byte (sign + top 7 exponent
//! bits) carries ~2.6 bits of entropy and is Huffman-coded; the low byte (last
//! exponent bit + mantissa) is ~8 bits of entropy and stored raw.
//!
//! The coded stream is cut into independent blocks of `block_size` values, each
//! starting on a word boundary, with a word-offset table: any block decodes on
//! its own, which is what a GPU kernel needs.

use anyhow::{Result, bail, ensure};
use rayon::prelude::*;

use crate::bits::{BitReader, BitWriter};
use crate::huffman::{Codebook, MAX_LEN, code_lengths};

pub const DEFAULT_BLOCK_SIZE: u32 = 4096;

pub struct EncodedBf16 {
    pub n: u64,
    pub block_size: u32,
    pub lengths: [u8; 256],
    /// `n_blocks + 1` word offsets into `stream`.
    pub offsets: Vec<u32>,
    pub stream: Vec<u32>,
    /// Low bytes, raw.
    pub lo: Vec<u8>,
}

impl EncodedBf16 {
    pub fn encoded_bytes(&self) -> u64 {
        (self.offsets.len() * 4 + self.stream.len() * 4 + self.lo.len() + 256) as u64
    }
}

pub fn n_blocks(n: u64, block_size: u32) -> usize {
    n.div_ceil(block_size as u64) as usize
}

pub fn hi_histogram(data: &[u8]) -> [u64; 256] {
    data.par_chunks(1 << 20)
        .map(|c| {
            let mut h = [0u64; 256];
            for p in c.as_chunks::<2>().0 {
                h[p[1] as usize] += 1;
            }
            h
        })
        .reduce(|| [0u64; 256], |mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        })
}

/// `data`: little-endian BF16 bytes.
pub fn encode_bf16(data: &[u8], block_size: u32) -> Result<EncodedBf16> {
    ensure!(data.len().is_multiple_of(2), "BF16 data has odd byte length");
    ensure!(block_size > 0, "block_size must be > 0");
    let n = (data.len() / 2) as u64;
    let lengths = code_lengths(&hi_histogram(data), MAX_LEN);
    let cb = Codebook::from_lengths(&lengths)?;

    let blocks: Vec<Vec<u32>> = data
        .par_chunks(block_size as usize * 2)
        .map(|chunk| {
            let mut w = BitWriter::with_capacity(chunk.len() / 8);
            for p in chunk.as_chunks::<2>().0 {
                let s = p[1] as usize;
                w.put(cb.codes[s] as u32, cb.lengths[s] as u32);
            }
            w.finish()
        })
        .collect();

    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    let mut total: u64 = 0;
    offsets.push(0);
    for b in &blocks {
        total += b.len() as u64;
        ensure!(total <= u32::MAX as u64, "tensor stream exceeds 16 GiB");
        offsets.push(total as u32);
    }
    let mut stream = Vec::with_capacity(total as usize);
    blocks.iter().for_each(|b| stream.extend_from_slice(b));
    let lo = data.par_chunks(2).map(|p| p[0]).collect();

    Ok(EncodedBf16 { n, block_size, lengths, offsets, stream, lo })
}

/// Borrowed view, so decoding works straight from a memory-mapped file.
pub struct Bf16View<'a> {
    pub n: u64,
    pub block_size: u32,
    pub lengths: &'a [u8; 256],
    pub offsets: &'a [u32],
    pub stream: &'a [u32],
    pub lo: &'a [u8],
}

impl EncodedBf16 {
    pub fn view(&self) -> Bf16View<'_> {
        Bf16View {
            n: self.n,
            block_size: self.block_size,
            lengths: &self.lengths,
            offsets: &self.offsets,
            stream: &self.stream,
            lo: &self.lo,
        }
    }
}

/// Decode into `out` (little-endian BF16 bytes, length `2 * n`).
pub fn decode_bf16(v: &Bf16View, out: &mut [u8]) -> Result<()> {
    let bs = v.block_size as usize;
    ensure!(bs > 0, "block_size must be > 0");
    ensure!(v.n.checked_mul(2) == Some(out.len() as u64), "output size mismatch");
    ensure!(v.lo.len() as u64 == v.n, "low-byte plane size mismatch");
    ensure!(v.offsets.len() == n_blocks(v.n, v.block_size) + 1, "offset table size mismatch");
    let cb = Codebook::from_lengths(v.lengths)?;

    out.par_chunks_mut(bs * 2).enumerate().try_for_each(|(b, chunk)| {
        let (s, e) = (v.offsets[b] as usize, v.offsets[b + 1] as usize);
        if s > e || e > v.stream.len() {
            bail!("corrupt offset table at block {b}");
        }
        let mut r = BitReader::new(&v.stream[s..e]);
        let lo = &v.lo[b * bs..];
        for (i, p) in chunk.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let entry = cb.lut[r.peek(MAX_LEN) as usize];
            let len = (entry >> 8) as u32;
            if len == 0 {
                bail!("invalid code in block {b}");
            }
            r.consume(len);
            p[0] = lo[i];
            p[1] = entry as u8;
        }
        Ok(())
    })
}

/// Decode values `start..start + out.len()` only, from the blocks that hold them
/// (random access, e.g. one row of a table; `cb` from `v.lengths`).
pub fn decode_bf16_range(v: &Bf16View, cb: &Codebook, start: u64, out: &mut [u16]) -> Result<()> {
    let bs = v.block_size as u64;
    ensure!(bs > 0, "block_size must be > 0");
    ensure!(start.checked_add(out.len() as u64).is_some_and(|e| e <= v.n), "range out of bounds");
    ensure!(v.lo.len() as u64 == v.n, "low-byte plane size mismatch");
    ensure!(v.offsets.len() == n_blocks(v.n, v.block_size) + 1, "offset table size mismatch");
    let mut i = 0usize;
    while i < out.len() {
        let pos = start + i as u64;
        let b = (pos / bs) as usize;
        let (s, e) = (v.offsets[b] as usize, v.offsets[b + 1] as usize);
        if s > e || e > v.stream.len() {
            bail!("corrupt offset table at block {b}");
        }
        let mut r = BitReader::new(&v.stream[s..e]);
        let skip = (pos % bs) as usize;
        let take = (out.len() - i).min(bs as usize - skip);
        for j in 0..skip + take {
            let entry = cb.lut[r.peek(MAX_LEN) as usize];
            let len = (entry >> 8) as u32;
            if len == 0 {
                bail!("invalid code in block {b}");
            }
            r.consume(len);
            if j >= skip {
                out[i + j - skip] = u16::from_le_bytes([v.lo[pos as usize + j - skip], entry as u8]);
            }
        }
        i += take;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gaussian-ish BF16 weights from a tiny PRNG (no external deps).
    pub fn fake_weights(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let (u1, u2) = (next().max(1e-300), next());
            let g = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * 0.02;
            let bits = ((g as f32).to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    fn roundtrip(data: &[u8], bs: u32) -> EncodedBf16 {
        let enc = encode_bf16(data, bs).unwrap();
        let mut out = vec![0u8; data.len()];
        decode_bf16(&enc.view(), &mut out).unwrap();
        assert_eq!(out, data);
        enc
    }

    #[test]
    fn gaussian_roundtrip_and_ratio() {
        let data = fake_weights(100_003, 42);
        let enc = roundtrip(&data, DEFAULT_BLOCK_SIZE);
        let ratio = enc.encoded_bytes() as f64 / data.len() as f64;
        assert!(ratio < 0.72, "ratio {ratio}");
    }

    #[test]
    fn edge_cases() {
        roundtrip(&[], 64);
        roundtrip(&[1, 2], 1);
        roundtrip(&fake_weights(1000, 7), 1);
        roundtrip(&fake_weights(1000, 7), 999);
        roundtrip(&[0x3f; 2 * 777], 128); // single symbol
        let all: Vec<u8> = (0..=u16::MAX).flat_map(|v| v.to_le_bytes()).collect();
        roundtrip(&all, 4096); // every symbol, flat distribution
    }

    #[test]
    fn range_decode() {
        let data = fake_weights(10_007, 3);
        let vals: Vec<u16> = data.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        for bs in [1, 64, 1000, 4096] {
            let enc = encode_bf16(&data, bs).unwrap();
            let cb = Codebook::from_lengths(&enc.lengths).unwrap();
            for (start, len) in [(0, 0), (0, 1), (63, 2), (999, 1002), (5000, 5007), (10_006, 1), (0, 10_007)] {
                let mut out = vec![0u16; len];
                decode_bf16_range(&enc.view(), &cb, start as u64, &mut out).unwrap();
                assert_eq!(out, vals[start..start + len], "bs {bs} start {start} len {len}");
            }
        }
    }
}
