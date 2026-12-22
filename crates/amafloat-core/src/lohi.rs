//! Lossless coding of the low byte of BF16 values given their high byte, as a layer on top
//! of the high-byte codec of `.amaf`, which stores the low byte raw.
//!
//! The top [`TOP_BITS`] bits of the low byte (last exponent bit and leading mantissa) are
//! Huffman-coded with a table per high byte; the rest stay raw, at a fixed position. High
//! bytes whose table would not pay for itself have none and store those bits flat.
//! Streams follow the `.amaf` blocks, so one GPU thread decodes one block of both planes
//! (`amafloat-torch/kernels/gguf.cu`, `lohi_decode`).

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::blockcodec::{Reader, Writer, codebook};
use crate::codec::{Bf16View, decode_bf16_range};
use crate::huffman;

/// Values handled at once: a tensor of any size costs tens of MB to code and check.
pub const CHUNK_VALUES: usize = 1 << 22;

/// Walk a coded BF16 tensor in chunks of whole blocks, at least `values` long:
/// `f(first block, high bytes, low bytes)`. `crc32` of the original bytes is checked at the end.
pub fn for_each_chunk(v: &Bf16View, crc32: Option<u32>, values: usize, mut f: impl FnMut(usize, &[u8], &[u8]) -> Result<()>) -> Result<()> {
    let bs = v.block_size as usize;
    ensure!(bs > 0, "lohi: block size is 0");
    let n = usize::try_from(v.n)?;
    ensure!(v.lo.len() == n, "lohi: low-byte plane size mismatch");
    let chunk = values.max(1).next_multiple_of(bs);
    let cb = huffman::Codebook::from_lengths(v.lengths)?;
    let mut hasher = crc32fast::Hasher::new();
    for start in (0..n).step_by(chunk) {
        let mut decoded = vec![0u16; chunk.min(n - start)];
        decoded.par_chunks_mut(bs).enumerate().try_for_each(|(b, out)| decode_bf16_range(v, &cb, (start + b * bs) as u64, out))?;
        hasher.update(bytemuck::cast_slice(&decoded));
        let hi: Vec<u8> = decoded.iter().map(|&x| (x >> 8) as u8).collect();
        f(start / bs, &hi, &v.lo[start..start + hi.len()])?;
    }
    ensure!(crc32.is_none_or(|want| want == hasher.finalize()), "lohi: checksum mismatch (file is corrupt)");
    Ok(())
}

pub const TOP_BITS: u32 = 5;
const RAW_BITS: u32 = 8 - TOP_BITS;
const MAX_LEN: u32 = 8;
/// Words of one decode table: `1 << MAX_LEN` entries of 16 bits.
const LUT_WORDS: usize = 1 << (MAX_LEN - 1);

pub struct LoHi {
    pub n: usize,
    pub block_size: u32,
    /// For each high byte the word offset of its table (0 = none), then the tables:
    /// `symbol << 8 | length` entries, two to a word.
    pub tables: Vec<u32>,
    /// First word of each block in `stream`, and the end of the last one.
    pub offsets: Vec<u32>,
    /// The coded top bits, then one word of padding.
    pub stream: Vec<u32>,
    /// The low [`RAW_BITS`] of every value, packed LSB-first, then one word of padding.
    pub raw: Vec<u32>,
}

/// Code `lo` given `hi` (one byte each per value), in blocks of `block_size` values.
pub fn encode(hi: &[u8], lo: &[u8], block_size: u32) -> Result<LoHi> {
    ensure!(hi.len() == lo.len(), "lohi: planes differ in length");
    ensure!(block_size > 0, "lohi: block size is 0");
    let mut freq = vec![[0u64; 1 << TOP_BITS]; 256];
    for (&h, &l) in hi.iter().zip(lo) {
        freq[usize::from(h)][usize::from(l >> RAW_BITS)] += 1;
    }

    let mut tables = vec![0u32; 256];
    let mut codes: Vec<Option<Vec<(u32, u8)>>> = vec![None; 256];
    for (h, f) in freq.iter().enumerate() {
        let flat = f.iter().sum::<u64>() * u64::from(TOP_BITS);
        if flat <= 32 * LUT_WORDS as u64 {
            continue;
        }
        let (code, lut, _) = codebook(f, MAX_LEN);
        let coded: u64 = f.iter().zip(&code).map(|(&f, c)| f * u64::from(c.1)).sum();
        if coded + 32 * LUT_WORDS as u64 >= flat {
            continue;
        }
        tables[h] = tables.len() as u32;
        // Codes are read LSB-first, so a shorter table just repeats.
        let entry = |i: usize| lut[i % lut.len()] & 0xffff;
        tables.extend((0..LUT_WORDS).map(|w| entry(2 * w) | entry(2 * w + 1) << 16));
        codes[h] = Some(code);
    }

    let bs = block_size as usize;
    let blocks: Vec<Vec<u32>> = hi
        .par_chunks(bs)
        .zip(lo.par_chunks(bs))
        .map(|(hi, lo)| {
            let mut w = Writer { words: Vec::new(), acc: 0, n: 0 };
            for (&h, &l) in hi.iter().zip(lo) {
                let s = usize::from(l >> RAW_BITS);
                match &codes[usize::from(h)] {
                    Some(c) => w.put(u64::from(c[s].0), u32::from(c[s].1)),
                    None => w.put(s as u64, TOP_BITS),
                }
            }
            w.flush();
            w.words
        })
        .collect();
    let mut offsets = vec![0u32];
    let mut stream = Vec::with_capacity(blocks.iter().map(Vec::len).sum::<usize>() + 1);
    for b in blocks {
        stream.extend(b);
        offsets.push(u32::try_from(stream.len()).context("lohi: tensor too large")?);
    }
    stream.push(0);

    let mut w = Writer { words: Vec::new(), acc: 0, n: 0 };
    for &l in lo {
        w.put(u64::from(l & ((1 << RAW_BITS) - 1)), RAW_BITS);
    }
    w.flush();
    w.words.push(0);
    Ok(LoHi { n: lo.len(), block_size, tables, offsets, stream, raw: w.words })
}

impl LoHi {
    /// Bytes in VRAM, in place of `n` raw low bytes.
    pub fn bytes(&self) -> u64 {
        4 * (self.tables.len() + self.offsets.len() + self.stream.len() + self.raw.len()) as u64
    }

    /// The low bytes, given the high bytes.
    pub fn decode(&self, hi: &[u8]) -> Result<Vec<u8>> {
        let bs = self.block_size as usize;
        ensure!(bs > 0 && hi.len() == self.n, "lohi: size mismatch");
        ensure!(self.offsets.len() == self.n.div_ceil(bs) + 1, "lohi: offset table size mismatch");
        ensure!(self.tables.len() >= 256 && self.raw.len() > (self.n * RAW_BITS as usize) / 32, "lohi: truncated");
        let mut lo = vec![0u8; self.n];
        lo.par_chunks_mut(bs).zip(hi.par_chunks(bs)).enumerate().try_for_each(|(b, (lo, hi))| {
            let words = self.stream.get(self.offsets[b] as usize..self.offsets[b + 1] as usize).context("lohi: bad offsets")?;
            let mut r = Reader { words, pos: 0 };
            let mut raw = Reader { words: &self.raw, pos: b * bs * RAW_BITS as usize };
            for (l, &h) in lo.iter_mut().zip(hi) {
                let at = self.tables[usize::from(h)] as usize;
                let top = if at == 0 {
                    r.get(TOP_BITS) as u32
                } else {
                    let i = r.peek(MAX_LEN) as usize;
                    let e = (self.tables.get(at + i / 2).context("lohi: bad table offset")? >> (16 * (i % 2))) & 0xffff;
                    ensure!(e & 0xff != 0, "lohi: invalid code");
                    r.pos += (e & 0xff) as usize;
                    e >> 8
                };
                *l = (top << RAW_BITS) as u8 | raw.get(RAW_BITS) as u8;
            }
            Ok(())
        })?;
        Ok(lo)
    }
}
