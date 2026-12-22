//! Lossless block coding of GGUF quantized tensors (TQ1_0, Q2_K, Q3_K), made to be
//! decoded on a GPU: canonical Huffman codes read LSB-first, and every run of
//! [`STREAM_BLOCKS`] native blocks is one stream that decodes on its own.
//!
//! The tables are shared by a group of tensors. [`Tables::words`] is exactly what a GPU
//! uploads: a directory, the decode tables and (TQ1) the binomial coefficients. The GPU
//! kernels in `amafloat-torch/kernels/gguf.cu` mirror [`Tables::decode_streams`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

/// Native blocks per stream.
pub const STREAM_BLOCKS: usize = 16;
/// Most weight bytes a decoder has to hold at once: streams decode on their own, so large
/// tensors are decoded and used one window at a time.
pub const WINDOW_BYTES: u64 = 8 << 20;
/// Tables per group (Q2_K: 16 code tables, packed scales, super-block scale).
pub const N_TABLES: usize = 18;
/// Directory: `(offset, bits)` per table, then the offset of the binomials.
const DIR_WORDS: usize = 2 * N_TABLES + 1;
/// TQ1 trits per zero-count group.
const G: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Tq1,
    Q2K,
    Q3K,
}

impl Kind {
    /// Bytes of one native block (256 weights).
    pub const fn block_bytes(self) -> usize {
        match self {
            Kind::Tq1 => 54,
            Kind::Q2K => 84,
            Kind::Q3K => 110,
        }
    }

    /// Alphabet size and longest code of table `t`; `None` if the kind has no table `t`.
    fn table(self, t: usize) -> Option<(usize, u32)> {
        match (self, t) {
            (Kind::Tq1, 0) => Some((G + 1, 12)),
            (Kind::Tq1, 1) | (Kind::Q2K, 17) | (Kind::Q3K, 1) => Some((1 << 16, 15)),
            (Kind::Q2K, 0..17) => Some((256, 12)),
            (Kind::Q3K, 0) => Some((1 << 12, 15)),
            _ => None,
        }
    }
}

/// One encoded tensor.
pub struct Coded {
    pub n_blocks: usize,
    /// First word of each stream, and the end of the last one.
    pub offsets: Vec<u32>,
    /// The streams, then one word of padding for the decoder's look-ahead.
    pub words: Vec<u32>,
}

impl Coded {
    pub fn streams(&self) -> usize {
        self.n_blocks.div_ceil(STREAM_BLOCKS)
    }

    /// Bytes in VRAM, without the shared tables.
    pub fn bytes(&self) -> u64 {
        4 * (self.offsets.len() + self.words.len()) as u64
    }
}

pub struct Tables {
    pub kind: Kind,
    /// TQ1: zero-valued trits per block, the same in every block. Else 0.
    pub zeros: u32,
    pub words: Vec<u32>,
    /// `(code, length)` per symbol of each table, for the encoder.
    codes: Vec<Vec<(u32, u8)>>,
}

// ---------- the fields of a native block ----------

enum Field {
    Huff(usize, usize),
    Raw(u64, u32),
}

fn u16at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

const fn binomials() -> [[u64; G + 1]; G + 1] {
    let mut c = [[0u64; G + 1]; G + 1];
    let mut n = 0;
    while n <= G {
        c[n][0] = 1;
        let mut k = 1;
        while k <= n {
            c[n][k] = c[n - 1][k - 1].wrapping_add(c[n - 1][k]);
            k += 1;
        }
        n += 1;
    }
    c
}
static BINOM: [[u64; G + 1]; G + 1] = binomials();

/// Bits that hold a rank among `n` choices.
fn width(n: u64) -> u32 {
    if n <= 1 { 0 } else { 64 - (n - 1).leading_zeros() }
}

fn trits(block: &[u8]) -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut pos = 0;
    for (i, &byte) in block[..52].iter().enumerate() {
        let q = (u32::from(byte) * 243) >> 8;
        let mut p = 81;
        while p >= if i < 48 { 1 } else { 3 } {
            t[pos] = ((q / p) % 3) as u8;
            pos += 1;
            p /= 3;
        }
    }
    t
}

fn untrits(t: &[u8; 256], out: &mut [u8]) {
    let mut pos = 0;
    for (i, byte) in out[..52].iter_mut().enumerate() {
        let (mut q, mut p) = (0u32, 81);
        while p >= if i < 48 { 1 } else { 3 } {
            q += u32::from(t[pos]) * p;
            pos += 1;
            p /= 3;
        }
        *byte = (q * 256).div_ceil(243) as u8;
    }
}

/// Q2_K: byte offset, shift and sub-block of each run of 16 codes.
fn q2_runs() -> impl Iterator<Item = (usize, usize, usize)> {
    (0..2).flat_map(|n| (0..4).flat_map(move |k| (0..2).map(move |h| (16 + 32 * n + 16 * h, 2 * k, 8 * n + 2 * k + h))))
}

/// Q3_K: offsets of the high bits and of the low bits, and the low shift, of code group `g`.
fn q3_group(g: usize) -> (usize, usize, usize) {
    let mask = (g & 1) * 16;
    (mask, mask + 32 + (g >> 3) * 32, g & 6)
}

/// The fields of one block in stream order.
fn walk(kind: Kind, b: &[u8], mut emit: impl FnMut(Field)) {
    match kind {
        Kind::Tq1 => {
            emit(Field::Huff(1, usize::from(u16at(b, 52))));
            let t = trits(b);
            for (i, part) in t.chunks(G).enumerate() {
                let z = part.iter().filter(|&&x| x == 1).count();
                if i + 1 < 256 / G {
                    emit(Field::Huff(0, z));
                }
                let (mut rank, mut seen, mut signs, mut n) = (0u64, 0, 0u64, 0u32);
                for (p, &x) in part.iter().enumerate() {
                    if x == 1 {
                        seen += 1;
                        rank = rank.wrapping_add(BINOM[p][seen]);
                    } else {
                        signs |= u64::from(x >> 1) << n;
                        n += 1;
                    }
                }
                emit(Field::Raw(rank, width(BINOM[G][z])));
                emit(Field::Raw(signs, n));
            }
        }
        Kind::Q2K => {
            for &s in &b[..16] {
                emit(Field::Huff(16, usize::from(s)));
            }
            emit(Field::Huff(17, usize::from(u16at(b, 80))));
            emit(Field::Raw(u64::from(u16at(b, 82)), 16));
            for (off, sh, is) in q2_runs() {
                let z = usize::from(b[is] >> 4);
                for q in 0..4 {
                    let s = (0..4).fold(0, |s, i| s | (usize::from((b[off + q * 4 + i] >> sh) & 3) << (2 * i)));
                    emit(Field::Huff(z, s));
                }
            }
        }
        Kind::Q3K => {
            emit(Field::Huff(1, usize::from(u16at(b, 108))));
            for &s in &b[96..108] {
                emit(Field::Raw(u64::from(s), 8));
            }
            for g in 0..16 {
                let (mask, low, sh) = q3_group(g);
                for q in 0..4 {
                    let s = (0..4).fold(0, |s, i| {
                        let j = q * 4 + i;
                        let v = ((b[low + j] >> sh) & 3) | (((b[mask + j] >> (g >> 1)) & 1) << 2);
                        s | (usize::from(v) << (3 * i))
                    });
                    emit(Field::Huff(0, s));
                }
            }
        }
    }
}

// ---------- Huffman ----------

/// Length-limited code lengths of the used symbols: flatten the counts until the tree fits.
fn lengths(mut f: Vec<u64>, max: u32) -> Vec<u32> {
    if f.len() < 2 {
        return vec![1; f.len()];
    }
    loop {
        let mut parent = vec![0usize; 2 * f.len() - 1];
        let mut q: BinaryHeap<Reverse<(u64, usize)>> = f.iter().enumerate().map(|(i, &c)| Reverse((c, i))).collect();
        let mut next = f.len();
        while q.len() > 1 {
            let (Some(Reverse((a, i))), Some(Reverse((b, j)))) = (q.pop(), q.pop()) else { break };
            parent[i] = next;
            parent[j] = next;
            q.push(Reverse((a + b, next)));
            next += 1;
        }
        let mut depth = vec![0u32; next];
        for i in (0..next - 1).rev() {
            depth[i] = depth[parent[i]] + 1;
        }
        depth.truncate(f.len());
        if depth.iter().all(|&d| d <= max) {
            return depth;
        }
        f.iter_mut().for_each(|c| *c = *c / 2 + 1);
    }
}

/// Canonical code, bit-reversed for LSB-first reading, and its decode table
/// (`1 << bits` entries `symbol << 8 | length`; length 0 is invalid).
pub(crate) fn codebook(freq: &[u64], max: u32) -> (Vec<(u32, u8)>, Vec<u32>, u32) {
    let used: Vec<usize> = (0..freq.len()).filter(|&i| freq[i] > 0).collect();
    let lens = lengths(used.iter().map(|&i| freq[i]).collect(), max);
    let bits = lens.iter().copied().max().unwrap_or(0);
    let mut codes = vec![(0u32, 0u8); freq.len()];
    let mut lut = vec![0u32; 1 << bits];
    let mut order: Vec<(u32, usize)> = lens.into_iter().zip(used).collect();
    order.sort_unstable();
    let (mut code, mut prev) = (0u32, 0u32);
    for (l, s) in order {
        code <<= l - prev;
        prev = l;
        let rev = code.reverse_bits() >> (32 - l);
        codes[s] = (rev, l as u8);
        for k in (rev as usize..lut.len()).step_by(1 << l) {
            lut[k] = (s as u32) << 8 | l;
        }
        code += 1;
    }
    (codes, lut, bits)
}

pub(crate) struct Writer {
    pub(crate) words: Vec<u32>,
    pub(crate) acc: u128,
    pub(crate) n: u32,
}

impl Writer {
    pub(crate) fn put(&mut self, v: u64, bits: u32) {
        self.acc |= u128::from(v) << self.n;
        self.n += bits;
        while self.n >= 32 {
            self.words.push(self.acc as u32);
            self.acc >>= 32;
            self.n -= 32;
        }
    }

    /// Start the next stream on a word boundary.
    pub(crate) fn flush(&mut self) {
        if self.n > 0 {
            self.words.push(self.acc as u32);
        }
        (self.acc, self.n) = (0, 0);
    }
}

pub(crate) struct Reader<'a> {
    pub(crate) words: &'a [u32],
    pub(crate) pos: usize,
}

impl Reader<'_> {
    /// The next `bits <= 32` bits, zeros past the end.
    pub(crate) fn peek(&self, bits: u32) -> u32 {
        let w = |i: usize| u64::from(self.words.get(i).copied().unwrap_or(0));
        let i = self.pos / 32;
        let x = (w(i) | w(i + 1) << 32) >> (self.pos % 32);
        (x & ((1u64 << bits) - 1)) as u32
    }

    pub(crate) fn get(&mut self, bits: u32) -> u64 {
        let low = bits.min(32);
        let mut v = u64::from(self.peek(low));
        self.pos += low as usize;
        if bits > 32 {
            v |= u64::from(self.peek(bits - 32)) << 32;
            self.pos += (bits - 32) as usize;
        }
        v
    }
}

impl Tables {
    /// One set of tables for `tensors` (native GGUF bytes of one kind). `None` when this
    /// coding cannot restore them exactly: TQ1 with bytes that are not canonical trit
    /// packings, or with a varying number of zeros per block; or no data at all.
    pub fn build(kind: Kind, tensors: &[&[u8]]) -> Result<Option<Tables>> {
        let bb = kind.block_bytes();
        ensure!(tensors.iter().all(|t| t.len().is_multiple_of(bb)), "{kind:?}: length is not a whole number of blocks");
        let Some(first) = tensors.iter().find(|t| !t.is_empty()) else { return Ok(None) };
        let zeros = match kind {
            Kind::Tq1 => trits(&first[..bb]).iter().filter(|&&t| t == 1).count() as u32,
            _ => 0,
        };
        let exact = |b: &[u8]| {
            let t = trits(b);
            let mut again = [0u8; 52];
            untrits(&t, &mut again);
            again == b[..52] && t.iter().filter(|&&x| x == 1).count() as u32 == zeros
        };
        if kind == Kind::Tq1 && !tensors.par_iter().all(|t| t.par_chunks(bb).all(exact)) {
            return Ok(None);
        }

        let empty = || (0..N_TABLES).map(|t| vec![0u64; kind.table(t).map_or(0, |x| x.0)]).collect::<Vec<_>>();
        let add = |mut a: Vec<Vec<u64>>, b: Vec<Vec<u64>>| {
            for (x, y) in a.iter_mut().zip(b) {
                x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
            }
            a
        };
        let freq = tensors
            .par_iter()
            .flat_map(|t| t.par_chunks(bb * 4096))
            .fold(empty, |mut h, blocks| {
                for b in blocks.chunks_exact(bb) {
                    walk(kind, b, |f| {
                        if let Field::Huff(t, s) = f {
                            h[t][s] += 1;
                        }
                    });
                }
                h
            })
            .reduce(empty, add);

        let mut words = vec![0u32; DIR_WORDS];
        let mut codes = Vec::with_capacity(N_TABLES);
        for (t, f) in freq.iter().enumerate() {
            let (code, lut, bits) = codebook(f, kind.table(t).map_or(1, |x| x.1));
            (words[2 * t], words[2 * t + 1]) = (words.len() as u32, bits);
            words.extend(lut);
            codes.push(code);
        }
        if kind == Kind::Tq1 {
            words[2 * N_TABLES] = words.len() as u32;
            words.extend(BINOM.iter().flatten().flat_map(|&c| [c as u32, (c >> 32) as u32]));
        }
        Ok(Some(Tables { kind, zeros, words, codes }))
    }

    /// Bytes of the shared buffer in VRAM.
    pub fn bytes(&self) -> u64 {
        4 * self.words.len() as u64
    }

    pub fn encode(&self, data: &[u8]) -> Result<Coded> {
        let bb = self.kind.block_bytes();
        ensure!(data.len().is_multiple_of(bb), "{:?}: length is not a whole number of blocks", self.kind);
        let streams: Vec<Vec<u32>> = data
            .par_chunks(bb * STREAM_BLOCKS)
            .map(|blocks| {
                let mut w = Writer { words: Vec::new(), acc: 0, n: 0 };
                let mut missing = false;
                for b in blocks.chunks_exact(bb) {
                    walk(self.kind, b, |f| match f {
                        Field::Huff(t, s) => {
                            let (code, len) = self.codes[t][s];
                            missing |= len == 0;
                            w.put(u64::from(code), u32::from(len));
                        }
                        Field::Raw(v, bits) => w.put(v, bits),
                    });
                }
                w.flush();
                ensure!(!missing, "{:?}: a symbol is missing from the shared tables", self.kind);
                Ok(w.words)
            })
            .collect::<Result<_>>()?;
        let total: usize = streams.iter().map(Vec::len).sum();
        ensure!(total < u32::MAX as usize, "tensor too large for 32-bit stream offsets");
        let mut words = Vec::with_capacity(total + 1);
        let mut offsets = Vec::with_capacity(streams.len() + 1);
        offsets.push(0);
        for s in streams {
            words.extend(s);
            offsets.push(words.len() as u32);
        }
        words.push(0);
        Ok(Coded { n_blocks: data.len() / bb, offsets, words })
    }

    pub fn decode(&self, c: &Coded) -> Result<Vec<u8>> {
        self.decode_streams(c, 0, c.streams())
    }

    /// Native bytes of the blocks of streams `first..first + count`.
    pub fn decode_streams(&self, c: &Coded, first: usize, count: usize) -> Result<Vec<u8>> {
        let bb = self.kind.block_bytes();
        ensure!(c.offsets.len() == c.streams() + 1 && first + count <= c.streams(), "bad stream range");
        let from = first * STREAM_BLOCKS;
        let blocks = c.n_blocks.min((first + count) * STREAM_BLOCKS).saturating_sub(from);
        let mut out = vec![0u8; blocks * bb];
        out.par_chunks_mut(bb * STREAM_BLOCKS).enumerate().try_for_each(|(i, chunk)| {
            let s = first + i;
            let words = c.words.get(c.offsets[s] as usize..c.offsets[s + 1] as usize).context("bad stream offsets")?;
            let mut r = Reader { words, pos: 0 };
            chunk.chunks_exact_mut(bb).try_for_each(|b| self.block(&mut r, b))
        })?;
        Ok(out)
    }

    fn symbol(&self, r: &mut Reader, t: usize) -> Result<usize> {
        let (at, bits) = (self.words[2 * t] as usize, self.words[2 * t + 1]);
        let e = self.words[at + r.peek(bits) as usize];
        if e & 0xff == 0 {
            bail!("{:?}: invalid code in stream", self.kind);
        }
        r.pos += (e & 0xff) as usize;
        Ok((e >> 8) as usize)
    }

    /// Decode one block into the zeroed `b`.
    fn block(&self, r: &mut Reader, b: &mut [u8]) -> Result<()> {
        match self.kind {
            Kind::Tq1 => {
                let scale = self.symbol(r, 1)? as u16;
                b[52..].copy_from_slice(&scale.to_le_bytes());
                let mut t = [0u8; 256];
                let mut left = self.zeros as usize;
                for (i, part) in t.chunks_mut(G).enumerate() {
                    let z = if i + 1 < 256 / G { self.symbol(r, 0)? } else { left };
                    ensure!(z <= left && z <= G, "Tq1: impossible zero count");
                    left -= z;
                    let mut rank = r.get(width(BINOM[G][z]));
                    let mut need = z;
                    for p in (0..G).rev() {
                        if need > 0 && rank >= BINOM[p][need] {
                            rank -= BINOM[p][need];
                            need -= 1;
                            part[p] = 1;
                        }
                    }
                    for x in part.iter_mut().filter(|x| **x != 1) {
                        *x = 2 * r.get(1) as u8;
                    }
                }
                untrits(&t, b);
            }
            Kind::Q2K => {
                for i in 0..16 {
                    b[i] = self.symbol(r, 16)? as u8;
                }
                let scale = self.symbol(r, 17)? as u16;
                b[80..82].copy_from_slice(&scale.to_le_bytes());
                let dmin = r.get(16) as u16;
                b[82..84].copy_from_slice(&dmin.to_le_bytes());
                for (off, sh, is) in q2_runs() {
                    let z = usize::from(b[is] >> 4);
                    for q in 0..4 {
                        let s = self.symbol(r, z)?;
                        for i in 0..4 {
                            b[off + q * 4 + i] |= (((s >> (2 * i)) & 3) as u8) << sh;
                        }
                    }
                }
            }
            Kind::Q3K => {
                let scale = self.symbol(r, 1)? as u16;
                b[108..110].copy_from_slice(&scale.to_le_bytes());
                for i in 96..108 {
                    b[i] = r.get(8) as u8;
                }
                for g in 0..16 {
                    let (mask, low, sh) = q3_group(g);
                    for q in 0..4 {
                        let s = self.symbol(r, 0)?;
                        for i in 0..4 {
                            let v = ((s >> (3 * i)) & 7) as u8;
                            let j = q * 4 + i;
                            b[low + j] |= (v & 3) << sh;
                            b[mask + j] |= (v >> 2) << (g >> 1);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
