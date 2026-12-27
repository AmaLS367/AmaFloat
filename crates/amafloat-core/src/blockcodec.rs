//! Lossless block coding with shared canonical Huffman or rANS tables.
//! Each stream can be decoded independently on the CPU or GPU.
//!
//! The tables are shared by a group of tensors. [`Tables::words`] is exactly what a GPU
//! uploads: a directory, the decode tables and (TQ1) the rank transitions. The GPU
//! kernels in `amafloat-torch/kernels/gguf.cu` mirror [`Tables::decode_streams`].

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

/// Native blocks per stream for Q2_K and Q3_K.
pub const STREAM_BLOCKS: usize = 16;
/// Most weight bytes a decoder has to hold at once: streams decode on their own, so large
/// tensors are decoded and used one window at a time.
pub const WINDOW_BYTES: u64 = 8 << 20;
/// Tables per group (Q2_K: 16 code tables, packed scales, super-block scale and minimum).
pub const N_TABLES: usize = 19;
/// Directory: `(offset, bits)` per table, then the offset of the rank transitions.
const DIR_WORDS: usize = 2 * N_TABLES + 1;
mod ans;
mod ternary;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Tq1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q4_0,
    Q5_0,
    Q8_0,
    /// BF16 or F16, coded by byte planes.
    Half,
    /// I8 or FP8.
    Byte,
}

impl Kind {
    /// Bytes of one native quantization block, or one scalar for unpacked weights.
    pub const fn block_bytes(self) -> usize {
        match self {
            Kind::Tq1 => 54,
            Kind::Q2K => 84,
            Kind::Q3K => 110,
            Kind::Q4K => 144,
            Kind::Q5K => 176,
            Kind::Q6K => 210,
            Kind::Q4_0 => 18,
            Kind::Q5_0 => 22,
            Kind::Q8_0 => 34,
            Kind::Half => 2,
            Kind::Byte => 1,
        }
    }

    /// Amortize stream offsets and alignment over at least 1 KiB for scalar weights.
    pub const fn stream_blocks(self) -> usize {
        match self {
            Kind::Half | Kind::Byte => 2048,
            Kind::Tq1 => 128,
            Kind::Q4_0 | Kind::Q5_0 | Kind::Q8_0 => 128,
            Kind::Q4K | Kind::Q5K | Kind::Q6K => 32,
            _ => STREAM_BLOCKS,
        }
    }

    /// Split large tensors at stream boundaries. Each chunk has its own
    /// offset array and look-ahead word, both counted in the coded size.
    pub const fn chunk_bytes(self) -> usize {
        let stream = self.block_bytes() * self.stream_blocks();
        (32 << 20) / stream * stream
    }

    /// Alphabet size and longest code of table `t`; `None` if the kind has no table `t`.
    fn table(self, t: usize) -> Option<(usize, u32)> {
        match (self, t) {
            (Kind::Tq1, 0..2) | (Kind::Q2K, 17..19) | (Kind::Q3K, 1) => Some((1 << 16, 15)),
            (Kind::Q2K, 0..17) => Some((256, 12)),
            (Kind::Q3K | Kind::Q6K, 0) | (Kind::Q3K, 2) => Some((1 << 12, 15)),
            (Kind::Q4K, 0..14) => Some((256, 12)),
            (Kind::Q5K, 0..14) | (Kind::Q5_0, 0) => Some((1024, 14)),
            (Kind::Q4K | Kind::Q5K, 14..16) => Some((64, 10)),
            (Kind::Q4K | Kind::Q5K, 16..18) | (Kind::Q6K, 1..3) | (Kind::Q4_0 | Kind::Q8_0, 0..2) | (Kind::Q5_0, 1) | (Kind::Half, 0..17) | (Kind::Byte, 0) => {
                Some((256, 12))
            }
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
        self.offsets.len().saturating_sub(1)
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
    ans: Option<ans::Model>,
}

// ---------- the fields of a native block ----------

enum Field {
    Huff(usize, usize),
    Raw(u64, u32),
}

fn u16at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

/// Bits that hold a rank among `n` choices.
fn width(n: u64) -> u32 {
    if n <= 1 { 0 } else { 64 - (n - 1).leading_zeros() }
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

/// Q4_K/Q5_K store eight (scale, minimum) pairs in twelve bytes.
fn scale_min(b: &[u8], g: usize) -> (u8, u8) {
    if g < 4 { (b[4 + g] & 63, b[8 + g] & 63) } else { ((b[8 + g] & 15) | (b[g] >> 6) << 4, (b[8 + g] >> 4) | (b[4 + g] >> 6) << 4) }
}

/// Restore the split scale/minimum fields, in sub-block order.
fn put_scale_min(b: &mut [u8], g: usize, sc: u8, mn: u8) {
    if g < 4 {
        b[4 + g] = sc;
        b[8 + g] = mn;
    } else {
        b[g] |= (sc >> 4) << 6;
        b[4 + g] |= (mn >> 4) << 6;
        b[8 + g] = (sc & 15) | (mn << 4);
    }
}

/// Group pairs by the zero point dmin * minimum / (d * scale). Use half steps for
/// Q4 and whole steps for Q5. Integer FP16 magnitudes in units of 2^-24 make
/// bucket boundaries identical on CPU and GPU, even with subnormal scales.
/// Out-of-range or nonfinite scales only affect table choice, never stored bits.
fn zero_bucket(d: u16, dm: u16, scale: u8, minimum: u8, five: bool) -> usize {
    let magnitude = |bits: u16| {
        let e = (bits >> 10) & 31;
        u64::from((bits & 1023) | (u16::from(e != 0) << 10)) << e.saturating_sub(1)
    };
    let step = magnitude(d) * u64::from(scale);
    if step == 0 {
        return 0;
    }
    let z = ((magnitude(dm) * u64::from(minimum)) << usize::from(!five)) / step;
    z.saturating_sub(if five { 9 } else { 8 }).min(13) as usize
}

/// Q3_K sub-scales and Q6_K weights share a layout. Two 6-bit values
/// share a low byte. A separate byte holds the top two bits of four values.
fn pair6(low: u8, mask: u8, shift: usize) -> usize {
    let h = mask >> shift;
    usize::from(low) | (usize::from(h & 3) << 8) | (usize::from((h >> 4) & 3) << 10)
}

fn mask6(pair: usize, shift: usize) -> u8 {
    ((((pair >> 8) & 3) | (((pair >> 10) & 3) << 4)) as u8) << shift
}

/// The fields of one block in stream order.
fn walk(kind: Kind, b: &[u8], mut emit: impl FnMut(Field)) {
    match kind {
        Kind::Tq1 => unreachable!("TQ1 is coded a stream at a time"),
        Kind::Q2K => {
            for &s in &b[..16] {
                emit(Field::Huff(16, usize::from(s)));
            }
            emit(Field::Huff(17, usize::from(u16at(b, 80))));
            emit(Field::Huff(18, usize::from(u16at(b, 82))));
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
            for j in 0..8 {
                emit(Field::Huff(2, pair6(b[96 + j], b[104 + j % 4], (j / 4) * 2)));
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
        Kind::Q4K | Kind::Q5K => {
            let five = kind == Kind::Q5K;
            for i in 0..2 {
                emit(Field::Raw(u64::from(b[2 * i]), 8));
                emit(Field::Huff(16 + i, usize::from(b[2 * i + 1])));
            }
            for g in 0..8 {
                let (sc, mn) = scale_min(b, g);
                emit(Field::Huff(14, usize::from(sc)));
                emit(Field::Huff(15, usize::from(mn)));
                let t = zero_bucket(u16at(b, 0), u16at(b, 2), sc, mn, five);
                let off = (if five { 48 } else { 16 }) + (g / 2) * 32;
                let q = |j: usize| {
                    let lo = (b[off + j] >> (4 * (g & 1))) & 15;
                    let hi = if five { ((b[16 + j] >> g) & 1) << 4 } else { 0 };
                    usize::from(lo | hi)
                };
                for j in (0..32).step_by(2) {
                    emit(Field::Huff(t, q(j) | (q(j + 1) << (4 + usize::from(five)))));
                }
            }
        }
        Kind::Q6K => {
            emit(Field::Raw(u64::from(b[208]), 8));
            emit(Field::Huff(2, usize::from(b[209])));
            for &sc in &b[192..208] {
                emit(Field::Huff(1, usize::from(sc)));
            }
            // Each low byte supplies both nibbles. Join their two high bits
            // from the corresponding mask byte before coding the pair.
            for j in 0..128 {
                let mask = b[128 + (j / 64) * 32 + j % 32];
                emit(Field::Huff(0, pair6(b[j], mask, (j / 32 % 2) * 2)));
            }
        }
        Kind::Q4_0 | Kind::Q5_0 | Kind::Q8_0 => {
            emit(Field::Raw(u64::from(b[0]), 8));
            emit(Field::Huff(1, usize::from(b[1])));
            if kind == Kind::Q5_0 {
                for j in 0..16 {
                    let hi = |k: usize| usize::from((b[k + j / 8] >> (j % 8)) & 1);
                    emit(Field::Huff(0, usize::from(b[6 + j]) | (hi(2) << 8) | (hi(4) << 9)));
                }
            } else {
                for &q in &b[2..] {
                    emit(Field::Huff(0, usize::from(q)));
                }
            }
        }
        Kind::Half => {
            emit(Field::Huff(16, usize::from(b[1])));
            emit(Field::Huff(usize::from(b[1] & 15), usize::from(b[0])));
        }
        Kind::Byte => emit(Field::Huff(0, usize::from(b[0]))),
    }
}

// ---------- Huffman ----------

/// Optimal length-limited code via package-merge. A package is a pair from
/// the previous sorted list. If k packages are selected, their children are
/// exactly its first 2k entries, so we only need to remember leaf indices.
fn lengths(f: Vec<u64>, max: u32) -> Vec<u32> {
    let n = f.len();
    if n < 2 {
        return vec![1; n];
    }
    let mut leaves: Vec<_> = f.into_iter().enumerate().map(|(i, w)| (w, i)).collect();
    leaves.sort_unstable();
    let mut levels = Vec::with_capacity(max as usize);
    let mut list = leaves.clone();
    for level in 0..max {
        levels.push(list.iter().map(|&(_, i)| i).collect::<Vec<_>>());
        if level + 1 == max {
            break;
        }
        let mut pairs = list.as_chunks::<2>().0.iter().map(|p| (p[0].0 + p[1].0, n)).peekable();
        let mut next = Vec::with_capacity(2 * n);
        for &leaf in &leaves {
            while let Some(pair) = pairs.next_if(|p| *p < leaf) {
                next.push(pair);
            }
            next.push(leaf);
        }
        next.extend(pairs);
        list = next;
    }
    let mut out = vec![0; n];
    let mut take = 2 * n - 2;
    for indices in levels.iter().rev() {
        let mut packages = 0;
        for &i in &indices[..take] {
            if i == n {
                packages += 1;
            } else {
                out[i] += 1;
            }
        }
        take = packages * 2;
    }
    out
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
    /// One set of tables for `tensors` (native bytes of one kind). `None` when this
    /// coding cannot restore them exactly: TQ1 with bytes that are not canonical trit
    /// packings, or with a varying number of zeros per block; or no data at all.
    pub fn build(kind: Kind, tensors: &[&[u8]]) -> Result<Option<Tables>> {
        let bb = kind.block_bytes();
        ensure!(tensors.iter().all(|t| t.len().is_multiple_of(bb)), "{kind:?}: length is not a whole number of blocks");
        let Some(first) = tensors.iter().find(|t| !t.is_empty()) else { return Ok(None) };
        let zeros = if kind == Kind::Tq1 {
            let Some(z) = ternary::zeros(first) else { return Ok(None) };
            if !tensors.par_iter().all(|t| t.par_chunks_exact(bb).all(|b| ternary::zeros(b) == Some(z))) {
                return Ok(None);
            }
            z
        } else {
            0
        };

        let empty = || (0..N_TABLES).map(|t| vec![0u64; kind.table(t).map_or(0, |x| x.0)]).collect::<Vec<_>>();
        let add = |mut a: Vec<Vec<u64>>, b: Vec<Vec<u64>>| {
            for (x, y) in a.iter_mut().zip(b) {
                x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
            }
            a
        };
        let freq = tensors
            .par_iter()
            .flat_map(|t| t.par_chunks(bb * (4096.max(65536 / bb))))
            .fold(empty, |mut h, blocks| {
                if kind == Kind::Tq1 {
                    for stream in blocks.chunks(bb * kind.stream_blocks()) {
                        for (t, s) in ternary::scales(stream) {
                            h[t][s] += 1;
                        }
                    }
                    return h;
                }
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
            let Some((alphabet, max)) = kind.table(t) else {
                codes.push(Vec::new());
                continue;
            };
            // A zero lookup width means a fixed-width field, with its width
            // in the offset slot. Also covers 16-bit scales with > 2^15 symbols.
            let flat = width(alphabet as u64);
            let n: u64 = f.iter().sum();
            let used = f.iter().filter(|&&v| v != 0).count();
            let mut best = None;
            let mut best_cost = n * u64::from(flat);
            let mut limit = max;
            // A shorter maximum length shrinks the lookup table and can win
            // on small groups. Stop when even a free table cannot beat best.
            while used > 0 && limit > 0 && used <= 1 << limit {
                let (code, lut, bits) = codebook(f, limit);
                let data = f.iter().zip(&code).map(|(&count, &(_, len))| count * u64::from(len)).sum::<u64>();
                if data >= best_cost {
                    break;
                }
                let cost = data + 32 * lut.len() as u64;
                if cost < best_cost {
                    best = Some((code, lut, bits));
                    best_cost = cost;
                }
                limit = bits - 1;
            }
            let Some((code, lut, bits)) = best else {
                words[2 * t] = flat;
                codes.push(f.iter().enumerate().map(|(s, &count)| (s as u32, if count == 0 { 0 } else { flat as u8 })).collect());
                continue;
            };
            (words[2 * t], words[2 * t + 1]) = (words.len() as u32, bits);
            words.extend(lut);
            codes.push(code);
        }
        if kind == Kind::Tq1 {
            words[2 * N_TABLES] = words.len() as u32;
            ternary::append(&mut words, zeros as usize);
        }
        Ok(Some(Tables { kind, zeros, words, codes, ans: None }))
    }

    /// Bytes of the shared buffer in VRAM.
    pub fn bytes(&self) -> u64 {
        4 * self.words.len() as u64
    }

    pub fn encode(&self, data: &[u8]) -> Result<Coded> {
        let bb = self.kind.block_bytes();
        ensure!(data.len().is_multiple_of(bb), "{:?}: length is not a whole number of blocks", self.kind);
        let streams: Vec<Vec<u32>> = data
            .par_chunks(bb * self.kind.stream_blocks())
            .map(|blocks| {
                if let Some(ans) = &self.ans {
                    return ans.encode(self.kind, blocks);
                }
                let mut w = Writer { words: Vec::with_capacity(blocks.len().div_ceil(4)), acc: 0, n: 0 };
                if self.kind == Kind::Tq1 {
                    self.encode_tq(blocks, &mut w)?;
                    w.flush();
                    return Ok(w.words);
                }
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
        let stride = self.kind.stream_blocks();
        ensure!(c.offsets.len() == c.n_blocks.div_ceil(stride) + 1 && first <= c.streams() && count <= c.streams() - first, "bad stream range");
        let from = first * stride;
        let blocks = c.n_blocks.min((first + count) * stride).saturating_sub(from);
        let mut out = vec![0u8; blocks * bb];
        out.par_chunks_mut(bb * self.kind.stream_blocks()).enumerate().try_for_each(|(i, chunk)| {
            let s = first + i;
            let words = c.words.get(c.offsets[s] as usize..c.offsets[s + 1] as usize).context("bad stream offsets")?;
            if self.is_rans() {
                return self.decode_ans(words, chunk);
            }
            let mut r = Reader { words, pos: 0 };
            if self.kind == Kind::Tq1 {
                self.decode_tq(&mut r, chunk)?;
            } else {
                chunk.chunks_exact_mut(bb).try_for_each(|b| self.block(&mut r, b))?;
            }
            ensure!(r.pos.div_ceil(32) == words.len(), "bad stream length");
            Ok(())
        })?;
        Ok(out)
    }

    fn symbol(&self, r: &mut Reader, t: usize) -> Result<usize> {
        let (at, bits) = (self.words[2 * t] as usize, self.words[2 * t + 1]);
        if bits == 0 {
            return Ok(r.get(at as u32) as usize);
        }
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
            Kind::Tq1 => unreachable!("TQ1 is coded a stream at a time"),
            Kind::Q2K => {
                for i in 0..16 {
                    b[i] = self.symbol(r, 16)? as u8;
                }
                let scale = self.symbol(r, 17)? as u16;
                b[80..82].copy_from_slice(&scale.to_le_bytes());
                let dmin = self.symbol(r, 18)? as u16;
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
                for j in 0..8 {
                    let pair = self.symbol(r, 2)?;
                    b[96 + j] = pair as u8;
                    b[104 + j % 4] |= mask6(pair, (j / 4) * 2);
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
            Kind::Q4K | Kind::Q5K => {
                let five = self.kind == Kind::Q5K;
                for i in 0..2 {
                    b[2 * i] = r.get(8) as u8;
                    b[2 * i + 1] = self.symbol(r, 16 + i)? as u8;
                }
                for g in 0..8 {
                    let sc = self.symbol(r, 14)? as u8;
                    let mn = self.symbol(r, 15)? as u8;
                    put_scale_min(b, g, sc, mn);
                    let t = zero_bucket(u16at(b, 0), u16at(b, 2), sc, mn, five);
                    let off = (if five { 48 } else { 16 }) + (g / 2) * 32;
                    for j in (0..32).step_by(2) {
                        let pair = self.symbol(r, t)?;
                        for k in 0..2 {
                            let v = (pair >> (k * (4 + usize::from(five)))) as u8;
                            b[off + j + k] |= (v & 15) << (4 * (g & 1));
                            if five {
                                b[16 + j + k] |= ((v >> 4) & 1) << g;
                            }
                        }
                    }
                }
            }
            Kind::Q6K => {
                b[208] = r.get(8) as u8;
                b[209] = self.symbol(r, 2)? as u8;
                for sc in &mut b[192..208] {
                    *sc = self.symbol(r, 1)? as u8;
                }
                for j in 0..128 {
                    let pair = self.symbol(r, 0)?;
                    b[j] = pair as u8;
                    b[128 + (j / 64) * 32 + j % 32] |= mask6(pair, (j / 32 % 2) * 2);
                }
            }
            Kind::Q4_0 | Kind::Q5_0 | Kind::Q8_0 => {
                b[0] = r.get(8) as u8;
                b[1] = self.symbol(r, 1)? as u8;
                if self.kind == Kind::Q5_0 {
                    for j in 0..16 {
                        let pair = self.symbol(r, 0)?;
                        b[6 + j] = pair as u8;
                        b[2 + j / 8] |= (((pair >> 8) & 1) as u8) << (j % 8);
                        b[4 + j / 8] |= ((pair >> 9) as u8) << (j % 8);
                    }
                } else {
                    for q in &mut b[2..] {
                        *q = self.symbol(r, 0)? as u8;
                    }
                }
            }
            Kind::Half => {
                b[1] = self.symbol(r, 16)? as u8;
                b[0] = self.symbol(r, usize::from(b[1] & 15))? as u8;
            }
            Kind::Byte => b[0] = self.symbol(r, 0)? as u8,
        }
        Ok(())
    }
}
