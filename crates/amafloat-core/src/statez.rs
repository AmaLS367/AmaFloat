//! Lossless compression of a model state at rest: KV cache rows (bf16) and recurrent states
//! (f32, e.g. the 128 x 128 matrices of Gated DeltaNet). For host memory only, not a file format.
//!
//! - **bf16 rows** (`rows x channels` per head): the exponent relative to its channel's mean, the
//!   sign relative to the channel's usual one and the top mantissa bit go through rANS; the
//!   context is the shape of the channel's distribution, so one set of tables serves the whole
//!   state. The six low mantissa bits are stored as they are.
//! - **f32 states**, per 128 x 128 matrix, the cheaper of
//!   - *scales*: exponents predicted from a row and a column scale, signs from a rank-1 pattern,
//!     23 raw mantissa bits;
//!   - *low rank*: a DeltaNet state is a decaying sum of outer products, often close to low rank.
//!     Quantized factors predict every value; the exact integer distance to it is stored.
//!
//! The predictions are plain f64 additions and multiplications in a fixed order, so decoding
//! repeats them exactly. Every piece carries the CRC-32 of its bytes, checked when it is read.

use anyhow::{Result, ensure};
use rayon::prelude::*;

/// A compressed state: bf16 buffers and f32 buffers, each read back on its own.
pub struct StateZ {
    kv: Vec<KvBuf>,
    kv_freq: Freqs,
    st: Vec<StBuf>,
    st_freq: Freqs,
}

/// Reads the buffers of a `StateZ` (holds the decoding tables).
pub struct Reader<'a> {
    z: &'a StateZ,
    kv: DecTable,
    st: DecTable,
}

/// A bf16 buffer to compress: heads of `rows` rows of `channels` values, one after the other.
pub struct Rows<'a> {
    pub data: &'a [u16],
    pub rows: usize,
    pub channels: usize,
}

impl StateZ {
    pub fn compress(kv: &[Rows], states: &[&[f32]]) -> Self {
        // bf16: channel models and symbol counts, then the coding with the common tables.
        let models: Vec<Vec<Chan>> = kv.par_iter().flat_map_iter(|b| b.heads().map(move |h| (h, b.channels))).map(|(h, ch)| channels(h, ch)).collect();
        let mut heads = models.into_iter();
        let models: Vec<Vec<Vec<Chan>>> = kv.iter().map(|b| heads.by_ref().take(b.heads().count()).collect()).collect();
        let count = kv
            .par_iter()
            .zip(&models)
            .flat_map_iter(|(b, m)| b.heads().zip(m))
            .fold(
                || vec![[0u32; 256]; KV_CTX],
                |mut n, (h, m)| {
                    for r in h.chunks_exact(m.len()) {
                        for (&v, c) in r.iter().zip(m) {
                            n[c.ctx as usize][c.sym(v) as usize] += 1;
                        }
                    }
                    n
                },
            )
            .reduce(|| vec![[0u32; 256]; KV_CTX], add_counts);
        let kv_freq = Freqs::new(&count);
        let kv_tab = kv_freq.enc();
        let kv = kv.par_iter().zip(models).map(|(b, m)| KvBuf::new(b, m, &kv_tab)).collect();

        let blocks: Vec<Vec<Block>> = states.par_iter().map(|s| s.par_chunks(N * N).map(Block::new).collect()).collect();
        let mut count = vec![[0u32; 256]; ST_CTX];
        for b in blocks.iter().flatten() {
            for (&c, &s) in b.ctx.iter().zip(&b.sym) {
                count[c as usize][s as usize] += 1;
            }
        }
        let st_freq = Freqs::new(&count);
        let st_tab = st_freq.enc();
        let st = states
            .par_iter()
            .zip(blocks)
            .map(|(s, b)| StBuf {
                len: s.len(),
                blocks: b.into_par_iter().map(|b| StBlock { crc: b.crc, low_rank: b.low_rank, words: encode(&b.sym, &b.ctx, &st_tab), bits: b.bits }).collect(),
            })
            .collect();
        StateZ { kv, kv_freq, st, st_freq }
    }

    /// The number of bf16 and f32 buffers.
    pub fn len(&self) -> (usize, usize) {
        (self.kv.len(), self.st.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == (0, 0)
    }

    /// Host memory it takes.
    pub fn bytes(&self) -> usize {
        self.kv_bytes() + self.state_bytes()
    }

    /// The part of `bytes` for the bf16 buffers.
    pub fn kv_bytes(&self) -> usize {
        self.kv.iter().map(KvBuf::bytes).sum::<usize>() + self.kv_freq.bytes()
    }

    /// The part of `bytes` for the f32 states.
    pub fn state_bytes(&self) -> usize {
        let blocks = self.st.iter().flat_map(|s| &s.blocks);
        blocks.map(|b| size_of::<StBlock>() + b.words.len() * 2 + b.bits.len() * 8).sum::<usize>() + self.st_freq.bytes()
    }

    pub fn reader(&self) -> Reader<'_> {
        Reader { z: self, kv: self.kv_freq.dec(), st: self.st_freq.dec() }
    }
}

impl Reader<'_> {
    /// The `i`-th bf16 buffer, bit for bit.
    pub fn kv(&self, i: usize) -> Result<Vec<u16>> {
        let b = &self.z.kv[i];
        let mut out = vec![0u16; b.len];
        let mut parts = Vec::new();
        let mut rest = &mut out[..];
        for c in &b.chunks {
            let (a, r) = rest.split_at_mut(c.len);
            parts.push((c, a));
            rest = r;
        }
        let good = parts.into_par_iter().all(|(c, out)| {
            c.decode(&b.models[c.head], &self.kv, out);
            crc32fast::hash(bytemuck::cast_slice(out)) == c.crc
        });
        ensure!(good, "compressed state: checksum mismatch in bf16 buffer {i}");
        Ok(out)
    }

    /// The `i`-th f32 buffer, bit for bit.
    pub fn state(&self, i: usize) -> Result<Vec<f32>> {
        let b = &self.z.st[i];
        let mut out = vec![0f32; b.len];
        let good = out.par_chunks_mut(N * N).zip(&b.blocks).all(|(out, b)| {
            b.decode(&self.st, out);
            crc32fast::hash(bytemuck::cast_slice(out)) == b.crc
        });
        ensure!(good, "compressed state: checksum mismatch in f32 buffer {i}");
        Ok(out)
    }
}

fn add_counts(mut a: Vec<[u32; 256]>, b: Vec<[u32; 256]>) -> Vec<[u32; 256]> {
    for (x, y) in a.iter_mut().flatten().zip(b.iter().flatten()) {
        *x += y;
    }
    a
}

// ---------------------------------------------------------------------------
// rANS: 32-bit states, 16-bit words, 4 interleaved lanes, 11-bit probabilities
// ---------------------------------------------------------------------------

const PB: u32 = 11;
const LANES: usize = 4;
const LOW: u32 = 1 << 16;

/// Symbol frequencies per context, summing to 2^PB (or all 0).
struct Freqs(Vec<[u16; 256]>);

/// Per context: (frequency, start) of every symbol.
type EncTable = Vec<[(u16, u16); 256]>;

/// 2^PB slots per context: symbol | (frequency - 1) << 8 | (slot - start) << 19.
type DecTable = Vec<u32>;

impl Freqs {
    fn new(count: &[[u32; 256]]) -> Self {
        Freqs(count.iter().map(|n| normalize(n).map(|f| f as u16)).collect())
    }

    fn enc(&self) -> EncTable {
        let starts = |f: &[u16; 256]| {
            let mut at = 0;
            f.map(|f| {
                at += f;
                (f, at - f)
            })
        };
        self.0.iter().map(starts).collect()
    }

    fn dec(&self) -> DecTable {
        let mut t = vec![0; self.0.len() << PB];
        for (f, t) in self.0.iter().zip(t.as_chunks_mut::<{ 1 << PB }>().0) {
            let slots = f.iter().enumerate().flat_map(|(s, &f)| (0..f as u32).map(move |k| s as u32 | (f as u32 - 1) << 8 | k << 19));
            t.iter_mut().zip(slots).for_each(|(t, v)| *t = v);
        }
        t
    }

    fn bytes(&self) -> usize {
        size_of_val(&self.0[..])
    }
}

/// Frequencies summing to 2^PB, at least 1 for every symbol that occurs (all 0: no symbol does).
fn normalize(n: &[u32; 256]) -> [u32; 256] {
    let total: u64 = n.iter().map(|&x| x as u64).sum();
    let mut f = [0u32; 256];
    if total == 0 {
        return f;
    }
    for (f, &n) in f.iter_mut().zip(n) {
        if n > 0 {
            *f = (((n as u64) << PB) / total).max(1) as u32;
        }
    }
    let mut left = (1i64 << PB) - f.iter().map(|&x| x as i64).sum::<i64>();
    while left != 0 {
        // The change that costs least: up where count / frequency is largest, down where smallest.
        let up = left > 0;
        let ratio = |s: usize| n[s] as f64 / f[s] as f64;
        let s = (0..256).filter(|&s| if up { f[s] > 0 } else { f[s] > 1 }).max_by(|&a, &b| {
            let o = ratio(a).total_cmp(&ratio(b));
            if up { o } else { o.reverse() }
        });
        let s = s.expect("256 symbols fit in 2^11 slots");
        f[s] = if up { f[s] + 1 } else { f[s] - 1 };
        left += if up { -1 } else { 1 };
    }
    f
}

/// `ctx`: the context of every symbol.
fn encode(sym: &[u8], ctx: &[u8], t: &EncTable) -> Box<[u16]> {
    let mut x = [LOW; LANES];
    let mut out = Vec::with_capacity(sym.len() / 3 + 8);
    for (i, (&s, &c)) in sym.iter().zip(ctx).enumerate().rev() {
        let (f, start) = t[c as usize][s as usize];
        let (f, x) = (f as u32, &mut x[i % LANES]);
        if *x as u64 >= (f as u64) << (32 - PB) {
            out.push(*x as u16);
            *x >>= 16;
        }
        let q = *x / f;
        *x = (q << PB) + (*x - q * f) + start as u32;
    }
    for x in x.iter().rev() {
        out.push(*x as u16);
        out.push((*x >> 16) as u16);
    }
    out.reverse();
    out.into_boxed_slice()
}

struct Decoder<'a> {
    x: [u32; LANES],
    words: std::slice::Iter<'a, u16>,
    dec: &'a [u32],
}

impl<'a> Decoder<'a> {
    fn new(words: &'a [u16], dec: &'a DecTable) -> Self {
        let (h, w) = words.split_at(2 * LANES);
        Decoder { x: std::array::from_fn(|l| (h[2 * l] as u32) << 16 | h[2 * l + 1] as u32), words: w.iter(), dec }
    }

    /// Symbol `i` (called for 0, 1, 2, ... in order).
    #[inline(always)]
    fn next(&mut self, i: usize, ctx: usize) -> u8 {
        let x = &mut self.x[i % LANES];
        let e = self.dec[(ctx << PB) + (*x & ((1 << PB) - 1)) as usize];
        *x = ((e >> 8 & 0x7ff) + 1) * (*x >> PB) + (e >> 19);
        if *x < LOW {
            *x = (*x << 16) | *self.words.next().unwrap_or(&0) as u32;
        }
        e as u8
    }
}

/// Raw bits, low first.
#[derive(Default)]
struct BitWriter {
    out: Vec<u64>,
    cur: u64,
    n: u32,
}

impl BitWriter {
    /// `v` < 2^`k`, k <= 32.
    #[inline(always)]
    fn put(&mut self, v: u32, k: u32) {
        self.cur |= (v as u64) << self.n;
        self.n += k;
        if self.n >= 64 {
            self.out.push(self.cur);
            self.n -= 64;
            self.cur = if self.n == 0 { 0 } else { (v as u64) >> (k - self.n) };
        }
    }

    fn finish(mut self) -> Box<[u64]> {
        if self.n > 0 {
            self.out.push(self.cur);
        }
        self.out.into_boxed_slice()
    }
}

struct BitReader<'a> {
    words: &'a [u64],
    at: usize,
}

impl BitReader<'_> {
    /// k <= 32.
    #[inline(always)]
    fn get(&mut self, k: u32) -> u32 {
        let (w, b) = (self.at / 64, self.at % 64);
        let word = |i: usize| self.words.get(i).copied().unwrap_or(0);
        let mut v = word(w) >> b;
        if b as u32 + k > 64 {
            v |= word(w + 1) << (64 - b);
        }
        self.at += k as usize;
        (v & ((1u64 << k) - 1)) as u32
    }
}

// ---------------------------------------------------------------------------
// bf16 rows
// ---------------------------------------------------------------------------

/// Channel shapes: 4 fractions of the mean exponent, 4 sign biases, 4 spreads.
const KV_CTX: usize = 64;
/// Values coded together (one task).
const CHUNK: usize = 1 << 14;
/// Exponent code of the channel's mean; `ESC`: the exponent does not fit, stored apart.
const MID: i32 = 30;
const ESC: u8 = 63;

/// A channel's model.
#[derive(Clone, Copy)]
struct Chan {
    /// Floor of the mean exponent.
    base: u8,
    ctx: u8,
    /// The usual sign (0 / 1).
    sign: u8,
}

impl Chan {
    /// exponent code << 2 | sign differs << 1 | top mantissa bit.
    #[inline(always)]
    fn sym(self, v: u16) -> u8 {
        let e = (v >> 7 & 0xff) as i32 - self.base as i32 + MID;
        let e = if (0..ESC as i32).contains(&e) { e as u8 } else { ESC };
        e << 2 | ((v >> 15) as u8 ^ self.sign) << 1 | (v >> 6 & 1) as u8
    }
}

impl<'a> Rows<'a> {
    /// The heads (what does not fill one is a last, shorter head).
    fn heads(&self) -> impl Iterator<Item = &'a [u16]> + use<'a> {
        assert!(self.channels > 0 && self.data.len().is_multiple_of(self.channels), "bf16 rows: {} values in rows of {}", self.data.len(), self.channels);
        self.data.chunks((self.rows * self.channels).max(self.channels))
    }
}

fn channels(head: &[u16], ch: usize) -> Vec<Chan> {
    let mut s = vec![(0u32, 0u64, 0u32); ch]; // sum of exponents, of their squares, negatives
    for r in head.chunks_exact(ch) {
        for (&v, s) in r.iter().zip(&mut s) {
            let e = (v >> 7 & 0xff) as u32;
            s.0 += e;
            s.1 += (e * e) as u64;
            s.2 += (v >> 15) as u32;
        }
    }
    let n = (head.len() / ch) as f64;
    s.iter()
        .map(|&(e, q, neg)| {
            let mean = e as f64 / n;
            let quarter = (mean * 4.0).round() as u32;
            let sd = (q as f64 / n - mean * mean).max(0.0).sqrt();
            let sign = (2 * neg as u64 > n as u64) as u8;
            let bias = (neg as f64 / n - 0.5).abs();
            let bias = [0.06, 0.18, 0.35].iter().filter(|&&b| bias > b).count() as u8;
            let sd = [1.25, 1.7, 2.4].iter().filter(|&&b| sd > b).count() as u8;
            Chan { base: (quarter >> 2).min(255) as u8, ctx: (quarter & 3) as u8 | bias << 2 | sd << 4, sign }
        })
        .collect()
}

struct KvBuf {
    len: usize,
    /// Per head.
    models: Vec<Vec<Chan>>,
    chunks: Vec<KvChunk>,
}

/// Whole rows of a head.
struct KvChunk {
    head: usize,
    len: usize,
    crc: u32,
    words: Box<[u16]>,
    /// The low 6 mantissa bits, 4 values in 3 bytes.
    low: Box<[u8]>,
    /// Exponents of the `ESC` values, in order.
    esc: Box<[u8]>,
}

impl KvBuf {
    fn new(b: &Rows, models: Vec<Vec<Chan>>, t: &EncTable) -> Self {
        let step = (CHUNK / b.channels).max(1) * b.channels;
        let parts: Vec<(usize, &[u16])> = b.heads().enumerate().flat_map(|(h, d)| d.chunks(step).map(move |c| (h, c))).collect();
        let chunks = parts.into_par_iter().map(|(h, d)| KvChunk::new(h, d, &models[h], t)).collect();
        KvBuf { len: b.data.len(), models, chunks }
    }

    fn bytes(&self) -> usize {
        let m: usize = self.models.iter().map(|m| m.len() * size_of::<Chan>()).sum();
        m + self.chunks.iter().map(|c| size_of::<KvChunk>() + c.words.len() * 2 + c.low.len() + c.esc.len()).sum::<usize>()
    }
}

impl KvChunk {
    fn new(head: usize, d: &[u16], m: &[Chan], t: &EncTable) -> Self {
        let mut sym = Vec::with_capacity(d.len());
        let mut esc = Vec::new();
        for r in d.chunks_exact(m.len()) {
            for (&v, c) in r.iter().zip(m) {
                let s = c.sym(v);
                if s >> 2 == ESC {
                    esc.push((v >> 7) as u8);
                }
                sym.push(s);
            }
        }
        let mut low = Vec::with_capacity(d.len().div_ceil(4) * 3);
        for q in d.chunks(4) {
            let w = q.iter().enumerate().fold(0u32, |w, (k, &v)| w | ((v & 63) as u32) << (6 * k));
            low.extend_from_slice(&w.to_le_bytes()[..3]);
        }
        let ctx: Vec<u8> = m.iter().map(|c| c.ctx).collect();
        let words = encode(&sym, &ctx.repeat(d.len() / m.len()), t);
        KvChunk { head, len: d.len(), crc: crc32fast::hash(bytemuck::cast_slice(d)), words, low: low.into(), esc: esc.into() }
    }

    fn decode(&self, m: &[Chan], t: &DecTable, out: &mut [u16]) {
        let mut d = Decoder::new(&self.words, t);
        let mut esc = self.esc.iter();
        let mut i = 0;
        for r in out.chunks_exact_mut(m.len()) {
            for (v, c) in r.iter_mut().zip(m) {
                let s = d.next(i, c.ctx as usize);
                let e = if s >> 2 == ESC { *esc.next().unwrap_or(&0) as u16 } else { ((s >> 2) as i32 + c.base as i32 - MID) as u16 & 0xff };
                let sign = (s >> 1 & 1) ^ c.sign;
                *v = (sign as u16) << 15 | e << 7 | ((s & 1) as u16) << 6;
                i += 1;
            }
        }
        for (q, l) in out.chunks_mut(4).zip(self.low.as_chunks::<3>().0) {
            let w = u32::from_le_bytes([l[0], l[1], l[2], 0]);
            for (k, v) in q.iter_mut().enumerate() {
                *v |= (w >> (6 * k)) as u16 & 63;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// f32 states
// ---------------------------------------------------------------------------

/// Matrix side (the head dim of Gated DeltaNet); other buffers are cut into such blocks too.
const N: usize = 128;
/// Contexts: 4 fractions of the predicted exponent (scales), then 16 sizes of the prediction
/// (low rank).
const ST_CTX: usize = 20;
/// Most outer products a prediction may have.
const MAX_RANK: usize = 40;
/// Terms tried after the best number of them.
const PATIENCE: usize = 8;

struct StBuf {
    len: usize,
    blocks: Vec<StBlock>,
}

struct StBlock {
    crc: u32,
    low_rank: bool,
    words: Box<[u16]>,
    bits: Box<[u64]>,
}

/// A block before the entropy coding.
struct Block {
    crc: u32,
    low_rank: bool,
    ctx: Vec<u8>,
    sym: Vec<u8>,
    bits: Box<[u64]>,
}

impl Block {
    fn new(x: &[f32]) -> Self {
        let a = Self::scales(x);
        match Self::low_rank(x) {
            Some(b) if b.cost() < a.cost() => b,
            _ => a,
        }
    }

    /// Bits, with tables of its own.
    fn cost(&self) -> f64 {
        let mut n = vec![[0u32; 256]; ST_CTX];
        for (&c, &s) in self.ctx.iter().zip(&self.sym) {
            n[c as usize][s as usize] += 1;
        }
        let h = |n: &[u32; 256]| {
            let t = n.iter().sum::<u32>() as f64;
            n.iter().filter(|&&x| x > 0).map(|&x| -(x as f64) * (x as f64 / t).log2()).sum::<f64>()
        };
        n.iter().map(h).sum::<f64>() + self.bits.len() as f64 * 64.0
    }

    fn scales(x: &[f32]) -> Self {
        let exp = |v: f32| (v.to_bits() >> 23 & 0xff) as i32;
        // Sums of the exponents of rows and columns, in quarters of their mean.
        let rows = x.len().div_ceil(N);
        let (mut r, mut c, mut cn) = (vec![0i32; rows], [0i32; N], [0i32; N]);
        for (i, row) in x.chunks(N).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                r[i] += exp(v);
                c[j] += exp(v);
                cn[j] += 1;
            }
        }
        let mean = 4 * r.iter().sum::<i32>() / x.len().max(1) as i32;
        for (r, row) in r.iter_mut().zip(x.chunks(N)) {
            *r = 4 * *r / row.len() as i32;
        }
        for (c, n) in c.iter_mut().zip(cn) {
            *c = 4 * *c / n.max(1) - mean;
        }
        // Signs: the rank-1 pattern u v^T, a few rounds of the power method.
        let (mut u, mut v) = (vec![1f32; rows], [1f32; N]);
        for _ in 0..4 {
            v = [0.0; N];
            for (row, &u) in x.chunks(N).zip(&u) {
                for (v, &x) in v.iter_mut().zip(row) {
                    *v += x * u;
                }
            }
            let m = v.iter().fold(0f32, |m, x| m.max(x.abs()));
            if !(m > 0.0 && m.is_finite()) {
                break;
            }
            v.iter_mut().for_each(|x| *x /= m);
            for (u, row) in u.iter_mut().zip(x.chunks(N)) {
                *u = row.iter().zip(&v).map(|(x, v)| x * v).sum();
            }
            let m = u.iter().fold(0f32, |m, x| m.max(x.abs()));
            if !(m > 0.0 && m.is_finite()) {
                break;
            }
            u.iter_mut().for_each(|x| *x /= m);
        }
        let mut w = BitWriter::default();
        for (&r, u) in r.iter().zip(&u) {
            w.put(r as u32, 10);
            w.put(u.is_sign_negative() as u32, 1);
        }
        for (&c, v) in c.iter().zip(&v) {
            w.put((c + 1024) as u32, 11);
            w.put(v.is_sign_negative() as u32, 1);
        }
        let (mut ctx, mut sym) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
        for (i, row) in x.chunks(N).enumerate() {
            for (j, &t) in row.iter().enumerate() {
                let p = r[i] + c[j];
                let flip = u[i].is_sign_negative() ^ v[j].is_sign_negative();
                let e = exp(t) - (p >> 2) + 40;
                let fits = (0..127).contains(&e);
                ctx.push((p & 3) as u8);
                sym.push(if fits { e as u8 } else { 127 } << 1 | (t.is_sign_negative() ^ flip) as u8);
                if !fits {
                    w.put(exp(t) as u32, 8);
                }
                w.put(t.to_bits() & 0x7f_ffff, 23);
            }
        }
        Block { crc: crc32fast::hash(bytemuck::cast_slice(x)), low_rank: false, ctx, sym, bits: w.finish() }
    }

    /// None: not a finite matrix, or nothing to gain.
    fn low_rank(x: &[f32]) -> Option<Self> {
        if x.len() != N * N || !x.iter().all(|v| v.is_finite()) {
            return None;
        }
        let a: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let energy = |e: &[f64]| e.as_chunks::<N>().0.iter().map(|r| dot(r, r)).sum::<f64>();
        let total = energy(&a);
        if total == 0.0 {
            return None;
        }
        // Without quantization: the size of each term and what is left after it. Below the
        // rounding of f32 there is nothing more to predict.
        let floor = total * (0.25f64).powi(24) / 3.0;
        // Bits of the factors of a prediction with all these terms: their error stays under
        // what is left.
        let widths = |size: &[f64], left: f64| -> Vec<u32> {
            let k = size.len() as f64;
            size.iter().map(|s| (0.5 * (25.0 * k * s / left.max(floor)).log2()).ceil().clamp(3.0, 30.0) as u32).collect()
        };
        let (mut e, mut size, mut left) = (a.clone(), Vec::new(), total);
        // The cheapest number of terms: (bits, their widths). The search ends once more terms
        // have not paid for a while.
        let mut best = (f64::INFINITY, Vec::new());
        while size.len() < (best.1.len() + PATIENCE).min(MAX_RANK) && left > 2.0 * floor {
            let Some((q, r)) = term(&e) else { break };
            size.push(r.iter().map(|v| v * v).sum::<f64>());
            sub(&mut e, &q, &r);
            left = energy(&e);
            let w = widths(&size, left);
            let cost = (N * N) as f64 * 0.5 * left.max(floor).log2() + (2 * N) as f64 * w.iter().sum::<u32>() as f64;
            if cost < best.0 {
                best = (cost, w);
            }
        }
        let widths = best.1;
        if widths.is_empty() {
            return None;
        }

        let mut w = BitWriter::default();
        w.put(widths.len() as u32, 8);
        let (mut e, mut p) = (a, vec![0f64; N * N]);
        for bits in widths {
            let (q, _) = term(&e).unwrap_or(([0.0; N], [0.0; N]));
            let q = quantize(&q, bits, &mut w);
            let qq = q.iter().map(|v| v * v).sum::<f64>();
            let mut r = [0f64; N];
            if qq > 0.0 {
                for (row, q) in e.as_chunks::<N>().0.iter().zip(&q) {
                    for (r, e) in r.iter_mut().zip(row) {
                        *r += e * q / qq;
                    }
                }
            }
            let r = quantize(&r, bits, &mut w);
            add(&mut p, &q, &r);
            for ((e, &x), p) in e.iter_mut().zip(x).zip(&p) {
                *e = x as f64 - p;
            }
        }
        let p: Vec<f32> = p.iter().map(|&v| v as f32).collect();
        let ctx = contexts(&p);
        let mut sym = Vec::with_capacity(x.len());
        for (&x, &p) in x.iter().zip(&p) {
            let d = ordered(x) - ordered(p);
            let m = d.unsigned_abs();
            let class = 64 - m.leading_zeros();
            // -0.0 has the place of 0.0: a class of its own.
            let minus_zero = x.to_bits() == 1 << 31;
            sym.push(if minus_zero { 33 } else { class as u8 });
            if class > 0 && !minus_zero {
                w.put((d < 0) as u32, 1);
                w.put((m - (1 << (class - 1))) as u32, class - 1);
            }
        }
        Some(Block { crc: crc32fast::hash(bytemuck::cast_slice(x)), low_rank: true, ctx, sym, bits: w.finish() })
    }
}

impl StBlock {
    fn decode(&self, t: &DecTable, out: &mut [f32]) {
        let mut b = BitReader { words: &self.bits, at: 0 };
        let mut d = Decoder::new(&self.words, t);
        if self.low_rank {
            let mut p = vec![0f64; N * N];
            for _ in 0..b.get(8) {
                let q = dequantize(&mut b);
                let r = dequantize(&mut b);
                add(&mut p, &q, &r);
            }
            let p: Vec<f32> = p.iter().map(|&v| v as f32).collect();
            let ctx = contexts(&p);
            for (i, x) in out.iter_mut().enumerate() {
                let class = d.next(i, ctx[i] as usize) as u32;
                *x = match class {
                    0 => unordered(ordered(p[i])),
                    33 => -0.0,
                    _ => {
                        let neg = b.get(1) == 1;
                        let m = (1i64 << (class - 1)) + b.get(class - 1) as i64;
                        unordered(ordered(p[i]) + if neg { -m } else { m })
                    }
                };
            }
            return;
        }
        let rows = out.len().div_ceil(N);
        let r: Vec<(i32, u32)> = (0..rows).map(|_| (b.get(10) as i32, b.get(1))).collect();
        let c: [(i32, u32); N] = std::array::from_fn(|_| (b.get(11) as i32 - 1024, b.get(1)));
        for (i, row) in out.chunks_mut(N).enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                let p = r[i].0 + c[j].0;
                let s = d.next(i * N + j, (p & 3) as usize) as u32;
                let e = if s >> 1 == 127 { b.get(8) } else { ((s >> 1) as i32 - 40 + (p >> 2)) as u32 & 0xff };
                *x = f32::from_bits((s & 1 ^ r[i].1 ^ c[j].1) << 31 | e << 23 | b.get(23));
            }
        }
    }
}

/// The place of a finite f32 among all of them (both zeros at 0).
#[inline(always)]
fn ordered(x: f32) -> i64 {
    let m = (x.to_bits() & 0x7fff_ffff) as i64;
    if x.is_sign_negative() { -m } else { m }
}

#[inline(always)]
fn unordered(o: i64) -> f32 {
    f32::from_bits(o.unsigned_abs() as u32 | ((o < 0) as u32) << 31)
}

/// How far below the largest prediction each one is, in powers of two: the smaller, the
/// larger the relative error.
fn contexts(p: &[f32]) -> Vec<u8> {
    let exp = |v: &f32| (v.to_bits() >> 23 & 0xff) as u8;
    let top = p.iter().map(exp).max().unwrap_or(0);
    p.iter().map(|v| 4 + (top - exp(v)).min(15)).collect()
}

/// In eight sums and over arrays, so that it vectorizes. Both have N values.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a, b): (&[f64; N], &[f64; N]) = (a.try_into().unwrap(), b.try_into().unwrap());
    let mut s = [0f64; 8];
    for i in 0..N / 8 {
        for k in 0..8 {
            s[k] += a[i * 8 + k] * b[i * 8 + k];
        }
    }
    s.iter().sum()
}

/// About the largest singular direction of `e`: q (unit), r = q^T e. None: `e` is 0.
fn term(e: &[f64]) -> Option<([f64; N], [f64; N])> {
    // The largest row, then two rounds of the power method.
    let size: Vec<f64> = e.as_chunks::<N>().0.iter().map(|r| dot(r, r)).collect();
    let big = (0..N).max_by(|&a, &b| size[a].total_cmp(&size[b]))?;
    let mut r: [f64; N] = e[big * N..][..N].try_into().unwrap();
    let mut q = [0f64; N];
    for _ in 0..2 {
        for (q, row) in q.iter_mut().zip(e.as_chunks::<N>().0) {
            *q = dot(row, &r);
        }
        let n = dot(&q, &q).sqrt();
        if !(n > 0.0 && n.is_finite()) {
            return None;
        }
        q.iter_mut().for_each(|v| *v /= n);
        r = [0f64; N];
        for (row, q) in e.as_chunks::<N>().0.iter().zip(&q) {
            for (r, e) in r.iter_mut().zip(row) {
                *r += e * q;
            }
        }
    }
    Some((q, r))
}

fn add(p: &mut [f64], q: &[f64; N], r: &[f64; N]) {
    for (row, q) in p.as_chunks_mut::<N>().0.iter_mut().zip(q) {
        for (p, r) in row.iter_mut().zip(r) {
            *p += q * r;
        }
    }
}

fn sub(e: &mut [f64], q: &[f64; N], r: &[f64; N]) {
    for (row, q) in e.as_chunks_mut::<N>().0.iter_mut().zip(q) {
        for (e, r) in row.iter_mut().zip(r) {
            *e -= q * r;
        }
    }
}

/// Write `v` as `bits`-bit integers of a common step; returns the values the decoder sees.
fn quantize(v: &[f64; N], bits: u32, w: &mut BitWriter) -> [f64; N] {
    let max = v.iter().fold(0f64, |m, x| m.max(x.abs()));
    let top = (1i64 << (bits - 1)) - 1;
    let step = (max / top as f64) as f32;
    let step = if step.is_finite() { step } else { 0.0 };
    w.put(bits, 6);
    w.put(step.to_bits(), 32);
    std::array::from_fn(|i| {
        let k = if step > 0.0 { ((v[i] / step as f64).round() as i64).clamp(-top, top) } else { 0 };
        w.put((k + top) as u32, bits);
        k as f64 * step as f64
    })
}

fn dequantize(b: &mut BitReader) -> [f64; N] {
    let bits = b.get(6);
    let step = f32::from_bits(b.get(32));
    let top = (1i64 << (bits - 1)) - 1;
    std::array::from_fn(|_| (b.get(bits) as i64 - top) as f64 * step as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn sha<T: bytemuck::NoUninit>(v: &[T]) -> [u8; 32] {
        Sha256::digest(bytemuck::cast_slice::<T, u8>(v)).into()
    }

    struct Rng(u64);

    impl Rng {
        fn bits(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn normal(&mut self) -> f32 {
            let mut u = || (self.bits() >> 11) as f64 / (1u64 << 53) as f64 + 1e-17;
            ((-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos()) as f32
        }
    }

    /// Compress, read back, compare SHA-256; returns (bf16, f32) compressed / raw.
    fn round_trip(kv: &[(Vec<u16>, usize, usize)], st: &[Vec<f32>]) -> (f64, f64) {
        let rows: Vec<Rows> = kv.iter().map(|(d, rows, channels)| Rows { data: d, rows: *rows, channels: *channels }).collect();
        let z = StateZ::compress(&rows, &st.iter().map(Vec::as_slice).collect::<Vec<_>>());
        assert_eq!(z.len(), (kv.len(), st.len()));
        let rd = z.reader();
        for (i, (d, ..)) in kv.iter().enumerate() {
            assert_eq!(sha(&rd.kv(i).unwrap()), sha(d), "bf16 buffer {i}");
        }
        for (i, d) in st.iter().enumerate() {
            assert_eq!(sha(&rd.state(i).unwrap()), sha(d), "f32 buffer {i}");
        }
        let raw = |n: usize, b: usize| (n * b).max(1) as f64;
        (z.kv_bytes() as f64 / raw(kv.iter().map(|k| k.0.len()).sum(), 2), z.state_bytes() as f64 / raw(st.iter().map(Vec::len).sum(), 4))
    }

    fn kv_like(r: &mut Rng, heads: usize, rows: usize, ch: usize) -> Vec<u16> {
        let scale: Vec<(f32, f32)> = (0..ch).map(|_| ((2.0 * r.normal()).exp2(), r.normal())).collect();
        (0..heads * rows).flat_map(|_| scale.iter().map(|&(s, m)| ((s * (r.normal() + m)).to_bits() >> 16) as u16).collect::<Vec<_>>()).collect()
    }

    /// A gated DeltaNet state after `t` tokens in f32: `rank` directions of keys.
    fn delta_like(r: &mut Rng, rank: usize, t: usize) -> Vec<f32> {
        let basis: Vec<Vec<f32>> = (0..rank).map(|_| (0..N).map(|_| r.normal()).collect()).collect();
        let mut s = vec![0f32; N * N];
        for _ in 0..t {
            let mut k = [0f32; N];
            for b in &basis {
                let a = r.normal();
                k.iter_mut().zip(b).for_each(|(k, b)| *k += a * b);
            }
            let n = k.iter().map(|v| v * v).sum::<f32>().sqrt();
            let v: Vec<f32> = (0..N).map(|_| r.normal()).collect();
            for (row, k) in s.as_chunks_mut::<N>().0.iter_mut().zip(k) {
                for (s, v) in row.iter_mut().zip(&v) {
                    *s = *s * 0.98 + k / n * v * 0.3;
                }
            }
        }
        s
    }

    #[test]
    fn kv_rows() {
        let mut r = Rng(7);
        let kv: Vec<_> = [(1, 1, 64), (2, 300, 256), (8, 700, 128), (3, 5, 512), (1, 24576 / 4, 4)].map(|(h, n, ch)| (kv_like(&mut r, h, n, ch), n, ch)).into();
        let (k, _) = round_trip(&kv, &[]);
        assert!(k < 0.75, "{k}");
    }

    #[test]
    fn delta_states() {
        let mut r = Rng(9);
        let full: Vec<f32> = (0..4).flat_map(|_| delta_like(&mut r, N, 60)).collect();
        let low: Vec<f32> = (0..4).flat_map(|_| delta_like(&mut r, 6, 200)).collect();
        let (_, a) = round_trip(&[], std::slice::from_ref(&full));
        let (_, b) = round_trip(&[], std::slice::from_ref(&low));
        eprintln!("full rank {a:.3}, rank 6 {b:.3}");
        assert!(a < 0.92 && b < 0.6, "{a} {b}");
        round_trip(&[(kv_like(&mut r, 2, 33, 64), 33, 64)], &[full, low]);
    }

    /// Every bit pattern survives: random bits, all bf16 values, zeros of both signs,
    /// subnormals, infinities, NaN payloads, odd sizes, nothing at all.
    #[test]
    fn any_bits() {
        let mut r = Rng(3);
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let noise: Vec<u16> = (0..64 * 1111).map(|_| r.bits() as u16).collect();
        let kv = [(all.clone(), 256, 256), (all, 65536, 1), (noise, 1111, 64), (vec![0; 6400], 100, 64), (vec![0x8000; 64], 1, 64), (vec![], 0, 64)];
        let f = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
        let mut odd = delta_like(&mut r, 3, 50);
        (odd[0], odd[1], odd[2], odd[300]) = (-0.0, f32::from_bits(1), -f32::from_bits(77), 1.0e30);
        let mut special = odd.clone();
        (special[5], special[6], special[7]) = (f32::NAN, f32::NEG_INFINITY, f32::from_bits(0xffc0_1234));
        let st = [
            f((0..N * N * 2).map(|_| r.bits() as u32).collect()),
            f((0..N * N + 777).map(|_| r.bits() as u32).collect()),
            f(vec![1 << 31; N * N]),
            f(vec![0; N * N]),
            f((0..N * N).map(|_| r.bits() as u32 & 0x807f_ffff).collect()),
            vec![f32::MAX; N * N],
            odd,
            special,
            vec![1.5],
            vec![],
        ];
        round_trip(&kv, &st);
        round_trip(&[], &[]);
    }

    #[test]
    fn damage_is_noticed() {
        let mut r = Rng(5);
        let (kv, st) = (kv_like(&mut r, 1, 50, 64), delta_like(&mut r, 8, 40));
        let mut z = StateZ::compress(&[Rows { data: &kv, rows: 50, channels: 64 }], &[&st]);
        z.kv[0].chunks[0].low[10] ^= 4;
        let last = z.st[0].blocks[0].bits.len() - 2;
        z.st[0].blocks[0].bits[last] ^= 1;
        let rd = z.reader();
        assert!(rd.kv(0).is_err() && rd.state(0).is_err());
    }
}
