//! Experimental: block-context Huffman for the GEMV layout of [`crate::hgemv`].
//!
//! The high bytes of each row are cut into blocks of `block` consecutive values
//! (`block` a power of two, 8..=K). Every block picks one of `books` shared
//! canonical codebooks (chosen by the encoder: Lloyd clustering of block
//! histograms, then exact code costs); its id is stored once per block in `ids`
//! (`[N][K / block]`, u8). The decoder looks the id up once per 8-value chunk and
//! offsets its LUT by `id << lb`: symbols stay independent, streams and low bytes
//! keep the plain layout (K % 256 == 0 only).

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::bits::BitWriter;
use crate::hgemv::{slice_groups, stream_chunks, stream_pad};
use crate::huffman::{Codebook, code_lengths};

/// Which bits are Huffman-coded; the other byte is stored raw in `lo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alpha {
    /// High byte (sign + top 7 exponent bits); raw = low byte (exponent LSB + mantissa).
    Hi,
    /// Full 8-bit exponent; raw = sign << 7 | 7-bit mantissa.
    Exp8,
}

impl Alpha {
    pub fn sym(self, v: u16) -> u8 {
        match self {
            Alpha::Hi => (v >> 8) as u8,
            Alpha::Exp8 => (v >> 7) as u8,
        }
    }
    pub fn raw(self, v: u16) -> u8 {
        match self {
            Alpha::Hi => v as u8,
            Alpha::Exp8 => ((v >> 8) as u8 & 0x80) | (v as u8 & 0x7f),
        }
    }
}

pub struct HgemvCbLayout {
    pub alpha: Alpha,
    pub n: usize,
    pub k: usize,
    pub rows: usize,
    pub slices: usize,
    pub lb: u32,
    pub block: usize,
    pub lengths: Vec<[u8; 256]>,
    /// `books << lb` entries `len | sym << 8`, book `b` at `b << lb`.
    pub lut: Vec<u16>,
    pub ids: Vec<u8>,
    /// GPU copy of the ids: `[N / rows][K / block]` words, byte `r` = `2 * id` of row `r` (rows == 4).
    pub gids: Vec<u32>,
    pub slice_off: Vec<u32>,
    pub stream: Vec<u32>,
    pub lo: Vec<u8>,
}

impl HgemvCbLayout {
    /// Stored bytes: stream (incl. column padding), low bytes, ids, offsets, code-length tables.
    /// GPU LUT for [`Alpha::Exp8`]: u32 entries `len | exponent << 23`.
    pub fn lut_e8(&self) -> Vec<u32> {
        self.lut.iter().map(|&e| (e & 0xff) as u32 | ((e >> 8) as u32) << 23).collect()
    }
    pub fn bytes(&self) -> usize {
        *self.slice_off.last().unwrap() as usize * 4 + self.lo.len() + self.ids.len() * self.id_bits() / 8 + self.slice_off.len() * 4 + self.lengths.len() * 256
    }
    /// Bits an id needs when packed.
    pub fn id_bits(&self) -> usize {
        (usize::BITS - (self.lengths.len().max(2) - 1).leading_zeros()) as usize
    }
    /// Payload bits of the codes only (no padding).
    pub fn code_bits(&self, w: &[u16]) -> u64 {
        w.par_chunks(self.block)
            .enumerate()
            .map(|(i, b)| {
                let l = &self.lengths[self.ids[i] as usize];
                b.iter().map(|&v| l[self.alpha.sym(v) as usize] as u64).sum::<u64>()
            })
            .sum()
    }
}

fn lut_of(lengths: &[u8; 256], lb: u32) -> Result<Vec<u16>> {
    let cb = Codebook::from_lengths(lengths)?;
    Ok((0..1usize << lb)
        .map(|i| {
            let e = cb.lut[i << (12 - lb)];
            e >> 8 | (e & 0xff) << 8
        })
        .collect())
}

/// Choose `books` codebooks and a book per block (see the module docs).
pub fn cluster(w: &[u16], alpha: Alpha, block: usize, books: usize, lb: u32) -> (Vec<[u8; 256]>, Vec<u8>) {
    let nblk = w.len() / block;
    let hist: Vec<Vec<(u8, u32)>> = w
        .par_chunks(block)
        .map(|b| {
            let mut h = [0u32; 256];
            for &v in b {
                h[alpha.sym(v) as usize] += 1;
            }
            (0..256).filter(|&s| h[s] > 0).map(|s| (s as u8, h[s])).collect()
        })
        .collect();
    let books = books.min(nblk).max(1);
    // Init: blocks sorted by mean symbol, cut into equal ranges.
    let mean: Vec<f64> = hist.iter().map(|h| h.iter().map(|&(s, c)| s as f64 * c as f64).sum::<f64>()).collect();
    let mut order: Vec<usize> = (0..nblk).collect();
    order.sort_by(|&a, &b| mean[a].total_cmp(&mean[b]));
    let mut asg = vec![0u8; nblk];
    for (i, &b) in order.iter().enumerate() {
        asg[b] = (i * books / nblk) as u8;
    }
    let counts = |asg: &[u8]| -> Vec<[u64; 256]> {
        let mut c = vec![[0u64; 256]; books];
        for (h, &a) in hist.iter().zip(asg) {
            for &(s, n) in h {
                c[a as usize][s as usize] += n as u64;
            }
        }
        c
    };
    for _ in 0..10 {
        let c = counts(&asg);
        let cost: Vec<[f32; 256]> = c
            .iter()
            .map(|c| {
                let t: u64 = c.iter().sum();
                let mut l = [0f32; 256];
                for s in 0..256 {
                    l[s] = -(((c[s] as f64 + 0.02) / (t as f64 + 5.12)).log2()) as f32;
                }
                l
            })
            .collect();
        let new: Vec<u8> = hist
            .par_iter()
            .map(|h| {
                (0..books)
                    .min_by(|&a, &b| {
                        let ca: f32 = h.iter().map(|&(s, n)| cost[a][s as usize] * n as f32).sum();
                        let cb: f32 = h.iter().map(|&(s, n)| cost[b][s as usize] * n as f32).sum();
                        ca.total_cmp(&cb)
                    })
                    .unwrap() as u8
            })
            .collect();
        if new == asg {
            break;
        }
        asg = new;
    }
    // Exact refinement: real code lengths, only books that code every symbol of the block.
    let mut lens: Vec<[u8; 256]> = counts(&asg).iter().map(|c| code_lengths(c, lb)).collect();
    for _ in 0..2 {
        asg = hist
            .par_iter()
            .zip(&asg)
            .map(|(h, &a0)| {
                let mut best = (u64::MAX, a0);
                for b in 0..books {
                    let l = &lens[b];
                    if h.iter().any(|&(s, _)| l[s as usize] == 0) {
                        continue;
                    }
                    let c: u64 = h.iter().map(|&(s, n)| l[s as usize] as u64 * n as u64).sum();
                    if c < best.0 {
                        best = (c, b as u8);
                    }
                }
                best.1
            })
            .collect();
        lens = counts(&asg).iter().map(|c| code_lengths(c, lb)).collect();
    }
    // An empty book gets a valid dummy code so its LUT builds.
    for l in &mut lens {
        if l.iter().all(|&x| x == 0) {
            l[0] = 1;
            l[1] = 1;
        }
    }
    (lens, asg)
}

/// Encode with per-block codebooks (`lengths`, `ids` from [`cluster`]).
#[allow(clippy::too_many_arguments)]
pub fn encode(
    w: &[u16],
    alpha: Alpha,
    n: usize,
    k: usize,
    rows: usize,
    slices: usize,
    lb: u32,
    block: usize,
    lengths: Vec<[u8; 256]>,
    ids: Vec<u8>,
) -> Result<HgemvCbLayout> {
    ensure!(k.is_multiple_of(256) && n.is_multiple_of(rows) && w.len() == n * k, "bad shape");
    ensure!(block.is_power_of_two() && (8..=k).contains(&block) && k.is_multiple_of(block), "bad block");
    ensure!(ids.len() == n * k / block, "ids size");
    let cbs: Vec<Codebook> = lengths.iter().map(Codebook::from_lengths).collect::<Result<_>>()?;
    let mut lut = Vec::with_capacity(lengths.len() << lb);
    for l in &lengths {
        lut.extend(lut_of(l, lb)?);
    }
    let nc = 32 * rows;
    let parts: Vec<Vec<u32>> = (0..slices)
        .into_par_iter()
        .map(|s| {
            let (g0, g1) = slice_groups(n, rows, slices, s);
            let words: Vec<Vec<u32>> = (0..nc)
                .map(|c| {
                    let mut bw = BitWriter::with_capacity((g1 - g0) * k / 32 / 3 + 8);
                    for b in stream_chunks(k, rows, g0, g1, c) {
                        let base = b.expect("K % 256 == 0: no dummies");
                        let cb = &cbs[ids[base / block] as usize];
                        for e in base..base + 8 {
                            let sym = alpha.sym(w[e]) as usize;
                            bw.put(cb.codes[sym] as u32, cb.lengths[sym] as u32);
                        }
                    }
                    bw.finish()
                })
                .collect();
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
    let mut stream = Vec::new();
    let mut slice_off = Vec::with_capacity(slices + 1);
    for p in &parts {
        slice_off.push(stream.len() as u32);
        stream.extend_from_slice(p);
    }
    slice_off.push(stream.len() as u32);
    stream.resize(stream.len() + stream_pad(rows), 0);
    let lo = w.iter().map(|&v| alpha.raw(v)).collect();
    ensure!(rows == 4 && lengths.len() <= 128, "gids pack 4 rows of ids < 128");
    let nbr = k / block;
    let gids = (0..n / rows)
        .flat_map(|g| (0..nbr).map(move |b| (g, b)))
        .map(|(g, b)| (0..4).map(|r| (2 * ids[(g * rows + r) * nbr + b] as u32) << (8 * r)).sum())
        .collect();
    Ok(HgemvCbLayout { alpha, n, k, rows, slices, lb, block, lengths, lut, ids, gids, slice_off, stream, lo })
}
