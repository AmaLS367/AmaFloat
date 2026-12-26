//! Experimental GPU layout v2 for the Huffman GEMV (see `hgemv.rs` for v1): less padding
//! and a better code, same decode loop shape.
//!
//! Work split as v1 (including native K and split-K, see hgemv.rs). For aligned K: slices of row groups of 4 rows, lane `l` owns the
//! 8-value chunks `l + 32 u` of every row and keeps one stream per row `r` of the group.
//!
//! * **Paired streams.** Slice `s` is two regions of 32 word columns, words
//!   `off[s] .. off[s + 1]`: pair 0 (height `H0`) then pair 1 (height `H1`). In pair `p`
//!   the stream of row `2p` (A) of lane `l` reads column `l` top-down; the stream of row
//!   `2p + 1` (B) of lane `l` reads column `(l + rot_p) & 31` bottom-up, its words
//!   bit-reversed, so the word where A and B meet holds A's last bits in its high bits and
//!   B's last bits in its low bits. `H_p` = max over columns of `ceil((bits_A + bits_B) /
//!   32)`; `rot_p` is chosen per pair to minimise it. `H1 - H0` is stored in 5 bits
//!   (-16..=15): the lower height is raised when the gap is larger. Each pair reads rows of
//!   128 bytes from two fronts.
//! * **Alphabets.** `Hi`: the code is the high byte (sign + 7 exponent bits), raw low
//!   byte as v1. `Exp8`: the code is the full exponent (bits 14..7), the raw byte is
//!   `sign << 7 | mantissa`.
//! * **Code length limit `lb` in 8..=10, groups of 4 codes <= 32 bits.** The decoder refills
//!   before every group of 4 codes (elements 0..3 and 4..7 of a chunk) when fewer than 32
//!   bits are buffered. With `lb > 8` a group could need more: a slice where any group
//!   would is coded with the fallback table instead (limit 8), flag bit 5 of `rot`.
//!
//! * **Per-slice codebooks** (`lb == 8`): up to 4 tables; slices are clustered by their
//!   symbol histograms (Lloyd, exact code costs) and each slice picks one.
//!
//! LUT: tables of `1 << lb` u32 entries, indexed by the next `lb` bits: `len | sym << 8`
//! (`Hi`) or `len | sym << 23` (`Exp8`). `rot` bits 5..7 = the slice's table (with
//! `lb > 8`: 0 = main, 1 = fallback).

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::huffman::{Codebook, code_lengths};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alpha {
    Hi,
    Exp8,
}

impl Alpha {
    #[inline]
    pub fn sym(self, w: u16) -> u8 {
        match self {
            Alpha::Hi => (w >> 8) as u8,
            Alpha::Exp8 => (w >> 7) as u8,
        }
    }
    #[inline]
    pub fn raw(self, w: u16) -> u8 {
        match self {
            Alpha::Hi => w as u8,
            Alpha::Exp8 => ((w >> 8) as u8 & 0x80) | (w as u8 & 0x7f),
        }
    }
    #[inline]
    pub fn join(self, sym: u8, raw: u8) -> u16 {
        match self {
            Alpha::Hi => (sym as u16) << 8 | raw as u16,
            Alpha::Exp8 => ((raw as u16 & 0x80) << 8) | (sym as u16) << 7 | (raw as u16 & 0x7f),
        }
    }
}

pub const ROWS: usize = 4;
/// Zero words before the first region (backward streams read ahead below their start).
pub const PRE: usize = 256;
/// Zero words after the last region.
pub const POST: usize = 512;

pub struct Hg2Layout {
    pub n: usize,
    pub k: usize,
    pub slices: usize,
    pub split: bool,
    pub alpha: Alpha,
    pub lb: u32,
    /// Code lengths of each table.
    pub lengths: Vec<[u8; 256]>,
    /// `tables << lb` entries.
    pub lut: Vec<u32>,
    /// `slices + 1` region starts (words into `stream`).
    pub off: Vec<u32>,
    /// Per pair `hgt[2 s + p]`: its height in words (32 columns).
    pub hgt: Vec<u32>,
    /// Per pair `rot[2 s + p]`: bits 0..4 rotation of the B columns, bits 5..7 = table (same in both).
    pub rot: Vec<u8>,
    pub stream: Vec<u32>,
    /// Raw bytes, row-major.
    pub lo: Vec<u8>,
}

impl Hg2Layout {
    /// Per slice `[start word, H0 | rot0 << 16 | (H1 - H0) << 22 | rot1 << 27]` (rotations
    /// without the table bits, height difference as 5-bit two's complement, bit 21 free
    /// for [`PACKED_ANCHORS`]).
    pub fn meta(&self) -> Vec<u32> {
        (0..self.slices)
            .flat_map(|s| {
                let (h0, h1) = (self.hgt[2 * s], self.hgt[2 * s + 1]);
                let d = h1 as i64 - h0 as i64;
                assert!(h0 < 1 << 16 && (-16..16).contains(&d), "slice heights {h0} / {h1} do not fit");
                [self.off[s], h0 | ((self.rot[2 * s] & 31) as u32) << 16 | ((d as u32) & 31) << 22 | ((self.rot[2 * s + 1] & 31) as u32) << 27]
            })
            .collect()
    }

    /// The first table as v1's u16 entries (`len | sym << 8`; `Hi` alphabet).
    pub fn lut_u16(&self) -> Vec<u16> {
        self.lut[..1 << self.lb].iter().map(|&e| e as u16).collect()
    }

    /// [`Self::lut_u16`] followed by the same table indexed by the bit-reversed window, for
    /// decoders that read the backward streams LSB-first.
    pub fn lut_u16_rev(&self) -> Vec<u16> {
        let t = self.lut_u16();
        let rev: Vec<u16> = (0..t.len()).map(|i| t[i.reverse_bits() >> (usize::BITS - self.lb)]).collect();
        [t, rev].concat()
    }

    /// Bytes a GEMV reads: stream regions, raw bytes, offsets, rotations, LUTs.
    pub fn bytes(&self) -> usize {
        (*self.off.last().unwrap() as usize - PRE) * 4 + self.lo.len() + self.off.len() * 4 + self.rot.len() + self.lut.len() * 4
    }
}

/// Heights `(H0, H1)` of slice metadata word `m` (`meta()[2 s + 1]`).
pub fn meta_heights(m: u32) -> (u32, u32) {
    let h0 = m & 0xffff;
    (h0, h0.wrapping_add((((m << 5) as i32) >> 27) as u32))
}

/// Reserved bit in the first rotation byte of the packed mega_hz2 metadata.
pub const PACKED_ANCHORS: u32 = 1 << 21;

/// One byte per lane followed by a u16 base per warp. A high base bit
/// redirects to an uncompressed row in the tail. Return None if this grows.
pub fn pack_anchors(offsets: &[u16]) -> Option<Vec<u16>> {
    if offsets.is_empty() || !offsets.len().is_multiple_of(32) {
        return None;
    }
    let rows = offsets.len() / 32;
    let mut out = vec![0; rows * 17];
    for (r, warp) in offsets.as_chunks::<32>().0.iter().enumerate() {
        let base = *warp.iter().min()?;
        if base >= 0x8000 || warp.iter().any(|&v| v - base > 255) {
            let index = (out.len() - rows * 17) / 32;
            if index >= 0x8000 || out.len() + 32 >= offsets.len() {
                return None;
            }
            out[rows * 16 + r] = 0x8000 | index as u16;
            out.extend_from_slice(warp);
        } else {
            out[rows * 16 + r] = base;
            for (dst, pair) in out[16 * r..16 * r + 16].iter_mut().zip(warp.as_chunks::<2>().0.iter()) {
                *dst = (pair[0] - base) | ((pair[1] - base) << 8);
            }
        }
    }
    Some(out)
}

/// CPU mirror of hz_row's packed offset lookup.
pub fn unpack_anchor(data: &[u16], rows: usize, i: usize) -> u16 {
    let base = data[16 * rows + i / 32];
    if base & 0x8000 != 0 { data[17 * rows + 32 * (base as usize & 0x7fff) + i % 32] } else { base + ((data[i / 2] >> (8 * (i % 2))) & 255) }
}

/// Row groups `[g0, g1)` of slice `s` (as v1).
pub fn slice_groups(n: usize, slices: usize, s: usize) -> (usize, usize) {
    let g = n / ROWS;
    (s * g / slices, (s + 1) * g / slices)
}

fn lut_of(cb: &Codebook, lb: u32, alpha: Alpha) -> Vec<u32> {
    (0..1usize << lb)
        .map(|i| {
            let e = cb.lut[i << (12 - lb)];
            let (sym, len) = ((e & 0xff) as u32, (e >> 8) as u32);
            match alpha {
                Alpha::Hi => len | sym << 8,
                Alpha::Exp8 => len | sym << 23,
            }
        })
        .collect()
}

fn cost(h: &[u64; 256], l: &[u8; 256]) -> u64 {
    h.iter()
        .zip(l)
        .map(|(&f, &l)| {
            if f == 0 {
                0
            } else if l == 0 {
                u64::MAX / 512
            } else {
                f * l as u64
            }
        })
        .sum()
}

/// Lloyd clustering of slice histograms into at most `books` L8 codebooks: (lengths, book of
/// each slice). Every symbol present in the matrix keeps a code in every book.
pub fn cluster_books(hists: &[[u64; 256]], books: usize) -> (Vec<[u8; 256]>, Vec<u8>) {
    let mut tot = [0u64; 256];
    for h in hists {
        for i in 0..256 {
            tot[i] += h[i];
        }
    }
    let lengths_of = |idx: &mut dyn Iterator<Item = usize>| {
        let mut h = [0u64; 256];
        for i in idx {
            for j in 0..256 {
                h[j] += hists[i][j];
            }
        }
        for j in 0..256 {
            h[j] = h[j] * 2 + (tot[j] > 0) as u64;
        }
        code_lengths(&h, 8)
    };
    let all = lengths_of(&mut (0..hists.len()));
    let mut best = (cost_all(hists, std::slice::from_ref(&all), &vec![0; hists.len()]) + 2048, vec![all], vec![0u8; hists.len()]);
    for b in [2usize, 4] {
        if b > books || b > hists.len() {
            break;
        }
        let mean = |h: &[u64; 256]| h.iter().enumerate().map(|(i, &f)| i as f64 * f as f64).sum::<f64>() / h.iter().sum::<u64>().max(1) as f64;
        let mut order: Vec<usize> = (0..hists.len()).collect();
        order.sort_by(|&a, &c| mean(&hists[a]).total_cmp(&mean(&hists[c])));
        let mut asg = vec![0u8; hists.len()];
        for (i, &s) in order.iter().enumerate() {
            asg[s] = (i * b / hists.len()) as u8;
        }
        let mut ls = Vec::new();
        for _ in 0..8 {
            ls = (0..b).map(|q| lengths_of(&mut (0..hists.len()).filter(|&i| asg[i] as usize == q))).collect::<Vec<_>>();
            let new: Vec<u8> = hists.par_iter().map(|h| (0..b).min_by_key(|&q| cost(h, &ls[q])).unwrap() as u8).collect();
            if new == asg {
                break;
            }
            asg = new;
        }
        let c = cost_all(hists, &ls, &asg) + 2048 * b as u64;
        if c < best.0 {
            best = (c, ls, asg);
        }
    }
    (best.1, best.2)
}

fn cost_all(hists: &[[u64; 256]], ls: &[[u8; 256]], asg: &[u8]) -> u64 {
    hists.iter().zip(asg).map(|(h, &a)| cost(h, &ls[a as usize])).sum()
}

/// `w`: BF16 bits `[n][k]`. `lb` in 8..=10; `books` (1..=4) only with `lb == 8`.
pub fn encode(w: &[u16], n: usize, k: usize, slices: usize, alpha: Alpha, lb: u32, books: usize) -> Result<Hg2Layout> {
    Ok(encode_with_offsets(w, n, k, slices, alpha, lb, books, 0)?.0)
}

/// [`encode`] plus random row access offsets: for every `every`-th row group `a`, the bit
/// offset (in the stream's own bit order) at which group `a` starts in each of the 128
/// streams of its slice, `[a / every][r * 32 + lane]` (0 for a slice's first group).
#[allow(clippy::too_many_arguments)]
pub fn encode_with_offsets(w: &[u16], n: usize, k: usize, slices: usize, alpha: Alpha, lb: u32, books: usize, every: usize) -> Result<(Hg2Layout, Vec<u16>)> {
    encode_impl(w, n, k, slices, alpha, lb, books, every, false, None)
}

/// The same 256-column partition as v1, with the megakernel's fixed Hi/L8 table.
pub fn encode_split(w: &[u16], n: usize, k: usize, slices: usize) -> Result<Hg2Layout> {
    Ok(encode_impl(w, n, k, slices, Alpha::Hi, 8, 1, 0, true, None)?.0)
}

/// The high bytes of `w` alone (`lo` stays empty), with code lengths the caller chose: at most
/// `lb`, a code for every symbol present, no group of 4 above 32 bits.
#[allow(clippy::too_many_arguments)]
pub fn encode_symbols(w: &[u16], n: usize, k: usize, slices: usize, lengths: &[u8; 256], lb: u32, every: usize, split: bool) -> Result<(Hg2Layout, Vec<u16>)> {
    let r = encode_impl(w, n, k, slices, Alpha::Hi, lb, 1, every, split, Some(lengths))?;
    ensure!(r.0.rot.iter().all(|r| r >> 5 == 0), "a group of 4 codes is longer than 32 bits");
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
fn encode_impl(
    w: &[u16],
    n: usize,
    k: usize,
    slices: usize,
    alpha: Alpha,
    lb: u32,
    books: usize,
    every: usize,
    split: bool,
    given: Option<&[u8; 256]>,
) -> Result<(Hg2Layout, Vec<u16>)> {
    ensure!(n.checked_mul(k) == Some(w.len()) && k >= 256 && k.is_multiple_of(8) && n.is_multiple_of(ROWS), "bad shape");
    ensure!(!split || k.is_multiple_of(256), "split needs aligned K");
    ensure!((8..=10).contains(&lb), "lb must be 8..=10");
    ensure!((1..=4).contains(&books) && (books == 1 || lb == 8), "books: 1..=4, more than 1 only with lb 8");
    let limit = if split { n / ROWS * (k / 256) } else { n / ROWS };
    ensure!(slices > 0 && slices <= limit, "bad slice count");
    // Keep the large embedding and LM head off the serial load path.
    let hist = w
        .par_chunks(1 << 17)
        .map(|part| {
            let mut counts = [0u64; 256];
            for &v in part {
                counts[alpha.sym(v) as usize] += 1;
            }
            counts
        })
        .reduce(
            || [0; 256],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        );
    let l_main = given.copied().unwrap_or_else(|| code_lengths(&hist, lb));
    ensure!(hist.iter().zip(&l_main).all(|(&h, &l)| (h == 0 || l > 0) && l as u32 <= lb), "code lengths do not fit the symbols");
    let (lengths, book): (Vec<[u8; 256]>, Vec<u8>) = if lb > 8 {
        (vec![l_main, code_lengths(&hist, 8)], vec![0; slices])
    } else if books > 1 {
        let hists: Vec<[u64; 256]> = (0..slices)
            .into_par_iter()
            .map(|s| {
                let (g0, g1) = slice_groups(n, slices, s);
                let mut h = [0u64; 256];
                for &v in &w[g0 * ROWS * k..g1 * ROWS * k] {
                    h[alpha.sym(v) as usize] += 1;
                }
                h
            })
            .collect();
        cluster_books(&hists, books)
    } else {
        (vec![l_main], vec![0; slices])
    };
    let cbs: Vec<Codebook> = lengths.iter().map(Codebook::from_lengths).collect::<Result<_>>()?;
    let lut: Vec<u32> = cbs.iter().flat_map(|cb| lut_of(cb, lb, alpha)).collect();
    let l_main = lengths[0];

    // Per slice: (region words, rot bytes, pair heights, group offsets).
    type Part = (Vec<u32>, [u8; 2], [u32; 2], Vec<(usize, Vec<u16>)>);
    let parts: Vec<Result<Part>> = (0..slices)
        .into_par_iter()
        .map(|s| {
            let (g0, g1) = slice_groups(n, slices, s);
            // Four-code boundaries coincide with contiguous groups of four weights.
            let fb = lb > 8
                && w[g0 * ROWS * k..g1 * ROWS * k].as_chunks::<4>().0.iter().any(|c| c.iter().map(|&v| l_main[alpha.sym(v) as usize] as u32).sum::<u32>() > 32);
            let tab = if lb > 8 { fb as usize } else { book[s] as usize };
            let cb = &cbs[tab];
            let dummy = crate::hgemv::dummy_sym(&cb.lengths) as usize;
            let mut goff: Vec<_> = if every == 0 { Vec::new() } else { (g0..g1).filter(|g| g % every == 0).map(|g| (g / every, vec![0u16; 128])).collect() };
            let mut enc = |c: usize| -> Result<_> {
                let chunks = crate::hgemv::slice_chunks(n, k, ROWS, slices, split, s, c);
                let mut bw = crate::bits::BitWriter::with_capacity(chunks.len() * 2);
                let mut anchors = goff.iter_mut().peekable();
                for base in chunks {
                    if let Some(i) = base {
                        if anchors.peek().is_some_and(|(a, _)| a * every == i / k / ROWS) {
                            anchors.next().unwrap().1[c] = u16::try_from(bw.bits()).map_err(|_| anyhow::anyhow!("slice longer than 65535 bits per stream"))?;
                        }
                        // The same quartet bound as the GPU decoder (L8 or checked above)
                        // permits one writer flush test per four symbols.
                        for group in w[i..i + 8].as_chunks::<4>().0 {
                            let mut code = 0u32;
                            let mut bits = 0u32;
                            for &v in group {
                                let sy = alpha.sym(v) as usize;
                                let len = cb.lengths[sy] as u32;
                                code = (code << len) | cb.codes[sy] as u32;
                                bits += len;
                            }
                            bw.put(code, bits);
                        }
                    } else {
                        for _ in 0..8 {
                            bw.put(cb.codes[dummy] as u32, cb.lengths[dummy] as u32);
                        }
                    }
                }
                let bits = bw.bits();
                Ok((bw.finish(), bits))
            };
            let mut rots = [0u8; 2];
            let mut pairs = Vec::with_capacity(2);
            for (p, rotation) in rots.iter_mut().enumerate() {
                let a = (0..32).map(|l| enc(64 * p + l)).collect::<Result<Vec<_>>>()?;
                let b = (0..32).map(|l| enc(64 * p + 32 + l)).collect::<Result<Vec<_>>>()?;
                // Column c holds A of lane c and B of lane (c - rot) & 31.
                // Contiguous length arrays let the compiler vectorize the 32 maxima.
                // Duplicate B to avoid a wrap check in the inner loop.
                let left: [usize; 32] = std::array::from_fn(|i| a[i].1);
                let right: [usize; 64] = std::array::from_fn(|i| b[i & 31].1);
                let (height, rot) = (0..32)
                    .map(|r| {
                        let bits = (0..32).map(|c| left[c] + right[32 - r + c]).max().unwrap();
                        (bits.div_ceil(32), r)
                    })
                    .min()
                    .unwrap();
                pairs.push((height, rot, a, b));
                *rotation = rot as u8 | (tab as u8) << 5;
            }
            // The packed metadata stores H1 - H0 in -16..=15: raise the lower height.
            let mut hs = [pairs[0].0, pairs[1].0];
            hs[0] = hs[0].max(hs[1].saturating_sub(15));
            hs[1] = hs[1].max(hs[0].saturating_sub(16));
            ensure!(hs[0] < 1 << 16, "slice height exceeds packed metadata");
            let mut reg = vec![0u32; 32 * (hs[0] + hs[1])];
            for (p, (_, rot, a, b)) in pairs.iter().enumerate() {
                let (base, h) = (32 * hs[0] * p, hs[p]);
                for c in 0..32 {
                    for (i, &x) in a[c].0.iter().enumerate() {
                        reg[base + 32 * i + c] |= x;
                    }
                    for (i, &x) in b[(c + 32 - rot) & 31].0.iter().enumerate() {
                        reg[base + 32 * (h - 1 - i) + c] |= x.reverse_bits();
                    }
                }
            }
            Ok((reg, rots, [hs[0] as u32, hs[1] as u32], goff))
        })
        .collect();
    let mut goff = if every > 0 { vec![0u16; (n / ROWS).div_ceil(every) * 128] } else { Vec::new() };
    let parts: Vec<Part> = parts.into_iter().collect::<Result<_>>()?;
    let total: usize = parts.iter().map(|p| p.0.len()).sum();
    let mut stream = vec![0u32; PRE];
    stream.reserve(total + POST);
    let mut off = Vec::with_capacity(slices + 1);
    let mut rot = Vec::with_capacity(2 * slices);
    let mut hgt = Vec::with_capacity(2 * slices);
    for (reg, r, hs, go) in parts {
        hgt.extend_from_slice(&hs);
        for (a, v) in go {
            goff[a * 128..(a + 1) * 128].copy_from_slice(&v);
        }
        off.push(stream.len() as u32);
        stream.extend_from_slice(&reg);
        rot.extend_from_slice(&r);
    }
    ensure!(stream.len() <= u32::MAX as usize, "stream too large");
    off.push(stream.len() as u32);
    stream.resize(stream.len() + POST, 0);
    let mut lo = vec![0; if given.is_some() { 0 } else { w.len() }];
    lo.par_chunks_mut(1 << 16).zip(w.par_chunks(1 << 16)).for_each(|(dst, src)| {
        for (out, &v) in dst.iter_mut().zip(src) {
            *out = alpha.raw(v);
        }
    });
    Ok((Hg2Layout { n, k, slices, split, alpha, lb, lengths, lut, off, hgt, rot, stream, lo }, goff))
}

/// CPU replica of the warp decoder (same refill rule, same word order): the BF16 matrix.
pub fn decode(h: &Hg2Layout) -> Vec<u16> {
    let k = h.k;
    let mut out = vec![0u16; h.n * k];
    let chunks: Vec<(usize, Vec<(usize, u16)>)> = (0..h.slices)
        .into_par_iter()
        .map(|s| {
            let mut put = Vec::new();
            for r in 0..ROWS {
                let p = r / 2;
                let base = h.off[s] as usize + 32 * p * h.hgt[2 * s] as usize;
                let hgt = h.hgt[2 * s + p] as usize;
                let rb = h.rot[2 * s + p];
                let tab = (rb >> 5) as usize;
                let lut = &h.lut[tab << h.lb..(tab + 1) << h.lb];
                for lane in 0..32 {
                    // Word i of this stream.
                    let word = |i: usize| -> u32 {
                        if r % 2 == 0 {
                            h.stream[base + 32 * i + lane]
                        } else {
                            let c = (lane + (rb & 31) as usize) & 31;
                            // Backward reads may run below the region (read-ahead): plain index math.
                            let idx = (base + 32 * (hgt.wrapping_sub(1)) + c).wrapping_sub(32 * i);
                            h.stream[idx].reverse_bits()
                        }
                    };
                    let mut buf = (word(0) as u64) << 32 | word(1) as u64;
                    let mut cnt = 64u32;
                    let mut next = 2usize;
                    let elems: Vec<_> = crate::hgemv::slice_chunks(h.n, k, ROWS, h.slices, h.split, s, r * 32 + lane)
                        .into_iter()
                        .flat_map(|b| (0..8).map(move |i| b.map(|b| b + i)))
                        .collect();
                    for grp in elems.chunks(4) {
                        if cnt < 32 {
                            buf |= (word(next) as u64) << (32 - cnt);
                            next += 1;
                            cnt += 32;
                        }
                        #[cfg(test)]
                        let (hi, before) = ((buf >> 32) as u32, cnt);
                        for &e in grp {
                            let ent = lut[(buf >> (64 - h.lb)) as usize];
                            #[cfg(test)]
                            {
                                // Same word rotation as H2_ROTATE, including a wrapped suffix.
                                let sh = if h.alpha == Alpha::Hi { 1 } else { 2 };
                                let index = hi.rotate_left(before - cnt + h.lb + sh) >> sh & ((1 << h.lb) - 1);
                                assert_eq!(ent, lut[index as usize]);
                            }
                            let len = ent & 0x1f;
                            let sym = match h.alpha {
                                Alpha::Hi => (ent >> 8) as u8,
                                Alpha::Exp8 => (ent >> 23) as u8,
                            };
                            buf <<= len;
                            cnt -= len;
                            if let Some(e) = e {
                                put.push((e, h.alpha.join(sym, h.lo[e])));
                            }
                        }
                    }
                }
            }
            (s, put)
        })
        .collect();
    for (_, put) in chunks {
        for (e, v) in put {
            out[e] = v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(len: usize, seed: u64) -> Vec<u16> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Roughly normal-ish: sum of uniforms, scaled.
                let u = ((x & 0xffff) as f32 + ((x >> 16) & 0xffff) as f32 + ((x >> 32) & 0xffff) as f32) / 98304.0 - 1.0;
                let v = u * 0.05 * if x >> 60 == 0 { 1e-4 } else { 1.0 };
                (v.to_bits() >> 16) as u16
            })
            .collect()
    }

    #[test]
    fn anchor_escapes() {
        let mut offsets = vec![150; 32 * 8];
        offsets[0] = 405;
        offsets[62] = 406;
        offsets[63] = u16::MAX;
        offsets[64..96].fill(0x8000);
        let data = pack_anchors(&offsets).unwrap();
        for (i, &v) in offsets.iter().enumerate() {
            assert_eq!(unpack_anchor(&data, 8, i), v);
        }
        assert!(pack_anchors(&[u16::MAX; 32]).is_none());
    }

    #[test]
    fn packed_windows() {
        // Traverse the CUDA window boundaries independently of slice_chunks.
        for (n, k, slices, split) in [(44, 264, 7, false), (52, 504, 9, false), (32, 2048, 31, true), (8, 16384, 2, false)] {
            let w = weights(n * k, 43);
            let h = if split { encode_split(&w, n, k, slices).unwrap() } else { encode(&w, n, k, slices, Alpha::Hi, 8, 1).unwrap() };
            let lut = h.lut_u16_rev();
            let meta = h.meta();
            let kc = k / 8;
            let mut visited = vec![false; w.len()];
            for s in 0..slices {
                let start = meta[2 * s] as usize;
                let m = meta[2 * s + 1];
                let (h0, h1) = meta_heights(m);
                let m = m as usize;
                let boundary = |s: usize| if split { s * (n / 4 * (k / 256)) / slices * 32 } else { s * (n / 4) / slices * kc };
                let (first, end) = (boundary(s), boundary(s + 1));
                for r in 0..4 {
                    let rev = r % 2 == 1;
                    let (base, height) = if r < 2 { (start, h0 as usize) } else { (start + 32 * h0 as usize, h1 as usize) };
                    for lane in 0..32 {
                        let col = if rev { (lane + (m >> (16 + 11 * (r / 2)))) & 31 } else { lane };
                        let word = |q: usize| {
                            let idx = if rev { base + col + 32 * (height - 1) - 32 * q } else { base + col + 32 * q };
                            h.stream[idx] as u64
                        };
                        let mut pos = 0;
                        for window in (first & !31..end).step_by(32) {
                            let j = window + lane;
                            if j >= end {
                                break;
                            }
                            for e in 0..8 {
                                let q = pos / 32;
                                let shift = pos % 32;
                                let ent = if rev {
                                    lut[256 + (((word(q) | (word(q + 1) << 32)) >> shift) & 255) as usize]
                                } else {
                                    lut[((((word(q) << 32) | word(q + 1)) << shift) >> 56) as usize]
                                };
                                pos += (ent & 255) as usize;
                                if j >= first {
                                    let i = ((j / kc) * 4 + r) * k + j % kc * 8 + e;
                                    assert!(!visited[i]);
                                    visited[i] = true;
                                    assert_eq!((ent & 0xff00) | h.lo[i] as u16, w[i]);
                                }
                            }
                        }
                        assert!(pos <= height * 32);
                    }
                }
            }
            assert!(visited.iter().all(|&x| x));
        }
    }

    #[test]
    fn partition_parity() {
        for (n, k, slices) in [(44, 264, 7), (148, 504, 9), (48, 1032, 2), (8, 16384, 2)] {
            let w = weights(n * k, 17);
            let (_, reference) = crate::hgemv::encode_with_offsets(&w, n, k, 4, slices, 8, 4).unwrap();
            let (h, go) = encode_with_offsets(&w, n, k, slices, Alpha::Hi, 8, 1, 4).unwrap();
            assert_eq!(reference, go);
            assert_eq!(decode(&h), w);
        }
        let w: Vec<u16> = (0..=u16::MAX).collect();
        for slices in [1, 13, 31, 63, 64] {
            let h = encode_split(&w, 32, 2048, slices).unwrap();
            assert_eq!(decode(&h), w);
        }
        assert!(encode_split(&w, 32, 2048, 65).is_err());
        assert!(encode_split(&[0; 1056], 4, 264, 1).is_err());
        assert!(encode(&[], 4, 0, 1, Alpha::Hi, 8, 1).is_err());
    }

    #[test]
    fn height_gap() {
        // Constant rows in one pair, noisy rows in the other: the gap exceeds the 5-bit range
        // in both directions and the lower pair is raised.
        let (n, k) = (64, 4096);
        for noisy in [0, 1] {
            let mut w = weights(n * k, 5);
            for (i, row) in w.chunks_mut(k).enumerate() {
                if (i % 4) / 2 != noisy {
                    row.fill(0x3c00);
                }
            }
            let h = encode(&w, n, k, 4, Alpha::Hi, 8, 1).unwrap();
            for s in 0..4 {
                let (h0, h1) = meta_heights(h.meta()[2 * s + 1]);
                assert_eq!((h0, h1), (h.hgt[2 * s], h.hgt[2 * s + 1]));
                assert!(h0.abs_diff(h1) >= 15, "{h0} {h1}");
            }
            assert_eq!(decode(&h), w);
        }
    }

    #[test]
    fn roundtrip() {
        for &(n, k, slices) in &[(64, 256, 16), (128, 512, 5), (64, 1024, 1), (256, 768, 64), (36, 264, 5), (40, 504, 7)] {
            let w = weights(n * k, n as u64 * 31 + k as u64);
            for alpha in [Alpha::Hi, Alpha::Exp8] {
                for (lb, books) in [(8, 1), (9, 1), (10, 1), (8, 2), (8, 4)] {
                    let h = encode(&w, n, k, slices, alpha, lb, books).unwrap();
                    assert!(decode(&h) == w, "n {n} k {k} slices {slices} {alpha:?} lb {lb} books {books}");
                }
            }
        }
    }
}
