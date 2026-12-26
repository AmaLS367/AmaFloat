//! Bit-split BF16 (`--bit-split`): each weight's high bits for VRAM, its lowest mantissa bits
//! for host RAM.
//!
//! The high byte (sign and 7 exponent bits) stays Huffman-coded in the hgemv2 layout. The low
//! byte (the last exponent bit and 7 mantissa bits) is cut after the top `k` mantissa bits into
//! planes, all row-major in chunks of 8 weights:
//!
//! * `top` (VRAM), 4 bytes per chunk: the high nibbles of the low bytes, byte `i` = weight `i`
//!   (high half) and weight `i + 4` (low half);
//! * `ext` (VRAM), `k - 3` bytes per chunk: one bit per weight, the next mantissa bit;
//! * `low` (host RAM), `7 - k` bytes per chunk: the bits that remain. `k == 3`: nibbles, byte
//!   `i` = weight `i` (low half) and weight `i + 4` (high half). `k > 3`: bit planes, the
//!   lowest bit first.
//!
//! Joining the planes gives back every bit. mega.cu (`BS` builds) mirrors this file.

use anyhow::{Result, ensure};
use rayon::prelude::*;

/// Mantissa bits kept in VRAM.
pub const MIN_K: u32 = 3;
pub const MAX_K: u32 = 4;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Planes {
    pub k: u32,
    pub top: Vec<u8>,
    pub ext: Vec<u8>,
    pub low: Vec<u8>,
}

/// Bytes of the host plane per chunk of 8 weights.
pub fn low_bytes(k: u32) -> usize {
    (7 - k) as usize
}

/// Weights per parallel task.
const PAR: usize = 1 << 16;

/// The low bytes `lo` of the weights as planes.
pub fn split(lo: &[u8], k: u32) -> Result<Planes> {
    ensure!((MIN_K..=MAX_K).contains(&k), "bit split: k must be {MIN_K}..={MAX_K} (got {k})");
    ensure!(lo.len().is_multiple_of(8), "bit split: {} weights are not whole chunks of 8", lo.len());
    let (n, e, l) = (lo.len() / 8, (k - 3) as usize, low_bytes(k));
    let mut p = Planes { k, top: vec![0; n * 4], ext: vec![0; n * e], low: vec![0; n * l] };
    p.top.par_chunks_mut(PAR / 2).zip(lo.par_chunks(PAR)).for_each(|(d, s)| {
        for (d, s) in d.as_chunks_mut::<4>().0.iter_mut().zip(s.as_chunks::<8>().0) {
            for i in 0..4 {
                d[i] = (s[i] & 0xf0) | s[i + 4] >> 4;
            }
        }
    });
    // Bit `b` of each of the 8 low bytes.
    let plane = |s: &[u8; 8], b: usize| (0..8).fold(0u8, |a, i| a | (s[i] >> b & 1) << i);
    if e > 0 {
        p.ext.par_chunks_mut(PAR / 8 * e).zip(lo.par_chunks(PAR)).for_each(|(d, s)| {
            for (d, s) in d.chunks_exact_mut(e).zip(s.as_chunks::<8>().0) {
                d.iter_mut().enumerate().for_each(|(i, d)| *d = plane(s, 3 - i));
            }
        });
    }
    p.low.par_chunks_mut(PAR / 8 * l).zip(lo.par_chunks(PAR)).for_each(|(d, s)| {
        for (d, s) in d.chunks_exact_mut(l).zip(s.as_chunks::<8>().0) {
            for (i, d) in d.iter_mut().enumerate() {
                *d = if k == 3 { (s[i] & 15) | s[i + 4] << 4 } else { plane(s, i) };
            }
        }
    });
    Ok(p)
}

/// The low bytes back from their planes.
pub fn join(p: &Planes) -> Vec<u8> {
    let (e, l) = ((p.k - 3) as usize, low_bytes(p.k));
    let mut lo = vec![0u8; p.top.len() * 2];
    for (c, lo) in lo.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        for (i, v) in lo.iter_mut().enumerate() {
            let t = p.top[c * 4 + i % 4];
            *v = if i < 4 { t & 0xf0 } else { t << 4 };
            for j in 0..e {
                *v |= (p.ext[c * e + j] >> i & 1) << (3 - j);
            }
            if p.k == 3 {
                *v |= p.low[c * l + i % 4] >> (i / 4 * 4) & 15;
            } else {
                for j in 0..l {
                    *v |= (p.low[c * l + j] >> i & 1) << j;
                }
            }
        }
    }
    lo
}

/// The weight the draft model computes with: the low bits replaced by the middle of their range.
pub fn truncated(w: u16, k: u32) -> u16 {
    let n = 7 - k;
    (w >> n << n) | 1 << (n - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hgemv2::{self, Alpha};

    #[test]
    fn every_bf16_value_survives() {
        // Every bit pattern (NaN, infinities, denormals, both zeros) in every chunk position.
        for k in MIN_K..=MAX_K {
            for shift in 0..8u16 {
                let w: Vec<u16> = (0..=u16::MAX).map(|v| v.wrapping_add(shift)).collect();
                let mut h = hgemv2::encode(&w, 64, 1024, 5, Alpha::Hi, 8, 1).unwrap();
                let p = split(&h.lo, k).unwrap();
                assert_eq!((p.top.len(), p.ext.len(), p.low.len()), (w.len() / 2, w.len() / 8 * (k as usize - 3), w.len() / 8 * low_bytes(k)));
                h.lo = join(&p);
                assert!(hgemv2::decode(&h) == w, "k {k} shift {shift}");
            }
        }
    }

    #[test]
    fn draft_weights_need_no_host_bits() {
        let lo: Vec<u8> = (0..=255).collect();
        for k in MIN_K..=MAX_K {
            let mut p = split(&lo, k).unwrap();
            p.low.fill(0);
            for (a, b) in join(&p).iter().zip(&lo) {
                assert_eq!(*a as u16 | 1 << (6 - k), truncated(*b as u16, k));
            }
        }
    }

    #[test]
    fn long_inputs_and_bad_ones() {
        let lo: Vec<u8> = (0..3 * PAR + 24).map(|i| (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(9) as u8).collect();
        for k in MIN_K..=MAX_K {
            assert!(join(&split(&lo, k).unwrap()) == lo);
        }
        assert!(split(&lo[..12], 3).is_err());
        assert!(split(&lo, 2).is_err() && split(&lo, 7).is_err());
    }
}
