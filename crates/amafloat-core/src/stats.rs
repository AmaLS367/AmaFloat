//! Entropy statistics of BF16 tensors, all derived from one 16-bit histogram.

use rayon::prelude::*;

use crate::huffman::{Codebook, MAX_LEN, code_lengths};

pub fn hist16(data: &[u8]) -> Vec<u64> {
    data.par_chunks(1 << 20)
        .map(|c| {
            let mut h = vec![0u64; 1 << 16];
            for p in c.as_chunks::<2>().0 {
                h[u16::from_le_bytes([p[0], p[1]]) as usize] += 1;
            }
            h
        })
        .reduce(|| vec![0u64; 1 << 16], |mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        })
}

/// Shannon entropy in bits per symbol.
pub fn entropy(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let t = total as f64;
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / t;
            -p * p.log2()
        })
        .sum()
}

/// Histogram of `f(value)` over a 16-bit histogram.
fn marginal(h: &[u64], size: usize, f: impl Fn(u16) -> usize) -> Vec<u64> {
    let mut m = vec![0u64; size];
    for (v, &c) in h.iter().enumerate() {
        m[f(v as u16)] += c;
    }
    m
}

/// Bits per value. Layout `s eeeeeeee mmmmmmm`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bf16Stats {
    pub n: u64,
    /// Order-0 entropy of the whole 16-bit value: bound for any per-value code.
    pub h_full: f64,
    pub h_sign: f64,
    pub h_exp: f64,
    pub h_mant: f64,
    /// Sign + exponent, 9 bits.
    pub h_sign_exp: f64,
    /// High byte (sign + top 7 exponent bits): what codec v1 entropy-codes.
    pub h_hi: f64,
    /// Low byte (last exponent bit + mantissa): what codec v1 stores raw.
    pub h_lo: f64,
    /// Actual bits/value of codec v1's length-limited Huffman on the high byte.
    pub huff_hi: f64,
    /// Distinct exponent values used.
    pub n_exp: u32,
}

impl Bf16Stats {
    pub fn from_hist(h: &[u64]) -> Self {
        let n: u64 = h.iter().sum();
        if n == 0 {
            return Self::default();
        }
        let hi = marginal(h, 256, |v| (v >> 8) as usize);
        let exp = marginal(h, 256, |v| ((v >> 7) & 0xFF) as usize);
        let mut hi_arr = [0u64; 256];
        hi_arr.copy_from_slice(&hi);
        let cb = Codebook::from_lengths(&code_lengths(&hi_arr, MAX_LEN)).unwrap();
        Self {
            n,
            h_full: entropy(h),
            h_sign: entropy(&marginal(h, 2, |v| (v >> 15) as usize)),
            h_exp: entropy(&exp),
            h_mant: entropy(&marginal(h, 128, |v| (v & 0x7F) as usize)),
            h_sign_exp: entropy(&marginal(h, 512, |v| (v >> 7) as usize)),
            h_hi: entropy(&hi),
            h_lo: entropy(&marginal(h, 256, |v| (v & 0xFF) as usize)),
            huff_hi: cb.cost(&hi_arr) as f64 / n as f64,
            n_exp: exp.iter().filter(|&&c| c > 0).count() as u32,
        }
    }
}
