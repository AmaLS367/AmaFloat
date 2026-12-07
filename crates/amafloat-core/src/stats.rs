//! Entropy statistics of BF16 tensors, all derived from one 16-bit histogram.

use anyhow::Result;
use rayon::prelude::*;

use crate::huffman::{Codebook, MAX_LEN, code_lengths};
use crate::varbit::{PlaneSpec, plane_histograms_packed};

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

/// Per-plane entropy and predicted coding mode for an arbitrary bit-width tensor.
#[derive(Clone, Copy, Debug)]
pub struct PlaneStats {
    pub spec: PlaneSpec,
    pub entropy: f64,
    pub huff_bits: f64,
    /// Predicted bits per value after choosing Constant / Huffman / Raw.
    pub coded_bits: f64,
    pub distinct: u32,
    pub mode: &'static str,
}

/// Entropy and predicted compression statistics for any `bit_width` in `1..=64`.
#[derive(Clone, Debug)]
pub struct VarBitStats {
    pub n: u64,
    pub bit_width: u8,
    pub planes: Vec<PlaneStats>,
    /// Sum of per-plane entropies (bits/value).
    pub h_planes: f64,
    /// Predicted total bits/value (before container metadata/offsets).
    pub coded_bits: f64,
}

impl VarBitStats {
    pub fn from_histograms(bit_width: u8, hists: &[(PlaneSpec, [u64; 256])]) -> Self {
        let n: u64 = hists.first().map(|(_, h)| h.iter().sum()).unwrap_or(0);
        if n == 0 {
            return Self { n: 0, bit_width, planes: Vec::new(), h_planes: 0.0, coded_bits: 0.0 };
        }
        let mut planes = Vec::with_capacity(hists.len());
        let mut h_planes = 0.0;
        let mut coded_bits = 0.0;
        for &(spec, ref hist) in hists {
            let distinct = hist.iter().filter(|&&c| c > 0).count() as u32;
            let h = entropy(hist);
            let (huff_bits, plane_coded, mode) = if distinct <= 1 {
                (0.0, 0.0, "const")
            } else {
                let lengths = code_lengths(hist, MAX_LEN);
                let cb = Codebook::from_lengths(&lengths).unwrap();
                let hb = cb.cost(hist) as f64 / n as f64;
                if hb < spec.bit_width as f64 {
                    (hb, hb, "huff")
                } else {
                    (hb, spec.bit_width as f64, "raw")
                }
            };
            h_planes += h;
            coded_bits += plane_coded;
            planes.push(PlaneStats { spec, entropy: h, huff_bits, coded_bits: plane_coded, distinct, mode });
        }
        Self { n, bit_width, planes, h_planes, coded_bits }
    }

    pub fn analyze_packed(data: &[u8], n: u64, bit_width: u8) -> Result<Self> {
        let hists = plane_histograms_packed(data, n, bit_width)?;
        Ok(Self::from_histograms(bit_width, &hists))
    }

    pub fn analyze_bytes(data: &[u8], bit_width: u8) -> Result<Self> {
        let stride = (bit_width / 8).max(1) as usize;
        let n = (data.len() / stride) as u64;
        Self::analyze_packed(data, n, bit_width)
    }

    /// Predicted size ratio relative to uncompressed `bit_width` bits/value.
    pub fn ratio(&self) -> f64 {
        if self.bit_width == 0 {
            1.0
        } else {
            self.coded_bits / self.bit_width as f64
        }
    }
}
