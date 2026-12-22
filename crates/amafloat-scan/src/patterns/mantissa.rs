//! One coded window at the top or bottom of the mantissa (AmaBits `mantissa.ts`).

use super::stats::{MIN_Z, RANS_LOSS, chi_to_z, entropy, overhead};

pub(crate) struct Windows {
    bits: usize,
    stride: usize,
    high: Vec<u32>,
    /// Empty when both windows are the whole mantissa.
    low: Vec<u32>,
    byte: usize,
    shift: usize,
}

pub(crate) struct Window {
    pub high: bool,
    pub bits: usize,
    pub conditional: bool,
    pub entropy: f64,
    pub marginal: f64,
    pub z: f64,
    pub gain: f64,
    pub overhead: f64,
    net: f64,
}

impl Windows {
    pub fn new(mantissa_bits: usize, exponents: usize) -> Windows {
        let bits = mantissa_bits.min(7);
        let stride = 1 << bits;
        let start = mantissa_bits - bits;
        Windows {
            bits,
            stride,
            high: vec![0; exponents * stride],
            low: if mantissa_bits == bits { Vec::new() } else { vec![0; exponents * stride] },
            byte: start / 8,
            shift: start % 8,
        }
    }

    pub fn observe(&mut self, element: &[u8], exp: usize) {
        let base = exp * self.stride;
        let mut word = usize::from(element[self.byte]);
        if self.shift != 0 {
            word |= usize::from(element[self.byte + 1]) << 8;
        }
        self.high[base + (word >> self.shift & (self.stride - 1))] += 1;
        if !self.low.is_empty() {
            self.low[base + (usize::from(element[0]) & (self.stride - 1))] += 1;
        }
    }

    pub fn best(&self, exp_hist: &[u32], samples: u64, total: u64) -> Option<Window> {
        let mut best: Option<Window> = None;
        let mut marginal = vec![0u32; self.stride];
        let active: Vec<usize> = (0..exp_hist.len()).filter(|&e| exp_hist[e] > 0).collect();
        for high in [true, false] {
            let mut table = if high || self.low.is_empty() { self.high.clone() } else { self.low.clone() };
            for bits in (1..=self.bits).rev() {
                let size = 1 << bits;
                marginal.fill(0);
                let mut conditional_bits = 0.0;
                for &e in &active {
                    let hist = &table[e * self.stride..e * self.stride + size];
                    marginal.iter_mut().zip(hist).for_each(|(m, &h)| *m += h);
                    conditional_bits += f64::from(exp_hist[e]) * entropy(hist, u64::from(exp_hist[e]));
                }
                let plain = entropy(&marginal[..size], samples);
                for conditional in [false, true] {
                    if conditional && active.len() == 1 {
                        continue;
                    }
                    let h = if conditional { conditional_bits / samples as f64 } else { plain };
                    let gain = bits as f64 - h - RANS_LOSS;
                    if gain <= 0.0 {
                        continue;
                    }
                    let contexts = if conditional { active.len() } else { 1 };
                    // Dense normalized frequencies plus a two-byte exponent ID per table.
                    let cost = |n: u64| overhead(contexts * size, (n * bits as u64) as f64 / 8.0, (24 + 2 * contexts) as f64, 2.0);
                    if gain * samples as f64 / 8.0 - cost(samples) < 16.0 {
                        continue;
                    }
                    let z = chi_to_z(2.0 * samples as f64 * (bits as f64 - h) * std::f64::consts::LN_2, (contexts * (size - 1)) as f64);
                    let over = cost(total);
                    let net = gain * total as f64 / 8.0 - over;
                    if z >= MIN_Z && best.as_ref().is_none_or(|b| net > b.net) {
                        best = Some(Window { high, bits, conditional, entropy: h, marginal: plain, z, gain, overhead: over, net });
                    }
                }
                // Drop one bit at the window's inner edge.
                if bits > 1 {
                    for &e in &active {
                        let base = e * self.stride;
                        for i in 0..size / 2 {
                            table[base + i] = if high { table[base + 2 * i] + table[base + 2 * i + 1] } else { table[base + i] + table[base + i + size / 2] };
                        }
                    }
                }
            }
        }
        best
    }
}
