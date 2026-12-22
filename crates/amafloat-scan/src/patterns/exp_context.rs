//! Exponents conditioned on running row and column means (AmaBits `exponentContext.ts`).

use super::stats::{MIN_Z, chi_to_z, entropy, js_round};

const BINS: usize = 9;
const MAX_WIDTH: usize = 65536;
const MODES: [&str; 3] = ["row", "column", "combined"];

/// Half-exponent steps around the tensor mean. Outliers share the two end bins.
fn bucket(offset: f64) -> usize {
    (js_round(offset * 2.0) + 4.0).clamp(0.0, (BINS - 1) as f64) as usize
}

pub(crate) struct ExpContext {
    width: usize,
    alphabet: usize,
    columns: Vec<f64>,
    tables: Vec<Vec<u32>>,
    rows: u64,
    sum: f64,
    center: f64,
    row_sum: f64,
}

pub(crate) struct Context {
    pub mode: &'static str,
    pub gain: f64,
    pub z: f64,
    pub overhead: f64,
    pub active: usize,
    pub huffman: f64,
    pub context_huffman: f64,
}

/// Optimal binary Huffman payload length.
fn huffman_bits(hist: &[u32]) -> u64 {
    let mut leaves: Vec<u64> = hist.iter().filter(|&&n| n > 0).map(|&n| u64::from(n)).collect();
    leaves.sort_unstable();
    let mut merged = Vec::new();
    let (mut i, mut j, mut bits) = (0, 0, 0);
    for _ in 1..leaves.len() {
        let mut pop = |merged: &[u64]| {
            if i < leaves.len() && (j == merged.len() || leaves[i] <= merged[j]) {
                i += 1;
                leaves[i - 1]
            } else {
                j += 1;
                merged[j - 1]
            }
        };
        let weight = pop(&merged) + pop(&merged);
        merged.push(weight);
        bits += weight;
    }
    bits
}

impl ExpContext {
    pub fn new(width: usize, alphabet: usize) -> ExpContext {
        let columns = vec![0.0; if width <= MAX_WIDTH { width } else { 0 }];
        let tables = vec![vec![0; BINS * alphabet]; if columns.is_empty() { 1 } else { 3 }];
        ExpContext { width, alphabet, columns, tables, rows: 0, sum: 0.0, center: 0.0, row_sum: 0.0 }
    }

    pub fn observe(&mut self, col: usize, exp: usize) {
        if col == 0 {
            if self.rows > 0 {
                self.sum += self.row_sum;
                self.center = self.sum / (self.rows * self.width as u64) as f64;
            }
            self.rows += 1;
            self.row_sum = 0.0;
        }
        // Shrink short histories toward zero offset.
        let horizontal = if self.rows == 1 { 0.0 } else { (self.row_sum - col as f64 * self.center) / (col + 8) as f64 };
        self.tables[0][bucket(horizontal) * self.alphabet + exp] += 1;
        if !self.columns.is_empty() {
            let vertical = (self.columns[col] - (self.rows - 1) as f64 * self.center) / (self.rows + 7) as f64;
            self.tables[1][bucket(vertical) * self.alphabet + exp] += 1;
            self.tables[2][bucket(horizontal + vertical) * self.alphabet + exp] += 1;
            self.columns[col] += exp as f64;
        }
        self.row_sum += exp as f64;
    }

    pub fn best(&self, samples: u64, h: f64, unique: usize, global: &[u32]) -> Option<Context> {
        if samples < 1024 || unique < 2 {
            return None;
        }
        let mut best: Option<(f64, usize, f64, f64, f64, usize)> = None;
        for (index, table) in self.tables.iter().enumerate() {
            let (mut bits, mut active, mut entries) = (0.0, 0usize, 0usize);
            for hist in table.chunks_exact(self.alphabet) {
                let count: u64 = hist.iter().map(|&n| u64::from(n)).sum();
                entries += hist.iter().filter(|&&n| n > 0).count();
                if count > 0 {
                    active += 1;
                    bits += count as f64 * entropy(hist, count);
                }
            }
            if active < 2 {
                continue;
            }
            let gain = h - bits / samples as f64;
            let z = chi_to_z(2.0 * samples as f64 * gain * std::f64::consts::LN_2, ((active - 1) * (unique - 1)) as f64);
            let over = (1 + BINS * 2 + entries * 4) as f64;
            let net_bits = gain * samples as f64 - over * 8.0;
            if z >= MIN_Z && net_bits >= 128.0 && best.is_none_or(|b| net_bits > b.0) {
                best = Some((net_bits, index, gain, z, over, active));
            }
        }
        let (_, index, gain, z, over, active) = best?;
        let context_bits: u64 = self.tables[index].chunks_exact(self.alphabet).map(huffman_bits).sum();
        Some(Context {
            mode: MODES[index],
            gain,
            z,
            overhead: over,
            active,
            huffman: huffman_bits(global) as f64 / samples as f64,
            context_huffman: (context_bits as f64 + over * 8.0) / samples as f64,
        })
    }
}
