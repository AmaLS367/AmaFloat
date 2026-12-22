//! Q3_K codes reunited from mask and low bits, conditioned on row and scale (AmaBits `q3Stripes.ts`).

use super::stats::{RANS_LOSS, entropy, overhead};

const ROW_BINS: usize = 32;
const STRIDE: usize = 64 * 8;

pub(crate) struct Stripes {
    pub scales: [u32; 64],
    selectors: [u32; ROW_BINS],
    row: [u32; STRIDE],
    joint: Vec<u32>,
    first_start: Option<usize>,
    first_len: usize,
    zeros: u64,
    seen: u64,
    total_zeros: u64,
    previous: usize,
    run: usize,
    direction: i32,
    longest: usize,
    start: usize,
}

pub(crate) struct Best {
    pub mode: &'static str,
    pub entropy: f64,
    pub global: f64,
    pub gross: f64,
    pub overhead: f64,
    pub contexts: usize,
    pub selector_bytes: f64,
    pub first_start: Option<usize>,
    pub first_len: usize,
    pub samples: u64,
    pub start: usize,
    pub len: usize,
}

impl Stripes {
    pub fn new() -> Stripes {
        Stripes {
            scales: [0; 64],
            selectors: [0; ROW_BINS],
            row: [0; STRIDE],
            joint: vec![0; ROW_BINS * STRIDE],
            first_start: None,
            first_len: 0,
            zeros: 0,
            seen: 0,
            total_zeros: 0,
            previous: usize::MAX - 2,
            run: 0,
            direction: 0,
            longest: 0,
            start: 0,
        }
    }

    pub fn block(&mut self, b: &[u8]) {
        for g in 0..16 {
            let lo = b[96 + (g & 7)] >> ((g >> 3) * 4) & 15;
            let hi = b[104 + (g & 3)] >> ((g >> 2) * 2) & 3;
            let scale = usize::from(lo | hi << 4);
            self.scales[scale] += 1;
            let mask = (g & 1) * 16;
            let low = mask + 32 + (g >> 3) * 32;
            for i in 0..16 {
                let code = b[low + i] >> (g & 6) & 3 | (b[mask + i] >> (g >> 1) & 1) << 2;
                self.row[scale * 8 + usize::from(code)] += 1;
                self.zeros += u64::from(code == 4);
            }
        }
    }

    pub fn finish_row(&mut self, index: usize, weights: usize) {
        let bin = (self.zeros as usize * ROW_BINS / weights).min(ROW_BINS - 1);
        self.selectors[bin] += 1;
        for (j, &r) in self.joint[bin * STRIDE..(bin + 1) * STRIDE].iter_mut().zip(&self.row) {
            *j += r;
        }
        // Contiguous outlier rows, for navigation only.
        let p = (self.total_zeros + 1) as f64 / (self.seen + 2) as f64;
        let delta = self.zeros as f64 - weights as f64 * p;
        let outlier = self.seen >= 8 * weights as u64 && delta.abs() > 4.0 * (weights as f64 * p * (1.0 - p)).sqrt();
        let direction = if !outlier || delta == 0.0 {
            0
        } else if delta > 0.0 {
            1
        } else {
            -1
        };
        if index != self.previous.wrapping_add(1) || direction != self.direction {
            self.run = 0;
        }
        if direction != 0 {
            self.run += 1;
            if self.run > self.longest {
                self.longest = self.run;
                self.start = index + 1 - self.run;
            }
        }
        if self.run >= 3 && self.first_start.is_none_or(|s| s == index + 1 - self.run) {
            self.first_start = Some(index + 1 - self.run);
            self.first_len = self.run;
        }
        self.previous = index;
        self.direction = direction;
        self.seen += weights as u64;
        self.total_zeros += self.zeros;
        self.zeros = 0;
        self.row = [0; STRIDE];
    }

    pub fn best(&self, total_blocks: usize, rows: usize, sampled_rows: usize) -> Option<Best> {
        let (mut by_scale, mut by_row, mut plain) = (vec![0u32; STRIDE], vec![0u32; ROW_BINS * 8], [0u32; 8]);
        for (k, &v) in self.joint.iter().enumerate() {
            by_scale[k % STRIDE] += v;
            by_row[k / STRIDE * 8 + k % 8] += v;
            plain[k % 8] += v;
        }
        let global = entropy(&plain, self.seen);
        let selector_bits = entropy(&self.selectors, sampled_rows as u64) + RANS_LOSS;
        let selector_cost = |height: usize| {
            let packed = height as f64 * 5.0 / 8.0;
            packed.ceil().min(overhead(ROW_BINS, packed, 24.0, 2.0) + (height as f64 * selector_bits / 8.0).ceil())
        };
        let mut best: Option<Best> = None;
        for (mode, table) in [("row", &by_row), ("scale", &by_scale), ("row + scale", &self.joint)] {
            let mut bits = 0.0;
            for hist in table.as_chunks::<8>().0 {
                let n: u64 = hist.iter().map(|&c| u64::from(c)).sum();
                if n > 0 {
                    bits += n as f64 * entropy(hist, n);
                }
            }
            let h = bits / self.seen as f64;
            let cost = |blocks: f64, height: usize| overhead(table.len(), blocks * 96.0, 32.0, 2.0) + if mode == "scale" { 0.0 } else { selector_cost(height) };
            if (global - h) * self.seen as f64 / 8.0 - cost(self.seen as f64 / 256.0, sampled_rows) < 16.0 {
                continue;
            }
            let gross = (3.0 - h - RANS_LOSS) * total_blocks as f64 * 32.0;
            let over = cost(total_blocks as f64, rows);
            if best.as_ref().is_none_or(|b| gross - over > b.gross - b.overhead) {
                best = Some(Best {
                    mode,
                    entropy: h,
                    global,
                    gross,
                    overhead: over,
                    contexts: table.len() / 8,
                    selector_bytes: if mode == "scale" { 0.0 } else { selector_cost(rows) },
                    first_start: self.first_start,
                    first_len: self.first_len,
                    samples: self.seen,
                    start: self.start,
                    len: self.longest,
                });
            }
        }
        best
    }
}
