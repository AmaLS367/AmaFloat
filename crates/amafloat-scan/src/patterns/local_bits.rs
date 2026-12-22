//! Bit pairs that predict each other only locally (AmaBits `localBits.ts`).

use super::stats::binary_entropy;

const SIZES: [usize; 4] = [128, 512, 2048, 8192];
const SLOTS: usize = 16 * 16;

struct Level {
    size: usize,
    counts: [u32; SLOTS],
    pooled: [f64; SLOTS],
    gross: [f64; SLOTS],
    used: [u32; SLOTS],
    peak: [f64; SLOTS],
    offset: [usize; SLOTS],
    blocks: usize,
    /// Two conditional counts and at most one rounding bit per rank.
    rank_overhead: f64,
}

pub(crate) struct LocalBits {
    bits: usize,
    levels: Vec<Level>,
    planes: [u32; 16],
    start: usize,
    next: usize,
    log_fact: Vec<f64>,
}

pub(crate) struct Local {
    pub i: usize,
    pub j: usize,
    pub size: usize,
    pub blocks: usize,
    pub used: u32,
    pub gross: f64,
    pub overhead: f64,
    pub sample_net: f64,
    pub global_mi: f64,
    pub gain: f64,
    pub offset: usize,
}

impl Level {
    fn pooled_mi(&self, i: usize, j: usize, bits: usize) -> f64 {
        let n = (self.blocks * self.size) as f64;
        let (a, b, both) = (self.pooled[i * bits + i], self.pooled[j * bits + j], self.pooled[i * bits + j]);
        if a == 0.0 || a == n {
            return 0.0;
        }
        (binary_entropy(b / n) - (a * binary_entropy(both / a) + (n - a) * binary_entropy((b - both) / (n - a))) / n).max(0.0)
    }

    fn score(&mut self, start: usize, bits: usize, log_fact: &[f64]) {
        let choose = |n: u32, k: u32| log_fact[n as usize] - log_fact[k as usize] - log_fact[(n - k) as usize];
        self.blocks += 1;
        for k in 0..bits * bits {
            self.pooled[k] += f64::from(self.counts[k]);
        }
        let size = self.size as u32;
        for i in 0..bits {
            let a = self.counts[i * bits + i];
            if a == 0 || a == size {
                continue;
            }
            for j in i + 1..bits {
                let b = self.counts[j * bits + j];
                if b == 0 || b == size {
                    continue;
                }
                let k = i * bits + j;
                let both = self.counts[k];
                // Credit only dependence, never savings from B's own bias.
                let saved = choose(size, b) - choose(a, both) - choose(size - a, b - both);
                if saved <= self.rank_overhead {
                    continue;
                }
                self.gross[k] += saved;
                self.used[k] += 1;
                if saved > self.peak[k] {
                    self.peak[k] = saved;
                    self.offset[k] = start;
                }
            }
        }
    }
}

impl LocalBits {
    pub fn new(bits: usize) -> LocalBits {
        let mut log_fact = vec![0.0; SIZES[3] + 1];
        for i in 2..log_fact.len() {
            log_fact[i] = log_fact[i - 1] + (i as f64).log2();
        }
        let levels = SIZES
            .iter()
            .map(|&size| Level {
                size,
                counts: [0; SLOTS],
                pooled: [0.0; SLOTS],
                gross: [0.0; SLOTS],
                used: [0; SLOTS],
                peak: [0.0; SLOTS],
                offset: [0; SLOTS],
                blocks: 0,
                rank_overhead: 2.0 * (((size + 1) as f64).log2().ceil() + 1.0),
            })
            .collect();
        LocalBits { bits, levels, planes: [0; 16], start: 0, next: 0, log_fact }
    }

    pub fn observe(&mut self, index: usize, word: u32) {
        if index != self.next {
            self.start = index;
            self.levels.iter_mut().for_each(|l| l.counts.fill(0));
        }
        self.next = index + 1;
        for (i, plane) in self.planes[..self.bits].iter_mut().enumerate() {
            *plane = *plane << 1 | (word >> i & 1);
        }
        if !self.next.is_multiple_of(32) || self.next - self.start < 32 {
            return;
        }
        let bits = self.bits;
        for i in 0..bits {
            for j in i..bits {
                self.levels[0].counts[i * bits + j] += (self.planes[i] & self.planes[j]).count_ones();
            }
        }
        for l in 0..self.levels.len() {
            let size = self.levels[l].size;
            if !self.next.is_multiple_of(size) {
                break;
            }
            if self.next - self.start >= size {
                self.levels[l].score(self.next - size, bits, &self.log_fact);
                if l + 1 < self.levels.len() {
                    let counts = self.levels[l].counts;
                    self.levels[l + 1].counts.iter_mut().zip(counts).for_each(|(p, c)| *p += c);
                }
            }
            self.levels[l].counts.fill(0);
        }
    }

    pub fn best(&self, total: usize) -> Option<Local> {
        let mut best: Option<Local> = None;
        for level in &self.levels {
            let (blocks, size) = (level.blocks, level.size);
            if blocks < 2 {
                continue;
            }
            let full = total / size;
            let ratio = full as f64 / blocks as f64;
            for i in 0..self.bits {
                for j in i + 1..self.bits {
                    let k = i * self.bits + j;
                    let used = level.used[k];
                    if used == 0 {
                        continue;
                    }
                    // One literal/coded flag per block. The header includes pair and size.
                    let sample_net = level.gross[k] - blocks as f64 - f64::from(used) * level.rank_overhead - 192.0;
                    if sample_net < 128.0 {
                        continue;
                    }
                    let global_mi = level.pooled_mi(i, j, self.bits);
                    let extra = sample_net - global_mi * (blocks * size) as f64;
                    if extra < 128.0 {
                        continue;
                    }
                    let gross = level.gross[k] * ratio / 8.0;
                    let over = 24.0 + ((full as f64 + (f64::from(used) * ratio).ceil() * level.rank_overhead) / 8.0).ceil();
                    let gain = extra / (blocks * size) as f64;
                    if best.as_ref().is_none_or(|b| gain > b.gain) {
                        best = Some(Local { i, j, size, blocks, used, gross, overhead: over, sample_net, global_mi, gain, offset: level.offset[k] });
                    }
                }
            }
        }
        best
    }
}
