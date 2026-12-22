//! BF16 low bits given high bytes, and the signed column predictor (AmaBits `hiLoContext.ts`).

use super::stats::{MIN_Z, RANS_LOSS, chi_to_z, entropy, js_round, overhead};

pub(crate) struct Winner {
    pub k: usize,
    pub mode: &'static str,
    pub active: usize,
    pub h_marginal: f64,
    pub h_conditional: f64,
    pub gain: f64,
    pub overhead: f64,
    pub z: f64,
    net: f64,
    /// `(extra gain, its z)` over conditioning on the high byte alone.
    pub extra: Option<(f64, f64)>,
}

pub(crate) struct LoResult {
    pub samples: u64,
    pub hi_only: Option<Winner>,
    pub hi_prev: Option<Winner>,
    pub hi_row: Option<Winner>,
}

struct Baseline {
    h: [f64; 7],
    active: [usize; 7],
    net: f64,
}

/// The best window of `k` top low bits for one choice of contexts.
fn evaluate(
    table: &[u32],
    counts: &[u64],
    samples: u64,
    total: u64,
    mode: &'static str,
    mut record: Option<&mut ([f64; 7], [usize; 7])>,
    baseline: Option<&Baseline>,
) -> Option<Winner> {
    let mut work = table.to_vec();
    let active: Vec<usize> = (0..counts.len()).filter(|&c| counts[c] > 0).collect();
    if active.is_empty() {
        return None;
    }
    let mut marginal = [0u32; 64];
    let mut best: Option<Winner> = None;
    for k in (1..=6).rev() {
        let size = 1 << k;
        marginal.fill(0);
        let mut bits = 0.0;
        for &c in &active {
            let hist = &work[c * 64..c * 64 + size];
            marginal.iter_mut().zip(hist).for_each(|(m, &h)| *m += h);
            bits += counts[c] as f64 * entropy(hist, counts[c]);
        }
        let h = bits / samples as f64;
        let plain = entropy(&marginal[..size], samples);
        if let Some(r) = record.as_deref_mut() {
            (r.0[k], r.1[k]) = (h, active.len());
        }
        let gain = k as f64 - h - RANS_LOSS;
        let cost = |n: u64| overhead(active.len() * size, (n * k as u64) as f64 / 8.0, (24 + 2 * active.len()) as f64, 2.0);
        if gain > 0.0 && gain * samples as f64 / 8.0 - cost(samples) >= 16.0 {
            let z = chi_to_z(2.0 * samples as f64 * (k as f64 - h) * std::f64::consts::LN_2, (active.len() * (size - 1)).max(1) as f64);
            let over = cost(total);
            let net = gain / 8.0 * total as f64 - over;
            let mut ok = z >= MIN_Z;
            let mut extra = None;
            if let (true, Some(b)) = (ok, baseline) {
                let more = b.h[k] - h;
                let df = ((active.len() as i64 - b.active[k] as i64) * (size as i64 - 1)).max(1);
                let ze = chi_to_z(2.0 * samples as f64 * more.max(0.0) * std::f64::consts::LN_2, df as f64);
                extra = Some((more, ze));
                ok = more > 0.012 && ze >= MIN_Z && net > b.net;
            }
            if ok && best.as_ref().is_none_or(|b| net > b.net) {
                best = Some(Winner { k, mode, active: active.len(), h_marginal: plain, h_conditional: h, gain, overhead: over, z, net, extra });
            }
        }
        if k > 1 {
            for &c in &active {
                for v in 0..size / 2 {
                    work[c * 64 + v] = work[c * 64 + 2 * v] + work[c * 64 + 2 * v + 1];
                }
            }
        }
    }
    best
}

fn row_counts(table: &[u32]) -> Vec<u64> {
    table.as_chunks::<64>().0.iter().map(|c| c.iter().map(|&v| u64::from(v)).sum()).collect()
}

pub(crate) struct LoContext {
    /// 7 or 8 low bits are stored per weight.
    low_bits: u32,
    hi: Vec<u32>,
    prev: Vec<u32>,
    row: Vec<u32>,
    samples: u64,
    rows: u64,
    sum: u64,
    elements: u64,
    center: f64,
}

impl LoContext {
    pub fn new(low_bits: u32) -> LoContext {
        LoContext {
            low_bits,
            hi: vec![0; 256 * 64],
            prev: vec![0; 128 * 6 * 64],
            row: vec![0; 128 * 5 * 64],
            samples: 0,
            rows: 0,
            sum: 0,
            elements: 0,
            center: 0.0,
        }
    }

    /// One row of `(high byte, low byte)` pairs.
    pub fn observe_row(&mut self, pairs: impl Iterator<Item = (u8, u8)>) {
        let (shift, mask) = if self.low_bits == 8 { (2, 0xff) } else { (1, 0x7f) };
        let (mut sum, mut len, mut previous) = (0u64, 0usize, None::<u8>);
        for (c, (s, lo)) in pairs.enumerate() {
            let top = usize::from((lo & mask) >> shift);
            let hi7 = usize::from(s & 0x7f);
            self.hi[usize::from(s) * 64 + top] += 1;
            self.samples += 1;
            if let Some(p) = previous {
                let same_sign = usize::from((s ^ p) & 0x80 == 0);
                let class = match hi7.cmp(&usize::from(p & 0x7f)) {
                    std::cmp::Ordering::Less => 0,
                    std::cmp::Ordering::Equal => 1,
                    std::cmp::Ordering::Greater => 2,
                };
                self.prev[(hi7 * 6 + same_sign * 3 + class) * 64 + top] += 1;
            }
            previous = Some(s);
            let offset = if self.rows == 0 { 0.0 } else { (sum as f64 - c as f64 * self.center) / (c + 8) as f64 };
            let context = (js_round(offset * 1.5) + 2.0).clamp(0.0, 4.0) as usize;
            self.row[(hi7 * 5 + context) * 64 + top] += 1;
            sum += hi7 as u64;
            len += 1;
        }
        self.sum += sum;
        self.elements += len as u64;
        self.center = if self.elements > 0 { self.sum as f64 / self.elements as f64 } else { 0.0 };
        self.rows += 1;
    }

    pub fn evaluate(&self, total: u64) -> Option<LoResult> {
        if self.samples < 256 {
            return None;
        }
        let mut hi7 = vec![0u32; 128 * 64];
        for (s, hist) in self.hi.as_chunks::<64>().0.iter().enumerate() {
            hi7[(s & 0x7f) * 64..(s & 0x7f) * 64 + 64].iter_mut().zip(hist).for_each(|(o, &v)| *o += v);
        }
        let mut record = ([0.0; 7], [0usize; 7]);
        let by7 = evaluate(&hi7, &row_counts(&hi7), self.samples, total, "hi7", Some(&mut record), None);
        let by8 = evaluate(&self.hi, &row_counts(&self.hi), self.samples, total, "hi8", None, None);
        let hi_only = match (by7, by8) {
            (Some(a), Some(b)) => Some(if b.net > a.net { b } else { a }),
            (a, b) => a.or(b),
        };
        let baseline = Baseline { h: record.0, active: record.1, net: hi_only.as_ref().map_or(0.0, |w| w.net) };
        let prev_counts = row_counts(&self.prev);
        let prev_samples: u64 = prev_counts.iter().sum();
        let hi_prev = (prev_samples >= 256).then(|| evaluate(&self.prev, &prev_counts, prev_samples, total, "hi+hi_prev", None, Some(&baseline))).flatten();
        let hi_row = evaluate(&self.row, &row_counts(&self.row), self.samples, total, "hi+row_ctx", None, Some(&baseline));
        (hi_only.is_some() || hi_prev.is_some() || hi_row.is_some()).then_some(LoResult { samples: self.samples, hi_only, hi_prev, hi_row })
    }
}

const PRED_BINS: usize = 16;

pub(crate) struct ColPred {
    width: usize,
    column_sum: Vec<f64>,
    previous: Vec<f32>,
    contexts: Vec<u32>,
    totals: [u64; PRED_BINS],
    global: [u32; 256],
    e0: [u32; 512],
    rows: u64,
    has_previous: bool,
    scale: f64,
    samples: u64,
    e0_samples: u64,
}

pub(crate) struct ColPredResult {
    pub active: usize,
    pub rows: u64,
    pub samples: u64,
    pub h0: f64,
    pub h_conditional: f64,
    pub gain: f64,
    pub overhead: f64,
    pub z: f64,
    pub h_e0: f64,
}

/// The value a high byte stands for.
fn hi_value(s: u8) -> f32 {
    let v = f32::from_bits(u32::from(s) << 24);
    if v.is_finite() { v } else { 0.0 }
}

impl ColPred {
    pub fn new(width: usize) -> ColPred {
        ColPred {
            width,
            column_sum: vec![0.0; width],
            previous: vec![0.0; width],
            contexts: vec![0; PRED_BINS * 256],
            totals: [0; PRED_BINS],
            global: [0; 256],
            e0: [0; 512],
            rows: 0,
            has_previous: false,
            scale: 0.0,
            samples: 0,
            e0_samples: 0,
        }
    }

    /// The next row does not follow the last one.
    pub fn reset_run(&mut self) {
        self.has_previous = false;
    }

    /// One row: the high byte of each weight and, when known, the low byte.
    pub fn observe_row(&mut self, hi: impl Fn(usize) -> u8, lo: Option<&dyn Fn(usize) -> u8>) {
        if self.rows == 0 {
            let sum = (0..self.width).fold(0.0, |a, c| a + f64::from(hi_value(hi(c)).abs()));
            let mean = sum / self.width as f64;
            self.scale = if mean == 0.0 || mean.is_nan() { 1e-4 } else { mean };
        }
        for c in 0..self.width {
            let s = hi(c);
            let v = hi_value(s);
            let prediction = if self.rows == 0 {
                0.0
            } else {
                self.column_sum[c] / (self.rows + 4) as f64 + if self.has_previous { 0.25 * f64::from(self.previous[c]) } else { 0.0 }
            };
            let angle = (prediction / self.scale * 1.5).atan();
            let bin = ((angle / std::f64::consts::PI + 0.5) * PRED_BINS as f64).floor().clamp(0.0, (PRED_BINS - 1) as f64) as usize;
            self.contexts[bin * 256 + usize::from(s)] += 1;
            self.totals[bin] += 1;
            self.global[usize::from(s)] += 1;
            self.samples += 1;
            if let Some(lo) = lo {
                self.e0[usize::from(s) * 2 + usize::from(lo(c) >> 7)] += 1;
                self.e0_samples += 1;
            }
            self.column_sum[c] += f64::from(v);
            self.previous[c] = v;
        }
        self.rows += 1;
        self.has_previous = true;
    }

    pub fn evaluate(&self, section_bytes: f64) -> Option<ColPredResult> {
        if self.samples < 2048 || self.rows < 8 {
            return None;
        }
        let h0 = entropy(&self.global, self.samples);
        let unique = self.global.iter().filter(|&&n| n > 0).count();
        let (mut bits, mut active, mut entries) = (0.0, 0usize, 0usize);
        for (hist, &count) in self.contexts.as_chunks::<256>().0.iter().zip(&self.totals) {
            if count == 0 {
                continue;
            }
            active += 1;
            entries += hist.iter().filter(|&&n| n > 0).count();
            bits += count as f64 * entropy(hist, count);
        }
        let h = bits / self.samples as f64;
        let raw = h0 - h;
        let gain = raw - RANS_LOSS;
        let base = (1 + PRED_BINS * 2 + entries * 4) as f64;
        if active < 2 || gain <= 0.025 || gain * (self.samples as f64) - base * 8.0 < 128.0 {
            return None;
        }
        let mut h_e0 = 1.0;
        if self.e0_samples > 0 {
            let mut e0_bits = 0.0;
            for pair in self.e0.as_chunks::<2>().0 {
                let total = u64::from(pair[0]) + u64::from(pair[1]);
                if total > 0 {
                    e0_bits += total as f64 * entropy(pair, total);
                }
            }
            h_e0 = e0_bits / self.e0_samples as f64;
        }
        let df = ((active - 1) * (unique - 1).max(1)).max(1);
        let z = chi_to_z(2.0 * self.samples as f64 * raw * std::f64::consts::LN_2, df as f64);
        let over = base + (section_bytes.max(1.0) / 65536.0).ceil() * 4.0;
        (z >= MIN_Z).then_some(ColPredResult { active, rows: self.rows, samples: self.samples, h0, h_conditional: h, gain, overhead: over, z, h_e0 })
    }
}
