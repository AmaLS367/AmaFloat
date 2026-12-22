//! Detectors on quantized GGUF tensors (AmaBits `analyzeGgufQuantTensor` at deep depth).

use super::inter::Sketch;
use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};

use super::finding::{Draft, Tensor, finding};
use super::patches::{KINDS, Patches};
use super::q3::Stripes;
use super::quant::{Kind, Spec};
use super::stats::fixed;
use super::stats::*;
use super::tq1;
use crate::report::Finding;

/// AmaBits reads rows in chunks of this size; vertical scale deltas restart at each.
const CHUNK: usize = 2 * 1024 * 1024;
const MAX_HASHES: usize = 65536;
const MAX_NATIVE_BLOCKS: usize = 4096;
const SCALE_LAGS: [usize; 4] = [2, 4, 8, 16];
const CODE_LAGS: [usize; 6] = [2, 4, 8, 16, 32, 64];
/// Longest run of blocks per row whose scales are compared with their neighbours.
const SCALE_ROW: usize = 4096;

/// A `u16` histogram that remembers which keys it saw, in order.
struct Sparse {
    hist: Vec<u32>,
    used: Vec<u16>,
}

impl Sparse {
    fn new() -> Sparse {
        Sparse { hist: vec![0; 65536], used: Vec::new() }
    }

    fn add(&mut self, key: u16) {
        if self.hist[usize::from(key)] == 0 {
            self.used.push(key);
        }
        self.hist[usize::from(key)] += 1;
    }

    /// `(unique, total, entropy)`.
    fn measure(&self) -> (usize, u64, f64) {
        let total: u64 = self.used.iter().map(|&k| u64::from(self.hist[usize::from(k)])).sum();
        let inv = 1.0 / total.max(1) as f64;
        let h = self.used.iter().fold(0.0, |h, &k| {
            let p = f64::from(self.hist[usize::from(k)]) * inv;
            h - p * p.log2()
        });
        (self.used.len(), total, h)
    }
}

/// Everything counted in one pass over the blocks.
struct Counts {
    offsets: Vec<u32>,
    markov: Vec<[u32; 256]>,
    markov_prev: Vec<Option<u8>>,
    markov_total: Vec<u64>,
    blocks: usize,
    fixed_zeros: Option<i32>,
    zero_blocks: u64,
    block_hashes: HashSet<u64>,
    inverse_hashes: HashSet<u64>,
    block_samples: u64,
    block_dups: u64,
    block_inverses: u64,
    row_hashes: HashSet<u64>,
    row_samples: u64,
    row_dups: u64,
    scales: Vec<u32>,
    delta_h: Sparse,
    delta_v: Sparse,
    delta_2d: Sparse,
    lag_match: [u64; 4],
    lag_total: [u64; 4],
    mirror_match: u64,
    mirror_total: u64,
    scale_row_hashes: HashSet<u64>,
    scale_row_samples: u64,
    scale_row_dups: u64,
    min_index: HashMap<u16, usize>,
    min_hist: Vec<u32>,
    mins: u64,
    pairs: u64,
    sums: [f64; 5],
    scale_min: [u32; 256],
    q2: [u32; 32 * 4],
    native_done: usize,
    code_hist: Vec<u32>,
    codes: u64,
    horizontal: (u64, u64),
    vertical: (u64, u64),
    inversion: (u64, u64),
    symmetry: (u64, u64),
    code_lag_match: [u64; 6],
    code_lag_total: [u64; 6],
    native_markov: Vec<u32>,
    native_pairs: u64,
    previous_codes: Option<[i16; 256]>,
}

/// The samples compared between tensors.
pub(crate) fn sketch(spec: &Spec, data: &[u8]) -> Sketch {
    let blocks = data.len() / spec.block_bytes;
    let block = |i: usize| &data[i * spec.block_bytes..(i + 1) * spec.block_bytes];
    let mut s = Sketch { hash: hash_pair(&data[..data.len().min(65_536)]), ..Sketch::default() };
    let scale_at = spec.field(Kind::Scale).map_or(0, |f| f.offset);
    s.scales = (0..blocks)
        .step_by((blocks / 128).max(1))
        .take(128)
        .map(|i| {
            let v = f16_to_f32(u16::from_le_bytes([block(i)[scale_at], block(i)[scale_at + 1]]));
            if v.is_finite() { v } else { 0.0 }
        })
        .collect();
    s.has_scales = blocks >= 16;
    let threshold = if spec.code_min < 0 { 0.0 } else { f64::from(spec.code_min + spec.code_max) * 0.5 };
    let mut codes = [0i16; 256];
    for i in (0..blocks).step_by((blocks / MAX_NATIVE_BLOCKS).max(1)).take(MAX_NATIVE_BLOCKS) {
        if s.values.len() >= 256 {
            break;
        }
        spec.native(block(i), &mut codes);
        for &v in codes[..spec.block_size].iter().step_by((spec.block_size / 8).max(1)) {
            if s.values.len() < 256 {
                s.values.push(f64::from(v));
                s.push_sign(f64::from(v) < threshold);
            }
        }
    }
    s
}

pub(crate) fn analyze(spec: &'static Spec, t: &Tensor, data: &[u8], shape: &[u64]) -> Vec<Finding> {
    let width = shape.last().map_or(1, |&d| d as usize);
    let height: usize = shape.iter().rev().skip(1).map(|&d| d as usize).product();
    let total_blocks = data.len() / spec.block_bytes;
    if total_blocks == 0 {
        return Vec::new();
    }
    // The row of blocks of the raw byte map.
    let row_blocks = if width.is_multiple_of(spec.block_size) { width / spec.block_size } else { (2048 / spec.block_bytes).clamp(1, total_blocks) };
    let raw_height = if width.is_multiple_of(spec.block_size) { height } else { total_blocks.div_ceil(row_blocks) };
    let row_bytes = row_blocks * spec.block_bytes;
    let total_rows = total_blocks.div_ceil(row_blocks).max(1);
    let band_rows = (CHUNK / row_bytes).max(1);

    let span = (spec.code_max - spec.code_min + 1) as usize;
    let bins = span.min(32);
    let zeros = tq1::Zeros::new();
    let q2 = spec.name == "Q2_K";
    let mut patches = (total_blocks * spec.block_size == width * height).then(|| Patches::create(spec, width, height)).flatten();
    let mut stripes = (spec.name == "Q3_K").then(Stripes::new);
    let native_stride = (total_blocks / MAX_NATIVE_BLOCKS).max(1);
    let markov_stride = if total_blocks > 65536 { 4 } else { 1 };

    let mut c = Counts {
        offsets: vec![0; spec.block_bytes * 256],
        markov: vec![[0; 256]; spec.fields.len()],
        markov_prev: vec![None; spec.fields.len()],
        markov_total: vec![0; spec.fields.len()],
        blocks: 0,
        fixed_zeros: (spec.name != "TQ1_0").then_some(-1),
        zero_blocks: 0,
        block_hashes: HashSet::new(),
        inverse_hashes: HashSet::new(),
        block_samples: 0,
        block_dups: 0,
        block_inverses: 0,
        row_hashes: HashSet::new(),
        row_samples: 0,
        row_dups: 0,
        scales: vec![0; 65536],
        delta_h: Sparse::new(),
        delta_v: Sparse::new(),
        delta_2d: Sparse::new(),
        lag_match: [0; 4],
        lag_total: [0; 4],
        mirror_match: 0,
        mirror_total: 0,
        scale_row_hashes: HashSet::new(),
        scale_row_samples: 0,
        scale_row_dups: 0,
        min_index: HashMap::new(),
        min_hist: Vec::new(),
        mins: 0,
        pairs: 0,
        sums: [0.0; 5],
        scale_min: [0; 256],
        q2: [0; 128],
        native_done: 0,
        code_hist: vec![0; span],
        codes: 0,
        horizontal: (0, 0),
        vertical: (0, 0),
        inversion: (0, 0),
        symmetry: (0, 0),
        code_lag_match: [0; 6],
        code_lag_total: [0; 6],
        native_markov: vec![0; bins * bins],
        native_pairs: 0,
        previous_codes: None,
    };

    let scale_at = spec.field(Kind::Scale).map_or(0, |f| f.offset);
    let min_at = spec.field(Kind::Min).map(|f| f.offset);
    let mut best_band = (0usize, total_rows.min(band_rows), -1f64);
    let mut inverse = vec![0u8; spec.block_bytes];
    let mut codes = [0i16; 256];
    let mut row_scales = Vec::with_capacity(SCALE_ROW);
    let mut previous_scales: Vec<u16> = Vec::with_capacity(SCALE_ROW);
    let mut scale_bytes = Vec::new();
    let mut band_scales = HashSet::new();
    let mut band_blocks = 0;

    for (row, bytes) in data[..total_blocks * spec.block_bytes].chunks(row_bytes).enumerate() {
        if row % band_rows == 0 {
            previous_scales.clear();
            band_scales.clear();
            band_blocks = 0;
        }
        if c.row_hashes.len() < MAX_HASHES {
            c.row_samples += 1;
            c.row_dups += u64::from(!c.row_hashes.insert(hash_pair(bytes)));
        }
        row_scales.clear();
        for (col, b) in bytes.chunks_exact(spec.block_bytes).enumerate() {
            let index = c.blocks;
            c.blocks += 1;
            if c.fixed_zeros != Some(-1) {
                let k = zeros.of(b);
                let first = *c.fixed_zeros.get_or_insert(k);
                if k < 0 || k != first {
                    c.fixed_zeros = Some(-1);
                }
            }

            if c.block_samples < MAX_HASHES as u64 {
                let key = hash_pair(b);
                c.block_samples += 1;
                if c.block_hashes.contains(&key) {
                    c.block_dups += 1;
                } else {
                    c.block_inverses += u64::from(c.inverse_hashes.contains(&key));
                    c.block_hashes.insert(key);
                    inverse.iter_mut().zip(b).for_each(|(o, &x)| *o = !x);
                    c.inverse_hashes.insert(hash_pair(&inverse));
                }
            }

            let payload = || spec.fields.iter().filter(|f| !matches!(f.kind, Kind::Scale | Kind::Min));
            c.zero_blocks += u64::from(payload().all(|f| b[f.offset..f.offset + f.len].iter().all(|&x| x == 0)));
            for (rel, &x) in b.iter().enumerate() {
                c.offsets[rel * 256 + usize::from(x)] += 1;
            }
            if index.is_multiple_of(markov_stride) {
                for (i, f) in spec.fields.iter().enumerate() {
                    if matches!(f.kind, Kind::Scale | Kind::Min) {
                        continue;
                    }
                    for &x in &b[f.offset..f.offset + f.len] {
                        if let Some(prev) = c.markov_prev[i] {
                            c.markov[i][usize::from(prev) * 16 + usize::from(x >> 4)] += 1;
                            c.markov_total[i] += 1;
                        }
                        c.markov_prev[i] = Some(x >> 4);
                    }
                }
            }

            let d = u16::from_le_bytes([b[scale_at], b[scale_at + 1]]);
            c.scales[usize::from(d)] += 1;
            if band_scales.len() < 4096 {
                band_scales.insert(d);
            }
            let ord = ordered_f16(d);
            if col < SCALE_ROW {
                row_scales.push(ord);
                if col > 0 {
                    c.delta_h.add(zigzag(i32::from(ord) - i32::from(row_scales[col - 1])));
                }
                if let Some(&up) = previous_scales.get(col) {
                    c.delta_v.add(zigzag(i32::from(ord) - i32::from(up)));
                    if col > 0 {
                        let guess = (i32::from(row_scales[col - 1]) + i32::from(up)) >> 1;
                        c.delta_2d.add(zigzag(i32::from(ord) - guess));
                    }
                }
                for (i, &lag) in SCALE_LAGS.iter().enumerate() {
                    if col >= lag {
                        c.lag_total[i] += 1;
                        c.lag_match[i] += u64::from(ord == row_scales[col - lag]);
                    }
                }
            }

            if let Some(at) = min_at {
                let m = u16::from_le_bytes([b[at], b[at + 1]]);
                let next = c.min_hist.len();
                let slot = *c.min_index.entry(m).or_insert(next);
                if slot == next {
                    c.min_hist.push(0);
                }
                c.min_hist[slot] += 1;
                c.mins += 1;
                let (df, mf) = (f16_to_f32(d), f16_to_f32(m));
                if df.is_finite() && mf.is_finite() {
                    c.pairs += 1;
                    for (s, v) in c.sums.iter_mut().zip([df, mf, df * df, mf * mf, df * mf]) {
                        *s += v;
                    }
                }
                c.scale_min[usize::from((d >> 10 & 15) * 16 + (m >> 10 & 15))] += 1;
                if q2 {
                    // Predict which code of a 16-weight group stands for zero.
                    for g in 0..16 {
                        let sc = b[g];
                        let zero = (mf * f64::from(sc >> 4)) / (df * f64::from(sc & 15));
                        let bin = if zero.is_finite() { js_round(zero * 10.0).clamp(0.0, 30.0) as usize } else { 31 };
                        let start = 16 + (g >> 3) * 32 + (g & 1) * 16;
                        for &x in &b[start..start + 16] {
                            c.q2[bin * 4 + usize::from(x >> (g & 6) & 3)] += 1;
                        }
                    }
                }
            }

            if let Some(s) = &mut stripes {
                s.block(b);
            }

            if c.native_done < MAX_NATIVE_BLOCKS && index.is_multiple_of(native_stride) {
                spec.native(b, &mut codes);
                c.native_done += 1;
                native_block(spec, &mut c, &codes[..spec.block_size], bins);
            }
        }

        if bytes.len() == row_bytes
            && let Some(p) = &mut patches
        {
            p.observe(spec, bytes, row);
        }
        if let Some(s) = &mut stripes {
            s.finish_row(row, bytes.len() / spec.block_bytes * spec.block_size);
        }
        let n = row_scales.len();
        if n > 0 {
            if n / 2 >= 2 {
                for i in 0..n / 2 {
                    c.mirror_total += 1;
                    c.mirror_match += u64::from(row_scales[i] == row_scales[n - 1 - i]);
                }
            }
            if c.scale_row_samples < MAX_HASHES as u64 && n >= 4 {
                scale_bytes.clear();
                scale_bytes.extend(row_scales.iter().flat_map(|v| v.to_le_bytes()));
                c.scale_row_samples += 1;
                c.scale_row_dups += u64::from(!c.scale_row_hashes.insert(hash_pair(&scale_bytes)));
            }
            // A shorter row overwrites only the front of the previous one.
            if previous_scales.len() < n {
                previous_scales.resize(n, 0);
            }
            previous_scales[..n].copy_from_slice(&row_scales);
        }
        band_blocks += bytes.len() / spec.block_bytes;
        if (row + 1) % band_rows == 0 || row + 1 == total_rows {
            let score = 1.0 - band_scales.len() as f64 / band_blocks.max(1) as f64;
            if score > best_band.2 {
                best_band = (row - row % band_rows, (row % band_rows + 1).min(512), score);
            }
        }
    }

    let scale_width = if width.is_multiple_of(spec.sub_block) { width / spec.sub_block } else { (total_blocks * spec.scales_per_block).clamp(1, 512) };
    let scale_height = if width.is_multiple_of(spec.sub_block) { height } else { (total_blocks * spec.scales_per_block).div_ceil(scale_width) };
    let view = |mode: &str, kind: &str, grid_height: usize, grid_width: usize| {
        let row = best_band.0.min(grid_height.saturating_sub(1));
        let rows = best_band.1.min(grid_height.saturating_sub(row).max(1));
        json!({ "tensorName": t.name, "ggufMode": mode, "viewMode": { "kind": kind }, "row": row, "col": 0, "region": { "row": row, "col": 0, "height": rows, "width": grid_width.min(512) } })
    };
    let targets = Targets {
        raw: view("raw", "raw_byte_value", raw_height, row_bytes),
        scales: view("scales", "exp_value", scale_height, scale_width),
        native: view("native", "native_code_value", height, width),
        raw_height,
        raw_width: row_bytes,
    };
    let found =
        Found { spec, t, total_blocks, total_rows, best_row: best_band.0, coverage_native: (c.native_done as f64 / total_blocks as f64).min(1.0), targets };
    let mut out = Vec::new();
    found.fixed_zeros(&c, &mut out);
    found.side_streams(&c, stripes.as_ref(), &mut out);
    found.fields(&c, &mut out);
    found.periodicity(&c, &mut out);
    found.scales(&c, &mut out);
    found.codes(&c, patches.as_ref(), &mut out);
    found.repetitions(&c, &mut out);
    out
}

fn native_block(spec: &Spec, c: &mut Counts, codes: &[i16], bins: usize) {
    let n = codes.len();
    let span = c.code_hist.len() as i32;
    let bin = |v: i16| ((i32::from(v - spec.code_min) * bins as i32 / span) as usize).min(bins - 1);
    for (i, &v) in codes.iter().enumerate() {
        let sv = i32::from(v - spec.code_min);
        if (0..span).contains(&sv) {
            c.code_hist[sv as usize] += 1;
        }
        c.codes += 1;
        if i > 0 {
            let prev = codes[i - 1];
            c.horizontal.1 += 1;
            c.horizontal.0 += u64::from(v == prev);
            if spec.code_min < 0 && v != 0 && prev != 0 {
                c.inversion.1 += 1;
                c.inversion.0 += u64::from(v == -prev);
            }
            c.native_markov[bin(prev) * bins + bin(v)] += 1;
            c.native_pairs += 1;
        }
        if let Some(above) = &c.previous_codes {
            c.vertical.1 += 1;
            c.vertical.0 += u64::from(v == above[i]);
        }
        if i < n / 2 {
            let other = codes[n - 1 - i];
            c.symmetry.1 += 1;
            c.symmetry.0 += u64::from(v == other || (spec.code_min < 0 && v == -other));
        }
        for (li, &lag) in CODE_LAGS.iter().enumerate() {
            if i >= lag {
                c.code_lag_total[li] += 1;
                c.code_lag_match[li] += u64::from(v == codes[i - lag]);
            }
        }
    }
    let mut above = [0i16; 256];
    above[..n].copy_from_slice(codes);
    c.previous_codes = Some(above);
}

struct Targets {
    raw: Value,
    scales: Value,
    native: Value,
    raw_height: usize,
    raw_width: usize,
}

struct Found<'a> {
    spec: &'static Spec,
    t: &'a Tensor<'a>,
    total_blocks: usize,
    total_rows: usize,
    best_row: usize,
    coverage_native: f64,
    targets: Targets,
}

fn pct(x: f64) -> String {
    format!("{}%", fixed(x * 100.0, 2))
}

/// `47.8`, or a dash with nothing to compare.
fn share1((matches, total): (u64, u64)) -> String {
    if total > 0 { fixed(100.0 * matches as f64 / total as f64, 1).to_string() } else { "—".into() }
}

/// Sum of squared shares: how often two independent draws agree.
fn chance(hist: &[u32], total: u64) -> f64 {
    hist.iter().filter(|&&n| n > 0).fold(0.0, |e, &n| {
        let p = f64::from(n) / total as f64;
        e + p * p
    })
}

/// Z score of `rate` against `expected` over `n` trials.
fn binomial_z(rate: f64, expected: f64, n: u64) -> f64 {
    (rate - expected) / (expected * (1.0 - expected) / n as f64).max(1e-9).sqrt()
}

/// The lag whose matches beat chance with the highest Z: `(lag, rate, z, trials)`.
fn best_lag(lags: &[usize], matches: &[u64], totals: &[u64], expected: f64, min_total: u64) -> Option<(usize, f64, f64, u64)> {
    let mut best: Option<(usize, f64, f64, u64)> = None;
    for ((&lag, &m), &n) in lags.iter().zip(matches).zip(totals) {
        if n < min_total {
            continue;
        }
        let rate = m as f64 / n as f64;
        let z = binomial_z(rate, expected, n);
        if z > best.map_or(0.0, |b| b.2) && rate > expected + 0.05 {
            best = Some((lag, rate, z, n));
        }
    }
    best.filter(|b| b.2 >= MIN_Z)
}

impl Found<'_> {
    fn key(&self, part: &str) -> String {
        format!("{}:{part}", self.t.name)
    }

    fn field_key(&self, field: &str) -> String {
        format!("{}:field:{field}", self.t.name)
    }

    fn push(&self, out: &mut Vec<Finding>, draft: Draft) {
        out.extend(finding(self.t, draft));
    }

    fn fixed_zeros(&self, c: &Counts, out: &mut Vec<Finding>) {
        let Some(k) = c.fixed_zeros.filter(|&k| k >= 0 && c.blocks >= 32) else { return };
        let layout = tq1::layout(k as usize, self.total_blocks);
        let baseline = 52.0 * self.total_blocks as f64;
        let log_p = layout.states.ln() - 256.0 * 3f64.ln();
        let pair_bits = layout.pair_bits;
        self.push(out, Draft {
 rounded_gross: false,
            id: self.key("tq1_fixed_zeros"),
            family: format!("gguf_tq1_fixed_zeros:{k}"),
            partition: self.field_key("qs+qh"),
            detector: "gguf_tq1_fixed_zeros",
            category: "quant_code",
            title: format!("TQ1_0 · {k} zeros per block · {pair_bits} bits per pair"),
            description: format!("All {} checked blocks have canonical packing and exactly {k} zeros. Rank their positions and store the remaining signs. All blocks verified.", c.blocks),
            location: format!("{} · Native · qs + qh", self.t.name),
            baseline,
            gross: baseline - layout.code_bytes as f64,
            overhead: 8.0,
            overhead_note: "Magic, zero count and block count. Scale bytes accounted separately.".into(),
            codec_hint: "Paired combinatorial ranks + signs".into(),
            z: (-2.0 * (c.blocks - 1) as f64 * log_p).sqrt(),
            samples: c.blocks as u64,
            coverage: c.blocks as f64 / self.total_blocks as f64,
            method: "Uniform independent trits, fixed count after first block (likelihood bound)",
            metrics: json!({ "zerosPerBlock": k, "pairBits": pair_bits, "codeBytes": layout.code_bytes, "checkedBlocks": c.blocks, "totalBlocks": self.total_blocks }),
            target: self.targets.native.clone(),
            additive: false,
        });
    }

    /// Other representations of the same bytes, and the Q3_K row contexts.
    fn side_streams(&self, c: &Counts, stripes: Option<&Stripes>, out: &mut Vec<Finding>) {
        if c.blocks < 32 {
            return;
        }
        let (spec, best_row) = (self.spec, self.best_row);
        let mut stream = |field: &str, detector: &'static str, label: &str, h: f64, bits: usize, per_block: usize, entries: usize, contexts: usize| {
            let n = (c.blocks * per_block) as f64;
            let saved = bits as f64 - h - RANS_LOSS;
            let baseline = (self.total_blocks * per_block * bits) as f64 / 8.0;
            let over = overhead(entries, baseline, 32.0, 4.0);
            if saved * n <= 8.0 * over {
                return;
            }
            self.push(
                out,
                Draft {
                    rounded_gross: false,
                    id: self.key(detector),
                    family: format!("{detector}:{}:{field}", spec.name),
                    partition: self.field_key(field),
                    detector,
                    category: if spec.name == "Q2_K" && field == "qs" { "quant_code" } else { "scale" },
                    title: format!("{} {label} · {} / {bits} bits", spec.name, fixed(h, 3)),
                    description: format!("{label} uses {} bits per symbol before coding overhead. All other fields are accounted separately.", fixed(h, 3)),
                    location: format!("{} · {field}", self.t.name),
                    baseline,
                    gross: saved * (self.total_blocks * per_block) as f64 / 8.0,
                    overhead: over,
                    overhead_note: "Frequency tables and framing".into(),
                    codec_hint: format!("{label} + rANS"),
                    z: chi_to_z(2.0 * n * (bits as f64 - h) * std::f64::consts::LN_2, (contexts * ((1usize << bits) - 1)) as f64),
                    samples: n as u64,
                    coverage: 1.0,
                    method: "G-test vs uniform codes within contexts",
                    metrics: json!({ "field": field, "contexts": contexts, "entropyBits": fx(h, 5) }),
                    target: if field == "qs" { self.targets.native.clone() } else { self.targets.raw.clone() },
                    additive: false,
                },
            );
        };
        if spec.name == "Q2_K" && c.mins > 0 {
            let h = joint(&c.q2, 32, 4, (c.blocks * 256) as u64).h_y_given_x;
            stream("qs", "gguf_q2_zero_point", "Codes conditioned on sub-block zero point", h, 2, 256, 128, 32);
        }
        if let Some(s) = stripes {
            stream("scales", "gguf_q3_scales", "Unpacked 6-bit scales", entropy(&s.scales, (c.blocks * 16) as u64), 6, 16, 64, 1);
        }
        if let (true, Some(f)) = (c.mins > 0, spec.field(Kind::Min)) {
            stream(f.name, "gguf_min_entropy", f.description, entropy(&c.min_hist, c.mins), 16, 1, c.min_hist.len(), 1);
        }

        let Some(s) = stripes.and_then(|s| s.best(self.total_blocks, self.total_rows, self.total_rows)) else { return };
        let row = if s.len >= 2 { s.start } else { best_row };
        let mut bands = if s.len >= 2 { format!(" Unusual zero-code frequency in rows {}–{}.", s.start, s.start + s.len - 1) } else { String::new() };
        if let Some(first) = s.first_start.filter(|&f| s.first_len > 0 && f != s.start) {
            bands += &format!(" Earlier band at rows {first}–{}.", first + s.first_len - 1);
        }
        let mode = s.mode;
        let (raw_height, raw_width) = (self.targets.raw_height, self.targets.raw_width);
        let mut target = self.targets.raw.clone();
        target["row"] = row.into();
        target["region"] = json!({ "row": row, "col": 0, "width": raw_width.min(512), "height": s.len.max(1).min(raw_height.saturating_sub(row)) });
        self.push(out, Draft {
 rounded_gross: false,
            id: self.key("q3_stripes"),
            family: format!("gguf_q3_stripes:{mode}"),
            partition: self.field_key("hmask+qs"),
            detector: "gguf_q3_stripes",
            category: "quant_code",
            title: format!("Q3_K · {mode} contexts · {} / 3 bits", fixed(s.entropy, 3)),
            description: format!("Each 110-byte block starts with 32 mask bytes and 64 low-code bytes. Reuniting them and using {mode} contexts reduces code entropy from {} to {} bits.{bands}", fixed(s.global, 4), fixed(s.entropy, 4)),
            location: format!("{} · Raw · row {row} · stride 110 B", self.t.name),
            baseline: (self.total_blocks * 96) as f64,
            gross: s.gross,
            overhead: s.overhead,
            overhead_note: if mode == "scale" { "Dense tables and framing" } else { "Row selectors (packed or rANS), dense tables and framing" }.into(),
            codec_hint: "Conditional rANS on unpacked Q3_K codes".into(),
            z: chi_to_z(2.0 * s.samples as f64 * (3.0 - s.entropy) * std::f64::consts::LN_2, (s.contexts * 7) as f64),
            samples: s.samples,
            coverage: 1.0,
            method: "Approximate G-test vs uniform codes within contexts",
            metrics: json!({ "mode": mode, "strideBytes": 110, "maskBytes": 32, "contexts": s.contexts, "globalEntropy": fx(s.global, 6), "conditionalEntropy": fx(s.entropy, 6), "rowSelectorBytes": s.selector_bytes, "firstBandStart": s.first_start, "firstBandRows": s.first_len, "bandStart": s.start, "bandRows": s.len }),
            target,
            additive: false,
        });
    }

    /// Byte entropy, order-1 dependency and bit planes of each packed field.
    fn fields(&self, c: &Counts, out: &mut Vec<Finding>) {
        let spec = self.spec;
        for (i, f) in spec.fields.iter().enumerate() {
            if matches!(f.kind, Kind::Scale | Kind::Min) {
                continue;
            }
            let mut hist = [0u32; 256];
            for rel in f.offset..f.offset + f.len {
                for (h, &v) in hist.iter_mut().zip(&c.offsets[rel * 256..(rel + 1) * 256]) {
                    *h += v;
                }
            }
            let n: u64 = hist.iter().map(|&v| u64::from(v)).sum();
            if n < 64 {
                continue;
            }
            let h = entropy(&hist, n);
            let unique = hist.iter().filter(|&&v| v > 0).count();
            let bytes = (self.total_blocks * f.len) as f64;
            let saved = 8.0 - h - RANS_LOSS;
            let location = format!("{} · Raw · field {}", self.t.name, f.name);
            let span = format!("{location} (+{}..+{} B)", f.offset, f.offset + f.len - 1);
            if saved > 0.03 {
                let df = (f.alphabet - 1).clamp(1, 255) as f64;
                self.push(
                    out,
                    Draft {
                        rounded_gross: false,
                        id: self.field_key(f.name),
                        family: format!("gguf_field:{}:{}", spec.name, f.name),
                        partition: self.field_key(f.name),
                        detector: "gguf_field",
                        category: match f.kind {
                            Kind::SubScales => "scale",
                            Kind::HighMask => "bit_plane",
                            _ => "quant_code",
                        },
                        title: format!("{} {} byte entropy {} / 8 bits", spec.name, f.name, fixed(h, 3)),
                        description: format!(
                            "{}. Only {unique}/256 byte values appear in {}, leaving {} bits/byte recoverable via lossless entropy coding.",
                            f.description,
                            f.name,
                            fixed(saved, 3)
                        ),
                        location: span,
                        baseline: bytes,
                        gross: saved / 8.0 * bytes,
                        overhead: overhead(unique, bytes, 24.0, 2.0),
                        overhead_note: format!("{unique}-symbol table + 4 B/64KB framing"),
                        codec_hint: if f.alphabet < 256 || (spec.name == "TQ2_0" && f.name == "qs") {
                            format!("Base-{} / rANS", f.alphabet)
                        } else {
                            "Columnar rANS".into()
                        },
                        z: chi_to_z(2.0 * n as f64 * (8.0 - h).max(0.0) * std::f64::consts::LN_2, df),
                        samples: n,
                        coverage: 1.0,
                        method: "G-test vs Uniform(256)",
                        metrics: json!({ "field": f.name, "entropyBits": fx(h, 4), "uniqueValues": unique, "savedBitsPerByte": fx(saved, 4) }),
                        target: self.targets.raw.clone(),
                        additive: false,
                    },
                );
            }
            if c.markov_total[i] > 512 {
                let mi = joint(&c.markov[i], 16, 16, c.markov_total[i]).mi;
                if mi > 0.04 {
                    self.push(
                        out,
                        Draft {
 rounded_gross: false,
                            id: self.key(&format!("markov:{}", f.name)),
                            family: format!("gguf_markov:{}:{}", spec.name, f.name),
                            partition: self.field_key(f.name),
                            detector: "gguf_markov",
                            category: "spatial",
                            title: format!("{} {} local Markov dependency", spec.name, f.name),
                            description: format!("Adjacent bytes inside {} share I={} bits of conditional predictability (high-nibble order-1 Markov), indicating local LZ / context-coding potential.", f.name, fixed(mi, 3)),
                            location: location.clone(),
                            baseline: bytes,
                            gross: (mi - RANS_LOSS).max(0.0) / 8.0 * bytes,
                            overhead: overhead(64, bytes, 64.0, 2.0),
                            overhead_note: "Order-1 context model + framing".into(),
                            codec_hint: "Order-1 rANS / LZ".into(),
                            z: chi_to_z(2.0 * c.markov_total[i] as f64 * mi * std::f64::consts::LN_2, 225.0),
                            samples: c.markov_total[i],
                            coverage: 1.0,
                            method: "G-test order-1 MI (df=225)",
                            metrics: json!({ "miBits": fx(mi, 4) }),
                        target: self.targets.raw.clone(),
                            additive: true,
                        },
                    );
                }
            }
            self.bit_planes(f, bytes, n, &hist, out);
        }
    }

    fn bit_planes(&self, f: &super::quant::Field, bytes: f64, n: u64, hist: &[u32; 256], out: &mut Vec<Finding>) {
        if n < 256 {
            return;
        }
        let (mut ones, mut both) = ([0u64; 8], [0u64; 64]);
        for (b, &v) in hist.iter().enumerate() {
            for i in (0..8).filter(|i| b >> i & 1 == 1) {
                ones[i] += u64::from(v);
                for j in (i + 1..8).filter(|j| b >> j & 1 == 1) {
                    both[i * 8 + j] += u64::from(v);
                }
            }
        }
        let total = n as f64;
        let (mut saved, mut deviation, mut biased, mut pair) = (0.0, 0.0, None, None::<(usize, usize, f64)>);
        for i in 0..8 {
            let p = ones[i] as f64 / total;
            let plane = (1.0 - binary_entropy(p) - RANS_LOSS).max(0.0);
            if plane > 0.03 {
                if (p - 0.5).abs() > deviation {
                    deviation = (p - 0.5).abs();
                    let q = p.clamp(1e-9, 1.0 - 1e-9);
                    biased = Some((i, p, 2.0 * total * (q * (q / 0.5).ln() + (1.0 - q) * ((1.0 - q) / 0.5).ln())));
                }
                saved += plane;
            }
            for j in i + 1..8 {
                let c11 = both[i * 8 + j];
                let (pi, pj) = (ones[i] as f64 / total, ones[j] as f64 / total);
                let cells = [
                    (c11 as f64 / total, pi, pj),
                    ((ones[i] - c11) as f64 / total, pi, 1.0 - pj),
                    ((ones[j] - c11) as f64 / total, 1.0 - pi, pj),
                    ((n + c11 - ones[i] - ones[j]) as f64 / total, 1.0 - pi, 1.0 - pj),
                ];
                let mi = cells.iter().filter(|c| c.0 > 1e-12 && c.1 > 1e-12 && c.2 > 1e-12).fold(0.0, |mi, &(xy, x, y)| mi + xy * (xy / (x * y)).log2());
                if mi > pair.map_or(0.0, |p| p.2) {
                    pair = Some((i, j, mi));
                }
            }
        }
        let (spec, field) = (self.spec.name, f.name);
        let view = |bit: usize| {
            let mut target = self.targets.raw.clone();
            target["viewMode"] = json!({ "kind": "raw_byte_bit", "index": bit });
            target
        };
        if let Some((bit, ratio, g)) = biased.filter(|_| saved > 0.08) {
            self.push(
                out,
                Draft {
                    rounded_gross: false,
                    id: self.key(&format!("bp_bias:{field}")),
                    family: format!("gguf_bp_bias:{spec}:{field}"),
                    partition: self.field_key(field),
                    detector: "gguf_bp_bias",
                    category: "bit_plane",
                    title: format!("{spec} {field} biased bit planes (B{bit}={}%)", fixed(ratio * 100.0, 1)),
                    description: format!(
                        "Bit plane B{bit} in {field} deviates strongly from 50/50 ({}% ones), yielding compressible per-plane entropy across the field.",
                        fixed(ratio * 100.0, 1)
                    ),
                    location: format!("{} · Raw · field {field} (+{} B)", self.t.name, f.offset),
                    baseline: bytes,
                    gross: saved / 8.0 * bytes,
                    overhead: overhead(2, bytes, 24.0, 2.0),
                    overhead_note: "Bit-plane coder table + framing".into(),
                    codec_hint: "Bit-plane rANS / RLE".into(),
                    z: chi_to_z(g, 1.0),
                    samples: n,
                    coverage: 1.0,
                    method: "G-test vs p=0.5",
                    metrics: json!({ "bit": format!("B{bit}"), "onesPct": pct(ratio), "savedBitsPerByte": fx(saved, 3) }),
                    target: view(bit),
                    additive: false,
                },
            );
        }
        if let Some((i, j, mi)) = pair.filter(|p| p.2 > 0.03) {
            self.push(
                out,
                Draft {
 rounded_gross: false,
                    id: self.key(&format!("bp_mi:{field}:B{i}_B{j}")),
                    family: format!("gguf_bp_mi:{spec}:{field}:B{i}_B{j}"),
                    partition: self.field_key(field),
                    detector: "gguf_bp_mi",
                    category: "bit_plane",
                    title: format!("{spec} {field} coupled bits B{i} ↔ B{j}"),
                    description: format!("Bits B{i} and B{j} in {field} share mutual information I={} bits/byte, enabling joint 2-bit / XOR residual coding beyond independent planes.", fixed(mi, 3)),
                    location: format!("{} · Raw · {field} (B{i} vs B{j})", self.t.name),
                    baseline: bytes,
                    gross: (mi - RANS_LOSS).max(0.0) / 8.0 * bytes,
                    overhead: overhead(4, bytes, 28.0, 2.0),
                    overhead_note: "2-bit joint model + framing".into(),
                    codec_hint: "XOR / Joint 2-bit rANS".into(),
                    z: chi_to_z(2.0 * total * mi * std::f64::consts::LN_2, 1.0),
                    samples: n,
                    coverage: 1.0,
                    method: "G-test mutual information (df=1)",
                    metrics: json!({ "pair": format!("B{i}↔B{j}"), "miBits": fx(mi, 4) }),
                    target: view(i),
                    additive: false,
                },
            );
        }
    }

    /// Entropy lost by interleaving the fields of a block.
    fn periodicity(&self, c: &Counts, out: &mut Vec<Finding>) {
        let spec = self.spec;
        let total = (c.blocks * spec.block_bytes) as u64;
        if total < (spec.block_bytes * 32) as u64 {
            return;
        }
        let mut combined = [0u32; 256];
        let mut split = 0.0;
        for column in c.offsets.as_chunks::<256>().0 {
            for (h, &v) in combined.iter_mut().zip(column) {
                *h += v;
            }
            let n: u64 = column.iter().map(|&v| u64::from(v)).sum();
            if n > 0 {
                split += n as f64 / total as f64 * entropy(column, n);
            }
        }
        let interleaved = entropy(&combined, total);
        let gain = interleaved - split;
        if gain <= 0.04 {
            return;
        }
        let raw = (self.total_blocks * spec.block_bytes) as f64;
        let stride = spec.block_bytes;
        self.push(
            out,
            Draft {
 rounded_gross: false,
                id: self.key("soa_stride"),
                family: format!("gguf_soa:{}", spec.name),
                partition: self.key("all"),
                detector: "gguf_soa",
                category: "periodicity",
                title: format!("{} block-stride {stride} B SoA split gain", spec.name),
                description: format!("Interleaved {stride}-byte blocks hide field periodicity: conditioning on offset mod {stride} drops entropy from {} to {} bits/byte (+{} bits/byte).", fixed(interleaved, 3), fixed(split, 3), fixed(gain, 3)),
                location: format!("{} · Raw · stride {stride} B", self.t.name),
                baseline: raw,
                gross: (gain - RANS_LOSS).max(0.0) / 8.0 * raw,
                overhead: 32.0 + (spec.fields.len() * 16) as f64 + (raw / 65536.0).ceil() * 4.0,
                overhead_note: "SoA stream headers + framing".into(),
                codec_hint: "De-interleave (SoA) + rANS".into(),
                z: chi_to_z(2.0 * total as f64 * gain * std::f64::consts::LN_2, (stride - 1).min(255) as f64),
                samples: total,
                coverage: 1.0,
                method: "G-test offset conditioning",
                metrics: json!({ "strideBytes": stride, "hInterleaved": fx(interleaved, 4), "hSoA": fx(split, 4), "gainBits": fx(gain, 4) }),
                target: self.targets.raw.clone(),
                additive: false,
            },
        );
    }

    /// The F16 block scale: values, neighbour deltas, symmetry, repeats and dead bits.
    fn scales(&self, c: &Counts, out: &mut Vec<Finding>) {
        let n = c.blocks as u64;
        let spec = self.spec;
        let Some(field) = spec.field(Kind::Scale).filter(|_| n >= 32) else { return };
        let h = entropy(&c.scales, n);
        let unique = c.scales.iter().filter(|&&v| v > 0).count();
        let baseline = (self.total_blocks * 2) as f64;
        let name = field.name;
        let draft = |id: &str, family: &str, detector: &'static str, category: &'static str| Draft {
            id: self.key(id),
            family: format!("{family}:{}:{name}", spec.name),
            partition: self.field_key(name),
            detector,
            category,

            baseline,
            coverage: 1.0,
            target: self.targets.scales.clone(),
            ..Draft::default()
        };
        let framing = (baseline / 65536.0).ceil() * 4.0;

        let saved = 16.0 - h - RANS_LOSS;
        if saved > 0.2 {
            self.push(
                out,
                Draft {
                    title: format!("{} {name} F16 scale entropy {} / 16 bits", spec.name, fixed(h, 2)),
                    description: format!(
                        "Only {unique} unique F16 scale values observed across {} blocks ({} bits/scale recoverable with a compact dictionary).",
                        commas(n),
                        fixed(saved, 2)
                    ),
                    location: format!("{} · Scales · {name} (per {} weights)", self.t.name, spec.block_size),
                    gross: saved / 16.0 * baseline,
                    overhead: overhead(unique, baseline, 32.0, 3.0),
                    overhead_note: format!("{unique}-entry F16 codebook + framing"),
                    codec_hint: "Dictionary / rANS".into(),
                    z: chi_to_z(2.0 * n as f64 * (16.0 - h) * std::f64::consts::LN_2, unique.clamp(1, 255) as f64),
                    samples: n,
                    method: "G-test vs Uniform(2^16)",
                    metrics: json!({ "entropyBits": fx(h, 3), "uniqueScales": unique, "savedBitsPerScale": fx(saved, 3) }),
                    ..draft("scale_d_entropy", "gguf_scale", "gguf_scale", "scale")
                },
            );
        }

        let (mut best_1d, mut gains) = (0.0f64, [0.0f64; 2]);
        let deltas = [
            (
                &c.delta_h,
                "scale_delta_h",
                "gguf_scale_delta_h",
                "horizontal scale delta",
                28.0,
                ("Delta residual table + framing", "Horiz. Δ + rANS", "G-test Δ vs order-0", "horizontal Δ", "hDeltaH"),
            ),
            (
                &c.delta_v,
                "scale_delta_v",
                "gguf_scale_delta_v",
                "vertical scale delta",
                28.0,
                ("Vertical Δ residual table + framing", "Vert. Δ + rANS", "G-test Δ vs order-0", "vertical Δ", "hDeltaV"),
            ),
            (
                &c.delta_2d,
                "scale_delta_2d",
                "gguf_scale_delta_2d",
                "2D AVG scale predictor",
                32.0,
                ("2D residual table + framing", "2D AVG Δ + rANS", "G-test 2D Δ vs order-0", "2D AVG Δ", "hDelta2D"),
            ),
        ];
        for (i, (delta, id, detector, label, header, (note, hint, method, place, metric))) in deltas.into_iter().enumerate() {
            let (keys, total, hd) = delta.measure();
            if total < 32 {
                continue;
            }
            let gain = h - hd - RANS_LOSS;
            if i < 2 {
                gains[i] = gain;
                best_1d = best_1d.max(gain);
            }
            if gain <= 0.08 || (i == 2 && gain < gains[0].max(gains[1]) + 0.05) {
                continue;
            }
            self.push(
                out,
                Draft {
                    title: format!("{} {label} −{} bits/scale", spec.name, fixed(gain, 2)),
                    description: match i {
                    0 => format!("Adjacent horizontal F16 scales (ordered uint16 diff) drop entropy from {} to {} bits/scale, confirming smooth row-wise scale structure.", fixed(h, 2), fixed(hd, 2)),
                    1 => format!("Vertically adjacent F16 scales drop entropy from {} to {} bits/scale.", fixed(h, 2), fixed(hd, 2)),
                    _ => format!("2D average predictor (left+up)/2 drops F16 scale entropy from {} to {} bits/scale, beating both 1D H ({}) and V ({}).", fixed(h, 2), fixed(hd, 2), fixed(gains[0], 2), fixed(gains[1], 2)),
                },
                location: format!("{} · Scales · {place}{name}", self.t.name),
                    gross: gain / 16.0 * baseline,
                    overhead: overhead(keys.min(512), baseline, header, 2.0),
                    overhead_note: note.into(),
                codec_hint: hint.into(),
                    z: chi_to_z(2.0 * total as f64 * (h - hd) * std::f64::consts::LN_2, keys.clamp(1, 255) as f64),
                    samples: total,
                    method,
                metrics: json!({ "hOrder0": fx(h, 3), metric: fx(hd, 3), "gainBits": fx(gain, 3) }),
                    additive: true,
                    ..draft(id, detector, detector, "spatial")
                },
            );
        }

        let expected = chance(&c.scales, n);
        let flag = 32.0 + framing;
        if c.mirror_total >= 64 {
            let rate = c.mirror_match as f64 / c.mirror_total as f64;
            let z = binomial_z(rate, expected, c.mirror_total);
            if z >= MIN_Z && rate > expected + 0.03 {
                let gain = ((rate - expected) * (h - 1.0).max(0.0) - RANS_LOSS).max(0.0);
                let mut d = draft("scale_mirror_sym", "gguf_scale_mirror", "gguf_scale_mirror_sym", "symmetry");
                d.family = format!("gguf_scale_mirror:{}", spec.name);
                self.push(
                    out,
                    Draft {
                        title: format!("{} scale row mirror symmetry ({}%)", spec.name, fixed(rate * 100.0, 1)),
                        description: format!(
                            "Horizontally mirrored F16 scale pairs agree {}% of the time (vs {}% chance).",
                            fixed(rate * 100.0, 1),
                            fixed(expected * 100.0, 1)
                        ),
                        location: format!("{} · Scales · horizontal mirror", self.t.name),
                        gross: gain / 16.0 * baseline * 0.5,
                        overhead: flag,
                        overhead_note: "Mirror flag + residual framing".into(),
                        codec_hint: "Mirror-delta scale coding".into(),
                        z,
                        samples: c.mirror_total,
                        method: "Binomial Z-test vs indep.",
                        metrics: json!({ "mirrorPct": pct(rate), "expectedPct": pct(expected) }),
                        additive: true,
                        ..d
                    },
                );
            }
        }

        if c.scale_row_samples >= 8 && c.scale_row_dups > 0 {
            let share = c.scale_row_dups as f64 / c.scale_row_samples as f64;
            if share >= 0.01 {
                let mut d = draft("scale_dup_rows", "gguf_scale_dup_rows", "gguf_scale_dup_rows", "repetition");
                d.family = format!("gguf_scale_dup_rows:{}", spec.name);
                self.push(
                    out,
                    Draft {
                        title: format!("{} {}% duplicate scale rows", spec.name, fixed(share * 100.0, 1)),
                        description: format!("{} of {} rows share an identical F16 scale sequence.", c.scale_row_dups, c.scale_row_samples),
                        location: format!("{} · Scales · repeated rows", self.t.name),
                        gross: baseline * share,
                        overhead: js_round(self.total_rows as f64 * share) * 4.0 + 32.0,
                        overhead_note: "Scale-row dictionary indices".into(),
                        codec_hint: "Scale-row deduplication".into(),
                        z: (c.scale_row_dups as f64 * 16.0).sqrt(),
                        samples: c.scale_row_samples,
                        method: "Exact 64-bit scale-row hash",
                        metrics: json!({ "dupScaleRows": c.scale_row_dups, "sampledRows": c.scale_row_samples, "dupPct": pct(share) }),
                        ..d
                    },
                );
            }
        }

        if let Some((lag, rate, z, trials)) = best_lag(&SCALE_LAGS, &c.lag_match, &c.lag_total, expected, 64) {
            let gain = ((rate - expected) * (h - 1.0).max(0.0) - RANS_LOSS).max(0.0);
            let mut d = draft(&format!("scale_period_{lag}"), "gguf_scale_period", "gguf_scale_period", "periodicity");
            d.family = format!("gguf_scale_period:{}:{lag}", spec.name);
            self.push(
                out,
                Draft {
                    title: format!("{} scale periodicity lag={lag} ({}% match)", spec.name, fixed(rate * 100.0, 1)),
                    description: format!(
                        "F16 scales repeat at lag {lag} blocks far above chance ({}% vs {}% expected).",
                        fixed(rate * 100.0, 1),
                        fixed(expected * 100.0, 1)
                    ),
                    location: format!("{} · Scales · period {lag} blocks", self.t.name),
                    gross: gain / 16.0 * baseline,
                    overhead: flag,
                    overhead_note: "Lag-match flag + framing".into(),
                    codec_hint: "Periodic LZ / match flag".into(),
                    z,
                    samples: trials,
                    method: "Binomial Z-test vs indep.",
                    metrics: json!({ "lag": lag, "matchPct": pct(rate), "expectedPct": pct(expected) }),
                    additive: true,
                    ..d
                },
            );
        }

        if let (Some(min), true) = (spec.field(Kind::Min), c.pairs >= 32) {
            let pairs = c.pairs as f64;
            let (mean_d, mean_m) = (c.sums[0] / pairs, c.sums[1] / pairs);
            let var_d = (c.sums[2] / pairs - mean_d * mean_d).max(0.0);
            let var_m = (c.sums[3] / pairs - mean_m * mean_m).max(0.0);
            let denom = (var_d * var_m).sqrt();
            let r = if denom > 1e-12 { (c.sums[4] / pairs - mean_d * mean_m) / denom } else { 0.0 };
            let mi = joint(&c.scale_min, 16, 16, c.mins).mi;
            if mi > 0.1 {
                let mut d = draft("scale_min_coupling", "gguf_scale_min", "gguf_scale_min", "scale");
                d.family = format!("gguf_scale_min:{}", spec.name);
                d.partition = self.field_key(min.name);
                self.push(
                    out,
                    Draft {
                        title: format!("{} {name} ↔ {} coupling (r={})", spec.name, min.name, fixed(r, 2)),
                        description: format!("Super-block scale and minimum share I={} bits of mutual information (Pearson r={}), allowing conditional encoding of {} given {name}.", fixed(mi, 2), fixed(r, 3), min.name),
                    location: format!("{} · Scales · {name} ↔ {}", self.t.name, min.name),
                        gross: (mi - RANS_LOSS).max(0.0) / 16.0 * baseline,
                        overhead: overhead(32, baseline, 32.0, 2.0),
                        overhead_note: "Conditional table + framing".into(),
                        codec_hint: "Conditional rANS".into(),
                        z: chi_to_z(2.0 * c.mins as f64 * mi * std::f64::consts::LN_2, 64.0),
                        samples: c.mins,
                        method: "G-test MI (d ↔ min)",
                        metrics: json!({ "pearsonR": fx(r, 4), "miBits": fx(mi, 4) }),
                        additive: true,
                        ..d
                    },
                );
            }
        }

        let dead = (0..16)
            .filter(|bit| {
                let ones: u64 = c.scales.iter().enumerate().filter(|(v, _)| v >> bit & 1 == 1).map(|(_, &k)| u64::from(k)).sum();
                binary_entropy(ones as f64 / n as f64) < 0.05
            })
            .count();
        if dead >= 2 {
            let mut d = draft("scale_dead_bits", "gguf_scale_dead", "gguf_scale_dead", "bit_plane");
            d.family = format!("gguf_scale_dead:{}", spec.name);
            self.push(
                out,
                Draft {
                    title: format!("{} {dead} near-constant F16 scale bits", spec.name),
                    description: format!(
                        "{dead} of 16 bits in {name} (e.g. sign/exponent MSBs) have near-zero entropy (<0.05 bits), allowing fixed bit-mask stripping."
                    ),
                    location: format!("{} · Scales · {name} bit planes", self.t.name),
                    gross: (dead as f64 * 0.95 - RANS_LOSS).max(0.0) / 16.0 * baseline,
                    overhead: 24.0 + framing,
                    overhead_note: "Bit-mask header + framing".into(),
                    codec_hint: "Bit-mask stripping".into(),
                    z: (n as f64 * dead as f64 * 0.5).sqrt(),
                    samples: n,
                    method: "Bit-plane entropy test",
                    metrics: json!({ "deadBits": dead }),
                    ..d
                },
            );
        }
    }

    /// Native integer codes: patches, skew, neighbours, signs, symmetry and stride.
    fn codes(&self, c: &Counts, patches: Option<&Patches>, out: &mut Vec<Finding>) {
        let spec = self.spec;
        let code_fields: Vec<_> = spec.fields.iter().filter(|f| matches!(f.kind, Kind::Codes | Kind::CodesHi | Kind::HighMask)).collect();
        let partition = self.field_key(&code_fields.iter().map(|f| f.name).collect::<Vec<_>>().join("+"));
        let bytes = (self.total_blocks * code_fields.iter().map(|f| f.len).sum::<usize>()) as f64;
        let weights = (self.total_blocks * spec.block_size) as f64;
        let draft = |id: &str, family: String, detector: &'static str, category: &'static str| Draft {
            id: self.key(id),
            family,
            partition: partition.clone(),
            detector,
            category,

            baseline: bytes,
            coverage: self.coverage_native,
            target: self.targets.native.clone(),
            ..Draft::default()
        };

        for grid in patches.iter().flat_map(|p| p.grids.iter()) {
            let (width, height, tiles) = (grid.width, grid.height, grid.tiles);
            for (i, s) in grid.streams.iter().enumerate() {
                // One stream per mode and shape with an eight-byte header.
                let net_bits = s.bits.div_euclid(8) * 8 - 64;
                if net_bits < 128 {
                    continue;
                }
                let kind = KINDS[i];
                let samples = tiles * (width * height) as u64;
                let mut metrics = json!({ "width": width, "height": height, "tiles": tiles, "count": s.count, "matches": s.matches });
                let detail = match kind {
                    "repeat" => {
                        let (row, col) = (s.value as usize / grid.cols * height, s.value as usize % grid.cols * width);
                        (metrics["sourceRow"], metrics["sourceCol"]) = (row.into(), col.into());
                        format!("Exact copy of ({row}, {col})")
                    }
                    "rectangle" => {
                        let code = s.value + i64::from(spec.code_min);
                        metrics["dominantCode"] = code.into();
                        format!("{}/{} codes equal {code}", s.matches, width * height)
                    }
                    _ => {
                        metrics["shift"] = s.value.into();
                        format!("{} matches to the preceding row at horizontal shift {}", s.matches, s.value)
                    }
                };
                let detector = ["gguf_patch_rectangle", "gguf_patch_vertical", "gguf_patch_diagonal", "gguf_patch_repeat"][i];
                let mut target = self.targets.native.clone();
                target["row"] = s.row.into();
                target["col"] = s.col.into();
                target["region"] = json!({ "row": s.row, "col": s.col, "width": width, "height": height });
                self.push(
                    out,
                    Draft {
                        title: format!("{} · {} {kind} patches · {height}×{width}", spec.name, s.count),
                        description: format!(
                            "{detail} at ({}, {}). Savings cover only verified patches versus literal codes. Scales remain separate.",
                            s.row, s.col
                        ),
                        location: format!("{} · Native · ({}, {})", self.t.name, s.row, s.col),
                        gross: (s.bits.div_euclid(8)) as f64,
                        overhead: 8.0,
                        overhead_note: "Stream header. Addresses, selectors and exception payloads already deducted.".into(),
                        codec_hint: if kind == "repeat" { "Exact tile references" } else { "Sparse tile predictors + ranked exceptions" }.into(),
                        z: (net_bits as f64 * std::f64::consts::LN_2).sqrt(),
                        samples,
                        coverage: samples as f64 / weights,
                        method: "Conservative prefix-code bound under independent uniform native codes",
                        metrics,
                        target,
                        ..draft(
                            &format!("patch_{kind}_{width}"),
                            format!("gguf_patch_{kind}:{}:{width}", spec.name),
                            detector,
                            if kind == "repeat" { "repetition" } else { "spatial" },
                        )
                    },
                );
            }
        }

        if c.codes < 256 {
            return;
        }
        let span = c.code_hist.len();
        let h = entropy(&c.code_hist, c.codes);
        let max = if spec.ternary { 3f64.log2() } else { spec.code_bits as f64 };
        let flag = 32.0 + (bytes / 65536.0).ceil() * 4.0;

        let saved = (max - h - RANS_LOSS).max(0.0);
        if saved > 0.03 {
            self.push(
                out,
                Draft {
                    title: format!("{} skewed code distribution ({} / {} bits)", spec.name, fixed(h, 3), fixed(max, 3)),
                    description: format!(
                        "Native quantized codes carry {} fewer bits/weight than the uniform {} alphabet.",
                        fixed(saved, 3),
                        if spec.ternary { "ternary".into() } else { format!("{}-bit", spec.code_bits) }
                    ),
                    location: format!("{} · Native · {} codes", self.t.name, spec.name),
                    gross: saved / 8.0 * weights,
                    overhead: overhead(span, bytes, 24.0, 2.0),
                    overhead_note: "Code frequency table + framing".into(),
                    codec_hint: "Entropy-coded weights".into(),
                    z: chi_to_z(2.0 * c.codes as f64 * (max - h) * std::f64::consts::LN_2, (span - 1).max(1) as f64),
                    samples: c.codes,
                    method: "G-test vs Uniform alphabet",
                    metrics: json!({ "hCode": fx(h, 4), "maxEntropy": fx(max, 4) }),
                    ..draft("native_skew", format!("gguf_native_skew:{}", spec.name), "gguf_native_skew", "quant_code")
                },
            );
        }

        let bins = span.min(32);
        if c.native_pairs >= 256 {
            let mi = joint(&c.native_markov, bins, bins, c.native_pairs).mi;
            if mi > 0.04 {
                self.push(out, Draft {
                    title: format!("{} native code spatial correlation (I={} bits)", spec.name, fixed(mi, 3)),
                    description: format!("Adjacent native codes share I={} bits (horiz match {}%, vert {}%).", fixed(mi, 3), share1(c.horizontal), share1(c.vertical)),
                    location: format!("{} · Native · adjacent codes", self.t.name),
                    gross: (mi - RANS_LOSS).max(0.0) / 8.0 * weights,
                    overhead: overhead(bins * bins, bytes, 32.0, 2.0),
                    overhead_note: "Markov model + framing".into(),
                    codec_hint: "Order-1 Markov rANS".into(),
                    z: chi_to_z(2.0 * c.native_pairs as f64 * mi * std::f64::consts::LN_2, ((bins - 1) * (bins - 1)).max(1) as f64),
                    samples: c.native_pairs,
                    method: "G-test native code MI",
                    metrics: json!({ "miBits": fx(mi, 4), "horizMatchPct": format!("{}%", share1(c.horizontal)), "vertMatchPct": format!("{}%", share1(c.vertical)) }),
                    additive: true,
                    ..draft("native_spatial", format!("gguf_native_spatial:{}", spec.name), "gguf_native_spatial", "spatial")
                });
            }
        }

        let (flips, pairs) = c.inversion;
        if pairs >= 256 {
            let rate = flips as f64 / pairs as f64;
            let z = (rate - 0.5) / (0.25 / pairs as f64).sqrt();
            if z >= MIN_Z && rate > 0.58 {
                self.push(
                    out,
                    Draft {
                        title: format!("{} sign alternation ({}% inversions)", spec.name, fixed(rate * 100.0, 1)),
                        description: format!(
                            "Adjacent non-zero native codes invert sign {}% of the time (vs 50% expected), enabling differential sign prediction.",
                            fixed(rate * 100.0, 1)
                        ),
                        location: format!("{} · Native · adjacent code signs", self.t.name),
                        gross: (1.0 - binary_entropy(rate) - RANS_LOSS).max(0.0) / 8.0 * weights,
                        overhead: flag,
                        overhead_note: "Sign predictor header + framing".into(),
                        codec_hint: "XOR-alternating sign coding".into(),
                        z,
                        samples: pairs,
                        method: "Binomial Z-test vs 50%",
                        metrics: json!({ "inversionPct": pct(rate) }),
                        additive: true,
                        ..draft("native_inversion", format!("gguf_native_inversion:{}", spec.name), "gguf_native_inversion", "inversion")
                    },
                );
            }
        }

        let (matches, pairs) = c.symmetry;
        if pairs >= 256 {
            let mut expected = chance(&c.code_hist, c.codes);
            if spec.code_min < 0 {
                expected = (expected * 1.85).min(0.95);
            }
            let rate = matches as f64 / pairs as f64;
            let z = binomial_z(rate, expected, pairs);
            if z >= MIN_Z && rate > expected + 0.06 {
                self.push(
                    out,
                    Draft {
                        title: format!("{} intra-block mirror symmetry ({}%)", spec.name, fixed(rate * 100.0, 1)),
                        description: format!(
                            "Paired elements (i, {}-i) inside quantized blocks match or negate {}% of the time (vs {}% chance).",
                            spec.block_size - 1,
                            fixed(rate * 100.0, 1),
                            fixed(expected * 100.0, 1)
                        ),
                        location: format!("{} · Native · symmetric pairs", self.t.name),
                        gross: ((rate - expected) * h * 0.6 - RANS_LOSS).max(0.0) / 8.0 * weights,
                        overhead: flag,
                        overhead_note: "Symmetry residual model".into(),
                        codec_hint: "Mirror-delta coding".into(),
                        z,
                        samples: pairs,
                        method: "Binomial Z-test vs indep.",
                        metrics: json!({ "mirrorPct": pct(rate), "expectedPct": pct(expected) }),
                        additive: true,
                        ..draft("block_symmetry", format!("gguf_block_sym:{}", spec.name), "gguf_block_sym", "symmetry")
                    },
                );
            }
        }

        let expected = chance(&c.code_hist, c.codes);
        if let Some((lag, rate, z, trials)) = best_lag(&CODE_LAGS, &c.code_lag_match, &c.code_lag_total, expected, 128) {
            self.push(
                out,
                Draft {
                    title: format!("{} code periodicity lag={lag} ({}%)", spec.name, fixed(rate * 100.0, 1)),
                    description: format!(
                        "Native quantized codes repeat at stride {lag} weights ({}% vs {}% expected).",
                        fixed(rate * 100.0, 1),
                        fixed(expected * 100.0, 1)
                    ),
                    location: format!("{} · Native · stride {lag}", self.t.name),
                    gross: ((rate - expected) * h * 0.8 - RANS_LOSS).max(0.0) / 8.0 * weights,
                    overhead: flag,
                    overhead_note: "Period flag + framing".into(),
                    codec_hint: "Periodic LZ / stride rANS".into(),
                    z,
                    samples: trials,
                    method: "Binomial Z-test vs indep.",
                    metrics: json!({ "lag": lag, "matchPct": pct(rate) }),
                    additive: true,
                    ..draft(&format!("native_period_{lag}"), format!("gguf_native_period:{}:{lag}", spec.name), "gguf_native_period", "periodicity")
                },
            );
        }
    }

    /// Repeated rows and blocks, all-zero and complemented blocks.
    fn repetitions(&self, c: &Counts, out: &mut Vec<Finding>) {
        let spec = self.spec;
        let raw = (self.total_blocks * spec.block_bytes) as f64;
        let draft = |id: &str, family: &str, detector: &'static str, category: &'static str| Draft {
            id: self.key(id),
            family: format!("{family}:{}", spec.name),
            partition: self.key("all"),
            detector,
            category,

            baseline: raw,
            coverage: 1.0,
            target: self.targets.raw.clone(),
            ..Draft::default()
        };
        if c.row_samples >= 8 && c.row_dups > 0 {
            let share = c.row_dups as f64 / c.row_samples as f64;
            if share >= 0.005 {
                self.push(
                    out,
                    Draft {
                        title: format!("{}: {}% duplicate rows", self.t.name, fixed(share * 100.0, 1)),
                        description: format!(
                            "{} of {} sampled rows are exact duplicates (64-bit hash match), replaceable by row indices.",
                            c.row_dups, c.row_samples
                        ),
                        location: format!("{} · Rows ({} total)", self.t.name, self.total_rows),
                        gross: raw * share,
                        overhead: js_round(self.total_rows as f64 * share) * 8.0 + 32.0,
                        overhead_note: "Duplicate row index map".into(),
                        codec_hint: "Row deduplication".into(),
                        z: (c.row_dups as f64 * 16.0).sqrt(),
                        samples: c.row_samples,
                        method: "Exact 64-bit row hash",
                        metrics: json!({ "dupRows": c.row_dups, "sampledRows": c.row_samples, "dupPct": pct(share) }),
                        ..draft("dup_rows", "gguf_dup_rows", "gguf_dup_rows", "repetition")
                    },
                );
            }
        }
        if c.block_samples < 16 {
            return;
        }
        let share = |n: u64| n as f64 / c.block_samples as f64;
        let index_bytes = |n: u64| js_round(self.total_blocks as f64 * share(n)) * 4.0 + 32.0;
        let d = if share(c.zero_blocks) >= 0.01 {
            Draft {
                title: format!("{} {}% all-zero quant blocks", spec.name, fixed(share(c.zero_blocks) * 100.0, 1)),
                description: format!(
                    "{} of {} sampled blocks contain all-zero payload bytes, compressible via a 1-bit block presence bitmap.",
                    c.zero_blocks, c.block_samples
                ),
                location: format!("{} · Raw · zero blocks", self.t.name),
                gross: raw * share(c.zero_blocks),
                overhead: self.total_blocks.div_ceil(8) as f64 + 24.0,
                overhead_note: "1-bit/block presence bitmap".into(),
                codec_hint: "Block sparsity bitmap".into(),
                z: (c.zero_blocks as f64 * 12.0).sqrt(),
                method: "Exact zero-block count",
                metrics: json!({ "zeroBlocks": c.zero_blocks, "zeroPct": pct(share(c.zero_blocks)) }),
                ..draft("zero_blocks", "gguf_zero_blocks", "gguf_zero_blocks", "repetition")
            }
        } else if share(c.block_dups) >= 0.02 {
            Draft {
                title: format!("{} {}% duplicate blocks", spec.name, fixed(share(c.block_dups) * 100.0, 1)),
                description: format!("{} of {} sampled blocks are exact duplicates, deduplicable with a block dictionary.", c.block_dups, c.block_samples),
                location: format!("{} · Raw · repeated blocks", self.t.name),
                gross: raw * share(c.block_dups),
                overhead: index_bytes(c.block_dups),
                overhead_note: "Block dictionary indices".into(),
                codec_hint: "Block deduplication".into(),
                z: (c.block_dups as f64 * 12.0).sqrt(),
                method: "Exact 64-bit block hash",
                metrics: json!({ "dupBlocks": c.block_dups, "dupPct": pct(share(c.block_dups)) }),
                ..draft("dup_blocks", "gguf_dup_blocks", "gguf_dup_blocks", "repetition")
            }
        } else if share(c.block_inverses) >= 0.005 {
            Draft {
                title: format!("{} {}% bitwise-inverted blocks", spec.name, fixed(share(c.block_inverses) * 100.0, 2)),
                description: format!("{} of {} sampled blocks match the bitwise complement (~block) of another block.", c.block_inverses, c.block_samples),
                location: format!("{} · Raw · inverted block pairs", self.t.name),
                gross: raw * share(c.block_inverses),
                overhead: index_bytes(c.block_inverses),
                overhead_note: "Inverted-block index + 1-bit sign flag".into(),
                codec_hint: "Bitwise-complement dedup".into(),
                z: (c.block_inverses as f64 * 16.0).sqrt(),
                method: "Exact 64-bit ~block hash",
                metrics: json!({ "invBlocks": c.block_inverses, "invPct": format!("{}%", fixed(share(c.block_inverses) * 100.0, 3)) }),
                ..draft("inverted_blocks", "gguf_inv_blocks", "gguf_inverted_blocks", "inversion")
            }
        } else {
            return;
        };
        self.push(out, Draft { samples: c.block_samples, ..d });
    }
}
