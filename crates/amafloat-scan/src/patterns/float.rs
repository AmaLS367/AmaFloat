//! Detectors on float tensors (AmaBits `analyzeFloatTensor` at deep depth).

use super::inter::Sketch;
use std::collections::HashSet;

use serde_json::{Value, json};

use super::arith::{Matrix, row_picker};
use super::dtype::{Arith, Dtype};
use super::exp_context::ExpContext;
use super::finding::{Draft, Tensor, finding};
use super::hilo::{ColPred, LoContext, Winner};
use super::local_bits::LocalBits;
use super::mantissa::Windows;
use super::stats::fixed;
use super::stats::*;
use super::{low_rank, quant_grid, row_sim};
use crate::report::Finding;

const CHUNK: usize = 2 * 1024 * 1024;
const MAX_HASHES: usize = 65536;
const LAGS: [usize; 6] = [2, 4, 8, 16, 32, 64];
/// Longest row prefix compared with its neighbours.
const PREFIX: usize = 8192;

struct Counts {
    exp: Vec<u32>,
    lanes: Vec<[u32; 256]>,
    elements: u64,
    zeros: u64,
    delta_h: Vec<u32>,
    delta_v: Vec<u32>,
    delta_h_n: u64,
    delta_v_n: u64,
    sign_inversions: u64,
    sign_pairs: u64,
    mirror: (u64, u64),
    transpose: (u64, u64),
    lag_match: [u64; 6],
    lag_total: [u64; 6],
    row_hashes: HashSet<u64>,
    row_samples: u64,
    row_dups: u64,
    unique: HashSet<u32>,
    unique_overflow: bool,
    top_words: Vec<u32>,
}

struct Float<'a> {
    t: &'a Tensor<'a>,
    d: &'static Dtype,
    height: usize,
    width: usize,
    total: usize,
    out: Vec<Finding>,
}

/// The samples compared between tensors; `data` holds the whole tensor.
pub(crate) fn sketch(d: &Dtype, data: &[u8], shape: &[u64]) -> Sketch {
    let total: usize = shape.iter().map(|&x| x as usize).product();
    let total = total.min(data.len() / d.bytes);
    let element = |i: usize| &data[i * d.bytes..(i + 1) * d.bytes];
    let negative = |i: usize| d.sign_bits > 0 && element(i)[d.bytes - 1] >> 7 == 1;
    let every = |wanted: usize| (0..total).step_by((total / wanted).max(1)).take(wanted);
    let mut s = Sketch { hash: hash_pair(&data[..data.len().min(65_536)]), ..Sketch::default() };
    if d.sign_bits > 0 {
        every(256).for_each(|i| s.push_sign(negative(i)));
    }
    s.values = every(256).map(|i| f64::from(d.exponent(element(i))) * if negative(i) { -1.0 } else { 1.0 }).collect();
    s.scales = every(128).map(|i| f64::from(d.exponent(element(i)))).collect();
    s.has_scales = s.scales.len() >= 16;
    s
}

pub(crate) fn analyze(d: &'static Dtype, t: &Tensor, data: &[u8], shape: &[u64]) -> Vec<Finding> {
    let width = shape.last().map_or(1, |&x| x as usize);
    let height: usize = shape.iter().rev().skip(1).map(|&x| x as usize).product();
    let total = height * width;
    let elem = d.bytes;
    let row_bytes = width * elem;
    if total == 0 || data.len() < total * elem {
        return Vec::new();
    }
    let data = &data[..total * elem];
    let max_exp = (1usize << d.exp_bits) - 1;
    let mi_bits = d.total_bits().min(16);
    let signed = d.sign_bits > 0;

    let mut windows = (d.mantissa_bits > 0 && total >= 1024).then(|| Windows::new(d.mantissa_bits, max_exp + 1));
    let mut contexts = (height > 1 && total >= 1024).then(|| ExpContext::new(width, max_exp + 1));
    let mut local = (total >= 256).then(|| LocalBits::new(mi_bits));
    let bf16 = d.id == "BF16";
    let mut lo = (bf16 && total >= 1024 && width >= 8).then(|| LoContext::new(7));
    let mut col_pred = (bf16 && height > 1 && (16..=65536).contains(&width)).then(|| ColPred::new(width));
    let format = Arith::of(d);
    let max_rows = if format.is_some() && total >= 64 && width >= 16 { height.min(256).min((262_144 / width).max(1)) } else { 0 };
    let pick = row_picker(height, max_rows);
    let mut matrix = format.filter(|_| max_rows > 0).map(|format| Matrix {
        tensor: t.name,
        format,
        encoding: t.encoding,
        full_height: height,
        full_width: width,
        stored_bytes: t.bytes,
        width,
        blocks: Vec::new(),
        rows: Vec::new(),
        values: Vec::new(),
        bits: Vec::new(),
        row_stored: Vec::new(),
    });

    let mut c = Counts {
        exp: vec![0; max_exp + 1],
        lanes: vec![[0; 256]; elem],
        elements: 0,
        zeros: 0,
        delta_h: vec![0; max_exp * 2 + 2],
        delta_v: vec![0; max_exp * 2 + 2],
        delta_h_n: 0,
        delta_v_n: 0,
        sign_inversions: 0,
        sign_pairs: 0,
        mirror: (0, 0),
        transpose: (0, 0),
        lag_match: [0; 6],
        lag_total: [0; 6],
        row_hashes: HashSet::new(),
        row_samples: 0,
        row_dups: 0,
        unique: HashSet::new(),
        unique_overflow: elem > 4,
        top_words: vec![0; 1 << mi_bits],
    };

    let band_rows = (CHUNK / row_bytes).max(1);
    let mut previous_exp = vec![0u16; width.min(PREFIX)];
    let mut has_previous = false;
    let mut signs = vec![0u8; width.min(PREFIX)];

    for (r, row) in data.chunks_exact(row_bytes).enumerate() {
        if r % band_rows == 0 {
            has_previous = false;
            if let Some(p) = &mut col_pred {
                p.reset_run();
            }
        }
        if let Some(l) = &mut lo {
            l.observe_row(row.as_chunks::<2>().0.iter().map(|w| (w[1], w[0])));
        }
        if let Some(p) = &mut col_pred {
            let low = |i: usize| row[i * 2];
            p.observe_row(|i| row[i * 2 + 1], Some(&low));
        }
        if let Some(m) = matrix.as_mut().filter(|_| max_rows > 0 && pick(r)) {
            for element in row.chunks_exact(elem) {
                let mut x = [0u8; 4];
                x[..elem].copy_from_slice(element);
                let bits = u32::from_le_bytes(x);
                m.bits.push(bits);
                m.values.push(m.format.value(bits));
            }
            m.add_row(r, row_bytes as f64);
        }
        if c.row_hashes.len() < MAX_HASHES {
            c.row_samples += 1;
            c.row_dups += u64::from(!c.row_hashes.insert(hash_pair(row)));
        }

        for (col, element) in row.chunks_exact(elem).enumerate() {
            c.elements += 1;
            let mut zero = true;
            for (i, &byte) in element.iter().enumerate() {
                c.lanes[i][usize::from(byte)] += 1;
                zero &= byte == 0 || (i == elem - 1 && byte == 0x80);
            }
            c.zeros += u64::from(zero);
            if !c.unique_overflow {
                let mut x = [0u8; 4];
                x[..elem].copy_from_slice(element);
                c.unique.insert(u32::from_le_bytes(x));
                c.unique_overflow = c.unique.len() > 4096;
            }

            let msb = element[elem - 1];
            let word = if elem == 1 { u32::from(msb) } else { u32::from(msb) << 8 | u32::from(element[elem - 2]) };
            c.top_words[word as usize] += 1;
            if let Some(l) = &mut local {
                l.observe(r * width + col, word);
            }

            let exp = d.exponent(element) as usize;
            c.exp[exp] += 1;
            if let Some(x) = &mut contexts {
                x.observe(col, exp);
            }
            if let Some(w) = &mut windows {
                w.observe(element, exp);
            }
            if col < previous_exp.len() {
                if col > 0 {
                    c.delta_h[exp + max_exp - usize::from(previous_exp[col - 1])] += 1;
                    c.delta_h_n += 1;
                }
                if has_previous {
                    c.delta_v[exp + max_exp - usize::from(previous_exp[col])] += 1;
                    c.delta_v_n += 1;
                }
                previous_exp[col] = exp as u16;
            }

            if !signed {
                continue;
            }
            let sign = msb >> 7;
            if col < signs.len() {
                signs[col] = sign;
                if col > 0 {
                    c.sign_pairs += 1;
                    c.sign_inversions += u64::from(sign != signs[col - 1]);
                }
                for (li, &lag) in LAGS.iter().enumerate() {
                    if col >= lag {
                        c.lag_total[li] += 1;
                        c.lag_match[li] += u64::from(sign == signs[col - lag]);
                    }
                }
            }
            if col < width / 2 {
                c.mirror.1 += 1;
                c.mirror.0 += u64::from(sign == row[(width - col) * elem - 1] >> 7);
            }
        }
        has_previous = width <= previous_exp.len();
    }

    if height == width && height <= band_rows && (16..=512).contains(&width) {
        for r in 0..width {
            for col in r + 1..width {
                let (a, b) = ((r * width + col) * elem, (col * width + r) * elem);
                c.transpose.1 += 1;
                c.transpose.0 += u64::from(data[a..a + elem] == data[b..b + elem]);
            }
        }
    }

    if c.elements < 32 {
        return Vec::new();
    }
    let mut f = Float { t, d, height, width, total, out: Vec::new() };
    let h_exp = entropy(&c.exp, c.elements);
    let unique_exp = c.exp.iter().filter(|&&n| n > 0).count();
    f.exponent(&c, h_exp, unique_exp, contexts.as_ref());
    f.mantissa(&c, windows.as_ref());
    if let Some(l) = &lo {
        f.low_bits(l);
    }
    if let Some(p) = &col_pred {
        f.column_predictor(p);
    }
    if let Some(m) = matrix.as_ref().filter(|m| m.sample_rows() >= 1) {
        for draft in [quant_grid::detect(m), row_sim::detect(m), low_rank::detect(m)].into_iter().flatten() {
            f.push(draft);
        }
    }
    f.exponent_deltas(&c, h_exp, unique_exp);
    f.byte_shuffle(&c);
    f.bits(&c, local.as_ref());
    f.repetitions(&c);
    f.signs(&c);
    f.out
}

fn pct(x: f64) -> String {
    format!("{}%", fixed(x * 100.0, 2))
}

impl Float<'_> {
    fn push(&mut self, draft: Draft) {
        self.out.extend(finding(self.t, draft));
    }

    fn default_target(&self) -> Value {
        json!({ "tensorName": self.t.name, "viewMode": { "kind": "exp_value" }, "row": 0, "col": 0,
            "region": { "row": 0, "col": 0, "height": self.height.min(512), "width": self.width.min(512) } })
    }

    fn target(&self, mode: Value) -> Value {
        let mut t = self.default_target();
        t["viewMode"] = mode;
        t
    }

    /// The fields every float finding starts from.
    fn draft(&self, id: &str, family: String, partition: &str, detector: &'static str, category: &'static str) -> Draft {
        Draft {
            id: format!("{}:{id}", self.t.name),
            family,
            partition: format!("{}:{partition}", self.t.name),
            detector,
            category,
            baseline: self.t.bytes as f64,
            coverage: 1.0,
            samples: self.total as u64,
            target: self.default_target(),
            ..Draft::default()
        }
    }

    fn exp_bytes(&self) -> f64 {
        (self.total * self.d.exp_bits) as f64 / 8.0
    }

    fn exponent(&mut self, c: &Counts, h: f64, unique: usize, contexts: Option<&ExpContext>) {
        let (name, id, total) = (self.t.name, self.d.id, self.total);
        let max_exp = c.exp.len() - 1;
        let bits = self.d.exp_bits;
        let saved = bits as f64 - h - RANS_LOSS;
        let baseline = self.exp_bytes();
        if saved > 0.1 {
            self.push(Draft {
                title: format!("{id} exponent entropy {} / {bits} bits", fixed(h, 2)),
                description: format!(
                    "Only {unique} of {} exponents are used across {} weights, yielding {} bits/weight of lossless savings.",
                    max_exp + 1,
                    commas(c.elements),
                    fixed(saved, 2)
                ),
                location: format!("{name} · Exponent ({bits}-bit)"),
                baseline,
                gross: saved / 8.0 * total as f64,
                overhead: overhead(unique, baseline, 24.0, 2.0),
                overhead_note: format!("{unique}-entry exponent table + framing"),
                codec_hint: "Exponent rANS".into(),
                z: chi_to_z(2.0 * c.elements as f64 * (bits as f64 - h) * std::f64::consts::LN_2, max_exp.clamp(1, 255) as f64),
                samples: c.elements,
                method: "G-test vs Uniform exponent",
                metrics: json!({ "hExp": fx(h, 3), "uniqueExp": unique }),
                ..self.draft("exp_entropy", format!("float_exp:{id}"), "field:exp", "float_exp", "structure")
            });
        }

        // Competes with the H/V deltas for the same additive slot. Without a selected
        // order-0 candidate, charge the full cost against raw exponents.
        let Some(x) = contexts.and_then(|x| x.best(c.elements, h, unique, &c.exp)) else { return };
        let has_base = self.out.iter().any(|f| f.detector == "float_exp");
        let gain = x.gain + if has_base { 0.0 } else { saved };
        let over = x.overhead + if has_base { 0.0 } else { overhead(0, baseline, 24.0, 2.0) };
        let mode = x.mode;
        self.push(Draft {
            title: format!("{id} {mode} exponent context (−{} bits/weight)", fixed(x.gain, 3)),
            description: format!("Running means of previously decoded exponents reduce entropy from {} to {} bits/weight.", fixed(h, 3), fixed(h - x.gain, 3)),
            location: format!("{name} · Exponent · {mode}"),
            baseline,
            gross: gain / 8.0 * total as f64,
            overhead: over,
            overhead_note: "Context selector, bin sizes and sparse frequency tables".into(),
            codec_hint: "Causal exponent contexts + rANS".into(),
            z: x.z,
            samples: c.elements,
            method: "Approximate G-test of context vs exponent independence",
            metrics: json!({ "mode": mode, "activeBins": x.active, "sampleHuffmanPayloadBitsPerWeight": fx(x.huffman, 5),
                "sampleContextHuffmanWithTablesBitsPerWeight": fx(x.context_huffman, 5), "hExp": fx(h, 4), "hConditional": fx(h - x.gain, 4) }),
            additive: true,
            ..self.draft("exp_context", format!("float_exp_context:{id}:{mode}"), "field:exp", "float_exp_context", "spatial")
        });
    }

    fn mantissa(&mut self, c: &Counts, windows: Option<&Windows>) {
        let Some(w) = windows.and_then(|w| w.best(&c.exp, c.elements, self.total as u64)) else { return };
        let (name, id, bits) = (self.t.name, self.d.id, w.bits);
        let side = if w.high { "high" } else { "low" };
        let index = if w.high { self.d.mantissa_bits - 1 } else { 0 };
        let mode = if w.conditional { "by exponent" } else { "global" };
        self.push(Draft {
            title: format!("{id} {side} mantissa bits ({mode}) · {} / {bits} bits", fixed(w.entropy, 3)),
            description: format!(
                "Code the {bits} {side} mantissa bits {}. Keep the remaining mantissa bits unchanged.",
                if w.conditional { "using the decoded exponent" } else { "with one table" }
            ),
            location: format!("{name} · Mantissa · {side} {bits} bits"),
            baseline: (self.total * self.d.mantissa_bits) as f64 / 8.0,
            gross: w.gain * self.total as f64 / 8.0,
            overhead: w.overhead,
            overhead_note: "Dense frequency tables, table IDs and framing".into(),
            codec_hint: if w.conditional { "Exponent-conditioned mantissa rANS" } else { "Mantissa rANS" }.into(),
            z: w.z,
            samples: c.elements,
            method: "Approximate G-test against uniform mantissa windows within each table",
            metrics: json!({ "side": side, "bits": bits, "mode": mode, "marginalEntropy": fx(w.marginal, 5), "codedEntropy": fx(w.entropy, 5) }),
            target: self.target(json!({ "kind": "mantissa_bit", "index": index })),
            ..self.draft("mantissa", format!("float_mantissa:{id}:{side}:{bits}:{mode}"), "field:mantissa", "float_mantissa", "bit_plane")
        });
    }

    fn low_bits(&mut self, contexts: &LoContext) {
        let Some(res) = contexts.evaluate(self.total as u64) else { return };
        let winners: [(Option<Winner>, &str, &'static str, &'static str); 3] = [
            (res.hi_only, "lo_given_hi", "float_lo_given_hi", "G-test vs uniform top-K mantissa window within contexts"),
            (res.hi_prev, "lo_given_hi_prev", "float_lo_given_hi_prev", "Conditional G-test of (hi7, hi_prev) vs hi7"),
            (res.hi_row, "lo_given_hi_row_ctx", "float_lo_given_hi_row_ctx", "Conditional G-test of (hi7, row_ctx) vs hi7"),
        ];
        for (w, suffix, detector, method) in winners {
            let Some(w) = w else { continue };
            let (name, id, k, mode) = (self.t.name, self.d.id, w.k, w.mode);
            let label = if k == 1 { "M6".to_string() } else { format!("M6..M{}", 7 - k) };
            let mut metrics = json!({ "bits": k, "contextMode": mode, "activeContexts": w.active, "marginalEntropy": fx(w.h_marginal, 4),
                "conditionalEntropy": fx(w.h_conditional, 4), "savedBitsPerWeight": fx(w.gain, 4), "sampledElems": res.samples });
            if let Some((more, z)) = w.extra {
                metrics["extraGainVsHi7"] = fx(more, 4).into();
                metrics["zExtraVsHi7"] = fx(z, 2).into();
            }
            self.push(Draft {
                title: format!("{id} {label} | {mode} · {} / {k} bits", fixed(w.h_conditional, 3)),
                description: format!(
                    "Top {k} mantissa bit(s) ({label}) conditioned on ({mode}) drop entropy from {} to {} bits/weight.",
                    fixed(w.h_marginal, 3),
                    fixed(w.h_conditional, 3)
                ),
                location: format!("{name} · Mantissa · {label} | {mode}"),
                baseline: (self.total * 7) as f64 / 8.0,
                gross: w.gain / 8.0 * self.total as f64,
                overhead: w.overhead,
                overhead_note: format!("{}×{} conditional table + framing", w.active, 1 << k),
                codec_hint: format!("Conditional rANS on {label} given {mode}"),
                z: w.z,
                samples: res.samples,
                coverage: (res.samples as f64 / self.total as f64).min(1.0),
                method,
                metrics,
                target: self.target(json!({ "kind": "mantissa_bit", "index": 6 })),
                ..self.draft(suffix, format!("{detector}:{id}:{k}b:{mode}"), "field:mantissa", detector, "bit_plane")
            });
        }
    }

    fn column_predictor(&mut self, pred: &ColPred) {
        let total = self.total as f64;
        let Some(p) = pred.evaluate(total * 9.0 / 8.0) else { return };
        let cost = p.h_conditional + p.h_e0 + 2.0 * RANS_LOSS;
        let saved = 9.0 - cost;
        if saved <= 0.1 {
            return;
        }
        let (name, id) = (self.t.name, self.d.id);
        self.push(Draft {
            title: format!("{id} signed column predictor (−{} b/w)", fixed(p.gain, 3)),
            description: format!("Causal signed column-mean + vertical AR(1) predictor codes (S, E7..E0) at {} vs 9.00 bits/weight raw.", fixed(cost, 2)),
            location: format!("{name} · Sign+Exponent · signed column/vertical structure"),
            baseline: total * 9.0 / 8.0,
            gross: saved / 8.0 * total,
            overhead: p.overhead + overhead(512, total / 8.0, 24.0, 2.0),
            overhead_note: "Sparse context tables + E0|hi table + framing".into(),
            codec_hint: "Vector-space column/AR(1) conditioned rANS".into(),
            z: p.z,
            samples: p.samples,
            coverage: (p.samples as f64 / total).min(1.0),
            method: "G-test signed column predictor vs marginal hi",
            metrics: json!({ "activeBins": p.active, "seenRows": p.rows, "hOrder0": fx(p.h0, 4), "hPredicted": fx(p.h_conditional, 4),
                "hE0GivenHi": fx(p.h_e0, 4), "gainBitsPerWeight": fx(p.gain, 4) }),
            target: self.target(json!({ "kind": "sign" })),
            rounded_gross: true,
            ..self.draft("signed_col_pred", format!("float_signed_col_pred:{id}"), "field:exp+sign", "float_signed_col_pred", "spatial")
        });
    }

    fn exponent_deltas(&mut self, c: &Counts, h: f64, unique: usize) {
        let (name, id) = (self.t.name, self.d.id);
        let baseline = self.exp_bytes();
        let sides = [
            (&c.delta_h, c.delta_h_n, "exp_delta_h", "float_exp_delta_h", "horizontal", "Horizontal", "Horiz.", "hDeltaH"),
            (&c.delta_v, c.delta_v_n, "exp_delta_v", "float_exp_delta_v", "vertical", "Vertical", "Vert.", "hDeltaV"),
        ];
        for (hist, n, suffix, detector, side, upper, short, metric) in sides {
            if n < 32 {
                continue;
            }
            let hd = entropy(hist, n);
            let gain = h - hd - RANS_LOSS;
            if gain <= 0.1 {
                continue;
            }
            let mut metrics = json!({ "hExp": fx(h, 3) });
            metrics[metric] = fx(hd, 3).into();
            self.push(Draft {
                title: format!("{id} {side} exponent Δ −{} bits/elem", fixed(gain, 2)),
                description: format!("{upper} exponent differences drop entropy from {} to {} bits/element.", fixed(h, 2), fixed(hd, 2)),
                location: format!("{name} · Exponent · {side} Δ"),
                baseline,
                gross: gain / 8.0 * self.total as f64,
                overhead: overhead((unique * 2).min(256), baseline, 24.0, 2.0),
                overhead_note: "Delta table + framing".into(),
                codec_hint: format!("{short} Δ + rANS"),
                z: chi_to_z(2.0 * n as f64 * (h - hd) * std::f64::consts::LN_2, unique.max(1) as f64),
                samples: n,
                method: "G-test Δ vs order-0",
                metrics,
                additive: true,
                ..self.draft(suffix, format!("{detector}:{id}"), "field:exp", detector, "spatial")
            });
        }
    }

    fn byte_shuffle(&mut self, c: &Counts) {
        let elem = self.d.bytes;
        if elem < 2 {
            return;
        }
        let n = c.elements * elem as u64;
        let mut combined = [0u32; 256];
        let mut split = 0.0;
        for lane in &c.lanes {
            combined.iter_mut().zip(lane).for_each(|(o, &v)| *o += v);
            split += entropy(lane, c.elements) / elem as f64;
        }
        let interleaved = entropy(&combined, n);
        let gain = interleaved - split;
        if gain <= 0.05 {
            return;
        }
        let (name, id, raw) = (self.t.name, self.d.id, self.t.bytes as f64);
        self.push(Draft {
            title: format!("{id} byte-shuffle (SoA) −{} bits/byte", fixed(gain, 2)),
            description: format!("Separating {elem} byte lanes reduces entropy from {} to {} bits/byte.", fixed(interleaved, 2), fixed(split, 2)),
            location: format!("{name} · Byte lanes (0..{})", elem - 1),
            gross: (gain - RANS_LOSS).max(0.0) / 8.0 * raw,
            overhead: (24 + elem * 16) as f64 + (raw / 65536.0).ceil() * 4.0,
            overhead_note: "Byte-lane headers + framing".into(),
            codec_hint: "Byte-shuffle + rANS/Zstd".into(),
            z: chi_to_z(2.0 * n as f64 * gain * std::f64::consts::LN_2, (elem - 1) as f64),
            samples: n,
            method: "G-test lane conditioning",
            metrics: json!({ "hInterleaved": fx(interleaved, 3), "hShuffled": fx(split, 3) }),
            ..self.draft("byte_shuffle", format!("float_shuffle:{id}"), "all", "float_shuffle", "structure")
        });
    }

    /// Ones per bit position of an element.
    fn bit_ones(&self, c: &Counts) -> Vec<u64> {
        (0..self.d.total_bits())
            .map(|bit| c.lanes[bit / 8].iter().enumerate().filter(|(b, _)| b >> (bit % 8) & 1 == 1).map(|(_, &n)| u64::from(n)).sum())
            .collect()
    }

    fn bits(&mut self, c: &Counts, local: Option<&LocalBits>) {
        let (name, id, total, raw) = (self.t.name, self.d.id, self.total, self.t.bytes as f64);
        let total_bits = self.d.total_bits();
        let ones = self.bit_ones(c);
        let n = c.elements as f64;
        let framing = (raw / 65536.0).ceil() * 4.0;
        let plane = if self.d.sign_bits > 0 { "sign" } else { "exp_value" };

        let dead = ones.iter().filter(|&&k| binary_entropy(k as f64 / n) < 0.02).count();
        if dead > 0 {
            self.push(Draft {
                title: format!("{id} {dead} constant/dead bit planes"),
                description: format!("{dead} of {total_bits} bit planes are virtually constant (H < 0.02 bits), e.g., zeroed padding/sign or collapsed MSBs."),
                location: format!("{name} · Bit planes ({dead}/{total_bits})"),
                gross: (dead as f64 * 0.98 - RANS_LOSS).max(0.0) / 8.0 * total as f64,
                overhead: 24.0 + framing,
                overhead_note: "Constant bit-plane mask".into(),
                codec_hint: "Bit-plane stripping".into(),
                z: (n * dead as f64 * 0.8).sqrt(),
                samples: c.elements,
                method: "Bit-plane entropy test",
                metrics: json!({ "deadBits": dead, "totalBits": total_bits }),
                target: self.target(json!({ "kind": plane })),
                ..self.draft("dead_bits", format!("float_dead_bits:{id}"), "all", "float_dead_bits", "bit_plane")
            });
        }
        if c.elements < 256 {
            return;
        }

        // Mutual information between the top bits, index 0 being the most significant.
        let mi_bits = total_bits.min(16);
        let mut both = vec![0u64; mi_bits * mi_bits];
        for (word, &count) in c.top_words.iter().enumerate().skip(1) {
            if count == 0 {
                continue;
            }
            let mut a = word as u32;
            while a != 0 {
                let i = mi_bits - 1 - a.trailing_zeros() as usize;
                let mut b = a & (a - 1);
                while b != 0 {
                    let j = mi_bits - 1 - b.trailing_zeros() as usize;
                    both[j * mi_bits + i] += u64::from(count);
                    b &= b - 1;
                }
                a &= a - 1;
            }
        }
        let bit = |k: usize| total_bits - 1 - k;
        let mut best: Option<(f64, usize, usize)> = None;
        for i in 0..mi_bits {
            let pi = ones[bit(i)] as f64 / n;
            for j in i + 1..mi_bits {
                let pj = ones[bit(j)] as f64 / n;
                let p11 = both[i * mi_bits + j] as f64 / n;
                let (p10, p01) = ((pi - p11).max(0.0), (pj - p11).max(0.0));
                let p00 = (1.0 - p11 - p10 - p01).max(0.0);
                let mi = [(p11, pi, pj), (p10, pi, 1.0 - pj), (p01, 1.0 - pi, pj), (p00, 1.0 - pi, 1.0 - pj)]
                    .iter()
                    .filter(|c| c.0 > 1e-12 && c.1 > 1e-12 && c.2 > 1e-12)
                    .fold(0.0, |mi, &(xy, x, y)| mi + xy * (xy / (x * y)).log2());
                if mi > best.map_or(0.0, |b| b.0) {
                    best = Some((mi, bit(i), bit(j)));
                }
            }
        }
        if let Some((mi, a, b)) = best.filter(|b| b.0 > 0.08) {
            self.push(Draft {
                title: format!("{id} coupled bits bit{a} ↔ bit{b} (I={})", fixed(mi, 2)),
                description: format!("Bit {a} and bit {b} share mutual information I={} bits/weight, allowing joint/XOR plane coding.", fixed(mi, 3)),
                location: format!("{name} · Bit planes (bit{a} ↔ bit{b})"),
                gross: (mi - RANS_LOSS).max(0.0) / 8.0 * total as f64,
                overhead: 32.0 + framing,
                overhead_note: "XOR plane header + framing".into(),
                codec_hint: "XOR bit-plane coding".into(),
                z: chi_to_z(2.0 * n * mi * std::f64::consts::LN_2, 1.0),
                samples: c.elements,
                method: "G-test MI (df=1)",
                metrics: json!({ "bitA": a, "bitB": b, "miBits": fx(mi, 4) }),
                target: self.target(json!({ "kind": plane })),
                ..self.draft(&format!("bit_mi_{a}_{b}"), format!("float_bit_mi:{id}"), "all", "float_bit_mi", "bit_plane")
            });
        }

        let Some(l) = local.and_then(|l| l.best(total)) else { return };
        let (a, b) = (total_bits - mi_bits + l.i, total_bits - mi_bits + l.j);
        let (row, col) = (l.offset / self.width, l.offset % self.width);
        let (size, blocks, used) = (l.size, l.blocks, l.used);
        let (mantissa, exp) = (self.d.mantissa_bits, self.d.exp_bits);
        let view = if b < mantissa {
            json!({ "kind": "mantissa_bit", "index": b })
        } else if b < mantissa + exp {
            json!({ "kind": "exp_bit", "index": b - mantissa })
        } else {
            json!({ "kind": "sign" })
        };
        self.push(Draft {
            title: format!("{id} local bit{a} ↔ bit{b} · {size} weights/block"),
            description: format!("{used} of {blocks} sampled blocks benefit from predicting bit {b} from bit {a}. Pooling these blocks gives {} bits/weight of mutual information. Local coding adds {} bits/weight after overhead. Other blocks stay literal.", fixed(l.global_mi, 4), fixed(l.gain, 4)),
            location: format!("{name} · strongest block starts at ({row}, {col})"),
            gross: l.gross,
            overhead: l.overhead,
            overhead_note: "Pair and block size, literal flags, conditional counts and rank rounding".into(),
            codec_hint: "Blockwise conditional enumerative coding".into(),
            // Prefix lengths bound the tail by 2^(-sample_net): a conservative Z.
            z: (l.sample_net * std::f64::consts::LN_2).sqrt(),
            samples: (blocks * size) as u64,
            coverage: (blocks * size) as f64 / total as f64,
            method: "Conservative code-length bound under within-block permutation",
            metrics: json!({ "bitA": a, "bitB": b, "blockSize": size, "sampledBlocks": blocks, "codedBlocks": used, "globalMI": fx(l.global_mi, 6),
                "localGainBitsPerWeight": fx(l.gain, 6), "strongestOffset": l.offset }),
            target: json!({ "tensorName": name, "row": row, "col": col, "viewMode": view }),
            ..self.draft("local_bits", format!("float_local_bits:{id}:{a}:{b}:{size}"), "all", "float_local_bits", "bit_plane")
        });
    }

    fn repetitions(&mut self, c: &Counts) {
        let (name, id, total, raw) = (self.t.name, self.d.id, self.total, self.t.bytes as f64);
        let bits = self.d.total_bits();
        let zero_share = c.zeros as f64 / c.elements as f64;
        if zero_share >= 0.05 {
            let gain = (bits as f64 * zero_share - binary_entropy(zero_share) - RANS_LOSS).max(0.0);
            self.push(Draft {
                title: format!("{id} {}% exact zeros", fixed(zero_share * 100.0, 1)),
                description: format!("{}% of weights are exact zero, compressible with a sparsity bitmap.", fixed(zero_share * 100.0, 1)),
                location: format!("{name} · Sparse zeros"),
                gross: gain / 8.0 * total as f64,
                overhead: total.div_ceil(8) as f64 + 24.0,
                overhead_note: "1-bit sparsity bitmap".into(),
                codec_hint: "CSR / Bitmap sparsity".into(),
                z: (c.zeros as f64 * 10.0).sqrt(),
                samples: c.elements,
                method: "Exact zero fraction",
                metrics: json!({ "zeroPct": pct(zero_share) }),
                ..self.draft("zeros", format!("float_zeros:{id}"), "all", "float_zeros", "repetition")
            });
        } else if !c.unique_overflow && c.unique.len() <= 256 && c.elements >= 256 {
            let unique = c.unique.len();
            let needed = (unique as f64).log2().ceil().max(1.0);
            let saved = bits as f64 - needed - RANS_LOSS;
            if saved > 0.5 {
                self.push(Draft {
                    title: format!("{id} only {unique} unique values"),
                    description: format!(
                        "Tensor contains at most {unique} unique values across {} weights — exact dictionary coding uses ~{needed} bits/weight.",
                        commas(c.elements)
                    ),
                    location: format!("{name} · Dictionary ({unique} symbols)"),
                    gross: saved / 8.0 * total as f64,
                    overhead: (unique * (self.d.bytes + 1) + 32) as f64,
                    overhead_note: format!("{unique}-entry value dictionary"),
                    codec_hint: "Exact palette / rANS".into(),
                    z: (c.elements as f64).sqrt(),
                    samples: c.elements,
                    method: "Bounded cardinality check",
                    metrics: json!({ "uniqueValues": unique, "bitsNeeded": needed as u64 }),
                    ..self.draft("low_card", format!("float_low_card:{id}"), "all", "float_low_card", "repetition")
                });
            }
        }

        if c.row_samples >= 4 && c.row_dups > 0 {
            let share = c.row_dups as f64 / c.row_samples as f64;
            self.push(Draft {
                title: format!("{name}: {}% duplicate rows", fixed(share * 100.0, 1)),
                description: format!("{} of {} sampled rows are exact duplicates.", c.row_dups, c.row_samples),
                location: format!("{name} · Rows ({} total)", self.height),
                gross: raw * share,
                overhead: js_round(self.height as f64 * share) * 8.0 + 32.0,
                overhead_note: "Row index map".into(),
                codec_hint: "Row deduplication".into(),
                z: (c.row_dups as f64 * 16.0).sqrt(),
                samples: c.row_samples,
                method: "Exact 64-bit row hash",
                metrics: json!({ "dupRows": c.row_dups, "dupPct": pct(share) }),
                ..self.draft("dup_rows", format!("float_dup_rows:{id}"), "all", "float_dup_rows", "repetition")
            });
        }
    }

    /// Sign alternation, mirror symmetry, periodicity and square transpose symmetry.
    fn signs(&mut self, c: &Counts) {
        let (name, id, total) = (self.t.name, self.d.id, self.total);
        if self.d.sign_bits > 0 && c.sign_pairs >= 64 {
            let one = self.bit_ones(c)[self.d.total_bits() - 1] as f64 / c.elements as f64;
            let expected = one * one + (1.0 - one) * (1.0 - one);
            let z_of = |rate: f64, expected_rate: f64, n: u64| (rate - expected_rate) / (expected * (1.0 - expected) / n as f64).max(1e-9).sqrt();
            let gain_of = |rate: f64| (binary_entropy(one) - binary_entropy(rate) - RANS_LOSS).max(0.0);
            let plane = total as f64 / 8.0;
            let flag = |bytes: f64| 24.0 + (bytes / 65536.0).ceil() * 4.0;

            let rate = c.sign_inversions as f64 / c.sign_pairs as f64;
            let z = z_of(rate, 1.0 - expected, c.sign_pairs);
            if z >= MIN_Z && rate > 1.0 - expected + 0.08 {
                self.push(Draft {
                    title: format!("{id} sign alternation ({}% flips)", fixed(rate * 100.0, 1)),
                    description: format!(
                        "Adjacent sign bits flip {}% of the time (vs {}% expected).",
                        fixed(rate * 100.0, 1),
                        fixed((1.0 - expected) * 100.0, 1)
                    ),
                    location: format!("{name} · Sign plane"),
                    baseline: plane,
                    gross: gain_of(rate) / 8.0 * total as f64,
                    overhead: flag(plane),
                    overhead_note: "Alternating sign flag".into(),
                    codec_hint: "XOR-1 sign coding".into(),
                    z,
                    samples: c.sign_pairs,
                    method: "Binomial Z-test vs indep.",
                    metrics: json!({ "flipPct": pct(rate) }),
                    target: self.target(json!({ "kind": "sign" })),
                    additive: true,
                    ..self.draft("sign_inv", format!("float_sign_inv:{id}"), "field:sign", "float_sign_inv", "inversion")
                });
            }

            let (matches, pairs) = c.mirror;
            if pairs >= 64 {
                let rate = matches as f64 / pairs as f64;
                let z = z_of(rate, expected, pairs);
                if z >= MIN_Z && rate > expected + 0.08 {
                    self.push(Draft {
                        title: format!("{id} horizontal sign symmetry ({}%)", fixed(rate * 100.0, 1)),
                        description: format!(
                            "Horizontally mirrored sign pairs agree {}% of the time (vs {}% chance).",
                            fixed(rate * 100.0, 1),
                            fixed(expected * 100.0, 1)
                        ),
                        location: format!("{name} · Sign · mirror symmetry"),
                        baseline: plane,
                        gross: gain_of(rate) / 8.0 * total as f64 * 0.5,
                        overhead: flag(total as f64 / 16.0),
                        overhead_note: "Mirror XOR header".into(),
                        codec_hint: "Mirror-XOR sign plane".into(),
                        z,
                        samples: pairs,
                        method: "Binomial Z-test vs indep.",
                        metrics: json!({ "mirrorPct": pct(rate) }),
                        target: self.target(json!({ "kind": "sign" })),
                        additive: true,
                        ..self.draft("horiz_sym", format!("float_horiz_sym:{id}"), "field:sign", "float_horiz_sym", "symmetry")
                    });
                }
            }

            let mut best: Option<(usize, f64, f64, u64)> = None;
            for ((&lag, &m), &n) in LAGS.iter().zip(&c.lag_match).zip(&c.lag_total) {
                if n < 64 {
                    continue;
                }
                let rate = m as f64 / n as f64;
                let z = z_of(rate, expected, n);
                if z > best.map_or(0.0, |b| b.2) && rate > expected + 0.08 {
                    best = Some((lag, rate, z, n));
                }
            }
            if let Some((lag, rate, z, n)) = best.filter(|b| b.2 >= MIN_Z) {
                self.push(Draft {
                    title: format!("{id} sign periodicity lag={lag} ({}%)", fixed(rate * 100.0, 1)),
                    description: format!("Sign bits repeat at lag {lag} columns ({}% vs {}% chance).", fixed(rate * 100.0, 1), fixed(expected * 100.0, 1)),
                    location: format!("{name} · Sign · period {lag}"),
                    baseline: plane,
                    gross: gain_of(rate) / 8.0 * total as f64,
                    overhead: flag(plane),
                    overhead_note: "Period header + framing".into(),
                    codec_hint: "Periodic XOR sign plane".into(),
                    z,
                    samples: n,
                    method: "Binomial Z-test vs indep.",
                    metrics: json!({ "lag": lag, "matchPct": pct(rate) }),
                    target: self.target(json!({ "kind": "sign" })),
                    additive: true,
                    ..self.draft(&format!("sign_period_{lag}"), format!("float_sign_period:{id}:{lag}"), "field:sign", "float_sign_period", "periodicity")
                });
            }
        }

        let (matches, pairs) = c.transpose;
        if pairs >= 64 {
            let rate = matches as f64 / pairs as f64;
            if rate >= 0.9 {
                let raw = self.t.bytes as f64;
                self.push(Draft {
                    title: format!("{id} square transpose symmetry ({}%)", fixed(rate * 100.0, 1)),
                    description: format!(
                        "Matrix is {}% symmetric across the main diagonal (W[r,c] == W[c,r]); storing only the upper triangle saves ~half.",
                        fixed(rate * 100.0, 1)
                    ),
                    location: format!("{name} · Diagonal ({}×{})", self.height, self.width),
                    gross: raw * 0.49 * rate,
                    overhead: ((1.0 - rate) * pairs as f64 * (self.d.bytes + 4) as f64).ceil() + 32.0,
                    overhead_note: "Upper-triangle header + exceptions".into(),
                    codec_hint: "Triangular storage".into(),
                    z: (matches as f64 * 10.0).sqrt(),
                    samples: pairs,
                    method: "Exact diagonal equality",
                    metrics: json!({ "symPct": pct(rate) }),
                    ..self.draft("transpose_sym", format!("float_transpose_sym:{id}"), "all", "float_transpose_sym", "symmetry")
                });
            }
        }
    }
}
