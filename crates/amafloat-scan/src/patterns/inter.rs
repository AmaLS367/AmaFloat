//! Structure shared between tensors: duplicates, correlated pairs and alike row bands.

use std::borrow::Cow;
use std::collections::HashMap;

use amafloat_core::container::{AmafFile, TensorEntry};
use anyhow::Result;
use serde_json::{Map, Value, json};

use super::finding::{Draft, Tensor, finding, significance};
use super::quant::{Kind, Spec};
use super::stats::{MIN_Z, RANS_LOSS, binary_entropy, entropy, fixed, fx, hash_pair, js_round, ordered_f16, spread};
use crate::report::{Finding, Savings};

/// Depth "deep": how many candidate pairs are reported and how many are checked on real bytes.
const MAX_PAIRS: usize = 200;
const MAX_VERIFIED: usize = 48;

/// Values read at the same positions of every tensor of a shape.
#[derive(Default)]
pub(crate) struct Sample {
    /// Signed exponents or codes.
    pub values: Vec<f32>,
    /// Empty for a dtype without a sign.
    pub signs: Vec<bool>,
    /// Block scales or exponents.
    pub scales: Vec<f32>,
}

/// What of one tensor is compared with the others.
#[derive(Default)]
pub(crate) struct Sketch {
    /// Hash of the first 64 KiB.
    pub hash: u64,
    /// Picks the pairs worth a look.
    pub first: Sample,
    /// Other positions, on which a picked pair has to hold up; its price comes from here.
    pub check: Sample,
}

impl Sketch {
    /// `sample(wanted, salt)`: `wanted` values and signs and half as many scales.
    pub fn new(data: &[u8], mut sample: impl FnMut(usize, u64) -> Sample) -> Sketch {
        Sketch { hash: hash_pair(&data[..data.len().min(65_536)]), first: sample(256, 1), check: sample(2048, 3) }
    }
}

/// The bytes compared between two tensors.
pub(crate) enum Stored<'a> {
    /// Uncoded floats or integers.
    Raw(&'a [u8]),
    Quant(&'static Spec, &'a [u8]),
    /// A coded `.amaf` tensor, decoded when it is compared.
    Coded(&'a AmafFile, &'a TensorEntry),
}

impl<'a> Stored<'a> {
    pub fn bytes(&self) -> Result<Cow<'a, [u8]>> {
        Ok(match *self {
            Stored::Raw(b) | Stored::Quant(_, b) => b.into(),
            Stored::Coded(file, entry) => {
                let mut out = vec![0u8; entry.src_len() as usize];
                file.decode_tensor(entry, &mut out)?;
                out.into()
            }
        })
    }
}

pub(crate) struct Print<'a> {
    pub name: &'a str,
    pub shape: &'a [u64],
    pub label: &'static str,
    /// The logical dtype ("BF16", "F32", ...).
    pub dtype: &'static str,
    pub stored_bytes: u64,
    pub data: Stored<'a>,
    pub grid_mode: &'static str,
    pub view: &'static str,
    pub sketch: Sketch,
}

/// The layer index and the name below it, as in `blk.3.attn_q.weight`.
fn layer_and_role(name: &str) -> (Option<u64>, &str) {
    let mut at = 0;
    let parts: Vec<&str> = name.split('.').collect();
    for (i, part) in parts.iter().enumerate() {
        at += part.len() + 1;
        let layered = ["blk", "layer", "layers"].iter().any(|l| part.eq_ignore_ascii_case(l));
        let Some(&number) = parts.get(i + 1).filter(|_| layered && parts.len() > i + 2) else { continue };
        if let Ok(n) = number.parse() {
            let role = &name[at + number.len() + 1..];
            if !role.is_empty() {
                return (Some(n), role);
            }
        }
    }
    (None, name)
}

fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n < 4 {
        return 0.0;
    }
    let mean = |x: &[f32]| x[..n].iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
    let (ma, mb) = (mean(a), mean(b));
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let (x, y) = (f64::from(a[i]) - ma, f64::from(b[i]) - mb);
        num += x * y;
        da += x * x;
        db += y * y;
    }
    let denom = (da * db).sqrt();
    if denom > 1e-12 { num / denom } else { 0.0 }
}

struct Ready<'a> {
    print: &'a Print<'a>,
    layer: Option<u64>,
    role: &'a str,
}

fn priority(a: &Ready, b: &Ready) -> bool {
    if a.print.shape != b.print.shape {
        return false;
    }
    let (x, y) = (a.print.name.to_lowercase(), b.print.name.to_lowercase());
    if (x.contains("token_embd") && y.contains("output")) || (y.contains("token_embd") && x.contains("output")) {
        return true;
    }
    a.layer.is_some() && b.layer.is_some() && (a.layer == b.layer || a.role == b.role)
}

/// Groups in order of first appearance.
fn grouped<'a, K: std::hash::Hash + Eq, T>(items: impl Iterator<Item = (K, &'a T)>) -> Vec<Vec<&'a T>> {
    let mut index = HashMap::new();
    let mut groups: Vec<Vec<&T>> = Vec::new();
    for (key, item) in items {
        let at = *index.entry(key).or_insert(groups.len());
        if at == groups.len() {
            groups.push(Vec::new());
        }
        groups[at].push(item);
    }
    groups
}

/// A finding about `b` as predicted from `a`.
#[allow(clippy::too_many_arguments)]
fn pair_finding(a: &Ready, b: &Ready, model_bytes: u64, id: String, family: String, partition: String, detector: &str, category: &str, net: i64) -> Finding {
    Finding {
        id,
        family_key: family,
        additive_to_field: false,
        partition_key: partition.clone(),
        overlap_group: partition,
        detector: detector.into(),
        detector_params: Value::Null,
        selected_in_non_overlapping: false,
        category: category.into(),
        scope: "inter_tensor".into(),
        title: String::new(),
        description: String::new(),
        location: String::new(),
        tensor_name: a.print.name.into(),
        secondary_tensor_name: Some(b.print.name.into()),
        member_count: 2,
        savings: Savings {
            gross_bytes: 0,
            overhead_bytes: 0,
            net_bytes: net as u64,
            pct_of_tensor: 100.0 * net as f64 / b.print.stored_bytes.max(1) as f64,
            pct_of_model: 100.0 * net as f64 / model_bytes.max(1) as f64,
            baseline_bytes: 0,
            overhead_note: String::new(),
            codec_hint: String::new(),
        },
        significance: Value::Null,
        metrics: Value::Null,
        target: json!({ "tensorName": a.print.name, "secondaryTensorName": b.print.name, "ggufMode": a.print.grid_mode,
            "viewMode": { "kind": a.print.view }, "row": 0, "col": 0 }),
        status: "potential".into(),
        encoding: b.print.label,
        vram_bytes: 0,
        members: vec![a.print.name.into(), b.print.name.into()],
    }
}

fn duplicates(ready: &[Ready], model_bytes: u64, out: &mut Vec<Finding>) -> Result<()> {
    let keys = ready.iter().filter(|r| r.print.stored_bytes >= 1024).map(|r| ((r.print.shape, r.print.dtype, r.print.label, r.print.sketch.hash), r));
    for group in grouped(keys).into_iter().filter(|g| g.len() > 1) {
        let a = group[0];
        // The hash of the beginning only selects candidates: whole tensors are compared.
        let first = a.print.data.bytes()?;
        let checked = first.len();
        for &b in group.iter().take(16).skip(1) {
            let other = b.print.data.bytes()?;
            if checked == 0 || other.len() != checked {
                continue;
            }
            let equal = first.iter().zip(other.iter()).filter(|(x, y)| x == y).count();
            let ratio = equal as f64 / checked as f64;
            let stored = b.print.stored_bytes as f64;
            let gross = js_round(stored * ratio);
            let over = js_round(stored * (1.0 - ratio) * 1.5) + 64.0;
            let net = (gross - over) as i64;
            if ratio < 0.98 || net < 256 {
                continue;
            }
            let (x, y) = (a.print.name, b.print.name);
            let whole = equal == checked;
            let mut f = pair_finding(
                a,
                b,
                model_bytes,
                format!("inter_dup:{x}:{y}"),
                format!("inter_dup:{}", a.print.label),
                format!("{y}:all"),
                "inter_tensor_duplicate",
                "inter_tensor",
                net,
            );
            f.detector_params = json!({ "checkLenBytes": checked, "minMatchRatio": 0.98 });
            f.title = if whole { format!("Duplicate tensor: {y} == {x}") } else { format!("Near-duplicate tensors ({}% match)", fixed(ratio * 100.0, 1)) };
            f.description = format!("{y} matches {x} on {}% of all {checked} bytes.", fixed(ratio * 100.0, 2));
            f.location = format!("{x} ↔ {y}");
            f.savings.gross_bytes = gross as u64;
            f.savings.overhead_bytes = over as u64;
            f.savings.baseline_bytes = b.print.stored_bytes;
            f.savings.overhead_note = if whole { "Tensor reference pointer" } else { "Sparse byte-diff patch" }.into();
            f.savings.codec_hint = if whole { "Deduplication" } else { "Delta patch" }.into();
            f.significance = significance((equal as f64 * 8.0).sqrt(), checked as u64, 1.0, "Byte-exact verification");
            f.metrics = json!({ "matchPct": format!("{}%", fixed(ratio * 100.0, 2)), "verifiedBytes": checked });
            out.push(f);
        }
    }
    Ok(())
}

/// Entropy of symbols, summed in order of first appearance.
fn symbol_entropy(symbols: impl Iterator<Item = i32>, total: usize) -> (f64, usize) {
    let mut index = HashMap::new();
    let mut counts = Vec::new();
    for s in symbols {
        let at = *index.entry(s).or_insert(counts.len());
        if at == counts.len() {
            counts.push(0u32);
        }
        counts[at] += 1;
    }
    (entropy(&counts, total as u64), counts.len())
}

/// How alike two tensors are at the sampled positions.
struct Likeness {
    values: f64,
    scales: f64,
    /// Share of equal signs; a dtype without a sign is never evidence of agreement.
    agreement: f64,
    z: f64,
}

fn likeness(x: &Sample, y: &Sample) -> Likeness {
    let z = |r: f64, n: usize| r.abs() * (n.saturating_sub(2) as f64).sqrt();
    let values = pearson(&x.values, &y.values);
    let scales = if x.scales.len().min(y.scales.len()) >= 16 { pearson(&x.scales, &y.scales) } else { 0.0 };
    let signs = x.signs.len().min(y.signs.len());
    let agreement = if signs >= 256 { x.signs.iter().zip(&y.signs).filter(|(p, q)| p == q).count() as f64 / signs as f64 } else { 0.5 };
    let sign_z = (agreement - 0.5).abs() / (0.25 / signs.max(1) as f64).sqrt();
    Likeness { values, scales, agreement, z: z(values, x.values.len()).max(z(scales, x.scales.len())).max(sign_z) }
}

struct Candidate<'r, 'a> {
    a: &'r Ready<'a>,
    b: &'r Ready<'a>,
    /// On the second sample.
    like: Likeness,
    score: f64,
}

/// What a pair is worth: measured on real bytes, or estimated from the sketches.
struct Priced {
    gross: f64,
    overhead: f64,
    baseline: f64,
    detector: &'static str,
    partition: String,
    title: String,
    description: String,
    hint: &'static str,
}

/// Up to `wanted` of `total` positions in 16 unbroken stretches from all over.
fn stretches(total: usize, wanted: usize) -> Vec<usize> {
    if total <= wanted {
        return (0..total).collect();
    }
    let len = wanted / 16;
    spread(total / len, 16, 5).flat_map(|k| k * len..(k + 1) * len).collect()
}

/// Two halves that are stretches of different places.
fn halves(at: &[usize]) -> [Vec<usize>; 2] {
    let len = at.len().div_ceil(16).max(1);
    [0, 1].map(|h| at.chunks(len).skip(h).step_by(2).flatten().copied().collect())
}

/// The measured gain in bits per symbol and, when it pays, its price.
///
/// Read in stretches from all over the tensors; the gain has to show in both halves of them.
fn verify(c: &Candidate, scale_dominant: bool) -> Result<(Option<f64>, Option<Priced>, usize)> {
    let (a, b) = (c.a.print, c.b.print);
    let readable = match (&a.data, &b.data) {
        (Stored::Quant(..), Stored::Quant(..)) => scale_dominant,
        (Stored::Quant(..), _) | (_, Stored::Quant(..)) => false,
        _ => a.dtype == b.dtype,
    };
    if a.label != b.label || !readable {
        return Ok((None, None, 0));
    }
    let (first, second) = (a.data.bytes()?, b.data.bytes()?);
    if first.len() != second.len() {
        return Ok((None, None, 0));
    }
    let target = a.stored_bytes.min(b.stored_bytes) as f64;
    match (&a.data, &b.data) {
        (Stored::Quant(spec, _), Stored::Quant(..)) if scale_dominant => {
            let at = stretches(second.len() / spec.block_bytes, 16_384);
            let (blocks, read) = (at.len(), at.len() * spec.block_bytes);
            let Some(field) = spec.field(Kind::Scale).filter(|_| blocks >= 32) else { return Ok((None, None, 0)) };
            let ordered = |d: &[u8], k: usize| {
                let at = k * spec.block_bytes + field.offset;
                i32::from(ordered_f16(u16::from_le_bytes([d[at], d[at + 1]])))
            };
            let measure = |at: &[usize]| {
                let (before, _) = symbol_entropy(at.iter().map(|&k| ordered(&second, k)), at.len());
                let delta = at.iter().map(|&k| {
                    let d = ordered(&second, k) - ordered(&first, k);
                    if d >= 0 { d * 2 } else { -d * 2 - 1 }
                });
                let (after, distinct) = symbol_entropy(delta, at.len());
                (before, after, distinct)
            };
            let (before, after, distinct) = measure(&at);
            let gain = before - after - RANS_LOSS;
            let holds = halves(&at).iter().all(|half| {
                let (before, after, _) = measure(half);
                before > after
            });
            let priced = (gain > 0.05 && holds).then(|| {
                let baseline = second.len() as f64 / spec.block_bytes as f64 * 2.0;
                Priced {
                    gross: gain / 16.0 * baseline,
                    overhead: (distinct.min(512) as f64 * 2.0 + (baseline / 65536.0).ceil() * 4.0 + 32.0).max(32.0),
                    baseline,
                    detector: "inter_tensor_scale_delta_verified",
                    partition: format!("{}:field:{}", b.name, field.name),
                    title: format!("Verified scale Δ: {} ↔ {} (r={}, −{} b)", a.name, b.name, fixed(c.like.scales, 2), fixed(gain, 2)),
                    description: format!(
                        "Verified on {} KB ({blocks} blocks): predicting B's F16 scale from A drops entropy from {} to {} bits/scale.",
                        fixed(read as f64 / 1024.0, 0),
                        fixed(before, 2),
                        fixed(after, 2)
                    ),
                    hint: "Cross-tensor scale Δ + rANS",
                }
            });
            Ok((Some(gain), priced, read))
        }
        _ => {
            let at = stretches(second.len(), 65_536);
            let read = at.len();
            let measure = |at: &[usize]| {
                let (mut plain, mut xored) = ([0u32; 256], [0u32; 256]);
                for &i in at {
                    plain[usize::from(second[i])] += 1;
                    xored[usize::from(first[i] ^ second[i])] += 1;
                }
                (entropy(&plain, at.len() as u64), entropy(&xored, at.len() as u64))
            };
            let (before, after) = measure(&at);
            let gain = before - after - RANS_LOSS;
            let holds = halves(&at).iter().all(|half| {
                let (before, after) = measure(half);
                before > after
            });
            let priced = (gain > 0.05 && holds).then(|| Priced {
                gross: gain / 8.0 * target,
                overhead: 64.0 + (target / 65536.0).ceil() * 4.0,
                baseline: target,
                detector: "inter_tensor_byte_xor_verified",
                partition: format!("{}:all", b.name),
                title: format!("Verified XOR Δ: {} ↔ {} (−{} b/B)", a.name, b.name, fixed(gain, 2)),
                description: format!(
                    "Verified on {} KB: B^A drops byte entropy from {} to {} bits/byte (r={}).",
                    fixed(read as f64 / 1024.0, 0),
                    fixed(before, 2),
                    fixed(after, 2),
                    fixed(c.like.values, 3)
                ),
                hint: "Cross-tensor byte XOR + rANS",
            });
            Ok((Some(gain), priced, read))
        }
    }
}

/// The price of a pair nothing was measured for.
fn estimate(c: &Candidate, scale_dominant: bool, sign_dominant: bool, inverted: bool) -> Priced {
    let (a, b) = (c.a.print, c.b.print);
    let c = &c.like;
    let target = a.stored_bytes.min(b.stored_bytes) as f64;
    let same = a.label == b.label;
    let linear = |r: f64| (-0.5 * (1.0 - r * r).max(1e-6).log2() - RANS_LOSS).max(0.0);
    let mut partition = format!("{}:all", b.name);
    if scale_dominant && same {
        let mut baseline = js_round(target * if a.dtype == "F32" { 0.25 } else { 0.04 });
        if let Stored::Quant(spec, _) = b.data
            && let Some(field) = spec.field(Kind::Scale)
        {
            partition = format!("{}:field:{}", b.name, field.name);
            baseline = target * field.len as f64 / spec.block_bytes as f64;
        }
        Priced {
            gross: baseline * (linear(c.scales) / 8.0).min(0.6),
            overhead: ((baseline / 65536.0).ceil() * 8.0 + 32.0).max(32.0),
            baseline,
            detector: "inter_tensor_scale_corr",
            partition,
            title: format!("Scale correlation: {} ↔ {} (r={})", a.name, b.name, fixed(c.scales, 2)),
            description: format!(
                "Block scales/exponents correlate strongly across tensors (Pearson r={}), allowing predictive residual coding of B's scales from A.",
                fixed(c.scales, 3)
            ),
            hint: "Cross-tensor scale Δ",
        }
    } else if sign_dominant {
        let matching = c.agreement.max(1.0 - c.agreement);
        let baseline = js_round(target * 0.12);
        Priced {
            gross: baseline * (1.0 - binary_entropy(matching) - RANS_LOSS).max(0.0),
            overhead: 48.0 + (baseline / 65536.0).ceil() * 4.0,
            baseline,
            detector: "inter_tensor_sign_corr",
            partition,
            title: if inverted {
                format!("Anti-correlated signs: {} ↔ {} ({}% inv)", a.name, b.name, fixed((1.0 - c.agreement) * 100.0, 1))
            } else {
                format!("Correlated signs: {} ↔ {} ({}% match)", a.name, b.name, fixed(c.agreement * 100.0, 1))
            },
            description: format!(
                "Sampled sign bits agree {}% of the time across matching coordinates, enabling XOR sign prediction.",
                fixed(c.agreement * 100.0, 1)
            ),
            hint: "Cross-tensor XOR signs",
        }
    } else {
        let cross = if same { String::new() } else { format!(", cross-format {}↔{}", a.label, b.label) };
        Priced {
            gross: linear(c.values) / 8.0 * target * 0.5,
            overhead: 64.0 + (target / 65536.0).ceil() * 8.0,
            baseline: target,
            // A scale or sign label stays when the pair is priced by its values.
            detector: if scale_dominant { "inter_tensor_scale_corr" } else { "inter_tensor_value_corr" },
            partition,
            title: format!("{} tensors: {} ↔ {} (r={})", if inverted { "Anti-correlated" } else { "Correlated" }, a.name, b.name, fixed(c.values, 2)),
            description: format!("Values/codes correlate at matching coordinates (Pearson r={}{cross}).", fixed(c.values, 3)),
            hint: "Linear predictor + residual rANS",
        }
    }
}

fn pairs(ready: &[Ready], model_bytes: u64, out: &mut Vec<Finding>) -> Result<()> {
    let shaped = ready.iter().filter(|r| r.print.stored_bytes >= 4096).map(|r| (r.print.shape, r));
    let mut candidates = Vec::new();
    for group in grouped(shaped) {
        for (i, &a) in group.iter().enumerate() {
            for &b in &group[i + 1..] {
                let (x, y) = (&a.print.sketch, &b.print.sketch);
                if !priority(a, b) || likeness(&x.first, &y.first).z < MIN_Z {
                    continue;
                }
                let like = likeness(&x.check, &y.check);
                if like.z < MIN_Z {
                    continue;
                }
                let score = like.z * (a.print.stored_bytes.min(b.print.stored_bytes).max(10) as f64).log10();
                candidates.push(Candidate { a, b, like, score });
            }
        }
    }
    candidates.sort_by(|x, y| y.score.total_cmp(&x.score));

    for (index, c) in candidates.iter().take(MAX_PAIRS).enumerate() {
        let (a, b) = (c.a.print, c.b.print);
        let scale_dominant = c.like.scales.abs() >= c.like.values.abs() && c.like.scales.abs() > 0.35;
        let sign_dominant = (c.like.agreement - 0.5).abs() > 0.14 && !scale_dominant;
        let inverted = if scale_dominant {
            c.like.scales < 0.0
        } else if sign_dominant {
            c.like.agreement < 0.5
        } else {
            c.like.values < 0.0
        };
        let (gain, measured, verified) = if index < MAX_VERIFIED { verify(c, scale_dominant)? } else { (None, None, 0) };
        // A measured loss overrides an optimistic sketch correlation.
        if gain.is_some() && measured.is_none() {
            continue;
        }
        let mut p = measured.unwrap_or_else(|| estimate(c, scale_dominant, sign_dominant, inverted));
        if sign_dominant && p.detector == "inter_tensor_value_corr" {
            p.detector = "inter_tensor_sign_corr";
        }
        let net = js_round(p.gross - p.overhead) as i64;
        if net < 64 {
            continue;
        }
        let family = format!("inter_{}:{}", if inverted { "inv" } else { "corr" }, c.a.role);
        let category = if inverted { "inversion" } else { "inter_tensor" };
        let mut f = pair_finding(c.a, c.b, model_bytes, format!("inter_pair:{}:{}", a.name, b.name), family, p.partition, p.detector, category, net);
        f.additive_to_field = p.detector == "inter_tensor_scale_delta_verified";
        f.detector_params = json!({ "minZThreshold": MIN_Z, "maxCandidatePairs": MAX_PAIRS, "verified": verified > 0 });
        f.title = p.title;
        f.description = p.description;
        f.location = format!("{} ↔ {} ({})", a.name, b.name, a.shape.iter().map(u64::to_string).collect::<Vec<_>>().join("×"));
        f.savings.gross_bytes = js_round(p.gross) as u64;
        f.savings.overhead_bytes = js_round(p.overhead) as u64;
        f.savings.baseline_bytes = js_round(p.baseline) as u64;
        f.savings.overhead_note = if verified > 0 { "Verified residual table + framing" } else { "Predictor coeffs + residual framing" }.into();
        f.savings.codec_hint = p.hint.into();
        let target = a.stored_bytes.min(b.stored_bytes) as f64;
        f.significance = if verified > 0 {
            significance(c.like.z, verified as u64, (verified as f64 / target.max(1.0)).min(1.0), "Verified window + sketch Z-test")
        } else {
            significance(c.like.z, 2048, 2048.0 / (target / 4.0).max(2048.0), "Independent-sample Pearson / sign Z-test")
        };
        let mut metrics = Map::new();
        metrics.insert("rValue".into(), fx(c.like.values, 4).into());
        metrics.insert("rScale".into(), fx(c.like.scales, 4).into());
        metrics.insert("signAgreePct".into(), format!("{}%", fixed(c.like.agreement * 100.0, 1)).into());
        if verified > 0 {
            metrics.insert("verifiedBytes".into(), verified.into());
        }
        if let Some(g) = gain {
            metrics.insert("verifiedGainBits".into(), fx(g, 4).into());
        }
        if let (Some(x), Some(y)) = (c.a.layer, c.b.layer) {
            metrics.insert("layerDelta".into(), x.abs_diff(y).into());
        }
        f.metrics = metrics.into();
        out.push(f);
    }
    Ok(())
}

const ROWS: usize = 48;
const COLS: usize = 256;

/// A square band of rows, sampled.
struct Band {
    bits: Vec<u16>,
    /// Values with the mean removed, scaled to unit length.
    unit: Vec<f32>,
    usable: bool,
}

fn band(data: &[u8], start: usize, rows: usize, width: usize) -> Band {
    let columns: Vec<usize> = spread(width, COLS, 7).collect();
    let bits: Vec<u16> = spread(rows, ROWS, 6)
        .flat_map(|r| columns.iter().map(move |&c| ((start + r) * width + c) * 2))
        .map(|at| u16::from_le_bytes([data[at], data[at + 1]]))
        .collect();
    let mut unit: Vec<f32> = bits
        .iter()
        .map(|&b| {
            let v = f32::from_bits(u32::from(b) << 16);
            if v.is_finite() { v } else { 0.0 }
        })
        .collect();
    let mean = unit.iter().map(|&v| f64::from(v)).sum::<f64>() / bits.len() as f64;
    let mut squares = 0.0;
    for v in &mut unit {
        *v = (f64::from(*v) - mean) as f32;
        squares += f64::from(*v) * f64::from(*v);
    }
    let norm = squares.sqrt();
    if norm > 0.0 {
        unit.iter_mut().for_each(|v| *v = (f64::from(*v) / norm) as f32);
    }
    let usable = norm > 0.0 && bits.iter().any(|&b| b != 0);
    Band { bits, unit, usable }
}

/// Bits saved per element by coding a field of `b` given the same field of `a`.
fn conditional_gain(a: &[u16], b: &[u16], range: usize, field: impl Fn(u16) -> usize) -> f64 {
    let (mut given, mut alone, mut joint) = (vec![0u32; range], vec![0u32; range], vec![0u32; range * range]);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (field(x), field(y));
        given[x] += 1;
        alone[y] += 1;
        joint[x * range + y] += 1;
    }
    let n = b.len() as f64;
    let mut conditional = 0.0;
    for (x, &count) in given.iter().enumerate().filter(|g| *g.1 > 0) {
        conditional += f64::from(count) / n * entropy(&joint[x * range..(x + 1) * range], u64::from(count));
    }
    // Miller-Madow: finer tables look better by chance.
    let used = |t: &[u32]| t.iter().filter(|&&c| c > 0).count() as f64;
    let chance = (used(&joint) - used(&given) - used(&alone) + 1.0) / (2.0 * n * std::f64::consts::LN_2);
    entropy(&alone, b.len() as u64) - conditional - chance.max(0.0)
}

#[derive(Default)]
struct Saved {
    sign: f64,
    exp: f64,
    elements: usize,
    /// Weights compared per band.
    cells: usize,
    z: f64,
    refs: Vec<usize>,
}

/// Stacks of square row bands (experts, heads) predicted from the same band of another tensor.
fn regions(prints: &[Print], model_bytes: u64, out: &mut Vec<Finding>) -> Result<()> {
    let eligible = prints.iter().filter(|p| matches!(p.data, Stored::Raw(_)) && p.dtype == "BF16" && p.shape.len() == 2).filter(|p| {
        let (h, w) = (p.shape[0], p.shape[1]);
        w >= 32 && h >= 2 * w && h % w == 0 && h / w <= 64
    });
    for group in grouped(eligible.map(|p| (p.shape, p))) {
        if group.len() < 2 {
            continue;
        }
        let (height, width) = (group[0].shape[0] as usize, group[0].shape[1] as usize);
        let bytes = group.iter().map(|p| p.data.bytes()).collect::<Result<Vec<_>>>()?;
        let bands: Vec<Vec<Band>> = bytes.iter().map(|b| (0..height / width).map(|g| band(b, g * width, width, width)).collect()).collect();
        let mut saved: Vec<Saved> = group.iter().map(|_| Saved::default()).collect();
        let mut order = Vec::new();
        for g in 0..height / width {
            let active: Vec<usize> = (0..group.len()).filter(|&i| bands[i][g].usable).collect();
            for &b in &active {
                let mut best = (None, 0f64);
                for &a in active.iter().filter(|&&a| a != b) {
                    let r: f64 = bands[a][g].unit.iter().zip(&bands[b][g].unit).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
                    if r.abs() > best.1.abs() {
                        best = (Some(a), r);
                    }
                }
                let (Some(a), r) = best else { continue };
                if r.abs() < 0.45 {
                    continue;
                }
                let (from, to) = (&bands[a][g].bits, &bands[b][g].bits);
                let sign = (conditional_gain(from, to, 2, |u| usize::from(u >> 15)) - 0.01).max(0.0);
                let exp = (conditional_gain(from, to, 256, |u| usize::from(u >> 7 & 0xff)) - 0.015).max(0.0);
                if sign <= 0.05 && exp <= 0.05 {
                    continue;
                }
                let elements = width * width;
                let s = &mut saved[b];
                if s.elements == 0 {
                    order.push(b);
                }
                s.sign += sign * elements as f64;
                s.exp += exp * elements as f64;
                s.elements += elements;
                s.cells = to.len();
                s.z = s.z.max(r.abs() * ((to.len() - 2) as f64).sqrt());
                if !s.refs.contains(&a) {
                    s.refs.push(a);
                }
            }
        }
        for b in order {
            let (p, s) = (group[b], &saved[b]);
            let stored = bytes[b].len();
            let refs = s.refs.iter().take(3).map(|&a| group[a].name).collect::<Vec<_>>().join(", ");
            let over = 256.0 + s.refs.len() as f64 * 128.0;
            let t = Tensor { name: p.name, encoding: p.label, bytes: stored as u64, model_bytes };
            let target = |kind: &str| {
                json!({ "tensorName": p.name, "viewMode": { "kind": kind }, "row": 0, "col": 0,
                    "region": { "row": 0, "col": 0, "height": height.min(512), "width": width.min(512) } })
            };
            let per_weight = |x: f64| x / s.elements as f64;
            let draft = |field: &str, detector: &'static str| Draft {
                id: format!("{}:{field}_inter_region", p.name),
                family: format!("{detector}:BF16"),
                partition: format!("{}:field:{field}", p.name),
                detector,
                category: "inter_tensor",
                overhead: over,
                z: s.z,
                samples: s.cells as u64,
                method: "Conditional entropy on aligned row-band samples",
                rounded_gross: true,
                ..Draft::default()
            };
            if s.sign / 8.0 > over + 16.0 {
                out.extend(finding(
                    &t,
                    Draft {
                        title: "BF16 cross-tensor sign predictor on correlated row bands".into(),
                        description: format!(
                            "Signs on {} elements correlate with same-shape reference tensors ({refs}); conditional sign coding saves {} bits/weight.",
                            s.elements,
                            fixed(per_weight(s.sign), 3)
                        ),
                        location: format!("{} · correlated row bands", p.name),
                        baseline: js_round(s.elements as f64 / 8.0),
                        gross: s.sign / 8.0,
                        overhead_note: "band map + shared sign context tables".into(),
                        codec_hint: "Cross-tensor sign XOR + rANS".into(),
                        coverage: (s.elements as f64 / (stored as f64 * 4.0).max(1.0)).min(1.0),
                        metrics: json!({ "correlatedBands": s.refs.len(), "savedBitsPerWeight": fx(per_weight(s.sign), 4) }),
                        target: target("sign"),
                        ..draft("sign", "float_sign_inter_region")
                    },
                ));
            }
            if s.exp / 8.0 > over + 16.0 {
                out.extend(finding(&t, Draft {
                    title: "BF16 cross-tensor exponent predictor on correlated row bands".into(),
                    description: format!(
                        "Exponents on {} elements correlate with same-shape reference tensors ({refs}); conditioning exponent entropy saves an extra {} bits/weight.",
                        s.elements,
                        fixed(per_weight(s.exp), 3)
                    ),
                    location: format!("{} · correlated row bands (exp)", p.name),
                    baseline: s.elements as f64,
                    gross: s.exp / 8.0,
                    overhead_note: "band map + cross-tensor exponent context table".into(),
                    codec_hint: "Cross-tensor exponent context + rANS".into(),
                    coverage: (s.elements as f64 / (stored as f64 * 2.0).max(1.0)).min(1.0),
                    metrics: json!({ "correlatedBands": s.refs.len(), "extraBitsPerWeight": fx(per_weight(s.exp), 4) }),
                    target: target("exp_value"),
                    additive: true,
                    ..draft("exp", "float_exp_inter_region")
                }));
            }
        }
    }
    Ok(())
}

pub(crate) fn analyze(prints: &[Print], model_bytes: u64) -> Result<Vec<Finding>> {
    let ready: Vec<Ready> = prints
        .iter()
        .map(|print| {
            let (layer, role) = layer_and_role(print.name);
            Ready { print, layer, role }
        })
        .collect();
    let mut out = Vec::new();
    duplicates(&ready, model_bytes, &mut out)?;
    pairs(&ready, model_bytes, &mut out)?;
    regions(prints, model_bytes, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{Print, Ready, Sketch, Stored, duplicates};

    fn print<'a>(name: &'a str, data: &'a [u8]) -> Print<'a> {
        Print {
            name,
            shape: &[256, 1024],
            label: "test",
            dtype: "BF16",
            stored_bytes: data.len() as u64,
            data: Stored::Raw(data),
            grid_mode: "raw",
            view: "raw_byte_value",
            sketch: Sketch::default(),
        }
    }

    fn dedup(prints: &[Print]) -> Vec<crate::report::Finding> {
        let ready: Vec<_> = prints.iter().map(|print| Ready { print, layer: None, role: "" }).collect();
        let mut out = vec![];
        duplicates(&ready, prints.iter().map(|p| p.stored_bytes).sum(), &mut out).unwrap();
        out
    }

    #[test]
    fn shared_prefix_does_not_make_whole_tensors_duplicates() {
        let first = vec![0u8; 512 * 1024];
        let mut second = first.clone();
        second[256 * 1024..].fill(1);
        assert!(dedup(&[print("a", &first), print("b", &second)]).is_empty());
    }

    #[test]
    fn raw_duplicates_are_checked_in_full() {
        let data = vec![7u8; 512 * 1024];
        let found = dedup(&[print("a", &data), print("b", &data)]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].metrics["verifiedBytes"], data.len());
        assert_eq!(found[0].savings.net_bytes, data.len() as u64 - 64);
    }

    #[test]
    fn identical_bytes_with_different_dtypes_are_not_tensor_duplicates() {
        let data = vec![7u8; 4096];
        let mut prints = [print("a", &data), print("b", &data)];
        prints[1].dtype = "F16";
        assert!(dedup(&prints).is_empty());
    }

    #[test]
    fn layers_are_read_from_names() {
        assert_eq!(super::layer_and_role("model.layers.12.mlp.weight"), (Some(12), "mlp.weight"));
        assert_eq!(super::layer_and_role("blk.0.ffn_up.weight"), (Some(0), "ffn_up.weight"));
        assert_eq!(super::layer_and_role("token_embd.weight"), (None, "token_embd.weight"));
    }
}
