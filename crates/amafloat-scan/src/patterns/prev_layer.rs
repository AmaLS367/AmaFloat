//! A tensor predicted from the same tensor of the layer before: `a · previous + b`.
//!
//! The saving is measured against the cheaper of storing the values as they are and predicting
//! them by their mean, so neither closeness nor being centred on zero counts as following.
//! Quantized weights are measured on their codes: the entropy of a code given where zero falls
//! on its grid, which a decoder knows anyway, against the same with the prediction added.

use rayon::prelude::*;
use serde_json::json;

use super::finding::{Draft, Tensor, finding};
use super::quant::Spec;
use super::stats::chi_to_z;
use crate::report::Finding;

/// Two `f32` coefficients.
const OVERHEAD: f64 = 8.0;

/// The values of a BF16 or F32 tensor.
pub(crate) struct Values {
    pub v: Vec<f32>,
    pub bf16: bool,
}

/// Position of a value in the order of its type's bit patterns, so residuals are integers.
fn order(x: f32, bf16: bool) -> i64 {
    let mut bits = x.to_bits();
    if bf16 {
        bits = (bits + 0x8000) >> 16;
    }
    let sign = if bf16 { 0x8000 } else { 0x8000_0000u32 };
    let magnitude = i64::from(bits & (sign - 1));
    if bits & sign != 0 { -magnitude } else { magnitude }
}

/// Bits to store the residuals: the entropy of their size class, then the class's bits and a sign.
fn cost(x: &Values, predicted: impl Iterator<Item = f64>) -> f64 {
    let mut classes = [0u64; 65];
    let mut plain = 0u64;
    for (&v, p) in x.v.iter().zip(predicted) {
        let class = 64 - (order(v, x.bf16) - order(p as f32, x.bf16)).unsigned_abs().leading_zeros();
        classes[class as usize] += 1;
        plain += u64::from(class);
    }
    let n = x.v.len() as f64;
    let entropy: f64 = classes.iter().filter(|&&c| c > 0).map(|&c| c as f64 * (n / c as f64).log2()).sum();
    entropy + plain as f64
}

/// Bits to store the values with no prediction: the entropy of sign and exponent, the
/// mantissa as it is.
fn plain_cost(x: &Values) -> f64 {
    let mantissa = if x.bf16 { 7 } else { 23 };
    let mut counts = [0u64; 512];
    for v in &x.v {
        counts[(v.to_bits() >> 23) as usize] += 1;
    }
    let n = x.v.len() as f64;
    counts.iter().filter(|&&c| c > 0).map(|&c| c as f64 * (n / c as f64).log2()).sum::<f64>() + n * f64::from(mantissa)
}

/// `a` and the two means of `current ≈ a · (previous - mx) + my`.
fn fit(previous: &[f32], current: &[f32]) -> (f64, f64, f64) {
    let mean = |v: &[f32]| v.par_iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
    let (mx, my) = (mean(previous), mean(current));
    let (xy, xx) = previous
        .par_iter()
        .zip(current)
        .map(|(&x, &y)| ((f64::from(x) - mx) * (f64::from(y) - my), (f64::from(x) - mx).powi(2)))
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    (if xx > 0.0 { xy / xx } else { 0.0 }, mx, my)
}

fn comparable(previous: &[f32], current: &[f32]) -> bool {
    current.len() >= 64 && previous.len() == current.len() && previous.par_iter().chain(current).all(|v| v.is_finite())
}

/// `t` describes `current`, the tensor the bytes are saved in; `previous` is its predictor.
pub(crate) fn analyze(t: &Tensor, previous_name: &str, previous: &Values, current: &Values) -> Option<Finding> {
    if previous.bf16 != current.bf16 || !comparable(&previous.v, &current.v) {
        return None;
    }
    let (a, mx, my) = fit(&previous.v, &current.v);
    // Whichever is cheaper without the previous layer.
    let alone = cost(current, std::iter::repeat(my)).min(plain_cost(current));
    let with = cost(current, previous.v.iter().map(|&x| my + a * (f64::from(x) - mx)));
    report(t, previous_name, current.v.len(), a, (alone - with) / 8.0, OVERHEAD, "residual cost against the cheaper of plain and mean-only")
}

/// Places of zero on the grid told apart, in half steps.
const ZEROS: usize = 64;
/// Predictions told apart, in half steps (wider for codes over 5 bits) around zero.
const PREDICTIONS: usize = 49;

/// `(bits, cells)` of codes under one table per context, corrected for tables that fit chance.
fn code_cost(counts: &[u32], levels: usize) -> (f64, usize) {
    let (mut bits, mut cells) = (0.0, 0);
    for row in counts.chunks(levels) {
        let n: f64 = row.iter().map(|&c| f64::from(c)).sum();
        let used = row.iter().filter(|&&c| c > 0).count();
        bits += row.iter().filter(|&&c| c > 0).map(|&c| f64::from(c) * (n / f64::from(c)).log2()).sum::<f64>();
        bits += used.saturating_sub(1) as f64 / (2.0 * std::f64::consts::LN_2);
        cells += used;
    }
    (bits, cells)
}

/// The same for `current` quantized by `spec` into `data`; `previous` may be of any type.
pub(crate) fn analyze_codes(t: &Tensor, previous_name: &str, previous: &[f32], current: &[f32], spec: &Spec, data: &[u8]) -> Option<Finding> {
    if !comparable(previous, current) {
        return None;
    }
    let (a, mx, my) = fit(previous, current);
    let levels = (spec.code_max - spec.code_min + 1) as usize;
    let per_step = (128.0 / levels as f64).min(2.0);
    let count = |mut counts: Vec<u32>, (b, x): (&[u8], &[f32])| {
        let mut codes = [0i16; 256];
        spec.native(b, &mut codes);
        let g = spec.grid(b);
        for (i, &x) in x.iter().enumerate() {
            let (step, base) = (f64::from(g.step[i / spec.group()]), f64::from(g.base[i / spec.group()]));
            // Casts send the NaN of an empty grid to 0.
            let zero = ((-base / step - f64::from(spec.code_min)) * 2.0).round().clamp(0.0, ZEROS as f64 - 1.0) as usize;
            let p = (my + a * (f64::from(x) - mx)) / step * per_step + (PREDICTIONS / 2) as f64;
            let p = p.round().clamp(0.0, PREDICTIONS as f64 - 1.0) as usize;
            let code = (codes[i] - spec.code_min).clamp(0, levels as i16 - 1) as usize;
            counts[(zero * PREDICTIONS + p) * levels + code] += 1;
        }
        counts
    };
    let size = ZEROS * PREDICTIONS * levels;
    let counts = data.par_chunks_exact(spec.block_bytes).zip(previous.par_chunks(spec.block_size)).with_min_len(4096).fold(|| vec![0u32; size], count).reduce(
        || vec![0u32; size],
        |mut a, b| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            a
        },
    );
    let mut plain = vec![0u32; ZEROS * levels];
    for (i, &c) in counts.iter().enumerate() {
        plain[i / levels / PREDICTIONS * levels + i % levels] += c;
    }
    let ((alone, few), (with, many)) = (code_cost(&plain, levels), code_cost(&counts, levels));
    // A byte per code length the prediction adds to the tables.
    let overhead = OVERHEAD + many.saturating_sub(few) as f64;
    report(t, previous_name, current.len(), a, (alone - with) / 8.0, overhead, "entropy of the codes with and without the prediction")
}

fn report(t: &Tensor, previous_name: &str, n: usize, a: f64, gain: f64, overhead: f64, method: &'static str) -> Option<Finding> {
    if gain <= 0.0 {
        return None;
    }
    let name = t.name;
    let mut f = finding(
        t,
        Draft {
            id: format!("{previous_name}:prev_layer:{name}"),
            partition: format!("{name}:all"),
            detector: "prev_layer",
            category: "inter_tensor",
            title: format!("{name} follows the previous layer"),
            description: format!("{name} ≈ a · {previous_name} + b; the residual takes {:.2} bits/weight less than without it.", gain * 8.0 / n as f64),
            location: format!("{previous_name} → {name}"),
            baseline: t.bytes as f64,
            gross: gain,
            overhead,
            overhead_note: "two coefficients, tables for codes".into(),
            codec_hint: "Predict from the previous layer, then code the residual".into(),
            z: chi_to_z(2.0 * std::f64::consts::LN_2 * 8.0 * gain, 2.0),
            samples: n as u64,
            coverage: 1.0,
            method,
            metrics: json!({ "scale": a, "savedBitsPerWeight": gain * 8.0 / n as f64 }),
            target: json!({ "tensorName": name, "ggufMode": "dequantized", "viewMode": { "kind": "exp_value" }, "row": 0, "col": 0 }),
            ..Draft::default()
        },
    )?;
    f.scope = "inter_tensor".into();
    f.secondary_tensor_name = Some(name.into());
    f.tensor_name = previous_name.into();
    f.member_count = 2;
    f.members = vec![previous_name.into(), name.into()];
    Some(f)
}
