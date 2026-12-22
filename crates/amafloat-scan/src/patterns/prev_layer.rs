//! A tensor predicted from the same tensor of the layer before: `a · previous + b`.
//!
//! The saving is measured against the cheaper of storing the values as they are and predicting
//! them by their mean, so neither closeness nor being centred on zero counts as following.

use serde_json::json;

use super::finding::{Draft, Tensor, finding};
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

/// `t` describes `current`, the tensor the bytes are saved in; `previous` is its predictor.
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

pub(crate) fn analyze(t: &Tensor, previous_name: &str, previous: &Values, current: &Values) -> Option<Finding> {
    let n = current.v.len();
    if n < 64 || previous.v.len() != n || previous.bf16 != current.bf16 || previous.v.iter().chain(&current.v).any(|v| !v.is_finite()) {
        return None;
    }
    let mean = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64;
    let (mx, my) = (mean(&previous.v), mean(&current.v));
    let (mut xy, mut xx) = (0.0, 0.0);
    for (&x, &y) in previous.v.iter().zip(&current.v) {
        xy += (f64::from(x) - mx) * (f64::from(y) - my);
        xx += (f64::from(x) - mx).powi(2);
    }
    let a = if xx > 0.0 { xy / xx } else { 0.0 };
    // Whichever is cheaper without the previous layer.
    let alone = cost(current, std::iter::repeat(my)).min(plain_cost(current));
    let with = cost(current, previous.v.iter().map(|&x| my + a * (f64::from(x) - mx)));
    let gain = (alone - with) / 8.0;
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
            description: format!("{name} ≈ a · {previous_name} + b; the residual takes {:.2} bits/weight less than around the mean.", gain * 8.0 / n as f64),
            location: format!("{previous_name} → {name}"),
            baseline: t.bytes as f64,
            gross: gain,
            overhead: OVERHEAD,
            overhead_note: "two coefficients".into(),
            codec_hint: "Predict from the previous layer, then code the residual".into(),
            z: chi_to_z(2.0 * std::f64::consts::LN_2 * 8.0 * gain, 2.0),
            samples: n as u64,
            coverage: 1.0,
            method: "residual cost against the cheaper of plain and mean-only",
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
