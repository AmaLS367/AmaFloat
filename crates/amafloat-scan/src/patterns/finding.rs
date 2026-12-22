//! A pattern found in one tensor, priced as AmaBits prices it: an estimate, not a codec.

use serde_json::{Value, json};

use super::stats::{MIN_Z, js_round, log10_p, p_display};
use crate::report::{Finding, Savings};

/// What every finding of one tensor shares.
pub(crate) struct Tensor<'a> {
    pub name: &'a str,
    pub encoding: &'static str,
    pub bytes: u64,
    pub model_bytes: u64,
}

#[derive(Default)]
pub(crate) struct Draft {
    pub id: String,
    pub family: String,
    pub partition: String,
    pub detector: &'static str,
    pub category: &'static str,
    pub title: String,
    pub description: String,
    pub location: String,
    pub baseline: f64,
    pub gross: f64,
    pub overhead: f64,
    pub overhead_note: String,
    pub codec_hint: String,
    pub z: f64,
    pub samples: u64,
    pub coverage: f64,
    pub method: &'static str,
    pub metrics: Value,
    pub target: Value,
    /// Adds to the best whole-field finding instead of replacing it.
    pub additive: bool,
    /// The vector predictors round the gross figure before the overhead is taken off.
    pub rounded_gross: bool,
}

/// What a detector was run with, as AmaBits records it.
fn params(detector: &str) -> Value {
    let delta = |predictor: &str| json!({ "predictor": predictor, "minGainBits": 0.08 });
    match detector {
        "gguf_scale_delta_h" => delta("left"),
        "gguf_scale_delta_v" => delta("up"),
        "gguf_scale_delta_2d" => delta("avg_left_up"),
        "gguf_scale_mirror_sym" => json!({ "axis": "horizontal" }),
        "gguf_scale_dup_rows" => json!({ "minDupFrac": 0.01 }),
        "gguf_inverted_blocks" => json!({ "minInvFrac": 0.005 }),
        _ => json!({ "minZThreshold": MIN_Z, "ransInefficiencyBitsPerSym": super::stats::RANS_LOSS, "minNetBytes": 16 }),
    }
}

pub(crate) fn significance(z: f64, samples: u64, coverage: f64, method: &str) -> Value {
    let z = if z.is_finite() && z > 0.0 { z } else { 0.0 };
    let log10 = log10_p(z);
    let coverage = coverage.clamp(0.0, 1.0);
    let tier = if z >= 10.0 {
        "extreme"
    } else if z >= 6.0 {
        "high"
    } else {
        "moderate"
    };
    json!({ "zScore": z, "log10P": log10, "pDisplay": p_display(log10), "sampleCount": samples, "coverageRatio": coverage, "exact": coverage >= 0.9995, "tier": tier, "method": method })
}

/// `None` when the finding is not significant or saves under 16 bytes.
pub(crate) fn finding(t: &Tensor, d: Draft) -> Option<Finding> {
    let gross = d.gross.max(0.0).min(d.baseline);
    let over = js_round(d.overhead).max(1.0);
    let net = if d.rounded_gross { js_round(gross) - over } else { js_round(gross - over) };
    if !(net >= 16.0 && d.z.is_finite() && d.z >= MIN_Z) {
        return None;
    }
    Some(Finding {
        id: d.id,
        family_key: d.family,
        additive_to_field: d.additive,
        partition_key: d.partition.clone(),
        overlap_group: d.partition,
        detector: d.detector.into(),
        detector_params: params(d.detector),
        selected_in_non_overlapping: false,
        category: d.category.into(),
        scope: "tensor".into(),
        title: d.title,
        description: d.description,
        location: d.location,
        tensor_name: t.name.into(),
        secondary_tensor_name: None,
        member_count: 1,
        savings: Savings {
            gross_bytes: js_round(gross) as u64,
            overhead_bytes: over as u64,
            net_bytes: net as u64,
            pct_of_tensor: 100.0 * net / t.bytes.max(1) as f64,
            pct_of_model: 100.0 * net / t.model_bytes.max(1) as f64,
            baseline_bytes: js_round(d.baseline) as u64,
            overhead_note: d.overhead_note,
            codec_hint: d.codec_hint,
        },
        significance: significance(d.z, d.samples, d.coverage, d.method),
        metrics: d.metrics,
        target: d.target,
        status: "potential".into(),
        encoding: t.encoding,
        vram_bytes: 0,
        members: vec![t.name.into()],
    })
}
