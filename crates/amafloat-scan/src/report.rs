//! JSON report with the field names of AmaBits' `ScanReport`.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Value, json};

use crate::Hit;
use crate::model::{Format, Model};
use crate::patterns::Aggregate;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Savings {
    pub gross_bytes: u64,
    pub overhead_bytes: u64,
    pub net_bytes: u64,
    pub pct_of_tensor: f64,
    pub pct_of_model: f64,
    pub baseline_bytes: u64,
    pub overhead_note: String,
    pub codec_hint: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Finding {
    pub id: String,
    /// Findings of one family are pooled into a model-wide one.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub family_key: String,
    pub additive_to_field: bool,
    pub partition_key: String,
    pub overlap_group: String,
    pub detector: String,
    pub detector_params: Value,
    pub selected_in_non_overlapping: bool,
    pub category: String,
    pub scope: String,
    pub title: String,
    pub description: String,
    pub location: String,
    pub tensor_name: String,
    /// The tensor an inter-tensor finding saves bytes in; `tensor_name` is what predicts it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secondary_tensor_name: Option<String>,
    pub member_count: usize,
    pub savings: Savings,
    pub significance: Value,
    pub metrics: Value,
    pub target: Value,
    /// `encoded`: coded and decoded bit for bit, bytes counted (not yet measured on a GPU).
    /// `disk`: saves file size only.
    pub status: String,
    #[serde(skip)]
    pub encoding: &'static str,
    pub vram_bytes: u64,
    pub members: Vec<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScanReport {
    pub schema_version: &'static str,
    pub generated_at: String,
    pub model_name: String,
    pub format_label: &'static str,
    pub depth: &'static str,
    pub tensors_scanned: usize,
    pub tensors_skipped: usize,
    pub skipped_stored_bytes: u64,
    pub total_model_bytes: u64,
    pub bytes_read: u64,
    pub duration_ms: u64,
    pub peak_tracked_ram_bytes: u64,
    pub total_findings_unfiltered: usize,
    pub detector_config: Value,
    pub overlap_accounting: Value,
    pub findings: Vec<Finding>,
    pub summary: Value,
}

pub(crate) const CATEGORIES: [&str; 10] =
    ["repetition", "symmetry", "periodicity", "inversion", "spatial", "inter_tensor", "bit_plane", "quant_code", "scale", "structure"];

fn pct(part: u64, whole: u64) -> f64 {
    part as f64 * 100.0 / whole.max(1) as f64
}

/// `YYYY-MM-DDTHH:MM:SSZ` (civil-from-days, H. Hinnant).
fn now() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let z = secs / 86_400 + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", secs / 3600 % 24, secs / 60 % 60, secs % 60)
}

fn finding(m: &Model, h: Hit, total: u64) -> Finding {
    let vram = h.vram();
    let net = h.baseline - vram;
    let members: Vec<String> = h.members.iter().map(|&i| m.tensors[i].name.clone()).collect();
    let first = members[0].clone();
    let n: u64 = h.members.iter().map(|&i| m.tensors[i].shape.iter().product::<u64>()).sum();
    let key = format!("{}:all", h.group);
    let mut metrics = h.metrics;
    metrics["dataBytes"] = h.data_bytes.into();
    metrics["tableBytes"] = h.table_bytes.into();
    metrics["scratchBytes"] = h.scratch_bytes.into();
    let view = match h.detector {
        "shared_dict" => "exp_value",
        "lo_given_hi" => "raw_byte_value",
        "block_huffman" | "block_rans" if h.category == "bit_plane" => "raw_byte_value",
        _ => "native_code_value",
    };
    let mut target = json!({ "tensorName": first, "viewMode": { "kind": view }, "row": 0, "col": 0 });
    if m.format == Format::Gguf {
        target["ggufMode"] = json!("raw");
    }
    Finding {
        id: format!("{}:{}", h.detector, h.group),
        family_key: String::new(),
        additive_to_field: false,
        partition_key: key.clone(),
        overlap_group: key,
        detector: h.detector.into(),
        detector_params: h.params,
        selected_in_non_overlapping: true,
        category: h.category.into(),
        scope: if members.len() > 1 { "inter_tensor" } else { "tensor" }.into(),
        title: h.title,
        description: h.description,
        location: h.group,
        tensor_name: first,
        secondary_tensor_name: None,
        member_count: members.len(),
        savings: Savings {
            gross_bytes: h.baseline - h.data_bytes,
            overhead_bytes: h.table_bytes + h.scratch_bytes,
            net_bytes: net,
            pct_of_tensor: pct(net, h.baseline),
            pct_of_model: pct(net, total),
            baseline_bytes: h.baseline,
            overhead_note: "tables and decode scratch buffer (offsets are part of the data)".into(),
            codec_hint: h.detector.into(),
        },
        significance: json!({ "zScore": 0.0, "log10P": 0.0, "pDisplay": "exact", "sampleCount": n, "coverageRatio": 1.0, "exact": true, "tier": "extreme", "method": "exact encode and decode" }),
        metrics,
        target,
        status: "encoded".into(),
        encoding: h.encoding,
        vram_bytes: vram,
        members,
    }
}

/// Equal stored embedding/head bytes may be stored once on disk, independently of allocation.
fn tied_copy(m: &Model) -> Option<Finding> {
    let (copy, source) = m.duplicate_embeddings?;
    if m.amaf().is_some_and(|f| f.manifest.tensors[copy].shares_storage(&f.manifest.tensors[source])) {
        return None;
    }
    let (from, to) = (&m.tensors[source], &m.tensors[copy]);
    let bytes = to.stored_bytes;
    let key = format!("{}:disk", to.name);
    Some(Finding {
        id: format!("tied_copy:{}", to.name),
        family_key: String::new(),
        additive_to_field: false,
        partition_key: key.clone(),
        overlap_group: key,
        detector: "tied_copy".into(),
        detector_params: json!({}),
        selected_in_non_overlapping: false,
        category: "inter_tensor".into(),
        scope: "inter_tensor".into(),
        title: format!("Equal weights stored twice: {} == {}", to.name, from.name),
        description: if m.tied == Some((copy, source)) {
            "The configured runtime loads one copy; storing it once also saves disk and download."
        } else {
            "Equal bytes can share file storage; runtime allocations remain separate unless explicitly tied."
        }
        .into(),
        location: format!("{} ↔ {}", from.name, to.name),
        tensor_name: from.name.clone(),
        secondary_tensor_name: Some(to.name.clone()),
        member_count: 2,
        savings: Savings {
            gross_bytes: bytes,
            overhead_bytes: 0,
            net_bytes: bytes,
            pct_of_tensor: 100.0,
            pct_of_model: pct(bytes, m.vram_model_bytes()),
            baseline_bytes: bytes,
            overhead_note: "a manifest entry pointing at the same sections".into(),
            codec_hint: "store once".into(),
        },
        significance: json!({ "zScore": 0.0, "log10P": 0.0, "pDisplay": "exact", "sampleCount": to.shape.iter().product::<u64>(), "coverageRatio": 1.0, "exact": true, "tier": "extreme", "method": "byte comparison" }),
        metrics: json!({}),
        target: json!({ "tensorName": to.name, "viewMode": { "kind": "raw_byte_value" }, "row": 0, "col": 0 }),
        status: "disk".into(),
        encoding: "tied",
        vram_bytes: 0,
        members: vec![from.name.clone(), to.name.clone()],
    })
}

pub(crate) fn build(m: &Model, hits: Vec<Hit>, patterns: Option<Aggregate>, started: Instant) -> ScanReport {
    let total = m.vram_model_bytes();
    let depth = if patterns.is_some() { "deep" } else { "codecs" };
    let skipped: Vec<_> = (0..m.tensors.len())
        .filter(|&i| !m.is_tied_copy(i))
        .map(|i| &m.tensors[i])
        .filter(|t| {
            crate::kind_of(&t.dtype).is_none()
                && t.dtype != "F32"
                && t.dtype != crate::LOW_BYTE_ENCODING
                && !(patterns.is_some() && crate::patterns::scans(&t.dtype))
        })
        .collect();
    let skipped_bytes: u64 = skipped.iter().map(|t| t.stored_bytes).sum();
    let mut findings: Vec<Finding> = hits.into_iter().map(|h| finding(m, h, total)).collect();
    findings.sort_by(|a, b| b.savings.net_bytes.cmp(&a.savings.net_bytes).then_with(|| a.id.cmp(&b.id)));

    let net: u64 = findings.iter().map(|f| f.savings.net_bytes).sum();
    let top = findings.first().map_or(0, |f| f.savings.net_bytes);
    let by_category = |value: fn(&Finding) -> u64| -> Value {
        CATEGORIES
            .iter()
            .map(|&c| (c.to_string(), json!(findings.iter().filter(|f| f.category == c).map(value).sum::<u64>())))
            .collect::<serde_json::Map<_, _>>()
            .into()
    };
    let by_tensor: Vec<Value> = findings
        .iter()
        .map(|f| {
            json!({ "tensorName": f.location, "encodingLabel": f.encoding, "baselineBytes": f.savings.baseline_bytes, "findingCount": 1,
                "naiveSumNetBytes": f.savings.net_bytes, "nonOverlappingNetBytes": f.savings.net_bytes, "nonOverlappingPct": f.savings.pct_of_tensor,
                "selectedFindingIds": [f.id], "partitions": [{ "partitionKey": f.partition_key, "baselineBytes": f.savings.baseline_bytes, "baseFindingId": f.id,
                "baseNetBytes": f.savings.net_bytes, "additiveFindingId": null, "additiveNetBytes": 0, "combinedNetBytes": f.savings.net_bytes, "candidateCount": 1 }] })
        })
        .collect();
    let mut encodings: Vec<&str> = findings.iter().map(|f| f.encoding).collect();
    encodings.sort_unstable();
    encodings.dedup();
    let by_encoding: Vec<Value> = encodings
        .iter()
        .map(|&e| {
            let of = || findings.iter().filter(move |f| f.encoding == e);
            let baseline: u64 = of().map(|f| f.savings.baseline_bytes).sum();
            let saved: u64 = of().map(|f| f.savings.net_bytes).sum();
            json!({ "encodingLabel": e, "tensorCount": of().map(|f| f.member_count).sum::<usize>(), "baselineBytes": baseline,
                "nonOverlappingNetBytes": saved, "pctOfEncoding": pct(saved, baseline), "pctOfModel": pct(saved, total) })
        })
        .collect();

    let mut overlap_accounting = json!({ "rawSumPerTensorBytes": 0, "rawSumInterTensorBytes": net, "rawSumModelWideBytes": 0, "rawSumAllFindingsBytes": net,
        "nonOverlappingTotalBytes": net, "nonOverlappingTotalPct": pct(net, total), "overlapRemovedBytes": 0,
        "byCategoryNonOverlapping": by_category(|f| f.savings.net_bytes), "byEncoding": by_encoding, "byTensor": by_tensor });
    let mut summary = json!({ "totalPotentialNetBytes": net, "totalPotentialPct": pct(net, total), "topIndependentEstimateBytes": top,
        "topIndependentEstimatePct": pct(top, total), "categoryCounts": by_category(|_| 1) });
    // Bytes a codec really saves are reported apart from what patterns promise.
    summary["vramNetBytes"] = net.into();
    summary["vramNetPct"] = pct(net, total).into();
    if let Some(p) = patterns {
        let all: u64 = p.accounting["rawSumAllFindingsBytes"].as_u64().unwrap_or(0);
        summary["totalPotentialNetBytes"] = all.into();
        summary["totalPotentialPct"] = pct(all, total).into();
        summary["topIndependentEstimateBytes"] = p.non_overlapping.into();
        summary["notSearched"] = p.not_searched.clone().into();
        summary["topIndependentEstimatePct"] = pct(p.non_overlapping, total).into();
        overlap_accounting = p.accounting;
        findings.extend(p.findings);
        summary["categoryCounts"] =
            CATEGORIES.iter().map(|&c| (c.to_string(), json!(findings.iter().filter(|f| f.category == c).count()))).collect::<serde_json::Map<_, _>>().into();
    }

    findings.extend(tied_copy(m));

    ScanReport {
        schema_version: "1.0.0",
        generated_at: now(),
        model_name: m.name.clone(),
        format_label: match m.format {
            Format::Gguf => "GGUF",
            Format::Safetensors => "Safetensors",
            Format::Amaf => "AMAF",
        },
        depth,
        tensors_scanned: m.tensors.len() - skipped.len() - usize::from(m.tied.is_some()),
        tensors_skipped: skipped.len(),
        skipped_stored_bytes: skipped_bytes,
        total_model_bytes: total,
        bytes_read: total - skipped_bytes,
        duration_ms: started.elapsed().as_millis() as u64,
        peak_tracked_ram_bytes: m.tensors.iter().map(|t| t.stored_bytes).max().unwrap_or(0),
        total_findings_unfiltered: findings.len(),
        detector_config: json!({ "depth": depth, "allocationPolicy": match m.allocation { crate::allocation::AllocationPolicy::Separate => "separate", crate::allocation::AllocationPolicy::TiedEmbeddings => "tied_embeddings" }, "maxChunkBytes": 0, "maxSampleBytesPerTensor": "all", "maxFindings": "unlimited", "minZThreshold": 0,
            "ransInefficiencyBitsPerSym": 0, "framingBytesPer64KB": 0, "minNetBytes": 1, "nativeCodeMaxBlocksPerTensor": 0, "hashTableMaxEntries": 0,
            "scaleLags": [], "codeLags": [], "signLags": [], "interTensorMaxCandidatePairs": 0, "enabledDetectors": ["shared_dict", "block_huffman", "block_rans", "lo_given_hi"] }),
        overlap_accounting,
        summary,
        findings,
    }
}
