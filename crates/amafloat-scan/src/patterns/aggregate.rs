//! Model-wide pooling and non-overlapping totals (AmaBits `aggregator.ts`).

use std::collections::{HashMap, HashSet};

use serde_json::{Value, json};

use super::finding::significance;
use super::stats::js_round;
use crate::report::{Finding, Savings};

/// Name, encoding and stored bytes of a tensor.
pub(crate) struct Meta {
    pub name: String,
    pub encoding: &'static str,
    pub bytes: u64,
}

/// Keys in the order they first appeared, with their members.
fn group<T>(items: impl Iterator<Item = (String, T)>) -> Vec<(String, Vec<T>)> {
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut out: Vec<(String, Vec<T>)> = Vec::new();
    for (key, item) in items {
        let next = out.len();
        let at = *index.entry(key.clone()).or_insert(next);
        if at == next {
            out.push((key, Vec::new()));
        }
        out[at].1.push(item);
    }
    out
}

/// The whole-field finding an additive one was measured against.
fn compatible_base(detector: &str) -> Option<&'static str> {
    Some(match detector {
        "amaf_plane_markov" | "amaf_plane_signed_col_pred" => "amaf_plane_entropy",
        "amaf_stream_markov" => "amaf_stream_entropy",
        "amaf_stream_sym_context" | "amaf_stream_hi_context" | "amaf_stream_signed_col_pred" => "amaf_stream_huff_gap",
        "amaf_scale_delta_h" | "amaf_scale_delta_v" => "amaf_scale_entropy",
        d if d.starts_with("float_exp_") => "float_exp",
        "gguf_markov" => "gguf_field",
        "gguf_scale_min" => "gguf_min_entropy",
        d if d.starts_with("gguf_scale_") || d == "inter_tensor_scale_delta_verified" => "gguf_scale",
        "gguf_block_sym" => "gguf_native_skew",
        d if d.starts_with("gguf_native_") => "gguf_native_skew",
        _ => return None,
    })
}

struct Partition {
    key: String,
    baseline: u64,
    base: Option<usize>,
    additive: Option<usize>,
    net: u64,
    candidates: usize,
}

fn choose(key: String, members: &[usize], all: &[Finding]) -> Partition {
    let baseline = members.iter().map(|&i| all[i].savings.baseline_bytes).max().unwrap_or(0);
    let cap = js_round(baseline as f64 * 0.98) as u64;
    let mut best: Option<(u64, Option<usize>, Option<usize>)> = None;
    for &i in members {
        let extra = all[i].additive_to_field.then_some(i);
        let primary = match extra {
            None => Some(i),
            Some(e) => {
                compatible_base(&all[e].detector).and_then(|want| members.iter().copied().find(|&j| all[j].detector == want && !all[j].additive_to_field))
            }
        };
        let net = |x: Option<usize>| x.map_or(0, |j| all[j].savings.net_bytes);
        let total = (net(primary) + net(extra)).min(cap);
        if best.is_none_or(|b| total > b.0) {
            best = Some((total, primary, extra));
        }
    }
    let (net, base, additive) = best.unwrap_or((0, None, None));
    Partition { key, baseline, base, additive, net, candidates: members.len() }
}

/// Findings of one kind across tensors, sharing one table.
fn model_wide(per_tensor: &[Finding], model_bytes: u64) -> Vec<Finding> {
    let families = group(per_tensor.iter().filter(|f| !f.family_key.is_empty()).map(|f| (f.family_key.clone(), f)));
    let mut out = Vec::new();
    for (family, members) in families.into_iter().filter(|g| g.1.len() >= 2) {
        let count = members.len();
        let mut best = members[0];
        let (mut gross, mut baseline, mut samples, mut covered, mut z, mut largest) = (0u64, 0u64, 0u64, 0f64, 0f64, 0u64);
        for &m in &members {
            if m.savings.net_bytes > best.savings.net_bytes {
                best = m;
            }
            gross += m.savings.gross_bytes;
            baseline += m.savings.baseline_bytes;
            samples += m.significance["sampleCount"].as_u64().unwrap_or(0);
            covered += m.significance["coverageRatio"].as_f64().unwrap_or(0.0) * m.savings.baseline_bytes as f64;
            z += m.significance["zScore"].as_f64().unwrap_or(0.0);
            largest = largest.max(m.savings.overhead_bytes);
        }
        let framing = (baseline.max(1) as f64 / 65536.0).ceil() * 4.0;
        // Fixed zero counts share nothing: every tensor keeps its header.
        let fixed = best.detector == "gguf_tq1_fixed_zeros";
        let over = if fixed {
            members.iter().map(|m| m.savings.overhead_bytes).sum()
        } else {
            largest.max(js_round(largest as f64 * 1.15 + (count * 16) as f64 + framing) as u64)
        };
        let Some(net) = gross.checked_sub(over).filter(|&n| n >= 64) else { continue };
        let coverage = if baseline > 0 { covered / baseline as f64 } else { 0.0 };
        let key = format!("model:{family}");
        let mut detector_params = best.detector_params.clone();
        detector_params["memberCount"] = count.into();
        detector_params["amortized"] = (!fixed).into();
        let mut metrics = best.metrics.clone();
        metrics["tensors"] = count.into();
        metrics["bestTensor"] = best.tensor_name.clone().into();
        out.push(Finding {
            id: key.clone(),
            family_key: family,
            additive_to_field: best.additive_to_field,
            partition_key: key.clone(),
            overlap_group: key,
            detector: best.detector.clone(),
            detector_params,
            selected_in_non_overlapping: false,
            category: best.category.clone(),
            scope: "model_wide".into(),
            title: format!("{} (×{count} tensors)", best.title),
            description: if fixed {
                format!("Fixed zero count across {count} tensors. {}", best.description)
            } else {
                format!("Recurring across {count} tensors. Shared dictionary/model overhead amortizes per-tensor tables. Example: {}", best.description)
            },
            location: format!("{count} tensors · best: {}", best.location),
            tensor_name: best.tensor_name.clone(),
            secondary_tensor_name: None,
            member_count: count,
            savings: Savings {
                gross_bytes: gross,
                overhead_bytes: over,
                net_bytes: net,
                pct_of_tensor: if baseline > 0 { 100.0 * net as f64 / baseline as f64 } else { 0.0 },
                pct_of_model: 100.0 * net as f64 / model_bytes.max(1) as f64,
                baseline_bytes: baseline,
                overhead_note: if fixed { "One header per tensor".into() } else { format!("Shared table amortized across {count} tensors (+16 B/tensor)") },
                codec_hint: best.savings.codec_hint.clone(),
            },
            significance: significance(z / (count as f64).sqrt(), samples, coverage, &format!("Stouffer pooled Z (k={count})")),
            metrics,
            target: best.target.clone(),
            status: "potential".into(),
            encoding: best.encoding,
            vram_bytes: 0,
            members: members.iter().map(|m| m.tensor_name.clone()).collect(),
        });
    }
    out
}

/// Each tensor's best non-overlapping combination; marks the chosen findings.
fn account(findings: &mut [Finding], wide: &[Finding], meta: &[Meta], model_bytes: u64) -> (Value, u64) {
    let naive: u64 = findings.iter().map(|f| f.savings.net_bytes).sum();
    let inter: u64 = findings.iter().filter(|f| f.secondary_tensor_name.is_some() || f.detector.ends_with("_inter_region")).map(|f| f.savings.net_bytes).sum();
    let wide_sum: u64 = wide.iter().map(|f| f.savings.net_bytes).sum();
    let stored: HashMap<&str, &Meta> = meta.iter().map(|m| (m.name.as_str(), m)).collect();
    let mut encodings: Vec<(&str, usize, u64, u64)> = Vec::new();
    for m in meta {
        match encodings.iter_mut().find(|e| e.0 == m.encoding) {
            Some(e) => (e.1, e.2) = (e.1 + 1, e.2 + m.bytes),
            None => encodings.push((m.encoding, 1, m.bytes, 0)),
        }
    }

    let mut categories: HashMap<String, u64> = HashMap::new();
    let mut tensors: Vec<(u64, Value)> = Vec::new();
    let mut total = 0u64;
    for (name, members) in group(findings.iter().enumerate().map(|(i, f)| (f.secondary_tensor_name.clone().unwrap_or_else(|| f.tensor_name.clone()), i))) {
        let meta = stored[name.as_str()];
        let mut baseline = meta.bytes;
        let mut whole: Option<usize> = None;
        let mut parts = Vec::new();
        for &i in &members {
            baseline = baseline.max(findings[i].savings.baseline_bytes);
            if findings[i].partition_key.ends_with(":all") {
                // Whole-tensor transforms have no measured residual in common.
                if whole.is_none_or(|j| findings[i].savings.net_bytes > findings[j].savings.net_bytes) {
                    whole = Some(i);
                }
            } else {
                parts.push((findings[i].partition_key.clone(), i));
            }
        }
        let mut selected: Vec<Option<Partition>> = group(parts.into_iter()).into_iter().map(|(k, m)| Some(choose(k, &m, findings))).collect();
        // Native codes can span two fields: compare the joint stream with the best separate ones.
        for kind in ["field", "amaf"] {
            let prefix = format!("{name}:{kind}:");
            for at in 0..selected.len() {
                let Some((fields, joint)) = selected[at].as_ref().and_then(|p| p.key.strip_prefix(&prefix).map(|f| (f.to_string(), p.net))) else { continue };
                let fields: HashSet<String> = fields.split('+').map(|f| format!("{prefix}{f}")).collect();
                if fields.len() == 1 {
                    continue;
                }
                let split: u64 = selected.iter().flatten().filter(|p| fields.contains(&p.key)).map(|p| p.net).sum();
                if joint > split {
                    selected.iter_mut().filter(|p| p.as_ref().is_some_and(|p| fields.contains(&p.key))).for_each(|p| *p = None);
                } else {
                    selected[at] = None;
                }
            }
        }
        let selected: Vec<Partition> = selected.into_iter().flatten().collect();
        let split: u64 = selected.iter().map(|p| p.net).sum();
        let all = whole.map_or(0, |i| findings[i].savings.net_bytes);
        let chosen: Vec<usize> = if split >= all {
            let ids: HashSet<usize> = selected.iter().flat_map(|p| [p.base, p.additive]).flatten().collect();
            members.iter().copied().filter(|i| ids.contains(i)).collect()
        } else {
            whole.into_iter().collect()
        };
        let mut best = split.max(all);
        if baseline > 0 {
            best = best.min(js_round(baseline as f64 * 0.98) as u64);
        }
        for &i in &chosen {
            findings[i].selected_in_non_overlapping = true;
            *categories.entry(findings[i].category.clone()).or_default() += findings[i].savings.net_bytes;
        }
        total += best;
        if let Some(e) = encodings.iter_mut().find(|e| e.0 == meta.encoding) {
            e.3 += best;
        }
        let id = |x: Option<usize>| x.map(|i| findings[i].id.clone());
        let net = |x: Option<usize>| x.map_or(0, |i| findings[i].savings.net_bytes);
        tensors.push((best, json!({ "tensorName": name, "encodingLabel": meta.encoding, "baselineBytes": baseline, "findingCount": members.len(),
            "naiveSumNetBytes": members.iter().map(|&i| findings[i].savings.net_bytes).sum::<u64>(), "nonOverlappingNetBytes": best,
            "nonOverlappingPct": 100.0 * best as f64 / baseline.max(1) as f64,
            "selectedFindingIds": chosen.iter().map(|&i| findings[i].id.clone()).collect::<Vec<_>>(),
            "partitions": selected.iter().map(|p| json!({ "partitionKey": p.key, "baselineBytes": p.baseline, "baseFindingId": id(p.base), "baseNetBytes": net(p.base),
                "additiveFindingId": id(p.additive), "additiveNetBytes": net(p.additive), "combinedNetBytes": p.net, "candidateCount": p.candidates })).collect::<Vec<_>>() })));
    }

    total = total.min(js_round(model_bytes as f64 * 0.98) as u64);
    tensors.sort_by_key(|t| std::cmp::Reverse(t.0));
    encodings.sort_by_key(|e| std::cmp::Reverse(e.3));
    let pct = |part: u64, whole: u64| if whole > 0 { 100.0 * part as f64 / whole as f64 } else { 0.0 };
    let by_category: serde_json::Map<String, Value> =
        crate::report::CATEGORIES.iter().map(|&c| (c.to_string(), categories.get(c).copied().unwrap_or(0).into())).collect();
    let by_encoding: Vec<Value> = encodings
        .iter()
        .map(|&(label, count, baseline, saved)| json!({ "encodingLabel": label, "tensorCount": count, "baselineBytes": baseline, "nonOverlappingNetBytes": saved, "pctOfEncoding": pct(saved, baseline), "pctOfModel": pct(saved, model_bytes) }))
        .collect();
    let value = json!({ "rawSumPerTensorBytes": naive - inter, "rawSumInterTensorBytes": inter, "rawSumModelWideBytes": wide_sum, "rawSumAllFindingsBytes": naive + wide_sum,
        "nonOverlappingTotalBytes": total, "nonOverlappingTotalPct": pct(total, model_bytes), "overlapRemovedBytes": (naive + wide_sum).saturating_sub(total),
        "byCategoryNonOverlapping": by_category, "byEncoding": by_encoding, "byTensor": tensors.into_iter().map(|t| t.1).collect::<Vec<_>>() });
    (value, total)
}

pub(crate) struct Aggregate {
    /// Model-wide and per-tensor findings, largest first.
    pub findings: Vec<Finding>,
    pub accounting: Value,
    pub non_overlapping: u64,
    /// Tensors no formula was searched in, with the reason.
    pub not_searched: Vec<Value>,
}

pub(crate) fn aggregate(mut per_tensor: Vec<Finding>, inter: Vec<Finding>, meta: &[Meta], model_bytes: u64) -> Aggregate {
    let mut findings = model_wide(&per_tensor, model_bytes);
    // Only findings of single tensors pool into model-wide ones.
    per_tensor.extend(inter);
    let (accounting, non_overlapping) = account(&mut per_tensor, &findings, meta, model_bytes);
    findings.append(&mut per_tensor);
    let z = |f: &Finding| f.significance["zScore"].as_f64().unwrap_or(0.0);
    findings.sort_by(|a, b| b.savings.net_bytes.cmp(&a.savings.net_bytes).then_with(|| z(b).total_cmp(&z(a))));
    Aggregate { findings, accounting, non_overlapping, not_searched: Vec::new() }
}
