//! AmaBits' pattern detectors: structure found and priced, with no codec yet (`potential`).

use rayon::prelude::*;
use std::collections::BTreeMap;

use amafloat_core::container::Payload;
use anyhow::{Context, Result};
use serde_json::json;

use crate::model::Model;
use crate::report::Finding;
use crate::shared_values::group_key;

mod aggregate;
mod amaf;
mod arith;
mod dtype;
mod exp_context;
mod finding;
mod float;
pub(crate) mod formula;
mod gguf;
mod hilo;
mod inter;
mod local_bits;
mod low_rank;
mod mantissa;
mod neuron;
mod patches;
mod prev_layer;
mod q3;
pub(crate) mod quant;
mod quant_grid;
mod row_sim;
mod stats;
mod tq1;

pub(crate) use aggregate::{Aggregate, Meta, aggregate};
use inter::{Print, Stored};

/// The block type of a quantized GGUF tensor.
pub(crate) fn spec_of(dtype: &str) -> Option<&'static quant::Spec> {
    quant::by_type(dtype.strip_prefix("ggml:")?.parse().ok()?)
}

/// Whether any detector reads tensors of this type.
pub(crate) fn scans(dtype: &str) -> bool {
    dtype.starts_with("amaf:") || spec_of(dtype).is_some() || dtype::dtype_of(dtype).is_some()
}

/// The label AmaBits gives a tensor's storage.
fn encoding_of(dtype: &str) -> &'static str {
    match dtype.strip_prefix("amaf:") {
        Some(coded) => amaf::label(coded),
        // AmaBits labels every uncoded tensor "raw".
        None => spec_of(dtype).map_or("raw", |s| s.name),
    }
}

/// One tensor's findings and, for comparisons with the others, its print.
type Scanned<'a> = (Vec<Finding>, Option<Print<'a>>);

fn detect_tensor<'a>(m: &'a Model, i: usize, total: u64) -> Result<Scanned<'a>> {
    let t = &m.tensors[i];
    let info = finding::Tensor { name: &t.name, encoding: encoding_of(&t.dtype), bytes: t.stored_bytes, model_bytes: total };
    let print = |dtype, data, grid_mode, view, sketch| {
        Some(Print { name: &t.name, shape: &t.shape, label: info.encoding, dtype, stored_bytes: t.stored_bytes, data, grid_mode, view, sketch })
    };
    let float = |d: &'static dtype::Dtype, data: &'a [u8]| {
        let found = float::analyze(d, &info, data, &t.shape);
        (found, print(d.id, Stored::Raw(data), "dequantized", "exp_value", float::sketch(d, data, &t.shape)))
    };
    if let Some(file) = m.amaf() {
        let entry = &file.manifest.tensors[i];
        let d = dtype::dtype_of(&entry.dtype);
        // Stored as is: the same bytes a safetensors file holds.
        if let (Payload::Raw { data }, Some(d)) = (&entry.payload, d) {
            return Ok(float(d, file.bytes(*data)?));
        }
        let found = amaf::analyze(file, entry, &info).with_context(|| entry.name.clone())?;
        // A reference to a base model has nothing to decode here.
        let own = !matches!(entry.payload, Payload::Same { .. } | Payload::Delta { .. });
        let data = Stored::Coded(file, entry);
        // Its sketch needs the decoded tensor: made later, one tensor at a time.
        return Ok((found, d.filter(|_| own).and_then(|d| print(d.id, data, "raw", "raw_byte_value", inter::Sketch::default()))));
    }
    Ok(match (spec_of(&t.dtype), dtype::dtype_of(&t.dtype)) {
        (Some(spec), _) => {
            let data = m.data(i);
            // AmaBits calls a quantized tensor F32, what it decodes to.
            (gguf::analyze(spec, &info, data, &t.shape), print("F32", Stored::Quant(spec, data), "scales", "exp_value", gguf::sketch(spec, data)))
        }
        (None, Some(d)) => float(d, m.data(i)),
        _ => (Vec::new(), None),
    })
}

/// The weights of a float tensor, raw or coded, or of a quantized one, and its stored type.
fn values(m: &Model, i: usize) -> Result<Option<(Vec<f32>, &str)>> {
    let t = &m.tensors[i];
    let owned;
    let (dtype, data) = match m.amaf() {
        Some(file) => {
            let entry = &file.manifest.tensors[i];
            let mut out = vec![0u8; entry.src_len() as usize];
            file.decode_tensor(entry, &mut out)?;
            owned = out;
            (entry.dtype.as_str(), owned.as_slice())
        }
        None => (t.dtype.as_str(), m.data(i)),
    };
    if let Some(spec) = spec_of(dtype) {
        return Ok(Some((spec.weights(data), dtype)));
    }
    let half = |f: fn(u16) -> f32| data.as_chunks::<2>().0.iter().map(|b| f(u16::from_le_bytes(*b))).collect::<Vec<_>>();
    let values = match dtype {
        "BF16" => half(|x| f32::from_bits(u32::from(x) << 16)),
        "F16" => half(|x| stats::f16_to_f32(x) as f32),
        "F32" => data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        _ => return Ok(None),
    };
    Ok(Some((values, dtype)))
}

fn matrix(m: &Model, i: usize) -> Result<Option<(Vec<f32>, usize, usize)>> {
    let &[rows, cols] = m.tensors[i].shape.as_slice() else { return Ok(None) };
    let (rows, cols) = (rows as usize, cols as usize);
    if !formula::searchable(rows, cols) {
        return Ok(None);
    }
    Ok(values(m, i)?.map(|(v, _)| (v, rows, cols)))
}

/// Mean square of the rounding error in a tensor's weights: 0 for floats.
fn grain(m: &Model, i: usize) -> f64 {
    spec_of(&m.tensors[i].dtype).map_or(0.0, |spec| quant::grain(spec, m.data(i)))
}

/// The first layer index in a tensor name.
fn layer_of(name: &str) -> Option<u64> {
    name.split('.').find_map(|s| s.parse().ok())
}

/// MLP matrices by the role they play for a neuron, in decoding order.
const MLP_ROLES: [(&[&str], bool); 3] =
    [(&["gate_proj", "w1", "ffn_gate"], false), (&["up_proj", "w3", "ffn_up"], false), (&["down_proj", "w2", "ffn_down"], true)];

/// The matrices of each MLP, matched neuron by neuron.
fn neurons(m: &Model, loaded: &[usize], total: u64) -> Result<Vec<Finding>> {
    let mut mlps: BTreeMap<String, [Option<usize>; 3]> = BTreeMap::new();
    for &i in loaded {
        let Some(base) = m.tensors[i].name.strip_suffix(".weight") else { continue };
        let Some((prefix, last)) = base.rsplit_once('.') else { continue };
        if let Some(role) = MLP_ROLES.iter().position(|r| r.0.contains(&last)) {
            mlps.entry(prefix.to_string()).or_default()[role] = Some(i);
        }
    }
    let mut out = Vec::new();
    for found in mlps.into_values() {
        let (mut names, mut sides, mut last) = (Vec::new(), Vec::new(), None);
        for (role, i) in found.into_iter().enumerate() {
            let Some(i) = i else { continue };
            let Some((values, rows, cols)) = matrix(m, i)? else { continue };
            names.push(m.tensors[i].name.as_str());
            sides.push(neuron::Side::new(&values, rows, cols, MLP_ROLES[role].1, grain(m, i)));
            last = Some(i);
        }
        let Some(last) = last else { continue };
        let t = &m.tensors[last];
        let info = finding::Tensor { name: &t.name, encoding: encoding_of(&t.dtype), bytes: t.stored_bytes, model_bytes: total };
        out.extend(neuron::analyze(&info, &names, &sides));
    }
    Ok(out)
}

/// Every tensor against the same tensor one layer down.
fn previous_layers(m: &Model, loaded: &[usize], total: u64) -> Result<Vec<Finding>> {
    let mut groups: BTreeMap<(String, &[u64]), Vec<(u64, usize)>> = BTreeMap::new();
    for &i in loaded {
        let t = &m.tensors[i];
        if let Some(layer) = layer_of(&t.name) {
            groups.entry((group_key(&t.name), t.shape.as_slice())).or_default().push((layer, i));
        }
    }
    let mut out = Vec::new();
    for mut members in groups.into_values() {
        members.sort_unstable();
        let mut previous: Option<(usize, prev_layer::Values, &str)> = None;
        for (_, i) in members {
            let Some((v, dtype)) = values(m, i)? else { break };
            let current = prev_layer::Values { v, bf16: dtype == "BF16" };
            if let Some((p, before, before_dtype)) = &previous {
                let t = &m.tensors[i];
                let info = finding::Tensor { name: &t.name, encoding: encoding_of(&t.dtype), bytes: t.stored_bytes, model_bytes: total };
                let name = &m.tensors[*p].name;
                out.extend(match spec_of(dtype) {
                    Some(spec) => prev_layer::analyze_codes(&info, name, &before.v, &current.v, spec, m.data(i)),
                    None if matches!(dtype, "BF16" | "F32") && dtype == *before_dtype => prev_layer::analyze(&info, name, before, &current),
                    None => None,
                });
            }
            previous = Some((i, current, dtype));
        }
    }
    Ok(out)
}

pub(crate) fn detect(m: &Model, device: Option<&dyn formula::Search>) -> Result<Aggregate> {
    let total = m.vram_model_bytes();
    let loaded: Vec<usize> = (0..m.tensors.len()).filter(|&i| !m.is_tied_copy(i)).collect();
    let scanned: Vec<Scanned> = loaded.par_iter().map(|&i| i).map(|i| detect_tensor(m, i, total)).collect::<Result<_>>()?;
    let (found, prints): (Vec<_>, Vec<_>) = scanned.into_iter().unzip();
    let mut prints: Vec<Print> = prints.into_iter().flatten().collect();
    for p in prints.iter_mut().filter(|p| matches!(p.data, Stored::Coded(..))) {
        if let Some(d) = dtype::dtype_of(p.dtype) {
            p.sketch = float::sketch(d, &p.data.bytes()?, p.shape);
        }
    }
    let inter = inter::analyze(&prints, total)?;
    let mut found: Vec<Vec<Finding>> = found;
    let mut not_searched = Vec::new();
    // One matrix at a time: the search itself runs on every core.
    for (&i, out) in loaded.iter().zip(&mut found) {
        let t = &m.tensors[i];
        let info = finding::Tensor { name: &t.name, encoding: encoding_of(&t.dtype), bytes: t.stored_bytes, model_bytes: total };
        if let Some((values, rows, cols)) = matrix(m, i)? {
            let grain = grain(m, i);
            let turned = formula::transpose(&values, rows, cols);
            out.extend(formula::analyze(&info, &values, &turned, rows, cols, grain, device)?);
            out.extend(formula::head_pairs(&info, &values, &turned, rows, cols, grain));
        } else if t.shape.len() > 1 {
            let why = match t.shape.as_slice() {
                &[rows, cols] if !formula::searchable(rows as usize, cols as usize) => "too large",
                [_, _] => "weights of this type are not read",
                _ => "not a matrix",
            };
            not_searched.push(json!({ "tensorName": t.name, "bytes": t.stored_bytes, "reason": why }));
        }
    }
    let meta: Vec<Meta> =
        loaded.iter().map(|&i| &m.tensors[i]).map(|t| Meta { name: t.name.clone(), encoding: encoding_of(&t.dtype), bytes: t.stored_bytes }).collect();
    let mut all = aggregate(found.into_iter().flatten().collect(), inter, &meta, total);
    all.not_searched = not_searched;
    // Listed beside AmaBits' totals, not added: its correlated-pair detector covers the same bytes.
    all.findings.extend(previous_layers(m, &loaded, total)?);
    all.findings.extend(neurons(m, &loaded, total)?);
    Ok(all)
}
