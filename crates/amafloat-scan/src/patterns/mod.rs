//! AmaBits' pattern detectors: structure found and priced, with no codec yet (`potential`).

use rayon::prelude::*;
use std::collections::BTreeMap;

use amafloat_core::container::Payload;
use anyhow::{Context, Result};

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
mod formula;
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
        let (found, sketch) = amaf::analyze(file, entry, &info).with_context(|| entry.name.clone())?;
        let data = Stored::Coded(amaf::first_section(file, entry)?);
        return Ok((found, d.and_then(|d| print(d.id, data, "raw", "raw_byte_value", sketch))));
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

/// The values of a BF16, FP16 or F32 tensor, raw or coded, and its stored type.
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

/// The first layer index in a tensor name.
fn layer_of(name: &str) -> Option<u64> {
    name.split('.').find_map(|s| s.parse().ok())
}

/// MLP matrices by the role they play for a neuron, in decoding order.
const MLP_ROLES: [(&[&str], bool); 3] = [(&["gate_proj", "w1"], false), (&["up_proj", "w3"], false), (&["down_proj", "w2"], true)];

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
            sides.push(neuron::Side::new(&values, rows, cols, MLP_ROLES[role].1));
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
    let read = |i: usize| -> Result<Option<prev_layer::Values>> {
        Ok(values(m, i)?.and_then(|(v, dtype)| matches!(dtype, "BF16" | "F32").then(|| prev_layer::Values { v, bf16: dtype == "BF16" })))
    };
    let mut out = Vec::new();
    for mut members in groups.into_values() {
        members.sort_unstable();
        let mut previous: Option<(usize, prev_layer::Values)> = None;
        for (_, i) in members {
            let Some(current) = read(i)? else { break };
            if let Some((p, before)) = &previous {
                let t = &m.tensors[i];
                let info = finding::Tensor { name: &t.name, encoding: encoding_of(&t.dtype), bytes: t.stored_bytes, model_bytes: total };
                out.extend(prev_layer::analyze(&info, &m.tensors[*p].name, before, &current));
            }
            previous = Some((i, current));
        }
    }
    Ok(out)
}

pub(crate) fn detect(m: &Model) -> Result<Aggregate> {
    let total = m.vram_model_bytes();
    let loaded: Vec<usize> = (0..m.tensors.len()).filter(|&i| !m.is_tied_copy(i)).collect();
    let scanned: Vec<Scanned> = loaded.par_iter().map(|&i| i).map(|i| detect_tensor(m, i, total)).collect::<Result<_>>()?;
    let (found, prints): (Vec<_>, Vec<_>) = scanned.into_iter().unzip();
    let prints: Vec<Print> = prints.into_iter().flatten().collect();
    let inter = inter::analyze(&prints, total);
    let mut found: Vec<Vec<Finding>> = found;
    // One matrix at a time: the search itself runs on every core.
    for (&i, out) in loaded.iter().zip(&mut found) {
        let t = &m.tensors[i];
        let info = finding::Tensor { name: &t.name, encoding: encoding_of(&t.dtype), bytes: t.stored_bytes, model_bytes: total };
        if let Some((values, rows, cols)) = matrix(m, i)? {
            out.extend(formula::analyze(&info, &values, rows, cols));
            out.extend(formula::head_pairs(&info, &values, rows, cols));
        }
    }
    let meta: Vec<Meta> =
        loaded.iter().map(|&i| &m.tensors[i]).map(|t| Meta { name: t.name.clone(), encoding: encoding_of(&t.dtype), bytes: t.stored_bytes }).collect();
    let mut all = aggregate(found.into_iter().flatten().collect(), inter, &meta, total);
    // Listed beside AmaBits' totals, not added: its correlated-pair detector covers the same bytes.
    all.findings.extend(previous_layers(m, &loaded, total)?);
    all.findings.extend(neurons(m, &loaded, total)?);
    Ok(all)
}
