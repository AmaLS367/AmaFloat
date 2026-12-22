//! AmaBits' pattern detectors: structure found and priced, with no codec yet (`potential`).

use rayon::prelude::*;

use amafloat_core::container::Payload;
use anyhow::{Context, Result};

use crate::model::Model;
use crate::report::Finding;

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
mod patches;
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

/// The values of a BF16, FP16 or F32 matrix, raw or coded.
fn matrix(m: &Model, i: usize) -> Result<Option<(Vec<f32>, usize, usize)>> {
    let t = &m.tensors[i];
    let &[rows, cols] = t.shape.as_slice() else { return Ok(None) };
    if !formula::searchable(rows as usize, cols as usize) {
        return Ok(None);
    }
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
    Ok(Some((values, rows as usize, cols as usize)))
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
    Ok(aggregate(found.into_iter().flatten().collect(), inter, &meta, total))
}
