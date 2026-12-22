//! AmaBits' pattern detectors: structure found and priced, with no codec yet (`potential`).

use rayon::prelude::*;

use amafloat_core::container::{AmafFile, Payload};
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
mod gguf;
mod hilo;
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

/// Findings of one tensor of an `.amaf` container.
fn detect_amaf(file: &AmafFile, i: usize, info: &finding::Tensor) -> Result<Vec<Finding>> {
    let entry = &file.manifest.tensors[i];
    match (&entry.payload, dtype::dtype_of(&entry.dtype)) {
        // Stored as is: the same bytes a safetensors file holds.
        (Payload::Raw { data }, Some(d)) => Ok(float::analyze(d, info, file.bytes(*data)?, &entry.shape)),
        _ => amaf::analyze(file, entry, info).with_context(|| entry.name.clone()),
    }
}

pub(crate) fn detect(m: &Model) -> Result<Aggregate> {
    let total: u64 = m.tensors.iter().map(|t| t.stored_bytes).sum();
    let found: Vec<Vec<Finding>> = m
        .tensors
        .par_iter()
        .enumerate()
        .map(|(i, t)| {
            let info = finding::Tensor { name: &t.name, encoding: encoding_of(&t.dtype), bytes: t.stored_bytes, model_bytes: total };
            if let Some(file) = m.amaf() {
                return detect_amaf(file, i, &info);
            }
            Ok(match (spec_of(&t.dtype), dtype::dtype_of(&t.dtype)) {
                (Some(spec), _) => gguf::analyze(spec, &info, m.data(i), &t.shape),
                (None, Some(d)) => float::analyze(d, &info, m.data(i), &t.shape),
                _ => Vec::new(),
            })
        })
        .collect::<Result<_>>()?;
    let meta: Vec<Meta> = m.tensors.iter().map(|t| Meta { name: t.name.clone(), encoding: encoding_of(&t.dtype), bytes: t.stored_bytes }).collect();
    Ok(aggregate(found.into_iter().flatten().collect(), &meta, total))
}
