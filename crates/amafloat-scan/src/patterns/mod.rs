//! AmaBits' pattern detectors: structure found and priced, with no codec yet (`potential`).

use rayon::prelude::*;

use crate::model::{Format, Model};

mod aggregate;
mod finding;
mod gguf;
mod patches;
mod q3;
pub(crate) mod quant;
mod stats;
mod tq1;

pub(crate) use aggregate::{Aggregate, Meta, aggregate};

/// The block type of a quantized GGUF tensor.
pub(crate) fn spec_of(dtype: &str) -> Option<&'static quant::Spec> {
    quant::by_type(dtype.strip_prefix("ggml:")?.parse().ok()?)
}

pub(crate) fn detect(m: &Model) -> Option<Aggregate> {
    if m.format != Format::Gguf {
        return None;
    }
    let total: u64 = m.tensors.iter().map(|t| t.stored_bytes).sum();
    let found: Vec<Vec<_>> = m
        .tensors
        .par_iter()
        .enumerate()
        .map(|(i, t)| match spec_of(&t.dtype) {
            Some(spec) => {
                let info = finding::Tensor { name: &t.name, encoding: spec.name, bytes: t.stored_bytes, model_bytes: total };
                gguf::analyze(spec, &info, m.data(i), &t.shape)
            }
            None => Vec::new(),
        })
        .collect();
    let meta: Vec<Meta> = m
        .tensors
        .iter()
        .map(|t| Meta {
            name: t.name.clone(),
            encoding: spec_of(&t.dtype).map_or(
                match t.dtype.as_str() {
                    "F32" => "F32",
                    "F16" => "F16",
                    "BF16" => "BF16",
                    _ => "other",
                },
                |s| s.name,
            ),
            bytes: t.stored_bytes,
        })
        .collect();
    Some(aggregate(found.into_iter().flatten().collect(), &meta, total))
}
