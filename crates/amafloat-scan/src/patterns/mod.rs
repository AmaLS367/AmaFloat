//! AmaBits' pattern detectors: structure found and priced, with no codec yet (`potential`).

use rayon::prelude::*;

use crate::model::{Format, Model};

mod aggregate;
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
    spec_of(dtype).is_some() || dtype::dtype_of(dtype).is_some()
}

pub(crate) fn detect(m: &Model) -> Option<Aggregate> {
    // Coded `.amaf` tensors have no readable values here.
    if m.format == Format::Amaf {
        return None;
    }
    let total: u64 = m.tensors.iter().map(|t| t.stored_bytes).sum();
    // AmaBits labels every uncoded tensor "raw".
    let encoding = |t: &str| spec_of(t).map_or("raw", |s| s.name);
    let found: Vec<Vec<_>> = m
        .tensors
        .par_iter()
        .enumerate()
        .map(|(i, t)| {
            let info = finding::Tensor { name: &t.name, encoding: encoding(&t.dtype), bytes: t.stored_bytes, model_bytes: total };
            match (spec_of(&t.dtype), dtype::dtype_of(&t.dtype)) {
                (Some(spec), _) => gguf::analyze(spec, &info, m.data(i), &t.shape),
                (None, Some(d)) => float::analyze(d, &info, m.data(i), &t.shape),
                _ => Vec::new(),
            }
        })
        .collect();
    let meta: Vec<Meta> = m.tensors.iter().map(|t| Meta { name: t.name.clone(), encoding: encoding(&t.dtype), bytes: t.stored_bytes }).collect();
    Some(aggregate(found.into_iter().flatten().collect(), &meta, total))
}
