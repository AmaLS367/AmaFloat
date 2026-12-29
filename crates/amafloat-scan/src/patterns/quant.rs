//! Analytical operations on native GGML blocks; format decoding lives below the detectors.

use rayon::prelude::*;

pub(crate) use crate::formats::ggml::{Field, Kind, Spec, by_type};

/// Mean square rounding error, the noise floor used by the predictors.
pub(crate) fn grain(spec: &Spec, data: &[u8]) -> f64 {
    let blocks = (data.len() / spec.block_bytes).max(1);
    let sum: f64 =
        data.par_chunks_exact(spec.block_bytes).map(|b| spec.grid(b).step[..spec.scales_per_block].iter().map(|&s| f64::from(s).powi(2)).sum::<f64>()).sum();
    sum / (12 * blocks * spec.scales_per_block) as f64
}
