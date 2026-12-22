//! Pattern scanner: reads models and prices what lossless coding saves in VRAM.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;

mod gguf;
pub mod model;
pub mod report;
mod shared_values;

pub use report::ScanReport;
pub use shared_values::group_key;

/// Scan one model: a `.gguf`, a `.safetensors` or a directory of shards.
pub fn scan(path: &Path) -> Result<ScanReport> {
    let started = Instant::now();
    let model = model::Model::open(path)?;
    let hits = shared_values::detect(&model)?;
    Ok(report::build(&model, hits, started))
}
