//! Pattern scanner: reads models and prices what lossless coding saves in VRAM.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use serde_json::Value;

pub mod allocation;
mod block_huffman;
mod formats;
mod gguf;
mod low_bytes;
pub mod model;
mod patterns;
pub mod report;
mod shared_values;

pub use block_huffman::kind_of;
pub use low_bytes::LOW_BYTE_ENCODING;
pub use patterns::formula::{Fit, MAX_TERMS, Samples, Search};
pub use report::ScanReport;
pub use shared_values::group_key;

/// Scan one model: a `.gguf`, an `.amaf`, a `.safetensors` or a directory of shards.
/// Effective `config.json` settings control allocations; absent config counts tensors separately.
pub fn scan(path: &Path) -> Result<ScanReport> {
    scan_with(path, None)
}

/// [`scan`] with the formula search on another device.
pub fn scan_with(path: &Path, device: Option<&dyn Search>) -> Result<ScanReport> {
    run(path, device, true, allocation::AllocationPolicy::from_path(path)?)
}

/// Scan with a caller's runtime placement contract instead of inferring it from config.json.
/// This also lets runtimes with different sharing rules use the same file readers/detectors.
pub fn scan_with_policy(path: &Path, device: Option<&dyn Search>, allocation: allocation::AllocationPolicy) -> Result<ScanReport> {
    run(path, device, true, allocation)
}

/// Check only implemented codecs, skipping the statistical pattern search.
pub fn scan_codecs(path: &Path) -> Result<ScanReport> {
    run(path, None, false, allocation::AllocationPolicy::from_path(path)?)
}

fn run(path: &Path, device: Option<&dyn Search>, deep: bool, allocation: allocation::AllocationPolicy) -> Result<ScanReport> {
    let started = Instant::now();
    let model = model::Model::open_with_policy(path, allocation)?;
    let mut hits = shared_values::detect(&model)?;
    hits.extend(block_huffman::detect(&model)?);
    hits.extend(low_bytes::detect(&model)?);
    let patterns = deep.then(|| patterns::detect(&model, device)).transpose()?;
    Ok(report::build(&model, hits, patterns, started))
}

/// One group of tensors that a codec stores in less VRAM, checked to decode bit for bit.
pub(crate) struct Hit {
    pub detector: &'static str,
    pub category: &'static str,
    pub encoding: &'static str,
    pub group: String,
    pub title: String,
    pub description: String,
    /// Tensor indices in the model.
    pub members: Vec<usize>,
    /// Bytes of the group as stored.
    pub baseline: u64,
    /// Coded data and stream offsets.
    pub data_bytes: u64,
    /// Dictionaries or decode tables.
    pub table_bytes: u64,
    /// Buffer the decoder writes into right before the weights are used.
    pub scratch_bytes: u64,
    pub params: Value,
    pub metrics: Value,
}

impl Hit {
    pub fn vram(&self) -> u64 {
        self.data_bytes + self.table_bytes + self.scratch_bytes
    }
}
