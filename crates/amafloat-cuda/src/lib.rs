//! CUDA codecs and formula search shared by command-line tools and framework adapters.
//!
//! This crate does not depend on Python or PyTorch and builds only its own block/search
//! kernels. Callers own model loading and interpretation of the measurements.

pub mod formula;
pub mod gguf;

use anyhow::{Result, ensure};
use cudarc::driver::sys;

fn check(result: sys::CUresult, what: &str) -> Result<()> {
    ensure!(result == sys::CUresult::CUDA_SUCCESS, "{what}: {result:?}");
    Ok(())
}
