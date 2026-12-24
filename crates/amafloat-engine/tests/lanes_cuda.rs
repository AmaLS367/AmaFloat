//! Batched decode of several sequences (`serve --parallel`) on CUDA against the same sequences
//! alone: equal tokens and bit-identical logits. AMAF_LANES_MODEL=<dir> (AMAF_LANES_HZ=1): a
//! real model, with timings. Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::lanes::check;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::Backend::Cuda;

#[test]
fn lanes_match_single_runs() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    // The prefill chunk follows the free VRAM, which the lanes' caches take some of, and the last
    // bits of a prompt's GEMMs follow the chunk: pin it, to compare the lanes and nothing else.
    // SAFETY: only the CUDA engine reads the environment; no other thread writes it.
    unsafe { std::env::set_var("AMAF_PREFILL_T", "128") };
    if let Some(m) = std::env::var_os("AMAF_LANES_MODEL") {
        return check(Cuda, Path::new(&m), std::env::var_os("AMAF_LANES_HZ").is_some(), 1024, 600);
    }
    // 512 embedding rows are too few for the split-K of --hz.
    // SAFETY: as above.
    unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
    let qwen3 = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    let (muse, qwen35, looped) = (muse_like(), qwen35_like(), sensenova_loop_like());
    for hz in [false, true] {
        for m in [&qwen3, &muse, &qwen35, &looped] {
            check(Cuda, m.path(), hz, 256, 60);
        }
    }
}
