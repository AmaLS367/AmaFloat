//! Batched decode of several sequences (`serve --parallel`) on CUDA against the same sequences
//! alone: equal tokens and bit-identical logits. AMAF_LANES_MODEL=<dir> (AMAF_LANES_HZ=1,
//! AMAF_LANES_KVZ=1): a real model, with timings. Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::lanes::{check, churn};
use common::*;

use std::path::Path;

use amafloat_engine::bitsplit::{BitSplitArgs, SplitMode};
use amafloat_engine::runtime::Backend::Cuda;
use amafloat_engine::runtime::EngineArgs;

fn cuda() -> bool {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return false;
    }
    // The prefill chunk follows the free VRAM, which the lanes' caches take some of, and the last
    // bits of a prompt's GEMMs follow the chunk: pin it, to compare the lanes and nothing else.
    static PIN: std::sync::Once = std::sync::Once::new();
    // SAFETY: once, before any test loads a model.
    PIN.call_once(|| unsafe {
        std::env::set_var("AMAF_PREFILL_T", "128");
        if std::env::var_os("AMAF_LANES_MODEL").is_none() {
            // 512 embedding rows are too few for the split-K of --hz.
            std::env::set_var("AMAF_HZ_SPLIT", "0");
            // --bit-split: the check is cut between matrices and inside the lm_head.
            std::env::set_var("AMAF_SPLIT_CHUNK", "65536");
        }
    });
    true
}

fn name(hz: bool, kvz: bool) -> String {
    format!("hz {hz}, kvz {kvz}")
}

#[test]
fn lanes_match_single_runs() {
    if !cuda() {
        return;
    }
    if let Some(m) = std::env::var_os("AMAF_LANES_MODEL") {
        let [hz, kvz] = ["AMAF_LANES_HZ", "AMAF_LANES_KVZ"].map(|k| std::env::var_os(k).is_some());
        return check(Cuda, Path::new(&m), &name(hz, kvz), &|a| (a.hz, a.kvz) = (hz, kvz), 1024, 600);
    }
    let models = [qwen3_like(5, "qwen3", &serde_json::json!({}), true), muse_like(), qwen35_like(), sensenova_loop_like(), lfm3_like()];
    for (hz, kvz) in [(false, false), (true, false), (false, true), (true, true)] {
        for m in &models {
            check(Cuda, m.path(), &name(hz, kvz), &|a| (a.hz, a.kvz) = (hz, kvz), 256, 60);
        }
    }
}

#[test]
fn lanes_keep_their_state() {
    if !cuda() || std::env::var_os("AMAF_LANES_MODEL").is_some() {
        return;
    }
    // (Four channels of its keys are zero: every row of the K cache overflows.)
    let raw = qwen3_like(5, "qwen3", &serde_json::json!({}), true);
    let (muse, qwen35, lfm3) = (muse_like(), qwen35_like(), lfm3_like());
    for (hz, kvz) in [(false, false), (false, true), (true, true)] {
        for (m, overflows) in [(&raw, kvz), (&muse, false), (&qwen35, false), (&lfm3, false)] {
            churn(Cuda, m.path(), &name(hz, kvz), &|a| (a.hz, a.kvz) = (hz, kvz), overflows);
        }
    }
}

/// Dory 2.0: the recurrent layers run several times per token, every visit on caches of its own.
#[test]
fn dory_lanes() {
    if !cuda() || std::env::var_os("AMAF_LANES_MODEL").is_some() {
        return;
    }
    let m = dory_like();
    for hz in [false, true] {
        check(Cuda, m.path(), &name(hz, false), &|a| a.hz = hz, 256, 60);
        churn(Cuda, m.path(), &name(hz, false), &|a| a.hz = hz, false);
    }
}

fn split(mode: SplitMode) -> BitSplitArgs {
    BitSplitArgs { bit_split: Some(mode), split_draft: Some(7) }
}

/// `--bit-split`: the lanes' drafts, right and wrong ones, share a check.
fn bit_split_lanes(model: impl FnOnce() -> tempfile::TempDir) {
    if !cuda() || std::env::var_os("AMAF_LANES_MODEL").is_some() {
        return;
    }
    let m = model();
    // The coarse grid: most drafts are wrong.
    for mode in [SplitMode::Bits(3), SplitMode::GRID, SplitMode::Grid { step: 0.7 }] {
        let what = format!("bit split {mode}");
        check(Cuda, m.path(), &what, &|a| a.bit_split = split(mode), 256, 60);
        churn(Cuda, m.path(), &what, &|a| a.bit_split = split(mode), false);
    }
}

#[test]
fn bit_split_lanes_real_model() {
    if let Some(m) = std::env::var_os("AMAF_LANES_MODEL").filter(|_| cuda()) {
        check(Cuda, Path::new(&m), "bit split", &|a| a.bit_split = split(SplitMode::GRID), 1024, 600);
    }
}

macro_rules! bit_split_lanes {
    ($($name:ident = $model:expr),*) => {$(
        #[test]
        fn $name() { bit_split_lanes(|| $model) }
    )*};
}
bit_split_lanes! {
    bit_split_qwen3 = qwen3_like(5, "qwen3", &serde_json::json!({}), false), bit_split_muse = muse_like(),
    bit_split_gemma4 = gemma4_like(), bit_split_qwen35 = qwen35_like(), bit_split_sensenova = sensenova_loop_like(),
    bit_split_lfm3 = lfm3_like(), bit_split_dory = dory_like()
}

/// Qwen4 MoE: DeltaNet and indexed attention layers, n-gram rows and routed experts, with the KV
/// caches and the experts wherever they can be.
#[test]
fn qwen4_lanes() {
    if !cuda() || std::env::var_os("AMAF_LANES_MODEL").is_some() {
        return;
    }
    // (Zeroed key channels: every row of the K cache overflows with --kvz.)
    let m = qwen4_like(true);
    for (hz, kvz) in [(false, false), (true, false), (false, true), (true, true)] {
        for (kv_host, cache) in [(false, false), (true, false), (false, true), (true, true)] {
            let what = format!("{}, kv host {kv_host}, expert cache {cache}", name(hz, kvz));
            let opts = |a: &mut EngineArgs| {
                (a.hz, a.kvz, a.kv_host, a.expert_cache) = (hz, kvz, kv_host, cache);
                // Room for a part of the experts.
                a.expert_vram = cache.then_some(1);
            };
            // 70 tokens: the longer prompts run batched, the shortest does not.
            check(Cuda, m.path(), &what, &opts, 256, 50);
            churn(Cuda, m.path(), &what, &opts, kvz);
        }
    }
}
