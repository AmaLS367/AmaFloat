//! Batched decode of several sequences (`serve --parallel`) on Vulkan (Metal with
//! `AMAF_TEST_BACKEND=metal`) against the same sequences alone: equal tokens and bit-identical
//! logits. AMAF_LANES_MODEL=<dir> (AMAF_LANES_HZ=1, AMAF_LANES_KVZ=1): a real model, with
//! timings. Skipped (passes) without a usable device.
#![cfg(feature = "gpu")]

mod common;
use common::lanes::{check, churn};
use common::*;

use std::path::Path;

use amafloat_engine::runtime::{Backend, EngineArgs};
use amafloat_gpu::device::{Api, Gpu};

/// The backend and whether it is Metal (None: no usable device).
fn device() -> Option<(Backend, bool)> {
    let metal = std::env::var("AMAF_TEST_BACKEND").map_or(!cfg!(feature = "vulkan"), |v| v == "metal");
    let (be, api) = if metal { (Backend::Metal, Api::Metal) } else { (Backend::Vulkan, Api::Vulkan) };
    if !Gpu::new(api, None).is_ok_and(|g| g.ops) {
        assert!(!std::env::var("AMAF_REQUIRE_VULKAN").is_ok_and(|v| v != "0"), "AMAF_REQUIRE_VULKAN is set, but there is no usable device");
        eprintln!("no usable device: skipped");
        return None;
    }
    // Prefill chunks follow the time a chunk takes and the free VRAM; the last bits of a prompt's
    // GEMMs may follow the chunk: pin both, to compare the lanes and nothing else.
    static PIN: std::sync::Once = std::sync::Once::new();
    // SAFETY: once, before any test loads a model.
    PIN.call_once(|| unsafe {
        std::env::set_var("AMAF_VK_PF_SECS", "1000");
        std::env::set_var("AMAF_VK_PF_MB", "200");
    });
    Some((be, metal))
}

fn name(hz: bool, kvz: bool) -> String {
    format!("hz {hz}, kvz {kvz}")
}

#[test]
fn lanes_match_single_runs() {
    let Some((be, metal)) = device() else { return };
    if let Some(m) = std::env::var_os("AMAF_LANES_MODEL") {
        let [hz, kvz] = ["AMAF_LANES_HZ", "AMAF_LANES_KVZ"].map(|k| std::env::var_os(k).is_some());
        return check(be, Path::new(&m), &name(hz, kvz), &|a| (a.hz, a.kvz) = (hz, kvz), 1024, 200);
    }
    let models = [qwen3_like(5, "qwen3", &serde_json::json!({}), true), muse_like(), lfm3_like(), sensenova_loop_like(), qwen35_like()];
    // The CPU emulator takes minutes for all of them.
    let n = if metal { 1 } else { models.len() };
    for (hz, kvz) in [(false, false), (true, false), (false, true), (true, true)] {
        for m in models.iter().rev().take(n) {
            check(be, m.path(), &name(hz, kvz), &|a| (a.hz, a.kvz) = (hz, kvz), 256, 60);
        }
    }
}

#[test]
fn lanes_keep_their_state() {
    let Some((be, metal)) = device() else { return };
    if std::env::var_os("AMAF_LANES_MODEL").is_some() {
        return;
    }
    // (Four channels of its keys are zero: every row of the K cache overflows.)
    let raw = qwen3_like(5, "qwen3", &serde_json::json!({}), true);
    let (qwen35, lfm3) = (qwen35_like(), lfm3_like());
    for kvz in [false, true] {
        for (m, overflows) in [(&raw, kvz), (&qwen35, false), (&lfm3, false)].into_iter().take(if metal { 1 } else { 3 }) {
            churn(be, m.path(), &name(false, kvz), &|a| a.kvz = kvz, overflows);
        }
    }
}

#[test]
fn qwen4_lanes() {
    let Some((be, metal)) = device() else { return };
    if std::env::var_os("AMAF_LANES_MODEL").is_some() {
        return;
    }
    // (Zeroed key channels: every row of the K cache overflows with --kvz.)
    let m = qwen4_like(true);
    // The CPU emulator takes minutes for all of them.
    let modes = [(true, true), (false, false), (true, false), (false, true)];
    for (hz, kvz) in modes.into_iter().take(if metal { 1 } else { 4 }) {
        for (kv_host, cache) in [(true, true), (false, false)].into_iter().take(if metal { 1 } else { 2 }) {
            let what = format!("{}, kv host {kv_host}, expert cache {cache}", name(hz, kvz));
            let opts = |a: &mut EngineArgs| {
                (a.hz, a.kvz, a.kv_host, a.expert_cache) = (hz, kvz, kv_host, cache);
                // Room for a part of the experts.
                a.expert_vram = cache.then_some(1);
            };
            check(be, m.path(), &what, &opts, 256, 50);
            churn(be, m.path(), &what, &opts, kvz);
        }
    }
}
