//! Batched decode of several sequences (`serve --parallel`) on Vulkan (Metal with
//! `AMAF_TEST_BACKEND=metal`) against the same sequences alone: equal tokens and bit-identical
//! logits. AMAF_LANES_MODEL=<dir> (AMAF_LANES_HZ=1): a real model, with timings. Skipped
//! (passes) without a usable device.
#![cfg(feature = "gpu")]

mod common;
use common::lanes::check;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::Backend;
use amafloat_gpu::device::{Api, Gpu};

#[test]
fn lanes_match_single_runs() {
    let metal = std::env::var("AMAF_TEST_BACKEND").map_or(!cfg!(feature = "vulkan"), |v| v == "metal");
    let (be, api) = if metal { (Backend::Metal, Api::Metal) } else { (Backend::Vulkan, Api::Vulkan) };
    if !Gpu::new(api, None).is_ok_and(|g| g.ops) {
        assert!(!std::env::var("AMAF_REQUIRE_VULKAN").is_ok_and(|v| v != "0"), "AMAF_REQUIRE_VULKAN is set, but there is no usable device");
        eprintln!("no usable device: skipped");
        return;
    }
    // Prefill chunks follow the time a chunk takes and the free VRAM; the last bits of a prompt's
    // GEMMs may follow the chunk: pin both, to compare the lanes and nothing else.
    // SAFETY: no other thread of this test reads or writes the environment.
    unsafe {
        std::env::set_var("AMAF_VK_PF_SECS", "1000");
        std::env::set_var("AMAF_VK_PF_MB", "200");
    }
    if let Some(m) = std::env::var_os("AMAF_LANES_MODEL") {
        return check(be, Path::new(&m), std::env::var_os("AMAF_LANES_HZ").is_some(), 1024, 200);
    }
    let models = [qwen3_like(5, "qwen3", &serde_json::json!({}), false), muse_like(), lfm3_like(), sensenova_loop_like(), qwen35_like()];
    // The CPU emulator takes minutes for all of them.
    let n = if metal { 1 } else { models.len() };
    for hz in [false, true] {
        for m in models.iter().rev().take(n) {
            check(be, m.path(), hz, 256, 60);
        }
    }
}
