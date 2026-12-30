//! `--expert-cache` on CUDA: experts trade places between VRAM and host memory while the model
//! runs, and the logits stay those of the static placement. Skipped (passes) without a CUDA device.
//! AMAF_TEST_MODEL=<dir>: that Qwen4 model instead of the synthetic one.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

fn load(dir: &Path, hz: bool, cache: Option<usize>) -> Runner {
    let args = EngineArgs {
        model: dir.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: Some(Backend::Cuda),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(1024),
        cpu: false,
        expert_vram: Some(cache.unwrap_or(0)),
        expert_cache: cache.is_some(),
        reserve: 0,
        kv_host: false,
        bit_split: Default::default(),
        mtp: false,
        dflash: None,
        assistant: None,
        overlay: None,
        offload: Default::default(),
    };
    runtime::load(&args).unwrap().runner
}

fn bits(r: &Runner) -> Vec<u32> {
    r.logits().unwrap().iter().map(|x| x.to_bits()).collect()
}

/// Logits after prompts of 200 (batched) and 20 tokens, each followed by single tokens and
/// speculative checks.
fn run(r: &mut Runner) -> Vec<Vec<u32>> {
    let ids: Vec<u32> = (0..400u32).map(|i| (i * i * 31 + i * 7 + 5) % 500).collect();
    let mut out = Vec::new();
    for n in [200, 20] {
        r.reset().unwrap();
        r.feed(&ids[..n]).unwrap();
        out.push(bits(r));
        for &t in &ids[n..n + 120] {
            r.feed(&[t]).unwrap();
            out.push(bits(r));
        }
        assert!(r.spec_tokens() > 1);
        for c in ids[n + 120..n + 160].chunks(4) {
            out.push(r.verify(c[0], &c[1..]).unwrap());
        }
    }
    out
}

#[test]
fn experts_move_and_logits_stay() {
    if !cudarc::driver::CudaContext::device_count().is_ok_and(|n| n > 0) {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let synthetic = qwen4_like(false);
    let real = std::env::var_os("AMAF_TEST_MODEL").map(std::path::PathBuf::from);
    let dir = real.as_deref().unwrap_or(synthetic.path());
    for hz in [false, true] {
        let (want, all) = {
            let mut r = load(dir, hz, None);
            let Runner::Q4(m) = &r else { panic!("not Qwen4") };
            let all = m.experts_host;
            (run(&mut r), all)
        };
        // MiB of VRAM: none, a few experts, most of them, all of them.
        for vram in [0, 1, 3, 5, 64] {
            let mut r = load(dir, hz, Some(vram));
            assert!(run(&mut r) == want, "hz {hz}, {vram} MiB: other logits");
            let Runner::Q4(m) = &r else { unreachable!() };
            let (hits, reads, swaps) = m.expert_stats().unwrap();
            println!(
                "hz {hz}, {vram} MiB: {hits} of {reads} from VRAM, {swaps} swaps, {} KiB VRAM + {} KiB host of {} KiB",
                m.experts_dev >> 10,
                m.experts_host >> 10,
                all >> 10
            );
            match vram {
                0 => assert_eq!((hits, swaps, m.experts_dev), (0, 0, 0)),
                64 => assert_eq!((hits, swaps, m.experts_host), (reads, 0, 0)),
                _ => {
                    assert!(hits > 0 && swaps > 10);
                    assert!(m.experts_dev <= vram << 20);
                    // Experts in VRAM take no host memory, but for the spares.
                    if real.is_none() {
                        assert!(m.experts_host <= all + (all >> 4));
                    }
                }
            }
        }
    }
}
