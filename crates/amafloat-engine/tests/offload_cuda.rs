//! `--offload`: layers in host RAM against the same model in VRAM. `pcie` is bit-identical;
//! `cpu` and `cpu-hz` sum in another order, so their logits are close. Skipped (passes) without
//! a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;
use std::sync::Once;

use amafloat_engine::offload::{OffloadArgs, OffloadMode};
use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

fn cuda() -> bool {
    static ENV: Once = Once::new();
    // SAFETY: every test passes here before it loads a model; `call_once` holds the others back.
    ENV.call_once(|| unsafe {
        std::env::set_var("AMAF_OFFLOAD_MIN", "0");
        // 512 embedding rows are too few for the split-K of --hz.
        std::env::set_var("AMAF_HZ_SPLIT", "0");
        // The same prefill chunks whatever VRAM is free.
        std::env::set_var("AMAF_PREFILL_T", "32");
    });
    let ok = cudarc::driver::CudaContext::new(0).is_ok();
    if !ok {
        eprintln!("no CUDA device: skipped");
    }
    ok
}

fn load(model: &Path, hz: bool, kvz: bool, offload: Option<(&str, OffloadMode)>) -> Runner {
    let a = EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: Some(Backend::Cuda),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        offload: OffloadArgs { offload: offload.map(|o| o.0.to_owned()), offload_mode: offload.map_or(OffloadMode::Pcie, |o| o.1), lanes: 1 },
        variants: vec![],
        no_mega: false,
        hz,
        kvz,
        ctx: Some(256),
        cpu: false,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        bit_split: Default::default(),
        mtp: false,
        dflash: None,
        assistant: None,
        overlay: None,
    };
    runtime::load(&a).unwrap().runner
}

/// Logits after a batched prompt and after each of 12 fixed tokens.
fn logits(r: &mut Runner) -> Vec<Vec<f32>> {
    let prompt: Vec<u32> = (0..75).map(|i| (i * 37 + 11) % 500).collect();
    r.feed(&prompt).unwrap();
    let mut out = vec![r.logits().unwrap()];
    for t in 0..12 {
        r.feed(&[(t * 53 + 7) % 500]).unwrap();
        out.push(r.logits().unwrap());
    }
    out
}

fn check(mode: OffloadMode) {
    if !cuda() {
        return;
    }
    let models = [
        ("qwen3", qwen3_like(5, "qwen3", &serde_json::json!({}), false)),
        ("muse", muse_like()),
        ("lfm3", lfm3_like()),
        ("gemma4", gemma4_like()),
        ("qwen3.5", qwen35_like()),
    ];
    for (name, m) in &models {
        for (hz, kvz) in [(false, false), (true, false), (true, true)] {
            let want = logits(&mut load(m.path(), hz, kvz, None));
            // Some of the layers, and all of them.
            for n in ["2", &layers(m.path()).to_string()] {
                let mut r = load(m.path(), hz, kvz, Some((n, mode)));
                let got = logits(&mut r);
                let what = format!("{name} hz {hz} kvz {kvz} {mode:?} {n} layers");
                if mode == OffloadMode::Pcie {
                    let bits = |l: &[Vec<f32>]| l.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert!(bits(&got) == bits(&want), "{what}: logits differ");
                    continue;
                }
                let top = want.iter().flatten().fold(0f32, |a, x| a.max(x.abs()));
                let err = want.iter().flatten().zip(got.iter().flatten()).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                println!("{what}: max error {err:.2e} of {top:.2e}");
                assert!(got.iter().flatten().all(|x| x.is_finite()) && err <= 0.05 * top, "{what}: error {err} of {top}");
                assert_eq!(r.spec_tokens(), 0, "{what}: verify builds do not know the CPU's layers");
            }
        }
    }
}

fn layers(model: &Path) -> usize {
    let c: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("config.json")).unwrap()).unwrap();
    let c = c.get("text_config").unwrap_or(&c);
    c["num_hidden_layers"].as_u64().unwrap() as usize
}

#[test]
fn pcie_is_bit_identical() {
    check(OffloadMode::Pcie);
}

#[test]
fn cpu_is_close() {
    check(OffloadMode::Cpu);
}

#[test]
fn cpu_hz_is_close() {
    check(OffloadMode::CpuHz);
}

/// Batched prompts of a verify: the drafts of `pcie` are checked against its own decode.
#[test]
fn pcie_verifies_drafts() {
    if !cuda() {
        return;
    }
    let m = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    let mut r = load(m.path(), true, false, Some(("1", OffloadMode::Pcie)));
    let first = r.feed(&[1, 2, 3, 4, 5]).unwrap();
    let mut want = vec![first];
    for _ in 0..3 {
        want.push(r.next(*want.last().unwrap()).unwrap());
    }
    r.reset().unwrap();
    assert_eq!(r.feed(&[1, 2, 3, 4, 5]).unwrap(), first);
    assert!(r.spec_tokens() >= 3);
    assert_eq!(r.verify(first, &want[1..3]).unwrap(), want[1..4]);
}

/// `--parallel` over `pcie`: a batch step gives each sequence the logits of its own decode.
#[test]
fn pcie_runs_lanes() {
    if !cuda() {
        return;
    }
    let m = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    let prompts = [[1, 2, 3, 4, 5], [9, 8, 7, 6, 5]];
    let mut r = load(m.path(), true, false, None);
    let mut want = Vec::new();
    for p in &prompts {
        r.reset().unwrap();
        let first = r.feed(p).unwrap();
        r.feed(&[first]).unwrap();
        want.push((first, r.logits().unwrap()));
    }
    let mut r = load(m.path(), true, false, Some(("1", OffloadMode::Pcie)));
    r.enable_lanes(2).unwrap();
    for (l, p) in prompts.iter().enumerate() {
        r.select(l).unwrap();
        assert_eq!(r.feed(p).unwrap(), want[l].0);
    }
    r.batch_step(&[(0, want[0].0), (1, want[1].0)]).unwrap();
    for (l, w) in want.iter().enumerate() {
        assert_eq!(r.batch_logits(l).unwrap(), w.1, "lane {l}");
    }
}

#[test]
fn everything_fits_with_auto() {
    if !cuda() {
        return;
    }
    let m = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    let want = logits(&mut load(m.path(), true, false, None));
    assert_eq!(logits(&mut load(m.path(), true, false, Some(("auto", OffloadMode::Pcie)))), want);
}
