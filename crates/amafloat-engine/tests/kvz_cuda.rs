//! `--kvz` on CUDA is bit-identical to the plain KV cache: the same tokens and logits in every
//! attention kernel. AMAF_KVZ_MODEL=<dir> (AMAF_KVZ_HZ=1): a real model. Skipped (passes)
//! without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs};
use serde_json::json;

/// Steps whose logits differ between the caches, and the largest difference.
fn diff(name: &str, dir: &Path, hz: bool, steps: usize, vocab: u32) -> usize {
    let run = |kvz: bool, force: Option<&[u32]>| -> (Vec<u32>, Vec<Vec<f32>>) {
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
            kvz,
            ctx: Some(512),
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
            offload: Default::default(),
        };
        let mut r = runtime::load(&args).unwrap().runner;
        let prompt: Vec<u32> = (0..40).map(|i| (i * 37 + 11) % vocab).collect();
        r.feed(&prompt).unwrap();
        let (mut toks, mut out) = (Vec::new(), vec![r.logits().unwrap()]);
        for i in 0..steps {
            let l = out.last().unwrap();
            let t = force.map_or_else(|| (0..l.len()).fold(0, |b, j| if l[j] > l[b] { j } else { b }) as u32, |f| f[i]);
            r.feed(&[t]).unwrap();
            toks.push(t);
            out.push(r.logits().unwrap());
        }
        (toks, out)
    };
    let (toks, plain) = run(false, None);
    let (_, z) = run(true, Some(&toks));
    let bad = plain.iter().zip(&z).filter(|(a, b)| a != b).count();
    let max = plain.iter().zip(&z).flat_map(|(a, b)| a.iter().zip(b)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    eprintln!("{name}, hz {hz}: {bad} of {} steps differ, max {max}", plain.len());
    bad
}

#[test]
fn kvz_is_bit_identical() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    if let Some(m) = std::env::var_os("AMAF_KVZ_MODEL") {
        assert_eq!(diff("model", Path::new(&m), std::env::var_os("AMAF_KVZ_HZ").is_some(), 300, 1000), 0);
        return;
    }
    // 512 embedding rows are too few for the split-K of --hz. The prefill chunk follows the free
    // VRAM: pinned.
    // SAFETY: only the CUDA engine reads the environment; no other thread writes it.
    unsafe {
        std::env::set_var("AMAF_HZ_SPLIT", "0");
        std::env::set_var("AMAF_PREFILL_T", "128");
    }
    // The keys are split over idle blocks, so the head counts matter: few, many, no GQA, odd groups.
    let q3 = |nh, nkv| qwen3_heads(5, "qwen3", &json!({}), false, nh, nkv);
    let models = [
        ("4 heads / 2", q3(4, 2)),
        ("16 heads / 8", q3(16, 8)),
        ("16 heads / 2", q3(16, 2)),
        ("8 heads / 8", q3(8, 8)),
        ("15 heads / 5", q3(15, 5)),
        ("window", qwen3_heads(5, "mistral", &json!({"sliding_window": 50}), false, 16, 4)),
        ("lfm3", lfm3_like()),
        ("muse", muse_like()),
        ("qwen35", qwen35_like()),
        ("sensenova_loop", sensenova_loop_like()),
    ];
    let mut bad = 0;
    for (name, d) in &models {
        for hz in [false, true] {
            bad += diff(name, d.path(), hz, 200, 256);
        }
    }
    assert_eq!(bad, 0, "steps where KVZ differs from the plain cache");
}

#[test]
fn kvz_ring_wrap_and_snapshot() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    // SAFETY: only the CUDA engine reads the environment; no other thread writes it.
    unsafe {
        std::env::set_var("AMAF_HZ_SPLIT", "0");
        std::env::set_var("AMAF_PREFILL_T", "128");
    }
    // sliding_window 50 + prefill 128 + RING_SLACK 64 = 242 < ctx 512: ring wraps before token 300.
    let d = qwen3_heads(5, "mistral", &json!({"sliding_window": 50}), false, 16, 4);
    let make = |kvz: bool| -> amafloat_engine::fast::FastModel {
        let args = EngineArgs {
            model: d.path().to_path_buf(),
            weights: Vec::new(),
            engine: Engine::Fast,
            backend: Some(Backend::Cuda),
            device: None,
            gpus: vec![],
            gpu_layers: vec![],
            variants: vec![],
            no_mega: false,
            hz: false,
            kvz,
            ctx: Some(512),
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
            offload: Default::default(),
        };
        let r = runtime::load(&args).unwrap().runner;
        match r {
            runtime::Runner::Fast(m) => *m,
            _ => panic!("expected fast runner"),
        }
    };
    let prompt: Vec<u32> = (0..260).map(|i| (i * 37 + 11) % 256).collect();
    let mut plain = make(false);
    let mut kvz = make(true);
    plain.feed(&prompt).unwrap();
    kvz.feed(&prompt).unwrap();
    assert!(plain.rewind_reach().is_some(), "plain model should use a ring cache shorter than ctx");
    assert!(kvz.rewind_reach().is_some(), "KVZ model should use a ring cache shorter than ctx");
    // On this tiny 0.48 MiB synthetic model the initial KVZ overflow pool dominates kv_bytes().

    let mut toks = Vec::new();
    for step in 0..80 {
        let lp = plain.logits().unwrap();
        let lz = kvz.logits().unwrap();
        assert_eq!(lp, lz, "logits differ at ring step {step} (pos {})", plain.position());
        let t = (0..lp.len()).fold(0, |b, j| if lp[j] > lp[b] { j } else { b }) as u32;
        plain.feed(&[t]).unwrap();
        kvz.feed(&[t]).unwrap();
        toks.push(t);
    }

    // Save/restore after the ring has wrapped past 242 physical rows.
    let snap = kvz.save().unwrap();
    let mut kvz2 = make(true);
    kvz2.restore(&snap).unwrap();
    // Snapshot holds KV/state, not the last step's logits buffer: feed the next token first.
    for step in 0..20 {
        let lp = plain.logits().unwrap();
        let t = (0..lp.len()).fold(0, |b, j| if lp[j] > lp[b] { j } else { b }) as u32;
        plain.feed(&[t]).unwrap();
        kvz2.feed(&[t]).unwrap();
        let lp = plain.logits().unwrap();
        let lz = kvz2.logits().unwrap();
        assert_eq!(lp, lz, "restored KVZ ring logits differ at step {step} (pos {})", plain.position());
    }
}
