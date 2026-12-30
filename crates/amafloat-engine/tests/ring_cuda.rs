//! KV rings of the layers with an attention window, on CUDA, against caches of the whole context
//! (AMAF_KV_RING=0): the same tokens and bit-identical logits through prefill, decode, drafts,
//! snapshots and rewinds, long after the rings wrapped. Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::bitsplit::{BitSplitArgs, SplitMode};
use amafloat_engine::offload::OffloadArgs;
use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

const CTX: usize = 512;
/// Prefill chunk, and so how far back a rewind always reaches.
const CHUNK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Bf16,
    Hz,
    Split,
}

fn load(model: &Path, mode: Mode, ring: bool) -> Runner {
    // SAFETY: one test in this binary, and only the CUDA engine reads the environment.
    unsafe { std::env::set_var("AMAF_KV_RING", if ring { "1" } else { "0" }) };
    let a = EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: Some(Backend::Cuda),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        offload: OffloadArgs::default(),
        bit_split: BitSplitArgs { bit_split: (mode == Mode::Split).then_some(SplitMode::GRID), split_draft: None },
        variants: vec![],
        no_mega: false,
        hz: mode == Mode::Hz,
        kvz: false,
        ctx: Some(CTX),
        cpu: false,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        mtp: false,
        dflash: None,
        assistant: None,
        overlay: None,
    };
    runtime::load(&a).unwrap().runner
}

fn kv_bytes(r: &Runner) -> usize {
    let Runner::Fast(m) = r else { panic!("not the fast engine") };
    m.kv_bytes()
}

type Out = Vec<(u32, Vec<u32>)>;

fn prompt(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * 37 + 11) % 500).collect()
}

/// Greedy tokens after `prompt`, each with the logits it was chosen from.
fn generate(r: &mut Runner, prompt: &[u32], n: usize) -> Out {
    let bits = |r: &Runner| r.logits().unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut t = r.feed(prompt).unwrap();
    let mut out = vec![(t, bits(r))];
    while out.len() < n {
        t = r.next(t).unwrap();
        out.push((t, bits(r)));
    }
    out
}

fn run(r: &mut Runner, ring: bool) -> Out {
    // Decode over the first wrap, prefill over several more.
    let mut out = generate(r, &prompt(20), 150);
    out.extend(generate(r, &prompt(150), 20));
    // A state saved after wrapping, plain and compressed, restored over another sequence.
    let mut s = r.save().unwrap();
    let next = generate(r, &[5], 30);
    for turn in 0..2 {
        r.reset().unwrap();
        generate(r, &prompt(33), 90);
        r.restore(&s).unwrap();
        assert!(generate(r, &[5], 30) == next, "restored, turn {turn}");
        s.compress();
    }
    out.extend(next);
    if r.can_rewind() {
        // 20 + 149, 150 + 19 and 1 + 29 tokens were fed.
        let pos = 368;
        r.rewind(pos - CHUNK).unwrap();
        out.extend(generate(r, &[9, 8, 7], 10));
        r.restore(&s).unwrap();
        // (The state is at 338.)
        assert_eq!(s.rewind_floor(), r.rewind_floor(0));
        if ring {
            let floor = r.rewind_floor(0);
            assert!(floor > 0 && floor <= 338 - CHUNK, "{floor}");
            assert!(r.rewind(floor - 1).is_err() && r.rewind(10).is_err());
        } else {
            assert_eq!(r.rewind_floor(0), 0);
        }
        r.rewind(338 - CHUNK).unwrap();
        out.extend(generate(r, &prompt(40), 10));
    }
    // To the last slot of the context.
    r.reset().unwrap();
    assert_eq!(r.rewind_floor(0), 0);
    out.extend(generate(r, &prompt(CTX as u32 - 20), 21));
    assert!(r.next(0).is_err());
    out
}

#[test]
fn rings_match_whole_caches() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    // The same prefill chunks whatever VRAM is free; 512 embedding rows are too few for split-K.
    // SAFETY: as in `load`.
    unsafe {
        std::env::set_var("AMAF_PREFILL_T", CHUNK.to_string());
        std::env::set_var("AMAF_HZ_SPLIT", "0");
    }
    let mistral = qwen3_heads(5, "mistral", &serde_json::json!({"sliding_window": 50}), false, 16, 4);
    for (name, m) in [("gemma4", gemma4_like()), ("muse", muse_like()), ("lfm3", lfm3_like()), ("mistral", mistral)] {
        for fa in ["1", "0"] {
            // SAFETY: as in `load`. Prefill attention with and without tensor cores.
            unsafe { std::env::set_var("AMAF_PF_FA", fa) };
            for mode in [Mode::Bf16, Mode::Hz, Mode::Split] {
                let (mut whole, mut ring) = (load(m.path(), mode, false), load(m.path(), mode, true));
                assert!(kv_bytes(&ring) < kv_bytes(&whole), "{name}: no ring");
                assert_eq!((whole.rewind_reach(), ring.rewind_reach()), (None, Some(CHUNK)));
                println!("{name} {mode:?} fa {fa}: KV {} of {} bytes", kv_bytes(&ring), kv_bytes(&whole));
                let (want, got) = (run(&mut whole, false), run(&mut ring, true));
                let bad = want.iter().zip(&got).position(|(a, b)| a != b);
                assert!(bad.is_none() && want.len() == got.len(), "{name} {mode:?} fa {fa}: token {bad:?} differs");
            }
        }
    }
}
