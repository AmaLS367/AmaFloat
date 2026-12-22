//! Qwen4 and Muse Glimmer with a DFlash drafter on CUDA, end to end (its own process: other
//! tests set AMAF_PREFILL_T).
//! Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::fast::CapBuf;
use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use serde_json::json;

/// The sliding-window drafter fixture cut to two target layers `ids` (the first two thirds of
/// its input projection).
fn drafter(ids: [usize; 2]) -> tempfile::TempDir {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dflash2_sliding/draft");
    let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(src.join("config.json")).unwrap()).unwrap();
    cfg["dflash_config"]["target_layer_ids"] = json!(ids);
    let w = amafloat_engine::loader::load_raw(&[src.join("model.safetensors")], "").unwrap();
    let mut st = St::default();
    for (name, t) in w {
        let (mut shape, mut v) = (t.shape.clone(), t.bf16().unwrap());
        if name == "fc.weight" {
            v = v.chunks(shape[1]).flat_map(|r| r[..2 * 256].to_vec()).collect();
            shape[1] = 2 * 256;
        }
        st.0.push((name, "BF16", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect()));
    }
    model_dir(cfg, &st)
}

fn args(model: &Path, hz: bool) -> EngineArgs {
    EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: None,
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(256),
        cpu: true,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        mtp: false,
        dflash: None,
    }
}

/// With a DFlash drafter: the greedy tokens of plain decoding, and the same captured
/// layer inputs from decode steps, verifies and batched prefill.
fn check(model: &Path, draft: &Path, captures: fn(&Runner, CapBuf, usize) -> Vec<u16>) {
    // 512 embedding rows are too few for the split-K of --hz.
    // SAFETY: only the CUDA engine reads it; no other thread writes the environment.
    unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
    let prompt: Vec<u32> = (0..100).map(|i| (i * 37 + 11) % 500).collect();
    let row = 2 * 256;
    for hz in [false, true] {
        let load = |d: bool| {
            let a = EngineArgs { backend: Some(Backend::Cuda), dflash: d.then(|| draft.to_path_buf()), ..args(model, hz) };
            runtime::load(&a).unwrap().runner
        };
        // Token by token: the reference tokens and capture rows.
        let mut r = load(true);
        let (mut toks, mut rows) = (Vec::new(), Vec::new());
        let mut all = prompt.clone();
        for i in 0..all.len() + 40 {
            let next = r.feed(&[all[i]]).unwrap();
            rows.extend(captures(&r, CapBuf::Step, 1));
            if i + 1 >= prompt.len() {
                toks.push(next);
                if all.len() < prompt.len() + 40 {
                    all.push(next);
                }
            }
            if i + 1 == prompt.len() + 40 {
                break;
            }
        }
        assert!(rows.iter().any(|&x| x != 0));
        drop(r);
        // Batched prefill.
        let mut r = load(true);
        assert_eq!(r.feed(&prompt).unwrap(), toks[0]);
        let n = prompt.len() - 1;
        // (The batched GEMMs sum in another order than the decode kernel: the last bits
        // differ, and the second layer's input carries them through the first.)
        let pf = captures(&r, CapBuf::Prefill, n);
        let (d, v) = pf.iter().zip(&rows).fold((0.0, 0.0), |(d, v), (&a, &b)| (d + (half(a) - half(b)).powi(2), v + half(b).powi(2)));
        assert!((d / v).sqrt() < 0.03, "prefill captures differ: relative rms {} (hz {hz})", (d / v).sqrt());
        // Plain steps after the same batched prefill (its KV cache differs from the one token by
        // token prompts build in the last bits): the rows from the last prompt token on.
        let mut r = load(true);
        r.feed(&prompt).unwrap();
        let mut after = captures(&r, CapBuf::Step, 1);
        for &t in &toks[..36] {
            r.feed(&[t]).unwrap();
            after.extend(captures(&r, CapBuf::Step, 1));
        }
        let at = |pos: usize, n: usize| &after[(pos + 1 - prompt.len()) * row..(pos + 1 - prompt.len() + n) * row];
        let mut r = load(true);
        r.feed(&prompt).unwrap();
        // Speculative decoding on the drafter's tokens.
        let (mut got, mut prev, mut drafted) = (vec![toks[0]], toks[0], 0);
        while got.len() < 30 {
            let drafts = r.dflash_drafts(prev).unwrap();
            assert_eq!(drafts.len(), 7, "drafter out of step (hz {hz})");
            let pos = prompt.len() + got.len() - 1;
            let t = r.spec_tokens();
            let out = r.verify(prev, &drafts[..t - 1]).unwrap();
            assert!(captures(&r, CapBuf::Step, out.len()) == at(pos, out.len()), "verify captures differ (hz {hz})");
            drafted += out.len() - 1;
            got.extend(&out);
            prev = *out.last().unwrap();
        }
        assert_eq!(got[..30], toks[..30], "hz {hz}");
        eprintln!("{}: hz {hz}: {drafted} drafts accepted", model.display());
        // Short chunks run token by token without the lm_head: the drafter stays in step.
        let mut r = load(true);
        let t = r.feed(&prompt[..40]).unwrap();
        assert_eq!(r.dflash_drafts(t).unwrap().len(), 7);
        // Right drafts must be accepted and keep the captures: feed the reference back.
        let mut r = load(true);
        r.feed(&prompt).unwrap();
        let out = r.verify(toks[0], &toks[1..4]).unwrap();
        assert_eq!(out, toks[1..5]);
        let pos = prompt.len();
        assert!(captures(&r, CapBuf::Step, 4) == at(pos, 4), "accepted captures differ (hz {hz})");
        assert_eq!(r.dflash_drafts(out[3]).unwrap().len(), 7);
    }
}

fn half(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

#[test]
fn qwen4_dflash() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        return;
    }
    check(qwen4_like(false).path(), drafter([0, 1]).path(), |r, which, rows| {
        let Runner::Q4(m) = r else { panic!("not Qwen4") };
        m.captures(which, rows).unwrap()
    });
}

#[test]
fn muse_dflash() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        return;
    }
    check(muse_like().path(), drafter([0, 2]).path(), |r, which, rows| {
        let Runner::Fast(m) = r else { panic!("not the fast engine") };
        m.captures(which, rows).unwrap()
    });
}
