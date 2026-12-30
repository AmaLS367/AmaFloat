//! Qwen4 and Muse Glimmer with a DFlash drafter on CUDA, end to end (its own process: other
//! tests set AMAF_PREFILL_T).
//! Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::fast::CapBuf;
use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

fn args(model: &Path, hz: bool) -> EngineArgs {
    EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: None,
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(256),
        cpu: true,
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
    let mut bf16: Vec<u32> = Vec::new();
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
        let mut plain_drafts = Vec::new();
        for &t in &toks[..36] {
            plain_drafts.extend(r.dflash_drafts(t).unwrap());
            r.feed(&[t]).unwrap();
            after.extend(captures(&r, CapBuf::Step, 1));
        }
        // The compressed embedding and lm_head draft what the BF16 ones do (but for near-ties: the
        // sums run in another order).
        assert_eq!(plain_drafts.len(), 36 * 3);
        if hz {
            let same = plain_drafts.iter().zip(&bf16).filter(|(a, b)| a == b).count();
            eprintln!("{}: {same} of 108 --hz drafts as BF16", model.display());
            assert!(same >= 97, "hz drafts: {same} of 108 as BF16");
        } else {
            bf16 = plain_drafts;
        }
        let at = |pos: usize, n: usize| &after[(pos + 1 - prompt.len()) * row..(pos + 1 - prompt.len() + n) * row];
        let mut r = load(true);
        r.feed(&prompt).unwrap();
        // Speculative decoding on the drafter's tokens.
        let (mut got, mut prev, mut drafted) = (vec![toks[0]], toks[0], 0);
        while got.len() < 30 {
            let drafts = r.dflash_drafts(prev).unwrap();
            assert_eq!(drafts.len(), 3, "drafter out of step (hz {hz})");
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
        assert_eq!(r.dflash_drafts(t).unwrap().len(), 3);
        // Right drafts must be accepted and keep the captures: feed the reference back.
        let mut r = load(true);
        r.feed(&prompt).unwrap();
        let out = r.verify(toks[0], &toks[1..4]).unwrap();
        assert_eq!(out, toks[1..5]);
        let pos = prompt.len();
        assert!(captures(&r, CapBuf::Step, 4) == at(pos, 4), "accepted captures differ (hz {hz})");
        assert_eq!(r.dflash_drafts(out[3]).unwrap().len(), 3);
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
    check(qwen4_like(false).path(), drafter(&[0, 1]).path(), |r, which, rows| {
        let Runner::Q4(m) = r else { panic!("not Qwen4") };
        m.captures(which, rows).unwrap()
    });
}

#[test]
fn muse_dflash() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        return;
    }
    check(muse_like().path(), drafter(&[0, 2]).path(), |r, which, rows| {
        let Runner::Fast(m) = r else { panic!("not the fast engine") };
        m.captures(which, rows).unwrap()
    });
}
