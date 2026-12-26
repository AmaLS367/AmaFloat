//! `--bit-split` against the same model in BF16: the same tokens and bit-identical logits after
//! every one, with drafts that are right and drafts that are wrong. Skipped (passes) without a
//! CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;
use std::sync::Once;

use amafloat_engine::bitsplit::BitSplitArgs;
use amafloat_engine::offload::OffloadArgs;
use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use amafloat_engine::sampling::{Sampler, SamplingParams};

const CTX: usize = 256;

fn cuda() -> bool {
    static ENV: Once = Once::new();
    // SAFETY: every test passes here before it loads a model; `call_once` holds the others back.
    ENV.call_once(|| unsafe {
        std::env::set_var("AMAF_HZ_SPLIT", "0");
        // The same prefill chunks whatever VRAM is free.
        std::env::set_var("AMAF_PREFILL_T", "32");
        // Small chunks: the exact pass is cut between matrices and inside the lm_head.
        std::env::set_var("AMAF_SPLIT_CHUNK", "65536");
    });
    let ok = cudarc::driver::CudaContext::new(0).is_ok();
    if !ok {
        eprintln!("no CUDA device: skipped");
    }
    ok
}

fn args(model: &Path, split: Option<(u32, usize)>) -> EngineArgs {
    EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: Some(Backend::Cuda),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        offload: OffloadArgs::default(),
        bit_split: BitSplitArgs { bit_split: split.map(|s| s.0), split_draft: split.map(|s| s.1) },
        variants: vec![],
        no_mega: false,
        hz: false,
        kvz: false,
        ctx: Some(CTX),
        cpu: false,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        mtp: false,
        dflash: None,
    }
}

fn load(model: &Path, split: Option<(u32, usize)>) -> Runner {
    runtime::load(&args(model, split)).unwrap().runner
}

fn bits(r: &Runner) -> Vec<u32> {
    r.logits().unwrap().iter().map(|x| x.to_bits()).collect()
}

/// Greedy tokens after `prompt`, each with the logits it was chosen from.
fn generate(r: &mut Runner, prompt: &[u32], n: usize) -> Vec<(u32, Vec<u32>)> {
    let mut t = r.feed(prompt).unwrap();
    let mut out = vec![(t, bits(r))];
    while out.len() < n {
        t = r.next(t).unwrap();
        out.push((t, bits(r)));
    }
    out
}

fn prompt(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * 37 + 11) % 500).collect()
}

fn stats(r: &Runner) -> amafloat_engine::fast::SplitStats {
    let Runner::Fast(m) = r else { panic!("not the fast engine") };
    m.split_stats().unwrap()
}

fn models() -> Vec<(&'static str, tempfile::TempDir)> {
    vec![("qwen3", qwen3_like(5, "qwen3", &serde_json::json!({}), false)), ("muse", muse_like()), ("gemma4", gemma4_like())]
}

#[test]
fn same_tokens_and_logits_with_wrong_drafts() {
    if !cuda() {
        return;
    }
    let (mut wrong, mut right) = (0, 0);
    for (name, m) in &models() {
        // 2 tokens: before batched prefill is set up; 75: three chunks of it.
        let want: Vec<_> = [2, 75].iter().map(|&p| generate(&mut load(m.path(), None), &prompt(p), 90)).collect();
        for split in [(3, 11), (3, 3), (4, 15)] {
            for (p, want) in [2, 75].iter().zip(&want) {
                let mut r = load(m.path(), Some(split));
                let got = generate(&mut r, &prompt(*p), 90);
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert_eq!(g.0, w.0, "{name} {split:?} prompt {p}: token {i}");
                    assert!(g.1 == w.1, "{name} {split:?} prompt {p}: logits of token {i} differ");
                }
                let s = stats(&r);
                println!("{name} {split:?} prompt {p}: {} of {} drafts right in {} checks", s.accepted, s.drafted, s.checks);
                right += s.accepted;
                wrong += s.drafted - s.accepted;
            }
        }
    }
    assert!(wrong > 0 && right > 0, "the drafts must be both right ({right}) and wrong ({wrong})");
}

/// Sampled answers, as the server runs them: the draft picks with a copy of the sampler, or
/// greedily, or something absurd. The tokens and logits stay those of BF16.
#[test]
fn sampling_is_the_same_whatever_the_draft_picks() {
    if !cuda() {
        return;
    }
    let sampler = || Sampler::new(SamplingParams { temperature: 0.8, top_p: 0.95, presence_penalty: 0.3, seed: 11, ..Default::default() }, &[]);
    let run = |r: &mut Runner, how: usize| {
        let mut s = sampler();
        r.feed(&prompt(40)).unwrap();
        let mut out = Vec::new();
        for i in 0..70 {
            let l = r.logits().unwrap();
            let t = s.sample(&mut l.clone());
            s.accept(t);
            out.push((t, l.iter().map(|x| x.to_bits()).collect::<Vec<_>>()));
            let (mut copy, mut calls) = (s.clone(), 0);
            let mut choose = |l: &mut [f32]| {
                calls += 1;
                let t = if how == 1 { copy.sample(l) } else { 7 };
                copy.accept(t);
                // Stops early now and then.
                (calls < 6 || i % 2 == 0).then_some(t)
            };
            r.advance(t, 70 - i, if how == 0 { None } else { Some(&mut choose) }).unwrap();
        }
        out
    };
    for (name, m) in &models() {
        let want = run(&mut load(m.path(), None), 0);
        for how in 0..3 {
            let mut r = load(m.path(), Some((3, 11)));
            assert!(run(&mut r, how) == want, "{name}, draft {how}");
            let s = stats(&r);
            println!("{name}, draft {how}: {} of {} drafts right in {} checks", s.accepted, s.drafted, s.checks);
        }
    }
}

/// Up to the last KV slot, where a check has fewer tokens than a pass.
#[test]
fn runs_to_the_end_of_the_context() {
    if !cuda() {
        return;
    }
    let m = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    for p in [CTX as u32 - 9, CTX as u32 - 2, CTX as u32] {
        let n = CTX + 1 - p as usize;
        let want = generate(&mut load(m.path(), None), &prompt(p), n);
        let mut r = load(m.path(), Some((3, 11)));
        assert!(generate(&mut r, &prompt(p), n) == want, "prompt {p}");
        assert!(r.next(0).unwrap_err().to_string().contains("context limit"));
    }
}

/// Tokens checked ahead are dropped when the caller goes back or feeds something else.
#[test]
fn rewind_and_other_tokens() {
    if !cuda() {
        return;
    }
    let m = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    let run = |r: &mut Runner| {
        let mut out = generate(r, &prompt(40), 6);
        r.feed(&[7]).unwrap();
        out.push((0, bits(r)));
        out.extend(generate(r, &prompt(9), 5));
        r.rewind(44).unwrap();
        out.extend(generate(r, &[3, 4, 5], 20));
        let s = r.save().unwrap();
        let next = generate(r, &[6], 4);
        r.reset().unwrap();
        r.restore(&s).unwrap();
        assert!(generate(r, &[6], 4) == next);
        out.extend(next);
        out
    };
    assert!(run(&mut load(m.path(), Some((3, 11)))) == run(&mut load(m.path(), None)));
}

#[test]
fn at_most_half_the_vram() {
    if !cuda() {
        return;
    }
    for (name, m) in &models() {
        let b = |s| load(m.path(), s).weight_bytes().unwrap() as f64;
        let part = b(Some((3, 11))) / b(None);
        // The tables of matrices this small weigh more than in a real model (43-44 %).
        println!("{name}: {:.1} % of BF16", part * 100.0);
        assert!(part < 0.55, "{name}: {part}");
    }
}

#[test]
fn refuses_what_it_does_not_support() {
    if !cuda() {
        return;
    }
    let m = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    let base = || args(m.path(), Some((3, 11)));
    let fails = |a: EngineArgs, why: &str| {
        let e = runtime::load(&a).err().unwrap_or_else(|| panic!("{why}: accepted")).to_string();
        assert!(e.contains("--bit-split") && e.contains(why), "{why}: {e}");
    };
    fails(EngineArgs { hz: true, ..base() }, "--hz");
    fails(EngineArgs { kvz: true, ..base() }, "--kvz");
    fails(EngineArgs { offload: OffloadArgs { offload: Some("1".into()), ..Default::default() }, ..base() }, "--offload");
    fails(EngineArgs { variants: vec!["a=b".into()], ..base() }, "--variant");
    fails(EngineArgs { mtp: true, ..base() }, "--mtp");
    fails(EngineArgs { dflash: Some("x".into()), ..base() }, "--dflash");
    fails(EngineArgs { no_mega: true, ..base() }, "megakernel");
    fails(EngineArgs { engine: Engine::Candle, ..base() }, "megakernel");
    fails(args(m.path(), Some((5, 11))), "3 to 4");
    for (d, why) in [(lfm3_like(), "convolution"), (qwen35_like(), "Qwen3.5"), (qwen4_like(false), "Qwen4")] {
        fails(args(d.path(), Some((3, 11))), why);
    }
    assert!(load(m.path(), Some((3, 11))).enable_lanes(2).is_err());
}
