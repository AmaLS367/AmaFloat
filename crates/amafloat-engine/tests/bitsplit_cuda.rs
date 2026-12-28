//! `--bit-split` against the same model in BF16: the same tokens and bit-identical logits after
//! every one, with drafts that are right and drafts that are wrong. Skipped (passes) without a
//! CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;
use std::sync::Once;

use amafloat_engine::bitsplit::{BitSplitArgs, SplitMode};
use amafloat_engine::offload::OffloadArgs;
use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use amafloat_engine::sampling::{Sampler, SamplingParams};

const CTX: usize = 256;

const BITS: SplitMode = SplitMode::Bits(3);
/// A step so coarse that most drafts are wrong.
const COARSE: SplitMode = SplitMode::Grid { step: 0.7 };
/// Every kernel build, and grids from fine to coarse.
const MODES: [SplitMode; 4] = [BITS, SplitMode::GRID, SplitMode::GRID_SMALL, COARSE];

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

fn args(model: &Path, split: Option<(SplitMode, usize)>) -> EngineArgs {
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
        assistant: None,
    }
}

fn load(model: &Path, split: Option<(SplitMode, usize)>) -> Runner {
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
    r.split_stats().unwrap()
}

const MODELS: [&str; 8] = ["qwen3", "muse", "gemma4", "nanbeige", "lfm3", "qwen35", "sensenova", "dory"];

fn model(name: &str) -> tempfile::TempDir {
    match name {
        "qwen3" => qwen3_like(5, "qwen3", &serde_json::json!({}), false),
        "muse" => muse_like(),
        "nanbeige" => qwen3_like(3, "nanbeige", &serde_json::json!({"num_loops": 3}), false),
        "lfm3" => lfm3_like(),
        "qwen35" => qwen35_like(),
        "sensenova" => sensenova_loop_like(),
        "dory" => dory_like(),
        _ => gemma4_like(),
    }
}

/// One test per model: they run side by side.
macro_rules! per_model {
    ($($test:ident: $($name:ident = $model:literal),*;)*) => {$($(
        #[test]
        fn $name() { $test($model) }
    )*)*};
}
per_model! {
    same_tokens_and_logits_with_wrong_drafts:
        same_tokens_qwen3 = "qwen3", same_tokens_muse = "muse", same_tokens_gemma4 = "gemma4", same_tokens_nanbeige = "nanbeige",
        same_tokens_lfm3 = "lfm3", same_tokens_qwen35 = "qwen35", same_tokens_sensenova = "sensenova", same_tokens_dory = "dory";
    sampling_is_the_same_whatever_the_draft_picks:
        sampling_qwen3 = "qwen3", sampling_muse = "muse", sampling_gemma4 = "gemma4", sampling_nanbeige = "nanbeige",
        sampling_lfm3 = "lfm3", sampling_qwen35 = "qwen35", sampling_sensenova = "sensenova", sampling_dory = "dory";
    snapshots_and_other_tokens:
        snapshots_qwen3 = "qwen3", snapshots_nanbeige = "nanbeige", snapshots_lfm3 = "lfm3", snapshots_qwen35 = "qwen35",
        snapshots_sensenova = "sensenova", snapshots_dory = "dory";
}

fn same_tokens_and_logits_with_wrong_drafts(name: &str) {
    if !cuda() {
        return;
    }
    let (mut wrong, mut right) = (0, 0);
    let m = &model(name);
    // 2 tokens: before batched prefill is set up; 75: three chunks of it.
    let want: Vec<_> = [2, 75].iter().map(|&p| generate(&mut load(m.path(), None), &prompt(p), 90)).collect();
    for split in [(BITS, 11), (BITS, 3), (SplitMode::Bits(4), 15), (SplitMode::GRID, 11), (SplitMode::GRID, 3), (SplitMode::GRID_SMALL, 7), (COARSE, 15)] {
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
    assert!(wrong > 0 && right > 0, "the drafts must be both right ({right}) and wrong ({wrong})");
}

/// Sampled answers, as the server runs them: the draft picks with a copy of the sampler, or
/// greedily, or something absurd. The tokens and logits stay those of BF16.
fn sampling_is_the_same_whatever_the_draft_picks(name: &str) {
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
    let m = &model(name);
    let want = run(&mut load(m.path(), None), 0);
    for (mode, how) in [BITS, SplitMode::GRID, SplitMode::GRID_SMALL].into_iter().flat_map(|m| (0..3).map(move |h| (m, h))) {
        let mut r = load(m.path(), Some((mode, 11)));
        assert!(run(&mut r, how) == want, "{name}, {mode}, draft {how}");
        let s = stats(&r);
        println!("{name}, {mode}, draft {how}: {} of {} drafts right in {} checks", s.accepted, s.drafted, s.checks);
    }
}

/// MLPs above 12288 have kernel builds of their own, and widths off 256 a general loop.
fn wide_mlps(f: usize) {
    if !cuda() {
        return;
    }
    let m = qwen3_sized(5, "qwen3", &serde_json::json!({}), false, 4, 2, f);
    let want = generate(&mut load(m.path(), None), &prompt(40), 50);
    for mode in [BITS, SplitMode::GRID, SplitMode::GRID_SMALL] {
        let mut r = load(m.path(), Some((mode, 11)));
        assert!(generate(&mut r, &prompt(40), 50) == want, "MLP {f}, {mode}");
        let s = stats(&r);
        println!("MLP {f}, {mode}: {} of {} drafts right in {} checks", s.accepted, s.drafted, s.checks);
    }
}

#[test]
fn mlp_of_12800() {
    wide_mlps(12800);
}

#[test]
fn mlp_of_12808() {
    wide_mlps(12808);
}

#[test]
fn mlp_of_520() {
    wide_mlps(520);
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
        for mode in MODES {
            let mut r = load(m.path(), Some((mode, 11)));
            assert!(generate(&mut r, &prompt(p), n) == want, "{mode}, prompt {p}");
            assert!(r.next(0).unwrap_err().to_string().contains("context limit"));
        }
    }
}

/// Tokens checked ahead are dropped when the caller goes back or feeds something else, and a
/// state saved in the middle of a check is the state at the position.
fn snapshots_and_other_tokens(name: &str) {
    if !cuda() {
        return;
    }
    let m = model(name);
    let run = |r: &mut Runner| {
        let mut out = generate(r, &prompt(40), 6);
        r.feed(&[7]).unwrap();
        out.push((0, bits(r)));
        out.extend(generate(r, &prompt(9), 5));
        if r.can_rewind() {
            r.rewind(44).unwrap();
        }
        out.extend(generate(r, &[3, 4, 5], 20));
        let s = r.save().unwrap();
        // On through the same check, then back, twice.
        let t = out.last().unwrap().0;
        let next = generate(r, &[t], 9);
        for other in [&[6][..], &prompt(30)] {
            r.feed(other).unwrap();
            r.restore(&s).unwrap();
            assert!(generate(r, &[t], 9) == next);
        }
        r.reset().unwrap();
        out.extend(next);
        out.extend(generate(r, &prompt(5), 12));
        out
    };
    let want = run(&mut load(m.path(), None));
    for mode in MODES {
        assert!(run(&mut load(m.path(), Some((mode, 11)))) == want, "{name}, {mode}");
    }
}

#[test]
fn at_most_half_the_vram() {
    if !cuda() {
        return;
    }
    for name in MODELS {
        let m = model(name);
        let b = |s| load(m.path(), s).weight_bytes().unwrap() as f64;
        // The tables of matrices this small weigh more than in a real model (43-44 %, grid 36 %).
        let [bits, grid, small] = [BITS, SplitMode::GRID, SplitMode::GRID_SMALL].map(|m| b(Some((m, 11))) / b(None));
        println!("{name}: {:.1} %, grid {:.1} %, small grid {:.1} % of BF16", bits * 100.0, grid * 100.0, small * 100.0);
        assert!(bits < 0.55 && grid < bits && small < grid, "{name}: {bits} {grid} {small}");
    }
}

#[test]
fn refuses_what_it_does_not_support() {
    if !cuda() {
        return;
    }
    let m = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    let base = || args(m.path(), Some((SplitMode::GRID, 11)));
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
    fails(args(qwen4_like(false).path(), Some((SplitMode::GRID, 11))), "--expert-cache");
    assert!(load(m.path(), Some((SplitMode::GRID, 11))).enable_lanes(2).is_err());
}
