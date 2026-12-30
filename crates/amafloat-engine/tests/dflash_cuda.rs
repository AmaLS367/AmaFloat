//! DFlash 2 on CUDA: the drafter against the z-lab reference (tests/fixtures/dflash2, made by
//! scripts/dflash2/make_fixture.py), the target's layer captures against the candle model.
//! Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use amafloat_engine::Arch;
use amafloat_engine::dflash::{Dflash, DflashConfig};
use amafloat_engine::fast::{CapBuf, FastModel};
use amafloat_engine::runtime::{self, Runner};
use amafloat_engine::spec::SpecDecoder;
use amafloat_engine::{llama, loader};
use candle_core::{Device, Tensor};
use cudarc::driver::{CudaContext, CudaStream, DevicePtr};
use serde_json::json;

fn device() -> Option<(Arc<CudaContext>, Arc<CudaStream>)> {
    match CudaContext::new(0) {
        Ok(c) => {
            let s = c.default_stream();
            Some((c, s))
        }
        Err(e) => {
            eprintln!("no CUDA device ({e}): skipped");
            None
        }
    }
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dflash2")
}

fn rows(v: &serde_json::Value) -> Vec<u16> {
    v.as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().map(|x| bf16(x.as_f64().unwrap() as f32))).collect()
}

/// The fixture's drafter on the GPU, with the target's embedding and lm_head.
fn drafter(ctx: &Arc<CudaContext>, s: &Arc<CudaStream>, f: &Path, hz: bool) -> (Dflash, DflashConfig) {
    let cfg = DflashConfig::from_file(&f.join("draft/config.json")).unwrap();
    let w = loader::load_raw(&[f.join("draft/model.safetensors")], "").unwrap();
    let t = loader::load_raw(&[f.join("target.safetensors")], "").unwrap();
    let (embed, head) = (t["model.embed_tokens.weight"].bf16().unwrap(), t["lm_head.weight"].bf16().unwrap());
    (Dflash::new(ctx, s, cfg.clone(), &w, &embed, &head, 256, hz).unwrap(), cfg)
}

#[test]
fn drafter_matches_reference() {
    check_reference(&fixture(), 1.25, false);
    check_reference(&fixture(), 1.25, true);
}

/// Causal sliding-window layers, softcapped and scaled logits.
#[test]
fn sliding_drafter_matches_reference() {
    // Hidden bound 1.5 (measured 1.45; a window off by one is 13x the BF16 error).
    for hz in [false, true] {
        check_reference(&fixture().with_file_name("dflash2_sliding"), 1.5, hz);
    }
}

fn check_reference(f: &Path, bound: f32, hz: bool) {
    let Some((ctx, s)) = device() else { return };
    let (mut d, cfg) = drafter(&ctx, &s, f, hz);
    let fx: serde_json::Value = serde_json::from_slice(&std::fs::read(f.join("cycles.json")).unwrap()).unwrap();
    let append = |d: &mut Dflash, v: &serde_json::Value| {
        let r = rows(v);
        let n = r.len() / (cfg.target_layer_ids.len() * cfg.hidden);
        if n > 0 {
            let buf = s.clone_htod(&r).unwrap();
            let pos0 = d.len();
            d.append(buf.device_ptr(&s).0, n, pos0).unwrap();
        }
    };
    append(&mut d, &fx["feats"]);
    let (mut same, mut total) = (0, 0);
    for (ci, c) in fx["cycles"].as_array().unwrap().iter().enumerate() {
        append(&mut d, &c["append"]);
        let pos = c["pos"].as_u64().unwrap() as usize;
        assert_eq!(d.len(), pos, "cycle {ci}: context length");
        let drafts = d.propose(c["anchor"].as_u64().unwrap() as u32, pos).unwrap();
        let want: Vec<u32> = c["drafts"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let hid = d.draft_hidden().unwrap();
        if std::env::var_os("DF_DBG").is_some() {
            let (v, i) = d.candidates().unwrap();
            for j in 0..cfg.block - 1 {
                println!("  row {j}: {:?}", (0..cfg.top_k).map(|k| (i[j * cfg.top_k + k], v[j * cfg.top_k + k])).collect::<Vec<_>>());
            }
        }
        let rf: Vec<f32> =
            c["draft_hidden"].as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32)).collect();
        assert_eq!(hid.len(), rf.len(), "cycle {ci}: draft hidden size");
        let mx = rf.iter().fold(0f32, |m, x| m.max(x.abs()));
        let err = hid.iter().zip(&rf).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        // The fixture's fp32 values; the reference model run in BF16 lands bf16_err away and
        // agrees on bf16_same drafts: a correct BF16 implementation is as close.
        let bf16_err = c["bf16_err"].as_f64().unwrap() as f32;
        println!("cycle {ci}: hidden max |diff| {err:.4} (BF16 reference {bf16_err:.4}, max {mx:.3}), drafts {drafts:?} ref {want:?}");
        assert!(err <= bound * bf16_err, "cycle {ci}: draft hidden off by {err}, the BF16 reference by {bf16_err}");
        total += c["bf16_same"].as_u64().unwrap() as usize;
        // Near-ties: a position may also agree with the reference's own BF16 run.
        let alt = c["bf16_drafts"].as_array();
        same += drafts.iter().zip(&want).enumerate().filter(|&(j, (a, b))| a == b || alt.is_some_and(|x| x[j].as_u64() == Some(u64::from(*a)))).count();
    }
    assert!(same + 1 >= total, "drafts: {same} positions agree with the fp32 reference, its BF16 run {total}");
}

#[test]
fn config_mismatch_rejected() {
    let Some((ctx, s)) = device() else { return };
    let (_, cfg) = drafter(&ctx, &s, &fixture(), false);
    assert!(cfg.check_target(cfg.hidden, cfg.vocab, cfg.num_target_layers).is_ok());
    let e = cfg.check_target(cfg.hidden + 1, cfg.vocab, cfg.num_target_layers).unwrap_err().to_string();
    assert!(e.contains("hidden"), "{e}");
    let e = cfg.check_target(cfg.hidden, cfg.vocab + 7, cfg.num_target_layers).unwrap_err().to_string();
    assert!(e.contains("vocab"), "{e}");
    let max_id = *cfg.target_layer_ids.iter().max().unwrap();
    let e = cfg.check_target(cfg.hidden, cfg.vocab, max_id).unwrap_err().to_string();
    assert!(e.contains("layer"), "{e}");
}

/// Nanbeige-like: the 2-layer Qwen3-like stack looped twice (4 unrolled layers).
fn nanbeige2() -> tempfile::TempDir {
    qwen3_like(3, "nanbeige", &json!({"num_loops": 2}), false)
}

const CAP: [usize; 3] = [0, 2, 3];
const H: usize = 256;

/// 512 embedding rows are too few for split-K under --hz: every test's models without it
/// (set before any model loads, the same value in every test).
fn no_split() {
    // SAFETY: only model loading reads it; every test writes the same value.
    unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
}

/// The fast engine on `dir` (megakernel), capturing `cap` when given.
fn fast(dir: &Path, hz: bool, cap: Option<&[usize]>) -> FastModel {
    no_split();
    let arch = Arch::from_dir(dir).unwrap();
    let w = loader::load_raw(&[dir.join("model.safetensors")], arch.prefix()).unwrap();
    let mut m = FastModel::new(&arch, hz, false, Some(256), &w).unwrap();
    if let Some(c) = cap {
        m.enable_capture(c).unwrap();
    }
    m.enable_mega(None).unwrap();
    m
}

fn f(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Max |a - b| over max |b|.
fn rel(a: &[f32], b: &[f32]) -> f32 {
    let mx = b.iter().fold(0f32, |m, x| m.max(x.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / mx
}

const PROMPT: [u32; 12] = [72, 101, 108, 108, 111, 44, 32, 119, 111, 114, 108, 100];

/// The tokens `step` returns for each of `ids`.
fn step_captures_ret(m: &mut FastModel, ids: &[u32]) -> Vec<u32> {
    ids.iter().map(|&t| m.step(Some(t)).unwrap()).collect()
}

/// Captures after each of `ids` stepped one by one (decode table): [pos][layer][H].
fn step_captures(m: &mut FastModel, ids: &[u32]) -> Vec<Vec<u16>> {
    ids.iter()
        .map(|&t| {
            m.step(Some(t)).unwrap();
            m.captures(CapBuf::Step, 1).unwrap()
        })
        .collect()
}

#[test]
fn capture_decode_matches_reference() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    let mut m = fast(d.path(), false, Some(&CAP));
    let got = step_captures(&mut m, &PROMPT);
    let Arch::Llama(cfg) = Arch::from_dir(d.path()).unwrap() else { panic!("not Llama-like") };
    let dev = Device::Cpu;
    let r = llama::Model::new(cfg, loader::load(&[d.path().join("model.safetensors")], "", &dev).unwrap(), &dev).unwrap();
    let ids = Tensor::new(&PROMPT[..], &dev).unwrap().unsqueeze(0).unwrap();
    let hs = r.forward_hidden(&ids, &mut r.new_cache(), &CAP).unwrap();
    for (j, h) in hs.iter().enumerate() {
        let want: Vec<Vec<f32>> = h.squeeze(0).unwrap().to_dtype(candle_core::DType::F32).unwrap().to_vec2().unwrap();
        for (p, g) in got.iter().enumerate() {
            let gv: Vec<f32> = g[j * H..(j + 1) * H].iter().map(|&b| f(b)).collect();
            let e = rel(&gv, &want[p]);
            assert!(e <= 0.02, "layer {} position {p}: capture off by {e:.4} of max", CAP[j]);
        }
    }
}

#[test]
fn capture_verify_matches_decode() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    // a: the prompt and 5 greedy tokens step by step; per fed token its captures.
    let mut a = fast(d.path(), false, Some(&CAP));
    let mut rows = step_captures(&mut a, &PROMPT);
    let mut next = a.step(None).unwrap();
    let mut gens = Vec::new();
    for _ in 0..5 {
        let g = next;
        rows.push(a.captures(CapBuf::Step, 1).unwrap());
        gens.push(g);
        next = a.step(Some(g)).unwrap();
    }
    // The first greedy token: what the last prompt step returned.
    let g0 = *step_captures_ret(&mut fast(d.path(), false, Some(&CAP)), &PROMPT).last().unwrap();
    // b: the prompt but its last token, then one verify of it with the true continuation.
    let mut b = fast(d.path(), false, Some(&CAP));
    step_captures(&mut b, &PROMPT[..PROMPT.len() - 1]);
    let t = b.spec_tokens();
    assert!(t >= 2, "no verify build");
    let mut cont = vec![g0];
    cont.extend(&gens);
    let out = b.verify(*PROMPT.last().unwrap(), &cont[..t - 1]).unwrap();
    assert_eq!(out, cont[..t], "oracle drafts all accepted");
    let got = b.captures(CapBuf::Step, t).unwrap();
    let w = CAP.len() * H;
    for i in 0..t {
        let r = &rows[PROMPT.len() - 1 + i];
        // The verify build runs the decode GEMVs in the same order: bit-identical.
        assert_eq!(&got[i * w..(i + 1) * w], &r[..], "verify token {i}: capture differs from decode");
    }
}

#[test]
fn capture_prefill_matches_decode() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    let prompt: Vec<u32> = (0..40).map(|i| (i * 37 + 11) % 500).collect();
    let mut a = fast(d.path(), false, Some(&CAP));
    let want = step_captures(&mut a, &prompt);
    // SAFETY: read once by prefill_setup; no other test feeds multi-token prompts.
    unsafe { std::env::set_var("AMAF_PREFILL_T", "16") };
    let mut b = fast(d.path(), false, Some(&CAP));
    b.feed(&prompt).unwrap();
    // Chunks of 16 over the first 39 tokens: the last chunk holds positions 32 .. 38.
    let got = b.captures(CapBuf::Prefill, 7).unwrap();
    for i in 0..7 {
        let g: Vec<f32> = got[i * CAP.len() * H..(i + 1) * CAP.len() * H].iter().map(|&x| f(x)).collect();
        let w: Vec<f32> = want[32 + i].iter().map(|&x| f(x)).collect();
        let e = rel(&g, &w);
        assert!(e <= 0.02, "prefill position {}: capture off by {e:.4} of max", 32 + i);
    }
    // The last prompt token runs through the decode table (on a KV cache prefill wrote).
    let last: Vec<f32> = b.captures(CapBuf::Step, 1).unwrap().iter().map(|&x| f(x)).collect();
    let e = rel(&last, &want[39].iter().map(|&x| f(x)).collect::<Vec<_>>());
    assert!(e <= 0.02, "last prompt token: capture off by {e:.4} of max");
}

#[test]
fn capture_off_tables_unchanged() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    let plain = fast(d.path(), false, None).mega_info().unwrap().1;
    let empty = fast(d.path(), false, Some(&[])).mega_info().unwrap().1;
    let cap = fast(d.path(), false, Some(&CAP)).mega_info().unwrap().1;
    assert_eq!(plain, empty);
    assert_eq!(cap, plain + CAP.len() as i32);
}

// --- `--dflash` in the engine: the fixture's drafter (hidden 256, vocab 512, layers [0, 2, 3]
// of 4) on the 2-layer Nanbeige-like target looped twice.

fn engine_args(model: &Path, hz: bool, ctx: usize, dflash: bool) -> runtime::EngineArgs {
    runtime::EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: runtime::Engine::Fast,
        backend: Some(runtime::Backend::Cuda),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(ctx),
        cpu: false,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        bit_split: Default::default(),
        mtp: false,
        dflash: dflash.then(|| fixture().join("draft")),
        assistant: None,
        overlay: None,
        offload: Default::default(),
    }
}

fn runner(model: &Path, hz: bool, ctx: usize, dflash: bool) -> Runner {
    no_split();
    runtime::load(&engine_args(model, hz, ctx, dflash)).unwrap().runner
}

/// `n` greedy tokens after `prompt`, step by step.
fn plain(r: &mut Runner, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut next = r.feed(prompt).unwrap();
    let mut out = vec![next];
    while out.len() < n {
        next = r.next(next).unwrap();
        out.push(next);
    }
    out
}

/// `n` greedy tokens after `prompt` with DFlash drafts; the verify count.
fn drafted(r: &mut Runner, prompt: &[u32], n: usize) -> (Vec<u32>, usize) {
    let mut next = r.feed(prompt).unwrap();
    let mut sd = SpecDecoder::new(r.spec_tokens(), prompt);
    sd.dflash = true;
    sd.push(next);
    let mut out = vec![next];
    while out.len() < n {
        for t in sd.next(r, next).unwrap() {
            out.push(t);
            next = t;
        }
    }
    out.truncate(n);
    (out, sd.verifies)
}

fn fast_of(r: &Runner) -> &FastModel {
    match r {
        Runner::Fast(m) => m,
        _ => panic!("not the fast engine"),
    }
}

fn prompt40() -> Vec<u32> {
    (0..40).map(|i| (i * 37 + 11) % 500).collect()
}

#[test]
fn dflash_output_identical() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    for hz in [false, true] {
        let want = plain(&mut runner(d.path(), hz, 256, false), &prompt40(), 96);
        let mut r = runner(d.path(), hz, 256, true);
        assert!(r.has_dflash());
        let (got, verifies) = drafted(&mut r, &prompt40(), 96);
        assert!(verifies > 0, "hz {hz}: no verify ran");
        assert_eq!(got, want, "hz {hz}: output differs from plain decoding");
        let m = fast_of(&r);
        assert_eq!(m.dflash().unwrap().len(), m.position(), "hz {hz}: drafter context length");
    }
}

#[test]
fn dflash_context_consistent() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    let mut r = runner(d.path(), false, 256, true);
    let (out, _) = drafted(&mut r, &prompt40(), 60);
    // Mix in plain steps and multi-token feeds.
    let mut next = *out.last().unwrap();
    for _ in 0..3 {
        next = r.next(next).unwrap();
    }
    r.feed(&[7, 8, 9, next]).unwrap();
    let m = fast_of(&r);
    let pos = m.position();
    assert_eq!(m.dflash().unwrap().len(), pos);
    // The committed sequence as one prompt into a second model: the same drafter context.
    let mut seq = prompt40();
    seq.extend(&out[..out.len() - 1]);
    let mut n2 = *out.last().unwrap();
    let mut b = runner(d.path(), false, 256, true);
    b.feed(&seq).unwrap();
    for _ in 0..3 {
        n2 = b.next(n2).unwrap();
    }
    b.feed(&[7, 8, 9, n2]).unwrap();
    let mb = fast_of(&b);
    assert_eq!(mb.position(), pos);
    for l in 0..2 {
        let ka: Vec<f32> = m.dflash().unwrap().context_keys(l).unwrap().iter().map(|&x| f(x)).collect();
        let kb: Vec<f32> = mb.dflash().unwrap().context_keys(l).unwrap().iter().map(|&x| f(x)).collect();
        let e = rel(&ka, &kb);
        assert!(e <= 0.02, "draft layer {l}: context keys off by {e:.4} of max");
    }
}

#[test]
fn dflash_rewind_keeps_context_consistent() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    let mut r = runner(d.path(), false, 256, true);
    let (out, _) = drafted(&mut r, &prompt40(), 30);
    // Back to 10 tokens after the prompt; continue from there with other tokens.
    let p = 40 + 10;
    r.rewind(p).unwrap();
    assert_eq!(fast_of(&r).dflash().unwrap().len(), p);
    let mut prefix = prompt40();
    prefix.extend(&out[..10]);
    let tail = [5u32, 6, 7];
    let mut sd = SpecDecoder::new(r.spec_tokens(), &prefix);
    sd.dflash = true;
    let mut next = r.feed(&tail).unwrap();
    sd.push(next);
    let mut got = vec![next];
    while got.len() < 40 {
        for t in sd.next(&mut r, next).unwrap() {
            got.push(t);
            next = t;
        }
    }
    got.truncate(40);
    let mut full = prefix.clone();
    full.extend(&tail);
    let want = plain(&mut runner(d.path(), false, 256, false), &full, 40);
    assert_eq!(got, want);
    let m = fast_of(&r);
    assert_eq!(m.dflash().unwrap().len(), m.position());
}

#[test]
fn dflash_short_prompt_identical() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    for prompt in [&[42u32][..], &[42, 17]] {
        let want = plain(&mut runner(d.path(), false, 256, false), prompt, 48);
        let (got, _) = drafted(&mut runner(d.path(), false, 256, true), prompt, 48);
        assert_eq!(got, want, "prompt {prompt:?}");
    }
}

#[test]
fn dflash_until_context_limit() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    let prompt = [1u32, 2, 3, 4];
    let n = 64 - prompt.len() + 1;
    let want = plain(&mut runner(d.path(), false, 64, false), &prompt, n);
    let (got, _) = drafted(&mut runner(d.path(), false, 64, true), &prompt, n);
    assert_eq!(got, want);
}

/// Verify with the MLP down projection's inputs partly in global memory (`_xg` builds, as
/// Nanbeige 4.3 on a T4): the same tokens and captures as decoding, bit for bit.
#[test]
fn verify_global_staging_matches_decode() {
    if device().is_none() {
        return;
    }
    let d = nanbeige2();
    for hz in [false, true] {
        let mut a = fast(d.path(), hz, Some(&CAP));
        let mut rows = step_captures(&mut a, &PROMPT);
        let g0 = *step_captures_ret(&mut fast(d.path(), hz, Some(&CAP)), &PROMPT).last().unwrap();
        let mut cont = vec![g0];
        let mut next = a.step(None).unwrap();
        for _ in 0..5 {
            rows.push(a.captures(CapBuf::Step, 1).unwrap());
            cont.push(next);
            next = a.step(Some(next)).unwrap();
        }
        let mut b = fast(d.path(), hz, Some(&CAP));
        // 2 KiB: the hidden-size GEMVs (4 x 256 bf16) fit, the down projection (4 x 512) not.
        b.set_spec_xcap(2048);
        step_captures(&mut b, &PROMPT[..PROMPT.len() - 1]);
        let t = b.spec_tokens();
        assert!(t >= 2, "hz {hz}: no verify build");
        let out = b.verify(*PROMPT.last().unwrap(), &cont[..t - 1]).unwrap();
        assert_eq!(out, cont[..t], "hz {hz}: oracle drafts all accepted");
        let got = b.captures(CapBuf::Step, t).unwrap();
        let w = CAP.len() * H;
        for i in 0..t {
            assert_eq!(&got[i * w..(i + 1) * w], &rows[PROMPT.len() - 1 + i][..], "hz {hz}: verify token {i}");
        }
        // A whole run of verifies with true drafts (every other cycle one wrong): the plain
        // decoding's tokens.
        let p40 = prompt40();
        let mut want = fast(d.path(), hz, None);
        let mut truth = vec![want.feed(&p40).unwrap()];
        while truth.len() < 64 {
            let n = want.step(Some(*truth.last().unwrap())).unwrap();
            truth.push(n);
        }
        let mut v = fast(d.path(), hz, Some(&CAP));
        v.set_spec_xcap(2048);
        let mut seq = vec![v.feed(&p40).unwrap()];
        let mut cycle = 0;
        while seq.len() < 48 {
            let i = seq.len() - 1;
            let mut drafts = truth[i + 1..i + t].to_vec();
            if cycle % 2 == 1 {
                drafts[1] = (drafts[1] + 1) % 500;
            }
            cycle += 1;
            seq.extend(v.verify(seq[i], &drafts).unwrap());
        }
        assert_eq!(seq[..], truth[..seq.len()], "hz {hz}: verified tokens");
    }
}

/// Drafting time of a drafter of Nanbeige's shape (random weights, a small vocabulary) at a few
/// context lengths: AMAF_DF_PROF=1 cargo test ... -- --ignored bench_draft --nocapture
#[test]
#[ignore = "benchmark: 1.6 GB of VRAM"]
fn bench_draft() {
    let Some((ctx, s)) = device() else { return };
    let (h, im, nh, nkv, hd, v, layers) = (3072usize, 10752, 48usize, 8usize, 128usize, 16384usize, 5usize);
    let dir = tempfile::tempdir().unwrap();
    let cfg = json!({"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "block_size": 8, "hidden_size": h, "intermediate_size": im,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd, "num_hidden_layers": layers, "vocab_size": v,
        "num_target_layers": 44, "rms_norm_eps": 1e-5, "rope_theta": 1e6, "layer_types": vec!["full_attention"; layers],
        "dflash_config": {"conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 1, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [1, 10, 22, 32, 40]}});
    std::fs::write(dir.path().join("config.json"), cfg.to_string()).unwrap();
    let cfg = DflashConfig::from_file(&dir.path().join("config.json")).unwrap();
    let mut seed = 7u32;
    let mut t = |shape: &[usize], scale: f32| {
        let n: usize = shape.iter().product();
        let data: Vec<u8> = (0..n)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                bf16(((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * scale).to_le_bytes()
            })
            .collect();
        (shape.to_vec(), data)
    };
    let mut w: Vec<(String, (Vec<usize>, Vec<u8>))> = Vec::new();
    for l in 0..layers {
        let p = format!("layers.{l}");
        for (n, sh) in [
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![nh * hd, h]),
            ("self_attn.k_proj.weight", vec![nkv * hd, h]),
            ("self_attn.v_proj.weight", vec![nkv * hd, h]),
            ("self_attn.o_proj.weight", vec![h, nh * hd]),
            ("self_attn.q_norm.weight", vec![hd]),
            ("self_attn.k_norm.weight", vec![hd]),
            ("mlp.gate_proj.weight", vec![im, h]),
            ("mlp.up_proj.weight", vec![im, h]),
            ("mlp.down_proj.weight", vec![h, im]),
            ("attention_conv.kernel_projection.weight", vec![4 * h / 16, h]),
            ("mlp_conv.kernel_projection.weight", vec![4 * h / 16, h]),
            ("attention_conv.base_kernel", vec![2, 2, h]),
            ("mlp_conv.base_kernel", vec![2, 2, h]),
        ] {
            w.push((format!("{p}.{n}"), t(&sh, 0.05)));
        }
    }
    for (n, sh) in [
        ("fc.weight", vec![h, 5 * h]),
        ("hidden_norm.weight", vec![h]),
        ("norm.weight", vec![h]),
        ("candidate_selector.hidden_projection.weight", vec![256, h]),
        ("candidate_selector.predecessor_codebook", vec![v, 256]),
        ("candidate_selector.successor_codebook", vec![v, 256]),
    ] {
        w.push((n.into(), t(&sh, 0.05)));
    }
    let w: std::collections::HashMap<_, _> =
        w.into_iter().map(|(n, (shape, d))| (n, loader::RawTensor { dtype: "BF16".into(), shape, bytes: loader::Bytes::Owned(d), file: None })).collect();
    let e: Vec<u16> = (0..v * h).map(|i| bf16(((i * 7919 % 1000) as f32 - 500.0) * 1e-4)).collect();
    let mut d = Dflash::new(&ctx, &s, cfg, &w, &e, &e, 8200, std::env::var_os("BENCH_HZ").is_some()).unwrap();
    let feats = s.clone_htod(&vec![bf16(0.1); 256 * 5 * h]).unwrap();
    for len in [256usize, 1024, 4096, 8192] {
        while d.len() < len {
            let at = d.len();
            d.append(feats.device_ptr(&s).0, 256, at).unwrap();
        }
        d.propose(5, len).unwrap();
        s.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for i in 0..50 {
            d.propose(5 + i, len).unwrap();
        }
        println!("context {len}: {:.3} ms per draft", t0.elapsed().as_secs_f64() * 1e3 / 50.0);
    }
}
