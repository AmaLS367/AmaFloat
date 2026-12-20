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
fn drafter(ctx: &Arc<CudaContext>, s: &Arc<CudaStream>) -> (Dflash, DflashConfig) {
    let f = fixture();
    let cfg = DflashConfig::from_file(&f.join("draft/config.json")).unwrap();
    let w = loader::load_raw(&[f.join("draft/model.safetensors")], "").unwrap();
    let t = loader::load_raw(&[f.join("target.safetensors")], "").unwrap();
    let (embed, head) = (t["model.embed_tokens.weight"].bf16().unwrap(), t["lm_head.weight"].bf16().unwrap());
    (Dflash::new(ctx, s, cfg.clone(), &w, &embed, &head, 256).unwrap(), cfg)
}

#[test]
fn drafter_matches_reference() {
    let Some((ctx, s)) = device() else { return };
    let (mut d, cfg) = drafter(&ctx, &s);
    let fx: serde_json::Value = serde_json::from_slice(&std::fs::read(fixture().join("cycles.json")).unwrap()).unwrap();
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
        assert!(err <= 1.25 * bf16_err, "cycle {ci}: draft hidden off by {err}, the BF16 reference by {bf16_err}");
        total += c["bf16_same"].as_u64().unwrap() as usize;
        same += drafts.iter().zip(&want).filter(|(a, b)| a == b).count();
    }
    assert!(same + 1 >= total, "drafts: {same} positions agree with the fp32 reference, its BF16 run {total}");
}

#[test]
fn config_mismatch_rejected() {
    let Some((ctx, s)) = device() else { return };
    let (d, cfg) = drafter(&ctx, &s);
    assert!(d.check_target(cfg.hidden, cfg.vocab, cfg.num_target_layers).is_ok());
    let e = d.check_target(cfg.hidden + 1, cfg.vocab, cfg.num_target_layers).unwrap_err().to_string();
    assert!(e.contains("hidden"), "{e}");
    let e = d.check_target(cfg.hidden, cfg.vocab + 7, cfg.num_target_layers).unwrap_err().to_string();
    assert!(e.contains("vocab"), "{e}");
    let max_id = *cfg.target_layer_ids.iter().max().unwrap();
    let e = d.check_target(cfg.hidden, cfg.vocab, max_id).unwrap_err().to_string();
    assert!(e.contains("layer"), "{e}");
}

/// Nanbeige-like: the 2-layer Qwen3-like stack looped twice (4 unrolled layers).
fn nanbeige2() -> tempfile::TempDir {
    qwen3_like(3, "nanbeige", &json!({"num_loops": 2}), false)
}

const CAP: [usize; 3] = [0, 2, 3];
const H: usize = 256;

/// The fast engine on `dir` (megakernel), capturing `cap` when given.
fn fast(dir: &Path, hz: bool, cap: Option<&[usize]>) -> FastModel {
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
