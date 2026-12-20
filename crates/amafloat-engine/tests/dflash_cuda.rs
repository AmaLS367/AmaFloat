//! DFlash 2 on CUDA: the drafter against the z-lab reference (tests/fixtures/dflash2, made by
//! scripts/dflash2/make_fixture.py). Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use amafloat_engine::dflash::{Dflash, DflashConfig};
use amafloat_engine::loader;
use cudarc::driver::{CudaContext, CudaStream, DevicePtr};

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

fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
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
