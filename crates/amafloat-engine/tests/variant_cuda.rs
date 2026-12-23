//! Weight variants that share the base model's tensors (CUDA). Skipped without a device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use amafloat_core::container;
use amafloat_core::safetensors::SafeTensorsFile;
use amafloat_engine::Arch;
use amafloat_engine::fast::FastModel;
use amafloat_engine::loader::{self, RawTensor};
use cudarc::driver::CudaContext;

fn no_device() -> bool {
    CudaContext::new(0).map_err(|e| eprintln!("no CUDA device ({e}): skipped")).is_err()
}

/// `dir/model.safetensors` with the named matrices changed, written as `out`.
fn edit(dir: &Path, out: &Path, names: &[&str]) {
    let src = SafeTensorsFile::open(&dir.join("model.safetensors")).unwrap();
    let mut bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    for n in names {
        let t = src.tensors.iter().find(|t| t.name == *n).unwrap();
        for (i, w) in bytes[src.data_start + t.start as usize..src.data_start + t.end as usize].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            // Halve every third value: enough to change the output.
            if i % 3 == 0 {
                let x = u16::from_le_bytes([w[0], w[1]]).wrapping_sub(0x80);
                w.copy_from_slice(&x.to_le_bytes());
            }
        }
    }
    std::fs::write(out, bytes).unwrap();
}

const EDITED: [&str; 3] = ["model.layers.0.conv.out_proj.weight", "model.layers.1.self_attn.o_proj.weight", "model.layers.2.feed_forward.w2.weight"];

fn weights(path: &Path) -> HashMap<String, RawTensor> {
    loader::load_raw(&[path], "model.").unwrap()
}

fn model(dir: &Path, hz: bool, w: &HashMap<String, RawTensor>) -> FastModel {
    let arch = Arch::from_dir(dir).unwrap();
    let mut m = FastModel::new(&arch, hz, false, None, w).unwrap();
    m.enable_mega(None).unwrap();
    m
}

/// Next tokens and logits of prompts that take the decode step, a short and a long prefill.
fn outputs(m: &mut FastModel) -> Vec<(u32, Vec<u32>)> {
    m.reset().unwrap();
    let mut out = Vec::new();
    for len in [1usize, 17, 600] {
        let prompt: Vec<u32> = (0..len).map(|i| (i * 7 % VOCAB) as u32).collect();
        let mut t = m.feed(&prompt).unwrap();
        for _ in 0..8 {
            out.push((t, m.logits().unwrap().iter().map(|x| x.to_bits()).collect()));
            t = m.step(Some(t)).unwrap();
        }
    }
    out
}

fn derived(dir: &Path) -> PathBuf {
    let p = dir.join("derived.safetensors");
    edit(dir, &p, &EDITED);
    p
}

#[test]
fn variant_outputs_equal_the_derived_model() {
    if no_device() {
        return;
    }
    let d = lfm3_like();
    let der = derived(d.path());
    let amaf = d.path().join("derived.amaf");
    let base_st = SafeTensorsFile::open(&d.path().join("model.safetensors")).unwrap();
    container::compress_delta(&SafeTensorsFile::open(&der).unwrap(), &base_st, &amaf, 4096).unwrap();
    let base = weights(&d.path().join("model.safetensors"));
    for hz in [false, true] {
        let want_base = outputs(&mut model(d.path(), hz, &base));
        let want = outputs(&mut model(d.path(), hz, &weights(&der)));
        assert!(want != want_base, "the edit must change the output");
        for file in [&der, &amaf] {
            let changed = loader::changed_tensors(&[file], "model.", &base).unwrap();
            let mut names: Vec<_> = changed.keys().map(String::as_str).collect();
            names.sort();
            assert_eq!(names, EDITED);
            let mut m = model(d.path(), hz, &base);
            let plain = m.weight_bytes();
            let v = m.add_variant(&base, &changed).unwrap();
            assert!(m.weight_bytes() > plain && m.weight_bytes() < 2 * plain);
            assert!(outputs(&mut m) == want_base, "hz {hz}: adding a variant changed the base");
            m.set_variant(Some(v)).unwrap();
            assert!(outputs(&mut m) == want, "hz {hz}: variant");
            m.set_variant(None).unwrap();
            assert!(outputs(&mut m) == want_base, "hz {hz}: back to the base");
        }
    }
}

#[test]
fn switching_the_variant_resets_the_cache() {
    if no_device() {
        return;
    }
    let d = lfm3_like();
    let der = derived(d.path());
    let base = weights(&d.path().join("model.safetensors"));
    let mut m = model(d.path(), true, &base);
    let v = m.add_variant(&base, &loader::changed_tensors(&[&der], "model.", &base).unwrap()).unwrap();
    m.feed(&[1, 2, 3]).unwrap();
    m.set_variant(None).unwrap();
    assert_eq!(m.position(), 3);
    m.set_variant(Some(v)).unwrap();
    assert_eq!(m.position(), 0);
    assert!(m.set_variant(Some(v + 1)).is_err());
}

#[test]
fn unsupported_variants_say_why() {
    if no_device() {
        return;
    }
    let d = lfm3_like();
    let der = d.path().join("derived.safetensors");
    edit(d.path(), &der, &["model.layers.1.ffn_norm.weight"]);
    let base = weights(&d.path().join("model.safetensors"));
    let mut m = model(d.path(), true, &base);
    let e = m.add_variant(&base, &loader::changed_tensors(&[&der], "model.", &base).unwrap()).unwrap_err();
    assert!(format!("{e:#}").contains("model.layers.1.ffn_norm.weight"), "{e:#}");

    let q = qwen3_like(1, "qwen3", &serde_json::json!({}), false);
    let w = weights(&q.path().join("model.safetensors"));
    let e = model(q.path(), true, &w).add_variant(&w, &HashMap::new()).unwrap_err();
    assert!(format!("{e:#}").contains("LFM3"), "{e:#}");
}
