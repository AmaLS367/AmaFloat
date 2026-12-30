//! `--cachez` on CUDA: a chat whose state was saved, compressed and restored goes on exactly like
//! one that never left the GPU: the same tokens, logits and state (SHA-256). With `--kvz` too,
//! whose saved states are those of the plain KV cache.
//! AMAF_CACHEZ_MODEL=<dir> (AMAF_CACHEZ_HZ=1): a real model, 200 tokens. Skipped (passes)
//! without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;
use std::time::Instant;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use amafloat_engine::snapshot::Snapshot;
use sha2::{Digest, Sha256};

fn load(dir: &Path, hz: bool, kvz: bool) -> Runner {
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
        ctx: Some(1024),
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
    runtime::load(&args).unwrap().runner
}

fn sha256(s: &Snapshot) -> [u8; 32] {
    let mut h = Sha256::new();
    s.for_each_buffer(|b| h.update(b)).unwrap();
    h.finalize().into()
}

fn argmax(l: &[f32]) -> u32 {
    (0..l.len()).fold(0, |b, j| if l[j] > l[b] { j } else { b }) as u32
}

/// `steps` greedy tokens with their logits. `every` > 0: before every so many steps the chat
/// is saved, compressed, pushed out by another one and restored.
fn chat(r: &mut Runner, prompt: &[u32], steps: usize, every: usize) -> (Vec<u32>, Vec<Vec<f32>>, Vec<[u8; 32]>) {
    r.reset().unwrap();
    r.feed(prompt).unwrap();
    let (mut toks, mut out, mut states) = (Vec::new(), vec![r.logits().unwrap()], Vec::new());
    for i in 0..steps {
        if every > 0 && i % every == 0 {
            let mut s = r.save().unwrap();
            let digest = sha256(&s);
            states.push(digest);
            let raw = s.bytes();
            let t = Instant::now();
            s.compress();
            let tc = t.elapsed();
            assert_eq!(sha256(&s), digest, "compressed state differs");
            assert_eq!(s.raw_bytes(), raw);
            r.reset().unwrap();
            r.feed(&prompt.iter().rev().copied().collect::<Vec<_>>()).unwrap();
            let t = Instant::now();
            r.restore(&s).unwrap();
            if i == 0 {
                eprintln!("  {} -> {} bytes (x{:.3}), compress {tc:.0?}, restore {:.0?}", raw, s.bytes(), s.bytes() as f64 / raw as f64, t.elapsed());
            }
            assert_eq!(sha256(&r.save().unwrap()), digest, "restored state differs");
        }
        let t = argmax(out.last().unwrap());
        r.feed(&[t]).unwrap();
        toks.push(t);
        out.push(r.logits().unwrap());
    }
    (toks, out, states)
}

fn check(name: &str, dir: &Path, hz: bool, prompt: &[u32], steps: usize, every: usize) {
    let bits = |l: &Vec<Vec<f32>>| l.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut want = None;
    for kvz in [false, true] {
        eprintln!("{name}, hz {hz}, kvz {kvz}");
        let mut r = load(dir, hz, kvz);
        let (toks, logits, _) = chat(&mut r, prompt, steps, 0);
        let (toks0, logits0, states0) = want.get_or_insert_with(|| (toks.clone(), bits(&logits), None));
        assert!(*toks0 == toks && *logits0 == bits(&logits), "{name}, kvz {kvz}: an uninterrupted chat differs");
        let (toks, logits, states) = chat(&mut r, prompt, steps, every);
        assert!(*toks0 == toks && *logits0 == bits(&logits), "{name}, kvz {kvz}: a restored chat differs");
        assert!(*states0.get_or_insert(states.clone()) == states, "{name}: KVZ state differs from the plain one");
    }
}

#[test]
fn restored_chat_is_bit_identical() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    // SAFETY: only the CUDA engine reads the environment; no other thread writes it.
    unsafe {
        std::env::set_var("AMAF_HZ_SPLIT", "0");
        std::env::set_var("AMAF_PREFILL_T", "128");
    }
    if let Some(m) = std::env::var_os("AMAF_CACHEZ_MODEL") {
        let prompt: Vec<u32> = (0..300).map(|i| (i * 7919 + 13) % 20000).collect();
        check("model", Path::new(&m), std::env::var_os("AMAF_CACHEZ_HZ").is_some(), &prompt, 200, 20);
        return;
    }
    let prompt: Vec<u32> = (0..40).map(|i| (i * 37 + 11) % 256).collect();
    let models = [
        ("qwen3", qwen3_heads(5, "qwen3", &serde_json::json!({}), false, 16, 8)),
        ("lfm3", lfm3_like()),
        ("qwen35", qwen35_like()),
        ("qwen4", qwen4_like(true)),
        ("kvz pool", qwen3_like(5, "qwen3", &serde_json::json!({}), true)),
    ];
    for (name, d) in &models {
        for hz in [false, true] {
            check(name, d.path(), hz, &prompt, 40, 8);
        }
    }
}
