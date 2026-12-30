//! Dory 2.0 on a synthetic model (random weights): the CUDA engine against the f32 reference,
//! `--hz` against BF16 bit by bit, batched prefill against token by token. Skipped (passes)
//! without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use amafloat_engine::runtime::{self, EngineArgs, Runner};
use clap::Parser;

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    engine: EngineArgs,
}

fn load(dir: &std::path::Path, extra: &[&str]) -> Runner {
    let mut args = vec!["test", "--model", dir.to_str().unwrap(), "--ctx", "256"];
    args.extend(extra);
    runtime::load(&Args::parse_from(args).engine).unwrap().runner
}

/// Logits after `prompt` and after each of `rest`.
fn run(m: &mut Runner, prompt: &[u32], rest: &[u32]) -> Vec<Vec<f32>> {
    m.reset().unwrap();
    m.feed(prompt).unwrap();
    let mut out = vec![m.logits().unwrap()];
    for t in rest {
        m.feed(&[*t]).unwrap();
        out.push(m.logits().unwrap());
    }
    out
}

fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let err = |(a, b): (&Vec<f32>, &Vec<f32>)| {
        let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
        (d / b.iter().map(|b| b * b).sum::<f32>()).sqrt()
    };
    a.iter().zip(b).map(err).fold(0.0, f32::max)
}

#[test]
fn matches_the_reference() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let dir = dory_like();
    let ids: Vec<u32> = (0..70).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let (prompt, rest) = ids.split_at(60);
    let want = run(&mut load(dir.path(), &["--engine", "candle", "--cpu"]), prompt, rest);
    let mut bf = load(dir.path(), &[]);
    let batched = run(&mut bf, prompt, rest);
    let err = worst(&batched, &want);
    assert!(err < 0.05, "batched prefill, then decode: relative error {err}");
    // The first token alone, then one by one: no batched prefill.
    let single = run(&mut bf, &ids[..1], &ids[1..]);
    let err = worst(&single[59..], &want);
    assert!(err < 0.05, "decode: relative error {err}");
    // Saved after token 40, compressed, another chat, back.
    assert!(bf.can_snapshot());
    run(&mut bf, &ids[..1], &ids[1..40]);
    let mut snap = bf.save().unwrap();
    for z in [false, true] {
        if z {
            snap.compress();
        }
        run(&mut bf, prompt, rest);
        bf.restore(&snap).unwrap();
        for (i, &t) in ids.iter().enumerate().skip(40) {
            bf.feed(&[t]).unwrap();
            assert!(bf.logits().unwrap() == single[i], "token {i} after a restore differs, compressed {z}");
        }
    }
    drop(bf);
    let hz = run(&mut load(dir.path(), &["--hz"]), &ids[..1], &ids[1..]);
    assert!(hz == single, "--hz differs from BF16");
}

/// With tied embeddings the lm_head is the embedding's own matrix.
#[test]
fn tied_embeddings_match_the_reference() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let dir = dory_like();
    let path = dir.path().join("config.json");
    let mut cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    cfg["tie_word_embeddings"] = true.into();
    std::fs::write(&path, cfg.to_string()).unwrap();
    let ids: Vec<u32> = (0..12).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let want = run(&mut load(dir.path(), &["--engine", "candle", "--cpu"]), &ids[..1], &ids[1..]);
    let bf = run(&mut load(dir.path(), &[]), &ids[..1], &ids[1..]);
    let err = worst(&bf, &want);
    assert!(err < 0.05, "relative error {err}");
    let hz = run(&mut load(dir.path(), &["--hz"]), &ids[..1], &ids[1..]);
    assert!(hz == bf, "--hz differs from BF16");
}
