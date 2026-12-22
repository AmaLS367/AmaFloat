//! Batched decode of several sequences (`serve --parallel`) on CUDA against the same sequences
//! alone: equal tokens and bit-identical logits. AMAF_LANES_MODEL=<dir> (AMAF_LANES_HZ=1): a
//! real model, with timings. Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;
use std::time::Instant;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

fn load(model: &Path, hz: bool, ctx: usize) -> Runner {
    let a = EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: Some(Backend::Cuda),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(ctx),
        cpu: true,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        mtp: false,
        dflash: None,
    };
    runtime::load(&a).unwrap().runner
}

fn bits(l: Vec<f32>) -> Vec<u32> {
    l.into_iter().map(f32::to_bits).collect()
}

/// Prompts of different lengths (`base` ids below 500), 24 greedy tokens each.
fn check(model: &Path, hz: bool, ctx: usize, base: usize) {
    const N: usize = 24;
    let prompts: Vec<Vec<u32>> = (0..4).map(|l| (0..base + 17 * l).map(|i| ((i * 37 + 11 + 101 * l) % 500) as u32).collect()).collect();
    // Alone, one after the other: tokens and logits after the prompt and every step.
    let mut r = load(model, hz, ctx);
    let mut want = Vec::new();
    let mut plain = 0.0;
    for p in &prompts {
        r.reset().unwrap();
        let mut t = r.feed(p).unwrap();
        let mut steps = vec![(t, bits(r.logits().unwrap()))];
        for _ in 0..N {
            let t0 = Instant::now();
            t = r.feed(&[t]).unwrap();
            plain += t0.elapsed().as_secs_f64() * 1e3 / (4 * N) as f64;
            steps.push((t, bits(r.logits().unwrap())));
        }
        want.push(steps);
    }
    drop(r);
    let mut r = load(model, hz, ctx);
    r.enable_lanes(4).unwrap();
    // Lanes join one by one, while the ones before them decode; at each stage a lane sits out.
    let mut at = [0usize; 4];
    let mut batch = [(0.0, 0); 5];
    for l in 0..4 {
        r.select(l).unwrap();
        assert_eq!(r.feed(&prompts[l]).unwrap(), want[l][0].0, "prompt, lane {l}");
        assert!(bits(r.logits().unwrap()) == want[l][0].1, "prompt logits, lane {l}");
        for round in 0..4 {
            let feeds: Vec<(usize, u32)> = (0..=l).filter(|&k| l == 0 || k != round).map(|k| (k, want[k][at[k]].0)).collect();
            let t0 = Instant::now();
            let got = r.batch_step(&feeds).unwrap();
            batch[feeds.len()].0 += t0.elapsed().as_secs_f64() * 1e3;
            batch[feeds.len()].1 += 1;
            for (&(k, _), t) in feeds.iter().zip(got) {
                at[k] += 1;
                assert_eq!(t, want[k][at[k]].0, "lane {k} of {feeds:?}, step {}", at[k]);
                assert!(bits(r.batch_logits(k).unwrap()) == want[k][at[k]].1, "logits, lane {k} of {feeds:?}, step {}", at[k]);
            }
        }
    }
    // Plain steps and a verify on single lanes after batches, then batches again.
    for l in [2, 0, 3, 1] {
        r.select(l).unwrap();
        assert_eq!(r.feed(&[want[l][at[l]].0]).unwrap(), want[l][at[l] + 1].0, "step, lane {l}");
        assert!(bits(r.logits().unwrap()) == want[l][at[l] + 1].1, "step logits, lane {l}");
        at[l] += 1;
        let next: Vec<u32> = want[l][at[l]..].iter().map(|s| s.0).collect();
        // The second draft is wrong: two tokens accepted.
        assert_eq!(r.verify(next[0], &[next[1], (next[2] + 1) % 500]).unwrap(), next[1..3], "verify, lane {l}");
        at[l] += 2;
    }
    while (0..4).any(|k| at[k] < N) {
        let feeds: Vec<(usize, u32)> = (0..4).filter(|&k| at[k] < N).map(|k| (k, want[k][at[k]].0)).collect();
        let t0 = Instant::now();
        let got = r.batch_step(&feeds).unwrap();
        batch[feeds.len()].0 += t0.elapsed().as_secs_f64() * 1e3;
        batch[feeds.len()].1 += 1;
        for (&(k, _), t) in feeds.iter().zip(got) {
            at[k] += 1;
            assert_eq!(t, want[k][at[k]].0, "lane {k}, step {}", at[k]);
            assert!(bits(r.batch_logits(k).unwrap()) == want[k][at[k]].1, "logits, lane {k}, step {}", at[k]);
        }
    }
    // A lane starts over with another prompt; its neighbour's state stays.
    r.select(1).unwrap();
    r.reset().unwrap();
    assert_eq!(r.feed(&prompts[3]).unwrap(), want[3][0].0);
    let got = r.batch_step(&[(3, want[3][N].0), (1, want[3][0].0)]).unwrap();
    assert_eq!(got[1], want[3][1].0, "a reused lane");
    let ms: Vec<String> = (1..5).filter(|&n| batch[n].1 > 0).map(|n| format!("{n}: {:.2}", batch[n].0 / batch[n].1 as f64)).collect();
    println!("{} hz {hz}: step {plain:.2} ms; batch of {} ms", model.display(), ms.join(", "));
}

#[test]
fn lanes_match_single_runs() {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    // The prefill chunk follows the free VRAM, which the lanes' caches take some of, and the last
    // bits of a prompt's GEMMs follow the chunk: pin it, to compare the lanes and nothing else.
    // SAFETY: only the CUDA engine reads the environment; no other thread writes it.
    unsafe { std::env::set_var("AMAF_PREFILL_T", "128") };
    if let Some(m) = std::env::var_os("AMAF_LANES_MODEL") {
        return check(Path::new(&m), std::env::var_os("AMAF_LANES_HZ").is_some(), 1024, 600);
    }
    // 512 embedding rows are too few for the split-K of --hz.
    // SAFETY: as above.
    unsafe { std::env::set_var("AMAF_HZ_SPLIT", "0") };
    let qwen3 = qwen3_like(5, "qwen3", &serde_json::json!({}), false);
    let muse = muse_like();
    for hz in [false, true] {
        check(qwen3.path(), hz, 256, 60);
        check(muse.path(), hz, 256, 60);
    }
}
