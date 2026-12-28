//! Batched decode of several sequences (`serve --parallel`) against the same sequences alone:
//! equal tokens and bit-identical logits.
use std::path::Path;
use std::time::Instant;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

fn load(be: Backend, model: &Path, hz: bool, ctx: usize) -> Runner {
    let a = EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: Some(be),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz,
        kvz: false,
        ctx: Some(ctx),
        cpu: true,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        bit_split: Default::default(),
        mtp: false,
        dflash: None,
        assistant: None,
        offload: Default::default(),
    };
    runtime::load(&a).unwrap().runner
}

fn bits(l: Vec<f32>) -> Vec<u32> {
    l.into_iter().map(f32::to_bits).collect()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Prompts of different lengths (`base` ids below 500), 24 greedy tokens each.
pub fn check(be: Backend, model: &Path, hz: bool, ctx: usize, base: usize) {
    const N: usize = 24;
    let prompts: Vec<Vec<u32>> = (0..4).map(|l| (0..base + 17 * l).map(|i| ((i * 37 + 11 + 101 * l) % 500) as u32).collect()).collect();
    // Alone, one after the other: tokens and logits after the prompt and every step.
    let mut r = load(be, model, hz, ctx);
    let mut want = Vec::new();
    let mut plain = Vec::new();
    for p in &prompts {
        r.reset().unwrap();
        let mut t = r.feed(p).unwrap();
        let mut steps = vec![(t, bits(r.logits().unwrap()))];
        for _ in 0..N {
            let t0 = Instant::now();
            t = r.feed(&[t]).unwrap();
            plain.push(t0.elapsed().as_secs_f64() * 1e3);
            steps.push((t, bits(r.logits().unwrap())));
        }
        want.push(steps);
    }
    drop(r);
    let mut r = load(be, model, hz, ctx);
    r.enable_lanes(4).unwrap();
    // Lanes join one by one, while the ones before them decode; at each stage a lane sits out.
    let mut at = [0usize; 4];
    let mut batch = vec![Vec::new(); 5];
    for l in 0..4 {
        r.select(l).unwrap();
        assert_eq!(r.feed(&prompts[l]).unwrap(), want[l][0].0, "prompt, lane {l}");
        assert!(bits(r.logits().unwrap()) == want[l][0].1, "prompt logits, lane {l}");
        for round in 0..4 {
            let feeds: Vec<(usize, u32)> = (0..=l).filter(|&k| l == 0 || k != round).map(|k| (k, want[k][at[k]].0)).collect();
            let t0 = Instant::now();
            let got = r.batch_step(&feeds).unwrap();
            batch[feeds.len()].push(t0.elapsed().as_secs_f64() * 1e3);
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
        if r.spec_tokens() > 0 {
            let next: Vec<u32> = want[l][at[l]..].iter().map(|s| s.0).collect();
            // The second draft is wrong: two tokens accepted.
            assert_eq!(r.verify(next[0], &[next[1], (next[2] + 1) % 500]).unwrap(), next[1..3], "verify, lane {l}");
            at[l] += 2;
        }
    }
    while (0..4).any(|k| at[k] < N) {
        let feeds: Vec<(usize, u32)> = (0..4).filter(|&k| at[k] < N).map(|k| (k, want[k][at[k]].0)).collect();
        let t0 = Instant::now();
        let got = r.batch_step(&feeds).unwrap();
        batch[feeds.len()].push(t0.elapsed().as_secs_f64() * 1e3);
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
    let ms: Vec<String> = batch.iter_mut().enumerate().filter(|(_, v)| !v.is_empty()).map(|(n, v)| format!("{n}: {:.2}", median(v))).collect();
    println!("{} hz {hz}: step {:.2} ms; batch of {} ms (medians)", model.display(), median(&mut plain), ms.join(", "));
}
