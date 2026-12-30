//! Batched decode of several sequences (`serve --parallel`) against the same sequences alone:
//! equal tokens and bit-identical logits.
use std::path::Path;
use std::time::Instant;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

/// The engine options of a run besides model, backend and context.
pub type Opts<'a> = &'a dyn Fn(&mut EngineArgs);

fn load(be: Backend, model: &Path, opts: Opts, ctx: usize) -> Runner {
    let mut a = EngineArgs {
        model: model.to_path_buf(),
        weights: Vec::new(),
        engine: Engine::Fast,
        backend: Some(be),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz: false,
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
        overlay: None,
        offload: Default::default(),
    };
    opts(&mut a);
    runtime::load(&a).unwrap().runner
}

fn bits(l: Vec<f32>) -> Vec<u32> {
    l.into_iter().map(f32::to_bits).collect()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    v[v.len() / 2]
}

const N: usize = 24;

/// Prompts of different lengths (`base` ids below 500).
fn prompts(base: usize) -> Vec<Vec<u32>> {
    (0..4).map(|l| (0..base + 17 * l).map(|i| ((i * 37 + 11 + 101 * l) % 500) as u32).collect()).collect()
}

/// Lanes of prompts of different lengths, 24 greedy tokens each.
pub fn check(be: Backend, model: &Path, what: &str, opts: Opts, ctx: usize, base: usize) {
    let prompts = prompts(base);
    // Alone, one after the other: tokens and logits after the prompt and every step.
    let mut r = load(be, model, opts, ctx);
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
    let mut r = load(be, model, opts, ctx);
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
        let t = want[l][at[l]].0;
        let next = if l % 2 == 0 { r.feed(&[t]) } else { r.advance_greedy(t, 1) };
        assert_eq!(next.unwrap(), want[l][at[l] + 1].0, "step, lane {l}");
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
    println!("{} {what}: step {:.2} ms; batch of {} ms (medians)", model.display(), median(&mut plain), ms.join(", "));
}

/// Lanes that are saved, start over, are restored and go back while their neighbours hold their
/// state: everyone goes on as if alone. `raw`: the model's compressed KV caches overflow.
pub fn churn(be: Backend, model: &Path, what: &str, opts: Opts, raw: bool) {
    let prompts = prompts(20);
    let mut r = load(be, model, opts, 256);
    let mut want = Vec::new();
    for p in &prompts {
        r.reset().unwrap();
        let mut t = r.feed(p).unwrap();
        let mut steps = vec![(t, bits(r.logits().unwrap()))];
        for _ in 0..N {
            t = r.feed(&[t]).unwrap();
            steps.push((t, bits(r.logits().unwrap())));
        }
        want.push(steps);
    }
    drop(r);
    let mut r = load(be, model, opts, 256);
    r.enable_lanes(3).unwrap();
    for l in 0..3 {
        r.select(l).unwrap();
        assert_eq!(r.feed(&prompts[l]).unwrap(), want[l][0].0, "{what}: prompt, lane {l}");
    }
    let most = |r: &Runner| r.kvz_overflow_bytes().unwrap().unwrap_or(0);
    let mut peak = 0;
    for i in 0..N {
        let l = i % 3;
        r.select(l).unwrap();
        let mut s = r.save().unwrap();
        if i % 2 == 1 {
            s.compress();
        }
        r.reset().unwrap();
        assert_eq!(r.feed(&prompts[3]).unwrap(), want[3][0].0, "{what}: another prompt, lane {l}, round {i}");
        r.restore(&s).unwrap();
        if r.can_rewind() {
            r.feed(&prompts[3][..9]).unwrap();
            r.rewind(prompts[l].len() + i).unwrap();
        }
        let feeds: Vec<(usize, u32)> = (0..3).map(|k| (k, want[k][i].0)).collect();
        let got = r.batch_step(&feeds).unwrap();
        for k in 0..3 {
            assert_eq!(got[k], want[k][i + 1].0, "{what}: lane {k}, round {i}");
            assert!(bits(r.batch_logits(k).unwrap()) == want[k][i + 1].1, "{what}: logits, lane {k}, round {i}");
        }
        peak = peak.max(most(&r));
    }
    assert!(!raw || peak > 0, "{what}: no overflow rows, nothing tested");
    // The others empty: a lane's reset leaves nothing behind.
    for l in 0..3 {
        r.select(l).unwrap();
        r.reset().unwrap();
    }
    assert_eq!(most(&r), 0, "{what}: overflow rows of empty lanes");
    println!("{} {what}: lanes saved, restored and reused; at most {} KiB of overflow rows", model.display(), peak >> 10);
}
