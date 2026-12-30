//! Qwen4 with `lm_head` in page-locked host memory (AMAF_Q4_HEAD_HOST=1): less VRAM, more host
//! RAM, bit-identical logits for BF16 and `--hz`. Off by default. Skipped (passes) without a CUDA
//! device.
//! AMAF_TEST_MODEL=<dir>: that Qwen4 model instead of the synthetic one.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

fn load(dir: &Path, hz: bool, cache: Option<usize>, head_host: Option<bool>) -> Runner {
    // SAFETY: the only test of this binary, and no other thread is running yet.
    unsafe {
        match head_host {
            Some(true) => std::env::set_var("AMAF_Q4_HEAD_HOST", "1"),
            Some(false) => std::env::set_var("AMAF_Q4_HEAD_HOST", "0"),
            None => std::env::remove_var("AMAF_Q4_HEAD_HOST"),
        }
    }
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
        kvz: false,
        ctx: Some(1024),
        cpu: false,
        expert_vram: Some(cache.unwrap_or(0)),
        expert_cache: cache.is_some(),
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

fn bits(r: &Runner) -> Vec<u32> {
    r.logits().unwrap().iter().map(|x| x.to_bits()).collect()
}

/// Logits after a batched and a short prompt, single tokens, greedy steps and speculative checks.
fn run(r: &mut Runner) -> Vec<Vec<u32>> {
    let ids: Vec<u32> = (0..400u32).map(|i| (i * i * 31 + i * 7 + 5) % 500).collect();
    let mut out = Vec::new();
    for n in [200, 20] {
        r.reset().unwrap();
        let mut next = r.feed(&ids[..n]).unwrap();
        out.push(bits(r));
        for &t in &ids[n..n + 40] {
            next = r.feed(&[t]).unwrap();
            out.push(bits(r));
        }
        for _ in 0..20 {
            let Runner::Q4(m) = r else { panic!("not Qwen4") };
            m.step(None).unwrap();
            out.push(bits(r));
        }
        out.push(vec![next]);
        assert!(r.spec_tokens() > 1);
        for c in ids[n + 120..n + 160].chunks(4) {
            out.push(r.verify(c[0], &c[1..]).unwrap());
        }
    }
    out
}

#[test]
fn lm_head_in_host_memory() {
    if !cudarc::driver::CudaContext::device_count().is_ok_and(|n| n > 0) {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let synthetic = qwen4_like(false);
    let real = std::env::var_os("AMAF_TEST_MODEL").map(std::path::PathBuf::from);
    let dir = real.as_deref().unwrap_or(synthetic.path());
    let mem = |r: &Runner| match r {
        Runner::Q4(m) => m.mem_bytes(),
        _ => panic!("not Qwen4"),
    };
    for hz in [false, true] {
        for cache in [None, Some(3)] {
            let (want, off_mem) = {
                let mut r = load(dir, hz, cache, Some(false));
                (run(&mut r), mem(&r))
            };
            let def_mem = {
                let mut r = load(dir, hz, cache, None);
                assert!(run(&mut r) == want, "hz {hz}, cache {cache:?}: default logits differ");
                mem(&r)
            };
            assert_eq!(def_mem, off_mem, "hz {hz}, cache {cache:?}: AMAF_Q4_HEAD_HOST must be off by default");
            let mut r = load(dir, hz, cache, Some(true));
            let on_mem = mem(&r);
            println!("hz {hz}, cache {cache:?}: {} -> {} KiB VRAM, {} -> {} KiB host", off_mem.0 >> 10, on_mem.0 >> 10, off_mem.1 >> 10, on_mem.1 >> 10);
            assert!(on_mem.0 < off_mem.0, "hz {hz}, cache {cache:?}: expected less VRAM");
            assert!(on_mem.1 > off_mem.1, "hz {hz}, cache {cache:?}: expected more host RAM");
            assert!(run(&mut r) == want, "hz {hz}, cache {cache:?}: other logits");
        }
    }
}
