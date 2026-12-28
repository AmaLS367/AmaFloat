//! Qwen4 experts streamed from the SSD (AMAF_Q4_SSD=<file>): the same logits as with all of
//! them in memory, with host memory for only a few. Skipped (passes) without a CUDA device.
//! AMAF_TEST_MODEL=<dir>: that Qwen4 model instead of the synthetic one; AMAF_TEST_SSD_RAM:
//! MiB of host memory (default 4); AMAF_TEST_DIR: where the expert files go.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

fn load(dir: &Path, hz: bool, kvz: bool, batched: bool, ssd: Option<(&Path, &str)>) -> anyhow::Result<Runner> {
    // SAFETY: the only test of this binary, and no other thread reads the environment now.
    unsafe {
        std::env::set_var("AMAF_Q4_SSD", ssd.map_or(Path::new(""), |s| s.0));
        std::env::set_var("AMAF_Q4_SSD_RAM", ssd.map_or("", |s| s.1));
        // Batched prompts round differently from single tokens, and by the size of the batch.
        std::env::set_var("AMAF_PREFILL", if batched { "1" } else { "0" });
        std::env::set_var("AMAF_PREFILL_T", "128");
        std::env::set_var("AMAF_Q4_EMBED_HOST", if ssd.is_some() { "1" } else { "0" });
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
        kvz,
        ctx: Some(1024),
        cpu: false,
        expert_vram: Some(0),
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        bit_split: Default::default(),
        mtp: false,
        dflash: None,
        assistant: None,
        offload: Default::default(),
    };
    Ok(runtime::load(&args)?.runner)
}

/// Logits after a long and a short prompt, single tokens and greedy steps.
fn run(r: &mut Runner) -> anyhow::Result<Vec<Vec<u32>>> {
    let ids: Vec<u32> = (0..400u32).map(|i| (i * i * 31 + i * 7 + 5) % 500).collect();
    let mut out = Vec::new();
    for n in [200, 20] {
        r.reset()?;
        out.push(vec![r.feed(&ids[..n])?]);
        for &t in &ids[n..n + 40] {
            r.feed(&[t])?;
            out.push(r.logits()?.iter().map(|x| x.to_bits()).collect());
        }
        for _ in 0..40 {
            let Runner::Q4(m) = r else { panic!("not Qwen4") };
            out.push(vec![m.step(None)?]);
            out.push(r.logits()?.iter().map(|x| x.to_bits()).collect());
        }
    }
    Ok(out)
}

#[test]
fn experts_from_the_ssd() {
    if !cudarc::driver::CudaContext::device_count().is_ok_and(|n| n > 0) {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let synthetic = qwen4_like(false);
    let real = std::env::var_os("AMAF_TEST_MODEL").map(std::path::PathBuf::from);
    let dir = real.as_deref().unwrap_or(synthetic.path());
    let tmp = std::env::var_os("AMAF_TEST_DIR").map_or_else(tempfile::tempdir, tempfile::tempdir_in).unwrap();
    let ram = std::env::var("AMAF_TEST_SSD_RAM").unwrap_or("4".into());
    for (hz, kvz, batched) in [(false, false, false), (true, false, false), (false, false, true), (true, false, true), (true, true, true)] {
        let want = run(&mut load(dir, hz, kvz, batched, None).unwrap()).unwrap();
        let file = tmp.path().join(if hz { "hz" } else { "bf16" });
        // Written, then found again; a little memory, then enough for all experts; without and
        // with guesses of the next layer's experts.
        for (ram, guess) in [(&ram[..], "0"), (&ram[..], "1"), ("2048", "1")] {
            // SAFETY: as in `load`.
            unsafe { std::env::set_var("AMAF_Q4_SSD_GUESS", guess) };
            let mut r = load(dir, hz, kvz, batched, Some((&file, ram))).unwrap();
            let t0 = std::time::Instant::now();
            let got = run(&mut r).unwrap();
            let bad = (0..want.len()).filter(|&i| got[i] != want[i]).collect::<Vec<_>>();
            assert!(bad.is_empty(), "hz {hz}, kvz {kvz}, batched {batched}, {ram} MiB: other logits at {bad:?}");
            let Runner::Q4(m) = &r else { panic!("not Qwen4") };
            let (s, mem) = (m.ssd_stats().unwrap(), m.mem_bytes());
            println!(
                "hz {hz}, kvz {kvz}, batched {batched}, {ram} MiB: {} KiB VRAM, {:.1} ms/token, {:.1}% hits, {:.2} ms/token waiting for the SSD, {} of {} guesses right",
                mem.0 >> 10,
                t0.elapsed().as_secs_f64() * 1e3 / s.tokens as f64,
                s.hits as f64 / s.reads as f64 * 100.0,
                s.wait.as_secs_f64() * 1e3 / s.tokens as f64,
                s.right,
                s.guesses
            );
            assert_eq!(s.guesses > 0, guess == "1");
        }
    }
    // Another layout's file is refused; damaged experts are an error, not a hang.
    let file = tmp.path().join("hz");
    assert!(load(dir, false, false, true, Some((&file, "2048"))).is_err());
    let mut b = std::fs::read(&file).unwrap();
    let n = b.len();
    b[..n / 2].iter_mut().step_by(1000).for_each(|x| *x ^= 1);
    std::fs::write(&file, b).unwrap();
    let e = load(dir, true, false, true, Some((&file, "2048"))).and_then(|mut r| run(&mut r)).unwrap_err();
    assert!(format!("{e:#}").contains("damaged"), "{e:#}");
}
