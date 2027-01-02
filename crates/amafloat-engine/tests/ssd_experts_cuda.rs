//! Qwen4 experts streamed from the SSD (AMAF_Q4_SSD=<file>): the same logits as with all of
//! them in memory, with host memory for only a few. Skipped (passes) without a CUDA device.
//! AMAF_TEST_MODEL=<dir>: that Qwen4 model instead of the synthetic one; AMAF_TEST_SSD_RAM:
//! MiB of host memory (default 4); AMAF_TEST_SSD_VRAM: of VRAM (default 2.3); AMAF_TEST_DIR: where the expert files go.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::Path;

use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};

/// How prompts run: token by token, in batched chunks, or layer by layer (chunk size).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Prompt {
    Tokens,
    Chunks(usize),
    Pass(usize),
}
use Prompt::*;

/// `--kv-host` for `load`.
static KV_HOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn load(dir: &Path, hz: bool, kvz: bool, prompt: Prompt, ssd: Option<(&Path, &str)>) -> anyhow::Result<Runner> {
    // SAFETY: the only test of this binary, and no other thread reads the environment now.
    unsafe {
        std::env::set_var("AMAF_Q4_SSD", ssd.map_or(Path::new(""), |s| s.0));
        std::env::set_var("AMAF_Q4_SSD_RAM", ssd.map_or("", |s| s.1));
        // Batched prompts round differently from single tokens, and by the size of the batch.
        let (on, t, pass) = match prompt {
            Tokens => ("0", 128, "0"),
            Chunks(t) => ("1", t, "0"),
            Pass(t) => ("1", t, "150"),
        };
        std::env::set_var("AMAF_PREFILL", on);
        std::env::set_var("AMAF_PREFILL_T", t.to_string());
        std::env::set_var("AMAF_Q4_PF_PASS", pass);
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
        kv_host: KV_HOST.load(std::sync::atomic::Ordering::Relaxed),
        bit_split: Default::default(),
        mtp: false,
        dflash: None,
        assistant: None,
        overlay: None,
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

/// Copy a Qwen4 model dir into a new temp dir, optionally dropping all `.experts.` tensors and/or
/// mutating one non-expert weight to simulate a different model with the same config and shapes.
fn copy_model(src: &Path, strip_experts: bool, mutate_weight: bool) -> tempfile::TempDir {
    let dst = tempfile::tempdir().unwrap();
    for name in ["config.json", "tokenizer.json"] {
        std::fs::copy(src.join(name), dst.path().join(name)).unwrap();
    }
    let files = amafloat_core::safetensors::find_files(src).unwrap();
    let tensors = amafloat_engine::loader::load_raw(&files, "").unwrap();
    let mut names: Vec<_> = tensors.keys().cloned().collect();
    names.sort();
    let mut hdr = serde_json::Map::new();
    let mut data = Vec::new();
    let mut mutated = false;
    for name in names {
        if strip_experts && name.contains(".experts.") {
            continue;
        }
        let t = &tensors[&name];
        let mut bytes = t.data().unwrap().into_owned();
        if mutate_weight && !mutated && !name.contains(".experts.") && !name.contains("ngram_embedding") && t.dtype == "BF16" && bytes.len() >= 2 {
            bytes[0] ^= 1;
            mutated = true;
        }
        let start = data.len();
        data.extend_from_slice(&bytes);
        let end = data.len();
        hdr.insert(name, serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [start, end]}));
    }
    assert!(!mutate_weight || mutated, "failed to mutate a non-expert weight");
    let mut h = serde_json::Value::Object(hdr).to_string().into_bytes();
    h.resize(h.len().next_multiple_of(8), b' ');
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend(h);
    out.extend(data);
    std::fs::write(dst.path().join("model.safetensors"), out).unwrap();
    dst
}

/// A copy of the model with one bit of its last expert tensor changed.
fn copy_experts_changed(dir: &Path) -> tempfile::TempDir {
    let d = copy_model(dir, false, false);
    let p = d.path().join("model.safetensors");
    let mut b = std::fs::read(&p).unwrap();
    let n = 8 + u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let h: serde_json::Value = serde_json::from_slice(&b[8..n]).unwrap();
    let at = h.as_object().unwrap().iter().filter(|(k, _)| k.contains(".experts.")).map(|(_, v)| v["data_offsets"][0].as_u64().unwrap()).max().unwrap();
    b[n + at as usize] ^= 1;
    std::fs::write(&p, b).unwrap();
    d
}

/// Layer by layer in one chunk: the logits of a batched chunk, bit by bit. In several: as close
/// to token by token as chunks are (cuBLAS rounds by the size of the batch).
fn layer_by_layer(dir: &Path) {
    let logits = |hz, prompt| -> Vec<f32> {
        let mut r = load(dir, hz, false, prompt, None).unwrap();
        let ids: Vec<u32> = (0..400u32).map(|i| (i * i * 31 + i * 7 + 5) % 500).collect();
        r.feed(&ids[..140]).unwrap();
        let mut v = r.logits().unwrap();
        r.feed(&ids[140..]).unwrap();
        v.extend(r.logits().unwrap());
        v
    };
    for hz in [false, true] {
        let same = logits(hz, Chunks(150)).iter().zip(logits(hz, Pass(150))).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        // (260 tokens are two chunks, and two passes.)
        assert_eq!(same, 0, "hz {hz}: one chunk per pass, other logits");
        let want = logits(hz, Tokens);
        let off = |v: Vec<f32>| {
            (v.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / want.iter().map(|b| (*b as f64).powi(2)).sum::<f64>()).sqrt()
        };
        let (chunks, pass) = (off(logits(hz, Chunks(32))), off(logits(hz, Pass(32))));
        println!("hz {hz}: relative distance from token by token: chunks {chunks:.2e}, layer by layer {pass:.2e}");
        assert!(pass < 2.0 * chunks + 1e-3, "hz {hz}: layer by layer {pass:.2e} off, chunks {chunks:.2e}");
    }
}

/// The matrices of a layer decoded once for all chunks of a pass: the same bits whether the
/// buffer holds all of them or (smaller and smaller) only some.
fn dense_once(dir: &Path) {
    let logits = |dense, wb| -> Vec<u32> {
        // SAFETY: as in `load`.
        unsafe {
            std::env::set_var("AMAF_Q4_PF_DENSE", dense);
            std::env::set_var("AMAF_Q4_PF_WB", wb);
        }
        let mut r = load(dir, true, false, Pass(32), None).unwrap();
        r.feed(&(0..400u32).map(|i| (i * i * 31 + i * 7 + 5) % 500).collect::<Vec<_>>()).unwrap();
        unsafe {
            std::env::remove_var("AMAF_Q4_PF_DENSE");
            std::env::remove_var("AMAF_Q4_PF_WB");
        }
        r.logits().unwrap().iter().map(|x| x.to_bits()).collect()
    };
    let want = logits("1", "8");
    for wb in ["1", "2", "3", "4", "8"] {
        assert!(logits("0", wb) == want, "{wb} experts per batch: other logits");
    }
}

/// Attention over selected groups for all tokens of a chunk at once: the bits of one by one.
fn batched_qsa(dir: &Path) {
    let logits = |hz, kvz, on| -> Vec<u32> {
        // SAFETY: as in `load`.
        unsafe { std::env::set_var("AMAF_Q4_PF_QSA", on) };
        let mut r = load(dir, hz, kvz, Chunks(150), None).unwrap();
        let ids: Vec<u32> = (0..700u32).map(|i| (i * i * 31 + i * 7 + 5) % 500).collect();
        let mut v = Vec::new();
        for c in [&ids[..7], &ids[7..420], &ids[420..]] {
            r.feed(c).unwrap();
            v.extend(r.logits().unwrap().iter().map(|x| x.to_bits()));
        }
        unsafe { std::env::remove_var("AMAF_Q4_PF_QSA") };
        v
    };
    for (hz, kvz) in [(false, false), (true, false), (true, true)] {
        assert!(logits(hz, kvz, "1") == logits(hz, kvz, "0"), "hz {hz}, kvz {kvz}: batched QSA has other logits");
    }
}

/// KV caches in host memory next to experts from the SSD: the bits of caches in VRAM, before and
/// after the index has to select, for prompts in passes and single tokens.
fn kv_in_host_memory(dir: &Path, tmp: &Path, ram: &str) {
    let logits = |hz, kvz, prompt, host| -> Vec<Vec<u32>> {
        KV_HOST.store(host, std::sync::atomic::Ordering::Relaxed);
        let file = tmp.join(if hz { "hz" } else { "bf16" });
        let mut r = load(dir, hz, kvz, prompt, Some((&file, ram))).unwrap();
        KV_HOST.store(false, std::sync::atomic::Ordering::Relaxed);
        let ids: Vec<u32> = (0..700u32).map(|i| (i * i * 31 + i * 7 + 5) % 500).collect();
        let mut v = Vec::new();
        for c in [&ids[..7], &ids[7..420], &ids[420..]] {
            r.feed(c).unwrap();
            for _ in 0..12 {
                v.push(r.logits().unwrap().iter().map(|x| x.to_bits()).collect());
                let Runner::Q4(m) = &mut r else { panic!("not Qwen4") };
                m.step(None).unwrap();
            }
        }
        v
    };
    for (hz, kvz) in [(false, false), (true, false), (true, true)] {
        for prompt in [Tokens, Pass(32)] {
            let (want, got) = (logits(hz, kvz, prompt, false), logits(hz, kvz, prompt, true));
            let bad: Vec<usize> = (0..want.len()).filter(|&i| want[i] != got[i]).collect();
            assert!(bad.is_empty(), "hz {hz}, kvz {kvz}, {prompt:?}: KV in host memory, other logits at {bad:?}");
        }
    }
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
    dense_once(dir);
    batched_qsa(dir);
    layer_by_layer(dir);
    for (hz, kvz, batched) in
        [(false, false, Tokens), (true, false, Tokens), (true, false, Chunks(128)), (false, false, Pass(32)), (true, false, Pass(32)), (true, true, Pass(32))]
    {
        let want = run(&mut load(dir, hz, kvz, batched, None).unwrap()).unwrap();
        let file = tmp.path().join(if hz { "hz" } else { "bf16" });
        // Written, then found again; a little memory, then enough for all experts; without and
        // with guesses of the next layer's experts; read from host memory, or copied to VRAM
        // that holds a few.
        let few = std::env::var("AMAF_TEST_SSD_VRAM").unwrap_or("2.3".into());
        // Compare both routing paths with the same RAM, VRAM, prompts and predictions; last, with
        // experts computed by the CPU.
        let cases = [
            (&ram[..], "0", "0", "1", "0"),
            (&ram[..], "1", "0", "1", "0"),
            ("2048", "1", "0", "1", "0"),
            (&ram[..], "0", &few[..], "1", "0"),
            (&ram[..], "1", &few[..], "0", "0"),
            (&ram[..], "1", &few[..], "1", "0"),
            ("2048", "1", &few[..], "1", "0"),
            (&ram[..], "1", &few[..], "0", "2"),
            (&ram[..], "0", &few[..], "1", "2"),
            ("2048", "1", &few[..], "1", "2"),
        ];
        for (ram, guess, vram, reuse, cpu) in cases {
            // SAFETY: as in `load`.
            unsafe {
                std::env::set_var("AMAF_Q4_SSD_GUESS", guess);
                std::env::set_var("AMAF_Q4_SSD_VRAM", vram);
                std::env::set_var("AMAF_Q4_SSD_REUSE_ROUTE", reuse);
                std::env::set_var("AMAF_Q4_CPU", cpu);
            }
            let mut r = load(dir, hz, kvz, batched, Some((&file, ram))).unwrap();
            let t0 = std::time::Instant::now();
            let got = run(&mut r).unwrap();
            let elapsed = t0.elapsed();
            let bad = (0..want.len()).filter(|&i| got[i] != want[i]).collect::<Vec<_>>();
            assert!(
                bad.is_empty(),
                "hz {hz}, kvz {kvz}, {batched:?}, {ram} MiB, {vram} in VRAM, guess {guess}, reuse {reuse}, cpu {cpu}: other logits at {bad:?}"
            );
            let Runner::Q4(m) = &r else { panic!("not Qwen4") };
            let (s, mem) = (m.ssd_stats().unwrap(), m.mem_bytes());
            println!(
                "hz {hz}, kvz {kvz}, {batched:?}, {ram} MiB, {vram} in VRAM, guess {guess}, reuse {reuse}, cpu {cpu}: {} KiB VRAM, {:.1} copies/token, {:.1} ms/token, {:.1}% hits, {:.2} ms/token waiting for the SSD, {} of {} guesses right",
                mem.0 >> 10,
                s.copies as f64 / s.tokens as f64,
                elapsed.as_secs_f64() * 1e3 / s.tokens as f64,
                s.hits as f64 / s.reads as f64 * 100.0,
                s.wait.as_secs_f64() * 1e3 / s.tokens as f64,
                s.right,
                s.guesses
            );
            assert_eq!(s.guesses > 0, guess == "1");
            assert_eq!(s.copies > 0, vram != "0");
            assert_eq!(s.cpu > 0, hz && cpu != "0");
            // Guessed again only while the SSD is late, which a fast one may never be.
            assert!(s.peeks == 0 || (hz && !kvz && guess == "1" && cpu != "0"));
            println!("  {:.1} layers guessed again per token", s.peeks as f64 / s.tokens as f64);
        }
    }
    // (With the settings of the last case: guesses, VRAM and CPU.)
    kv_in_host_memory(dir, tmp.path(), &ram);
    // SAFETY: as in `load`.
    unsafe { std::env::remove_var("AMAF_Q4_CPU") };
    // Stripped checkpoint (no `.experts.` tensors) works with a ready expert file (BF16 and --hz,
    // single-token and batched) and yields bit-identical logits.
    let stripped = copy_model(dir, true, false);
    let other_full = copy_model(dir, false, true);
    let other_stripped = copy_model(dir, true, true);
    // Only one weight of one expert differs (as after tuning the experts alone).
    let other_experts = copy_experts_changed(dir);
    for (hz, batched) in [(false, Tokens), (true, Tokens), (false, Pass(32)), (true, Pass(32))] {
        let want = run(&mut load(dir, hz, false, batched, None).unwrap()).unwrap();
        let file = tmp.path().join(if hz { "hz" } else { "bf16" });
        // SAFETY: as in `load`.
        unsafe { std::env::set_var("AMAF_Q4_SSD_GUESS", "1") };
        let mut r = load(stripped.path(), hz, false, batched, Some((&file, &ram))).unwrap();
        let got = run(&mut r).unwrap();
        assert!(got == want, "stripped hz {hz}, {batched:?}: other logits");
        // Missing expert file with stripped checkpoint fails cleanly and leaves no file behind.
        let missing = tmp.path().join(format!("missing_{hz}_{batched:?}"));
        let err = match load(stripped.path(), hz, false, batched, Some((&missing, &ram))) {
            Ok(_) => panic!("stripped checkpoint without expert file must fail"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("missing tensor"), "{err}");
        assert!(!missing.exists(), "missing file must not be created");
        // Expert file from another model (same config/shapes) is rejected whether full or stripped.
        for other in [other_full.path(), other_stripped.path(), other_experts.path()] {
            let err = match load(other, hz, false, batched, Some((&file, &ram))) {
                Ok(_) => panic!("expert file from another model must be rejected"),
                Err(e) => format!("{e:#}"),
            };
            assert!(err.contains("another checkpoint"), "{err}");
        }
    }
    // A file made with other slice counts (another GPU or version) stays good.
    let file = tmp.path().join("hz_slices");
    let want = run(&mut load(dir, true, false, Tokens, None).unwrap()).unwrap();
    for slices in [Some(("3", "5")), None] {
        // SAFETY: as in `load`.
        unsafe {
            for (name, v) in ["AMAF_Q4_SLICES_UP", "AMAF_Q4_SLICES_DOWN"].into_iter().zip(slices.map_or([None; 2], |s| [Some(s.0), Some(s.1)])) {
                v.map_or_else(|| std::env::remove_var(name), |v| std::env::set_var(name, v));
            }
        }
        let got = run(&mut load(dir, true, false, Tokens, Some((&file, &ram))).unwrap()).unwrap();
        assert!(got == want, "slices {slices:?}: other logits");
    }
    // Another layout's file is refused; damaged experts are an error, not a hang.
    let file = tmp.path().join("hz");
    assert!(load(dir, false, false, Pass(32), Some((&file, "2048"))).is_err());
    let mut b = std::fs::read(&file).unwrap();
    let n = b.len();
    b[..n / 2].iter_mut().step_by(1000).for_each(|x| *x ^= 1);
    std::fs::write(&file, b).unwrap();
    let e = load(dir, true, false, Pass(32), Some((&file, "2048"))).and_then(|mut r| run(&mut r)).unwrap_err();
    assert!(format!("{e:#}").contains("damaged"), "{e:#}");
}
