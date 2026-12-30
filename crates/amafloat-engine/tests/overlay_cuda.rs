//! `--overlay`: the logits of a model with an overlay are those of the merged model, bit by bit,
//! in every way the engine keeps its weights. Skipped (passes) without a CUDA device.
#![cfg(feature = "cuda")]

mod common;
use common::*;

use std::path::{Path, PathBuf};

use amafloat_core::container;
use amafloat_core::safetensors::SafeTensorsFile;
use amafloat_engine::runtime::{self, Backend, Engine, EngineArgs, Runner};
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Overlay, Plan, Registry, merge};
use serde_json::json;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    Plain,
    Hz,
    Offload,
    BitSplit,
    Candle,
}

fn load(dir: &Path, weights: &Path, overlay: Option<&Path>, way: Way) -> anyhow::Result<Runner> {
    let mut args = EngineArgs {
        model: dir.to_path_buf(),
        weights: vec![weights.to_path_buf()],
        engine: if way == Way::Candle { Engine::Candle } else { Engine::Fast },
        backend: Some(Backend::Cuda),
        device: None,
        gpus: vec![],
        gpu_layers: vec![],
        variants: vec![],
        no_mega: false,
        hz: way == Way::Hz,
        kvz: false,
        ctx: Some(512),
        cpu: false,
        expert_vram: None,
        expert_cache: false,
        reserve: 0,
        kv_host: false,
        bit_split: Default::default(),
        mtp: false,
        dflash: None,
        assistant: None,
        overlay: overlay.map(Path::to_path_buf),
        offload: Default::default(),
    };
    match way {
        Way::Offload => args.offload.offload = Some("1".into()),
        Way::BitSplit => args.bit_split.bit_split = Some("3".parse().unwrap()),
        _ => {}
    }
    Ok(runtime::load(&args)?.runner)
}

fn logits(mut r: Runner) -> Vec<u32> {
    let ids: Vec<u32> = (0..60u32).map(|i| (i * i * 31 + i * 7 + 5) % 500).collect();
    let mut out = Vec::new();
    r.feed(&ids[..40]).unwrap();
    for t in &ids[40..] {
        out.push(r.feed(&[*t]).unwrap());
        out.extend(r.logits().unwrap().iter().map(|x| x.to_bits()));
    }
    out
}

/// A LoRA on every attention and MLP output, single experts of stacks included.
fn lora(model: &Model, dir: &Path) -> PathBuf {
    let mut rng = Rng(5);
    let mut st = St::default();
    for name in model.space.names() {
        let shape: Vec<usize> = model.space.get(name).unwrap().shape.iter().map(|&d| d as usize).collect();
        let mut put = |module: String, rows: usize, cols: usize| {
            for (part, r, c) in [("A", 2, cols), ("B", rows, 2)] {
                let v: Vec<u8> = (0..r * c).flat_map(|_| (rng.normal() * 0.02).to_le_bytes()).collect();
                st.0.push((format!("base_model.model.{module}.lora_{part}.weight"), "F32", vec![r, c], v));
            }
        };
        let module = name.strip_suffix(".weight").unwrap_or(name);
        let ends = ["o_proj", "out_proj", "down_proj"].iter().any(|e| module.ends_with(e));
        match (ends && !name.starts_with("mtp."), &shape[..]) {
            (true, &[r, c]) => put(module.into(), r, c),
            (true, &[n, r, c]) => (0..n).step_by(2).for_each(|e| put(module.replace(".down_proj", &format!(".{e}.down_proj")), r, c)),
            _ => {}
        }
    }
    let d = dir.join("lora");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("adapter_config.json"), json!({"peft_type": "LORA", "r": 2, "lora_alpha": 8}).to_string()).unwrap();
    st.write(&d.join("adapter_model.safetensors"));
    d
}

struct Case {
    tmp: tempfile::TempDir,
}

impl Case {
    fn new(src: &Path) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let (base, out) = (tmp.path().join("base"), tmp.path().join("merged"));
        std::fs::create_dir(&base).unwrap();
        container::compress(&SafeTensorsFile::open(&src.join("model.safetensors")).unwrap(), &base.join("model.amaf"), 4096).unwrap();
        for f in ["config.json", "tokenizer.json"] {
            std::fs::copy(src.join(f), base.join(f)).unwrap();
        }
        let (model, r) = (Model::open(&base).unwrap(), Registry::default());
        let mods = [ModSpec::new(lora(&model, tmp.path())).scale(0.8)];
        Overlay::create(&tmp.path().join("overlay"), &model.space, |n| model.read(n), &mods, &r, false).unwrap();
        let exec = Executor::new(Device::Cpu, Limits::default()).unwrap();
        merge(&model, &Plan::new(&model.space, &mods, &r).unwrap(), &out, &exec, &MergeOptions::default(), |_| {}).unwrap();
        Self { tmp }
    }

    fn check(&self, what: &str, way: Way) {
        let at = |n: &str| self.tmp.path().join(n);
        let (base, merged, overlay) = (at("base"), at("merged"), at("overlay"));
        let want = logits(load(&merged, &merged, None, way).unwrap());
        assert!(logits(load(&base, &base, None, way).unwrap()) != want, "{what} {way:?}: the LoRA changes nothing");
        assert!(logits(load(&base, &base, Some(&overlay), way).unwrap()) == want, "{what} {way:?}: other logits than the merged model");
        println!("{what} {way:?}: the logits of the merged model");
    }
}

#[test]
fn an_overlay_runs_as_the_merged_model() {
    if !cudarc::driver::CudaContext::device_count().is_ok_and(|n| n > 0) {
        eprintln!("no CUDA device: skipped");
        return;
    }
    let qwen3 = Case::new(qwen3_like(3, "qwen3", &json!({}), false).path());
    for way in [Way::Plain, Way::Hz, Way::Offload, Way::BitSplit, Way::Candle] {
        qwen3.check("qwen3", way);
    }
    for (what, dir) in [("lfm3", lfm3_like()), ("qwen3.5", qwen35_like()), ("gemma4", gemma4_like()), ("dory2", dory_like())] {
        let c = Case::new(dir.path());
        c.check(what, Way::Plain);
        c.check(what, Way::Hz);
    }
    // Experts in memory, then streamed from the SSD.
    let q4 = Case::new(qwen4_like(false).path());
    q4.check("qwen4", Way::Plain);
    q4.check("qwen4", Way::Hz);
    let at = |n: &str| q4.tmp.path().join(n);
    for way in [Way::Plain, Way::Hz] {
        let file = at(&format!("{way:?}.experts"));
        let ssd = |file: &Path, dir: &str, overlay: Option<&Path>| {
            // SAFETY: the only test of this binary, and no other thread reads the environment now.
            unsafe {
                std::env::set_var("AMAF_Q4_SSD", file);
                std::env::set_var("AMAF_Q4_SSD_RAM", "4");
            }
            logits(load(&at(dir), &at(dir), overlay, way).unwrap())
        };
        let want = ssd(&at("merged.experts"), "merged", None);
        std::fs::remove_file(at("merged.experts")).unwrap();
        let base = ssd(&file, "base", None);
        let len = std::fs::metadata(&file).unwrap().len();
        // The patch is written, then found; the base file stays, and still is the base model's.
        for _ in 0..2 {
            assert!(ssd(&file, "base", Some(&at("overlay"))) == want, "{way:?}: experts from the SSD: other logits");
        }
        let patch = std::fs::metadata(at(&format!("{way:?}.experts.overlay"))).unwrap().len();
        println!("qwen4 {way:?} from the SSD: the logits of the merged model; expert file {} KiB, patch {} KiB", len >> 10, patch >> 10);
        assert!(patch < len * 3 / 5 && std::fs::metadata(&file).unwrap().len() == len);
        assert!(ssd(&file, "base", None) == base && base != want);
    }
    // An overlay of another model.
    // SAFETY: as above.
    unsafe { std::env::set_var("AMAF_Q4_SSD", "") };
    let e = load(&at("merged"), &at("merged"), Some(&at("overlay")), Way::Plain).err().expect("accepted for another model");
    assert!(format!("{e:#}").contains("another model"), "{e:#}");
}
