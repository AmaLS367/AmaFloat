//! Loading a model into one of the engines and stepping it: shared by `amafloat-run`
//! and `amafloat-serve`.

mod load;
mod runner;
pub use load::load;
#[cfg(any(feature = "cuda", feature = "gpu"))]
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use candle_core::{D, Device, Tensor};
use clap::ValueEnum;
use tokenizers::Tokenizer;

#[cfg(feature = "cuda")]
use crate::fast::FastModel;
#[cfg(feature = "cuda")]
use crate::fast_q4::{ExpertMem, Q4Fast};
use crate::mock::MockModel;
use crate::sampling::Choose;
use crate::snapshot::Snapshot;
#[cfg(feature = "gpu")]
use crate::vkfast::VkModel;
#[cfg(feature = "gpu")]
use crate::vkq4::VkQ4;
use crate::{Arch, dory, llama, loader, qwen4, qwen35};

#[derive(Clone, Copy, ValueEnum, PartialEq)]
pub enum Engine {
    /// Hand-written CUDA decode runtime (CUDA graph).
    Fast,
    /// candle reference implementation.
    Candle,
    /// No model: replies with the last `<<reply>>...<</reply>>` text of the prompt (testing
    /// servers and clients without a GPU; needs only config.json and tokenizer.json).
    Mock,
}

/// GPU API of the fast engine.
#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
pub enum Backend {
    /// CUDA megakernel (NVIDIA).
    Cuda,
    /// Vulkan, one dispatch per op (AMD, Intel, NVIDIA, lavapipe).
    Vulkan,
    /// Metal, one dispatch per op (Apple silicon; the Vulkan engine's kernels as MSL).
    Metal,
    /// OpenGL 4.3 compute (Linux), for GPUs without Vulkan or a current CUDA: Llama-like
    /// models, BF16 weights.
    Opengl,
}

impl Backend {
    /// The default: cuda when built with CUDA, else metal on Apple builds with Metal, else vulkan
    /// (opengl when it is the only one built).
    pub fn default_for_build() -> Self {
        if cfg!(feature = "cuda") {
            Backend::Cuda
        } else if cfg!(all(feature = "metal", target_vendor = "apple")) {
            Backend::Metal
        } else if cfg!(all(feature = "opengl", not(feature = "vulkan"))) {
            Backend::Opengl
        } else {
            Backend::Vulkan
        }
    }
}

/// Set by programs with their own interface: no status messages on the terminal.
static QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_quiet(quiet: bool) {
    QUIET.store(quiet, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn quiet() -> bool {
    QUIET.load(std::sync::atomic::Ordering::Relaxed)
}

/// `println!`, or nothing after [`set_quiet`].
macro_rules! status {
    ($($t:tt)*) => { if !$crate::runtime::quiet() { println!($($t)*) } };
}
/// `eprintln!`, or nothing after [`set_quiet`].
#[allow(unused_macros)]
macro_rules! note {
    ($($t:tt)*) => { if !$crate::runtime::quiet() { eprintln!($($t)*) } };
}
#[allow(unused_imports)]
pub(crate) use {note, status};

/// Engine options common to the binaries.
#[derive(clap::Args, Clone)]
pub struct EngineArgs {
    /// Model directory (config.json, tokenizer.json, *.safetensors).
    #[arg(long)]
    pub model: PathBuf,
    /// Weight files to use instead of the directory's *.safetensors: .amaf or .safetensors
    /// files, or a directory of .amaf shards.
    #[arg(long, num_args = 1..)]
    pub weights: Vec<PathBuf>,
    /// LoRA and other modifications to apply to the weights as they load: a directory made by
    /// `amafloat mod overlay`. The model's files are not changed.
    #[arg(long, value_name = "DIR")]
    pub overlay: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = Engine::Fast)]
    pub engine: Engine,
    /// Fast engine GPU API (default: cuda when built with CUDA, else metal on Apple, else vulkan).
    #[arg(long, value_enum)]
    pub backend: Option<Backend>,
    /// Vulkan device index (enumeration order, as `gpu-bench list`; default: the first
    /// discrete GPU, or AMAF_VK_DEVICE). OpenGL: EGL device index (or AMAF_GL_DEVICE).
    #[arg(long)]
    pub device: Option<usize>,
    /// Ordered CUDA devices for layer parallelism, e.g. 0,1.
    #[arg(long, value_delimiter = ',', conflicts_with = "device")]
    pub gpus: Vec<usize>,
    /// Number of consecutive layers per CUDA device (default: even).
    #[arg(long, value_delimiter = ',', requires = "gpus")]
    pub gpu_layers: Vec<usize>,
    #[command(flatten)]
    pub offload: crate::offload::OffloadArgs,
    #[command(flatten)]
    pub bit_split: crate::bitsplit::BitSplitArgs,
    /// Fast engine: use the per-op CUDA graph instead of the persistent megakernel.
    #[arg(long)]
    pub no_mega: bool,
    /// Keep the weights Huffman-coded in VRAM, decoded inside the megakernel's GEMVs.
    #[arg(long)]
    pub hz: bool,
    /// Lossless compressed KV cache (fast engine, CUDA megakernel and Vulkan: Llama-like models, LFM3, Qwen3.5,
    /// Gemma 4, Qwen4).
    #[arg(long)]
    pub kvz: bool,
    /// KV cache length of Llama-like and Qwen4 models (fast engine; default 4096).
    #[arg(long)]
    pub ctx: Option<usize>,
    /// candle engine only.
    #[arg(long)]
    pub cpu: bool,
    /// Qwen4 fast engine: VRAM for the routed experts in MiB (default: all free VRAM but
    /// --reserve); the rest stay in host RAM, read over PCIe.
    #[arg(long)]
    pub expert_vram: Option<usize>,
    /// Qwen4 fast engine: use the expert VRAM as a cache of the most used routed experts, the
    /// others in host RAM (Vulkan, Metal: host RAM keeps all of them).
    #[arg(long)]
    pub expert_cache: bool,
    /// Qwen4 fast engine: VRAM to leave free when placing the experts, MiB.
    #[arg(long, default_value_t = 1024)]
    pub reserve: usize,
    /// Qwen4 fast engine: KV cache in host RAM (long contexts).
    #[arg(long)]
    pub kv_host: bool,
    /// Qwen3.5 fast engine: load the multi-token-prediction head (`mtp.*`) and draft with it
    /// under --spec (not with --kvz).
    #[arg(long)]
    pub mtp: bool,
    /// Fast engine (CUDA megakernel): a DFlash 2 draft model directory (config.json and
    /// *.amaf or *.safetensors) for speculative decoding (implies --spec; Llama-like
    /// targets such as Nanbeige 4.3; not with --kvz / --mtp).
    #[arg(long)]
    pub dflash: Option<PathBuf>,
    /// Gemma 4 on CUDA: the directory of its assistant (google/gemma-4-*-it-assistant), a small
    /// draft model for speculative decoding (implies --spec; not with --kvz, --gpus,
    /// --bit-split or --parallel).
    #[arg(long, value_name = "DIR")]
    pub assistant: Option<PathBuf>,
    /// NAME=PATH (repeatable): more weights to serve under NAME, sharing the tensors equal to
    /// the model's own. PATH: a delta .amaf (`compress --base`), .amaf / .safetensors, or a
    /// directory. CUDA megakernel, LFM3; not with --kvz / --mtp / --dflash / --gpus.
    #[arg(long = "variant", value_name = "NAME=PATH")]
    pub variants: Vec<String>,
}

/// `--variant` values as (name, path).
pub fn parse_variants(v: &[String]) -> Result<Vec<(String, PathBuf)>> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    for s in v {
        let (name, path) = s.split_once('=').filter(|(n, p)| !n.is_empty() && !p.is_empty()).with_context(|| format!("--variant {s}: expected NAME=PATH"))?;
        anyhow::ensure!(out.iter().all(|(n, _)| n != name), "--variant {name}: given twice");
        out.push((name.to_owned(), PathBuf::from(path)));
    }
    Ok(out)
}

/// One interface over the engines.
pub enum Runner {
    #[cfg(feature = "cuda")]
    Fast(Box<FastModel>),
    #[cfg(feature = "cuda")]
    Pipeline(crate::fast::Pipeline),
    #[cfg(feature = "cuda")]
    Q4(Box<Q4Fast>),
    #[cfg(feature = "cuda")]
    Q4Pipeline(crate::fast_q4::Q4Pipeline),
    #[cfg(feature = "cuda")]
    Dory(Box<crate::fast::dory::DoryFast>),
    Candle {
        model: CandleModel,
        dev: Device,
        last: Option<Tensor>,
    },
    Mock(Box<MockModel>),
    #[cfg(feature = "gpu")]
    Vk(Box<VkModel>),
    #[cfg(feature = "gpu")]
    VkQ4(Box<VkQ4>),
    #[cfg(feature = "opengl")]
    Gl(Box<crate::glfast::GlModel>),
}

pub enum CandleModel {
    Qwen35(qwen35::Model, qwen35::Cache),
    Llama(llama::Model, llama::Cache),
    /// CPU reference (not candle): one token at a time.
    Qwen4(Box<qwen4::Model>, qwen4::Cache),
    Dory(Box<dory::Model>, dory::Cache),
}

/// A loaded model with its tokenizer.
pub struct Loaded {
    pub runner: Runner,
    pub tok: Tokenizer,
    pub arch: Arch,
    /// `model_type` of config.json, normalized (`qwen3_5`, `qwen4_moe`, ...).
    pub model_type: String,
    pub weights: Vec<PathBuf>,
    /// Names of the `--variant` weights, by the number `Runner::set_variant` takes.
    pub variants: Vec<String>,
}

pub fn validate_gpus(ids: &[usize]) -> Result<()> {
    anyhow::ensure!(ids.len() >= 2 && ids.iter().enumerate().all(|(i, id)| !ids[..i].contains(id)), "--gpus needs at least two distinct CUDA device IDs");
    #[cfg(feature = "cuda")]
    {
        let count = cudarc::driver::CudaContext::device_count()? as usize;
        for id in ids {
            anyhow::ensure!(*id < count, "CUDA device {id} unavailable ({count} visible)");
        }
    }
    Ok(())
}

/// Weight paths, a directory standing for its sorted *.amaf files.
pub fn expand_weights(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in paths {
        if !p.is_dir() {
            out.push(p.clone());
            continue;
        }
        let mut v: Vec<_> = std::fs::read_dir(p)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|f| f.extension().is_some_and(|e| e == "amaf")).collect();
        v.sort();
        anyhow::ensure!(!v.is_empty(), "no .amaf files in {}", p.display());
        out.extend(v);
    }
    Ok(out)
}

/// With special tokens: Llama-style tokenizers prepend BOS. Gemma's tokenizer.json does
/// not (its chat template writes `<bos>`), and the model degenerates without it.
pub fn encode(tok: &Tokenizer, text: &str, model_type: &str) -> Result<Vec<u32>> {
    encode_with(tok, text, model_type, true)
}

/// `special`: let the tokenizer add BOS (off for text a chat template rendered, which
/// writes its own).
pub fn encode_with(tok: &Tokenizer, text: &str, model_type: &str, special: bool) -> Result<Vec<u32>> {
    let mut ids = tok.encode(text, special).map_err(anyhow::Error::msg)?.get_ids().to_vec();
    if model_type.starts_with("gemma") {
        let bos = tok.token_to_id("<bos>").context("gemma tokenizer without <bos>")?;
        if ids.first() != Some(&bos) {
            ids.insert(0, bos);
        }
    }
    Ok(ids)
}

/// End-of-sequence tokens: the usual names, plus generation_config.json's `eos_token_id`.
pub fn eos_ids(tok: &Tokenizer, model: &Path) -> Vec<u32> {
    let mut eos: Vec<u32> =
        ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<eos>", "<|end|>"].iter().filter_map(|s| tok.token_to_id(s)).collect();
    if let Some(v) = std::fs::read(model.join("generation_config.json")).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok()) {
        let ids = match &v["eos_token_id"] {
            serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).collect(),
            x => x.as_u64().into_iter().collect::<Vec<_>>(),
        };
        for id in ids {
            if !eos.contains(&(id as u32)) {
                eos.push(id as u32);
            }
        }
    }
    eos
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::byte_tokenizer;

    /// A model directory the mock engine can load: a small Qwen3 config and a byte tokenizer.
    fn model_dir(model_type: &str, generation_config: Option<&str>) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        let cfg = serde_json::json!({
            "model_type": model_type, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6,
            "vocab_size": 300, "rope_theta": 1e6, "tie_word_embeddings": true,
        });
        std::fs::write(d.path().join("config.json"), cfg.to_string()).unwrap();
        byte_tokenizer(&["<|im_end|>", "<bos>"]).save(d.path().join("tokenizer.json"), false).unwrap();
        if let Some(g) = generation_config {
            std::fs::write(d.path().join("generation_config.json"), g).unwrap();
        }
        d
    }

    fn args(model: &Path, engine: Engine) -> EngineArgs {
        EngineArgs {
            model: model.to_path_buf(),
            weights: Vec::new(),
            engine,
            backend: None,
            device: None,
            gpus: vec![],
            gpu_layers: vec![],
            variants: vec![],
            no_mega: false,
            hz: false,
            kvz: false,
            ctx: Some(512),
            cpu: true,
            expert_vram: None,
            expert_cache: false,
            reserve: 1024,
            kv_host: false,
            bit_split: Default::default(),
            mtp: false,
            dflash: None,
            assistant: None,
            overlay: None,
            offload: Default::default(),
        }
    }

    #[test]
    fn load_mock_engine() {
        let d = model_dir("qwen3", None);
        let Loaded { mut runner, tok, model_type, weights, .. } = load(&args(d.path(), Engine::Mock)).unwrap();
        assert_eq!(model_type, "qwen3");
        assert!(weights.is_empty(), "the mock engine reads no weights");
        assert!(runner.can_snapshot() && runner.can_rewind());
        assert_eq!(runner.context(), 512);
        let first = runner.feed(&encode(&tok, "hi", &model_type).unwrap()).unwrap();
        assert_eq!(first, b'H' as u32, "starts the default reply");
        let snap = runner.save().unwrap();
        assert_eq!(runner.next(first).unwrap(), b'e' as u32);
        runner.restore(&snap).unwrap();
        assert_eq!(runner.next(first).unwrap(), b'e' as u32);
        runner.reset().unwrap();
        runner.sync().unwrap();
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn fast_engine_needs_cuda() {
        let d = model_dir("qwen3", None);
        let a = EngineArgs { backend: Some(Backend::Cuda), ..args(d.path(), Engine::Fast) };
        let e = load(&a).err().unwrap();
        assert!(format!("{e:#}").contains("no CUDA"), "{e:#}");
    }

    #[test]
    fn unsupported_model_dir() {
        let d = model_dir("bert", None);
        let e = load(&args(d.path(), Engine::Mock)).err().unwrap();
        assert!(format!("{e:#}").contains("not supported"), "{e:#}");
        let e = load(&args(&d.path().join("missing"), Engine::Mock)).err().unwrap();
        assert!(format!("{e:#}").contains("not a directory"), "{e:#}");
        let empty = tempfile::tempdir().unwrap();
        let e = load(&args(empty.path(), Engine::Mock)).err().unwrap();
        assert!(format!("{e:#}").contains("no config.json"), "{e:#}");
    }

    #[test]
    fn eos_from_names_and_generation_config() {
        let tok = byte_tokenizer(&["<|im_end|>", "<bos>"]);
        let d = model_dir("qwen3", Some(r#"{"eos_token_id": [256, 7, 9]}"#));
        assert_eq!(eos_ids(&tok, d.path()), vec![256, 7, 9], "named token first, no duplicates");
        let d = model_dir("qwen3", Some(r#"{"eos_token_id": 5}"#));
        assert_eq!(eos_ids(&tok, d.path()), vec![256, 5]);
        let d = model_dir("qwen3", Some("not json"));
        assert_eq!(eos_ids(&tok, d.path()), vec![256]);
    }

    #[test]
    fn gemma_gets_one_bos() {
        let tok = byte_tokenizer(&["<|im_end|>", "<bos>"]);
        let bos = 257;
        assert_eq!(encode(&tok, "ab", "gemma4").unwrap(), vec![bos, b'a' as u32, b'b' as u32]);
        // A chat template that already wrote <bos>: not doubled.
        assert_eq!(encode_with(&tok, "<bos>ab", "gemma4", false).unwrap(), vec![bos, b'a' as u32, b'b' as u32]);
        assert_eq!(encode(&tok, "ab", "qwen3").unwrap(), vec![b'a' as u32, b'b' as u32]);
    }

    #[test]
    fn weight_paths() {
        let d = tempfile::tempdir().unwrap();
        for f in ["b.amaf", "a.amaf", "notes.txt"] {
            std::fs::write(d.path().join(f), b"").unwrap();
        }
        let file = PathBuf::from("/x/model.safetensors");
        let got = expand_weights(&[d.path().to_path_buf(), file.clone()]).unwrap();
        assert_eq!(got, vec![d.path().join("a.amaf"), d.path().join("b.amaf"), file], "directory: its .amaf files, sorted");
        let empty = tempfile::tempdir().unwrap();
        assert!(expand_weights(&[empty.path().to_path_buf()]).is_err());
    }
}
