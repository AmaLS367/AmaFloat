//! Loading a model into one of the engines and stepping it: shared by `amafloat-run`
//! and `amafloat-serve`.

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
use crate::snapshot::Snapshot;
use crate::{Arch, llama, loader, qwen4, qwen35};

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

/// Engine options common to the binaries.
#[derive(clap::Args)]
pub struct EngineArgs {
    /// Model directory (config.json, tokenizer.json, *.safetensors).
    #[arg(long)]
    pub model: PathBuf,
    /// Weight files to use instead of the directory's *.safetensors: .amaf or .safetensors
    /// files, or a directory of .amaf shards.
    #[arg(long, num_args = 1..)]
    pub weights: Vec<PathBuf>,
    #[arg(long, value_enum, default_value_t = Engine::Fast)]
    pub engine: Engine,
    /// Fast engine: use the per-op CUDA graph instead of the persistent megakernel.
    #[arg(long)]
    pub no_mega: bool,
    /// Keep the weights Huffman-coded in VRAM, decoded inside the megakernel's GEMVs.
    #[arg(long)]
    pub hz: bool,
    /// Lossless compressed KV cache (fast engine megakernel: Llama-like models, LFM3, Qwen3.5, Gemma 4, Qwen4).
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
    /// Qwen4 fast engine: keep every routed expert in host RAM and use the expert VRAM as a
    /// cache of the most used ones (more host RAM, more of the reads from VRAM).
    #[arg(long)]
    pub expert_cache: bool,
    /// Qwen4 fast engine: VRAM to leave free when placing the experts, MiB.
    #[arg(long, default_value_t = 1024)]
    pub reserve: usize,
    /// Qwen4 fast engine: KV cache in host RAM (long contexts).
    #[arg(long)]
    pub kv_host: bool,
}

/// One interface over the engines.
pub enum Runner {
    #[cfg(feature = "cuda")]
    Fast(Box<FastModel>),
    #[cfg(feature = "cuda")]
    Q4(Box<Q4Fast>),
    Candle {
        model: CandleModel,
        dev: Device,
        last: Option<Tensor>,
    },
    Mock(Box<MockModel>),
}

pub enum CandleModel {
    Qwen35(qwen35::Model, qwen35::Cache),
    Llama(llama::Model, llama::Cache),
    /// CPU reference (not candle): one token at a time.
    Qwen4(Box<qwen4::Model>, qwen4::Cache),
}

/// A loaded model with its tokenizer.
pub struct Loaded {
    pub runner: Runner,
    pub tok: Tokenizer,
    pub arch: Arch,
    /// `model_type` of config.json, normalized (`qwen3_5`, `qwen4_moe`, ...).
    pub model_type: String,
    pub weights: Vec<PathBuf>,
}

/// Load the model described by `a`, printing what went where.
pub fn load(a: &EngineArgs) -> Result<Loaded> {
    let arch = Arch::from_dir(&a.model)?;
    let tok = Tokenizer::from_file(a.model.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let weights = if a.engine == Engine::Mock {
        Vec::new()
    } else if a.weights.is_empty() {
        amafloat_core::safetensors::find_files(&a.model)?
    } else {
        expand_weights(&a.weights)?
    };
    let prefix = arch.prefix();
    let model_type = match &arch {
        Arch::Qwen35 { .. } => "qwen3_5".to_string(),
        Arch::Llama(c) => c.model_type.clone(),
        Arch::Qwen4(_) => "qwen4_moe".to_string(),
    };
    let runner = match a.engine {
        #[cfg(feature = "cuda")]
        Engine::Fast if matches!(arch, Arch::Qwen4(_)) => {
            let Arch::Qwen4(cfg) = &arch else { unreachable!() };
            let em = a.expert_vram.map_or(ExpertMem::Auto { reserve: a.reserve << 20 }, |m| ExpertMem::Vram(m << 20));
            let m = Q4Fast::new(cfg, a.hz, a.ctx.unwrap_or(4096), loader::load_raw(&weights, prefix)?, em, a.expert_cache, a.kv_host, a.kvz)?;
            let (d, h) = m.mem_bytes();
            let mib = |b: usize| b as f64 / (1 << 20) as f64;
            println!(
                "qwen4 megakernel: {:.0} MiB VRAM, {:.0} MiB host RAM; experts {:.0} MiB VRAM + {:.0} MiB RAM; context {}",
                mib(d),
                mib(h),
                mib(m.experts_dev),
                mib(m.experts_host),
                m.context()
            );
            Runner::Q4(Box::new(m))
        }
        #[cfg(feature = "cuda")]
        Engine::Fast => {
            let mut m = FastModel::new(&arch, a.hz, a.kvz, a.ctx, &loader::load_raw(&weights, prefix)?)?;
            println!("GEMV weights in VRAM: {:.1} MiB", m.weight_bytes() as f64 / (1 << 20) as f64);
            anyhow::ensure!(!a.kvz || (!a.no_mega && !m.is_u8()), "--kvz needs the megakernel (BF16 or --hz weights)");
            if !a.no_mega && !m.is_u8() {
                // AMAF_MEGA_PTX: load an alternative megakernel build (A/B benchmarks).
                let alt = std::env::var("AMAF_MEGA_PTX").ok().map(std::fs::read_to_string).transpose()?;
                m.enable_mega(alt.as_deref())?;
                let (g, n) = m.mega_info().unwrap();
                println!(
                    "megakernel: {g} blocks, {n} ops, context {}, KV cache {:.1} MiB{}",
                    m.context(),
                    m.kv_bytes() as f64 / (1 << 20) as f64,
                    if a.kvz { " (KVZ)" } else { "" }
                );
            } else if a.hz && !m.is_u8() {
                anyhow::bail!("--hz on BF16 needs the megakernel");
            } else if matches!(arch, Arch::Llama(_)) {
                anyhow::bail!("Llama-like models run only in the megakernel (BF16 weights)");
            }
            Runner::Fast(Box::new(m))
        }
        #[cfg(not(feature = "cuda"))]
        Engine::Fast => anyhow::bail!("this build has no CUDA (built without the `cuda` feature): only --engine mock or candle on --cpu"),
        Engine::Mock => {
            let eos = eos_ids(&tok, &a.model).first().copied().context("mock: no end-of-sequence token in the tokenizer")?;
            println!("mock engine: no weights, replies with <<reply>>...<</reply>> from the prompt");
            Runner::Mock(Box::new(MockModel::new(tok.clone(), eos, a.ctx.unwrap_or(4096))))
        }
        Engine::Candle => {
            let dev = if a.cpu || matches!(arch, Arch::Qwen4(_)) { Device::Cpu } else { Device::new_cuda(0)? };
            let model = match &arch {
                Arch::Qwen4(cfg) => {
                    let m = qwen4::Model::new(cfg.clone(), loader::load_raw(&weights, prefix)?)?;
                    let c = m.new_cache();
                    CandleModel::Qwen4(Box::new(m), c)
                }
                Arch::Qwen35 { cfg, tied } => {
                    let m = qwen35::Model::new(cfg.clone(), *tied, loader::load(&weights, prefix, &dev)?)?;
                    let c = m.new_cache();
                    CandleModel::Qwen35(m, c)
                }
                Arch::Llama(cfg) => {
                    let m = llama::Model::new(cfg.clone(), loader::load(&weights, prefix, &dev)?, &dev)?;
                    let c = m.new_cache();
                    CandleModel::Llama(m, c)
                }
            };
            Runner::Candle { model, dev, last: None }
        }
    };
    Ok(Loaded { runner, tok, arch, model_type, weights })
}

impl Runner {
    pub fn reset(&mut self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.reset(),
            Runner::Candle { model, .. } => {
                match model {
                    CandleModel::Qwen35(m, c) => *c = m.new_cache(),
                    CandleModel::Llama(m, c) => *c = m.new_cache(),
                    CandleModel::Qwen4(m, c) => *c = m.new_cache(),
                }
                Ok(())
            }
            Runner::Mock(m) => {
                m.reset();
                Ok(())
            }
        }
    }

    /// Feed tokens; return the greedy next token.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.feed(ids),
            Runner::Mock(m) => m.feed(ids),
            Runner::Candle { model, dev, last } => {
                let x = Tensor::new(ids, dev)?.unsqueeze(0)?;
                let l = match model {
                    CandleModel::Qwen35(m, c) => m.forward(&x, c, false)?,
                    CandleModel::Llama(m, c) => m.forward(&x, c)?,
                    CandleModel::Qwen4(m, c) => {
                        let mut l = Vec::new();
                        for &t in ids {
                            l = m.step(t, c)?;
                        }
                        let n = l.len();
                        Tensor::from_vec(l, (1, 1, n), &Device::Cpu)?
                    }
                };
                let next = l.argmax(D::Minus1)?.flatten_all()?.to_vec1::<u32>()?[0];
                *last = Some(l);
                Ok(next)
            }
        }
    }

    /// Continue from the token returned by the previous call.
    pub fn next(&mut self, prev: u32) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.step(None),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.step(None),
            _ => self.feed(&[prev]),
        }
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.logits(),
            Runner::Candle { last, .. } => Ok(last.as_ref().context("no step yet")?.flatten_all()?.to_vec1::<f32>()?),
            Runner::Mock(m) => Ok(m.logits()),
        }
    }

    pub fn sync(&self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.synchronize(),
            Runner::Candle { dev, .. } => Ok(dev.synchronize()?),
            Runner::Mock(_) => Ok(()),
        }
    }

    /// Whether `save` / `restore` work.
    pub fn can_snapshot(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.can_snapshot();
        }
        matches!(self, Runner::Mock(_))
    }

    /// Whether `rewind` works.
    pub fn can_rewind(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.can_rewind();
        }
        matches!(self, Runner::Mock(_))
    }

    pub fn rewind(&mut self, p: usize) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.rewind(p),
            Runner::Mock(m) => m.rewind(p),
            _ => anyhow::bail!("rewind not supported"),
        }
    }

    pub fn save(&mut self) -> Result<Snapshot> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.save(),
            Runner::Mock(m) => Ok(Snapshot::of_tokens(m.tokens().to_vec())),
            _ => anyhow::bail!("snapshots not supported"),
        }
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.restore(s),
            Runner::Mock(m) => m.restore(s.tokens()),
            _ => anyhow::bail!("snapshots not supported"),
        }
    }

    /// Maximum number of positions (the KV cache length; unbounded for candle).
    pub fn context(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.context(),
            Runner::Candle { .. } => usize::MAX,
            Runner::Mock(m) => m.context(),
        }
    }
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
        ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>", "<eos>"].iter().filter_map(|s| tok.token_to_id(s)).collect();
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
