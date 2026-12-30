//! Loading a model into one of the engines and stepping it: shared by `amafloat-run`
//! and `amafloat-serve`.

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
}

impl Backend {
    /// The default: cuda when built with CUDA, else metal on Apple builds with Metal, else vulkan.
    pub fn default_for_build() -> Self {
        if cfg!(feature = "cuda") {
            Backend::Cuda
        } else if cfg!(all(feature = "metal", target_vendor = "apple")) {
            Backend::Metal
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
    /// discrete GPU, or AMAF_VK_DEVICE).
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

/// A DFlash draft model read from `--dflash`, with the target's BF16 input embedding and
/// lm_head (`lm_head.weight`, or the embedding when tied), before it goes to the GPU.
#[cfg(any(feature = "cuda", feature = "gpu"))]
struct Draft {
    dir: PathBuf,
    cfg: crate::dflash_config::DflashConfig,
    weights: HashMap<String, loader::RawTensor>,
    embed: Vec<u16>,
    head: Vec<u16>,
}

#[cfg(any(feature = "cuda", feature = "gpu"))]
impl Draft {
    fn load(dir: &Path, target: &HashMap<String, loader::RawTensor>, embed: &str) -> Result<Self> {
        let cfg = crate::dflash_config::DflashConfig::from_file(&dir.join("config.json"))?;
        // .amaf files of the draft model when the directory has them, else its safetensors.
        let dir_buf = dir.to_path_buf();
        let files = expand_weights(std::slice::from_ref(&dir_buf)).or_else(|_| amafloat_core::safetensors::find_files(dir))?;
        let weights = loader::load_raw(&files, "")?;
        let bf = |k: &str| -> Result<Vec<u16>> { target.get(k).with_context(|| format!("--dflash: the model has no {k}"))?.bf16() };
        let embed = bf(embed)?;
        let head = if target.contains_key("lm_head.weight") { bf("lm_head.weight")? } else { embed.clone() };
        Ok(Self { dir: dir_buf, cfg, weights, embed, head })
    }

    /// VRAM to keep free for it: its weights, the two target matrices, caches and scratch.
    fn bytes(&self) -> usize {
        let w: usize = self.weights.values().map(|t| 2 * t.shape.iter().product::<usize>()).sum();
        w + 2 * (self.embed.len() + self.head.len()) + (768 << 20)
    }

    #[cfg(feature = "cuda")]
    fn build(
        self,
        ctx: &std::sync::Arc<cudarc::driver::CudaContext>,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        target_ctx: usize,
    ) -> Result<crate::dflash::Dflash> {
        let (layers, block) = (self.cfg.layers, self.cfg.block);
        let d = crate::dflash::Dflash::new(ctx, stream, self.cfg, &self.weights, &self.embed, &self.head, target_ctx + block)?;
        println!("dflash: {} ({layers} layers, block {block})", self.dir.display());
        Ok(d)
    }
}

/// Load the model described by `a`, printing what went where.
pub fn load(a: &EngineArgs) -> Result<Loaded> {
    let backend = a.backend.unwrap_or_else(Backend::default_for_build);
    let fast = a.engine == Engine::Fast;
    anyhow::ensure!(
        !fast || backend != Backend::Cuda || cfg!(feature = "cuda"),
        "this build has no CUDA (built without the `cuda` feature): --backend vulkan / metal, or --engine mock / candle on --cpu"
    );
    anyhow::ensure!(!fast || backend != Backend::Vulkan || cfg!(feature = "vulkan"), "this build has no Vulkan engine (built without the `vulkan` feature)");
    anyhow::ensure!(
        !fast || backend != Backend::Metal || cfg!(any(all(feature = "metal", target_vendor = "apple"), feature = "metal-emu")),
        "this build has no Metal engine (needs macOS and the `metal` feature, or `metal-emu`)"
    );
    #[cfg(feature = "gpu")]
    let api = match backend {
        Backend::Metal => amafloat_gpu::device::Api::Metal,
        _ => amafloat_gpu::device::Api::Vulkan,
    };
    anyhow::ensure!(a.dflash.is_none() || backend != Backend::Metal, "--dflash: CUDA and Vulkan only");
    if !a.gpus.is_empty() {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega && !a.cpu, "--gpus requires the fast CUDA megakernel");
        anyhow::ensure!(!(a.mtp || a.dflash.is_some()) || !a.kvz, "draft models do not support --kvz");
        validate_gpus(&a.gpus)?;
    }
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables, unused_mut))]
    let mut offload = a.offload.parse()?;
    if let Some(o) = &offload {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega, "--offload needs the fast CUDA megakernel");
        anyhow::ensure!(a.gpus.is_empty() && a.variants.is_empty(), "--offload: not with --gpus or --variant");
        anyhow::ensure!(
            o.mode == crate::offload::OffloadMode::Pcie || (!a.mtp && a.dflash.is_none() && o.lanes <= 1),
            "--offload-mode cpu / cpu-hz: not with --mtp, --dflash or --parallel (use pcie)"
        );
    }
    if a.assistant.is_some() {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega, "--assistant needs the fast CUDA megakernel");
        for (on, flag) in [
            (a.kvz, "--kvz"),
            (!a.gpus.is_empty(), "--gpus"),
            (!a.variants.is_empty(), "--variant"),
            (a.mtp, "--mtp"),
            (a.dflash.is_some(), "--dflash"),
            (a.bit_split.bit_split.is_some(), "--bit-split"),
        ] {
            anyhow::ensure!(!on, "--assistant: not with {flag}");
        }
    }
    let bit_split = a.bit_split.parse()?;
    if bit_split.is_some() {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega, "--bit-split needs the fast CUDA megakernel");
        for (on, flag) in [
            (a.hz, "--hz"),
            (a.kvz, "--kvz"),
            (offload.is_some(), "--offload"),
            (!a.gpus.is_empty(), "--gpus"),
            (!a.variants.is_empty(), "--variant"),
            (a.mtp, "--mtp"),
            (a.dflash.is_some(), "--dflash"),
        ] {
            anyhow::ensure!(!on, "--bit-split: not with {flag}");
        }
    }
    let variants = parse_variants(&a.variants)?;
    if !variants.is_empty() {
        anyhow::ensure!(fast && backend == Backend::Cuda && !a.no_mega, "--variant needs the fast CUDA megakernel");
        anyhow::ensure!(!a.kvz && !a.mtp && a.dflash.is_none() && a.gpus.is_empty(), "--variant: not with --kvz, --mtp, --dflash or --gpus");
    }
    let mut arch = Arch::from_dir(&a.model)?;
    anyhow::ensure!(
        offload.is_none() || !matches!(arch, Arch::Qwen4(_)),
        "--offload: dense models only; Qwen4 offloads its experts (--expert-vram, --expert-cache)"
    );
    if let Arch::Llama(c) = &mut arch {
        // Phi-3 longrope: short or long factors for this KV cache length.
        c.set_ctx(a.ctx.unwrap_or(crate::DEFAULT_CONTEXT));
    }
    anyhow::ensure!(
        bit_split.is_none() || !matches!(&arch, Arch::Qwen4(_)),
        "--bit-split: not for Qwen4: --expert-cache reads less over PCIe there (with --expert-vram for less VRAM)"
    );
    let tok = Tokenizer::from_file(a.model.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
    let weights = if a.engine == Engine::Mock {
        Vec::new()
    } else if a.weights.is_empty() {
        amafloat_core::safetensors::find_files(&a.model)?
    } else {
        expand_weights(&a.weights)?
    };
    let prefix = arch.prefix();
    let edits = match &a.overlay {
        Some(dir) if a.engine != Engine::Mock => {
            anyhow::ensure!(a.variants.is_empty(), "--overlay: not with --variant");
            let e = loader::Edits::open(dir, &weights).context("--overlay")?;
            status!("{}", e.describe(prefix));
            Some(e)
        }
        _ => None,
    };
    let edits = edits.as_ref();
    let model_type = match &arch {
        Arch::Qwen35 { .. } => "qwen3_5".to_string(),
        Arch::Llama(c) => c.model_type.clone(),
        Arch::Qwen4(_) => "qwen4_moe".to_string(),
        Arch::Dory(_) => "dory2".to_string(),
    };
    let runner = match a.engine {
        #[cfg(feature = "gpu")]
        Engine::Fast if backend != Backend::Cuda && matches!(arch, Arch::Qwen4(_)) => {
            let Arch::Qwen4(cfg) = &arch else { unreachable!() };
            let mut w = loader::load_edited(&weights, prefix, edits)?;
            let draft = match &a.dflash {
                Some(dir) => {
                    anyhow::ensure!(!a.kvz && !a.mtp, "--dflash: without --kvz / --mtp");
                    Some(Draft::load(dir, &w, "model.language_model.embed_tokens.weight")?)
                }
                None => None,
            };
            let mut m = VkQ4::new(
                cfg,
                a.hz,
                a.kvz,
                a.kv_host,
                a.expert_cache,
                a.ctx.unwrap_or(4096),
                api,
                a.device,
                std::mem::take(&mut w),
                a.expert_vram.map(|m| m << 20),
                // Device memory the drafter and the lanes will take.
                (a.reserve << 20) + draft.as_ref().map_or(0, Draft::bytes) + VkQ4::lanes_bytes(cfg, a.ctx.unwrap_or(4096), a.kv_host, a.kvz, a.offload.lanes),
            )?;
            if let Some(d) = draft {
                m.enable_capture(&d.cfg.target_layer_ids)?;
                let (layers, block) = (d.cfg.layers, d.cfg.block);
                m.attach_dflash(d.cfg, &d.weights, &d.embed, &d.head)?;
                status!("dflash: {} ({layers} layers, block {block})", d.dir.display());
            }
            let (d, h) = m.mem_bytes();
            let (nops, nsteps) = m.graph_info();
            let mib = |b: usize| b as f64 / (1 << 20) as f64;
            status!(
                "{} qwen4: {}, {:.0} MiB device + {:.0} MiB host-visible memory; experts {:.0} MiB device{} + {:.0} MiB host; {nops} ops ({nsteps} dispatches per token), context {}{}{}",
                api.name(),
                m.device_name(),
                mib(d),
                mib(h),
                mib(m.experts_dev),
                if a.expert_cache { " (cache)" } else { "" },
                mib(m.experts_host),
                m.context(),
                if a.kv_host { ", KV cache in host memory" } else { "" },
                if a.kvz { ", KVZ" } else { "" }
            );
            Runner::VkQ4(Box::new(m))
        }
        #[cfg(feature = "gpu")]
        Engine::Fast if backend != Backend::Cuda => {
            let w = loader::load_edited(&weights, prefix, edits)?;
            let draft = match &a.dflash {
                Some(dir) => {
                    anyhow::ensure!(!a.kvz && !a.mtp, "--dflash: without --kvz / --mtp");
                    let Arch::Llama(c) = &arch else { anyhow::bail!("--dflash on {}: Llama-like and Muse Glimmer target models only", api.name()) };
                    let muse = c.family == llama::Family::Muse;
                    Some(Draft::load(dir, &w, if muse { "model.language_model.embed_tokens.weight" } else { "model.embed_tokens.weight" })?)
                }
                None => None,
            };
            let mut m = VkModel::new(&arch, a.hz, a.kvz, a.ctx, api, a.device, &w)?;
            drop(w);
            if let Some(d) = draft {
                m.enable_capture(&d.cfg.target_layer_ids)?;
                let (layers, block) = (d.cfg.layers, d.cfg.block);
                m.attach_dflash(d.cfg, &d.weights, &d.embed, &d.head)?;
                status!("dflash: {} ({layers} layers, block {block})", d.dir.display());
            }
            let (nops, nsteps) = m.graph_info();
            status!(
                "{}: {}, GEMV weights {:.1} MiB{}, {nops} ops ({nsteps} dispatches per token), context {}, KV cache {:.1} MiB{}",
                api.name(),
                m.device_name(),
                m.weight_bytes() as f64 / (1 << 20) as f64,
                if a.hz { " (Huffman)" } else { "" },
                m.context(),
                m.kv_bytes() as f64 / (1 << 20) as f64,
                if a.kvz { " (KVZ)" } else { "" }
            );
            Runner::Vk(Box::new(m))
        }
        #[cfg(feature = "cuda")]
        Engine::Fast if matches!(arch, Arch::Qwen4(_)) => {
            let Arch::Qwen4(cfg) = &arch else { unreachable!() };
            let em = a.expert_vram.map_or(ExpertMem::Auto { reserve: a.reserve << 20 }, |m| ExpertMem::Vram(m << 20));
            let w = loader::load_edited(&weights, prefix, edits)?;
            anyhow::ensure!(!a.mtp, "--mtp: Qwen3.5 only");
            if !a.gpus.is_empty() {
                anyhow::ensure!(a.dflash.is_none(), "--dflash: Qwen4 on one GPU only");
                Runner::Q4Pipeline(crate::fast_q4::Q4Pipeline::new(
                    cfg,
                    a.hz,
                    a.ctx.unwrap_or(4096),
                    w,
                    em,
                    a.expert_cache,
                    a.kv_host,
                    a.kvz,
                    &a.gpus,
                    &a.gpu_layers,
                )?)
            } else {
                // The draft model and its copies of the embedding and lm_head, loaded before the
                // target takes the VRAM.
                let draft = match &a.dflash {
                    Some(dir) => Some(Draft::load(dir, &w, "model.language_model.embed_tokens.weight")?),
                    None => None,
                };
                let lanes = Q4Fast::lanes_bytes(cfg, a.ctx.unwrap_or(4096), a.kv_host, a.kvz, a.offload.lanes);
                let extra = draft.as_ref().map_or(0, |d| d.bytes()) + lanes;
                let em = match em {
                    ExpertMem::Auto { reserve } => ExpertMem::Auto { reserve: reserve + extra },
                    ExpertMem::Vram(b) => ExpertMem::Vram(b),
                };
                let mut m = Q4Fast::new(cfg, a.hz, a.ctx.unwrap_or(4096), w, em, a.expert_cache, a.kv_host, a.kvz)?;
                if let Some(draft) = draft {
                    let (ctx, stream) = m.cuda();
                    ctx.bind_to_thread()?;
                    let ctx_len = m.context();
                    m.attach_dflash(draft.build(&ctx, &stream, ctx_len)?)?;
                }
                let (d, h) = m.mem_bytes();
                let mib = |b: usize| b as f64 / (1 << 20) as f64;
                status!(
                    "qwen4 megakernel: {:.0} MiB VRAM, {:.0} MiB host RAM; experts {:.0} MiB VRAM + {:.0} MiB RAM; context {}",
                    mib(d),
                    mib(h),
                    mib(m.experts_dev),
                    mib(m.experts_host),
                    m.context()
                );
                Runner::Q4(Box::new(m))
            }
        }
        #[cfg(feature = "cuda")]
        Engine::Fast if matches!(arch, Arch::Dory(_)) => {
            let Arch::Dory(cfg) = &arch else { unreachable!() };
            anyhow::ensure!(
                !a.no_mega && !a.kvz && !a.mtp && a.dflash.is_none() && a.gpus.is_empty() && variants.is_empty() && offload.is_none(),
                "dory2: not with --no-mega, --kvz, --mtp, --dflash, --gpus, --offload or --variant yet"
            );
            let m = crate::fast::dory::DoryFast::new(
                cfg,
                a.hz,
                a.ctx.unwrap_or(crate::DEFAULT_CONTEXT),
                &loader::load_edited(&weights, prefix, edits)?,
                bit_split,
            )?;
            let (grid, nops) = m.mega_info();
            let mib = |b: usize| b as f64 / (1 << 20) as f64;
            status!("GEMV weights in VRAM: {:.1} MiB", mib(m.weight_bytes()));
            status!(
                "dory2 megakernel: {grid} blocks, {nops} ops, {} loops, context {}, caches {:.1} MiB",
                cfg.n_recurrent_loops,
                m.context(),
                mib(m.cache_bytes())
            );
            if let Some(o) = bit_split {
                let (host, buf) = m.split_bytes();
                status!(
                    "bit split: {} in VRAM, {:.1} MiB in host RAM, {:.1} MiB of check buffers in VRAM, {} drafts per check",
                    o.mode,
                    mib(host),
                    mib(buf),
                    o.draft
                );
            }
            Runner::Dory(Box::new(m))
        }
        #[cfg(feature = "cuda")]
        Engine::Fast => {
            let mut w = loader::load_edited(&weights, prefix, edits)?;
            if a.mtp {
                anyhow::ensure!(matches!(arch, Arch::Qwen35 { .. }) && !a.kvz, "--mtp: Qwen3.5 without --kvz only");
                let m = loader::load_edited(&weights, "mtp.", edits)?;
                anyhow::ensure!(m.contains_key("mtp.fc.weight"), "--mtp: the weights have no mtp.* tensors");
                w.extend(m);
            }
            anyhow::ensure!(!a.mtp || !a.no_mega, "--mtp needs the megakernel");
            let dflash = match &a.dflash {
                Some(dir) => {
                    anyhow::ensure!(!a.no_mega && !a.kvz && !a.mtp, "--dflash needs the megakernel, without --kvz / --mtp");
                    let Arch::Llama(c) = &arch else { anyhow::bail!("--dflash: Llama-like, Muse Glimmer and Qwen4 target models only") };
                    let muse = c.family == llama::Family::Muse;
                    anyhow::ensure!(!muse || a.gpus.is_empty(), "--dflash: Muse Glimmer on one GPU only");
                    Some(Draft::load(dir, &w, if muse { "model.language_model.embed_tokens.weight" } else { "model.embed_tokens.weight" })?)
                }
                None => None,
            };
            let capture = dflash.as_ref().map_or(&[][..], |d| d.cfg.target_layer_ids.as_slice());
            let mut runner = if !a.gpus.is_empty() {
                Runner::Pipeline(crate::fast::Pipeline::new(&arch, a.hz, a.kvz, a.ctx, &w, &a.gpus, &a.gpu_layers, capture)?)
            } else {
                if let Some(o) = &mut offload {
                    o.extra = dflash.as_ref().map_or(0, Draft::bytes);
                }
                let mut m = match bit_split {
                    Some(o) => FastModel::new_split(&arch, a.ctx, &w, o.mode)?,
                    None => FastModel::new_offload(&arch, a.hz, a.kvz, a.ctx, &w, offload)?,
                };
                if !capture.is_empty() {
                    m.enable_capture(capture)?;
                }
                let host = m.offloaded();
                let mib = |b: usize| b as f64 / (1 << 20) as f64;
                status!("GEMV weights in VRAM: {:.1} MiB", mib(m.weight_bytes() - host.map_or(0, |h| h.1)));
                if let (Some(o), Some((first, bytes))) = (offload, host) {
                    status!("offload ({:?}): layers {first}.. in host RAM, {:.1} MiB", o.mode, mib(bytes));
                } else if offload.is_some() {
                    status!("offload: every layer fits in VRAM");
                }
                anyhow::ensure!(!a.kvz || (!a.no_mega && !m.is_u8()), "--kvz needs the megakernel (BF16 or --hz weights)");
                if !a.no_mega && !m.is_u8() {
                    // AMAF_MEGA_PTX: load an alternative megakernel build (A/B benchmarks).
                    let alt = std::env::var("AMAF_MEGA_PTX").ok().map(std::fs::read_to_string).transpose()?;
                    m.enable_mega(alt.as_deref())?;
                    if let Some(o) = bit_split {
                        m.enable_split(o)?;
                        status!(
                            "bit split: {} in VRAM, {:.1} MiB in host RAM, {:.1} MiB of check buffers in VRAM, {} drafts per check",
                            o.mode,
                            mib(m.split_host_bytes()),
                            mib(m.split_buffer_bytes()),
                            o.draft
                        );
                    }
                    let (g, n) = m.mega_info().unwrap();
                    status!(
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
                for (name, path) in &variants {
                    let files = if path.is_dir() {
                        amafloat_core::safetensors::find_files(path).or_else(|_| expand_weights(std::slice::from_ref(path)))?
                    } else {
                        vec![path.clone()]
                    };
                    let changed = loader::changed_tensors(&files, prefix, &w).with_context(|| format!("--variant {name}"))?;
                    let before = m.weight_bytes();
                    m.add_variant(&w, &changed).with_context(|| format!("--variant {name}"))?;
                    let mib = (m.weight_bytes() - before) as f64 / (1 << 20) as f64;
                    status!("variant {name}: {} tensors differ, +{mib:.1} MiB VRAM", changed.len());
                }
                Runner::Fast(Box::new(m))
            };
            if let Some(dir) = &a.assistant {
                let Runner::Fast(m) = &mut runner else { anyhow::bail!("--assistant: Gemma 4 on one GPU only") };
                m.attach_assistant(dir).context("--assistant")?;
                status!("assistant: {}", dir.display());
            }
            if let Some(draft) = dflash {
                let m = match &mut runner {
                    Runner::Fast(m) => m.as_mut(),
                    Runner::Pipeline(p) => p.root(),
                    _ => unreachable!(),
                };
                let (ctx, stream) = m.cuda();
                ctx.bind_to_thread()?;
                let ctx_len = m.context();
                m.attach_dflash(draft.build(&ctx, &stream, ctx_len)?)?;
            }
            runner
        }
        #[cfg(not(feature = "cuda"))]
        Engine::Fast => unreachable!("checked above"),
        Engine::Mock => {
            let eos = eos_ids(&tok, &a.model).first().copied().context("mock: no end-of-sequence token in the tokenizer")?;
            status!("mock engine: no weights, replies with <<reply>>...<</reply>> from the prompt");
            Runner::Mock(Box::new(MockModel::new(tok.clone(), eos, a.ctx.unwrap_or(4096))))
        }
        Engine::Candle => {
            let dev = if a.cpu || matches!(arch, Arch::Qwen4(_)) { Device::Cpu } else { Device::new_cuda(0)? };
            let model = match &arch {
                Arch::Qwen4(cfg) => {
                    let m = qwen4::Model::new(cfg.clone(), loader::load_edited(&weights, prefix, edits)?)?;
                    let c = m.new_cache();
                    CandleModel::Qwen4(Box::new(m), c)
                }
                Arch::Qwen35 { cfg, tied } => {
                    let m = qwen35::Model::new(cfg.clone(), *tied, loader::load_with(&weights, prefix, edits, &dev)?)?;
                    let c = m.new_cache();
                    CandleModel::Qwen35(m, c)
                }
                Arch::Llama(cfg) => {
                    let m = llama::Model::new(cfg.clone(), loader::load_with(&weights, prefix, edits, &dev)?, &dev)?;
                    let c = m.new_cache();
                    CandleModel::Llama(m, c)
                }
                Arch::Dory(cfg) => {
                    let m = dory::load(cfg.clone(), &weights, edits, &dev)?;
                    let c = m.new_cache();
                    CandleModel::Dory(Box::new(m), c)
                }
            };
            Runner::Candle { model, dev, last: None }
        }
    };
    Ok(Loaded { runner, tok, arch, model_type, weights, variants: variants.into_iter().map(|v| v.0).collect() })
}

impl Runner {
    /// Run a `--variant`'s weights (`None`: the model's own). A change clears the state.
    pub fn set_variant(&mut self, v: Option<usize>) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.set_variant(v),
            Runner::Mock(_) => self.reset(),
            _ => {
                anyhow::ensure!(v.is_none(), "this engine has no weight variants");
                Ok(())
            }
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.reset(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.reset(),
            Runner::Candle { model, .. } => {
                match model {
                    CandleModel::Qwen35(m, c) => *c = m.new_cache(),
                    CandleModel::Llama(m, c) => *c = m.new_cache(),
                    CandleModel::Qwen4(m, c) => *c = m.new_cache(),
                    CandleModel::Dory(m, c) => *c = m.new_cache(),
                }
                Ok(())
            }
            Runner::Mock(m) => {
                m.reset();
                Ok(())
            }
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.reset(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.reset(),
        }
    }

    /// Feed tokens; return the greedy next token.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.feed(ids),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.feed(ids),
            Runner::Mock(m) => m.feed(ids),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.feed(ids),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.feed(ids),
            Runner::Candle { model, dev, last } => {
                let x = Tensor::new(ids, dev)?.unsqueeze(0)?;
                let l = match model {
                    CandleModel::Qwen35(m, c) => m.forward(&x, c, false)?,
                    CandleModel::Llama(m, c) => m.forward(&x, c)?,
                    CandleModel::Dory(m, c) => m.forward(&x.squeeze(0)?, c, false)?,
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

    /// `feed` of the one token a generation goes on with, however it was chosen. `--bit-split`
    /// drafts up to `most - 1` tokens ahead from it, picked by `choose` (None: greedy). What it
    /// picks changes the speed only.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn advance(&mut self, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) if m.is_split() => m.split_advance(t, most, choose),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) if m.is_split() => m.split_advance(t, most, choose),
            _ => self.feed(&[t]),
        }
    }

    /// Continue greedy generation without uploading the token the device already chose.
    /// Bit-split keeps its bounded lookahead; externally sampled tokens must use `advance`.
    pub fn advance_greedy(&mut self, previous: u32, most: usize) -> Result<u32> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) if m.is_split() => m.split_advance(previous, most, None),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) if m.is_split() => m.split_advance(previous, most, None),
            _ => {
                let _ = most;
                self.next(previous)
            }
        }
    }

    /// How the drafts of `--bit-split` did (None: other modes).
    #[cfg(feature = "cuda")]
    pub fn split_stats(&self) -> Option<crate::fast::SplitStats> {
        match self {
            Runner::Fast(m) => m.split_stats(),
            Runner::Dory(m) => m.split_stats(),
            _ => None,
        }
    }

    /// Sequences the engine holds (`enable_lanes`).
    fn lanes(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.lanes(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.lanes(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.lanes(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.lanes(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.lanes(),
            _ => 1,
        }
    }

    /// Continue from the token returned by the previous call.
    pub fn next(&mut self, prev: u32) -> Result<u32> {
        // The token on the device may be another lane's.
        if self.lanes() > 1 {
            return self.feed(&[prev]);
        }
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.step(None),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.step(None),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.step(None),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.step(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.step(),
            _ => self.feed(&[prev]),
        }
    }

    /// Set up `n` lanes: sequences with their own KV cache on one model. Before the first token.
    pub fn enable_lanes(&mut self, n: usize) -> Result<()> {
        match self {
            _ if n <= 1 => Ok(()),
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.enable_lanes(n),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.enable_lanes(n),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.enable_lanes(n),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.enable_lanes(n),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.enable_lanes(n),
            Runner::Mock(m) => {
                m.enable_lanes(n);
                Ok(())
            }
            _ => anyhow::bail!("needs the CUDA, Vulkan or Metal engine on one GPU"),
        }
    }

    /// Make `lane` the one every other call works on.
    pub fn select(&mut self, lane: usize) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.select(lane),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.select(lane),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.select(lane),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.select(lane),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.select(lane),
            Runner::Mock(m) => m.select(lane),
            _ => {
                anyhow::ensure!(lane == 0, "no lane {lane}");
                Ok(())
            }
        }
    }

    /// Feed one token to each of several lanes at once: each one's greedy next token, exactly
    /// as `select` and `feed` on the lanes one by one.
    pub fn batch_step(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.batch_step(feeds),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.batch_step(feeds),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.batch_step(feeds),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.batch_step(feeds),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.batch_step(feeds),
            Runner::Mock(m) => m.batch_step(feeds),
            _ => {
                let _ = feeds;
                anyhow::bail!("batched decode not supported")
            }
        }
    }

    /// Does `batch_step` have the answer to `t` on `lane` at hand, without a launch? (`--bit-split`:
    /// tokens checked ahead.)
    pub fn batch_ready(&self, lane: usize, t: u32) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.batch_ready(lane, t),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.batch_ready(lane, t),
            _ => {
                let _ = (lane, t);
                false
            }
        }
    }

    /// A lane's logits after a `batch_step` with it.
    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.batch_logits(lane),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.batch_logits(lane),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.batch_logits(lane),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.batch_logits(lane),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.batch_logits(lane),
            Runner::Mock(m) => m.batch_logits(lane),
            _ => anyhow::bail!("batched decode not supported (lane {lane})"),
        }
    }

    /// `--kvz`: bytes of rows stored raw in the overflow pool now, all lanes (None: other caches).
    pub fn kvz_overflow_bytes(&self) -> Result<Option<usize>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.kvz_overflow_bytes(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.kvz_overflow_bytes(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.kvz_overflow_bytes(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.kvz_overflow_bytes(),
            _ => Ok(None),
        }
    }

    /// Tokens one speculative `verify` checks (0: not supported by this engine / model).
    pub fn spec_tokens(&mut self) -> usize {
        match self {
            Runner::Mock(_) => 4,
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.spec_tokens(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.spec_tokens(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.spec_tokens(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.spec_tokens(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.spec_tokens(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.spec_tokens(),
            _ => 0,
        }
    }

    /// Whether `mtp_drafts` drafts (an MTP head is loaded: `--mtp`).
    pub fn has_mtp(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.has_mtp(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.has_mtp(),
            _ => false,
        }
    }

    /// Whether `dflash_drafts` drafts (a DFlash draft model is loaded: `--dflash`).
    pub fn has_dflash(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.dflash().is_some(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.has_dflash(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.dflash().is_some(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.has_dflash(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.has_dflash(),
            _ => false,
        }
    }

    /// Whether `assist_drafts` drafts (a Gemma 4 assistant is loaded: `--assistant`).
    pub fn has_assistant(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.has_assistant(),
            _ => false,
        }
    }

    /// Whether `verify` of a single draft is cheaper than a full one (with the assistant).
    pub fn has_pair_verify(&self) -> bool {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.has_pair_verify(),
            _ => false,
        }
    }

    /// Drafts `from .. n` after `prev` from the Gemma 4 assistant, with their probabilities (empty
    /// without one). `from` > 0 goes on after the last call's drafts.
    pub fn assist_drafts(&mut self, prev: u32, from: usize, n: usize) -> Result<Vec<(u32, f32)>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.assist_drafts(prev, from, n),
            _ => {
                let _ = (prev, from, n);
                Ok(Vec::new())
            }
        }
    }

    /// Draft tokens after `prev` from the DFlash draft model (empty without one).
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.dflash_drafts(prev),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.root().dflash_drafts(prev),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.dflash_drafts(prev),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.dflash_drafts(prev),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.dflash_drafts(prev),
            _ => {
                let _ = prev;
                Ok(Vec::new())
            }
        }
    }

    /// Draft tokens from the model's MTP head (empty without one).
    pub fn mtp_drafts(&mut self, n: usize) -> Result<Vec<u32>> {
        self.mtp_drafts_after(None, n)
    }

    /// `mtp_drafts` after `prev`, which need not be the greedy token (None: it is).
    pub fn mtp_drafts_after(&mut self, prev: Option<u32>, n: usize) -> Result<Vec<u32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) if m.has_mtp() => m.mtp_drafts_after(prev, n),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) if m.has_mtp() => m.root().mtp_drafts_after(prev, n),
            _ => {
                let _ = (prev, n);
                Ok(Vec::new())
            }
        }
    }

    /// Speculative step after `prev` with guessed continuations `drafts`: the greedy tokens
    /// (at least one), exactly as repeated `next` calls would produce them.
    pub fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        self.verify_with(prev, drafts, None)
    }

    /// `verify` with the tokens picked by `choose` from the logits after each one fed (None:
    /// greedy): what repeated `feed` and `choose` calls would give. `choose` is called in order,
    /// once per token returned. `logits` is not updated.
    pub fn verify_with(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        match self {
            Runner::Mock(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.verify_with(prev, drafts, choose),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.verify_with(prev, drafts, choose),
            _ => {
                let _ = drafts;
                let mut n = self.next(prev)?;
                if let Some(choose) = choose {
                    n = choose(&mut self.logits()?).unwrap_or(n);
                }
                Ok(vec![n])
            }
        }
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.logits(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.logits(),
            Runner::Candle { last, .. } => Ok(last.as_ref().context("no step yet")?.flatten_all()?.to_vec1::<f32>()?),
            Runner::Mock(m) => Ok(m.logits()),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.logits(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.logits(),
        }
    }

    pub fn sync(&self) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.synchronize(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.synchronize(),
            Runner::Candle { dev, .. } => Ok(dev.synchronize()?),
            Runner::Mock(_) => Ok(()),
            #[cfg(feature = "gpu")]
            Runner::Vk(_) | Runner::VkQ4(_) => Ok(()),
        }
    }

    /// Whether `save` / `restore` work.
    pub fn can_snapshot(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.can_snapshot();
        }
        #[cfg(feature = "cuda")]
        if let Runner::Pipeline(m) = self {
            return m.can_snapshot();
        }
        #[cfg(feature = "cuda")]
        if let Runner::Q4(_) | Runner::Q4Pipeline(_) | Runner::Dory(_) = self {
            return true;
        }
        #[cfg(feature = "gpu")]
        if let Runner::Vk(_) | Runner::VkQ4(_) = self {
            return true;
        }
        matches!(self, Runner::Mock(_))
    }

    /// Whether `rewind` works.
    pub fn can_rewind(&self) -> bool {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.can_rewind();
        }
        #[cfg(feature = "cuda")]
        if let Runner::Pipeline(m) = self {
            return m.can_rewind();
        }
        #[cfg(feature = "gpu")]
        if let Runner::Vk(m) = self {
            return m.can_rewind();
        }
        matches!(self, Runner::Mock(_))
    }

    /// The first position of `lane` that `rewind` can go back to (0: any), if `can_rewind`: KV
    /// rings (attention windows) drop old rows.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    pub fn rewind_floor(&self, lane: usize) -> usize {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.rewind_floor(lane);
        }
        0
    }

    /// Tokens `rewind` can always go back (None: any number), if `can_rewind`.
    pub fn rewind_reach(&self) -> Option<usize> {
        #[cfg(feature = "cuda")]
        if let Runner::Fast(m) = self {
            return m.rewind_reach();
        }
        None
    }

    pub fn rewind(&mut self, p: usize) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.rewind(p),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.rewind(p),
            Runner::Mock(m) => m.rewind(p),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.rewind(p),
            _ => anyhow::bail!("rewind not supported"),
        }
    }

    pub fn save(&mut self) -> Result<Snapshot> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.save(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.save(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.save(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.save(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.save(),
            Runner::Mock(m) => Ok(Snapshot::of_tokens(m.tokens().to_vec())),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.save(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.save(),
            _ => anyhow::bail!("snapshots not supported"),
        }
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.restore(s),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.restore(s),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.restore(s),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.restore(s),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.restore(s),
            Runner::Mock(m) => m.restore(s.tokens()),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.restore(s),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.restore(s),
            _ => anyhow::bail!("snapshots not supported"),
        }
    }

    /// GPU memory of the weights, where the engine reports it.
    pub fn weight_bytes(&self) -> Option<usize> {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => Some(m.weight_bytes()),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => Some(m.weight_bytes()),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => Some(m.weight_bytes()),
            _ => None,
        }
    }

    /// Tokens to feed at once of a long prompt, between which a server can look at its other
    /// requests: more where one pass over the experts serves them all (Qwen4 from the SSD).
    pub fn prompt_chunk(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Runner::Q4(m) = self {
            return m.prompt_chunk();
        }
        512
    }

    /// Maximum number of positions (the KV cache length; unbounded for candle).
    pub fn context(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Runner::Fast(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Pipeline(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Q4(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Dory(m) => m.context(),
            #[cfg(feature = "cuda")]
            Runner::Q4Pipeline(m) => m.context(),
            Runner::Candle { .. } => usize::MAX,
            Runner::Mock(m) => m.context(),
            #[cfg(feature = "gpu")]
            Runner::Vk(m) => m.context(),
            #[cfg(feature = "gpu")]
            Runner::VkQ4(m) => m.context(),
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
