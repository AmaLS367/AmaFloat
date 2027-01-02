//! AmaFloat inference engine: pure-Rust model code. `qwen35` and `llama` are the
//! candle reference implementations; `fast` is the hand-written CUDA decode runtime.

#[cfg(test)]
extern crate self as amafloat_engine;
#[cfg(feature = "cuda")]
pub mod assist;
pub mod bitsplit;
pub mod chat;
#[cfg(all(feature = "cuda", target_arch = "x86_64"))]
mod cpu_expert;
#[cfg(feature = "cuda")]
pub mod dflash;
#[cfg(any(feature = "cuda", feature = "gpu"))]
pub mod dflash_config;
pub mod dory;
pub mod expert_file;
#[cfg(feature = "cuda")]
pub mod fast;
#[cfg(feature = "cuda")]
pub mod fast_q4;
pub mod generation;
#[cfg(feature = "opengl")]
pub mod glfast;
pub mod grammar;
#[cfg(any(feature = "cuda", feature = "gpu"))]
mod kvz;
pub mod llama;
pub mod loader;
pub mod mock;
pub mod offload;
pub mod qwen35;
pub mod qwen4;
pub mod runtime;
pub mod sampling;
pub mod snapshot;
pub mod spec;
#[cfg(feature = "cuda")]
mod ssd_q4;
#[cfg(any(feature = "cuda", test))]
mod ssd_slots;
pub mod tools;
pub mod tts;
pub mod tui;
#[cfg(feature = "gpu")]
pub mod vkdflash;
#[cfg(feature = "gpu")]
pub mod vkfast;
#[cfg(feature = "gpu")]
mod vkprefill;
#[cfg(feature = "gpu")]
pub mod vkq4;
#[cfg(feature = "gpu")]
mod vkspec;

use anyhow::Result;

/// KV cache length of Llama-like models when `--ctx` is not given.
pub const DEFAULT_CONTEXT: usize = 4096;

/// A supported model family, from its `config.json`.
pub enum Arch {
    /// Qwen3.5: hybrid Gated DeltaNet + gated attention; SenseNova-Loop, its looped variant.
    Qwen35 { cfg: qwen35::Config, tied: bool },
    /// Llama-like: Llama, Mistral, Qwen2/2.5, Qwen3, ...
    Llama(llama::Config),
    /// Qwen4 MoE: hyper-connections, Gated DeltaNet + QSA attention, routed experts, PLE.
    Qwen4(qwen4::Config),
    /// Dory 2.0: looped Gated DeltaProduct + attention, modulated per pass.
    Dory(dory::Config),
}

impl Arch {
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        use anyhow::Context;
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).with_context(|| {
            if dir.is_dir() {
                format!("no config.json in {}: --model wants a Hugging Face model directory", dir.display())
            } else {
                format!("{} is not a directory: --model wants a Hugging Face model directory", dir.display())
            }
        })?;
        let v: serde_json::Value = serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        let ty = v["model_type"].as_str().unwrap_or("");
        let res = if ty == "qwen4_moe" || ty == "qwen4_moe_text" {
            qwen4::Config::from_file(&path).map(Arch::Qwen4)
        } else if llama::MODEL_TYPES.contains(&ty) {
            llama::Config::from_file(&path).map(Arch::Llama)
        } else if ty.starts_with("qwen3_5") || ty == "sensenova_loop" {
            qwen35::Config::from_file(&path).map(|(cfg, tied)| Arch::Qwen35 { cfg, tied })
        } else if ty == "dory2" {
            dory::Config::from_file(&path).map(Arch::Dory)
        } else {
            anyhow::bail!(
                "model_type {ty:?} in {} is not supported (supported: qwen3_5, sensenova_loop, qwen4_moe, dory2, {})",
                path.display(),
                llama::MODEL_TYPES.join(", ")
            );
        };
        res.with_context(|| format!("model_type {ty:?}: unsupported config in {}", path.display()))
    }

    /// Prefix of the decoder's tensor names (all tensors are loaded with it).
    pub fn prefix(&self) -> &'static str {
        match self {
            Arch::Qwen35 { .. } | Arch::Qwen4(_) => "model.language_model.",
            Arch::Llama(c) if matches!(c.family, llama::Family::Gemma4 | llama::Family::Muse) => "model.language_model.",
            Arch::Llama(_) | Arch::Dory(_) => "",
        }
    }
}
