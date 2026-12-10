//! AmaFloat inference engine: pure-Rust model code. `qwen35` and `llama` are the
//! candle reference implementations; `fast` is the hand-written CUDA decode runtime.

#[cfg(feature = "cuda")]
pub mod fast;
#[cfg(feature = "cuda")]
pub mod fast_q4;
pub mod chat;
pub mod grammar;
pub mod llama;
pub mod loader;
pub mod qwen35;
pub mod sampling;
pub mod tools;
pub mod qwen4;
#[cfg(feature = "cuda")]
pub mod runtime;

use anyhow::Result;

/// A supported model family, from its `config.json`.
pub enum Arch {
    /// Qwen3.5: hybrid Gated DeltaNet + gated attention.
    Qwen35 { cfg: qwen35::Config, tied: bool },
    /// Llama-like: Llama, Mistral, Qwen2/2.5, Qwen3, ...
    Llama(llama::Config),
    /// Qwen4 MoE: hyper-connections, Gated DeltaNet + QSA attention, routed experts, PLE.
    Qwen4(qwen4::Config),
}

impl Arch {
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        let path = dir.join("config.json");
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let ty = v["model_type"].as_str().unwrap_or("");
        if ty == "qwen4_moe" || ty == "qwen4_moe_text" {
            return Ok(Arch::Qwen4(qwen4::Config::from_file(&path)?));
        }
        if llama::MODEL_TYPES.contains(&ty) {
            return Ok(Arch::Llama(llama::Config::from_file(&path)?));
        }
        let (cfg, tied) = qwen35::Config::from_file(&path)?;
        Ok(Arch::Qwen35 { cfg, tied })
    }

    /// Prefix of the decoder's tensor names (all tensors are loaded with it).
    pub fn prefix(&self) -> &'static str {
        match self {
            Arch::Qwen35 { .. } | Arch::Qwen4(_) => "model.language_model.",
            Arch::Llama(c) if c.family == llama::Family::Gemma4 => "model.language_model.",
            Arch::Llama(_) => "",
        }
    }
}
