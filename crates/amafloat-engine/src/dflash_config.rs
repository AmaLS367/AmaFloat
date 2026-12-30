//! A DFlash 2 drafter's config.json (dflash.rs on CUDA, vkdflash.rs on Vulkan).

use std::path::Path;

use anyhow::{Context, Result, ensure};

/// The kernels' limits: most block rows, largest head_dim and top-k.
const MAX_BLOCK: usize = 16;
const MAX_HD: usize = 256;
const MAX_TOPK: usize = 32;

/// A DFlash 2 drafter's `config.json` (`dflash_config` entries first, then the top level).
#[derive(Clone, Debug)]
pub struct DflashConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    pub block: usize,
    pub mask_token: u32,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: usize,
    pub rank: usize,
    pub top_k: usize,
    pub conv_k: usize,
    pub conv_group: usize,
    pub rope_theta: f64,
    pub eps: f32,
    /// Block tokens see only earlier positions (`is_causal`; default: sliding_attention layers).
    pub causal: bool,
    /// Sliding attention window in positions (0: the whole context).
    pub window: usize,
    pub output_multiplier: f32,
    /// `final_logit_softcapping` (0: none).
    pub softcap: f32,
}

impl DflashConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
        let dc = &v["dflash_config"];
        let get = |k: &str| if dc[k].is_null() { &v[k] } else { &dc[k] };
        let us = |k: &str| get(k).as_u64().map(|x| x as usize).with_context(|| format!("{}: no {k}", path.display()));
        ensure!(
            v["architectures"].as_array().is_some_and(|a| a.iter().any(|x| x == "DFlash2DraftModel")),
            "{}: not a DFlash 2 draft model (architectures)",
            path.display()
        );
        let hidden = us("hidden_size")?;
        let heads = us("num_attention_heads")?;
        let rope_theta = get("rope_theta").as_f64().or_else(|| v["rope_parameters"]["rope_theta"].as_f64()).context("no rope_theta")?;
        if let Some(t) = v["rope_parameters"]["rope_type"].as_str() {
            ensure!(t == "default", "rope_type {t}: only default RoPE");
        }
        let mut sliding = false;
        if let Some(lt) = v["layer_types"].as_array() {
            sliding = lt.iter().all(|t| t == "sliding_attention");
            ensure!(sliding || lt.iter().all(|t| t == "full_attention"), "drafter layers must be all full_attention or all sliding_attention");
        }
        let window = if sliding { us("sliding_window")? } else { 0 };
        let causal = v["is_causal"].as_bool().unwrap_or(sliding);
        if let Some(x) = get("input_embedding_scale").as_f64() {
            ensure!(x == 1.0, "input_embedding_scale = {x}: not supported");
        }
        let target_layer_ids: Vec<usize> = get("target_layer_ids")
            .as_array()
            .context("no target_layer_ids")?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize).context("target_layer_ids: integers"))
            .collect::<Result<_>>()?;
        // null in some conversions: then only the captured layers bound the target.
        let num_target_layers = us("num_target_layers").unwrap_or_else(|_| target_layer_ids.iter().max().map_or(0, |m| m + 1));
        let c = DflashConfig {
            hidden,
            layers: us("num_hidden_layers")?,
            heads,
            kv_heads: us("num_key_value_heads")?,
            head_dim: get("head_dim").as_u64().map_or(hidden / heads, |x| x as usize),
            inter: us("intermediate_size")?,
            vocab: get("draft_vocab_size").as_u64().map_or_else(|| us("vocab_size"), |x| Ok(x as usize))?,
            block: us("block_size")?,
            mask_token: us("mask_token_id")? as u32,
            target_layer_ids,
            num_target_layers,
            rank: us("selector_rank")?,
            top_k: us("selector_top_k")?,
            conv_k: us("conv_kernel_size")?,
            conv_group: us("conv_group_size")?,
            rope_theta,
            eps: get("rms_norm_eps").as_f64().unwrap_or(1e-6) as f32,
            causal,
            window,
            output_multiplier: get("output_multiplier").as_f64().unwrap_or(1.0) as f32,
            softcap: get("final_logit_softcapping").as_f64().unwrap_or(0.0) as f32,
        };
        ensure!(c.conv_k == 2, "conv_kernel_size {}: only 2", c.conv_k);
        ensure!(c.top_k >= 1 && c.top_k <= MAX_TOPK, "selector_top_k {}: 1..={MAX_TOPK}", c.top_k);
        ensure!(c.block >= 2 && c.block <= MAX_BLOCK, "block_size {}: 2..={MAX_BLOCK}", c.block);
        ensure!(c.head_dim <= MAX_HD && c.head_dim.is_multiple_of(2), "head_dim {}", c.head_dim);
        ensure!(
            c.kv_heads > 0 && c.heads.is_multiple_of(c.kv_heads) && c.conv_group > 0 && c.hidden.is_multiple_of(c.conv_group),
            "heads / kv heads / conv groups"
        );
        ensure!(!c.target_layer_ids.is_empty(), "empty target_layer_ids");
        Ok(c)
    }

    /// The target this drafter can run on: its hidden size, vocabulary and unrolled layer count.
    pub fn check_target(&self, hidden: usize, vocab: usize, unrolled_layers: usize) -> Result<()> {
        ensure!(hidden == self.hidden, "draft model hidden size {} != target hidden size {hidden}", self.hidden);
        ensure!(vocab == self.vocab, "draft model vocab {} != target vocab {vocab}", self.vocab);
        if let Some(&m) = self.target_layer_ids.iter().max()
            && m >= unrolled_layers
        {
            anyhow::bail!("draft model target layer {m} >= the target's {unrolled_layers} layers");
        }
        Ok(())
    }
}
