//! Llama-like decoder-only models (Llama, Mistral, Qwen2/2.5, Qwen3, SmolLM2, Nanbeige, ...):
//! RMSNorm -> attention (RoPE, GQA, optional q/k/v bias, optional per-head q/k norm)
//! -> RMSNorm -> SwiGLU MLP. Mirrors the bf16 rounding of `transformers`'
//! `modeling_llama.py` / `modeling_qwen3.py`. Decode-oriented candle reference.

use anyhow::{Context, Result, bail, ensure};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_nn::{Embedding, Linear, VarBuilder, linear_b, linear_no_bias};
use serde::Deserialize;

/// Model types this module (and the megakernel) accept; `lfm3` runs only in the megakernel.
pub const MODEL_TYPES: &[&str] = &["llama", "mistral", "qwen2", "qwen3", "lfm3", "gemma4", "k2_horizon", "nanbeige", "phi3", "muse_glimmer"];

/// Decoder family: tensor names, norm placement and rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Llama, Mistral, Qwen2/2.5, Qwen3, Phi-3 / Phi-3.5 / Phi-4-mini: pre-norm, `transformers`
    /// RMSNorm rounding.
    Llama,
    /// LFM3: gated short-conv and gated attention layers, sandwich norms (a norm on each
    /// block's output before the residual add), RMSNorm rounded once (`mistral.rs`).
    Lfm3,
    /// Gemma 4 (text decoder of `gemma4`, dense): sandwich norms, GeGLU, per-layer inputs,
    /// KV shared by the last layers, global layers with their own head_dim.
    Gemma4,
    /// Muse Glimmer 1.5 (text decoder of `muse_glimmer`): sandwich norms with (1 + w)
    /// weights, a weightless norm on the embeddings, weightless q / k norms (q times
    /// qk_scale_factor), a per-channel sigmoid gate on the attention output, NoPE global
    /// layers, output_multiplier and tanh softcap on the logits.
    Muse,
}

/// Muse Glimmer specifics.
#[derive(Debug, Clone)]
pub struct Muse {
    pub qk_scale: f32,
    /// eps of the post-attention / post-feedforward norms.
    pub post_eps: f64,
    pub output_multiplier: f32,
    pub softcap: f32,
}

/// Gemma 4 specifics.
#[derive(Debug, Clone)]
pub struct Gemma4 {
    /// Per layer: head_dim, KV donor layer (shared KV), MLP width.
    pub layer_hd: Vec<usize>,
    pub kv_donor: Vec<Option<usize>>,
    pub layer_inter: Vec<usize>,
    /// Per-layer input width.
    pub ple_dim: usize,
    pub softcap: f32,
}

/// One decoder layer's mixer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerKind {
    /// Attention; `window` = 0: full; `rope` indexes `Config::ropes`.
    Attn { window: usize, rope: usize },
    /// LFM3 gated short convolution.
    Conv,
}

#[derive(Deserialize, Debug, Clone)]
struct RawConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rms_norm_eps: f64,
    vocab_size: usize,
    rope_theta: Option<f64>,
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    tie_word_embeddings: bool,
    sliding_window: Option<usize>,
    use_sliding_window: Option<bool>,
    hidden_act: Option<String>,
    #[serde(default)]
    mlp_bias: bool,
    /// K2 Horizon: RMSNorms over this many equal groups of the hidden vector.
    layernorm_num_groups: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    /// Attend to at most this many most recent positions.
    pub sliding_window: Option<usize>,
    /// RoPE inverse frequencies (`head_dim / 2`), scaling applied.
    pub inv_freq: Vec<f32>,
    pub family: Family,
    pub layers: Vec<LayerKind>,
    /// RoPE tables of the attention layers (`head_dim / 2` each; zeros = partial rotary).
    pub ropes: Vec<Vec<f32>>,
    /// LFM3 short convolution width.
    pub conv_width: usize,
    pub gemma: Option<Gemma4>,
    pub muse: Option<Muse>,
    /// Hidden-size RMSNorms normalize this many equal groups separately (K2 Horizon; else 1).
    pub norm_groups: usize,
    /// Hidden-size RMSNorms round once: bf16(w * x * inv) (K2 Horizon) instead of
    /// `transformers` bf16(w * bf16(x * inv)).
    pub norm_once: bool,
    /// Nanbeige 4.3: the layer stack runs this many times per token (shared weights, a KV
    /// cache per pass, the final norm applied to the residual after each pass); else 1.
    pub loops: usize,
    /// Phi-3: RoPE rotates the first `rope_dim` dims of a head (rotate-half within them;
    /// `ropes[0]` holds `rope_dim / 2` frequencies), cos and sin scaled by `rope_mscale`
    /// (longrope's attention factor). 0: the whole head (zeros in `ropes` = partial rotary).
    pub rope_dim: usize,
    pub rope_mscale: f32,
    /// Phi-3 longrope factors (`set_ctx` picks short or long).
    pub longrope: Option<LongRope>,
    /// Phi-3: fused `qkv_proj` and `gate_up_proj` (rows q | k | v and gate | up).
    pub fused: bool,
    /// The input is embedding rows (`FastModel::feed_rows`), not token ids: the checkpoint has
    /// no `embed_tokens`.
    pub rows_input: bool,
}

/// Phi-3 longrope (`transformers` `_compute_longrope_parameters`): per-pair frequency divisors
/// for contexts up to `orig` (short) and beyond (long).
#[derive(Debug, Clone)]
pub struct LongRope {
    pub short: Vec<f32>,
    pub long: Vec<f32>,
    pub orig: usize,
    pub theta: f32,
}

impl LongRope {
    /// `1 / (factor_i * theta^(2i / dim))` in f32, as `transformers` computes it.
    fn freqs(&self, long: bool) -> Vec<f32> {
        let f = if long { &self.long } else { &self.short };
        let dim = 2 * f.len();
        f.iter().enumerate().map(|(i, &x)| 1.0 / (x * self.theta.powf((2 * i) as f32 / dim as f32))).collect()
    }
}

impl Config {
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?).context("parse config.json")?;
        Self::from_value(v)
    }

    /// `from_file` of a parsed config.json.
    pub fn from_value(v: serde_json::Value) -> Result<Self> {
        let tied = amafloat_core::model_config::tied_embeddings(&v);
        if v["model_type"] == "lfm3" {
            return Self::lfm3(&v, tied);
        }
        if v["model_type"] == "gemma4" {
            return Self::gemma4(&v["text_config"], tied);
        }
        if v["model_type"] == "muse_glimmer" {
            return Self::muse(&v["text_config"], tied);
        }
        if v["model_type"] == "k2_horizon" {
            // Dense K2 Horizon = Llama with grouped RMSNorms (modeling_k2_horizon.py).
            let z = |k: &str| v[k].as_u64().unwrap_or(0) == 0;
            ensure!(z("num_experts") && z("mova_num_experts"), "K2 Horizon MoE / MoVA is not supported (dense only)");
            ensure!(v["attention_gate_func"].is_null(), "K2 Horizon attention gate is not supported");
            ensure!(!v["query_key_norm"].as_bool().unwrap_or(false), "K2 Horizon q/k norm is not supported");
            ensure!(v["rope_head_dim"].is_null() || v["rope_head_dim"] == v["head_dim"], "K2 Horizon partial RoPE is not supported");
            ensure!(v["rope_parameters"]["rope_type"].as_str().unwrap_or("default") == "default", "K2 Horizon: only default RoPE");
        }
        // Nanbeige 4.3 (modeling_nanbeige.py): Llama layers looped `num_loops` times.
        let loops = if v["model_type"] == "nanbeige" {
            ensure!(!v["skip_loop_final_norm"].as_bool().unwrap_or(false), "Nanbeige skip_loop_final_norm is not supported");
            ensure!(v["pretraining_tp"].as_u64().unwrap_or(1) == 1, "Nanbeige pretraining_tp > 1 is not supported");
            match v["loop_loss_weights"].as_array() {
                Some(w) if !w.is_empty() => w.len() + 1,
                _ => v["num_loops"].as_u64().unwrap_or(1) as usize,
            }
        } else {
            1
        };
        ensure!(loops >= 1, "num_loops = 0");
        let mut r = RawConfig::deserialize(&v).context("parse config.json")?;
        r.tie_word_embeddings = tied;
        let phi = r.model_type == "phi3";
        if phi {
            // The Phi-3 RoPE is set up below (partial rotary in its own layout, longrope).
            ensure!(!v["attention_bias"].as_bool().unwrap_or(false), "Phi-3 attention bias is not supported");
            ensure!(!v["lm_head_bias"].as_bool().unwrap_or(false), "Phi-3 lm_head bias is not supported");
            r.rope_scaling = None;
        }
        if r.model_type == "k2_horizon" {
            r.rope_theta = v["rope_parameters"]["rope_theta"].as_f64();
            r.sliding_window = None;
        }
        ensure!(MODEL_TYPES.contains(&r.model_type.as_str()), "model_type {:?} is not Llama-like ({MODEL_TYPES:?})", r.model_type);
        ensure!(r.hidden_act.as_deref().unwrap_or("silu") == "silu", "only SwiGLU (silu) MLPs are supported");
        ensure!(!r.mlp_bias, "MLP bias not supported");
        let nh = r.num_attention_heads;
        let hd = r.head_dim.unwrap_or(r.hidden_size / nh);
        // Qwen2/3 carry sliding_window but only use it with use_sliding_window.
        let sliding_window = match r.model_type.as_str() {
            "qwen2" | "qwen3" if r.use_sliding_window != Some(true) => None,
            _ => r.sliding_window,
        };
        let inv_freq = inv_freq(hd, r.rope_theta.unwrap_or(10000.0), r.rope_scaling.as_ref())?;
        let norm_once = r.model_type == "k2_horizon";
        let theta = r.rope_theta.unwrap_or(10000.0);
        let mut cfg = Self {
            model_type: r.model_type,
            hidden_size: r.hidden_size,
            intermediate_size: r.intermediate_size,
            num_hidden_layers: r.num_hidden_layers,
            num_attention_heads: nh,
            num_key_value_heads: r.num_key_value_heads.unwrap_or(nh),
            head_dim: hd,
            rms_norm_eps: r.rms_norm_eps,
            vocab_size: r.vocab_size,
            tie_word_embeddings: r.tie_word_embeddings,
            sliding_window,
            layers: vec![LayerKind::Attn { window: sliding_window.unwrap_or(0), rope: 0 }; r.num_hidden_layers],
            ropes: vec![inv_freq.clone()],
            inv_freq,
            family: Family::Llama,
            conv_width: 0,
            gemma: None,
            muse: None,
            norm_groups: r.layernorm_num_groups.unwrap_or(1),
            norm_once,
            loops,
            rope_dim: 0,
            rope_mscale: 1.0,
            longrope: None,
            fused: false,
            rows_input: false,
        };
        if phi {
            cfg.phi3(&v, hd, theta)?;
        }
        Ok(cfg)
    }

    /// Phi-3 (`modeling_phi3`): fused projections; RoPE on the first
    /// `head_dim * partial_rotary_factor` dims; `longrope` scaling (short / long factors,
    /// cos and sin times the attention factor) or plain RoPE.
    fn phi3(&mut self, v: &serde_json::Value, hd: usize, theta: f64) -> Result<()> {
        let rd = (hd as f64 * v["partial_rotary_factor"].as_f64().unwrap_or(1.0)) as usize;
        ensure!(rd >= 2 && rd.is_multiple_of(2) && rd <= hd, "Phi-3: rotary dims {rd} of head_dim {hd}");
        self.fused = true;
        self.rope_dim = rd;
        let s = &v["rope_scaling"];
        let ty = s.get("rope_type").or_else(|| s.get("type")).and_then(|t| t.as_str()).unwrap_or("default");
        let freqs = match ty {
            "longrope" | "su" => {
                let fac = |k: &str| -> Result<Vec<f32>> {
                    let f: Vec<f32> =
                        s[k].as_array().with_context(|| format!("rope_scaling.{k}"))?.iter().map(|x| x.as_f64().unwrap_or(f64::NAN) as f32).collect();
                    ensure!(f.len() == rd / 2 && f.iter().all(|x| x.is_finite() && *x > 0.0), "rope_scaling.{k}: {} factors, need {}", f.len(), rd / 2);
                    Ok(f)
                };
                let orig = s["original_max_position_embeddings"]
                    .as_u64()
                    .or(v["original_max_position_embeddings"].as_u64())
                    .context("longrope: original_max_position_embeddings")? as f64;
                let maxp = v["max_position_embeddings"].as_u64().context("longrope: max_position_embeddings")? as f64;
                let factor = s["factor"].as_f64().unwrap_or(maxp / orig);
                self.rope_mscale = match s["attention_factor"].as_f64() {
                    Some(a) => a as f32,
                    None if factor <= 1.0 => 1.0,
                    None => (1.0 + factor.ln() / orig.ln()).sqrt() as f32,
                };
                let lr = LongRope { short: fac("short_factor")?, long: fac("long_factor")?, orig: orig as usize, theta: theta as f32 };
                let f = lr.freqs(false);
                self.longrope = Some(lr);
                f
            }
            "default" => inv_freq(rd, theta, None)?,
            other => bail!("Phi-3 rope_scaling {other:?} is not supported"),
        };
        self.inv_freq = freqs.clone();
        self.ropes = vec![freqs];
        Ok(())
    }

    /// The KV cache holds `ctx` positions: Phi-3 longrope uses the long factors beyond the
    /// original context (as llama.cpp does; `transformers` switches when the sequence grows
    /// past it, keeping the keys already cached).
    pub fn set_ctx(&mut self, ctx: usize) {
        if let Some(lr) = &self.longrope {
            let f = lr.freqs(ctx > lr.orig);
            self.inv_freq = f.clone();
            self.ropes[0] = f;
        }
    }

    /// RoPE table `i` as the CUDA kernels read it: `head_dim / 2` frequencies; Phi-3 RoPE
    /// (`rope_dim`) adds the cos / sin scale at index `head_dim / 2`.
    pub fn kernel_rope(&self, i: usize, hd: usize) -> Vec<f32> {
        let mut f = self.ropes[i].clone();
        if self.rope_dim > 0 {
            f.resize(hd / 2, 0.0);
            f.push(self.rope_mscale);
        }
        f
    }

    /// The attention op's RoPE bits (OR into i3): `rope_dim << 16`.
    pub fn rope_mode(&self) -> i32 {
        (self.rope_dim as i32) << 16
    }

    /// LFM3 (`modeling_lfm3`, as in `mistral.rs`): `layer_types` of `conv`,
    /// `full_attention` and `sliding_attention`, per-type RoPE (`partial_rotary_factor`
    /// rotates the first pairs of the rotate-half layout).
    fn lfm3(v: &serde_json::Value, tied: bool) -> Result<Self> {
        let u = |k: &str| v[k].as_u64().map(|x| x as usize).with_context(|| format!("config.json: {k}"));
        ensure!(v["use_sandwich_norm"].as_bool().unwrap_or(false), "LFM3 without sandwich norms is not supported");
        ensure!(!v["conv_bias"].as_bool().unwrap_or(false), "LFM3 conv bias is not supported");
        let (hidden, nh) = (u("hidden_size")?, u("num_attention_heads")?);
        let hd = v["head_dim"].as_u64().map_or(hidden / nh, |x| x as usize);
        let window = u("sliding_window")?;
        let rope = |ty: &str| -> Result<Vec<f32>> {
            let p = &v["rope_parameters"][ty];
            let kind = p["rope_type"].as_str().unwrap_or("default");
            ensure!(matches!(kind, "default" | "proportional"), "LFM3 {ty}: RoPE {kind}");
            let theta = p["rope_theta"].as_f64().with_context(|| format!("rope_parameters.{ty}.rope_theta"))?;
            let pairs = (p["partial_rotary_factor"].as_f64().unwrap_or(1.0) * hd as f64) as usize / 2;
            Ok((0..hd / 2).map(|i| if i < pairs { 1.0 / (theta as f32).powf((2 * i) as f32 / hd as f32) } else { 0.0 }).collect())
        };
        let ropes = vec![rope("full_attention")?, rope("sliding_attention")?];
        let layers = v["layer_types"]
            .as_array()
            .context("config.json: layer_types")?
            .iter()
            .map(|t| match t.as_str() {
                Some("conv") => Ok(LayerKind::Conv),
                Some("full_attention") => Ok(LayerKind::Attn { window: 0, rope: 0 }),
                Some("sliding_attention") => Ok(LayerKind::Attn { window, rope: 1 }),
                other => bail!("LFM3 layer type {other:?}"),
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(layers.len() == u("num_hidden_layers")?, "layer_types length");
        Ok(Self {
            model_type: "lfm3".into(),
            hidden_size: hidden,
            intermediate_size: u("intermediate_size")?,
            num_hidden_layers: layers.len(),
            num_attention_heads: nh,
            num_key_value_heads: u("num_key_value_heads")?,
            head_dim: hd,
            rms_norm_eps: v["norm_eps"].as_f64().unwrap_or(1e-5),
            vocab_size: u("vocab_size")?,
            tie_word_embeddings: tied,
            sliding_window: Some(window),
            inv_freq: ropes[0].clone(),
            family: Family::Lfm3,
            layers,
            ropes,
            conv_width: v["conv_L_cache"].as_u64().unwrap_or(3) as usize,
            gemma: None,
            muse: None,
            norm_groups: 1,
            norm_once: true,
            loops: 1,
            rope_dim: 0,
            rope_mscale: 1.0,
            longrope: None,
            fused: false,
            rows_input: false,
        })
    }

    /// Gemma 4 text decoder (`text_config`; dense, `transformers` `modeling_gemma4`):
    /// `sliding_attention` layers (head_dim, default RoPE) and `full_attention` layers
    /// (global_head_dim, `proportional` RoPE: the first partial_rotary_factor of the pairs,
    /// exponent over the full head_dim); the last num_kv_shared_layers reuse the KV of the
    /// last earlier layer of their type and have a double-wide MLP (use_double_wide_mlp).
    fn gemma4(v: &serde_json::Value, tied: bool) -> Result<Self> {
        let u = |k: &str| v[k].as_u64().map(|x| x as usize).with_context(|| format!("text_config: {k}"));
        ensure!(v["model_type"] == "gemma4_text", "gemma4: text_config.model_type {}", v["model_type"]);
        for k in ["enable_moe_block", "attention_k_eq_v", "attention_bias"] {
            ensure!(!v[k].as_bool().unwrap_or(false), "Gemma 4 with {k} is not supported");
        }
        ensure!(v["use_bidirectional_attention"].is_null(), "Gemma 4 bidirectional attention is not supported");
        ensure!(v["hidden_activation"] == "gelu_pytorch_tanh", "Gemma 4 activation {}", v["hidden_activation"]);
        let (hidden, nh, nl) = (u("hidden_size")?, u("num_attention_heads")?, u("num_hidden_layers")?);
        let (hd, ghd) = (u("head_dim")?, v["global_head_dim"].as_u64().map_or(u("head_dim")?, |x| x as usize));
        let rope = |ty: &str, hd: usize| -> Result<Vec<f32>> {
            let p = &v["rope_parameters"][ty];
            let kind = p["rope_type"].as_str().unwrap_or("default");
            ensure!(matches!(kind, "default" | "proportional"), "Gemma 4 {ty}: RoPE {kind}");
            let theta = p["rope_theta"].as_f64().with_context(|| format!("rope_parameters.{ty}.rope_theta"))? as f32;
            let pairs = (p["partial_rotary_factor"].as_f64().unwrap_or(1.0) * hd as f64 / 2.0) as usize;
            Ok((0..hd / 2).map(|i| if i < pairs { 1.0 / theta.powf((2 * i) as f32 / hd as f32) } else { 0.0 }).collect())
        };
        let ropes = vec![rope("full_attention", ghd)?, rope("sliding_attention", hd)?];
        let window = u("sliding_window")?;
        let types: Vec<&str> = v["layer_types"].as_array().context("text_config: layer_types")?.iter().map(|t| t.as_str().unwrap_or("")).collect();
        ensure!(types.len() == nl, "layer_types length");
        let first_shared = nl - u("num_kv_shared_layers").unwrap_or(0);
        let mut layers = Vec::new();
        let (mut layer_hd, mut kv_donor, mut layer_inter) = (Vec::new(), Vec::new(), Vec::new());
        let inter = u("intermediate_size")?;
        for (i, &t) in types.iter().enumerate() {
            let full = match t {
                "full_attention" => true,
                "sliding_attention" => false,
                other => bail!("Gemma 4 layer type {other}"),
            };
            layers.push(LayerKind::Attn { window: if full { 0 } else { window }, rope: if full { 0 } else { 1 } });
            layer_hd.push(if full { ghd } else { hd });
            let donor = if i >= first_shared && first_shared > 0 {
                Some(types[..first_shared].iter().rposition(|x| *x == t).context("Gemma 4: no KV donor layer")?)
            } else {
                None
            };
            layer_inter.push(if donor.is_some() && v["use_double_wide_mlp"].as_bool().unwrap_or(false) { 2 * inter } else { inter });
            kv_donor.push(donor);
        }
        Ok(Self {
            model_type: "gemma4".into(),
            hidden_size: hidden,
            intermediate_size: inter,
            num_hidden_layers: nl,
            num_attention_heads: nh,
            num_key_value_heads: u("num_key_value_heads")?,
            head_dim: hd,
            rms_norm_eps: v["rms_norm_eps"].as_f64().unwrap_or(1e-6),
            vocab_size: u("vocab_size")?,
            tie_word_embeddings: tied,
            sliding_window: Some(window),
            inv_freq: ropes[1].clone(),
            family: Family::Gemma4,
            layers,
            ropes,
            conv_width: 0,
            gemma: Some(Gemma4 {
                layer_hd,
                kv_donor,
                layer_inter,
                ple_dim: v["hidden_size_per_layer_input"].as_u64().unwrap_or(0) as usize,
                softcap: v["final_logit_softcapping"].as_f64().unwrap_or(0.0) as f32,
            }),
            norm_groups: 1,
            norm_once: true,
            loops: 1,
            rope_dim: 0,
            rope_mscale: 1.0,
            longrope: None,
            fused: false,
            rows_input: false,
            muse: None,
        })
    }

    /// Muse Glimmer 1.5 text decoder (`text_config`, `transformers` `modeling_muse_glimmer`):
    /// `sliding_attention` layers with default RoPE (`layer_rope_theta`), `full_attention`
    /// layers with `layer_rope_theta` 0 (NoPE: an all-zero RoPE table).
    fn muse(v: &serde_json::Value, tied: bool) -> Result<Self> {
        let u = |k: &str| v[k].as_u64().map(|x| x as usize).with_context(|| format!("text_config: {k}"));
        let f = |k: &str| v[k].as_f64().with_context(|| format!("text_config: {k}"));
        ensure!(v["model_type"] == "muse_glimmer_text", "muse_glimmer: text_config.model_type {}", v["model_type"]);
        ensure!(!v["attention_bias"].as_bool().unwrap_or(false), "Muse Glimmer attention bias is not supported");
        ensure!(v["hidden_activation"].as_str().unwrap_or("silu") == "silu", "Muse Glimmer activation {}", v["hidden_activation"]);
        ensure!(v["rope_parameters"]["rope_type"].as_str().unwrap_or("default") == "default", "Muse Glimmer: only default RoPE");
        let (hidden, nh, nl) = (u("hidden_size")?, u("num_attention_heads")?, u("num_hidden_layers")?);
        let hd = v["head_dim"].as_u64().map_or(hidden / nh, |x| x as usize);
        let window = u("sliding_window")?;
        let types: Vec<&str> = v["layer_types"].as_array().context("text_config: layer_types")?.iter().map(|t| t.as_str().unwrap_or("")).collect();
        ensure!(types.len() == nl, "layer_types length");
        let default_theta = v["rope_parameters"]["rope_theta"].as_f64().unwrap_or(10000.0);
        let thetas: Vec<f64> = match v["layer_rope_theta"].as_array() {
            Some(a) => a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect(),
            None => vec![default_theta; nl],
        };
        ensure!(thetas.len() == nl && thetas.iter().all(|t| t.is_finite() && *t >= 0.0), "text_config: layer_rope_theta");
        // ropes: 0 = NoPE (zeros: the kernels then leave q / k as they are), then one per theta.
        let mut ropes = vec![vec![0.0f32; hd / 2]];
        let mut uniq: Vec<f64> = Vec::new();
        let mut layers = Vec::with_capacity(nl);
        for (i, &t) in types.iter().enumerate() {
            let w = match t {
                "full_attention" => 0,
                "sliding_attention" => window,
                other => bail!("Muse Glimmer layer type {other}"),
            };
            let rope = if thetas[i] == 0.0 {
                0
            } else {
                match uniq.iter().position(|&x| x == thetas[i]) {
                    Some(j) => j + 1,
                    None => {
                        uniq.push(thetas[i]);
                        ropes.push(inv_freq(hd, thetas[i], None)?);
                        uniq.len()
                    }
                }
            };
            layers.push(LayerKind::Attn { window: w, rope });
        }
        Ok(Self {
            model_type: "muse_glimmer".into(),
            hidden_size: hidden,
            intermediate_size: u("intermediate_size")?,
            num_hidden_layers: nl,
            num_attention_heads: nh,
            num_key_value_heads: u("num_key_value_heads")?,
            head_dim: hd,
            rms_norm_eps: f("rms_norm_eps")?,
            vocab_size: u("vocab_size")?,
            tie_word_embeddings: tied,
            sliding_window: Some(window),
            inv_freq: ropes.get(1).cloned().unwrap_or_else(|| ropes[0].clone()),
            family: Family::Muse,
            layers,
            ropes,
            conv_width: 0,
            gemma: None,
            muse: Some(Muse {
                qk_scale: f("qk_scale_factor")? as f32,
                post_eps: v["post_norm_eps"].as_f64().unwrap_or(f("rms_norm_eps")?),
                output_multiplier: v["output_multiplier"].as_f64().unwrap_or(1.0) as f32,
                softcap: v["final_logit_softcapping"].as_f64().unwrap_or(0.0) as f32,
            }),
            norm_groups: 1,
            norm_once: true,
            loops: 1,
            rope_dim: 0,
            rope_mscale: 1.0,
            longrope: None,
            fused: false,
            rows_input: false,
        })
    }
}

/// `transformers`' RoPE init: default, `linear` and `llama3` scaling.
fn inv_freq(dim: usize, theta: f64, scaling: Option<&serde_json::Value>) -> Result<Vec<f32>> {
    let base: Vec<f64> = (0..dim / 2).map(|i| 1.0 / theta.powf(2.0 * i as f64 / dim as f64)).collect();
    let Some(s) = scaling.filter(|s| !s.is_null()) else { return Ok(base.iter().map(|&x| x as f32).collect()) };
    let ty = s.get("rope_type").or_else(|| s.get("type")).and_then(|v| v.as_str()).unwrap_or("default");
    let num = |k: &str| s.get(k).and_then(|v| v.as_f64()).with_context(|| format!("rope_scaling.{k}"));
    let out: Vec<f64> = match ty {
        "default" => base,
        "linear" => {
            let f = num("factor")?;
            base.iter().map(|x| x / f).collect()
        }
        "llama3" => {
            let (f, lo, hi, old) = (num("factor")?, num("low_freq_factor")?, num("high_freq_factor")?, num("original_max_position_embeddings")?);
            let (lo_wl, hi_wl) = (old / lo, old / hi);
            base.iter()
                .map(|&x| {
                    let wl = 2.0 * std::f64::consts::PI / x;
                    if wl < hi_wl {
                        x
                    } else if wl > lo_wl {
                        x / f
                    } else {
                        let sm = (old / wl - lo) / (hi - lo);
                        (1.0 - sm) * x / f + sm * x
                    }
                })
                .collect()
        }
        other => bail!("rope_scaling type {other:?} not supported"),
    };
    Ok(out.iter().map(|&x| x as f32).collect())
}

/// `transformers` RMSNorm: `w * (x * rsqrt(mean(x^2) + eps)).to(bf16)`; K2 Horizon:
/// `groups` separately normed parts, `(w * x * rsqrt(..)).to(bf16)` (`once`).
struct RmsNorm {
    w: Tensor,
    eps: f64,
    groups: usize,
    once: bool,
}

impl RmsNorm {
    fn new(n: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { w: vb.get(n, "weight")?, eps, groups: 1, once: false })
    }
    fn hidden(c: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self { groups: c.norm_groups, once: c.norm_once, ..Self::new(c.hidden_size, c.rms_norm_eps, vb)? })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let dims = x.dims().to_vec();
        let n = *dims.last().unwrap();
        let mut gd = dims.clone();
        *gd.last_mut().unwrap() = self.groups;
        gd.push(n / self.groups);
        let xf = x.to_dtype(DType::F32)?.reshape(gd)?;
        let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let n = xf.broadcast_mul(&(var + self.eps)?.sqrt()?.recip()?)?.reshape(dims)?;
        if self.once { Ok(n.broadcast_mul(&self.w.to_dtype(DType::F32)?)?.to_dtype(dt)?) } else { Ok(n.to_dtype(dt)?.broadcast_mul(&self.w)?) }
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    qk_norm: Option<(RmsNorm, RmsNorm)>,
    nh: usize,
    nkv: usize,
    hd: usize,
    window: Option<usize>,
    /// Phi-3 RoPE: rotary dims (0: whole head) and cos / sin scale.
    rope_dim: usize,
    mscale: f64,
}

/// Rows `start .. start + n` of a fused projection as a bias-free Linear.
fn rows(w: &Tensor, start: usize, n: usize) -> Result<Linear> {
    Ok(Linear::new(w.narrow(0, start, n)?.contiguous()?, None))
}

impl Attention {
    fn new(c: &Config, vb: VarBuilder) -> Result<Self> {
        let (nh, nkv, hd, h) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.hidden_size);
        if c.fused {
            let w = vb.get(((nh + 2 * nkv) * hd, h), "qkv_proj.weight")?;
            return Ok(Self {
                q: rows(&w, 0, nh * hd)?,
                k: rows(&w, nh * hd, nkv * hd)?,
                v: rows(&w, (nh + nkv) * hd, nkv * hd)?,
                o: linear_no_bias(nh * hd, h, vb.pp("o_proj"))?,
                qk_norm: None,
                nh,
                nkv,
                hd,
                window: c.sliding_window,
                rope_dim: c.rope_dim,
                mscale: c.rope_mscale as f64,
            });
        }
        let bias = vb.contains_tensor("q_proj.bias");
        let qk_norm = if vb.contains_tensor("q_norm.weight") {
            Some((RmsNorm::new(hd, c.rms_norm_eps, vb.pp("q_norm"))?, RmsNorm::new(hd, c.rms_norm_eps, vb.pp("k_norm"))?))
        } else {
            None
        };
        Ok(Self {
            q: linear_b(h, nh * hd, bias, vb.pp("q_proj"))?,
            k: linear_b(h, nkv * hd, bias, vb.pp("k_proj"))?,
            v: linear_b(h, nkv * hd, bias, vb.pp("v_proj"))?,
            o: linear_no_bias(nh * hd, h, vb.pp("o_proj"))?,
            qk_norm,
            nh,
            nkv,
            hd,
            window: c.sliding_window,
            rope_dim: 0,
            mscale: 1.0,
        })
    }

    fn forward(&self, x: &Tensor, inv_freq: &Tensor, offset: usize, kv: &mut Option<(Tensor, Tensor)>) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let mut q = self.q.forward(x)?.reshape((b, t, self.nh, self.hd))?;
        let mut k = self.k.forward(x)?.reshape((b, t, self.nkv, self.hd))?;
        let v = self.v.forward(x)?.reshape((b, t, self.nkv, self.hd))?.transpose(1, 2)?.contiguous()?;
        if let Some((qn, kn)) = &self.qk_norm {
            q = qn.forward(&q)?;
            k = kn.forward(&k)?;
        }
        let pos = Tensor::arange(offset as u32, (offset + t) as u32, x.device())?.to_dtype(DType::F32)?;
        let f = pos.unsqueeze(1)?.broadcast_mul(&inv_freq.unsqueeze(0)?)?;
        let (cos, sin) = ((f.cos()? * self.mscale)?.to_dtype(x.dtype())?, (f.sin()? * self.mscale)?.to_dtype(x.dtype())?);
        let rope = |x: Tensor| -> Result<Tensor> {
            let x = x.transpose(1, 2)?.contiguous()?;
            let rd = self.rope_dim;
            if rd == 0 || rd == self.hd {
                return Ok(candle_nn::rotary_emb::rope(&x, &cos, &sin)?);
            }
            // Phi-3: rotate the first rd dims, pass the rest.
            let r = candle_nn::rotary_emb::rope(&x.narrow(D::Minus1, 0, rd)?.contiguous()?, &cos, &sin)?;
            Ok(Tensor::cat(&[&r, &x.narrow(D::Minus1, rd, self.hd - rd)?], D::Minus1)?.contiguous()?)
        };
        let (q, k) = (rope(q)?, rope(k)?);

        let (k, v) = match kv.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        *kv = Some((k.clone(), v.clone()));
        let s = k.dim(2)?;

        let rep = self.nh / self.nkv;
        let q = q.reshape((b, self.nkv, rep * t, self.hd))?;
        let scale = 1.0 / (self.hd as f64).sqrt();
        let mut att = (q.contiguous()?.matmul(&k.t()?.contiguous()?)?.to_dtype(DType::F32)? * scale)?;
        let window = self.window.unwrap_or(usize::MAX);
        if t > 1 || s > window {
            let mask: Vec<f32> = (0..rep * t)
                .flat_map(|r| {
                    let i = offset + r % t;
                    (0..s).map(move |j| if j > i || i - j >= window { f32::NEG_INFINITY } else { 0.0 })
                })
                .collect();
            att = att.broadcast_add(&Tensor::from_vec(mask, (rep * t, s), x.device())?)?;
        }
        let att = candle_nn::ops::softmax_last_dim(&att)?.to_dtype(x.dtype())?;
        let out = att.matmul(&v)?.reshape((b, self.nh, t, self.hd))?;
        let out = out.transpose(1, 2)?.reshape((b, t, self.nh * self.hd))?;
        Ok(self.o.forward(&out)?)
    }
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = (candle_nn::ops::silu(&self.gate.forward(x)?)? * self.up.forward(x)?)?;
        Ok(self.down.forward(&h)?)
    }
}

struct Layer {
    attn: Attention,
    mlp: Mlp,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

pub struct Model {
    embed: Embedding,
    lm_head: Tensor,
    layers: Vec<Layer>,
    norm: RmsNorm,
    inv_freq: Tensor,
    pub cfg: Config,
}

pub struct Cache {
    kv: Vec<Option<(Tensor, Tensor)>>,
    pub pos: usize,
}

impl Model {
    /// `vb` rooted at the checkpoint top level (`model.*`, `lm_head.*`).
    pub fn new(cfg: Config, vb: VarBuilder, dev: &Device) -> Result<Self> {
        ensure!(cfg.family == Family::Llama, "{}: no candle reference (fast engine only)", cfg.model_type);
        let m = vb.pp("model");
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        let embed_w = m.get((cfg.vocab_size, h), "embed_tokens.weight")?;
        let lm_head = if cfg.tie_word_embeddings { embed_w.clone() } else { vb.get((cfg.vocab_size, h), "lm_head.weight")? };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let l = m.pp(format!("layers.{li}"));
            let mv = l.pp("mlp");
            let mlp = if cfg.fused {
                let gu = mv.get((2 * i, h), "gate_up_proj.weight")?;
                Mlp { gate: rows(&gu, 0, i)?, up: rows(&gu, i, i)?, down: linear_no_bias(i, h, mv.pp("down_proj"))? }
            } else {
                Mlp {
                    gate: linear_no_bias(h, i, mv.pp("gate_proj"))?,
                    up: linear_no_bias(h, i, mv.pp("up_proj"))?,
                    down: linear_no_bias(i, h, mv.pp("down_proj"))?,
                }
            };
            layers.push(Layer {
                attn: Attention::new(&cfg, l.pp("self_attn"))?,
                mlp,
                ln1: RmsNorm::hidden(&cfg, l.pp("input_layernorm"))?,
                ln2: RmsNorm::hidden(&cfg, l.pp("post_attention_layernorm"))?,
            });
        }
        Ok(Self {
            embed: Embedding::new(embed_w, h),
            lm_head,
            norm: RmsNorm::hidden(&cfg, m.pp("norm"))?,
            inv_freq: Tensor::new(cfg.inv_freq.as_slice(), dev)?,
            layers,
            cfg,
        })
    }

    pub fn new_cache(&self) -> Cache {
        Cache { kv: vec![None; self.layers.len() * self.cfg.loops], pos: 0 }
    }

    /// ids: `[b, t]`. Logits `[b, 1, vocab]` (f32) of the last position.
    pub fn forward(&self, ids: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let t = ids.dim(1)?;
        let mut h = self.embed.forward(ids)?;
        let nl = self.layers.len();
        for (i, kv) in cache.kv.iter_mut().enumerate() {
            // Nanbeige loops: the final norm closes every pass but the last (lm_head norms that).
            if i > 0 && i % nl == 0 {
                h = self.norm.forward(&h)?;
            }
            let layer = &self.layers[i % nl];
            let a = layer.attn.forward(&layer.ln1.forward(&h)?, &self.inv_freq, cache.pos, kv)?;
            h = (h + a)?;
            h = (&h + layer.mlp.forward(&layer.ln2.forward(&h)?)?)?;
        }
        cache.pos += t;
        let h = self.norm.forward(&h.narrow(1, t - 1, 1)?)?;
        Ok(h.broadcast_matmul(&self.lm_head.t()?)?.to_dtype(DType::F32)?)
    }

    /// ids: `[b, t]`. The residual stream `[b, t, hidden]` after each of the unrolled layers
    /// `ids` (Nanbeige loops count every pass), in that order (draft model features).
    pub fn forward_hidden(&self, ids: &Tensor, cache: &mut Cache, unrolled_ids: &[usize]) -> Result<Vec<Tensor>> {
        let t = ids.dim(1)?;
        let mut h = self.embed.forward(ids)?;
        let nl = self.layers.len();
        let mut out = vec![None; unrolled_ids.len()];
        for (i, kv) in cache.kv.iter_mut().enumerate() {
            if i > 0 && i % nl == 0 {
                h = self.norm.forward(&h)?;
            }
            let layer = &self.layers[i % nl];
            let a = layer.attn.forward(&layer.ln1.forward(&h)?, &self.inv_freq, cache.pos, kv)?;
            h = (h + a)?;
            h = (&h + layer.mlp.forward(&layer.ln2.forward(&h)?)?)?;
            for (j, _) in unrolled_ids.iter().enumerate().filter(|&(_, &id)| id == i) {
                out[j] = Some(h.clone());
            }
        }
        cache.pos += t;
        out.into_iter()
            .zip(unrolled_ids)
            .map(|(h, id)| h.ok_or_else(|| anyhow::anyhow!("layer {id}: the model has {} (unrolled) layers", cache.kv.len())))
            .collect()
    }
}
