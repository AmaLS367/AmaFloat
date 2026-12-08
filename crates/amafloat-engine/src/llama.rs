//! Llama-like decoder-only models (Llama, Mistral, Qwen2/2.5, Qwen3, SmolLM2, ...):
//! RMSNorm -> attention (RoPE, GQA, optional q/k/v bias, optional per-head q/k norm)
//! -> RMSNorm -> SwiGLU MLP. Mirrors the bf16 rounding of `transformers`'
//! `modeling_llama.py` / `modeling_qwen3.py`. Decode-oriented candle reference.

use anyhow::{Context, Result, bail, ensure};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_nn::{Embedding, Linear, VarBuilder, linear_b, linear_no_bias};
use serde::Deserialize;

/// Model types this module (and the megakernel) accept.
pub const MODEL_TYPES: &[&str] = &["llama", "mistral", "qwen2", "qwen3"];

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
}

impl Config {
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let r: RawConfig = serde_json::from_slice(&std::fs::read(path)?).context("parse config.json")?;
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
        Ok(Self {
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
            inv_freq,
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

/// `transformers` RMSNorm: `w * (x * rsqrt(mean(x^2) + eps)).to(bf16)`.
struct RmsNorm {
    w: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(n: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { w: vb.get(n, "weight")?, eps })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let n = xf.broadcast_mul(&(var + self.eps)?.sqrt()?.recip()?)?.to_dtype(dt)?;
        Ok(n.broadcast_mul(&self.w)?)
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
}

impl Attention {
    fn new(c: &Config, vb: VarBuilder) -> Result<Self> {
        let (nh, nkv, hd, h) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.hidden_size);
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
        let (cos, sin) = (f.cos()?.to_dtype(x.dtype())?, f.sin()?.to_dtype(x.dtype())?);
        let q = candle_nn::rotary_emb::rope(&q.transpose(1, 2)?.contiguous()?, &cos, &sin)?;
        let k = candle_nn::rotary_emb::rope(&k.transpose(1, 2)?.contiguous()?, &cos, &sin)?;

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
        let m = vb.pp("model");
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);
        let embed_w = m.get((cfg.vocab_size, h), "embed_tokens.weight")?;
        let lm_head = if cfg.tie_word_embeddings { embed_w.clone() } else { vb.get((cfg.vocab_size, h), "lm_head.weight")? };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let l = m.pp(format!("layers.{li}"));
            let mv = l.pp("mlp");
            layers.push(Layer {
                attn: Attention::new(&cfg, l.pp("self_attn"))?,
                mlp: Mlp {
                    gate: linear_no_bias(h, i, mv.pp("gate_proj"))?,
                    up: linear_no_bias(h, i, mv.pp("up_proj"))?,
                    down: linear_no_bias(i, h, mv.pp("down_proj"))?,
                },
                ln1: RmsNorm::new(h, cfg.rms_norm_eps, l.pp("input_layernorm"))?,
                ln2: RmsNorm::new(h, cfg.rms_norm_eps, l.pp("post_attention_layernorm"))?,
            });
        }
        Ok(Self {
            embed: Embedding::new(embed_w, h),
            lm_head,
            norm: RmsNorm::new(h, cfg.rms_norm_eps, m.pp("norm"))?,
            inv_freq: Tensor::new(cfg.inv_freq.as_slice(), dev)?,
            layers,
            cfg,
        })
    }

    pub fn new_cache(&self) -> Cache {
        Cache { kv: vec![None; self.layers.len()], pos: 0 }
    }

    /// ids: `[b, t]`. Logits `[b, 1, vocab]` (f32) of the last position.
    pub fn forward(&self, ids: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let t = ids.dim(1)?;
        let mut h = self.embed.forward(ids)?;
        for (layer, kv) in self.layers.iter().zip(cache.kv.iter_mut()) {
            let a = layer.attn.forward(&layer.ln1.forward(&h)?, &self.inv_freq, cache.pos, kv)?;
            h = (h + a)?;
            h = (&h + layer.mlp.forward(&layer.ln2.forward(&h)?)?)?;
        }
        cache.pos += t;
        let h = self.norm.forward(&h.narrow(1, t - 1, 1)?)?;
        Ok(h.broadcast_matmul(&self.lm_head.t()?)?.to_dtype(DType::F32)?)
    }
}
