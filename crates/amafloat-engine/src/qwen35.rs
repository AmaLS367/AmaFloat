//! Qwen3.5 text model (hybrid Gated DeltaNet + gated full attention), decode-oriented.
//! Mirrors `transformers/models/qwen3_5/modeling_qwen3_5.py`; text-only, so the
//! multimodal RoPE reduces to plain RoPE on the first `rotary_dim` channels.

use anyhow::{Context, Result};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_nn::{Embedding, Linear, VarBuilder, linear_no_bias};
use serde::Deserialize;

#[derive(Deserialize, Debug, Clone)]
pub struct RopeParams {
    pub rope_theta: f64,
    #[serde(default = "one")]
    pub partial_rotary_factor: f64,
}
fn one() -> f64 {
    1.0
}

#[derive(Deserialize, Debug, Clone)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    pub layer_types: Vec<String>,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub rope_parameters: RopeParams,
    pub eos_token_id: Option<u32>,
}

impl Config {
    /// Reads `text_config` from a Qwen3.5 `config.json` (or the top level for text-only).
    pub fn from_file(path: &std::path::Path) -> Result<(Self, bool)> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let tied = v["tie_word_embeddings"].as_bool().unwrap_or(false);
        let t = if v.get("text_config").is_some() { &v["text_config"] } else { &v };
        Ok((serde_json::from_value(t.clone()).context("parse text_config")?, tied))
    }
}

/// `x * rsqrt(mean(x^2) + eps)` in f32.
fn rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(x.broadcast_mul(&(var + eps)?.sqrt()?.recip()?)?)
}

/// Zero-centered RMSNorm: `(norm(x) * (1 + w))` in f32, cast back.
struct RmsNorm {
    w1: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(n: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let w = vb.get(n, "weight")?.to_dtype(DType::F32)?;
        Ok(Self { w1: (w + 1.0)?, eps })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        Ok(rms(&x.to_dtype(DType::F32)?, self.eps)?.broadcast_mul(&self.w1)?.to_dtype(dt)?)
    }
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn new(c: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate: linear_no_bias(c.hidden_size, c.intermediate_size, vb.pp("gate_proj"))?,
            up: linear_no_bias(c.hidden_size, c.intermediate_size, vb.pp("up_proj"))?,
            down: linear_no_bias(c.intermediate_size, c.hidden_size, vb.pp("down_proj"))?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = (candle_nn::ops::silu(&self.gate.forward(x)?)? * self.up.forward(x)?)?;
        Ok(self.down.forward(&h)?)
    }
}

pub struct Rope {
    inv_freq: Tensor,
    rotary_dim: usize,
}

impl Rope {
    fn new(c: &Config, dev: &Device) -> Result<Self> {
        let rotary_dim = (c.head_dim as f64 * c.rope_parameters.partial_rotary_factor) as usize;
        let inv: Vec<f32> = (0..rotary_dim / 2).map(|i| 1.0 / c.rope_parameters.rope_theta.powf(2.0 * i as f64 / rotary_dim as f64) as f32).collect();
        Ok(Self { inv_freq: Tensor::new(inv, dev)?, rotary_dim })
    }
    /// (cos, sin), each `[t, rotary_dim / 2]`, in `dt`.
    fn cos_sin(&self, offset: usize, t: usize, dt: DType) -> Result<(Tensor, Tensor)> {
        let pos = Tensor::arange(offset as u32, (offset + t) as u32, self.inv_freq.device())?.to_dtype(DType::F32)?;
        let f = pos.unsqueeze(1)?.broadcast_mul(&self.inv_freq.unsqueeze(0)?)?;
        Ok((f.cos()?.to_dtype(dt)?, f.sin()?.to_dtype(dt)?))
    }
    /// x: `[b, h, t, head_dim]`; rotate-half RoPE on the first `rotary_dim` channels.
    fn apply(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let hd = x.dim(D::Minus1)?;
        let rot = x.narrow(D::Minus1, 0, self.rotary_dim)?.contiguous()?;
        let rot = candle_nn::rotary_emb::rope(&rot, cos, sin)?;
        if hd == self.rotary_dim {
            return Ok(rot);
        }
        let pass = x.narrow(D::Minus1, self.rotary_dim, hd - self.rotary_dim)?;
        Ok(Tensor::cat(&[&rot, &pass], D::Minus1)?)
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    nh: usize,
    nkv: usize,
    hd: usize,
}

impl Attention {
    fn new(c: &Config, vb: VarBuilder) -> Result<Self> {
        let (nh, nkv, hd, h) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.hidden_size);
        Ok(Self {
            q: linear_no_bias(h, nh * hd * 2, vb.pp("q_proj"))?,
            k: linear_no_bias(h, nkv * hd, vb.pp("k_proj"))?,
            v: linear_no_bias(h, nkv * hd, vb.pp("v_proj"))?,
            o: linear_no_bias(nh * hd, h, vb.pp("o_proj"))?,
            q_norm: RmsNorm::new(hd, c.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(hd, c.rms_norm_eps, vb.pp("k_norm"))?,
            nh,
            nkv,
            hd,
        })
    }

    fn forward(&self, x: &Tensor, rope: &Rope, offset: usize, kv: &mut Option<(Tensor, Tensor)>) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let qg = self.q.forward(x)?.reshape((b, t, self.nh, self.hd * 2))?;
        let q = qg.narrow(D::Minus1, 0, self.hd)?;
        let gate = qg.narrow(D::Minus1, self.hd, self.hd)?.reshape((b, t, self.nh * self.hd))?;
        let q = self.q_norm.forward(&q.contiguous()?)?.transpose(1, 2)?;
        let k = self.k.forward(x)?.reshape((b, t, self.nkv, self.hd))?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?;
        let v = self.v.forward(x)?.reshape((b, t, self.nkv, self.hd))?.transpose(1, 2)?.contiguous()?;

        let (cos, sin) = rope.cos_sin(offset, t, x.dtype())?;
        let q = rope.apply(&q, &cos, &sin)?;
        let k = rope.apply(&k, &cos, &sin)?;

        let (k, v) = match kv.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        *kv = Some((k.clone(), v.clone()));
        let s = k.dim(2)?;

        // Grouped-query attention: view q as [b, nkv, rep * t, hd] against unrepeated k/v.
        let rep = self.nh / self.nkv;
        let q = q.reshape((b, self.nkv, rep * t, self.hd))?;
        let scale = 1.0 / (self.hd as f64).sqrt();
        let mut att = (q.contiguous()?.matmul(&k.t()?.contiguous()?)?.to_dtype(DType::F32)? * scale)?;
        if t > 1 {
            let mask: Vec<f32> = (0..rep * t)
                .flat_map(|r| {
                    let i = r % t;
                    (0..s).map(move |j| if j > offset + i { f32::NEG_INFINITY } else { 0.0 })
                })
                .collect();
            let mask = Tensor::from_vec(mask, (rep * t, s), x.device())?;
            att = att.broadcast_add(&mask)?;
        }
        let att = candle_nn::ops::softmax_last_dim(&att)?.to_dtype(x.dtype())?;
        let out = att.matmul(&v)?.reshape((b, self.nh, t, self.hd))?;
        let out = out.transpose(1, 2)?.reshape((b, t, self.nh * self.hd))?;
        let out = (out * candle_nn::ops::sigmoid(&gate)?)?;
        Ok(self.o.forward(&out)?)
    }
}

#[derive(Default)]
pub struct DeltaState {
    /// Last `kernel - 1` conv inputs, `[b, kernel - 1, conv_dim]` f32.
    conv: Option<Tensor>,
    /// Recurrent state `[b, heads, dk, dv]` f32.
    s: Option<Tensor>,
}

struct GatedDeltaNet {
    in_qkv: Linear,
    in_z: Linear,
    in_b: Linear,
    in_a: Linear,
    out: Linear,
    /// `[conv_dim, kernel]` f32.
    conv_w: Tensor,
    neg_a: Tensor,
    dt_bias: Tensor,
    norm_w: Tensor,
    eps: f64,
    nk: usize,
    nv: usize,
    dk: usize,
    dv: usize,
    kernel: usize,
}

/// softplus(x) = relu(x) + ln(1 + exp(-|x|)), stable for large |x|.
fn softplus(x: &Tensor) -> Result<Tensor> {
    Ok((x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?)?)
}

/// x / sqrt(sum(x^2) + eps) over the last dim.
fn l2norm(x: &Tensor) -> Result<Tensor> {
    let n = x.sqr()?.sum_keepdim(D::Minus1)?;
    Ok(x.broadcast_mul(&(n + 1e-6)?.sqrt()?.recip()?)?)
}

impl GatedDeltaNet {
    fn new(c: &Config, vb: VarBuilder) -> Result<Self> {
        let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
        let h = c.hidden_size;
        let conv_dim = 2 * nk * dk + nv * dv;
        let kernel = c.linear_conv_kernel_dim;
        let f32vb = vb.clone().set_dtype(DType::F32);
        Ok(Self {
            in_qkv: linear_no_bias(h, conv_dim, vb.pp("in_proj_qkv"))?,
            in_z: linear_no_bias(h, nv * dv, vb.pp("in_proj_z"))?,
            in_b: linear_no_bias(h, nv, vb.pp("in_proj_b"))?,
            in_a: linear_no_bias(h, nv, vb.pp("in_proj_a"))?,
            out: linear_no_bias(nv * dv, h, vb.pp("out_proj"))?,
            conv_w: f32vb.get((conv_dim, 1, kernel), "conv1d.weight")?.squeeze(1)?,
            neg_a: f32vb.get(nv, "A_log")?.exp()?.neg()?,
            dt_bias: f32vb.get(nv, "dt_bias")?,
            norm_w: f32vb.get(dv, "norm.weight")?,
            eps: c.rms_norm_eps,
            nk,
            nv,
            dk,
            dv,
            kernel,
        })
    }

    fn forward(&self, x: &Tensor, st: &mut DeltaState) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let dt = x.dtype();
        let qkv = self.in_qkv.forward(x)?.to_dtype(DType::F32)?;
        let conv_dim = qkv.dim(2)?;
        let z = self.in_z.forward(x)?;
        let beta = candle_nn::ops::sigmoid(&self.in_b.forward(x)?.to_dtype(DType::F32)?)?;
        let a = self.in_a.forward(x)?.to_dtype(DType::F32)?;
        // g = -exp(A_log) * softplus(a + dt_bias), [b, t, nv]
        let g = softplus(&a.broadcast_add(&self.dt_bias)?)?.broadcast_mul(&self.neg_a)?;

        // Causal depthwise conv over time with carried state, then SiLU.
        let k1 = self.kernel - 1;
        let prev = match st.conv.take() {
            Some(p) => p,
            None => Tensor::zeros((b, k1, conv_dim), DType::F32, x.device())?,
        };
        let buf = Tensor::cat(&[&prev, &qkv], 1)?;
        st.conv = Some(buf.narrow(1, t, k1)?.contiguous()?);
        let mut conv = buf.narrow(1, 0, t)?.broadcast_mul(&self.conv_w.narrow(1, 0, 1)?.squeeze(1)?)?;
        for j in 1..self.kernel {
            let w = self.conv_w.narrow(1, j, 1)?.squeeze(1)?;
            conv = (conv + buf.narrow(1, j, t)?.broadcast_mul(&w)?)?;
        }
        let conv = candle_nn::ops::silu(&conv)?;

        let kd = self.nk * self.dk;
        let q = conv.narrow(2, 0, kd)?.reshape((b, t, self.nk, self.dk))?;
        let k = conv.narrow(2, kd, kd)?.reshape((b, t, self.nk, self.dk))?;
        let v = conv.narrow(2, 2 * kd, self.nv * self.dv)?.reshape((b, t, self.nv, self.dv))?;
        let (q, k) = if self.nk != self.nv {
            let r = self.nv / self.nk;
            let rep = |x: Tensor| -> Result<Tensor> { Ok(x.unsqueeze(3)?.repeat((1, 1, 1, r, 1))?.reshape((b, t, self.nv, self.dk))?) };
            (rep(q)?, rep(k)?)
        } else {
            (q, k)
        };
        let q = (l2norm(&q)? * (1.0 / (self.dk as f64).sqrt()))?;
        let k = l2norm(&k)?;

        // Gated delta rule, one token at a time (prefill is short; decode is t == 1).
        let mut s = match st.s.take() {
            Some(s) => s,
            None => Tensor::zeros((b, self.nv, self.dk, self.dv), DType::F32, x.device())?,
        };
        let mut outs = Vec::with_capacity(t);
        for i in 0..t {
            let qt = q.narrow(1, i, 1)?.squeeze(1)?.unsqueeze(2)?.contiguous()?; // [b, h, 1, dk]
            let kt = k.narrow(1, i, 1)?.squeeze(1)?.unsqueeze(2)?.contiguous()?; // [b, h, 1, dk]
            let vt = v.narrow(1, i, 1)?.squeeze(1)?.unsqueeze(2)?; // [b, h, 1, dv]
            let decay = g.narrow(1, i, 1)?.squeeze(1)?.exp()?.reshape((b, self.nv, 1, 1))?;
            let bt = beta.narrow(1, i, 1)?.squeeze(1)?.reshape((b, self.nv, 1, 1))?;
            s = s.broadcast_mul(&decay)?;
            let kv_mem = kt.matmul(&s)?; // [b, h, 1, dv]
            let delta = (vt - kv_mem)?.broadcast_mul(&bt)?;
            s = (s + kt.transpose(2, 3)?.matmul(&delta)?)?; // outer(k, delta)
            outs.push(qt.matmul(&s)?); // [b, h, 1, dv]
        }
        st.s = Some(s);
        let core = Tensor::cat(&outs, 2)?.transpose(1, 2)?; // [b, t, h, dv]

        // Gated RMSNorm: weight * norm(x) (rounded to model dtype) * silu(z).
        let z = z.reshape((b, t, self.nv, self.dv))?.to_dtype(DType::F32)?;
        let n = rms(&core, self.eps)?.to_dtype(dt)?.to_dtype(DType::F32)?;
        let y = n.broadcast_mul(&self.norm_w)?.mul(&candle_nn::ops::silu(&z)?)?;
        let y = y.to_dtype(dt)?.reshape((b, t, self.nv * self.dv))?;
        Ok(self.out.forward(&y)?)
    }
}

enum Mixer {
    Attn(Attention),
    Delta(GatedDeltaNet),
}

pub enum LayerCache {
    Attn(Option<(Tensor, Tensor)>),
    Delta(DeltaState),
}

struct Layer {
    mixer: Mixer,
    mlp: Mlp,
    ln1: RmsNorm,
    ln2: RmsNorm,
}

pub struct Model {
    embed: Embedding,
    lm_head: Tensor,
    layers: Vec<Layer>,
    norm: RmsNorm,
    rope: Rope,
    pub cfg: Config,
}

pub struct Cache {
    layers: Vec<LayerCache>,
    pub pos: usize,
}

impl Model {
    /// `vb` rooted at the checkpoint top level (`model.language_model.*`).
    pub fn new(cfg: Config, tied: bool, vb: VarBuilder) -> Result<Self> {
        let lm = vb.pp("model.language_model");
        let embed_w = lm.get((cfg.vocab_size, cfg.hidden_size), "embed_tokens.weight")?;
        let lm_head = if tied { embed_w.clone() } else { vb.get((cfg.vocab_size, cfg.hidden_size), "lm_head.weight")? };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let l = lm.pp(format!("layers.{i}"));
            let mixer = match cfg.layer_types[i].as_str() {
                "linear_attention" => Mixer::Delta(GatedDeltaNet::new(&cfg, l.pp("linear_attn"))?),
                _ => Mixer::Attn(Attention::new(&cfg, l.pp("self_attn"))?),
            };
            layers.push(Layer {
                mixer,
                mlp: Mlp::new(&cfg, l.pp("mlp"))?,
                ln1: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, l.pp("input_layernorm"))?,
                ln2: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, l.pp("post_attention_layernorm"))?,
            });
        }
        Ok(Self {
            embed: Embedding::new(embed_w, cfg.hidden_size),
            lm_head,
            norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, lm.pp("norm"))?,
            rope: Rope::new(&cfg, vb.device())?,
            layers,
            cfg,
        })
    }

    pub fn new_cache(&self) -> Cache {
        let layers = self
            .layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::Attn(_) => LayerCache::Attn(None),
                Mixer::Delta(_) => LayerCache::Delta(DeltaState::default()),
            })
            .collect();
        Cache { layers, pos: 0 }
    }

    /// ids: `[b, t]`. Returns logits `[b, t, vocab]` (f32) for all positions if
    /// `all_logits`, else for the last position only (`[b, 1, vocab]`).
    pub fn forward(&self, ids: &Tensor, cache: &mut Cache, all_logits: bool) -> Result<Tensor> {
        let t = ids.dim(1)?;
        let h = self.hidden(ids, cache)?;
        let h = if all_logits { h } else { h.narrow(1, t - 1, 1)? };
        let h = self.norm.forward(&h)?;
        Ok(h.broadcast_matmul(&self.lm_head.t()?)?.to_dtype(DType::F32)?)
    }

    /// Last layer's output (before the final norm), `[b, t, hidden]`; advances the cache.
    pub fn hidden(&self, ids: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let t = ids.dim(1)?;
        let mut h = self.embed.forward(ids)?;
        for (layer, lc) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let r = h.clone();
            let x = layer.ln1.forward(&h)?;
            let x = match (&layer.mixer, lc) {
                (Mixer::Attn(a), LayerCache::Attn(kv)) => a.forward(&x, &self.rope, cache.pos, kv)?,
                (Mixer::Delta(d), LayerCache::Delta(st)) => d.forward(&x, st)?,
                _ => unreachable!("cache layout matches layers"),
            };
            h = (r + x)?;
            let r = h.clone();
            h = (r + layer.mlp.forward(&layer.ln2.forward(&h)?)?)?;
        }
        cache.pos += t;
        Ok(h)
    }

    /// Final norm of `hidden`'s output.
    pub fn final_norm(&self, h: &Tensor) -> Result<Tensor> {
        self.norm.forward(h)
    }

    /// Logits (f32) of normed hidden states.
    pub fn logits(&self, hn: &Tensor) -> Result<Tensor> {
        Ok(hn.broadcast_matmul(&self.lm_head.t()?)?.to_dtype(DType::F32)?)
    }

    pub fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        Ok(self.embed.forward(ids)?)
    }

    pub fn rope(&self) -> &Rope {
        &self.rope
    }
}

/// Multi-token-prediction head (`mtp.*`): one gated-attention decoder layer fed
/// `fc([norm_e(embed(token t+1)), norm_h(h_t)])`; its normed output goes through the shared
/// lm_head and predicts token t+2. Mirrors vLLM's `qwen3_next_mtp.py`.
pub struct Mtp {
    fc: Linear,
    norm_e: RmsNorm,
    norm_h: RmsNorm,
    attn: Attention,
    mlp: Mlp,
    ln1: RmsNorm,
    ln2: RmsNorm,
    norm: RmsNorm,
}

impl Mtp {
    /// `vb` rooted at the checkpoint top level; `None` without `mtp.*` weights.
    pub fn new(c: &Config, vb: VarBuilder) -> Result<Option<Self>> {
        let m = vb.pp("mtp");
        if !m.contains_tensor("fc.weight") {
            return Ok(None);
        }
        let l = m.pp("layers.0");
        let (h, eps) = (c.hidden_size, c.rms_norm_eps);
        Ok(Some(Self {
            fc: linear_no_bias(2 * h, h, m.pp("fc"))?,
            norm_e: RmsNorm::new(h, eps, m.pp("pre_fc_norm_embedding"))?,
            norm_h: RmsNorm::new(h, eps, m.pp("pre_fc_norm_hidden"))?,
            attn: Attention::new(c, l.pp("self_attn"))?,
            mlp: Mlp::new(c, l.pp("mlp"))?,
            ln1: RmsNorm::new(h, eps, l.pp("input_layernorm"))?,
            ln2: RmsNorm::new(h, eps, l.pp("post_attention_layernorm"))?,
            norm: RmsNorm::new(h, eps, m.pp("norm"))?,
        }))
    }

    /// ids `[b, t]` = tokens t+1, h `[b, t, hidden]` = hidden states at t (positions from
    /// `pos`). Returns the head's normed output `[b, t, hidden]` (feed it back as `h` for the
    /// next draft; logits via `Model::logits`).
    pub fn forward(&self, model: &Model, ids: &Tensor, h: &Tensor, pos: usize, kv: &mut Option<(Tensor, Tensor)>) -> Result<Tensor> {
        let e = self.norm_e.forward(&model.embed(ids)?)?;
        let hn = self.norm_h.forward(h)?;
        let x = self.fc.forward(&Tensor::cat(&[&e, &hn], D::Minus1)?)?;
        let a = self.attn.forward(&self.ln1.forward(&x)?, model.rope(), pos, kv)?;
        let x = (x + a)?;
        let x = (&x + self.mlp.forward(&self.ln2.forward(&x)?)?)?;
        self.norm.forward(&x)
    }
}
