//! Qwen4 MoE text model (`qwen4_moe`), CPU reference: one token at a time, weights read
//! in place from the mapped checkpoint, every op rounded to bf16 where `transformers`
//! rounds (`modeling_qwen4_moe.py`, eager attention). Text only (no vision, no MTP).
//!
//! Per layer: optional PLE (hashed n-gram embeddings, layer `ple_layer_ids`), then two
//! gated hyper-connection blocks over `hc_count` residual streams: Gated DeltaNet or QSA
//! (indexed sparse) attention, then a routed MoE with a shared expert.

use std::borrow::Cow;
use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde::Deserialize;

use amafloat_core::codec::decode_bf16_range;
use amafloat_core::huffman::Codebook;

use crate::loader::{Bytes, RawTensor};

#[derive(Deserialize, Debug, Clone)]
pub struct RopeParams {
    pub rope_theta: f64,
    #[serde(default = "one")]
    pub partial_rotary_factor: f64,
}
fn one() -> f64 {
    1.0
}
fn yes() -> bool {
    true
}

#[derive(Deserialize, Debug, Clone)]
pub struct Config {
    pub hidden_size: usize,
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
    #[serde(default)]
    pub eos_token_id: serde_json::Value,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "yes")]
    pub norm_topk_prob: bool,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: Option<usize>,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub output_gate_type: Option<String>,
    pub hidden_act: String,
}

impl Config {
    /// Bytes of the state of one more sequence of `maxt` tokens (`kvb`: of one K or V cache):
    /// (caches that may be in host memory, the rest, the DeltaNet states in the rest).
    #[cfg(any(feature = "cuda", feature = "gpu"))]
    pub(crate) fn state_bytes(&self, maxt: usize, kvb: usize) -> (usize, usize, usize) {
        let (ratio, di) = (self.indexer_compress_ratio, self.indexer_head_dim);
        let (nk, nv, dk, dv) = (self.linear_num_key_heads, self.linear_num_value_heads, self.linear_key_head_dim, self.linear_value_head_dim);
        let attn = (0..self.num_hidden_layers).filter(|&l| self.is_attn(l)).count();
        let delta = (self.num_hidden_layers - attn) * (nv * dk * dv * 4 + (2 * nk * dk + nv * dv) * 16);
        let ple = self.ple_layer_ids.len() * self.hc_count * self.hidden_size * 64;
        (attn * (2 * kvb + maxt / ratio * di * 2), delta + attn * (ratio + 8) * di * 2 + ple, delta)
    }

    /// `text_config` of a `qwen4_moe` `config.json`.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let t = if v.get("text_config").is_some() { &v["text_config"] } else { &v };
        let c: Config = serde_json::from_value(t.clone()).context("parse qwen4 text_config")?;
        ensure!(c.hidden_act == "silu", "qwen4: hidden_act {} not supported", c.hidden_act);
        ensure!(c.indexer_kv_heads == 1, "qwen4: QSA needs one indexer key head");
        ensure!(c.ngram_size == 3, "qwen4: ngram_size {} not supported (3)", c.ngram_size);
        ensure!(c.indexer_budget.is_multiple_of(c.indexer_compress_ratio), "qwen4: indexer budget not a multiple of the ratio");
        for t in &c.layer_types {
            ensure!(matches!(t.as_str(), "linear_attention" | "full_attention" | "indexed_attention"), "qwen4: layer type {t}");
        }
        Ok(c)
    }

    pub fn eos(&self) -> u32 {
        match &self.eos_token_id {
            serde_json::Value::Array(a) => a.first().and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            v => v.as_u64().unwrap_or(0) as u32,
        }
    }

    pub fn is_attn(&self, l: usize) -> bool {
        self.layer_types[l] != "linear_attention"
    }

    pub fn ple_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    /// RoPE inverse frequencies of the rotated channels (`head_dim * partial / 2`), as
    /// `transformers` computes them in f32.
    pub fn inv_freq(&self) -> Vec<f32> {
        let dim = (self.head_dim as f64 * self.rope_parameters.partial_rotary_factor) as usize;
        let base = self.rope_parameters.rope_theta as f32;
        (0..dim / 2).map(|i| 1.0 / base.powf((2 * i) as f32 / dim as f32)).collect()
    }
}

/// Round to bf16 (nearest even) and back.
#[inline]
pub fn bf(x: f32) -> f32 {
    let b = x.to_bits();
    if x.is_nan() {
        return x;
    }
    f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

#[inline]
fn b2f(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// A BF16 tensor viewed as u16 (mapped in place when aligned).
pub struct W {
    t: RawTensor,
    owned: Option<Vec<u16>>,
    /// Kept coded in its `.amaf` (see `new_rows`): rows are decoded on access.
    coded: Option<Codebook>,
    pub shape: Vec<usize>,
}

impl W {
    fn new(t: RawTensor) -> Result<Self> {
        ensure!(t.dtype == "BF16", "expected BF16, got {}", t.dtype);
        let aligned = match &t.bytes {
            Bytes::Mapped(f, i) => (f.data(&f.tensors[*i]).as_ptr() as usize).is_multiple_of(2),
            _ => false,
        };
        let owned = if aligned { None } else { Some(t.bf16()?) };
        Ok(Self { shape: t.shape.clone(), t, owned, coded: None })
    }

    /// A 2D table read by rows (`row`): from an `.amaf` it stays coded and each row is
    /// decoded from its blocks, so a 40 GB n-gram table never has to fit in RAM.
    pub(crate) fn new_rows(t: RawTensor) -> Result<Self> {
        ensure!(t.shape.len() == 2, "expected a 2D table");
        if let Bytes::Amaf(f, i) = &t.bytes
            && let Some(v) = f.bf16_view(&f.manifest.tensors[*i])?
        {
            let cb = Codebook::from_lengths(v.lengths)?;
            return Ok(Self { shape: t.shape.clone(), t, owned: None, coded: Some(cb) });
        }
        Self::new(t)
    }

    /// Row `r` of a 2D table.
    pub fn row(&self, r: usize) -> Result<Cow<'_, [u16]>> {
        let d = self.shape[1];
        if self.coded.is_some() {
            let mut out = vec![0u16; d];
            self.row_into(r, &mut out)?;
            return Ok(Cow::Owned(out));
        }
        Ok(Cow::Borrowed(&self.data()[r * d..(r + 1) * d]))
    }

    fn row_into(&self, r: usize, out: &mut [u16]) -> Result<()> {
        let d = self.shape[1];
        debug_assert_eq!(out.len(), d);
        if let (Some(cb), Bytes::Amaf(f, i)) = (&self.coded, &self.t.bytes) {
            let v = f.bf16_view(&f.manifest.tensors[*i])?.context("not BF16-coded")?;
            decode_bf16_range(&v, cb, (r * d) as u64, out)?;
        } else {
            out.copy_from_slice(&self.data()[r * d..(r + 1) * d]);
        }
        Ok(())
    }

    pub fn data(&self) -> &[u16] {
        if let Some(v) = &self.owned {
            return v;
        }
        match &self.t.bytes {
            Bytes::Mapped(f, i) => bytemuck::cast_slice(f.data(&f.tensors[*i])),
            _ => unreachable!(),
        }
    }

    pub fn raw(&self) -> &RawTensor {
        &self.t
    }
}

/// `bf16(w @ x)` for `w` = rows `[n, k]` (f32 accumulation).
fn mv(w: &[u16], k: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(w.len() % k, 0);
    debug_assert_eq!(x.len(), k);
    w.par_chunks(k).with_min_len(64).map(|r| bf(r.iter().zip(x).map(|(&a, &b)| b2f(a) * b).sum::<f32>())).collect()
}

/// Zero-centered RMSNorm `bf16(norm(x) * (1 + w))` over groups of `g` channels.
fn norm1p(x: &[f32], w: &[f32], g: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (o, (xs, ws)) in out.chunks_mut(g).zip(x.chunks(g).zip(w.chunks(g).cycle())) {
        let inv = 1.0 / (xs.iter().map(|v| v * v).sum::<f32>() / g as f32 + eps).sqrt();
        for ((o, &v), &wv) in o.iter_mut().zip(xs).zip(ws) {
            *o = bf(v * inv * (1.0 + wv));
        }
    }
    out
}

struct Hc {
    norm: Vec<f32>,
    down: W,
    up: W,
    inject: Option<W>,
}

struct Delta {
    in_qkv: W,
    in_z: W,
    in_b: W,
    in_a: W,
    out: W,
    conv_w: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
}

struct Attn {
    q: W,
    k: W,
    v: W,
    o: W,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_qk: W,
    idx_qn: Vec<f32>,
    idx_kn: Vec<f32>,
}

enum Mixer {
    Delta(Delta),
    Attn(Attn),
}

pub struct Moe {
    pub router: W,
    /// `[E, 2I, H]`: gate rows then up rows of each expert.
    pub gate_up: W,
    /// `[E, H, I]`.
    pub down: W,
    pub sh_gate: W,
    pub sh_up: W,
    pub sh_down: W,
    pub sh_gate_w: W,
}

pub struct Ple {
    pub table: Vec<W>,
    /// Rows per table shard (all equal).
    pub shard_rows: usize,
    pub multipliers: Vec<i64>,
    pub vocab: Vec<i64>,
    pub offsets: Vec<i64>,
    pub key_proj: W,
    pub value_proj: W,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv_w: Vec<f32>,
}

impl Ple {
    /// Table row ids (one per n-gram head) of the token `tok` after context `ctx`
    /// (`ctx[1]` = previous token), EOS-reset as `_shift_right_ignore_eos`.
    pub fn ids(&self, ctx: [u32; 2], tok: u32, eos: u32, heads_per_ngram: usize) -> Vec<usize> {
        (0..2 * heads_per_ngram).map(self.row_id(ctx, tok, eos, heads_per_ngram)).collect()
    }

    fn row_id(&self, ctx: [u32; 2], tok: u32, eos: u32, heads_per_ngram: usize) -> impl Fn(usize) -> usize + '_ {
        let s1 = ctx[1] as i64;
        let s2 = if ctx[1] == eos { eos as i64 } else { ctx[0] as i64 };
        let m = &self.multipliers;
        let x2 = (tok as i64).wrapping_mul(m[0]) ^ s1.wrapping_mul(m[1]);
        let x3 = x2 ^ s2.wrapping_mul(m[2]);
        move |h| {
            let x = if h < heads_per_ngram { x2 } else { x3 };
            (x.rem_euclid(self.vocab[h]) + self.offsets[h]) as usize
        }
    }

    /// Gather the token directly into its final buffer, decoding coded rows in place.
    #[cfg(any(feature = "cuda", feature = "gpu", test))]
    pub(crate) fn fill_rows(&self, ctx: [u32; 2], tok: u32, eos: u32, hpn: usize, out: &mut [u16]) -> Result<()> {
        let width = self.table[0].shape[1];
        ensure!(width > 0 && out.len() == width * 2 * hpn, "unexpected PLE row dimensions");
        let id = self.row_id(ctx, tok, eos, hpn);
        out.par_chunks_mut(width).enumerate().try_for_each(|(h, dst)| {
            let r = id(h);
            self.table[r / self.shard_rows].row_into(r % self.shard_rows, dst)
        })
    }

    pub fn row(&self, r: usize) -> Result<Cow<'_, [u16]>> {
        self.table[r / self.shard_rows].row(r % self.shard_rows)
    }
}

struct Layer {
    mixer: Mixer,
    moe: Moe,
    ple: Option<Ple>,
    attn_hc: Hc,
    mlp_hc: Hc,
}

pub struct Model {
    pub cfg: Config,
    embed: W,
    lm_head: W,
    layers: Vec<Layer>,
    mixer: Hc,
    inv_freq: Vec<f32>,
    eps: f32,
}

enum LayerState {
    Delta { conv: Vec<Vec<f32>>, s: Vec<f32> },
    Attn { k: Vec<Vec<f32>>, v: Vec<Vec<f32>>, tail: Vec<(Vec<f32>, usize)>, groups: Vec<Vec<f32>> },
}

pub struct Cache {
    layers: Vec<LayerState>,
    /// Per PLE layer (as transformers' per-layer conv state): the last normed conv inputs.
    ple_conv: Vec<Vec<Vec<f32>>>,
    ctx: [u32; 2],
    pub pos: usize,
}

fn take(w: &mut HashMap<String, RawTensor>, name: &str) -> Result<W> {
    W::new(w.remove(name).with_context(|| format!("missing tensor {name}"))?)
}

fn take_f32(w: &mut HashMap<String, RawTensor>, name: &str) -> Result<Vec<f32>> {
    w.remove(name).with_context(|| format!("missing tensor {name}"))?.f32()
}

fn take_i64(w: &mut HashMap<String, RawTensor>, name: &str) -> Result<Vec<i64>> {
    let t = w.remove(name).with_context(|| format!("missing tensor {name}"))?;
    ensure!(t.dtype == "I64", "{name}: expected I64");
    Ok(t.data()?.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b)).collect())
}

fn hc(w: &mut HashMap<String, RawTensor>, p: &str, combine: bool) -> Result<Hc> {
    Ok(Hc {
        norm: take_f32(w, &format!("{p}.hc_norm.weight"))?,
        down: take(w, &format!("{p}.input_mix_weight_down.weight"))?,
        up: take(w, &format!("{p}.input_mix_weight_up.weight"))?,
        inject: if combine { Some(take(w, &format!("{p}.block_inject_weight.weight"))?) } else { None },
    })
}

/// The n-gram table shards of a PLE layer, in order.
pub fn ple_shards(w: &mut HashMap<String, RawTensor>, p: &str) -> Result<Vec<W>> {
    let mut v = Vec::new();
    loop {
        let name = format!("{p}.ple_embedding.ngram_embedding.shard_{}.weight", v.len());
        match w.remove(&name) {
            Some(t) => v.push(W::new_rows(t)?),
            None => break,
        }
    }
    if v.is_empty() {
        let name = format!("{p}.ple_embedding.ngram_embedding.weight");
        v.push(W::new_rows(w.remove(&name).with_context(|| format!("missing {name}"))?)?);
    }
    ensure!(v.iter().all(|s| s.shape == v[0].shape), "{p}: unequal n-gram table shards");
    Ok(v)
}

pub fn load_moe(w: &mut HashMap<String, RawTensor>, p: &str) -> Result<Moe> {
    Ok(Moe {
        router: take(w, &format!("{p}.gate.weight"))?,
        gate_up: take(w, &format!("{p}.experts.gate_up_proj"))?,
        down: take(w, &format!("{p}.experts.down_proj"))?,
        sh_gate: take(w, &format!("{p}.shared_expert.gate_proj.weight"))?,
        sh_up: take(w, &format!("{p}.shared_expert.up_proj.weight"))?,
        sh_down: take(w, &format!("{p}.shared_expert.down_proj.weight"))?,
        sh_gate_w: take(w, &format!("{p}.shared_expert_gate.weight"))?,
    })
}

pub fn load_ple(w: &mut HashMap<String, RawTensor>, p: &str) -> Result<Ple> {
    let table = ple_shards(w, p)?;
    Ok(Ple {
        shard_rows: table[0].shape[0],
        table,
        multipliers: take_i64(w, &format!("{p}.ple_embedding.layer_multipliers"))?,
        vocab: take_i64(w, &format!("{p}.ple_embedding.ngram_heads_vocab_sizes"))?,
        offsets: take_i64(w, &format!("{p}.ple_embedding.ngram_heads_offsets"))?,
        key_proj: take(w, &format!("{p}.key_proj.weight"))?,
        value_proj: take(w, &format!("{p}.value_proj.weight"))?,
        norm_key: take_f32(w, &format!("{p}.norm_key.weight"))?,
        norm_query: take_f32(w, &format!("{p}.norm_query.weight"))?,
        norm_conv: take_f32(w, &format!("{p}.norm_conv.weight"))?,
        conv_w: take_f32(w, &format!("{p}.conv1d.weight"))?,
    })
}

impl Model {
    /// Tensor names as in the checkpoint (`model.language_model.*`, `lm_head.weight`).
    pub fn new(cfg: Config, mut w: HashMap<String, RawTensor>) -> Result<Self> {
        let p = "model.language_model";
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let l = format!("{p}.layers.{i}");
            let mixer = if cfg.is_attn(i) {
                let a = format!("{l}.self_attn");
                Mixer::Attn(Attn {
                    q: take(&mut w, &format!("{a}.q_proj.weight"))?,
                    k: take(&mut w, &format!("{a}.k_proj.weight"))?,
                    v: take(&mut w, &format!("{a}.v_proj.weight"))?,
                    o: take(&mut w, &format!("{a}.o_proj.weight"))?,
                    q_norm: take_f32(&mut w, &format!("{a}.q_norm.weight"))?,
                    k_norm: take_f32(&mut w, &format!("{a}.k_norm.weight"))?,
                    idx_qk: take(&mut w, &format!("{a}.indexer.index_qk_proj.weight"))?,
                    idx_qn: take_f32(&mut w, &format!("{a}.indexer.q_layernorm.weight"))?,
                    idx_kn: take_f32(&mut w, &format!("{a}.indexer.k_layernorm.weight"))?,
                })
            } else {
                let a = format!("{l}.linear_attn");
                Mixer::Delta(Delta {
                    in_qkv: take(&mut w, &format!("{a}.in_proj_qkv.weight"))?,
                    in_z: take(&mut w, &format!("{a}.in_proj_z.weight"))?,
                    in_b: take(&mut w, &format!("{a}.in_proj_b.weight"))?,
                    in_a: take(&mut w, &format!("{a}.in_proj_a.weight"))?,
                    out: take(&mut w, &format!("{a}.out_proj.weight"))?,
                    conv_w: take_f32(&mut w, &format!("{a}.conv1d.weight"))?,
                    a_log: take_f32(&mut w, &format!("{a}.A_log"))?,
                    dt_bias: take_f32(&mut w, &format!("{a}.dt_bias"))?,
                    norm_w: take_f32(&mut w, &format!("{a}.norm.weight"))?,
                })
            };
            let ple = if cfg.ple_layer_ids.contains(&(i + 1)) { Some(load_ple(&mut w, &format!("{l}.ple"))?) } else { None };
            layers.push(Layer {
                mixer,
                moe: load_moe(&mut w, &format!("{l}.mlp"))?,
                ple,
                attn_hc: hc(&mut w, &format!("{l}.attn_hyper_connection"), true)?,
                mlp_hc: hc(&mut w, &format!("{l}.mlp_hyper_connection"), true)?,
            });
        }
        Ok(Self {
            embed: take(&mut w, &format!("{p}.embed_tokens.weight"))?,
            lm_head: take(&mut w, "lm_head.weight")?,
            mixer: hc(&mut w, &format!("{p}.hyper_connection_mixer"), false)?,
            layers,
            inv_freq: cfg.inv_freq(),
            eps: cfg.rms_norm_eps as f32,
            cfg,
        })
    }

    pub fn new_cache(&self) -> Cache {
        let c = &self.cfg;
        let conv_dim = 2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim;
        let layers = (0..c.num_hidden_layers)
            .map(|l| {
                if c.is_attn(l) {
                    LayerState::Attn { k: Vec::new(), v: Vec::new(), tail: Vec::new(), groups: Vec::new() }
                } else {
                    LayerState::Delta {
                        conv: vec![vec![0.0; conv_dim]; c.linear_conv_kernel_dim - 1],
                        s: vec![0.0; c.linear_num_value_heads * c.linear_key_head_dim * c.linear_value_head_dim],
                    }
                }
            })
            .collect();
        let hh = c.hidden_size * c.hc_count;
        let eos = c.eos();
        let n_ple = self.layers.iter().filter(|l| l.ple.is_some()).count();
        let ple_conv = vec![vec![vec![0.0; hh]; (c.ple_conv_kernel_size - 1) * c.ngram_size]; n_ple];
        Cache { layers, ple_conv, ctx: [eos, eos], pos: 0 }
    }

    /// Feed one token; returns its next-token logits (bf16 values as f32).
    pub fn step(&self, tok: u32, cache: &mut Cache) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (h, nh) = (c.hidden_size, c.hc_count);
        ensure!((tok as usize) < c.vocab_size, "token {tok} out of range");
        let e = &self.embed.data()[tok as usize * h..(tok as usize + 1) * h];
        let mut hs: Vec<f32> = (0..nh).flat_map(|_| e.iter().map(|&b| b2f(b))).collect();
        let pos = cache.pos;
        let mut pi = 0;
        for (layer, st) in self.layers.iter().zip(cache.layers.iter_mut()) {
            if let Some(p) = &layer.ple {
                let o = self.ple(p, &hs, tok, cache.ctx, &mut cache.ple_conv[pi])?;
                pi += 1;
                hs.iter_mut().zip(&o).for_each(|(a, b)| *a = bf(*a + b));
            }
            let (x, inj) = self.hc(&layer.attn_hc, &hs);
            let y = match (&layer.mixer, st) {
                (Mixer::Delta(d), LayerState::Delta { conv, s }) => self.delta(d, &x, conv, s),
                (Mixer::Attn(a), LayerState::Attn { k, v, tail, groups }) => self.attn(a, &x, pos, k, v, tail, groups),
                _ => bail!("cache layout"),
            };
            inject(&mut hs, &y, &inj.unwrap());
            let (x, inj) = self.hc(&layer.mlp_hc, &hs);
            let y = self.moe(&layer.moe, &x);
            inject(&mut hs, &y, &inj.unwrap());
        }
        cache.ctx = [cache.ctx[1], tok];
        cache.pos += 1;
        let (x, _) = self.hc(&self.mixer, &hs);
        Ok(mv(self.lm_head.data(), h, &x))
    }

    /// Hyper-connection input mix: (block input, injection weights per stream).
    fn hc(&self, w: &Hc, hs: &[f32]) -> (Vec<f32>, Option<Vec<f32>>) {
        let (h, n) = (self.cfg.hidden_size, self.cfg.hc_count);
        let xn = norm1p(hs, &w.norm, h, self.eps);
        let d: Vec<f32> = mv(w.down.data(), n * h, &xn).into_iter().map(|v| bf(silu(bf(v / n as f32)))).collect();
        let u: Vec<f32> = mv(w.up.data(), d.len(), &d).into_iter().map(|v| bf(sigmoid(v))).collect();
        let x = (0..h).map(|i| bf((0..n).map(|s| bf(u[s * h + i] * xn[s * h + i])).sum::<f32>() / n as f32)).collect();
        let inj = w.inject.as_ref().map(|wi| mv(wi.data(), n * h, &xn).into_iter().map(|v| bf(2.0 * bf(sigmoid(bf(v / n as f32))))).collect());
        (x, inj)
    }

    fn ple(&self, p: &Ple, hs: &[f32], tok: u32, ctx: [u32; 2], conv: &mut Vec<Vec<f32>>) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (h, n) = (c.hidden_size, c.hc_count);
        let emb: Vec<f32> = p
            .ids(ctx, tok, c.eos(), c.heads_per_ngram)
            .iter()
            .map(|&r| p.row(r))
            .collect::<Result<Vec<_>>>()?
            .iter()
            .flat_map(|r| r.iter().map(|&b| b2f(b)))
            .collect();
        let key = norm1p(&mv(p.key_proj.data(), emb.len(), &emb), &p.norm_key, h, self.eps);
        let val = mv(p.value_proj.data(), emb.len(), &emb);
        let q = norm1p(hs, &p.norm_query, h, self.eps);
        let mut gv = vec![0.0; n * h];
        for s in 0..n {
            let dot: f32 = (0..h).map(|i| bf(key[s * h + i] * q[s * h + i])).sum();
            let g = bf(bf(dot) / (h as f32).sqrt());
            let r = bf(bf(g.abs().max(bf(1e-6))).sqrt());
            let g = if g > 0.0 {
                r
            } else if g < 0.0 {
                -r
            } else {
                0.0
            };
            let sg = bf(sigmoid(g));
            for i in 0..h {
                gv[s * h + i] = bf(sg * val[i]);
            }
        }
        let normed = norm1p(&gv, &p.norm_conv, h, self.eps);
        // Depthwise causal conv, dilation = ngram_size, over [9 previous normed, current].
        let (kw, dil) = (c.ple_conv_kernel_size, c.ngram_size);
        let out: Vec<f32> = (0..n * h)
            .map(|ch| {
                let mut acc = 0.0f32;
                for j in 0..kw {
                    let back = (kw - 1 - j) * dil; // taps t-9, t-6, t-3, t
                    let x = if back == 0 { normed[ch] } else { conv[conv.len() - back][ch] };
                    acc += p.conv_w[ch * kw + j] * x;
                }
                bf(gv[ch] + bf(silu(bf(acc))))
            })
            .collect();
        conv.remove(0);
        conv.push(normed);
        Ok(out)
    }

    fn delta(&self, d: &Delta, x: &[f32], conv: &mut Vec<Vec<f32>>, s: &mut [f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (nk, nv, dk, dv, kw) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim, c.linear_conv_kernel_dim);
        let h = c.hidden_size;
        let qkv = mv(d.in_qkv.data(), h, x);
        let z = mv(d.in_z.data(), h, x);
        let b = mv(d.in_b.data(), h, x);
        let a = mv(d.in_a.data(), h, x);
        let cd = qkv.len();
        let mixed: Vec<f32> = (0..cd)
            .map(|ch| {
                let mut acc = d.conv_w[ch * kw + kw - 1] * qkv[ch];
                for j in 0..kw - 1 {
                    acc += d.conv_w[ch * kw + j] * conv[j][ch];
                }
                bf(silu(bf(acc)))
            })
            .collect();
        conv.remove(0);
        conv.push(qkv);
        let kd = nk * dk;
        let rep = nv / nk;
        let l2 = |v: &[f32]| -> Vec<f32> {
            let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            v.iter().map(|x| x * inv).collect()
        };
        let mut core = vec![0.0f32; nv * dv];
        for hv in 0..nv {
            let hk = hv / rep;
            let q: Vec<f32> = l2(&mixed[hk * dk..(hk + 1) * dk]).iter().map(|v| v / (dk as f32).sqrt()).collect();
            let k = l2(&mixed[kd + hk * dk..kd + (hk + 1) * dk]);
            let v = &mixed[2 * kd + hv * dv..2 * kd + (hv + 1) * dv];
            let beta = bf(sigmoid(b[hv]));
            let sp = {
                let t = a[hv] + d.dt_bias[hv];
                t.max(0.0) + (-t.abs()).exp().ln_1p()
            };
            let g = -d.a_log[hv].exp() * sp;
            let decay = g.exp();
            let st = &mut s[hv * dk * dv..(hv + 1) * dk * dv];
            st.iter_mut().for_each(|x| *x *= decay);
            let mut kv = vec![0.0f32; dv];
            for i in 0..dk {
                for j in 0..dv {
                    kv[j] += st[i * dv + j] * k[i];
                }
            }
            let delta: Vec<f32> = (0..dv).map(|j| (v[j] - kv[j]) * beta).collect();
            for i in 0..dk {
                for j in 0..dv {
                    st[i * dv + j] += k[i] * delta[j];
                }
            }
            for j in 0..dv {
                core[hv * dv + j] = bf((0..dk).map(|i| st[i * dv + j] * q[i]).sum());
            }
        }
        // Gated RMSNorm per head: bf16(w * bf16(norm(o))) * gate(z).
        let gate: fn(f32) -> f32 = if c.output_gate_type.as_deref() == Some("sigmoid") { sigmoid } else { silu };
        let mut y = vec![0.0f32; nv * dv];
        for hv in 0..nv {
            let o = &core[hv * dv..(hv + 1) * dv];
            let inv = 1.0 / (o.iter().map(|v| v * v).sum::<f32>() / dv as f32 + self.eps).sqrt();
            for j in 0..dv {
                y[hv * dv + j] = bf(bf(d.norm_w[j] * bf(o[j] * inv)) * gate(z[hv * dv + j]));
            }
        }
        mv(d.out.data(), nv * dv, &y)
    }

    /// RoPE (rotate-half) on the first `2 * inv_freq.len()` channels of `x`, bf16 ops.
    fn rope(&self, x: &mut [f32], pos: usize) {
        let r = self.inv_freq.len();
        for i in 0..r {
            let f = pos as f32 * self.inv_freq[i];
            let (cs, sn) = (bf(f.cos()), bf(f.sin()));
            let (a, b) = (x[i], x[i + r]);
            x[i] = bf(bf(a * cs) + bf(-b * sn));
            x[i + r] = bf(bf(b * cs) + bf(a * sn));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn(
        &self,
        w: &Attn,
        x: &[f32],
        pos: usize,
        kc: &mut Vec<Vec<f32>>,
        vc: &mut Vec<Vec<f32>>,
        tail: &mut Vec<(Vec<f32>, usize)>,
        groups: &mut Vec<Vec<f32>>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let (h, nh, nkv, hd) = (c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let qg = mv(w.q.data(), h, x);
        let mut q = vec![0.0f32; nh * hd];
        let mut gate = vec![0.0f32; nh * hd];
        for i in 0..nh {
            let qi = norm1p(&qg[i * 2 * hd..i * 2 * hd + hd], &w.q_norm, hd, self.eps);
            q[i * hd..(i + 1) * hd].copy_from_slice(&qi);
            self.rope(&mut q[i * hd..(i + 1) * hd], pos);
            gate[i * hd..(i + 1) * hd].copy_from_slice(&qg[i * 2 * hd + hd..(i + 1) * 2 * hd]);
        }
        let mut k = norm1p(&mv(w.k.data(), h, x), &w.k_norm, hd, self.eps);
        for i in 0..nkv {
            self.rope(&mut k[i * hd..(i + 1) * hd], pos);
        }
        kc.push(k);
        vc.push(mv(w.v.data(), h, x));

        // QSA indexer: score complete groups of `ratio` keys, keep the top `budget / ratio`.
        let (ni, di, ratio) = (c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio);
        let qk = mv(w.idx_qk.data(), h, x);
        let mut iq = vec![0.0f32; ni * di];
        for i in 0..ni {
            let v = norm1p(&qk[i * di..(i + 1) * di], &w.idx_qn, di, self.eps);
            iq[i * di..(i + 1) * di].copy_from_slice(&v);
            self.rope(&mut iq[i * di..(i + 1) * di], pos);
        }
        tail.push((qk[ni * di..(ni + 1) * di].to_vec(), pos));
        if tail.len() == ratio {
            let mean: Vec<f32> = (0..di).map(|j| bf(tail.iter().map(|t| t.0[j]).sum::<f32>() / ratio as f32)).collect();
            let mut g = norm1p(&mean, &w.idx_kn, di, self.eps);
            self.rope(&mut g, tail[0].1);
            groups.push(g);
            tail.clear();
        }
        let ng = groups.len();
        let budget = c.indexer_budget / ratio;
        let mut sel: Vec<usize> = (0..ng).collect();
        if ng > budget {
            let scale = (di as f32).sqrt();
            let scores: Vec<f32> = groups
                .iter()
                .map(|g| (0..ni).map(|i| iq[i * di..(i + 1) * di].iter().zip(g).map(|(a, b)| a * b).sum::<f32>().max(0.0)).sum::<f32>() / scale)
                .collect();
            sel.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            sel.truncate(budget);
            sel.sort();
        }
        let mut toks: Vec<usize> = sel.iter().flat_map(|&g| g * ratio..(g + 1) * ratio).collect();
        toks.extend(ng * ratio..=pos);

        // Attention over the selected tokens (eager: bf16 scores, f32 softmax).
        let scaling = 1.0 / (hd as f32).sqrt();
        let rep = nh / nkv;
        let mut out = vec![0.0f32; nh * hd];
        for i in 0..nh {
            let kv = i / rep;
            let qi = &q[i * hd..(i + 1) * hd];
            let sc: Vec<f32> = toks.iter().map(|&t| bf(bf(qi.iter().zip(&kc[t][kv * hd..(kv + 1) * hd]).map(|(a, b)| a * b).sum()) * scaling)).collect();
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            let p: Vec<f32> = e.iter().map(|v| bf(v / sum)).collect();
            for j in 0..hd {
                let o: f32 = toks.iter().zip(&p).map(|(&t, &pp)| pp * vc[t][kv * hd + j]).sum();
                out[i * hd + j] = bf(bf(o) * bf(sigmoid(gate[i * hd + j])));
            }
        }
        mv(w.o.data(), nh * hd, &out)
    }

    pub fn moe(&self, m: &Moe, x: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (h, inter, ne) = (c.hidden_size, c.moe_intermediate_size, c.num_experts);
        let logits = mv(m.router.data(), h, x);
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
        let sum: f32 = e.iter().sum();
        let p: Vec<f32> = e.iter().map(|v| v / sum).collect();
        let mut top: Vec<usize> = (0..ne).collect();
        top.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
        top.truncate(c.num_experts_per_tok);
        let tsum: f32 = top.iter().map(|&i| p[i]).sum();
        let mut acc = vec![0.0f32; h];
        let mut sorted = top.clone();
        sorted.sort();
        for &ex in &sorted {
            let wt = bf(if c.norm_topk_prob { p[ex] / tsum } else { p[ex] });
            let gu = mv(&m.gate_up.data()[ex * 2 * inter * h..(ex + 1) * 2 * inter * h], h, x);
            let act: Vec<f32> = (0..inter).map(|i| bf(bf(silu(gu[i])) * gu[inter + i])).collect();
            let y = mv(&m.down.data()[ex * h * inter..(ex + 1) * h * inter], inter, &act);
            acc.iter_mut().zip(&y).for_each(|(a, &v)| *a = bf(*a + bf(v * wt)));
        }
        let si = c.shared_expert_intermediate_size;
        let g = mv(m.sh_gate.data(), h, x);
        let u = mv(m.sh_up.data(), h, x);
        let act: Vec<f32> = (0..si).map(|i| bf(bf(silu(g[i])) * u[i])).collect();
        let sh = mv(m.sh_down.data(), si, &act);
        let sg = bf(sigmoid(mv(m.sh_gate_w.data(), h, x)[0]));
        acc.iter().zip(&sh).map(|(&a, &s)| bf(a + bf(sg * s))).collect()
    }
}

/// `hs[s] += out * inj[s]` per stream (bf16).
fn inject(hs: &mut [f32], out: &[f32], inj: &[f32]) {
    let h = out.len();
    for (s, &w) in inj.iter().enumerate() {
        for i in 0..h {
            hs[s * h + i] = bf(hs[s * h + i] + bf(out[i] * w));
        }
    }
}

#[cfg(test)]
mod ple_tests {
    use super::*;

    #[test]
    fn gather_matches_individual_rows_across_shards_and_eos() {
        let shard = |start: u16| {
            let data: Vec<u16> = (start..start + 24).collect();
            W::new_rows(RawTensor { dtype: "BF16".into(), shape: vec![8, 3], bytes: Bytes::Owned(bytemuck::cast_slice(&data).to_vec()), file: None }).unwrap()
        };
        let p = Ple {
            table: vec![shard(0), shard(24)],
            shard_rows: 8,
            multipliers: vec![7, 11, 13],
            vocab: vec![4; 4],
            offsets: vec![0, 4, 8, 12],
            key_proj: shard(0),
            value_proj: shard(0),
            norm_key: vec![],
            norm_query: vec![],
            norm_conv: vec![],
            conv_w: vec![],
        };
        let mut out = [0; 12];
        for ctx in [[1, 2], [2, 9], [9, 9]] {
            p.fill_rows(ctx, 23, 9, 2, &mut out).unwrap();
            let expected: Vec<_> = p.ids(ctx, 23, 9, 2).into_iter().flat_map(|r| p.row(r).unwrap().into_owned()).collect();
            assert_eq!(out.as_slice(), expected);
        }
    }
}
