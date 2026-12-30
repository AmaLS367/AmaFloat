//! Dory 2.0 (`dory2`): a looped hybrid of Gated DeltaProduct (GDP), full attention and
//! ReLU² MLP blocks, each its own residual layer. The input layers run once, the recurrent
//! layers `loops` times (shared weights, own caches per pass), the output layers once.
//! From the recurrent block on, every layer is modulated by its pass: the norm's scale and
//! shift, a low-rank adapter on the block input and a gate on the block output. All of these
//! depend on the pass alone, so they are computed once at load time (`Cond`).
//!
//! This is the f32 reference; `fast_dory` is the CUDA runtime. Follows llama.cpp's `dory2.cpp`.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::VarBuilder;
use serde::Deserialize;

use crate::loader::RawTensor;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    #[serde(rename = "linear_attention")]
    Gdp,
    #[serde(rename = "full_attention")]
    Attn,
    Mlp,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub hidden_act: String,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_householder: usize,
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    /// Passes over the recurrent layers (1 ..= `loop_conditioning_max_loops`; `AMAF_LOOPS`).
    pub n_recurrent_loops: usize,
    pub loop_conditioning_hidden_size: usize,
    pub loop_conditioning_max_loops: usize,
    pub loop_adapter_rank: usize,
    pub loop_input_mixing: bool,
    pub layer_types: Vec<Kind>,
}

impl Config {
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let mut c: Self = serde_json::from_slice(&std::fs::read(path)?).context("parse config")?;
        if let Ok(v) = std::env::var("AMAF_LOOPS") {
            c.n_recurrent_loops = v.parse().context("AMAF_LOOPS")?;
        }
        let n = c.num_hidden_layers;
        ensure!(c.layer_types.len() == n, "{} layer_types for {n} layers", c.layer_types.len());
        ensure!(c.n_input_layers + c.n_recurrent_layers + c.n_output_layers == n, "input + recurrent + output layers != {n}");
        ensure!(c.n_input_layers > 0 && c.n_recurrent_layers > 0, "dory2 without input or recurrent layers");
        ensure!(
            (1..=c.loop_conditioning_max_loops).contains(&c.n_recurrent_loops),
            "{} loops: this model takes 1 to {}",
            c.n_recurrent_loops,
            c.loop_conditioning_max_loops
        );
        ensure!(c.hidden_act == "relu2" && c.loop_input_mixing && c.loop_adapter_rank > 0, "only relu2 with input mixing and loop adapters is supported");
        ensure!(c.linear_num_value_heads.is_multiple_of(c.linear_num_key_heads), "value heads not a multiple of key heads");
        ensure!(c.linear_num_value_heads * c.linear_value_head_dim == c.hidden_size, "GDP width != hidden size");
        ensure!(c.loop_conditioning_hidden_size.is_multiple_of(2) && c.linear_num_householder > 0, "unsupported loop conditioning or GDP shape");
        Ok(c)
    }

    /// The layers in execution order with the pass that conditions them (input layers: none).
    pub fn plan(&self) -> Vec<(usize, Option<usize>)> {
        let (a, b, l) = (self.n_input_layers, self.n_input_layers + self.n_recurrent_layers, self.n_recurrent_loops);
        let mut v: Vec<_> = (0..a).map(|i| (i, None)).collect();
        v.extend((0..l).flat_map(|k| (a..b).map(move |i| (i, Some(k)))));
        v.extend((b..self.num_hidden_layers).map(|i| (i, Some(l - 1))));
        v
    }

    /// GDP convolution channels: `[v (m) | k (m) | q]`.
    pub fn conv_dim(&self) -> usize {
        let m = self.linear_num_householder;
        m * self.hidden_size + (m + 1) * self.linear_num_key_heads * self.linear_key_head_dim
    }
}

/// `y = W x + b` on the host (the conditioning heads: small, run once per pass).
fn affine(w: &HashMap<String, RawTensor>, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let get = |n: String| w.get(&n).with_context(|| format!("missing tensor {n}"))?.f32();
    let (m, b) = (get(format!("{name}.weight"))?, get(format!("{name}.bias"))?);
    ensure!(m.len() == b.len() * x.len(), "{name}: shape");
    Ok(m.chunks_exact(x.len()).zip(&b).map(|(r, b)| r.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b).collect())
}

/// Modulation of one layer in one pass.
pub struct LayerCond {
    /// `1 + gamma`, `beta`: the normed input becomes `norm(x) * scale + shift`.
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
    /// On the adapter's `rank` channels.
    pub adapter: Vec<f32>,
    /// `1 + gate`, on the block's output.
    pub gate: Vec<f32>,
}

/// Modulation of the seam between two passes.
pub struct SeamCond {
    /// Entry norm scale and shift, and the weight of the input block's output (pass > 0).
    pub entry: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    /// `softplus(base_alpha) * exit gate`: how far the state moves towards the pass's output.
    pub exit: Vec<f32>,
}

/// Everything that depends on the pass alone.
pub struct Cond {
    conds: Vec<Vec<f32>>,
}

impl Cond {
    pub fn new(c: &Config, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let (loops, max) = (c.n_recurrent_loops, c.loop_conditioning_max_loops);
        let half = c.loop_conditioning_hidden_size / 2;
        let budget = loops as f32 / max as f32;
        let conds = (0..loops)
            .map(|k| {
                let mut e = Vec::with_capacity(4 * half);
                for v in [(k + 1) as f32 / loops as f32, budget] {
                    let args: Vec<f32> = (0..half).map(|i| 100.0 * v * (-(100f32.ln()) * i as f32 / half as f32).exp()).collect();
                    e.extend(args.iter().map(|a| a.cos()));
                    e.extend(args.iter().map(|a| a.sin()));
                }
                let h = affine(w, "model.loop_conditioner.mlp.0", &e)?;
                let h: Vec<f32> = h.iter().map(|x| x / (1.0 + (-x).exp())).collect();
                affine(w, "model.loop_conditioner.mlp.2", &h)
            })
            .collect::<Result<_>>()?;
        Ok(Self { conds })
    }

    pub fn layer(&self, w: &HashMap<String, RawTensor>, i: usize, pass: usize) -> Result<LayerCond> {
        let head = |n: &str| affine(w, &format!("model.layers.{i}.loop_conditioning.{n}"), &self.conds[pass]);
        let plus1 = |v: Vec<f32>| v.into_iter().map(|x| 1.0 + x).collect::<Vec<_>>();
        Ok(LayerCond { scale: plus1(head("gamma_head")?), shift: head("beta_head")?, adapter: head("adapter_gate")?, gate: plus1(head("gate_head")?) })
    }

    pub fn seam(&self, w: &HashMap<String, RawTensor>, pass: usize) -> Result<SeamCond> {
        let head = |n: &str| affine(w, &format!("model.loop_seam.{n}"), &self.conds[pass]);
        let one = if pass == 0 { 1.0 } else { 0.0 };
        let alpha = w.get("model.state_update.base_alpha_raw").context("missing tensor model.state_update.base_alpha_raw")?.f32()?;
        let exit = head("exit_gate")?.iter().zip(&alpha).map(|(g, a)| (g + one) * (a.max(0.0) + (-a.abs()).exp().ln_1p())).collect();
        let entry = if pass == 0 { None } else { Some((head("entry_gamma")?.iter().map(|x| 1.0 + x).collect(), head("entry_beta")?, head("input_mix")?)) };
        Ok(SeamCond { entry, exit })
    }
}

/// `x W^T`, x f32 `[t, k]`.
fn mul(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    Ok(x.matmul(&w.to_dtype(DType::F32)?.t()?)?)
}

fn rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    let v = x.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(x.broadcast_div(&(v + eps)?.sqrt()?)?)
}

fn l2norm(x: &Tensor) -> Result<Tensor> {
    let n = x.sqr()?.sum_keepdim(D::Minus1)?;
    Ok(x.broadcast_div(&(n + 1e-6)?.sqrt()?)?)
}

fn softplus(x: &Tensor) -> Result<Tensor> {
    Ok((x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?)?)
}

struct Gdp {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    /// `[conv_dim, kernel]`.
    conv: Tensor,
    neg_a: Tensor,
    dt_bias: Tensor,
    norm: Tensor,
}

struct Attn {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
}

enum Block {
    Gdp(Gdp),
    Attn(Attn),
    Mlp(Tensor, Tensor),
}

/// Cache of one visit of a layer.
#[derive(Default)]
struct Slot {
    kv: Option<(Tensor, Tensor)>,
    /// Last `kernel - 1` convolution inputs and the GDP state `[hv, sk, sv]`.
    gdp: Option<(Tensor, Tensor)>,
}

pub struct Cache {
    slots: Vec<Slot>,
}

struct Layer {
    norm: Tensor,
    block: Block,
    /// Adapter down and up projections.
    adapter: Option<(Tensor, Tensor)>,
}

pub struct Model {
    pub cfg: Config,
    embed: Tensor,
    head: Tensor,
    norm: Tensor,
    layers: Vec<Layer>,
    /// Per visit of `Config::plan`: scale, shift, adapter gate, output gate.
    conds: Vec<Option<[Tensor; 4]>>,
    seams: Vec<(Option<[Tensor; 3]>, Tensor)>,
    entry_norm: Tensor,
    update: (Tensor, Tensor),
}

impl Model {
    /// `w`: the same tensors, for the conditioning heads.
    pub fn new(cfg: Config, vb: VarBuilder, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let dev = vb.device().clone();
        let (h, m) = (cfg.hidden_size, cfg.linear_num_householder);
        let (kd, vd, hv) = (cfg.linear_num_key_heads * cfg.linear_key_head_dim, h, cfg.linear_num_value_heads);
        let f = |vb: &VarBuilder, n: &str, s: &[usize]| -> Result<Tensor> { Ok(vb.clone().set_dtype(DType::F32).get(s, n)?) };
        let t = |v: Vec<f32>| -> Result<Tensor> { Ok(Tensor::new(v, &dev)?) };
        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let l = vb.pp(format!("model.layers.{i}"));
            let x = l.pp("mixer");
            let block = match cfg.layer_types[i] {
                Kind::Mlp => Block::Mlp(x.get((cfg.intermediate_size, h), "up_proj.weight")?, x.get((h, cfg.intermediate_size), "down_proj.weight")?),
                Kind::Attn => {
                    let (nq, nk) = (cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim);
                    Block::Attn(Attn {
                        q: x.get((nq, h), "q_proj.weight")?,
                        k: x.get((nk, h), "k_proj.weight")?,
                        v: x.get((nk, h), "v_proj.weight")?,
                        o: x.get((h, nq), "o_proj.weight")?,
                    })
                }
                Kind::Gdp => Block::Gdp(Gdp {
                    q: x.get((kd, h), "q_proj.weight")?,
                    k: x.get((m * kd, h), "k_proj.weight")?,
                    v: x.get((m * vd, h), "v_proj.weight")?,
                    z: x.get((vd, h), "z_proj.weight")?,
                    a: x.get((hv, h), "a_proj.weight")?,
                    b: x.get((m * hv, h), "b_proj.weight")?,
                    out: x.get((h, vd), "out_proj.weight")?,
                    conv: f(&x, "conv1d.weight", &[cfg.conv_dim(), 1, cfg.linear_conv_kernel_dim])?.squeeze(1)?,
                    neg_a: f(&x, "A_log", &[hv])?.exp()?.neg()?,
                    dt_bias: f(&x, "dt_bias", &[hv])?,
                    norm: f(&x, "norm.weight", &[vd])?,
                }),
            };
            let r = cfg.loop_adapter_rank;
            let adapter = if i >= cfg.n_input_layers {
                let c = l.pp("loop_conditioning");
                Some((c.get((r, h), "down_proj.weight")?, c.get((h, r), "up_proj.weight")?))
            } else {
                None
            };
            layers.push(Layer { norm: f(&l, "norm.weight", &[h])?, block, adapter });
        }
        let cond = Cond::new(&cfg, w)?;
        let mut conds = Vec::new();
        for (i, k) in cfg.plan() {
            conds.push(match k {
                Some(k) => {
                    let c = cond.layer(w, i, k)?;
                    Some([t(c.scale)?, t(c.shift)?, t(c.adapter)?, t(c.gate)?])
                }
                None => None,
            });
        }
        let mut seams = Vec::new();
        for k in 0..cfg.n_recurrent_loops {
            let s = cond.seam(w, k)?;
            let entry = match s.entry {
                Some((a, b, c)) => Some([t(a)?, t(b)?, t(c)?]),
                None => None,
            };
            seams.push((entry, t(s.exit)?));
        }
        let m = vb.pp("model");
        let embed = m.get((cfg.vocab_size, h), "embed_tokens.weight")?;
        Ok(Self {
            head: if cfg.tie_word_embeddings { embed.clone() } else { vb.get((cfg.vocab_size, h), "lm_head.weight")? },
            embed,
            norm: f(&m, "norm_f.weight", &[h])?,
            entry_norm: f(&m, "loop_seam.entry_norm.weight", &[h])?,
            update: (m.get((h, h), "state_update.proj.weight")?, f(&m, "state_update.proj.bias", &[h])?),
            layers,
            conds,
            seams,
            cfg,
        })
    }

    pub fn new_cache(&self) -> Cache {
        Cache { slots: self.conds.iter().map(|_| Slot::default()).collect() }
    }

    fn attention(&self, a: &Attn, x: &Tensor, slot: &mut Slot) -> Result<Tensor> {
        let c = &self.cfg;
        let (t, nh, nkv, hd) = (x.dim(0)?, c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let heads = |y: Tensor, n: usize| -> Result<Tensor> { Ok(y.reshape((t, n, hd))?.transpose(0, 1)?.contiguous()?) };
        let q = heads(mul(x, &a.q)?, nh)?;
        let (mut k, mut v) = (heads(mul(x, &a.k)?, nkv)?, heads(mul(x, &a.v)?, nkv)?);
        if let Some((pk, pv)) = slot.kv.take() {
            k = Tensor::cat(&[&pk, &k], 1)?;
            v = Tensor::cat(&[&pv, &v], 1)?;
        }
        slot.kv = Some((k.clone(), v.clone()));
        let (s, rep) = (k.dim(1)?, nh / nkv);
        let q = q.reshape((nkv, rep * t, hd))?;
        let att = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? * (1.0 / (hd as f64).sqrt()))?;
        let mask: Vec<f32> = (0..rep * t).flat_map(|r| (0..s).map(move |j| if j > s - t + r % t { f32::NEG_INFINITY } else { 0.0 })).collect();
        let att = att.broadcast_add(&Tensor::from_vec(mask, (rep * t, s), x.device())?)?;
        let o = candle_nn::ops::softmax_last_dim(&att)?.matmul(&v)?;
        mul(&o.reshape((nh, t, hd))?.transpose(0, 1)?.contiguous()?.reshape((t, nh * hd))?, &a.o)
    }

    fn gdp(&self, g: &Gdp, x: &Tensor, slot: &mut Slot) -> Result<Tensor> {
        let c = &self.cfg;
        let (t, m, dev) = (x.dim(0)?, c.linear_num_householder, x.device());
        let (hk, sk, hv, sv) = (c.linear_num_key_heads, c.linear_key_head_dim, c.linear_num_value_heads, c.linear_value_head_dim);
        let (kd, vd, rep, k1) = (hk * sk, hv * sv, hv / hk, c.linear_conv_kernel_dim - 1);
        let mixed = Tensor::cat(&[mul(x, &g.v)?, mul(x, &g.k)?, mul(x, &g.q)?], 1)?;
        let (prev, mut s) = match slot.gdp.take() {
            Some(p) => p,
            None => (Tensor::zeros((k1, c.conv_dim()), DType::F32, dev)?, Tensor::zeros((hv, sk, sv), DType::F32, dev)?),
        };
        let buf = Tensor::cat(&[&prev, &mixed], 0)?;
        let mut conv = Tensor::zeros((t, c.conv_dim()), DType::F32, dev)?;
        for j in 0..=k1 {
            conv = (conv + buf.narrow(0, j, t)?.broadcast_mul(&g.conv.narrow(1, j, 1)?.squeeze(1)?)?)?;
        }
        let conv = candle_nn::ops::silu(&conv)?;
        // Value heads share their key head's q and k.
        let keys = |off: usize, n: usize| -> Result<Tensor> {
            let y = l2norm(&conv.narrow(1, off, n * kd)?.reshape((t, n, hk, sk))?)?;
            Ok(y.unsqueeze(3)?.repeat((1, 1, 1, rep, 1))?.reshape((t, n, hv, sk))?)
        };
        let v = conv.narrow(1, 0, m * vd)?.reshape((t, m, hv, sv))?;
        let (k, q) = (keys(m * vd, m)?, (keys(m * (vd + kd), 1)? * (1.0 / (sk as f64).sqrt()))?);
        let decay = softplus(&mul(x, &g.a)?.broadcast_add(&g.dt_bias)?)?.broadcast_mul(&g.neg_a)?.exp()?;
        let beta = candle_nn::ops::sigmoid(&mul(x, &g.b)?)?.reshape((t, m, hv))?;
        let mut outs = Vec::with_capacity(t);
        for i in 0..t {
            // One decay, then m delta-rule writes, then the read.
            s = s.broadcast_mul(&decay.get(i)?.reshape((hv, 1, 1))?)?;
            for j in 0..m {
                let kj = k.get(i)?.get(j)?.unsqueeze(1)?.contiguous()?; // [hv, 1, sk]
                let vj = v.get(i)?.get(j)?.unsqueeze(1)?; // [hv, 1, sv]
                let d = (vj - kj.matmul(&s)?)?.broadcast_mul(&beta.get(i)?.get(j)?.reshape((hv, 1, 1))?)?;
                s = (s + kj.transpose(1, 2)?.contiguous()?.matmul(&d.contiguous()?)?)?;
            }
            outs.push(q.get(i)?.get(0)?.unsqueeze(1)?.contiguous()?.matmul(&s)?.reshape((1, vd))?);
        }
        slot.gdp = Some((buf.narrow(0, t, k1)?.contiguous()?, s));
        let o = (Tensor::cat(&outs, 0)? * candle_nn::ops::silu(&mul(x, &g.z)?)?)?;
        let o = rms(&o.reshape((t, hk, vd / hk))?, c.rms_norm_eps)?.reshape((t, vd))?.broadcast_mul(&g.norm)?;
        mul(&o, &g.out)
    }

    fn layer(&self, i: usize, cond: Option<&[Tensor; 4]>, h: &Tensor, slot: &mut Slot) -> Result<Tensor> {
        let l = &self.layers[i];
        let mut x = rms(h, self.cfg.rms_norm_eps)?.broadcast_mul(&l.norm)?;
        if let (Some([scale, shift, ag, _]), Some((down, up))) = (cond, &l.adapter) {
            x = x.broadcast_mul(scale)?.broadcast_add(shift)?;
            x = (&x + mul(&mul(&x, down)?.broadcast_mul(ag)?, up)?)?;
        }
        let y = match &l.block {
            Block::Gdp(g) => self.gdp(g, &x, slot)?,
            Block::Attn(a) => self.attention(a, &x, slot)?,
            Block::Mlp(up, down) => mul(&mul(&x, up)?.relu()?.sqr()?, down)?,
        };
        Ok(match cond {
            Some([.., gate]) => (h + y.broadcast_mul(gate)?)?,
            None => (h + y)?,
        })
    }

    /// ids `[t]` -> logits f32 `[t, vocab]` of every position, or of the last (`[1, vocab]`).
    pub fn forward(&self, ids: &Tensor, cache: &mut Cache, all: bool) -> Result<Tensor> {
        let (a, nr, loops) = (self.cfg.n_input_layers, self.cfg.n_recurrent_layers, self.cfg.n_recurrent_loops);
        let plan = self.cfg.plan();
        let mut h = self.embed.index_select(ids, 0)?.to_dtype(DType::F32)?;
        let mut run = |h: Tensor, range: std::ops::Range<usize>| -> Result<Tensor> {
            range.into_iter().try_fold(h, |h, j| self.layer(plan[j].0, self.conds[j].as_ref(), &h, &mut cache.slots[j]))
        };
        h = run(h, 0..a)?;
        let input = h.clone();
        for (k, (entry, exit)) in self.seams.iter().enumerate() {
            // h: the loop state between passes.
            let li = (&h + &input)?;
            let mut x = li.clone();
            if let Some([scale, shift, mix]) = entry {
                x = rms(&x, self.cfg.rms_norm_eps)?.broadcast_mul(&self.entry_norm)?.broadcast_mul(scale)?.broadcast_add(shift)?;
                x = (x + input.broadcast_mul(mix)?)?;
            }
            let out = run(x, a + k * nr..a + (k + 1) * nr)?;
            let move_ = candle_nn::ops::sigmoid(&mul(&li, &self.update.0)?.broadcast_add(&self.update.1)?)?.broadcast_mul(exit)?;
            h = (&h + (out - &h)?.mul(&move_)?)?;
        }
        h = run(h, a + loops * nr..plan.len())?;
        if !all {
            h = h.narrow(0, h.dim(0)? - 1, 1)?;
        }
        mul(&rms(&h, self.cfg.rms_norm_eps)?.broadcast_mul(&self.norm)?, &self.head)
    }
}

/// The device a reference model runs on is its tensors'.
pub fn load(cfg: Config, paths: &[std::path::PathBuf], edits: Option<&std::sync::Arc<crate::loader::Edits>>, dev: &Device) -> Result<Model> {
    let w = crate::loader::load_edited(paths, "", edits)?;
    Model::new(cfg, crate::loader::load_with(paths, "", edits, dev)?, &w)
}
