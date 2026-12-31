//! Decoder of the Qwen3-TTS 12 Hz speech tokenizer (`modeling_qwen3_tts_tokenizer_v2.py`):
//! 16 codes per 80 ms frame -> 24 kHz audio. F32, on candle.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{D, Device, Tensor};
use serde_json::Value;

use super::{CODES, Frame};
use crate::loader::{self, RawTensor};

/// Frames decoded at once, and the frames before them decoded again for context.
const CHUNK: usize = 300;
pub const CONTEXT: usize = 25;
/// The convolutions run on this many frames at a time (their buffers take ~10 MB a frame), after
/// `REACH` frames of context: they are causal and see less than that, so the pieces join exactly.
const PIECE: usize = 40;
const MIN_PIECE: usize = 5;
const REACH: usize = 12;

pub(super) type Weights = HashMap<String, RawTensor>;

pub(super) fn get(w: &Weights, name: &str, dev: &Device) -> Result<Tensor> {
    let t = w.get(name).with_context(|| format!("speech tokenizer: missing tensor {name}"))?;
    Ok(Tensor::from_vec(t.f32()?, t.shape.as_slice(), dev)?)
}

/// Causal convolution (stride 1).
struct Conv {
    w: Tensor,
    b: Tensor,
    dilation: usize,
}

impl Conv {
    fn new(w: &Weights, name: &str, dilation: usize, dev: &Device) -> Result<Self> {
        let b = get(w, &format!("{name}.conv.bias"), dev)?;
        Ok(Self { w: get(w, &format!("{name}.conv.weight"), dev)?, b: b.reshape((1, (), 1))?, dilation })
    }

    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let pad = (self.w.dim(2)? - 1) * self.dilation;
        let x = if pad > 0 { x.pad_with_zeros(2, pad, 0)? } else { x.clone() };
        Ok(x.contiguous()?.conv1d(&self.w, 0, 1, self.dilation, 1)?.broadcast_add(&self.b)?)
    }

    /// One filter per channel: a sum over the taps (candle runs grouped convolutions group by group).
    fn depthwise(&self, x: &Tensor) -> Result<Tensor> {
        let (taps, len) = (self.w.dim(2)?, x.dim(2)?);
        let x = x.pad_with_zeros(2, taps - 1, 0)?;
        let mut y = self.b.broadcast_as((1, x.dim(1)?, len))?.contiguous()?;
        for i in 0..taps {
            let tap = self.w.narrow(2, i, 1)?.reshape((1, (), 1))?;
            y = (y + x.narrow(2, i, len)?.broadcast_mul(&tap)?)?;
        }
        Ok(y)
    }
}

/// Causal transposed convolution: the tail past `stride * len` is cut.
struct Up {
    w: Tensor,
    b: Tensor,
    stride: usize,
}

impl Up {
    fn new(w: &Weights, name: &str, stride: usize, dev: &Device) -> Result<Self> {
        let b = get(w, &format!("{name}.conv.bias"), dev)?;
        Ok(Self { w: get(w, &format!("{name}.conv.weight"), dev)?, b: b.reshape((1, (), 1))?, stride })
    }

    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let len = x.dim(2)? * self.stride;
        let y = x.contiguous()?.conv_transpose1d(&self.w, 0, 0, self.stride, 1, 1)?;
        Ok(y.narrow(2, 0, len)?.broadcast_add(&self.b)?)
    }
}

/// x + sin(x e^alpha)^2 / e^beta, per channel.
struct Snake {
    a: Tensor,
    inv_b: Tensor,
}

impl Snake {
    fn new(w: &Weights, name: &str, dev: &Device) -> Result<Self> {
        let e = |s: &str| -> Result<Tensor> { Ok(get(w, &format!("{name}.{s}"), dev)?.exp()?.reshape((1, (), 1))?) };
        Ok(Self { a: e("alpha")?, inv_b: (e("beta")? + 1e-9)?.recip()? })
    }

    fn run(&self, x: &Tensor) -> Result<Tensor> {
        Ok((x + x.broadcast_mul(&self.a)?.sin()?.sqr()?.broadcast_mul(&self.inv_b)?)?)
    }
}

struct Residual {
    act1: Snake,
    conv1: Conv,
    act2: Snake,
    conv2: Conv,
}

struct Block {
    act: Snake,
    up: Up,
    res: Vec<Residual>,
}

/// Upsampling by a transposed convolution, then a ConvNeXt block.
struct Stage {
    up: Up,
    dw: Conv,
    norm: (Tensor, Tensor),
    pw1: (Tensor, Tensor),
    pw2: (Tensor, Tensor),
    gamma: Tensor,
}

struct Layer {
    ln1: Tensor,
    ln2: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    scale1: Tensor,
    scale2: Tensor,
}

/// The upsampling convolutions: nearly all of the work.
enum Tail {
    Candle(Box<Candle>),
    #[cfg(feature = "gpu")]
    Gpu(super::convs::Convs),
}

struct Candle {
    first: Conv,
    blocks: Vec<Block>,
    act: Snake,
    last: Conv,
}

pub struct Decoder {
    dev: Device,
    /// [codebook][codes][dim], and the projections of the first and of the other codebooks.
    books: Vec<Tensor>,
    proj: [Tensor; 2],
    pre_conv: Conv,
    in_proj: (Tensor, Tensor),
    layers: Vec<Layer>,
    norm: Tensor,
    out_proj: (Tensor, Tensor),
    stages: Vec<Stage>,
    tail: Tail,
    heads: usize,
    head_dim: usize,
    theta: f64,
    window: usize,
    eps: f64,
    /// Samples per frame and per second.
    pub hop: usize,
    pub rate: u32,
}

/// `x W^T (+ b)` on [1, t, k].
pub(super) fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let y = x.squeeze(0)?.matmul(&w.t()?)?.unsqueeze(0)?;
    Ok(if let Some(b) = b { y.broadcast_add(b)? } else { y })
}

/// Causal self-attention on [1, t, k] with rotary positions, over the last `window` positions.
/// `[q, k, v, o]`: the projections.
pub(super) fn attention(x: &Tensor, [q, k, v, o]: [&Tensor; 4], nh: usize, hd: usize, theta: f64, window: usize) -> Result<Tensor> {
    let (t, dev) = (x.dim(1)?, x.device());
    let freqs: Vec<f32> =
        (0..t).flat_map(|p| (0..hd / 2).map(move |i| (p, i))).map(|(p, i)| p as f32 / (theta as f32).powf((2 * i) as f32 / hd as f32)).collect();
    let f = Tensor::from_vec(freqs, (t, hd / 2), dev)?;
    let f = Tensor::cat(&[&f, &f], 1)?;
    let (cos, sin) = (f.cos()?, f.sin()?);
    let rot = |x: &Tensor| -> Result<Tensor> {
        let (a, b) = (x.narrow(2, 0, hd / 2)?, x.narrow(2, hd / 2, hd / 2)?);
        Ok((x.broadcast_mul(&cos)? + Tensor::cat(&[&b.neg()?, &a], 2)?.broadcast_mul(&sin)?)?)
    };
    let mask: Vec<f32> =
        (0..t).flat_map(|i| (0..t).map(move |j| (i, j))).map(|(i, j)| if j <= i && i - j < window { 0.0 } else { f32::NEG_INFINITY }).collect();
    let mask = Tensor::from_vec(mask, (t, t), dev)?;
    // [heads, t, head_dim]
    let split = |w: &Tensor| -> Result<Tensor> { Ok(linear(x, w, None)?.reshape((t, nh, hd))?.transpose(0, 1)?.contiguous()?) };
    let (q, k, v) = (rot(&split(q)?)?, rot(&split(k)?)?, split(v)?);
    let s = (q.matmul(&k.transpose(1, 2)?.contiguous()?)? / (hd as f64).sqrt())?.broadcast_add(&mask)?;
    let a = candle_nn::ops::softmax_last_dim(&s)?.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((1, t, nh * hd))?;
    linear(&a, o, None)
}

fn rms(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let v = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?;
    Ok(x.broadcast_div(&v.sqrt()?)?.broadcast_mul(w)?)
}

impl Decoder {
    /// `dir`: `speech_tokenizer/` of the model (its .amaf files, else .safetensors).
    pub fn load(dir: &Path, on: Place) -> Result<Self> {
        let dev = match &on {
            Place::Candle(d) => d.clone(),
            #[cfg(feature = "gpu")]
            Place::Gpu(_) => Device::Cpu,
        };
        let path = dir.join("config.json");
        let v: Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("read {}", path.display()))?)?;
        let c = &v["decoder_config"];
        let u = |k: &str| c[k].as_u64().map(|x| x as usize).with_context(|| format!("speech tokenizer config: {k}"));
        let list = |k: &str| -> Result<Vec<usize>> {
            Ok(c[k].as_array().with_context(|| format!("speech tokenizer config: {k}"))?.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
        };
        ensure!(u("num_quantizers")? == CODES && u("num_key_value_heads")? == u("num_attention_heads")?, "speech tokenizer: unsupported config");
        let files = crate::runtime::expand_weights(&[dir.to_path_buf()]).or_else(|_| amafloat_core::safetensors::find_files(dir))?;
        let w = loader::load_raw(&files, "decoder.")?;
        let g = |n: &str| get(&w, &format!("decoder.{n}"), &dev);
        let wb = |n: &str| -> Result<(Tensor, Tensor)> { Ok((g(&format!("{n}.weight"))?, g(&format!("{n}.bias"))?)) };
        let conv = |n: &str, d: usize| Conv::new(&w, &format!("decoder.{n}"), d, &dev);
        let up = |n: &str, s: usize| Up::new(&w, &format!("decoder.{n}"), s, &dev);
        let snake = |n: &str| Snake::new(&w, &format!("decoder.{n}"), &dev);

        let mut books = Vec::new();
        for i in 0..CODES {
            let n = if i == 0 { "quantizer.rvq_first.vq.layers.0".to_string() } else { format!("quantizer.rvq_rest.vq.layers.{}", i - 1) };
            let usage = g(&format!("{n}._codebook.cluster_usage"))?.clamp(1e-5f32, f32::MAX)?.unsqueeze(1)?;
            books.push(g(&format!("{n}._codebook.embedding_sum"))?.broadcast_div(&usage)?);
        }
        let layers = (0..u("num_hidden_layers")?)
            .map(|i| {
                let t = |n: &str| g(&format!("pre_transformer.layers.{i}.{n}"));
                Ok(Layer {
                    ln1: t("input_layernorm.weight")?,
                    ln2: t("post_attention_layernorm.weight")?,
                    q: t("self_attn.q_proj.weight")?,
                    k: t("self_attn.k_proj.weight")?,
                    v: t("self_attn.v_proj.weight")?,
                    o: t("self_attn.o_proj.weight")?,
                    gate: t("mlp.gate_proj.weight")?,
                    up: t("mlp.up_proj.weight")?,
                    down: t("mlp.down_proj.weight")?,
                    scale1: t("self_attn_layer_scale.scale")?,
                    scale2: t("mlp_layer_scale.scale")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (ratios, rates) = (list("upsampling_ratios")?, list("upsample_rates")?);
        let stages = ratios
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let n = format!("upsample.{i}");
                Ok(Stage {
                    up: up(&format!("{n}.0"), r)?,
                    dw: conv(&format!("{n}.1.dwconv"), 1)?,
                    norm: wb(&format!("{n}.1.norm"))?,
                    pw1: wb(&format!("{n}.1.pwconv1"))?,
                    pw2: wb(&format!("{n}.1.pwconv2"))?,
                    gamma: g(&format!("{n}.1.gamma"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let candle = || -> Result<Candle> {
            let blocks = rates
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    let n = format!("decoder.{}.block", i + 1);
                    let res = [1, 3, 9]
                        .iter()
                        .enumerate()
                        .map(|(j, &d)| {
                            let n = format!("{n}.{}", j + 2);
                            Ok(Residual {
                                act1: snake(&format!("{n}.act1"))?,
                                conv1: conv(&format!("{n}.conv1"), d)?,
                                act2: snake(&format!("{n}.act2"))?,
                                conv2: conv(&format!("{n}.conv2"), 1)?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(Block { act: snake(&format!("{n}.0"))?, up: up(&format!("{n}.1"), r)?, res })
                })
                .collect::<Result<Vec<_>>>()?;
            let end = rates.len() + 1;
            Ok(Candle { first: conv("decoder.0", 1)?, blocks, act: snake(&format!("decoder.{end}"))?, last: conv(&format!("decoder.{}", end + 1), 1)? })
        };
        let tail = match on {
            Place::Candle(_) => Tail::Candle(Box::new(candle()?)),
            #[cfg(feature = "gpu")]
            Place::Gpu(g) => Tail::Gpu(super::convs::Convs::new(g, &w, &rates)?),
        };
        Ok(Self {
            books,
            proj: [g("quantizer.rvq_first.output_proj.weight")?.squeeze(2)?, g("quantizer.rvq_rest.output_proj.weight")?.squeeze(2)?],
            pre_conv: conv("pre_conv", 1)?,
            in_proj: wb("pre_transformer.input_proj")?,
            layers,
            norm: g("pre_transformer.norm.weight")?,
            out_proj: wb("pre_transformer.output_proj")?,
            stages,
            tail,
            heads: u("num_attention_heads")?,
            head_dim: u("head_dim")?,
            theta: c["rope_theta"].as_f64().context("speech tokenizer config: rope_theta")?,
            window: u("sliding_window")?,
            eps: c["rms_norm_eps"].as_f64().context("speech tokenizer config: rms_norm_eps")?,
            hop: ratios.iter().chain(&rates).product(),
            rate: v["output_sample_rate"].as_u64().unwrap_or(24000) as u32,
            dev: dev.clone(),
        })
    }

    /// All of `frames`, in chunks like the reference.
    pub fn decode(&self, frames: &[Frame]) -> Result<Vec<f32>> {
        let mut wav = Vec::with_capacity(frames.len() * self.hop);
        let mut at = 0;
        while at < frames.len() {
            let end = (at + CHUNK).min(frames.len());
            wav.extend(self.decode_from(&frames[..end], at)?);
            at = end;
        }
        Ok(wav)
    }

    /// The audio of `frames[at..]`, with up to `CONTEXT` frames before them as context.
    pub fn decode_from(&self, frames: &[Frame], at: usize) -> Result<Vec<f32>> {
        let ctx = at.min(CONTEXT);
        Ok(self.forward(&frames[at - ctx..])?.split_off(ctx * self.hop))
    }

    fn forward(&self, frames: &[Frame]) -> Result<Vec<f32>> {
        let t = frames.len();
        let mut parts = [None, None];
        for (i, b) in self.books.iter().enumerate() {
            let ids = Tensor::from_vec(frames.iter().map(|f| f[i]).collect::<Vec<u32>>(), t, &self.dev)?;
            let e = b.index_select(&ids, 0)?;
            let p = &mut parts[(i > 0) as usize];
            *p = Some(match p.take() {
                Some(s) => (s + e)?,
                None => e,
            });
        }
        let [a, b] = parts.map(Option::unwrap);
        let x = (a.matmul(&self.proj[0].t()?)? + b.matmul(&self.proj[1].t()?)?)?.unsqueeze(0)?;
        let x = self.pre_conv.run(&x.transpose(1, 2)?)?.transpose(1, 2)?.contiguous()?;
        let x = self.transformer(&x)?.transpose(1, 2)?.contiguous()?;
        let mut wav = Vec::with_capacity(t * self.hop);
        let (mut at, mut piece) = (0, PIECE);
        while at < t {
            let (ctx, n) = (at.min(REACH), piece.min(t - at));
            match self.convolve(&x.narrow(2, at - ctx, ctx + n)?) {
                Ok(w) => {
                    wav.extend_from_slice(&w[ctx * self.hop..]);
                    at += n;
                }
                // Little VRAM left beside a large model: smaller pieces, same audio.
                Err(_) if piece > MIN_PIECE => piece /= 2,
                Err(e) => return Err(e),
            }
        }
        Ok(wav)
    }

    /// The upsampling convolutions: [1, dim, frames] -> samples.
    fn convolve(&self, x: &Tensor) -> Result<Vec<f32>> {
        let mut x = x.contiguous()?;
        for s in &self.stages {
            x = s.run(&x)?;
        }
        #[allow(clippy::infallible_destructuring_match)] // (without a GPU)
        let c = match &self.tail {
            Tail::Candle(c) => c,
            #[cfg(feature = "gpu")]
            Tail::Gpu(g) => return g.run(&x.squeeze(0)?.t()?.flatten_all()?.to_vec1::<f32>()?),
        };
        x = c.first.run(&x)?;
        for b in &c.blocks {
            x = b.up.run(&b.act.run(&x)?)?;
            for r in &b.res {
                x = (r.conv2.run(&r.act2.run(&r.conv1.run(&r.act1.run(&x)?)?)?)? + x)?;
            }
        }
        let x = c.last.run(&c.act.run(&x)?)?;
        Ok(x.flatten_all()?.clamp(-1f32, 1f32)?.to_vec1()?)
    }

    fn transformer(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = linear(x, &self.in_proj.0, Some(&self.in_proj.1))?;
        for l in &self.layers {
            let h = rms(&x, &l.ln1, self.eps)?;
            let a = attention(&h, [&l.q, &l.k, &l.v, &l.o], self.heads, self.head_dim, self.theta, self.window)?;
            x = (x + a.broadcast_mul(&l.scale1)?)?;
            let h = rms(&x, &l.ln2, self.eps)?;
            let m = (linear(&h, &l.gate, None)?.silu()? * linear(&h, &l.up, None)?)?;
            x = (x + linear(&m, &l.down, None)?.broadcast_mul(&l.scale2)?)?;
        }
        linear(&rms(&x, &self.norm, self.eps)?, &self.out_proj.0, Some(&self.out_proj.1))
    }
}

impl Stage {
    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.up.run(x)?;
        let h = self.dw.depthwise(&x)?.transpose(1, 2)?.contiguous()?;
        let h = h.broadcast_sub(&h.mean_keepdim(D::Minus1)?)?;
        let var = (h.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?;
        let h = h.broadcast_div(&var.sqrt()?)?.broadcast_mul(&self.norm.0)?.broadcast_add(&self.norm.1)?;
        let h = linear(&h, &self.pw1.0, Some(&self.pw1.1))?.gelu_erf()?;
        let h = linear(&h, &self.pw2.0, Some(&self.pw2.1))?.broadcast_mul(&self.gamma)?;
        Ok((x + h.transpose(1, 2)?)?)
    }
}

/// Where the codec runs: all of it on a candle device, or its convolutions on Vulkan and the
/// small rest on the CPU.
pub enum Place {
    Candle(Device),
    #[cfg(feature = "gpu")]
    Gpu(std::rc::Rc<amafloat_gpu::device::Gpu>),
}
