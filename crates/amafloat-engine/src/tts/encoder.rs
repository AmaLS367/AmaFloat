//! Encoder of the Qwen3-TTS 12 Hz speech tokenizer (Mimi's): 24 kHz audio -> 16 codes per 80 ms
//! frame. F32 on the CPU.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use candle_core::{D, Device, Tensor};
use serde_json::Value;

use super::codec::{attention, get, linear};
use super::{CODES, Frame};
use crate::loader;

/// Causal convolution; the input is padded on the right to whole strides.
struct Conv {
    w: Tensor,
    b: Option<Tensor>,
    stride: usize,
}

impl Conv {
    fn run(&self, x: &Tensor) -> Result<Tensor> {
        let (left, n) = (self.w.dim(2)? - self.stride, x.dim(2)?);
        let right = n.next_multiple_of(self.stride) - n;
        // The last one (no bias) repeats the ends, the others see zeros.
        let x = if self.b.is_some() { x.pad_with_zeros(2, left, right)? } else { x.pad_with_same(2, left, right)? };
        let y = x.contiguous()?.conv1d(&self.w, 0, self.stride, 1, 1)?;
        Ok(if let Some(b) = &self.b { y.broadcast_add(b)? } else { y })
    }
}

struct Layer {
    ln1: (Tensor, Tensor),
    ln2: (Tensor, Tensor),
    /// q, k, v, o
    attn: [Tensor; 4],
    fc1: Tensor,
    fc2: Tensor,
    scale1: Tensor,
    scale2: Tensor,
}

/// Residual codebooks: projection, then [codes][dim] tables.
struct Books {
    proj: Tensor,
    books: Vec<Tensor>,
}

pub struct Encoder {
    first: Conv,
    /// Two residual convolutions, then the strided one.
    blocks: Vec<[Conv; 3]>,
    last: Conv,
    layers: Vec<Layer>,
    down: Conv,
    books: [Books; 2],
    heads: usize,
    head_dim: usize,
    theta: f64,
    eps: f64,
}

fn layer_norm(x: &Tensor, (w, b): &(Tensor, Tensor), eps: f64) -> Result<Tensor> {
    let x = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
    let var = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?;
    Ok(x.broadcast_div(&var.sqrt()?)?.broadcast_mul(w)?.broadcast_add(b)?)
}

impl Books {
    /// The codes of the rows of `x`, a book after the other on what is left.
    fn run(&self, x: &Tensor) -> Result<Vec<Vec<u32>>> {
        let mut x = x.matmul(&self.proj.t()?)?;
        self.books
            .iter()
            .map(|b| {
                // The nearest row: |x - b|^2 without |x|^2.
                let far = (b.sqr()?.sum_keepdim(1)?.t()? * 0.5)?;
                let ids = x.matmul(&b.t()?)?.broadcast_sub(&far)?.argmax(1)?;
                x = (&x - b.index_select(&ids, 0)?)?;
                Ok(ids.to_vec1()?)
            })
            .collect()
    }
}

impl Encoder {
    /// `dir`: `speech_tokenizer/` of the model.
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let v: Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("read {}", path.display()))?)?;
        let c = &v["encoder_config"];
        let u = |k: &str| c[k].as_u64().map(|x| x as usize).with_context(|| format!("speech tokenizer config: {k}"));
        let f = |k: &str| c[k].as_f64().with_context(|| format!("speech tokenizer config: {k}"));
        ensure!(
            v["encoder_valid_num_quantizers"] == CODES && u("num_residual_layers")? == 1 && u("num_semantic_quantizers")? == 1 && c["use_causal_conv"] == true,
            "speech tokenizer: unsupported encoder"
        );
        let files = crate::runtime::expand_weights(&[dir.to_path_buf()]).or_else(|_| amafloat_core::safetensors::find_files(dir))?;
        let w = loader::load_raw(&files, "encoder.")?;
        let g = |n: &str| get(&w, &format!("encoder.{n}"), &Device::Cpu);
        let conv = |n: &str, stride: usize| -> Result<Conv> {
            Ok(Conv { w: g(&format!("{n}.conv.weight"))?, b: Some(g(&format!("{n}.conv.bias"))?.reshape((1, (), 1))?), stride })
        };
        // Layers of the convolutional part: 0, then (residual, ELU, strided) per ratio, ELU, last.
        let ratios = c["upsampling_ratios"].as_array().context("speech tokenizer config: upsampling_ratios")?;
        let blocks = ratios
            .iter()
            .rev()
            .enumerate()
            .map(|(i, r)| {
                let n = 1 + 3 * i;
                let r = r.as_u64().context("upsampling_ratios")? as usize;
                Ok([
                    conv(&format!("encoder.layers.{n}.block.1"), 1)?,
                    conv(&format!("encoder.layers.{n}.block.3"), 1)?,
                    conv(&format!("encoder.layers.{}", n + 2), r)?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        let layers = (0..u("num_hidden_layers")?)
            .map(|i| {
                let t = |n: &str| g(&format!("encoder_transformer.layers.{i}.{n}"));
                let norm = |n: &str| -> Result<(Tensor, Tensor)> { Ok((t(&format!("{n}.weight"))?, t(&format!("{n}.bias"))?)) };
                Ok(Layer {
                    ln1: norm("input_layernorm")?,
                    ln2: norm("post_attention_layernorm")?,
                    attn: [t("self_attn.q_proj.weight")?, t("self_attn.k_proj.weight")?, t("self_attn.v_proj.weight")?, t("self_attn.o_proj.weight")?],
                    fc1: t("mlp.fc1.weight")?,
                    fc2: t("mlp.fc2.weight")?,
                    scale1: t("self_attn_layer_scale.scale")?,
                    scale2: t("mlp_layer_scale.scale")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let books = |kind: &str, n: usize| -> Result<Books> {
            let p = format!("quantizer.{kind}_residual_vector_quantizer");
            let books = (0..n)
                .map(|i| {
                    let usage = g(&format!("{p}.layers.{i}.codebook.cluster_usage"))?.clamp(1e-5f32, f32::MAX)?.unsqueeze(1)?;
                    Ok(g(&format!("{p}.layers.{i}.codebook.embed_sum"))?.broadcast_div(&usage)?)
                })
                .collect::<Result<_>>()?;
            Ok(Books { proj: g(&format!("{p}.input_proj.weight"))?.squeeze(2)?, books })
        };
        Ok(Self {
            first: conv("encoder.layers.0", 1)?,
            last: conv(&format!("encoder.layers.{}", 2 + 3 * blocks.len()), 1)?,
            blocks,
            layers,
            down: Conv { w: g("downsample.conv.weight")?, b: None, stride: 2 },
            books: [books("semantic", 1)?, books("acoustic", CODES - 1)?],
            heads: u("num_attention_heads")?,
            head_dim: u("head_dim")?,
            theta: f("rope_theta")?,
            eps: f("norm_eps")?,
        })
    }

    pub fn run(&self, audio: &[f32]) -> Result<Vec<Frame>> {
        let mut x = self.first.run(&Tensor::from_slice(audio, (1, 1, audio.len()), &Device::Cpu)?)?;
        for [a, b, down] in &self.blocks {
            x = (b.run(&a.run(&x.elu(1.0)?)?.elu(1.0)?)? + x)?;
            x = down.run(&x.elu(1.0)?)?;
        }
        let mut x = self.last.run(&x.elu(1.0)?)?.transpose(1, 2)?.contiguous()?;
        for l in &self.layers {
            // (The reference builds a plain causal mask: its config's window is not applied.)
            let a = attention(&layer_norm(&x, &l.ln1, self.eps)?, l.attn.each_ref(), self.heads, self.head_dim, self.theta, usize::MAX)?;
            x = (x + a.broadcast_mul(&l.scale1)?)?;
            let h = linear(&layer_norm(&x, &l.ln2, self.eps)?, &l.fc1, None)?.gelu_erf()?;
            x = (x + linear(&h, &l.fc2, None)?.broadcast_mul(&l.scale2)?)?;
        }
        let x = self.down.run(&x.transpose(1, 2)?)?.squeeze(0)?.t()?.contiguous()?;
        let codes = [self.books[0].run(&x)?, self.books[1].run(&x)?].concat();
        Ok((0..x.dim(0)?).map(|t| std::array::from_fn(|i| codes[i][t])).collect())
    }
}
