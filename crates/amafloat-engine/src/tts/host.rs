//! The parts of Qwen3-TTS that run on the CPU: embeddings, their sums and two projections, in
//! BF16 as `transformers` rounds them.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};

use super::voice::Voice;
use super::{CODES, Code, Frame};
use crate::loader::RawTensor;

/// f32 -> BF16 bits, to nearest even.
pub fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// The final RMSNorm of a row, rounded to BF16 after each step like transformers.
#[cfg(any(feature = "cuda", feature = "gpu"))]
pub(crate) fn rms_norm(h: &[f32], w: &[f32], eps: f32) -> Vec<u16> {
    let inv = 1.0 / (h.iter().map(|x| x * x).sum::<f32>() / h.len() as f32 + eps).sqrt();
    h.iter().zip(w).map(|(x, w)| bf16(wide(bf16(x * inv)) * w)).collect()
}

fn wide(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// `y = bf16(W x + b)`.
struct Linear {
    w: Vec<u16>,
    b: Vec<f32>,
    k: usize,
}

impl Linear {
    fn new(w: &HashMap<String, RawTensor>, name: &str) -> Result<Self> {
        let t = w.get(&format!("{name}.weight")).with_context(|| format!("missing tensor {name}.weight"))?;
        let b = w.get(&format!("{name}.bias")).with_context(|| format!("missing tensor {name}.bias"))?;
        ensure!(t.shape.len() == 2 && b.shape == t.shape[..1], "{name}: shape {:?}, bias {:?}", t.shape, b.shape);
        Ok(Self { k: t.shape[1], w: t.bf16()?, b: b.f32()? })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0; self.b.len()];
        amafloat_core::cpu::gemv_bf16(&self.w, self.k, x, &mut y);
        y.iter().zip(&self.b).map(|(y, b)| wide(bf16(y + b))).collect()
    }
}

pub struct Embeds {
    /// [text vocab][text hidden]
    text: Vec<u16>,
    text_k: usize,
    fc1: Linear,
    fc2: Linear,
    /// First codes and control tokens, then the tables of codes 1..16: rows of `k`.
    codec: Vec<Vec<u16>>,
    k: usize,
    /// Talker width -> predictor width, when they differ.
    small: Option<Linear>,
}

impl Embeds {
    /// `w`: the tensors under `talker.`; `k`: the talker's width.
    pub fn new(w: &HashMap<String, RawTensor>, text_k: usize, k: usize) -> Result<Self> {
        let get = |n: &str, k: usize| -> Result<Vec<u16>> {
            let t = w.get(n).with_context(|| format!("missing tensor {n}"))?;
            ensure!(t.shape.len() == 2 && t.shape[1] == k, "{n}: shape {:?}, expected [_, {k}]", t.shape);
            t.bf16()
        };
        let mut codec = vec![get("talker.model.codec_embedding.weight", k)?];
        for i in 0..CODES - 1 {
            codec.push(get(&format!("talker.code_predictor.model.codec_embedding.{i}.weight"), k)?);
        }
        let small = "talker.code_predictor.small_to_mtp_projection";
        let me = Self {
            text: get("talker.model.text_embedding.weight", text_k)?,
            text_k,
            fc1: Linear::new(w, "talker.text_projection.linear_fc1")?,
            fc2: Linear::new(w, "talker.text_projection.linear_fc2")?,
            codec,
            k,
            small: if w.contains_key(&format!("{small}.weight")) { Some(Linear::new(w, small)?) } else { None },
        };
        ensure!(me.fc1.k == text_k && me.fc2.k == me.fc1.b.len() && me.fc2.b.len() == k, "text_projection: shapes");
        ensure!(me.small.as_ref().is_none_or(|s| s.k == k), "small_to_mtp_projection: shape");
        Ok(me)
    }

    /// The projected embedding of a text token.
    pub fn text(&self, t: u32) -> Result<Vec<f32>> {
        let at = t as usize * self.text_k;
        let row = self.text.get(at..at + self.text_k).with_context(|| format!("text token {t}"))?;
        let x: Vec<f32> = row.iter().map(|&b| wide(b)).collect();
        let x: Vec<f32> = self.fc1.run(&x).iter().map(|x| wide(bf16(x / (1.0 + (-x).exp())))).collect();
        Ok(self.fc2.run(&x))
    }

    fn code(&self, i: usize, c: u32) -> Result<&[u16]> {
        let at = c as usize * self.k;
        self.codec[i].get(at..at + self.k).with_context(|| format!("code {c} of codebook {i}"))
    }

    /// The talker's input rows for a prompt (`Config::prompt`); `voice`: of its recording.
    pub fn prompt(&self, p: &[(Option<u32>, Code)], voice: Option<&Voice>) -> Result<Vec<u16>> {
        let mut out = Vec::with_capacity(p.len() * self.k);
        let mut last: Option<(u32, Vec<f32>)> = None;
        for &(t, c) in p {
            // (Runs of the padding token.)
            let row = match (t, &last) {
                (Some(t), Some((l, r))) if t == *l => r.clone(),
                (Some(t), _) => {
                    let r = self.text(t)?;
                    last = Some((t, r.clone()));
                    r
                }
                (None, _) => vec![0.0; self.k],
            };
            let voice = || voice.context("the prompt needs a recorded voice");
            let sum;
            let code = match c {
                Code::None => {
                    out.extend(row.iter().map(|&x| bf16(x)));
                    continue;
                }
                Code::Id(c) => self.code(0, c)?,
                Code::Speaker => &voice()?.speaker,
                Code::Sample(i) => {
                    sum = self.sum(voice()?.frames.get(i).with_context(|| format!("frame {i} of the recording"))?)?;
                    &sum
                }
            };
            ensure!(code.len() == self.k, "speaker embedding: {} values, the talker takes {}", code.len(), self.k);
            out.extend(row.iter().zip(code).map(|(x, &c)| bf16(x + wide(c))));
        }
        Ok(out)
    }

    /// The sum of the embeddings of a frame's codes.
    fn sum(&self, f: &Frame) -> Result<Vec<u16>> {
        let mut sum = vec![0.0f32; self.k];
        for (i, &c) in f.iter().enumerate() {
            for (s, &x) in sum.iter_mut().zip(self.code(i, c)?) {
                *s += wide(x);
            }
        }
        Ok(sum.into_iter().map(bf16).collect())
    }

    /// The talker's input row after a frame: the sum of its codes' embeddings, plus the row of
    /// the next text token (`text`; the padding token after the last).
    pub fn frame(&self, f: &Frame, text: &[f32]) -> Result<Vec<u16>> {
        Ok(self.sum(f)?.iter().zip(text).map(|(&s, t)| bf16(wide(s) + t)).collect())
    }

    fn shrink(&self, row: &[u16]) -> Vec<u16> {
        match &self.small {
            Some(s) => s.run(&row.iter().map(|&b| wide(b)).collect::<Vec<_>>()).iter().map(|&x| bf16(x)).collect(),
            None => row.to_vec(),
        }
    }

    /// The predictor's first two rows: the talker's hidden state and the first code.
    pub fn predictor_start(&self, hidden: &[u16], code: u32) -> Result<Vec<u16>> {
        let mut v = self.shrink(hidden);
        v.extend(self.shrink(self.code(0, code)?));
        Ok(v)
    }

    /// The predictor's input row for code `i` (1..15) of the frame.
    pub fn predictor_row(&self, i: usize, code: u32) -> Result<Vec<u16>> {
        Ok(self.shrink(self.code(i, code)?))
    }

    /// Host RAM of the tables.
    pub fn bytes(&self) -> usize {
        2 * (self.text.len() + self.codec.iter().map(Vec::len).sum::<usize>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_nearest_even() {
        for (x, want) in [(1.0f32, 0x3f80), (f32::from_bits(0x3f80_8000), 0x3f80), (f32::from_bits(0x3f81_8000), 0x3f82), (f32::from_bits(0x3f80_8001), 0x3f81)]
        {
            assert_eq!(bf16(x), want);
        }
        assert_eq!(bf16(-0.0), 0x8000);
    }
}
