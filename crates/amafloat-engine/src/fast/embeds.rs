//! Models fed with embedding rows instead of token ids (`llama::Config::rows_input`), and
//! several lm_heads over one decoder: the talker and the code predictor of Qwen3-TTS.
use super::*;

/// Up to this many rows run one by one: a batch does not pay for its setup.
const FEW: usize = 4;

impl FastModel {
    /// Feed `rows` (BF16, `hidden` values each) and return the greedy token after the last one;
    /// `logits` and `hidden` are the last row's.
    pub fn feed_rows(&mut self, rows: &[u16]) -> Result<u32> {
        let k = self.d.hidden;
        ensure!(self.inp.is_some() && self.mega.is_some(), "not a model with embedding input");
        ensure!(!rows.is_empty() && rows.len().is_multiple_of(k), "embedding rows: {} values, {k} a row", rows.len());
        let n = rows.len() / k;
        ensure!(self.host_pos + n <= self.d.ctx, "context limit {} reached", self.d.ctx);
        if n > FEW && self.prefill.is_none() && !self.pf_tried && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0") {
            self.pf_tried = true;
            if let Err(e) = self.prefill_setup() {
                crate::runtime::note!("batched prefill off ({e:#}): prompts run row by row");
            }
        }
        let (head, last) = rows.split_at((n - 1) * k);
        match self.prefill.as_ref().map(|p| p.t).filter(|_| n > FEW) {
            Some(t) => {
                for c in head.chunks(t * k) {
                    let s = self.stream.clone();
                    let pf = self.prefill.as_mut().unwrap();
                    for (i, r) in c.chunks_exact(k).enumerate() {
                        s.memcpy_htod(r, &mut pf.acts[INP].slice_mut(i * self.d.hp..i * self.d.hp + k))?;
                    }
                    self.prefill_chunk(&vec![0; c.len() / k], 0)?;
                }
            }
            None => {
                for r in head.chunks_exact(k) {
                    self.set_row(r)?;
                    if let Some(z) = self.kvz.as_mut() {
                        let need = z.step;
                        z.reserve(&self.stream, need)?;
                    }
                    self.launch_mega_table(true)?;
                    self.host_pos += 1;
                }
            }
        }
        self.set_row(last)?;
        self.step(None)
    }

    fn set_row(&mut self, r: &[u16]) -> Result<()> {
        let mut dst = self.inp.as_mut().unwrap().slice_mut(0..r.len());
        Ok(self.stream.memcpy_htod(r, &mut dst)?)
    }

    /// The last step's hidden state after the final norm (BF16, `transformers` rounding).
    pub fn hidden(&self) -> Result<Vec<u16>> {
        ensure!(self.d.llama && !self.d.sandwich && !self.d.norm_once && self.d.norm_groups == 1, "hidden state: pre-norm Llama layers only");
        let k = self.d.hidden;
        let h = self.stream.clone_dtoh(&self.h.slice(0..k))?;
        let w = self.stream.clone_dtoh(&self.final_norm.slice(0..k))?;
        let f: Vec<f32> = h.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let inv = 1.0 / (f.iter().map(|x| x * x).sum::<f32>() / k as f32 + self.d.eps).sqrt();
        let round = crate::tts::host::bf16;
        Ok(f.iter().zip(&w).map(|(x, w)| round(f32::from_bits((round(x * inv) as u32) << 16) * w)).collect())
    }

    /// More lm_heads of the shape of the model's own, which becomes head 0.
    pub fn add_heads(&mut self, heads: Vec<Vec<u16>>) -> Result<()> {
        let (n, k) = (self.d.vocab, self.d.hidden);
        ensure!(self.lm_head.is_some() && self.d.hp == k, "add_heads: an untied, unpadded lm_head");
        for v in heads {
            ensure!(v.len() == n * k, "lm_head of {} values, expected {n} x {k}", v.len());
            self.heads.push(self.mat_layout.upload(&self.stream, v, k, false)?.0);
        }
        Ok(())
    }

    /// The lm_head of the next steps.
    pub fn set_head(&mut self, i: usize) -> Result<()> {
        if i == self.head {
            return Ok(());
        }
        ensure!(i <= self.heads.len(), "no lm_head {i}");
        let w = if i == 0 { self.lm_head.as_ref().unwrap() } else { &self.heads[i - 1] }.ptr(&self.stream);
        let m = self.mega.as_mut().context("set_head needs the megakernel")?;
        let at = m.host.0.iter().position(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS).context("no lm_head op")?;
        m.host.0[at].w = w;
        let size = std::mem::size_of::<Op>();
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts((&raw const m.host.0[at]).cast::<u8>(), size) };
        self.stream.memcpy_htod(bytes, &mut m.ops.slice_mut(at * size..(at + 1) * size))?;
        self.head = i;
        Ok(())
    }
}
