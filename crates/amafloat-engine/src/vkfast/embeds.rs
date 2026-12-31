//! Models fed with embedding rows instead of token ids (`llama::Config::rows_input`), and
//! several lm_heads over one decoder, as fast/embeds.rs: the decoders of Qwen3-TTS.
use super::*;

/// Up to this many rows run one by one: a batch does not pay for its setup.
const FEW: usize = 4;

/// The last step's results in mapped memory, and the final norm's weights: a step is one
/// submission, without transfers of its own (each costs about a millisecond).
pub(super) struct Rows {
    pub logits: Buffer,
    pub h: Buffer,
    norm: Vec<f32>,
}

impl Rows {
    pub fn new(vk: &Gpu, d: &Dims, final_norm: &Buffer) -> Result<Self> {
        Ok(Self { logits: vk.alloc_host(d.vocab * 4, false)?, h: vk.alloc_host(d.hidden * 2, false)?, norm: vk.read(final_norm, d.hidden)? })
    }

    pub fn logits(&self) -> Vec<f32> {
        bytemuck::pod_collect_to_vec(&self.logits.host().unwrap()[..self.logits.size as usize])
    }
}

impl VkModel {
    /// Feed `rows` (BF16, `hidden` values each) and return the greedy token after the last one;
    /// `logits` and `hidden` are the last row's.
    pub fn feed_rows(&mut self, rows: &[u16]) -> Result<u32> {
        let k = self.d.hidden;
        ensure!(self.d.rows_input, "not a model with embedding input");
        ensure!(!rows.is_empty() && rows.len().is_multiple_of(k), "embedding rows: {} values, {k} a row", rows.len());
        let n = rows.len() / k;
        ensure!(self.host_pos + n <= self.d.ctx, "context limit {} reached", self.d.ctx);
        let mut tok = 0;
        for c in rows.chunks(if n > FEW { PF_TOKENS } else { 1 } * k) {
            let VMat::Bf { buf, .. } = &mut self.embed else { bail!("embedding input") };
            let c: &[u8] = bytemuck::cast_slice(c);
            buf.host_mut().context("embedding input: not mapped")?[..c.len()].copy_from_slice(c);
            tok = self.feed(&(0..(c.len() / k / 2) as u32).collect::<Vec<_>>())?;
        }
        Ok(tok)
    }

    /// The last position's hidden state after the final norm (BF16), rounded as in transformers.
    pub fn hidden(&self) -> Result<Vec<u16>> {
        ensure!(!self.d.q35 && !self.d.sandwich && !self.d.norm_once && self.d.norm_groups == 1, "hidden state: pre-norm Llama layers only");
        let r = self.rows.as_ref().context("not a model with embedding input")?;
        let h: Vec<u16> = bytemuck::pod_collect_to_vec(&r.h.host().unwrap()[..self.d.hidden * 2]);
        let h: Vec<f32> = h.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        Ok(crate::tts::host::rms_norm(&h, &r.norm, self.d.eps))
    }

    /// More lm_heads of the shape of the model's own, which becomes head 0.
    pub fn add_heads(&mut self, heads: Vec<Vec<u16>>) -> Result<()> {
        let (n, k) = (self.d.vocab, self.d.hidden);
        let own = self.lm_head.as_ref().context("add_heads: an untied lm_head")?;
        ensure!(self.d.hp == k, "add_heads: an unpadded lm_head");
        // (Coded as the first one: the recorded commands name the kernel.)
        let (hz, warps) = (own.hz(), self.vk.cores as usize * WG_PER_CORE * 8);
        for v in heads {
            ensure!(v.len() == n * k, "lm_head of {} values, expected {n} x {k}", v.len());
            let m = load::upload_mat(&self.vk, v, k, hz, warps)?;
            self.weight_bytes += m.bytes();
            self.heads.push(m);
        }
        Ok(())
    }

    /// The lm_head of the next steps.
    pub fn set_head(&mut self, i: usize) -> Result<()> {
        if i == self.head {
            return Ok(());
        }
        ensure!(i <= self.heads.len(), "no lm_head {i}");
        let w = if i == 0 { self.lm_head.as_ref().unwrap() } else { &self.heads[i - 1] }.addr();
        let at = self.labels.iter().position(|&l| l == "lm_head").context("no lm_head op")?;
        self.ops[at].w = w;
        self.vk.write_at(&self.table, at * size_of::<VkOp>(), &self.ops[at..at + 1])?;
        self.head = i;
        Ok(())
    }
}
