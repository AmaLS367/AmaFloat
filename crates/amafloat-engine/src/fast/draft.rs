//! Draft model hooks: residual captures, DFlash, Gemma Assistant, and built-in MTP head.
use super::*;

/// Which capture rows `FastModel::captures` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapBuf {
    /// The last decode step (row 0) or verify (a row per checked token).
    Step,
    /// The last batched prefill chunk (a row per prompt token of the chunk).
    Prefill,
}

impl FastModel {
    /// One MTP step (`MtpHead`) on the activation buffers of `ab`: hidden `h_in` normed with
    /// `norm_in` (the final norm, or the head's own for chained drafts), token id at `tok`,
    /// entry slot at `pos`. Scratch: h2, act, proj; the head's residual stream is `tmp`. With
    /// `head`, the draft lm_head writes the draft to ab.mtok (and increments ab.mpos).
    pub(super) fn mtp_ops(
        &self,
        ab: &Acts,
        h_in: u64,
        norm_in: u64,
        tok: u64,
        pos: u64,
        head: bool,
        pv: u64,
        pi: u64,
        done: u64,
    ) -> (Vec<Op>, Vec<&'static str>) {
        let t = self.mtp.as_ref().unwrap();
        let s = &self.stream;
        let c = &self.d;
        let a = |x: &CudaSlice<f32>| x.device_ptr(s).0;
        let (hidden, eps) = (c.hidden as i32, c.eps);
        let norm = |x: u64, y: u64, w: u64| Op { ty: OP_NORM, k: hidden, f0: eps, x, y, p: [0, 0, w, 0, 0, 0, 0], ..Default::default() };
        let mut ops = vec![
            norm(h_in, ab.h2, norm_in),
            norm(ab.h2, ab.act, a(&t.norm_h)),
            Op {
                ty: OP_GEMV,
                in_mode: IN_EMBED,
                out_mode: OUT_BF16,
                n: hidden,
                k: hidden,
                f0: eps,
                w: t.fc_e.ptr(s),
                x: self.embed.as_ref().unwrap().ptr(s),
                y: ab.tmp,
                p: [tok, ab.proj, a(&t.norm_e), 0, 0, 0, 0],
                ..Default::default()
            },
            Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_RES, n: hidden, k: hidden, w: t.fc_h.ptr(s), x: ab.act, y: ab.tmp, ..Default::default() },
            Op {
                ty: OP_GEMV,
                in_mode: IN_RMS,
                out_mode: OUT_BF16,
                n: t.attn.n_in,
                k: hidden,
                f0: eps,
                w: t.attn.w_in.ptr(s),
                x: ab.tmp,
                y: ab.proj,
                p: [0, 0, a(&t.ln1), 0, 0, 0, 0],
                ..Default::default()
            },
            Op {
                ty: OP_ATTN,
                n: MAX_CONTEXT as i32,
                i0: c.nh as i32,
                i1: c.nkv as i32,
                i2: c.rd as i32,
                f0: eps,
                f1: 1.0 / (c.hd as f32).sqrt(),
                f2: c.rope_scale,
                x: ab.proj,
                y: ab.act,
                p: [a(&t.attn.q_w1), a(&t.attn.k_w1), a(&self.inv_freq), pos, t.attn.kc.device_ptr(s).0, t.attn.vc.device_ptr(s).0, 0],
                sp: ATTN_PARTS as i32,
                part: self.attn_part.as_ref().map_or(0, |b| b.device_ptr(s).0),
                ..Default::default()
            },
            Op {
                ty: OP_GEMV,
                in_mode: IN_PLAIN,
                out_mode: OUT_RES,
                n: hidden,
                k: (c.nh * c.hd) as i32,
                w: t.attn.w_out.ptr(s),
                x: ab.act,
                y: ab.tmp,
                ..Default::default()
            },
            Op {
                ty: OP_GEMV,
                in_mode: IN_RMS,
                out_mode: OUT_BF16,
                n: 2 * c.ip as i32,
                k: hidden,
                f0: eps,
                w: t.w_gate_up.ptr(s),
                x: ab.tmp,
                y: ab.proj,
                p: [0, 0, a(&t.ln2), 0, 0, 0, 0],
                ..Default::default()
            },
            Op {
                ty: OP_GEMV,
                in_mode: IN_SWIGLU,
                out_mode: OUT_RES,
                n: hidden,
                k: c.ip as i32,
                w: t.w_down.ptr(s),
                x: ab.proj,
                y: ab.tmp,
                ..Default::default()
            },
        ];
        let mut labels = vec!["mtp.norm", "mtp.norm", "mtp.fc_e", "mtp.fc_h", "mtp.in_proj", "mtp.attn", "mtp.o_proj", "mtp.gate_up", "mtp.down"];
        if head {
            ops.push(Op {
                ty: OP_GEMV,
                in_mode: IN_RMS,
                out_mode: OUT_LOGITS,
                n: t.vocab as i32,
                k: hidden,
                f0: eps,
                w: t.head.as_ref().or(self.lm_head.as_ref()).or(self.embed.as_ref()).unwrap().ptr(s),
                x: ab.tmp,
                y: ab.dlog,
                p: [ab.mtok, ab.mpos, a(&t.norm), pv, pi, done, 0],
                ..Default::default()
            });
            labels.push("mtp.lm_head");
        }
        (ops, labels)
    }

    /// Capture the residual stream after the unrolled layers `ids` (Nanbeige loops count
    /// every pass) in every op table, for a draft model. Call before `enable_mega`.
    pub fn enable_capture(&mut self, ids: &[usize]) -> Result<()> {
        ensure!(self.mega.is_none(), "enable_capture after enable_mega");
        let c = &self.d;
        ensure!(c.llama && (!c.sandwich || c.muse.is_some()) && self.gemma.is_none(), "layer captures need a pre-norm Llama-like or Muse Glimmer model");
        ensure!(!c.sandwich || !self.shard.split(), "Muse Glimmer: layer captures on one GPU only");
        ensure!(self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_))), "layer captures need attention-only layers");
        let n = if self.shard.split() { self.shard.total } else { self.layers.len() } * c.loops;
        // (A sandwich layer's output is formed by the next layer: not the last one's.)
        let n = n - c.sandwich as usize;
        if let Some(&m) = ids.iter().find(|&&i| i >= n) {
            anyhow::bail!("capture layer {m}: the model has {n} (unrolled) layers");
        }
        self.cap_ids = ids.to_vec();
        self.cap_step = if ids.is_empty() { None } else { Some(self.stream.alloc_zeros(CAP_TOKENS * ids.len() * c.hidden)?) };
        Ok(())
    }

    /// The capture rows of the last decode step / verify (`Step`) or prefill chunk
    /// (`Prefill`): `rows` x `[capture id][hidden]` BF16.
    pub fn captures(&self, which: CapBuf, rows: usize) -> Result<Vec<u16>> {
        let buf = match which {
            CapBuf::Step => self.cap_step.as_ref(),
            CapBuf::Prefill => self.cap_pf.as_ref(),
        }
        .context("no capture rows (enable_capture, batched prefill)")?;
        let n = rows * self.cap_ids.len() * self.d.hidden;
        ensure!(n <= buf.len(), "{rows} capture rows: the buffer holds {}", buf.len() / (self.cap_ids.len() * self.d.hidden));
        Ok(self.stream.clone_dtoh(&buf.slice(..n))?)
    }

    /// Device address and row width (values) of the capture rows, for a draft model's append.
    pub fn capture_ptr(&self, which: CapBuf) -> Option<(u64, usize)> {
        let buf = match which {
            CapBuf::Step => self.cap_step.as_ref(),
            CapBuf::Prefill => self.cap_pf.as_ref(),
        }?;
        Some((buf.device_ptr(&self.stream).0, self.cap_ids.len() * self.d.hidden))
    }

    /// The CUDA context and stream (a draft model runs on the same stream).
    pub fn cuda(&self) -> (Arc<CudaContext>, Arc<CudaStream>) {
        (self._ctx.clone(), self.stream.clone())
    }

    /// Load the DFlash drafter (`w`: its tensors) and feed it the captures from the next token on
    /// (its target layers captured: `enable_capture`). It reads this model's embedding and
    /// lm_head; `head`: the BF16 lm_head where another GPU has it (`needs_head`).
    pub fn attach_dflash(&mut self, cfg: crate::dflash::DflashConfig, w: &HashMap<String, RawTensor>, head: Option<&[u16]>) -> Result<()> {
        use crate::dflash::{Dflash, Head, HzHead};
        ensure!(self.mega.is_some(), "a DFlash draft model needs the megakernel");
        ensure!(self.cap_ids == cfg.target_layer_ids, "the captured layers are not the draft model's");
        ensure!(self.host_pos == 0, "attach_dflash at position {}", self.host_pos);
        let layers = if self.shard.split() { self.shard.total } else { self.layers.len() } * self.d.loops;
        cfg.check_target(self.d.hidden, self.d.vocab, layers)?;
        let t = self.spec_tokens();
        let s = self.stream.clone();
        let head = if self.needs_head() {
            let v = head.context("--dflash: the lm_head is on another GPU")?;
            ensure!(v.len() == cfg.vocab * cfg.hidden, "target lm_head: {} values, expected {} x {}", v.len(), cfg.vocab, cfg.hidden);
            Head::Own(s.clone_htod(v)?)
        } else {
            match self.lm_head.as_ref().or(self.embed.as_ref()).context("no lm_head")?.inner() {
                Mat::Bf(m) if self.d.hp == self.d.hidden => Head::Bf16(m.device_ptr(&s).0),
                Mat::Hz(_) => {
                    let o = self.mega.as_ref().and_then(|m| m.host.0.iter().find(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS));
                    let sp = self.spec.as_ref().context("--dflash with --hz needs the verify build (AMAF_SPEC_DBG=1 prints why it is off)")?;
                    Head::Hz(HzHead::new(&s, &sp.module, t, self.sms, o.context("no lm_head op")?)?)
                }
                _ => anyhow::bail!("--dflash: weights in BF16 or --hz only"),
            }
        };
        let embed = self.draft_embed()?;
        let hz = matches!(embed, crate::assist::Embed::Hz { .. });
        let max_ctx = self.d.ctx + cfg.block;
        // Without a verify build nobody drafts.
        let d = Dflash::sharing(&self._ctx, &s, cfg, w, embed, head, max_ctx, t.saturating_sub(1), hz)?;
        self.dflash = Some(Box::new(d));
        Ok(())
    }

    /// Whether `attach_dflash` needs a copy of the lm_head: it is on another GPU.
    pub fn needs_head(&self) -> bool {
        !self.shard.head
    }

    /// The embedding for a draft model.
    fn draft_embed(&self) -> Result<crate::assist::Embed> {
        use crate::assist::Embed;
        let (s, k) = (&self.stream, self.d.hp);
        Ok(match self.embed.as_ref().context("no embedding")?.inner() {
            Mat::Bf(w) => Embed::Bf16 { w: w.device_ptr(s).0, k },
            Mat::Hz(h) => {
                let f = self.mega.as_ref().and_then(|m| m.embed_row.clone()).context("no hz_embed in this megakernel build")?;
                f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, hz_row_smem(k) as i32)?;
                Embed::Hz { desc: h.desc.device_ptr(s).0, k, f }
            }
            _ => anyhow::bail!("a draft model: weights in BF16 or --hz only"),
        })
    }

    /// Load the Gemma 4 assistant in `dir`: `assist_drafts` drafts with it.
    pub fn attach_assistant(&mut self, dir: &std::path::Path) -> Result<()> {
        use crate::assist::{Assistant, Kv, Target};
        let g = self.gemma.as_ref().context("the assistant is a draft model for Gemma 4")?;
        ensure!(!self.shard.split() && !self.kvz_on && self.lanes.is_none(), "the assistant: one GPU, no --kvz, no --parallel");
        let m = self.mega.as_ref().context("the assistant needs the megakernel")?;
        let s = self.stream.clone();
        // The last layer of each kind (its cache may be an earlier layer's).
        let kv = |global: bool| -> Result<Kv> {
            let o = m.host.0.iter().rev().find(|o| o.ty == OP_ATTN_G && (o.k == 0) == global).context("the assistant needs sliding and global layers")?;
            Ok(Kv { k: o.p[4], v: o.p[5], heads: o.i1 as usize, hd: o.i2 as usize, rows: o.n as usize, window: o.k as usize, inv_freq: o.p[2] })
        };
        let head = m.host.0.iter().find(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS).context("no lm_head op")?;
        let embed = self.draft_embed()?;
        let t = Target {
            hidden: self.d.hidden,
            vocab: self.d.vocab,
            ctx: self.d.ctx,
            eps: head.f0,
            final_norm: head.p[2],
            embed_scale: g.embed_scale,
            embed,
            sliding: kv(false)?,
            global: kv(true)?,
        };
        self.assist = Some(Box::new(Assistant::load(&self._ctx, &s, dir, t)?));
        self.assist_src = None;
        Ok(())
    }

    /// Whether `verify` of one draft takes a 2-token pass.
    pub fn has_pair_verify(&self) -> bool {
        self.spec_pair.is_some()
    }

    pub fn has_assistant(&self) -> bool {
        self.assist.is_some()
    }

    /// Drafts `from .. n` after `prev` (the token the last step / verify returned) from the
    /// assistant, with their probabilities (`from` > 0: go on after the last call's); none if the
    /// context changed since.
    pub fn assist_drafts(&mut self, prev: u32, from: usize, n: usize) -> Result<Vec<(u32, f32)>> {
        let (Some(a), Some((h, pos))) = (self.assist.as_mut(), self.assist_src) else { return Ok(Vec::new()) };
        if pos != self.host_pos {
            return Ok(Vec::new());
        }
        a.drafts(prev, pos, h, from, n)
    }

    pub fn dflash(&self) -> Option<&crate::dflash::Dflash> {
        self.dflash.as_deref()
    }

    /// Append `rows` capture rows of positions `pos0 ..` to the drafter's context. A drafter
    /// ahead of `pos0` (after a rewind) is cut back first; one behind it (after `restore`) is
    /// left out of step: it drafts nothing until `reset`.
    pub(super) fn df_append(&mut self, which: CapBuf, rows: usize, pos0: usize) -> Result<()> {
        let Some((ptr, _)) = self.capture_ptr(which) else { return Ok(()) };
        let Some(d) = self.dflash.as_mut() else { return Ok(()) };
        if d.len() > pos0 {
            d.truncate(pos0);
        }
        if d.len() == pos0 && rows > 0 {
            d.append(ptr, rows, pos0)?;
        }
        Ok(())
    }

    /// Draft tokens after `prev` (the token the last step / verify returned) from the DFlash
    /// drafter: as many as a verify checks, or none without a drafter in step with the position.
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        let pos = self.host_pos;
        let Some(d) = self.dflash.as_mut() else { return Ok(Vec::new()) };
        if d.len() != pos || pos + d.cfg.block > self.d.ctx {
            return Ok(Vec::new());
        }
        d.propose(prev, pos)
    }

    /// A decode step's table ran, `host_pos` is after it: its MTP draft is mtok[0], its residual
    /// in tmp; the assistant starts from the residual lm_head stored.
    pub(super) fn mtp_after_step(&mut self) {
        if self.assist.is_some()
            && let Some(o) = self.mega.as_ref().and_then(|m| m.host.0.iter().find(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS))
        {
            self.assist_src = Some((o.s[1], self.host_pos));
        }
        let at = |b: &CudaSlice<u16>| b.device_ptr(&self.stream).0;
        let (tmp, h, tok) = (at(&self.tmp), at(&self.h), self.tok.device_ptr(&self.stream).0);
        if let Some(m) = self.mtp.as_mut() {
            let dlog = m.dlogits.device_ptr(&self.stream).0;
            m.src = Some(MtpSrc { tmp, i: 0, h, tok, dlog });
        }
    }

    /// Whether this model drafts with an MTP head (`mtp_drafts`).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() && self.mega.is_some()
    }

    /// The draft the last step / verify left after `prev` (None: the greedy token) and its
    /// probability among the draft head's tokens. Before `mtp_drafts`, whose chain reuses the
    /// logits; none when `prev` is not the token the draft follows.
    pub fn mtp_first(&mut self, prev: Option<u32>) -> Result<Option<(u32, f32)>> {
        let Some(t) = self.mtp.as_ref().filter(|_| self.mega.is_some()) else { return Ok(None) };
        let Some(MtpSrc { i, tok, dlog, .. }) = t.src else { return Ok(None) };
        self._ctx.bind_to_thread()?;
        let (mut greedy, mut l) = ([0u32], vec![0f32; t.vocab]);
        // SAFETY: live device buffers of these lengths; the copies are synchronous.
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(&mut greedy, tok)?;
            if prev.is_some_and(|p| p != greedy[0]) {
                return Ok(None);
            }
            cudarc::driver::result::memcpy_dtoh_sync(&mut l, dlog)?;
        }
        let d = self.stream.clone_dtoh(&t.mtok.slice(i..i + 1))?[0];
        Ok(l.get(d as usize).map(|&top| (d, top_probability(&l, top))))
    }

    /// Up to `n` (at most `MTP_CHAIN`) draft tokens after the last returned token from the MTP
    /// head: the last step's / verify's own draft, then chained head steps (one launch).
    pub fn mtp_drafts(&mut self, n: usize) -> Result<Vec<u32>> {
        self.mtp_drafts_after(None, n)
    }

    /// `mtp_drafts` after `prev`, chosen from the last logits in any way (None: the greedy
    /// token). The run's own draft follows the greedy token: after another one the head starts
    /// over from the hidden state (and rewrites its KV entry).
    pub fn mtp_drafts_after(&mut self, prev: Option<u32>, n: usize) -> Result<Vec<u32>> {
        let n = n.min(MTP_CHAIN);
        let Some(MtpSrc { tmp: src, i: mi, tok, .. }) = self.mtp.as_ref().and_then(|t| t.src) else { return Ok(Vec::new()) };
        if n == 0 || self.mega.is_none() {
            return Ok(Vec::new());
        }
        let s = self.stream.clone();
        self._ctx.bind_to_thread()?;
        if let Some(prev) = prev {
            let mut greedy = [0u32];
            // SAFETY: `tok` is a live device token id; the copy is synchronous.
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut greedy, tok)? };
            if greedy[0] != prev {
                return self.mtp_redo(prev, n);
            }
        }
        if n == 1 || self.host_pos + n > self.d.ctx {
            let t = self.mtp.as_ref().unwrap();
            return Ok(vec![s.clone_dtoh(&t.mtok.slice(mi..mi + 1))?[0]]);
        }
        if self.mtp.as_ref().unwrap().chain.is_none() {
            let chain = self.mtp_table(false)?;
            self.mtp.as_mut().unwrap().chain = Some(chain);
        }
        let tmp = self.tmp.device_ptr(&s).0;
        let t = self.mtp.as_mut().unwrap();
        // SAFETY: device-to-device copies within live allocations, on this stream.
        unsafe {
            if src != tmp {
                cudarc::driver::result::memcpy_dtod_async(tmp, src, self.d.hidden * 2, s.cu_stream())?;
            }
            cudarc::driver::result::memcpy_dtod_async(t.ctok.device_ptr(&s).0, t.mtok.device_ptr(&s).0 + 4 * mi as u64, 4, s.cu_stream())?;
        }
        s.memcpy_htod(&[(self.host_pos + 1) as i32], &mut t.cpos)?;
        self.launch_mtp(false)?;
        Ok(s.clone_dtoh(&self.mtp.as_ref().unwrap().ctok.slice(0..n))?)
    }

    /// Draft `n` tokens after `prev` from the last final hidden state, with a chain of its own.
    #[doc(hidden)]
    pub fn mtp_redo(&mut self, prev: u32, n: usize) -> Result<Vec<u32>> {
        ensure!((1..=MTP_CHAIN).contains(&n), "{n} drafts");
        let h = self.mtp.as_ref().and_then(|t| t.src).context("no step to draft after")?.h;
        if self.host_pos + MTP_CHAIN > self.d.ctx {
            return Ok(Vec::new());
        }
        if self.mtp.as_ref().unwrap().redo.is_none() {
            let redo = self.mtp_table(true)?;
            self.mtp.as_mut().unwrap().redo = Some(redo);
        }
        let s = self.stream.clone();
        let own = self.h.device_ptr(&s).0;
        if h != own {
            // SAFETY: a device-to-device copy within live allocations, on this stream.
            unsafe { cudarc::driver::result::memcpy_dtod_async(own, h, self.d.hidden * 2, s.cu_stream())? };
        }
        let t = self.mtp.as_mut().unwrap();
        s.memcpy_htod(&[prev], &mut t.ctok.slice_mut(0..1))?;
        s.memcpy_htod(&[self.host_pos as i32], &mut t.cpos)?;
        self.launch_mtp(true)?;
        Ok(s.clone_dtoh(&self.mtp.as_ref().unwrap().ctok.slice(1..=n))?)
    }

    /// The op table of `MtpHead::chain`, or of `MtpHead::redo`: (ops, their count, counters).
    pub(super) fn mtp_table(&self, redo: bool) -> Result<(CudaSlice<u8>, i32, CudaSlice<u32>)> {
        let s = &self.stream;
        let mut ab = Acts::of(self);
        let m = self.mega.as_ref().unwrap();
        let (pv, pi, done) = (m._pv.device_ptr(s).0, m._pi.device_ptr(s).0, m._done.device_ptr(s).0);
        let t = self.mtp.as_ref().unwrap();
        let (ct, cp, tn) = (t.ctok.device_ptr(s).0, t.cpos.device_ptr(s).0, t.norm.device_ptr(s).0);
        let mut ops = Vec::new();
        for k in 0..MTP_CHAIN - usize::from(!redo) {
            let (h, norm) = if redo && k == 0 { (ab.h, self.final_norm.device_ptr(s).0) } else { (ab.tmp, tn) };
            ab.mtok = ct + 4 * (k as u64 + 1);
            ab.mpos = cp;
            ops.extend(self.mtp_ops(&ab, h, norm, ct + 4 * k as u64, cp, true, pv, pi, done).0);
        }
        for op in ops.iter_mut().filter(|o| o.ty == OP_GEMV) {
            op.sp = split_slices(op.n as usize, op.k as usize, self.nw, self.split) as i32;
            if op.sp > 0 {
                op.part = self.split_part.as_ref().expect("split partials").device_ptr(s).0;
            }
        }
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops.as_slice())) };
        Ok((s.clone_htod(bytes)?, ops.len() as i32, s.alloc_zeros::<u32>(ops.len())?))
    }

    /// Run `MtpHead::chain` / `redo`: always the whole table (the kernel resets op counters by
    /// its length).
    pub(super) fn launch_mtp(&mut self, redo: bool) -> Result<()> {
        let s = self.stream.clone();
        let t = self.mtp.as_mut().unwrap();
        let (ops, nops, cnts) = if redo { t.redo.as_mut() } else { t.chain.as_mut() }.unwrap();
        let m = self.mega.as_mut().unwrap();
        let cfg = LaunchConfig { grid_dim: (m.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
        // SAFETY: the arguments of mega_step; the op table points at live buffers.
        unsafe {
            let null = 0u64;
            s.launch_builder(&m.func).arg(&*ops).arg(&*nops).arg(&mut m.bar).arg(&m.bar_base).arg(&null).arg(&mut *cnts).launch_cooperative(cfg)?;
        }
        m.bar_base += (*nops as u64 - 1) * m.grid as u64;
        Ok(())
    }
}

/// Softmax probability of the largest logit, `top` (those 16 below it do not count).
fn top_probability(l: &[f32], top: f32) -> f32 {
    1.0 / l.iter().filter(|&&x| x > top - 16.0).map(|&x| (x - top).exp()).sum::<f32>()
}
