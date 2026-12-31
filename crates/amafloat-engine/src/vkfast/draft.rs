//! Speculative verify, DFlash draft hooks, rewind, and snapshot save/restore.
use super::*;

impl VkModel {
    /// Tokens one `verify` checks (0: not available; AMAF_SPEC_DBG prints why).
    pub fn spec_tokens(&mut self) -> usize {
        if !self.spec_tried {
            self.spec_tried = true;
            match self.spec_setup() {
                Ok(s) => self.spec = Some(s),
                Err(e) if std::env::var_os("AMAF_SPEC_DBG").is_some() => eprintln!("speculative verify off: {e:#}"),
                Err(_) => {}
            }
        }
        self.spec.as_ref().map_or(0, |_| SPEC_T)
    }

    pub(super) fn spec_setup(&self) -> Result<VkSpec> {
        ensure!(self.gemma.is_none() && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_))), "needs attention-only layers");
        ensure!(self.kvz.is_none(), "not with --kvz");
        VkSpec::new(&self.vk, &self.verify_body, &self.token_acts(), self.state.addr, self.embed_rows(), &[])
    }

    /// The activation buffers a pass over several tokens holds a copy of per token.
    pub(super) fn token_acts(&self) -> Vec<Act> {
        let mut acts = vec![&self.h, &self.h2, &self.tmp, &self.proj, &self.act, &self.ebuf, &self.logits];
        acts.extend(self.cap.as_ref());
        acts.extend(self.xstage.as_ref());
        if let Some(g) = &self.gemma {
            acts.extend([&g.raw, &g.buf, &g.tmp]);
        }
        acts.iter().map(|b| Act { addr: b.addr, size: b.size as usize, host: false }).collect()
    }

    /// The Huffman embedding and the buffer its row is decoded into.
    pub(super) fn embed_rows(&self) -> Option<(&HgemvGpu, u64)> {
        match &self.embed {
            VMat::Hz { g, .. } => Some((g, self.ebuf.addr)),
            _ => None,
        }
    }

    /// Speculative step: feed `prev` and the guesses `drafts` (at most `spec_tokens() - 1`),
    /// return the greedy tokens that follow, identical to as many `step` calls.
    pub fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        self.verify_with(prev, drafts, None)
    }

    /// `verify` with the tokens picked by `choose` from the logits (None: greedy).
    pub fn verify_with(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        ensure!(self.spec_tokens() > 0, "speculative verify not available");
        let p0 = self.host_pos;
        ensure!(p0 + SPEC_T <= self.d.ctx, "context full ({} positions)", self.d.ctx);
        let mut ids = vec![prev];
        ids.extend(drafts.iter().take(SPEC_T - 1));
        ids.resize(SPEC_T, *ids.last().unwrap());
        let sp = self.spec.as_ref().unwrap();
        let y = sp.run(&self.vk, &ids, p0)?;
        let out = accept(&ids, drafts.len(), &y, choose, |i| sp.read(&self.vk, self.logits.addr, i, self.d.vocab))?;
        let a = out.len();
        self.host_pos = p0 + a;
        self.df_append(Rows::Verify, a, p0)?;
        self.vk.write_at(&self.state, 0, &[out[a - 1], self.host_pos as u32])?;
        Ok(out)
    }

    /// Capture the residual stream after the unrolled layers `ids` (loops count every
    /// pass) in every graph, for a draft model. Call before the first token.
    pub fn enable_capture(&mut self, ids: &[usize]) -> Result<()> {
        ensure!(self.host_pos == 0, "enable_capture at position {}", self.host_pos);
        ensure!(
            !self.d.q35 && self.gemma.is_none() && (!self.d.sandwich || self.d.muse.is_some()) && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_))),
            "layer captures need a pre-norm Llama-like or Muse Glimmer model"
        );
        // (A sandwich layer's output is formed by the next layer: not the last one's.)
        let n = self.layers.len() * self.d.loops - self.d.sandwich as usize;
        if let Some(&m) = ids.iter().find(|&&i| i >= n) {
            bail!("capture layer {m}: the model has {n} (unrolled) layers");
        }
        self.cap_ids = ids.to_vec();
        self.cap = (!ids.is_empty()).then(|| self.vk.alloc(ids.len() * self.d.hidden * 2)).transpose()?;
        self.spec = None;
        self.spec_tried = false;
        self.build()
    }

    /// Load the DFlash drafter (`w`: its tensors) and feed it the captures from the next token on
    /// (its target layers captured: `enable_capture`). It reads this model's embedding and lm_head.
    pub fn attach_dflash(&mut self, cfg: DflashConfig, w: &HashMap<String, RawTensor>) -> Result<()> {
        ensure!(self.cap_ids == cfg.target_layer_ids, "the captured layers are not the draft model's");
        ensure!(self.host_pos == 0, "attach_dflash at position {}", self.host_pos);
        let max_ctx = self.d.ctx + cfg.block;
        cfg.check_target(self.d.hidden, self.d.vocab, self.layers.len() * self.d.loops)?;
        let head = self.verify_body.iter().find(|b| b.op.ty == OP_GEMV && b.op.out_mode == OUT_LOGITS).context("no lm_head op")?;
        let head = if self.op_mat_hz(&head.op) { VkHead::Hz(head) } else { VkHead::Bf16(head.op.w) };
        let embed = match self.embed.inner() {
            VMat::Hz { g, .. } => VkEmbed::Hz(g),
            m => VkEmbed::Bf16 { w: m.addr(), k: self.d.hp },
        };
        let d = VkDflash::sharing(&self.vk, cfg, w, embed, head, max_ctx, SPEC_T - 1)?;
        self.dflash = Some(Box::new(d));
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Append `rows` capture rows of positions `pos0 ..` to the drafter's context. A drafter
    /// ahead of `pos0` (after a rewind) is cut back first; one behind it (after `restore`) is
    /// left out of step: it drafts nothing until `reset`.
    pub(super) fn df_append(&mut self, which: Rows, rows: usize, pos0: usize) -> Result<()> {
        let Some(d) = self.dflash.as_mut() else { return Ok(()) };
        let cap = self.cap.as_ref().context("no capture rows")?;
        let buf = match which {
            Rows::Step => Some(cap),
            Rows::Prefill => self.pf.as_mut().and_then(|p| p.rows(cap.addr)).map(|b| &*b),
            Rows::Verify => self.spec.as_ref().and_then(|s| s.rows(cap.addr)),
        }
        .context("no capture rows")?;
        d.catch_up(&self.vk, buf, row_stride(cap.size as usize), rows, pos0)
    }

    /// Draft tokens after `prev` (the token the last step / verify returned) from the DFlash
    /// drafter: as many as a verify checks, or none without a drafter in step with the position.
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        let pos = self.host_pos;
        self.dflash.as_mut().map_or(Ok(Vec::new()), |d| d.drafts(&self.vk, prev, pos))
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        if let Some(r) = &self.rows {
            return Ok(r.logits());
        }
        self.vk.read(&self.logits, self.d.vocab)
    }

    /// Back to position `p` (the KV cache past it is overwritten as decoding continues).
    pub fn rewind(&mut self, p: usize) -> Result<()> {
        ensure!(self.can_rewind(), "rewind: the model has recurrent state");
        ensure!(p <= self.host_pos, "rewind forward");
        self.host_pos = p;
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(p);
        }
        let b = self.vk.read::<u32>(&self.state, 1)?;
        self.vk.write_at(&self.state, 0, &[b[0], p as u32])?;
        if let Some(k) = &self.kvz
            && k.stale(&self.vk)?
        {
            self.kvz_compact()?;
        }
        Ok(())
    }

    /// KV caches as (buffer, KV heads, head_dim), each [heads][ctx][head_dim] bf16; Gemma's
    /// KV-shared layers left out.
    pub(super) fn kv_bufs(&self) -> Vec<(&Buffer, usize, usize)> {
        let (nkv, hd) = (self.d.nkv, self.d.hd);
        let mut v = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                Mixer::Std(a) => a.kv.iter().for_each(|(k, vv)| v.extend([(k, nkv, hd), (vv, nkv, hd)])),
                Mixer::Gated(a) => v.extend([(&a.kc, nkv, hd), (&a.vc, nkv, hd)]),
                Mixer::Gemma(a) => {
                    if let Some((k, vv)) = &a.kv {
                        v.extend([(k, nkv, a.hd), (vv, nkv, a.hd)]);
                    }
                }
                Mixer::Delta(_) | Mixer::Conv(_) => {}
            }
        }
        v
    }

    /// Recurrent state (f32): DeltaNet conv rings and states, LFM3 conv rings.
    pub(super) fn state_bufs(&self) -> Vec<&Buffer> {
        let mut v = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                Mixer::Delta(dl) => v.extend([&dl.ring, &dl.state]),
                Mixer::Conv(cv) => v.push(&cv.ring),
                _ => {}
            }
        }
        v
    }

    /// The state after the tokens fed so far (KV rows up to the position, recurrent state).
    pub fn save(&mut self) -> Result<Snapshot> {
        let (p, ctx) = (self.host_pos, self.d.ctx);
        let mut kv = Vec::new();
        let pool = self.kvz.as_ref().map(|k| k.rows(&self.vk)).transpose()?;
        for (b, nkv, hd) in self.kv_bufs() {
            kv.push(save_kv(&self.vk, b, Layout { heads: nkv, ctx, hd }, p, pool.as_deref())?);
        }
        let mut state = Vec::new();
        for b in self.state_bufs() {
            state.push(StateBuf::pack(self.vk.read::<f32>(b, b.size as usize / 4)?));
        }
        Ok(Snapshot::new(p, kv, state))
    }

    /// Load a state saved by `save` on this model.
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let ctx = self.d.ctx;
        let r = s.reader();
        ensure!(r.len() == (self.kv_bufs().len(), self.state_bufs().len()) && s.pos <= ctx, "snapshot of another model");
        // KVZ: the other lanes' overflow rows stay, this one's are appended.
        self.host_pos = 0;
        let mut pool = match (&self.kvz, &self.lanes) {
            (Some(_), Some(_)) => Some(self.kvz_compact()?),
            (k, _) => k.is_some().then(Vec::new),
        };
        let (kvb, stb) = (self.kv_bufs(), self.state_bufs());
        for (i, (b, nkv, hd)) in kvb.into_iter().enumerate() {
            restore_kv(&self.vk, b, Layout { heads: nkv, ctx, hd }, s.pos, &r.kv(i)?, pool.as_mut())?;
        }
        for (i, b) in stb.into_iter().enumerate() {
            self.vk.write(b, &r.state(i)?)?;
        }
        if let (Some(k), Some(rows)) = (self.kvz.as_mut(), &pool) {
            k.replace(&self.vk, rows)?;
        }
        self.host_pos = s.pos;
        // The snapshot has no draft context: no drafts until the next reset.
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(0);
        }
        let t = self.vk.read::<u32>(&self.state, 1)?;
        self.vk.write_at(&self.state, 0, &[t[0], s.pos as u32])
    }
}
