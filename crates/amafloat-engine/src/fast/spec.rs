//! Speculative draft verification (`_spec` megakernel builds).
use super::*;

/// Speculative verify: one megakernel launch runs `t` tokens (the `_spec` builds: every GEMV
/// reads its weights once for all of them, in the decode order, so each token's logits are
/// bit-identical to a decode step's). Per token an activation region (`ts` bytes: h, h2,
/// tmp, proj, act, logits, argmax partials); the non-GEMV ops run token by token in order.
pub(super) struct Spec {
    pub(super) phases: Vec<pipeline::Phase>,
    pub(super) ts: usize,
    pub(super) offsets: Vec<usize>,
    pub(super) t: usize,
    pub(super) func: CudaFunction,
    pub(super) ops: CudaSlice<u8>,
    /// `ops` on the host, and the token each belongs to (None: a GEMV or DeltaNet op, for all).
    pub(super) host: Vec<Op>,
    pub(super) who: Vec<Option<usize>>,
    /// Offset of the logits in a token's region.
    pub(super) logits: usize,
    pub(super) nops: i32,
    pub(super) grid: u32,
    pub(super) smem: u32,
    pub(super) cnts: CudaSlice<u32>,
    pub(super) _region: CudaSlice<u8>,
    pub(super) _split_part: Option<CudaSlice<f32>>,
    /// Global staging of the GEMVs beyond shared memory (`Op::xg`).
    pub(super) _xg: Option<CudaSlice<u8>>,
    pub(super) module: Arc<CudaModule>,
    /// Input ids; lm_head overwrites each with the argmax after it.
    pub(super) tok: CudaSlice<u32>,
    /// Positions (lm_head increments them; rewritten every verify).
    pub(super) pos: CudaSlice<i32>,
    /// DeltaNet layers: (layer, states after tokens 0 .. t - 2, rings after tokens 0 .. t - 1);
    /// the last token's state is written to the layer's own.
    pub(super) snaps: Vec<(usize, CudaSlice<f32>, CudaSlice<f32>)>,
    /// Per token: its MTP residual (the region's tmp) and final hidden state.
    pub(super) mtp_tmp: Vec<(u64, u64, u64)>,
    /// AMAF_SPEC_PROF: per-op timestamps and labels, summed over verifies.
    pub(super) prof: Option<(CudaSlice<u64>, Vec<&'static str>, Vec<f64>, usize)>,
}

impl FastModel {
    /// Keep at most `bytes` of a verify GEMV's staged inputs in shared memory (the rest in
    /// global memory, `_xg` builds), as on a GPU with less shared memory. Before `spec_tokens`.
    pub fn set_spec_xcap(&mut self, bytes: usize) {
        self.spec_xcap = Some(bytes);
    }

    /// Tokens a `verify` call checks (`SPEC_T`), or 0 when this model cannot verify: needs the
    /// megakernel and a compatible verify build
    /// (AMAF_SPEC_DBG prints why not).
    pub fn spec_tokens(&mut self) -> usize {
        if self.split_bits.is_some() {
            return 0; // drafts and checks by itself
        }
        if !self.spec_tried {
            self.spec_tried = true;
            if let Err(e) = self.spec_setup()
                && std::env::var_os("AMAF_SPEC_DBG").is_some()
            {
                eprintln!("speculative verify off: {e:#}");
            }
        }
        self.spec.as_ref().map_or(0, |s| s.t)
    }

    pub(super) fn spec_setup(&mut self) -> Result<()> {
        self.spec = Some(self.spec_build(SPEC_T)?);
        // Only a speed-up: without it a single draft takes the full verify.
        self.spec_pair = if self.assist.is_some() || self.mtp.is_some() { self.spec_build(2).ok() } else { None };
        Ok(())
    }

    /// Recurrent layers, and the bytes of one's projection row.
    pub(super) fn keep_row(&self) -> (usize, usize) {
        let rows = self.layers.iter().filter(|l| l.mixer.recurrent()).map(|l| l.mixer.mats().2 as usize * 2);
        (rows.clone().count(), rows.max().unwrap_or(0).next_multiple_of(256))
    }

    /// The verify build of `want` tokens: `_spec` (`SPEC_T`), or `_spec2` (2, for `batch_step`:
    /// no global staging).
    pub(super) fn spec_build(&mut self, want: usize) -> Result<Spec> {
        ensure!(!self.on_cpu(), "the CPU computes some layers (--offload-mode)");
        ensure!(
            self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_) | Mixer::Attn(_) | Mixer::Delta(_) | Mixer::Conv(_))),
            "needs attention, DeltaNet or conv layers"
        );
        let m = self.mega.as_ref().context("needs the megakernel")?;
        // KVZ: mega_hz2_kvz -> mega_hz2_spec_kvz (build.rs appends _kvz to every build).
        let (main, tag) = (want == SPEC_T, if want == SPEC_T { "_spec".to_string() } else { format!("_spec{want}") });
        let name = match m.build.strip_suffix("_kvz") {
            Some(b) => format!("{b}{tag}_kvz"),
            None => format!("{}{tag}", m.build),
        };
        let ptx = mega_ptx(&name).ok_or_else(|| anyhow::anyhow!("no verify build {name}"))?;
        // AMAF_SPEC_T: tokens of an AMAF_SPEC_PTX build compiled with another SPEC.
        let env = |k: &str| std::env::var(k).ok().filter(|_| main);
        let t = env("AMAF_SPEC_T").and_then(|v| v.parse().ok()).unwrap_or(want);
        // LFM3 conv rings (16 slots, slot = pos % 16) are not rolled back: a rejected token's
        // slot is rewritten before any later token reads it while width + t - 3 < 16.
        ensure!(
            !self.layers.iter().any(|l| matches!(l.mixer, Mixer::Conv(_))) || self.d.conv_width + t <= 18,
            "conv width {} too wide for {t}-token verify",
            self.d.conv_width
        );
        ensure!(self.cap_step.is_none() || t <= CAP_TOKENS, "{t}-token verify: captures hold {CAP_TOKENS}");
        let (s, c) = (self.stream.clone(), self.d.clone());
        // AMAF_SPEC_PTX: an alternative build of the same kernel (A/B tests).
        let alt = env("AMAF_SPEC_PTX").map(std::fs::read_to_string).transpose()?;
        let mut module = load_ptx(&self._ctx, alt.as_deref().unwrap_or(ptx))?;
        let mut func = module.load_function("mega_step")?;
        // Shared memory: SPEC_T packed inputs of the widest K, the embedding GEMV's (K = hp) plus
        // the Huffman embedding row's scratch past them, or the attention ops' needs.
        let one = self.mega_ops(&Acts::default(), 0, 0, 0).0;
        let erow = if self.hz { c.hp * 2 + 32 * 4 * ((4 * c.hp / 8).div_ceil(32) * 2 + 5) + 512 } else { 0 };
        // attn_std_op: 512 + 64 + 2048 floats; attn_std_pair (KVZ): 768 + 64 + 2048;
        // attn_g_op (Gemma 4, head_dim 512): 1088 + 8 * 512; attn_g_pair (KVZ): 3 * 512 + 64 + 8 * 512.
        let att = if self.gemma.is_some() { 3 * 512 + 64 + 8 * 512 } else { 768 + 64 + 2048 };
        let other = (t * c.hp * 2 + erow).max(att * 4);
        let shared_of = |f: &CudaFunction| -> Result<usize> { Ok(f.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as usize) };
        let limit = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        // Staged inputs a GEMV may keep in shared memory (AMAF_SPEC_XCAP / set_spec_xcap: less,
        // as on a smaller GPU). The GEMVs beyond it (the MLP down projection of a wide FFN:
        // Nanbeige 4.3's 4 x 10752 bf16 on sm_75) stage their last tokens in global memory, in
        // the _xg builds; the sums keep their order (bit-identical).
        let xcap_of = |fixed: usize| {
            let env = std::env::var("AMAF_SPEC_XCAP").ok().and_then(|v| v.parse().ok());
            (limit - fixed.min(limit)).min(self.spec_xcap.or(env).unwrap_or(usize::MAX))
        };
        let mut xcap = xcap_of(shared_of(&func)?);
        let gemvs = || one.iter().filter(|o| o.ty == OP_GEMV);
        let mut xg = None;
        if gemvs().any(|o| t * o.k as usize * 2 > xcap) {
            for o in gemvs().filter(|o| t * o.k as usize * 2 > xcap) {
                ensure!(
                    o.in_mode == IN_SWIGLU && o.out_mode == OUT_RES,
                    "{name}: a GEMV (K = {}) needs {} shared bytes for {t} tokens, {xcap} available",
                    o.k,
                    t * o.k as usize * 2
                );
            }
            let xname = match name.strip_suffix("_kvz") {
                Some(b) => format!("{b}_xg_kvz"),
                None => format!("{name}_xg"),
            };
            // AMAF_SPEC_PTX: that build must have been compiled with SPEC_XG.
            if alt.is_none() {
                let xptx = mega_ptx(&xname).ok_or_else(|| anyhow::anyhow!("{name}: inputs beyond shared memory and no {xname} build"))?;
                module = load_ptx(&self._ctx, xptx)?;
                func = module.load_function("mega_step")?;
            }
            xcap = xcap_of(shared_of(&func)?);
            xg = Some(xname);
        }
        // A spilled GEMV keeps its first xg_t tokens in shared memory.
        let spill = |k: usize| t * k * 2 > xcap;
        let xg_t = |k: usize| (xcap / (k * 2)).min(t - 1);
        let xs = gemvs().map(|o| o.k as usize).map(|k| if spill(k) { xg_t(k) * k * 2 } else { t * k * 2 }).max().unwrap_or(0);
        let smem = xs.max(other) as u32;
        let fixed = shared_of(&func)? as u32;
        let name = xg.unwrap_or(name);
        ensure!(smem + fixed <= limit as u32, "{name}: {smem} + {fixed} shared bytes, limit {limit}");
        // KVZ: the verify module writes the same overflow pool (its counters are synced
        // around every launch, verify()).
        if let Some(kz) = self.kvz.as_mut() {
            kz.add_module(&s, module.clone())?;
        }
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0, "{name}: occupancy 0");
        let grid = self.sms * per_sm;
        ensure!(grid as usize >= t || self.layers.iter().all(|l| l.mhc.is_none()), "{name}: {grid} blocks, mHC needs one per token");
        // Token region: activations (bf16), logits, argmax partials and counter.
        let al = |b: usize| b.div_ceil(256) * 256;
        let gl = |f: fn(&GemmaState) -> usize| self.gemma.as_ref().map_or(0, f);
        let lens = [self.h.len(), self.h2.len(), self.tmp.len(), self.proj.len(), self.act.len(), gl(|g| g.raw.len()), gl(|g| g.buf.len())];
        let mut offs = Vec::new();
        let mut r = 0usize;
        for &n in &lens {
            offs.push(r);
            r += al(n * 2);
        }
        let (o_logits, o_pv, o_pi, o_done) =
            (r, r + al(c.vocab * 4), r + al(c.vocab * 4) + al(grid as usize * 4), r + al(c.vocab * 4) + 2 * al(grid as usize * 4));
        // --bit-split goes back to any checked token by replaying the recurrent layers.
        let replay = self.split_bits.is_some();
        let (keeps, keep_row) = if replay { self.keep_row() } else { (0, 0) };
        // The MTP head's draft logits, apart from the model's (`verify_with` reads those).
        let o_dlog = o_done + 256;
        let o_keep = o_dlog + self.mtp.as_ref().map_or(0, |m| al(m.vocab * 4));
        let ts = o_keep + keeps * keep_row;
        let region = s.alloc_zeros::<u8>(ts * t)?;
        let tok = s.alloc_zeros::<u32>(t)?;
        let pos = s.alloc_zeros::<i32>(t)?;
        let (rb, tb, pb) = (region.device_ptr(&s).0, tok.device_ptr(&s).0, pos.device_ptr(&s).0);
        let mut tables = Vec::with_capacity(t);
        let mut labels0 = Vec::new();
        let mut ends0 = Vec::new();
        let mut mtp_tmp = Vec::new();
        for i in 0..t {
            let base = rb + (i * ts) as u64;
            let ab = Acts {
                h: base + offs[0] as u64,
                h2: base + offs[1] as u64,
                tmp: base + offs[2] as u64,
                proj: base + offs[3] as u64,
                act: base + offs[4] as u64,
                logits: base + o_logits as u64,
                tok: tb + 4 * i as u64,
                pos: pb + 4 * i as u64,
                raw: if self.gemma.is_some() { base + offs[5] as u64 } else { 0 },
                buf: if self.gemma.is_some() { base + offs[6] as u64 } else { 0 },
                mtok: self.mtp.as_ref().map_or(0, |m| m.mtok.device_ptr(&s).0 + 4 * i as u64),
                mpos: self.mtp.as_ref().map_or(0, |m| m.mpos.device_ptr(&s).0 + 4 * i as u64),
                dlog: base + o_dlog as u64,
                cap: self.cap_step.as_ref().map_or(0, |c| c.device_ptr(&s).0 + (i * self.cap_ids.len() * self.d.hidden * 2) as u64),
                keep: if keeps > 0 { base + o_keep as u64 } else { 0 },
                inp: 0,
            };
            mtp_tmp.push((ab.tmp, ab.h, ab.dlog));
            let (tb, lb, ends) = self.mega_ops(&ab, base + o_pv as u64, base + o_pi as u64, base + o_done as u64);
            tables.push(tb);
            labels0 = lb;
            ends0 = ends;
        }
        // Split-K GEMVs (Huffman builds): per-token counters and partials (mega.cu SPLIT_PART).
        let any_split = tables[0].iter().any(|o| o.ty == OP_GEMV && o.sp > 0);
        // BF16 _sp builds sum in split-K order inside one warp (gemv_split_t): no partials.
        let split_part = if any_split && self.hz { Some(s.alloc_zeros::<f32>(t * SPLIT_GMAX * (1 + SPLIT_CMAX * HZ_ROWS))?) } else { None };
        let part = split_part.as_ref().map_or(0, |b| b.device_ptr(&s).0);
        // Attention split over idle blocks: as many parts as in a decode step (mega.cu attn_parts).
        let dgrid = m.grid as i32;
        for tb in tables.iter_mut() {
            for o in tb.iter_mut().filter(|o| o.part != 0 && matches!(o.ty, OP_ATTN | OP_ATTN_STD | OP_ATTN_G)) {
                let n = o.i1 * ((o.i0 / o.i1 + 1) / 2);
                o.sp_pad = o.sp.min(dgrid / n).max(1);
            }
        }
        // DeltaNet: one op for all tokens (delta_op_t) with its layer's snapshot buffers.
        let mut snaps = Vec::new();
        let mut delta_ops: HashMap<u64, (u64, u64)> = HashMap::new();
        for (li, l) in self.layers.iter().enumerate() {
            if let Mixer::Delta(d) = &l.mixer {
                if replay && let Some((_, st, _)) = snaps.first() {
                    // Nobody reads the snapshots: one buffer takes them all. (`exact_build` places
                    // the rings.)
                    let st: &CudaSlice<f32> = st;
                    delta_ops.insert(d.state.device_ptr(&s).0, (st.device_ptr(&s).0, 0));
                    continue;
                }
                let st = s.alloc_zeros::<f32>(d.state.len() * (t - 1).max(1))?;
                let rg = s.alloc_zeros::<f32>(if replay { 1 } else { d.ring.len() * t })?;
                delta_ops.insert(d.state.device_ptr(&s).0, (st.device_ptr(&s).0, rg.device_ptr(&s).0));
                snaps.push((li, st, rg));
            }
        }
        // GEMVs once (token 0's op, regions ts apart); runs of other ops token by token.
        let mut flat: Vec<Op> = Vec::new();
        let mut who: Vec<Option<usize>> = Vec::new();
        let mut labels: Vec<&'static str> = Vec::new();
        let mut ends = Vec::new();
        let n0 = tables[0].len();
        let mut i = 0;
        while i < n0 {
            if tables[0][i].ty == OP_GEMV || tables[0][i].ty == OP_MHC {
                let o = tables[0][i];
                flat.push(Op { ts: ts as i64, part: if o.sp > 0 { part } else { 0 }, ..o });
                who.push(None);
                labels.push(labels0[i]);
                i += 1;
            } else if tables[0][i].ty == OP_DELTA {
                let o = tables[0][i];
                let &(st, rg) = delta_ops.get(&o.w).context("DeltaNet op without its layer")?;
                flat.push(Op { ts: ts as i64, s: [st, rg, 0], ..o });
                who.push(None);
                labels.push(labels0[i]);
                i += 1;
            } else {
                // Keep captures at the end of a pass separate from the
                // next pass's normalization when flattening across tokens.
                let limit = if self.shard.split() { ends0[ends.len()] } else { n0 };
                let j = (i..limit).find(|&j| matches!(tables[0][j].ty, OP_GEMV | OP_DELTA | OP_MHC)).unwrap_or(limit);
                for (k, tb) in tables.iter().enumerate() {
                    flat.extend_from_slice(&tb[i..j]);
                    who.extend(std::iter::repeat_n(Some(k), j - i));
                    labels.extend_from_slice(&labels0[i..j]);
                }
                i = j;
            }
            if ends0.get(ends.len()) == Some(&i) {
                ends.push(flat.len());
            }
        }
        // Global staging: per block, the spilled tokens of the widest spilled GEMV.
        let xg_len = flat.iter().filter(|o| o.ty == OP_GEMV && spill(o.k as usize)).map(|o| (t - xg_t(o.k as usize)) * o.k as usize * 2).max().unwrap_or(0);
        let xg_buf = if xg_len > 0 { Some(s.alloc_zeros::<u8>(grid as usize * xg_len)?) } else { None };
        if let Some(b) = xg_buf.as_ref() {
            let p = b.device_ptr(&s).0;
            for o in flat.iter_mut().filter(|o| o.ty == OP_GEMV && spill(o.k as usize)) {
                (o.xg, o.xg_t) = (p, xg_t(o.k as usize) as i32);
            }
        }
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, std::mem::size_of_val(flat.as_slice())) };
        if std::env::var_os("AMAF_SPEC_DBG").is_some() {
            eprintln!("{name}: {t} tokens, {} ops, grid {grid}, shared {smem} + {fixed}, region {ts} B, global staging {xg_len} B per block", flat.len());
        }
        let phases = if self.shard.split() { pipeline::phases(&s, &flat, &ends)? } else { Vec::new() };
        Ok(Spec {
            phases,
            ts,
            offsets: offs,
            t,
            func,
            ops: s.clone_htod(bytes)?,
            who,
            logits: o_logits,
            nops: flat.len() as i32,
            grid,
            smem,
            cnts: s.alloc_zeros(flat.len() + 1)?,
            _region: region,
            _split_part: split_part,
            _xg: xg_buf,
            module,
            tok,
            pos,
            snaps,
            mtp_tmp,
            prof: if !self.shard.split() && std::env::var_os("AMAF_SPEC_PROF").is_some() {
                Some((s.alloc_zeros(flat.len() + 1)?, labels.clone(), vec![0.0; flat.len()], 0))
            } else {
                None
            },
            host: flat,
        })
    }

    /// Speculative step: feed `prev` (the token the last step returned) and the guesses
    /// `drafts` (at most `spec_tokens() - 1`; padded), and return the greedy tokens that
    /// follow: the one after `prev`, and one more for every leading guess that matched.
    /// Identical to as many `step` calls. The position advances by the returned count and
    /// `step(None)` continues from the last returned token.
    pub fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        self.verify_with(prev, drafts, None)
    }

    /// `verify` with the tokens picked by `choose` from the logits after each one fed (None:
    /// greedy); the last of them has to be passed to the next `step` / `verify`.
    pub fn verify_with(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        if self.spec_pair.as_ref().is_some_and(|p| drafts.len() < p.t) && self.spec_tokens() > 0 {
            std::mem::swap(&mut self.spec, &mut self.spec_pair);
            let out = self.verify_t(prev, drafts, choose);
            std::mem::swap(&mut self.spec, &mut self.spec_pair);
            return out;
        }
        self.verify_t(prev, drafts, choose)
    }

    pub(super) fn verify_t(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        ensure!(self.spec_tokens() > 0, "speculative verify not available for this model");
        let sp = self.spec.as_mut().unwrap();
        let t = sp.t;
        let p0 = self.host_pos;
        ensure!(p0 + t <= self.d.ctx, "context limit {} reached", self.d.ctx);
        let mut ids = Vec::with_capacity(t);
        ids.push(prev);
        ids.extend(drafts.iter().take(t - 1));
        while ids.len() < t {
            ids.push(*ids.last().unwrap());
        }
        self.prepare_verify(&ids)?;
        self.launch_verify(None)?;
        let sp = self.spec.as_ref().unwrap();
        let s = self.stream.clone();
        let y = s.clone_dtoh(&sp.tok)?;
        let out = accept(&ids, drafts.len(), &y, choose, |i| sp.logits_of(&s, i, self.d.vocab))?;
        self.commit_verify(&out)?;
        Ok(out)
    }

    pub(super) fn prepare_verify(&mut self, ids: &[u32]) -> Result<()> {
        let sp = self.spec.as_mut().unwrap();
        let (p0, t) = (self.host_pos, sp.t);
        let posv: Vec<i32> = (0..t).map(|i| (p0 + i) as i32).collect();
        let s = self.stream.clone();
        s.memcpy_htod(ids, &mut sp.tok)?;
        s.memcpy_htod(&posv, &mut sp.pos)?;
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&s, t * k.step)?;
            k.copy_counters(&s, &k.mods[0].clone(), &sp.module)?;
        }
        Ok(())
    }

    pub(super) fn launch_verify(&mut self, phase: Option<usize>) -> Result<()> {
        let sp = self.spec.as_mut().unwrap();
        let s = self.stream.clone();
        let m = self.mega.as_mut().unwrap();
        let (ops, nops) = phase.map_or((&sp.ops, sp.nops), |i| (&sp.phases[i].ops, sp.phases[i].len));
        let cfg = LaunchConfig { grid_dim: (sp.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: sp.smem };
        unsafe {
            let mut b = s.launch_builder(&sp.func);
            let null = 0u64;
            b.arg(ops).arg(&nops).arg(&mut m.bar).arg(&m.bar_base);
            match sp.prof.as_mut() {
                Some(p) => b.arg(&mut p.0),
                None => b.arg(&null),
            };
            b.arg(&mut sp.cnts);
            b.launch_cooperative(cfg)?;
        }
        m.bar_base += (nops as u64 - 1) * sp.grid as u64;
        if let Some(k) = self.kvz.as_ref() {
            // Rejected tokens' overflow rows stay allocated (the pool only grows).
            k.copy_counters(&s, &sp.module, &k.mods[0])?;
        }
        if let Some((tb, labels, acc, n)) = sp.prof.as_mut() {
            let tv = s.clone_dtoh(tb)?;
            for (i, a) in acc.iter_mut().enumerate() {
                *a += (tv[i + 1] - tv[i]) as f64 / 1e6;
            }
            *n += 1;
            if *n % 50 == 0 {
                let mut agg: Vec<(&str, f64)> = Vec::new();
                for (l, a) in labels.iter().zip(acc.iter()) {
                    match agg.iter_mut().find(|x| x.0 == *l) {
                        Some(x) => x.1 += a / *n as f64,
                        None => agg.push((l, a / *n as f64)),
                    }
                }
                let tot: f64 = agg.iter().map(|x| x.1).sum();
                eprintln!("verify ({n}): {tot:.3} ms: {}", agg.iter().map(|(l, a)| format!("{l} {a:.3}")).collect::<Vec<_>>().join(", "));
            }
        }
        Ok(())
    }

    pub(super) fn commit_verify(&mut self, out: &[u32]) -> Result<()> {
        let (a, p0) = (out.len(), self.host_pos);
        let s = self.stream.clone();
        let t = self.spec.as_ref().unwrap().t;
        // DeltaNet: the state and ring after the last accepted token.
        let sp = self.spec.as_ref().unwrap();
        for (li, st, rg) in &sp.snaps {
            let Mixer::Delta(d) = &mut self.layers[*li].mixer else { unreachable!() };
            let (n, rn) = (d.state.len(), d.ring.len());
            if a < t {
                s.memcpy_dtod(&st.slice((a - 1) * n..a * n), &mut d.state)?;
            }
            s.memcpy_dtod(&rg.slice((a - 1) * rn..a * rn), &mut d.ring)?;
        }
        self.host_pos = p0 + a;
        s.memcpy_htod(&[(p0 + a) as i32], &mut self.pos)?;
        s.memcpy_htod(&[out[a - 1]], &mut self.tok)?;
        let ((tmp, h, dlog), tok) = (sp.mtp_tmp[a - 1], sp.tok.device_ptr(&s).0 + 4 * (a as u64 - 1));
        if let Some(m) = self.mtp.as_mut() {
            m.src = Some(MtpSrc { tmp, i: a - 1, h, tok, dlog });
        }
        self.df_append(CapBuf::Step, a, p0)?;
        let sp = self.spec.as_ref().unwrap();
        if self.assist.is_some()
            && let Some(o) = sp.host.iter().find(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS)
        {
            self.assist_src = Some((o.s[1] + ((a - 1) * sp.ts) as u64, self.host_pos));
        }
        Ok(())
    }
}
