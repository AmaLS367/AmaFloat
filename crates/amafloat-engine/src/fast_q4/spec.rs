//! DFlash draft hooks and speculative verify pass for `Q4Fast`.
use super::*;

/// Speculative verify (as fast.rs `Spec`): one launch runs `t` tokens; every GEMV once over
/// all of them (weights read once, per-token sums in decode order: bit-identical results),
/// other ops token by token. Token i's activations, n-gram rows, logits and argmax partials
/// live in `region` at i * ts bytes; DeltaNet layers write per-token state snapshots and the
/// host keeps the last accepted one. The PLE conv rings and the QSA indexer tails have room
/// for rejected tokens (q4.cuh), the caches are indexed by position.
pub(super) struct Q4Spec {
    pub(super) t: usize,
    pub(super) func: CudaFunction,
    pub(super) module: Arc<CudaModule>,
    pub(super) ops: CudaSlice<u8>,
    pub(super) nops: i32,
    /// `ops` on the host, and the token each belongs to (None: a GEMV or DeltaNet op, for all).
    pub(super) host: Vec<Op>,
    pub(super) who: Vec<Option<usize>>,
    pub(super) grid: u32,
    pub(super) smem: u32,
    pub(super) cnts: CudaSlice<u32>,
    pub(super) region: CudaSlice<u16>,
    pub(super) ts: usize,
    /// Byte offset of the logits in a token's region.
    pub(super) logits: usize,
    /// Byte offsets of the PLE layers' n-gram rows in a token's region.
    pub(super) emb_off: Vec<usize>,
    /// The embedding row's offset (`Net::embed_host`).
    pub(super) erow_off: usize,
    pub(super) tok: CudaSlice<u32>,
    pub(super) pos: CudaSlice<i32>,
    pub(super) _part: Option<CudaSlice<f32>>,
    /// DeltaNet layers: state and ring (address, bytes), their per-token snapshots.
    pub(super) snaps: Vec<(u64, usize, u64, usize, CudaSlice<u8>, CudaSlice<u8>)>,
    /// Token 0's capture rows.
    pub(super) cap: u64,
}

impl Q4Fast {
    /// Load the DFlash drafter (`w`: its tensors) and feed it, from position 0 on, the
    /// attention-side inputs of its target layers. It reads this model's embedding and lm_head.
    pub fn attach_dflash(&mut self, cfg: crate::dflash::DflashConfig, w: &HashMap<String, RawTensor>) -> Result<()> {
        use crate::assist::Embed;
        use crate::dflash::{Dflash, Head, HzHead};
        ensure!(self.host_pos == 0 && self.spec.is_none() && self.pf.is_none(), "attach_dflash before the first token");
        ensure!(self.ssd.is_none(), "--dflash: not with experts on the SSD");
        ensure!(self.net.embed != 0 && self.lm.w != 0, "--dflash: the embedding and the lm_head must be in VRAM (AMAF_Q4_EMBED_HOST)");
        let h = self.net.d.h;
        cfg.check_target(h, self.logits.len(), self.net.layers.len())?;
        ensure!(h.is_multiple_of(128), "--dflash: hidden size {h} is not a multiple of 128");
        let ids = cfg.target_layer_ids.clone();
        let row = ids.len() * h * 2;
        let cap = self.stream.alloc_zeros::<u16>(fast::CAP_TOKENS * row / 2)?;
        self.net.d.cap = row;
        self.net.cap_ids = ids;
        // The same ops, the captured layers' with a store: patch the tables before lm_head.
        let emb = self.ples.iter().map(|(_, e)| e.device_ptr(&self.stream).0).collect();
        let mut b = Bufs::of(self.acts, self.tok.device_ptr(&self.stream).0, self.pos.device_ptr(&self.stream).0, emb);
        b.cap = cap.device_ptr(&self.stream).0;
        b.erow = self.erow.as_ref().map_or(0, |(_, e)| e.device_ptr(&self.stream).0);
        let ops = self.net.ops(&b).0;
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops.as_slice())) };
        self.stream.memcpy_htod(bytes, &mut self.ops.slice_mut(0..bytes.len()))?;
        self.stream.memcpy_htod(bytes, &mut self.pre_ops.slice_mut(0..bytes.len()))?;
        self.cap_step = Some(cap);
        let (s, t) = (self.stream.clone(), self.spec_tokens());
        let (embed, head) = if self.hzinfo.is_empty() {
            (Embed::Bf16 { w: self.net.embed, k: h }, Head::Bf16(self.lm.w))
        } else {
            let f = self.embed_row.clone().context("no hz_embed in this megakernel build")?;
            f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fast::hz_row_smem(h) as i32)?;
            let sp = self.spec.as_ref().context("--dflash with --hz needs the verify build (AMAF_SPEC_DBG=1 prints why it is off)")?;
            (Embed::Hz { desc: self.net.embed, k: h, f }, Head::Hz(HzHead::new(&s, &sp.module, t, self.sms, &self.lm)?))
        };
        let max_ctx = self.maxt + cfg.block;
        // Without a verify build nobody drafts.
        let d = Dflash::sharing(&self._ctx, &s, cfg, w, embed, head, max_ctx, t.saturating_sub(1), !self.hzinfo.is_empty())?;
        self.dflash = Some(Box::new(d));
        Ok(())
    }

    pub fn dflash(&self) -> Option<&crate::dflash::Dflash> {
        self.dflash.as_deref()
    }

    /// Append `rows` capture rows at `ptr` (positions `pos0 ..`) to the drafter's context.
    pub(super) fn df_append(&mut self, ptr: u64, rows: usize, pos0: usize) -> Result<()> {
        let Some(d) = self.dflash.as_mut() else { return Ok(()) };
        if d.len() > pos0 {
            d.truncate(pos0);
        }
        if d.len() == pos0 && rows > 0 {
            d.append(ptr, rows, pos0)?;
        }
        Ok(())
    }

    pub(super) fn df_append_step(&mut self, rows: usize, pos0: usize) -> Result<()> {
        let Some(ptr) = self.cap_step.as_ref().map(|c| c.device_ptr(&self.stream).0) else { return Ok(()) };
        self.df_append(ptr, rows, pos0)
    }

    /// The capture rows of the last decode step / verify (`Step`) or prefill chunk
    /// (`Prefill`): `rows` x `[capture id][hidden]` BF16.
    pub fn captures(&self, which: fast::CapBuf, rows: usize) -> Result<Vec<u16>> {
        let ptr = match which {
            fast::CapBuf::Step => self.cap_step.as_ref().map(|c| c.device_ptr(&self.stream).0),
            fast::CapBuf::Prefill => self.cap_step.as_ref().and(self.pf.as_ref()).map(|p| p.cap),
        }
        .context("no capture rows (attach_dflash, batched prefill)")?;
        let max = if which == fast::CapBuf::Step { fast::CAP_TOKENS } else { self.pf.as_ref().map_or(0, |p| p.t) };
        ensure!(rows <= max, "{rows} capture rows: the buffer holds {max}");
        let mut out = vec![0u16; rows * self.net.d.cap / 2];
        self._ctx.bind_to_thread()?;
        // SAFETY: `ptr` holds `max` rows of `cap` bytes, `out` `rows` of them.
        unsafe { cu::cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), ptr, out.len() * 2).result()? };
        Ok(out)
    }

    /// Draft tokens after `prev` (the token the last step / verify returned): as many
    /// as a verify checks, or none without a drafter in step with the position.
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        let (pos, maxt) = (self.host_pos, self.maxt);
        let Some(d) = self.dflash.as_mut() else { return Ok(Vec::new()) };
        if d.len() != pos || pos + d.cfg.block > maxt {
            return Ok(Vec::new());
        }
        d.propose(prev, pos)
    }

    /// Tokens one `verify` checks (0: not available; AMAF_SPEC_DBG prints why).
    pub fn spec_tokens(&mut self) -> usize {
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
        ensure!(self.times.is_none(), "not with AMAF_Q4_PROFILE");
        ensure!(self.ssd.is_none(), "not with experts on the SSD");
        let s = self.stream.clone();
        let hz = !self.hzinfo.is_empty();
        let name = format!("mega{}_q4_spec{}", if hz { "_hz" } else { "" }, if self.kvz.is_some() { "_kvz" } else { "" });
        let ptx = fast::mega_ptx(&name).with_context(|| format!("no verify build {name}"))?;
        let t = std::env::var("AMAF_SPEC_T").ok().and_then(|v| v.parse().ok()).unwrap_or(fast::SPEC_T);
        let alt = std::env::var("AMAF_SPEC_PTX").ok().map(std::fs::read_to_string).transpose()?;
        let module = fast::load_ptx(&self._ctx, alt.as_deref().unwrap_or(ptx))?;
        let func = module.load_function("mega_step")?;
        if let Some(k) = self.kvz.as_mut() {
            k.add_module(&s, module.clone())?;
        }
        // Shared memory: t packed inputs of the widest GEMV, or what the decode step needs.
        let dummy = Bufs { emb: vec![0; self.ples.len()], ..Default::default() };
        let one = self.net.ops(&dummy).0;
        let kmax = one.iter().filter(|o| o.ty == OP_GEMV).map(|o| o.k as usize).max().unwrap_or(0).max(self.lm.k as usize);
        let smem = (t * kmax * 2).max(self.smem as usize) as u32;
        let fixed = func.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as u32;
        let limit = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
        ensure!(smem + fixed <= limit, "{name}: {smem} + {fixed} shared bytes, limit {limit}");
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0, "{name}: occupancy 0");
        let grid = self.sms * per_sm;
        // Token region: activations, n-gram rows, logits, argmax partials and counter.
        let al = |b: usize| b.next_multiple_of(256);
        let mut r = 0usize;
        let mut offs = [0usize; 12];
        for (o, b) in offs.iter_mut().zip(self.net.d.buf_bytes()) {
            *o = r;
            r += al(b);
        }
        let mut emb_off = Vec::new();
        for (_, e) in &self.ples {
            emb_off.push(r);
            r += al(e.len() * 2);
        }
        let erow_off = r;
        if self.erow.is_some() {
            r += al(self.net.d.h * 2);
        }
        let vocab = self.logits.len();
        let (o_logits, o_pv) = (r, r + al(vocab * 4));
        let (o_pi, o_done) = (o_pv + al(grid as usize * 4), o_pv + 2 * al(grid as usize * 4));
        let ts = o_done + 256;
        let region = s.alloc_zeros::<u16>(ts * t / 2)?;
        let tok = s.alloc_zeros::<u32>(t)?;
        let pos = s.alloc_zeros::<i32>(t)?;
        let (rb, tb, pb) = (region.device_ptr(&s).0, tok.device_ptr(&s).0, pos.device_ptr(&s).0);
        let tables: Vec<Vec<Op>> = (0..t)
            .map(|i| {
                let base = rb + (i * ts) as u64;
                let a: [u64; 11] = std::array::from_fn(|k| base + offs[k] as u64);
                let mut b = Bufs::of(a, tb + 4 * i as u64, pb + 4 * i as u64, emb_off.iter().map(|&o| base + o as u64).collect());
                b.cap = base + offs[11] as u64;
                b.erow = base + erow_off as u64;
                let mut ops = self.net.ops(&b).0;
                let at = |o: usize| base + o as u64;
                if self.net.mix.down != 0 {
                    ops.push(Op { x: b.hcu, y: at(o_logits), p: [b.tok, b.pos, 0, at(o_pv), at(o_pi), at(o_done), 0], s: [b.xn, 0, 0], ..self.lm });
                }
                ops
            })
            .collect();
        // Split-K GEMVs: Huffman builds keep per-token partials (mega.cu SPLIT_PART); the BF16
        // build sums in split order inside one warp.
        let any_split = tables[0].iter().any(|o| o.ty == OP_GEMV && o.sp > 0);
        let part = if any_split && hz { Some(s.alloc_zeros::<f32>(t * fast::SPLIT_GMAX * (1 + fast::SPLIT_CMAX * HZ_ROWS))?) } else { None };
        let part_p = part.as_ref().map_or(0, |b| b.device_ptr(&s).0);
        // DeltaNet: one op for all tokens with snapshot buffers ((t - 1) states, t rings).
        let d = self.net.d;
        let (sb, rbytes) = (d.nv * d.dk * d.dv * 4, (2 * d.nk * d.dk + d.nv * d.dv) * 4 * 4);
        let mut snaps = Vec::new();
        let mut snap_of: HashMap<u64, (u64, u64)> = HashMap::new();
        for l in &self.net.layers {
            if let Mixer::Delta(dl) = &l.mixer {
                let st = s.alloc_zeros::<u8>(sb * (t - 1).max(1))?;
                let rg = s.alloc_zeros::<u8>(rbytes * t)?;
                snap_of.insert(dl.state, (st.device_ptr(&s).0, rg.device_ptr(&s).0));
                snaps.push((dl.state, sb, dl.ring, rbytes, st, rg));
            }
        }
        let n0 = tables[0].len();
        let mut flat: Vec<Op> = Vec::new();
        let mut who: Vec<Option<usize>> = Vec::new();
        let mut i = 0;
        while i < n0 {
            let o = tables[0][i];
            if o.ty == OP_GEMV {
                flat.push(Op { ts: ts as i64, part: if o.sp > 0 && hz { part_p } else { 0 }, ..o });
                who.push(None);
                i += 1;
            } else if o.ty == OP_DELTA {
                let &(st, rg) = snap_of.get(&o.w).context("DeltaNet op without its layer")?;
                flat.push(Op { ts: ts as i64, s: [st, rg, 0], ..o });
                who.push(None);
                i += 1;
            } else {
                let j = (i + 1..n0).find(|&j| tables[0][j].ty == OP_GEMV || tables[0][j].ty == OP_DELTA).unwrap_or(n0);
                for (k, tb) in tables.iter().enumerate() {
                    flat.extend_from_slice(&tb[i..j]);
                    who.extend(std::iter::repeat_n(Some(k), j - i));
                }
                i = j;
            }
        }
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, std::mem::size_of_val(flat.as_slice())) };
        if std::env::var_os("AMAF_SPEC_DBG").is_some() {
            eprintln!("{name}: {t} tokens, {} ops, grid {grid}, shared {smem} + {fixed}, region {ts} B", flat.len());
        }
        self.spec = Some(Q4Spec {
            t,
            func,
            module,
            ops: s.clone_htod(bytes)?,
            nops: flat.len() as i32,
            grid,
            smem,
            cnts: s.alloc_zeros(flat.len())?,
            host: flat,
            who,
            region,
            ts,
            logits: o_logits,
            emb_off,
            erow_off,
            tok,
            pos,
            _part: part,
            snaps,
            cap: rb + offs[11] as u64,
        });
        Ok(())
    }

    /// Speculative step (fast.rs `FastModel::verify`): feed `prev` and the guesses `drafts`
    /// (at most `spec_tokens() - 1`), return the greedy tokens that follow, identical to as
    /// many `step` calls.
    pub fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        self.verify_with(prev, drafts, None)
    }

    /// `verify` with the tokens picked by `choose` from the logits after each one fed (None: greedy).
    pub fn verify_with(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        ensure!(self.spec_tokens() > 0, "speculative verify not available");
        let s = self.stream.clone();
        let sp = self.spec.as_mut().unwrap();
        let t = sp.t;
        let p0 = self.host_pos;
        ensure!(p0 + t <= self.maxt, "context limit {} reached", self.maxt);
        let mut ids = Vec::with_capacity(t);
        ids.push(prev);
        ids.extend(drafts.iter().take(t - 1));
        while ids.len() < t {
            ids.push(*ids.last().unwrap());
        }
        self.launch_verify(&ids)?;
        let sp = self.spec.as_ref().unwrap();
        let y = s.clone_dtoh(&sp.tok)?;
        let out = accept(&ids, drafts.len(), &y, choose, |i| sp.logits_of(&s, i, self.logits.len()))?;
        self.commit_verify(&ids, &out)?;
        Ok(out)
    }

    /// Token `i` of the next verify launch: the embedding and n-gram rows of `id` after `ctx`.
    pub(super) fn verify_rows(&mut self, i: usize, ctx: [u32; 2], id: u32) -> Result<()> {
        let (s, sp) = (&self.stream, self.spec.as_mut().unwrap());
        if let Some((w, _)) = &self.erow {
            let row = w.row(id as usize)?;
            let at = (i * sp.ts + sp.erow_off) / 2;
            s.memcpy_htod(&row[..], &mut sp.region.slice_mut(at..at + row.len()))?;
        }
        for ((p, _), &off) in self.ples.iter().zip(&sp.emb_off) {
            let rows: Vec<u16> = p.ids(ctx, id, self.eos, self.hpn).par_iter().map(|&r| p.row(r).map(|v| v.into_owned())).collect::<Result<Vec<_>>>()?.concat();
            let at = (i * sp.ts + off) / 2;
            s.memcpy_htod(&rows, &mut sp.region.slice_mut(at..at + rows.len()))?;
        }
        Ok(())
    }

    pub(super) fn launch_verify(&mut self, ids: &[u32]) -> Result<()> {
        let s = self.stream.clone();
        let sp = self.spec.as_mut().unwrap();
        let (p0, t) = (self.host_pos, sp.t);
        let posv: Vec<i32> = (0..t).map(|i| (p0 + i) as i32).collect();
        s.memcpy_htod(ids, &mut sp.tok)?;
        s.memcpy_htod(&posv, &mut sp.pos)?;
        // n-gram rows of every token (each after the ones before it).
        let mut ctx = self.ple_ctx;
        for (i, &id) in ids.iter().enumerate() {
            self.verify_rows(i, ctx, id)?;
            ctx = [ctx[1], id];
        }
        let sp = self.spec.as_mut().unwrap();
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&s, t * k.step)?;
            k.copy_counters(&s, &k.mods[0].clone(), &sp.module)?;
        }
        let cfg = LaunchConfig { grid_dim: (sp.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: sp.smem };
        // SAFETY: arguments match mega_step's signature; the op table points at live buffers.
        unsafe {
            let mut b = s.launch_builder(&sp.func);
            let null = 0u64;
            b.arg(&sp.ops).arg(&sp.nops).arg(&mut self.bar).arg(&self.bar_base).arg(&null);
            b.arg(&mut sp.cnts);
            b.launch_cooperative(cfg)?;
        }
        self.bar_base += (sp.nops as u64 - 1) * sp.grid as u64;
        if let Some(k) = self.kvz.as_ref() {
            // Rejected tokens' overflow rows stay allocated (the pool only grows).
            k.copy_counters(&s, &sp.module, &k.mods[0])?;
        }
        Ok(())
    }

    pub(super) fn commit_verify(&mut self, ids: &[u32], out: &[u32]) -> Result<()> {
        let s = self.stream.clone();
        self._ctx.bind_to_thread()?;
        let sp = self.spec.as_ref().unwrap();
        let (p0, t, a) = (self.host_pos, sp.t, out.len());
        // DeltaNet: the state and ring after the last accepted token.
        for (st, sn, rg, rn, sts, rgs) in &sp.snaps {
            let (sts, rgs) = (sts.device_ptr(&s).0, rgs.device_ptr(&s).0);
            // SAFETY: device buffers of these sizes (snapshots hold t - 1 states, t rings).
            unsafe {
                if a < t {
                    cu::cuMemcpyDtoDAsync_v2(*st, sts + ((a - 1) * sn) as u64, *sn, s.cu_stream()).result()?;
                }
                cu::cuMemcpyDtoDAsync_v2(*rg, rgs + ((a - 1) * rn) as u64, *rn, s.cu_stream()).result()?;
            }
        }
        for &id in &ids[..a] {
            self.ple_ctx = [self.ple_ctx[1], id];
        }
        if let Some(cap) = &self.cap_step {
            // The accepted tokens' capture rows, packed for the drafter.
            let (dst, from, ts, row) = (cap.device_ptr(&s).0, sp.cap, sp.ts, self.net.d.cap);
            for i in 0..a {
                // SAFETY: `cap_step` holds CAP_TOKENS >= t rows; the region holds t tokens.
                unsafe { cu::cuMemcpyDtoDAsync_v2(dst + (i * row) as u64, from + (i * ts) as u64, row, s.cu_stream()).result()? };
            }
        }
        self.df_append_step(a, p0)?;
        self.host_pos = p0 + a;
        self.since += a;
        s.memcpy_htod(&[(p0 + a) as i32], &mut self.pos)?;
        s.memcpy_htod(&[out[a - 1]], &mut self.tok)?;
        self.last = Some(out[a - 1]);
        self.after_step()?;
        Ok(())
    }

    /// Read the routing counters (waits for the GPU): hit statistics, trace, expert cache.
    pub(super) fn after_step(&mut self) -> Result<()> {
        use std::io::Write;
        let steps = std::mem::take(&mut self.since);
        let Some(r) = self.routes.as_mut() else { return Ok(()) };
        let now = self.stream.clone_dtoh(&r.counts)?;
        let used: Vec<u32> = now.iter().zip(&r.prev).map(|(a, b)| a.wrapping_sub(*b)).collect();
        r.prev = now;
        let mut line = String::new();
        for (i, &u) in used.iter().enumerate().filter(|x| *x.1 > 0) {
            r.reads += u as u64;
            let resident = match &self.cache {
                Some(c) => c.slot[i].is_some(),
                None => r.on_dev[i / r.ne],
            };
            if resident {
                r.hits += u as u64;
            }
            if r.trace.is_some() {
                line += &if u > 1 { format!("{i}*{u} ") } else { format!("{i} ") };
            }
        }
        if let Some(t) = r.trace.as_mut() {
            writeln!(t, "{}", line.trim_end())?;
        }
        if let Some(c) = self.cache.as_mut() {
            c.update(&self.stream, &used, steps.max(1))?;
        }
        Ok(())
    }
}
