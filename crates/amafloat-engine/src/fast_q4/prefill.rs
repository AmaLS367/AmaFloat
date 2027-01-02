//! Batched Qwen4 prompt prefill: expert routing, grouping, and chunk loop.
use super::*;

/// Routing counters (expert cache, or `AMAF_Q4_ROUTES=file`: one line per step listing the
/// selected `layer * E + expert`, `*n` when selected n times since the last step).
pub(super) struct Routes {
    pub(super) counts: CudaSlice<u32>,
    pub(super) prev: Vec<u32>,
    pub(super) ne: usize,
    /// Static placement: layer in VRAM.
    pub(super) on_dev: Vec<bool>,
    pub(super) hits: u64,
    pub(super) reads: u64,
    pub(super) trace: Option<std::io::BufWriter<std::fs::File>>,
}

/// Batched prefill (`Q4Fast::feed`): per prompt token a copy of the op table on its own
/// activation buffers. A chunk's GEMVs run as pf_stage -> cuBLAS GEMM -> pf_finish (hz:
/// pf_dequant to BF16 first), OP_HCNORM for all tokens at once, DeltaNet in pf_delta, the
/// MoE grouped by expert (every selected expert read once per chunk; experts outside VRAM
/// copied by DMA into a staging region ahead of their layer), QSA in pf_qsa_*, the rest (PLE)
/// token by token in mega_step.
pub(super) struct Q4Pf {
    pub(super) t: usize,
    pub(super) blas: cudarc::cublas::CudaBlas,
    pub(super) f: PfFuncs,
    pub(super) ops: CudaSlice<u8>,
    /// With lanes: the runs of `ops` (first op, ops) that use caches, and whose they name.
    pub(super) host: Vec<(usize, Vec<Op>)>,
    pub(super) lane: usize,
    pub(super) steps: Vec<PfStep>,
    pub(super) cnts: CudaSlice<u32>,
    pub(super) tok: CudaSlice<u32>,
    pub(super) pos: CudaSlice<i32>,
    pub(super) _acts: Vec<CudaSlice<u8>>,
    /// Capture rows of the chunk's tokens (contiguous).
    pub(super) cap: u64,
    /// n-gram rows per PLE layer, `emb_st` u16 per token.
    pub(super) emb: Vec<CudaSlice<u16>>,
    pub(super) emb_st: usize,
    /// Embedding rows, H u16 per token (`Net::embed_host`).
    pub(super) erow: Option<CudaSlice<u16>>,
    /// GEMM inputs (bf16; MoE: the experts' inputs), GEMM outputs (f32), experts' down inputs.
    pub(super) x: CudaSlice<u16>,
    pub(super) y: CudaSlice<f32>,
    pub(super) a: CudaSlice<u16>,
    /// hz: a decoded dense matrix or a batch of `wb` experts (BF16: such a batch from the SSD).
    pub(super) w: u64,
    pub(super) w_len: usize,
    pub(super) _w: Option<CudaSlice<u16>>,
    pub(super) wb: usize,
    /// MoE: slots (pf_q4_group), tokens per expert, the used experts (hz).
    pub(super) slot: CudaSlice<i32>,
    pub(super) cnt: CudaSlice<u32>,
    pub(super) list: CudaSlice<i32>,
    /// hz: the experts' records for this chunk, `[layer][gate_up | down][E]` HMat.
    pub(super) prec: CudaSlice<u64>,
    /// Staging regions for experts outside VRAM (copies on `dma`); per region the event after
    /// its last use.
    pub(super) regions: Vec<CudaSlice<u8>>,
    pub(super) free: Vec<Option<CudaEvent>>,
    pub(super) dma: Arc<CudaStream>,
    /// Long prompts layer by layer, every expert read once (`pass.rs`).
    pub(super) pass: Option<pass::Pass>,
}

pub(super) struct PfFuncs {
    pub(super) stage: CudaFunction,
    pub(super) finish: CudaFunction,
    pub(super) dequant: CudaFunction,
    pub(super) dequant_n: CudaFunction,
    pub(super) delta: CudaFunction,
    pub(super) delta_ring: CudaFunction,
    pub(super) par: CudaFunction,
    pub(super) route: CudaFunction,
    pub(super) group: CudaFunction,
    pub(super) gather: CudaFunction,
    pub(super) act: CudaFunction,
    pub(super) scatter: CudaFunction,
    pub(super) qsa_kv: CudaFunction,
    pub(super) qsa_comp: CudaFunction,
    pub(super) qsa_tail: CudaFunction,
    pub(super) qsa_score: CudaFunction,
    pub(super) qsa_sel: CudaFunction,
    /// With its shared memory.
    pub(super) qsa_attn: (CudaFunction, u32),
}

#[derive(Clone, Copy)]
pub(super) enum PfStep {
    /// Ops `[at, at + t)`: one GEMV per token.
    Gemm { at: usize, n: i32, k: i32, w: u64, hz: Option<HzInfo> },
    /// `m` ops per token, token-major from `at`: mega_step.
    Seq { at: usize, m: usize },
    /// One OP_HCNORM per token: pf_q4_par.
    Par { at: usize },
    /// One DeltaNet op per token: pf_delta over `items`, pf_delta_ring over `conv` channels.
    Delta { at: usize, items: u32, conv: u32 },
    /// MOE_UP ops from `at`, MOE_DOWN ops from `at + t`; MoE layer `layer`.
    Moe { at: usize, layer: usize },
    /// OP_QSA, OP_QSA_SEL, OP_QSA_ATTN per token, token-major from `at`: pf_qsa_*.
    Qsa { at: usize },
}

/// Shared memory of pf_qsa_attn: 8 bf16 scores per attended token and the `b` selected groups of
/// `r` tokens; before them 8 queries and a scratch row.
fn qsa_smem(b: usize, r: usize) -> u32 {
    (((b + 1) * r * 16 + b * 4).max(9 * 256 * 4)) as u32
}

/// Host ranges (address, offset in the staging region, bytes) to copy for a layer.
pub(super) type Ranges = Vec<(usize, u64, usize)>;

/// Copy `ranges` into the staging region at `region` on `dma` (after `after`); the event when done.
pub(super) fn stage_copy(dma: &CudaStream, region: u64, ranges: &Ranges, after: Option<&CudaEvent>) -> Result<CudaEvent> {
    if let Some(ev) = after {
        dma.wait(ev)?;
    }
    for &(src, dst, len) in ranges {
        // SAFETY: the source is page-locked expert memory that lives as long as the model; the
        // region holds the layer's whole pack; its previous readers are done (`after`).
        unsafe {
            cu::cuMemcpyHtoDAsync_v2(region + dst, src as *const std::ffi::c_void, len, dma.cu_stream()).result()?;
        }
    }
    Ok(dma.record_event(None)?)
}

impl Q4Fast {
    /// Feed a prompt chunk; returns the greedy next token after its last id. Every id but
    /// the last skips lm_head and the host round trip; from AMAF_Q4_PF_MIN (64) of them they
    /// run batched (`Q4Pf`, AMAF_PREFILL=0: never).
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty chunk");
        let (head, last) = ids.split_at(ids.len() - 1);
        let batched = self.times.is_none() && head.len() >= env_or("AMAF_Q4_PF_MIN", 64usize) && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0");
        if batched && (self.ssd.is_some() || self.pass_tokens() > 0) {
            // (Its buffers are for this prompt only: decoding needs the VRAM.)
            if self.feed_passes(head)? {
                return self.step(Some(last[0]));
            }
        } else if batched {
            if self.pf.is_none() && !self.pf_tried {
                self.pf_tried = true;
                if let Err(e) = self.prefill_setup(None) {
                    crate::runtime::note!("batched prefill off ({e:#}): prompts run token by token");
                }
            }
            if let Some(t) = self.pf.as_ref().map(|p| p.t) {
                ensure!(self.host_pos + ids.len() <= self.maxt, "context limit {} reached", self.maxt);
                // Equal chunks: every chunk reads the experts once.
                let nc = head.len().div_ceil(t);
                for c in head.chunks(head.len().div_ceil(nc)) {
                    self.prefill_chunk(c)?;
                }
                return self.step(Some(last[0]));
            }
        }
        if self.times.is_none() {
            // Expert cache: learn from the prompt too, every AMAF_EC_PREFILL tokens.
            let every = if self.cache.is_some() { env_or("AMAF_EC_PREFILL", 16usize).max(1) } else { usize::MAX };
            for (j, &t) in head.iter().enumerate() {
                self.launch(t, true)?;
                if (j + 1) % every == 0 {
                    self.after_step()?;
                }
            }
        } else {
            for &t in head {
                self.step(Some(t))?;
            }
        }
        self.step(Some(last[0]))
    }

    pub(super) fn xls(&self) -> &[XLayer] {
        self.cache.as_ref().map_or(&self.xl, |c| &c.layers)
    }

    /// Set up batched prefill: chunks of up to AMAF_PREFILL_T tokens (default 2048, halved
    /// while the buffers would take more than half the free VRAM), staging regions for the
    /// experts outside VRAM (two, or one when two do not fit).
    /// `pass`: up to so many tokens layer by layer, with these VRAM blocks (address, bytes) to
    /// use as well (None: chunk by chunk).
    pub(super) fn prefill_setup(&mut self, pass: Option<(usize, &[(u64, usize)])>) -> Result<()> {
        ensure!(self.ssd.as_ref().is_none_or(|x| x.holds_a_layer()), "no host memory for a layer's experts from the SSD");
        let s = self.stream.clone();
        fast::check_bf16_gemm(&self._ctx, &s)?;
        let d = self.net.d;
        let (h, topk, im) = (d.h, d.topk, d.im);
        let hz = !self.hzinfo.is_empty();
        let dummy = Bufs { emb: vec![0; self.ples.len()], ..Default::default() };
        let (one, _, body) = self.net.ops_ask(&dummy, 0, None);
        let one = &one[..body];
        let gemms = || one.iter().filter(|o| o.ty == OP_GEMV);
        let kmax = gemms().map(|o| o.k as usize).max().unwrap_or(0);
        let nmax = gemms().map(|o| o.n as usize).max().unwrap_or(0);
        let ssd = self.ssd.is_some();
        let wb = if hz || ssd { env_or("AMAF_Q4_PF_WB", 16usize).max(1) } else { 0 };
        let mut wmax = if hz { gemms().filter_map(|o| self.hzinfo.get(&o.w)).map(|&(_, r, k, _)| r * k).max().unwrap_or(0).max(h * im) } else { 0 };
        let dense = wmax;
        if hz || ssd {
            wmax = wmax.max(wb * 2 * im * h);
        }
        // Staging regions.
        let region = self.xls().iter().map(|l| l.pack.off.last().unwrap_or(&0) + l.pack.size.last().unwrap_or(&0)).max().unwrap_or(0);
        let free = self._ctx.mem_get_info()?.0;
        let staged = pass.is_none() && (self.cache.is_some() || self.xl.iter().any(|l| l.src != 0));
        // AMAF_Q4_PF_REGIONS=1: one staging region (tests; copies then wait for the previous layer).
        let nreg = if !staged {
            0
        } else if 2 * region <= free / 2 {
            env_or("AMAF_Q4_PF_REGIONS", 2usize).clamp(1, 2)
        } else {
            1
        };
        ensure!(nreg == 0 || nreg * region + (256 << 20) < free, "no VRAM for an expert staging region ({} MiB)", region >> 20);
        let free = free - nreg * region;
        // Per token.
        let strides = d.buf_bytes().map(|b| b.next_multiple_of(256));
        let emb_st = self.ples.iter().map(|p| p.key_proj.shape[1].next_multiple_of(128)).max().unwrap_or(0);
        let (xw, yw, aw) = (kmax.max(topk * h), nmax.max(topk * 2 * im).max((topk + 1) * h), (topk + 1) * im);
        let per_tok = strides.iter().sum::<usize>()
            + emb_st * 2 * self.ples.len()
            + if self.erow.is_some() { h * 2 } else { 0 }
            + 8
            + std::mem::size_of_val(one)
            + xw * 2
            + yw * 4
            + aw * 2
            + topk * 4;
        let fixed = wmax * 2 + (64 << 20);
        let mut t: usize = env_or("AMAF_PREFILL_T", 2048usize).max(1);
        while t > 16 && t * per_tok + fixed > free / 2 {
            t /= 2;
        }
        ensure!(t * per_tok + fixed <= free, "not enough free VRAM");
        // Layer by layer: small chunks, the rest of the VRAM for as many tokens as possible.
        // K and V of one layer, if they live in host memory.
        let kv = self.host_kv_len();
        let plan = pass.and_then(|(want, lent)| self.pass_plan(want, lent, free.checked_sub(2 * kv)?, per_tok, dense, one));
        if let Some(p) = &plan {
            t = p.t;
        }
        ensure!(plan.is_some() || pass.is_none() || self.ssd.is_some(), "not enough free VRAM for a pass of {t} tokens");
        let slots = plan.as_ref().map_or(0, |p| p.cap);
        let wmax = plan.as_ref().map_or(wmax, |p| p.w);
        let near = if plan.is_some() && kv > 0 { Some(s.alloc_zeros::<u8>(2 * kv)?) } else { None };
        let mut acts = Vec::new();
        for &st in &strides {
            acts.push(s.alloc_zeros::<u8>(t * st)?);
        }
        let tok = s.alloc_zeros::<u32>(t)?;
        let pos = s.alloc_zeros::<i32>(t)?;
        let erow = if self.erow.is_some() { Some(s.alloc_zeros::<u16>(t * h)?) } else { None };
        let erow_p = erow.as_ref().map_or(0, |e| e.device_ptr(&s).0);
        let mut emb = Vec::new();
        for _ in &self.ples {
            emb.push(s.alloc_zeros::<u16>(t * emb_st)?);
        }
        let base: Vec<u64> = acts.iter().map(|a| a.device_ptr(&s).0).collect();
        let (tok_p, pos_p) = (tok.device_ptr(&s).0, pos.device_ptr(&s).0);
        let emb_p: Vec<u64> = emb.iter().map(|e| e.device_ptr(&s).0).collect();
        let tables: Vec<Vec<Op>> = (0..t)
            .map(|i| {
                let a: [u64; 11] = std::array::from_fn(|k| base[k] + (i * strides[k]) as u64);
                let mut b = Bufs::of(a, tok_p + 4 * i as u64, pos_p + 4 * i as u64, emb_p.iter().map(|&e| e + (i * emb_st * 2) as u64).collect());
                b.cap = base[11] + (i * strides[11]) as u64;
                b.erow = erow_p + (i * h * 2) as u64;
                let mut o = self.net.ops_ask(&b, 0, None).0;
                o.truncate(body);
                o
            })
            .collect();
        let (mut flat, mut steps) = (Vec::<Op>::new(), Vec::new());
        let (mut seqmax, mut layer, mut i) = (0usize, 0usize, 0usize);
        let batched = |ty: i32| matches!(ty, OP_GEMV | OP_HCNORM | OP_DELTA | OP_MOE_UP);
        while i < body {
            let o = tables[0][i];
            let at = flat.len();
            let col = |flat: &mut Vec<Op>, i: usize| flat.extend(tables.iter().map(|tb| tb[i]));
            match o.ty {
                OP_GEMV => {
                    let hzi = self.hzinfo.get(&o.w).copied();
                    if let Some((_, rows, k, _)) = hzi {
                        ensure!(k == o.k as usize && rows >= o.n as usize, "prefill: op {i} shape");
                    }
                    ensure!(hz == hzi.is_some(), "prefill: op {i} has an unknown matrix");
                    steps.push(PfStep::Gemm { at, n: o.n, k: o.k, w: o.w, hz: hzi });
                    col(&mut flat, i);
                    i += 1;
                }
                OP_HCNORM => {
                    steps.push(PfStep::Par { at });
                    col(&mut flat, i);
                    i += 1;
                }
                OP_DELTA => {
                    steps.push(PfStep::Delta { at, items: (o.i0 * 4) as u32, conv: ((2 * o.i1 + o.i0) * 128) as u32 });
                    col(&mut flat, i);
                    i += 1;
                }
                OP_MOE_UP => {
                    ensure!(tables[0][i + 1].ty == OP_MOE_DOWN, "prefill: MOE_UP without MOE_DOWN");
                    steps.push(PfStep::Moe { at, layer });
                    col(&mut flat, i);
                    col(&mut flat, i + 1);
                    layer += 1;
                    i += 2;
                }
                _ => {
                    let j = (i..body).find(|&j| batched(tables[0][j].ty)).unwrap_or(body);
                    let qsa = j == i + 3 && [OP_QSA, OP_QSA_SEL, OP_QSA_ATTN].iter().enumerate().all(|(k, &ty)| tables[0][i + k].ty == ty);
                    steps.push(if qsa { PfStep::Qsa { at } } else { PfStep::Seq { at, m: j - i } });
                    for tb in &tables {
                        flat.extend_from_slice(&tb[i..j]);
                    }
                    seqmax = seqmax.max((j - i) * t);
                    i = j;
                }
            }
        }
        if let Some(b) = &near {
            let k = b.device_ptr(&s).0;
            for o in flat.iter_mut().filter(|o| matches!(o.ty, OP_QSA | OP_QSA_ATTN)) {
                (o.p[3], o.p[4]) = (k, k + kv as u64);
            }
        }
        let m = &self.module;
        let f = PfFuncs {
            stage: m.load_function("pf_stage")?,
            finish: m.load_function("pf_finish")?,
            dequant: m.load_function("pf_dequant")?,
            dequant_n: m.load_function("pf_dequant_n")?,
            delta: m.load_function("pf_delta")?,
            delta_ring: m.load_function("pf_delta_ring")?,
            par: m.load_function("pf_q4_par")?,
            route: m.load_function("pf_q4_route")?,
            group: m.load_function("pf_q4_group")?,
            gather: m.load_function("pf_q4_gather")?,
            act: m.load_function("pf_q4_act")?,
            scatter: m.load_function("pf_q4_scatter")?,
            qsa_kv: m.load_function("pf_qsa_kv")?,
            qsa_comp: m.load_function("pf_qsa_comp")?,
            qsa_tail: m.load_function("pf_qsa_tail")?,
            qsa_score: m.load_function("pf_qsa_score")?,
            qsa_sel: m.load_function("pf_qsa_sel")?,
            qsa_attn: (m.load_function("pf_qsa_attn")?, qsa_smem(d.budget_g, d.ratio)),
        };
        f.qsa_attn.0.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, f.qsa_attn.1 as i32)?;
        for g in [&f.stage, &f.par, &f.qsa_kv, &f.qsa_comp, &f.qsa_score, &f.qsa_sel] {
            g.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem as i32)?;
        }
        let mut regions = Vec::new();
        for _ in 0..nreg {
            regions.push(s.alloc_zeros::<u8>(region)?);
        }
        let nl = self.net.layers.len();
        // (Whatever lane is live, `net` names the caches of lane 0.)
        let host = if self.lanes.is_some() {
            let runs = steps.iter().filter_map(|st| match *st {
                PfStep::Delta { at, .. } => Some((at, t)),
                PfStep::Qsa { at } => Some((at, 3 * t)),
                PfStep::Seq { at, m } => Some((at, m * t)),
                _ => None,
            });
            runs.map(|(at, n)| (at, flat[at..at + n].to_vec())).collect()
        } else {
            Vec::new()
        };
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, std::mem::size_of_val(flat.as_slice())) };
        if std::env::var_os("AMAF_PF_PROF").is_some() {
            eprintln!("q4 prefill: chunk {t}, {} steps, staging {nreg} x {} MiB, {} MiB per token", steps.len(), region >> 20, per_tok >> 10 >> 10);
        }
        // Decoded matrices: in VRAM lent for the prompt if there is room.
        let lent = plan.as_ref().map_or(0, |p| p.decoded);
        let own_w = if lent == 0 { Some(s.alloc_zeros::<u16>(wmax.max(1))?) } else { None };
        let w = own_w.as_ref().map_or(lent, |w| w.device_ptr(&s).0);
        let pass = plan.map(|p| self.pass_setup(p, near, &tables[0][..body])).transpose()?;
        self.pf = Some(Q4Pf {
            pass,
            t,
            blas: cudarc::cublas::CudaBlas::new(s.clone())?,
            f,
            ops: s.clone_htod(bytes)?,
            host,
            lane: 0,
            steps,
            cnts: s.alloc_zeros(seqmax.max(1))?,
            tok,
            pos,
            _acts: acts,
            cap: base[11],
            emb,
            emb_st,
            erow,
            x: s.alloc_zeros((t * xw).max(slots * h))?,
            y: s.alloc_zeros((t * yw).max(slots * h.max(2 * im)))?,
            a: s.alloc_zeros((t * aw).max(slots * im))?,
            w,
            w_len: wmax,
            _w: own_w,
            wb,
            slot: s.alloc_zeros(t * topk)?,
            cnt: s.alloc_zeros(d.ne)?,
            list: s.alloc_zeros(d.ne)?,
            prec: s.alloc_zeros(if hz { nl * 2 * d.ne * 6 } else { 1 })?,
            free: (0..nreg).map(|_| None).collect(),
            regions,
            dma: s.fork()?,
        });
        Ok(())
    }

    /// Where every expert is for the next chunk: its records (`[layer][gate_up | down][E]`;
    /// experts outside VRAM pointed at the staging region of their layer) and, per layer with
    /// such experts in order, the host ranges to copy (region = index % regions).
    pub(super) fn expert_plan(&self, pf: &Q4Pf) -> (Vec<[u64; 6]>, Vec<(usize, Ranges)>) {
        let hz = !self.hzinfo.is_empty();
        let ne = self.net.d.ne;
        let (mut recs, mut plan) = (Vec::new(), Vec::new());
        for (li, l) in self.xls().iter().enumerate() {
            let resident = |e: usize| match &self.cache {
                Some(c) => c.slot[li * ne + e].is_some(),
                None => l.src == 0,
            };
            let (mut gu, mut dn) = (l.gu_rec.clone(), l.dn_rec.clone());
            let mut ranges: Ranges = Vec::new();
            if (0..ne).any(|e| !resident(e)) {
                let region = pf.regions[plan.len() % pf.regions.len()].device_ptr(&self.stream).0;
                for e in (0..ne).filter(|&e| !resident(e)) {
                    let (off, size) = (l.pack.off[e], l.pack.size[e]);
                    l.pack.point(hz, e, region + off as u64, &mut gu[e], &mut dn[e]);
                    let src = match &self.cache {
                        Some(c) => c.home[li * ne + e].expect("an expert outside VRAM has a home").host,
                        None => l.src + off,
                    };
                    // One copy for neighbours on both sides (with their padding).
                    match ranges.last_mut() {
                        Some(r) if e > 0 && !resident(e - 1) && src.wrapping_sub(r.0) == off - r.1 as usize => r.2 = off + size - r.1 as usize,
                        _ => ranges.push((src, off as u64, size)),
                    }
                }
                plan.push((li, ranges));
            }
            recs.extend(gu);
            recs.extend(dn);
        }
        (recs, plan)
    }

    /// Run a prompt chunk batched (no logits): caches and states advance by `ids.len()`.
    pub(super) fn prefill_chunk(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(self.host_pos + ids.len() <= self.maxt, "context limit {} reached", self.maxt);
        self.prefill_lane()?;
        let mut pf = self.pf.take().context("no batched prefill")?;
        let r = if pf.pass.is_some() { self.prefill_pass(&mut pf, ids) } else { self.prefill_chunk_run(&mut pf, ids) };
        self.pf = Some(pf);
        r
    }

    pub(super) fn prefill_chunk_run(&mut self, pf: &mut Q4Pf, ids: &[u32]) -> Result<()> {
        let n = ids.len();
        let p0 = self.host_pos;
        let s = self.stream.clone();
        let d = self.net.d;
        let (h, topk, im, ne) = (d.h, d.topk, d.im, d.ne);
        let hz = !self.hzinfo.is_empty();
        // KVZ: room for the chunk's worst case (set to the real use after it).
        if let Some(k) = self.kvz.as_mut() {
            let need = k.step * n;
            k.reserve(&s, need)?;
        }
        // The tokens, positions and n-gram rows.
        s.memcpy_htod(ids, &mut pf.tok.slice_mut(0..n))?;
        let posv: Vec<i32> = (0..n).map(|i| (p0 + i) as i32).collect();
        s.memcpy_htod(&posv, &mut pf.pos.slice_mut(0..n))?;
        self.upload_embed(pf, ids)?;
        let (rows, ctx) = self.ngram_rows(pf.emb_st, ids)?;
        for (r, e) in rows.iter().zip(pf.emb.iter_mut()) {
            s.memcpy_htod(r, &mut e.slice_mut(0..r.len()))?;
        }
        // Experts: copies in flight first.
        if let Some(c) = self.cache.as_mut() {
            c.finish(&s)?;
        }
        let (mut recs, plan) = self.expert_plan(pf);
        if let Some(x) = &mut self.ssd {
            x.pass(n);
        }
        if hz {
            let flat: Vec<u64> = recs.iter().flatten().copied().collect();
            s.memcpy_htod(&flat, &mut pf.prec.slice_mut(0..flat.len()))?;
        }
        let nreg = pf.regions.len();
        let mut lq = vec![None; self.net.layers.len()];
        for (q, (l, _)) in plan.iter().enumerate() {
            lq[*l] = Some(q);
        }
        let region = |pf: &Q4Pf, q: usize| pf.regions[q % nreg].device_ptr(&s).0;
        let mut ready: Vec<Option<CudaEvent>> = (0..plan.len()).map(|_| None).collect();
        for q in 0..plan.len().min(nreg) {
            ready[q] = Some(stage_copy(&pf.dma, region(pf, q), &plan[q].1, pf.free[q % nreg].as_ref())?);
        }

        let t = pf.t;
        let ops0 = pf.ops.device_ptr(&s).0;
        let osz = std::mem::size_of::<Op>() as u64;
        let (x, y, a, wbuf) = (pf.x.device_ptr(&s).0, pf.y.device_ptr(&s).0, pf.a.device_ptr(&s).0, pf.w);
        let (slot, cnt, list, prec) = (pf.slot.device_ptr(&s).0, pf.cnt.device_ptr(&s).0, pf.list.device_ptr(&s).0, pf.prec.device_ptr(&s).0);
        let handle = *pf.blas.handle();
        let gemm = |w: u64, m: i32, nn: i32, k: i32, xp: u64, yp: u64| gemm(handle, w, m, nn, k, xp, yp);
        let mut prof = PfProf::new(&s)?;
        let nt = n as i32;
        for i in 0..pf.steps.len() {
            let st = pf.steps[i];
            match st {
                PfStep::Moe { at, layer } => {
                    let (up, dn) = (ops0 + at as u64 * osz, ops0 + (at + t) as u64 * osz);
                    let moe = &self.net.layers[layer].moe;
                    unsafe {
                        s.launch_builder(&pf.f.route).arg(&up).launch(cfg((n as u32, 1), 256, 0))?;
                        s.launch_builder(&pf.f.group).arg(&up).arg(&nt).arg(&cnt).arg(&slot).launch(cfg((1, 1), 1024, 0))?;
                    }
                    let counts = s.clone_dtoh(&pf.cnt)?;
                    let tk = n * topk;
                    unsafe { s.launch_builder(&pf.f.gather).arg(&up).arg(&slot).arg(&x).launch(cfg((tk as u32, 1), 128, 0))? };
                    prof.tick(&s, 6)?;
                    let q = lq[layer];
                    if let Some(q) = q {
                        s.wait(ready[q].as_ref().unwrap())?;
                    }
                    prof.tick(&s, 7)?;
                    // Used experts: (expert, first slot, slots).
                    let mut used = Vec::new();
                    let mut o = 0usize;
                    for (e, &c) in counts.iter().enumerate() {
                        if c > 0 {
                            used.push((e, o, c as usize));
                        }
                        o += c as usize;
                    }
                    if let Some(x) = &mut self.ssd {
                        // `counts` has waited for the layers before: their slots are free again.
                        x.start_layer(layer, &used.iter().map(|u| (u.0, u.2)).collect::<Vec<_>>(), n)?;
                        used.sort_by_key(|u| !x.is_ready(layer, u.0));
                        for u in &used {
                            let (at, p) = (x.place(layer, u.0).0, x.file().entries()[layer * ne + u.0].parts);
                            let i = layer * 2 * ne + u.0;
                            (recs[i][0], recs[i + ne][0]) = if hz { (at + p[0], at + p[2]) } else { (at + p[0], at + p[1]) };
                            if hz {
                                (recs[i][2], recs[i + ne][2]) = (at + p[1], at + p[3]);
                            }
                        }
                        if hz {
                            let r = layer * 2 * ne..(layer + 1) * 2 * ne;
                            let flat: Vec<u64> = recs[r.clone()].iter().flatten().copied().collect();
                            s.memcpy_htod(&flat, &mut pf.prec.slice_mut(r.start * 6..r.end * 6))?;
                        }
                    }
                    let rec = |e: usize, half: usize| recs[(layer * 2 + half) * ne + e][0];
                    if hz {
                        let l: Vec<i32> = used.iter().map(|u| u.0 as i32).collect();
                        s.memcpy_htod(&l, &mut pf.list.slice_mut(0..l.len()))?;
                    }
                    // gate_up [2I x H], then down [H x I]: per expert, batches of wb decoded (hz).
                    let mut pending = Vec::new();
                    for (half, rows, k, sl) in [(0usize, 2 * im, h, moe.u_up), (1, h, im, moe.u_down)] {
                        let (xin, stride) = if half == 0 { (x, h) } else { (a, im) };
                        let stride_w = (rows * k) as i64;
                        let tab = prec + ((layer * 2 + half) * ne * 6 * 8) as u64;
                        if half == 1 {
                            unsafe { s.launch_builder(&pf.f.act).arg(&dn).arg(&(tk as i32)).arg(&y).arg(&a).launch(cfg(((tk + n) as u32, 1), 256, 0))? };
                        }
                        for (bi, batch) in used.chunks(if pf.wb > 0 { pf.wb } else { usize::MAX }).enumerate() {
                            if let Some(x) = self.ssd.as_mut() {
                                if hz {
                                    // Dequantization consumes the whole batch at once.
                                    if half == 0 {
                                        for &(e, ..) in batch {
                                            x.wait_for(layer, e)?;
                                        }
                                    }
                                } else {
                                    pending.extend(0..batch.len());
                                    while !pending.is_empty() {
                                        // Both matrices share one read, completed during gate_up.
                                        let pos = if half == 0 { x.wait_any(pending.iter().map(|&j| layer * ne + batch[j].0))? } else { 0 };
                                        let j = pending.swap_remove(pos);
                                        let e = batch[j].0;
                                        let (dev, host) = x.place(layer, e);
                                        let from = host.wrapping_add((rec(e, half) - dev) as usize);
                                        // SAFETY: the expert's matrix in its page-locked slot, not refilled
                                        // before the next layer's `counts`; `w` holds a batch.
                                        unsafe {
                                            let to = wbuf + (j as u64) * stride_w as u64 * 2;
                                            cu::cuMemcpyHtoDAsync_v2(to, from as *const _, stride_w as usize * 2, s.cu_stream()).result()?;
                                        }
                                    }
                                }
                            }
                            if hz {
                                let lp = list + (bi * pf.wb * 4) as u64;
                                let ki = k as i32;
                                unsafe {
                                    s.launch_builder(&pf.f.dequant_n).arg(&tab).arg(&lp).arg(&ki).arg(&wbuf).arg(&stride_w).launch(cfg(
                                        (dq_blocks(sl as usize), batch.len() as u32),
                                        128,
                                        0,
                                    ))?
                                };
                            }
                            for (j, &(e, o, c)) in batch.iter().enumerate() {
                                let wp = if hz || self.ssd.is_some() { wbuf + (j as u64) * stride_w as u64 * 2 } else { rec(e, half) };
                                gemm(wp, rows as i32, c as i32, k as i32, xin + (o * stride * 2) as u64, y + (o * rows * 4) as u64)?;
                            }
                        }
                    }
                    // The shared expert's down on every token.
                    let shw = match self.hzinfo.get(&moe.sh_down) {
                        Some(&(sl, _, _, _)) => {
                            let (ki, sp) = (im as i32, 0i32);
                            unsafe { s.launch_builder(&pf.f.dequant).arg(&moe.sh_down).arg(&ki).arg(&sp).arg(&wbuf).launch(cfg((dq_blocks(sl), 1), 128, 0))? };
                            wbuf
                        }
                        None => moe.sh_down,
                    };
                    gemm(shw, h as i32, nt, im as i32, a + (tk * im * 2) as u64, y + (tk * h * 4) as u64)?;
                    if let Some(q) = q {
                        pf.free[q % nreg] = Some(s.record_event(None)?);
                        if q + nreg < plan.len() {
                            let r = q + nreg;
                            ready[r] = Some(stage_copy(&pf.dma, region(pf, r), &plan[r].1, pf.free[r % nreg].as_ref())?);
                        }
                    }
                    unsafe { s.launch_builder(&pf.f.scatter).arg(&dn).arg(&slot).arg(&(tk as i32)).arg(&y).launch(cfg(((tk + n) as u32, 1), 256, 0))? };
                    prof.tick(&s, 8)?;
                }
                _ => self.pf_step(pf, st, n, p0, None, &mut prof)?,
            }
        }
        if prof.on() {
            s.synchronize()?;
            let acc = prof.acc;
            eprintln!(
                "q4 pf chunk {n}: stage {:.1} dequant {:.1} gemm {:.1} finish {:.1} seq {:.1} par+delta {:.1} route {:.1} dma wait {:.1} experts {:.1} ms",
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8]
            );
        }
        s.memcpy_htod(&[(p0 + n) as i32], &mut self.pos)?;
        if let Some(k) = self.kvz.as_mut() {
            let (cnt, err) = k.counters(&s)?;
            ensure!(err == 0, "KVZ overflow pool exhausted in a prefill chunk");
            k.used = cnt;
        }
        self.ple_ctx = ctx;
        let cap = pf.cap;
        self.df_append(cap, n, p0)?;
        self.host_pos += n;
        self.since += n;
        Ok(())
    }
}
