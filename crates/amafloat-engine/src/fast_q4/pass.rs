//! Long prompts layer by layer: when the experts come from the SSD, reading them is what a
//! prompt costs, and going chunk by chunk reads nearly all of them again for every chunk. Here
//! thousands of tokens (a pass) go through a layer before the next layer starts, so that every
//! expert is read, copied and decoded once per pass. Only what lives from the router of a layer
//! to the mixer of the next is kept per token; everything else runs in small chunks that share
//! their buffers.

use super::*;
use std::ops::Range;

/// GPU times of a prompt chunk by kind of step (AMAF_PF_PROF).
pub(super) struct PfProf {
    last: Option<CudaEvent>,
    pub(super) acc: [f64; 9],
}

impl PfProf {
    pub(super) fn new(s: &Arc<CudaStream>) -> Result<Self> {
        let on = std::env::var_os("AMAF_PF_PROF").is_some();
        let last = on.then(|| s.record_event(Some(cu::CUevent_flags::CU_EVENT_DEFAULT))).transpose()?;
        Ok(Self { last, acc: [0.0; 9] })
    }

    pub(super) fn on(&self) -> bool {
        self.last.is_some()
    }

    pub(super) fn tick(&mut self, s: &Arc<CudaStream>, i: usize) -> Result<()> {
        if let Some(last) = &mut self.last {
            let e = s.record_event(Some(cu::CUevent_flags::CU_EVENT_DEFAULT))?;
            self.acc[i] += last.elapsed_ms(&e)? as f64;
            *last = e;
        }
        Ok(())
    }
}

pub(super) fn cfg(grid: (u32, u32), block: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: smem }
}

/// Blocks of pf_dequant for a matrix of so many slices.
pub(super) fn dq_blocks(slices: usize) -> u32 {
    ((slices * 32 * HZ_ROWS) as u32).div_ceil(128)
}

/// C[n][m] (f32, column-major m x n) = W[m][k] (bf16 rows) . X[n][k].
pub(super) fn gemm(handle: cudarc::cublas::sys::cublasHandle_t, w: u64, m: i32, n: i32, k: i32, x: u64, y: u64) -> Result<()> {
    use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
    let (one, zero) = (1.0f32, 0.0f32);
    // SAFETY: pointers to device buffers of at least these sizes.
    unsafe {
        cudarc::cublas::result::gemm_ex(
            handle,
            cublasOperation_t::CUBLAS_OP_T,
            cublasOperation_t::CUBLAS_OP_N,
            m,
            n,
            k,
            &one as *const f32 as *const _,
            w as *const _,
            cudaDataType::CUDA_R_16BF,
            k,
            x as *const _,
            cudaDataType::CUDA_R_16BF,
            k,
            &zero as *const f32 as *const _,
            y as *mut _,
            cudaDataType::CUDA_R_32F,
            m,
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )?;
    }
    Ok(())
}

/// Copy `rows` rows of `width` bytes between device buffers with these row strides.
fn copy_rows(s: &CudaStream, src: (u64, usize), dst: (u64, usize), width: usize, rows: usize) -> Result<()> {
    let c = cu::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: cu::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        srcHost: std::ptr::null(),
        srcDevice: src.0,
        srcArray: std::ptr::null_mut(),
        srcPitch: src.1,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: cu::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        dstHost: std::ptr::null_mut(),
        dstDevice: dst.0,
        dstArray: std::ptr::null_mut(),
        dstPitch: dst.1,
        WidthInBytes: width,
        Height: rows,
    };
    // SAFETY: both buffers hold `rows` rows of their stride, at least `width` bytes each.
    unsafe { cu::cuMemcpy2DAsync_v2(&c, s.cu_stream()).result()? };
    Ok(())
}

/// Activation buffers (`Dims::buf_bytes`) that live past a chunk.
const HS: usize = 0;
const HCD: usize = 2;
const MIXED: usize = 4;
const PROJ: usize = 5;
const YBUF: usize = 9;
const ROUTE: usize = 10;
/// What the experts and the next layer need of a layer's chunk, and what they left for the
/// next layer's.
const STORE: [usize; 5] = [HS, HCD, MIXED, PROJ, ROUTE];
const LOAD: [usize; 5] = [HS, HCD, PROJ, YBUF, ROUTE];

/// After the 12 activation buffers in `fit_pass`: the experts' ring, the decoded matrices.
const RING: usize = 12;
const DECODED: usize = 13;

/// Sizes of a pass (`Q4Fast::pass_plan`).
pub(super) struct Plan {
    /// Tokens per chunk and per pass.
    pub(super) t: usize,
    pub(super) cap: usize,
    /// Experts per batch, and the elements their decoded matrices take.
    wb: usize,
    pub(super) w: usize,
    /// Per buffer of STORE and LOAD its bytes per token, and its address in the VRAM lent
    /// (0: to be allocated).
    width: [usize; 12],
    at: [u64; 12],
    /// The same for the ring and for the decoded matrices.
    ring: u64,
    pub(super) decoded: u64,
}

pub(super) struct Pass {
    pub(super) cap: usize,
    wb: usize,
    width: [usize; 12],
    /// The buffers of STORE and LOAD, a row per token.
    keep: [u64; 12],
    _own: Vec<CudaSlice<u8>>,
    /// K and V of the layer at work, if the caches live in host memory.
    near: Option<CudaSlice<u8>>,
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    /// Every token's MOE_UP, then every token's MOE_DOWN, on those rows.
    ops: CudaSlice<u8>,
    /// The (token, rank) pairs by expert (as pf_q4_group: token * 16 + rank).
    slot: CudaSlice<i32>,
    /// hz: the records of a batch's gate_ups, then of its downs, and 0, 1, 2, ..
    recs: CudaSlice<u64>,
    list: CudaSlice<i32>,
    /// Experts from the SSD: two batches in VRAM, one computing, one arriving; the event after
    /// the last use of each.
    ring: [u64; 2],
    free: [Option<CudaEvent>; 2],
}

/// The most tokens up to `want` (at least `t`) of a pass whose buffers fit in `left` bytes and the
/// blocks `lent`: `width` bytes per token and buffer, `row` more that are never lent, and the
/// `fixed` buffers (index, bytes). With where they go in `lent` (0: nowhere).
fn fit_pass(
    want: usize,
    lent: &[(u64, usize)],
    left: usize,
    t: usize,
    row: usize,
    fixed: [(usize, usize); 2],
    width: &[usize; 12],
) -> Option<(usize, [u64; 14])> {
    let place = |cap: usize| {
        let mut need: Vec<_> = (0..12).map(|b| (b, cap * width[b])).chain(fixed).filter(|n| n.1 > 0).collect();
        need.sort_by_key(|n| std::cmp::Reverse(n.1));
        let mut blocks = lent.to_vec();
        let (mut at, mut own) = ([0u64; 14], cap * row);
        for (b, need) in need {
            match blocks.iter_mut().filter(|k| k.1 >= need).min_by_key(|k| k.1) {
                Some(k) => {
                    at[b] = k.0;
                    *k = (k.0 + need as u64, k.1 - need);
                }
                None => own += need,
            }
        }
        (own <= left).then_some(at)
    };
    let mut cap = want;
    while cap >= t {
        if let Some(at) = place(cap) {
            return Some((cap, at));
        }
        cap -= cap.div_ceil(64);
    }
    None
}

impl Q4Fast {
    /// Tokens a prompt may take through a layer at once (AMAF_Q4_PF_PASS); 0: chunk by chunk.
    pub(super) fn pass_tokens(&self) -> usize {
        if self.cache.is_some() || self.lanes.is_some() || self.net.d.cap > 0 {
            return 0;
        }
        env_or("AMAF_Q4_PF_PASS", if self.ssd.is_some() { 16384 } else { 0 })
    }

    /// Run a prompt (no logits) in passes (or chunks: `pass_tokens` 0); false: there is no VRAM for them, nothing was run.
    pub(super) fn feed_passes(&mut self, ids: &[u32]) -> Result<bool> {
        ensure!(self.host_pos + ids.len() < self.maxt, "context limit {} reached", self.maxt);
        self.stream.synchronize()?;
        // The VRAM of the experts from the SSD: a pass has its own copies of them.
        let tier = self.ssd.as_mut().map_or(0, |x| x.drop_vram());
        // Freed in stream order: free for others once the stream has got there.
        self.stream.synchronize()?;
        let want = self.pass_tokens().min(ids.len());
        let mut r = self.prefill_setup((want > 0).then_some((want, &[])));
        let cap = |m: &Self| m.pf.as_ref().and_then(|p| p.pass.as_ref()).map_or(0, |p| p.cap);
        let mut parked = None;
        // (AMAF_Q4_PF_LEND=1: always, for tests.)
        if cap(self) < want || want > 0 && env_or("AMAF_Q4_PF_LEND", 0u32) != 0 {
            // Several passes: with lm_head's VRAM, idle until the last token, they are fewer.
            self.pf = None;
            self.stream.synchronize()?;
            parked = self.park_head()?;
            let lent: Vec<_> =
                self.head_bufs.iter().filter(|_| parked.is_some()).map(|&i| (self.mem.keep[i].addr(&self.stream), self.mem.keep[i].len())).collect();
            r = self.prefill_setup(Some((want, &lent)));
        }
        if let Err(e) = &r {
            crate::runtime::note!("batched prefill off ({e:#}): this prompt runs token by token");
        }
        // (A chunk instead of a pass if that is all there is VRAM for.)
        let t = self.pf.as_ref().map(|p| p.pass.as_ref().map_or(p.t, |x| x.cap));
        let run = t.map(|t| ids.chunks(ids.len().div_ceil(ids.len().div_ceil(t))).try_for_each(|c| self.prefill_chunk(c)));
        // Whatever happened: the VRAM goes back.
        self.stream.synchronize()?;
        self.pf = None;
        if let Some(at) = parked {
            self.unpark_head(at)?;
        }
        self.stream.synchronize()?;
        if tier > 0 {
            let free = self._ctx.mem_get_info()?.0.saturating_sub(16 << 20);
            // Without it the kernel reads them from host memory: slower, the same results.
            if let Err(e) = self.ssd.as_mut().unwrap().add_vram(&self.stream, tier.min(free)) {
                crate::runtime::note!("no VRAM for experts after the prompt ({e:#}): they stay in host memory");
            }
        }
        run.transpose().map(|r| r.is_some())
    }

    /// Move lm_head's large buffers to host memory of the experts from the SSD (the GPU idle).
    fn park_head(&mut self) -> Result<Option<*mut u8>> {
        let bufs: Vec<_> = self.head_bufs.iter().map(|&i| (self.mem.keep[i].addr(&self.stream), self.mem.keep[i].len())).collect();
        let total: usize = bufs.iter().map(|b| b.1).sum();
        let Some(at) = self.ssd.as_mut().filter(|_| total > 0).and_then(|x| x.park(total)) else { return Ok(None) };
        let mut to = at;
        for (dev, len) in bufs {
            // SAFETY: `park` gave `total` bytes, page-locked.
            unsafe {
                cu::cuMemcpyDtoHAsync_v2(to as *mut _, dev, len, self.stream.cu_stream()).result()?;
                to = to.add(len);
            }
        }
        self.stream.synchronize()?;
        Ok(Some(at))
    }

    /// Bring lm_head back.
    fn unpark_head(&mut self, at: *mut u8) -> Result<()> {
        let mut from = at;
        for &i in &self.head_bufs {
            let b = &self.mem.keep[i];
            // SAFETY: as `park_head` left them; nothing else uses either side.
            unsafe {
                cu::cuMemcpyHtoDAsync_v2(b.addr(&self.stream), from as *const _, b.len(), self.stream.cu_stream()).result()?;
                from = from.add(b.len());
            }
        }
        self.stream.synchronize()?;
        self.ssd.as_mut().unwrap().unpark();
        Ok(())
    }

    /// Bytes of a K or V cache in host memory (0: they are in VRAM).
    pub(super) fn host_kv_len(&self) -> usize {
        let host = |i: usize| if let Buf::Host(_, n) = &self.mem.keep[i] { *n } else { 0 };
        self.state.iter().find(|b| b.1 == Q4Part::Kv).map_or(0, |b| host(b.0))
    }

    /// Copy the rows `rows` of layer `l`'s caches from host memory to `Pass::near`, or `back`.
    fn copy_kv(&self, pf: &Q4Pf, l: usize, rows: Range<usize>, back: bool) -> Result<()> {
        let Some(near) = pf.pass.as_ref().and_then(|p| p.near.as_ref()) else { return Ok(()) };
        let Some(Mixer::Attn(a)) = self.net.layers.get(l).map(|x| &x.mixer) else { return Ok(()) };
        let d = self.net.d;
        let near = near.device_ptr(&self.stream).0;
        for (c, at) in [a.kc, a.vc].into_iter().enumerate() {
            let find = |b: &Buf| if let Buf::Host(p, n) = b { (p.dev == at).then(|| (p.host_ptr() as *mut u8, *n)) } else { None };
            let (host, len) = self.mem.keep.iter().find_map(find).context("no such cache in host memory")?;
            for h in 0..d.nkv {
                let parts = if self.kvz.is_some() {
                    crate::kvz::Layout { heads: d.nkv, ctx: d.maxt, hd: d.hd }.ranges_slice(h, rows.clone()).to_vec()
                } else {
                    vec![((h * d.maxt + rows.start) * d.hd * 2, rows.len() * d.hd * 2)]
                };
                for (off, n) in parts.into_iter().filter(|p| p.1 > 0) {
                    ensure!(off + n <= len, "cache rows {rows:?} out of bounds");
                    let dev = near + (c * len + off) as u64;
                    // SAFETY: inside both buffers; page-locked, and used by this stream's work only.
                    unsafe {
                        let host = host.add(off) as *mut std::ffi::c_void;
                        if back {
                            cu::cuMemcpyDtoHAsync_v2(host, dev, n, self.stream.cu_stream()).result()?;
                        } else {
                            cu::cuMemcpyHtoDAsync_v2(dev, host, n, self.stream.cu_stream()).result()?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Bytes of a ring batch.
    fn ring_bytes(&self, wb: usize) -> usize {
        self.ssd.as_ref().map_or(0, |x| wb * x.stride())
    }

    /// How a pass of up to `want` tokens fits in `free` bytes of VRAM and the blocks `lent`, with `per_tok` bytes for a
    /// token of a chunk and `wmax` elements for the largest dense matrix. None: not even a chunk.
    pub(super) fn pass_plan(&self, want: usize, lent: &[(u64, usize)], free: usize, per_tok: usize, wmax: usize, one: &[Op]) -> Option<Plan> {
        let d = self.net.d;
        let hz = !self.hzinfo.is_empty();
        let wb = env_or("AMAF_Q4_PF_WB", 8usize).max(1);
        let experts = if hz { wb * 3 * d.im * d.h } else { 0 };
        let mut width = [0; 12];
        for (i, b) in d.buf_bytes().into_iter().enumerate().filter(|(i, _)| STORE.contains(i) || LOAD.contains(i)) {
            width[i] = b.next_multiple_of(256);
        }
        // Of the projections only the router's, not the mixers'.
        let n1 = self.net.layers.iter().map(|l| l.moe.n1 as usize).max().unwrap_or(0);
        width[PROJ] = (n1 * 2).next_multiple_of(256).min(width[PROJ]);
        let kvz = self.kvz.as_ref().map_or(0, |k| 2 * k.step * 16);
        let slots = d.h * 2 + d.h.max(2 * d.im) * 4 + d.im * 2 + d.topk * 4;
        let row = 2 * size_of_val(&one[0]) + 8 + slots + kvz;
        // Tokens per chunk: 128 or 256, fewer while their buffers take more than a third.
        let left = free.checked_sub(wmax.max(experts) * 2 + (64 << 20))?;
        let small = if left < 1 << 30 { 128 } else { 256 };
        let most = std::env::var("AMAF_PREFILL_T").ok().and_then(|v| v.parse().ok()).unwrap_or(small).clamp(1, want.max(1));
        let mut t = most;
        while t > 16 && t * per_tok > left / 3 {
            t /= 2;
        }
        let fit = |w: usize, t: usize| {
            let left = free.checked_sub((64 << 20) + t * per_tok)?;
            let fixed = [(RING, 2 * self.ring_bytes(wb)), (DECODED, (w * 2).next_multiple_of(256))];
            fit_pass(want, lent, left, t, row, fixed, &width).map(|(cap, at)| (w, t, cap, at))
        };
        let least = wmax.max(experts);
        let plan = fit(least, t)?;
        // VRAM that saves no pass goes to all matrices of a layer but the experts (`pass_dense`),
        // then to longer chunks. (AMAF_Q4_PF_DENSE=0: neither, for tests.)
        let mut room = self.dense_elems(one);
        room.retain(|&w| w > least);
        room.push(least);
        let longer = || std::iter::successors(Some(most), |&x| (x > t).then_some(x / 2));
        let spare = env_or("AMAF_Q4_PF_DENSE", 1u32) != 0;
        let better = room.iter().filter(|_| spare).flat_map(|&w| longer().map(move |t| (w, t))).filter_map(|(w, t)| fit(w, t));
        let (w, t, cap, at) = better.into_iter().find(|p| want.div_ceil(p.2) == want.div_ceil(plan.2)).unwrap_or(plan);
        Some(Plan { t, cap, wb, w, width, at: std::array::from_fn(|b| at[b]), ring: at[RING], decoded: at[DECODED] })
    }

    /// Elements of every layer's matrices (hz) other than the experts, decoded; the largest first.
    fn dense_elems(&self, one: &[Op]) -> Vec<usize> {
        let layer = |ops: &[Op]| {
            let size = |o: &Op| self.hzinfo.get(&o.w).map(|i| (o.w, (i.1 * i.2).next_multiple_of(128)));
            ops.iter().filter(|o| o.ty == OP_GEMV).filter_map(size).collect::<HashMap<_, _>>().values().sum()
        };
        let mut v: Vec<usize> = one.split(|o| o.ty == OP_MOE_UP).map(layer).collect();
        v.sort_by_key(|&x| std::cmp::Reverse(x));
        v.dedup();
        v
    }

    /// The buffers of a pass; `one`: a token's op table.
    pub(super) fn pass_setup(&self, p: Plan, near: Option<CudaSlice<u8>>, one: &[Op]) -> Result<Pass> {
        let s = &self.stream;
        let d = self.net.d;
        let (mut keep, mut own) = (p.at, Vec::new());
        for (k, &w) in keep.iter_mut().zip(&p.width).filter(|(k, w)| **k == 0 && **w > 0) {
            let b = s.alloc_zeros::<u8>(p.cap * w)?;
            *k = b.device_ptr(s).0;
            own.push(b);
        }
        let at = |b: usize, i: usize| keep[b] + (i * p.width[b]) as u64;
        // The tables of all layers' experts are the same but for the weights, which these
        // kernels do not read.
        let find = |ty: i32| one.iter().find(|o| o.ty == ty).context("no MoE op");
        let (up, down) = (*find(OP_MOE_UP)?, *find(OP_MOE_DOWN)?);
        let ups = (0..p.cap).map(|i| Op { x: at(MIXED, i), ..up });
        let downs = (0..p.cap).map(|i| Op { y: at(YBUF, i), p: [at(PROJ, i) + 2 * d.ne as u64, 0, 0, 0, 0, 0, 0], ..down });
        let ops: Vec<Op> = ups.chain(downs).collect();
        // SAFETY: Op is repr(C) plain data.
        let ops = s.clone_htod(unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, size_of_val(ops.as_slice())) })?;
        let len = self.ring_bytes(p.wb);
        let mut ring = p.ring;
        if ring == 0 && len > 0 {
            let b = s.alloc_zeros::<u8>(2 * len)?;
            ring = b.device_ptr(s).0;
            own.push(b);
        }
        let ring = [ring, ring + len as u64];
        if std::env::var_os("AMAF_PF_PROF").is_some() {
            eprintln!(
                "q4 prefill: passes of {} tokens in chunks of {}, {} KiB per token, {} experts per batch",
                p.cap,
                p.t,
                p.width.iter().sum::<usize>() >> 10,
                p.wb
            );
        }
        Ok(Pass {
            cap: p.cap,
            wb: p.wb,
            width: p.width,
            keep,
            _own: own,
            near,
            tok: s.alloc_zeros(p.cap)?,
            pos: s.alloc_zeros(p.cap)?,
            ops,
            slot: s.alloc_zeros(p.cap * d.topk)?,
            recs: s.alloc_zeros(2 * p.wb * 6)?,
            list: s.clone_htod(&(0..p.wb as i32).collect::<Vec<_>>())?,
            ring,
            free: [None, None],
        })
    }

    /// The embedding rows of a chunk's tokens (`Net::embed_host`).
    pub(super) fn upload_embed(&self, pf: &mut Q4Pf, ids: &[u32]) -> Result<()> {
        if let (Some((w, _)), Some(e)) = (&self.erow, pf.erow.as_mut()) {
            let h = self.net.d.h;
            let mut rows = Vec::with_capacity(ids.len() * h);
            for &t in ids {
                rows.extend_from_slice(&w.row(t as usize)?);
            }
            self.stream.memcpy_htod(&rows, &mut e.slice_mut(0..rows.len()))?;
        }
        Ok(())
    }

    /// Per PLE layer the n-gram rows of the next tokens, `st` elements each, and the context
    /// after them.
    pub(super) fn ngram_rows(&self, st: usize, ids: &[u32]) -> Result<(Vec<Vec<u16>>, [u32; 2])> {
        let (mut ctx, eos, hpn) = (self.ple_ctx, self.eos, self.hpn);
        let mut ctxs = Vec::with_capacity(ids.len());
        for &t in ids {
            ctxs.push(ctx);
            ctx = [ctx[1], t];
        }
        let rows = |p: &qwen4::Ple| -> Result<Vec<u16>> {
            let mut out = vec![0; st * ids.len()];
            out.par_chunks_mut(st).enumerate().try_for_each(|(i, dst)| p.fill_rows(ctxs[i], ids[i], eos, hpn, &mut dst[..p.key_proj.shape[1]]))?;
            Ok(out)
        };
        Ok((self.ples.iter().map(rows).collect::<Result<_>>()?, ctx))
    }

    /// Run a step other than the experts on the first `n` tokens of the chunk buffers, the first
    /// at position `p0`; `ready`: its matrix in BF16, if that has been decoded before.
    pub(super) fn pf_step(&mut self, pf: &mut Q4Pf, st: PfStep, n: usize, p0: usize, ready: Option<u64>, prof: &mut PfProf) -> Result<()> {
        let s = self.stream.clone();
        let d = self.net.d;
        let osz = size_of::<Op>() as u64;
        let ops0 = pf.ops.device_ptr(&s).0;
        let (x, y, wbuf) = (pf.x.device_ptr(&s).0, pf.y.device_ptr(&s).0, pf.w);
        let handle = *pf.blas.handle();
        let nt = n as i32;
        // AMAF_Q4_PF_QSA=0: QSA token by token (A/B).
        let qsa_on = std::env::var("AMAF_Q4_PF_QSA").map_or(true, |v| v != "0");
        match st {
            PfStep::Gemm { at, n: rows, k, w, hz: hzi } => {
                let ops = ops0 + at as u64 * osz;
                // SAFETY (launches below): arguments match the kernels; the tables point at live buffers.
                unsafe { s.launch_builder(&pf.f.stage).arg(&ops).arg(&x).launch(cfg((n as u32, 1), 256, self.smem))? };
                prof.tick(&s, 0)?;
                let wd = match (ready, hzi) {
                    (Some(at), _) => at,
                    (None, None) => w,
                    (None, Some((sl, _, _, split))) => {
                        let sp = split as i32;
                        unsafe { s.launch_builder(&pf.f.dequant).arg(&w).arg(&k).arg(&sp).arg(&wbuf).launch(cfg((dq_blocks(sl), 1), 128, 0))? };
                        prof.tick(&s, 1)?;
                        wbuf
                    }
                };
                gemm(handle, wd, rows, nt, k, x, y)?;
                prof.tick(&s, 2)?;
                unsafe { s.launch_builder(&pf.f.finish).arg(&ops).arg(&y).arg(&rows).launch(cfg(((rows as u32).div_ceil(256), n as u32), 256, 0))? };
                prof.tick(&s, 3)?;
            }
            PfStep::Seq { at, m: per } => {
                let ops = ops0 + at as u64 * osz;
                let nops = (per * n) as i32;
                let null = 0u64;
                unsafe {
                    let mut b = s.launch_builder(&self.func);
                    b.arg(&ops).arg(&nops).arg(&mut self.bar).arg(&self.bar_base).arg(&null).arg(&mut pf.cnts);
                    b.launch_cooperative(cfg((self.grid, 1), 256, self.smem))?;
                }
                self.bar_base += (nops as u64 - 1) * self.grid as u64;
                prof.tick(&s, 4)?;
            }
            PfStep::Qsa { at } => {
                let ops = ops0 + at as u64 * osz;
                if !qsa_on {
                    let nops = (3 * n) as i32;
                    let null = 0u64;
                    unsafe {
                        let mut b = s.launch_builder(&self.func);
                        b.arg(&ops).arg(&nops).arg(&mut self.bar).arg(&self.bar_base).arg(&null).arg(&mut pf.cnts);
                        b.launch_cooperative(cfg((self.grid, 1), 256, self.smem))?;
                    }
                    self.bar_base += (nops as u64 - 1) * self.grid as u64;
                    prof.tick(&s, 4)?;
                    return Ok(());
                }
                let (r, b, st) = (d.ratio, d.budget_g, 3i32);
                let (g0, g1) = (p0 / r, (p0 + n) / r);
                let g0i = g0 as i32;
                unsafe {
                    s.launch_builder(&pf.f.qsa_kv).arg(&ops).arg(&st).launch(cfg((d.nkv as u32, n as u32), 256, self.smem))?;
                    if g1 > g0 {
                        s.launch_builder(&pf.f.qsa_comp).arg(&ops).arg(&st).arg(&g0i).launch(cfg(((g1 - g0) as u32, 1), 256, self.smem))?;
                    }
                    s.launch_builder(&pf.f.qsa_tail).arg(&ops).arg(&st).arg(&nt).launch(cfg((1, 1), 256, 0))?;
                }
                // Tokens from `j0` have more than B complete groups, (pos + 1) / R, and select: their
                // scores and groups go to the GEMM buffers, idle here.
                let j0 = n.min(((b + 1) * r - 1).saturating_sub(p0));
                let fit = pf.y.len() / g1.max(1);
                ensure!(j0 == n || fit > 0 && pf.x.len() / 2 >= n * b, "no room for the scores of {g1} groups");
                let (stride, blocks) = (g1 as i64, g1.div_ceil(256) as u32);
                for j in (j0..n).step_by(fit.max(1)) {
                    let m = fit.min(n - j) as u32;
                    let (o, sel) = (ops + (3 * j) as u64 * osz, x + (j * b * 4) as u64);
                    unsafe {
                        s.launch_builder(&pf.f.qsa_score).arg(&o).arg(&st).arg(&y).arg(&stride).launch(cfg((blocks, m), 256, self.smem))?;
                        s.launch_builder(&pf.f.qsa_sel).arg(&o).arg(&st).arg(&y).arg(&stride).arg(&sel).launch(cfg((m, 1), 256, self.smem))?;
                    }
                }
                let (attn, smem) = &pf.f.qsa_attn;
                let tiles = (d.nkv * (d.nh / d.nkv).div_ceil(8)) as u32;
                unsafe { s.launch_builder(attn).arg(&ops).arg(&st).arg(&x).launch(cfg((tiles, n as u32), 256, *smem))? };
                prof.tick(&s, 4)?;
            }
            PfStep::Par { at } => {
                let ops = ops0 + at as u64 * osz;
                unsafe { s.launch_builder(&pf.f.par).arg(&ops).launch(cfg((d.ns as u32, n as u32), 256, self.smem))? };
                prof.tick(&s, 5)?;
            }
            PfStep::Delta { at, items, conv } => {
                let ops = ops0 + at as u64 * osz;
                unsafe {
                    s.launch_builder(&pf.f.delta).arg(&ops).arg(&nt).launch(cfg((items, 1), 256, 0))?;
                    s.launch_builder(&pf.f.delta_ring).arg(&ops).arg(&nt).launch(cfg((conv.div_ceil(256), 1), 256, 0))?;
                }
                prof.tick(&s, 5)?;
            }
            PfStep::Moe { .. } => unreachable!("experts are not a step of a chunk"),
        }
        Ok(())
    }

    /// Run up to `Pass::cap` prompt tokens layer by layer (no logits).
    pub(super) fn prefill_pass(&mut self, pf: &mut Q4Pf, ids: &[u32]) -> Result<()> {
        let s = self.stream.clone();
        let (n, p0, t, nl) = (ids.len(), self.host_pos, pf.t, self.net.layers.len());
        ensure!(n <= pf.pass.as_ref().unwrap().cap, "{n} tokens in one pass");
        if let Some(k) = self.kvz.as_mut() {
            let need = k.step * n;
            k.reserve(&s, need)?;
        }
        let (rows, ctx) = self.ngram_rows(pf.emb_st, ids)?;
        {
            let ps = pf.pass.as_mut().unwrap();
            s.memcpy_htod(ids, &mut ps.tok.slice_mut(0..n))?;
            let posv: Vec<i32> = (p0..p0 + n).map(|i| i as i32).collect();
            s.memcpy_htod(&posv, &mut ps.pos.slice_mut(0..n))?;
        }
        if let Some(x) = &mut self.ssd {
            x.pass(n);
        }
        // From the experts of a layer to the router of the next.
        let mut parts: Vec<Range<usize>> = Vec::new();
        let mut from = 0;
        for (i, st) in pf.steps.iter().enumerate() {
            if let PfStep::Moe { .. } = st {
                parts.push(from..i);
                from = i + 1;
            }
        }
        parts.push(from..pf.steps.len());
        ensure!(parts.len() == nl + 1, "{} MoE steps of {nl}", parts.len() - 1);
        let mut prof = PfProf::new(&s)?;
        let mut ple = 0;
        for (l, part) in parts.into_iter().enumerate() {
            let has_ple = self.net.layers.get(l).is_some_and(|x| x.ple.is_some());
            let ready = if n > t { self.pass_dense(pf, &pf.steps[part.clone()])? } else { HashMap::new() };
            self.copy_kv(pf, l, 0..p0, false)?;
            prof.tick(&s, 1)?;
            for i in (0..n).step_by(t) {
                let m = t.min(n - i);
                let ps = pf.pass.as_ref().unwrap();
                s.memcpy_dtod(&ps.tok.slice(i..i + m), &mut pf.tok.slice_mut(0..m))?;
                s.memcpy_dtod(&ps.pos.slice(i..i + m), &mut pf.pos.slice_mut(0..m))?;
                if l == 0 {
                    self.upload_embed(pf, &ids[i..i + m])?;
                } else {
                    self.pass_copy(pf, &LOAD, i, m, false)?;
                }
                if has_ple {
                    let st = pf.emb_st;
                    s.memcpy_htod(&rows[ple][i * st..(i + m) * st], &mut pf.emb[ple].slice_mut(0..m * st))?;
                }
                for j in part.clone() {
                    let st = pf.steps[j];
                    let at = if let PfStep::Gemm { w, .. } = st { ready.get(&w).copied() } else { None };
                    self.pf_step(pf, st, m, p0 + i, at, &mut prof)?;
                }
                if l < nl {
                    let PfStep::Moe { at, .. } = pf.steps[part.end] else { unreachable!() };
                    let up = pf.ops.device_ptr(&s).0 + (at * size_of::<Op>()) as u64;
                    // SAFETY: the chunk's MOE_UP ops, on live buffers.
                    unsafe { s.launch_builder(&pf.f.route).arg(&up).launch(cfg((m as u32, 1), 256, 0))? };
                    self.pass_copy(pf, &STORE, i, m, true)?;
                }
                prof.tick(&s, 6)?;
            }
            self.copy_kv(pf, l, p0..p0 + n, true)?;
            ple += has_ple as usize;
            if l < nl {
                self.pass_experts(pf, l, n)?;
                prof.tick(&s, 8)?;
            }
        }
        if prof.on() {
            s.synchronize()?;
            let a = prof.acc;
            eprintln!(
                "q4 pf pass {n}: stage {:.1} dequant {:.1} gemm {:.1} finish {:.1} seq + attention {:.1} par + delta {:.1} route + copies {:.1} experts {:.1} ms",
                a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[8]
            );
        }
        s.memcpy_htod(&[(p0 + n) as i32], &mut self.pos)?;
        if let Some(k) = self.kvz.as_mut() {
            let (cnt, err) = k.counters(&s)?;
            ensure!(err == 0, "KVZ overflow pool exhausted in a prompt");
            k.used = cnt;
        }
        self.ple_ctx = ctx;
        self.host_pos += n;
        self.since += n;
        Ok(())
    }

    /// Decode the matrices of these steps (hz) for all chunks of a pass, as many as the experts'
    /// buffer holds: it is idle between two layers' experts. Its start stays free for the others,
    /// which every chunk decodes again. Returns where they are, by the address of the weights.
    fn pass_dense(&self, pf: &Q4Pf, steps: &[PfStep]) -> Result<HashMap<u64, u64>> {
        let s = &self.stream;
        let mut mats: Vec<(u64, i32, HzInfo)> = Vec::new();
        for st in steps {
            if let PfStep::Gemm { k, w, hz: Some(i), .. } = *st
                && mats.iter().all(|m| m.0 != w)
            {
                mats.push((w, k, i));
            }
        }
        let size = |m: &(u64, i32, HzInfo)| m.2.1 * m.2.2;
        mats.sort_by_key(|m| std::cmp::Reverse(size(m)));
        let (base, mut end) = (pf.w, pf.w_len);
        // The largest matrix that did not fit: every chunk decodes it at the start of the buffer.
        let mut left = 0;
        let mut at = HashMap::new();
        for (i, m) in mats.iter().enumerate() {
            // (The next one is the largest of those not placed yet.)
            if size(m).next_multiple_of(128) + left.max(mats.get(i + 1).map_or(0, size)) > end {
                left = left.max(size(m));
                continue;
            }
            // (GEMM inputs and the decoder's wide stores are aligned.)
            let to = (end - size(m)) & !127;
            let (sl, _, _, split) = m.2;
            let (to_p, sp) = (base + to as u64 * 2, split as i32);
            // SAFETY: the matrix's decoded size fits at `to`; the experts of the layer before, which
            // used the buffer, come earlier in the stream.
            unsafe { s.launch_builder(&pf.f.dequant).arg(&m.0).arg(&m.1).arg(&sp).arg(&to_p).launch(cfg((dq_blocks(sl), 1), 128, 0))? };
            at.insert(m.0, to_p);
            end = to;
        }
        Ok(at)
    }

    /// Copy buffers `which` of the chunk that starts at token `i` of the pass, `m` tokens, to
    /// the pass (`store`) or from it.
    fn pass_copy(&self, pf: &Q4Pf, which: &[usize], i: usize, m: usize, store: bool) -> Result<()> {
        let s = &self.stream;
        let ps = pf.pass.as_ref().unwrap();
        let strides = self.net.d.buf_bytes();
        for &b in which {
            let w = ps.width[b];
            let chunk = (pf._acts[b].device_ptr(s).0, strides[b].next_multiple_of(256));
            let kept = (ps.keep[b] + (i * w) as u64, w);
            let (src, dst) = if store { (chunk, kept) } else { (kept, chunk) };
            copy_rows(s, src, dst, w, m)?;
        }
        Ok(())
    }

    /// The experts of layer `l` on the pass's `n` routed tokens: each once, for all its tokens.
    fn pass_experts(&mut self, pf: &mut Q4Pf, l: usize, n: usize) -> Result<()> {
        let s = self.stream.clone();
        let d = self.net.d;
        let (h, topk, im, ne) = (d.h, d.topk, d.im, d.ne);
        let hz = !self.hzinfo.is_empty();
        let ps = pf.pass.as_mut().unwrap();
        // The routing: this waits for the GPU, so that no copy from host memory of the layers
        // before is left.
        let w = ps.width[ROUTE];
        let mut routes = vec![0u8; n * w];
        s.synchronize()?;
        // SAFETY: `n` rows of the pass; the GPU is idle.
        unsafe { cu::cuMemcpyDtoH_v2(routes.as_mut_ptr() as *mut _, ps.keep[ROUTE], routes.len()).result()? };
        let mut used: Vec<(usize, Vec<i32>)> = (0..ne).map(|e| (e, Vec::new())).collect();
        for (i, r) in routes.chunks_exact(w).enumerate() {
            for (j, e) in r[..topk * 4].as_chunks::<4>().0.iter().enumerate() {
                let e = i32::from_le_bytes(*e) as usize;
                ensure!(e < ne, "layer {l}: expert {e} of {ne}");
                used[e].1.push((i * 16 + j) as i32);
            }
        }
        used.retain(|u| !u.1.is_empty());
        if let Some(x) = &mut self.ssd {
            x.start_layer(l, &used.iter().map(|u| (u.0, u.1.len())).collect::<Vec<_>>(), n)?;
            used.sort_by_key(|u| !x.is_ready(l, u.0));
        }
        let flat: Vec<i32> = used.iter().flat_map(|u| u.1.iter().copied()).collect();
        s.memcpy_htod(&flat, &mut ps.slot.slice_mut(0..flat.len()))?;

        let (sh_down, u_up, u_down) = {
            let m = &self.net.layers[l].moe;
            (m.sh_down, m.u_up as usize, m.u_down as usize)
        };
        let handle = *pf.blas.handle();
        let (x, y, a, wbuf) = (pf.x.device_ptr(&s).0, pf.y.device_ptr(&s).0, pf.a.device_ptr(&s).0, pf.w);
        let (ups, slot) = (ps.ops.device_ptr(&s).0, ps.slot.device_ptr(&s).0);
        let downs = ups + (ps.cap * size_of::<Op>()) as u64;
        let (recs, list) = (ps.recs.device_ptr(&s).0, ps.list.device_ptr(&s).0);
        // Decoded: `wb` gate_ups [2I x H], then as many downs [H x I].
        let (up_len, down_len) = (2 * im * h, h * im);
        let w_down = wbuf + (ps.wb * up_len * 2) as u64;
        let (mut at, mut first, mut k) = (0, 0, 0);
        let mut pending = Vec::new();
        while at < used.len() {
            // As many experts as the buffers take (every token at most once per expert).
            let (mut len, mut slots) = (0, 0);
            while at + len < used.len() && len < ps.wb && slots + used[at + len].1.len() <= ps.cap {
                slots += used[at + len].1.len();
                len += 1;
            }
            let batch = &used[at..at + len];
            let xl = &self.xl[l];
            let mut rec: Vec<([u64; 6], [u64; 6])> = batch.iter().map(|u| (xl.gu_rec[u.0], xl.dn_rec[u.0])).collect();
            if let Some(ssd) = &mut self.ssd {
                let ring = ps.ring[k];
                if let Some(ev) = ps.free[k].take() {
                    pf.dma.wait(&ev)?;
                }
                // DMA in completion order, keeping the slot and GEMM order of the batch.
                pending.extend(0..batch.len());
                while !pending.is_empty() {
                    let pos = ssd.wait_any(pending.iter().map(|&j| l * ne + batch[j].0))?;
                    let j = pending.swap_remove(pos);
                    let u = &batch[j];
                    let entry = &ssd.file().entries()[l * ne + u.0];
                    let to = ring + (j * ssd.stride()) as u64;
                    // SAFETY: the expert's page-locked slot, not refilled before the next layer's
                    // `start_layer`, which comes after these copies; the ring holds a batch.
                    unsafe { cu::cuMemcpyHtoDAsync_v2(to, ssd.place(l, u.0).1 as *const _, entry.len, pf.dma.cu_stream()).result()? };
                    let p = entry.parts;
                    let (g, dn) = &mut rec[j];
                    if hz {
                        (g[0], g[2], dn[0], dn[2]) = (to + p[0], to + p[1], to + p[2], to + p[3]);
                    } else {
                        (g[0], dn[0]) = (to + p[0], to + p[1]);
                    }
                }
                s.wait(&pf.dma.record_event(None)?)?;
            }
            if hz {
                let mut v = vec![0u64; 2 * ps.wb * 6];
                for (j, (g, dn)) in rec.iter().enumerate() {
                    v[j * 6..j * 6 + 6].copy_from_slice(g);
                    v[(ps.wb + j) * 6..(ps.wb + j) * 6 + 6].copy_from_slice(dn);
                }
                s.memcpy_htod(&v, &mut ps.recs)?;
                for (tab, k, u, w, stride) in [(recs, h, u_up, wbuf, up_len), (recs + (ps.wb * 48) as u64, im, u_down, w_down, down_len)] {
                    // SAFETY: records and list of `len` experts; `w` holds a batch.
                    unsafe {
                        s.launch_builder(&pf.f.dequant_n).arg(&tab).arg(&list).arg(&(k as i32)).arg(&w).arg(&(stride as i64)).launch(cfg(
                            (dq_blocks(u), len as u32),
                            128,
                            0,
                        ))?
                    };
                }
            }
            let sl = slot + (first * 4) as u64;
            let count = slots as i32;
            // SAFETY (launches below): tables, slots and buffers of this many slots.
            unsafe { s.launch_builder(&pf.f.gather).arg(&ups).arg(&sl).arg(&x).launch(cfg((slots as u32, 1), 128, 0))? };
            let mut o = 0;
            for (j, u) in batch.iter().enumerate() {
                let w = if hz { wbuf + (j * up_len * 2) as u64 } else { rec[j].0[0] };
                gemm(handle, w, 2 * im as i32, u.1.len() as i32, h as i32, x + (o * h * 2) as u64, y + (o * 2 * im * 4) as u64)?;
                o += u.1.len();
            }
            unsafe { s.launch_builder(&pf.f.act).arg(&downs).arg(&count).arg(&y).arg(&a).launch(cfg((slots as u32, 1), 256, 0))? };
            let mut o = 0;
            for (j, u) in batch.iter().enumerate() {
                let w = if hz { w_down + (j * down_len * 2) as u64 } else { rec[j].1[0] };
                gemm(handle, w, h as i32, u.1.len() as i32, im as i32, a + (o * im * 2) as u64, y + (o * h * 4) as u64)?;
                o += u.1.len();
            }
            unsafe { s.launch_builder(&pf.f.scatter).arg(&downs).arg(&sl).arg(&count).arg(&y).launch(cfg((slots as u32, 1), 256, 0))? };
            if self.ssd.is_some() {
                ps.free[k] = Some(s.record_event(None)?);
                k ^= 1;
            }
            at += len;
            first += slots;
        }
        // The shared expert's down on every token.
        let w = match self.hzinfo.get(&sh_down) {
            Some(&(sl, ..)) => {
                unsafe { s.launch_builder(&pf.f.dequant).arg(&sh_down).arg(&(im as i32)).arg(&0i32).arg(&wbuf).launch(cfg((dq_blocks(sl), 1), 128, 0))? };
                wbuf
            }
            None => sh_down,
        };
        unsafe { s.launch_builder(&pf.f.act).arg(&downs).arg(&0i32).arg(&y).arg(&a).launch(cfg((n as u32, 1), 256, 0))? };
        gemm(handle, w, h as i32, n as i32, im as i32, a, y)?;
        unsafe { s.launch_builder(&pf.f.scatter).arg(&downs).arg(&slot).arg(&0i32).arg(&y).launch(cfg((n as u32, 1), 256, 0))? };
        Ok(())
    }
}
