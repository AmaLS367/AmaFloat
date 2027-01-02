//! Batched prompt prefill (stage -> GEMM -> finish, tensor-core attention, chunk loop).
use super::*;

/// Batched prefill (`FastModel::prefill`): per prompt token a copy of the op table on its
/// own activation buffers; GEMVs of `g` tokens run as stage -> GEMM -> finish. Each step takes
/// up to `t` tokens, `g` at a time: a decoded or copied matrix serves all of them.
pub(super) struct Prefill {
    pub(super) t: usize,
    pub(super) g: usize,
    pub(super) blas: cudarc::cublas::CudaBlas,
    pub(super) stage: CudaFunction,
    pub(super) finish: CudaFunction,
    pub(super) dequant: CudaFunction,
    pub(super) delta: Option<(CudaFunction, CudaFunction)>,
    pub(super) attn: CudaFunction,
    pub(super) attn_q: CudaFunction,
    pub(super) conv: Option<CudaFunction>,
    pub(super) mhc: Option<CudaFunction>,
    /// Tensor-core attention kernels (fattn.cu) and their dynamic shared memory, by `PfStep::Attn::fa`.
    pub(super) fa: Vec<(CudaFunction, u32)>,
    /// Scaled q of every token and head (pf_attn_kq).
    pub(super) q: CudaSlice<f32>,
    /// The tables, grouped (see `steps`).
    pub(super) ops: CudaSlice<u8>,
    /// With lanes: the tables on the host, and the lane whose caches they use.
    pub(super) host: Vec<Op>,
    pub(super) lane: usize,
    pub(super) steps: Vec<PfStep>,
    pub(super) cnts: CudaSlice<u32>,
    /// Per token: input id and position.
    pub(super) tok: CudaSlice<u32>,
    pub(super) pos: CudaSlice<i32>,
    /// Activation buffers of `t` tokens; `INP`: the input rows of a model fed with embeddings.
    pub(super) acts: Vec<CudaSlice<u16>>,
    pub(super) x: CudaSlice<u16>,
    pub(super) y: CudaSlice<f32>,
    /// Decoded Huffman matrix (empty without --hz).
    pub(super) w: CudaSlice<u16>,
}

/// Index of the input rows in `Prefill::acts`.
pub(super) const INP: usize = 7;

/// Where a prefill GEMM's matrix comes from.
#[derive(Clone)]
pub(super) enum PfMat {
    /// BF16 in VRAM.
    Vram,
    /// Huffman (slices, rows, K, split): decoded to `Prefill::w`.
    Hz(usize, usize, usize, bool),
    /// BF16 in page-locked host memory (address, rows, K): copied to `Prefill::w`.
    Host(usize, usize, usize),
    /// The CPU's: copied, or decoded there and copied.
    Cpu(Arc<offload::CpuMat>),
    /// Bit-split: its bits joined on the GPU, in the scratch buffer of `bitsplit::Split`.
    Split(bitsplit::Part),
}

impl PfMat {
    /// Rows and K of a matrix that goes through `Prefill::w`.
    pub(super) fn shape(&self) -> Option<(usize, usize)> {
        match self {
            PfMat::Vram => None,
            PfMat::Hz(_, n, k, _) | PfMat::Host(_, n, k) => Some((*n, *k)),
            PfMat::Cpu(c) => Some((c.n, c.k)),
            PfMat::Split(p) => Some(p.shape()),
        }
    }
}

pub(super) enum PfStep {
    /// Ops `[at, at + t)` = one GEMV per token; `w`: BF16 data or HMat in VRAM. `direct`: the
    /// GEMM of a full chunk writes the tokens' BF16 outputs itself (address, row stride),
    /// without pf_finish (`check_direct`).
    Gemm { at: usize, n: i32, k: i32, w: u64, src: PfMat, direct: Option<(u64, i32)> },
    /// `m` consecutive non-GEMV ops per token, token-major from `at`: one mega_step launch.
    Seq { at: usize, m: usize },
    /// One DeltaNet op per token from `at`: pf_delta over `items` (value heads x 4), then
    /// pf_delta_ring over `conv` channels.
    Delta { at: usize, items: u32, conv: u32 },
    /// One attention op per token from `at`: pf_attn writes k / v of every token, then attends.
    /// `fa`: index into `Prefill::fa` (tensor cores), else pf_attn_q with `qw` queries per warp.
    /// `kq`: index of a kq_std kernel there, which replaces pf_attn.
    Attn { at: usize, nh: u32, nkv: u32, hd: u32, qw: u32, fa: Option<usize>, kq: Option<usize> },
    /// One mHC op per token from `at`: pf_mhc, a block per token.
    Mhc { at: usize },
    /// One LFM3 conv op per token from `at`: pf_conv, a thread per channel.
    Conv { at: usize, ch: u32 },
}

/// Heads per warp of the kq_std kernels (fattn.cu KQ_HEADS).
const KQ_HEADS: u32 = 4;

/// Y [n][rows] = X W^T for BF16 W [rows][k] and X [n][k]; Y is BF16 (`bf`) or f32, `ldc` apart.
///
/// # Safety
/// The addresses are device buffers of those shapes.
unsafe fn chunk_gemm(h: cudarc::cublas::sys::cublasHandle_t, (rows, n, k): (i32, i32, i32), w: u64, x: u64, y: u64, bf: bool, ldc: i32) -> Result<()> {
    use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
    let (one, zero) = (1.0f32, 0.0f32);
    unsafe {
        cudarc::cublas::result::gemm_ex(
            h,
            cublasOperation_t::CUBLAS_OP_T,
            cublasOperation_t::CUBLAS_OP_N,
            rows,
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
            if bf { cudaDataType::CUDA_R_16BF } else { cudaDataType::CUDA_R_32F },
            ldc,
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )?;
    }
    Ok(())
}

/// Random BF16 values (magnitude 2^-4 .. 2) over a whole buffer.
fn fill_random(s: &Arc<CudaStream>, b: &mut CudaSlice<u16>) -> Result<()> {
    let len = b.len();
    let mut r = 0x9e37_79b9u32;
    let v: Vec<u16> = (0..len.min((1 << 18) - 5))
        .map(|_| {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            ((r >> 16) as u16 & 0x8000) | (0x3d80 + (r as u16 & 0x27f))
        })
        .collect();
    for at in (0..len).step_by(v.len().max(1)) {
        let n = v.len().min(len - at);
        s.memcpy_htod(&v[..n], &mut b.slice_mut(at..at + n))?;
    }
    Ok(())
}

/// Keep `direct` only where it gives the bits of the f32 output rounded once. For some shapes
/// cuBLAS rounds sums to BF16 on the way (1.4x the error of pf_finish), and which ones depends
/// on its version and the GPU: each shape runs both ways on random values.
fn check_direct(s: &Arc<CudaStream>, pf: &mut Prefill) -> Result<()> {
    let shape = |st: &PfStep| match *st {
        PfStep::Gemm { n, k, direct: Some((y, ldc)), .. } => Some((n, k, ldc, y)),
        _ => None,
    };
    let mut seen: HashMap<(i32, i32, i32), bool> = HashMap::new();
    let todo: Vec<_> = pf.steps.iter().filter_map(shape).collect();
    if todo.is_empty() {
        return Ok(());
    }
    let wlen = todo.iter().map(|&(n, k, ..)| n as usize * k as usize).max().unwrap_or(0);
    // pf.w holds the largest decoded matrix (--hz); BF16 weights need a buffer of their own.
    let mut own = None;
    if pf.w.len() < wlen {
        // SAFETY: filled right below.
        match unsafe { s.alloc::<u16>(wlen) } {
            Ok(b) => own = Some(b),
            Err(_) => {
                drop_direct(&mut pf.steps, |_| false);
                return Ok(());
            }
        }
    }
    let w = own.as_mut().unwrap_or(&mut pf.w);
    fill_random(s, w)?;
    let w = w.device_ptr(s).0;
    fill_random(s, &mut pf.x)?;
    let t = pf.g;
    for (rows, k, ldc, out) in todo {
        if seen.contains_key(&(rows, k, ldc)) {
            continue;
        }
        let (x, y) = (pf.x.device_ptr(s).0, pf.y.device_ptr(s).0);
        // SAFETY: a chunk of t tokens, as the steps run it; `out` is an activation buffer no chunk has used yet.
        unsafe {
            chunk_gemm(*pf.blas.handle(), (rows, t as i32, k), w, x, y, false, rows)?;
            chunk_gemm(*pf.blas.handle(), (rows, t as i32, k), w, x, out, true, ldc)?;
        }
        let (m, mut same) = (rows as usize, true);
        for i in [0, t / 3, t / 2, t - 1] {
            let want = s.clone_dtoh(&pf.y.slice(i * m..(i + 1) * m))?;
            let mut got = vec![0u16; m];
            s.synchronize()?;
            // SAFETY: row i of the op's output.
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut got, out + (i * ldc as usize * 2) as u64)? };
            same &= want.iter().zip(&got).all(|(&a, &b)| amafloat_core::rowint::bf16_rne(a) == b);
        }
        seen.insert((rows, k, ldc), same);
    }
    if std::env::var("AMAF_PF_PROF").is_ok() {
        eprintln!("prefill: direct BF16 output (rows, k, stride): {seen:?}");
    }
    drop_direct(&mut pf.steps, |key| seen[&key]);
    Ok(())
}

fn drop_direct(steps: &mut [PfStep], keep: impl Fn((i32, i32, i32)) -> bool) {
    for st in steps {
        if let PfStep::Gemm { n, k, direct, .. } = st
            && direct.is_some_and(|(_, ldc)| !keep((*n, *k, ldc)))
        {
            *direct = None;
        }
    }
}

/// Where a GEMM can write the plain BF16 outputs of one op per token: (address, row stride).
fn direct_rows<'a>(ops: impl Iterator<Item = &'a Op>) -> Option<(u64, i32)> {
    let ops: Vec<&Op> = ops.collect();
    let (a, b) = (ops.first()?, ops.get(1)?);
    let step = b.y.checked_sub(a.y)?;
    let even = ops.iter().enumerate().all(|(i, o)| o.out_mode == OUT_BF16 && o.p[6] == 0 && o.y == a.y + i as u64 * step);
    (even && step % 2 == 0 && step / 2 >= a.n as u64).then_some((a.y, (step / 2) as i32))
}

impl FastModel {
    /// Feed a prompt chunk; returns the greedy next token after its last id.
    /// Megakernel: every id but the last skips lm_head and the host round trip.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty chunk");
        self.split_leave()?;
        if self.mega.is_none() || ids.len() == 1 {
            let mut next = 0;
            for &t in ids {
                next = self.step(Some(t))?;
            }
            return Ok(next);
        }
        let p0 = self.host_pos;
        ensure!(p0 + ids.len() <= self.d.ctx, "context limit {} reached", self.d.ctx);
        if self.prefill.is_none() && !self.pf_tried && ids.len() > 2 && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0") {
            self.pf_tried = true;
            if let Err(e) = self.prefill_setup() {
                crate::runtime::note!("batched prefill off ({e:#}): prompts run token by token");
            }
        }
        if let Some(t) = self.prefill.as_ref().map(|p| p.t) {
            let (head, last) = ids.split_at(ids.len() - 1);
            for (ci, c) in head.chunks(t).enumerate() {
                self.prefill_chunk(c, ids[ci * t + c.len()])?;
                self.df_append(CapBuf::Prefill, c.len(), p0 + ci * t)?;
            }
            return self.step(Some(last[0]));
        }
        if self.split_bits.is_some() {
            return self.split_feed(ids);
        }
        self.stream.memcpy_htod(&ids[..1], &mut self.tok)?;
        {
            let m = self.mega.as_mut().unwrap();
            let mut dst = m.feed.slice_mut(p0..p0 + ids.len());
            self.stream.memcpy_htod(ids, &mut dst)?;
        }
        for i in 0..ids.len() - 1 {
            if let Some(k) = self.kvz.as_mut() {
                let need = k.step;
                k.reserve(&self.stream, need)?;
            }
            self.launch_mega_table(true)?;
            self.df_append(CapBuf::Step, 1, p0 + i)?;
        }
        if let Some(k) = self.kvz.as_mut() {
            let need = k.step;
            k.reserve(&self.stream, need)?;
        }
        self.launch_mega()?;
        self.df_append(CapBuf::Step, 1, p0 + ids.len() - 1)?;
        self.host_pos += ids.len();
        self.mtp_after_step();
        Ok(self.stream.clone_dtoh(&self.tok)?[0])
    }

    /// Set up batched prefill: GEMMs of `AMAF_PREFILL_T` tokens (`prefill_len`; halved while
    /// its buffers would take more than half the free VRAM), several per decoded matrix (`prefill_span`). Leaves `prefill` unset when the
    /// model has matrices it cannot GEMM (8-bit).
    pub(super) fn prefill_setup(&mut self) -> Result<()> {
        let s = self.stream.clone();
        check_bf16_gemm(&self._ctx, &s)?;
        // GEMV weights by table address.
        let mut mats: HashMap<u64, PfMat> = HashMap::new();
        let mut ok = true;
        {
            let mut add = |m: &Mat| match m.inner() {
                Mat::Bf(w) => {
                    mats.insert(w.device_ptr(&s).0, PfMat::Vram);
                }
                Mat::Hz(h) => {
                    let sl = h.slices;
                    mats.insert(h.desc.device_ptr(&s).0, PfMat::Hz(sl, h.n, h.k, h.split));
                }
                Mat::Host(h) => {
                    mats.insert(h.pin.dev, PfMat::Host(h.pin.host_ptr() as usize, h.n, h.k));
                }
                Mat::Cpu(c) => {
                    mats.insert(c.id(), PfMat::Cpu(c.clone()));
                }
                Mat::Split(m) => {
                    mats.insert(m.hz.desc.device_ptr(&s).0, PfMat::Split(m.whole(&s)));
                }
                _ => ok = false,
            };
            for l in &self.layers {
                let (a, b, _) = l.mixer.mats();
                add(a);
                add(b);
                add(&l.w_gate_up);
                add(&l.w_down);
                if let Some(p) = &l.ple {
                    add(&p.gate);
                    add(&p.proj);
                }
            }
            if let Some(g) = self.gemma.as_ref().and_then(|g| g.proj.as_ref()) {
                add(g);
            }
            if let Some(t) = &self.mtp {
                for m in [&t.fc_e, &t.fc_h, &t.attn.w_in, &t.attn.w_out, &t.w_gate_up, &t.w_down] {
                    add(m);
                }
            }
            if let Some(e) = &self.embed {
                add(e);
            }
        }
        if !ok {
            return Ok(());
        }
        let lens = [
            self.h.len(),
            self.h2.len(),
            self.tmp.len(),
            self.proj.len(),
            self.act.len(),
            self.gemma.as_ref().map_or(0, |g| g.raw.len()),
            self.gemma.as_ref().map_or(0, |g| g.buf.len()),
            self.inp.as_ref().map_or(0, |x| x.len()),
        ];
        // Buffer sizes from one token's table: GEMM in / out, decoded matrix, attention q.
        let one = self.mega_ops(&Acts::default(), 0, 0, 0).0;
        let gemms = || one.iter().filter(|o| o.ty == OP_GEMV && o.out_mode != OUT_LOGITS);
        let (kmax, nmax) = (gemms().map(|o| o.k as usize).max().unwrap_or(0), gemms().map(|o| o.n as usize).max().unwrap_or(0));
        let wmax = gemms().filter_map(|o| mats.get(&o.w)?.shape()).map(|(r, k)| r * k).max().unwrap_or(0);
        let qmax = one
            .iter()
            .filter(|o| o.ty == OP_ATTN || o.ty == OP_ATTN_STD || o.ty == OP_ATTN_G)
            .map(|o| o.i0 as usize * if o.ty == OP_ATTN { 256 } else { o.i2 as usize })
            .max()
            .unwrap_or(0);
        let cap_row = self.cap_ids.len() * self.d.hidden;
        let keep = (lens.iter().sum::<usize>() + cap_row) * 2 + one.len() * std::mem::size_of::<Op>() + 8;
        let per_tok = keep + kmax * 2 + nmax * 4 + qmax * 4;
        let free = self._ctx.mem_get_info()?.0;
        // The last bits of a chunk's GEMMs follow its length: with KVZ caches take the chunk the
        // plain ones would leave room for.
        let free_plain = free.saturating_sub(self.kvz_saved_bytes());
        // No longer than the KV rings have room for.
        let mut g = prefill_len().min(self.rewind_reach().unwrap_or(usize::MAX));
        // + cuBLAS workspace and kernels.
        while g > 16 && g * per_tok + wmax * 2 + (64 << 20) > free_plain / 2 {
            g /= 2;
        }
        ensure!(g * per_tok + wmax * 2 + (64 << 20) <= free, "not enough free VRAM");
        // Tokens per step: whole GEMMs, while they fit the same half.
        let host = mats.values().any(|m| matches!(m, PfMat::Host(..) | PfMat::Cpu(_) | PfMat::Split(_)));
        let span = if mats.values().any(|m| m.shape().is_some()) { prefill_span(g, host) } else { g };
        let mut t = g;
        while t + g <= span && g * per_tok + t * keep + wmax * 2 + (64 << 20) <= free_plain.min(free) / 2 {
            t += g;
        }
        // Per token: activation buffers, tok and pos.
        let mut acts = Vec::new();
        for &n in &lens {
            acts.push(s.alloc_zeros::<u16>((n * t).max(1))?);
        }
        // + the token after the chunk and its position (MTP ops read token i + 1's).
        let tok = s.alloc_zeros::<u32>(t + 1)?;
        let pos = s.alloc_zeros::<i32>(t + 1)?;
        let base: Vec<u64> = acts.iter().map(|a| a.device_ptr(&s).0).collect();
        self.cap_pf = if cap_row == 0 { None } else { Some(s.alloc_zeros::<u16>(t * cap_row)?) };
        let cap0 = self.cap_pf.as_ref().map_or(0, |c| c.device_ptr(&s).0);
        let mut tables = Vec::with_capacity(t);
        for i in 0..t {
            let at = |k: usize| if lens[k] == 0 { 0 } else { base[k] + (i * lens[k] * 2) as u64 };
            let ab = Acts {
                h: at(0),
                h2: at(1),
                tmp: at(2),
                proj: at(3),
                act: at(4),
                raw: at(5),
                buf: at(6),
                logits: 0,
                tok: tok.device_ptr(&s).0 + 4 * i as u64,
                pos: pos.device_ptr(&s).0 + 4 * i as u64,
                inp: at(INP),
                cap: if cap0 == 0 { 0 } else { cap0 + (i * cap_row * 2) as u64 },
                ..Default::default()
            };
            let mut tb = self.mega_ops(&ab, 0, 0, 0).0;
            let head = tb.iter().position(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS).unwrap_or(tb.len());
            tb.truncate(head);
            if self.mtp.is_some() {
                // The MTP entry of token i: the next prompt token, at the next position.
                let fnorm = self.final_norm.device_ptr(&s).0;
                tb.extend(self.mtp_ops(&ab, ab.h, fnorm, ab.tok + 4, ab.pos + 4, false, 0, 0, 0).0);
            }
            tables.push(tb);
        }
        if self.split_bits.is_some() {
            self.split_pf_tables(&mut tables)?;
        }
        let head = tables[0].len();
        let (mut flat, mut steps) = (Vec::<Op>::new(), Vec::new());
        // BF16 GEMM outputs: checked on tensor cores only (sm_80+). AMAF_PF_DIRECT=0: pf_finish (A/B).
        let direct_out = self._ctx.compute_capability()?.0 >= 8 && std::env::var("AMAF_PF_DIRECT").map_or(true, |v| v != "0");
        let mut seqmax = 0usize;
        let mut i = 0;
        while i < head {
            let o = tables[0][i];
            let dbg: i32 = std::env::var("AMAF_PF_DBG").ok().and_then(|v| v.parse().ok()).unwrap_or(-1);
            if o.ty == OP_GEMV && !(dbg == 99 || dbg == o.in_mode) {
                let Some(src) = mats.get(&o.w).cloned() else { anyhow::bail!("prefill: op {i} has an unknown matrix") };
                if let Some((rows, k)) = src.shape() {
                    ensure!(k == o.k as usize && rows >= o.n as usize, "prefill: op {i} shape");
                }
                let direct = if direct_out { direct_rows(tables.iter().map(|tb| &tb[i])) } else { None };
                steps.push(PfStep::Gemm { at: flat.len(), n: o.n, k: o.k, w: o.w, src, direct });
                flat.extend(tables.iter().map(|tb| tb[i]));
                i += 1;
            } else if o.ty == OP_MHC && dbg != 99 {
                steps.push(PfStep::Mhc { at: flat.len() });
                flat.extend(tables.iter().map(|tb| tb[i]));
                i += 1;
            } else {
                let j = if o.ty == OP_GEMV { i + 1 } else { (i + 1..head).find(|&j| matches!(tables[0][j].ty, OP_GEMV | OP_MHC)).unwrap_or(head) };
                steps.push(PfStep::Seq { at: flat.len(), m: j - i });
                for tb in &tables {
                    flat.extend_from_slice(&tb[i..j]);
                }
                seqmax = seqmax.max((j - i) * t);
                i = j;
            }
        }
        let m = self.mega.as_ref().context("prefill needs the megakernel")?;
        let (stage, finish, dequant, delta, attn, attn_q, conv) = m.pf.clone();
        // Attention tiles: 4 queries per warp, 2 where that exceeds the device's shared memory
        // (T4: 64 KB, head_dim 256), else token by token. AMAF_PF_SMEM caps it (testing).
        let mut smem_max = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
        if let Some(v) = std::env::var("AMAF_PF_SMEM").ok().and_then(|v| v.parse().ok()) {
            smem_max = smem_max.min(v);
        }
        let smem_static = attn_q.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as u32;
        let attn_qw = |hd: u32| -> Option<u32> {
            let qws: &[u32] = match hd {
                512 => &[2],
                256 => &[4, 2],
                64 | 96 | 128 => &[4],
                _ => &[],
            };
            qws.iter().copied().find(|&q| pf_attn_smem(hd, q) + smem_static <= smem_max)
        };
        let mut attn_smem = 0;
        // Tensor-core attention: bf16 mma needs sm_80; AMAF_PF_FA=0 keeps pf_attn_q (A/B).
        let cc = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let fmod = if cc >= 8 && std::env::var("AMAF_PF_FA").map_or(true, |v| v != "0") { Some(load_ptx(&self._ctx, FATTN_PTX)?) } else { None };
        if let (Some(k), Some(f)) = (self.kvz.as_mut(), fmod.as_ref()) {
            k.add_module(&s, f.clone())?;
        }
        // kq_std_*: BF16 caches only. AMAF_PF_KQ=0: pf_attn_kq (A/B).
        let kq_on = self.kvz.is_none() && std::env::var("AMAF_PF_KQ").map_or(true, |v| v != "0");
        let kt: u32 = std::env::var("AMAF_FA_KT").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        let mut fa: Vec<(CudaFunction, u32)> = Vec::new();
        let mut fa_names: Vec<&str> = Vec::new();
        attn.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, m.smem as i32)?;
        for st in steps.iter_mut() {
            if let PfStep::Seq { at, m: 1 } = *st {
                let o = &flat[at];
                if o.ty == OP_DELTA && delta.is_some() {
                    *st = PfStep::Delta { at, items: (o.i0 * 4) as u32, conv: ((2 * o.i1 + o.i0) * 128) as u32 };
                } else if let Some((hd, qw)) = (o.ty == OP_ATTN || o.ty == OP_ATTN_STD || o.ty == OP_ATTN_G)
                    .then_some(if o.ty == OP_ATTN { 256 } else { o.i2 as u32 })
                    .and_then(|hd| attn_qw(hd).map(|q| (hd, q)))
                {
                    let var = match (o.ty, hd) {
                        (OP_ATTN, 256) => Some(("fa_gated_256", 32)),
                        (OP_ATTN_STD, 64) => Some(if kt == 32 { ("fa_std_64s", 32) } else { ("fa_std_64", 64) }),
                        (OP_ATTN_STD, 96) => Some(if kt == 32 { ("fa_std_96s", 32) } else { ("fa_std_96", 64) }),
                        (OP_ATTN_STD, 128) => Some(if kt == 32 { ("fa_std_128s", 32) } else { ("fa_std_128", 64) }),
                        (OP_ATTN_STD, 256) => Some(("fa_std_256", 32)),
                        _ => None,
                    };
                    let mut fi = None;
                    if let (Some(fm), Some((name, kt))) = (&fmod, var) {
                        let sz = fa_smem(hd, kt);
                        if sz + 512 <= smem_max {
                            fi = Some(match fa_names.iter().position(|&n| n == name) {
                                Some(i) => i,
                                None => {
                                    let f = fm.load_function(name)?;
                                    f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, sz as i32)?;
                                    fa.push((f, sz));
                                    fa_names.push(name);
                                    fa.len() - 1
                                }
                            });
                        }
                    }
                    if fi.is_none() {
                        attn_smem = attn_smem.max(pf_attn_smem(hd, qw));
                    }
                    // RoPE pairs must share a lane: rd / 2 a multiple of 32.
                    let kq_name = match hd {
                        64 => "kq_std_64",
                        128 => "kq_std_128",
                        _ => "kq_std_256",
                    };
                    let rd = if o.i3 >> 16 > 0 { o.i3 >> 16 } else { hd as i32 };
                    let fits = o.ty == OP_ATTN_STD && matches!(hd, 64 | 128 | 256) && rd % 64 == 0;
                    let ki = match &fmod {
                        Some(fm) if fits && kq_on => Some(match fa_names.iter().position(|&n| n == kq_name) {
                            Some(i) => i,
                            None => {
                                fa.push((fm.load_function(kq_name)?, 0));
                                fa_names.push(kq_name);
                                fa.len() - 1
                            }
                        }),
                        _ => None,
                    };
                    *st = PfStep::Attn { at, nh: o.i0 as u32, nkv: o.i1 as u32, hd, qw, fa: fi, kq: ki };
                } else if o.ty == OP_CONV && conv.is_some() {
                    *st = PfStep::Conv { at, ch: o.i0 as u32 };
                }
            }
        }
        if attn_smem > 0 {
            attn_q.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, attn_smem as i32)?;
        }
        if std::env::var("AMAF_PF_PROF").is_ok() {
            let a: Vec<String> = steps
                .iter()
                .filter_map(
                    |s| if let PfStep::Attn { hd, qw, fa: f, .. } = s { Some(f.map_or(format!("{hd}/{qw}"), |i| fa_names[i].to_string())) } else { None },
                )
                .collect();
            eprintln!("prefill: chunk {g}, {t} per decoded matrix, attention (head_dim/queries per warp) {a:?}, shared memory limit {smem_max}");
        }
        stage.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, m.smem as i32)?;
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, std::mem::size_of_val(flat.as_slice())) };
        self.prefill = Some(Prefill {
            t,
            g,
            blas: cudarc::cublas::CudaBlas::new(s.clone())?,
            stage,
            finish,
            dequant,
            delta,
            attn,
            attn_q,
            conv,
            mhc: m.pf_mhc.clone(),
            fa,
            q: s.alloc_zeros(g * qmax.max(1))?,
            ops: s.clone_htod(bytes)?,
            host: if self.lanes.is_some() { flat } else { Vec::new() },
            lane: self.lanes.as_ref().map_or(0, |l| l.live()),
            steps,
            cnts: s.alloc_zeros(seqmax.max(1))?,
            tok,
            pos,
            acts,
            x: s.alloc_zeros(g * kmax)?,
            y: s.alloc_zeros(g * nmax)?,
            // (Bit-split matrices are joined in the exact pass's buffer.)
            w: s.alloc_zeros(if self.split_bits.is_some() { 1 } else { wmax.max(1) })?,
        });
        check_direct(&s, self.prefill.as_mut().unwrap())
    }

    /// Run up to `prefill.t` prompt tokens batched (no logits): KV caches and states advance.
    /// `next`: the token after the chunk.
    pub(super) fn prefill_chunk(&mut self, ids: &[u32], next: u32) -> Result<()> {
        let Some(k) = self.kvz.as_ref() else { return self.prefill_chunk_run(ids, next) };
        // KVZ: run, and if the overflow pool ran out, grow it and run the chunk again (it
        // rewrites the same cache rows; the recurrent state it advances, conv rings and
        // delta states, is restored first).
        let s = self.stream.clone();
        let (cnt0, _) = k.counters(&s)?;
        let mut saved = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                Mixer::Conv(c) => saved.push(s.clone_dtod(&c.ring)?),
                Mixer::Delta(d) => {
                    saved.push(s.clone_dtod(&d.ring)?);
                    saved.push(s.clone_dtod(&d.state)?);
                    saved.push(s.clone_dtod(&d.conv_state)?);
                }
                _ => {}
            }
        }
        self.prefill_chunk_run(ids, next)?;
        let k = self.kvz.as_mut().unwrap();
        let (cnt, err) = k.counters(&s)?;
        if err != 0 {
            if std::env::var("AMAF_KVZ_POOL").is_ok() {
                eprintln!("KVZ: overflow pool regrown to {} units, chunk rerun", cnt + k.step * 16);
            }
            k.grow(&s, cnt + k.step * 16, cnt0)?;
            k.set_counters(&s, cnt0)?;
            let mut it = saved.iter();
            for l in &mut self.layers {
                match &mut l.mixer {
                    Mixer::Conv(c) => s.memcpy_dtod(it.next().unwrap(), &mut c.ring)?,
                    Mixer::Delta(d) => {
                        s.memcpy_dtod(it.next().unwrap(), &mut d.ring)?;
                        s.memcpy_dtod(it.next().unwrap(), &mut d.state)?;
                        s.memcpy_dtod(it.next().unwrap(), &mut d.conv_state)?;
                    }
                    _ => {}
                }
            }
            self.host_pos -= ids.len();
            self.prefill_chunk_run(ids, next)?;
            let k = self.kvz.as_mut().unwrap();
            let (cnt, err) = k.counters(&s)?;
            ensure!(err == 0, "KVZ overflow pool: a chunk needed more on its second run");
            k.used = cnt;
        } else {
            k.used = cnt;
        }
        if self.ring().is_some_and(|(rows, _)| self.host_pos >= rows)
            && let Some(k) = self.kvz.as_ref()
            && k.stale(&self.stream)?
        {
            self.kvz_compact()?;
        }
        Ok(())
    }

    pub(super) fn prefill_chunk_run(&mut self, ids: &[u32], next: u32) -> Result<()> {
        let n = ids.len();
        let p0 = self.host_pos;
        self.prefill_lane()?;
        let pf = self.prefill.as_mut().unwrap();
        ensure!(n <= pf.t);
        let s = self.stream.clone();
        let mut idv = ids.to_vec();
        idv.push(next);
        s.memcpy_htod(&idv, &mut pf.tok.slice_mut(0..n + 1))?;
        let posv: Vec<i32> = (0..=n).map(|i| (p0 + i) as i32).collect();
        s.memcpy_htod(&posv, &mut pf.pos.slice_mut(0..n + 1))?;
        if self.split_bits.is_some() {
            let toks = pf.tok.device_ptr(&s).0;
            self.split_pf_embed(toks, ids)?;
        }
        let pf = self.prefill.as_mut().unwrap();
        let ops0 = pf.ops.device_ptr(&s).0;
        let osz = std::mem::size_of::<Op>() as u64;
        let m = self.mega.as_mut().unwrap();
        let prof = std::env::var("AMAF_PF_PROF").is_ok();
        let mut acc = [0f64; 8];
        let ev =
            |s: &Arc<CudaStream>| -> Result<Option<CudaEvent>> { Ok(if prof { Some(s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?) } else { None }) };
        let mut last = ev(&s)?;
        macro_rules! tick {
            ($i:expr) => {
                if prof {
                    let e = ev(&s)?;
                    acc[$i] += last.as_ref().unwrap().elapsed_ms(e.as_ref().unwrap())? as f64;
                    last = e;
                }
            };
        }
        let subs: Vec<(usize, usize)> = (0..n).step_by(pf.g).map(|o| (o, pf.g.min(n - o))).collect();
        for st in &pf.steps {
            // The step's matrix, once for all its tokens.
            let wd = match *st {
                PfStep::Gemm { k, w, ref src, .. } => match *src {
                    PfMat::Vram => w,
                    PfMat::Host(host, n, k) => {
                        offload::copy_pinned(&s, host as *const _, &mut pf.w, n * k)?;
                        tick!(1);
                        pf.w.device_ptr(&s).0
                    }
                    PfMat::Cpu(ref c) => {
                        c.upload(&s, &mut pf.w)?;
                        tick!(1);
                        pf.w.device_ptr(&s).0
                    }
                    PfMat::Split(ref p) => {
                        let w = self.split_bits.as_mut().unwrap().dequant(&s, p)?;
                        tick!(1);
                        w
                    }
                    PfMat::Hz(sl, _, _, split) => {
                        let wb = pf.w.device_ptr(&s).0;
                        let sp = split as i32;
                        let thr = (sl * 32 * HZ_ROWS) as u32;
                        unsafe {
                            let cfg = LaunchConfig { grid_dim: (thr.div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                            s.launch_builder(&pf.dequant).arg(&w).arg(&k).arg(&sp).arg(&wb).launch(cfg)?;
                        }
                        tick!(1);
                        wb
                    }
                },
                _ => 0,
            };
            for &(off, n) in &subs {
                match *st {
                    PfStep::Gemm { at, n: rows, k, direct, .. } => {
                        let ops = ops0 + (at + off) as u64 * osz;
                        let x = pf.x.device_ptr(&s).0;
                        let y = pf.y.device_ptr(&s).0;
                        unsafe {
                            let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
                            s.launch_builder(&pf.stage).arg(&ops).arg(&x).launch(cfg)?;
                        }
                        tick!(0);
                        let direct = direct.filter(|_| n == pf.g);
                        let (out, ldc) = direct.map_or((y, rows), |(a, ldc)| (a + off as u64 * ldc as u64 * 2, ldc));
                        unsafe {
                            chunk_gemm(*pf.blas.handle(), (rows, n as i32, k), wd, x, out, direct.is_some(), ldc)?;
                            tick!(2);
                            if direct.is_some() {
                                continue;
                            }
                            let cfg = LaunchConfig { grid_dim: ((rows as u32).div_ceil(256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                            s.launch_builder(&pf.finish).arg(&ops).arg(&y).arg(&rows).launch(cfg)?;
                        }
                        tick!(3);
                    }
                    PfStep::Seq { at, m: per } => {
                        let ops = ops0 + (at + off * per) as u64 * osz;
                        let nops = (per * n) as i32;
                        let cfg = LaunchConfig { grid_dim: (m.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
                        let null = 0u64;
                        unsafe {
                            let mut b = s.launch_builder(&m.func);
                            b.arg(&ops).arg(&nops).arg(&mut m.bar).arg(&m.bar_base).arg(&null).arg(&mut pf.cnts);
                            b.launch_cooperative(cfg)?;
                        }
                        m.bar_base += (nops as u64 - 1) * m.grid as u64;
                        tick!(4);
                    }
                    PfStep::Attn { at, nh, nkv, hd, qw, fa, kq } => {
                        let ops = ops0 + (at + off) as u64 * osz;
                        let (q, nt) = (pf.q.device_ptr(&s).0, n as i32);
                        if let Some(i) = kq {
                            let warps = n as u32 * (nkv + nh).div_ceil(KQ_HEADS);
                            let cfg = LaunchConfig { grid_dim: (warps.div_ceil(8), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                            // SAFETY: as pf_attn: q of n tokens, k / v rows of the ops' caches.
                            unsafe {
                                s.launch_builder(&pf.fa[i].0).arg(&ops).arg(&q).arg(&nt).launch(cfg)?;
                            }
                        } else {
                            unsafe {
                                let cfg = LaunchConfig { grid_dim: (nkv + nh, n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
                                s.launch_builder(&pf.attn).arg(&ops).arg(&q).launch(cfg)?;
                            }
                        }
                        tick!(6);
                        if let Some(i) = fa {
                            let (f, sz) = &pf.fa[i];
                            let cfg = LaunchConfig { grid_dim: (nkv, (n as u32 * (nh / nkv)).div_ceil(64), 1), block_dim: (128, 1, 1), shared_mem_bytes: *sz };
                            unsafe {
                                s.launch_builder(f).arg(&ops).arg(&q).arg(&nt).launch(cfg)?;
                            }
                            tick!(7);
                            continue;
                        }
                        unsafe {
                            let tiles = (n as u32 * (nh / nkv)).div_ceil(8 * qw);
                            let cfg = LaunchConfig { grid_dim: (nkv, tiles, 1), block_dim: (256, 1, 1), shared_mem_bytes: pf_attn_smem(hd, qw) };
                            let qw = qw as i32;
                            s.launch_builder(&pf.attn_q).arg(&ops).arg(&q).arg(&nt).arg(&qw).launch(cfg)?;
                        }
                        tick!(7);
                    }
                    PfStep::Mhc { at } => {
                        let ops = ops0 + (at + off) as u64 * osz;
                        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        // SAFETY: pf_mhc reads n ops at `ops`, whose buffers live in self.
                        unsafe {
                            s.launch_builder(pf.mhc.as_ref().unwrap()).arg(&ops).launch(cfg)?;
                        }
                        tick!(4);
                    }
                    PfStep::Conv { at, ch } => {
                        let ops = ops0 + (at + off) as u64 * osz;
                        let nt = n as i32;
                        unsafe {
                            let cfg = LaunchConfig { grid_dim: (ch.div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                            s.launch_builder(pf.conv.as_ref().unwrap()).arg(&ops).arg(&nt).launch(cfg)?;
                        }
                        tick!(4);
                    }
                    PfStep::Delta { at, items, conv } => {
                        let ops = ops0 + (at + off) as u64 * osz;
                        let (f, ring) = pf.delta.as_ref().unwrap();
                        let nt = n as i32;
                        unsafe {
                            let cfg = LaunchConfig { grid_dim: (items, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                            s.launch_builder(f).arg(&ops).arg(&nt).launch(cfg)?;
                            let cfg = LaunchConfig { grid_dim: (conv.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                            s.launch_builder(ring).arg(&ops).arg(&nt).launch(cfg)?;
                        }
                        tick!(5);
                    }
                }
            }
        }
        if prof {
            eprintln!(
                "pf chunk {n}: stage {:.2} dequant {:.2} gemm {:.2} finish {:.2} seq {:.2} delta {:.2} attn_kq {:.2} attn {:.2} ms",
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]
            );
        }
        s.memcpy_htod(&[(p0 + n) as i32], &mut self.pos)?;
        self.host_pos += n;
        Ok(())
    }
}
