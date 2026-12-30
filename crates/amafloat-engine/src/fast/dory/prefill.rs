//! Batched prompt prefill for Dory 2.0 (stage -> GEMM -> finish, per-head GDP).
use super::*;

/// Kernels and buffers of batched prefill (as `super::Prefill`).
pub(super) struct Pf {
    pub(super) t: usize,
    pub(super) blas: cudarc::cublas::CudaBlas,
    pub(super) f: PfFuncs,
    pub(super) q: CudaSlice<f32>,
    pub(super) ops: CudaSlice<u8>,
    /// `ops` on the host and the lane whose caches they name (without lanes: empty).
    pub(super) host: Vec<Op>,
    pub(super) lane: usize,
    pub(super) steps: Vec<Step>,
    pub(super) tok: CudaSlice<u32>,
    pub(super) pos: CudaSlice<i32>,
    pub(super) _acts: CudaSlice<u16>,
    pub(super) x: CudaSlice<u16>,
    pub(super) y: CudaSlice<f32>,
    pub(super) w: CudaSlice<u16>,
}

pub(super) struct PfFuncs {
    pub(super) stage: CudaFunction,
    pub(super) finish: CudaFunction,
    pub(super) dequant: CudaFunction,
    pub(super) block: CudaFunction,
    pub(super) gdp: CudaFunction,
    pub(super) ring: CudaFunction,
    pub(super) kq: CudaFunction,
    /// Attention: tensor cores (fattn.cu) with their shared memory, else pf_attn_q.
    pub(super) fa: Option<(CudaFunction, u32)>,
    pub(super) attn: CudaFunction,
}

/// One op of every token; the chunk's table holds step `i` at `[i * t, (i + 1) * t)`.
#[derive(Clone, Copy)]
pub(super) enum Step {
    /// `hz`: slices and split layout of a Huffman matrix; `join`: a bit-split one.
    Gemm {
        n: i32,
        k: i32,
        w: u64,
        hz: Option<(usize, bool)>,
        join: Option<bitsplit::Part>,
    },
    Gdp,
    Attn,
    /// Embedding, seam: a block per token.
    Block,
}

/// Queries per warp of pf_attn_q at head_dim 128.
pub(super) const PF_QW: u32 = 4;


impl DoryFast {
    /// Feed a prompt chunk; returns the greedy next token after its last id. All ids but the
    /// last run batched (AMAF_PREFILL=0: one by one).
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        let (&last, head) = ids.split_last().context("empty chunk")?;
        ensure!(self.host_pos + ids.len() <= self.net.ctx, "context limit {} reached", self.net.ctx);
        if let Some((sp, l)) = self.split_live() {
            sp.leave(&l)?;
        }
        if head.len() > 1 && !self.pf_tried && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0") {
            self.pf_tried = true;
            match self.prefill_setup() {
                Ok(p) => self.pf = Some(p),
                Err(e) => crate::runtime::note!("batched prefill off ({e:#}): prompts run token by token"),
            }
        }
        if let Some(t) = self.pf.as_ref().map(|p| p.t).filter(|_| head.len() > 1) {
            for c in head.chunks(t) {
                self.prefill_chunk(c)?;
            }
        } else if let Some((sp, mut l)) = self.split_live() {
            return sp.feed(&mut l, ids);
        } else {
            for &t in head {
                self.launch(Some(t), true)?;
            }
        }
        self.step(Some(last))
    }

    /// Chunks of AMAF_PREFILL_T tokens (default 512, --hz 1024; halved while the buffers would
    /// take more than half the free VRAM).
    pub(super) fn prefill_setup(&mut self) -> Result<Pf> {
        let s = &self.stream.clone();
        check_bf16_gemm(&self._ctx, s)?;
        let joins: HashMap<u64, bitsplit::Part> = self.split_mats().into_iter().map(|(p, m)| (p, m.whole(s))).collect();
        let hzs: HashMap<u64, &HzMat> = self.store.mats.iter().filter_map(|m| if let Mat::Hz(h) = m { Some((m.ptr(s), h)) } else { None }).collect();
        let hz = !hzs.is_empty();
        let lens = self.net.lens();
        let one = self.net.ops(&Self::bufs(&lens, 0, 0, 0));
        let gemms = || one.iter().map(|(o, _)| o).filter(|o| o.ty == OP_GEMV);
        let max = |f: &dyn Fn(&Op) -> usize| gemms().map(f).max().unwrap_or(0);
        let (kmax, nmax) = (max(&|o| o.k as usize), max(&|o| o.n as usize));
        let wmax = if hz { max(&|o| o.k as usize * o.n as usize) } else { 1 };
        let c = &self.net.c;
        let (act, qn) = (lens.iter().sum::<usize>(), c.num_attention_heads * c.head_dim);
        let per_tok = (act + kmax) * 2 + (nmax + qn) * 4 + one.len() * std::mem::size_of::<Op>() + 8;
        let free = self._ctx.mem_get_info()?.0;
        let mut t: usize = std::env::var("AMAF_PREFILL_T").ok().and_then(|v| v.parse().ok()).unwrap_or(if hz { 1024 } else { 512 }).max(1);
        // + cuBLAS workspace and kernels.
        let need = |t: usize| t * per_tok + wmax * 2 + (64 << 20);
        while t > 16 && need(t) > free / 2 {
            t /= 2;
        }
        ensure!(need(t) <= free, "not enough free VRAM");
        let acts = s.alloc_zeros::<u16>(act * t)?;
        let (tok, pos) = (s.alloc_zeros::<u32>(t)?, s.alloc_zeros::<i32>(t)?);
        let (a0, t0, p0) = (acts.device_ptr(s).0, tok.device_ptr(s).0, pos.device_ptr(s).0);
        let mut tables: Vec<Vec<Op>> = (0..t as u64)
            .map(|i| self.net.ops(&Self::bufs(&lens, a0 + i * 2 * act as u64, t0 + 4 * i, p0 + 4 * i)).into_iter().map(|o| o.0).collect())
            .collect();
        if let Some(sp) = &mut self.split_bits {
            sp.pf_tables(s, self.net.c.hidden_size, tables.iter_mut().map(|t| &mut t[..]), None)?;
        }
        let mut flat = Vec::with_capacity(one.len() * t);
        let mut steps = Vec::with_capacity(one.len());
        for (i, (o, _)) in one.iter().enumerate() {
            flat.extend(tables.iter().map(|tb| tb[i]));
            steps.push(match o.ty {
                OP_GEMV => Step::Gemm { n: o.n, k: o.k, w: o.w, hz: hzs.get(&o.w).map(|h| (h.slices, h.split)), join: joins.get(&o.w).copied() },
                OP_GDP => Step::Gdp,
                OP_ATTN_STD => Step::Attn,
                _ => Step::Block,
            });
        }
        let load = |n: &str, smem: u32| -> Result<CudaFunction> {
            let f = self.module.load_function(n)?;
            if smem > 0 {
                f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
            }
            Ok(f)
        };
        // Tensor-core attention: bf16 mma needs sm_80 (AMAF_PF_FA=0: off).
        let cc = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let fa = if cc >= 8 && std::env::var("AMAF_PF_FA").map_or(true, |v| v != "0") {
            let f = load_ptx(&self._ctx, FATTN_PTX)?.load_function("fa_std_128s")?;
            let sz = fa_smem(c.head_dim as u32, 32);
            f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, sz as i32)?;
            Some((f, sz))
        } else {
            None
        };
        Ok(Pf {
            t,
            blas: cudarc::cublas::CudaBlas::new(s.clone())?,
            f: PfFuncs {
                stage: load("pf_stage", self.smem)?,
                finish: load("pf_finish", 0)?,
                dequant: load("pf_dequant", 0)?,
                block: load("pf_block", self.smem)?,
                gdp: load("pf_gdp", 0)?,
                ring: load("pf_gdp_ring", 0)?,
                kq: load("pf_attn_kq", self.smem)?,
                fa,
                attn: load("pf_attn_q", pf_attn_smem(c.head_dim as u32, PF_QW))?,
            },
            q: s.alloc_zeros(t * qn)?,
            ops: s.clone_htod(bytes_of(&flat))?,
            host: if self.lanes.is_some() { flat } else { Vec::new() },
            // The table names the caches of the lane that is live now.
            lane: self.lanes.as_ref().map_or(0, |l| l.live()),
            steps,
            tok,
            pos,
            _acts: acts,
            x: s.alloc_zeros(t * kmax)?,
            y: s.alloc_zeros(t * nmax)?,
            w: s.alloc_zeros(wmax)?,
        })
    }

    /// Run up to `pf.t` prompt tokens batched (no logits): caches and states advance.
    pub(super) fn prefill_chunk(&mut self, ids: &[u32]) -> Result<()> {
        use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
        self.prefill_lane()?;
        let (n, p0, s) = (ids.len(), self.host_pos, self.stream.clone());
        if let Some((sp, l)) = self.split_live() {
            let (s, embed, hp) = (l.s.clone(), l.embed, l.hp);
            sp.pf_embed_ids(&s, embed, hp, ids)?;
        }
        let c = &self.net.c;
        let pf = self.pf.as_mut().context("prefill not set up")?;
        ensure!(n <= pf.t, "prefill chunk of {n} tokens, at most {}", pf.t);
        s.memcpy_htod(ids, &mut pf.tok.slice_mut(0..n))?;
        let posv: Vec<i32> = (p0..p0 + n).map(|p| p as i32).collect();
        s.memcpy_htod(&posv, &mut pf.pos.slice_mut(0..n))?;
        let (x, y, q, wb) = (pf.x.device_ptr(&s).0, pf.y.device_ptr(&s).0, pf.q.device_ptr(&s).0, pf.w.device_ptr(&s).0);
        let (nt, nu, f) = (n as i32, n as u32, &pf.f);
        let grid = |x: u32, y: u32, threads: u32, smem: u32| LaunchConfig { grid_dim: (x, y, 1), block_dim: (threads, 1, 1), shared_mem_bytes: smem };
        let (nh, nkv, hd) = (c.num_attention_heads as u32, c.num_key_value_heads as u32, c.head_dim as u32);
        let conv = c.conv_dim() as u32;
        for (i, st) in pf.steps.iter().enumerate() {
            let ops = pf.ops.device_ptr(&s).0 + (i * pf.t * std::mem::size_of::<Op>()) as u64;
            // SAFETY: arguments match the kernels (mega.cu, dory.cuh, fattn.cu); `ops` holds a
            // descriptor per token, whose buffers and matrices self owns.
            unsafe {
                match *st {
                    Step::Gemm { n: rows, k, w, hz, join } => {
                        s.launch_builder(&f.stage).arg(&ops).arg(&x).launch(grid(nu, 1, 256, self.smem))?;
                        let mut wd = w;
                        if let Some((slices, split)) = hz {
                            let threads = (slices * 32 * HZ_ROWS) as u32;
                            s.launch_builder(&f.dequant).arg(&w).arg(&k).arg(&(split as i32)).arg(&wb).launch(grid(threads.div_ceil(128), 1, 128, 0))?;
                            wd = wb;
                        }
                        if let Some(p) = &join {
                            wd = self.split_bits.as_mut().unwrap().dequant(&s, p)?;
                        }
                        let (one, zero) = (1.0f32, 0.0f32);
                        cudarc::cublas::result::gemm_ex(
                            *pf.blas.handle(),
                            cublasOperation_t::CUBLAS_OP_T,
                            cublasOperation_t::CUBLAS_OP_N,
                            rows,
                            nt,
                            k,
                            (&raw const one).cast(),
                            wd as *const _,
                            cudaDataType::CUDA_R_16BF,
                            k,
                            x as *const _,
                            cudaDataType::CUDA_R_16BF,
                            k,
                            (&raw const zero).cast(),
                            y as *mut _,
                            cudaDataType::CUDA_R_32F,
                            rows,
                            cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        )?;
                        s.launch_builder(&f.finish).arg(&ops).arg(&y).arg(&rows).launch(grid((rows as u32).div_ceil(256), nu, 256, 0))?;
                    }
                    Step::Block => {
                        s.launch_builder(&f.block).arg(&ops).launch(grid(nu, 1, 256, self.smem))?;
                    }
                    Step::Gdp => {
                        s.launch_builder(&f.gdp).arg(&ops).arg(&nt).launch(grid(GDP[1] as u32, 1, 256, 0))?;
                        s.launch_builder(&f.ring).arg(&ops).arg(&nt).launch(grid(conv.div_ceil(256), 1, 256, 0))?;
                    }
                    Step::Attn => {
                        s.launch_builder(&f.kq).arg(&ops).arg(&q).launch(grid(nkv + nh, nu, 256, self.smem))?;
                        let queries = nu * (nh / nkv);
                        if let Some((fa, sz)) = &f.fa {
                            s.launch_builder(fa).arg(&ops).arg(&q).arg(&nt).launch(grid(nkv, queries.div_ceil(64), 128, *sz))?;
                        } else {
                            let cfg = grid(nkv, queries.div_ceil(8 * PF_QW), 256, pf_attn_smem(hd, PF_QW));
                            s.launch_builder(&f.attn).arg(&ops).arg(&q).arg(&nt).arg(&(PF_QW as i32)).launch(cfg)?;
                        }
                    }
                }
            }
        }
        s.memcpy_htod(&[(p0 + n) as i32], &mut self.pos)?;
        self.host_pos += n;
        Ok(())
    }
}
