//! DFlash 2 draft models (block-diffusion drafters for speculative decoding; reference:
//! z-lab/dflash `DFlash2DraftModel`, vendored as scripts/dflash2/ref_model.py).
//!
//! The drafter reads the target's residual stream after a few of its layers
//! (`target_layer_ids`, captured by the target's megakernel), keeps a KV cache of that
//! context, and drafts `block_size - 1` tokens per cycle in one pass over a block of
//! [last token, mask x (block - 1)]: per layer a grouped dynamic conv around attention and
//! the MLP, then the target's lm_head, top-k candidates and a greedy walk of the candidate
//! selector (pairwise predecessor / successor codebooks). GEMMs run on cuBLAS (BF16 in,
//! FP32 accumulate, BF16 out); the rest in kernels/dflash.cu. Weights are BF16 in VRAM, the
//! selector's codebooks in host memory.
//!
//! The embedding and the lm_head are the target's own, read where they are: BF16 as it is, with
//! `--hz` the embedding row through `hz_embed` and the lm_head through `hz_rows` (mega.cu).
use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg, sys as cu};

use crate::assist::Embed;
pub use crate::dflash_config::DflashConfig;
use crate::fast::{self, HzWeights, IN_PLAIN, Op, Pinned, load_ptx};
use crate::loader::RawTensor;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/dflash.ptx"));
const HZ_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/dflash_hz.ptx"));
/// kernels/dflash.cu: most block rows (DF_B), keys per attention split (DF_CH), largest
/// head_dim (DF_HD), largest top-k (DF_TOPK), df_topk threads (DF_TKT).
const ATTN_CH: usize = 256;
const TOPK_THREADS: u32 = 128;
/// Blocks per row of logits (df_topk; at most 32 * 256 / top_k).
const TOPK_PARTS: usize = 16;
/// df_attn_tiled: most rows (query heads x block rows) per block, shared memory of its scores.
const TILED_ROWS: usize = 64;
const TILED_P: usize = 64 * TILED_ROWS * 4;
/// df_gemv: most rows (DF_GR) and outputs per warp (DF_GN).
const GEMV_ROWS: usize = 8;
const GEMV_OUTS: usize = 4;
/// Context rows projected per append pass.
const APPEND_ROWS: usize = 256;

struct Layer {
    ln1: CudaSlice<u16>,
    ln2: CudaSlice<u16>,
    q: Weight,
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    o: Weight,
    qn: CudaSlice<u16>,
    kn: CudaSlice<u16>,
    gate: Weight,
    up: Weight,
    down: Weight,
    kp_attn: CudaSlice<u16>,
    kp_mlp: CudaSlice<u16>,
    base_attn: CudaSlice<u16>,
    base_mlp: CudaSlice<u16>,
    kc: CudaSlice<u16>,
    vc: CudaSlice<u16>,
}

/// Rows of `df_hz_gemm`: the drafter's block.
const HZ_BLOCK: usize = 8;

/// A matrix of the block pass: BF16, or Huffman-coded with a `--hz` target.
enum Weight {
    Bf16(CudaSlice<u16>),
    Hz { w: HzWeights, k: usize, op: Option<CudaSlice<u8>>, grid: u32, smem: u32 },
}

/// `df_hz_gemm` (mega.cu, build dflash_hz).
struct HzGemm {
    f: CudaFunction,
    cnt: CudaSlice<u32>,
    /// Partial sums of split-K matrices.
    part: Option<CudaSlice<f32>>,
    sms: u32,
    /// Shared memory for the staged rows of a block.
    cap: usize,
}

impl HzGemm {
    fn new(ctx: &Arc<CudaContext>, s: &Arc<CudaStream>) -> Result<Self> {
        let alt = std::env::var_os("AMAF_DF_HZ_PTX").map(std::fs::read_to_string).transpose()?;
        let m = load_ptx(ctx, alt.as_deref().unwrap_or(HZ_PTX))?;
        let f = m.load_function("df_hz_gemm")?;
        let sms = ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let cap = std::env::var("AMAF_DF_HZ_SMEM").ok().map(|v| v.parse()).transpose()?.unwrap_or(48 << 10);
        f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, cap as i32)?;
        Ok(Self { f, cnt: s.alloc_zeros(1)?, part: None, sms, cap })
    }

    /// Fix the input and output rows of `m`.
    fn bind(&mut self, s: &Arc<CudaStream>, m: &mut Weight, x: u64, y: u64, n: usize) -> Result<()> {
        let Weight::Hz { w, k, op, grid, smem } = m else { return Ok(()) };
        if w.sp > 0 && self.part.is_none() {
            self.part = Some(s.alloc_zeros(HZ_BLOCK * fast::SPLIT_GMAX * (1 + fast::SPLIT_CMAX * fast::HZ_ROWS))?);
        }
        let staged = (self.cap / (*k * 2)).min(HZ_BLOCK);
        *smem = (staged * *k * 2) as u32;
        let per_sm = self.f.occupancy_max_active_blocks_per_multiprocessor(256, *smem as usize, None)?;
        ensure!(per_sm > 0, "df_hz_gemm: {smem} bytes of shared memory do not fit");
        *grid = self.sms * per_sm;
        let o = Op {
            ty: fast::OP_GEMV,
            in_mode: IN_PLAIN,
            out_mode: fast::OUT_BF16,
            n: n as i32,
            k: *k as i32,
            w: w.desc,
            x,
            y,
            sp: w.sp as i32,
            part: self.part.as_ref().filter(|_| w.sp > 0).map_or(0, |p| ptr(p, s)),
            ts: (n * 2) as i64,
            xg_t: staged as i32,
            ..Op::default()
        };
        // SAFETY: Op is repr(C) plain data.
        *op = Some(s.clone_htod(unsafe { std::slice::from_raw_parts((&raw const o).cast::<u8>(), size_of::<Op>()) })?);
        Ok(())
    }

    fn run(&self, s: &CudaStream, op: &CudaSlice<u8>, grid: u32, smem: u32) -> Result<()> {
        let (op, cnt) = (ptr(op, s), ptr(&self.cnt, s));
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
        s.context().bind_to_thread()?;
        // SAFETY: the counter is one word; df_hz_gemm(op, counter), the op's buffers set in `bind`.
        unsafe {
            cu::cuMemsetD32Async(cnt, 0, 1, s.cu_stream()).result()?;
            s.launch_builder(&self.f).arg(&op).arg(&cnt).launch(cfg)?;
        }
        Ok(())
    }
}

/// The target's lm_head.
pub(crate) enum Head {
    /// BF16 `[vocab][hidden]` in the target's VRAM.
    Bf16(u64),
    /// A copy: the target's is on another GPU.
    Own(CudaSlice<u16>),
    Hz(HzHead),
}

/// A compressed lm_head read by `hz_rows` of the target's verify build, `t` rows per launch.
pub(crate) struct HzHead {
    f: CudaFunction,
    op: CudaSlice<u8>,
    cnt: CudaSlice<u32>,
    /// Per row, `ts` bytes: the input (K values), the logits, the argmax partials and counter.
    region: CudaSlice<u8>,
    _part: Option<CudaSlice<f32>>,
    _tok: CudaSlice<u32>,
    ts: usize,
    /// Offset of the logits in a row's region.
    logits: usize,
    t: usize,
    grid: u32,
    smem: u32,
}

impl HzHead {
    /// `head`: the target's lm_head op; `module`: its verify build, of `t` tokens.
    pub(crate) fn new(s: &Arc<CudaStream>, module: &Arc<CudaModule>, t: usize, sms: u32, head: &Op) -> Result<Self> {
        let f = module.load_function("hz_rows").context("no hz_rows in this verify build")?;
        let (k, n) = (head.k as usize, head.n as usize);
        let smem = t * k * 2;
        f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = f.occupancy_max_active_blocks_per_multiprocessor(256, smem, None)?;
        ensure!(per_sm > 0, "hz_rows: {smem} bytes of shared memory do not fit");
        let grid = sms * per_sm;
        let al = |b: usize| b.next_multiple_of(256);
        let logits = al(k * 2);
        let pv = logits + al(n.next_multiple_of(fast::HZ_ROWS) * 4);
        let pi = pv + al(grid as usize * 4);
        let done = pi + al(grid as usize * 4);
        let ts = done + 256;
        let region = s.alloc_zeros::<u8>(ts * t)?;
        // The argmax and "position" hz_rows writes as verify does; nobody reads them.
        let tok = s.alloc_zeros::<u32>(2 * t)?;
        let part = if head.sp > 0 { Some(s.alloc_zeros::<f32>(t * fast::SPLIT_GMAX * (1 + fast::SPLIT_CMAX * fast::HZ_ROWS))?) } else { None };
        let (r, tk) = (ptr(&region, s), ptr(&tok, s));
        let at = |o: usize| r + o as u64;
        let op = Op {
            in_mode: IN_PLAIN,
            i0: 0,
            i1: 0,
            i4: 0,
            f3: 0.0,
            x: r,
            y: at(logits),
            p: [tk, tk + 4 * t as u64, 0, at(pv), at(pi), at(done), 0],
            s: [0; 3],
            part: part.as_ref().map_or(0, |b| ptr(b, s)),
            ts: ts as i64,
            xg: 0,
            ..*head
        };
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts((&raw const op).cast::<u8>(), size_of::<Op>()) };
        Ok(Self { f, op: s.clone_htod(bytes)?, cnt: s.alloc_zeros(1)?, region, _part: part, _tok: tok, ts, logits, t, grid, smem: smem as u32 })
    }

    /// Logits of `rows` (at most `t`) rows of `h` BF16 values at `x`: device address, values
    /// between rows.
    fn run(&self, s: &CudaStream, x: u64, rows: usize, h: usize) -> Result<(u64, usize)> {
        let r = ptr(&self.region, s);
        s.context().bind_to_thread()?;
        for i in 0..rows {
            // SAFETY: `h` values fit in a row's input (`k` >= `h`, the rest stays zero).
            unsafe { cu::cuMemcpyDtoDAsync_v2(r + (i * self.ts) as u64, x + (i * h * 2) as u64, h * 2, s.cu_stream()).result()? };
        }
        let (op, cnt) = (ptr(&self.op, s), ptr(&self.cnt, s));
        // SAFETY: the counter is one word.
        unsafe { cu::cuMemsetD32Async(cnt, 0, 1, s.cu_stream()).result()? };
        let cfg = LaunchConfig { grid_dim: (self.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: self.smem };
        // SAFETY: hz_rows(op, counter), buffers sized in `new`.
        unsafe { s.launch_builder(&self.f).arg(&op).arg(&cnt).launch(cfg)? };
        Ok((r + self.logits as u64, self.ts / 4))
    }
}

struct Kernels {
    rmsnorm: CudaFunction,
    gather: CudaFunction,
    conv: CudaFunction,
    norm_rope: CudaFunction,
    silu_mul: CudaFunction,
    attn: CudaFunction,
    merge: CudaFunction,
    attn_tiled: CudaFunction,
    topk: CudaFunction,
    topk_merge: CudaFunction,
    select: CudaFunction,
    gemv: CudaFunction,
}

/// Scratch of one block pass and of a context append pass.
struct Bufs {
    ids: CudaSlice<u32>,
    anchor: CudaSlice<u32>,
    hs: CudaSlice<u16>,
    x: CudaSlice<u16>,
    xc: CudaSlice<u16>,
    dynb: CudaSlice<u16>,
    q: CudaSlice<u16>,
    kb: CudaSlice<u16>,
    vb: CudaSlice<u16>,
    att: CudaSlice<u16>,
    o: CudaSlice<u16>,
    g: CudaSlice<u16>,
    u: CudaSlice<u16>,
    a: CudaSlice<u16>,
    out: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    tv: CudaSlice<f32>,
    ti: CudaSlice<u32>,
    /// The top k of each part of a row.
    pv: CudaSlice<f32>,
    pi: CudaSlice<u32>,
    gp: CudaSlice<u16>,
    toks: CudaSlice<u32>,
    pm: CudaSlice<f32>,
    pl: CudaSlice<f32>,
    pacc: CudaSlice<f32>,
    craw: CudaSlice<u16>,
    c: CudaSlice<u16>,
    ck: CudaSlice<u16>,
    cv: CudaSlice<u16>,
}

/// A DFlash 2 drafter on the GPU with its context KV cache (`len` positions).
pub struct Dflash {
    pub cfg: DflashConfig,
    s: Arc<CudaStream>,
    blas: CudaBlas,
    hz: Option<HzGemm>,
    f: Kernels,
    layers: Vec<Layer>,
    fc: CudaSlice<u16>,
    hidden_norm: CudaSlice<u16>,
    norm: CudaSlice<u16>,
    hproj: CudaSlice<u16>,
    /// The selector's codebooks, in mapped host memory: a draft reads a row per candidate.
    pred_cb: Pinned,
    succ_cb: Pinned,
    embed: Embed,
    head: Head,
    /// Compressed embedding: the rows of the anchor and the mask token, `k` values each.
    pair: Option<CudaSlice<u16>>,
    /// Copies `embed` points at (`new`).
    _own: Option<CudaSlice<u16>>,
    /// Drafts per proposal.
    drafts: usize,
    inv_freq: CudaSlice<f32>,
    b: Bufs,
    max_ctx: usize,
    len: usize,
    /// AMAF_DF_CUBLAS: every GEMM on cuBLAS (else df_gemv up to GEMV_ROWS rows).
    cublas_only: bool,
    /// AMAF_DF_PROF: GPU time per kernel kind, summed (printed every 50 proposals).
    prof: Option<std::cell::RefCell<Prof>>,
}

struct Prof {
    last: Option<cudarc::driver::CudaEvent>,
    acc: Vec<(String, f64)>,
    n: usize,
    /// "append ": ticks inside `append`.
    pre: &'static str,
}

fn ptr<T>(x: &CudaSlice<T>, s: &CudaStream) -> u64 {
    x.device_ptr(s).0
}

/// The row of the token at `tok` of a compressed embedding, into the BF16 row at `out`.
fn hz_row(s: &Arc<CudaStream>, embed: &Embed, tok: &CudaSlice<u32>, out: u64) -> Result<()> {
    let Embed::Hz { desc, k, f } = embed else { bail!("the embedding is not compressed") };
    let (ki, tok) = (*k as i32, ptr(tok, s));
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: fast::hz_row_smem(*k) };
    // SAFETY: hz_embed(desc, K, token, out), `out` holds `k` values.
    unsafe { s.launch_builder(f).arg(desc).arg(&ki).arg(&tok).arg(&out).launch(cfg)? };
    Ok(())
}

impl Dflash {
    /// `w`: the drafter's tensors (checkpoint names); `embed`, `head`: the target's input
    /// embedding and lm_head, BF16 `[vocab][hidden]`. `max_ctx`: context positions (the
    /// target's KV cache length). Copies both matrices; `block_size - 1` drafts per proposal. `hz`: as for `sharing`.
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        cfg: DflashConfig,
        w: &HashMap<String, RawTensor>,
        embed: &[u16],
        head: &[u16],
        max_ctx: usize,
        hz: bool,
    ) -> Result<Self> {
        let n = cfg.vocab * cfg.hidden;
        ensure!(embed.len() == n, "target embedding: {} values, expected {} x {}", embed.len(), cfg.vocab, cfg.hidden);
        ensure!(head.len() == n, "target lm_head: {} values, expected {} x {}", head.len(), cfg.vocab, cfg.hidden);
        let own = s.clone_htod(embed)?;
        let (e, drafts) = (Embed::Bf16 { w: ptr(&own, s), k: cfg.hidden }, cfg.block - 1);
        let mut d = Self::sharing(ctx, s, cfg, w, e, Head::Own(s.clone_htod(head)?), max_ctx, drafts, hz)?;
        d._own = Some(own);
        Ok(d)
    }

    /// As `new`, on the target's own matrices, which must outlive the drafter; the first `drafts`
    /// of a block's tokens (as many as a verify checks). `hz`: the large matrices Huffman-coded.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sharing(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        cfg: DflashConfig,
        w: &HashMap<String, RawTensor>,
        embed: Embed,
        head: Head,
        max_ctx: usize,
        drafts: usize,
        hz: bool,
    ) -> Result<Self> {
        crate::fast::check_bf16_gemm(ctx, s).context("--dflash")?;
        let c = &cfg;
        let (h, hd, nh, nkv, im, bk) = (c.hidden, c.head_dim, c.heads, c.kv_heads, c.inter, c.block);
        let groups = h / c.conv_group;
        let nf = c.target_layer_ids.len();
        let up = |name: &str, n: usize| -> Result<CudaSlice<u16>> {
            let t = w.get(name).with_context(|| format!("draft model: no {name}"))?;
            let v = t.bf16().with_context(|| name.to_string())?;
            ensure!(v.len() == n, "draft model: {name} has {} values, expected {n}", v.len());
            Ok(s.clone_htod(&v)?)
        };
        let drafts = drafts.clamp(1, c.block - 1);
        let mut gemm = if hz && bk == HZ_BLOCK { Some(HzGemm::new(ctx, s)?) } else { None };
        let sms = gemm.as_ref().map(|g| g.sms);
        // Matrices of the block pass alone (a context append needs cuBLAS, so BF16).
        let mat = |name: String, n: usize, k: usize| -> Result<Weight> {
            let Some(sms) = sms.filter(|_| k.is_multiple_of(256) && n.is_multiple_of(fast::HZ_ROWS)) else { return Ok(Weight::Bf16(up(&name, n * k)?)) };
            let v = w.get(&name).with_context(|| format!("draft model: no {name}"))?.bf16()?;
            ensure!(v.len() == n * k, "draft model: {name} has {} values, expected {}", v.len(), n * k);
            Ok(Weight::Hz { w: HzWeights::new(s, v, k, sms)?, k, op: None, grid: 0, smem: 0 })
        };
        let kv_len = nkv * max_ctx * hd;
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let p = format!("layers.{l}");
            layers.push(Layer {
                ln1: up(&format!("{p}.input_layernorm.weight"), h)?,
                ln2: up(&format!("{p}.post_attention_layernorm.weight"), h)?,
                q: mat(format!("{p}.self_attn.q_proj.weight"), nh * hd, h)?,
                k: up(&format!("{p}.self_attn.k_proj.weight"), nkv * hd * h)?,
                v: up(&format!("{p}.self_attn.v_proj.weight"), nkv * hd * h)?,
                o: mat(format!("{p}.self_attn.o_proj.weight"), h, nh * hd)?,
                qn: up(&format!("{p}.self_attn.q_norm.weight"), hd)?,
                kn: up(&format!("{p}.self_attn.k_norm.weight"), hd)?,
                gate: mat(format!("{p}.mlp.gate_proj.weight"), im, h)?,
                up: mat(format!("{p}.mlp.up_proj.weight"), im, h)?,
                down: mat(format!("{p}.mlp.down_proj.weight"), h, im)?,
                kp_attn: up(&format!("{p}.attention_conv.kernel_projection.weight"), 4 * groups * h)?,
                kp_mlp: up(&format!("{p}.mlp_conv.kernel_projection.weight"), 4 * groups * h)?,
                base_attn: up(&format!("{p}.attention_conv.base_kernel"), 4 * h)?,
                base_mlp: up(&format!("{p}.mlp_conv.base_kernel"), 4 * h)?,
                kc: s.alloc_zeros(kv_len)?,
                vc: s.alloc_zeros(kv_len)?,
            });
        }
        let cb = |name: &str| -> Result<Pinned> {
            let t = w.get(name).or_else(|| w.get(&format!("{name}.weight"))).with_context(|| format!("draft model: no {name}"))?;
            let (v, n) = (t.bf16()?, c.vocab * c.rank);
            ensure!(v.len() == n, "draft model: {name} has {} values, expected {n}", v.len());
            Pinned::from_bytes(bytemuck::cast_slice(&v))
        };
        let m = load_ptx(ctx, PTX)?;
        let f = Kernels {
            rmsnorm: m.load_function("df_rmsnorm")?,
            gather: m.load_function("df_gather")?,
            conv: m.load_function("df_conv")?,
            norm_rope: m.load_function("df_head_norm_rope")?,
            silu_mul: m.load_function("df_silu_mul")?,
            attn: m.load_function("df_attn")?,
            merge: m.load_function("df_attn_merge")?,
            attn_tiled: m.load_function("df_attn_tiled")?,
            topk: m.load_function("df_topk")?,
            topk_merge: m.load_function("df_topk_merge")?,
            select: m.load_function("df_select")?,
            gemv: m.load_function("df_gemv")?,
        };
        // transformers' default RoPE: inv_freq = 1 / theta^(2i / hd), in f32.
        let inv: Vec<f32> = (0..hd / 2).map(|i| 1.0 / (c.rope_theta as f32).powf((2 * i) as f32 / hd as f32)).collect();
        let splits = (max_ctx + bk).div_ceil(ATTN_CH);
        let b = Bufs {
            ids: s.alloc_zeros(bk)?,
            anchor: s.alloc_zeros(1)?,
            hs: s.alloc_zeros(bk * h)?,
            x: s.alloc_zeros(bk * h)?,
            xc: s.alloc_zeros(bk * h)?,
            dynb: s.alloc_zeros(bk * 4 * groups)?,
            q: s.alloc_zeros(bk * nh * hd)?,
            kb: s.alloc_zeros(bk * nkv * hd)?,
            vb: s.alloc_zeros(bk * nkv * hd)?,
            att: s.alloc_zeros(bk * nh * hd)?,
            o: s.alloc_zeros(bk * h)?,
            g: s.alloc_zeros(bk * im)?,
            u: s.alloc_zeros(bk * im)?,
            a: s.alloc_zeros(bk * im)?,
            out: s.alloc_zeros(bk * h)?,
            logits: s.alloc_zeros(if matches!(head, Head::Hz(_)) { 1 } else { drafts * c.vocab })?,
            tv: s.alloc_zeros((bk - 1) * c.top_k)?,
            ti: s.alloc_zeros((bk - 1) * c.top_k)?,
            pv: s.alloc_zeros((bk - 1) * TOPK_PARTS * c.top_k)?,
            pi: s.alloc_zeros((bk - 1) * TOPK_PARTS * c.top_k)?,
            gp: s.alloc_zeros((bk - 1) * c.rank)?,
            toks: s.alloc_zeros(bk - 1)?,
            pm: s.alloc_zeros(nh * splits * bk)?,
            pl: s.alloc_zeros(nh * splits * bk)?,
            pacc: s.alloc_zeros(nh * splits * bk * hd)?,
            craw: s.alloc_zeros(APPEND_ROWS * h)?,
            c: s.alloc_zeros(APPEND_ROWS * h)?,
            ck: s.alloc_zeros(APPEND_ROWS * nkv * hd)?,
            cv: s.alloc_zeros(APPEND_ROWS * nkv * hd)?,
        };
        if let Some(g) = &mut gemm {
            let a = |v: &CudaSlice<u16>| ptr(v, s);
            for l in &mut layers {
                g.bind(s, &mut l.q, a(&b.xc), a(&b.q), nh * hd)?;
                g.bind(s, &mut l.o, a(&b.att), a(&b.o), h)?;
                g.bind(s, &mut l.gate, a(&b.xc), a(&b.g), im)?;
                g.bind(s, &mut l.up, a(&b.xc), a(&b.u), im)?;
                g.bind(s, &mut l.down, a(&b.a), a(&b.o), h)?;
            }
        }
        let pair = match &embed {
            Embed::Bf16 { .. } => None,
            Embed::Hz { k, .. } => {
                let pair = s.alloc_zeros::<u16>(2 * k)?;
                hz_row(s, &embed, &s.clone_htod(&[c.mask_token])?, ptr(&pair, s) + 2 * *k as u64)?;
                s.synchronize()?;
                Some(pair)
            }
        };
        Ok(Dflash {
            fc: up("fc.weight", h * nf * h)?,
            hidden_norm: up("hidden_norm.weight", h)?,
            norm: up("norm.weight", h)?,
            hproj: up("candidate_selector.hidden_projection.weight", c.rank * h)?,
            pred_cb: cb("candidate_selector.predecessor_codebook")?,
            succ_cb: cb("candidate_selector.successor_codebook")?,
            embed,
            head,
            pair,
            _own: None,
            drafts,
            inv_freq: s.clone_htod(&inv)?,
            blas: CudaBlas::new(s.clone())?,
            hz: gemm,
            s: s.clone(),
            f,
            layers,
            b,
            max_ctx,
            len: 0,
            cublas_only: std::env::var_os("AMAF_DF_CUBLAS").is_some(),
            prof: std::env::var_os("AMAF_DF_PROF").map(|_| std::cell::RefCell::new(Prof { last: None, acc: Vec::new(), n: 0, pre: "" })),
            cfg,
        })
    }

    /// Context positions in the drafter's KV cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forget the context from position `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Y[rows][n] = X[rows][k] W[n][k]^T (cuBLAS, FP32 accumulate; BF16 or F32 out).
    /// AMAF_DF_PROF: the GPU time since the last tick goes to `label` (None: restart).
    fn tick(&self, label: impl FnOnce() -> String, start: bool) -> Result<()> {
        let Some(p) = self.prof.as_ref() else { return Ok(()) };
        let mut p = p.borrow_mut();
        let e = self.s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        if let (false, Some(l)) = (start, p.last.as_ref()) {
            let ms = l.elapsed_ms(&e)? as f64;
            let label = format!("{}{}", p.pre, label());
            match p.acc.iter_mut().find(|x| x.0 == label) {
                Some(x) => x.1 += ms,
                None => p.acc.push((label, ms)),
            }
        }
        p.last = Some(e);
        Ok(())
    }

    /// A matrix of the block pass (`x`, `y`: as bound, `HzGemm::bind`).
    fn mul(&self, x: u64, w: &Weight, y: u64, rows: usize, n: usize, k: usize) -> Result<()> {
        match w {
            Weight::Bf16(w) => self.gemm(x, ptr(w, &self.s), y, rows, n, k, false),
            Weight::Hz { op, grid, smem, .. } => {
                let (g, op) = self.hz.as_ref().zip(op.as_ref()).context("draft: matrix not bound")?;
                g.run(&self.s, op, *grid, *smem)?;
                self.tick(|| format!("hz {rows}x{n}x{k}"), false)
            }
        }
    }

    fn gemm(&self, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize, f32_out: bool) -> Result<()> {
        self.gemm_raw(x, w, y, rows, n, k, f32_out)?;
        self.tick(|| format!("gemm {rows}x{n}x{k}"), false)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_raw(&self, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize, f32_out: bool) -> Result<()> {
        if rows <= GEMV_ROWS && k.is_multiple_of(8) && (x | w).is_multiple_of(16) && !self.cublas_only {
            let (r, ni, ki, fo) = (rows as i32, n as i32, k as i32, f32_out as i32);
            let cfg = LaunchConfig { grid_dim: (n.div_ceil(8 * GEMV_OUTS) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { self.s.launch_builder(&self.f.gemv).arg(&x).arg(&w).arg(&y).arg(&r).arg(&ni).arg(&ki).arg(&fo).launch(cfg)? };
            return Ok(());
        }
        let (one, zero) = (1.0f32, 0.0f32);
        unsafe {
            cudarc::cublas::result::gemm_ex(
                *self.blas.handle(),
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                rows as i32,
                k as i32,
                &one as *const f32 as *const _,
                w as *const _,
                cudaDataType::CUDA_R_16BF,
                k as i32,
                x as *const _,
                cudaDataType::CUDA_R_16BF,
                k as i32,
                &zero as *const f32 as *const _,
                y as *mut _,
                if f32_out { cudaDataType::CUDA_R_32F } else { cudaDataType::CUDA_R_16BF },
                n as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    }

    fn rmsnorm(&self, x: u64, y: u64, w: u64, rows: usize) -> Result<()> {
        let (n, eps) = (self.cfg.hidden as i32, self.cfg.eps);
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.s.launch_builder(&self.f.rmsnorm).arg(&x).arg(&y).arg(&w).arg(&n).arg(&eps).launch(cfg)? };
        self.tick(|| "rmsnorm".into(), false)
    }

    /// df_head_norm_rope over `rows` rows of `nh` heads; `cache` 0: in place.
    #[allow(clippy::too_many_arguments)]
    fn norm_rope(&self, x: u64, w: u64, nh: usize, rows: usize, pos0: usize, cache: u64, norm: bool) -> Result<()> {
        let c = &self.cfg;
        let (nh, hd, pos0, cap, norm) = (nh as i32, c.head_dim as i32, pos0 as i32, self.max_ctx as i32, norm as i32);
        let inv = ptr(&self.inv_freq, &self.s);
        let cfg = LaunchConfig { grid_dim: (rows as u32, nh as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            self.s
                .launch_builder(&self.f.norm_rope)
                .arg(&x)
                .arg(&w)
                .arg(&inv)
                .arg(&nh)
                .arg(&hd)
                .arg(&pos0)
                .arg(&c.eps)
                .arg(&cache)
                .arg(&cap)
                .arg(&norm)
                .launch(cfg)?
        };
        self.tick(|| "norm_rope".into(), false)
    }

    /// df_conv of the block rows: pre (`post` false, into `y`) or post (added to `res`).
    fn conv(&self, x: u64, base: u64, dynb: u64, post: bool, y: u64, res: u64) -> Result<()> {
        let c = &self.cfg;
        let groups = c.hidden / c.conv_group;
        let (base, dynb) = if post { (base + (2 * c.hidden * 2) as u64, dynb + (2 * groups * 2) as u64) } else { (base, dynb) };
        let (dstride, n, gs) = ((4 * groups) as i32, c.hidden as i32, c.conv_group as i32);
        let cfg = LaunchConfig { grid_dim: (c.block as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { self.s.launch_builder(&self.f.conv).arg(&x).arg(&base).arg(&dynb).arg(&dstride).arg(&y).arg(&res).arg(&n).arg(&gs).launch(cfg)? };
        self.tick(|| "conv".into(), false)
    }

    /// Append the context features of positions `pos0 ..` (`rows` rows of
    /// `target_layer_ids.len() * hidden` BF16 values at device address `feats`).
    pub fn append(&mut self, feats: u64, rows: usize, pos0: usize) -> Result<()> {
        ensure!(pos0 == self.len, "draft context append at {pos0}, context has {}", self.len);
        ensure!(pos0 + rows + self.cfg.block <= self.max_ctx, "draft context full ({} positions)", self.max_ctx);
        let c = self.cfg.clone();
        let (h, kvw) = (c.hidden, c.kv_heads * c.head_dim);
        let fw = c.target_layer_ids.len() * h;
        let s = self.s.clone();
        let (craw, cb, ck, cv) = (ptr(&self.b.craw, &s), ptr(&self.b.c, &s), ptr(&self.b.ck, &s), ptr(&self.b.cv, &s));
        if let Some(p) = self.prof.as_ref() {
            p.borrow_mut().pre = "append ";
        }
        self.tick(String::new, true)?;
        let mut done = 0;
        while done < rows {
            let n = (rows - done).min(APPEND_ROWS);
            let x = feats + (done * fw * 2) as u64;
            self.gemm(x, ptr(&self.fc, &s), craw, n, h, fw, false)?;
            self.rmsnorm(craw, cb, ptr(&self.hidden_norm, &s), n)?;
            for l in &self.layers {
                self.gemm(cb, ptr(&l.k, &s), ck, n, kvw, h, false)?;
                self.norm_rope(ck, ptr(&l.kn, &s), c.kv_heads, n, pos0 + done, ptr(&l.kc, &s), true)?;
                self.gemm(cb, ptr(&l.v, &s), cv, n, kvw, h, false)?;
                self.norm_rope(cv, 0, c.kv_heads, n, pos0 + done, ptr(&l.vc, &s), false)?;
            }
            done += n;
        }
        self.len += rows;
        Ok(())
    }

    /// Draft tokens after `anchor`, the token at position `pos` (= the context length: the anchor
    /// itself is not in the context yet).
    pub fn propose(&mut self, anchor: u32, pos: usize) -> Result<Vec<u32>> {
        ensure!(pos == self.len, "draft at position {pos}, context has {}", self.len);
        ensure!(pos + self.cfg.block <= self.max_ctx, "draft context full ({} positions)", self.max_ctx);
        let c = self.cfg.clone();
        let s = self.s.clone();
        let (h, hd, nh, nkv, im, bk) = (c.hidden, c.head_dim, c.heads, c.kv_heads, c.inter, c.block);
        let groups = h / c.conv_group;
        let b = &self.b;
        let p = |x: &CudaSlice<u16>| ptr(x, &s);
        let (hs, x, xc, dynb, q, kb, vb, att, o) = (p(&b.hs), p(&b.x), p(&b.xc), p(&b.dynb), p(&b.q), p(&b.kb), p(&b.vb), p(&b.att), p(&b.o));
        let (g, u, a, out, gp) = (p(&b.g), p(&b.u), p(&b.a), p(&b.out), p(&b.gp));
        let (pm, pl, pacc) = (ptr(&b.pm, &s), ptr(&b.pl, &s), ptr(&b.pacc, &s));
        // Rows of the embedding, or of `pair`.
        let mut ids = vec![if self.pair.is_some() { 1 } else { c.mask_token }; bk];
        ids[0] = if self.pair.is_some() { 0 } else { anchor };
        s.memcpy_htod(&ids, &mut self.b.ids)?;
        if let Some(p) = self.prof.as_ref() {
            p.borrow_mut().pre = "";
        }
        self.tick(String::new, true)?;
        let idp = ptr(&self.b.ids, &s);
        let (emb, stride) = match (&self.embed, &self.pair) {
            (Embed::Hz { k, .. }, Some(pair)) => {
                s.memcpy_htod(&[anchor], &mut self.b.anchor)?;
                hz_row(&s, &self.embed, &self.b.anchor, p(pair))?;
                (p(pair), *k as i32)
            }
            (Embed::Bf16 { w, k }, _) => (*w, *k as i32),
            _ => unreachable!("a compressed embedding has its rows"),
        };
        let n = h as i32;
        let cfg = LaunchConfig { grid_dim: (bk as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { s.launch_builder(&self.f.gather).arg(&emb).arg(&stride).arg(&idp).arg(&hs).arg(&n).launch(cfg)? };
        self.tick(|| "gather".into(), false)?;
        let nkeys = pos + bk;
        // Keys behind every block token's window are skipped, whole splits at a time.
        let kbase = if c.window > 0 { (pos + 1).saturating_sub(c.window) / ATTN_CH * ATTN_CH } else { 0 };
        let splits = (nkeys - kbase).div_ceil(ATTN_CH);
        let scale = 1.0 / (hd as f32).sqrt();
        for l in &self.layers {
            self.rmsnorm(hs, x, p(&l.ln1), bk)?;
            self.gemm(x, p(&l.kp_attn), dynb, bk, 4 * groups, h, false)?;
            self.conv(x, p(&l.base_attn), dynb, false, xc, 0)?;
            self.mul(xc, &l.q, q, bk, nh * hd, h)?;
            self.gemm(xc, p(&l.k), kb, bk, nkv * hd, h, false)?;
            self.gemm(xc, p(&l.v), vb, bk, nkv * hd, h, false)?;
            self.norm_rope(q, p(&l.qn), nh, bk, pos, 0, true)?;
            // The block's keys and values go to the cache rows after the context (scratch:
            // the next append overwrites them).
            self.norm_rope(kb, p(&l.kn), nkv, bk, pos, p(&l.kc), true)?;
            self.norm_rope(vb, 0, nkv, bk, pos, p(&l.vc), false)?;
            let (kc, vc) = (p(&l.kc), p(&l.vc));
            let (nq, nhi, nkvi, hdi, cap, nk) = (bk as i32, nh as i32, nkv as i32, hd as i32, self.max_ctx as i32, nkeys as i32);
            let (qpos, causal, window, kb0) = (pos as i32, c.causal as i32, c.window as i32, kbase as i32);
            // Query heads per block: they share a K / V head, read once.
            let gh = if hd == 64 || hd == 128 { (1..=nh / nkv).rev().find(|g| (nh / nkv).is_multiple_of(*g) && g * bk <= TILED_ROWS) } else { None };
            let (f, grid, smem) = match gh {
                Some(g) => (&self.f.attn_tiled, nh / g, g * bk * hd * 2 + TILED_P),
                None => (&self.f.attn, nh, 0),
            };
            let gh = gh.unwrap_or(1) as i32;
            let cfg = LaunchConfig { grid_dim: (grid as u32, splits as u32, 1), block_dim: (ATTN_CH as u32, 1, 1), shared_mem_bytes: smem as u32 };
            unsafe {
                let mut call = s.launch_builder(f);
                call.arg(&q)
                    .arg(&kc)
                    .arg(&vc)
                    .arg(&nq)
                    .arg(&nhi)
                    .arg(&nkvi)
                    .arg(&hdi)
                    .arg(&cap)
                    .arg(&nk)
                    .arg(&scale)
                    .arg(&pm)
                    .arg(&pl)
                    .arg(&pacc)
                    .arg(&qpos)
                    .arg(&causal)
                    .arg(&window)
                    .arg(&kb0);
                if smem > 0 {
                    call.arg(&gh);
                }
                call.launch(cfg)?
            };
            self.tick(|| "attn".into(), false)?;
            let ns = splits as i32;
            let cfg = LaunchConfig { grid_dim: (nh as u32, bk as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(&self.f.merge).arg(&pm).arg(&pl).arg(&pacc).arg(&att).arg(&nq).arg(&nhi).arg(&hdi).arg(&ns).launch(cfg)? };
            self.tick(|| "attn_merge".into(), false)?;
            self.mul(att, &l.o, o, bk, h, nh * hd)?;
            self.conv(o, p(&l.base_attn), dynb, true, 0, hs)?;
            self.rmsnorm(hs, x, p(&l.ln2), bk)?;
            self.gemm(x, p(&l.kp_mlp), dynb, bk, 4 * groups, h, false)?;
            self.conv(x, p(&l.base_mlp), dynb, false, xc, 0)?;
            self.mul(xc, &l.gate, g, bk, im, h)?;
            self.mul(xc, &l.up, u, bk, im, h)?;
            let nn = (bk * im) as i32;
            let cfg = LaunchConfig { grid_dim: ((bk * im).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(&self.f.silu_mul).arg(&g).arg(&u).arg(&a).arg(&nn).launch(cfg)? };
            self.tick(|| "silu_mul".into(), false)?;
            self.mul(a, &l.down, o, bk, h, im)?;
            self.conv(o, p(&l.base_mlp), dynb, true, 0, hs)?;
        }
        self.rmsnorm(hs, out, p(&self.norm), bk)?;
        // Draft rows 1 ..= drafts: logits over the target's lm_head, top-k, selector walk.
        let (rows, out1) = (self.drafts, out + (h * 2) as u64);
        let (lg, tv, ti, toks) = (ptr(&self.b.logits, &s), ptr(&self.b.tv, &s), ptr(&self.b.ti, &s), ptr(&self.b.toks, &s));
        let (v, k) = (c.vocab as i32, c.top_k as i32);
        let step = if let Head::Hz(z) = &self.head { z.t } else { rows };
        for at in (0..rows).step_by(step) {
            let m = step.min(rows - at);
            let x = out1 + (at * h * 2) as u64;
            let (lg, stride) = match &self.head {
                Head::Hz(z) => {
                    let y = z.run(&s, x, m, h)?;
                    self.tick(|| "hz_rows".into(), false)?;
                    y
                }
                Head::Bf16(w) => {
                    self.gemm(x, *w, lg, m, c.vocab, h, true)?;
                    (lg, c.vocab)
                }
                Head::Own(w) => {
                    self.gemm(x, p(w), lg, m, c.vocab, h, true)?;
                    (lg, c.vocab)
                }
            };
            let (stride, tv, ti) = (stride as i64, tv + (at * c.top_k * 4) as u64, ti + (at * c.top_k * 4) as u64);
            let (pv, pi, cand) = (ptr(&self.b.pv, &s), ptr(&self.b.pi, &s), (TOPK_PARTS * c.top_k) as i32);
            let cfg = LaunchConfig { grid_dim: (m as u32, TOPK_PARTS as u32, 1), block_dim: (TOPK_THREADS, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                s.launch_builder(&self.f.topk).arg(&lg).arg(&stride).arg(&v).arg(&k).arg(&pv).arg(&pi).arg(&c.output_multiplier).arg(&c.softcap).launch(cfg)?
            };
            let cfg = LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(&self.f.topk_merge).arg(&pv).arg(&pi).arg(&cand).arg(&k).arg(&tv).arg(&ti).launch(cfg)? };
            self.tick(|| "topk".into(), false)?;
        }
        self.gemm(out1, p(&self.hproj), gp, rows, c.rank, h, false)?;
        let (pc, sc, ri, rk) = (self.pred_cb.dev, self.succ_cb.dev, rows as i32, c.rank as i32);
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { s.launch_builder(&self.f.select).arg(&tv).arg(&ti).arg(&gp).arg(&pc).arg(&sc).arg(&anchor).arg(&ri).arg(&k).arg(&rk).arg(&toks).launch(cfg)? };
        self.tick(|| "select".into(), false)?;
        let mut out = s.clone_dtoh(&self.b.toks)?;
        out.truncate(rows);
        if let Some(p) = self.prof.as_ref() {
            let mut p = p.borrow_mut();
            p.n += 1;
            if p.n % 50 == 0 {
                let n = p.n as f64;
                let tot: f64 = p.acc.iter().map(|x| x.1).sum::<f64>() / n;
                let mut v: Vec<_> = p.acc.iter().map(|(l, ms)| (l.clone(), ms / n)).collect();
                v.sort_by(|a, b| b.1.total_cmp(&a.1));
                eprintln!("draft ({}): {tot:.3} ms: {}", p.n, v.iter().map(|(l, ms)| format!("{l} {ms:.3}")).collect::<Vec<_>>().join(", "));
            }
        }
        Ok(out)
    }

    /// Layer `l`'s context keys (after k_norm and RoPE), `[kv head][position < len][head_dim]`.
    pub fn context_keys(&self, l: usize) -> Result<Vec<u16>> {
        let c = &self.cfg;
        let kc = self.s.clone_dtoh(&self.layers.get(l).context("no such draft layer")?.kc)?;
        let row = self.max_ctx * c.head_dim;
        Ok((0..c.kv_heads).flat_map(|h| kc[h * row..h * row + self.len * c.head_dim].to_vec()).collect())
    }

    /// The last `propose`'s top-k candidates per draft row: (logits, ids), `[block - 1][top_k]`.
    pub fn candidates(&self) -> Result<(Vec<f32>, Vec<u32>)> {
        Ok((self.s.clone_dtoh(&self.b.tv)?, self.s.clone_dtoh(&self.b.ti)?))
    }

    /// The last `propose`'s draft rows (after the final norm), `[block - 1][hidden]`.
    pub fn draft_hidden(&self) -> Result<Vec<f32>> {
        let v = self.s.clone_dtoh(&self.b.out)?;
        Ok(v[self.cfg.hidden..].iter().map(|&b| f32::from_bits((b as u32) << 16)).collect())
    }
}
