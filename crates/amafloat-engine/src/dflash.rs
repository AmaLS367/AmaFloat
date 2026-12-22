//! DFlash 2 draft models (block-diffusion drafters for speculative decoding; reference:
//! z-lab/dflash `DFlash2DraftModel`, vendored as scripts/dflash2/ref_model.py).
//!
//! The drafter reads the target's residual stream after a few of its layers
//! (`target_layer_ids`, captured by the target's megakernel), keeps a KV cache of that
//! context, and drafts `block_size - 1` tokens per cycle in one pass over a block of
//! [last token, mask x (block - 1)]: per layer a grouped dynamic conv around attention and
//! the MLP, then the target's lm_head, top-k candidates and a greedy walk of the candidate
//! selector (pairwise predecessor / successor codebooks). GEMMs run on cuBLAS (BF16 in,
//! FP32 accumulate, BF16 out); the rest in kernels/dflash.cu. Weights are BF16 in VRAM.
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};

use crate::fast::load_ptx;
use crate::loader::RawTensor;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/dflash.ptx"));
/// kernels/dflash.cu: most block rows (DF_B), keys per attention split (DF_CH), largest
/// head_dim (DF_HD), largest top-k (DF_TOPK), df_topk threads (DF_TKT).
const MAX_BLOCK: usize = 16;
const ATTN_CH: usize = 256;
const MAX_HD: usize = 256;
const MAX_TOPK: usize = 32;
const TOPK_THREADS: u32 = 128;
/// df_gemv: most rows (DF_GR) and outputs per warp (DF_GN).
const GEMV_ROWS: usize = 8;
const GEMV_OUTS: usize = 4;
/// Context rows projected per append pass.
const APPEND_ROWS: usize = 256;

/// A DFlash 2 drafter's `config.json` (`dflash_config` entries first, then the top level).
#[derive(Clone, Debug)]
pub struct DflashConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    pub block: usize,
    pub mask_token: u32,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: usize,
    pub rank: usize,
    pub top_k: usize,
    pub conv_k: usize,
    pub conv_group: usize,
    pub rope_theta: f64,
    pub eps: f32,
    /// Block tokens see only earlier positions (`is_causal`; default: sliding_attention layers).
    pub causal: bool,
    /// Sliding attention window in positions (0: the whole context).
    pub window: usize,
    pub output_multiplier: f32,
    /// `final_logit_softcapping` (0: none).
    pub softcap: f32,
}

impl DflashConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
        let dc = &v["dflash_config"];
        let get = |k: &str| if dc[k].is_null() { &v[k] } else { &dc[k] };
        let us = |k: &str| get(k).as_u64().map(|x| x as usize).with_context(|| format!("{}: no {k}", path.display()));
        ensure!(
            v["architectures"].as_array().is_some_and(|a| a.iter().any(|x| x == "DFlash2DraftModel")),
            "{}: not a DFlash 2 draft model (architectures)",
            path.display()
        );
        let hidden = us("hidden_size")?;
        let heads = us("num_attention_heads")?;
        let rope_theta = get("rope_theta").as_f64().or_else(|| v["rope_parameters"]["rope_theta"].as_f64()).context("no rope_theta")?;
        if let Some(t) = v["rope_parameters"]["rope_type"].as_str() {
            ensure!(t == "default", "rope_type {t}: only default RoPE");
        }
        let mut sliding = false;
        if let Some(lt) = v["layer_types"].as_array() {
            sliding = lt.iter().all(|t| t == "sliding_attention");
            ensure!(sliding || lt.iter().all(|t| t == "full_attention"), "drafter layers must be all full_attention or all sliding_attention");
        }
        let window = if sliding { us("sliding_window")? } else { 0 };
        let causal = v["is_causal"].as_bool().unwrap_or(sliding);
        if let Some(x) = get("input_embedding_scale").as_f64() {
            ensure!(x == 1.0, "input_embedding_scale = {x}: not supported");
        }
        let target_layer_ids: Vec<usize> = get("target_layer_ids")
            .as_array()
            .context("no target_layer_ids")?
            .iter()
            .map(|x| x.as_u64().map(|x| x as usize).context("target_layer_ids: integers"))
            .collect::<Result<_>>()?;
        // null in some conversions: then only the captured layers bound the target.
        let num_target_layers = us("num_target_layers").unwrap_or_else(|_| target_layer_ids.iter().max().map_or(0, |m| m + 1));
        let c = DflashConfig {
            hidden,
            layers: us("num_hidden_layers")?,
            heads,
            kv_heads: us("num_key_value_heads")?,
            head_dim: get("head_dim").as_u64().map_or(hidden / heads, |x| x as usize),
            inter: us("intermediate_size")?,
            vocab: get("draft_vocab_size").as_u64().map_or_else(|| us("vocab_size"), |x| Ok(x as usize))?,
            block: us("block_size")?,
            mask_token: us("mask_token_id")? as u32,
            target_layer_ids,
            num_target_layers,
            rank: us("selector_rank")?,
            top_k: us("selector_top_k")?,
            conv_k: us("conv_kernel_size")?,
            conv_group: us("conv_group_size")?,
            rope_theta,
            eps: get("rms_norm_eps").as_f64().unwrap_or(1e-6) as f32,
            causal,
            window,
            output_multiplier: get("output_multiplier").as_f64().unwrap_or(1.0) as f32,
            softcap: get("final_logit_softcapping").as_f64().unwrap_or(0.0) as f32,
        };
        ensure!(c.conv_k == 2, "conv_kernel_size {}: only 2", c.conv_k);
        ensure!(c.top_k >= 1 && c.top_k <= MAX_TOPK, "selector_top_k {}: 1..={MAX_TOPK}", c.top_k);
        ensure!(c.block >= 2 && c.block <= MAX_BLOCK, "block_size {}: 2..={MAX_BLOCK}", c.block);
        ensure!(c.head_dim <= MAX_HD && c.head_dim.is_multiple_of(2), "head_dim {}", c.head_dim);
        ensure!(
            c.kv_heads > 0 && c.heads.is_multiple_of(c.kv_heads) && c.conv_group > 0 && c.hidden.is_multiple_of(c.conv_group),
            "heads / kv heads / conv groups"
        );
        ensure!(!c.target_layer_ids.is_empty(), "empty target_layer_ids");
        Ok(c)
    }
}

struct Layer {
    ln1: CudaSlice<u16>,
    ln2: CudaSlice<u16>,
    q: CudaSlice<u16>,
    k: CudaSlice<u16>,
    v: CudaSlice<u16>,
    o: CudaSlice<u16>,
    qn: CudaSlice<u16>,
    kn: CudaSlice<u16>,
    gate: CudaSlice<u16>,
    up: CudaSlice<u16>,
    down: CudaSlice<u16>,
    kp_attn: CudaSlice<u16>,
    kp_mlp: CudaSlice<u16>,
    base_attn: CudaSlice<u16>,
    base_mlp: CudaSlice<u16>,
    kc: CudaSlice<u16>,
    vc: CudaSlice<u16>,
}

struct Kernels {
    rmsnorm: CudaFunction,
    gather: CudaFunction,
    conv: CudaFunction,
    norm_rope: CudaFunction,
    silu_mul: CudaFunction,
    attn: CudaFunction,
    merge: CudaFunction,
    topk: CudaFunction,
    select: CudaFunction,
    gemv: CudaFunction,
}

/// Scratch of one block pass and of a context append pass.
struct Bufs {
    ids: CudaSlice<u32>,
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
    f: Kernels,
    layers: Vec<Layer>,
    fc: CudaSlice<u16>,
    hidden_norm: CudaSlice<u16>,
    norm: CudaSlice<u16>,
    hproj: CudaSlice<u16>,
    pred_cb: CudaSlice<u16>,
    succ_cb: CudaSlice<u16>,
    embed: CudaSlice<u16>,
    head: CudaSlice<u16>,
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

impl Dflash {
    /// `w`: the drafter's tensors (checkpoint names); `embed`, `head`: the target's input
    /// embedding and lm_head, BF16 `[vocab][hidden]`. `max_ctx`: context positions (the
    /// target's KV cache length).
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        cfg: DflashConfig,
        w: &HashMap<String, RawTensor>,
        embed: &[u16],
        head: &[u16],
        max_ctx: usize,
    ) -> Result<Self> {
        let c = &cfg;
        let (h, hd, nh, nkv, im) = (c.hidden, c.head_dim, c.heads, c.kv_heads, c.inter);
        let groups = h / c.conv_group;
        let nf = c.target_layer_ids.len();
        let up = |name: &str, n: usize| -> Result<CudaSlice<u16>> {
            let t = w.get(name).with_context(|| format!("draft model: no {name}"))?;
            let v = t.bf16().with_context(|| name.to_string())?;
            ensure!(v.len() == n, "draft model: {name} has {} values, expected {n}", v.len());
            Ok(s.clone_htod(&v)?)
        };
        ensure!(embed.len() == c.vocab * h, "target embedding: {} values, expected {} x {h}", embed.len(), c.vocab);
        ensure!(head.len() == c.vocab * h, "target lm_head: {} values, expected {} x {h}", head.len(), c.vocab);
        let kv_len = nkv * max_ctx * hd;
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let p = format!("layers.{l}");
            layers.push(Layer {
                ln1: up(&format!("{p}.input_layernorm.weight"), h)?,
                ln2: up(&format!("{p}.post_attention_layernorm.weight"), h)?,
                q: up(&format!("{p}.self_attn.q_proj.weight"), nh * hd * h)?,
                k: up(&format!("{p}.self_attn.k_proj.weight"), nkv * hd * h)?,
                v: up(&format!("{p}.self_attn.v_proj.weight"), nkv * hd * h)?,
                o: up(&format!("{p}.self_attn.o_proj.weight"), h * nh * hd)?,
                qn: up(&format!("{p}.self_attn.q_norm.weight"), hd)?,
                kn: up(&format!("{p}.self_attn.k_norm.weight"), hd)?,
                gate: up(&format!("{p}.mlp.gate_proj.weight"), im * h)?,
                up: up(&format!("{p}.mlp.up_proj.weight"), im * h)?,
                down: up(&format!("{p}.mlp.down_proj.weight"), h * im)?,
                kp_attn: up(&format!("{p}.attention_conv.kernel_projection.weight"), 4 * groups * h)?,
                kp_mlp: up(&format!("{p}.mlp_conv.kernel_projection.weight"), 4 * groups * h)?,
                base_attn: up(&format!("{p}.attention_conv.base_kernel"), 4 * h)?,
                base_mlp: up(&format!("{p}.mlp_conv.base_kernel"), 4 * h)?,
                kc: s.alloc_zeros(kv_len)?,
                vc: s.alloc_zeros(kv_len)?,
            });
        }
        let cb = |name: &str| up(name, c.vocab * c.rank).or_else(|_| up(&format!("{name}.weight"), c.vocab * c.rank));
        let m = load_ptx(ctx, PTX)?;
        let f = Kernels {
            rmsnorm: m.load_function("df_rmsnorm")?,
            gather: m.load_function("df_gather")?,
            conv: m.load_function("df_conv")?,
            norm_rope: m.load_function("df_head_norm_rope")?,
            silu_mul: m.load_function("df_silu_mul")?,
            attn: m.load_function("df_attn")?,
            merge: m.load_function("df_attn_merge")?,
            topk: m.load_function("df_topk")?,
            select: m.load_function("df_select")?,
            gemv: m.load_function("df_gemv")?,
        };
        // transformers' default RoPE: inv_freq = 1 / theta^(2i / hd), in f32.
        let inv: Vec<f32> = (0..hd / 2).map(|i| 1.0 / (c.rope_theta as f32).powf((2 * i) as f32 / hd as f32)).collect();
        let bk = c.block;
        let splits = (max_ctx + bk).div_ceil(ATTN_CH);
        let b = Bufs {
            ids: s.alloc_zeros(bk)?,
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
            logits: s.alloc_zeros((bk - 1) * c.vocab)?,
            tv: s.alloc_zeros((bk - 1) * c.top_k)?,
            ti: s.alloc_zeros((bk - 1) * c.top_k)?,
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
        Ok(Dflash {
            fc: up("fc.weight", h * nf * h)?,
            hidden_norm: up("hidden_norm.weight", h)?,
            norm: up("norm.weight", h)?,
            hproj: up("candidate_selector.hidden_projection.weight", c.rank * h)?,
            pred_cb: cb("candidate_selector.predecessor_codebook")?,
            succ_cb: cb("candidate_selector.successor_codebook")?,
            embed: s.clone_htod(embed)?,
            head: s.clone_htod(head)?,
            inv_freq: s.clone_htod(&inv)?,
            blas: CudaBlas::new(s.clone())?,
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

    /// The target this drafter can run on: its hidden size, vocabulary and unrolled layer count.
    pub fn check_target(&self, hidden: usize, vocab: usize, unrolled_layers: usize) -> Result<()> {
        let c = &self.cfg;
        ensure!(hidden == c.hidden, "draft model hidden size {} != target hidden size {hidden}", c.hidden);
        ensure!(vocab == c.vocab, "draft model vocab {} != target vocab {vocab}", c.vocab);
        if let Some(&m) = c.target_layer_ids.iter().max()
            && m >= unrolled_layers
        {
            bail!("draft model target layer {m} >= the target's {unrolled_layers} layers");
        }
        Ok(())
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

    /// Draft `block_size - 1` tokens after `anchor`, the token at position `pos` (= the
    /// context length: the anchor itself is not in the context yet).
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
        let mut ids = vec![c.mask_token; bk];
        ids[0] = anchor;
        s.memcpy_htod(&ids, &mut self.b.ids)?;
        if let Some(p) = self.prof.as_ref() {
            p.borrow_mut().pre = "";
        }
        self.tick(String::new, true)?;
        let idp = ptr(&self.b.ids, &s);
        let (n, emb) = (h as i32, p(&self.embed));
        let cfg = LaunchConfig { grid_dim: (bk as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { s.launch_builder(&self.f.gather).arg(&emb).arg(&idp).arg(&hs).arg(&n).launch(cfg)? };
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
            self.gemm(xc, p(&l.q), q, bk, nh * hd, h, false)?;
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
            let cfg = LaunchConfig { grid_dim: (nh as u32, splits as u32, 1), block_dim: (ATTN_CH as u32, 1, 1), shared_mem_bytes: 0 };
            unsafe {
                s.launch_builder(&self.f.attn)
                    .arg(&q)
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
                    .arg(&kb0)
                    .launch(cfg)?
            };
            self.tick(|| "attn".into(), false)?;
            let ns = splits as i32;
            let cfg = LaunchConfig { grid_dim: (nh as u32, bk as u32, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(&self.f.merge).arg(&pm).arg(&pl).arg(&pacc).arg(&att).arg(&nq).arg(&nhi).arg(&hdi).arg(&ns).launch(cfg)? };
            self.tick(|| "attn_merge".into(), false)?;
            self.gemm(att, p(&l.o), o, bk, h, nh * hd, false)?;
            self.conv(o, p(&l.base_attn), dynb, true, 0, hs)?;
            self.rmsnorm(hs, x, p(&l.ln2), bk)?;
            self.gemm(x, p(&l.kp_mlp), dynb, bk, 4 * groups, h, false)?;
            self.conv(x, p(&l.base_mlp), dynb, false, xc, 0)?;
            self.gemm(xc, p(&l.gate), g, bk, im, h, false)?;
            self.gemm(xc, p(&l.up), u, bk, im, h, false)?;
            let nn = (bk * im) as i32;
            let cfg = LaunchConfig { grid_dim: ((bk * im).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            unsafe { s.launch_builder(&self.f.silu_mul).arg(&g).arg(&u).arg(&a).arg(&nn).launch(cfg)? };
            self.tick(|| "silu_mul".into(), false)?;
            self.gemm(a, p(&l.down), o, bk, h, im, false)?;
            self.conv(o, p(&l.base_mlp), dynb, true, 0, hs)?;
        }
        self.rmsnorm(hs, out, p(&self.norm), bk)?;
        // Draft rows 1 .. block: logits over the target's lm_head, top-k, selector walk.
        let (rows, out1) = (bk - 1, out + (h * 2) as u64);
        let (lg, tv, ti, toks) = (ptr(&self.b.logits, &s), ptr(&self.b.tv, &s), ptr(&self.b.ti, &s), ptr(&self.b.toks, &s));
        self.gemm(out1, p(&self.head), lg, rows, c.vocab, h, true)?;
        let (v, k) = (c.vocab as i32, c.top_k as i32);
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (TOPK_THREADS, 1, 1), shared_mem_bytes: 0 };
        unsafe { s.launch_builder(&self.f.topk).arg(&lg).arg(&v).arg(&k).arg(&tv).arg(&ti).arg(&c.output_multiplier).arg(&c.softcap).launch(cfg)? };
        self.tick(|| "topk".into(), false)?;
        self.gemm(out1, p(&self.hproj), gp, rows, c.rank, h, false)?;
        let (pc, sc, ri, rk) = (p(&self.pred_cb), p(&self.succ_cb), rows as i32, c.rank as i32);
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { s.launch_builder(&self.f.select).arg(&tv).arg(&ti).arg(&gp).arg(&pc).arg(&sc).arg(&anchor).arg(&ri).arg(&k).arg(&rk).arg(&toks).launch(cfg)? };
        self.tick(|| "select".into(), false)?;
        let out = s.clone_dtoh(&self.b.toks)?;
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
