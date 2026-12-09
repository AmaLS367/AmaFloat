//! Hand-written CUDA decode runtime (batch 1) for Qwen3.5 and Llama-like models.
//!
//! Llama-like models (`crate::llama`) run only in the persistent megakernel.
//!
//! Every buffer is preallocated and the whole token step (embedding -> 24 layers
//! -> lm_head -> argmax -> pos += 1) is captured once into a CUDA graph. The step
//! reads the token and position from device memory, so consecutive steps chain on
//! the GPU without host work in between.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags_enum, CUstreamCaptureMode};
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, DevicePtr, CudaGraph, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::Arch;
use crate::llama::{Family, LayerKind};
use cudarc::driver::sys as cu;
use crate::loader::RawTensor;

/// Compute capability the embedded PTX targets (build.rs); the driver JITs it for newer GPUs.
pub(crate) const PTX_ARCH: &str = env!("AMAF_PTX_ARCH");

/// The GPU must be at least the PTX target (sm_75 with CUDA 13, sm_70 with CUDA 12).
pub(crate) fn check_device(ctx: &CudaContext) -> Result<()> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let cap = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? * 10
        + ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let need: i32 = PTX_ARCH.parse()?;
    let name = ctx.name().unwrap_or_default();
    ensure!(
        cap >= need,
        "{name} is sm_{cap}, this build needs sm_{need}+{}",
        if need > 70 && cap >= 70 { " (sm_70 works with a CUDA 12 toolkit)" } else { "" }
    );
    Ok(())
}

/// Load PTX; a driver older than the toolkit cannot JIT its PTX version: say so.
pub(crate) fn load_ptx(ctx: &Arc<CudaContext>, src: &str) -> Result<Arc<cudarc::driver::CudaModule>> {
    ctx.load_module(Ptx::from_src(src)).map_err(|e| {
        let e = anyhow::Error::from(e);
        if format!("{e:?}").contains("UNSUPPORTED_PTX_VERSION") {
            e.context("the NVIDIA driver is older than the CUDA toolkit that built the kernels: update the driver or build with the toolkit the driver supports (nvidia-smi shows its CUDA version)")
        } else {
            e
        }
    })
}

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/decode.ptx"));
const HG_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/hgemv.ptx"));
const MEGA_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega.ptx"));
const MEGA_HZ_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_hz.ptx"));
/// Huffman megakernel for GEMVs with K % 256 != 0 (slower general loop, own build).
const MEGA_HZ_ANYK_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_hz_anyk.ptx"));
/// Builds for sandwich-norm models (LFM3): their GEMV variants and the conv op.
const MEGA_SW_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_sw.ptx"));
const MEGA_HZ_SW_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_hz_sw.ptx"));
const MEGA_HZ_ANYK_SW_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_hz_anyk_sw.ptx"));
/// SwiGLU MLP input staged as packed bf16, for intermediate sizes above `PK_IP` (f32 > 48 KB).
const MEGA_HZ_PK_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_hz_pk.ptx"));
const MEGA_HZ_ANYK_PK_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_hz_anyk_pk.ptx"));
pub(crate) const MEGA_Q4_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_q4.ptx"));
pub(crate) const MEGA_HZ_Q4_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_hz_q4.ptx"));
const MEGA_SP_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_sp.ptx"));
const MEGA_SW_SP_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_sw_sp.ptx"));
const PK_IP: usize = 12288;
/// Huffman-coded matrices: rows per group (HR in mega.cu) and code length limit.
pub(crate) const HZ_ROWS: usize = 4;
pub(crate) const HZ_LB: u32 = 8;
/// Group offsets of the embedding for random row access: HZ_EVERY in mega.cu.
pub(crate) const HZ_EVERY: usize = 4;
const BLOCK: u32 = 256;
const ROWS_PER_BLOCK: u32 = BLOCK / 32 * 2;
const ARGMAX_PARTS: u32 = 256;
/// Must match MAXT in decode.cu (Qwen3.5 per-op path).
pub const MAX_CONTEXT: usize = 8192;
/// Default KV cache length of Llama-like models.
pub const DEFAULT_CONTEXT: usize = 4096;

/// Model dimensions the kernels need. `hp`, `ip`, `qp`: GEMV input lengths (no padding:
/// the Huffman layout takes any K % 8 == 0, K >= 256).
#[derive(Clone, Debug)]
struct Dims {
    llama: bool,
    hidden: usize,
    hp: usize,
    inter: usize,
    ip: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    /// nh * hd, padded.
    qp: usize,
    /// Rotary dims (Qwen3.5: partial).
    rd: usize,
    eps: f32,
    vocab: usize,
    /// Qwen3.5 DeltaNet value and key heads (each key head serves nvh / nkh value heads).
    nvh: usize,
    nkh: usize,
    /// KV cache length.
    ctx: usize,
    /// Llama-like with K % 256 != 0: GEMV inputs zero-padded to multiples of 256 (hp, ip,
    /// qp under --hz) instead of the native layout; without --hz, GEMVs then skip the lane
    /// rotation (op.i2) so that both builds still sum in the same order.
    kpad: bool,
    /// Sandwich norms (LFM3): every block output is normed before the residual add.
    sandwich: bool,
    /// RMSNorms round once: bf16(x * inv * w) (else `transformers`: bf16(bf16(x * inv) * w)).
    norm_once: bool,
    /// Hidden-size RMSNorms over this many equal groups (K2 Horizon; else 1).
    norm_groups: usize,
    /// LFM3 short convolution width.
    conv_width: usize,
}

struct Kernels {
    gemv_norm: CudaFunction,
    gemv_norm_f32: CudaFunction,
    gemv_res: CudaFunction,
    gemv_swiglu_res: CudaFunction,
    embed: CudaFunction,
    delta_mix: CudaFunction,
    attn_qk: CudaFunction,
    attn_decode: CudaFunction,
    argmax_partial: CudaFunction,
    argmax_final: CudaFunction,
    // 8-bit (plain + dynamic-LB Huffman) kernels from hgemv.cu
    hgemv8_lb8: CudaFunction,
    hgemv8_lb12: CudaFunction,
    pgemv8: CudaFunction,
    rms_norm_bf16: CudaFunction,
    swiglu_bf16: CudaFunction,
    embed_u8: CudaFunction,
    embed_hz8: CudaFunction,
}

/// A weight matrix in VRAM: BF16, Huffman BF16 (megakernel), plain 8-bit, or Huffman 8-bit.
enum Mat {
    Bf(CudaSlice<u16>),
    Hz(HzMat),
    U8(U8Mat),
    Hz8(Hz8Mat),
}

/// Device copy of an `HgemvLayout`; `desc` is `struct HMat` of mega.cu.
struct HzMat {
    _stream: CudaSlice<u32>,
    _off: CudaSlice<u32>,
    _lo: CudaSlice<u8>,
    _lut: CudaSlice<u16>,
    _goff: Option<CudaSlice<u16>>,
    desc: CudaSlice<u64>,
    bytes: usize,
}

/// Plain 8-bit matrix in VRAM (`FP8 E4M3` / `FP8 E5M2` / `INT8` / `UINT8`) with per-row scales.
struct U8Mat {
    data: CudaSlice<u8>,
    val_lut: CudaSlice<f32>,
    scale: CudaSlice<f32>,
    slices: i32,
    bytes: usize,
}

/// Compressed 8-bit matrix in VRAM (`Hgemv8Layout`, dynamic `lb = 8` or `12`).
struct Hz8Mat {
    stream: CudaSlice<u32>,
    off: CudaSlice<u32>,
    lut: CudaSlice<u16>,
    val_lut: CudaSlice<f32>,
    scale: CudaSlice<f32>,
    goff: Option<CudaSlice<u16>>,
    slices: i32,
    lb: u32,
    bytes: usize,
}

impl Mat {
    fn bf(&self) -> Result<&CudaSlice<u16>> {
        match self {
            Mat::Bf(w) => Ok(w),
            Mat::Hz(_) => anyhow::bail!("compressed BF16 weights run only in the megakernel"),
            Mat::U8(_) | Mat::Hz8(_) => anyhow::bail!("8-bit matrix cannot be used as BF16"),
        }
    }

    fn is_u8(&self) -> bool {
        matches!(self, Mat::U8(_) | Mat::Hz8(_))
    }

    /// Kernel argument: the BF16 data, or the HMat descriptor.
    fn ptr(&self, s: &CudaStream) -> u64 {
        match self {
            Mat::Bf(w) => w.device_ptr(s).0,
            Mat::Hz(h) => h.desc.device_ptr(s).0,
            Mat::U8(u) => u.data.device_ptr(s).0,
            Mat::Hz8(h) => h.stream.device_ptr(s).0,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Mat::Bf(w) => w.len() * 2,
            Mat::Hz(h) => h.bytes,
            Mat::U8(u) => u.bytes,
            Mat::Hz8(h) => h.bytes,
        }
    }
}

struct DeltaLayer {
    w_in: Mat, // [qkv | z | b | a] x hidden
    w_out: Mat,
    conv_w: CudaSlice<f32>,
    neg_a: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    norm_w: CudaSlice<f32>,
    conv_state: CudaSlice<f32>,
    /// Megakernel conv state: ring of 4 slots per channel, slot = pos % 4.
    ring: CudaSlice<f32>,
    state: CudaSlice<f32>,
    n_in: i32,
}

/// Llama-like attention: proj = [q | k | v (| gate: nh, LFM3)] (+ bias), optional per-head
/// q/k RMSNorm.
struct StdAttnLayer {
    w_in: Mat,
    w_out: Mat,
    bias: Option<CudaSlice<f32>>,
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
    kc: CudaSlice<u16>,
    vc: CudaSlice<u16>,
    n_in: i32,
    /// Attention window (0: none) and RoPE table (`FastModel::ropes`).
    window: usize,
    rope: usize,
    /// Per-head sigmoid output gate (rows after v in w_in).
    gate: bool,
    /// head_dim of this layer (Gemma 4: global layers differ).
    hd: usize,
    /// Gemma 4: KV of this earlier layer (w_in = q only; kc / vc unused).
    donor: Option<usize>,
}

/// Gemma 4 per-layer input block: x += post_norm(proj(gelu(gate(x)) * input)), x *= scalar.
struct PleLayer {
    gate: Mat,
    proj: Mat,
    norm: CudaSlice<f32>,
    scalar: f32,
}

/// Gemma 4 model-level state.
struct GemmaState {
    /// per_layer_model_projection [layers * ple_dim, hidden].
    proj: Mat,
    norm: CudaSlice<f32>,
    /// embed_tokens_per_layer, pinned host memory mapped for the device.
    table: Pinned,
    /// projection output; per layer [gate out | per-layer input] (2 x ple_dim).
    raw: CudaSlice<u16>,
    buf: CudaSlice<u16>,
    embed_scale: f32,
    softcap: f32,
}

/// Page-locked host buffer, mapped into the device address space.
pub(crate) struct Pinned {
    host: *mut std::ffi::c_void,
    pub(crate) dev: u64,
}

impl Pinned {
    /// A copy of `b`.
    pub(crate) fn from_bytes(b: &[u8]) -> Result<Self> {
        let mut host = std::ptr::null_mut();
        // SAFETY: plain driver calls; the context is current (bound by the caller).
        unsafe { cu::cuMemHostAlloc(&mut host, b.len().max(1), cu::CU_MEMHOSTALLOC_DEVICEMAP).result()? };
        let mut me = Self { host, dev: 0 };
        // SAFETY: host points to b.len() writable bytes we own.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), host as *mut u8, b.len()) };
        let mut dev = 0;
        // SAFETY: host was allocated with DEVICEMAP.
        unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dev, host, 0).result()? };
        me.dev = dev;
        Ok(me)
    }

    /// The host bytes.
    pub(crate) fn bytes_mut(&mut self, len: usize) -> &mut [u8] {
        // SAFETY: the caller passes the allocation's length.
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut u8, len) }
    }

    /// A tensor's `len` bytes (read straight from its file when lazily loaded).
    fn from_tensor(t: &RawTensor, len: usize) -> Result<Self> {
        let mut host = std::ptr::null_mut();
        // SAFETY: plain driver calls; the context is current (bound by the caller).
        unsafe {
            cu::cuMemHostAlloc(&mut host, len, cu::CU_MEMHOSTALLOC_DEVICEMAP).result()?;
        }
        let mut me = Self { host, dev: 0 };  // frees the buffer on early return
        // SAFETY: host points to len writable bytes we own.
        let dst = unsafe { std::slice::from_raw_parts_mut(host as *mut u8, len) };
        t.read_into(dst)?;
        let mut dev = 0;
        // SAFETY: host was allocated with DEVICEMAP.
        unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dev, host, 0).result()? };
        me.dev = dev;
        Ok(me)
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: allocated by cuMemHostAlloc, freed once.
        unsafe {
            let _ = cu::cuMemFreeHost(self.host);
        }
    }
}

/// LFM3 gated short convolution: proj = [B | C | x] = w_in h.
struct ConvLayer {
    w_in: Mat,
    w_out: Mat,
    /// f32 [hidden][8]: taps, the last one the current token.
    conv_w: CudaSlice<f32>,
    /// f32 [hidden][8]: B * x of the last 8 positions, slot = pos % 8.
    ring: CudaSlice<f32>,
    n_in: i32,
}

struct AttnLayer {
    w_in: Mat, // [q+gate | k | v] x hidden
    w_out: Mat,
    q_w1: CudaSlice<f32>,
    k_w1: CudaSlice<f32>,
    kc: CudaSlice<u16>,
    vc: CudaSlice<u16>,
    n_in: i32,
}

enum Mixer {
    Delta(DeltaLayer),
    Attn(AttnLayer),
    Std(StdAttnLayer),
    Conv(ConvLayer),
}

impl Mixer {
    fn mats(&self) -> (&Mat, &Mat, i32) {
        match self {
            Mixer::Delta(d) => (&d.w_in, &d.w_out, d.n_in),
            Mixer::Attn(a) => (&a.w_in, &a.w_out, a.n_in),
            Mixer::Std(a) => (&a.w_in, &a.w_out, a.n_in),
            Mixer::Conv(c) => (&c.w_in, &c.w_out, c.n_in),
        }
    }
}

struct Layer {
    mixer: Mixer,
    ln1: CudaSlice<f32>,
    ln2: CudaSlice<f32>,
    /// Sandwich norms of the mixer's and the MLP's outputs.
    post1: Option<CudaSlice<f32>>,
    post2: Option<CudaSlice<f32>>,
    w_gate_up: Mat,
    w_down: Mat,
    /// MLP width (Gemma 4: double-wide in KV-shared layers).
    inter: usize,
    ple: Option<PleLayer>,
}

pub struct FastModel {
    d: Dims,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    k: Kernels,
    layers: Vec<Layer>,
    embed: Mat,
    lm_head: Option<Mat>,
    /// GEMV weights (and the embedding) are Huffman-coded: megakernel only.
    hz: bool,
    final_norm: CudaSlice<f32>,
    inv_freq: CudaSlice<f32>,
    /// Llama-like: RoPE tables of the attention layers.
    ropes: Vec<CudaSlice<f32>>,
    // activations
    h: CudaSlice<u16>,
    /// Sandwich norms: the residual alternates between h and h2.
    h2: CudaSlice<u16>,
    proj: CudaSlice<u16>,
    act: CudaSlice<u16>,
    tmp: CudaSlice<u16>,
    qbuf: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    pv: CudaSlice<f32>,
    pi: CudaSlice<i32>,
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    graph: Option<CudaGraph>,
    mega: Option<Mega>,
    gemma: Option<GemmaState>,
    host_pos: usize,
    sms: u32,
    /// Warps the slice counts are sized for, and the split-K factor (0: off).
    nw: usize,
    split: usize,
}

/// Op table entry, layout shared with `struct Op` in mega.cu.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Op {
    pub(crate) ty: i32,
    pub(crate) in_mode: i32,
    pub(crate) out_mode: i32,
    pub(crate) n: i32,
    pub(crate) k: i32,
    pub(crate) i0: i32,
    pub(crate) i1: i32,
    pub(crate) i2: i32,
    pub(crate) f0: f32,
    pub(crate) f1: f32,
    pub(crate) w: u64,
    pub(crate) x: u64,
    pub(crate) y: u64,
    pub(crate) p: [u64; 7],
    pub(crate) i3: i32,
    pub(crate) i4: i32,
    /// IN_SANDWICH: residual in, residual out, post-norm weight.
    pub(crate) s: [u64; 3],
    /// GEMV split-K slices (0 = off) and the partial-sum buffer (see `split_slices`).
    pub(crate) sp: i32,
    pub(crate) sp_pad: i32,
    pub(crate) part: u64,
}

/// mega.cu SPLIT_GMAX / SPLIT_CMAX: row groups and slices per group of a split-K GEMV.
const SPLIT_GMAX: usize = 4096;
const SPLIT_CMAX: usize = 64;

/// Split-K for a GEMV with fewer row groups than warps (wide GPUs: H100 has 2112 warps,
/// a 4096-row matrix 1024 groups, half the warps idle): `factor * warps` equal slices of
/// its 256-wide column blocks, so every warp gets work; 0 = whole row groups per slice.
/// Used when whole groups would leave more than AMAF_HZ_SPLIT_TOL % (default 10) of the
/// warps idle. With more groups than warps it does not pay (RTX 3050: Qwen3.5 -5 %): the
/// SMs stay busy, only some warps get one group more. The same choice in the BF16 and
/// Huffman runs keeps their sums identical. `factor` 0 disables (AMAF_HZ_SPLIT).
fn split_slices(n: usize, k: usize, warps: usize, factor: usize) -> usize {
    if factor == 0 || k % 256 != 0 || n % HZ_ROWS != 0 {
        return 0;
    }
    let (g, nu) = (n / HZ_ROWS, k / 256);
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (tol, minv) = (env("AMAF_HZ_SPLIT_TOL", 10), env("AMAF_HZ_SPLIT_MINV", 2));
    if g >= warps || warps * 100 <= g * (100 + tol) || g > SPLIT_GMAX || nu + 1 > SPLIT_CMAX {
        return 0;
    }
    (warps * factor).min(g * nu / minv).max(g)
}

pub(crate) const OP_GEMV: i32 = 0;
pub(crate) const OP_DELTA: i32 = 1;
const OP_ATTN: i32 = 2;
const OP_ATTN_STD: i32 = 3;
const OP_CONV: i32 = 4;
const OP_ATTN_G: i32 = 6;
const OP_PLE: i32 = 7;
pub(crate) const IN_PLAIN: i32 = 0;
const IN_RMS: i32 = 1;
const IN_SWIGLU: i32 = 2;
pub(crate) const IN_GATED: i32 = 3;
const IN_EMBED: i32 = 4;
const IN_SANDWICH: i32 = 5;
const IN_GEGLU: i32 = 6;
pub(crate) const OUT_BF16: i32 = 0;
const OUT_RES: i32 = 1;
pub(crate) const OUT_LOGITS: i32 = 2;

struct Mega {
    func: CudaFunction,
    ops: CudaSlice<u8>,
    nops: i32,
    grid: u32,
    smem: u32,
    bar: CudaSlice<u64>,
    bar_base: u64,
    _pv: CudaSlice<f32>,
    _pi: CudaSlice<i32>,
    _done: CudaSlice<u32>,
    times: CudaSlice<u64>,
    /// Per op: row-pair counter of the GEMV work queue (reset by the kernel).
    cnts: CudaSlice<u32>,
    timing: bool,
    /// Per op: a label for profiling.
    labels: Vec<&'static str>,
}

fn grid(n: i32, sms: u32) -> LaunchConfig {
    let blocks = (n as u32).div_ceil(ROWS_PER_BLOCK).min(sms * 64);
    LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

impl FastModel {
    /// With `hz`, matrices are Huffman-coded at load time (`HgemvLayout`, slices of
    /// about `AMAF_HZ_GPS` row groups, default 16) and only the megakernel runs.
    /// `ctx`: KV cache length of Llama-like models (default `DEFAULT_CONTEXT`).
    pub fn new(arch: &Arch, hz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let mut d = match arch {
            Arch::Qwen4(_) => anyhow::bail!("qwen4 runs in fast_q4::Q4Fast"),
            Arch::Qwen35 { cfg, .. } => {
                ensure!(cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "delta kernel assumes 128-dim heads");
                ensure!(cfg.linear_num_value_heads % cfg.linear_num_key_heads == 0, "value heads not a multiple of key heads");
                ensure!(cfg.head_dim <= 256 && cfg.linear_conv_kernel_dim == 4, "unsupported attention/conv shape");
                let qd = cfg.num_attention_heads * cfg.head_dim;
                Dims {
                    llama: false,
                    hidden: cfg.hidden_size,
                    hp: cfg.hidden_size,
                    inter: cfg.intermediate_size,
                    ip: cfg.intermediate_size,
                    nh: cfg.num_attention_heads,
                    nkv: cfg.num_key_value_heads,
                    hd: cfg.head_dim,
                    qp: qd,
                    rd: (cfg.head_dim as f64 * cfg.rope_parameters.partial_rotary_factor) as usize,
                    eps: cfg.rms_norm_eps as f32,
                    vocab: cfg.vocab_size,
                    nvh: cfg.linear_num_value_heads,
                    nkh: cfg.linear_num_key_heads,
                    ctx: MAX_CONTEXT,
                    kpad: false,
                    sandwich: false,
                    norm_once: true,
                    norm_groups: 1,
                    conv_width: 0,
                }
            }
            Arch::Llama(c) => {
                let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
                ensure!(matches!(hd, 64 | 128 | 256), "attention needs head_dim 64, 128 or 256 (got {hd})");
                // Gemma 4: widest layer (global head_dim, double-wide MLP).
                let (hd_max, inter_max) = c.gemma.as_ref().map_or((hd, c.intermediate_size), |g| {
                    (*g.layer_hd.iter().max().unwrap(), *g.layer_inter.iter().max().unwrap())
                });
                if let Some(g) = &c.gemma {
                    ensure!(g.layer_hd.iter().all(|&h| h == 256 || h == 512), "Gemma 4 attention needs head_dim 256 or 512");
                    ensure!(g.ple_dim == 256, "Gemma 4 per-layer input width {} != 256", g.ple_dim);
                }
                ensure!(nh % nkv == 0, "num_attention_heads must be a multiple of num_key_value_heads");
                ensure!(c.hidden_size % 8 == 0 && c.intermediate_size % 8 == 0, "dims must be multiples of 8");
                ensure!(c.hidden_size <= 4096, "hidden_size > 4096 not supported yet (RMS staging)");
                ensure!(
                    (1..=8).contains(&c.norm_groups) && c.hidden_size % (8 * c.norm_groups) == 0,
                    "RMSNorm groups: 1..=8 groups of a multiple of 8 (got {})",
                    c.norm_groups
                );
                ensure!(c.vocab_size % HZ_ROWS == 0 || !hz, "vocab_size must be a multiple of {HZ_ROWS} for --hz");
                Dims {
                    llama: true,
                    hidden: c.hidden_size,
                    hp: c.hidden_size,
                    inter: inter_max,
                    ip: inter_max,
                    nh,
                    nkv,
                    hd,
                    qp: nh * hd_max,
                    rd: hd,
                    eps: c.rms_norm_eps as f32,
                    vocab: c.vocab_size,
                    nvh: 0,
                    nkh: 0,
                    ctx: ctx.unwrap_or(DEFAULT_CONTEXT),
                    kpad: false,
                    sandwich: c.family != Family::Llama,
                    norm_once: c.family != Family::Llama || c.norm_once,
                    norm_groups: c.norm_groups,
                    conv_width: c.conv_width,
                }
            }
        };

        let ctx = CudaContext::new(0)?;
        check_device(&ctx)?;
        // SAFETY: single stream; no cross-stream synchronisation needed.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let m = load_ptx(&ctx, PTX)?;
        let mh = load_ptx(&ctx, HG_PTX)?;
        let f = |n: &str| m.load_function(n).with_context(|| format!("kernel {n}"));
        let fh = |n: &str| mh.load_function(n).with_context(|| format!("kernel {n}"));
        let k = Kernels {
            gemv_norm: f("gemv_norm")?,
            gemv_norm_f32: f("gemv_norm_f32")?,
            gemv_res: f("gemv_res")?,
            gemv_swiglu_res: f("gemv_swiglu_res")?,
            embed: f("embed")?,
            delta_mix: f("delta_mix")?,
            attn_qk: f("attn_qk")?,
            attn_decode: f("attn_decode")?,
            argmax_partial: f("argmax_partial")?,
            argmax_final: f("argmax_final")?,
            hgemv8_lb8: fh("hgemv8_lb8")?,
            hgemv8_lb12: fh("hgemv8_lb12")?,
            pgemv8: fh("pgemv8")?,
            rms_norm_bf16: fh("rms_norm_bf16")?,
            swiglu_bf16: fh("swiglu_bf16")?,
            embed_u8: fh("embed_u8")?,
            embed_hz8: fh("embed_hz8")?,
        };
        let sms = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;

        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let up16 = |v: &[u16]| stream.clone_htod(v);
        let up32 = |v: &[f32]| stream.clone_htod(v);
        let gps: usize = std::env::var("AMAF_HZ_GPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(16);
        // Warps of the megakernel grid (2 blocks of 8 warps per SM), for the slice count.
        let nw: usize = std::env::var("AMAF_HZ_WARPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(sms as usize * 16);
        // Split-K needs K % 256 == 0 in every GEMV of the model (no padding, no native
        // K % 256 != 0 layout: their builds lack it).
        let split: usize = if [d.hp, d.ip, d.qp].iter().all(|k| k % 256 == 0) {
            std::env::var("AMAF_HZ_SPLIT").ok().map(|v| v.parse()).transpose()?.unwrap_or(1)
        } else {
            0
        };
        let u8_dtype = |dt: &str| -> Option<amafloat_core::hgemv::WeightDtype> {
            use amafloat_core::hgemv::WeightDtype;
            match dt {
                "F8_E4M3" => Some(WeightDtype::F8E4M3),
                "F8_E5M2" => Some(WeightDtype::F8E5M2),
                "I8" => Some(WeightDtype::I8),
                "U8" => Some(WeightDtype::U8),
                _ => None,
            }
        };
        // Load one or more row-concatenated matrices (BF16 or 8-bit FP8/INT8). Each BF16
        // part is zero-padded to `part_rows` rows if given.
        let slices_for = |n: usize, k: usize| {
            let g_cnt = n / HZ_ROWS;
            let want = (nw * ((g_cnt as f64 / (nw * gps) as f64).round() as usize).max(1)).min(g_cnt);
            amafloat_core::hgemv::best_slices(n, k, HZ_ROWS, want, nw)
        };
        // BF16 matrices, columns zero-padded from k_dim to kd.
        let load_mat_k = |names: &[String], k_dim: usize, kd: usize, rows: bool, part_rows: Option<usize>| -> Result<(Mat, usize)> {
            let first = g(&names[0])?;
            if let Some(dt) = u8_dtype(&first.dtype) {
                ensure!(part_rows.is_none() && (!hz || k_dim % 256 == 0), "8-bit Huffman weights need K % 256 == 0");
                let mut raw = Vec::new();
                let mut scales = Vec::new();
                for name in names {
                    let t = g(name)?;
                    ensure!(t.dtype == first.dtype, "mixed dtypes in concat: {} vs {}", t.dtype, first.dtype);
                    let data = t.data()?;
                    let n_part = data.len() / k_dim;
                    raw.extend_from_slice(&data);
                    let sc_name = format!("{name}_scale");
                    if let Some(sc_t) = w.get(&sc_name) {
                        scales.extend(sc_t.f32()?);
                    } else {
                        scales.extend(std::iter::repeat_n(1.0f32, n_part));
                    }
                }
                let n = raw.len() / k_dim;
                let g_cnt = n / HZ_ROWS;
                let slices = (nw * ((g_cnt as f64 / (nw * gps) as f64).round() as usize).max(1)).min(g_cnt);
                let val_lut_d = stream.clone_htod(&dt.lut_256().unwrap())?;
                let scale_d = stream.clone_htod(&scales)?;
                if !hz {
                    let bytes = raw.len() + scales.len() * 4 + 256 * 4;
                    return Ok((
                        Mat::U8(U8Mat { data: stream.clone_htod(&raw)?, val_lut: val_lut_d, scale: scale_d, slices: slices as i32, bytes }),
                        n,
                    ));
                }
                let (l, go) = amafloat_core::hgemv::encode_u8_with_offsets(&raw, dt, n, k_dim, HZ_ROWS, slices, 0, if rows { HZ_EVERY } else { 0 })?;
                let st = stream.clone_htod(&l.stream)?;
                let off = stream.clone_htod(&l.slice_off)?;
                let lut = stream.clone_htod(&l.lut)?;
                let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };
                let bytes = l.bytes() + scales.len() * 4 + goff.as_ref().map_or(0, |g| g.len() * 2);
                return Ok((
                    Mat::Hz8(Hz8Mat { stream: st, off, lut, val_lut: val_lut_d, scale: scale_d, goff, slices: slices as i32, lb: l.lb, bytes }),
                    n,
                ));
            }
            let mut v = Vec::new();
            for name in names {
                let part = g(name)?.bf16()?;
                if kd == k_dim {
                    v.extend(&part);
                } else {
                    for r in part.chunks_exact(k_dim) {
                        v.extend(r);
                        v.resize(v.len() + kd - k_dim, 0);
                    }
                }
                if let Some(pr) = part_rows {
                    let nr = part.len() / k_dim;
                    ensure!(nr <= pr, "{name}: {nr} rows > {pr}");
                    v.resize(v.len() + (pr - nr) * kd, 0);
                }
            }
            let n = v.len() / kd;
            if !hz {
                return Ok((Mat::Bf(up16(&v)?), n));
            }
            ensure!(kd >= 256, "--hz needs K >= 256 (got {kd})");
            let sp = split_slices(n, kd, nw, split);
            ensure!(!rows || sp == 0, "embedding of {n} rows: too few rows for this GPU's split-K (AMAF_HZ_SPLIT=0)");
            let (l, go) = if sp > 0 {
                (amafloat_core::hgemv::encode_split(&v, n, kd, HZ_ROWS, sp, HZ_LB)?, Vec::new())
            } else {
                amafloat_core::hgemv::encode_with_offsets(&v, n, kd, HZ_ROWS, slices_for(n, kd), HZ_LB, if rows { HZ_EVERY } else { 0 })?
            };
            let slices = l.slices;
            let (st, off, lo, lut) = (stream.clone_htod(&l.stream)?, stream.clone_htod(&l.slice_off)?, stream.clone_htod(&l.lo)?, stream.clone_htod(&l.lut)?);
            let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };
            let desc = [st.device_ptr(&stream).0, off.device_ptr(&stream).0, lo.device_ptr(&stream).0, lut.device_ptr(&stream).0,
                        slices as u64 | (n as u64) << 32, goff.as_ref().map_or(0, |g| g.device_ptr(&stream).0)];
            let bytes = l.bytes() + goff.as_ref().map_or(0, |g| g.len() * 2);
            Ok((Mat::Hz(HzMat { bytes, desc: stream.clone_htod(&desc)?, _stream: st, _off: off, _lo: lo, _lut: lut, _goff: goff }), n))
        };
        let load_mat = |names: &[String], k_dim: usize, rows: bool, part_rows: Option<usize>| load_mat_k(names, k_dim, k_dim, rows, part_rows);
        // Qwen3.5 zero-centred norm weights (1 + w); Llama-like weights as they are,
        // zero-padded to hp.
        let norm1 = |n: &str| -> Result<CudaSlice<f32>> {
            Ok(up32(&g(n)?.f32()?.iter().map(|x| 1.0 + x).collect::<Vec<_>>())?)
        };
        let norm_w = |n: &str, len: usize| -> Result<CudaSlice<f32>> {
            let mut v = g(n)?.f32()?;
            v.resize(len, 0.0);
            Ok(up32(&v)?)
        };

        let (nh, nkv, hd) = (d.nh, d.nkv, d.hd);
        let mut layers = Vec::new();
        let (embed, lm_head, final_norm, inv_freq, act_len);
        let mut ropes = Vec::new();
        let mut gemma = None;
        match arch {
            Arch::Qwen4(_) => unreachable!(),
            Arch::Qwen35 { cfg, tied } => {
                let p = "model.language_model";
                for i in 0..cfg.num_hidden_layers {
                    let l = format!("{p}.layers.{i}");
                    let mixer = if cfg.layer_types[i] == "linear_attention" {
                        let a = format!("{l}.linear_attn");
                        let (w_in, n_in) = load_mat(
                            &[
                                format!("{a}.in_proj_qkv.weight"),
                                format!("{a}.in_proj_z.weight"),
                                format!("{a}.in_proj_b.weight"),
                                format!("{a}.in_proj_a.weight"),
                            ],
                            cfg.hidden_size,
                            false,
                            None,
                        )?;
                        let nv = cfg.linear_num_value_heads;
                        let conv_dim = (2 * cfg.linear_num_key_heads + nv) * 128;
                        let (w_out, _) = load_mat(&[format!("{a}.out_proj.weight")], nv * 128, false, None)?;
                        Mixer::Delta(DeltaLayer {
                            w_in,
                            w_out,
                            conv_w: up32(&g(&format!("{a}.conv1d.weight"))?.f32()?)?,
                            neg_a: up32(&g(&format!("{a}.A_log"))?.f32()?.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                            dt_bias: up32(&g(&format!("{a}.dt_bias"))?.f32()?)?,
                            norm_w: up32(&g(&format!("{a}.norm.weight"))?.f32()?)?,
                            conv_state: stream.alloc_zeros(conv_dim * 3)?,
                            ring: stream.alloc_zeros(conv_dim * 4)?,
                            state: stream.alloc_zeros(nv * 128 * 128)?,
                            n_in: n_in as i32,
                        })
                    } else {
                        let a = format!("{l}.self_attn");
                        let (w_in, n_in) = load_mat(
                            &[
                                format!("{a}.q_proj.weight"),
                                format!("{a}.k_proj.weight"),
                                format!("{a}.v_proj.weight"),
                            ],
                            cfg.hidden_size,
                            false,
                            None,
                        )?;
                        let (w_out, _) = load_mat(&[format!("{a}.o_proj.weight")], nh * hd, false, None)?;
                        Mixer::Attn(AttnLayer {
                            w_in,
                            w_out,
                            q_w1: norm1(&format!("{a}.q_norm.weight"))?,
                            k_w1: norm1(&format!("{a}.k_norm.weight"))?,
                            kc: stream.alloc_zeros(nkv * MAX_CONTEXT * hd)?,
                            vc: stream.alloc_zeros(nkv * MAX_CONTEXT * hd)?,
                            n_in: n_in as i32,
                        })
                    };
                    let (w_gate_up, _) = load_mat(
                        &[format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")],
                        cfg.hidden_size,
                        false,
                        None,
                    )?;
                    let (w_down, _) = load_mat(&[format!("{l}.mlp.down_proj.weight")], cfg.intermediate_size, false, None)?;
                    layers.push(Layer {
                        mixer,
                        ln1: norm1(&format!("{l}.input_layernorm.weight"))?,
                        ln2: norm1(&format!("{l}.post_attention_layernorm.weight"))?,
                        post1: None,
                        post2: None,
                        w_gate_up,
                        w_down,
                        inter: d.ip,
                        ple: None,
                    });
                }
                let rd = d.rd;
                let f: Vec<f32> = (0..rd / 2)
                    .map(|i| (1.0 / cfg.rope_parameters.rope_theta.powf(2.0 * i as f64 / rd as f64)) as f32)
                    .collect();
                inv_freq = up32(&f)?;
                act_len = (nh * hd).max(cfg.linear_num_value_heads * 128);
                embed = load_mat(&[format!("{p}.embed_tokens.weight")], cfg.hidden_size, true, None)?.0;
                lm_head = if *tied { None } else { Some(load_mat(&["lm_head.weight".into()], cfg.hidden_size, false, None)?.0) };
                final_norm = norm1(&format!("{p}.norm.weight"))?;
            }
            Arch::Llama(c) if c.family == Family::Gemma4 => {
                let gm = c.gemma.as_ref().unwrap();
                ensure!([d.hidden, d.ip, d.qp].iter().all(|k| k % 256 == 0), "Gemma 4: K % 256 != 0 not wired yet");
                let (hp, p) = (d.hp, "model.language_model");
                for (i, kind) in c.layers.iter().enumerate() {
                    let l = format!("{p}.layers.{i}");
                    let a = format!("{l}.self_attn");
                    let LayerKind::Attn { window, rope } = *kind else { anyhow::bail!("Gemma 4: layer {i} is not attention") };
                    let (lhd, donor) = (gm.layer_hd[i], gm.kv_donor[i]);
                    let mut names = vec![format!("{a}.q_proj.weight")];
                    if donor.is_none() {
                        names.extend([format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")]);
                    }
                    let (w_in, n_in) = load_mat_k(&names, d.hidden, hp, false, None)?;
                    let (w_out, _) = load_mat_k(&[format!("{a}.o_proj.weight")], nh * lhd, nh * lhd, false, None)?;
                    let kv = if donor.is_none() { nkv * d.ctx * lhd } else { 8 };
                    let mixer = Mixer::Std(StdAttnLayer {
                        w_in,
                        w_out,
                        bias: None,
                        q_norm: Some(norm_w(&format!("{a}.q_norm.weight"), lhd)?),
                        k_norm: if donor.is_none() { Some(norm_w(&format!("{a}.k_norm.weight"), lhd)?) } else { None },
                        kc: stream.alloc_zeros(kv)?,
                        vc: stream.alloc_zeros(kv)?,
                        n_in: n_in as i32,
                        window,
                        rope,
                        gate: false,
                        hd: lhd,
                        donor,
                    });
                    let inter = gm.layer_inter[i];
                    let m = format!("{l}.mlp");
                    let (w_gate_up, _) = load_mat_k(&[format!("{m}.gate_proj.weight"), format!("{m}.up_proj.weight")], d.hidden, hp, false, None)?;
                    let (w_down, _) = load_mat_k(&[format!("{m}.down_proj.weight")], inter, inter, false, None)?;
                    let ple = PleLayer {
                        gate: load_mat_k(&[format!("{l}.per_layer_input_gate.weight")], d.hidden, hp, false, None)?.0,
                        proj: load_mat_k(&[format!("{l}.per_layer_projection.weight")], gm.ple_dim, gm.ple_dim, false, None)?.0,
                        norm: norm_w(&format!("{l}.post_per_layer_input_norm.weight"), hp)?,
                        scalar: g(&format!("{l}.layer_scalar"))?.f32()?[0],
                    };
                    let nw = |n: &str| norm_w(&format!("{l}.{n}.weight"), hp);
                    layers.push(Layer {
                        mixer,
                        ln1: nw("input_layernorm")?,
                        ln2: nw("pre_feedforward_layernorm")?,
                        post1: Some(nw("post_attention_layernorm")?),
                        post2: Some(nw("post_feedforward_layernorm")?),
                        w_gate_up,
                        w_down,
                        inter,
                        ple: Some(ple),
                    });
                }
                inv_freq = up32(&c.inv_freq)?;
                for r in &c.ropes {
                    ropes.push(up32(r)?);
                }
                act_len = d.qp.max(d.hidden);
                embed = load_mat_k(&[format!("{p}.embed_tokens.weight")], d.hidden, hp, true, None)?.0;
                ensure!(c.tie_word_embeddings, "Gemma 4 with an untied lm_head is not supported");
                lm_head = None;
                final_norm = norm_w(&format!("{p}.norm.weight"), hp)?;
                let nl = c.num_hidden_layers;
                let t = g(&format!("{p}.embed_tokens_per_layer.weight"))?;
                ensure!(t.dtype == "BF16" && t.shape == [c.vocab_size, nl * gm.ple_dim], "embed_tokens_per_layer: {} {:?}", t.dtype, t.shape);
                ctx.bind_to_thread()?;
                let table = Pinned::from_tensor(t, c.vocab_size * nl * gm.ple_dim * 2)?;
                gemma = Some(GemmaState {
                    proj: load_mat_k(&[format!("{p}.per_layer_model_projection.weight")], d.hidden, hp, false, None)?.0,
                    norm: norm_w(&format!("{p}.per_layer_projection_norm.weight"), gm.ple_dim)?,
                    table,
                    raw: stream.alloc_zeros(nl * gm.ple_dim)?,
                    buf: stream.alloc_zeros(nl * 2 * gm.ple_dim)?,
                    // transformers scales by the bf16-cast sqrt(hidden).
                    embed_scale: f32::from_bits(((d.hidden as f32).sqrt().to_bits() + 0x7fff + (((d.hidden as f32).sqrt().to_bits() >> 16) & 1)) & 0xffff0000),
                    softcap: gm.softcap,
                });
            }
            Arch::Llama(c) => {
                // K % 256 != 0: native layout or zero padding to multiples of 256, whichever
                // takes fewer decode windows (gemv_windows); the native loop (mega_hz_anyk)
                // costs ~5 % more per window. AMAF_HZ_KPAD=0/1 forces the choice. The same
                // choice without --hz keeps both builds summing in the same order.
                let (h, inter, q) = (d.hidden, d.inter, nh * hd);
                if [h, inter, q].iter().any(|k| k % 256 != 0) {
                    let p = |k: usize| k.next_multiple_of(256);
                    let est = |n: usize, k: usize| amafloat_core::hgemv::gemv_windows(n, k, HZ_ROWS, slices_for(n, k), nw);
                    // o_proj reads `act`, whose tail past nh * hd stays zero: in the native
                    // layout it is padded alone when that is cheaper (small matrices, where
                    // the dummy chunks of unaligned slices cost more than the padding).
                    let qn = if est(h, p(q)) < est(h, q) { p(q) } else { q };
                    let layer = |h: usize, i: usize, q: usize| est((nh + 2 * nkv) * hd, h) + est(h, q) + est(2 * i, h) + est(h, i);
                    let native = (c.num_hidden_layers * layer(h, inter, qn) + est(c.vocab_size, h)) * 105 / 100;
                    let padded = c.num_hidden_layers * layer(p(h), p(inter), p(q)) + est(c.vocab_size, p(h));
                    d.kpad = match std::env::var("AMAF_HZ_KPAD").as_deref() {
                        Ok("1") => true,
                        Ok("0") => false,
                        _ => padded < native,
                    };
                    if hz {
                        let how = if d.kpad { "zero-padded to multiples of 256" } else { "native layout" };
                        eprintln!("--hz: K % 256 != 0, {how} (decode windows: native {native}, padded {padded})");
                    }
                    if d.kpad {
                        if hz {
                            (d.hp, d.ip, d.qp) = (p(h), p(inter), p(q));
                        }
                    } else {
                        d.qp = qn;
                    }
                }
                let hp = d.hp;
                let lfm = c.family == Family::Lfm3;
                for (i, kind) in c.layers.iter().enumerate() {
                    let l = format!("model.layers.{i}");
                    let a = format!("{l}.self_attn");
                    let mixer = match *kind {
                        LayerKind::Attn { window, rope } => {
                            let qkv = |s: &str| ["q", "k", "v"].map(|x| format!("{a}.{x}_proj.{s}"));
                            let mut names = qkv("weight").to_vec();
                            if lfm {
                                names.push(format!("{a}.gate_proj.weight"));
                            }
                            let (w_in, n_in) = load_mat_k(&names, d.hidden, hp, false, None)?;
                            let bias = if w.contains_key(&qkv("bias")[0]) {
                                let mut b = Vec::with_capacity(n_in);
                                for n in qkv("bias") {
                                    b.extend(g(&n)?.f32()?);
                                }
                                ensure!(b.len() == n_in, "q/k/v bias length");
                                Some(up32(&b)?)
                            } else {
                                None
                            };
                            let (w_out, _) = load_mat_k(&[format!("{a}.o_proj.weight")], nh * hd, d.qp, false, None)?;
                            let qk = |x: &str| -> Result<Option<CudaSlice<f32>>> {
                                let n = format!("{a}.{x}_norm.weight");
                                if w.contains_key(&n) { Ok(Some(norm_w(&n, hd)?)) } else { Ok(None) }
                            };
                            Mixer::Std(StdAttnLayer {
                                w_in,
                                w_out,
                                bias,
                                q_norm: qk("q")?,
                                k_norm: qk("k")?,
                                kc: stream.alloc_zeros(nkv * d.ctx * hd)?,
                                vc: stream.alloc_zeros(nkv * d.ctx * hd)?,
                                n_in: n_in as i32,
                                window,
                                rope,
                                gate: lfm,
                                hd,
                                donor: None,
                            })
                        }
                        LayerKind::Conv => {
                            let cv = format!("{l}.conv");
                            let (w_in, n_in) = load_mat_k(&[format!("{cv}.in_proj.weight")], d.hidden, hp, false, None)?;
                            ensure!(n_in == 3 * d.hidden, "{cv}.in_proj: {n_in} rows");
                            let (w_out, _) = load_mat_k(&[format!("{cv}.out_proj.weight")], d.hidden, hp, false, None)?;
                            let wd = c.conv_width;
                            ensure!((1..=8).contains(&wd), "conv width {wd} > 8");
                            let cw = g(&format!("{cv}.conv.weight"))?.f32()?;
                            ensure!(cw.len() == d.hidden * wd, "{cv}.conv.weight size");
                            let mut cw8 = vec![0.0f32; d.hidden * 8];
                            for (ch, taps) in cw.chunks_exact(wd).enumerate() {
                                cw8[ch * 8..ch * 8 + wd].copy_from_slice(taps);
                            }
                            Mixer::Conv(ConvLayer { w_in, w_out, conv_w: up32(&cw8)?, ring: stream.alloc_zeros(d.hidden * 8)?, n_in: n_in as i32 })
                        }
                    };
                    let gu_rows = (d.ip != d.inter).then_some(d.ip);
                    let (gate, up, down, ln1, ln2) = if lfm {
                        ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2", "operator_norm", "ffn_norm")
                    } else {
                        ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm")
                    };
                    let (w_gate_up, _) =
                        load_mat_k(&[format!("{l}.{gate}.weight"), format!("{l}.{up}.weight")], d.hidden, hp, false, gu_rows)?;
                    let (w_down, _) = load_mat_k(&[format!("{l}.{down}.weight")], d.inter, d.ip, false, None)?;
                    let post = |n: &str| -> Result<Option<CudaSlice<f32>>> {
                        if d.sandwich { Ok(Some(norm_w(&format!("{l}.{n}.weight"), hp)?)) } else { Ok(None) }
                    };
                    layers.push(Layer {
                        mixer,
                        ln1: norm_w(&format!("{l}.{ln1}.weight"), hp)?,
                        ln2: norm_w(&format!("{l}.{ln2}.weight"), hp)?,
                        post1: post("post_operator_norm")?,
                        post2: post("post_ffn_norm")?,
                        w_gate_up,
                        w_down,
                        inter: d.ip,
                        ple: None,
                    });
                }
                inv_freq = up32(&c.inv_freq)?;
                for r in &c.ropes {
                    ropes.push(up32(r)?);
                }
                act_len = d.qp.max(d.hidden);
                embed = load_mat_k(&["model.embed_tokens.weight".into()], d.hidden, hp, true, None)?.0;
                lm_head = if c.tie_word_embeddings { None } else { Some(load_mat_k(&["lm_head.weight".into()], d.hidden, hp, false, None)?.0) };
                final_norm = norm_w(if lfm { "model.embedding_norm.weight" } else { "model.norm.weight" }, hp)?;
            }
        }

        let max_in = layers.iter().map(|l| l.mixer.mats().2 as usize).chain([2 * d.ip]).max().unwrap();
        Ok(Self {
            embed,
            lm_head,
            hz,
            final_norm,
            inv_freq,
            ropes,
            h: stream.alloc_zeros(d.hp)?,
            h2: stream.alloc_zeros(d.hp)?,
            proj: stream.alloc_zeros(max_in)?,
            act: stream.alloc_zeros(act_len)?,
            tmp: stream.alloc_zeros(d.hidden.max(d.inter))?,
            qbuf: stream.alloc_zeros(nh * hd)?,
            logits: stream.alloc_zeros(d.vocab)?,
            pv: stream.alloc_zeros(ARGMAX_PARTS as usize)?,
            pi: stream.alloc_zeros(ARGMAX_PARTS as usize)?,
            tok: stream.alloc_zeros(1)?,
            pos: stream.alloc_zeros(1)?,
            layers,
            k,
            stream,
            _ctx: ctx,
            graph: None,
            mega: None,
            gemma,
            host_pos: 0,
            sms,
            nw,
            split,
            d,
        })
    }

    /// Enqueue one token step on the stream (captured into the graph). With
    /// `profile`, an event is recorded after each kernel: (name, weight bytes, event).
    fn enqueue(&mut self, profile: bool) -> Result<Vec<(&'static str, u64, CudaEvent)>> {
        ensure!(!self.d.llama, "Llama-like models run only in the megakernel");
        let c = self.d.clone();
        let s = &self.stream.clone();
        let mut marks = Vec::new();
        let mut mark = |name: &'static str, bytes: u64| -> Result<()> {
            if profile {
                marks.push((name, bytes, s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?));
            }
            Ok(())
        };
        let gb = |n: i32, k: i32| n as u64 * k as u64 * 2;
        let hidden = c.hidden as i32;
        let eps = c.eps;
        let inter = c.inter as i32;
        let (nh, nkv, hd) = (c.nh as i32, c.nkv as i32, c.hd as i32);
        let rd = c.rd as i32;
        let maxt = MAX_CONTEXT as i32;
        let scale = 1.0f32 / (c.hd as f32).sqrt();
        let nvh = c.nvh as i32;
        let smem = |k: i32| (k as u32) * 4;

        unsafe {
            let launch_mat8 = |mat: &Mat, x: &CudaSlice<u16>, y_ptr: u64, n: i32, kk: i32, mode: i32| -> Result<()> {
                let g_dim = self.sms * 2;
                let cfg = LaunchConfig { grid_dim: (g_dim, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem(kk) };
                match mat {
                    Mat::U8(u) => {
                        s.launch_builder(&self.k.pgemv8)
                            .arg(&u.data).arg(&u.val_lut).arg(&u.scale).arg(x).arg(&y_ptr)
                            .arg(&n).arg(&kk).arg(&u.slices).arg(&mode)
                            .launch(cfg)?;
                    }
                    Mat::Hz8(h8) => {
                        let func = if h8.lb == 12 { &self.k.hgemv8_lb12 } else { &self.k.hgemv8_lb8 };
                        s.launch_builder(func)
                            .arg(&h8.stream).arg(&h8.off).arg(&h8.lut).arg(&h8.val_lut).arg(&h8.scale)
                            .arg(x).arg(&y_ptr).arg(&n).arg(&kk).arg(&h8.slices).arg(&mode)
                            .launch(cfg)?;
                    }
                    _ => unreachable!(),
                }
                Ok(())
            };

            match &self.embed {
                Mat::Bf(w) => {
                    s.launch_builder(&self.k.embed)
                        .arg(w).arg(&self.tok).arg(&mut self.h).arg(&hidden)
                        .launch(LaunchConfig { grid_dim: (4, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
                Mat::U8(u) => {
                    s.launch_builder(&self.k.embed_u8)
                        .arg(&u.data).arg(&u.val_lut).arg(&u.scale).arg(&self.tok).arg(&mut self.h).arg(&hidden)
                        .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
                Mat::Hz8(h8) => {
                    let vocab = c.vocab as i32;
                    let lb_i = h8.lb as i32;
                    let every_i = HZ_EVERY as i32;
                    let goff = h8.goff.as_ref().context("missing goff for embed_hz8")?;
                    s.launch_builder(&self.k.embed_hz8)
                        .arg(&h8.stream).arg(&h8.off).arg(&h8.lut).arg(&h8.val_lut).arg(&h8.scale)
                        .arg(goff).arg(&self.tok).arg(&mut self.h)
                        .arg(&vocab).arg(&hidden).arg(&h8.slices).arg(&lb_i).arg(&every_i)
                        .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 })?;
                }
                Mat::Hz(_) => anyhow::bail!("compressed BF16 weights run only in the megakernel"),
            }
            mark("embed", 0)?;

            for l in &mut self.layers {
                match &mut l.mixer {
                    Mixer::Delta(d) => {
                        ensure!(self.d.nkh == self.d.nvh, "grouped delta heads run only in the megakernel");
                        if d.w_in.is_u8() {
                            s.launch_builder(&self.k.rms_norm_bf16)
                                .arg(&self.h).arg(&l.ln1).arg(&eps).arg(&mut self.tmp).arg(&hidden)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                            let yp = self.proj.device_ptr(s).0;
                            launch_mat8(&d.w_in, &self.tmp, yp, d.n_in, hidden, 0)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(d.n_in, self.sms) };
                            s.launch_builder(&self.k.gemv_norm)
                                .arg(d.w_in.bf()?).arg(&self.h).arg(&l.ln1).arg(&eps).arg(&mut self.proj).arg(&d.n_in).arg(&hidden)
                                .launch(cfg)?;
                        }
                        mark("delta.in_proj", gb(d.n_in, hidden))?;
                        s.launch_builder(&self.k.delta_mix)
                            .arg(&self.proj).arg(&mut d.conv_state).arg(&d.conv_w).arg(&d.neg_a).arg(&d.dt_bias)
                            .arg(&d.norm_w).arg(&mut d.state).arg(&mut self.act).arg(&nvh).arg(&eps)
                            .launch(LaunchConfig { grid_dim: (nvh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
                        mark("delta.mix", 0)?;
                        let k_out = nvh * 128;
                        if d.w_out.is_u8() {
                            let yp = self.h.device_ptr(s).0;
                            launch_mat8(&d.w_out, &self.act, yp, hidden, k_out, 1)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(k_out), ..grid(hidden, self.sms) };
                            s.launch_builder(&self.k.gemv_res)
                                .arg(d.w_out.bf()?).arg(&self.act).arg(&mut self.h).arg(&hidden).arg(&k_out)
                                .launch(cfg)?;
                        }
                        mark("delta.out_proj", gb(hidden, k_out))?;
                    }
                    Mixer::Std(_) | Mixer::Conv(_) => unreachable!(),
                    Mixer::Attn(a) => {
                        if a.w_in.is_u8() {
                            s.launch_builder(&self.k.rms_norm_bf16)
                                .arg(&self.h).arg(&l.ln1).arg(&eps).arg(&mut self.tmp).arg(&hidden)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                            let yp = self.proj.device_ptr(s).0;
                            launch_mat8(&a.w_in, &self.tmp, yp, a.n_in, hidden, 0)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(a.n_in, self.sms) };
                            s.launch_builder(&self.k.gemv_norm)
                                .arg(a.w_in.bf()?).arg(&self.h).arg(&l.ln1).arg(&eps).arg(&mut self.proj).arg(&a.n_in).arg(&hidden)
                                .launch(cfg)?;
                        }
                        mark("attn.in_proj", gb(a.n_in, hidden))?;
                        s.launch_builder(&self.k.attn_qk)
                            .arg(&self.proj).arg(&a.q_w1).arg(&a.k_w1).arg(&self.inv_freq).arg(&self.pos)
                            .arg(&mut self.qbuf).arg(&mut a.kc).arg(&mut a.vc).arg(&nh).arg(&nkv).arg(&rd).arg(&maxt).arg(&eps)
                            .launch(LaunchConfig { grid_dim: ((nh + nkv) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 })?;
                        mark("attn.qk_rope", 0)?;
                        s.launch_builder(&self.k.attn_decode)
                            .arg(&self.qbuf).arg(&self.proj).arg(&a.kc).arg(&a.vc).arg(&self.pos).arg(&mut self.act)
                            .arg(&nh).arg(&nkv).arg(&maxt).arg(&scale)
                            .launch(LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 })?;
                        mark("attn.decode", 0)?;
                        let k_out = nh * hd;
                        if a.w_out.is_u8() {
                            let yp = self.h.device_ptr(s).0;
                            launch_mat8(&a.w_out, &self.act, yp, hidden, k_out, 1)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(k_out), ..grid(hidden, self.sms) };
                            s.launch_builder(&self.k.gemv_res)
                                .arg(a.w_out.bf()?).arg(&self.act).arg(&mut self.h).arg(&hidden).arg(&k_out)
                                .launch(cfg)?;
                        }
                        mark("attn.o_proj", gb(hidden, k_out))?;
                    }
                }
                let n_gu = 2 * inter;
                if l.w_gate_up.is_u8() {
                    s.launch_builder(&self.k.rms_norm_bf16)
                        .arg(&self.h).arg(&l.ln2).arg(&eps).arg(&mut self.tmp).arg(&hidden)
                        .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    let yp = self.proj.device_ptr(s).0;
                    launch_mat8(&l.w_gate_up, &self.tmp, yp, n_gu, hidden, 0)?;
                } else {
                    let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(n_gu, self.sms) };
                    s.launch_builder(&self.k.gemv_norm)
                        .arg(l.w_gate_up.bf()?).arg(&self.h).arg(&l.ln2).arg(&eps).arg(&mut self.proj).arg(&n_gu).arg(&hidden)
                        .launch(cfg)?;
                }
                mark("mlp.gate_up", gb(n_gu, hidden))?;
                if l.w_down.is_u8() {
                    s.launch_builder(&self.k.swiglu_bf16)
                        .arg(&self.proj).arg(&mut self.tmp).arg(&inter)
                        .launch(LaunchConfig { grid_dim: ((inter as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    let yp = self.h.device_ptr(s).0;
                    launch_mat8(&l.w_down, &self.tmp, yp, hidden, inter, 1)?;
                } else {
                    let cfg = LaunchConfig { shared_mem_bytes: smem(inter), ..grid(hidden, self.sms) };
                    s.launch_builder(&self.k.gemv_swiglu_res)
                        .arg(l.w_down.bf()?).arg(&self.proj).arg(&mut self.h).arg(&hidden).arg(&inter)
                        .launch(cfg)?;
                }
                mark("mlp.down", gb(hidden, inter))?;
            }

            let vocab = c.vocab as i32;
            let head = self.lm_head.as_ref().unwrap_or(&self.embed);
            if head.is_u8() {
                s.launch_builder(&self.k.rms_norm_bf16)
                    .arg(&self.h).arg(&self.final_norm).arg(&eps).arg(&mut self.tmp).arg(&hidden)
                    .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                let yp = self.logits.device_ptr(s).0;
                launch_mat8(head, &self.tmp, yp, vocab, hidden, 2)?;
            } else {
                let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(vocab, self.sms) };
                s.launch_builder(&self.k.gemv_norm_f32)
                    .arg(head.bf()?).arg(&self.h).arg(&self.final_norm).arg(&eps).arg(&mut self.logits).arg(&vocab).arg(&hidden)
                    .launch(cfg)?;
            }
            mark("lm_head", gb(vocab, hidden))?;
            s.launch_builder(&self.k.argmax_partial)
                .arg(&self.logits).arg(&vocab).arg(&mut self.pv).arg(&mut self.pi)
                .launch(LaunchConfig { grid_dim: (ARGMAX_PARTS, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 })?;
            let parts = ARGMAX_PARTS as i32;
            s.launch_builder(&self.k.argmax_final)
                .arg(&self.pv).arg(&self.pi).arg(&parts).arg(&mut self.tok).arg(&mut self.pos)
                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 })?;
            mark("argmax", 0)?;
        }
        drop(mark);
        Ok(marks)
    }

    /// Build the op table for the persistent megakernel and switch `step` to it.
    pub fn enable_mega(&mut self, ctx_ptx: Option<&str>) -> Result<()> {
        let ctx = self._ctx.clone();
        let anyk = [self.d.hp, self.d.ip, self.d.qp].iter().any(|k| k % 256 != 0);
        ensure!(self.gemma.is_none() || self.d.sandwich, "Gemma 4 needs the sandwich builds");
        let pk = self.hz && !self.d.sandwich && self.d.ip > PK_IP;
        let c = self.d.clone();
        ensure!(c.llama || c.hd == 256, "megakernel attention assumes head_dim == 256 (= block size)");
        let (hidden, hp) = (c.hidden as i32, c.hp as i32);
        let eps = c.eps;
        let ip = c.ip as i32;
        // HZ embedding row: x f32, the row bf16, stream words, LUT (hz_row in mega.cu).
        let embed_row = c.hp * 6 + 32 * 4 * ((4 * c.hp / 8).div_ceil(32) * 2 + 5) + 512;
        // attn_std_op: 512 + 64 + 2048 floats; attn_op / delta_op fit in that too.
        // attn_g_op (head_dim 512): 1088 + 8 * 512 floats.
        // The MLP input is staged as packed bf16 for Gemma (GeGLU) and in the _pk builds.
        let xs_ip = if self.gemma.is_some() || pk { c.ip / 2 } else { c.ip };
        let smem = (xs_ip.max(c.hp).max(c.qp).max(512 + 64 + 2048).max(1088 + 8 * 512) * 4).max(embed_row) as u32;
        let s = &self.stream;
        // Argmax partials per block: the grid is known once the build is chosen (below).
        let pv = s.alloc_zeros::<f32>(self.sms as usize * 8)?;
        let pi = s.alloc_zeros::<i32>(self.sms as usize * 8)?;
        let ptr = |p: u64| p;
        macro_rules! a {
            ($x:expr) => {
                ptr($x.device_ptr(s).0)
            };
        }
        let opt = |x: &Option<CudaSlice<f32>>| x.as_ref().map_or(0, |v| v.device_ptr(s).0);
        let (nh, nkv, hd) = (c.nh as i32, c.nkv as i32, c.hd as i32);
        let rd = c.rd as i32;
        let nvh = c.nvh as i32;
        let qkv_dim = ((2 * c.nkh + c.nvh) * 128) as u64;
        // RMS ops: i0 = true K (padding), i1 bit 0 = transformers RMSNorm rounding
        // (Llama-like), i1 >> 8 = RMSNorm groups (K2 Horizon; 0 = one group).
        let ng = if c.norm_groups > 1 { (c.norm_groups as i32) << 8 } else { 0 };
        let (rk, rw) = if c.llama { (hidden, !c.norm_once as i32 | ng) } else { (0, 0) };
        // Sandwich norms: block outputs go to tmp; the next GEMV's input stage adds their
        // norm to the residual (cur -> other, then swapped) and norms the sum.
        let sw = c.sandwich;
        let (mut cur, mut other) = (a!(self.h), a!(self.h2));
        let mut post2 = 0u64;
        // (in_mode, x, s) of a GEMV that norms the residual stream with post-norm `post`.
        let mut norm_in = |post: u64| {
            if sw {
                let r = (IN_SANDWICH, a!(self.tmp), [cur, other, post]);
                std::mem::swap(&mut cur, &mut other);
                r
            } else {
                (IN_RMS, cur, [0; 3])
            }
        };
        let (out_res, res_y) = if sw { (OUT_BF16, a!(self.tmp)) } else { (OUT_RES, a!(self.h)) };
        let mut ops: Vec<Op> = Vec::new();
        let mut labels: Vec<&'static str> = Vec::new();
        let done = s.alloc_zeros::<u32>(1)?;
        if let Some(gs) = &self.gemma {
            // Gemma 4. Token start: e = bf16(embed[tok] * sqrt(hidden)) seeds h; per-layer
            // inputs from per_layer_model_projection(e) and the token's per-layer embedding.
            let nl = self.layers.len();
            let ple = 256usize;
            ops.push(Op { ty: OP_GEMV, in_mode: IN_EMBED, out_mode: OUT_BF16, n: (nl * ple) as i32, k: hp, f0: eps, f1: gs.embed_scale,
                          w: gs.proj.ptr(s), x: self.embed.ptr(s), y: a!(gs.raw), p: [a!(self.tok), a!(self.h), 0, 0, 0, 0, 0], ..Default::default() });
            ops.push(Op { ty: OP_PLE, i0: nl as i32, f0: eps, f1: (c.hidden as f32).powf(-0.5), x: a!(gs.raw), y: a!(gs.buf),
                          p: [gs.table.dev, a!(self.tok), a!(gs.norm), 0, 0, 0, 0], ..Default::default() });
            labels.extend(["ple.proj (embed)", "ple"]);
            let (mut cur, mut other) = (a!(self.h), a!(self.h2));
            // Each block's output (tmp) is post-normed into the residual by the next GEMV.
            let mut sand = |post: u64| {
                let r = [cur, other, post];
                std::mem::swap(&mut cur, &mut other);
                r
            };
            let mut prev: Option<(u64, f32)> = None;
            for (li, l) in self.layers.iter().enumerate() {
                let Mixer::Std(at) = &l.mixer else { unreachable!() };
                let pl = l.ple.as_ref().unwrap();
                let (lhd, inter) = (at.hd as i32, l.inter as i32);
                let (im, x, sv, f1) = match prev {
                    None => (IN_RMS, a!(self.h), [0; 3], 0.0),  // layer 0: h = e, unswapped
                    Some((post, sc)) => (IN_SANDWICH, a!(self.tmp), sand(post), sc),
                };
                ops.push(Op { ty: OP_GEMV, in_mode: im, out_mode: OUT_BF16, n: at.n_in, k: hp, i0: hidden, f0: eps, f1, w: at.w_in.ptr(s), x,
                              y: a!(self.proj), p: [0, 0, a!(l.ln1), 0, 0, 0, 0], s: sv, ..Default::default() });
                let (kc, vc) = match at.donor {
                    Some(dn) => match &self.layers[dn].mixer {
                        Mixer::Std(d) => (a!(d.kc), a!(d.vc)),
                        _ => unreachable!(),
                    },
                    None => (a!(at.kc), a!(at.vc)),
                };
                // i3: q/k norm rounds once | v RMSNorm | shared KV.
                let flags = 1 | 2 | if at.donor.is_some() { 4 } else { 0 };
                ops.push(Op { ty: OP_ATTN_G, n: c.ctx as i32, k: at.window as i32, i0: nh, i1: nkv, i2: lhd, i3: flags, f0: eps, f1: 1.0,
                              x: a!(self.proj), y: a!(self.act),
                              p: [opt(&at.q_norm), opt(&at.k_norm), a!(self.ropes[at.rope]), a!(self.pos), kc, vc, 0], ..Default::default() });
                ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_BF16, n: hidden, k: nh * lhd, w: at.w_out.ptr(s),
                              x: a!(self.act), y: a!(self.tmp), ..Default::default() });
                ops.push(Op { ty: OP_GEMV, in_mode: IN_SANDWICH, out_mode: OUT_BF16, n: 2 * inter, k: hp, i0: hidden, f0: eps, w: l.w_gate_up.ptr(s),
                              x: a!(self.tmp), y: a!(self.proj), p: [0, 0, a!(l.ln2), 0, 0, 0, 0], s: sand(opt(&l.post1)), ..Default::default() });
                ops.push(Op { ty: OP_GEMV, in_mode: IN_GEGLU, out_mode: OUT_BF16, n: hidden, k: inter, w: l.w_down.ptr(s),
                              x: a!(self.proj), y: a!(self.tmp), ..Default::default() });
                // Per-layer input: gate GEMV on the raw residual (no norm weight) into the
                // lower half of this layer's [gate | input] pair, then its GeGLU projection.
                let pb = a!(gs.buf) + (li * 2 * ple * 2) as u64;
                ops.push(Op { ty: OP_GEMV, in_mode: IN_SANDWICH, out_mode: OUT_BF16, n: ple as i32, k: hp, i0: hidden, f0: eps, w: pl.gate.ptr(s),
                              x: a!(self.tmp), y: pb, s: sand(opt(&l.post2)), ..Default::default() });
                ops.push(Op { ty: OP_GEMV, in_mode: IN_GEGLU, out_mode: OUT_BF16, n: hidden, k: ple as i32, w: pl.proj.ptr(s),
                              x: pb, y: a!(self.tmp), ..Default::default() });
                labels.extend(["attn.in_proj", "attn", "attn.o_proj", "mlp.gate_up", "mlp.down", "ple.gate", "ple.proj"]);
                prev = Some((a!(pl.norm), pl.scalar));
            }
            let (post, sc) = prev.unwrap();
            ops.push(Op { ty: OP_GEMV, in_mode: IN_SANDWICH, out_mode: OUT_LOGITS, n: c.vocab as i32, k: hp, i0: hidden, f0: eps, f1: sc,
                          i4: gs.softcap as i32, w: self.embed.ptr(s), x: a!(self.tmp), y: a!(self.logits),
                          p: [a!(self.tok), a!(self.pos), a!(self.final_norm), a!(pv), a!(pi), a!(done), 0], s: sand(post), ..Default::default() });
            labels.push("lm_head");
        } else {
            for (li, l) in self.layers.iter().enumerate() {
                let (w_in, _, n_in) = l.mixer.mats();
                let bias = if let Mixer::Std(at) = &l.mixer { opt(&at.bias) } else { 0 };
                // in_proj: the first layer reads the embedding row (and seeds h).
                ops.push(if li == 0 {
                    Op { ty: OP_GEMV, in_mode: IN_EMBED, out_mode: OUT_BF16, n: n_in, k: hp, i0: rk, i1: rw, f0: eps, w: w_in.ptr(s), x: self.embed.ptr(s), y: a!(self.proj),
                         p: [a!(self.tok), a!(self.h), a!(l.ln1), 0, 0, 0, bias], ..Default::default() }
                } else {
                    let (im, x, sv) = norm_in(post2);
                    Op { ty: OP_GEMV, in_mode: im, out_mode: OUT_BF16, n: n_in, k: hp, i0: rk, i1: rw, f0: eps, w: w_in.ptr(s), x, y: a!(self.proj),
                         p: [0, 0, a!(l.ln1), 0, 0, 0, bias], s: sv, ..Default::default() }
                });
                labels.push(match (li, &l.mixer) {
                    (0, _) => "in_proj (embed)",
                    (_, Mixer::Delta(_)) => "delta.in_proj",
                    (_, Mixer::Conv(_)) => "conv.in_proj",
                    _ => "attn.in_proj",
                });
                match &l.mixer {
                    Mixer::Delta(d) => {
                        ops.push(Op { ty: OP_DELTA, i0: nvh, i1: c.nkh as i32, w: a!(d.state), x: a!(self.proj), y: a!(self.act),
                                      p: [a!(d.ring), a!(d.conv_w), a!(d.neg_a), a!(d.dt_bias), a!(self.pos), 0, 0], ..Default::default() });
                        let z = a!(self.proj) + qkv_dim * 2;
                        ops.push(Op { ty: OP_GEMV, in_mode: IN_GATED, out_mode: OUT_RES, n: hidden, k: nvh * 128, f0: eps, w: d.w_out.ptr(s),
                                      x: a!(self.act), y: a!(self.h), p: [z, a!(d.norm_w), 0, 0, 0, 0, 0], ..Default::default() });
                        labels.extend(["delta.mix", "delta.out_proj"]);
                    }
                    Mixer::Attn(at) => {
                        ops.push(Op { ty: OP_ATTN, n: MAX_CONTEXT as i32, i0: nh, i1: nkv, i2: rd, f0: eps, f1: 1.0 / (hd as f32).sqrt(),
                                      x: a!(self.proj), y: a!(self.act),
                                      p: [a!(at.q_w1), a!(at.k_w1), a!(self.inv_freq), a!(self.pos), a!(at.kc), a!(at.vc), 0], ..Default::default() });
                        ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_RES, n: hidden, k: nh * hd, w: at.w_out.ptr(s),
                                      x: a!(self.act), y: a!(self.h), ..Default::default() });
                        labels.extend(["attn", "attn.o_proj"]);
                    }
                    Mixer::Std(at) => {
                        ops.push(Op { ty: OP_ATTN_STD, n: c.ctx as i32, k: at.window as i32, i0: nh, i1: nkv, i2: hd, f0: eps,
                                      f1: 1.0 / (hd as f32).sqrt(), x: a!(self.proj), y: a!(self.act), i3: c.norm_once as i32, i4: at.gate as i32,
                                      p: [opt(&at.q_norm), opt(&at.k_norm), a!(self.ropes[at.rope]), a!(self.pos), a!(at.kc), a!(at.vc), 0],
                                      ..Default::default() });
                        ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: out_res, n: hidden, k: c.qp as i32, w: at.w_out.ptr(s),
                                      x: a!(self.act), y: res_y, ..Default::default() });
                        labels.extend(["attn", "attn.o_proj"]);
                    }
                    Mixer::Conv(cv) => {
                        ops.push(Op { ty: OP_CONV, i0: hidden, i1: c.conv_width as i32, x: a!(self.proj), y: a!(self.act),
                                      p: [a!(cv.ring), a!(cv.conv_w), 0, 0, a!(self.pos), 0, 0], ..Default::default() });
                        ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: out_res, n: hidden, k: hp, w: cv.w_out.ptr(s),
                                      x: a!(self.act), y: res_y, ..Default::default() });
                        labels.extend(["conv", "conv.out_proj"]);
                    }
                }
                let (im, x, sv) = norm_in(opt(&l.post1));
                ops.push(Op { ty: OP_GEMV, in_mode: im, out_mode: OUT_BF16, n: 2 * ip, k: hp, i0: rk, i1: rw, f0: eps, w: l.w_gate_up.ptr(s),
                              x, y: a!(self.proj), p: [0, 0, a!(l.ln2), 0, 0, 0, 0], s: sv, ..Default::default() });
                ops.push(Op { ty: OP_GEMV, in_mode: IN_SWIGLU, out_mode: out_res, n: hidden, k: ip, w: l.w_down.ptr(s),
                              x: a!(self.proj), y: res_y, ..Default::default() });
                labels.extend(["mlp.gate_up", "mlp.down"]);
                post2 = opt(&l.post2);
            }
            let head = self.lm_head.as_ref().unwrap_or(&self.embed).ptr(s);
            let (im, x, sv) = norm_in(post2);
            ops.push(Op { ty: OP_GEMV, in_mode: im, out_mode: OUT_LOGITS, n: c.vocab as i32, k: hp, i0: rk, i1: rw, f0: eps, w: head,
                          x, y: a!(self.logits), p: [a!(self.tok), a!(self.pos), a!(self.final_norm), a!(pv), a!(pi), a!(done), 0], s: sv,
                          ..Default::default() });
            labels.push("lm_head");
        }

        if c.kpad {
            // Zero-padded K under --hz: BF16 GEMVs keep lane = chunk % 32 (op.i2).
            ops.iter_mut().filter(|o| o.ty == OP_GEMV).for_each(|o| o.i2 = 1);
        }
        // SAFETY: Op is repr(C) plain data.
        // Split-K: the same slice counts as the Huffman layouts (split_slices).
        let part = if self.split > 0 { Some(s.alloc_zeros::<f32>(SPLIT_GMAX * (1 + SPLIT_CMAX * HZ_ROWS))?) } else { None };
        for op in ops.iter_mut().filter(|o| o.ty == OP_GEMV) {
            op.sp = split_slices(op.n as usize, op.k as usize, self.nw, self.split) as i32;
            if op.sp > 0 {
                op.part = part.as_ref().unwrap().device_ptr(s).0;
            }
        }
        // Split-K GEMVs (wide GPUs): BF16 has its own builds (with the split loop next to the
        // usual one the GEMVs spill); the Huffman builds have it.
        // The _sp builds run every GEMV through the split-order loop (whole row groups of 4,
        // K % 256 == 0).
        let gemvs = || ops.iter().filter(|o| o.ty == OP_GEMV);
        let any_split = gemvs().any(|o| o.sp > 0) && gemvs().all(|o| o.n as usize % HZ_ROWS == 0 && o.k % 256 == 0);
        let ptx = match (self.hz, anyk, self.d.sandwich) {
            (false, _, false) if any_split => MEGA_SP_PTX,
            (false, _, true) if any_split => MEGA_SW_SP_PTX,
            (true, false, false) if pk => MEGA_HZ_PK_PTX,
            (true, true, false) if pk => MEGA_HZ_ANYK_PK_PTX,
            (false, _, false) => MEGA_PTX,
            (true, false, false) => MEGA_HZ_PTX,
            (true, true, false) => MEGA_HZ_ANYK_PTX,
            (false, _, true) => MEGA_SW_PTX,
            (true, false, true) => MEGA_HZ_SW_PTX,
            (true, true, true) => MEGA_HZ_ANYK_SW_PTX,
        };
        let m = load_ptx(&ctx, ctx_ptx.unwrap_or(ptx))?;
        let func = m.load_function("mega_step")?;
        // Above 48 KB (Gemma 4 double-wide MLP: 12288 staged floats) dynamic shared memory needs an opt-in.
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0 && per_sm <= 8, "megakernel occupancy {per_sm} blocks per SM");
        let grid = self.sms * per_sm;
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops.as_slice())) };
        let mega = Mega {
            func,
            ops: s.clone_htod(bytes)?,
            nops: ops.len() as i32,
            grid,
            smem,
            bar: s.alloc_zeros(1)?,
            bar_base: 0,
            _pv: pv,
            _pi: pi,
            _done: done,
            // + HZ_TRACE builds: 4 timestamps per op and block from index 4096.
            times: s.alloc_zeros(4096 + ops.len() * grid as usize * 4)?,
            cnts: s.alloc_zeros(ops.len())?,
            timing: false,
            labels,
        };
        self.mega = Some(mega);
        Ok(())
    }

    /// One megakernel step with per-op timing: (label, calls, total ms) by time, and the step total.
    pub fn profile_mega(&mut self, token: u32) -> Result<(Vec<(&'static str, usize, f64)>, f64)> {
        self.stream.memcpy_htod(&[token], &mut self.tok)?;
        self.mega.as_mut().context("megakernel not enabled")?.timing = true;
        self.launch_mega()?;
        self.host_pos += 1;
        let m = self.mega.as_mut().unwrap();
        m.timing = false;
        let t = self.stream.clone_dtoh(&m.times)?;
        if let Ok(path) = std::env::var("AMAF_TRACE") {
            std::fs::write(path, t.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let mut agg: Vec<(&'static str, usize, f64)> = Vec::new();
        for (i, l) in m.labels.iter().enumerate() {
            let ms = (t[i + 1] - t[i]) as f64 / 1e6;
            match agg.iter_mut().find(|a| a.0 == *l) {
                Some(a) => { a.1 += 1; a.2 += ms; }
                None => agg.push((l, 1, ms)),
            }
        }
        agg.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok((agg, (t[m.labels.len()] - t[0]) as f64 / 1e6))
    }

    /// Bytes of all GEMV weights and the embedding as stored in VRAM.
    pub fn weight_bytes(&self) -> usize {
        let l: usize = self.layers.iter().map(|l| {
            let (a, b, _) = l.mixer.mats();
            a.bytes() + b.bytes() + l.w_gate_up.bytes() + l.w_down.bytes()
        }).sum();
        l + self.embed.bytes() + self.lm_head.as_ref().map_or(0, Mat::bytes)
    }

    /// Megakernel grid size and op count, if enabled.
    pub fn mega_info(&self) -> Option<(u32, i32)> {
        self.mega.as_ref().map(|m| (m.grid, m.nops))
    }

    fn launch_mega(&mut self) -> Result<()> {
        let m = self.mega.as_mut().unwrap();
        let cfg = LaunchConfig { grid_dim: (m.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
        unsafe {
            let mut b = self.stream.launch_builder(&m.func);
            b.arg(&m.ops)
                .arg(&m.nops)
                .arg(&mut m.bar)
                .arg(&m.bar_base);
            let null = 0u64;
            if m.timing { b.arg(&mut m.times); } else { b.arg(&null); }
            b.arg(&mut m.cnts);
            b.launch_cooperative(cfg)?;
        }
        m.bar_base += (m.nops as u64 - 1) * m.grid as u64;
        Ok(())
    }

    /// Clear recurrent state and KV position.
    pub fn reset(&mut self) -> Result<()> {
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Delta(d) => {
                    self.stream.memset_zeros(&mut d.conv_state)?;
                    self.stream.memset_zeros(&mut d.ring)?;
                    self.stream.memset_zeros(&mut d.state)?;
                }
                Mixer::Conv(c) => self.stream.memset_zeros(&mut c.ring)?,
                _ => {}
            }
        }
        self.stream.memset_zeros(&mut self.pos)?;
        self.host_pos = 0;
        Ok(())
    }

    /// Feed `token` (or, with `None`, the argmax of the previous step) and
    /// return the greedy next token.
    pub fn step(&mut self, token: Option<u32>) -> Result<u32> {
        ensure!(self.host_pos < self.d.ctx, "context limit {} reached", self.d.ctx);
        if let Some(t) = token {
            self.stream.memcpy_htod(&[t], &mut self.tok)?;
        }
        if self.mega.is_some() {
            self.launch_mega()?;
            self.host_pos += 1;
            return Ok(self.stream.clone_dtoh(&self.tok)?[0]);
        }
        if self.graph.is_none() {
            self.stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = self.enqueue(false);
            let g = self.stream.end_capture(CUgraphInstantiate_flags_enum(0))?;
            r?;
            self.graph = Some(g.context("empty CUDA graph")?);
        }
        self.graph.as_ref().unwrap().launch()?;
        self.host_pos += 1;
        Ok(self.stream.clone_dtoh(&self.tok)?[0])
    }

    /// One step without the graph, timing every kernel. Returns per-name
    /// (calls, total ms, weight bytes) sorted by time, plus the step's total ms.
    pub fn profile_step(&mut self, token: u32) -> Result<(Vec<(&'static str, usize, f64, u64)>, f64)> {
        self.stream.memcpy_htod(&[token], &mut self.tok)?;
        let start = self.stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        let marks = self.enqueue(true)?;
        self.stream.synchronize()?;
        self.host_pos += 1;
        let mut agg: Vec<(&'static str, usize, f64, u64)> = Vec::new();
        let mut prev = &start;
        for (name, bytes, ev) in &marks {
            let ms = prev.elapsed_ms(ev)? as f64;
            match agg.iter_mut().find(|a| a.0 == *name) {
                Some(a) => { a.1 += 1; a.2 += ms; a.3 += bytes; }
                None => agg.push((name, 1, ms, *bytes)),
            }
            prev = ev;
        }
        let total = start.elapsed_ms(prev)? as f64;
        agg.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok((agg, total))
    }

    /// Logits of the last step (f32, bf16-rounded).
    pub fn logits(&self) -> Result<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.logits)?)
    }

    /// KV cache length.
    pub fn context(&self) -> usize {
        self.d.ctx
    }

    pub fn is_u8(&self) -> bool {
        self.embed.is_u8()
    }

    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }
}
