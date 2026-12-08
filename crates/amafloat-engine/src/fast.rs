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
use crate::loader::RawTensor;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/decode.ptx"));
const HG_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/hgemv.ptx"));
const MEGA_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega.ptx"));
const MEGA_HZ_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/mega_hz.ptx"));
/// Huffman-coded matrices: rows per group (HR in mega.cu) and code length limit.
const HZ_ROWS: usize = 4;
const HZ_LB: u32 = 8;
/// Group offsets of the embedding for random row access: HZ_EVERY in mega.cu.
const HZ_EVERY: usize = 4;
const BLOCK: u32 = 256;
const ROWS_PER_BLOCK: u32 = BLOCK / 32 * 2;
const ARGMAX_PARTS: u32 = 256;
/// Must match MAXT in decode.cu (Qwen3.5 per-op path).
pub const MAX_CONTEXT: usize = 8192;
/// Default KV cache length of Llama-like models.
pub const DEFAULT_CONTEXT: usize = 4096;

/// Model dimensions the kernels need. With Huffman weights, GEMV inputs of a K that
/// is not a multiple of 256 are zero-padded (`hp`, `ip`, `qp`).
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
    /// Qwen3.5 DeltaNet value heads.
    nvh: usize,
    /// Llama-like: attention window (0: none).
    window: usize,
    /// KV cache length.
    ctx: usize,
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

/// Llama-like attention: proj = [q | k | v] (+ bias), optional per-head q/k RMSNorm.
struct StdAttnLayer {
    w_in: Mat,
    w_out: Mat,
    bias: Option<CudaSlice<f32>>,
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
    kc: CudaSlice<u16>,
    vc: CudaSlice<u16>,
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
}

impl Mixer {
    fn mats(&self) -> (&Mat, &Mat, i32) {
        match self {
            Mixer::Delta(d) => (&d.w_in, &d.w_out, d.n_in),
            Mixer::Attn(a) => (&a.w_in, &a.w_out, a.n_in),
            Mixer::Std(a) => (&a.w_in, &a.w_out, a.n_in),
        }
    }
}

struct Layer {
    mixer: Mixer,
    ln1: CudaSlice<f32>,
    ln2: CudaSlice<f32>,
    w_gate_up: Mat,
    w_down: Mat,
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
    // activations
    h: CudaSlice<u16>,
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
    host_pos: usize,
    sms: u32,
}

/// Op table entry, layout shared with `struct Op` in mega.cu.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Op {
    ty: i32,
    in_mode: i32,
    out_mode: i32,
    n: i32,
    k: i32,
    i0: i32,
    i1: i32,
    i2: i32,
    f0: f32,
    f1: f32,
    w: u64,
    x: u64,
    y: u64,
    p: [u64; 7],
}

const OP_GEMV: i32 = 0;
const OP_DELTA: i32 = 1;
const OP_ATTN: i32 = 2;
const OP_ATTN_STD: i32 = 3;
const IN_PLAIN: i32 = 0;
const IN_RMS: i32 = 1;
const IN_SWIGLU: i32 = 2;
const IN_GATED: i32 = 3;
const IN_EMBED: i32 = 4;
const OUT_BF16: i32 = 0;
const OUT_RES: i32 = 1;
const OUT_LOGITS: i32 = 2;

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
        // Huffman GEMV: K a multiple of 256 (zero-padded); plain BF16: K % 8 == 0.
        let kp = |k: usize| if hz { k.next_multiple_of(256) } else { k };
        let d = match arch {
            Arch::Qwen35 { cfg, .. } => {
                ensure!(cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "delta kernel assumes 128-dim heads");
                ensure!(cfg.linear_num_key_heads == cfg.linear_num_value_heads, "grouped delta heads not supported yet");
                ensure!(cfg.head_dim <= 256 && cfg.linear_conv_kernel_dim == 4, "unsupported attention/conv shape");
                let qd = cfg.num_attention_heads * cfg.head_dim;
                ensure!(kp(cfg.hidden_size) == cfg.hidden_size && kp(cfg.intermediate_size) == cfg.intermediate_size && kp(qd) == qd,
                        "Qwen3.5 dims must be multiples of 256 for --hz");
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
                    window: 0,
                    ctx: MAX_CONTEXT,
                }
            }
            Arch::Llama(c) => {
                let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
                ensure!(matches!(hd, 64 | 128 | 256), "attention needs head_dim 64, 128 or 256 (got {hd})");
                ensure!(nh % nkv == 0, "num_attention_heads must be a multiple of num_key_value_heads");
                ensure!(c.hidden_size % 8 == 0 && c.intermediate_size % 8 == 0, "dims must be multiples of 8");
                ensure!(kp(c.hidden_size) <= 4096, "hidden_size > 4096 not supported yet (RMS staging)");
                ensure!(c.vocab_size % HZ_ROWS == 0 || !hz, "vocab_size must be a multiple of {HZ_ROWS} for --hz");
                Dims {
                    llama: true,
                    hidden: c.hidden_size,
                    hp: kp(c.hidden_size),
                    inter: c.intermediate_size,
                    ip: kp(c.intermediate_size),
                    nh,
                    nkv,
                    hd,
                    qp: kp(nh * hd),
                    rd: hd,
                    eps: c.rms_norm_eps as f32,
                    vocab: c.vocab_size,
                    nvh: 0,
                    window: c.sliding_window.unwrap_or(0),
                    ctx: ctx.unwrap_or(DEFAULT_CONTEXT),
                }
            }
        };

        let ctx = CudaContext::new(0)?;
        // SAFETY: single stream; no cross-stream synchronisation needed.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let m = ctx.load_module(Ptx::from_src(PTX))?;
        let mh = ctx.load_module(Ptx::from_src(HG_PTX))?;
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
        // Load one or more row-concatenated matrices (BF16 or 8-bit FP8/INT8). BF16 rows
        // are zero-padded to kp(k_dim) columns, and each part to `part_rows` rows if given.
        let load_mat = |names: &[String], k_dim: usize, rows: bool, part_rows: Option<usize>| -> Result<(Mat, usize)> {
            let first = g(&names[0])?;
            if let Some(dt) = u8_dtype(&first.dtype) {
                ensure!(part_rows.is_none() && kp(k_dim) == k_dim, "8-bit weights need unpadded dims");
                let mut raw = Vec::new();
                let mut scales = Vec::new();
                for name in names {
                    let t = g(name)?;
                    ensure!(t.dtype == first.dtype, "mixed dtypes in concat: {} vs {}", t.dtype, first.dtype);
                    let n_part = t.bytes.len() / k_dim;
                    raw.extend_from_slice(&t.bytes);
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
            let kd = kp(k_dim);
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
            let g_cnt = n / HZ_ROWS;
            let slices = (nw * ((g_cnt as f64 / (nw * gps) as f64).round() as usize).max(1)).min(g_cnt);
            let (l, go) = amafloat_core::hgemv::encode_with_offsets(&v, n, kd, HZ_ROWS, slices, HZ_LB, if rows { HZ_EVERY } else { 0 })?;
            let (st, off, lo, lut) = (stream.clone_htod(&l.stream)?, stream.clone_htod(&l.slice_off)?, stream.clone_htod(&l.lo)?, stream.clone_htod(&l.lut)?);
            let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };
            let desc = [st.device_ptr(&stream).0, off.device_ptr(&stream).0, lo.device_ptr(&stream).0, lut.device_ptr(&stream).0,
                        slices as u64 | (n as u64) << 32, goff.as_ref().map_or(0, |g| g.device_ptr(&stream).0)];
            let bytes = l.bytes() + goff.as_ref().map_or(0, |g| g.len() * 2);
            Ok((Mat::Hz(HzMat { bytes, desc: stream.clone_htod(&desc)?, _stream: st, _off: off, _lo: lo, _lut: lut, _goff: goff }), n))
        };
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
        match arch {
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
                        let conv_dim = 3 * nv * 128;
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
                        w_gate_up,
                        w_down,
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
            Arch::Llama(c) => {
                let hp = d.hp;
                for i in 0..c.num_hidden_layers {
                    let l = format!("model.layers.{i}");
                    let a = format!("{l}.self_attn");
                    let qkv = |s: &str| ["q", "k", "v"].map(|x| format!("{a}.{x}_proj.{s}"));
                    let (w_in, n_in) = load_mat(&qkv("weight"), d.hidden, false, None)?;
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
                    let (w_out, _) = load_mat(&[format!("{a}.o_proj.weight")], nh * hd, false, None)?;
                    let qk = |x: &str| -> Result<Option<CudaSlice<f32>>> {
                        let n = format!("{a}.{x}_norm.weight");
                        if w.contains_key(&n) { Ok(Some(norm_w(&n, hd)?)) } else { Ok(None) }
                    };
                    let mixer = Mixer::Std(StdAttnLayer {
                        w_in,
                        w_out,
                        bias,
                        q_norm: qk("q")?,
                        k_norm: qk("k")?,
                        kc: stream.alloc_zeros(nkv * d.ctx * hd)?,
                        vc: stream.alloc_zeros(nkv * d.ctx * hd)?,
                        n_in: n_in as i32,
                    });
                    let gu_rows = (d.ip != d.inter).then_some(d.ip);
                    let (w_gate_up, _) = load_mat(
                        &[format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")],
                        d.hidden,
                        false,
                        gu_rows,
                    )?;
                    let (w_down, _) = load_mat(&[format!("{l}.mlp.down_proj.weight")], d.inter, false, None)?;
                    layers.push(Layer {
                        mixer,
                        ln1: norm_w(&format!("{l}.input_layernorm.weight"), hp)?,
                        ln2: norm_w(&format!("{l}.post_attention_layernorm.weight"), hp)?,
                        w_gate_up,
                        w_down,
                    });
                }
                inv_freq = up32(&c.inv_freq)?;
                act_len = d.qp;
                embed = load_mat(&["model.embed_tokens.weight".into()], d.hidden, true, None)?.0;
                lm_head = if c.tie_word_embeddings { None } else { Some(load_mat(&["lm_head.weight".into()], d.hidden, false, None)?.0) };
                final_norm = norm_w("model.norm.weight", hp)?;
            }
        }

        let max_in = layers.iter().map(|l| l.mixer.mats().2 as usize).chain([2 * d.ip]).max().unwrap();
        Ok(Self {
            embed,
            lm_head,
            hz,
            final_norm,
            inv_freq,
            h: stream.alloc_zeros(d.hp)?,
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
            host_pos: 0,
            sms,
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
                    Mixer::Std(_) => unreachable!(),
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
        let m = ctx.load_module(Ptx::from_src(ctx_ptx.unwrap_or(if self.hz { MEGA_HZ_PTX } else { MEGA_PTX })))?;
        let func = m.load_function("mega_step")?;
        let c = self.d.clone();
        ensure!(c.llama || c.hd == 256, "megakernel attention assumes head_dim == 256 (= block size)");
        let (hidden, hp) = (c.hidden as i32, c.hp as i32);
        let eps = c.eps;
        let ip = c.ip as i32;
        // HZ embedding row: x f32, the row bf16, stream words, LUT (hz_row in mega.cu).
        let embed_row = c.hp * 6 + 32 * 4 * (4 * (c.hp / 128) + 3) + 512;
        // attn_std_op: 512 + 64 + 2048 floats; attn_op / delta_op fit in that too.
        let smem = (c.ip.max(c.hp).max(512 + 64 + 2048) * 4).max(embed_row) as u32;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0, "megakernel does not fit on an SM");
        let grid = self.sms * per_sm;
        let s = &self.stream;
        let pv = s.alloc_zeros::<f32>(grid as usize)?;
        let pi = s.alloc_zeros::<i32>(grid as usize)?;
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
        let kd = (nvh * 128) as u64;
        // RMS ops: i0 = true K (padding), i1 = transformers RMSNorm rounding (Llama-like).
        let (rk, rw) = if c.llama { (hidden, 1) } else { (0, 0) };
        let mut ops: Vec<Op> = Vec::new();
        let mut labels: Vec<&'static str> = Vec::new();
        for (li, l) in self.layers.iter().enumerate() {
            let (w_in, _, n_in) = l.mixer.mats();
            let bias = if let Mixer::Std(at) = &l.mixer { opt(&at.bias) } else { 0 };
            // in_proj: the first layer reads the embedding row (and seeds h).
            ops.push(if li == 0 {
                Op { ty: OP_GEMV, in_mode: IN_EMBED, out_mode: OUT_BF16, n: n_in, k: hp, i0: rk, i1: rw, f0: eps, w: w_in.ptr(s), x: self.embed.ptr(s), y: a!(self.proj),
                     p: [a!(self.tok), a!(self.h), a!(l.ln1), 0, 0, 0, bias], ..Default::default() }
            } else {
                Op { ty: OP_GEMV, in_mode: IN_RMS, out_mode: OUT_BF16, n: n_in, k: hp, i0: rk, i1: rw, f0: eps, w: w_in.ptr(s), x: a!(self.h), y: a!(self.proj),
                     p: [0, 0, a!(l.ln1), 0, 0, 0, bias], ..Default::default() }
            });
            labels.push(match (li, &l.mixer) {
                (0, _) => "in_proj (embed)",
                (_, Mixer::Delta(_)) => "delta.in_proj",
                _ => "attn.in_proj",
            });
            match &l.mixer {
                Mixer::Delta(d) => {
                    ops.push(Op { ty: OP_DELTA, i0: nvh, w: a!(d.state), x: a!(self.proj), y: a!(self.act),
                                  p: [a!(d.ring), a!(d.conv_w), a!(d.neg_a), a!(d.dt_bias), a!(self.pos), 0, 0], ..Default::default() });
                    let z = a!(self.proj) + 3 * kd * 2;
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
                    ops.push(Op { ty: OP_ATTN_STD, n: c.ctx as i32, k: c.window as i32, i0: nh, i1: nkv, i2: hd, f0: eps,
                                  f1: 1.0 / (hd as f32).sqrt(), x: a!(self.proj), y: a!(self.act),
                                  p: [opt(&at.q_norm), opt(&at.k_norm), a!(self.inv_freq), a!(self.pos), a!(at.kc), a!(at.vc), 0],
                                  ..Default::default() });
                    ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_RES, n: hidden, k: c.qp as i32, w: at.w_out.ptr(s),
                                  x: a!(self.act), y: a!(self.h), ..Default::default() });
                    labels.extend(["attn", "attn.o_proj"]);
                }
            }
            ops.push(Op { ty: OP_GEMV, in_mode: IN_RMS, out_mode: OUT_BF16, n: 2 * ip, k: hp, i0: rk, i1: rw, f0: eps, w: l.w_gate_up.ptr(s),
                          x: a!(self.h), y: a!(self.proj), p: [0, 0, a!(l.ln2), 0, 0, 0, 0], ..Default::default() });
            ops.push(Op { ty: OP_GEMV, in_mode: IN_SWIGLU, out_mode: OUT_RES, n: hidden, k: ip, w: l.w_down.ptr(s),
                          x: a!(self.proj), y: a!(self.h), ..Default::default() });
            labels.extend(["mlp.gate_up", "mlp.down"]);
        }
        let head = self.lm_head.as_ref().unwrap_or(&self.embed).ptr(s);
        let done = s.alloc_zeros::<u32>(1)?;
        ops.push(Op { ty: OP_GEMV, in_mode: IN_RMS, out_mode: OUT_LOGITS, n: c.vocab as i32, k: hp, i0: rk, i1: rw, f0: eps, w: head,
                      x: a!(self.h), y: a!(self.logits), p: [a!(self.tok), a!(self.pos), a!(self.final_norm), a!(pv), a!(pi), a!(done), 0],
                      ..Default::default() });
        labels.push("lm_head");

        // SAFETY: Op is repr(C) plain data.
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
            if let Mixer::Delta(d) = &mut l.mixer {
                self.stream.memset_zeros(&mut d.conv_state)?;
                self.stream.memset_zeros(&mut d.ring)?;
                self.stream.memset_zeros(&mut d.state)?;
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
