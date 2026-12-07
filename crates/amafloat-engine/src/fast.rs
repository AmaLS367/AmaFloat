//! Hand-written CUDA decode runtime for Qwen3.5 (batch 1).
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

use crate::loader::RawTensor;
use crate::qwen35::Config;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/decode.ptx"));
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
/// Must match MAXT in decode.cu.
pub const MAX_CONTEXT: usize = 8192;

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
}

/// A weight matrix in VRAM: BF16, or Huffman-coded for the megakernel's -DHZ build.
enum Mat {
    Bf(CudaSlice<u16>),
    Hz(HzMat),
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

impl Mat {
    fn bf(&self) -> Result<&CudaSlice<u16>> {
        match self {
            Mat::Bf(w) => Ok(w),
            Mat::Hz(_) => anyhow::bail!("compressed weights run only in the megakernel"),
        }
    }

    /// Kernel argument: the BF16 data, or the HMat descriptor.
    fn ptr(&self, s: &CudaStream) -> u64 {
        match self {
            Mat::Bf(w) => w.device_ptr(s).0,
            Mat::Hz(h) => h.desc.device_ptr(s).0,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Mat::Bf(w) => w.len() * 2,
            Mat::Hz(h) => h.bytes,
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
}

struct Layer {
    mixer: Mixer,
    ln1: CudaSlice<f32>,
    ln2: CudaSlice<f32>,
    w_gate_up: Mat,
    w_down: Mat,
}

pub struct FastModel {
    pub cfg: Config,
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

fn cat(parts: &[Vec<u16>]) -> Vec<u16> {
    parts.concat()
}

fn grid(n: i32, sms: u32) -> LaunchConfig {
    let blocks = (n as u32).div_ceil(ROWS_PER_BLOCK).min(sms * 64);
    LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

impl FastModel {
    /// With `hz`, matrices are Huffman-coded at load time (`HgemvLayout`, slices of
    /// about `AMAF_HZ_GPS` row groups, default 16) and only the megakernel runs.
    pub fn new(cfg: Config, tied: bool, hz: bool, w: &HashMap<String, RawTensor>) -> Result<Self> {
        ensure!(cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "delta kernel assumes 128-dim heads");
        ensure!(cfg.linear_num_key_heads == cfg.linear_num_value_heads, "grouped delta heads not supported yet");
        ensure!(cfg.head_dim <= 256 && cfg.linear_conv_kernel_dim == 4, "unsupported attention/conv shape");

        let ctx = CudaContext::new(0)?;
        // SAFETY: single stream; no cross-stream synchronisation needed.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let m = ctx.load_module(Ptx::from_src(PTX))?;
        let f = |n: &str| m.load_function(n).with_context(|| format!("kernel {n}"));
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
        };
        let sms = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;

        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let bf = |n: &str| g(n)?.bf16();
        let up16 = |v: &[u16]| stream.clone_htod(v);
        let up32 = |v: &[f32]| stream.clone_htod(v);
        let gps: usize = std::env::var("AMAF_HZ_GPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(16);
        // Warps of the megakernel grid (2 blocks of 8 warps per SM), for the slice count.
        let nw: usize = std::env::var("AMAF_HZ_WARPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(sms as usize * 16);
        // rows: also build group offsets, for reading single rows (the embedding).
        let mat_rows = |v: Vec<u16>, k: usize, rows: bool| -> Result<Mat> {
            if !hz {
                return Ok(Mat::Bf(up16(&v)?));
            }
            let n = v.len() / k;
            let g = n / HZ_ROWS;
            let slices = (nw * ((g as f64 / (nw * gps) as f64).round() as usize).max(1)).min(g);
            let l = amafloat_core::hgemv::encode(&v, n, k, HZ_ROWS, slices, HZ_LB)?;
            let (st, off, lo, lut) = (stream.clone_htod(&l.stream)?, stream.clone_htod(&l.slice_off)?, stream.clone_htod(&l.lo)?, stream.clone_htod(&l.lut)?);
            let goff = if rows { Some(stream.clone_htod(&amafloat_core::hgemv::group_offsets(&v, &l, HZ_EVERY)?)?) } else { None };
            let desc = [st.device_ptr(&stream).0, off.device_ptr(&stream).0, lo.device_ptr(&stream).0, lut.device_ptr(&stream).0,
                        slices as u64 | (n as u64) << 32, goff.as_ref().map_or(0, |g| g.device_ptr(&stream).0)];
            let bytes = l.bytes() + goff.as_ref().map_or(0, |g| g.len() * 2);
            Ok(Mat::Hz(HzMat { bytes, desc: stream.clone_htod(&desc)?, _stream: st, _off: off, _lo: lo, _lut: lut, _goff: goff }))
        };
        let mat = |v: Vec<u16>, k: usize| mat_rows(v, k, false);
        let norm1 = |n: &str| -> Result<CudaSlice<f32>> {
            Ok(up32(&g(n)?.f32()?.iter().map(|x| 1.0 + x).collect::<Vec<_>>())?)
        };

        let p = "model.language_model";
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let l = format!("{p}.layers.{i}");
            let mixer = if cfg.layer_types[i] == "linear_attention" {
                let a = format!("{l}.linear_attn");
                let w_in = cat(&[
                    bf(&format!("{a}.in_proj_qkv.weight"))?,
                    bf(&format!("{a}.in_proj_z.weight"))?,
                    bf(&format!("{a}.in_proj_b.weight"))?,
                    bf(&format!("{a}.in_proj_a.weight"))?,
                ]);
                let n_in = (w_in.len() / cfg.hidden_size) as i32;
                let nv = cfg.linear_num_value_heads;
                let conv_dim = 3 * nv * 128;
                Mixer::Delta(DeltaLayer {
                    w_in: mat(w_in, cfg.hidden_size)?,
                    w_out: mat(bf(&format!("{a}.out_proj.weight"))?, nv * 128)?,
                    conv_w: up32(&g(&format!("{a}.conv1d.weight"))?.f32()?)?,
                    neg_a: up32(&g(&format!("{a}.A_log"))?.f32()?.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                    dt_bias: up32(&g(&format!("{a}.dt_bias"))?.f32()?)?,
                    norm_w: up32(&g(&format!("{a}.norm.weight"))?.f32()?)?,
                    conv_state: stream.alloc_zeros(conv_dim * 3)?,
                    ring: stream.alloc_zeros(conv_dim * 4)?,
                    state: stream.alloc_zeros(nv * 128 * 128)?,
                    n_in,
                })
            } else {
                let a = format!("{l}.self_attn");
                let w_in = cat(&[
                    bf(&format!("{a}.q_proj.weight"))?,
                    bf(&format!("{a}.k_proj.weight"))?,
                    bf(&format!("{a}.v_proj.weight"))?,
                ]);
                let n_in = (w_in.len() / cfg.hidden_size) as i32;
                Mixer::Attn(AttnLayer {
                    w_in: mat(w_in, cfg.hidden_size)?,
                    w_out: mat(bf(&format!("{a}.o_proj.weight"))?, nh * hd)?,
                    q_w1: norm1(&format!("{a}.q_norm.weight"))?,
                    k_w1: norm1(&format!("{a}.k_norm.weight"))?,
                    kc: stream.alloc_zeros(nkv * MAX_CONTEXT * hd)?,
                    vc: stream.alloc_zeros(nkv * MAX_CONTEXT * hd)?,
                    n_in,
                })
            };
            layers.push(Layer {
                mixer,
                ln1: norm1(&format!("{l}.input_layernorm.weight"))?,
                ln2: norm1(&format!("{l}.post_attention_layernorm.weight"))?,
                w_gate_up: mat(cat(&[bf(&format!("{l}.mlp.gate_proj.weight"))?, bf(&format!("{l}.mlp.up_proj.weight"))?]), cfg.hidden_size)?,
                w_down: mat(bf(&format!("{l}.mlp.down_proj.weight"))?, cfg.intermediate_size)?,
            });
        }

        let rd = (hd as f64 * cfg.rope_parameters.partial_rotary_factor) as usize;
        let inv_freq: Vec<f32> = (0..rd / 2)
            .map(|i| (1.0 / cfg.rope_parameters.rope_theta.powf(2.0 * i as f64 / rd as f64)) as f32)
            .collect();
        let max_in = layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Delta(d) => d.n_in as usize,
                Mixer::Attn(a) => a.n_in as usize,
            })
            .chain([2 * cfg.intermediate_size])
            .max()
            .unwrap();
        let act_len = (nh * hd).max(cfg.linear_num_value_heads * 128);

        Ok(Self {
            embed: mat_rows(bf(&format!("{p}.embed_tokens.weight"))?, cfg.hidden_size, true)?,
            lm_head: if tied { None } else { Some(mat(bf("lm_head.weight")?, cfg.hidden_size)?) },
            hz,
            final_norm: norm1(&format!("{p}.norm.weight"))?,
            inv_freq: up32(&inv_freq)?,
            h: stream.alloc_zeros(cfg.hidden_size)?,
            proj: stream.alloc_zeros(max_in)?,
            act: stream.alloc_zeros(act_len)?,
            qbuf: stream.alloc_zeros(nh * hd)?,
            logits: stream.alloc_zeros(cfg.vocab_size)?,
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
            cfg,
        })
    }

    /// Enqueue one token step on the stream (captured into the graph). With
    /// `profile`, an event is recorded after each kernel: (name, weight bytes, event).
    fn enqueue(&mut self, profile: bool) -> Result<Vec<(&'static str, u64, CudaEvent)>> {
        let c = &self.cfg;
        let s = &self.stream.clone();
        let mut marks = Vec::new();
        let mut mark = |name: &'static str, bytes: u64| -> Result<()> {
            if profile {
                marks.push((name, bytes, s.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?));
            }
            Ok(())
        };
        let gb = |n: i32, k: i32| n as u64 * k as u64 * 2;
        let hidden = c.hidden_size as i32;
        let eps = c.rms_norm_eps as f32;
        let inter = c.intermediate_size as i32;
        let (nh, nkv, hd) = (c.num_attention_heads as i32, c.num_key_value_heads as i32, c.head_dim as i32);
        let rd = (c.head_dim as f64 * c.rope_parameters.partial_rotary_factor) as i32;
        let maxt = MAX_CONTEXT as i32;
        let scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let nvh = c.linear_num_value_heads as i32;
        let smem = |k: i32| (k as u32) * 4;

        unsafe {
            s.launch_builder(&self.k.embed)
                .arg(self.embed.bf()?)
                .arg(&self.tok)
                .arg(&mut self.h)
                .arg(&hidden)
                .launch(LaunchConfig { grid_dim: (4, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            mark("embed", 0)?;

            for l in &mut self.layers {
                match &mut l.mixer {
                    Mixer::Delta(d) => {
                        let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(d.n_in, self.sms) };
                        s.launch_builder(&self.k.gemv_norm)
                            .arg(d.w_in.bf()?).arg(&self.h).arg(&l.ln1).arg(&eps).arg(&mut self.proj).arg(&d.n_in).arg(&hidden)
                            .launch(cfg)?;
                        mark("delta.in_proj", gb(d.n_in, hidden))?;
                        s.launch_builder(&self.k.delta_mix)
                            .arg(&self.proj).arg(&mut d.conv_state).arg(&d.conv_w).arg(&d.neg_a).arg(&d.dt_bias)
                            .arg(&d.norm_w).arg(&mut d.state).arg(&mut self.act).arg(&nvh).arg(&eps)
                            .launch(LaunchConfig { grid_dim: (nvh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
                        mark("delta.mix", 0)?;
                        let k_out = nvh * 128;
                        let cfg = LaunchConfig { shared_mem_bytes: smem(k_out), ..grid(hidden, self.sms) };
                        s.launch_builder(&self.k.gemv_res)
                            .arg(d.w_out.bf()?).arg(&self.act).arg(&mut self.h).arg(&hidden).arg(&k_out)
                            .launch(cfg)?;
                        mark("delta.out_proj", gb(hidden, k_out))?;
                    }
                    Mixer::Attn(a) => {
                        let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(a.n_in, self.sms) };
                        s.launch_builder(&self.k.gemv_norm)
                            .arg(a.w_in.bf()?).arg(&self.h).arg(&l.ln1).arg(&eps).arg(&mut self.proj).arg(&a.n_in).arg(&hidden)
                            .launch(cfg)?;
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
                        let cfg = LaunchConfig { shared_mem_bytes: smem(k_out), ..grid(hidden, self.sms) };
                        s.launch_builder(&self.k.gemv_res)
                            .arg(a.w_out.bf()?).arg(&self.act).arg(&mut self.h).arg(&hidden).arg(&k_out)
                            .launch(cfg)?;
                        mark("attn.o_proj", gb(hidden, k_out))?;
                    }
                }
                let n_gu = 2 * inter;
                let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(n_gu, self.sms) };
                s.launch_builder(&self.k.gemv_norm)
                    .arg(l.w_gate_up.bf()?).arg(&self.h).arg(&l.ln2).arg(&eps).arg(&mut self.proj).arg(&n_gu).arg(&hidden)
                    .launch(cfg)?;
                mark("mlp.gate_up", gb(n_gu, hidden))?;
                let cfg = LaunchConfig { shared_mem_bytes: smem(inter), ..grid(hidden, self.sms) };
                s.launch_builder(&self.k.gemv_swiglu_res)
                    .arg(l.w_down.bf()?).arg(&self.proj).arg(&mut self.h).arg(&hidden).arg(&inter)
                    .launch(cfg)?;
                mark("mlp.down", gb(hidden, inter))?;
            }

            let vocab = c.vocab_size as i32;
            let head = self.lm_head.as_ref().unwrap_or(&self.embed).bf()?;
            let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(vocab, self.sms) };
            s.launch_builder(&self.k.gemv_norm_f32)
                .arg(head).arg(&self.h).arg(&self.final_norm).arg(&eps).arg(&mut self.logits).arg(&vocab).arg(&hidden)
                .launch(cfg)?;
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
        let c = &self.cfg;
        ensure!(c.head_dim == 256, "megakernel attention assumes head_dim == 256 (= block size)");
        let hidden = c.hidden_size as i32;
        let eps = c.rms_norm_eps as f32;
        let inter = c.intermediate_size as i32;
        // HZ embedding row: x f32, the row bf16, stream words, LUT (hz_row in mega.cu).
        let embed_row = c.hidden_size * 6 + 32 * 4 * (4 * (c.hidden_size / 128) + 3) + 512;
        let smem = (c.intermediate_size.max(c.hidden_size).max(512 + 2 * 8 + 8 * 256).max(600) * 4).max(embed_row) as u32;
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
        let (nh, nkv, hd) = (c.num_attention_heads as i32, c.num_key_value_heads as i32, c.head_dim as i32);
        let rd = (c.head_dim as f64 * c.rope_parameters.partial_rotary_factor) as i32;
        let nvh = c.linear_num_value_heads as i32;
        let kd = (nvh * 128) as u64;
        let mut ops: Vec<Op> = Vec::new();
        let mut labels: Vec<&'static str> = Vec::new();
        for (li, l) in self.layers.iter().enumerate() {
            let (w_in, n_in) = match &l.mixer {
                Mixer::Delta(d) => (d.w_in.ptr(s), d.n_in),
                Mixer::Attn(at) => (at.w_in.ptr(s), at.n_in),
            };
            // in_proj: the first layer reads the embedding row (and seeds h).
            ops.push(if li == 0 {
                Op { ty: OP_GEMV, in_mode: IN_EMBED, out_mode: OUT_BF16, n: n_in, k: hidden, f0: eps, w: w_in, x: self.embed.ptr(s), y: a!(self.proj),
                     p: [a!(self.tok), a!(self.h), a!(l.ln1), 0, 0, 0, 0], ..Default::default() }
            } else {
                Op { ty: OP_GEMV, in_mode: IN_RMS, out_mode: OUT_BF16, n: n_in, k: hidden, f0: eps, w: w_in, x: a!(self.h), y: a!(self.proj),
                     p: [0, 0, a!(l.ln1), 0, 0, 0, 0], ..Default::default() }
            });
            match &l.mixer {
                Mixer::Delta(d) => {
                    ops.push(Op { ty: OP_DELTA, i0: nvh, w: a!(d.state), x: a!(self.proj), y: a!(self.act),
                                  p: [a!(d.ring), a!(d.conv_w), a!(d.neg_a), a!(d.dt_bias), a!(self.pos), 0, 0], ..Default::default() });
                    let z = a!(self.proj) + 3 * kd * 2;
                    ops.push(Op { ty: OP_GEMV, in_mode: IN_GATED, out_mode: OUT_RES, n: hidden, k: nvh * 128, f0: eps, w: d.w_out.ptr(s),
                                  x: a!(self.act), y: a!(self.h), p: [z, a!(d.norm_w), 0, 0, 0, 0, 0], ..Default::default() });
                }
                Mixer::Attn(at) => {
                    ops.push(Op { ty: OP_ATTN, n: MAX_CONTEXT as i32, i0: nh, i1: nkv, i2: rd, f0: eps, f1: 1.0 / (hd as f32).sqrt(),
                                  x: a!(self.proj), y: a!(self.act),
                                  p: [a!(at.q_w1), a!(at.k_w1), a!(self.inv_freq), a!(self.pos), a!(at.kc), a!(at.vc), 0], ..Default::default() });
                    ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_RES, n: hidden, k: nh * hd, w: at.w_out.ptr(s),
                                  x: a!(self.act), y: a!(self.h), ..Default::default() });
                }
            }
            ops.push(Op { ty: OP_GEMV, in_mode: IN_RMS, out_mode: OUT_BF16, n: 2 * inter, k: hidden, f0: eps, w: l.w_gate_up.ptr(s),
                          x: a!(self.h), y: a!(self.proj), p: [0, 0, a!(l.ln2), 0, 0, 0, 0], ..Default::default() });
            ops.push(Op { ty: OP_GEMV, in_mode: IN_SWIGLU, out_mode: OUT_RES, n: hidden, k: inter, w: l.w_down.ptr(s),
                          x: a!(self.proj), y: a!(self.h), ..Default::default() });
        }
        let head = self.lm_head.as_ref().unwrap_or(&self.embed).ptr(s);
        let done = s.alloc_zeros::<u32>(1)?;
        ops.push(Op { ty: OP_GEMV, in_mode: IN_RMS, out_mode: OUT_LOGITS, n: c.vocab_size as i32, k: hidden, f0: eps, w: head,
                      x: a!(self.h), y: a!(self.logits), p: [a!(self.tok), a!(self.pos), a!(self.final_norm), a!(pv), a!(pi), a!(done), 0],
                      ..Default::default() });

        for o in &ops {
            labels.push(match (o.ty, o.in_mode, o.out_mode) {
                (OP_GEMV, IN_EMBED, _) => "in_proj (embed)",
                (OP_GEMV, IN_RMS, OUT_BF16) if o.n == 2 * inter => "mlp.gate_up",
                (OP_GEMV, IN_RMS, OUT_BF16) if o.n > 6000 => "delta.in_proj",
                (OP_GEMV, IN_RMS, OUT_BF16) => "attn.in_proj",
                (OP_GEMV, IN_GATED, _) => "delta.out_proj",
                (OP_GEMV, IN_PLAIN, _) => "attn.o_proj",
                (OP_GEMV, IN_SWIGLU, _) => "mlp.down",
                (OP_GEMV, _, OUT_LOGITS) => "lm_head",
                (OP_DELTA, ..) => "delta.mix",
                (OP_ATTN, ..) => "attn",
                _ => "?",
            });
        }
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
            let (a, b) = match &l.mixer {
                Mixer::Delta(d) => (&d.w_in, &d.w_out),
                Mixer::Attn(at) => (&at.w_in, &at.w_out),
            };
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
        ensure!(self.host_pos < MAX_CONTEXT, "context limit {MAX_CONTEXT} reached");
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

    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }
}
