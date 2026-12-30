//! Hand-written CUDA decode runtime (batch 1) for Qwen3.5 and Llama-like models.
//!
//! Llama-like models (`crate::llama`) run only in the persistent megakernel.
//!
//! Every buffer is preallocated and the whole token step (embedding -> 24 layers
//! -> lm_head -> argmax -> pos += 1) is captured once into a CUDA graph. The step
//! reads the token and position from device memory, so consecutive steps chain on
//! the GPU without host work in between.

mod bitsplit;
pub use bitsplit::SplitStats;
pub mod dory;
mod lanes;
mod offload;
pub(crate) mod pipeline;
use crate::bitsplit::SplitMode;
use crate::kvz::{self, Layout};
pub use crate::snapshot::Snapshot;
use crate::snapshot::{KvRows, SnapReader, StateBuf};
pub(crate) use offload::available_ram;
pub use pipeline::Pipeline;
use pipeline::Shard;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys::{CUevent_flags, CUgraphInstantiate_flags_enum, CUstreamCaptureMode};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::Arch;
use crate::llama::{Family, LayerKind};
use crate::loader::RawTensor;
use crate::offload::{Offload, OffloadMode};
use crate::sampling::Choose;
use crate::spec::accept;
use cudarc::driver::sys as cu;

/// Compute capability the embedded PTX targets (build.rs); the driver JITs it for newer GPUs.
pub(crate) const PTX_ARCH: &str = env!("AMAF_PTX_ARCH");

/// The GPU must be at least the PTX target (sm_75 with CUDA 13, sm_70 with CUDA 12, sm_60 with
/// `AMAF_PTX_ARCH=60`).
pub(crate) fn check_device(ctx: &CudaContext) -> Result<()> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let cap = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? * 10 + ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    let need: i32 = PTX_ARCH.parse()?;
    let name = ctx.name().unwrap_or_default();
    ensure!(
        cap >= need,
        "{name} is sm_{cap}, this build needs sm_{need}+{}",
        match cap {
            70.. => " (sm_70 works with a CUDA 12 toolkit)",
            60.. => " (Pascal: build with a CUDA 12 toolkit and AMAF_PTX_ARCH=60, or use the Vulkan build)",
            _ => " (CUDA needs sm_60 or newer; the Vulkan build may work)",
        }
    );
    Ok(())
}

/// Pascal: run a small BF16 GEMM before relying on cuBLAS for it (batched prefill, DFlash).
/// Never tried on such a GPU, so both an error and wrong values count as unsupported.
pub(crate) fn check_bf16_gemm(ctx: &CudaContext, s: &Arc<CudaStream>) -> Result<()> {
    if std::env::var_os("AMAF_CHECK_GEMM").is_none() && ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? >= 7 {
        return Ok(());
    }
    use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
    const N: usize = 16;
    // Small integers: exact in BF16, and so are the sums in f32.
    let val = |i: usize, m: usize| ((i * m) % 7) as f32 - 3.0;
    let bf = |m: usize| (0..N * N).map(|i| (val(i, m).to_bits() >> 16) as u16).collect::<Vec<u16>>();
    let (w, x) = (s.clone_htod(&bf(3))?, s.clone_htod(&bf(5))?);
    let mut y = s.alloc_zeros::<f32>(N * N)?;
    let blas = cudarc::cublas::CudaBlas::new(s.clone())?;
    let (n, one, zero) = (N as i32, 1.0f32, 0.0f32);
    // SAFETY: three N x N buffers of the element types passed.
    unsafe {
        cudarc::cublas::result::gemm_ex(
            *blas.handle(),
            cublasOperation_t::CUBLAS_OP_T,
            cublasOperation_t::CUBLAS_OP_N,
            n,
            n,
            n,
            &one as *const f32 as *const _,
            w.device_ptr(s).0 as *const _,
            cudaDataType::CUDA_R_16BF,
            n,
            x.device_ptr(s).0 as *const _,
            cudaDataType::CUDA_R_16BF,
            n,
            &zero as *const f32 as *const _,
            y.device_ptr_mut(s).0 as *mut _,
            cudaDataType::CUDA_R_32F,
            n,
            cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
        .context("cuBLAS has no BF16 GEMM for this GPU")?;
    }
    let ok = s.clone_dtoh(&y)?.iter().enumerate().all(|(i, &v)| v == (0..N).map(|k| val(i % N * N + k, 3) * val(i / N * N + k, 5)).sum::<f32>());
    ensure!(ok, "the cuBLAS BF16 GEMM is wrong on this GPU");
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
// Megakernel builds (build.rs), by name: mega[_hz[_anyk]][_sw|_pk][_sp][_kvz].
// _hz: Huffman-coded weights (_anyk: also GEMVs with K % 256 != 0, slower general loop);
// _sw: sandwich-norm models (LFM3, Gemma 4): their GEMV variants and the conv op; _pk: SwiGLU
// MLP input staged as packed bf16, for intermediate sizes above `PK_IP` (f32 > 48 KB); _sp:
// BF16 with split-K GEMVs; _kvz: KVZ caches.
include!(concat!(env!("OUT_DIR"), "/mega_ptx.rs"));
/// Prefill attention on tensor cores (sm_80+).
const FATTN_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/fattn.ptx"));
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
pub use crate::DEFAULT_CONTEXT;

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
    /// Factor on cos and sin of the gated attention's RoPE (YaRN; else 1).
    rope_scale: f32,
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
    /// Passes over the layer stack per token (Nanbeige 4.3 loops; else 1).
    loops: usize,
    /// OP_ATTN_STD RoPE bits (Phi-3: rotary dims << 16; llama::Config::rope_mode).
    rope_mode: i32,
    /// Muse Glimmer: post-norm eps (IN_SANDWICH f2), logit multiplier (lm_head f3), tanh
    /// softcap (lm_head i4), weightless embedding norm (IN_EMBED i1 bit 1) and q / k norms
    /// rounded twice (bf16(bf16(x * inv) * w)) under once-rounded hidden norms.
    muse: Option<(f32, f32, i32)>,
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
    hgemv8_lb10: CudaFunction,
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
    /// Of a layer a looped model visits repeatedly; `true` in its first visit.
    Shared(Arc<Mat>, bool),
    Hz(HzMat),
    U8(U8Mat),
    Hz8(Hz8Mat),
    /// BF16 in host RAM, read over PCIe (`--offload`).
    Host(offload::HostMat),
    /// In host RAM, multiplied by the CPU (`--offload-mode cpu | cpu-hz`).
    Cpu(Arc<offload::CpuMat>),
    /// High bits in VRAM, low ones in host RAM (`--bit-split`).
    Split(Box<bitsplit::SplitMat>),
}

/// Device copy of an `HgemvLayout`; `desc` is `struct HMat` of mega.cu.
struct HzMat {
    _stream: Option<CudaSlice<u32>>,
    _off: CudaSlice<u32>,
    _lo: Option<CudaSlice<u8>>,
    /// `--offload`: the stream and the low bytes, in mapped host memory.
    _pin: Option<Pinned>,
    _lut: CudaSlice<u16>,
    _goff: Option<CudaSlice<u16>>,
    /// Slices (v2: `off` has 2 entries per slice).
    slices: usize,
    desc: CudaSlice<u64>,
    bytes: usize,
    /// Rows (incl. padding), K and split layout: for the prefill dequant.
    n: usize,
    k: usize,
    split: bool,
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
            Mat::Shared(m, _) => m.bf(),
            Mat::Hz(_) => anyhow::bail!("compressed BF16 weights run only in the megakernel"),
            Mat::Host(_) | Mat::Cpu(_) => anyhow::bail!("offloaded layers run only in the megakernel"),
            Mat::Split(_) => anyhow::bail!("bit-split weights run only in the megakernel"),
            Mat::U8(_) | Mat::Hz8(_) => anyhow::bail!("8-bit matrix cannot be used as BF16"),
        }
    }

    fn is_u8(&self) -> bool {
        match self {
            Mat::Shared(m, _) => m.is_u8(),
            _ => matches!(self, Mat::U8(_) | Mat::Hz8(_)),
        }
    }

    /// The matrix itself, through `Shared`.
    fn inner(&self) -> &Mat {
        match self {
            Mat::Shared(m, _) => m.inner(),
            m => m,
        }
    }

    /// Kernel argument: the BF16 data, or the HMat descriptor.
    fn ptr(&self, s: &CudaStream) -> u64 {
        match self {
            Mat::Bf(w) => w.device_ptr(s).0,
            Mat::Shared(m, _) => m.ptr(s),
            Mat::Hz(h) => h.desc.device_ptr(s).0,
            Mat::U8(u) => u.data.device_ptr(s).0,
            Mat::Hz8(h) => h.stream.device_ptr(s).0,
            Mat::Host(h) => h.pin.dev,
            Mat::Cpu(c) => c.id(),
            Mat::Split(m) => m.hz.desc.device_ptr(s).0,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Mat::Bf(w) => w.len() * 2,
            Mat::Shared(m, first) => {
                if *first {
                    m.bytes()
                } else {
                    0
                }
            }
            Mat::Hz(h) => h.bytes,
            Mat::U8(u) => u.bytes,
            Mat::Hz8(h) => h.bytes,
            Mat::Host(h) => h.n * h.k * 2,
            Mat::Cpu(c) => c.bytes(),
            Mat::Split(m) => m.hz.bytes,
        }
    }
}

/// How this model's BF16 matrices go to VRAM.
#[derive(Clone, Copy)]
struct MatLayout {
    hz: bool,
    hz2: bool,
    compact: bool,
    nw: usize,
    gps: usize,
    split: usize,
    /// Where the matrices go (None: VRAM).
    host: Option<OffloadMode>,
    /// `--bit-split`: what stays in VRAM.
    bits: Option<SplitMode>,
}

impl MatLayout {
    fn slices_for(self, n: usize, k: usize) -> usize {
        let g_cnt = n / HZ_ROWS;
        let want = (self.nw * ((g_cnt as f64 / (self.nw * self.gps) as f64).round() as usize).max(1)).min(g_cnt);
        amafloat_core::hgemv::best_slices(n, k, HZ_ROWS, want, self.nw)
    }

    /// A BF16 matrix (row-major, K = kd) as uploaded: BF16, or Huffman-coded under --hz
    /// (`rows`: with row offsets for embedding lookups).
    fn upload(self, stream: &Arc<CudaStream>, v: Vec<u16>, kd: usize, rows: bool) -> Result<(Mat, usize)> {
        let Self { hz, hz2, compact, nw, split, host, .. } = self;
        let n = v.len() / kd;
        if let Some(bits) = self.bits {
            return Ok((Mat::Split(Box::new(bitsplit::SplitMat::new(stream, v, kd, rows, self, bits)?)), n));
        }
        let host = host.filter(|_| !rows && !offload::keep_in_vram(v.len()));
        if let Some(mode) = host.filter(|&m| !hz || m != OffloadMode::Pcie) {
            return Ok((offload::host_mat(v, kd, mode)?, n));
        }
        if !hz {
            return Ok((Mat::Bf(stream.clone_htod(&v)?), n));
        }
        ensure!(kd >= 256, "--hz needs K >= 256 (got {kd})");
        let sp = if rows { 0 } else { split_slices(n, kd, nw, split) };
        let slices = if sp > 0 { sp } else { self.slices_for(n, kd) };
        let every = if rows { HZ_EVERY } else { 0 };
        let (st, off, lo, lut, go) = if hz2 {
            use amafloat_core::hgemv2;
            let (l, go) = if sp > 0 {
                (hgemv2::encode_split(&v, n, kd, sp)?, Vec::new())
            } else {
                hgemv2::encode_with_offsets(&v, n, kd, slices, hgemv2::Alpha::Hi, 8, 1, every)?
            };
            let mut meta = l.meta();
            let go = if compact && let Some(packed) = hgemv2::pack_anchors(&go) {
                if std::env::var_os("AMAF_HZ_STATS").is_some() {
                    eprintln!("HZ2 packed anchors: {} bytes", packed.len() * 2);
                }
                for m in meta.as_chunks_mut::<2>().0 {
                    m[1] |= hgemv2::PACKED_ANCHORS;
                }
                packed
            } else {
                go
            };
            let lut = stream.clone_htod(&l.lut_u16_rev())?;
            (l.stream, stream.clone_htod(&meta)?, l.lo, lut, go)
        } else {
            use amafloat_core::hgemv;
            let (l, go) = if sp > 0 {
                (hgemv::encode_split(&v, n, kd, HZ_ROWS, sp, HZ_LB)?, Vec::new())
            } else {
                hgemv::encode_with_offsets(&v, n, kd, HZ_ROWS, slices, HZ_LB, every)?
            };
            (l.stream, stream.clone_htod(&l.slice_off)?, l.lo, stream.clone_htod(&l.lut)?, go)
        };
        let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };
        let words: &[u8] = bytemuck::cast_slice(&st);
        let (st_d, lo_d, pin) = if host.is_some() {
            let at = words.len().next_multiple_of(256);
            let pin = Pinned::from_parts(&[(0, words), (at, &lo)])?;
            (None, None, Some((pin, at as u64)))
        } else {
            (Some(stream.clone_htod(&st)?), Some(stream.clone_htod(&lo)?), None)
        };
        let desc = [
            pin.as_ref().map_or_else(|| st_d.as_ref().unwrap().device_ptr(stream).0, |(p, _)| p.dev),
            off.device_ptr(stream).0,
            pin.as_ref().map_or_else(|| lo_d.as_ref().unwrap().device_ptr(stream).0, |(p, at)| p.dev + at),
            lut.device_ptr(stream).0,
            slices as u64 | (n as u64) << 32,
            goff.as_ref().map_or(0, |g| g.device_ptr(stream).0),
        ];
        // Count device payload including guard words, packed metadata and descriptor.
        let bytes = (st.len() + off.len()) * 4 + lo.len() + (lut.len() + go.len()) * 2 + std::mem::size_of_val(&desc);
        Ok((
            Mat::Hz(HzMat {
                bytes,
                desc: stream.clone_htod(&desc)?,
                _stream: st_d,
                _off: off,
                _lo: lo_d,
                _pin: pin.map(|p| p.0),
                _lut: lut,
                _goff: goff,
                slices,
                n,
                k: kd,
                split: sp > 0,
            }),
            n,
        ))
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
    /// Sigmoid output gate, rows after v in w_in (OP_ATTN_STD i4): 0 none, 1 per head
    /// (LFM3), 2 per channel (Muse Glimmer).
    gate: i32,
    /// head_dim of this layer (Gemma 4: global layers differ).
    hd: usize,
    /// Rows per head of kc / vc: the context, or fewer in a ring (`ring_rows`).
    rows: usize,
    /// Gemma 4: KV of this earlier layer (w_in = q only; kc / vc unused).
    donor: Option<usize>,
    /// KV caches of the later passes (Nanbeige loops): pass p > 0 uses kv_loops[p - 1].
    kv_loops: Vec<(CudaSlice<u16>, CudaSlice<u16>)>,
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
    proj: Option<Mat>,
    norm: CudaSlice<f32>,
    boundary_scale: f32,
    // One mirror per external donor, shared by all its local consumers.
    mirrors: HashMap<usize, (CudaSlice<u16>, CudaSlice<u16>)>,
    /// embed_tokens_per_layer, pinned host memory mapped for the device (`--bit-split`: the rows
    /// in use, read from the file).
    table: Option<Pinned>,
    ple_file: Option<bitsplit::PleFile>,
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

// SAFETY: an owned allocation, written only through `&mut self`; the driver frees it on any thread.
unsafe impl Send for Pinned {}
// SAFETY: as above.
unsafe impl Sync for Pinned {}

impl Pinned {
    /// A copy of `b`.
    pub(crate) fn from_bytes(b: &[u8]) -> Result<Self> {
        Self::from_parts(&[(0, b)])
    }

    /// `len` zero bytes.
    pub(crate) fn zeroed(len: usize) -> Result<Self> {
        let mut me = Self::from_parts(&[(len, &[])])?;
        me.bytes_mut(len).fill(0);
        Ok(me)
    }

    /// Copies of byte ranges at ascending offsets, the last one ending the buffer.
    pub(crate) fn from_parts(parts: &[(usize, &[u8])]) -> Result<Self> {
        let len = parts.iter().map(|(at, b)| at + b.len()).max().unwrap_or(0);
        let mut host = std::ptr::null_mut();
        // SAFETY: plain driver calls; the context is current (bound by the caller).
        unsafe { cu::cuMemHostAlloc(&mut host, len.max(1), cu::CU_MEMHOSTALLOC_DEVICEMAP).result()? };
        let mut me = Self { host, dev: 0 };
        for (at, b) in parts {
            // SAFETY: host points to len >= at + b.len() writable bytes we own.
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), (host as *mut u8).add(*at), b.len()) };
        }
        let mut dev = 0;
        // SAFETY: host was allocated with DEVICEMAP.
        unsafe { cu::cuMemHostGetDevicePointer_v2(&mut dev, host, 0).result()? };
        me.dev = dev;
        Ok(me)
    }

    /// The host address (source of async copies: page-locked).
    pub(crate) fn host_ptr(&self) -> *mut std::ffi::c_void {
        self.host
    }

    /// The host bytes.
    pub(crate) fn bytes(&self, len: usize) -> &[u8] {
        // SAFETY: as `bytes_mut`.
        unsafe { std::slice::from_raw_parts(self.host as *const u8, len) }
    }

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
        let mut me = Self { host, dev: 0 }; // frees the buffer on early return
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
    /// f32 [hidden][16]: B * x of the last 16 positions, slot = pos % 16 (16 > 8 taps: a
    /// speculative verify's rejected tokens never overwrite a slot still read).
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

/// Qwen3.5 multi-token-prediction head (`mtp.*`, loaded when the weights include it): drafts
/// for `verify`. Its ops follow the lm_head in every table, fed the token the lm_head chose
/// and the final-normed hidden state (prefill: the next prompt token), so its KV cache covers
/// every position; entry i (hidden i, token i + 1) sits at slot i + 1. The draft lm_head is the
/// embedding's first `vocab` rows (BPE ids are roughly in frequency order).
struct MtpHead {
    fc_e: Mat,
    fc_h: Mat,
    norm_e: CudaSlice<f32>,
    norm_h: CudaSlice<f32>,
    attn: AttnLayer,
    ln1: CudaSlice<f32>,
    ln2: CudaSlice<f32>,
    w_gate_up: Mat,
    w_down: Mat,
    norm: CudaSlice<f32>,
    head: Mat,
    vocab: usize,
    /// Draft after each token of a table (verify: SPEC_T), its throwaway position counters,
    /// and the decode table's draft logits.
    mtok: CudaSlice<u32>,
    mpos: CudaSlice<i32>,
    dlogits: CudaSlice<f32>,
    /// Draft chain (decode build): steps from ctok[0] and the residual in `tmp`; ctok[k] is
    /// draft k + 1, cpos the position of its MTP entry. Built on first use: (ops, nops, cnts).
    ctok: CudaSlice<u32>,
    cpos: CudaSlice<i32>,
    chain: Option<(CudaSlice<u8>, i32, CudaSlice<u32>)>,
    /// `chain` with a first step from the final hidden state in `h`: the drafts after a token
    /// in ctok[0] that is not the one the lm_head chose. ctok[k] is draft k.
    redo: Option<(CudaSlice<u8>, i32, CudaSlice<u32>)>,
    /// The last run's draft.
    src: Option<MtpSrc>,
}

/// Where the last run left what the MTP head goes on from (device addresses).
#[derive(Clone, Copy)]
struct MtpSrc {
    /// The head's residual, and the index of its draft in mtok.
    tmp: u64,
    i: usize,
    /// The model's final hidden state, and the token the lm_head chose after it.
    h: u64,
    tok: u64,
}

/// Longest draft chain of `FastModel::mtp_drafts`.
const MTP_CHAIN: usize = 3;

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

    /// Whether it has a state that every token changes (a KV cache is indexed by position).
    fn recurrent(&self) -> bool {
        matches!(self, Mixer::Delta(_) | Mixer::Conv(_))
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
    /// SenseNova-Loop: the hyper-connections around both blocks.
    mhc: Option<MhcLayer>,
    /// MLP width (Gemma 4: double-wide in KV-shared layers).
    inter: usize,
    ple: Option<PleLayer>,
}

/// mHC routers of a layer: (weight, bias) of the mixer's and the MLP's, shared by its visits.
struct MhcLayer {
    routers: Arc<[(CudaSlice<f32>, CudaSlice<f32>); 2]>,
    /// The first / last mHC layer of a pass: the streams start / end here.
    first: bool,
    last: bool,
    iterations: i32,
}

/// A matrix of a layer that a variant can replace.
#[derive(Clone, Copy)]
enum Slot {
    In,
    Out,
    GateUp,
    Down,
}

impl Layer {
    fn slot_mut(&mut self, s: Slot) -> Result<&mut Mat> {
        Ok(match (s, &mut self.mixer) {
            (Slot::GateUp, _) => &mut self.w_gate_up,
            (Slot::Down, _) => &mut self.w_down,
            (Slot::In, Mixer::Std(a)) => &mut a.w_in,
            (Slot::Out, Mixer::Std(a)) => &mut a.w_out,
            (Slot::In, Mixer::Conv(c)) => &mut c.w_in,
            (Slot::Out, Mixer::Conv(c)) => &mut c.w_out,
            _ => anyhow::bail!("no such matrix in this layer"),
        })
    }
}

pub struct FastModel {
    mat_layout: MatLayout,
    /// Variants of the weights: the matrices that differ, swapped into the layers when active.
    variants: Vec<Vec<(usize, Slot, Mat)>>,
    variant: Option<usize>,
    /// LFM3 without column padding: what `add_variant` handles.
    lfm3: bool,
    d: Dims,
    _ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    k: Kernels,
    layers: Vec<Layer>,
    shard: Shard,
    // Sandwich norms fuse the previous layer's post-FFN norm into the
    // next projection. Keep its small scale vector on the receiving GPU.
    boundary_norm: Option<CudaSlice<f32>>,
    embed: Option<Mat>,
    lm_head: Option<Mat>,
    /// GEMV weights (and the embedding) are Huffman-coded: megakernel only.
    hz: bool,
    hz2: bool,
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
    /// Layers on the CPU: the tables cut around their GEMVs.
    cpu_plan: Option<offload::CpuPlan>,
    prefill: Option<Prefill>,
    /// Split-K partial sums of the megakernel's GEMVs (`Op::part`).
    split_part: Option<CudaSlice<f32>>,
    /// `--bit-split`: the truncated draft model and the exact pass.
    split_bits: Option<Box<bitsplit::Split>>,
    /// Decode attention split over idle blocks: counters and partial results.
    attn_part: Option<CudaSlice<f32>>,
    /// prefill_setup ran (it may have left `prefill` unset).
    pf_tried: bool,
    /// Layer captures for draft models (`enable_capture`): unrolled layer ids, the rows of
    /// the last decode step / verify (`[token][id][hidden]`) and of the last prefill chunk.
    cap_ids: Vec<usize>,
    cap_step: Option<CudaSlice<u16>>,
    cap_pf: Option<CudaSlice<u16>>,
    /// DFlash draft model fed the captures (`attach_dflash`).
    dflash: Option<Box<crate::dflash::Dflash>>,
    /// Gemma 4 assistant (`attach_assistant`), and where the last step or verify left the hidden
    /// state it starts from, with the position after it.
    assist: Option<Box<crate::assist::Assistant>>,
    assist_src: Option<(u64, usize)>,
    /// With the assistant: the 2-token verify build, for a single draft.
    spec_pair: Option<Spec>,
    /// Staged GEMV inputs a verify keeps in shared memory at most (`set_spec_xcap`).
    spec_xcap: Option<usize>,
    /// Speculative verify (`verify`), set up on first use (`spec_tried`).
    spec: Option<Spec>,
    spec_tried: bool,
    /// Several sequences (`enable_lanes`).
    lanes: Option<lanes::Lanes>,
    gemma: Option<GemmaState>,
    mtp: Option<MtpHead>,
    /// KVZ caches requested (`new`); the pool exists once the megakernel is loaded.
    kvz_on: bool,
    kvz: Option<KvzPool>,
    host_pos: usize,
    ring_pos: RingPos,
    sms: u32,
    /// Warps the slice counts are sized for, and the split-K factor (0: off).
    nw: usize,
    split: usize,
}

/// Device addresses of the activation buffers an op table runs on (`mega_ops`).
#[derive(Clone, Copy, Default)]
struct Acts {
    h: u64,
    h2: u64,
    tmp: u64,
    proj: u64,
    act: u64,
    logits: u64,
    tok: u64,
    pos: u64,
    raw: u64,
    buf: u64,
    /// MTP head (`MtpHead`): draft output, its position counter, draft logits (0: no draft head).
    mtok: u64,
    mpos: u64,
    dlog: u64,
    /// Layer captures (`enable_capture`): rows `[layer][hidden]` of this token (0: none).
    cap: u64,
    /// `--bit-split`: a projection row per recurrent layer (`keep_row`), for replaying their
    /// states (0: they use `proj`).
    keep: u64,
}

impl Acts {
    fn of(m: &FastModel) -> Self {
        let s = &m.stream;
        let p = |x: &CudaSlice<u16>| x.device_ptr(s).0;
        Acts {
            h: p(&m.h),
            h2: p(&m.h2),
            tmp: p(&m.tmp),
            proj: p(&m.proj),
            act: p(&m.act),
            logits: m.logits.device_ptr(s).0,
            tok: m.tok.device_ptr(s).0,
            pos: m.pos.device_ptr(s).0,
            raw: m.gemma.as_ref().map_or(0, |g| p(&g.raw)),
            buf: m.gemma.as_ref().map_or(0, |g| p(&g.buf)),
            mtok: m.mtp.as_ref().map_or(0, |t| t.mtok.device_ptr(s).0),
            mpos: m.mtp.as_ref().map_or(0, |t| t.mpos.device_ptr(s).0),
            dlog: m.mtp.as_ref().map_or(0, |t| t.dlogits.device_ptr(s).0),
            cap: m.cap_step.as_ref().map_or(0, |c| c.device_ptr(s).0),
            keep: 0,
        }
    }
}

/// Batched prefill (`FastModel::prefill`): per prompt token a copy of the op table on its
/// own activation buffers; GEMVs of `t` tokens run as stage -> GEMM -> finish.
struct Prefill {
    t: usize,
    blas: cudarc::cublas::CudaBlas,
    stage: CudaFunction,
    finish: CudaFunction,
    dequant: CudaFunction,
    delta: Option<(CudaFunction, CudaFunction)>,
    attn: CudaFunction,
    attn_q: CudaFunction,
    conv: Option<CudaFunction>,
    mhc: Option<CudaFunction>,
    /// Tensor-core attention kernels (fattn.cu) and their dynamic shared memory, by `PfStep::Attn::fa`.
    fa: Vec<(CudaFunction, u32)>,
    /// Scaled q of every token and head (pf_attn_kq).
    q: CudaSlice<f32>,
    /// The tables, grouped (see `steps`).
    ops: CudaSlice<u8>,
    /// With lanes: the tables on the host, and the lane whose caches they use.
    host: Vec<Op>,
    lane: usize,
    steps: Vec<PfStep>,
    cnts: CudaSlice<u32>,
    /// Per token: input id and position.
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    _acts: Vec<CudaSlice<u16>>,
    x: CudaSlice<u16>,
    y: CudaSlice<f32>,
    /// Decoded Huffman matrix (empty without --hz).
    w: CudaSlice<u16>,
}

/// Where a prefill GEMM's matrix comes from.
#[derive(Clone)]
enum PfMat {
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
    fn shape(&self) -> Option<(usize, usize)> {
        match self {
            PfMat::Vram => None,
            PfMat::Hz(_, n, k, _) | PfMat::Host(_, n, k) => Some((*n, *k)),
            PfMat::Cpu(c) => Some((c.n, c.k)),
            PfMat::Split(p) => Some(p.shape()),
        }
    }
}

enum PfStep {
    /// Ops `[at, at + t)` = one GEMV per token; `w`: BF16 data or HMat in VRAM.
    Gemm { at: usize, n: i32, k: i32, w: u64, src: PfMat },
    /// `m` consecutive non-GEMV ops per token, token-major from `at`: one mega_step launch.
    Seq { at: usize, m: usize },
    /// One DeltaNet op per token from `at`: pf_delta over `items` (value heads x 4), then
    /// pf_delta_ring over `conv` channels.
    Delta { at: usize, items: u32, conv: u32 },
    /// One attention op per token from `at`: pf_attn writes k / v of every token, then attends.
    /// `fa`: index into `Prefill::fa` (tensor cores), else pf_attn_q with `qw` queries per warp.
    Attn { at: usize, nh: u32, nkv: u32, hd: u32, qw: u32, fa: Option<usize> },
    /// One mHC op per token from `at`: pf_mhc, a block per token.
    Mhc { at: usize },
    /// One LFM3 conv op per token from `at`: pf_conv, a thread per channel.
    Conv { at: usize, ch: u32 },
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
    /// Verify tables (`Spec`): byte stride between the tokens' activation regions.
    pub(crate) ts: i64,
    /// IN_SANDWICH post-norm eps (0: f0); OUT_LOGITS multiplier before the softcap (0: none).
    pub(crate) f2: f32,
    pub(crate) f3: f32,
    /// Verify tables: global staging of tokens `xg_t ..` of a GEMV whose inputs do not fit in
    /// shared memory (per block: `(SPEC_T - xg_t) * K` bf16), 0: all in shared memory.
    pub(crate) xg: u64,
    pub(crate) xg_t: i32,
    pub(crate) xg_pad: i32,
}

/// mega.cu SPLIT_GMAX / SPLIT_CMAX: row groups and slices per group of a split-K GEMV.
pub(crate) const SPLIT_GMAX: usize = 4096;
pub(crate) const SPLIT_CMAX: usize = 64;

/// Split-K for a GEMV with fewer row groups than warps (wide GPUs: H100 has 2112 warps,
/// a 4096-row matrix 1024 groups, half the warps idle): `factor * warps` equal slices of
/// its 256-wide column blocks, so every warp gets work; 0 = whole row groups per slice.
/// Used when whole groups would leave more than AMAF_HZ_SPLIT_TOL % (default 10) of the
/// warps idle. With more groups than warps it does not pay (RTX 3050: Qwen3.5 -5 %): the
/// SMs stay busy, only some warps get one group more. The same choice in the BF16 and
/// Huffman runs keeps their sums identical. `factor` 0 disables (AMAF_HZ_SPLIT).
fn split_slices(n: usize, k: usize, warps: usize, factor: usize) -> usize {
    if factor == 0 || !k.is_multiple_of(256) || !n.is_multiple_of(HZ_ROWS) {
        return 0;
    }
    let (g, nu) = (n / HZ_ROWS, k / 256);
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (tol, minv) = (env("AMAF_HZ_SPLIT_TOL", 10), env("AMAF_HZ_SPLIT_MINV", 2));
    if g >= warps || warps.saturating_mul(100) <= g.saturating_mul(100usize.saturating_add(tol)) || g > SPLIT_GMAX || nu + 1 > SPLIT_CMAX {
        return 0;
    }
    warps.saturating_mul(factor).min(g * nu / minv.max(1)).max(g)
}

/// hz_embed (mega.cu hz_row): the row, its stream words, the Huffman table.
pub(crate) fn hz_row_smem(k: usize) -> u32 {
    (k * 2 + 32 * 4 * ((4 * k / 8).div_ceil(32) * 2 + 5) + 512) as u32
}

/// fa_* (fattn.cu): dynamic shared memory of 64 query rows + K and V tiles of `kt` keys.
fn fa_smem(hd: u32, kt: u32) -> u32 {
    (64 + 2 * kt) * (hd + 8) * 2
}

/// pf_attn_q (mega.cu): dynamic shared memory of a block of 8 warps x `qw` queries.
fn pf_attn_smem(hd: u32, qw: u32) -> u32 {
    (8 * qw * hd + 32 * (hd / 2 + 2) + 32 * hd / 2) * 4
}
/// Prefill (mega.cu): pos += 1, tok = feed[pos] in place of lm_head.
pub(crate) const OP_FEED: i32 = 15;
pub(crate) const OP_GEMV: i32 = 0;
pub(crate) const OP_DELTA: i32 = 1;
const OP_ATTN: i32 = 2;
const OP_ATTN_STD: i32 = 3;
/// Most blocks one head of a decode attention is split over (mega.cu attn_parts).
const ATTN_PARTS: usize = 8;
const OP_CONV: i32 = 4;
const OP_ATTN_G: i32 = 6;
const OP_PLE: i32 = 7;
/// Nanbeige loops: y = bf16(w * bf16(x * inv)) over i0 of k (p2 = w, i1 bit 0: two roundings),
/// or with i2 = 1 a plain copy y = x; block 0 writes.
const OP_NORM: i32 = 16;
/// SenseNova-Loop hyper-connections around a block (mega.cu mhc_op).
const OP_MHC: i32 = 17;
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

/// u16 elements of one K or V cache: bf16 [nkv][ctx][hd], or KVZ planes (kvz.cuh:
/// 1.5 hd + 8 bytes per row; rows wider than 256 as sub-rows of 256, kvz_cache).
fn kv_len(nkv: usize, ctx: usize, hd: usize, kvz: bool) -> usize {
    let sub = if hd > 256 { hd / 256 } else { 1 };
    if kvz { nkv * sub * ctx * (hd / sub * 3 / 2 + 8) / 2 } else { nkv * ctx * hd }
}

/// Positions written past `host_pos` at most: drafts under check and the tokens that fill a pass.
const RING_SLACK: usize = 64;

/// Tokens per prefill chunk. `decode`: every matrix is decoded or copied once per chunk, so longer
/// chunks amortize it (BF16 in VRAM gains nothing).
fn prefill_len(decode: bool) -> usize {
    std::env::var("AMAF_PREFILL_T").ok().and_then(|v| v.parse().ok()).unwrap_or(if decode { 1024 } else { 512 }).max(1)
}

/// KV rows per head of a layer with this attention window (0: none). A windowed layer keeps the
/// position p in row p % rows (kvz.cuh): the window, a prefill chunk (its K / V are all written
/// before its first token attends) and `RING_SLACK`. `chunk` None: no rings.
fn ring_rows(window: usize, ctx: usize, chunk: Option<usize>) -> usize {
    match chunk {
        Some(t) if window > 0 => ctx.min(window + t + RING_SLACK),
        _ => ctx,
    }
}

/// What the KV rings of a sequence hold, besides its position.
#[derive(Clone, Copy, Default)]
struct RingPos {
    /// The oldest position restored from a snapshot.
    from: usize,
    /// The highest position before a rewind.
    high: usize,
}

/// KVZ overflow pool (rows with more than three escapes, stored raw; kvz.cuh) and the modules
/// whose globals point at it. The kernels bump-allocate it. Decode: the host keeps an upper
/// bound of the use (`used`) and grows the pool before a step could exceed it. Prefill chunks
/// (worst case far too large to reserve) are checked afterwards: if the pool ran out, the
/// counter holds what the chunk needed; the pool grows and the chunk runs again.
pub(crate) struct KvzPool {
    pool: CudaSlice<u8>,
    /// Capacity and upper bound of use, in 16-byte units.
    cap: usize,
    pub(crate) used: usize,
    pub(crate) mods: Vec<Arc<CudaModule>>,
    /// Most units one decode step can allocate (a prefill token: fewer).
    pub(crate) step: usize,
    /// Units in use after the last reset or restore, when none were stale.
    live: usize,
}

impl KvzPool {
    /// A pool of `cap` units (AMAF_KVZ_POOL overrides it) for decode steps of up to `step` units.
    pub(crate) fn new(s: &Arc<CudaStream>, step: usize, cap: usize) -> Result<Self> {
        // AMAF_KVZ_POOL: initial capacity in 16-byte units (tests of the regrow paths).
        let cap = std::env::var("AMAF_KVZ_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(cap);
        Ok(KvzPool { pool: s.alloc_zeros::<u8>(cap * 16)?, cap, used: 0, mods: Vec::new(), step, live: 0 })
    }

    // get_global uses the current CUDA context before the stream copy binds it.
    fn set_globals(&self, s: &Arc<CudaStream>, m: &Arc<CudaModule>) -> Result<()> {
        s.context().bind_to_thread()?;
        let ptr = self.pool.device_ptr(s).0;
        s.memcpy_htod(&ptr.to_le_bytes(), &mut m.get_global("g_kvz_pool", s)?)?;
        s.memcpy_htod(&(self.cap as u32).to_le_bytes(), &mut m.get_global("g_kvz_cap", s)?)?;
        s.memcpy_htod(&1i32.to_le_bytes(), &mut m.get_global("g_kvz", s)?)?;
        Ok(())
    }

    pub(crate) fn add_module(&mut self, s: &Arc<CudaStream>, m: Arc<CudaModule>) -> Result<()> {
        self.set_globals(s, &m)?;
        self.mods.push(m);
        Ok(())
    }

    /// (units allocated, error flag) as the writing module (the first) has them.
    pub(crate) fn counters(&self, s: &Arc<CudaStream>) -> Result<(usize, u32)> {
        s.context().bind_to_thread()?;
        let m = &self.mods[0];
        let (mut c, mut e) = ([0u8; 4], [0u8; 4]);
        s.memcpy_dtoh(&m.get_global("g_kvz_cnt", s)?, &mut c)?;
        s.memcpy_dtoh(&m.get_global("g_kvz_err", s)?, &mut e)?;
        Ok((u32::from_le_bytes(c) as usize, u32::from_le_bytes(e)))
    }

    /// Capacity at least `units` (the first `keep` units are copied).
    pub(crate) fn grow(&mut self, s: &Arc<CudaStream>, units: usize, keep: usize) -> Result<()> {
        if units <= self.cap {
            return Ok(());
        }
        let cap = (self.cap * 2).max(units);
        let mut pool = s.alloc_zeros::<u8>(cap * 16)?;
        if keep > 0 {
            s.memcpy_dtod(&self.pool.slice(..keep * 16), &mut pool.slice_mut(..keep * 16))?;
        }
        self.pool = pool;
        self.cap = cap;
        for m in &self.mods {
            self.set_globals(s, m)?;
        }
        Ok(())
    }

    /// Before a launch that may allocate `need` units.
    pub(crate) fn reserve(&mut self, s: &Arc<CudaStream>, need: usize) -> Result<()> {
        if self.used + need <= self.cap {
            self.used += need;
            return Ok(());
        }
        let (cnt, err) = self.counters(s)?;
        ensure!(err == 0, "KVZ overflow pool exhausted (a bug: the host reserves ahead)");
        self.grow(s, cnt + need + self.step * 16, cnt)?;
        self.used = cnt + need;
        Ok(())
    }

    /// Module `to` continues where module `from` left the pool's counters.
    pub(crate) fn copy_counters(&self, s: &Arc<CudaStream>, from: &Arc<CudaModule>, to: &Arc<CudaModule>) -> Result<()> {
        s.context().bind_to_thread()?;
        for g in ["g_kvz_cnt", "g_kvz_err"] {
            let src = from.get_global(g, s)?;
            s.memcpy_dtod(&src, &mut to.get_global(g, s)?)?;
        }
        Ok(())
    }

    pub(crate) fn set_counters(&self, s: &Arc<CudaStream>, cnt: usize) -> Result<()> {
        s.context().bind_to_thread()?;
        let m = &self.mods[0];
        s.memcpy_htod(&(cnt as u32).to_le_bytes(), &mut m.get_global("g_kvz_cnt", s)?)?;
        s.memcpy_htod(&[0u8; 4], &mut m.get_global("g_kvz_err", s)?)?;
        Ok(())
    }

    pub(crate) fn reset(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        s.context().bind_to_thread()?;
        for m in &self.mods {
            s.memcpy_htod(&[0u8; 4], &mut m.get_global("g_kvz_cnt", s)?)?;
            s.memcpy_htod(&[0u8; 4], &mut m.get_global("g_kvz_err", s)?)?;
        }
        self.used = 0;
        self.live = 0;
        Ok(())
    }

    /// The rows in use.
    pub(crate) fn read(&self, s: &Arc<CudaStream>) -> Result<Vec<u16>> {
        let (cnt, err) = self.counters(s)?;
        ensure!(err == 0, "KVZ overflow pool exhausted (a bug: the host reserves ahead)");
        let mut b = vec![0u16; cnt * kvz::UNIT];
        if cnt > 0 {
            s.memcpy_dtoh(&self.pool.slice(..cnt * 16), bytemuck::cast_slice_mut(&mut b))?;
        }
        Ok(b)
    }

    /// Replace the pool's rows (its first `keep` values are those of `rows` already).
    pub(crate) fn write(&mut self, s: &Arc<CudaStream>, rows: &[u16], keep: usize) -> Result<()> {
        let (cnt, kept) = (rows.len() / kvz::UNIT, keep / kvz::UNIT);
        self.grow(s, cnt + self.step * 16, kept)?;
        if cnt > kept {
            s.memcpy_htod(bytemuck::cast_slice::<u16, u8>(&rows[keep..]), &mut self.pool.slice_mut(kept * 16..cnt * 16))?;
        }
        self.set_counters(s, cnt)?;
        self.used = cnt;
        self.live = cnt;
        Ok(())
    }

    /// Rewinds (and lanes that start over) leave the rows they drop in the pool: more stale rows
    /// than others?
    pub(crate) fn stale(&self, s: &Arc<CudaStream>) -> Result<bool> {
        let limit = 2 * self.live + self.step * 16;
        Ok(self.used > limit && self.counters(s)?.0 > limit)
    }

    /// Keep only the rows that `caches` (address, layout, rows in use) name, and return them.
    /// They must be all the K and V caches in use: the others' headers point nowhere afterwards.
    pub(crate) fn compact(&mut self, s: &Arc<CudaStream>, caches: &[(u64, Layout, usize)]) -> Result<Vec<u16>> {
        s.synchronize()?;
        let old = self.read(s)?;
        s.synchronize()?;
        let (mut pool, mut moved) = (Vec::new(), Vec::new());
        for &(cache, l, p) in caches.iter().filter(|c| c.2 > 0) {
            for h in 0..l.heads {
                let (at, n) = l.ranges(h, p)[2];
                let (at, mut meta) = (cache + at as u64, vec![0u8; n]);
                // SAFETY: the headers of rows 0..p of a live cache; `meta` holds as many bytes.
                unsafe { cu::cuMemcpyDtoH_v2(meta.as_mut_ptr().cast(), at, n).result()? };
                if l.remap(&mut meta, &old, &mut pool)? {
                    moved.push((at, meta));
                }
            }
        }
        // Nothing is changed before all of it is known to be readable.
        for (at, meta) in &moved {
            // SAFETY: as above; the GPU is idle.
            unsafe { cu::cuMemcpyHtoD_v2(*at, meta.as_ptr().cast(), meta.len()).result()? };
        }
        self.write(s, &pool, 0)?;
        s.synchronize()?;
        Ok(pool)
    }
}

/// The byte ranges of positions `p` of head `h` of a K or V cache (KVZ: from 0), in order. Two
/// where they wrap around a ring (`l.ctx` rows).
fn row_ranges(l: Layout, h: usize, p: std::ops::Range<usize>, kvz: bool) -> Vec<(usize, usize)> {
    if kvz {
        return l.ranges(h, p.end).to_vec();
    }
    let (row, at) = (l.hd * 2, p.start % l.ctx);
    let first = p.len().min(l.ctx - at);
    vec![((h * l.ctx + at) * row, first * row), (h * l.ctx * row, (p.len() - first) * row)]
}

/// Append the rows of positions `p` of every head of a K or V cache to `out`, KVZ ones (`pool`:
/// their overflow rows) as plain rows. `copy` reads a byte range of the cache.
pub(crate) fn save_rows(
    stream: &CudaStream,
    l: Layout,
    p: std::ops::Range<usize>,
    pool: Option<&[u16]>,
    out: &mut Vec<KvRows>,
    mut copy: impl FnMut(std::ops::Range<usize>, &mut [u16]) -> Result<()>,
) -> Result<()> {
    for h in 0..l.heads {
        let ranges = row_ranges(l, h, p.clone(), pool.is_some());
        let mut buf = vec![0u16; ranges.iter().map(|r| r.1 / 2).sum()];
        let mut rest = &mut buf[..];
        for (at, n) in ranges {
            let (a, b) = rest.split_at_mut(n / 2);
            rest = b;
            if n > 0 {
                copy(at..at + n, a)?;
            }
        }
        stream.synchronize()?;
        let data = match pool {
            Some(pool) => l.decode(bytemuck::cast_slice(&buf), pool)?,
            None => buf,
        };
        out.push(KvRows { hd: l.hd, data });
    }
    Ok(())
}

/// Write the KV buffers `s[*i..]` back to a cache (`save_rows`). `pool`: a KVZ cache, its
/// overflow rows are appended. `copy` writes a byte range of the cache. Returns the first position
/// they hold.
pub(crate) fn restore_rows(
    stream: &CudaStream,
    l: Layout,
    s: &SnapReader,
    i: &mut usize,
    mut pool: Option<&mut Vec<u16>>,
    mut copy: impl FnMut(std::ops::Range<usize>, &[u16]) -> Result<()>,
) -> Result<usize> {
    let mut from = 0;
    for h in 0..l.heads {
        let mut rows = s.kv(*i)?;
        *i += 1;
        let n = rows.len() / l.hd;
        ensure!(n <= s.pos() && n <= l.ctx, "snapshot: {n} KV rows at position {}", s.pos());
        from = s.pos() - n;
        let ranges = row_ranges(l, h, from..s.pos(), pool.is_some());
        if let Some(pool) = pool.as_deref_mut() {
            rows = l.encode(&rows, pool).into();
        }
        let mut rest = &rows[..];
        for (at, n) in ranges {
            let (a, b) = rest.split_at(n / 2);
            rest = b;
            if n > 0 {
                copy(at..at + n, a)?;
            }
        }
        // The copies read `rows`.
        stream.synchronize()?;
    }
    Ok(from)
}

struct Mega {
    passes: Vec<pipeline::Phase>,
    /// The build's name (build.rs), e.g. `mega_hz2_anyk`.
    build: String,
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
    /// Prefill table: the same ops, but lm_head replaced by OP_FEED (`feed` = prompt ids by position).
    pre_ops: CudaSlice<u8>,
    pre_nops: i32,
    /// `hz_embed`: a row of a compressed embedding.
    embed_row: Option<CudaFunction>,
    /// `ops` and `pre_ops` on the host (lanes repoint their caches).
    host: (Vec<Op>, Vec<Op>),
    feed: CudaSlice<u32>,
    /// Batched prefill kernels of the same build: pf_stage, pf_finish, pf_dequant, and
    /// (not in the sandwich builds) pf_delta, pf_delta_ring.
    pf: (CudaFunction, CudaFunction, CudaFunction, Option<(CudaFunction, CudaFunction)>, CudaFunction, CudaFunction, Option<CudaFunction>),
    /// Batched prefill of the mHC ops (the plain builds).
    pf_mhc: Option<CudaFunction>,
}

/// Speculative verify: one megakernel launch runs `t` tokens (the `_spec` builds: every GEMV
/// reads its weights once for all of them, in the decode order, so each token's logits are
/// bit-identical to a decode step's). Per token an activation region (`ts` bytes: h, h2,
/// tmp, proj, act, logits, argmax partials); the non-GEMV ops run token by token in order.
struct Spec {
    phases: Vec<pipeline::Phase>,
    ts: usize,
    offsets: Vec<usize>,
    t: usize,
    func: CudaFunction,
    ops: CudaSlice<u8>,
    /// `ops` on the host, and the token each belongs to (None: a GEMV or DeltaNet op, for all).
    host: Vec<Op>,
    who: Vec<Option<usize>>,
    /// Offset of the logits in a token's region.
    logits: usize,
    nops: i32,
    grid: u32,
    smem: u32,
    cnts: CudaSlice<u32>,
    _region: CudaSlice<u8>,
    _split_part: Option<CudaSlice<f32>>,
    /// Global staging of the GEMVs beyond shared memory (`Op::xg`).
    _xg: Option<CudaSlice<u8>>,
    module: Arc<CudaModule>,
    /// Input ids; lm_head overwrites each with the argmax after it.
    tok: CudaSlice<u32>,
    /// Positions (lm_head increments them; rewritten every verify).
    pos: CudaSlice<i32>,
    /// DeltaNet layers: (layer, states after tokens 0 .. t - 2, rings after tokens 0 .. t - 1);
    /// the last token's state is written to the layer's own.
    snaps: Vec<(usize, CudaSlice<f32>, CudaSlice<f32>)>,
    /// Per token: its MTP residual (the region's tmp) and final hidden state.
    mtp_tmp: Vec<(u64, u64)>,
    /// AMAF_SPEC_PROF: per-op timestamps and labels, summed over verifies.
    prof: Option<(CudaSlice<u64>, Vec<&'static str>, Vec<f64>, usize)>,
}

/// Tokens per verify of the `_spec` builds (mega.cu SPEC_T).
pub const SPEC_T: usize = 4;
/// Most tokens per verify the capture rows hold (`cap_step`).
pub(crate) const CAP_TOKENS: usize = 16;

/// Which capture rows `FastModel::captures` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapBuf {
    /// The last decode step (row 0) or verify (a row per checked token).
    Step,
    /// The last batched prefill chunk (a row per prompt token of the chunk).
    Prefill,
}

/// `FastModel::state_views`.
fn states_of(layers: &mut [Layer]) -> Vec<&mut CudaSlice<f32>> {
    let mut v = Vec::new();
    for l in layers {
        match &mut l.mixer {
            Mixer::Delta(d) => v.extend([&mut d.ring, &mut d.state]),
            Mixer::Conv(c) => v.push(&mut c.ring),
            _ => {}
        }
    }
    v
}

fn grid(n: i32, sms: u32) -> LaunchConfig {
    let blocks = (n as u32).div_ceil(ROWS_PER_BLOCK).min(sms * 64);
    LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (BLOCK, 1, 1), shared_mem_bytes: 0 }
}

impl FastModel {
    /// With `hz`, matrices are Huffman-coded at load time (`HgemvLayout`, slices of
    /// about `AMAF_HZ_GPS` row groups, default 16) and only the megakernel runs.
    /// `ctx`: KV cache length of Llama-like models (default `DEFAULT_CONTEXT`).
    /// `kvz`: lossless compressed KV caches (kvz.cuh; Llama-like models, Gemma 4, Qwen3.5; megakernel only).
    pub fn new(arch: &Arch, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        Self::new_shard(arch, hz, kvz, ctx, w, Shard::default(), None, None)
    }

    /// `new` with the last layers in host RAM.
    pub fn new_offload(arch: &Arch, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>, o: Option<Offload>) -> Result<Self> {
        Self::new_shard(arch, hz, kvz, ctx, w, Shard::default(), o, None)
    }

    /// `new` with bit-split weights (`--bit-split`): `bits` says what stays in VRAM, the rest goes to
    /// host RAM. `enable_split` after `enable_mega`.
    pub fn new_split(arch: &Arch, ctx: Option<usize>, w: &HashMap<String, RawTensor>, bits: SplitMode) -> Result<Self> {
        let vocab = match arch {
            Arch::Llama(c) => c.vocab_size,
            Arch::Qwen35 { cfg, .. } => cfg.vocab_size,
            _ => anyhow::bail!("--bit-split: Llama-like and Qwen3.5 models only"),
        };
        ensure!(vocab % HZ_ROWS == 0, "--bit-split: vocab_size must be a multiple of {HZ_ROWS}");
        let values: usize = w.values().filter(|t| t.shape.len() == 2 && t.file.is_none()).map(|t| t.shape.iter().product::<usize>()).sum();
        bitsplit::check_host_ram((values as f64 * bits.host_bits() / 8.0) as usize)?;
        Self::new_shard(arch, false, false, ctx, w, Shard::default(), None, Some(bits))
    }

    /// Set up the draft and the exact pass of a `new_split` model.
    pub fn enable_split(&mut self, opt: crate::bitsplit::BitSplit) -> Result<()> {
        ensure!(self.mat_layout.bits == Some(opt.mode) && self.mega.is_some(), "enable_split needs a new_split model after enable_mega");
        self.split_setup(opt)
    }

    fn new_shard(
        arch: &Arch,
        hz: bool,
        kvz: bool,
        ctx: Option<usize>,
        w: &HashMap<String, RawTensor>,
        shard: Shard,
        off: Option<Offload>,
        bits: Option<SplitMode>,
    ) -> Result<Self> {
        ensure!(!kvz || matches!(arch, Arch::Llama(_) | Arch::Qwen35 { .. }), "--kvz: not for this model yet");
        let mut d = match arch {
            Arch::Qwen4(_) => anyhow::bail!("qwen4 runs in fast_q4::Q4Fast"),
            Arch::Dory(_) => anyhow::bail!("dory2 runs in fast::dory::DoryFast"),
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
                    rd: cfg.rotary_dim(),
                    rope_scale: cfg.rope()?.1,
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
                    loops: 1,
                    rope_mode: 0,
                    muse: None,
                }
            }
            Arch::Llama(c) => {
                let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
                ensure!(matches!(hd, 64 | 96 | 128 | 256), "attention needs head_dim 64, 96, 128 or 256 (got {hd})");
                // Gemma 4: widest layer (global head_dim, double-wide MLP).
                let (hd_max, inter_max) =
                    c.gemma.as_ref().map_or((hd, c.intermediate_size), |g| (*g.layer_hd.iter().max().unwrap(), *g.layer_inter.iter().max().unwrap()));
                if let Some(g) = &c.gemma {
                    ensure!(g.layer_hd.iter().all(|&h| h == 256 || h == 512), "Gemma 4 attention needs head_dim 256 or 512");
                    ensure!(g.ple_dim == 256, "Gemma 4 per-layer input width {} != 256", g.ple_dim);
                }
                ensure!(nh % nkv == 0, "num_attention_heads must be a multiple of num_key_value_heads");
                ensure!(c.loops == 1 || c.family == Family::Llama, "looped layer stacks need the pre-norm Llama path");
                ensure!(c.hidden_size % 8 == 0 && c.intermediate_size % 8 == 0, "dims must be multiples of 8");
                // RMS staging: K <= 4096, 8192 in the sandwich builds (mega.cu XCH).
                let hmax = if c.family == Family::Llama { 4096 } else { 8192 };
                ensure!(c.hidden_size <= hmax, "hidden_size > {hmax} not supported yet (RMS staging)");
                if let Some(m) = &c.muse {
                    ensure!(m.softcap == m.softcap.round() && m.softcap >= 0.0, "Muse Glimmer: non-integer logit softcap {}", m.softcap);
                }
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
                    rope_scale: 1.0,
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
                    loops: c.loops,
                    rope_mode: c.rope_mode(),
                    muse: c.muse.as_ref().map(|m| (m.post_eps as f32, m.output_multiplier, m.softcap as i32)),
                }
            }
        };

        let ctx = CudaContext::new(shard.device)?;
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
            hgemv8_lb10: fh("hgemv8_lb10")?,
            hgemv8_lb12: fh("hgemv8_lb12")?,
            pgemv8: fh("pgemv8")?,
            rms_norm_bf16: fh("rms_norm_bf16")?,
            swiglu_bf16: fh("swiglu_bf16")?,
            embed_u8: fh("embed_u8")?,
            embed_hz8: fh("embed_hz8")?,
        };
        let sms = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;

        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let up32 = |v: &[f32]| stream.clone_htod(v);
        let gps: usize = std::env::var("AMAF_HZ_GPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(16);
        // Warps of the megakernel grid (2 blocks of 8 warps per SM), for the slice count.
        let nw: usize = std::env::var("AMAF_HZ_WARPS").ok().map(|v| v.parse()).transpose()?.unwrap_or(sms as usize * 16);
        ensure!(nw > 0 && gps > 0 && nw.checked_mul(gps).is_some(), "invalid AMAF_HZ_WARPS or AMAF_HZ_GPS");
        // Split-K needs K % 256 == 0 in every GEMV of the model (no padding, no native
        // K % 256 != 0 layout: their builds lack it).
        // Select the layout once, before uploading any matrices.
        // HZ2 (paired streams) is the default; AMAF_HZ2=0 falls back to HZ v1.
        let hz2 = hz && std::env::var("AMAF_HZ2").map_or(true, |v| v != "0");
        let compact = hz2 && std::env::var("AMAF_HZ2_ANCHORS").is_ok_and(|v| v == "1");
        let split: usize =
            if [d.hp, d.ip, d.qp].iter().all(|k| k % 256 == 0) { std::env::var("AMAF_HZ_SPLIT").ok().map(|v| v.parse()).transpose()?.unwrap_or(1) } else { 0 };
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
        let slices_for = |n: usize, k: usize| MatLayout { hz, hz2, compact, nw, gps, split, host: None, bits }.slices_for(n, k);
        let lay = MatLayout { hz, hz2, compact, nw, gps, split, host: None, bits };
        // Set for each layer in turn; what is loaded after the layers goes to VRAM.
        let place = std::cell::Cell::new(None);
        // KV rings for layers with an attention window. AMAF_KV_RING=0: the whole context (A/B).
        let ring = (!kvz && !shard.split() && std::env::var("AMAF_KV_RING").map_or(true, |v| v != "0")).then(|| prefill_len(hz || off.is_some()));
        let rows_of = |i: usize| match arch {
            Arch::Llama(c) => match c.layers.get(i) {
                Some(&LayerKind::Attn { window, .. }) => ring_rows(window, d.ctx, ring),
                _ => d.ctx,
            },
            _ => d.ctx,
        };
        let mut placer = offload::Placer::new(off, arch, w, hz, |i| match arch {
            Arch::Qwen4(_) | Arch::Dory(_) => 0,
            Arch::Qwen35 { cfg, .. } if cfg.layer_types[i] == "linear_attention" => d.nvh * 128 * 128 * 4 + (2 * d.nkh + d.nvh) * 128 * 7 * 4,
            Arch::Qwen35 { .. } => kv_len(d.nkv, MAX_CONTEXT, d.hd, kvz) * 4,
            Arch::Llama(c) => match (&c.layers.get(i), &c.gemma) {
                (Some(LayerKind::Conv), _) => 0,
                (_, Some(g)) if g.kv_donor[i].is_some() => 0,
                (_, Some(g)) => kv_len(d.nkv, rows_of(i), g.layer_hd[i], kvz) * 4,
                _ => kv_len(d.nkv, rows_of(i), d.hd, kvz) * 4 * d.loops,
            },
        })?;
        let from_bf16 = |v: Vec<u16>, kd: usize, rows: bool| MatLayout { host: place.get(), ..lay }.upload(&stream, v, kd, rows);
        // BF16 matrices, columns zero-padded from k_dim to kd.
        let load_mat_k = |names: &[String], k_dim: usize, kd: usize, rows: bool, part_rows: Option<usize>| -> Result<(Mat, usize)> {
            let first = g(&names[0])?;
            if let Some(dt) = u8_dtype(&first.dtype) {
                ensure!(off.is_none(), "--offload: BF16 weights only");
                ensure!(part_rows.is_none() && (!hz || k_dim.is_multiple_of(256)), "8-bit Huffman weights need K % 256 == 0");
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
                    return Ok((Mat::U8(U8Mat { data: stream.clone_htod(&raw)?, val_lut: val_lut_d, scale: scale_d, slices: slices as i32, bytes }), n));
                }
                let (l, go) = amafloat_core::hgemv::encode_u8_with_offsets(&raw, dt, n, k_dim, HZ_ROWS, slices, 0, if rows { HZ_EVERY } else { 0 })?;
                let st = stream.clone_htod(&l.stream)?;
                let off = stream.clone_htod(&l.slice_off)?;
                let lut = stream.clone_htod(&l.lut)?;
                let goff = if rows { Some(stream.clone_htod(&go)?) } else { None };
                let bytes = l.bytes() + scales.len() * 4 + goff.as_ref().map_or(0, |g| g.len() * 2);
                return Ok((Mat::Hz8(Hz8Mat { stream: st, off, lut, val_lut: val_lut_d, scale: scale_d, goff, slices: slices as i32, lb: l.lb, bytes }), n));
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
            from_bf16(v, kd, rows)
        };
        let load_mat = |names: &[String], k_dim: usize, rows: bool, part_rows: Option<usize>| load_mat_k(names, k_dim, k_dim, rows, part_rows);
        // Qwen3.5 zero-centred norm weights (1 + w); Llama-like weights as they are,
        // zero-padded to hp.
        let norm1 = |n: &str| -> Result<CudaSlice<f32>> { Ok(up32(&g(n)?.f32()?.iter().map(|x| 1.0 + x).collect::<Vec<_>>())?) };
        let norm_w = |n: &str, len: usize| -> Result<CudaSlice<f32>> {
            let mut v = g(n)?.f32()?;
            v.resize(len, 0.0);
            Ok(up32(&v)?)
        };

        let (nh, nkv, hd) = (d.nh, d.nkv, d.hd);
        let mut layers = Vec::new();
        let (embed, lm_head, final_norm, inv_freq, act_len);
        let mut ropes = Vec::new();
        let mut boundary_norm = None;
        let mut gemma = None;
        let mut mtp = None;
        match arch {
            Arch::Qwen4(_) | Arch::Dory(_) => unreachable!(),
            Arch::Qwen35 { cfg, tied } => {
                let p = "model.language_model";
                // A looped model: one `Layer` per visit, with its own caches and states; the
                // visits of a layer share its matrices.
                let looped = cfg.plan.len() > cfg.num_hidden_layers;
                ensure!(off.is_none() || !(looped || cfg.mhc.is_some()), "--offload: not for SenseNova-Loop yet");
                let mut mats: HashMap<String, (Arc<Mat>, usize)> = HashMap::new();
                let mut routers = HashMap::new();
                let mut load_layer_mat = |names: &[String], k: usize| -> Result<(Mat, usize)> {
                    if !looped {
                        return load_mat(names, k, false, None);
                    }
                    if let Some((m, n)) = mats.get(&names[0]) {
                        return Ok((Mat::Shared(m.clone(), false), *n));
                    }
                    let (m, n) = load_mat(names, k, false, None)?;
                    let m = Arc::new(m);
                    mats.insert(names[0].clone(), (m.clone(), n));
                    Ok((Mat::Shared(m, true), n))
                };
                for &i in cfg.plan.iter().filter(|i| shard.layers.contains(i)) {
                    place.set(placer.at(i, &ctx)?);
                    let l = format!("{p}.layers.{i}");
                    let mixer = if cfg.layer_types[i] == "linear_attention" {
                        let a = format!("{l}.linear_attn");
                        let (w_in, n_in) = load_layer_mat(
                            &[
                                format!("{a}.in_proj_qkv.weight"),
                                format!("{a}.in_proj_z.weight"),
                                format!("{a}.in_proj_b.weight"),
                                format!("{a}.in_proj_a.weight"),
                            ],
                            cfg.hidden_size,
                        )?;
                        let nv = cfg.linear_num_value_heads;
                        let conv_dim = (2 * cfg.linear_num_key_heads + nv) * 128;
                        let (w_out, _) = load_layer_mat(&[format!("{a}.out_proj.weight")], nv * 128)?;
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
                        let (w_in, n_in) =
                            load_layer_mat(&[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")], cfg.hidden_size)?;
                        let (w_out, _) = load_layer_mat(&[format!("{a}.o_proj.weight")], nh * hd)?;
                        Mixer::Attn(AttnLayer {
                            w_in,
                            w_out,
                            q_w1: norm1(&format!("{a}.q_norm.weight"))?,
                            k_w1: norm1(&format!("{a}.k_norm.weight"))?,
                            kc: stream.alloc_zeros(kv_len(nkv, MAX_CONTEXT, hd, kvz))?,
                            vc: stream.alloc_zeros(kv_len(nkv, MAX_CONTEXT, hd, kvz))?,
                            n_in: n_in as i32,
                        })
                    };
                    let (w_gate_up, _) = load_layer_mat(&[format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")], cfg.hidden_size)?;
                    let (w_down, _) = load_layer_mat(&[format!("{l}.mlp.down_proj.weight")], cfg.intermediate_size)?;
                    let mhc = match (&cfg.mhc, cfg.mhc_at(i)) {
                        (Some(m), Some((first, last))) => {
                            let routers = match routers.entry(i) {
                                Entry::Occupied(e) => e.into_mut(),
                                Entry::Vacant(e) => {
                                    let up = |n: &str, len: usize| -> Result<CudaSlice<f32>> {
                                        let v = g(&format!("{l}.{n}"))?.f32()?;
                                        ensure!(v.len() == len, "{l}.{n}: {} values, not {len}", v.len());
                                        Ok(up32(&v)?)
                                    };
                                    let r = |n: &str| -> Result<_> { Ok((up(&format!("{n}.weight"), 16 * cfg.hidden_size)?, up(&format!("{n}.bias"), 8)?)) };
                                    e.insert(Arc::new([r("mhc_attn")?, r("mhc_ffn")?]))
                                }
                            };
                            Some(MhcLayer { routers: routers.clone(), first, last, iterations: m.iterations as i32 })
                        }
                        _ => None,
                    };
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
                        mhc,
                    });
                }
                place.set(None);
                inv_freq = up32(&cfg.rope()?.0)?;
                act_len = (nh * hd).max(cfg.linear_num_value_heads * 128);
                embed = if shard.first() { Some(load_mat(&[format!("{p}.embed_tokens.weight")], cfg.hidden_size, true, None)?.0) } else { None };
                lm_head = if !shard.head || *tied { None } else { Some(load_mat(&["lm_head.weight".into()], cfg.hidden_size, false, None)?.0) };
                final_norm = norm1(&format!("{p}.norm.weight"))?;
                if shard.first() && w.contains_key("mtp.fc.weight") && !kvz {
                    let h = cfg.hidden_size;
                    // fc [h][2h] = [embedding half | hidden half].
                    let fc = g("mtp.fc.weight")?.bf16()?;
                    let half = |o: usize| fc.chunks_exact(2 * h).flat_map(|r| r[o..o + h].iter().copied()).collect::<Vec<u16>>();
                    let a = "mtp.layers.0.self_attn";
                    let (w_in, n_in) = load_mat(&[format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")], h, false, None)?;
                    let vocab: usize = std::env::var("AMAF_MTP_VOCAB").ok().map(|v| v.parse()).transpose()?.unwrap_or(32768);
                    let vocab = (vocab.min(cfg.vocab_size) / HZ_ROWS * HZ_ROWS).max(HZ_ROWS);
                    let emb = g(if *tied { "model.language_model.embed_tokens.weight" } else { "lm_head.weight" })?.bf16()?;
                    mtp = Some(MtpHead {
                        fc_e: from_bf16(half(0), h, false)?.0,
                        fc_h: from_bf16(half(h), h, false)?.0,
                        norm_e: norm1("mtp.pre_fc_norm_embedding.weight")?,
                        norm_h: norm1("mtp.pre_fc_norm_hidden.weight")?,
                        attn: AttnLayer {
                            w_in,
                            w_out: load_mat(&[format!("{a}.o_proj.weight")], nh * hd, false, None)?.0,
                            q_w1: norm1(&format!("{a}.q_norm.weight"))?,
                            k_w1: norm1(&format!("{a}.k_norm.weight"))?,
                            kc: stream.alloc_zeros(kv_len(nkv, MAX_CONTEXT, hd, false))?,
                            vc: stream.alloc_zeros(kv_len(nkv, MAX_CONTEXT, hd, false))?,
                            n_in: n_in as i32,
                        },
                        ln1: norm1("mtp.layers.0.input_layernorm.weight")?,
                        ln2: norm1("mtp.layers.0.post_attention_layernorm.weight")?,
                        w_gate_up: load_mat(&["mtp.layers.0.mlp.gate_proj.weight".into(), "mtp.layers.0.mlp.up_proj.weight".into()], h, false, None)?.0,
                        w_down: load_mat(&["mtp.layers.0.mlp.down_proj.weight".into()], cfg.intermediate_size, false, None)?.0,
                        norm: norm1("mtp.norm.weight")?,
                        head: from_bf16(emb[..vocab * h].to_vec(), h, false)?.0,
                        vocab,
                        mtok: stream.alloc_zeros(SPEC_T)?,
                        mpos: stream.alloc_zeros(SPEC_T)?,
                        dlogits: stream.alloc_zeros(vocab)?,
                        ctok: stream.alloc_zeros(MTP_CHAIN + 1)?,
                        cpos: stream.alloc_zeros(1)?,
                        chain: None,
                        redo: None,
                        src: None,
                    });
                }
            }
            Arch::Llama(c) if c.family == Family::Gemma4 => {
                let gm = c.gemma.as_ref().unwrap();
                ensure!([d.hidden, d.ip, d.qp].iter().all(|k| k % 256 == 0), "Gemma 4: K % 256 != 0 not wired yet");
                let (hp, p) = (d.hp, "model.language_model");
                let mut mirrors = HashMap::new();
                let mut boundary_scale = 0.;
                if !shard.first() || shard.return_head {
                    let prev = if shard.return_head { c.num_hidden_layers - 1 } else { shard.layers.start - 1 };
                    let l = format!("{p}.layers.{prev}");
                    boundary_norm = Some(norm_w(&format!("{l}.post_per_layer_input_norm.weight"), hp)?);
                    boundary_scale = g(&format!("{l}.layer_scalar"))?.f32()?[0];
                }
                for (i, kind) in c.layers.iter().enumerate().filter(|(i, _)| shard.layers.contains(i)) {
                    place.set(placer.at(i, &ctx)?);
                    let l = format!("{p}.layers.{i}");
                    let a = format!("{l}.self_attn");
                    let LayerKind::Attn { window, rope } = *kind else { anyhow::bail!("Gemma 4: layer {i} is not attention") };
                    let (lhd, donor) = (gm.layer_hd[i], gm.kv_donor[i]);
                    if let Some(dn) = donor.filter(|dn| !shard.layers.contains(dn)) {
                        ensure!(!kvz, "Gemma KVZ requires shared KV layers and donors on one GPU");
                        if let std::collections::hash_map::Entry::Vacant(e) = mirrors.entry(dn) {
                            let n = kv_len(nkv, d.ctx, lhd, false);
                            e.insert((stream.alloc_zeros(n)?, stream.alloc_zeros(n)?));
                        }
                    }
                    let mut names = vec![format!("{a}.q_proj.weight")];
                    if donor.is_none() {
                        names.extend([format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")]);
                    }
                    let (w_in, n_in) = load_mat_k(&names, d.hidden, hp, false, None)?;
                    let (w_out, _) = load_mat_k(&[format!("{a}.o_proj.weight")], nh * lhd, nh * lhd, false, None)?;
                    let rows = rows_of(i);
                    ensure!(donor.is_none_or(|dn| rows_of(dn) == rows), "Gemma 4: layer {i} shares the KV of a layer with another window");
                    let kv = if donor.is_none() { kv_len(nkv, rows, lhd, kvz) } else { 8 };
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
                        gate: 0,
                        hd: lhd,
                        rows,
                        donor,
                        kv_loops: Vec::new(),
                    });
                    let inter = gm.layer_inter[i];
                    let m = format!("{l}.mlp");
                    let (w_gate_up, _) = load_mat_k(&[format!("{m}.gate_proj.weight"), format!("{m}.up_proj.weight")], d.hidden, hp, false, None)?;
                    let (w_down, _) = load_mat_k(&[format!("{m}.down_proj.weight")], inter, inter, false, None)?;
                    // Small, and not among the matrices the CPU can take over (`cpu_mats`).
                    place.set(None);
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
                        mhc: None,
                    });
                }
                place.set(None);
                inv_freq = up32(&c.inv_freq)?;
                for r in &c.ropes {
                    ropes.push(up32(r)?);
                }
                act_len = d.qp.max(d.hidden);
                embed = if shard.first() { Some(load_mat_k(&[format!("{p}.embed_tokens.weight")], d.hidden, hp, true, None)?.0) } else { None };
                ensure!(c.tie_word_embeddings, "Gemma 4 with an untied lm_head is not supported");
                lm_head = None;
                final_norm = norm_w(&format!("{p}.norm.weight"), hp)?;
                let nl = c.num_hidden_layers;
                let t = g(&format!("{p}.embed_tokens_per_layer.weight"))?;
                ensure!(t.dtype == "BF16" && t.shape == [c.vocab_size, nl * gm.ple_dim], "embed_tokens_per_layer: {} {:?}", t.dtype, t.shape);
                ctx.bind_to_thread()?;
                let ple_file = bits.map(|_| bitsplit::PleFile::new(t, &stream)).transpose()?;
                let table = match &ple_file {
                    Some(f) => Some(f.rows(bitsplit::PLE_ROWS)?),
                    None => shard.first().then(|| Pinned::from_tensor(t, c.vocab_size * nl * gm.ple_dim * 2)).transpose()?,
                };
                gemma = Some(GemmaState {
                    proj: if shard.first() {
                        Some(load_mat_k(&[format!("{p}.per_layer_model_projection.weight")], d.hidden, hp, false, None)?.0)
                    } else {
                        None
                    },
                    boundary_scale,
                    mirrors,
                    norm: norm_w(&format!("{p}.per_layer_projection_norm.weight"), gm.ple_dim)?,
                    table,
                    ple_file,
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
                let muse = c.family == Family::Muse;
                let pre = if muse { "model.language_model" } else { "model" };
                // Muse Glimmer: centred hidden norms (1 + w), zero-padded to hp.
                let hnorm = |n: &str| -> Result<CudaSlice<f32>> {
                    if !muse {
                        return norm_w(n, hp);
                    }
                    let mut v: Vec<f32> = g(n)?.f32()?.iter().map(|x| 1.0 + x).collect();
                    v.resize(hp, 0.0);
                    Ok(up32(&v)?)
                };
                let (p1, p2) = if muse { ("post_attention_layernorm", "post_feedforward_layernorm") } else { ("post_operator_norm", "post_ffn_norm") };
                if d.sandwich && (!shard.first() || shard.return_head) {
                    let previous = if shard.return_head { c.num_hidden_layers - 1 } else { shard.layers.start - 1 };
                    boundary_norm = Some(hnorm(&format!("{pre}.layers.{previous}.{p2}.weight"))?);
                }
                for (i, kind) in c.layers.iter().enumerate().filter(|(i, _)| shard.layers.contains(i)) {
                    place.set(placer.at(i, &ctx)?);
                    let l = format!("{pre}.layers.{i}");
                    let a = format!("{l}.self_attn");
                    let mixer = match *kind {
                        LayerKind::Attn { window, rope } => {
                            let qkv = |s: &str| ["q", "k", "v"].map(|x| format!("{a}.{x}_proj.{s}"));
                            let mut names = if c.fused { vec![format!("{a}.qkv_proj.weight")] } else { qkv("weight").to_vec() };
                            if lfm || muse {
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
                                if let Some(m) = &c.muse {
                                    // Weightless q / k norms; q then times qk_scale_factor
                                    // (bf16(bf16(x * inv) * s), as transformers rounds).
                                    let s = if x == "q" { m.qk_scale } else { 1.0 };
                                    return Ok(Some(up32(&vec![s; hd])?));
                                }
                                let n = format!("{a}.{x}_norm.weight");
                                if w.contains_key(&n) { Ok(Some(norm_w(&n, hd)?)) } else { Ok(None) }
                            };
                            Mixer::Std(StdAttnLayer {
                                w_in,
                                w_out,
                                bias,
                                q_norm: qk("q")?,
                                k_norm: qk("k")?,
                                kc: stream.alloc_zeros(kv_len(nkv, rows_of(i), hd, kvz))?,
                                vc: stream.alloc_zeros(kv_len(nkv, rows_of(i), hd, kvz))?,
                                n_in: n_in as i32,
                                window,
                                rope,
                                gate: if muse { 2 } else { lfm as i32 },
                                hd,
                                rows: rows_of(i),
                                donor: None,
                                kv_loops: (1..d.loops)
                                    .map(|_| Ok((stream.alloc_zeros(kv_len(nkv, rows_of(i), hd, kvz))?, stream.alloc_zeros(kv_len(nkv, rows_of(i), hd, kvz))?)))
                                    .collect::<Result<_>>()?,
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
                            Mixer::Conv(ConvLayer { w_in, w_out, conv_w: up32(&cw8)?, ring: stream.alloc_zeros(d.hidden * 16)?, n_in: n_in as i32 })
                        }
                    };
                    let gu_rows = (d.ip != d.inter).then_some(d.ip);
                    let (gate, up, down, ln1, ln2) = if lfm {
                        ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2", "operator_norm", "ffn_norm")
                    } else if muse {
                        ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "pre_feedforward_layernorm")
                    } else {
                        ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm")
                    };
                    let gu_names =
                        if c.fused { vec![format!("{l}.mlp.gate_up_proj.weight")] } else { vec![format!("{l}.{gate}.weight"), format!("{l}.{up}.weight")] };
                    ensure!(!c.fused || gu_rows.is_none(), "fused gate_up_proj with padded rows");
                    let (w_gate_up, _) = load_mat_k(&gu_names, d.hidden, hp, false, gu_rows)?;
                    let (w_down, _) = load_mat_k(&[format!("{l}.{down}.weight")], d.inter, d.ip, false, None)?;
                    let post = |n: &str| -> Result<Option<CudaSlice<f32>>> { if d.sandwich { Ok(Some(hnorm(&format!("{l}.{n}.weight"))?)) } else { Ok(None) } };
                    layers.push(Layer {
                        mixer,
                        ln1: hnorm(&format!("{l}.{ln1}.weight"))?,
                        ln2: hnorm(&format!("{l}.{ln2}.weight"))?,
                        post1: post(p1)?,
                        post2: post(p2)?,
                        w_gate_up,
                        w_down,
                        inter: d.ip,
                        ple: None,
                        mhc: None,
                    });
                }
                place.set(None);
                inv_freq = up32(&c.inv_freq)?;
                for i in 0..c.ropes.len() {
                    ropes.push(up32(&c.kernel_rope(i, hd))?);
                }
                act_len = d.qp.max(d.hidden);
                embed = if shard.first() { Some(load_mat_k(&[format!("{pre}.embed_tokens.weight")], d.hidden, hp, true, None)?.0) } else { None };
                lm_head = if !shard.head || c.tie_word_embeddings { None } else { Some(load_mat_k(&["lm_head.weight".into()], d.hidden, hp, false, None)?.0) };
                // (Muse Glimmer: the final norm is a plain w * x * inv.)
                final_norm = norm_w(&if lfm { "model.embedding_norm.weight".to_string() } else { format!("{pre}.norm.weight") }, hp)?;
            }
        }

        let max_in = layers.iter().map(|l| l.mixer.mats().2 as usize).chain([2 * d.ip]).chain(mtp.iter().map(|t| t.attn.n_in as usize)).max().unwrap();
        Ok(Self {
            shard,
            boundary_norm,
            embed,
            lm_head,
            mat_layout: lay,
            variants: Vec::new(),
            variant: None,
            lfm3: matches!(arch, Arch::Llama(c) if c.family == Family::Lfm3) && !d.kpad,
            hz,
            hz2,
            final_norm,
            inv_freq,
            ropes,
            h: stream.alloc_zeros(d.hp)?,
            // SenseNova-Loop: two residual streams, the block input and its coefficients (mhc_op).
            h2: stream.alloc_zeros(if layers.iter().any(|l| l.mhc.is_some()) { 3 * d.hidden + 24 } else { d.hp })?,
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
            cpu_plan: None,
            prefill: None,
            split_part: None,
            split_bits: None,
            attn_part: None,
            pf_tried: false,
            cap_ids: Vec::new(),
            cap_step: None,
            cap_pf: None,
            dflash: None,
            assist: None,
            assist_src: None,
            spec_pair: None,
            spec_xcap: None,
            spec: None,
            spec_tried: false,
            lanes: None,
            gemma,
            mtp,
            kvz_on: kvz,
            kvz: None,
            host_pos: 0,
            ring_pos: RingPos::default(),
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
        ensure!(self.d.rope_scale == 1.0 && self.layers.iter().all(|l| l.mhc.is_none()), "SenseNova-Loop runs only in the megakernel (BF16 weights)");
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
                match mat.inner() {
                    Mat::U8(u) => {
                        s.launch_builder(&self.k.pgemv8)
                            .arg(&u.data)
                            .arg(&u.val_lut)
                            .arg(&u.scale)
                            .arg(x)
                            .arg(&y_ptr)
                            .arg(&n)
                            .arg(&kk)
                            .arg(&u.slices)
                            .arg(&mode)
                            .launch(cfg)?;
                    }
                    Mat::Hz8(h8) => {
                        let func = match h8.lb {
                            12 => &self.k.hgemv8_lb12,
                            10 => &self.k.hgemv8_lb10,
                            _ => &self.k.hgemv8_lb8,
                        };
                        s.launch_builder(func)
                            .arg(&h8.stream)
                            .arg(&h8.off)
                            .arg(&h8.lut)
                            .arg(&h8.val_lut)
                            .arg(&h8.scale)
                            .arg(x)
                            .arg(&y_ptr)
                            .arg(&n)
                            .arg(&kk)
                            .arg(&h8.slices)
                            .arg(&mode)
                            .launch(cfg)?;
                    }
                    _ => unreachable!(),
                }
                Ok(())
            };

            match self.embed.as_ref().unwrap().inner() {
                Mat::Shared(..) => unreachable!("inner"),
                Mat::Bf(w) => {
                    s.launch_builder(&self.k.embed).arg(w).arg(&self.tok).arg(&mut self.h).arg(&hidden).launch(LaunchConfig {
                        grid_dim: (4, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                }
                Mat::U8(u) => {
                    s.launch_builder(&self.k.embed_u8)
                        .arg(&u.data)
                        .arg(&u.val_lut)
                        .arg(&u.scale)
                        .arg(&self.tok)
                        .arg(&mut self.h)
                        .arg(&hidden)
                        .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
                Mat::Hz8(h8) => {
                    let vocab = c.vocab as i32;
                    let lb_i = h8.lb as i32;
                    let every_i = HZ_EVERY as i32;
                    let goff = h8.goff.as_ref().context("missing goff for embed_hz8")?;
                    s.launch_builder(&self.k.embed_hz8)
                        .arg(&h8.stream)
                        .arg(&h8.off)
                        .arg(&h8.lut)
                        .arg(&h8.val_lut)
                        .arg(&h8.scale)
                        .arg(goff)
                        .arg(&self.tok)
                        .arg(&mut self.h)
                        .arg(&vocab)
                        .arg(&hidden)
                        .arg(&h8.slices)
                        .arg(&lb_i)
                        .arg(&every_i)
                        .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 })?;
                }
                Mat::Hz(_) => anyhow::bail!("compressed BF16 weights run only in the megakernel"),
                Mat::Host(_) | Mat::Cpu(_) => anyhow::bail!("offloaded layers run only in the megakernel"),
                Mat::Split(_) => anyhow::bail!("bit-split weights run only in the megakernel"),
            }
            mark("embed", 0)?;

            for l in &mut self.layers {
                match &mut l.mixer {
                    Mixer::Delta(d) => {
                        ensure!(self.d.nkh == self.d.nvh, "grouped delta heads run only in the megakernel");
                        if d.w_in.is_u8() {
                            s.launch_builder(&self.k.rms_norm_bf16)
                                .arg(&self.h)
                                .arg(&l.ln1)
                                .arg(&eps)
                                .arg(&mut self.tmp)
                                .arg(&hidden)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                            let yp = self.proj.device_ptr(s).0;
                            launch_mat8(&d.w_in, &self.tmp, yp, d.n_in, hidden, 0)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(d.n_in, self.sms) };
                            s.launch_builder(&self.k.gemv_norm)
                                .arg(d.w_in.bf()?)
                                .arg(&self.h)
                                .arg(&l.ln1)
                                .arg(&eps)
                                .arg(&mut self.proj)
                                .arg(&d.n_in)
                                .arg(&hidden)
                                .launch(cfg)?;
                        }
                        mark("delta.in_proj", gb(d.n_in, hidden))?;
                        s.launch_builder(&self.k.delta_mix)
                            .arg(&self.proj)
                            .arg(&mut d.conv_state)
                            .arg(&d.conv_w)
                            .arg(&d.neg_a)
                            .arg(&d.dt_bias)
                            .arg(&d.norm_w)
                            .arg(&mut d.state)
                            .arg(&mut self.act)
                            .arg(&nvh)
                            .arg(&eps)
                            .launch(LaunchConfig { grid_dim: (nvh as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
                        mark("delta.mix", 0)?;
                        let k_out = nvh * 128;
                        if d.w_out.is_u8() {
                            let yp = self.h.device_ptr(s).0;
                            launch_mat8(&d.w_out, &self.act, yp, hidden, k_out, 1)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(k_out), ..grid(hidden, self.sms) };
                            s.launch_builder(&self.k.gemv_res).arg(d.w_out.bf()?).arg(&self.act).arg(&mut self.h).arg(&hidden).arg(&k_out).launch(cfg)?;
                        }
                        mark("delta.out_proj", gb(hidden, k_out))?;
                    }
                    Mixer::Std(_) | Mixer::Conv(_) => unreachable!(),
                    Mixer::Attn(a) => {
                        if a.w_in.is_u8() {
                            s.launch_builder(&self.k.rms_norm_bf16)
                                .arg(&self.h)
                                .arg(&l.ln1)
                                .arg(&eps)
                                .arg(&mut self.tmp)
                                .arg(&hidden)
                                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                            let yp = self.proj.device_ptr(s).0;
                            launch_mat8(&a.w_in, &self.tmp, yp, a.n_in, hidden, 0)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(a.n_in, self.sms) };
                            s.launch_builder(&self.k.gemv_norm)
                                .arg(a.w_in.bf()?)
                                .arg(&self.h)
                                .arg(&l.ln1)
                                .arg(&eps)
                                .arg(&mut self.proj)
                                .arg(&a.n_in)
                                .arg(&hidden)
                                .launch(cfg)?;
                        }
                        mark("attn.in_proj", gb(a.n_in, hidden))?;
                        s.launch_builder(&self.k.attn_qk)
                            .arg(&self.proj)
                            .arg(&a.q_w1)
                            .arg(&a.k_w1)
                            .arg(&self.inv_freq)
                            .arg(&self.pos)
                            .arg(&mut self.qbuf)
                            .arg(&mut a.kc)
                            .arg(&mut a.vc)
                            .arg(&nh)
                            .arg(&nkv)
                            .arg(&rd)
                            .arg(&maxt)
                            .arg(&eps)
                            .launch(LaunchConfig { grid_dim: ((nh + nkv) as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 })?;
                        mark("attn.qk_rope", 0)?;
                        s.launch_builder(&self.k.attn_decode)
                            .arg(&self.qbuf)
                            .arg(&self.proj)
                            .arg(&a.kc)
                            .arg(&a.vc)
                            .arg(&self.pos)
                            .arg(&mut self.act)
                            .arg(&nh)
                            .arg(&nkv)
                            .arg(&maxt)
                            .arg(&scale)
                            .launch(LaunchConfig { grid_dim: (nh as u32, 1, 1), block_dim: (hd as u32, 1, 1), shared_mem_bytes: 0 })?;
                        mark("attn.decode", 0)?;
                        let k_out = nh * hd;
                        if a.w_out.is_u8() {
                            let yp = self.h.device_ptr(s).0;
                            launch_mat8(&a.w_out, &self.act, yp, hidden, k_out, 1)?;
                        } else {
                            let cfg = LaunchConfig { shared_mem_bytes: smem(k_out), ..grid(hidden, self.sms) };
                            s.launch_builder(&self.k.gemv_res).arg(a.w_out.bf()?).arg(&self.act).arg(&mut self.h).arg(&hidden).arg(&k_out).launch(cfg)?;
                        }
                        mark("attn.o_proj", gb(hidden, k_out))?;
                    }
                }
                let n_gu = 2 * inter;
                if l.w_gate_up.is_u8() {
                    s.launch_builder(&self.k.rms_norm_bf16).arg(&self.h).arg(&l.ln2).arg(&eps).arg(&mut self.tmp).arg(&hidden).launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                    let yp = self.proj.device_ptr(s).0;
                    launch_mat8(&l.w_gate_up, &self.tmp, yp, n_gu, hidden, 0)?;
                } else {
                    let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(n_gu, self.sms) };
                    s.launch_builder(&self.k.gemv_norm)
                        .arg(l.w_gate_up.bf()?)
                        .arg(&self.h)
                        .arg(&l.ln2)
                        .arg(&eps)
                        .arg(&mut self.proj)
                        .arg(&n_gu)
                        .arg(&hidden)
                        .launch(cfg)?;
                }
                mark("mlp.gate_up", gb(n_gu, hidden))?;
                if l.w_down.is_u8() {
                    s.launch_builder(&self.k.swiglu_bf16).arg(&self.proj).arg(&mut self.tmp).arg(&inter).launch(LaunchConfig {
                        grid_dim: ((inter as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                    let yp = self.h.device_ptr(s).0;
                    launch_mat8(&l.w_down, &self.tmp, yp, hidden, inter, 1)?;
                } else {
                    let cfg = LaunchConfig { shared_mem_bytes: smem(inter), ..grid(hidden, self.sms) };
                    s.launch_builder(&self.k.gemv_swiglu_res).arg(l.w_down.bf()?).arg(&self.proj).arg(&mut self.h).arg(&hidden).arg(&inter).launch(cfg)?;
                }
                mark("mlp.down", gb(hidden, inter))?;
            }

            let vocab = c.vocab as i32;
            let head = self.lm_head.as_ref().or(self.embed.as_ref()).unwrap();
            if head.is_u8() {
                s.launch_builder(&self.k.rms_norm_bf16).arg(&self.h).arg(&self.final_norm).arg(&eps).arg(&mut self.tmp).arg(&hidden).launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
                let yp = self.logits.device_ptr(s).0;
                launch_mat8(head, &self.tmp, yp, vocab, hidden, 2)?;
            } else {
                let cfg = LaunchConfig { shared_mem_bytes: smem(hidden), ..grid(vocab, self.sms) };
                s.launch_builder(&self.k.gemv_norm_f32)
                    .arg(head.bf()?)
                    .arg(&self.h)
                    .arg(&self.final_norm)
                    .arg(&eps)
                    .arg(&mut self.logits)
                    .arg(&vocab)
                    .arg(&hidden)
                    .launch(cfg)?;
            }
            mark("lm_head", gb(vocab, hidden))?;
            s.launch_builder(&self.k.argmax_partial).arg(&self.logits).arg(&vocab).arg(&mut self.pv).arg(&mut self.pi).launch(LaunchConfig {
                grid_dim: (ARGMAX_PARTS, 1, 1),
                block_dim: (1024, 1, 1),
                shared_mem_bytes: 0,
            })?;
            let parts = ARGMAX_PARTS as i32;
            s.launch_builder(&self.k.argmax_final).arg(&self.pv).arg(&self.pi).arg(&parts).arg(&mut self.tok).arg(&mut self.pos).launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })?;
            mark("argmax", 0)?;
        }
        drop(mark);
        Ok(marks)
    }

    /// The megakernel's op table over the activation buffers `ab` (`pv`, `pi`, `done`: lm_head argmax).
    fn mega_ops(&self, ab: &Acts, pv: u64, pi: u64, done: u64) -> (Vec<Op>, Vec<&'static str>, Vec<usize>) {
        let mut ends = Vec::new();
        let c = self.d.clone();
        let (hidden, hp) = (c.hidden as i32, c.hp as i32);
        let eps = c.eps;
        let ip = c.ip as i32;
        let s = &self.stream;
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
        // The embedding skips the first swap. Every complete layer after it
        // swaps twice, so the live sandwich residual at a cut is always h2.
        let (mut cur, mut other) = if !sw || self.shard.first() { (ab.h, ab.h2) } else { (ab.h2, ab.h) };
        let mut post2 = opt(&self.boundary_norm);
        // (in_mode, x, s) of a GEMV that norms the residual stream with post-norm `post`.
        let mut norm_in = |post: u64| {
            if sw {
                let r = (IN_SANDWICH, ab.tmp, [cur, other, post]);
                std::mem::swap(&mut cur, &mut other);
                r
            } else {
                (IN_RMS, cur, [0; 3])
            }
        };
        let (out_res, res_y) = if sw { (OUT_BF16, ab.tmp) } else { (OUT_RES, ab.h) };
        // Muse Glimmer: q / k norms round twice (i3 bit 0 clear), the embedding row is normed.
        let qk_once = c.norm_once && c.muse.is_none();
        let embed_bits = if c.muse.is_some() { 2 } else { 0 };
        let mut ops: Vec<Op> = Vec::new();
        let mut labels: Vec<&'static str> = Vec::new();
        if let Some(gs) = &self.gemma {
            // Gemma 4. Token start: e = bf16(embed[tok] * sqrt(hidden)) seeds h; per-layer
            // inputs from per_layer_model_projection(e) and the token's per-layer embedding.
            let ple = 256usize;
            let nl = gs.buf.len() / (2 * ple);
            if self.shard.first() {
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_EMBED,
                    out_mode: OUT_BF16,
                    n: (nl * ple) as i32,
                    k: hp,
                    f0: eps,
                    f1: gs.embed_scale,
                    w: gs.proj.as_ref().unwrap().ptr(s),
                    x: self.embed.as_ref().unwrap().ptr(s),
                    y: ab.raw,
                    p: [ab.tok, ab.h, 0, 0, 0, 0, 0],
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_PLE,
                    i0: nl as i32,
                    f0: eps,
                    f1: (c.hidden as f32).powf(-0.5),
                    x: ab.raw,
                    y: ab.buf,
                    p: [gs.table.as_ref().unwrap().dev, ab.tok, a!(gs.norm), 0, 0, 0, 0],
                    ..Default::default()
                });
                labels.extend(["ple.proj (embed)", "ple"]);
            }
            // Three swaps per Gemma layer except the first embedding.
            let (mut cur, mut other) = if !self.shard.first() && self.shard.layers.start.is_multiple_of(2) { (ab.h2, ab.h) } else { (ab.h, ab.h2) };
            // Each block's output (tmp) is post-normed into the residual by the next GEMV.
            let mut sand = |post: u64| {
                let r = [cur, other, post];
                std::mem::swap(&mut cur, &mut other);
                r
            };
            let mut prev = (!self.shard.first()).then(|| (opt(&self.boundary_norm), gs.boundary_scale));
            for (li, l) in self.layers.iter().enumerate() {
                let Mixer::Std(at) = &l.mixer else { unreachable!() };
                let pl = l.ple.as_ref().unwrap();
                let (lhd, inter) = (at.hd as i32, l.inter as i32);
                let (im, x, sv, f1) = match prev {
                    None => (IN_RMS, ab.h, [0; 3], 0.0), // layer 0: h = e, unswapped
                    Some((post, sc)) => (IN_SANDWICH, ab.tmp, sand(post), sc),
                };
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: im,
                    out_mode: OUT_BF16,
                    n: at.n_in,
                    k: hp,
                    i0: hidden,
                    f0: eps,
                    f1,
                    w: at.w_in.ptr(s),
                    x,
                    y: ab.proj,
                    p: [0, 0, a!(l.ln1), 0, 0, 0, 0],
                    s: sv,
                    ..Default::default()
                });
                let (kc, vc) = match at.donor {
                    Some(dn) if dn < self.shard.layers.start => {
                        let (k, v) = &gs.mirrors[&dn];
                        (a!(k), a!(v))
                    }
                    Some(dn) => match &self.layers[dn - self.shard.layers.start].mixer {
                        Mixer::Std(d) => (a!(d.kc), a!(d.vc)),
                        _ => unreachable!(),
                    },
                    None => (a!(at.kc), a!(at.vc)),
                };
                // i3: q/k norm rounds once | v RMSNorm | shared KV.
                let flags = 1 | 2 | if at.donor.is_some() { 4 } else { 0 };
                ops.push(Op {
                    ty: OP_ATTN_G,
                    n: at.rows as i32,
                    k: at.window as i32,
                    i0: nh,
                    i1: nkv,
                    i2: lhd,
                    i3: flags,
                    f0: eps,
                    f1: 1.0,
                    x: ab.proj,
                    y: ab.act,
                    p: [opt(&at.q_norm), opt(&at.k_norm), a!(self.ropes[at.rope]), ab.pos, kc, vc, 0],
                    sp: ATTN_PARTS as i32,
                    part: self.attn_part.as_ref().map_or(0, |b| a!(b)),
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_PLAIN,
                    out_mode: OUT_BF16,
                    n: hidden,
                    k: nh * lhd,
                    w: at.w_out.ptr(s),
                    x: ab.act,
                    y: ab.tmp,
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_SANDWICH,
                    out_mode: OUT_BF16,
                    n: 2 * inter,
                    k: hp,
                    i0: hidden,
                    f0: eps,
                    w: l.w_gate_up.ptr(s),
                    x: ab.tmp,
                    y: ab.proj,
                    p: [0, 0, a!(l.ln2), 0, 0, 0, 0],
                    s: sand(opt(&l.post1)),
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_GEGLU,
                    out_mode: OUT_BF16,
                    n: hidden,
                    k: inter,
                    w: l.w_down.ptr(s),
                    x: ab.proj,
                    y: ab.tmp,
                    ..Default::default()
                });
                // Per-layer input: gate GEMV on the raw residual (no norm weight) into the
                // lower half of this layer's [gate | input] pair, then its GeGLU projection.
                let pb = ab.buf + ((self.shard.layers.start + li) * 2 * ple * 2) as u64;
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_SANDWICH,
                    out_mode: OUT_BF16,
                    n: ple as i32,
                    k: hp,
                    i0: hidden,
                    f0: eps,
                    w: pl.gate.ptr(s),
                    x: ab.tmp,
                    y: pb,
                    s: sand(opt(&l.post2)),
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_GEGLU,
                    out_mode: OUT_BF16,
                    n: hidden,
                    k: ple as i32,
                    w: pl.proj.ptr(s),
                    x: pb,
                    y: ab.tmp,
                    ..Default::default()
                });
                labels.extend(["attn.in_proj", "attn", "attn.o_proj", "mlp.gate_up", "mlp.down", "ple.gate", "ple.proj"]);
                prev = Some((a!(pl.norm), pl.scalar));
            }
            ends.push(ops.len());
            if self.shard.head {
                let (post, sc) = if self.shard.return_head { (opt(&self.boundary_norm), gs.boundary_scale) } else { prev.unwrap() };
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_SANDWICH,
                    out_mode: OUT_LOGITS,
                    n: c.vocab as i32,
                    k: hp,
                    i0: hidden,
                    f0: eps,
                    f1: sc,
                    i4: gs.softcap as i32,
                    w: self.embed.as_ref().unwrap().ptr(s),
                    x: ab.tmp,
                    y: ab.logits,
                    p: [ab.tok, ab.pos, a!(self.final_norm), pv, pi, done, 0],
                    s: if self.shard.return_head { [ab.h, ab.h2, post] } else { sand(post) },
                    ..Default::default()
                });
                labels.push("lm_head");
            }
        } else {
            let nl = self.layers.len();
            let mut kept = 0;
            for (gi, l) in self.layers.iter().cycle().take(nl * c.loops).enumerate() {
                let (li, pass) = (gi % nl, gi / nl);
                if li == 0 && pass > 0 && self.shard.first() {
                    // Nanbeige loops: h = final_norm(h) between passes (via h2, one block writes).
                    for (x, y, copy) in [(ab.h, ab.h2, 0), (ab.h2, ab.h, 1)] {
                        ops.push(Op {
                            ty: OP_NORM,
                            k: hp,
                            i0: hidden,
                            i1: rw,
                            i2: copy,
                            f0: eps,
                            x,
                            y,
                            p: [0, 0, a!(self.final_norm), 0, 0, 0, 0],
                            ..Default::default()
                        });
                        labels.push("loop.norm");
                    }
                }
                let (w_in, _, n_in) = l.mixer.mats();
                // SenseNova-Loop: the blocks read a mix of the residual streams (in h2) and
                // write to tmp, which the next mhc op merges into the streams.
                let mhc = |r: Option<usize>, flags: i32| {
                    let m = l.mhc.as_ref().unwrap();
                    let (w, b) = r.map_or((0, 0), |r| (a!(m.routers[r].0), a!(m.routers[r].1)));
                    Op {
                        ty: OP_MHC,
                        k: hidden,
                        i2: flags,
                        i3: m.iterations,
                        x: ab.h,
                        y: ab.h2,
                        p: [w, b, 0, 0, 0, 0, 0],
                        s: [ab.tmp, 0, 0],
                        ..Default::default()
                    }
                };
                let res_y = if l.mhc.is_some() { ab.tmp } else { res_y };
                let mhc_x = ab.h2 + hidden as u64 * 4;
                if let Some(m) = &l.mhc {
                    ops.push(mhc(Some(0), m.first as i32));
                    labels.push("mhc");
                }
                let bias = if let Mixer::Std(at) = &l.mixer { opt(&at.bias) } else { 0 };
                let proj = if ab.keep != 0 && l.mixer.recurrent() {
                    kept += 1;
                    ab.keep + ((kept - 1) * self.keep_row().1) as u64
                } else {
                    ab.proj
                };
                // in_proj: the first layer reads the embedding row (and seeds h).
                ops.push(if gi == 0 && self.shard.first() {
                    Op {
                        ty: OP_GEMV,
                        in_mode: IN_EMBED,
                        out_mode: OUT_BF16,
                        n: n_in,
                        k: hp,
                        i0: rk,
                        i1: rw | embed_bits,
                        f0: eps,
                        w: w_in.ptr(s),
                        x: self.embed.as_ref().unwrap().ptr(s),
                        y: proj,
                        p: [ab.tok, ab.h, a!(l.ln1), 0, 0, 0, bias],
                        ..Default::default()
                    }
                } else {
                    let (im, x, sv) = if l.mhc.is_some() { (IN_RMS, mhc_x, [0; 3]) } else { norm_in(post2) };
                    Op {
                        ty: OP_GEMV,
                        in_mode: im,
                        out_mode: OUT_BF16,
                        n: n_in,
                        k: hp,
                        i0: rk,
                        i1: rw,
                        f0: eps,
                        w: w_in.ptr(s),
                        x,
                        y: proj,
                        p: [0, 0, a!(l.ln1), 0, 0, 0, bias],
                        s: sv,
                        ..Default::default()
                    }
                });
                labels.push(match (gi, &l.mixer) {
                    (0, _) => "in_proj (embed)",
                    (_, Mixer::Delta(_)) => "delta.in_proj",
                    (_, Mixer::Conv(_)) => "conv.in_proj",
                    _ => "attn.in_proj",
                });
                // Sandwich models (Muse Glimmer): the in_proj above wrote the previous layer's
                // output (its post-normed MLP added) to s1; a draft model's captures copy it.
                if sw
                    && ab.cap != 0
                    && gi > 0
                    && let Some(j) = self.cap_ids.iter().position(|&id| id == gi - 1)
                {
                    let h = ops.last().unwrap().s[1];
                    ops.push(Op { ty: OP_NORM, k: hidden, i2: 1, x: h, y: ab.cap + (j * c.hidden * 2) as u64, ..Default::default() });
                    labels.push("capture");
                }
                match &l.mixer {
                    Mixer::Delta(d) => {
                        ops.push(Op {
                            ty: OP_DELTA,
                            i0: nvh,
                            i1: c.nkh as i32,
                            w: a!(d.state),
                            x: proj,
                            y: ab.act,
                            p: [a!(d.ring), a!(d.conv_w), a!(d.neg_a), a!(d.dt_bias), ab.pos, 0, 0],
                            ..Default::default()
                        });
                        let z = proj + qkv_dim * 2;
                        ops.push(Op {
                            ty: OP_GEMV,
                            in_mode: IN_GATED,
                            out_mode: OUT_RES,
                            n: hidden,
                            k: nvh * 128,
                            f0: eps,
                            w: d.w_out.ptr(s),
                            x: ab.act,
                            y: res_y,
                            p: [z, a!(d.norm_w), 0, 0, 0, 0, 0],
                            ..Default::default()
                        });
                        labels.extend(["delta.mix", "delta.out_proj"]);
                    }
                    Mixer::Attn(at) => {
                        ops.push(Op {
                            ty: OP_ATTN,
                            n: MAX_CONTEXT as i32,
                            i0: nh,
                            i1: nkv,
                            i2: rd,
                            f0: eps,
                            f1: 1.0 / (hd as f32).sqrt(),
                            f2: c.rope_scale,
                            x: ab.proj,
                            y: ab.act,
                            p: [a!(at.q_w1), a!(at.k_w1), a!(self.inv_freq), ab.pos, a!(at.kc), a!(at.vc), 0],
                            sp: ATTN_PARTS as i32,
                            part: self.attn_part.as_ref().map_or(0, |b| a!(b)),
                            ..Default::default()
                        });
                        ops.push(Op {
                            ty: OP_GEMV,
                            in_mode: IN_PLAIN,
                            out_mode: OUT_RES,
                            n: hidden,
                            k: nh * hd,
                            w: at.w_out.ptr(s),
                            x: ab.act,
                            y: res_y,
                            ..Default::default()
                        });
                        labels.extend(["attn", "attn.o_proj"]);
                    }
                    Mixer::Std(at) => {
                        ops.push(Op {
                            ty: OP_ATTN_STD,
                            n: at.rows as i32,
                            k: at.window as i32,
                            i0: nh,
                            i1: nkv,
                            i2: hd,
                            f0: eps,
                            f1: 1.0 / (hd as f32).sqrt(),
                            x: ab.proj,
                            y: ab.act,
                            i3: qk_once as i32 | c.rope_mode,
                            i4: at.gate,
                            p: {
                                let (kc, vc) = if pass == 0 { (&at.kc, &at.vc) } else { (&at.kv_loops[pass - 1].0, &at.kv_loops[pass - 1].1) };
                                [opt(&at.q_norm), opt(&at.k_norm), a!(self.ropes[at.rope]), ab.pos, a!(kc), a!(vc), 0]
                            },
                            sp: ATTN_PARTS as i32,
                            part: self.attn_part.as_ref().map_or(0, |b| a!(b)),
                            ..Default::default()
                        });
                        ops.push(Op {
                            ty: OP_GEMV,
                            in_mode: IN_PLAIN,
                            out_mode: out_res,
                            n: hidden,
                            k: c.qp as i32,
                            w: at.w_out.ptr(s),
                            x: ab.act,
                            y: res_y,
                            ..Default::default()
                        });
                        labels.extend(["attn", "attn.o_proj"]);
                    }
                    Mixer::Conv(cv) => {
                        ops.push(Op {
                            ty: OP_CONV,
                            i0: hidden,
                            i1: c.conv_width as i32,
                            x: proj,
                            y: ab.act,
                            p: [a!(cv.ring), a!(cv.conv_w), 0, 0, ab.pos, 0, 0],
                            ..Default::default()
                        });
                        ops.push(Op {
                            ty: OP_GEMV,
                            in_mode: IN_PLAIN,
                            out_mode: out_res,
                            n: hidden,
                            k: hp,
                            w: cv.w_out.ptr(s),
                            x: ab.act,
                            y: res_y,
                            ..Default::default()
                        });
                        labels.extend(["conv", "conv.out_proj"]);
                    }
                }
                if l.mhc.is_some() {
                    ops.push(mhc(Some(1), 0));
                    labels.push("mhc");
                }
                let (im, x, sv) = if l.mhc.is_some() { (IN_RMS, mhc_x, [0; 3]) } else { norm_in(opt(&l.post1)) };
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: im,
                    out_mode: OUT_BF16,
                    n: 2 * ip,
                    k: hp,
                    i0: rk,
                    i1: rw,
                    f0: eps,
                    w: l.w_gate_up.ptr(s),
                    x,
                    y: ab.proj,
                    p: [0, 0, a!(l.ln2), 0, 0, 0, 0],
                    s: sv,
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_SWIGLU,
                    out_mode: out_res,
                    n: hidden,
                    k: ip,
                    w: l.w_down.ptr(s),
                    x: ab.proj,
                    y: res_y,
                    ..Default::default()
                });
                labels.extend(["mlp.gate_up", "mlp.down"]);
                if l.mhc.as_ref().is_some_and(|m| m.last) {
                    ops.push(mhc(None, 2));
                    labels.push("mhc");
                }
                post2 = opt(&l.post2);
                if ab.cap != 0
                    && !sw
                    && let Some(j) =
                        self.cap_ids.iter().position(|&id| id == if self.shard.split() { pass * self.shard.total + self.shard.layers.start + li } else { gi })
                {
                    // The residual after this unrolled layer, for a draft model (copy, block 0).
                    ops.push(Op { ty: OP_NORM, k: hidden, i2: 1, x: ab.h, y: ab.cap + (j * c.hidden * 2) as u64, ..Default::default() });
                    labels.push("capture");
                }
                if li + 1 == nl || self.shard.runs.contains(&(gi + 1)) {
                    ends.push(ops.len());
                }
            }
            if self.shard.head {
                if self.shard.return_head {
                    post2 = opt(&self.boundary_norm);
                }
                let head = self.lm_head.as_ref().or(self.embed.as_ref()).unwrap().ptr(s);
                let (im, x, sv) = norm_in(post2);
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: im,
                    out_mode: OUT_LOGITS,
                    n: c.vocab as i32,
                    k: hp,
                    i0: rk,
                    i1: rw,
                    f0: eps,
                    w: head,
                    x,
                    y: ab.logits,
                    p: [ab.tok, ab.pos, a!(self.final_norm), pv, pi, done, 0],
                    s: sv,
                    i4: c.muse.map_or(0, |m| m.2),
                    f3: c.muse.map_or(0.0, |m| m.1),
                    ..Default::default()
                });
                labels.push("lm_head");
                if self.mtp.is_some() {
                    // After the lm_head: tok = the chosen token, pos = this token's + 1 (the entry's slot).
                    let (o, l) = self.mtp_ops(ab, ab.h, a!(self.final_norm), ab.tok, ab.pos, true, pv, pi, done);
                    ops.extend(o);
                    labels.extend(l);
                }
            }
        }

        if let Some((pe, ..)) = c.muse {
            ops.iter_mut().filter(|o| o.ty == OP_GEMV && o.in_mode == IN_SANDWICH).for_each(|o| o.f2 = pe);
        }
        if c.kpad {
            // Zero-padded K under --hz: BF16 GEMVs keep lane = chunk % 32 (op.i2).
            ops.iter_mut().filter(|o| o.ty == OP_GEMV).for_each(|o| o.i2 = 1);
        }
        // Split-K: the same slice counts as the Huffman layouts (split_slices).
        // A tied lm_head shares the embedding matrix, which is stored without split-K.
        let embed_ptr = self.embed.as_ref().map(|e| e.ptr(s));
        for op in ops.iter_mut().filter(|o| o.ty == OP_GEMV) {
            op.sp =
                if op.out_mode == OUT_LOGITS && Some(op.w) == embed_ptr { 0 } else { split_slices(op.n as usize, op.k as usize, self.nw, self.split) as i32 };
            if op.sp > 0 {
                op.part = self.split_part.as_ref().expect("split partials").device_ptr(s).0;
            }
        }
        if self.shard.head {
            ends.push(ops.len());
        }
        (ops, labels, ends)
    }

    /// Build the op table for the persistent megakernel and switch `step` to it.
    pub fn enable_mega(&mut self, ctx_ptx: Option<&str>) -> Result<()> {
        self.mega = Some(self.build_mega(None, ctx_ptx)?.0);
        self.plan_cpu()
    }

    /// The decode megakernel of this model, or with `draft` (`--bit-split`) the one that reads
    /// only the bits in VRAM.
    fn build_mega(&mut self, draft: Option<SplitMode>, ctx_ptx: Option<&str>) -> Result<(Mega, Arc<CudaModule>)> {
        let ctx = self._ctx.clone();
        let (hz, hz2) = (self.hz || draft.is_some(), self.hz2 || draft.is_some());
        let anyk = [self.d.hp, self.d.ip, self.d.qp].iter().any(|k| k % 256 != 0);
        ensure!(self.gemma.is_none() || self.d.sandwich, "Gemma 4 needs the sandwich builds");
        // Pascal has 48 KB per block for the staged input and the static tables together.
        let limit = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        let pk = hz && !self.d.sandwich && (self.d.ip > PK_IP || self.d.ip * 4 + 4096 > limit);
        let c = self.d.clone();
        ensure!(c.llama || c.hd == 256, "megakernel attention assumes head_dim == 256 (= block size)");
        // HZ embedding row: x f32, the row bf16, stream words, LUT (hz_row in mega.cu).
        let embed_row = c.hp * 6 + 32 * 4 * ((4 * c.hp / 8).div_ceil(32) * 2 + 5) + draft.map_or(512, |d| d.lut_bytes());
        // attn_std_op: 512 + 64 + 2048 floats; attn_std_pair (KVZ): 768 + 64 + 2048;
        // attn_op / delta_op fit in that too.
        // attn_g_op (head_dim 512): 1088 + 8 * 512 floats; attn_g_pair (KVZ): 3 * 512 + 64 + 8 * 512.
        // The MLP input is staged as packed bf16 for Gemma (GeGLU) and in the _pk builds.
        let xs_ip = if self.gemma.is_some() || pk { c.ip / 2 } else { c.ip };
        let smem = (xs_ip.max(c.hp).max(c.qp).max(768 + 64 + 2048).max(1088 + 8 * 512).max(3 * 512 + 64 + 8 * 512) * 4).max(embed_row) as u32;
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
        if self.attn_part.is_none() {
            let hd = self
                .layers
                .iter()
                .filter_map(|l| match &l.mixer {
                    Mixer::Std(a) => Some(a.hd),
                    Mixer::Attn(_) => Some(c.hd),
                    _ => None,
                })
                .chain(self.mtp.iter().map(|_| c.hd))
                .max()
                .unwrap_or(0);
            self.attn_part = Some(s.alloc_zeros::<f32>(c.nh + c.nh * ATTN_PARTS * (hd + 2))?);
        }
        if self.split > 0 && self.split_part.is_none() {
            self.split_part = Some(s.alloc_zeros::<f32>(SPLIT_GMAX * (1 + SPLIT_CMAX * HZ_ROWS))?);
        }
        let ab = Acts::of(self);
        let done = s.alloc_zeros::<u32>(1)?;
        let (mut ops, labels, ends) = self.mega_ops(&ab, a!(pv), a!(pi), a!(done));
        if let Some(f) = self.gemma.as_ref().and_then(|g| g.ple_file.as_ref()) {
            // The row of the token being drafted is the table's first.
            ops.iter_mut().filter(|o| o.ty == OP_PLE).for_each(|o| o.p[1] = a!(f.zero));
        }
        // SAFETY: Op is repr(C) plain data.
        // Split-K: the same slice counts as the Huffman layouts (split_slices).
        // Split-K GEMVs (wide GPUs): BF16 has its own builds (with the split loop next to the
        // usual one the GEMVs spill); the Huffman builds have it.
        // The _sp builds run every GEMV through the split-order loop (whole row groups of 4,
        // K % 256 == 0).
        let gemvs = || ops.iter().filter(|o| o.ty == OP_GEMV);
        let any_split = gemvs().any(|o| o.sp > 0) && gemvs().all(|o| (o.n as usize).is_multiple_of(HZ_ROWS) && o.k % 256 == 0);
        let base = match (hz, anyk, self.d.sandwich) {
            (false, _, false) if any_split => "mega_sp",
            (false, _, true) if any_split => "mega_sw_sp",
            (true, false, false) if pk => "mega_hz_pk",
            (true, true, false) if pk => "mega_hz_anyk_pk",
            (false, _, false) => "mega",
            (true, false, false) => "mega_hz",
            (true, true, false) => "mega_hz_anyk",
            (false, _, true) => "mega_sw",
            (true, false, true) => "mega_hz_sw",
            (true, true, true) => "mega_hz_anyk_sw",
        };
        let mut name = if hz2 { base.replacen("mega_hz", "mega_hz2", 1) } else { base.to_string() };
        if self.kvz_on {
            name.push_str("_kvz");
        }
        if let Some(bits) = draft {
            name.push_str(&bits.build());
        }
        let ptx = mega_ptx(&name).ok_or_else(|| anyhow::anyhow!("no megakernel build {name}"))?;
        let m = load_ptx(&ctx, ctx_ptx.unwrap_or(ptx))?;
        if self.kvz_on {
            // Worst case per decode step: every q-head block writes its kv head's k and v
            // (raw rows of hd / 8 units).
            let mut step = 0;
            for l in &self.layers {
                match &l.mixer {
                    Mixer::Std(a) if a.donor.is_none() => step += self.d.nh * 2 * a.hd / 8,
                    Mixer::Attn(_) => step += self.d.nh * 2 * self.d.hd / 8,
                    _ => {}
                }
            }
            let step = step * self.d.loops;
            let mut kz = KvzPool::new(s, step, (step * 16).max(1))?;
            kz.add_module(s, m.clone())?;
            self.kvz = Some(kz);
        }
        let func = m.load_function("mega_step")?;
        // Above 48 KB (Gemma 4 double-wide MLP: 12288 staged floats) dynamic shared memory needs an opt-in.
        let fixed = func.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as u32;
        let limit = ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
        ensure!(
            smem + fixed <= limit,
            "{name}: need {smem} dynamic + {fixed} static shared bytes per block, device limit {limit} (K={}, hidden={})",
            c.ip,
            c.hp
        );
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0 && per_sm <= 8, "megakernel occupancy {per_sm} blocks per SM");
        if std::env::var_os("AMAF_HZ_STATS").is_some() {
            let splits = gemvs().filter(|o| o.sp > 0).count();
            eprintln!("{name}: shared bytes dynamic={smem} static={fixed} limit={limit} blocks/SM={per_sm} split_ops={splits}");
        }
        let grid = self.sms * per_sm;
        let feed = s.alloc_zeros::<u32>(self.d.ctx + 1)?;
        // The first logits op is the model's lm_head (an MTP draft head may follow).
        let head = ops.iter().position(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS).unwrap_or(ops.len());
        ensure!(!self.shard.head || head < ops.len(), "no lm_head op");
        let mut pre = ops[..head].to_vec();
        pre.push(Op { ty: OP_FEED, i0: (self.d.ctx + 1) as i32, p: [a!(self.tok), a!(self.pos), feed.device_ptr(s).0, 0, 0, 0, 0], ..Default::default() });
        if self.mtp.is_some() {
            // After OP_FEED: tok = the next prompt token, pos = the entry's slot.
            pre.extend(self.mtp_ops(&ab, ab.h, a!(self.final_norm), ab.tok, ab.pos, false, 0, 0, 0).0);
        }
        // A tied head on the first GPU runs separately after the residual returns.
        // End both tables with a NOP so the grid clears the previous GEMV counter
        // before switching tables. Only the head advances this shard's position.
        let mut passes = if self.shard.split() && (c.loops > 1 || !self.shard.runs.is_empty()) { pipeline::phases(s, &ops, &ends)? } else { Vec::new() };
        let nop = Op { ty: 5, ..Default::default() };
        let separate;
        let ops = if self.shard.return_head {
            if self.mtp.is_some() {
                // The caller supplies the next prompt token after the final
                // residual returns. OP_FEED only advances the entry position.
                let mut tail = pre.split_off(head);
                tail[0].i0 = 0;
                tail.push(nop);
                // SAFETY: contiguous C-layout op descriptors.
                let bytes = unsafe { std::slice::from_raw_parts(tail.as_ptr().cast::<u8>(), std::mem::size_of_val(tail.as_slice())) };
                passes.push(pipeline::Phase { ops: s.clone_htod(bytes)?, len: tail.len() as i32 });
                pre.push(nop);
            } else {
                *pre.last_mut().unwrap() = nop;
            }
            separate = ops[head..].iter().copied().chain([nop]).collect::<Vec<_>>();
            &separate[..]
        } else {
            // The grid resets the last GEMV counter on entry by table length.
            // Keep MTP prefill and decode aligned when they share counters.
            if self.mtp.is_some() {
                pre.resize(ops.len(), nop);
            }
            &ops[..]
        };
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops)) };
        let pre_bytes = unsafe { std::slice::from_raw_parts(pre.as_ptr() as *const u8, std::mem::size_of_val(pre.as_slice())) };
        let mega = Mega {
            passes,
            embed_row: m.load_function("hz_embed").ok(),
            build: name.clone(),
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
            cnts: s.alloc_zeros(ops.len().max(pre.len()))?,
            timing: false,
            labels,
            pre_ops: s.clone_htod(pre_bytes)?,
            pre_nops: pre.len() as i32,
            host: (ops.to_vec(), pre),
            feed,
            pf: (
                m.load_function("pf_stage")?,
                m.load_function("pf_finish")?,
                m.load_function(if draft.is_some() { "bs_join" } else { "pf_dequant" })?,
                if c.sandwich { None } else { m.load_function("pf_delta").ok().zip(m.load_function("pf_delta_ring").ok()) },
                m.load_function("pf_attn_kq")?,
                m.load_function("pf_attn_q")?,
                m.load_function("pf_conv").ok(),
            ),
            pf_mhc: m.load_function("pf_mhc").ok(),
        };
        Ok((mega, m))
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
                Some(a) => {
                    a.1 += 1;
                    a.2 += ms;
                }
                None => agg.push((l, 1, ms)),
            }
        }
        agg.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok((agg, (t[m.labels.len()] - t[0]) as f64 / 1e6))
    }

    /// Bytes of all GEMV weights and the embedding as stored in VRAM.
    /// Add weights that differ from the loaded ones (`changed`, `loader::changed_tensors`):
    /// only the matrices holding them are uploaded, the rest is shared with the base.
    /// `base`: the maps the model was built from. Returns the variant's number.
    pub fn add_variant(&mut self, base: &HashMap<String, RawTensor>, changed: &HashMap<String, RawTensor>) -> Result<usize> {
        ensure!(self.lfm3, "weight variants: LFM3 only for now");
        ensure!(self.offloaded().is_none(), "weight variants: not with --offload");
        ensure!(!self.kvz_on && !self.shard.split() && self.lanes.is_none(), "weight variants: one GPU, no --kvz, no --parallel");
        ensure!(self.variant.is_none(), "add variants while the base is active");
        let mut used = std::collections::HashSet::new();
        let mut mats = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            let (w_in, out) = match &l.mixer {
                Mixer::Std(_) => {
                    let mut names = vec![format!("{a}.q_proj.weight"), format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")];
                    if base.contains_key(&format!("{a}.qkv_proj.weight")) {
                        names = vec![format!("{a}.qkv_proj.weight")];
                    }
                    names.push(format!("{a}.gate_proj.weight"));
                    (names, format!("{a}.o_proj.weight"))
                }
                _ => (vec![format!("{p}.conv.in_proj.weight")], format!("{p}.conv.out_proj.weight")),
            };
            let slots = [
                (Slot::In, w_in),
                (Slot::Out, vec![out]),
                (Slot::GateUp, vec![format!("{p}.feed_forward.w1.weight"), format!("{p}.feed_forward.w3.weight")]),
                (Slot::Down, vec![format!("{p}.feed_forward.w2.weight")]),
            ];
            for (slot, names) in slots {
                if !names.iter().any(|n| changed.contains_key(n)) {
                    continue;
                }
                let mut v = Vec::new();
                let mut k = 0;
                for n in &names {
                    let t = changed.get(n).or_else(|| base.get(n)).with_context(|| format!("missing tensor {n}"))?;
                    ensure!(t.shape.len() == 2 && t.dtype == "BF16", "{n}: a variant matrix must be 2-D BF16");
                    k = t.shape[1];
                    v.extend(t.bf16()?);
                    used.insert(n.clone());
                }
                mats.push((i, slot, self.mat_layout.upload(&self.stream, v, k, false)?.0));
            }
        }
        if let Some(n) = changed.keys().filter(|n| !used.contains(*n)).min() {
            anyhow::bail!("{n}: differs from the base model, and only the attention, conv and MLP matrices can");
        }
        self.variants.push(mats);
        Ok(self.variants.len() - 1)
    }

    /// Run a variant (`None`: the base weights). A change clears the KV cache and states.
    pub fn set_variant(&mut self, v: Option<usize>) -> Result<()> {
        ensure!(v.is_none_or(|v| v < self.variants.len()), "no such weight variant");
        if v == self.variant {
            return Ok(());
        }
        // (pointer before, pointer after) of every matrix swapped, to repoint the op tables.
        let mut moved = HashMap::new();
        for i in [self.variant, v].into_iter().flatten() {
            for (layer, slot, mat) in &mut self.variants[i] {
                let cur = self.layers[*layer].slot_mut(*slot)?;
                let before = cur.ptr(&self.stream);
                std::mem::swap(cur, mat);
                let after = cur.ptr(&self.stream);
                // Back to the base and on to the next variant: one move, from the first pointer.
                let first = moved.iter().find(|&(_, &to)| to == before).map_or(before, |(&from, _)| from);
                moved.insert(first, after);
            }
        }
        self.variant = v;
        if let Some(m) = self.mega.as_mut() {
            for (table, dev) in [(&mut m.host.0, &mut m.ops), (&mut m.host.1, &mut m.pre_ops)] {
                for o in table.iter_mut().filter(|o| o.ty == OP_GEMV) {
                    o.w = moved.get(&o.w).copied().unwrap_or(o.w);
                }
                // SAFETY: Op is repr(C) plain data.
                let bytes = unsafe { std::slice::from_raw_parts(table.as_ptr().cast::<u8>(), std::mem::size_of_val(table.as_slice())) };
                self.stream.memcpy_htod(bytes, dev)?;
            }
        }
        // Built from the layers' matrices when next needed.
        self.prefill = None;
        self.pf_tried = false;
        self.graph = None;
        self.spec = None;
        self.spec_pair = None;
        self.reset()
    }

    pub fn weight_bytes(&self) -> usize {
        let l: usize = self
            .layers
            .iter()
            .map(|l| {
                let (a, b, _) = l.mixer.mats();
                a.bytes() + b.bytes() + l.w_gate_up.bytes() + l.w_down.bytes() + l.ple.as_ref().map_or(0, |p| p.gate.bytes() + p.proj.bytes())
            })
            .sum::<usize>()
            + self.gemma.as_ref().and_then(|g| g.proj.as_ref()).map_or(0, Mat::bytes);
        let t =
            self.mtp.as_ref().map_or(0, |t| [&t.fc_e, &t.fc_h, &t.attn.w_in, &t.attn.w_out, &t.w_gate_up, &t.w_down, &t.head].iter().map(|m| m.bytes()).sum());
        let v: usize = self.variants.iter().flatten().map(|(_, _, m)| m.bytes()).sum();
        l + t + v + self.embed.as_ref().map_or(0, Mat::bytes) + self.lm_head.as_ref().map_or(0, Mat::bytes)
    }

    /// One MTP step (`MtpHead`) on the activation buffers of `ab`: hidden `h_in` normed with
    /// `norm_in` (the final norm, or the head's own for chained drafts), token id at `tok`,
    /// entry slot at `pos`. Scratch: h2, act, proj; the head's residual stream is `tmp`. With
    /// `head`, the draft lm_head writes the draft to ab.mtok (and increments ab.mpos).
    fn mtp_ops(&self, ab: &Acts, h_in: u64, norm_in: u64, tok: u64, pos: u64, head: bool, pv: u64, pi: u64, done: u64) -> (Vec<Op>, Vec<&'static str>) {
        let t = self.mtp.as_ref().unwrap();
        let s = &self.stream;
        let c = &self.d;
        let a = |x: &CudaSlice<f32>| x.device_ptr(s).0;
        let (hidden, eps) = (c.hidden as i32, c.eps);
        let norm = |x: u64, y: u64, w: u64| Op { ty: OP_NORM, k: hidden, f0: eps, x, y, p: [0, 0, w, 0, 0, 0, 0], ..Default::default() };
        let mut ops = vec![
            norm(h_in, ab.h2, norm_in),
            norm(ab.h2, ab.act, a(&t.norm_h)),
            Op {
                ty: OP_GEMV,
                in_mode: IN_EMBED,
                out_mode: OUT_BF16,
                n: hidden,
                k: hidden,
                f0: eps,
                w: t.fc_e.ptr(s),
                x: self.embed.as_ref().unwrap().ptr(s),
                y: ab.tmp,
                p: [tok, ab.proj, a(&t.norm_e), 0, 0, 0, 0],
                ..Default::default()
            },
            Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_RES, n: hidden, k: hidden, w: t.fc_h.ptr(s), x: ab.act, y: ab.tmp, ..Default::default() },
            Op {
                ty: OP_GEMV,
                in_mode: IN_RMS,
                out_mode: OUT_BF16,
                n: t.attn.n_in,
                k: hidden,
                f0: eps,
                w: t.attn.w_in.ptr(s),
                x: ab.tmp,
                y: ab.proj,
                p: [0, 0, a(&t.ln1), 0, 0, 0, 0],
                ..Default::default()
            },
            Op {
                ty: OP_ATTN,
                n: MAX_CONTEXT as i32,
                i0: c.nh as i32,
                i1: c.nkv as i32,
                i2: c.rd as i32,
                f0: eps,
                f1: 1.0 / (c.hd as f32).sqrt(),
                f2: c.rope_scale,
                x: ab.proj,
                y: ab.act,
                p: [a(&t.attn.q_w1), a(&t.attn.k_w1), a(&self.inv_freq), pos, t.attn.kc.device_ptr(s).0, t.attn.vc.device_ptr(s).0, 0],
                sp: ATTN_PARTS as i32,
                part: self.attn_part.as_ref().map_or(0, |b| b.device_ptr(s).0),
                ..Default::default()
            },
            Op {
                ty: OP_GEMV,
                in_mode: IN_PLAIN,
                out_mode: OUT_RES,
                n: hidden,
                k: (c.nh * c.hd) as i32,
                w: t.attn.w_out.ptr(s),
                x: ab.act,
                y: ab.tmp,
                ..Default::default()
            },
            Op {
                ty: OP_GEMV,
                in_mode: IN_RMS,
                out_mode: OUT_BF16,
                n: 2 * c.ip as i32,
                k: hidden,
                f0: eps,
                w: t.w_gate_up.ptr(s),
                x: ab.tmp,
                y: ab.proj,
                p: [0, 0, a(&t.ln2), 0, 0, 0, 0],
                ..Default::default()
            },
            Op {
                ty: OP_GEMV,
                in_mode: IN_SWIGLU,
                out_mode: OUT_RES,
                n: hidden,
                k: c.ip as i32,
                w: t.w_down.ptr(s),
                x: ab.proj,
                y: ab.tmp,
                ..Default::default()
            },
        ];
        let mut labels = vec!["mtp.norm", "mtp.norm", "mtp.fc_e", "mtp.fc_h", "mtp.in_proj", "mtp.attn", "mtp.o_proj", "mtp.gate_up", "mtp.down"];
        if head {
            ops.push(Op {
                ty: OP_GEMV,
                in_mode: IN_RMS,
                out_mode: OUT_LOGITS,
                n: t.vocab as i32,
                k: hidden,
                f0: eps,
                w: t.head.ptr(s),
                x: ab.tmp,
                y: ab.dlog,
                p: [ab.mtok, ab.mpos, a(&t.norm), pv, pi, done, 0],
                ..Default::default()
            });
            labels.push("mtp.lm_head");
        }
        (ops, labels)
    }

    /// Capture the residual stream after the unrolled layers `ids` (Nanbeige loops count
    /// every pass) in every op table, for a draft model. Call before `enable_mega`.
    pub fn enable_capture(&mut self, ids: &[usize]) -> Result<()> {
        ensure!(self.mega.is_none(), "enable_capture after enable_mega");
        let c = &self.d;
        ensure!(c.llama && (!c.sandwich || c.muse.is_some()) && self.gemma.is_none(), "layer captures need a pre-norm Llama-like or Muse Glimmer model");
        ensure!(!c.sandwich || !self.shard.split(), "Muse Glimmer: layer captures on one GPU only");
        ensure!(self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_))), "layer captures need attention-only layers");
        let n = if self.shard.split() { self.shard.total } else { self.layers.len() } * c.loops;
        // (A sandwich layer's output is formed by the next layer: not the last one's.)
        let n = n - c.sandwich as usize;
        if let Some(&m) = ids.iter().find(|&&i| i >= n) {
            anyhow::bail!("capture layer {m}: the model has {n} (unrolled) layers");
        }
        self.cap_ids = ids.to_vec();
        self.cap_step = if ids.is_empty() { None } else { Some(self.stream.alloc_zeros(CAP_TOKENS * ids.len() * c.hidden)?) };
        Ok(())
    }

    /// The capture rows of the last decode step / verify (`Step`) or prefill chunk
    /// (`Prefill`): `rows` x `[capture id][hidden]` BF16.
    pub fn captures(&self, which: CapBuf, rows: usize) -> Result<Vec<u16>> {
        let buf = match which {
            CapBuf::Step => self.cap_step.as_ref(),
            CapBuf::Prefill => self.cap_pf.as_ref(),
        }
        .context("no capture rows (enable_capture, batched prefill)")?;
        let n = rows * self.cap_ids.len() * self.d.hidden;
        ensure!(n <= buf.len(), "{rows} capture rows: the buffer holds {}", buf.len() / (self.cap_ids.len() * self.d.hidden));
        Ok(self.stream.clone_dtoh(&buf.slice(..n))?)
    }

    /// Device address and row width (values) of the capture rows, for a draft model's append.
    pub fn capture_ptr(&self, which: CapBuf) -> Option<(u64, usize)> {
        let buf = match which {
            CapBuf::Step => self.cap_step.as_ref(),
            CapBuf::Prefill => self.cap_pf.as_ref(),
        }?;
        Some((buf.device_ptr(&self.stream).0, self.cap_ids.len() * self.d.hidden))
    }

    /// The CUDA context and stream (a draft model runs on the same stream).
    pub fn cuda(&self) -> (Arc<CudaContext>, Arc<CudaStream>) {
        (self._ctx.clone(), self.stream.clone())
    }

    /// Feed the captures to the DFlash drafter `d` (its target layers captured: `enable_capture`),
    /// from the next token on. Needs the megakernel.
    pub fn attach_dflash(&mut self, d: crate::dflash::Dflash) -> Result<()> {
        ensure!(self.mega.is_some(), "a DFlash draft model needs the megakernel");
        ensure!(self.cap_ids == d.cfg.target_layer_ids, "the captured layers are not the draft model's");
        ensure!(self.host_pos == 0, "attach_dflash at position {}", self.host_pos);
        self.dflash = Some(Box::new(d));
        Ok(())
    }

    /// Load the Gemma 4 assistant in `dir`: `assist_drafts` drafts with it.
    pub fn attach_assistant(&mut self, dir: &std::path::Path) -> Result<()> {
        use crate::assist::{Assistant, Embed, Kv, Target};
        let g = self.gemma.as_ref().context("the assistant is a draft model for Gemma 4")?;
        ensure!(!self.shard.split() && !self.kvz_on && self.lanes.is_none(), "the assistant: one GPU, no --kvz, no --parallel");
        let m = self.mega.as_ref().context("the assistant needs the megakernel")?;
        let s = self.stream.clone();
        // The last layer of each kind (its cache may be an earlier layer's).
        let kv = |global: bool| -> Result<Kv> {
            let o = m.host.0.iter().rev().find(|o| o.ty == OP_ATTN_G && (o.k == 0) == global).context("the assistant needs sliding and global layers")?;
            Ok(Kv { k: o.p[4], v: o.p[5], heads: o.i1 as usize, hd: o.i2 as usize, rows: o.n as usize, window: o.k as usize, inv_freq: o.p[2] })
        };
        let head = m.host.0.iter().find(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS).context("no lm_head op")?;
        let k = self.d.hp;
        let embed = match self.embed.as_ref().context("no embedding")?.inner() {
            Mat::Bf(w) => Embed::Bf16 { w: w.device_ptr(&s).0, k },
            Mat::Hz(h) => {
                let f = m.embed_row.clone().context("no hz_embed in this megakernel build")?;
                f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, hz_row_smem(k) as i32)?;
                Embed::Hz { desc: h.desc.device_ptr(&s).0, k, f }
            }
            _ => anyhow::bail!("the assistant: weights in BF16 or --hz only"),
        };
        let t = Target {
            hidden: self.d.hidden,
            vocab: self.d.vocab,
            ctx: self.d.ctx,
            eps: head.f0,
            final_norm: head.p[2],
            embed_scale: g.embed_scale,
            embed,
            sliding: kv(false)?,
            global: kv(true)?,
        };
        self.assist = Some(Box::new(Assistant::load(&self._ctx, &s, dir, t)?));
        self.assist_src = None;
        Ok(())
    }

    /// Whether `verify` of one draft takes a 2-token pass.
    pub fn has_pair_verify(&self) -> bool {
        self.spec_pair.is_some()
    }

    pub fn has_assistant(&self) -> bool {
        self.assist.is_some()
    }

    /// Drafts `from .. n` after `prev` (the token the last step / verify returned) from the
    /// assistant, with their probabilities (`from` > 0: go on after the last call's); none if the
    /// context changed since.
    pub fn assist_drafts(&mut self, prev: u32, from: usize, n: usize) -> Result<Vec<(u32, f32)>> {
        let (Some(a), Some((h, pos))) = (self.assist.as_mut(), self.assist_src) else { return Ok(Vec::new()) };
        if pos != self.host_pos {
            return Ok(Vec::new());
        }
        a.drafts(prev, pos, h, from, n)
    }

    pub fn dflash(&self) -> Option<&crate::dflash::Dflash> {
        self.dflash.as_deref()
    }

    /// Append `rows` capture rows of positions `pos0 ..` to the drafter's context. A drafter
    /// ahead of `pos0` (after a rewind) is cut back first; one behind it (after `restore`) is
    /// left out of step: it drafts nothing until `reset`.
    fn df_append(&mut self, which: CapBuf, rows: usize, pos0: usize) -> Result<()> {
        let Some((ptr, _)) = self.capture_ptr(which) else { return Ok(()) };
        let Some(d) = self.dflash.as_mut() else { return Ok(()) };
        if d.len() > pos0 {
            d.truncate(pos0);
        }
        if d.len() == pos0 && rows > 0 {
            d.append(ptr, rows, pos0)?;
        }
        Ok(())
    }

    /// Draft tokens after `prev` (the token the last step / verify returned) from the DFlash
    /// drafter: `block_size - 1` of them, or none without a drafter in step with the position.
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        let pos = self.host_pos;
        let Some(d) = self.dflash.as_mut() else { return Ok(Vec::new()) };
        if d.len() != pos || pos + d.cfg.block > self.d.ctx {
            return Ok(Vec::new());
        }
        d.propose(prev, pos)
    }

    /// Megakernel grid size and op count, if enabled.
    pub fn mega_info(&self) -> Option<(u32, i32)> {
        self.mega.as_ref().map(|m| (m.grid, m.nops))
    }

    fn launch_mega(&mut self) -> Result<()> {
        self.launch_mega_table(false)
    }

    /// `pre`: the prefill table (no lm_head; the next prompt token comes from `feed`).
    fn launch_mega_table(&mut self, pre: bool) -> Result<()> {
        if self.cpu_plan.is_some() {
            return self.run_cpu_table(pre);
        }
        let m = self.mega.as_mut().unwrap();
        let cfg = LaunchConfig { grid_dim: (m.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
        let nops = if pre { m.pre_nops } else { m.nops };
        unsafe {
            let mut b = self.stream.launch_builder(&m.func);
            b.arg(if pre { &m.pre_ops } else { &m.ops }).arg(&nops).arg(&mut m.bar).arg(&m.bar_base);
            let null = 0u64;
            if m.timing {
                b.arg(&mut m.times);
            } else {
                b.arg(&null);
            }
            b.arg(&mut m.cnts);
            b.launch_cooperative(cfg)?;
        }
        m.bar_base += (nops as u64 - 1) * m.grid as u64;
        Ok(())
    }

    /// Keep at most `bytes` of a verify GEMV's staged inputs in shared memory (the rest in
    /// global memory, `_xg` builds), as on a GPU with less shared memory. Before `spec_tokens`.
    pub fn set_spec_xcap(&mut self, bytes: usize) {
        self.spec_xcap = Some(bytes);
    }

    /// Tokens a `verify` call checks (`SPEC_T`), or 0 when this model cannot verify: needs the
    /// megakernel and a compatible verify build
    /// (AMAF_SPEC_DBG prints why not).
    pub fn spec_tokens(&mut self) -> usize {
        if self.split_bits.is_some() {
            return 0; // drafts and checks by itself
        }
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

    fn spec_setup(&mut self) -> Result<()> {
        self.spec = Some(self.spec_build(SPEC_T)?);
        // Only a speed-up: without it a single draft takes the full verify.
        self.spec_pair = if self.assist.is_some() { self.spec_build(2).ok() } else { None };
        Ok(())
    }

    /// Recurrent layers, and the bytes of one's projection row.
    fn keep_row(&self) -> (usize, usize) {
        let rows = self.layers.iter().filter(|l| l.mixer.recurrent()).map(|l| l.mixer.mats().2 as usize * 2);
        (rows.clone().count(), rows.max().unwrap_or(0).next_multiple_of(256))
    }

    /// The verify build of `want` tokens: `_spec` (`SPEC_T`), or `_spec2` (2, for `batch_step`:
    /// no global staging).
    fn spec_build(&mut self, want: usize) -> Result<Spec> {
        ensure!(!self.on_cpu(), "the CPU computes some layers (--offload-mode)");
        ensure!(
            self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_) | Mixer::Attn(_) | Mixer::Delta(_) | Mixer::Conv(_))),
            "needs attention, DeltaNet or conv layers"
        );
        let m = self.mega.as_ref().context("needs the megakernel")?;
        // KVZ: mega_hz2_kvz -> mega_hz2_spec_kvz (build.rs appends _kvz to every build).
        let (main, tag) = (want == SPEC_T, if want == SPEC_T { "_spec".to_string() } else { format!("_spec{want}") });
        let name = match m.build.strip_suffix("_kvz") {
            Some(b) => format!("{b}{tag}_kvz"),
            None => format!("{}{tag}", m.build),
        };
        let ptx = mega_ptx(&name).ok_or_else(|| anyhow::anyhow!("no verify build {name}"))?;
        // AMAF_SPEC_T: tokens of an AMAF_SPEC_PTX build compiled with another SPEC.
        let env = |k: &str| std::env::var(k).ok().filter(|_| main);
        let t = env("AMAF_SPEC_T").and_then(|v| v.parse().ok()).unwrap_or(want);
        // LFM3 conv rings (16 slots, slot = pos % 16) are not rolled back: a rejected token's
        // slot is rewritten before any later token reads it while width + t - 3 < 16.
        ensure!(
            !self.layers.iter().any(|l| matches!(l.mixer, Mixer::Conv(_))) || self.d.conv_width + t <= 18,
            "conv width {} too wide for {t}-token verify",
            self.d.conv_width
        );
        ensure!(self.cap_step.is_none() || t <= CAP_TOKENS, "{t}-token verify: captures hold {CAP_TOKENS}");
        let (s, c) = (self.stream.clone(), self.d.clone());
        // AMAF_SPEC_PTX: an alternative build of the same kernel (A/B tests).
        let alt = env("AMAF_SPEC_PTX").map(std::fs::read_to_string).transpose()?;
        let mut module = load_ptx(&self._ctx, alt.as_deref().unwrap_or(ptx))?;
        let mut func = module.load_function("mega_step")?;
        // Shared memory: SPEC_T packed inputs of the widest K, the embedding GEMV's (K = hp) plus
        // the Huffman embedding row's scratch past them, or the attention ops' needs.
        let one = self.mega_ops(&Acts::default(), 0, 0, 0).0;
        let erow = if self.hz { c.hp * 2 + 32 * 4 * ((4 * c.hp / 8).div_ceil(32) * 2 + 5) + 512 } else { 0 };
        // attn_std_op: 512 + 64 + 2048 floats; attn_std_pair (KVZ): 768 + 64 + 2048;
        // attn_g_op (Gemma 4, head_dim 512): 1088 + 8 * 512; attn_g_pair (KVZ): 3 * 512 + 64 + 8 * 512.
        let att = if self.gemma.is_some() { 3 * 512 + 64 + 8 * 512 } else { 768 + 64 + 2048 };
        let other = (t * c.hp * 2 + erow).max(att * 4);
        let shared_of = |f: &CudaFunction| -> Result<usize> { Ok(f.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as usize) };
        let limit = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        // Staged inputs a GEMV may keep in shared memory (AMAF_SPEC_XCAP / set_spec_xcap: less,
        // as on a smaller GPU). The GEMVs beyond it (the MLP down projection of a wide FFN:
        // Nanbeige 4.3's 4 x 10752 bf16 on sm_75) stage their last tokens in global memory, in
        // the _xg builds; the sums keep their order (bit-identical).
        let xcap_of = |fixed: usize| {
            let env = std::env::var("AMAF_SPEC_XCAP").ok().and_then(|v| v.parse().ok());
            (limit - fixed.min(limit)).min(self.spec_xcap.or(env).unwrap_or(usize::MAX))
        };
        let mut xcap = xcap_of(shared_of(&func)?);
        let gemvs = || one.iter().filter(|o| o.ty == OP_GEMV);
        let mut xg = None;
        if gemvs().any(|o| t * o.k as usize * 2 > xcap) {
            for o in gemvs().filter(|o| t * o.k as usize * 2 > xcap) {
                ensure!(
                    o.in_mode == IN_SWIGLU && o.out_mode == OUT_RES,
                    "{name}: a GEMV (K = {}) needs {} shared bytes for {t} tokens, {xcap} available",
                    o.k,
                    t * o.k as usize * 2
                );
            }
            let xname = match name.strip_suffix("_kvz") {
                Some(b) => format!("{b}_xg_kvz"),
                None => format!("{name}_xg"),
            };
            // AMAF_SPEC_PTX: that build must have been compiled with SPEC_XG.
            if alt.is_none() {
                let xptx = mega_ptx(&xname).ok_or_else(|| anyhow::anyhow!("{name}: inputs beyond shared memory and no {xname} build"))?;
                module = load_ptx(&self._ctx, xptx)?;
                func = module.load_function("mega_step")?;
            }
            xcap = xcap_of(shared_of(&func)?);
            xg = Some(xname);
        }
        // A spilled GEMV keeps its first xg_t tokens in shared memory.
        let spill = |k: usize| t * k * 2 > xcap;
        let xg_t = |k: usize| (xcap / (k * 2)).min(t - 1);
        let xs = gemvs().map(|o| o.k as usize).map(|k| if spill(k) { xg_t(k) * k * 2 } else { t * k * 2 }).max().unwrap_or(0);
        let smem = xs.max(other) as u32;
        let fixed = shared_of(&func)? as u32;
        let name = xg.unwrap_or(name);
        ensure!(smem + fixed <= limit as u32, "{name}: {smem} + {fixed} shared bytes, limit {limit}");
        // KVZ: the verify module writes the same overflow pool (its counters are synced
        // around every launch, verify()).
        if let Some(kz) = self.kvz.as_mut() {
            kz.add_module(&s, module.clone())?;
        }
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0, "{name}: occupancy 0");
        let grid = self.sms * per_sm;
        ensure!(grid as usize >= t || self.layers.iter().all(|l| l.mhc.is_none()), "{name}: {grid} blocks, mHC needs one per token");
        // Token region: activations (bf16), logits, argmax partials and counter.
        let al = |b: usize| b.div_ceil(256) * 256;
        let gl = |f: fn(&GemmaState) -> usize| self.gemma.as_ref().map_or(0, f);
        let lens = [self.h.len(), self.h2.len(), self.tmp.len(), self.proj.len(), self.act.len(), gl(|g| g.raw.len()), gl(|g| g.buf.len())];
        let mut offs = Vec::new();
        let mut r = 0usize;
        for &n in &lens {
            offs.push(r);
            r += al(n * 2);
        }
        let (o_logits, o_pv, o_pi, o_done) =
            (r, r + al(c.vocab * 4), r + al(c.vocab * 4) + al(grid as usize * 4), r + al(c.vocab * 4) + 2 * al(grid as usize * 4));
        // --bit-split goes back to any checked token by replaying the recurrent layers.
        let replay = self.split_bits.is_some();
        let (keeps, keep_row) = if replay { self.keep_row() } else { (0, 0) };
        // The MTP head's draft logits, apart from the model's (`verify_with` reads those).
        let o_dlog = o_done + 256;
        let o_keep = o_dlog + self.mtp.as_ref().map_or(0, |m| al(m.vocab * 4));
        let ts = o_keep + keeps * keep_row;
        let region = s.alloc_zeros::<u8>(ts * t)?;
        let tok = s.alloc_zeros::<u32>(t)?;
        let pos = s.alloc_zeros::<i32>(t)?;
        let (rb, tb, pb) = (region.device_ptr(&s).0, tok.device_ptr(&s).0, pos.device_ptr(&s).0);
        let mut tables = Vec::with_capacity(t);
        let mut labels0 = Vec::new();
        let mut ends0 = Vec::new();
        let mut mtp_tmp = Vec::new();
        for i in 0..t {
            let base = rb + (i * ts) as u64;
            let ab = Acts {
                h: base + offs[0] as u64,
                h2: base + offs[1] as u64,
                tmp: base + offs[2] as u64,
                proj: base + offs[3] as u64,
                act: base + offs[4] as u64,
                logits: base + o_logits as u64,
                tok: tb + 4 * i as u64,
                pos: pb + 4 * i as u64,
                raw: if self.gemma.is_some() { base + offs[5] as u64 } else { 0 },
                buf: if self.gemma.is_some() { base + offs[6] as u64 } else { 0 },
                mtok: self.mtp.as_ref().map_or(0, |m| m.mtok.device_ptr(&s).0 + 4 * i as u64),
                mpos: self.mtp.as_ref().map_or(0, |m| m.mpos.device_ptr(&s).0 + 4 * i as u64),
                dlog: base + o_dlog as u64,
                cap: self.cap_step.as_ref().map_or(0, |c| c.device_ptr(&s).0 + (i * self.cap_ids.len() * self.d.hidden * 2) as u64),
                keep: if keeps > 0 { base + o_keep as u64 } else { 0 },
            };
            mtp_tmp.push((ab.tmp, ab.h));
            let (tb, lb, ends) = self.mega_ops(&ab, base + o_pv as u64, base + o_pi as u64, base + o_done as u64);
            tables.push(tb);
            labels0 = lb;
            ends0 = ends;
        }
        // Split-K GEMVs (Huffman builds): per-token counters and partials (mega.cu SPLIT_PART).
        let any_split = tables[0].iter().any(|o| o.ty == OP_GEMV && o.sp > 0);
        // BF16 _sp builds sum in split-K order inside one warp (gemv_split_t): no partials.
        let split_part = if any_split && self.hz { Some(s.alloc_zeros::<f32>(t * SPLIT_GMAX * (1 + SPLIT_CMAX * HZ_ROWS))?) } else { None };
        let part = split_part.as_ref().map_or(0, |b| b.device_ptr(&s).0);
        // Attention split over idle blocks: as many parts as in a decode step (mega.cu attn_parts).
        let dgrid = m.grid as i32;
        for tb in tables.iter_mut() {
            for o in tb.iter_mut().filter(|o| o.part != 0 && matches!(o.ty, OP_ATTN | OP_ATTN_STD | OP_ATTN_G)) {
                let n = o.i1 * ((o.i0 / o.i1 + 1) / 2);
                o.sp_pad = o.sp.min(dgrid / n).max(1);
            }
        }
        // DeltaNet: one op for all tokens (delta_op_t) with its layer's snapshot buffers.
        let mut snaps = Vec::new();
        let mut delta_ops: HashMap<u64, (u64, u64)> = HashMap::new();
        for (li, l) in self.layers.iter().enumerate() {
            if let Mixer::Delta(d) = &l.mixer {
                if replay && let Some((_, st, _)) = snaps.first() {
                    // Nobody reads the snapshots: one buffer takes them all. (`exact_build` places
                    // the rings.)
                    let st: &CudaSlice<f32> = st;
                    delta_ops.insert(d.state.device_ptr(&s).0, (st.device_ptr(&s).0, 0));
                    continue;
                }
                let st = s.alloc_zeros::<f32>(d.state.len() * (t - 1).max(1))?;
                let rg = s.alloc_zeros::<f32>(if replay { 1 } else { d.ring.len() * t })?;
                delta_ops.insert(d.state.device_ptr(&s).0, (st.device_ptr(&s).0, rg.device_ptr(&s).0));
                snaps.push((li, st, rg));
            }
        }
        // GEMVs once (token 0's op, regions ts apart); runs of other ops token by token.
        let mut flat: Vec<Op> = Vec::new();
        let mut who: Vec<Option<usize>> = Vec::new();
        let mut labels: Vec<&'static str> = Vec::new();
        let mut ends = Vec::new();
        let n0 = tables[0].len();
        let mut i = 0;
        while i < n0 {
            if tables[0][i].ty == OP_GEMV || tables[0][i].ty == OP_MHC {
                let o = tables[0][i];
                flat.push(Op { ts: ts as i64, part: if o.sp > 0 { part } else { 0 }, ..o });
                who.push(None);
                labels.push(labels0[i]);
                i += 1;
            } else if tables[0][i].ty == OP_DELTA {
                let o = tables[0][i];
                let &(st, rg) = delta_ops.get(&o.w).context("DeltaNet op without its layer")?;
                flat.push(Op { ts: ts as i64, s: [st, rg, 0], ..o });
                who.push(None);
                labels.push(labels0[i]);
                i += 1;
            } else {
                // Keep captures at the end of a pass separate from the
                // next pass's normalization when flattening across tokens.
                let limit = if self.shard.split() { ends0[ends.len()] } else { n0 };
                let j = (i..limit).find(|&j| matches!(tables[0][j].ty, OP_GEMV | OP_DELTA | OP_MHC)).unwrap_or(limit);
                for (k, tb) in tables.iter().enumerate() {
                    flat.extend_from_slice(&tb[i..j]);
                    who.extend(std::iter::repeat_n(Some(k), j - i));
                    labels.extend_from_slice(&labels0[i..j]);
                }
                i = j;
            }
            if ends0.get(ends.len()) == Some(&i) {
                ends.push(flat.len());
            }
        }
        // Global staging: per block, the spilled tokens of the widest spilled GEMV.
        let xg_len = flat.iter().filter(|o| o.ty == OP_GEMV && spill(o.k as usize)).map(|o| (t - xg_t(o.k as usize)) * o.k as usize * 2).max().unwrap_or(0);
        let xg_buf = if xg_len > 0 { Some(s.alloc_zeros::<u8>(grid as usize * xg_len)?) } else { None };
        if let Some(b) = xg_buf.as_ref() {
            let p = b.device_ptr(&s).0;
            for o in flat.iter_mut().filter(|o| o.ty == OP_GEMV && spill(o.k as usize)) {
                (o.xg, o.xg_t) = (p, xg_t(o.k as usize) as i32);
            }
        }
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, std::mem::size_of_val(flat.as_slice())) };
        if std::env::var_os("AMAF_SPEC_DBG").is_some() {
            eprintln!("{name}: {t} tokens, {} ops, grid {grid}, shared {smem} + {fixed}, region {ts} B, global staging {xg_len} B per block", flat.len());
        }
        let phases = if self.shard.split() { pipeline::phases(&s, &flat, &ends)? } else { Vec::new() };
        Ok(Spec {
            phases,
            ts,
            offsets: offs,
            t,
            func,
            ops: s.clone_htod(bytes)?,
            who,
            logits: o_logits,
            nops: flat.len() as i32,
            grid,
            smem,
            cnts: s.alloc_zeros(flat.len() + 1)?,
            _region: region,
            _split_part: split_part,
            _xg: xg_buf,
            module,
            tok,
            pos,
            snaps,
            mtp_tmp,
            prof: if !self.shard.split() && std::env::var_os("AMAF_SPEC_PROF").is_some() {
                Some((s.alloc_zeros(flat.len() + 1)?, labels.clone(), vec![0.0; flat.len()], 0))
            } else {
                None
            },
            host: flat,
        })
    }

    /// Speculative step: feed `prev` (the token the last step returned) and the guesses
    /// `drafts` (at most `spec_tokens() - 1`; padded), and return the greedy tokens that
    /// follow: the one after `prev`, and one more for every leading guess that matched.
    /// Identical to as many `step` calls. The position advances by the returned count and
    /// `step(None)` continues from the last returned token.
    pub fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        self.verify_with(prev, drafts, None)
    }

    /// `verify` with the tokens picked by `choose` from the logits after each one fed (None:
    /// greedy); the last of them has to be passed to the next `step` / `verify`.
    pub fn verify_with(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        if self.spec_pair.as_ref().is_some_and(|p| drafts.len() < p.t) && self.spec_tokens() > 0 {
            std::mem::swap(&mut self.spec, &mut self.spec_pair);
            let out = self.verify_t(prev, drafts, choose);
            std::mem::swap(&mut self.spec, &mut self.spec_pair);
            return out;
        }
        self.verify_t(prev, drafts, choose)
    }

    fn verify_t(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        ensure!(self.spec_tokens() > 0, "speculative verify not available for this model");
        let sp = self.spec.as_mut().unwrap();
        let t = sp.t;
        let p0 = self.host_pos;
        ensure!(p0 + t <= self.d.ctx, "context limit {} reached", self.d.ctx);
        let mut ids = Vec::with_capacity(t);
        ids.push(prev);
        ids.extend(drafts.iter().take(t - 1));
        while ids.len() < t {
            ids.push(*ids.last().unwrap());
        }
        self.prepare_verify(&ids)?;
        self.launch_verify(None)?;
        let sp = self.spec.as_ref().unwrap();
        let s = self.stream.clone();
        let y = s.clone_dtoh(&sp.tok)?;
        let out = accept(&ids, drafts.len(), &y, choose, |i| sp.logits_of(&s, i, self.d.vocab))?;
        self.commit_verify(&out)?;
        Ok(out)
    }

    fn prepare_verify(&mut self, ids: &[u32]) -> Result<()> {
        let sp = self.spec.as_mut().unwrap();
        let (p0, t) = (self.host_pos, sp.t);
        let posv: Vec<i32> = (0..t).map(|i| (p0 + i) as i32).collect();
        let s = self.stream.clone();
        s.memcpy_htod(ids, &mut sp.tok)?;
        s.memcpy_htod(&posv, &mut sp.pos)?;
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&s, t * k.step)?;
            k.copy_counters(&s, &k.mods[0].clone(), &sp.module)?;
        }
        Ok(())
    }

    fn launch_verify(&mut self, phase: Option<usize>) -> Result<()> {
        let sp = self.spec.as_mut().unwrap();
        let s = self.stream.clone();
        let m = self.mega.as_mut().unwrap();
        let (ops, nops) = phase.map_or((&sp.ops, sp.nops), |i| (&sp.phases[i].ops, sp.phases[i].len));
        let cfg = LaunchConfig { grid_dim: (sp.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: sp.smem };
        unsafe {
            let mut b = s.launch_builder(&sp.func);
            let null = 0u64;
            b.arg(ops).arg(&nops).arg(&mut m.bar).arg(&m.bar_base);
            match sp.prof.as_mut() {
                Some(p) => b.arg(&mut p.0),
                None => b.arg(&null),
            };
            b.arg(&mut sp.cnts);
            b.launch_cooperative(cfg)?;
        }
        m.bar_base += (nops as u64 - 1) * sp.grid as u64;
        if let Some(k) = self.kvz.as_ref() {
            // Rejected tokens' overflow rows stay allocated (the pool only grows).
            k.copy_counters(&s, &sp.module, &k.mods[0])?;
        }
        if let Some((tb, labels, acc, n)) = sp.prof.as_mut() {
            let tv = s.clone_dtoh(tb)?;
            for (i, a) in acc.iter_mut().enumerate() {
                *a += (tv[i + 1] - tv[i]) as f64 / 1e6;
            }
            *n += 1;
            if *n % 50 == 0 {
                let mut agg: Vec<(&str, f64)> = Vec::new();
                for (l, a) in labels.iter().zip(acc.iter()) {
                    match agg.iter_mut().find(|x| x.0 == *l) {
                        Some(x) => x.1 += a / *n as f64,
                        None => agg.push((l, a / *n as f64)),
                    }
                }
                let tot: f64 = agg.iter().map(|x| x.1).sum();
                eprintln!("verify ({n}): {tot:.3} ms: {}", agg.iter().map(|(l, a)| format!("{l} {a:.3}")).collect::<Vec<_>>().join(", "));
            }
        }
        Ok(())
    }

    fn commit_verify(&mut self, out: &[u32]) -> Result<()> {
        let (a, p0) = (out.len(), self.host_pos);
        let s = self.stream.clone();
        let t = self.spec.as_ref().unwrap().t;
        // DeltaNet: the state and ring after the last accepted token.
        let sp = self.spec.as_ref().unwrap();
        for (li, st, rg) in &sp.snaps {
            let Mixer::Delta(d) = &mut self.layers[*li].mixer else { unreachable!() };
            let (n, rn) = (d.state.len(), d.ring.len());
            if a < t {
                s.memcpy_dtod(&st.slice((a - 1) * n..a * n), &mut d.state)?;
            }
            s.memcpy_dtod(&rg.slice((a - 1) * rn..a * rn), &mut d.ring)?;
        }
        self.host_pos = p0 + a;
        s.memcpy_htod(&[(p0 + a) as i32], &mut self.pos)?;
        s.memcpy_htod(&[out[a - 1]], &mut self.tok)?;
        let ((tmp, h), tok) = (sp.mtp_tmp[a - 1], sp.tok.device_ptr(&s).0 + 4 * (a as u64 - 1));
        if let Some(m) = self.mtp.as_mut() {
            m.src = Some(MtpSrc { tmp, i: a - 1, h, tok });
        }
        self.df_append(CapBuf::Step, a, p0)?;
        let sp = self.spec.as_ref().unwrap();
        if self.assist.is_some()
            && let Some(o) = sp.host.iter().find(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS)
        {
            self.assist_src = Some((o.s[1] + ((a - 1) * sp.ts) as u64, self.host_pos));
        }
        Ok(())
    }

    /// A decode step's table ran, `host_pos` is after it: its MTP draft is mtok[0], its residual
    /// in tmp; the assistant starts from the residual lm_head stored.
    fn mtp_after_step(&mut self) {
        if self.assist.is_some()
            && let Some(o) = self.mega.as_ref().and_then(|m| m.host.0.iter().find(|o| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS))
        {
            self.assist_src = Some((o.s[1], self.host_pos));
        }
        let at = |b: &CudaSlice<u16>| b.device_ptr(&self.stream).0;
        let src = MtpSrc { tmp: at(&self.tmp), i: 0, h: at(&self.h), tok: self.tok.device_ptr(&self.stream).0 };
        if let Some(m) = self.mtp.as_mut() {
            m.src = Some(src);
        }
    }

    /// Whether this model drafts with an MTP head (`mtp_drafts`).
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() && self.mega.is_some()
    }

    /// Up to `n` (at most `MTP_CHAIN`) draft tokens after the last returned token from the MTP
    /// head: the last step's / verify's own draft, then chained head steps (one launch).
    pub fn mtp_drafts(&mut self, n: usize) -> Result<Vec<u32>> {
        self.mtp_drafts_after(None, n)
    }

    /// `mtp_drafts` after `prev`, chosen from the last logits in any way (None: the greedy
    /// token). The run's own draft follows the greedy token: after another one the head starts
    /// over from the hidden state (and rewrites its KV entry).
    pub fn mtp_drafts_after(&mut self, prev: Option<u32>, n: usize) -> Result<Vec<u32>> {
        let n = n.min(MTP_CHAIN);
        let Some(MtpSrc { tmp: src, i: mi, tok, .. }) = self.mtp.as_ref().and_then(|t| t.src) else { return Ok(Vec::new()) };
        if n == 0 || self.mega.is_none() {
            return Ok(Vec::new());
        }
        let s = self.stream.clone();
        self._ctx.bind_to_thread()?;
        if let Some(prev) = prev {
            let mut greedy = [0u32];
            // SAFETY: `tok` is a live device token id; the copy is synchronous.
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut greedy, tok)? };
            if greedy[0] != prev {
                return self.mtp_redo(prev, n);
            }
        }
        if n == 1 || self.host_pos + n > self.d.ctx {
            let t = self.mtp.as_ref().unwrap();
            return Ok(vec![s.clone_dtoh(&t.mtok.slice(mi..mi + 1))?[0]]);
        }
        if self.mtp.as_ref().unwrap().chain.is_none() {
            let chain = self.mtp_table(false)?;
            self.mtp.as_mut().unwrap().chain = Some(chain);
        }
        let tmp = self.tmp.device_ptr(&s).0;
        let t = self.mtp.as_mut().unwrap();
        // SAFETY: device-to-device copies within live allocations, on this stream.
        unsafe {
            if src != tmp {
                cudarc::driver::result::memcpy_dtod_async(tmp, src, self.d.hidden * 2, s.cu_stream())?;
            }
            cudarc::driver::result::memcpy_dtod_async(t.ctok.device_ptr(&s).0, t.mtok.device_ptr(&s).0 + 4 * mi as u64, 4, s.cu_stream())?;
        }
        s.memcpy_htod(&[(self.host_pos + 1) as i32], &mut t.cpos)?;
        self.launch_mtp(false)?;
        Ok(s.clone_dtoh(&self.mtp.as_ref().unwrap().ctok.slice(0..n))?)
    }

    /// Draft `n` tokens after `prev` from the last final hidden state, with a chain of its own.
    #[doc(hidden)]
    pub fn mtp_redo(&mut self, prev: u32, n: usize) -> Result<Vec<u32>> {
        ensure!((1..=MTP_CHAIN).contains(&n), "{n} drafts");
        let h = self.mtp.as_ref().and_then(|t| t.src).context("no step to draft after")?.h;
        if self.host_pos + MTP_CHAIN > self.d.ctx {
            return Ok(Vec::new());
        }
        if self.mtp.as_ref().unwrap().redo.is_none() {
            let redo = self.mtp_table(true)?;
            self.mtp.as_mut().unwrap().redo = Some(redo);
        }
        let s = self.stream.clone();
        let own = self.h.device_ptr(&s).0;
        if h != own {
            // SAFETY: a device-to-device copy within live allocations, on this stream.
            unsafe { cudarc::driver::result::memcpy_dtod_async(own, h, self.d.hidden * 2, s.cu_stream())? };
        }
        let t = self.mtp.as_mut().unwrap();
        s.memcpy_htod(&[prev], &mut t.ctok.slice_mut(0..1))?;
        s.memcpy_htod(&[self.host_pos as i32], &mut t.cpos)?;
        self.launch_mtp(true)?;
        Ok(s.clone_dtoh(&self.mtp.as_ref().unwrap().ctok.slice(1..=n))?)
    }

    /// The op table of `MtpHead::chain`, or of `MtpHead::redo`: (ops, their count, counters).
    fn mtp_table(&self, redo: bool) -> Result<(CudaSlice<u8>, i32, CudaSlice<u32>)> {
        let s = &self.stream;
        let mut ab = Acts::of(self);
        let m = self.mega.as_ref().unwrap();
        let (pv, pi, done) = (m._pv.device_ptr(s).0, m._pi.device_ptr(s).0, m._done.device_ptr(s).0);
        let t = self.mtp.as_ref().unwrap();
        let (ct, cp, tn) = (t.ctok.device_ptr(s).0, t.cpos.device_ptr(s).0, t.norm.device_ptr(s).0);
        let mut ops = Vec::new();
        for k in 0..MTP_CHAIN - usize::from(!redo) {
            let (h, norm) = if redo && k == 0 { (ab.h, self.final_norm.device_ptr(s).0) } else { (ab.tmp, tn) };
            ab.mtok = ct + 4 * (k as u64 + 1);
            ab.mpos = cp;
            ops.extend(self.mtp_ops(&ab, h, norm, ct + 4 * k as u64, cp, true, pv, pi, done).0);
        }
        for op in ops.iter_mut().filter(|o| o.ty == OP_GEMV) {
            op.sp = split_slices(op.n as usize, op.k as usize, self.nw, self.split) as i32;
            if op.sp > 0 {
                op.part = self.split_part.as_ref().expect("split partials").device_ptr(s).0;
            }
        }
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops.as_slice())) };
        Ok((s.clone_htod(bytes)?, ops.len() as i32, s.alloc_zeros::<u32>(ops.len())?))
    }

    /// Run `MtpHead::chain` / `redo`: always the whole table (the kernel resets op counters by
    /// its length).
    fn launch_mtp(&mut self, redo: bool) -> Result<()> {
        let s = self.stream.clone();
        let t = self.mtp.as_mut().unwrap();
        let (ops, nops, cnts) = if redo { t.redo.as_mut() } else { t.chain.as_mut() }.unwrap();
        let m = self.mega.as_mut().unwrap();
        let cfg = LaunchConfig { grid_dim: (m.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
        // SAFETY: the arguments of mega_step; the op table points at live buffers.
        unsafe {
            let null = 0u64;
            s.launch_builder(&m.func).arg(&*ops).arg(&*nops).arg(&mut m.bar).arg(&m.bar_base).arg(&null).arg(&mut *cnts).launch_cooperative(cfg)?;
        }
        m.bar_base += (*nops as u64 - 1) * m.grid as u64;
        Ok(())
    }

    /// Whether `save` / `restore` work: they need the megakernel.
    pub fn can_snapshot(&self) -> bool {
        self.mega.is_some()
    }

    /// Whether `rewind` works: snapshots work and every layer is attention (the KV cache
    /// is the only state, indexed by position).
    pub fn can_rewind(&self) -> bool {
        self.can_snapshot() && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_) | Mixer::Attn(_)))
    }

    /// Rows and window of the layers whose KV cache is a ring shorter than the context.
    fn ring(&self) -> Option<(usize, usize)> {
        self.layers.iter().find_map(|l| match &l.mixer {
            Mixer::Std(a) if a.rows < self.d.ctx => Some((a.rows, a.window)),
            _ => None,
        })
    }

    /// The oldest position whose rows a ring still holds, for a sequence at `pos` (0: all).
    fn ring_from(&self, r: RingPos, pos: usize) -> usize {
        self.ring().map_or(0, |(rows, _)| r.from.max((r.high.max(pos) + RING_SLACK).saturating_sub(rows)))
    }

    /// The first position `rewind` can go back to: the next token needs a whole window.
    fn floor(&self, r: RingPos, pos: usize) -> usize {
        match (self.ring_from(r, pos), self.ring()) {
            (from, Some((_, window))) if from > 0 => from + window - 1,
            _ => 0,
        }
    }

    /// The first position of `lane` that `rewind` can go back to (0: any), if `can_rewind`. The
    /// current one is always fine.
    pub fn rewind_floor(&self, lane: usize) -> usize {
        match &self.lanes {
            Some(l) if l.live() != lane => self.floor(l.ring[lane], l.pos[lane]),
            _ => self.floor(self.ring_pos, self.host_pos),
        }
    }

    /// Tokens `rewind` can always go back (None: any number).
    pub fn rewind_reach(&self) -> Option<usize> {
        self.ring().map(|(rows, window)| rows - window - RING_SLACK)
    }

    /// Go back to position `p` (≤ the current one, ≥ `rewind_floor`): the KV rows after it are
    /// overwritten by the next tokens fed.
    pub fn rewind(&mut self, p: usize) -> Result<()> {
        ensure!(self.can_rewind() && p <= self.host_pos, "rewind not possible");
        let floor = self.floor(self.ring_pos, self.host_pos);
        ensure!(p >= floor || p == self.host_pos, "rewind to {p}: the attention windows are kept from {floor} on");
        self.ring_pos.high = self.ring_pos.high.max(self.host_pos);
        self.split_clear();
        self.assist_src = None;
        self.stream.memcpy_htod(&[p as i32], &mut self.pos)?;
        self.host_pos = p;
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(p);
        }
        if let Some(k) = &self.kvz
            && k.stale(&self.stream)?
        {
            self.kvz_compact()?;
        }
        Ok(())
    }

    /// The position (tokens fed since the last reset).
    pub fn position(&self) -> usize {
        self.host_pos
    }

    /// The KV caches (K, V), Gemma's shared layers left out.
    fn kv_views(&mut self) -> Vec<(&mut CudaSlice<u16>, &mut CudaSlice<u16>, Layout)> {
        let kvz = self.kvz_on;
        let at = |k: &CudaSlice<u16>, ctx: usize, hd: usize| Layout { heads: k.len() / kv_len(1, ctx, hd, kvz), ctx, hd };
        let hd = self.d.hd;
        let mut v = Vec::new();
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Std(a) if a.donor.is_none() => {
                    let l = at(&a.kc, a.rows, a.hd);
                    v.push((&mut a.kc, &mut a.vc, l));
                    for (k, vv) in &mut a.kv_loops {
                        v.push((k, vv, l));
                    }
                }
                Mixer::Attn(a) => {
                    let l = at(&a.kc, MAX_CONTEXT, hd);
                    v.push((&mut a.kc, &mut a.vc, l));
                }
                _ => {}
            }
        }
        if let Some(t) = &mut self.mtp {
            let l = at(&t.attn.kc, MAX_CONTEXT, hd);
            v.push((&mut t.attn.kc, &mut t.attn.vc, l));
        }
        v
    }

    /// KVZ: drop the overflow rows that no lane's rows up to its position use. Returns the others.
    fn kvz_compact(&mut self) -> Result<Vec<u16>> {
        let (s, p) = (self.stream.clone(), self.host_pos);
        let views = self.kv_views();
        let layouts: Vec<Layout> = views.iter().map(|v| v.2).collect();
        let live = views.iter().flat_map(|(k, v, l)| [(k.device_ptr(&s).0, *l, p), (v.device_ptr(&s).0, *l, p)]);
        let mut caches: Vec<_> = live.collect();
        caches.extend(self.lanes.iter().flat_map(|l| l.held_kv(&layouts)));
        self.kvz.as_mut().context("no KVZ caches")?.compact(&s, &caches)
    }

    /// The recurrent states (DeltaNet, short convolution), whole. `conv_state` is left out:
    /// only the non-megakernel path uses it, and snapshots need the megakernel.
    fn state_views(&mut self) -> Vec<&mut CudaSlice<f32>> {
        states_of(&mut self.layers)
    }

    /// Copy the state (KV rows up to the position, recurrent states) to host memory.
    pub fn save(&mut self) -> Result<Snapshot> {
        ensure!(self.can_snapshot(), "snapshots need the megakernel");
        self.split_settle()?;
        let p = self.host_pos;
        let (ctx, from) = (self.d.ctx, self.ring_from(self.ring_pos, p));
        let floor = self.floor(self.ring_pos, p);
        let stream = self.stream.clone();
        let mut kv = Vec::new();
        let pool = self.kvz.as_ref().map(|k| k.read(&stream)).transpose()?;
        for (k, vv, l) in self.kv_views() {
            let from = if l.ctx < ctx { from } else { 0 };
            for c in [&*k, &*vv] {
                save_rows(&stream, l, from..p, pool.as_deref(), &mut kv, |r, b| Ok(stream.memcpy_dtoh(&c.slice(r.start / 2..r.end / 2), b)?))?;
            }
        }
        let mut st = Vec::new();
        for s in self.state_views() {
            st.push(stream.clone_dtoh(&*s)?);
        }
        stream.synchronize()?;
        let mut s = Snapshot::new(p, kv, st.into_iter().map(StateBuf::pack).collect());
        s.floor = floor;
        Ok(s)
    }

    /// Load a state saved by `save` on this model.
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        ensure!(self.can_snapshot(), "snapshots need the megakernel");
        self.restore_parts(&s.reader(), &mut 0, &mut 0)
    }

    fn restore_parts(&mut self, s: &SnapReader, kv: &mut usize, state: &mut usize) -> Result<()> {
        self.split_clear();
        let stream = self.stream.clone();
        let mut i = *kv;
        // KVZ: the other lanes' overflow rows stay, this one's are appended.
        self.host_pos = 0;
        let mut pool = match (&self.kvz, &self.lanes) {
            (Some(_), Some(_)) => Some(self.kvz_compact()?),
            (k, _) => k.is_some().then(Vec::new),
        };
        let kept = pool.as_ref().map_or(0, Vec::len);
        let mut from = 0;
        for (k, vv, l) in self.kv_views() {
            for c in [k, vv] {
                let first = restore_rows(&stream, l, s, &mut i, pool.as_mut(), |r, b| Ok(stream.memcpy_htod(b, &mut c.slice_mut(r.start / 2..r.end / 2))?))?;
                from = from.max(first);
            }
        }
        *kv = i;
        if let (Some(k), Some(rows)) = (self.kvz.as_mut(), &pool) {
            k.write(&stream, rows, kept)?;
        }
        for d in self.state_views() {
            stream.memcpy_htod(&*s.state(*state)?, d)?;
            *state += 1;
        }
        stream.memcpy_htod(&[s.pos() as i32], &mut self.pos)?;
        self.host_pos = s.pos();
        self.ring_pos = RingPos { from, high: 0 };
        self.assist_src = None;
        stream.synchronize()?;
        if let Some(d) = self.dflash.as_mut() {
            // The snapshot has no draft context: no drafts until the next reset.
            d.truncate(0);
            if s.pos() > 0 && std::env::var_os("AMAF_SPEC_DBG").is_some() {
                eprintln!("dflash: state restored at {}: no drafts until the next reset", s.pos());
            }
        }
        Ok(())
    }

    /// Clear recurrent state and KV position.
    pub fn reset(&mut self) -> Result<()> {
        self.split_clear();
        self.assist_src = None;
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
        let others = self.lanes.as_ref().is_some_and(|l| l.others_hold());
        if let Some(k) = self.kvz.as_mut() {
            if !others {
                k.reset(&self.stream)?;
            } else if k.stale(&self.stream)? {
                self.kvz_compact()?;
            }
        }
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(0);
        }
        self.ring_pos = RingPos::default();
        Ok(())
    }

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

    /// Set up batched prefill: chunks of `AMAF_PREFILL_T` tokens (`prefill_len`; halved while
    /// its buffers would take more than half the free VRAM). Leaves `prefill` unset when the
    /// model has matrices it cannot GEMM (8-bit).
    fn prefill_setup(&mut self) -> Result<()> {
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
        let per_tok = (lens.iter().sum::<usize>() + cap_row) * 2 + kmax * 2 + nmax * 4 + qmax * 4 + one.len() * std::mem::size_of::<Op>() + 8;
        let free = self._ctx.mem_get_info()?.0;
        // The last bits of a chunk's GEMMs follow its length: with KVZ caches take the chunk the
        // plain ones would leave room for.
        let free_plain = free.saturating_sub(self.kvz_saved_bytes());
        // Bit-split weights: the BF16 model's chunk. No longer than the KV rings have room for.
        let mut t = prefill_len(self.split_bits.is_none() && mats.values().any(|m| m.shape().is_some())).min(self.rewind_reach().unwrap_or(usize::MAX));
        // + cuBLAS workspace and kernels.
        while t > 16 && t * per_tok + wmax * 2 + (64 << 20) > free_plain / 2 {
            t /= 2;
        }
        ensure!(t * per_tok + wmax * 2 + (64 << 20) <= free, "not enough free VRAM");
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
                steps.push(PfStep::Gemm { at: flat.len(), n: o.n, k: o.k, w: o.w, src });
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
                    *st = PfStep::Attn { at, nh: o.i0 as u32, nkv: o.i1 as u32, hd, qw, fa: fi };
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
            eprintln!("prefill: chunk {t}, attention (head_dim/queries per warp) {a:?}, shared memory limit {smem_max}");
        }
        stage.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, m.smem as i32)?;
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, std::mem::size_of_val(flat.as_slice())) };
        self.prefill = Some(Prefill {
            t,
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
            q: s.alloc_zeros(t * qmax.max(1))?,
            ops: s.clone_htod(bytes)?,
            host: if self.lanes.is_some() { flat } else { Vec::new() },
            lane: self.lanes.as_ref().map_or(0, |l| l.live()),
            steps,
            cnts: s.alloc_zeros(seqmax.max(1))?,
            tok,
            pos,
            _acts: acts,
            x: s.alloc_zeros(t * kmax)?,
            y: s.alloc_zeros(t * nmax)?,
            // (Bit-split matrices are joined in the exact pass's buffer.)
            w: s.alloc_zeros(if self.split_bits.is_some() { 1 } else { wmax.max(1) })?,
        });
        Ok(())
    }

    /// Run up to `prefill.t` prompt tokens batched (no logits): KV caches and states advance.
    /// `next`: the token after the chunk.
    fn prefill_chunk(&mut self, ids: &[u32], next: u32) -> Result<()> {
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
        Ok(())
    }

    fn prefill_chunk_run(&mut self, ids: &[u32], next: u32) -> Result<()> {
        use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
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
        for st in &pf.steps {
            match *st {
                PfStep::Gemm { at, n: rows, k, w, ref src } => {
                    let ops = ops0 + at as u64 * osz;
                    let x = pf.x.device_ptr(&s).0;
                    let y = pf.y.device_ptr(&s).0;
                    unsafe {
                        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
                        s.launch_builder(&pf.stage).arg(&ops).arg(&x).launch(cfg)?;
                    }
                    tick!(0);
                    let wd = match *src {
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
                    };
                    let (one, zero) = (1.0f32, 0.0f32);
                    unsafe {
                        cudarc::cublas::result::gemm_ex(
                            *pf.blas.handle(),
                            cublasOperation_t::CUBLAS_OP_T,
                            cublasOperation_t::CUBLAS_OP_N,
                            rows,
                            n as i32,
                            k,
                            &one as *const f32 as *const _,
                            wd as *const _,
                            cudaDataType::CUDA_R_16BF,
                            k,
                            x as *const _,
                            cudaDataType::CUDA_R_16BF,
                            k,
                            &zero as *const f32 as *const _,
                            y as *mut _,
                            cudaDataType::CUDA_R_32F,
                            rows,
                            cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        )?;
                        tick!(2);
                        let cfg = LaunchConfig { grid_dim: ((rows as u32).div_ceil(256), n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                        s.launch_builder(&pf.finish).arg(&ops).arg(&y).arg(&rows).launch(cfg)?;
                    }
                    tick!(3);
                }
                PfStep::Seq { at, m: per } => {
                    let ops = ops0 + at as u64 * osz;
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
                PfStep::Attn { at, nh, nkv, hd, qw, fa } => {
                    let ops = ops0 + at as u64 * osz;
                    let (q, nt) = (pf.q.device_ptr(&s).0, n as i32);
                    unsafe {
                        let cfg = LaunchConfig { grid_dim: (nkv + nh, n as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: m.smem };
                        s.launch_builder(&pf.attn).arg(&ops).arg(&q).launch(cfg)?;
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
                    let ops = ops0 + at as u64 * osz;
                    let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                    // SAFETY: pf_mhc reads n ops at `ops`, whose buffers live in self.
                    unsafe {
                        s.launch_builder(pf.mhc.as_ref().unwrap()).arg(&ops).launch(cfg)?;
                    }
                    tick!(4);
                }
                PfStep::Conv { at, ch } => {
                    let ops = ops0 + at as u64 * osz;
                    let nt = n as i32;
                    unsafe {
                        let cfg = LaunchConfig { grid_dim: (ch.div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                        s.launch_builder(pf.conv.as_ref().unwrap()).arg(&ops).arg(&nt).launch(cfg)?;
                    }
                    tick!(4);
                }
                PfStep::Delta { at, items, conv } => {
                    let ops = ops0 + at as u64 * osz;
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

    /// Feed `token` (or, with `None`, the argmax of the previous step) and
    /// return the greedy next token.
    pub fn step(&mut self, token: Option<u32>) -> Result<u32> {
        ensure!(self.host_pos < self.d.ctx, "context limit {} reached", self.d.ctx);
        if self.split_bits.is_some() {
            return self.split_step(token);
        }
        if let Some(t) = token {
            self.stream.memcpy_htod(&[t], &mut self.tok)?;
        }
        if self.mega.is_some() {
            if let Some(k) = self.kvz.as_mut() {
                let need = k.step;
                k.reserve(&self.stream, need)?;
            }
            self.launch_mega()?;
            self.host_pos += 1;
            self.mtp_after_step();
            self.df_append(CapBuf::Step, 1, self.host_pos - 1)?;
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
                Some(a) => {
                    a.1 += 1;
                    a.2 += ms;
                    a.3 += bytes;
                }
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
        if self.split_bits.is_some() {
            return self.split_logits();
        }
        Ok(self.stream.clone_dtoh(&self.logits)?)
    }

    /// Bytes of the KV caches (+ the KVZ overflow pool as allocated now).
    pub fn kv_bytes(&self) -> usize {
        let mut b = self.kvz.as_ref().map_or(0, |k| k.cap * 16);
        if let Some(t) = &self.mtp {
            b += (t.attn.kc.len() + t.attn.vc.len()) * 2;
        }
        if let Some(g) = &self.gemma {
            b += g.mirrors.values().map(|(k, v)| (k.len() + v.len()) * 2).sum::<usize>();
        }
        for l in &self.layers {
            match &l.mixer {
                Mixer::Std(a) => b += (a.kc.len() + a.vc.len() + a.kv_loops.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>()) * 2,
                Mixer::Attn(a) => b += (a.kc.len() + a.vc.len()) * 2,
                _ => {}
            }
        }
        b
    }

    /// KVZ: bytes of rows stored raw in the overflow pool so far (None without --kvz).
    pub fn kvz_overflow_bytes(&self) -> Result<Option<usize>> {
        match &self.kvz {
            Some(k) => Ok(Some(k.counters(&self.stream)?.0 * 16)),
            None => Ok(None),
        }
    }

    /// VRAM the KVZ caches (with the overflow pool) save against plain ones.
    fn kvz_saved_bytes(&self) -> usize {
        let Some(k) = &self.kvz else { return 0 };
        // kv_len: rows of up to 256 values in 1.5 hd + 8 bytes instead of 2 hd.
        let saved = |c: &CudaSlice<u16>, hd: usize| {
            let row = hd.min(256);
            c.len() * 2 / (row * 3 / 2 + 8) * (row / 2 - 8)
        };
        let caches: usize = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Std(a) if a.donor.is_none() => {
                    a.kv_loops.iter().map(|(k, v)| saved(k, a.hd) + saved(v, a.hd)).sum::<usize>() + saved(&a.kc, a.hd) + saved(&a.vc, a.hd)
                }
                Mixer::Attn(a) => saved(&a.kc, self.d.hd) + saved(&a.vc, self.d.hd),
                _ => 0,
            })
            .sum();
        (caches * self.lanes()).saturating_sub(k.cap * 16)
    }

    /// KV cache length.
    pub fn context(&self) -> usize {
        self.d.ctx
    }

    pub fn is_u8(&self) -> bool {
        self.embed.as_ref().is_some_and(Mat::is_u8)
    }

    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }
}
