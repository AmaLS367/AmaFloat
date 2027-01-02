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
mod draft;
mod eager;
mod embeds;
mod kv;
mod lanes;
mod load;
mod mat;
mod mega;
mod offload;
pub(crate) mod pipeline;
mod prefill;
mod spec;
mod state;
use crate::bitsplit::SplitMode;
use crate::kvz::{self, Layout};
pub use crate::snapshot::Snapshot;
use crate::snapshot::{KvRows, SnapReader, StateBuf};
pub use draft::CapBuf;
use kv::*;
pub(crate) use kv::{KvzPool, restore_rows, save_rows};
use mat::*;
pub(crate) use mat::{HzWeights, Pinned};
pub(crate) use offload::available_ram;
pub use pipeline::Pipeline;
use pipeline::Shard;
use prefill::*;
use spec::*;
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
    /// The lm_head's first `vocab` rows; None: read from the target's own BF16 matrix.
    head: Option<Mat>,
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
    /// The draft's logits.
    dlog: u64,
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
    /// `rows_input`: the embedding row of the next step.
    inp: Option<CudaSlice<u16>>,
    /// More lm_heads of the same shape (`add_heads`), and the one in use (0: `lm_head`).
    heads: Vec<Mat>,
    head: usize,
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
    /// The input row of a model fed with embeddings (`llama::Config::rows_input`; 0: token ids).
    inp: u64,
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
            inp: m.inp.as_ref().map_or(0, p),
        }
    }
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

/// Tokens per verify of the `_spec` builds (mega.cu SPEC_T).
pub const SPEC_T: usize = 4;
/// Most tokens per verify the capture rows hold (`cap_step`).
pub(crate) const CAP_TOKENS: usize = 16;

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
        let t = self
            .mtp
            .as_ref()
            .map_or(0, |t| [&t.fc_e, &t.fc_h, &t.attn.w_in, &t.attn.w_out, &t.w_gate_up, &t.w_down].into_iter().chain(&t.head).map(|m| m.bytes()).sum());
        let v: usize = self.variants.iter().flatten().map(|(_, _, m)| m.bytes()).sum();
        l + t + v + self.embed.as_ref().map_or(0, Mat::bytes) + self.lm_head.iter().chain(&self.heads).map(Mat::bytes).sum::<usize>()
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
            if self.ring().is_some_and(|(rows, _)| self.host_pos >= rows)
                && let Some(k) = self.kvz.as_ref()
                && k.used + k.step > k.cap
                && k.stale(&self.stream)?
            {
                self.kvz_compact()?;
            }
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
