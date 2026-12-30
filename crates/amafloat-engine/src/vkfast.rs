//! Vulkan decode engine (`--backend vulkan`): the CUDA megakernel's op table (fast.rs),
//! run as one compute dispatch per op (amafloat-gpu shaders/ops.comp). Every op of a
//! token is recorded once into a command buffer with a barrier after each op; a token
//! is one submission of it. Token and position live in device memory (`state`), so the
//! recorded commands never change: the lm_head's argmax writes the next token, a prompt
//! token's `FEED` op the next prompt id.
//!
//! The GEMVs sum in the megakernel's order (shaders/ops.comp), so BF16 and Huffman
//! (`--hz`) weights give identical logits, as on CUDA.
//!
//! Prompts are prefilled in chunks of up to 256 tokens (vkprefill.rs); `AMAF_VK_PREFILL=0`:
//! a token at a time (the decode body with `FEED`).

mod lanes;

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use amafloat_gpu::device::{Api, Buffer, Gpu, Graph, HgemvGpu, Step};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};

use crate::Arch;
use crate::kvz::{self, Layout};
use crate::llama::{Family, LayerKind};
use crate::loader::RawTensor;
use crate::sampling::Choose;
use crate::snapshot::{KvRows, Snapshot, StateBuf};
use crate::spec::accept;
use crate::vkdflash::{DflashConfig, VkDflash};
use crate::vkprefill::row_stride;
use crate::vkprefill::{Act, BodyOp, Prefill};
use crate::vkspec::{SPEC_T, VkSpec};

/// Op table entry (layout of `Op` in ops.comp).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, Pod, Zeroable)]
pub struct VkOp {
    pub ty: i32,
    pub in_mode: i32,
    pub out_mode: i32,
    pub n: i32,
    pub k: i32,
    pub i0: i32,
    pub i1: i32,
    pub i2: i32,
    pub i3: i32,
    pub i4: i32,
    pub f0: f32,
    pub f1: f32,
    /// IN_SANDWICH post-norm eps (0: f0); OUT_LOGITS multiplier before the softcap (0: none).
    pub f2: f32,
    pub f3: f32,
    pub w: u64,
    pub x: u64,
    pub y: u64,
    pub p: [u64; 8],
    pub s: [u64; 4],
}
const _: () = assert!(size_of::<VkOp>() == 176);

pub const OP_GEMV: i32 = 0;
pub const OP_DELTA: i32 = 1;
pub const OP_ATTN: i32 = 2;
pub const OP_ATTN_STD: i32 = 3;
pub const OP_CONV: i32 = 4;
pub const OP_ATTN_G: i32 = 6;
pub const OP_PLE: i32 = 7;
pub const OP_FEED: i32 = 15;
pub const OP_NORM: i32 = 16;
/// SenseNova-Loop hyper-connections around a block (ops.comp K_MISC).
pub const OP_MHC: i32 = 17;
pub const OP_ARGMAX: i32 = 20;
pub const IN_PLAIN: i32 = 0;
pub const IN_RMS: i32 = 1;
pub const IN_SWIGLU: i32 = 2;
pub const IN_GATED: i32 = 3;
pub const IN_EMBED: i32 = 4;
pub const IN_SANDWICH: i32 = 5;
pub const IN_GEGLU: i32 = 6;
pub const OUT_BF16: i32 = 0;
pub const OUT_RES: i32 = 1;
pub const OUT_LOGITS: i32 = 2;

/// Rows per Huffman group, LUT bits (the kernels' layout).
pub(crate) const HZ_ROWS: usize = 4;
pub(crate) const HZ_LB: u32 = 8;
/// Workgroups of a GEMV dispatch per core (8 warps each).
pub(crate) const WG_PER_CORE: usize = 4;
pub use crate::DEFAULT_CONTEXT;

/// A GEMV weight matrix in device memory.
pub enum VMat {
    Bf {
        buf: Buffer,
        n: usize,
        k: usize,
    },
    /// Huffman-coded; `desc` = [stream, off, lo, lut, slices | n << 32, 0] for ops.comp.
    Hz {
        g: HgemvGpu,
        desc: Buffer,
        bytes: usize,
    },
    /// Of a layer a looped model visits repeatedly; `true` in its first visit.
    Shared(Arc<VMat>, bool),
}

impl VMat {
    pub fn addr(&self) -> u64 {
        match self {
            VMat::Bf { buf, .. } => buf.addr,
            VMat::Shared(m, _) => m.addr(),
            VMat::Hz { desc, .. } => desc.addr,
        }
    }
    pub fn bytes(&self) -> usize {
        match self {
            VMat::Bf { n, k, .. } => n * k * 2,
            VMat::Shared(m, true) => m.bytes(),
            VMat::Shared(_, false) => 0,
            VMat::Hz { bytes, .. } => *bytes,
        }
    }
    fn n(&self) -> usize {
        match self {
            VMat::Bf { n, .. } => *n,
            VMat::Shared(m, _) => m.n(),
            VMat::Hz { g, .. } => g.n,
        }
    }
    fn hz(&self) -> bool {
        matches!(self.inner(), VMat::Hz { .. })
    }

    /// The matrix itself, through `Shared`.
    fn inner(&self) -> &VMat {
        match self {
            VMat::Shared(m, _) => m.inner(),
            m => m,
        }
    }
}

struct AttnLayer {
    w_in: VMat,
    w_out: VMat,
    bias: Option<Buffer>,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    /// KV caches per pass over the layer stack (Nanbeige loops: one per pass).
    kv: Vec<(Buffer, Buffer)>,
    window: usize,
    rope: usize,
    /// Sigmoid output gate (proj = [q | k | v | gate]): 0 none, 1 per head (LFM3), 2 per
    /// channel (Muse Glimmer).
    gate: i32,
}

/// LFM3 gated short convolution.
struct ConvLayer {
    w_in: VMat,
    w_out: VMat,
    /// Taps f32 [hidden][8] (the first conv_width used), ring of the last 8 inputs f32 [hidden][8].
    conv_w: Buffer,
    ring: Buffer,
    width: usize,
}

/// Qwen3.5 gated attention.
struct GatedAttn {
    w_in: VMat,
    w_out: VMat,
    q_w1: Buffer,
    k_w1: Buffer,
    kc: Buffer,
    vc: Buffer,
}

/// Qwen3.5 Gated DeltaNet.
struct DeltaLayer {
    w_in: VMat,
    w_out: VMat,
    conv_w: Buffer,
    neg_a: Buffer,
    dt_bias: Buffer,
    norm_w: Buffer,
    ring: Buffer,
    state: Buffer,
}

/// Gemma 4 attention (layer head_dim 256 or 512; KV-shared layers read a donor's caches).
struct GemmaAttn {
    w_in: VMat,
    w_out: VMat,
    q_norm: Buffer,
    k_norm: Option<Buffer>,
    kv: Option<(Buffer, Buffer)>,
    donor: Option<usize>,
    window: usize,
    rope: usize,
    hd: usize,
}

/// Gemma 4 per-layer input block: x += post_norm(proj(gelu(gate(x)) * input)), x *= scalar.
struct PleLayer {
    gate: VMat,
    proj: VMat,
    norm: Buffer,
    scalar: f32,
}

/// Gemma 4 model-level state.
struct GemmaState {
    /// per_layer_model_projection [layers * 256, hidden].
    proj: VMat,
    norm: Buffer,
    /// embed_tokens_per_layer in host-visible memory, split at token `split` (buffer size limits).
    tables: Vec<Buffer>,
    split: usize,
    /// Projection output; per layer [gate out | per-layer input] (2 x 256); block output.
    raw: Buffer,
    buf: Buffer,
    tmp: Buffer,
    embed_scale: f32,
    softcap: f32,
    post: Vec<(Buffer, Buffer)>,
    ple: Vec<PleLayer>,
    inter: Vec<usize>,
}

enum Mixer {
    Std(AttnLayer),
    Conv(ConvLayer),
    Gemma(GemmaAttn),
    Gated(GatedAttn),
    Delta(DeltaLayer),
}

impl Mixer {
    fn mats(&self) -> [&VMat; 2] {
        match self {
            Mixer::Std(a) => [&a.w_in, &a.w_out],
            Mixer::Conv(a) => [&a.w_in, &a.w_out],
            Mixer::Gemma(a) => [&a.w_in, &a.w_out],
            Mixer::Gated(a) => [&a.w_in, &a.w_out],
            Mixer::Delta(a) => [&a.w_in, &a.w_out],
        }
    }
}

struct Layer {
    mixer: Mixer,
    ln1: Buffer,
    ln2: Buffer,
    /// Sandwich norms (LFM3): post-norms of the mixer and MLP outputs.
    post1: Option<Buffer>,
    post2: Option<Buffer>,
    w_gate_up: VMat,
    w_down: VMat,
    mhc: Option<MhcLayer>,
}

/// SenseNova-Loop: a layer's hyper-connections, as in fast.rs.
struct MhcLayer {
    /// (weight, bias) of the mixer's and the MLP's router, shared by the layer's visits.
    routers: Arc<[(Buffer, Buffer); 2]>,
    /// The first / last mHC layer of a pass: the residual streams start / end here.
    first: bool,
    last: bool,
    iterations: i32,
}

#[derive(Clone, Debug)]
struct Dims {
    /// Qwen3.5 (zero-centred norms, DeltaNet layers); else Llama-like.
    q35: bool,
    /// Qwen3.5: rotary dims, DeltaNet value / key heads.
    rd: usize,
    nvh: usize,
    nkh: usize,
    hidden: usize,
    /// GEMV input lengths (zero-padded to multiples of 256 under --hz when needed).
    hp: usize,
    ip: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    qp: usize,
    eps: f32,
    vocab: usize,
    ctx: usize,
    /// Some K % 256 != 0: BF16 GEMVs use lane = chunk % 32 (op.i2), as the padded Huffman layout.
    kpad: bool,
    norm_once: bool,
    norm_groups: usize,
    loops: usize,
    /// Sandwich norms (LFM3): block outputs go to `tmp`, the next GEMV's input stage adds
    /// their post-norm to the residual.
    sandwich: bool,
    /// KVZ caches.
    kvz: bool,
    /// OP_ATTN_STD RoPE bits (Phi-3 rotary dims << 16; llama::Config::rope_mode).
    rope_mode: i32,
    /// Muse Glimmer: (post-norm eps, logit multiplier, softcap).
    muse: Option<(f32, f32, i32)>,
}

/// One op dispatch of a graph.
#[derive(Clone)]
struct OpStep {
    kernel: &'static str,
    spec: [u32; 3],
    idx: usize,
    groups: u32,
    label: &'static str,
}

pub struct VkModel {
    // Graphs first: dropped before the buffers they use.
    decode: Option<Graph>,
    prefill: Option<Graph>,
    pf: Option<Prefill>,
    /// Speculative verify (set up on first use; before `vk`: its graph and buffers go first).
    spec: Option<VkSpec>,
    /// Several sequences (`enable_lanes`; before `vk` too).
    lanes: Option<lanes::Lanes>,
    /// DFlash draft model fed the captures (before `vk`, as its graphs are).
    dflash: Option<Box<VkDflash>>,
    vk: Gpu,
    hz: bool,
    d: Dims,
    layers: Vec<Layer>,
    embed: VMat,
    lm_head: Option<VMat>,
    final_norm: Buffer,
    _ropes: Vec<Buffer>,
    gemma: Option<GemmaState>,
    h: Buffer,
    h2: Buffer,
    /// Block output of the sandwich-norm models.
    tmp: Buffer,
    proj: Buffer,
    act: Buffer,
    ebuf: Buffer,
    logits: Buffer,
    /// [tok, pos, prompt end] (u32, i32, i32), device local.
    state: Buffer,
    /// Host copy of `state` after each token.
    readback: Buffer,
    ids: Buffer,
    table: Buffer,
    ops: Vec<VkOp>,
    labels: Vec<&'static str>,
    host_pos: usize,
    weight_bytes: usize,
    kvz: Option<VkKvz>,
    /// The decode body through lm_head and argmax with its dispatches (verify tables).
    verify_body: Vec<BodyOp>,
    spec_tried: bool,
    /// Unrolled layers whose residual output a draft model reads, and the decode step's
    /// capture row (`cap_ids.len()` x hidden bf16; the prefill and verify have per-token rows).
    cap_ids: Vec<usize>,
    cap: Option<Buffer>,
}

/// Which capture rows a draft model reads: the last decode step's, prefill chunk's or
/// verify's.
#[derive(Clone, Copy)]
pub(crate) enum Rows {
    Step,
    Prefill,
    Verify,
}

fn bf16_bits(x: f32) -> u16 {
    amafloat_gpu::reference::f2bf(x)
}

impl VkModel {
    /// `kvz`: lossless compressed KV caches (ops.comp KVZ builds; kvz.cuh format).
    pub fn new(arch: &Arch, hz: bool, kvz: bool, ctx: Option<usize>, api: Api, device: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let vk = Gpu::new(api, device)?;
        ensure!(vk.ops, "{}: the {} engine needs bufferDeviceAddress, scalarBlockLayout and 16-bit storage (Vulkan 1.2) / Metal 3", vk.name, vk.api.name());
        match arch {
            Arch::Llama(c) if matches!(c.family, Family::Llama | Family::Lfm3 | Family::Muse) => Self::new_llama(vk, c, hz, kvz, ctx, w),
            Arch::Llama(c) if c.family == Family::Gemma4 => Self::new_gemma(vk, c, hz, kvz, ctx, w),
            Arch::Qwen35 { cfg, tied } => Self::new_q35(vk, cfg, *tied, hz, kvz, ctx, w),
            Arch::Llama(c) => bail!("--backend {}: {} is not supported yet", api.name(), c.model_type),
            Arch::Qwen4(_) => bail!("--backend {}: qwen4_moe is not supported yet", api.name()),
            Arch::Dory(_) => bail!("--backend {}: dory2 is not supported yet", api.name()),
        }
    }

    /// Llama-like models (Nanbeige loops included), LFM3 and Muse Glimmer.
    fn new_llama(vk: Gpu, c: &crate::llama::Config, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let lfm = c.family == Family::Lfm3;
        let muse = c.muse.as_ref();
        if let Some(m) = muse {
            ensure!(m.softcap.fract() == 0.0 && m.softcap > 0.0, "final_logit_softcapping must be a positive integer");
        }
        let pre = if muse.is_some() { "model.language_model" } else { "model" };
        ensure!(matches!(hd, 64 | 96 | 128 | 256), "attention needs head_dim 64, 96, 128 or 256 (got {hd})");
        ensure!(nh % nkv == 0, "num_attention_heads must be a multiple of num_key_value_heads");
        ensure!(c.hidden_size.is_multiple_of(8) && c.intermediate_size.is_multiple_of(8), "dims must be multiples of 8");
        ensure!((1..=8).contains(&c.norm_groups) && c.hidden_size.is_multiple_of(8 * c.norm_groups), "RMSNorm groups: 1..=8");
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT);
        let (h, inter, q) = (c.hidden_size, c.intermediate_size, nh * hd);
        let kpad = [h, inter, q].iter().any(|k| k % 256 != 0);
        let p = |k: usize| if hz { k.next_multiple_of(256) } else { k };
        let d = Dims {
            q35: false,
            rd: hd,
            nvh: 0,
            nkh: 0,
            hidden: h,
            hp: p(h),
            ip: p(inter),
            nh,
            nkv,
            hd,
            qp: p(q),
            eps: c.rms_norm_eps as f32,
            vocab: c.vocab_size,
            ctx,
            kpad,
            norm_once: c.norm_once,
            norm_groups: c.norm_groups,
            loops: c.loops,
            sandwich: lfm || muse.is_some(),
            kvz,
            rope_mode: c.rope_mode(),
            muse: c.muse.as_ref().map(|m| (m.post_eps as f32, m.output_multiplier, m.softcap as i32)),
        };
        ensure!(!hz || c.vocab_size.is_multiple_of(HZ_ROWS), "vocab_size must be a multiple of {HZ_ROWS} for --hz");
        ensure!(d.ip * 2 <= 8 * 6144 && d.hp <= 8192, "GEMV input too wide for the shared-memory staging");
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let load = |names: &[String], k_dim: usize, kd: usize| load_mat(&vk, w, hz, warps, names, k_dim, kd, None);
        let norm_w = |n: &str, len: usize| -> Result<Buffer> {
            let mut v = g(n)?.f32()?;
            v.resize(len, 0.0);
            vk.upload(&v)
        };
        // Muse Glimmer's layer norms: weights 1 + w (zero padding stays 0).
        let hnorm = |n: &str| -> Result<Buffer> {
            if muse.is_none() {
                return norm_w(n, d.hp);
            }
            let mut v: Vec<f32> = g(n)?.f32()?.iter().map(|x| 1.0 + x).collect();
            v.resize(d.hp, 0.0);
            vk.upload(&v)
        };
        let mut layers = Vec::new();
        for (i, kind) in c.layers.iter().enumerate() {
            let l = format!("{pre}.layers.{i}");
            let a = format!("{l}.self_attn");
            let mixer = match *kind {
                LayerKind::Attn { window, rope } => {
                    let qkv = |s: &str| ["q", "k", "v"].map(|x| format!("{a}.{x}_proj.{s}"));
                    let mut names = if c.fused { vec![format!("{a}.qkv_proj.weight")] } else { qkv("weight").to_vec() };
                    if lfm || muse.is_some() {
                        names.push(format!("{a}.gate_proj.weight"));
                    }
                    let w_in = load(&names, h, d.hp)?;
                    let bias = if w.contains_key(&qkv("bias")[0]) {
                        let mut b = Vec::new();
                        for n in qkv("bias") {
                            b.extend(g(&n)?.f32()?);
                        }
                        ensure!(b.len() == w_in.n(), "q/k/v bias length");
                        Some(vk.upload(&b)?)
                    } else {
                        None
                    };
                    let qk = |x: &str| -> Result<Option<Buffer>> {
                        if let Some(m) = muse {
                            // Weightless q / k norms (rounded), q then times qk_scale_factor (rounded).
                            return Ok(Some(vk.upload(&vec![if x == "q" { m.qk_scale } else { 1.0 }; hd])?));
                        }
                        let n = format!("{a}.{x}_norm.weight");
                        if w.contains_key(&n) { Ok(Some(norm_w(&n, hd)?)) } else { Ok(None) }
                    };
                    let kv = (0..d.loops)
                        .map(|_| Ok((vk.alloc(kv_bytes(nkv, ctx, hd, kvz))?, vk.alloc(kv_bytes(nkv, ctx, hd, kvz))?)))
                        .collect::<Result<Vec<_>>>()?;
                    Mixer::Std(AttnLayer {
                        w_in,
                        w_out: load(&[format!("{a}.o_proj.weight")], q, d.qp)?,
                        bias,
                        q_norm: qk("q")?,
                        k_norm: qk("k")?,
                        kv,
                        window,
                        rope,
                        gate: if muse.is_some() { 2 } else { lfm as i32 },
                    })
                }
                LayerKind::Conv => {
                    let cv = format!("{l}.conv");
                    let w_in = load(&[format!("{cv}.in_proj.weight")], h, d.hp)?;
                    ensure!(w_in.n() == 3 * h, "{cv}.in_proj: {} rows", w_in.n());
                    let wd = c.conv_width;
                    ensure!((1..=8).contains(&wd), "conv width {wd} > 8");
                    let cw = g(&format!("{cv}.conv.weight"))?.f32()?;
                    ensure!(cw.len() == h * wd, "{cv}.conv.weight size");
                    let mut cw8 = vec![0.0f32; h * 8];
                    for (ch, taps) in cw.chunks_exact(wd).enumerate() {
                        cw8[ch * 8..ch * 8 + wd].copy_from_slice(taps);
                    }
                    Mixer::Conv(ConvLayer {
                        w_in,
                        w_out: load(&[format!("{cv}.out_proj.weight")], h, d.hp)?,
                        conv_w: vk.upload(&cw8)?,
                        ring: vk.alloc(h * 8 * 4)?,
                        width: wd,
                    })
                }
            };
            let (gate, up, down, ln1, ln2) = if lfm {
                ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2", "operator_norm", "ffn_norm")
            } else if muse.is_some() {
                ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "pre_feedforward_layernorm")
            } else {
                ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm")
            };
            let post = |n: &str, mn: &str| -> Result<Option<Buffer>> {
                if lfm {
                    Ok(Some(norm_w(&format!("{l}.{n}.weight"), d.hp)?))
                } else if muse.is_some() {
                    Ok(Some(hnorm(&format!("{l}.{mn}.weight"))?))
                } else {
                    Ok(None)
                }
            };
            // gate and up rows each padded to the down projection's (padded) K.
            let gu = if c.fused {
                ensure!(d.ip == inter, "fused gate_up_proj with padded rows");
                vec![format!("{l}.mlp.gate_up_proj.weight")]
            } else {
                vec![format!("{l}.{gate}.weight"), format!("{l}.{up}.weight")]
            };
            let gu_rows = if c.fused { Some(2 * d.ip) } else { Some(d.ip) };
            layers.push(Layer {
                mhc: None,
                mixer,
                ln1: hnorm(&format!("{l}.{ln1}.weight"))?,
                ln2: hnorm(&format!("{l}.{ln2}.weight"))?,
                post1: post("post_operator_norm", "post_attention_layernorm")?,
                post2: post("post_ffn_norm", "post_feedforward_layernorm")?,
                w_gate_up: load_mat(&vk, w, hz, warps, &gu, h, d.hp, gu_rows)?,
                w_down: load(&[format!("{l}.{down}.weight")], inter, d.ip)?,
            });
        }
        let embed = load(&[format!("{pre}.embed_tokens.weight")], h, d.hp)?;
        let lm_head = if c.tie_word_embeddings { None } else { Some(load(&["lm_head.weight".into()], h, d.hp)?) };
        let final_name = if lfm { "model.embedding_norm.weight".to_string() } else { format!("{pre}.norm.weight") };
        let final_norm = norm_w(&final_name, d.hp)?;
        let ropes = c.ropes.iter().map(|f| rope_table_scaled(&vk, f, ctx, c.rope_mscale)).collect::<Result<Vec<_>>>()?;
        let act = d.qp.max(d.hp);
        Self::finish(vk, hz, d, layers, embed, lm_head, final_norm, ropes, act)
    }

    fn new_gemma(vk: Gpu, c: &crate::llama::Config, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let gm = c.gemma.as_ref().unwrap();
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT);
        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let (h, nl) = (c.hidden_size, c.num_hidden_layers);
        let ip = *gm.layer_inter.iter().max().unwrap();
        let qmax = nh * *gm.layer_hd.iter().max().unwrap();
        ensure!(gm.layer_hd.iter().all(|&x| x == 256 || x == 512), "Gemma 4 attention needs head_dim 256 or 512");
        ensure!(gm.ple_dim == 256, "Gemma 4 per-layer input width {} != 256", gm.ple_dim);
        ensure!([h, ip, qmax].iter().all(|k| k % 256 == 0), "Gemma 4: K % 256 != 0 is not supported on the GPU engine");
        ensure!(c.tie_word_embeddings, "Gemma 4 with an untied lm_head is not supported");
        ensure!(ip <= 16384 && h <= 8192, "GEMV input too wide for the shared-memory staging");
        let d = Dims {
            q35: false,
            rd: 0,
            nvh: 0,
            nkh: 0,
            hidden: h,
            hp: h,
            ip,
            nh,
            nkv,
            hd: c.head_dim,
            qp: qmax,
            eps: c.rms_norm_eps as f32,
            vocab: c.vocab_size,
            ctx,
            kpad: false,
            norm_once: true,
            norm_groups: 1,
            loops: 1,
            sandwich: false,
            kvz,
            rope_mode: 0,
            muse: None,
        };
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let load = |names: &[String], k: usize| load_mat(&vk, w, hz, warps, names, k, k, None);
        let norm_w = |n: &str| -> Result<Buffer> { vk.upload(&g(n)?.f32()?) };
        let p = "model.language_model";
        let (mut layers, mut post, mut ple, mut inter) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, kind) in c.layers.iter().enumerate() {
            let l = format!("{p}.layers.{i}");
            let a = format!("{l}.self_attn");
            let LayerKind::Attn { window, rope } = *kind else { bail!("Gemma 4: layer {i} is not attention") };
            let (lhd, donor) = (gm.layer_hd[i], gm.kv_donor[i]);
            ensure!(c.ropes[rope].len() == lhd / 2, "Gemma 4 layer {i}: RoPE table width");
            let mut names = vec![format!("{a}.q_proj.weight")];
            if donor.is_none() {
                names.extend([format!("{a}.k_proj.weight"), format!("{a}.v_proj.weight")]);
            }
            let kv = if donor.is_none() { Some((vk.alloc(kv_bytes(nkv, ctx, lhd, kvz))?, vk.alloc(kv_bytes(nkv, ctx, lhd, kvz))?)) } else { None };
            let mixer = Mixer::Gemma(GemmaAttn {
                w_in: load(&names, h)?,
                w_out: load(&[format!("{a}.o_proj.weight")], nh * lhd)?,
                q_norm: norm_w(&format!("{a}.q_norm.weight"))?,
                k_norm: if donor.is_none() { Some(norm_w(&format!("{a}.k_norm.weight"))?) } else { None },
                kv,
                donor,
                window,
                rope,
                hd: lhd,
            });
            let m = format!("{l}.mlp");
            let li = gm.layer_inter[i];
            layers.push(Layer {
                mhc: None,
                mixer,
                ln1: norm_w(&format!("{l}.input_layernorm.weight"))?,
                ln2: norm_w(&format!("{l}.pre_feedforward_layernorm.weight"))?,
                post1: None,
                post2: None,
                w_gate_up: load(&[format!("{m}.gate_proj.weight"), format!("{m}.up_proj.weight")], h)?,
                w_down: load(&[format!("{m}.down_proj.weight")], li)?,
            });
            post.push((norm_w(&format!("{l}.post_attention_layernorm.weight"))?, norm_w(&format!("{l}.post_feedforward_layernorm.weight"))?));
            ple.push(PleLayer {
                gate: load(&[format!("{l}.per_layer_input_gate.weight")], h)?,
                proj: load(&[format!("{l}.per_layer_projection.weight")], gm.ple_dim)?,
                norm: norm_w(&format!("{l}.post_per_layer_input_norm.weight"))?,
                scalar: g(&format!("{l}.layer_scalar"))?.f32()?[0],
            });
            inter.push(li);
        }
        let ropes = c.ropes.iter().map(|f| rope_table(&vk, f, ctx)).collect::<Result<Vec<_>>>()?;
        let embed = load(&[format!("{p}.embed_tokens.weight")], h)?;
        let final_norm = norm_w(&format!("{p}.norm.weight"))?;
        // Per-layer embeddings (vocab x layers x 256 bf16, ~4.7 GB for E2B) stay in host-visible
        // memory, as CUDA's mapped pinned buffer; two halves keep each under 4 GB buffers.
        let t = g(&format!("{p}.embed_tokens_per_layer.weight"))?;
        ensure!(t.dtype == "BF16" && t.shape == [c.vocab_size, nl * gm.ple_dim], "embed_tokens_per_layer: {} {:?}", t.dtype, t.shape);
        let row = nl * gm.ple_dim * 2;
        let split = c.vocab_size.div_ceil(2);
        let mut tables = Vec::new();
        for (lo, hi) in [(0, split), (split, c.vocab_size)] {
            let mut b = vk.alloc_host((hi - lo) * row, false)?;
            t.read_range(lo * row, &mut b.host_mut().unwrap()[..(hi - lo) * row])?;
            tables.push(b);
        }
        let he = (h as f32).sqrt().to_bits();
        let gs = GemmaState {
            proj: load(&[format!("{p}.per_layer_model_projection.weight")], h)?,
            norm: norm_w(&format!("{p}.per_layer_projection_norm.weight"))?,
            tables,
            split,
            raw: vk.alloc(nl * gm.ple_dim * 2)?,
            buf: vk.alloc(nl * 2 * gm.ple_dim * 2)?,
            tmp: vk.alloc(h * 2)?,
            // transformers scales by the bf16-cast sqrt(hidden).
            embed_scale: f32::from_bits((he + 0x7fff + ((he >> 16) & 1)) & 0xffff0000),
            softcap: gm.softcap,
            post,
            ple,
            inter,
        };
        Self::finish_g(vk, hz, d, layers, embed, None, final_norm, ropes, qmax.max(h), Some(gs))
    }

    fn new_q35(vk: Gpu, cfg: &crate::qwen35::Config, tied: bool, hz: bool, kvz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        ensure!(cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "delta kernel assumes 128-dim heads");
        ensure!(cfg.linear_num_value_heads.is_multiple_of(cfg.linear_num_key_heads), "value heads not a multiple of key heads");
        ensure!(cfg.head_dim == 256 && cfg.linear_conv_kernel_dim == 4, "unsupported attention/conv shape");
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT);
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let nv = cfg.linear_num_value_heads;
        ensure!([h, inter, nh * hd, nv * 128].iter().all(|k| k % 256 == 0), "Qwen3.5: K % 256 != 0 is not supported on the GPU engine");
        let rd = cfg.rotary_dim();
        let d = Dims {
            q35: true,
            rd,
            nvh: nv,
            nkh: cfg.linear_num_key_heads,
            hidden: h,
            hp: h,
            ip: inter,
            nh,
            nkv,
            hd,
            qp: nh * hd,
            eps: cfg.rms_norm_eps as f32,
            vocab: cfg.vocab_size,
            ctx,
            kpad: false,
            norm_once: true,
            norm_groups: 1,
            loops: 1,
            sandwich: false,
            kvz,
            rope_mode: 0,
            muse: None,
        };
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        // A looped model: one `Layer` per visit, with its own caches and states; the visits of
        // a layer share its matrices.
        let looped = cfg.plan.len() > cfg.num_hidden_layers;
        let mut mats: HashMap<String, Arc<VMat>> = HashMap::new();
        let mut routers = HashMap::new();
        let mut load = |names: &[String], k: usize| -> Result<VMat> {
            if let Some(m) = mats.get(&names[0]) {
                return Ok(VMat::Shared(m.clone(), false));
            }
            let m = load_mat(&vk, w, hz, warps, names, k, k, None)?;
            if !looped {
                return Ok(m);
            }
            let m = Arc::new(m);
            mats.insert(names[0].clone(), m.clone());
            Ok(VMat::Shared(m, true))
        };
        let up = |v: &[f32]| vk.upload(v);
        let norm1 = |n: &str| -> Result<Buffer> { up(&g(n)?.f32()?.iter().map(|x| 1.0 + x).collect::<Vec<_>>()) };
        let p = "model.language_model";
        let mut layers = Vec::new();
        for &i in &cfg.plan {
            let l = format!("{p}.layers.{i}");
            let mixer = if cfg.layer_types[i] == "linear_attention" {
                let a = format!("{l}.linear_attn");
                let conv_dim = (2 * cfg.linear_num_key_heads + nv) * 128;
                let w_in = load(&["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].map(|x| format!("{a}.{x}.weight")), h)?;
                Mixer::Delta(DeltaLayer {
                    w_in,
                    w_out: load(&[format!("{a}.out_proj.weight")], nv * 128)?,
                    conv_w: up(&g(&format!("{a}.conv1d.weight"))?.f32()?)?,
                    neg_a: up(&g(&format!("{a}.A_log"))?.f32()?.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                    dt_bias: up(&g(&format!("{a}.dt_bias"))?.f32()?)?,
                    norm_w: up(&g(&format!("{a}.norm.weight"))?.f32()?)?,
                    ring: vk.alloc(conv_dim * 4 * 4)?,
                    state: vk.alloc(nv * 128 * 128 * 4)?,
                })
            } else {
                let a = format!("{l}.self_attn");
                Mixer::Gated(GatedAttn {
                    w_in: load(&["q_proj", "k_proj", "v_proj"].map(|x| format!("{a}.{x}.weight")), h)?,
                    w_out: load(&[format!("{a}.o_proj.weight")], nh * hd)?,
                    q_w1: norm1(&format!("{a}.q_norm.weight"))?,
                    k_w1: norm1(&format!("{a}.k_norm.weight"))?,
                    kc: vk.alloc(kv_bytes(nkv, ctx, hd, kvz))?,
                    vc: vk.alloc(kv_bytes(nkv, ctx, hd, kvz))?,
                })
            };
            let mhc = match (&cfg.mhc, cfg.mhc_at(i)) {
                (Some(m), Some((first, last))) => {
                    let routers = match routers.entry(i) {
                        Entry::Occupied(e) => e.into_mut(),
                        Entry::Vacant(e) => {
                            let r = |n: &str| -> Result<_> {
                                let (w, b) = (g(&format!("{l}.{n}.weight"))?.f32()?, g(&format!("{l}.{n}.bias"))?.f32()?);
                                ensure!(w.len() == 16 * h && b.len() == 8, "{l}.{n}: unexpected shape");
                                Ok((up(&w)?, up(&b)?))
                            };
                            e.insert(Arc::new([r("mhc_attn")?, r("mhc_ffn")?]))
                        }
                    };
                    Some(MhcLayer { routers: routers.clone(), first, last, iterations: m.iterations as i32 })
                }
                _ => None,
            };
            layers.push(Layer {
                mhc,
                mixer,
                ln1: norm1(&format!("{l}.input_layernorm.weight"))?,
                ln2: norm1(&format!("{l}.post_attention_layernorm.weight"))?,
                post1: None,
                post2: None,
                w_gate_up: load(&[format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")], h)?,
                w_down: load(&[format!("{l}.mlp.down_proj.weight")], inter)?,
            });
        }
        let (inv_freq, scale) = cfg.rope()?;
        let ropes = vec![rope_table_scaled(&vk, &inv_freq, ctx, scale)?];
        let load = |name: String| load_mat(&vk, w, hz, warps, &[name], h, h, None);
        let embed = load(format!("{p}.embed_tokens.weight"))?;
        let lm_head = if tied { None } else { Some(load("lm_head.weight".into())?) };
        let final_norm = norm1(&format!("{p}.norm.weight"))?;
        let act = (nh * hd).max(nv * 128);
        Self::finish(vk, hz, d, layers, embed, lm_head, final_norm, ropes, act)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        vk: Gpu,
        hz: bool,
        d: Dims,
        layers: Vec<Layer>,
        embed: VMat,
        lm_head: Option<VMat>,
        final_norm: Buffer,
        ropes: Vec<Buffer>,
        act: usize,
    ) -> Result<Self> {
        Self::finish_g(vk, hz, d, layers, embed, lm_head, final_norm, ropes, act, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_g(
        vk: Gpu,
        hz: bool,
        d: Dims,
        layers: Vec<Layer>,
        embed: VMat,
        lm_head: Option<VMat>,
        final_norm: Buffer,
        ropes: Vec<Buffer>,
        act: usize,
        gemma: Option<GemmaState>,
    ) -> Result<Self> {
        let max_in = layers.iter().map(|l| l.mixer.mats()[0].n()).chain([2 * d.ip]).max().unwrap();
        let weight_bytes =
            layers.iter().map(|l| l.mixer.mats().iter().map(|m| m.bytes()).sum::<usize>() + l.w_gate_up.bytes() + l.w_down.bytes()).sum::<usize>()
                + embed.bytes()
                + lm_head.as_ref().map_or(0, |m| m.bytes())
                + gemma.as_ref().map_or(0, |g| g.proj.bytes() + g.ple.iter().map(|p| p.gate.bytes() + p.proj.bytes()).sum::<usize>());
        let ctx = d.ctx;
        let mhc = layers.iter().any(|l| l.mhc.is_some());
        let mut m = Self {
            decode: None,
            prefill: None,
            pf: None,
            hz,
            layers,
            embed,
            lm_head,
            final_norm,
            _ropes: ropes,
            gemma,
            h: vk.alloc(d.hp * 2)?,
            // SenseNova-Loop: two residual streams, the block input and 6 coefficients (OP_MHC).
            h2: vk.alloc(if mhc { 6 * d.hidden + 16 } else { d.hp * 2 })?,
            tmp: vk.alloc(d.hp * 2)?,
            proj: vk.alloc(max_in * 2)?,
            act: vk.alloc(act * 2)?,
            ebuf: vk.alloc(d.hp * 2)?,
            logits: vk.alloc(d.vocab * 4)?,
            state: vk.alloc(16)?,
            readback: vk.alloc_host(16, false)?,
            ids: vk.alloc(ctx * 4)?,
            table: vk.alloc(16)?,
            ops: Vec::new(),
            labels: Vec::new(),
            host_pos: 0,
            weight_bytes,
            kvz: None,
            verify_body: Vec::new(),
            spec: None,
            spec_tried: false,
            lanes: None,
            dflash: None,
            cap_ids: Vec::new(),
            cap: None,
            d,
            vk,
        };
        if m.d.kvz {
            // Worst case per token: every q-head workgroup writes its kv head's k and v rows raw.
            let nh = m.d.nh;
            let step = m.kv_bufs().iter().map(|&(_, _, hd)| nh * hd / 8).sum();
            m.kvz = Some(VkKvz::new(&m.vk, step)?);
        }
        m.build()?;
        Ok(m)
    }

    /// The op table and both graphs.
    fn build(&mut self) -> Result<()> {
        let (mut ops, labels) = self.ops_list();
        if let Some(k) = &self.kvz {
            ops.iter_mut().filter(|o| matches!(o.ty, OP_ATTN_STD | OP_ATTN | OP_ATTN_G)).for_each(|o| o.p[6] = k.ctl.addr);
        }
        let attn = if self.kvz.is_some() { "op_attn_std_kvz" } else { "op_attn_std" };
        let table = self.vk.upload(&ops)?;
        self.vk.free_stage();
        let wgs = (self.vk.cores as usize * WG_PER_CORE).max(1);
        let mut steps: Vec<OpStep> = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let label = labels[i];
            let (kernel, spec, groups) = match op.ty {
                OP_GEMV => {
                    let hzm = self.op_mat_hz(op);
                    let units = if hzm { self.slices_of(op.w) } else { (op.n as usize).div_ceil(HZ_ROWS) };
                    let groups = units.div_ceil(8).clamp(1, wgs) as u32;
                    (if hzm { "op_gemv_hz" } else { "op_gemv" }, [(op.k as u32 / 8).max(1), op.in_mode as u32, op.out_mode as u32], groups)
                }
                OP_ATTN_STD | OP_ATTN | OP_ATTN_G => (attn, [1, 0, 0], op.i0 as u32),
                OP_DELTA => ("op_delta", [1, 0, 0], (op.i0 * 4) as u32),
                OP_FEED | OP_NORM | OP_MHC | OP_ARGMAX | OP_PLE => ("op_misc", [1, 0, 0], 1),
                OP_CONV => ("op_misc", [1, 0, 0], (op.i0 as u32).div_ceil(256)),
                t => bail!("op type {t}"),
            };
            steps.push(OpStep { kernel, spec, idx: i, groups, label });
        }
        // The Huffman embedding row is decoded first (amafloat.comp gather) into ebuf.
        let head_ops = steps.iter().position(|s| s.label == "lm_head").context("no lm_head")?;
        let feed = steps.iter().position(|s| s.label == "feed").context("no feed op")?;
        let argmax = steps.iter().position(|s| s.label == "argmax").context("no argmax op")?;
        let mk = |sel: &[usize]| -> Vec<Step> {
            let mut v = Vec::new();
            if let VMat::Hz { g, .. } = &self.embed {
                v.push(Step::Desc(self.vk.gather(g, &self.state, 1, &self.ebuf, None)));
            }
            for &i in sel {
                let s = &steps[i];
                v.push(Step::Op { kernel: s.kernel, spec: s.spec, idx: s.idx as i32, groups: s.groups });
            }
            v.push(Step::Copy { src: &self.state, src_off: 0, dst: &self.readback, dst_off: 0, size: 16 });
            v
        };
        let body: Vec<usize> = (0..head_ops).collect();
        let dec: Vec<usize> = body.iter().copied().chain([head_ops, argmax]).collect();
        let pre: Vec<usize> = body.iter().copied().chain([feed]).collect();
        let decode = self.vk.record(table.addr, &mk(&dec))?;
        let prefill = self.vk.record(table.addr, &mk(&pre))?;
        self.verify_body = dec
            .iter()
            .map(|&i| {
                let s = &steps[i];
                BodyOp { op: ops[s.idx], kernel: s.kernel, spec: s.spec, groups: s.groups, hz: false }
            })
            .collect();
        self.table = table;
        self.ops = ops;
        self.labels = labels;
        self.decode = Some(decode);
        self.prefill = Some(prefill);
        self.pf = None;
        if std::env::var("AMAF_VK_PREFILL").map_or(true, |v| v != "0") {
            self.pf = Some(self.build_prefill(&steps[..head_ops])?);
        }
        Ok(())
    }

    /// The batched prefill (vkprefill.rs) of the decode body `body`.
    fn build_prefill(&self, body: &[OpStep]) -> Result<Prefill> {
        let mut acts: Vec<&Buffer> = vec![&self.h, &self.h2, &self.tmp, &self.proj, &self.act, &self.ebuf];
        acts.extend(self.cap.as_ref());
        if let Some(g) = &self.gemma {
            acts.extend([&g.raw, &g.buf, &g.tmp]);
        }
        let acts: Vec<Act> = acts.iter().map(|b| Act { addr: b.addr, size: b.size as usize, host: false }).collect();
        let body: Vec<BodyOp> = body
            .iter()
            .map(|s| {
                let op = self.ops[s.idx];
                BodyOp { op, kernel: s.kernel, spec: s.spec, groups: s.groups, hz: op.ty == OP_GEMV && self.op_mat_hz(&op) }
            })
            .collect();
        let ebuf = matches!(self.embed, VMat::Hz { .. }).then_some(self.ebuf.addr);
        Prefill::new(body, acts, self.state.addr, ebuf, (self.vk.cores as usize * WG_PER_CORE).max(1) as u32)
    }

    fn op_mat_hz(&self, op: &VkOp) -> bool {
        self.mats().any(|m| m.addr() == op.w && m.hz())
    }

    fn slices_of(&self, addr: u64) -> usize {
        self.mats()
            .find_map(|m| match m {
                VMat::Hz { g, desc, .. } if desc.addr == addr => Some(g.slices),
                _ => None,
            })
            .unwrap_or(1)
    }

    fn mats(&self) -> impl Iterator<Item = &VMat> {
        self.layers
            .iter()
            .flat_map(|l| l.mixer.mats().into_iter().chain([&l.w_gate_up, &l.w_down]))
            .chain([&self.embed])
            .chain(self.lm_head.iter())
            .chain(self.gemma.iter().flat_map(|g| std::iter::once(&g.proj).chain(g.ple.iter().flat_map(|p| [&p.gate, &p.proj]))))
            .map(VMat::inner)
    }

    /// The copy of unrolled layer `gi`'s output (at `x`) into the capture row, if captured.
    fn capture_op(&self, gi: usize, x: u64, ops: &mut Vec<VkOp>, labels: &mut Vec<&'static str>) {
        let (Some(cap), Some(j)) = (&self.cap, self.cap_ids.iter().position(|&id| id == gi)) else { return };
        let h = self.d.hidden;
        ops.push(VkOp { ty: OP_NORM, k: h as i32, i2: 1, x, y: cap.addr + (j * h * 2) as u64, ..Default::default() });
        labels.push("capture");
    }

    fn ops_list(&self) -> (Vec<VkOp>, Vec<&'static str>) {
        if self.gemma.is_some() {
            return self.ops_gemma();
        }
        let d = &self.d;
        let (hidden, hp) = (d.hidden as i32, d.hp as i32);
        let ng = if d.norm_groups > 1 { (d.norm_groups as i32) << 8 } else { 0 };
        // RMS ops: i0 = true K (padding), i1 bit 0 = transformers rounding (Llama-like).
        let (rk, rw) = if d.q35 { (0, 0) } else { (hidden, !d.norm_once as i32 | ng) };
        let (tok, pos, end) = (self.state.addr, self.state.addr + 4, self.state.addr + 8);
        let opt = |b: &Option<Buffer>| b.as_ref().map_or(0, |b| b.addr);
        let mut ops = Vec::new();
        let mut labels = Vec::new();
        let nl = self.layers.len();
        // Sandwich norms (LFM3): block outputs go to tmp; the next GEMV's input stage adds their
        // post-norm to the residual (cur -> other, then swapped) and norms the sum.
        let sw = d.sandwich;
        let (mut cur, mut other) = (self.h.addr, self.h2.addr);
        let tmp = self.tmp.addr;
        // (in_mode, x, s) of a GEMV that norms the residual stream with post-norm `post`.
        let mut norm_in = |post: u64| {
            if sw {
                let r = (IN_SANDWICH, tmp, [cur, other, post, 0]);
                std::mem::swap(&mut cur, &mut other);
                r
            } else {
                (IN_RMS, cur, [0; 4])
            }
        };
        let (out_res, res_y) = if sw { (OUT_BF16, tmp) } else { (OUT_RES, self.h.addr) };
        let mut post2 = 0u64;
        for (gi, l) in self.layers.iter().cycle().take(nl * d.loops).enumerate() {
            let (li, pass) = (gi % nl, gi / nl);
            if li == 0 && pass > 0 {
                // Nanbeige loops: h = final_norm(h) between passes (via h2).
                for (x, y, copy) in [(self.h.addr, self.h2.addr, 0), (self.h2.addr, self.h.addr, 1)] {
                    ops.push(VkOp {
                        ty: OP_NORM,
                        k: hp,
                        i0: hidden,
                        i1: rw,
                        i2: copy,
                        f0: d.eps,
                        x,
                        y,
                        p: [0, 0, self.final_norm.addr, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    labels.push("loop.norm");
                }
            }
            let w_in = l.mixer.mats()[0];
            // SenseNova-Loop: the blocks read a mix of the residual streams (in h2) and write to
            // tmp, which the next mhc op merges into the streams.
            let mhc = |r: Option<usize>, flags: i32| {
                let m = l.mhc.as_ref().unwrap();
                let (w, b) = r.map_or((0, 0), |r| (m.routers[r].0.addr, m.routers[r].1.addr));
                VkOp {
                    ty: OP_MHC,
                    k: hidden,
                    i2: flags,
                    i3: m.iterations,
                    x: self.h.addr,
                    y: self.h2.addr,
                    p: [w, b, 0, 0, 0, 0, 0, 0],
                    s: [tmp, 0, 0, 0],
                    ..Default::default()
                }
            };
            let res_y = if l.mhc.is_some() { tmp } else { res_y };
            let mhc_in = (IN_RMS, self.h2.addr + hidden as u64 * 4, [0; 4]);
            if let Some(m) = &l.mhc {
                ops.push(mhc(Some(0), m.first as i32));
                labels.push("mhc");
            }
            let bias = if let Mixer::Std(at) = &l.mixer { opt(&at.bias) } else { 0 };
            ops.push(if gi == 0 {
                // The first in_proj reads the embedding row (and seeds h): BF16 from the matrix
                // at row tok, Huffman from ebuf (decoded by the gather step).
                let (x, t) = match &self.embed {
                    VMat::Bf { buf, .. } => (buf.addr, tok),
                    _ => (self.ebuf.addr, 0),
                };
                VkOp {
                    ty: OP_GEMV,
                    in_mode: IN_EMBED,
                    out_mode: OUT_BF16,
                    n: w_in.n() as i32,
                    k: hp,
                    i0: rk,
                    f0: d.eps,
                    w: w_in.addr(),
                    x,
                    y: self.proj.addr,
                    p: [t, self.h.addr, l.ln1.addr, 0, 0, 0, bias, 0],
                    // Muse Glimmer: i1 bit 1, the embedding through a weightless RMSNorm.
                    i1: rw | if d.muse.is_some() { 2 } else { 0 },
                    ..Default::default()
                }
            } else {
                let (im, x, sv) = if l.mhc.is_some() { mhc_in } else { norm_in(post2) };
                VkOp {
                    ty: OP_GEMV,
                    in_mode: im,
                    out_mode: OUT_BF16,
                    n: w_in.n() as i32,
                    k: hp,
                    i0: rk,
                    i1: rw,
                    f0: d.eps,
                    w: w_in.addr(),
                    x,
                    y: self.proj.addr,
                    p: [0, 0, l.ln1.addr, 0, 0, 0, bias, 0],
                    s: sv,
                    ..Default::default()
                }
            });
            labels.push(if gi == 0 { "in_proj (embed)" } else { "mixer.in_proj" });
            // A sandwich layer's output is formed by the next one's in_proj (in its s[1]).
            if sw && gi > 0 {
                let residual = ops.last().map_or(0, |o| o.s[1]);
                self.capture_op(gi - 1, residual, &mut ops, &mut labels);
            }
            match &l.mixer {
                Mixer::Std(at) => {
                    let (kc, vc) = &at.kv[pass];
                    ops.push(VkOp {
                        ty: OP_ATTN_STD,
                        n: d.ctx as i32,
                        k: at.window as i32,
                        i0: d.nh as i32,
                        i1: d.nkv as i32,
                        i2: d.hd as i32,
                        // Muse Glimmer: the q / k norms round twice (norm, then the q scale).
                        i3: (d.norm_once && d.muse.is_none()) as i32 | d.rope_mode,
                        i4: at.gate,
                        f0: d.eps,
                        f1: 1.0 / (d.hd as f32).sqrt(),
                        x: self.proj.addr,
                        y: self.act.addr,
                        p: [opt(&at.q_norm), opt(&at.k_norm), self._ropes[at.rope].addr, pos, kc.addr, vc.addr, 0, 0],
                        ..Default::default()
                    });
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_PLAIN,
                        out_mode: out_res,
                        n: hidden,
                        k: d.qp as i32,
                        w: at.w_out.addr(),
                        x: self.act.addr,
                        y: res_y,
                        ..Default::default()
                    });
                    labels.extend(["attn", "attn.o_proj"]);
                }
                Mixer::Conv(cv) => {
                    ops.push(VkOp {
                        ty: OP_CONV,
                        i0: hidden,
                        i1: cv.width as i32,
                        x: self.proj.addr,
                        y: self.act.addr,
                        p: [cv.ring.addr, cv.conv_w.addr, 0, 0, pos, 0, 0, 0],
                        ..Default::default()
                    });
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_PLAIN,
                        out_mode: out_res,
                        n: hidden,
                        k: hp,
                        w: cv.w_out.addr(),
                        x: self.act.addr,
                        y: res_y,
                        ..Default::default()
                    });
                    labels.extend(["conv", "conv.out_proj"]);
                }
                Mixer::Gated(at) => {
                    ops.push(VkOp {
                        ty: OP_ATTN,
                        n: d.ctx as i32,
                        i0: d.nh as i32,
                        i1: d.nkv as i32,
                        i2: d.rd as i32,
                        f0: d.eps,
                        f1: 1.0 / (d.hd as f32).sqrt(),
                        x: self.proj.addr,
                        y: self.act.addr,
                        p: [at.q_w1.addr, at.k_w1.addr, self._ropes[0].addr, pos, at.kc.addr, at.vc.addr, 0, 0],
                        ..Default::default()
                    });
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_PLAIN,
                        out_mode: OUT_RES,
                        n: hidden,
                        k: d.qp as i32,
                        w: at.w_out.addr(),
                        x: self.act.addr,
                        y: res_y,
                        ..Default::default()
                    });
                    labels.extend(["attn", "attn.o_proj"]);
                }
                Mixer::Delta(dl) => {
                    ops.push(VkOp {
                        ty: OP_DELTA,
                        i0: d.nvh as i32,
                        i1: d.nkh as i32,
                        w: dl.state.addr,
                        x: self.proj.addr,
                        y: self.act.addr,
                        p: [dl.ring.addr, dl.conv_w.addr, dl.neg_a.addr, dl.dt_bias.addr, pos, 0, 0, 0],
                        ..Default::default()
                    });
                    let qkv_dim = ((2 * d.nkh + d.nvh) * 128) as u64;
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_GATED,
                        out_mode: OUT_RES,
                        n: hidden,
                        k: (d.nvh * 128) as i32,
                        f0: d.eps,
                        w: dl.w_out.addr(),
                        x: self.act.addr,
                        y: res_y,
                        p: [self.proj.addr + qkv_dim * 2, dl.norm_w.addr, 0, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    labels.extend(["delta.mix", "delta.out_proj"]);
                }
                Mixer::Gemma(_) => unreachable!("ops_gemma"),
            }
            if l.mhc.is_some() {
                ops.push(mhc(Some(1), 0));
                labels.push("mhc");
            }
            let (im, x, sv) = if l.mhc.is_some() { mhc_in } else { norm_in(l.post1.as_ref().map_or(0, |b| b.addr)) };
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: im,
                out_mode: OUT_BF16,
                n: 2 * d.ip as i32,
                k: hp,
                i0: rk,
                i1: rw,
                f0: d.eps,
                w: l.w_gate_up.addr(),
                x,
                y: self.proj.addr,
                p: [0, 0, l.ln2.addr, 0, 0, 0, 0, 0],
                s: sv,
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_SWIGLU,
                out_mode: out_res,
                n: hidden,
                k: d.ip as i32,
                w: l.w_down.addr(),
                x: self.proj.addr,
                y: res_y,
                ..Default::default()
            });
            labels.extend(["mlp.gate_up", "mlp.down"]);
            if l.mhc.as_ref().is_some_and(|m| m.last) {
                ops.push(mhc(None, 2));
                labels.push("mhc");
            }
            if !sw {
                self.capture_op(gi, self.h.addr, &mut ops, &mut labels);
            }
            post2 = l.post2.as_ref().map_or(0, |b| b.addr);
        }
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let (im, x, sv) = norm_in(post2);
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: im,
            out_mode: OUT_LOGITS,
            n: d.vocab as i32,
            k: hp,
            i0: rk,
            i1: rw,
            i4: d.muse.map_or(0, |m| m.2),
            f0: d.eps,
            f3: d.muse.map_or(0.0, |m| m.1),
            w: head.addr(),
            x,
            y: self.logits.addr,
            p: [0, 0, self.final_norm.addr, 0, 0, 0, 0, 0],
            s: sv,
            ..Default::default()
        });
        labels.push("lm_head");
        ops.push(VkOp { ty: OP_ARGMAX, n: d.vocab as i32, x: self.logits.addr, p: [tok, pos, 0, 0, 0, 0, 0, 0], ..Default::default() });
        labels.push("argmax");
        ops.push(VkOp { ty: OP_FEED, p: [tok, pos, self.ids.addr, end, 0, 0, 0, 0], ..Default::default() });
        labels.push("feed");
        if let Some((pe, ..)) = d.muse {
            ops.iter_mut().filter(|o| o.ty == OP_GEMV && o.in_mode == IN_SANDWICH).for_each(|o| o.f2 = pe);
        }
        if d.kpad {
            // K % 256 != 0: BF16 GEMVs keep lane = chunk % 32, like the zero-padded Huffman layout.
            ops.iter_mut().filter(|o| o.ty == OP_GEMV).for_each(|o| o.i2 = 1);
        }
        (ops, labels)
    }

    fn read_state(&self) -> (u32, usize) {
        let b = self.readback.host().unwrap();
        (u32::from_le_bytes(b[0..4].try_into().unwrap()), i32::from_le_bytes(b[4..8].try_into().unwrap()) as usize)
    }

    /// KVZ: room in the overflow pool for `tokens` more token steps.
    fn kvz_reserve(&mut self, tokens: usize) -> Result<()> {
        match self.kvz.as_mut() {
            Some(k) => k.reserve(&self.vk, tokens),
            None => Ok(()),
        }
    }

    /// KVZ: bytes of rows stored raw in the overflow pool so far (None without --kvz).
    pub fn kvz_overflow_bytes(&self) -> Result<Option<usize>> {
        self.kvz.as_ref().map(|k| k.overflow_bytes(&self.vk)).transpose()
    }

    /// KVZ: drop the overflow rows that no lane's rows up to its position use. Returns the others.
    fn kvz_compact(&mut self) -> Result<Vec<u16>> {
        let mut k = self.kvz.take().context("no KVZ caches")?;
        let mut caches: Vec<_> = self.kv_bufs().into_iter().map(|(b, heads, hd)| (b, Layout { heads, ctx: self.d.ctx, hd }, self.host_pos)).collect();
        if let Some(l) = &self.lanes {
            let held = l.held_kv(&caches);
            caches.extend(held);
        }
        let r = k.compact(&self.vk, &caches);
        self.kvz = Some(k);
        r
    }

    /// Bytes of the K and V caches.
    pub fn kv_bytes(&self) -> usize {
        self.kv_bufs().iter().map(|b| b.0.size as usize).sum()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.host_pos = 0;
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(0);
        }
        let others = self.lanes.as_ref().is_some_and(|l| l.others_hold());
        if let Some(k) = self.kvz.as_mut() {
            if !others {
                k.reset(&self.vk)?;
            } else if k.stale(&self.vk)? {
                self.kvz_compact()?;
            }
        }
        for l in &self.layers {
            match &l.mixer {
                Mixer::Delta(dl) => {
                    self.vk.fill_zero(&dl.ring)?;
                    self.vk.fill_zero(&dl.state)?;
                }
                Mixer::Conv(cv) => self.vk.fill_zero(&cv.ring)?,
                _ => {}
            }
        }
        self.vk.write_at(&self.state, 0, &[0u32, 0, 0, 0])
    }

    /// Feed prompt tokens; return the greedy next token.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty feed");
        let p0 = self.host_pos;
        ensure!(p0 + ids.len() <= self.d.ctx, "context full ({} positions)", self.d.ctx);
        let mut i = 0;
        if self.pf.is_some() {
            let n = ids.len();
            while i + 1 < n {
                let Some(c) = self.pf.as_mut().unwrap().prepare(&self.vk, n - 1 - i) else {
                    self.pf = None;
                    break;
                };
                if let Some(k) = self.kvz.as_mut() {
                    k.reserve(&self.vk, c)?;
                }
                let embed = match &self.embed {
                    VMat::Hz { g, .. } => Some(g),
                    _ => None,
                };
                self.pf.as_mut().unwrap().run(&self.vk, &ids[i..i + c], p0 + i, embed)?;
                self.df_append(Rows::Prefill, c, p0 + i)?;
                i += c;
            }
            if self.pf.is_some() {
                self.vk.write_at(&self.state, 0, &[ids[n - 1], (p0 + n - 1) as u32, (p0 + n) as u32])?;
                self.kvz_reserve(1)?;
                self.vk.submit(&[(self.decode.as_ref().unwrap(), 1)])?;
                let (tok, pos) = self.read_state();
                ensure!(pos == p0 + n, "position {pos} after the prompt, expected {}", p0 + n);
                self.host_pos = pos;
                self.df_append(Rows::Step, 1, pos - 1)?;
                return Ok(tok);
            }
        }
        let rest = &ids[i..];
        let p_start = p0 + i;
        self.vk.write_at(&self.ids, p_start * 4, rest)?;
        self.vk.write_at(&self.state, 0, &[rest[0], p_start as u32, (p0 + ids.len()) as u32])?;
        // Chunks of prompt tokens per submission (each token is one replay of the graph),
        // sized to ~0.1 s from the measured time per token: drivers kill long submissions
        // (i915's hangcheck drops them silently).
        let (mut left, mut n) = (rest.len() - 1, 1usize);
        while left > 0 {
            // A drafter reads each token's capture row before the next one overwrites it.
            let k = if self.dflash.is_some() { 1 } else { left.min(n) };
            self.kvz_reserve(k)?;
            let t = std::time::Instant::now();
            self.vk.submit(&[(self.prefill.as_ref().unwrap(), k)])?;
            let per = t.elapsed().as_secs_f64() / k as f64;
            n = ((0.1 / per.max(1e-6)) as usize).clamp(1, 64);
            left -= k;
            let done = rest.len() - 1 - left;
            self.df_append(Rows::Step, 1, p_start + done - 1)?;
        }
        self.kvz_reserve(1)?;
        self.vk.submit(&[(self.decode.as_ref().unwrap(), 1)])?;
        let (tok, pos) = self.read_state();
        ensure!(pos == p0 + ids.len(), "position {pos} after the prompt, expected {}", p0 + ids.len());
        self.host_pos = pos;
        self.df_append(Rows::Step, 1, pos - 1)?;
        Ok(tok)
    }

    /// Decode one token: the previous step's argmax is the input.
    pub fn step(&mut self) -> Result<u32> {
        ensure!(self.host_pos < self.d.ctx, "context full ({} positions)", self.d.ctx);
        self.kvz_reserve(1)?;
        self.vk.submit(&[(self.decode.as_ref().unwrap(), 1)])?;
        let (tok, pos) = self.read_state();
        self.host_pos = pos;
        self.df_append(Rows::Step, 1, pos - 1)?;
        Ok(tok)
    }

    /// Run `n` decode steps in one submission (benchmarks): returns the last token.
    pub fn step_n(&mut self, n: usize) -> Result<u32> {
        ensure!(self.host_pos + n <= self.d.ctx, "context full");
        if self.dflash.is_some() {
            ensure!(n > 0, "no steps");
            for _ in 1..n {
                self.step()?;
            }
            return self.step();
        }
        self.kvz_reserve(n)?;
        self.vk.submit(&[(self.decode.as_ref().unwrap(), n)])?;
        let (tok, pos) = self.read_state();
        self.host_pos = pos;
        Ok(tok)
    }

    /// Tokens one `verify` checks (0: not available; AMAF_SPEC_DBG prints why).
    pub fn spec_tokens(&mut self) -> usize {
        if !self.spec_tried {
            self.spec_tried = true;
            match self.spec_setup() {
                Ok(s) => self.spec = Some(s),
                Err(e) if std::env::var_os("AMAF_SPEC_DBG").is_some() => eprintln!("speculative verify off: {e:#}"),
                Err(_) => {}
            }
        }
        self.spec.as_ref().map_or(0, |_| SPEC_T)
    }

    fn spec_setup(&self) -> Result<VkSpec> {
        ensure!(self.gemma.is_none() && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_))), "needs attention-only layers");
        ensure!(self.kvz.is_none(), "not with --kvz");
        VkSpec::new(&self.vk, &self.verify_body, &self.token_acts(), self.state.addr, self.embed_rows(), &[])
    }

    /// The activation buffers a pass over several tokens holds a copy of per token.
    fn token_acts(&self) -> Vec<Act> {
        let mut acts = vec![&self.h, &self.h2, &self.tmp, &self.proj, &self.act, &self.ebuf, &self.logits];
        acts.extend(self.cap.as_ref());
        if let Some(g) = &self.gemma {
            acts.extend([&g.raw, &g.buf, &g.tmp]);
        }
        acts.iter().map(|b| Act { addr: b.addr, size: b.size as usize, host: false }).collect()
    }

    /// The Huffman embedding and the buffer its row is decoded into.
    fn embed_rows(&self) -> Option<(&HgemvGpu, u64)> {
        match &self.embed {
            VMat::Hz { g, .. } => Some((g, self.ebuf.addr)),
            _ => None,
        }
    }

    /// Speculative step: feed `prev` and the guesses `drafts` (at most `spec_tokens() - 1`),
    /// return the greedy tokens that follow, identical to as many `step` calls.
    pub fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        self.verify_with(prev, drafts, None)
    }

    /// `verify` with the tokens picked by `choose` from the logits (None: greedy).
    pub fn verify_with(&mut self, prev: u32, drafts: &[u32], choose: Option<Choose>) -> Result<Vec<u32>> {
        ensure!(self.spec_tokens() > 0, "speculative verify not available");
        let p0 = self.host_pos;
        ensure!(p0 + SPEC_T <= self.d.ctx, "context full ({} positions)", self.d.ctx);
        let mut ids = vec![prev];
        ids.extend(drafts.iter().take(SPEC_T - 1));
        ids.resize(SPEC_T, *ids.last().unwrap());
        let sp = self.spec.as_ref().unwrap();
        let y = sp.run(&self.vk, &ids, p0)?;
        let out = accept(&ids, drafts.len(), &y, choose, |i| sp.read(&self.vk, self.logits.addr, i, self.d.vocab))?;
        let a = out.len();
        self.host_pos = p0 + a;
        self.df_append(Rows::Verify, a, p0)?;
        self.vk.write_at(&self.state, 0, &[out[a - 1], self.host_pos as u32])?;
        Ok(out)
    }

    /// Capture the residual stream after the unrolled layers `ids` (loops count every
    /// pass) in every graph, for a draft model. Call before the first token.
    pub fn enable_capture(&mut self, ids: &[usize]) -> Result<()> {
        ensure!(self.host_pos == 0, "enable_capture at position {}", self.host_pos);
        ensure!(
            !self.d.q35 && self.gemma.is_none() && (!self.d.sandwich || self.d.muse.is_some()) && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_))),
            "layer captures need a pre-norm Llama-like or Muse Glimmer model"
        );
        // (A sandwich layer's output is formed by the next layer: not the last one's.)
        let n = self.layers.len() * self.d.loops - self.d.sandwich as usize;
        if let Some(&m) = ids.iter().find(|&&i| i >= n) {
            bail!("capture layer {m}: the model has {n} (unrolled) layers");
        }
        self.cap_ids = ids.to_vec();
        self.cap = (!ids.is_empty()).then(|| self.vk.alloc(ids.len() * self.d.hidden * 2)).transpose()?;
        self.spec = None;
        self.spec_tried = false;
        self.build()
    }

    /// Load the DFlash drafter (`w`: its tensors; `embed`, `head`: this model's BF16 input
    /// embedding and lm_head) and feed it the captures from the next token on
    /// (its target layers captured: `enable_capture`).
    pub fn attach_dflash(&mut self, cfg: DflashConfig, w: &HashMap<String, RawTensor>, embed: &[u16], head: &[u16]) -> Result<()> {
        ensure!(self.cap_ids == cfg.target_layer_ids, "the captured layers are not the draft model's");
        ensure!(self.host_pos == 0, "attach_dflash at position {}", self.host_pos);
        let max_ctx = self.d.ctx + cfg.block;
        let d = VkDflash::new(&self.vk, cfg, w, embed, head, max_ctx)?;
        d.check_target(self.d.hidden, self.d.vocab, self.layers.len() * self.d.loops)?;
        self.dflash = Some(Box::new(d));
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Append `rows` capture rows of positions `pos0 ..` to the drafter's context. A drafter
    /// ahead of `pos0` (after a rewind) is cut back first; one behind it (after `restore`) is
    /// left out of step: it drafts nothing until `reset`.
    fn df_append(&mut self, which: Rows, rows: usize, pos0: usize) -> Result<()> {
        let Some(d) = self.dflash.as_mut() else { return Ok(()) };
        let cap = self.cap.as_ref().context("no capture rows")?;
        let buf = match which {
            Rows::Step => Some(cap),
            Rows::Prefill => self.pf.as_mut().and_then(|p| p.rows(cap.addr)).map(|b| &*b),
            Rows::Verify => self.spec.as_ref().and_then(|s| s.rows(cap.addr)),
        }
        .context("no capture rows")?;
        d.catch_up(&self.vk, buf, row_stride(cap.size as usize), rows, pos0)
    }

    /// Draft tokens after `prev` (the token the last step / verify returned) from the DFlash
    /// drafter: `block_size - 1` of them, or none without a drafter in step with the position.
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        let pos = self.host_pos;
        self.dflash.as_mut().map_or(Ok(Vec::new()), |d| d.drafts(&self.vk, prev, pos))
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        self.vk.read(&self.logits, self.d.vocab)
    }

    /// Back to position `p` (the KV cache past it is overwritten as decoding continues).
    pub fn rewind(&mut self, p: usize) -> Result<()> {
        ensure!(self.can_rewind(), "rewind: the model has recurrent state");
        ensure!(p <= self.host_pos, "rewind forward");
        self.host_pos = p;
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(p);
        }
        let b = self.vk.read::<u32>(&self.state, 1)?;
        self.vk.write_at(&self.state, 0, &[b[0], p as u32])?;
        if let Some(k) = &self.kvz
            && k.stale(&self.vk)?
        {
            self.kvz_compact()?;
        }
        Ok(())
    }

    /// Gemma 4 (fast.rs mega_ops): sandwich norms (the residual ping-pongs between h and h2,
    /// each block's output in tmp is post-normed into it by the next GEMV), GeGLU, per-layer
    /// inputs, final logit softcap.
    fn ops_gemma(&self) -> (Vec<VkOp>, Vec<&'static str>) {
        let d = &self.d;
        let gs = self.gemma.as_ref().unwrap();
        let (hidden, hp, eps) = (d.hidden as i32, d.hp as i32, d.eps);
        let (tok, pos, end) = (self.state.addr, self.state.addr + 4, self.state.addr + 8);
        let nl = self.layers.len();
        let ple = 256usize;
        let mut ops = Vec::new();
        let mut labels = Vec::new();
        let (ex, et) = match &self.embed {
            VMat::Bf { buf, .. } => (buf.addr, tok),
            _ => (self.ebuf.addr, 0),
        };
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_EMBED,
            out_mode: OUT_BF16,
            n: (nl * ple) as i32,
            k: hp,
            f0: eps,
            f1: gs.embed_scale,
            w: gs.proj.addr(),
            x: ex,
            y: gs.raw.addr,
            p: [et, self.h.addr, 0, 0, 0, 0, 0, 0],
            ..Default::default()
        });
        ops.push(VkOp {
            ty: OP_PLE,
            i0: nl as i32,
            i1: gs.split as i32,
            f0: eps,
            f1: (d.hidden as f32).powf(-0.5),
            x: gs.raw.addr,
            y: gs.buf.addr,
            p: [gs.tables[0].addr, tok, gs.norm.addr, gs.tables[1].addr, 0, 0, 0, 0],
            ..Default::default()
        });
        labels.extend(["ple.proj (embed)", "ple"]);
        let (mut cur, mut other) = (self.h.addr, self.h2.addr);
        let mut sand = |post: u64| {
            let r = [cur, other, post, 0];
            std::mem::swap(&mut cur, &mut other);
            r
        };
        let tmp = gs.tmp.addr;
        let mut prev: Option<(u64, f32)> = None;
        for (li, l) in self.layers.iter().enumerate() {
            let Mixer::Gemma(at) = &l.mixer else { unreachable!() };
            let pl = &gs.ple[li];
            let (lhd, inter) = (at.hd as i32, gs.inter[li] as i32);
            let (im, x, sv, f1) = match prev {
                None => (IN_RMS, self.h.addr, [0; 4], 0.0),
                Some((post, sc)) => (IN_SANDWICH, tmp, sand(post), sc),
            };
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: im,
                out_mode: OUT_BF16,
                n: at.w_in.n() as i32,
                k: hp,
                i0: hidden,
                f0: eps,
                f1,
                w: at.w_in.addr(),
                x,
                y: self.proj.addr,
                p: [0, 0, l.ln1.addr, 0, 0, 0, 0, 0],
                s: sv,
                ..Default::default()
            });
            let (kc, vc) = match at.donor {
                Some(dn) => match &self.layers[dn].mixer {
                    Mixer::Gemma(g) => {
                        let (k, v) = g.kv.as_ref().unwrap();
                        (k.addr, v.addr)
                    }
                    _ => unreachable!(),
                },
                None => {
                    let (k, v) = at.kv.as_ref().unwrap();
                    (k.addr, v.addr)
                }
            };
            ops.push(VkOp {
                ty: OP_ATTN_G,
                n: d.ctx as i32,
                k: at.window as i32,
                i0: d.nh as i32,
                i1: d.nkv as i32,
                i2: lhd,
                i3: 1 | 2 | if at.donor.is_some() { 4 } else { 0 },
                f0: eps,
                f1: 1.0,
                x: self.proj.addr,
                y: self.act.addr,
                p: [at.q_norm.addr, at.k_norm.as_ref().map_or(0, |b| b.addr), self._ropes[at.rope].addr, pos, kc, vc, 0, 0],
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_PLAIN,
                out_mode: OUT_BF16,
                n: hidden,
                k: d.nh as i32 * lhd,
                w: at.w_out.addr(),
                x: self.act.addr,
                y: tmp,
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_SANDWICH,
                out_mode: OUT_BF16,
                n: 2 * inter,
                k: hp,
                i0: hidden,
                f0: eps,
                w: l.w_gate_up.addr(),
                x: tmp,
                y: self.proj.addr,
                p: [0, 0, l.ln2.addr, 0, 0, 0, 0, 0],
                s: sand(gs.post[li].0.addr),
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_GEGLU,
                out_mode: OUT_BF16,
                n: hidden,
                k: inter,
                w: l.w_down.addr(),
                x: self.proj.addr,
                y: tmp,
                ..Default::default()
            });
            // Per-layer input: gate GEMV on the new residual (no norm weight) into the lower half
            // of this layer's [gate | input] pair, then its GeGLU projection.
            let pb = gs.buf.addr + (li * 2 * ple * 2) as u64;
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_SANDWICH,
                out_mode: OUT_BF16,
                n: ple as i32,
                k: hp,
                i0: hidden,
                f0: eps,
                w: pl.gate.addr(),
                x: tmp,
                y: pb,
                s: sand(gs.post[li].1.addr),
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_GEGLU,
                out_mode: OUT_BF16,
                n: hidden,
                k: ple as i32,
                w: pl.proj.addr(),
                x: pb,
                y: tmp,
                ..Default::default()
            });
            labels.extend(["attn.in_proj", "attn", "attn.o_proj", "mlp.gate_up", "mlp.down", "ple.gate", "ple.proj"]);
            prev = Some((pl.norm.addr, pl.scalar));
        }
        let (post, sc) = prev.unwrap();
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_SANDWICH,
            out_mode: OUT_LOGITS,
            n: d.vocab as i32,
            k: hp,
            i0: hidden,
            i4: gs.softcap as i32,
            f0: eps,
            f1: sc,
            w: self.embed.addr(),
            x: tmp,
            y: self.logits.addr,
            p: [0, 0, self.final_norm.addr, 0, 0, 0, 0, 0],
            s: sand(post),
            ..Default::default()
        });
        labels.push("lm_head");
        ops.push(VkOp { ty: OP_ARGMAX, n: d.vocab as i32, x: self.logits.addr, p: [tok, pos, 0, 0, 0, 0, 0, 0], ..Default::default() });
        labels.push("argmax");
        ops.push(VkOp { ty: OP_FEED, p: [tok, pos, self.ids.addr, end, 0, 0, 0, 0], ..Default::default() });
        labels.push("feed");
        (ops, labels)
    }

    /// KV caches as (buffer, KV heads, head_dim), each [heads][ctx][head_dim] bf16; Gemma's
    /// KV-shared layers left out.
    fn kv_bufs(&self) -> Vec<(&Buffer, usize, usize)> {
        let (nkv, hd) = (self.d.nkv, self.d.hd);
        let mut v = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                Mixer::Std(a) => a.kv.iter().for_each(|(k, vv)| v.extend([(k, nkv, hd), (vv, nkv, hd)])),
                Mixer::Gated(a) => v.extend([(&a.kc, nkv, hd), (&a.vc, nkv, hd)]),
                Mixer::Gemma(a) => {
                    if let Some((k, vv)) = &a.kv {
                        v.extend([(k, nkv, a.hd), (vv, nkv, a.hd)]);
                    }
                }
                Mixer::Delta(_) | Mixer::Conv(_) => {}
            }
        }
        v
    }

    /// Recurrent state (f32): DeltaNet conv rings and states, LFM3 conv rings.
    fn state_bufs(&self) -> Vec<&Buffer> {
        let mut v = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                Mixer::Delta(dl) => v.extend([&dl.ring, &dl.state]),
                Mixer::Conv(cv) => v.push(&cv.ring),
                _ => {}
            }
        }
        v
    }

    /// The state after the tokens fed so far (KV rows up to the position, recurrent state).
    pub fn save(&mut self) -> Result<Snapshot> {
        let (p, ctx) = (self.host_pos, self.d.ctx);
        let mut kv = Vec::new();
        let pool = self.kvz.as_ref().map(|k| k.rows(&self.vk)).transpose()?;
        for (b, nkv, hd) in self.kv_bufs() {
            kv.push(save_kv(&self.vk, b, Layout { heads: nkv, ctx, hd }, p, pool.as_deref())?);
        }
        let mut state = Vec::new();
        for b in self.state_bufs() {
            state.push(StateBuf::pack(self.vk.read::<f32>(b, b.size as usize / 4)?));
        }
        Ok(Snapshot::new(p, kv, state))
    }

    /// Load a state saved by `save` on this model.
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let ctx = self.d.ctx;
        let r = s.reader();
        ensure!(r.len() == (self.kv_bufs().len(), self.state_bufs().len()) && s.pos <= ctx, "snapshot of another model");
        // KVZ: the other lanes' overflow rows stay, this one's are appended.
        self.host_pos = 0;
        let mut pool = match (&self.kvz, &self.lanes) {
            (Some(_), Some(_)) => Some(self.kvz_compact()?),
            (k, _) => k.is_some().then(Vec::new),
        };
        let (kvb, stb) = (self.kv_bufs(), self.state_bufs());
        for (i, (b, nkv, hd)) in kvb.into_iter().enumerate() {
            restore_kv(&self.vk, b, Layout { heads: nkv, ctx, hd }, s.pos, &r.kv(i)?, pool.as_mut())?;
        }
        for (i, b) in stb.into_iter().enumerate() {
            self.vk.write(b, &r.state(i)?)?;
        }
        if let (Some(k), Some(rows)) = (self.kvz.as_mut(), &pool) {
            k.replace(&self.vk, rows)?;
        }
        self.host_pos = s.pos;
        // The snapshot has no draft context: no drafts until the next reset.
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(0);
        }
        let t = self.vk.read::<u32>(&self.state, 1)?;
        self.vk.write_at(&self.state, 0, &[t[0], s.pos as u32])
    }

    /// Rewind works without recurrent state (Llama-like models, Gemma 4).
    pub fn can_rewind(&self) -> bool {
        self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_) | Mixer::Gemma(_) | Mixer::Gated(_)))
    }

    pub fn position(&self) -> usize {
        self.host_pos
    }
    pub fn context(&self) -> usize {
        self.d.ctx
    }
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }
    pub fn device_name(&self) -> &str {
        &self.vk.name
    }
    pub fn hz(&self) -> bool {
        self.hz
    }
    pub fn graph_info(&self) -> (usize, usize) {
        (self.ops.len(), self.decode.as_ref().map_or(0, |g| g.len))
    }
    /// Device-local heap usage (VK_EXT_memory_budget).
    pub fn device_usage(&self) -> Option<u64> {
        self.vk.device_budget().map(|b| b.0)
    }
    /// Device-local heap usage of this process and what it may use.
    pub fn device_budget(&self) -> Option<(u64, u64)> {
        self.vk.device_budget()
    }
    /// Override the prefill device-memory budget in bytes (used by tests).
    pub fn set_prefill_budget(&mut self, bytes: usize) {
        if let Some(pf) = self.pf.as_mut() {
            pf.set_mem_limit(bytes);
        }
    }
    /// `(allocated_slab_tokens, cached_graphs)` if batched prefill is enabled.
    pub fn prefill_stats(&self) -> Option<(usize, usize)> {
        self.pf.as_ref().map(Prefill::stats)
    }
}

/// Bytes of one K or V cache: bf16 [nkv][ctx][hd], or KVZ planes (1.5 hd + 8 bytes per row;
/// rows wider than 256 as sub-rows of 256).
pub(crate) fn kv_bytes(nkv: usize, ctx: usize, hd: usize, kvz: bool) -> usize {
    let sub = if hd > 256 { hd / 256 } else { 1 };
    if kvz { nkv * sub * ctx * (hd / sub * 3 / 2 + 8) } else { nkv * ctx * hd * 2 }
}

/// KVZ overflow pool (rows with more than three escapes, stored raw) and its control block
/// The first `p` rows of every head of a K or V cache, a KVZ one (`pool`: its overflow rows) as plain rows.
pub(crate) fn save_kv(vk: &Gpu, b: &Buffer, l: Layout, p: usize, pool: Option<&[u16]>) -> Result<KvRows> {
    let Layout { heads, ctx, hd } = l;
    let Some(pool) = pool else {
        let ranges: Vec<_> = (0..heads).map(|h| (h * ctx * hd * 2, p * hd * 2)).collect();
        return Ok(KvRows { hd, data: bytemuck::pod_collect_to_vec::<u8, u16>(&vk.read_ranges(b, &ranges)?) });
    };
    let ranges: Vec<_> = (0..heads).flat_map(|h| l.ranges(h, p)).collect();
    let planes = vk.read_ranges(b, &ranges)?;
    let mut data = Vec::with_capacity(heads * p * hd);
    for head in planes.chunks((planes.len() / heads).max(1)) {
        data.extend(l.decode(head, pool)?);
    }
    Ok(KvRows { hd, data })
}

/// Write the rows `save_kv` read back to a cache; a KVZ one's overflow rows are appended to `pool`.
pub(crate) fn restore_kv(vk: &Gpu, b: &Buffer, l: Layout, p: usize, rows: &[u16], pool: Option<&mut Vec<u16>>) -> Result<()> {
    let Layout { heads, ctx, hd } = l;
    let Some(pool) = pool else {
        let ranges: Vec<_> = (0..heads).map(|h| (h * ctx * hd * 2, p * hd * 2)).collect();
        return vk.write_ranges(b, &ranges, bytemuck::cast_slice(rows));
    };
    let ranges: Vec<_> = (0..heads).flat_map(|h| l.ranges(h, p)).collect();
    let planes: Vec<u16> = rows.chunks((p * hd).max(1)).flat_map(|head| l.encode(head, pool)).collect();
    vk.write_ranges(b, &ranges, bytemuck::cast_slice(&planes))
}

/// [pool address, capacity, count (uvec4 units), error flag] the kernels read (op.p[6]).
/// The host keeps an upper bound of the use and grows the pool before a submission could
/// exceed it: the kernels never run out (they would flag it and drop the row).
pub(crate) struct VkKvz {
    pub(crate) ctl: Buffer,
    pool: Buffer,
    cap: usize,
    used: usize,
    /// Most units one token step can allocate.
    step: usize,
    /// Units in use after the last reset or restore, when none were stale.
    live: usize,
}

impl VkKvz {
    pub(crate) fn new(vk: &Gpu, step: usize) -> Result<Self> {
        // AMAF_KVZ_POOL: initial capacity in 16-byte units (tests of the regrow path).
        let cap = std::env::var("AMAF_KVZ_POOL").ok().and_then(|v| v.parse().ok()).unwrap_or(step * 16).max(1);
        let k = VkKvz { ctl: vk.alloc(24)?, pool: vk.alloc(cap * 16)?, cap, used: 0, step, live: 0 };
        k.write_ctl(vk, 0)?;
        Ok(k)
    }

    fn write_ctl(&self, vk: &Gpu, cnt: u32) -> Result<()> {
        vk.write_at(&self.ctl, 0, &[self.pool.addr])?;
        vk.write_at(&self.ctl, 8, &[self.cap as u32, cnt, 0u32])
    }

    /// (units allocated, error flag).
    fn counters(&self, vk: &Gpu) -> Result<(usize, u32)> {
        let c = vk.read::<u32>(&self.ctl, 5)?;
        Ok((c[3] as usize, c[4]))
    }

    /// Before a submission of `tokens` token steps.
    pub(crate) fn reserve(&mut self, vk: &Gpu, tokens: usize) -> Result<()> {
        let need = tokens * self.step;
        if self.used + need <= self.cap {
            self.used += need;
            return Ok(());
        }
        let (cnt, err) = self.counters(vk)?;
        ensure!(err == 0, "KVZ overflow pool exhausted (a bug: the host reserves ahead)");
        let units = cnt + need + self.step * 16;
        if units > self.cap {
            let cap = (self.cap * 2).max(units);
            ensure!(cap <= u32::MAX as usize, "KVZ overflow pool past 64 GiB");
            let pool = vk.alloc(cap * 16)?;
            vk.copy(&self.pool, &pool, cnt * 16)?;
            self.pool = pool;
            self.cap = cap;
            self.write_ctl(vk, cnt as u32)?;
        }
        self.used = cnt + need;
        Ok(())
    }

    pub(crate) fn reset(&mut self, vk: &Gpu) -> Result<()> {
        self.used = 0;
        self.live = 0;
        self.write_ctl(vk, 0)
    }

    /// The rows in use.
    pub(crate) fn rows(&self, vk: &Gpu) -> Result<Vec<u16>> {
        let n = self.overflow_bytes(vk)? / 2;
        if n == 0 { Ok(Vec::new()) } else { vk.read::<u16>(&self.pool, n) }
    }

    /// Replace the pool's rows.
    pub(crate) fn replace(&mut self, vk: &Gpu, rows: &[u16]) -> Result<()> {
        let cnt = rows.len() / kvz::UNIT;
        if cnt > self.cap {
            let cap = cnt + self.step * 16;
            ensure!(cap <= u32::MAX as usize, "KVZ overflow pool past 64 GiB");
            self.pool = vk.alloc(cap * 16)?;
            self.cap = cap;
        }
        if cnt > 0 {
            vk.write(&self.pool, rows)?;
        }
        self.used = cnt;
        self.live = cnt;
        self.write_ctl(vk, cnt as u32)
    }

    /// Rewinds (and lanes that start over) leave the rows they drop in the pool: more stale rows
    /// than others?
    pub(crate) fn stale(&self, vk: &Gpu) -> Result<bool> {
        let limit = 2 * self.live + self.step * 16;
        Ok(self.used > limit && self.counters(vk)?.0 > limit)
    }

    /// Keep only the rows that `caches` (buffer, layout, rows in use) name, and return them. They
    /// must be all the K and V caches in use: the others' headers point nowhere afterwards.
    pub(crate) fn compact(&mut self, vk: &Gpu, caches: &[(&Buffer, Layout, usize)]) -> Result<Vec<u16>> {
        let old = self.rows(vk)?;
        let (mut pool, mut moved) = (Vec::new(), Vec::new());
        for &(b, l, p) in caches.iter().filter(|c| c.2 > 0) {
            let headers: Vec<_> = (0..l.heads).map(|h| l.ranges(h, p)[2]).collect();
            let mut meta = vk.read_ranges(b, &headers)?;
            if l.remap(&mut meta, &old, &mut pool)? {
                moved.push((b, headers, meta));
            }
        }
        // Nothing is changed before all of it is known to be readable.
        for (b, headers, meta) in &moved {
            vk.write_ranges(b, headers, meta)?;
        }
        self.replace(vk, &pool)?;
        Ok(pool)
    }

    pub(crate) fn overflow_bytes(&self, vk: &Gpu) -> Result<usize> {
        let (cnt, err) = self.counters(vk)?;
        ensure!(err == 0, "KVZ overflow pool exhausted");
        Ok(cnt * 16)
    }
}

/// RoPE table [pos][pairs]: bf16 cos | bf16 sin << 16 of `pos * inv_freq` (f32, as candle).
pub(crate) fn rope_table(vk: &Gpu, inv_freq: &[f32], ctx: usize) -> Result<Buffer> {
    rope_table_scaled(vk, inv_freq, ctx, 1.0)
}

/// `rope_table` with cos and sin times `ms` before rounding (Phi-3 longrope's attention factor).
pub(crate) fn rope_table_scaled(vk: &Gpu, inv_freq: &[f32], ctx: usize, ms: f32) -> Result<Buffer> {
    let t: Vec<u32> = (0..ctx)
        .flat_map(|pos| {
            inv_freq.iter().map(move |&fr| {
                let ang = pos as f32 * fr;
                bf16_bits(ang.cos() * ms) as u32 | (bf16_bits(ang.sin() * ms) as u32) << 16
            })
        })
        .collect();
    vk.upload(&t)
}

/// Row-concatenated BF16 matrices, columns zero-padded from `k_dim` to `kd` (and each part's
/// rows to `rows` with zero rows); Huffman-coded under `hz` (slices for `warps`).
#[allow(clippy::too_many_arguments)]
fn load_mat(vk: &Gpu, w: &HashMap<String, RawTensor>, hz: bool, warps: usize, names: &[String], k_dim: usize, kd: usize, rows: Option<usize>) -> Result<VMat> {
    let mut v = Vec::new();
    for name in names {
        let part = w.get(name).with_context(|| format!("missing tensor {name}"))?.bf16()?;
        ensure!(part.len() % k_dim == 0, "{name}: {} values, not rows of {k_dim}", part.len());
        let start = v.len();
        if kd == k_dim {
            v.extend(&part);
        } else {
            for r in part.chunks_exact(k_dim) {
                v.extend(r);
                v.resize(v.len() + kd - k_dim, 0);
            }
        }
        if let Some(r) = rows {
            ensure!((v.len() - start) / kd <= r, "{name}: more than {r} rows");
            v.resize(start + r * kd, 0);
        }
    }
    let n = v.len() / kd;
    if !hz {
        return Ok(VMat::Bf { buf: vk.upload(&v)?, n, k: kd });
    }
    ensure!(kd.is_multiple_of(256) && n.is_multiple_of(HZ_ROWS), "--hz: matrix {n} x {kd} needs K % 256 == 0 and N % 4 == 0");
    let slices = amafloat_gpu::suggest_slices(n, warps, 16);
    let l = amafloat_core::hgemv::encode(&v, n, kd, HZ_ROWS, slices, HZ_LB)?;
    let bytes = l.bytes();
    let (g, desc) = vk.upload_hgemv(&l)?;
    Ok(VMat::Hz { g, desc, bytes })
}
