//! Vulkan decode engine (`--backend vulkan`): the CUDA megakernel's op table (fast.rs),
//! run as one compute dispatch per op (amafloat-gpu shaders/ops.comp). Every op of a
//! token is recorded once into a command buffer with a barrier after each op; a token
//! is one submission of it. Token and position live in device memory (`state`), so the
//! recorded commands never change: the lm_head's argmax writes the next token, a prompt
//! token's `FEED` op the next prompt id.
//!
//! The GEMVs sum in the megakernel's order (shaders/ops.comp), so BF16 and Huffman
//! (`--hz`) weights give identical logits, as on CUDA.

use std::collections::HashMap;

use amafloat_gpu::vulkan::{Buffer, Graph, HgemvGpu, Step, Vulkan};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};

use crate::Arch;
use crate::llama::{Family, LayerKind};
use crate::loader::RawTensor;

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
    pub w: u64,
    pub x: u64,
    pub y: u64,
    pub p: [u64; 8],
    pub s: [u64; 4],
}
const _: () = assert!(size_of::<VkOp>() == 168);

pub const OP_GEMV: i32 = 0;
pub const OP_DELTA: i32 = 1;
pub const OP_ATTN: i32 = 2;
pub const OP_ATTN_STD: i32 = 3;
pub const OP_ATTN_G: i32 = 6;
pub const OP_PLE: i32 = 7;
pub const OP_FEED: i32 = 15;
pub const OP_NORM: i32 = 16;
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
pub const DEFAULT_CONTEXT: usize = 4096;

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
}

impl VMat {
    pub fn addr(&self) -> u64 {
        match self {
            VMat::Bf { buf, .. } => buf.addr,
            VMat::Hz { desc, .. } => desc.addr,
        }
    }
    pub fn bytes(&self) -> usize {
        match self {
            VMat::Bf { n, k, .. } => n * k * 2,
            VMat::Hz { bytes, .. } => *bytes,
        }
    }
    fn n(&self) -> usize {
        match self {
            VMat::Bf { n, .. } => *n,
            VMat::Hz { g, .. } => g.n,
        }
    }
    fn hz(&self) -> bool {
        matches!(self, VMat::Hz { .. })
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
    Gemma(GemmaAttn),
    Gated(GatedAttn),
    Delta(DeltaLayer),
}

impl Mixer {
    fn mats(&self) -> [&VMat; 2] {
        match self {
            Mixer::Std(a) => [&a.w_in, &a.w_out],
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
    w_gate_up: VMat,
    w_down: VMat,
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
    vk: Vulkan,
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
}

fn bf16_bits(x: f32) -> u16 {
    amafloat_gpu::reference::f2bf(x)
}

impl VkModel {
    pub fn new(arch: &Arch, hz: bool, ctx: Option<usize>, device: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let vk = Vulkan::new(device)?;
        ensure!(vk.ops, "{}: the Vulkan engine needs bufferDeviceAddress, scalarBlockLayout and 16-bit storage (Vulkan 1.2)", vk.name);
        match arch {
            Arch::Llama(c) if c.family == Family::Llama => Self::new_llama(vk, c, hz, ctx, w),
            Arch::Llama(c) if c.family == Family::Gemma4 => Self::new_gemma(vk, c, hz, ctx, w),
            Arch::Qwen35 { cfg, tied } => Self::new_q35(vk, cfg, *tied, hz, ctx, w),
            Arch::Llama(c) => bail!("--backend vulkan: {} is not supported yet", c.model_type),
            Arch::Qwen4(_) => bail!("--backend vulkan: qwen4_moe is not supported yet"),
        }
    }

    fn new_llama(vk: Vulkan, c: &crate::llama::Config, hz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        ensure!(matches!(hd, 64 | 128 | 256), "attention needs head_dim 64, 128 or 256 (got {hd})");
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
        };
        ensure!(!hz || c.vocab_size.is_multiple_of(HZ_ROWS), "vocab_size must be a multiple of {HZ_ROWS} for --hz");
        ensure!(d.ip * 2 <= 8 * 6144 && d.hp <= 8192, "GEMV input too wide for the shared-memory staging");
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let load = |names: &[String], k_dim: usize, kd: usize| load_mat(&vk, w, hz, warps, names, k_dim, kd);
        let norm_w = |n: &str, len: usize| -> Result<Buffer> {
            let mut v = g(n)?.f32()?;
            v.resize(len, 0.0);
            vk.upload(&v)
        };
        let mut layers = Vec::new();
        for (i, kind) in c.layers.iter().enumerate() {
            let l = format!("model.layers.{i}");
            let a = format!("{l}.self_attn");
            let LayerKind::Attn { window, rope } = *kind else { bail!("layer {i}: not attention") };
            let qkv = |s: &str| ["q", "k", "v"].map(|x| format!("{a}.{x}_proj.{s}"));
            let w_in = load(&qkv("weight"), h, d.hp)?;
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
                let n = format!("{a}.{x}_norm.weight");
                if w.contains_key(&n) { Ok(Some(norm_w(&n, hd)?)) } else { Ok(None) }
            };
            let kv = (0..d.loops).map(|_| Ok((vk.alloc(nkv * ctx * hd * 2)?, vk.alloc(nkv * ctx * hd * 2)?))).collect::<Result<Vec<_>>>()?;
            let attn = Mixer::Std(AttnLayer {
                w_in,
                w_out: load(&[format!("{a}.o_proj.weight")], q, d.qp)?,
                bias,
                q_norm: qk("q")?,
                k_norm: qk("k")?,
                kv,
                window,
                rope,
            });
            let mlp = |x: &str| format!("{l}.mlp.{x}_proj.weight");
            layers.push(Layer {
                mixer: attn,
                ln1: norm_w(&format!("{l}.input_layernorm.weight"), d.hp)?,
                ln2: norm_w(&format!("{l}.post_attention_layernorm.weight"), d.hp)?,
                w_gate_up: load(&[mlp("gate"), mlp("up")], h, d.hp)?,
                w_down: load(&[mlp("down")], inter, d.ip)?,
            });
        }
        let embed = load(&["model.embed_tokens.weight".into()], h, d.hp)?;
        let lm_head = if c.tie_word_embeddings { None } else { Some(load(&["lm_head.weight".into()], h, d.hp)?) };
        let final_norm = norm_w("model.norm.weight", d.hp)?;
        let ropes = c.ropes.iter().map(|f| rope_table(&vk, f, ctx)).collect::<Result<Vec<_>>>()?;
        let act = d.qp.max(d.hidden);
        Self::finish(vk, hz, d, layers, embed, lm_head, final_norm, ropes, act)
    }

    fn new_gemma(vk: Vulkan, c: &crate::llama::Config, hz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        let gm = c.gemma.as_ref().unwrap();
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT);
        let (nh, nkv) = (c.num_attention_heads, c.num_key_value_heads);
        let (h, nl) = (c.hidden_size, c.num_hidden_layers);
        let ip = *gm.layer_inter.iter().max().unwrap();
        let qmax = nh * *gm.layer_hd.iter().max().unwrap();
        ensure!(gm.layer_hd.iter().all(|&x| x == 256 || x == 512), "Gemma 4 attention needs head_dim 256 or 512");
        ensure!(gm.ple_dim == 256, "Gemma 4 per-layer input width {} != 256", gm.ple_dim);
        ensure!([h, ip, qmax].iter().all(|k| k % 256 == 0), "Gemma 4: K % 256 != 0 is not supported on Vulkan");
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
        };
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let load = |names: &[String], k: usize| load_mat(&vk, w, hz, warps, names, k, k);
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
            let kv = if donor.is_none() { Some((vk.alloc(nkv * ctx * lhd * 2)?, vk.alloc(nkv * ctx * lhd * 2)?)) } else { None };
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
                mixer,
                ln1: norm_w(&format!("{l}.input_layernorm.weight"))?,
                ln2: norm_w(&format!("{l}.pre_feedforward_layernorm.weight"))?,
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

    fn new_q35(vk: Vulkan, cfg: &crate::qwen35::Config, tied: bool, hz: bool, ctx: Option<usize>, w: &HashMap<String, RawTensor>) -> Result<Self> {
        ensure!(cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128, "delta kernel assumes 128-dim heads");
        ensure!(cfg.linear_num_value_heads.is_multiple_of(cfg.linear_num_key_heads), "value heads not a multiple of key heads");
        ensure!(cfg.head_dim == 256 && cfg.linear_conv_kernel_dim == 4, "unsupported attention/conv shape");
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT);
        let (nh, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let nv = cfg.linear_num_value_heads;
        ensure!([h, inter, nh * hd, nv * 128].iter().all(|k| k % 256 == 0), "Qwen3.5: K % 256 != 0 is not supported on Vulkan");
        let rd = (hd as f64 * cfg.rope_parameters.partial_rotary_factor) as usize;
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
        };
        let warps = vk.cores as usize * WG_PER_CORE * 8;
        let g = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let load = |names: &[String], k: usize| load_mat(&vk, w, hz, warps, names, k, k);
        let up = |v: &[f32]| vk.upload(v);
        let norm1 = |n: &str| -> Result<Buffer> { up(&g(n)?.f32()?.iter().map(|x| 1.0 + x).collect::<Vec<_>>()) };
        let p = "model.language_model";
        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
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
                    kc: vk.alloc(nkv * ctx * hd * 2)?,
                    vc: vk.alloc(nkv * ctx * hd * 2)?,
                })
            };
            layers.push(Layer {
                mixer,
                ln1: norm1(&format!("{l}.input_layernorm.weight"))?,
                ln2: norm1(&format!("{l}.post_attention_layernorm.weight"))?,
                w_gate_up: load(&[format!("{l}.mlp.gate_proj.weight"), format!("{l}.mlp.up_proj.weight")], h)?,
                w_down: load(&[format!("{l}.mlp.down_proj.weight")], inter)?,
            });
        }
        let f: Vec<f32> = (0..rd / 2).map(|i| (1.0 / cfg.rope_parameters.rope_theta.powf(2.0 * i as f64 / rd as f64)) as f32).collect();
        let ropes = vec![rope_table(&vk, &f, ctx)?];
        let embed = load(&[format!("{p}.embed_tokens.weight")], h)?;
        let lm_head = if tied { None } else { Some(load(&["lm_head.weight".into()], h)?) };
        let final_norm = norm1(&format!("{p}.norm.weight"))?;
        let act = (nh * hd).max(nv * 128);
        Self::finish(vk, hz, d, layers, embed, lm_head, final_norm, ropes, act)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        vk: Vulkan,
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
        vk: Vulkan,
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
        let mut m = Self {
            decode: None,
            prefill: None,
            hz,
            layers,
            embed,
            lm_head,
            final_norm,
            _ropes: ropes,
            gemma,
            h: vk.alloc(d.hp * 2)?,
            h2: vk.alloc(d.hp * 2)?,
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
            d,
            vk,
        };
        m.build()?;
        Ok(m)
    }

    /// The op table and both graphs.
    fn build(&mut self) -> Result<()> {
        let (ops, labels) = self.ops_list();
        let table = self.vk.upload(&ops)?;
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
                OP_ATTN_STD | OP_ATTN | OP_ATTN_G => ("op_attn_std", [1, 0, 0], op.i0 as u32),
                OP_DELTA => ("op_delta", [1, 0, 0], (op.i0 * 4) as u32),
                OP_FEED | OP_NORM | OP_ARGMAX | OP_PLE => ("op_misc", [1, 0, 0], 1),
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
        self.table = table;
        self.ops = ops;
        self.labels = labels;
        self.decode = Some(decode);
        self.prefill = Some(prefill);
        Ok(())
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
            let bias = if let Mixer::Std(at) = &l.mixer { opt(&at.bias) } else { 0 };
            ops.push(if gi == 0 {
                // The first in_proj reads the embedding row (and seeds h): BF16 from the matrix
                // at row tok, Huffman from ebuf (decoded by the gather step).
                let (x, t) = match &self.embed {
                    VMat::Bf { buf, .. } => (buf.addr, tok),
                    VMat::Hz { .. } => (self.ebuf.addr, 0),
                };
                VkOp {
                    ty: OP_GEMV,
                    in_mode: IN_EMBED,
                    out_mode: OUT_BF16,
                    n: w_in.n() as i32,
                    k: hp,
                    i0: rk,
                    i1: rw,
                    f0: d.eps,
                    w: w_in.addr(),
                    x,
                    y: self.proj.addr,
                    p: [t, self.h.addr, l.ln1.addr, 0, 0, 0, bias, 0],
                    ..Default::default()
                }
            } else {
                VkOp {
                    ty: OP_GEMV,
                    in_mode: IN_RMS,
                    out_mode: OUT_BF16,
                    n: w_in.n() as i32,
                    k: hp,
                    i0: rk,
                    i1: rw,
                    f0: d.eps,
                    w: w_in.addr(),
                    x: self.h.addr,
                    y: self.proj.addr,
                    p: [0, 0, l.ln1.addr, 0, 0, 0, bias, 0],
                    ..Default::default()
                }
            });
            labels.push(if gi == 0 { "in_proj (embed)" } else { "mixer.in_proj" });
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
                        i3: d.norm_once as i32,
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
                        out_mode: OUT_RES,
                        n: hidden,
                        k: d.qp as i32,
                        w: at.w_out.addr(),
                        x: self.act.addr,
                        y: self.h.addr,
                        ..Default::default()
                    });
                    labels.extend(["attn", "attn.o_proj"]);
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
                        y: self.h.addr,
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
                        y: self.h.addr,
                        p: [self.proj.addr + qkv_dim * 2, dl.norm_w.addr, 0, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    labels.extend(["delta.mix", "delta.out_proj"]);
                }
                Mixer::Gemma(_) => unreachable!("ops_gemma"),
            }
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_RMS,
                out_mode: OUT_BF16,
                n: 2 * d.ip as i32,
                k: hp,
                i0: rk,
                i1: rw,
                f0: d.eps,
                w: l.w_gate_up.addr(),
                x: self.h.addr,
                y: self.proj.addr,
                p: [0, 0, l.ln2.addr, 0, 0, 0, 0, 0],
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_SWIGLU,
                out_mode: OUT_RES,
                n: hidden,
                k: d.ip as i32,
                w: l.w_down.addr(),
                x: self.proj.addr,
                y: self.h.addr,
                ..Default::default()
            });
            labels.extend(["mlp.gate_up", "mlp.down"]);
        }
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_RMS,
            out_mode: OUT_LOGITS,
            n: d.vocab as i32,
            k: hp,
            i0: rk,
            i1: rw,
            f0: d.eps,
            w: head.addr(),
            x: self.h.addr,
            y: self.logits.addr,
            p: [0, 0, self.final_norm.addr, 0, 0, 0, 0, 0],
            ..Default::default()
        });
        labels.push("lm_head");
        ops.push(VkOp { ty: OP_ARGMAX, n: d.vocab as i32, x: self.logits.addr, p: [tok, pos, 0, 0, 0, 0, 0, 0], ..Default::default() });
        labels.push("argmax");
        ops.push(VkOp { ty: OP_FEED, p: [tok, pos, self.ids.addr, end, 0, 0, 0, 0], ..Default::default() });
        labels.push("feed");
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

    pub fn reset(&mut self) -> Result<()> {
        self.host_pos = 0;
        for l in &self.layers {
            if let Mixer::Delta(dl) = &l.mixer {
                self.vk.fill_zero(&dl.ring)?;
                self.vk.fill_zero(&dl.state)?;
            }
        }
        self.vk.write_at(&self.state, 0, &[0u32, 0, 0, 0])
    }

    /// Feed prompt tokens; return the greedy next token.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty feed");
        let p0 = self.host_pos;
        ensure!(p0 + ids.len() <= self.d.ctx, "context full ({} positions)", self.d.ctx);
        self.vk.write_at(&self.ids, p0 * 4, ids)?;
        self.vk.write_at(&self.state, 0, &[ids[0], p0 as u32, (p0 + ids.len()) as u32])?;
        // Chunks of prompt tokens per submission (each token is one replay of the graph),
        // sized to ~0.1 s from the measured time per token: drivers kill long submissions
        // (i915's hangcheck drops them silently).
        let (mut left, mut n) = (ids.len() - 1, 1usize);
        while left > 0 {
            let k = left.min(n);
            let t = std::time::Instant::now();
            self.vk.submit(&[(self.prefill.as_ref().unwrap(), k)])?;
            let per = t.elapsed().as_secs_f64() / k as f64;
            n = ((0.1 / per.max(1e-6)) as usize).clamp(1, 64);
            left -= k;
        }
        self.vk.submit(&[(self.decode.as_ref().unwrap(), 1)])?;
        let (tok, pos) = self.read_state();
        ensure!(pos == p0 + ids.len(), "position {pos} after the prompt, expected {}", p0 + ids.len());
        self.host_pos = pos;
        Ok(tok)
    }

    /// Decode one token: the previous step's argmax is the input.
    pub fn step(&mut self) -> Result<u32> {
        ensure!(self.host_pos < self.d.ctx, "context full ({} positions)", self.d.ctx);
        self.vk.submit(&[(self.decode.as_ref().unwrap(), 1)])?;
        let (tok, pos) = self.read_state();
        self.host_pos = pos;
        Ok(tok)
    }

    /// Run `n` decode steps in one submission (benchmarks): returns the last token.
    pub fn step_n(&mut self, n: usize) -> Result<u32> {
        ensure!(self.host_pos + n <= self.d.ctx, "context full");
        self.vk.submit(&[(self.decode.as_ref().unwrap(), n)])?;
        let (tok, pos) = self.read_state();
        self.host_pos = pos;
        Ok(tok)
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        self.vk.read(&self.logits, self.d.vocab)
    }

    /// Back to position `p` (the KV cache past it is overwritten as decoding continues).
    pub fn rewind(&mut self, p: usize) -> Result<()> {
        ensure!(self.can_rewind(), "rewind: the model has recurrent state");
        ensure!(p <= self.host_pos, "rewind forward");
        self.host_pos = p;
        let b = self.vk.read::<u32>(&self.state, 1)?;
        self.vk.write_at(&self.state, 0, &[b[0], p as u32])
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
            VMat::Hz { .. } => (self.ebuf.addr, 0),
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

    /// Rewind works without recurrent state (Llama-like models).
    pub fn can_rewind(&self) -> bool {
        !self.d.q35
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
}

/// RoPE table [pos][pairs]: bf16 cos | bf16 sin << 16 of `pos * inv_freq` (f32, as candle).
pub(crate) fn rope_table(vk: &Vulkan, inv_freq: &[f32], ctx: usize) -> Result<Buffer> {
    let t: Vec<u32> = (0..ctx)
        .flat_map(|pos| {
            inv_freq.iter().map(move |&fr| {
                let ang = pos as f32 * fr;
                bf16_bits(ang.cos()) as u32 | (bf16_bits(ang.sin()) as u32) << 16
            })
        })
        .collect();
    vk.upload(&t)
}

/// Row-concatenated BF16 matrices, columns zero-padded from `k_dim` to `kd`; Huffman-coded
/// under `hz` (slices for `warps`).
fn load_mat(vk: &Vulkan, w: &HashMap<String, RawTensor>, hz: bool, warps: usize, names: &[String], k_dim: usize, kd: usize) -> Result<VMat> {
    let mut v = Vec::new();
    for name in names {
        let part = w.get(name).with_context(|| format!("missing tensor {name}"))?.bf16()?;
        ensure!(part.len() % k_dim == 0, "{name}: {} values, not rows of {k_dim}", part.len());
        if kd == k_dim {
            v.extend(&part);
        } else {
            for r in part.chunks_exact(k_dim) {
                v.extend(r);
                v.resize(v.len() + kd - k_dim, 0);
            }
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
    let g = vk.upload_hgemv(&l)?;
    let desc = vk.upload(&[g.stream.addr, g.off.addr, g.lo.addr, g.lut.addr, g.slices as u64 | (n as u64) << 32, 0u64])?;
    Ok(VMat::Hz { g, desc, bytes })
}
