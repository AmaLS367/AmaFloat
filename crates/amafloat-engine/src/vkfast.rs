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

mod draft;
mod embeds;
mod kv;
mod load;
mod ops;
pub(crate) use kv::{VkKvz, kv_bytes, restore_kv, rope_table, rope_table_scaled, save_kv};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::rc::Rc;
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
use crate::vkdflash::{DflashConfig, VkDflash, VkEmbed, VkHead};
use crate::vkprefill::{Act, BodyOp, Prefill};
use crate::vkprefill::{PF_TOKENS, row_stride};
use crate::vkspec::{SPEC_T, VkSpec, stage_kernel};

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
    /// Fed with embedding rows: `VkModel::embed` holds the rows of a chunk.
    rows_input: bool,
    /// Bytes of GEMV input staged in shared memory at most.
    xcap: usize,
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
    vk: Rc<Gpu>,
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
    /// Staged input of the GEMVs too wide for shared memory (`Dims::xcap`), if any.
    xstage: Option<Buffer>,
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
    /// Fed with embedding rows (`feed_rows`): what the host reads after each step, copied by it.
    rows: Option<embeds::Rows>,
    /// More lm_heads of the same shape (`add_heads`), and the one in use (0: `lm_head`).
    heads: Vec<VMat>,
    head: usize,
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

/// `Dims::xcap`: the device's shared memory less the GEMV's LUT and reduction arrays.
/// AMAF_VK_XCAP: at most this many bytes, as on a GPU with less (tests).
fn xcap(vk: &Gpu) -> usize {
    let cap = vk.max_shared().saturating_sub(2048);
    std::env::var("AMAF_VK_XCAP").ok().and_then(|v| v.parse().ok()).map_or(cap, |v: usize| v.min(cap))
}

impl VkModel {
    /// The op table and both graphs.
    fn build(&mut self) -> Result<()> {
        let (mut ops, labels) = self.ops_list();
        if let Some(k) = &self.kvz {
            ops.iter_mut().filter(|o| matches!(o.ty, OP_ATTN_STD | OP_ATTN | OP_ATTN_G)).for_each(|o| o.p[6] = k.ctl.addr);
        }
        let attn = if self.kvz.is_some() { "op_attn_std_kvz" } else { "op_attn_std" };
        // GEMVs whose input does not fit in shared memory read it from `xstage`.
        let wide = |o: &VkOp| o.ty == OP_GEMV && o.k as usize * 2 > self.d.xcap;
        if let Some(k) = ops.iter().filter(|o| wide(o)).map(|o| o.k as usize).max() {
            let b = self.vk.alloc(k * 2)?;
            ops.iter_mut().filter(|o| wide(o)).for_each(|o| o.p[5] = b.addr);
            self.xstage = Some(b);
        }
        let table = if self.d.rows_input {
            // (Mapped: `set_head` changes it without a transfer.)
            let b = self.vk.alloc_host(std::mem::size_of_val(&ops[..]), true)?;
            self.vk.write_at(&b, 0, &ops)?;
            b
        } else {
            self.vk.upload(&ops)?
        };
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
                    let kernel = match (hzm, wide(op)) {
                        (false, false) => "op_gemv",
                        (true, false) => "op_gemv_hz",
                        (false, true) => "op_gemv_xg",
                        (true, true) => "op_gemv_hz_xg",
                    };
                    let xs = if wide(op) { 1 } else { (op.k as u32 / 8).max(1) };
                    (kernel, [xs, op.in_mode as u32, op.out_mode as u32], groups)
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
                if let Some(kernel) = stage_kernel(s.kernel) {
                    v.push(Step::Op { kernel, spec: s.spec, idx: s.idx as i32, groups: 1 });
                }
                v.push(Step::Op { kernel: s.kernel, spec: s.spec, idx: s.idx as i32, groups: s.groups });
            }
            v.push(Step::Copy { src: &self.state, src_off: 0, dst: &self.readback, dst_off: 0, size: 16 });
            if let Some(r) = &self.rows {
                v.push(Step::Copy { src: &self.logits, src_off: 0, dst: &r.logits, dst_off: 0, size: r.logits.size });
                v.push(Step::Copy { src: &self.h, src_off: 0, dst: &r.h, dst_off: 0, size: r.h.size });
            }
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
