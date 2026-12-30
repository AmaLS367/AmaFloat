//! Qwen4 MoE on Vulkan (`--backend vulkan`): fast_q4.rs's op table (q4.cuh ops ported to
//! shaders/ops.comp: K_Q4, K_MOE) run as one compute dispatch per op, recorded once (vkfast.rs).
//! A token is one submission: the host writes the token's n-gram PLE rows first.
//!
//! Routed experts: whole MoE layers in device memory while the expert budget lasts
//! (`--expert-vram`, default all free device memory but `--reserve`), the rest in
//! host-visible memory that the GPU reads in place (on unified memory: host-visible
//! device-local). With `--expert-cache` every routed expert stays in host-visible memory and
//! the expert budget holds copies of the most used ones (`ExpertCache`). The hyper-connection
//! GEMVs run without split-K (whole row groups). `--kv-host`: KV caches in host-visible
//! memory; `--kvz`: lossless compressed KV caches (vkfast.rs `VkKvz`).

mod lanes;

use std::collections::HashMap;

use amafloat_gpu::device::{Api, Buffer, Gpu, Graph, HgemvGpu, Step};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

use crate::kvz::Layout;
use crate::loader::RawTensor;
use crate::qwen4::{self, Config};
use crate::sampling::Choose;
use crate::snapshot::{Q4Part, Snapshot, StateBuf};
use crate::spec::accept;
use crate::vkdflash::{DflashConfig, VkDflash};
use crate::vkfast::Rows;
use crate::vkfast::{
    HZ_LB, HZ_ROWS, IN_GATED, IN_PLAIN, OP_ARGMAX, OP_DELTA, OP_FEED, OP_GEMV, OUT_BF16, OUT_LOGITS, VkKvz, VkOp, WG_PER_CORE, kv_bytes, restore_kv,
    rope_table, save_kv,
};
use crate::vkspec::{SPEC_T, VkSpec};

use crate::vkprefill::{Act, BodyOp, OP_HCNORM, OP_MOE_DOWN, OP_MOE_UP, OP_PLE4, OP_QSA, OP_QSA_ATTN, OP_QSA_SEL, Prefill, row_stride};

const IN_HCMIX: i32 = 7;
const IN_HCUP: i32 = 8;
const NT: usize = 256;

/// Buffers kept alive for the model's lifetime, and their bytes.
#[derive(Default)]
struct Mem {
    keep: Vec<Buffer>,
    dev: usize,
    host: usize,
}

impl Mem {
    /// `b` in device memory, or in host-visible memory (`host`; `dl`: device-local too).
    fn put(&mut self, vk: &Gpu, b: &[u8], host: bool, dl: bool) -> Result<u64> {
        Ok(self.put_i(vk, b, host, dl)?.0)
    }

    /// As `put`; (address, index in `keep`).
    fn put_i(&mut self, vk: &Gpu, b: &[u8], host: bool, dl: bool) -> Result<(u64, usize)> {
        let buf = if host {
            let mut x = vk.alloc_host(b.len().max(16), dl)?;
            x.host_mut().context("host buffer not mapped")?[..b.len()].copy_from_slice(b);
            self.host += b.len();
            x
        } else {
            let x = if b.is_empty() { vk.alloc(16)? } else { vk.upload(b)? };
            self.dev += b.len();
            x
        };
        let a = buf.addr;
        self.keep.push(buf);
        Ok((a, self.keep.len() - 1))
    }

    fn u16s(&mut self, vk: &Gpu, v: &[u16]) -> Result<u64> {
        self.put(vk, bytemuck::cast_slice(v), false, false)
    }

    fn f32s(&mut self, vk: &Gpu, v: &[f32]) -> Result<u64> {
        self.put(vk, bytemuck::cast_slice(v), false, false)
    }

    /// Zeroed device buffer; (address, index in `keep`).
    fn zeros(&mut self, vk: &Gpu, bytes: usize) -> Result<(u64, usize)> {
        let b = vk.alloc(bytes.max(16))?;
        self.dev += bytes;
        let a = b.addr;
        self.keep.push(b);
        Ok((a, self.keep.len() - 1))
    }

    /// Zeroed buffer in host-visible memory; (address, index in `keep`).
    fn zeros_host(&mut self, vk: &Gpu, bytes: usize) -> Result<(u64, usize)> {
        let b = vk.alloc_host(bytes.max(16), false)?;
        self.host += bytes;
        let a = b.addr;
        self.keep.push(b);
        Ok((a, self.keep.len() - 1))
    }
}

/// Weights as the shaders take them: BF16 rows or an HMat descriptor (Huffman, `hz`).
struct Enc {
    hz: bool,
    /// Warps of a GEMV dispatch (slice counts, as fast_q4.rs with the megakernel's warps).
    nw: usize,
}

impl Enc {
    fn slices(&self, n: usize) -> usize {
        amafloat_gpu::suggest_slices(n, self.nw, 16)
    }

    fn encode(v: &[u16], n: usize, k: usize, slices: usize) -> Result<amafloat_core::hgemv::HgemvLayout> {
        ensure!(k.is_multiple_of(256), "qwen4 --hz needs K % 256 == 0 (got {k})");
        amafloat_core::hgemv::encode(v, n, k, HZ_ROWS, slices, HZ_LB)
    }

    /// The descriptor of a layout whose stream and low bytes are at `st` / `lo`.
    fn rec(mem: &mut Mem, vk: &Gpu, l: &amafloat_core::hgemv::HgemvLayout, st: u64, lo: u64, n: usize) -> Result<[u64; 6]> {
        let off = mem.put(vk, bytemuck::cast_slice(&l.slice_off), false, false)?;
        let lut = mem.u16s(vk, &l.lut)?;
        Ok([st, off, lo, lut, l.slices as u64 | (n as u64) << 32, 0])
    }

    /// One matrix (`slices`: Huffman slices, default `self.slices`): data or descriptor address.
    fn mat(&self, mem: &mut Mem, vk: &Gpu, mut v: Vec<u16>, k: usize, slices: Option<usize>) -> Result<u64> {
        pad4(&mut v, k);
        let n = v.len() / k;
        if !self.hz {
            return mem.u16s(vk, &v);
        }
        let l = Self::encode(&v, n, k, slices.unwrap_or_else(|| self.slices(n)))?;
        let st = mem.put(vk, bytemuck::cast_slice(&l.stream), false, false)?;
        let lo = mem.put(vk, &l.lo, false, false)?;
        let d = Self::rec(mem, vk, &l, st, lo, n)?;
        mem.put(vk, bytemuck::cast_slice(&d), false, false)
    }
}

fn rm(w: &mut HashMap<String, RawTensor>, n: &str) -> Result<RawTensor> {
    w.remove(n).with_context(|| format!("missing tensor {n}"))
}

/// Zero rows up to a multiple of `HZ_ROWS`.
fn pad4(v: &mut Vec<u16>, k: usize) {
    let n = v.len() / k;
    v.resize(n.next_multiple_of(HZ_ROWS) * k, 0);
}

/// Zero-centred norm weights `1 + w`, repeated to `len`.
fn w1p(w: &[f32], len: usize) -> Vec<f32> {
    w.iter().cycle().take(len).map(|x| 1.0 + x).collect()
}

struct Hc {
    norm: u64,
    /// `[down (lowrank) | inject (streams)]`, rows padded to 4 (no inject: the mixer).
    down: u64,
    n_down: i32,
    up: u64,
}

struct Delta {
    w_in: u64,
    n_in: i32,
    w_out: u64,
    conv_w: u64,
    neg_a: u64,
    dt_bias: u64,
    norm_w: u64,
    ring: u64,
    state: u64,
}

struct Attn {
    w_in: u64,
    n_in: i32,
    w_o: u64,
    q_norm: u64,
    k_norm: u64,
    iq_norm: u64,
    ik_norm: u64,
    kc: u64,
    vc: u64,
    icomp: u64,
    itail: u64,
}

enum Mixer {
    Delta(Delta),
    Attn(Attn),
}

struct Moe {
    /// `[router | shared gate | shared up | shared-expert gate]`, rows padded to 4.
    w1: u64,
    n1: i32,
    /// Expert tables: a pointer per expert (BF16) or `HMat[E]` (hz).
    gate_up: u64,
    down: u64,
    sh_down: u64,
    /// Huffman slices per expert matrix.
    u_up: i32,
    u_down: i32,
}

struct PleL {
    kv: u64,
    n_kv: i32,
    k_emb: i32,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv_w: u64,
    ring: u64,
}

struct Layer {
    ple: Option<PleL>,
    attn_hc: Hc,
    mixer: Mixer,
    mlp_hc: Hc,
    moe: Moe,
}

#[derive(Clone, Copy)]
struct Dims {
    h: usize,
    ns: usize,
    lr: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    nk: usize,
    nv: usize,
    dk: usize,
    dv: usize,
    ne: usize,
    topk: usize,
    im: usize,
    si: usize,
    ni: usize,
    di: usize,
    ratio: usize,
    budget_g: usize,
    rd: usize,
    maxt: usize,
    eps: f32,
    norm_topk: bool,
    vocab: usize,
}

/// Activation buffer addresses.
struct Bufs {
    hs: u64,
    xn: u64,
    hcd: u64,
    hcu: u64,
    mixed: u64,
    proj: u64,
    act: u64,
    yb: u64,
    gu: u64,
    ybuf: u64,
    route: u64,
    /// Every activation buffer (batched prefill).
    acts: Vec<Act>,
}

/// Where a token's n-gram PLE rows go: the decode buffers, or row j of their prefill or
/// verify copies.
#[derive(Clone, Copy)]
enum PleRow {
    Step,
    Prefill(usize),
    Verify(usize),
}

pub struct VkQ4 {
    // Graphs first: dropped before the buffers they use.
    decode: Option<Graph>,
    prefill: Option<Graph>,
    pf: Option<Prefill>,
    /// Speculative verify (set up on first use; before `vk`, as `dflash`).
    spec: Option<VkSpec>,
    /// DFlash draft model fed the captures.
    dflash: Option<Box<VkDflash>>,
    /// Several sequences (`enable_lanes`).
    lanes: Option<lanes::Lanes>,
    vk: Gpu,
    mem: Mem,
    hz: bool,
    d: Dims,
    ops: Vec<VkOp>,
    /// `mem.keep` index of their table (`build`).
    op_table: usize,
    labels: Vec<&'static str>,
    /// Huffman embedding (row decoded by a gather step into `ebuf`).
    embed_hz: Option<HgemvGpu>,
    ebuf: Buffer,
    /// [tok, pos, prompt end].
    state: Buffer,
    readback: Buffer,
    ids: Buffer,
    logits: Buffer,
    table: Buffer,
    /// `mem.keep` indices of the recurrent / cache state (zeroed by `reset`) and what they hold.
    state_bufs: Vec<(usize, Q4Part)>,
    /// n-gram PLE: host tables and the mapped row buffers the GEMVs read.
    ples: Vec<(qwen4::Ple, Buffer)>,
    ple_ctx: [u32; 2],
    eos: u32,
    hpn: usize,
    host_pos: usize,
    last: Option<u32>,
    pub experts_dev: usize,
    pub experts_host: usize,
    kvz: Option<VkKvz>,
    kv_host: bool,
    cache: Option<ExpertCache>,
    /// What `build` made the op table from (rebuilt by `enable_capture`).
    src: Option<(Net, Bufs)>,
    /// The decode body through lm_head and argmax with its dispatches (verify tables).
    verify_body: Vec<BodyOp>,
    spec_tried: bool,
    /// Layers whose mixer input a draft model reads, and the decode step's capture row.
    cap_ids: Vec<usize>,
    cap: Option<Buffer>,
}

impl VkQ4 {
    /// `expert_budget`: device bytes for routed experts (None: free device memory minus
    /// `reserve` and the rest of the model); with `expert_cache` the budget holds copies of the
    /// most used experts. `kv_host`: KV caches in host-visible memory; `kvz`: KVZ caches.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Config,
        hz: bool,
        kvz: bool,
        kv_host: bool,
        expert_cache: bool,
        ctx: usize,
        api: Api,
        device: Option<usize>,
        mut w: HashMap<String, RawTensor>,
        expert_budget: Option<usize>,
        reserve: usize,
    ) -> Result<Self> {
        let vk = Gpu::new(api, device)?;
        ensure!(vk.ops, "{}: the {} engine needs bufferDeviceAddress, scalarBlockLayout and 16-bit storage (Vulkan 1.2) / Metal 3", vk.name, vk.api.name());
        let c = cfg;
        let (h, ns) = (c.hidden_size, c.hc_count);
        let nsh = ns * h;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
        let (ne, topk, im, si) = (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.shared_expert_intermediate_size);
        let (ni, di, ratio) = (c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio);
        let lr = c.hc_lowrank;
        ensure!(hd == 256, "qwen4 vulkan: head_dim {hd} (the attention kernel needs 256)");
        ensure!(dk == 128 && dv == 128, "qwen4 vulkan: linear head dims must be 128");
        ensure!(di <= 256 && h <= 4096 && nv * dv <= 4096, "qwen4 vulkan: dims too large");
        ensure!(si == im, "qwen4 vulkan: shared expert size {si} != expert size {im}");
        ensure!(topk <= 16 && ne <= 1024, "qwen4 vulkan: at most 16 of 1024 experts");
        ensure!(c.ple_conv_kernel_size == 4 && c.linear_conv_kernel_dim == 4, "qwen4 vulkan: conv kernel 4 only");
        ensure!([h, nsh, lr, im, nh * hd, nv * dv].iter().all(|k| k % 8 == 0), "qwen4 vulkan: dims must be multiples of 8");
        let maxt = ctx.next_multiple_of(ratio);
        let (budget_g, eps) = (c.indexer_budget / ratio, c.rms_norm_eps as f32);
        let nw = vk.warps();
        let enc = Enc { hz, nw };
        let mut mem = Mem::default();
        let mut state_bufs = Vec::new();
        let p = "model.language_model";
        let kvb = kv_bytes(nkv, maxt, hd, kvz);
        let n_attn_layers = (0..c.num_hidden_layers).filter(|&l| c.is_attn(l)).count();
        let kv_bytes = n_attn_layers * (2 * kvb + di * maxt * 2);
        let dl_host = vk.unified;

        let expert_budget = match expert_budget {
            Some(b) => b,
            None => {
                let free = match vk.device_budget() {
                    Some((used, budget)) => budget.saturating_sub(used) as usize,
                    None => vk.memory().0 as usize,
                };
                let other: usize = w
                    .iter()
                    .filter(|(n, _)| !n.contains(".experts.") && !n.contains("ngram_embedding"))
                    .map(|(_, t)| t.shape.iter().product::<usize>() * 2)
                    .sum();
                free.saturating_sub(reserve + other + if kv_host { 0 } else { kv_bytes })
            }
        };

        let n_delta = 2 * nk * dk + 2 * nv * dv + 2 * nv;
        let n_attn = nh * 2 * hd + 2 * nkv * hd + ni * di + di;
        let n1 = (ne + 2 * si + 1).next_multiple_of(HZ_ROWS);
        let proj_n = n_delta.max(n_attn).max(n1).max(nsh + h).next_multiple_of(HZ_ROWS);
        let rd = 2 * c.inv_freq().len();
        let d = Dims {
            h,
            ns,
            lr,
            nh,
            nkv,
            hd,
            nk,
            nv,
            dk,
            dv,
            ne,
            topk,
            im,
            si,
            ni,
            di,
            ratio,
            budget_g,
            rd,
            maxt,
            eps,
            norm_topk: c.norm_topk_prob,
            vocab: c.vocab_size,
        };
        let mut acts = Vec::new();
        let mut z = |n: usize| -> Result<u64> {
            let a = mem.zeros(&vk, n)?.0;
            acts.push((a, n));
            Ok(a)
        };
        let mut b = Bufs {
            hs: z(nsh * 2)?,
            xn: z(nsh * 2)?,
            hcd: z((lr + ns).next_multiple_of(HZ_ROWS) * 2)?,
            hcu: z(nsh * 2)?,
            mixed: z(h * 2)?,
            proj: z(proj_n * 2)?,
            act: z((nv * dv).max(nh * hd) * 2)?,
            yb: z(h * 2)?,
            gu: z(topk * 2 * im * 2)?,
            ybuf: z((topk + 1) * h * 2)?,
            route: z(32 * 4)?,
            acts: Vec::new(),
        };
        b.acts = acts.iter().map(|&(addr, size)| Act { addr, size, host: false }).collect();
        // QSA scratch (prefill: consumed by the same token's QSA ops, token by token).
        let iscore = mem.zeros(&vk, maxt / ratio * 4)?.0;
        let isel = mem.zeros(&vk, budget_g.max(1) * 4)?.0;
        let table = rope_table(&vk, &c.inv_freq(), maxt)?;

        let bf = |t: RawTensor| t.bf16();
        let f32v = |t: RawTensor| t.f32();
        let hc = |mem: &mut Mem, w: &mut HashMap<String, RawTensor>, pre: &str, inject: bool| -> Result<Hc> {
            let norm = mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{pre}.hc_norm.weight"))?)?, nsh))?;
            let mut dn = bf(rm(w, &format!("{pre}.input_mix_weight_down.weight"))?)?;
            pad4(&mut dn, nsh);
            if inject {
                dn.extend(bf(rm(w, &format!("{pre}.block_inject_weight.weight"))?)?);
            }
            let n_down = (dn.len() / nsh).next_multiple_of(HZ_ROWS) as i32;
            let down = enc.mat(mem, &vk, dn, nsh, None)?;
            let up = enc.mat(mem, &vk, bf(rm(w, &format!("{pre}.input_mix_weight_up.weight"))?)?, lr, None)?;
            Ok(Hc { norm, down, n_down, up })
        };

        let mut expert_used = 0usize;
        let mut xls: Vec<XLayer> = Vec::new();
        let (mut experts_dev, mut experts_host) = (0usize, 0usize);
        let mut ples = Vec::new();
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let l = format!("{p}.layers.{i}");
            let ple = if c.ple_layer_ids.contains(&(i + 1)) {
                let host = qwen4::load_ple(&mut w, &format!("{l}.ple"))?;
                let k_emb = host.key_proj.shape[1];
                let mut kv = host.key_proj.data().to_vec();
                kv.extend_from_slice(host.value_proj.data());
                let n_kv = kv.len() / k_emb;
                let pl = PleL {
                    kv: enc.mat(&mut mem, &vk, kv, k_emb, None)?,
                    n_kv: n_kv as i32,
                    k_emb: k_emb as i32,
                    norm_key: mem.f32s(&vk, &w1p(&host.norm_key, nsh))?,
                    norm_query: mem.f32s(&vk, &w1p(&host.norm_query, nsh))?,
                    norm_conv: mem.f32s(&vk, &w1p(&host.norm_conv, nsh))?,
                    conv_w: mem.f32s(&vk, &host.conv_w)?,
                    ring: {
                        let (a, i) = mem.zeros(&vk, nsh * 16 * 4)?;
                        state_bufs.push((i, Q4Part::Full));
                        a
                    },
                };
                ples.push((host, vk.alloc_host(k_emb * 2, false)?));
                Some(pl)
            } else {
                None
            };
            let attn_hc = hc(&mut mem, &mut w, &format!("{l}.attn_hyper_connection"), true)?;
            let mlp_hc = hc(&mut mem, &mut w, &format!("{l}.mlp_hyper_connection"), true)?;
            let w = &mut w;
            let mixer = if c.is_attn(i) {
                let a = format!("{l}.self_attn");
                let mut v = Vec::new();
                for n in ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"] {
                    v.extend(bf(rm(w, &format!("{a}.{n}.weight"))?)?);
                }
                ensure!(v.len() == n_attn * h, "{a}: projection sizes");
                let mut st = |n: usize, host: bool, part| -> Result<u64> {
                    let (a, i) = if host { mem.zeros_host(&vk, n)? } else { mem.zeros(&vk, n)? };
                    state_bufs.push((i, part));
                    Ok(a)
                };
                let (kc, vc) = (st(kvb, kv_host, Q4Part::Kv)?, st(kvb, kv_host, Q4Part::Kv)?);
                let (icomp, itail) = (st(maxt / ratio * di * 2, kv_host, Q4Part::Index)?, st((ratio + 8) * di * 2, false, Q4Part::Tail)?);
                Mixer::Attn(Attn {
                    w_in: enc.mat(&mut mem, &vk, v, h, None)?,
                    n_in: n_attn.next_multiple_of(HZ_ROWS) as i32,
                    w_o: enc.mat(&mut mem, &vk, bf(rm(w, &format!("{a}.o_proj.weight"))?)?, nh * hd, None)?,
                    q_norm: mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{a}.q_norm.weight"))?)?, hd))?,
                    k_norm: mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{a}.k_norm.weight"))?)?, hd))?,
                    iq_norm: mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{a}.indexer.q_layernorm.weight"))?)?, di))?,
                    ik_norm: mem.f32s(&vk, &w1p(&f32v(rm(w, &format!("{a}.indexer.k_layernorm.weight"))?)?, di))?,
                    kc,
                    vc,
                    icomp,
                    itail,
                })
            } else {
                let a = format!("{l}.linear_attn");
                let mut v = Vec::new();
                for n in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"] {
                    v.extend(bf(rm(w, &format!("{a}.{n}.weight"))?)?);
                }
                ensure!(v.len() == n_delta * h, "{a}: projection sizes");
                let conv_dim = 2 * nk * dk + nv * dv;
                let (ring, ri) = mem.zeros(&vk, conv_dim * 4 * 4)?;
                let (state, si_) = mem.zeros(&vk, nv * dk * dv * 4)?;
                state_bufs.extend([(ri, Q4Part::Full), (si_, Q4Part::Full)]);
                let a_log = f32v(rm(w, &format!("{a}.A_log"))?)?;
                Mixer::Delta(Delta {
                    w_in: enc.mat(&mut mem, &vk, v, h, None)?,
                    n_in: n_delta.next_multiple_of(HZ_ROWS) as i32,
                    w_out: enc.mat(&mut mem, &vk, bf(rm(w, &format!("{a}.out_proj.weight"))?)?, nv * dv, None)?,
                    conv_w: mem.f32s(&vk, &f32v(rm(w, &format!("{a}.conv1d.weight"))?)?)?,
                    neg_a: mem.f32s(&vk, &a_log.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                    dt_bias: mem.f32s(&vk, &f32v(rm(w, &format!("{a}.dt_bias"))?)?)?,
                    norm_w: mem.f32s(&vk, &f32v(rm(w, &format!("{a}.norm.weight"))?)?)?,
                    ring,
                    state,
                })
            };
            // MoE: router + shared expert in one GEMV; the routed experts.
            let m = format!("{l}.mlp");
            let mut v = bf(rm(w, &format!("{m}.gate.weight"))?)?;
            for n in ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert_gate"] {
                v.extend(bf(rm(w, &format!("{m}.{n}.weight"))?)?);
            }
            let w1 = enc.mat(&mut mem, &vk, v, h, None)?;
            let gu_t = bf(rm(w, &format!("{m}.experts.gate_up_proj"))?)?;
            let dn_t = bf(rm(w, &format!("{m}.experts.down_proj"))?)?;
            ensure!(gu_t.len() == ne * 2 * im * h && dn_t.len() == ne * h * im, "{m}: expert sizes");
            let sh_dn = bf(rm(w, &format!("{m}.shared_expert.down_proj.weight"))?)?;
            let u_up = (2 * nw).div_ceil(topk).clamp(1, 2 * im / HZ_ROWS);
            let u_down = (2 * nw).div_ceil(topk + 1).clamp(1, h / HZ_ROWS);
            // The layer's experts in one buffer: device memory while the budget lasts.
            let (gate_up, down, bytes, host) = if hz {
                let enc_all = |t: &[u16], n: usize, k: usize, s: usize| -> Result<Vec<amafloat_core::hgemv::HgemvLayout>> {
                    t.par_chunks(n * k).map(|e| Enc::encode(e, n, k, s)).collect()
                };
                let lg = enc_all(&gu_t, 2 * im, h, u_up)?;
                let ld = enc_all(&dn_t, h, im, u_down)?;
                let all: Vec<(&amafloat_core::hgemv::HgemvLayout, usize)> = lg.iter().map(|l| (l, 2 * im)).chain(ld.iter().map(|l| (l, h))).collect();
                // [stream | lo] of every matrix, 256-byte aligned.
                let mut buf = Vec::new();
                let mut offs = Vec::new();
                for (l, _) in &all {
                    for part in [bytemuck::cast_slice::<u32, u8>(&l.stream), &l.lo[..]] {
                        buf.resize(buf.len().next_multiple_of(256), 0);
                        offs.push(buf.len() as u64);
                        buf.extend_from_slice(part);
                    }
                }
                let host = expert_cache || expert_used + buf.len() > expert_budget;
                let (base, src) = mem.put_i(&vk, &buf, host, dl_host)?;
                let mut recs = Vec::new();
                for (j, (l, n)) in all.iter().enumerate() {
                    recs.push(Enc::rec(&mut mem, &vk, l, base + offs[2 * j], base + offs[2 * j + 1], *n)?);
                }
                let (gt, gti) = mem.put_i(&vk, bytemuck::cast_slice(&recs[..ne]), false, false)?;
                let (dt, dti) = mem.put_i(&vk, bytemuck::cast_slice(&recs[ne..]), false, false)?;
                if expert_cache {
                    // Expert e: [stream | lo] of its gate_up (matrix e) and down (ne + e) layouts.
                    let parts = (0..ne)
                        .map(|e| {
                            [e, ne + e]
                                .iter()
                                .flat_map(|&j| [(offs[2 * j] as usize, all[j].0.stream.len() * 4), (offs[2 * j + 1] as usize, all[j].0.lo.len())])
                                .collect()
                        })
                        .collect();
                    xls.push(XLayer { src, base, tabs: [gti, dti], parts, recs: (0..ne).map(|e| [recs[e], recs[ne + e]]).collect() });
                }
                (gt, dt, buf.len(), host)
            } else {
                let (gb, db): (&[u8], &[u8]) = (bytemuck::cast_slice(&gu_t), bytemuck::cast_slice(&dn_t));
                let bytes = gb.len() + db.len();
                let host = expert_cache || expert_used + bytes > expert_budget;
                let mut buf = Vec::with_capacity(bytes);
                buf.extend_from_slice(gb);
                buf.extend_from_slice(db);
                let (base, src) = mem.put_i(&vk, &buf, host, dl_host)?;
                let (sg, sd) = (gb.len() / ne, db.len() / ne);
                let gp: Vec<u64> = (0..ne).map(|e| base + (e * sg) as u64).collect();
                let dp: Vec<u64> = (0..ne).map(|e| base + (gb.len() + e * sd) as u64).collect();
                let (gt, gti) = mem.put_i(&vk, bytemuck::cast_slice(&gp), false, false)?;
                let (dt, dti) = mem.put_i(&vk, bytemuck::cast_slice(&dp), false, false)?;
                if expert_cache {
                    let parts = (0..ne).map(|e| vec![(e * sg, sg), (gb.len() + e * sd, sd)]).collect();
                    let r1 = |p: u64| [p, 0, 0, 0, 0, 0];
                    xls.push(XLayer { src, base, tabs: [gti, dti], parts, recs: (0..ne).map(|e| [r1(gp[e]), r1(dp[e])]).collect() });
                }
                (gt, dt, bytes, host)
            };
            if host {
                experts_host += bytes;
            } else {
                expert_used += bytes;
                experts_dev += bytes;
            }
            let sh_down = enc.mat(&mut mem, &vk, sh_dn, im, Some(u_down))?;
            let moe = Moe { w1, n1: n1 as i32, gate_up, down, sh_down, u_up: u_up as i32, u_down: u_down as i32 };
            layers.push(Layer { ple, attn_hc, mixer, mlp_hc, moe });
        }
        let embed_t = bf(rm(&mut w, &format!("{p}.embed_tokens.weight"))?)?;
        let (embed, embed_hz) = if hz {
            let l = Enc::encode(&embed_t, c.vocab_size, h, enc.slices(c.vocab_size))?;
            let (g, _) = vk.upload_hgemv(&l)?;
            (0, Some(g))
        } else {
            (mem.u16s(&vk, &embed_t)?, None)
        };
        drop(embed_t);
        let lm_head = enc.mat(&mut mem, &vk, bf(rm(&mut w, "lm_head.weight")?)?, h, None)?;
        let mix = hc(&mut mem, &mut w, &format!("{p}.hyper_connection_mixer"), false)?;

        // Routing counters (host-visible: read after every token) and the expert slots.
        let (cache, counts) = if expert_cache {
            let (counts, ci) = mem.zeros_host(&vk, c.num_hidden_layers * ne * 4)?;
            let ec = ExpertCache::new(&vk, &mem.keep, hz, ne, xls, expert_budget, ci)?;
            experts_dev = ec.slot_bytes * ec.nslots;
            (Some(ec), counts)
        } else {
            (None, 0)
        };
        let kvz = if kvz { Some(VkKvz::new(&vk, n_attn_layers * nkv * 2 * hd / 8)?) } else { None };
        let ebuf = vk.alloc(h * 2)?;
        let state = vk.alloc(16)?;
        let readback = vk.alloc_host(16, false)?;
        let ids = vk.alloc(maxt * 4)?;
        let logits = vk.alloc(c.vocab_size * 4)?;
        let mut m = Self {
            decode: None,
            prefill: None,
            pf: None,
            hz,
            d,
            ops: Vec::new(),
            op_table: 0,
            labels: Vec::new(),
            embed_hz,
            ebuf,
            state,
            readback,
            ids,
            logits,
            table,
            state_bufs,
            ple_ctx: [c.eos(); 2],
            eos: c.eos(),
            hpn: c.heads_per_ngram,
            host_pos: 0,
            last: None,
            experts_dev,
            experts_host,
            kvz,
            cache,
            ples,
            mem,
            src: None,
            verify_body: Vec::new(),
            spec: None,
            spec_tried: false,
            cap_ids: Vec::new(),
            cap: None,
            dflash: None,
            lanes: None,
            kv_host,
            vk,
        };
        let net = Net { d, layers, mix, embed, lm_head, iscore, isel, counts, cap: Vec::new() };
        m.build(net, b)?;
        Ok(m)
    }

    fn build(&mut self, net: Net, b: Bufs) -> Result<()> {
        let d = &self.d;
        let (tok, pos, end) = (self.state.addr, self.state.addr + 4, self.state.addr + 8);
        let embed = if self.hz { self.ebuf.addr } else { net.embed };
        let emb: Vec<u64> = self.ples.iter().map(|(_, e)| e.addr).collect();
        let (mut ops, mut labels) = net.ops(&b, if self.hz { 0 } else { tok }, embed, pos, &emb, self.table.addr);
        if let Some(k) = &self.kvz {
            ops.iter_mut().filter(|o| matches!(o.ty, OP_QSA | OP_QSA_ATTN)).for_each(|o| o.p[7] = k.ctl.addr);
        }
        let q4 = if self.kvz.is_some() { "op_q4_kvz" } else { "op_q4" };
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_HCMIX,
            out_mode: OUT_LOGITS,
            n: d.vocab as i32,
            k: d.h as i32,
            i0: d.ns as i32,
            f1: 1.0 / d.ns as f32,
            w: net.lm_head,
            x: b.hcu,
            y: self.logits.addr,
            s: [b.xn, 0, 0, 0],
            ..Default::default()
        });
        labels.push("lm_head");
        ops.push(VkOp { ty: OP_ARGMAX, n: d.vocab as i32, x: self.logits.addr, p: [tok, pos, 0, 0, 0, 0, 0, 0], ..Default::default() });
        labels.push("argmax");
        ops.push(VkOp { ty: OP_FEED, p: [tok, pos, self.ids.addr, end, 0, 0, 0, 0], ..Default::default() });
        labels.push("feed");
        let table = self.vk.upload(&ops)?;
        self.vk.free_stage();
        let wgs = (self.vk.cores as usize * WG_PER_CORE).max(1);
        let hzm = |a: u64| self.hz && a != 0;
        let mut steps: Vec<(&'static str, [u32; 3], u32)> = Vec::new();
        for op in &ops {
            let st = match op.ty {
                OP_GEMV => {
                    let units = if hzm(op.w) { self.slices_of(op) } else { (op.n as usize).div_ceil(HZ_ROWS) };
                    (
                        if self.hz { "op_gemv_hz" } else { "op_gemv" },
                        [(op.k as u32 / 8).max(1), op.in_mode as u32, op.out_mode as u32],
                        units.div_ceil(8).clamp(1, wgs) as u32,
                    )
                }
                OP_MOE_UP | OP_MOE_DOWN => {
                    let (nm, xs) = if op.ty == OP_MOE_UP { (op.i1, op.k / 8) } else { (op.i1 + 1, (op.i1 + 1) * op.k / 8) };
                    let units = nm as usize * if self.hz { op.i4 as usize } else { op.n as usize / HZ_ROWS };
                    (if self.hz { "op_moe_hz" } else { "op_moe" }, [xs as u32, 0, 0], units.div_ceil(8).clamp(1, wgs) as u32)
                }
                OP_DELTA => ("op_delta", [1, 0, 0], (op.i0 * 4) as u32),
                OP_HCNORM | OP_PLE4 => (q4, [(2 * d.h).div_ceil(4) as u32, 0, 0], op.i1 as u32),
                OP_QSA => (q4, [(NT + d.ni * d.di).div_ceil(4) as u32, 0, 0], wgs.max(d.nkv + 1) as u32),
                OP_QSA_SEL => (q4, [1, 0, 0], 1),
                OP_QSA_ATTN => {
                    let tmax = d.budget_g * d.ratio + d.ratio;
                    (q4, [(512 + 2 * tmax.min(d.maxt)).div_ceil(4) as u32, 0, 0], op.i0 as u32)
                }
                OP_ARGMAX | OP_FEED => ("op_misc", [1, 0, 0], 1),
                t => bail!("op type {t}"),
            };
            steps.push(st);
        }
        let n = ops.len();
        let (lm, argmax, feed) = (n - 3, n - 2, n - 1);
        let mk = |sel: &mut dyn Iterator<Item = usize>| -> Vec<Step> {
            let mut v = Vec::new();
            if let Some(g) = &self.embed_hz {
                v.push(Step::Desc(self.vk.gather(g, &self.state, 1, &self.ebuf, None)));
            }
            for i in sel {
                let (kernel, spec, groups) = steps[i];
                v.push(Step::Op { kernel, spec, idx: i as i32, groups });
            }
            v.push(Step::Copy { src: &self.state, src_off: 0, dst: &self.readback, dst_off: 0, size: 16 });
            v
        };
        let dec = mk(&mut (0..lm).chain([lm, argmax]));
        let pre = mk(&mut (0..lm).chain([feed]));
        let decode = self.vk.record(table.addr, &dec)?;
        let prefill = self.vk.record(table.addr, &pre)?;
        self.verify_body =
            (0..lm).chain([lm, argmax]).map(|i| BodyOp { op: ops[i], kernel: steps[i].0, spec: steps[i].1, groups: steps[i].2, hz: false }).collect();
        self.pf = None;
        if std::env::var("AMAF_VK_PREFILL").map_or(true, |v| v != "0") {
            let body: Vec<BodyOp> = (0..lm)
                .map(|i| BodyOp { op: ops[i], kernel: steps[i].0, spec: steps[i].1, groups: steps[i].2, hz: ops[i].ty == OP_GEMV && hzm(ops[i].w) })
                .collect();
            let mut acts: Vec<Act> = b.acts.iter().map(|a| Act { addr: a.addr, size: a.size, host: false }).collect();
            acts.push(Act { addr: self.ebuf.addr, size: self.ebuf.size as usize, host: false });
            acts.extend(self.ples.iter().map(|(_, e)| Act { addr: e.addr, size: e.size as usize, host: true }));
            acts.extend(self.cap.iter().map(|c| Act { addr: c.addr, size: c.size as usize, host: false }));
            let ebuf = self.embed_hz.as_ref().map(|_| self.ebuf.addr);
            self.pf = Some(Prefill::new(body, acts, self.state.addr, ebuf, wgs as u32)?);
        }
        self.op_table = self.mem.keep.len();
        self.mem.keep.push(table);
        self.decode = Some(decode);
        self.prefill = Some(prefill);
        self.ops = ops;
        self.labels = labels;
        self.src = Some((net, b));
        Ok(())
    }

    /// Capture the mixer inputs of the layers `ids` for a draft model, in every graph. Call
    /// before the first token.
    pub fn enable_capture(&mut self, ids: &[usize]) -> Result<()> {
        ensure!(self.host_pos == 0, "enable_capture at position {}", self.host_pos);
        let (mut net, b) = self.src.take().context("enable_capture: no op table")?;
        if let Some(&m) = ids.iter().find(|&&i| i >= net.layers.len()) {
            bail!("capture layer {m}: the model has {} layers", net.layers.len());
        }
        let h = self.d.h;
        self.cap_ids = ids.to_vec();
        self.cap = (!ids.is_empty()).then(|| self.vk.alloc(ids.len() * h * 2)).transpose()?;
        let at = self.cap.as_ref().map_or(0, |c| c.addr);
        net.cap = ids.iter().enumerate().map(|(j, &i)| (i, at + (j * h * 2) as u64)).collect();
        self.spec = None;
        self.spec_tried = false;
        self.build(net, b)
    }

    /// Load the DFlash drafter (`w`: its tensors; `embed`, `head`: this model's BF16 input
    /// embedding and lm_head), fed from the next token on (`enable_capture` first).
    pub fn attach_dflash(&mut self, cfg: DflashConfig, w: &HashMap<String, RawTensor>, embed: &[u16], head: &[u16]) -> Result<()> {
        ensure!(self.cap_ids == cfg.target_layer_ids, "the captured layers are not the draft model's");
        ensure!(self.host_pos == 0, "attach_dflash at position {}", self.host_pos);
        let max_ctx = self.d.maxt + cfg.block;
        let layers = self.src.as_ref().map_or(0, |s| s.0.layers.len());
        let d = VkDflash::new(&self.vk, cfg, w, embed, head, max_ctx)?;
        d.check_target(self.d.h, self.d.vocab, layers)?;
        self.dflash = Some(Box::new(d));
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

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

    /// Draft tokens after `prev` from the DFlash drafter (empty without one in step).
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        let pos = self.host_pos;
        self.dflash.as_mut().map_or(Ok(Vec::new()), |d| d.drafts(&self.vk, prev, pos))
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
        ensure!(self.kvz.is_none(), "not with --kvz");
        VkSpec::new(&self.vk, &self.verify_body, &self.token_acts()?, self.state.addr, self.embed_rows(), &self.mem.keep)
    }

    /// The Huffman embedding and the buffer its row is decoded into.
    fn embed_rows(&self) -> Option<(&HgemvGpu, u64)> {
        self.embed_hz.as_ref().map(|g| (g, self.ebuf.addr))
    }

    /// The activation buffers a pass over several tokens holds a copy of per token.
    fn token_acts(&self) -> Result<Vec<Act>> {
        let (_, b) = self.src.as_ref().context("no op table")?;
        let mut acts: Vec<Act> = b.acts.iter().map(|a| Act { addr: a.addr, size: a.size, host: false }).collect();
        let dev = |x: &Buffer| Act { addr: x.addr, size: x.size as usize, host: false };
        acts.extend([dev(&self.ebuf), dev(&self.logits)]);
        acts.extend(self.ples.iter().map(|(_, e)| Act { addr: e.addr, size: e.size as usize, host: true }));
        acts.extend(self.cap.iter().map(dev));
        Ok(acts)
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
        ensure!(p0 + SPEC_T <= self.d.maxt, "context full ({} positions)", self.d.maxt);
        let mut ids = vec![prev];
        ids.extend(drafts.iter().take(SPEC_T - 1));
        ids.resize(SPEC_T, *ids.last().unwrap());
        // n-gram rows of every token, each after the ones before it.
        let ctx = self.ple_ctx;
        for (i, &t) in ids.iter().enumerate() {
            self.write_ple_at(t, PleRow::Verify(i))?;
        }
        let sp = self.spec.as_ref().unwrap();
        let y = sp.run(&self.vk, &ids, p0)?;
        let out = accept(&ids, drafts.len(), &y, choose, |i| sp.read(&self.vk, self.logits.addr, i, self.d.vocab))?;
        let a = out.len();
        sp.restore(&self.vk, a, &self.mem.keep)?;
        self.ple_ctx = ids[..a].iter().fold(ctx, |c, &t| [c[1], t]);
        self.host_pos = p0 + a;
        self.df_append(Rows::Verify, a, p0)?;
        self.vk.write_at(&self.state, 0, &[out[a - 1], self.host_pos as u32])?;
        self.last = Some(out[a - 1]);
        self.after_token()?;
        Ok(out)
    }

    /// Huffman slices of a GEMV's matrix (from its descriptor's `sn`).
    fn slices_of(&self, op: &VkOp) -> usize {
        amafloat_gpu::suggest_slices(op.n as usize, self.vk.warps(), 16)
    }

    fn read_state(&self) -> (u32, usize) {
        let s: &[u32] = bytemuck::cast_slice(&self.readback.host().unwrap()[..16]);
        (s[0], s[1] as usize)
    }

    /// The n-gram PLE rows of token `t` (after `ple_ctx`) into the mapped row buffers (or,
    /// `slot` = Some(j), into row j of their prefill copies).
    fn write_ple_at(&mut self, t: u32, to: PleRow) -> Result<()> {
        for (p, emb) in &mut self.ples {
            let rows = ple_rows(p, &p.ids(self.ple_ctx, t, self.eos, self.hpn))?;
            let at = |j: usize| j * row_stride(emb.size as usize);
            let (dst, off) = match to {
                PleRow::Prefill(j) => (self.pf.as_mut().and_then(|pf| pf.rows(emb.addr)).context("prefill PLE rows")?, at(j)),
                PleRow::Verify(j) => (self.spec.as_mut().and_then(|s| s.rows_mut(emb.addr)).context("verify PLE rows")?, at(j)),
                PleRow::Step => (emb, 0),
            };
            dst.host_mut().context("PLE rows not mapped")?[off..off + rows.len() * 2].copy_from_slice(bytemuck::cast_slice(&rows));
        }
        self.ple_ctx = [self.ple_ctx[1], t];
        Ok(())
    }

    fn write_ple(&mut self, t: u32) -> Result<()> {
        self.write_ple_at(t, PleRow::Step)
    }

    /// Feed prompt tokens; returns the greedy next token.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty feed");
        let p0 = self.host_pos;
        ensure!(p0 + ids.len() <= self.d.maxt, "context full ({} positions)", self.d.maxt);
        let mut i = 0;
        if self.pf.is_some() {
            // All but the last token in batched chunks, the last on the decode path.
            let n = ids.len();
            while i + 1 < n {
                let Some(c) = self.pf.as_mut().unwrap().prepare(&self.vk, n - 1 - i) else {
                    self.pf = None;
                    break;
                };
                for (j, &t) in ids[i..i + c].iter().enumerate() {
                    self.write_ple_at(t, PleRow::Prefill(j))?;
                }
                if let Some(k) = self.kvz.as_mut() {
                    k.reserve(&self.vk, c)?;
                }
                self.pf.as_mut().unwrap().run(&self.vk, &ids[i..i + c], p0 + i, self.embed_hz.as_ref())?;
                self.after_token()?;
                self.df_append(Rows::Prefill, c, p0 + i)?;
                i += c;
            }
            if self.pf.is_some() {
                self.vk.write_at(&self.state, 0, &[ids[n - 1], (p0 + n - 1) as u32, (p0 + n) as u32])?;
                self.write_ple(ids[n - 1])?;
                self.before_token()?;
                self.vk.submit(&[(self.decode.as_ref().unwrap(), 1)])?;
                self.after_token()?;
                self.df_append(Rows::Step, 1, p0 + n - 1)?;
            } else {
                self.feed_tokens(&ids[i..], p0 + i)?;
            }
        } else {
            self.feed_tokens(ids, p0)?;
        }
        let (tok, pos) = self.read_state();
        ensure!(pos == p0 + ids.len(), "position {pos} after the prompt, expected {}", p0 + ids.len());
        self.host_pos = pos;
        self.last = Some(tok);
        Ok(tok)
    }

    /// A token per submission (the decode body with `FEED`).
    fn feed_tokens(&mut self, ids: &[u32], p0: usize) -> Result<()> {
        self.vk.write_at(&self.ids, p0 * 4, ids)?;
        self.vk.write_at(&self.state, 0, &[ids[0], p0 as u32, (p0 + ids.len()) as u32])?;
        for (i, &t) in ids.iter().enumerate() {
            self.write_ple(t)?;
            self.before_token()?;
            let g = if i + 1 < ids.len() { self.prefill.as_ref() } else { self.decode.as_ref() };
            self.vk.submit(&[(g.unwrap(), 1)])?;
            self.after_token()?;
            self.df_append(Rows::Step, 1, p0 + i)?;
        }
        Ok(())
    }

    /// Decode one token (the last one generated); returns the next.
    pub fn step(&mut self) -> Result<u32> {
        ensure!(self.host_pos < self.d.maxt, "context full ({} positions)", self.d.maxt);
        let t = self.last.context("step before feed")?;
        self.write_ple(t)?;
        self.before_token()?;
        self.vk.submit(&[(self.decode.as_ref().unwrap(), 1)])?;
        self.after_token()?;
        let (tok, pos) = self.read_state();
        self.host_pos = pos;
        self.last = Some(tok);
        self.df_append(Rows::Step, 1, pos - 1)?;
        Ok(tok)
    }

    /// KVZ: room in the overflow pool for one token.
    fn before_token(&mut self) -> Result<()> {
        match self.kvz.as_mut() {
            Some(k) => k.reserve(&self.vk, 1),
            None => Ok(()),
        }
    }

    /// Expert cache: swap in the experts used most of late.
    fn after_token(&mut self) -> Result<()> {
        match self.cache.as_mut() {
            Some(c) => c.update(&self.vk, &self.mem.keep),
            None => Ok(()),
        }
    }

    /// KVZ: bytes of rows stored raw in the overflow pool so far (None without --kvz).
    pub fn kvz_overflow_bytes(&self) -> Result<Option<usize>> {
        self.kvz.as_ref().map(|k| k.overflow_bytes(&self.vk)).transpose()
    }

    /// Expert cache: (slots, copies made so far, selections served from device memory, selections).
    pub fn cache_stats(&self) -> Option<(usize, u64, u64, u64)> {
        self.cache.as_ref().map(|c| (c.nslots, c.swaps, c.hits, c.reads))
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        self.vk.read(&self.logits, self.d.vocab)
    }

    fn kv_layout(&self) -> Layout {
        Layout { heads: self.d.nkv, ctx: self.d.maxt, hd: self.d.hd }
    }

    /// The state after the tokens fed so far (as fast_q4.rs `save`).
    pub fn save(&mut self) -> Result<Snapshot> {
        let (l, p, di) = (self.kv_layout(), self.host_pos, self.d.di);
        let pool = self.kvz.as_ref().map(|k| k.rows(&self.vk)).transpose()?;
        let (mut kv, mut state) = (Vec::new(), Vec::new());
        for &(i, part) in &self.state_bufs {
            let b = &self.mem.keep[i];
            match part {
                Q4Part::Kv => kv.push(save_kv(&self.vk, b, l, p, pool.as_deref())?),
                Q4Part::Index => state.push(StateBuf::Bf16(self.vk.read(b, p / self.d.ratio * di)?)),
                Q4Part::Tail => state.push(StateBuf::Bf16(self.vk.read(b, (self.d.ratio + 8) * di)?)),
                Q4Part::Full => state.push(StateBuf::pack(self.vk.read(b, b.size as usize / 4)?)),
            }
        }
        let mut s = Snapshot::new(p, kv, state);
        s.tokens = self.ple_ctx.to_vec();
        Ok(s)
    }

    /// Load a state saved by `save` on this model.
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let (l, r) = (self.kv_layout(), s.reader());
        let n = self.state_bufs.iter().filter(|b| b.1 == Q4Part::Kv).count();
        ensure!(r.len() == (n, self.state_bufs.len() - n) && s.pos <= l.ctx, "snapshot of another model");
        let ple_ctx = r.tokens().try_into().context("snapshot of another model")?;
        // KVZ: the other lanes' overflow rows stay, this one's are appended.
        self.host_pos = 0;
        let mut pool = match (&self.kvz, &self.lanes) {
            (Some(_), Some(_)) => Some(self.kvz_compact()?),
            (k, _) => k.is_some().then(Vec::new),
        };
        let (mut kv, mut state) = (0, 0);
        for &(i, part) in &self.state_bufs {
            let b = &self.mem.keep[i];
            if part == Q4Part::Kv {
                restore_kv(&self.vk, b, l, s.pos, &r.kv(kv)?, pool.as_mut())?;
                kv += 1;
                continue;
            }
            if part == Q4Part::Full {
                self.vk.write_at(b, 0, &r.state(state)?)?;
            } else {
                self.vk.write_at(b, 0, &r.state_bf16(state)?)?;
            }
            state += 1;
        }
        if let (Some(k), Some(rows)) = (self.kvz.as_mut(), &pool) {
            k.replace(&self.vk, rows)?;
        }
        let t = self.vk.read::<u32>(&self.state, 1)?;
        self.vk.write_at(&self.state, 0, &[t[0], s.pos as u32])?;
        self.ple_ctx = ple_ctx;
        self.host_pos = s.pos;
        self.last = None;
        // The snapshot has no draft context: no drafts until the next reset.
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(0);
        }
        Ok(())
    }

    /// Clear the caches and recurrent state.
    pub fn reset(&mut self) -> Result<()> {
        for &(i, _) in &self.state_bufs {
            self.vk.fill_zero(&self.mem.keep[i])?;
        }
        self.vk.write_at(&self.state, 0, &[0u32, 0, 0, 0])?;
        self.host_pos = 0;
        let others = self.lanes.as_ref().is_some_and(|l| l.others_hold());
        if let Some(k) = self.kvz.as_mut() {
            if !others {
                k.reset(&self.vk)?;
            } else if k.stale(&self.vk)? {
                self.kvz_compact()?;
            }
        }
        self.ple_ctx = [self.eos; 2];
        self.last = None;
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(0);
        }
        Ok(())
    }

    pub fn context(&self) -> usize {
        self.d.maxt
    }

    pub fn device_name(&self) -> &str {
        &self.vk.name
    }

    pub fn graph_info(&self) -> (usize, usize) {
        (self.ops.len(), self.ops.len() - 1 + self.embed_hz.is_some() as usize)
    }

    /// (device bytes, host-visible bytes) of weights, caches and buffers.
    pub fn mem_bytes(&self) -> (usize, usize) {
        (self.mem.dev, self.mem.host)
    }

    pub fn labels(&self) -> &[&'static str] {
        &self.labels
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

/// The n-gram embedding rows `ids` of `p`, one after another.
fn ple_rows(p: &qwen4::Ple, ids: &[usize]) -> Result<Vec<u16>> {
    Ok(ids.par_iter().map(|&r| p.row(r).map(|v| v.into_owned())).collect::<Result<Vec<_>>>()?.concat())
}

/// The weights and shared state the op table points at.
struct Net {
    d: Dims,
    layers: Vec<Layer>,
    mix: Hc,
    embed: u64,
    lm_head: u64,
    iscore: u64,
    isel: u64,
    /// Routing counters u32 [layers][E] (expert cache; 0: none).
    counts: u64,
    /// (layer, address): where that layer's mixer input is also stored, for a draft model.
    cap: Vec<(usize, u64)>,
}

impl Net {
    /// The op table of a token up to the final mixer (fast_q4.rs Net::ops). `tok`: address of
    /// the token id for the embedding row (0: row 0 of `embed`, the decoded Huffman row).
    fn ops(&self, b: &Bufs, tok: u64, embed: u64, pos: u64, emb: &[u64], rope: u64) -> (Vec<VkOp>, Vec<&'static str>) {
        let d = &self.d;
        let nsh = d.ns * d.h;
        let (hi, nsi, inv_n, eps) = (d.h as i32, d.ns as i32, 1.0 / d.ns as f32, d.eps);
        let (ne, si, topk) = (d.ne, d.si, d.topk);
        let mut ops: Vec<VkOp> = Vec::new();
        let first_norm = |l: &Layer| l.ple.as_ref().map_or(l.attn_hc.norm, |p| p.norm_query);
        let hc_ops = |ops: &mut Vec<VkOp>, hc: &Hc| {
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_PLAIN,
                out_mode: OUT_BF16,
                n: hc.n_down,
                k: nsh as i32,
                w: hc.down,
                x: b.xn,
                y: b.hcd,
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_GEMV,
                in_mode: IN_HCUP,
                out_mode: OUT_BF16,
                n: nsh as i32,
                k: d.lr as i32,
                f1: inv_n,
                w: hc.up,
                x: b.hcd,
                y: b.hcu,
                ..Default::default()
            });
        };
        let hcmix = |n: i32, w: u64, y: u64, store: u64| VkOp {
            ty: OP_GEMV,
            in_mode: IN_HCMIX,
            out_mode: OUT_BF16,
            n,
            k: hi,
            i0: nsi,
            f1: inv_n,
            w,
            x: b.hcu,
            y,
            s: [b.xn, store, 0, 0],
            ..Default::default()
        };
        let inj = b.hcd + 2 * d.lr as u64;
        let capture = |i: usize| self.cap.iter().find(|c| c.0 == i).map_or(0, |c| c.1);
        ops.push(VkOp {
            ty: OP_HCNORM,
            i0: hi,
            i1: nsi,
            i2: 0,
            f0: eps,
            f1: inv_n,
            x: embed,
            y: b.xn,
            p: [tok, b.hs, first_norm(&self.layers[0]), 0, 0, 0, 0, 0],
            ..Default::default()
        });
        // QSA: B and the rotary dims in s3.
        let qs3 = d.budget_g as u64 | (d.rd as u64) << 32;
        let qsa = |ty: i32, y: u64, p: [u64; 8], s: [u64; 3], f1: f32| VkOp {
            ty,
            i0: d.nh as i32,
            i1: d.nkv as i32,
            i2: d.hd as i32,
            i3: d.ni as i32,
            i4: d.di as i32,
            n: d.maxt as i32,
            k: d.ratio as i32,
            f0: eps,
            f1,
            x: b.proj,
            y,
            p,
            s: [s[0], s[1], s[2], qs3],
            ..Default::default()
        };
        let mut labels: Vec<&'static str> = vec!["embed"];
        let mut pi = 0;
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(pl) = &l.ple {
                let e = emb[pi];
                pi += 1;
                ops.push(VkOp {
                    ty: OP_GEMV,
                    in_mode: IN_PLAIN,
                    out_mode: OUT_BF16,
                    n: (pl.n_kv as usize).next_multiple_of(HZ_ROWS) as i32,
                    k: pl.k_emb,
                    w: pl.kv,
                    x: e,
                    y: b.proj,
                    ..Default::default()
                });
                ops.push(VkOp {
                    ty: OP_PLE4,
                    i0: hi,
                    i1: nsi,
                    f0: eps,
                    x: b.proj,
                    y: b.xn,
                    p: [b.xn, b.hs, pl.norm_key, pl.norm_conv, pl.conv_w, pl.ring, pos, 0],
                    s: [l.attn_hc.norm, 0, 0, 0],
                    ..Default::default()
                });
                labels.extend(["ple.proj", "ple.mix"]);
            }
            hc_ops(&mut ops, &l.attn_hc);
            labels.extend(["hc.down", "hc.up"]);
            match &l.mixer {
                Mixer::Delta(dl) => {
                    ops.push(hcmix(dl.n_in, dl.w_in, b.proj, capture(i)));
                    ops.push(VkOp {
                        ty: OP_DELTA,
                        i0: d.nv as i32,
                        i1: d.nk as i32,
                        x: b.proj,
                        y: b.act,
                        w: dl.state,
                        p: [dl.ring, dl.conv_w, dl.neg_a, dl.dt_bias, pos, 0, 0, 0],
                        ..Default::default()
                    });
                    let zp = b.proj + 2 * (2 * d.nk * d.dk + d.nv * d.dv) as u64;
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_GATED,
                        out_mode: OUT_BF16,
                        n: hi,
                        k: (d.nv * d.dv) as i32,
                        i3: 1,
                        f0: eps,
                        w: dl.w_out,
                        x: b.act,
                        y: b.yb,
                        p: [zp, dl.norm_w, 0, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    labels.extend(["delta.in_proj", "delta", "delta.out_proj"]);
                }
                Mixer::Attn(at) => {
                    ops.push(hcmix(at.n_in, at.w_in, b.proj, capture(i)));
                    ops.push(qsa(OP_QSA, 0, [at.k_norm, rope, pos, at.kc, at.vc, at.icomp, at.itail, 0], [at.iq_norm, at.ik_norm, self.iscore], 0.0));
                    ops.push(qsa(OP_QSA_SEL, 0, [0, 0, pos, 0, 0, self.isel, 0, 0], [0, 0, self.iscore], 0.0));
                    ops.push(qsa(OP_QSA_ATTN, b.act, [at.q_norm, rope, pos, at.kc, at.vc, self.isel, 0, 0], [0; 3], 1.0 / (d.hd as f32).sqrt()));
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        in_mode: IN_PLAIN,
                        out_mode: OUT_BF16,
                        n: hi,
                        k: (d.nh * d.hd) as i32,
                        w: at.w_o,
                        x: b.act,
                        y: b.yb,
                        ..Default::default()
                    });
                    labels.extend(["attn.in_proj", "qsa.index", "qsa.select", "qsa.attn", "attn.o_proj"]);
                }
            }
            ops.push(VkOp {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 1,
                f0: eps,
                f1: inv_n,
                x: b.yb,
                y: b.xn,
                p: [0, b.hs, l.mlp_hc.norm, 0, 0, inj, 0, 0],
                ..Default::default()
            });
            hc_ops(&mut ops, &l.mlp_hc);
            labels.extend(["hc.inject", "hc.down", "hc.up"]);
            let m = &l.moe;
            ops.push(hcmix(m.n1, m.w1, b.proj, b.mixed));
            ops.push(VkOp {
                ty: OP_MOE_UP,
                n: 2 * d.im as i32,
                k: hi,
                i0: ne as i32,
                i1: topk as i32,
                i3: d.norm_topk as i32,
                i4: m.u_up,
                w: m.gate_up,
                x: b.mixed,
                y: b.gu,
                p: [b.proj, b.route, if self.counts != 0 { self.counts + (i * ne * 4) as u64 } else { 0 }, 0, 0, 0, 0, 0],
                ..Default::default()
            });
            ops.push(VkOp {
                ty: OP_MOE_DOWN,
                n: hi,
                k: d.im as i32,
                i1: topk as i32,
                i4: m.u_down,
                w: m.down,
                x: b.gu,
                y: b.ybuf,
                p: [b.proj + 2 * ne as u64, b.route, 0, 0, 0, 0, 0, 0],
                s: [m.sh_down, 0, 0, 0],
                ..Default::default()
            });
            let next = self.layers.get(i + 1).map_or(self.mix.norm, first_norm);
            ops.push(VkOp {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 2,
                i3: topk as i32,
                f0: eps,
                f1: inv_n,
                x: b.ybuf,
                y: b.xn,
                p: [0, b.hs, next, b.route, b.proj + 2 * (ne + 2 * si) as u64, inj, 0, 0],
                ..Default::default()
            });
            labels.extend(["moe.router", "moe.up", "moe.down", "moe.inject"]);
        }
        let mix = &self.mix;
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_PLAIN,
            out_mode: OUT_BF16,
            n: mix.n_down,
            k: nsh as i32,
            w: mix.down,
            x: b.xn,
            y: b.hcd,
            ..Default::default()
        });
        ops.push(VkOp {
            ty: OP_GEMV,
            in_mode: IN_HCUP,
            out_mode: OUT_BF16,
            n: nsh as i32,
            k: d.lr as i32,
            f1: inv_n,
            w: mix.up,
            x: b.hcd,
            y: b.hcu,
            ..Default::default()
        });
        labels.extend(["mixer.down", "mixer.up"]);
        (ops, labels)
    }
}

/// One MoE layer's routed experts in host-visible memory (expert cache).
struct XLayer {
    /// `Mem::keep` index of the layer's expert buffer, and its address.
    src: usize,
    base: u64,
    /// `Mem::keep` indices of the gate_up / down expert tables.
    tabs: [usize; 2],
    /// Per expert: its parts (offset in the buffer, bytes): BF16 [gate_up, down], Huffman
    /// [gate_up stream, lo, down stream, lo].
    parts: Vec<Vec<(usize, usize)>>,
    /// Per expert: its gate_up / down table records (BF16: the pointer in [0]).
    recs: Vec<[[u64; 6]; 2]>,
}

/// Expert cache (`--expert-cache`, fast_q4.rs `ExpertCache` without the side stream): device
/// slots holding copies of the experts used most of late (score = selection counts decayed
/// per token). After each token the host reads the routing counters, points evicted experts
/// back at host memory and copies the new ones in (between submissions: the GPU is idle).
/// Results do not depend on the placement.
struct ExpertCache {
    hz: bool,
    ne: usize,
    layers: Vec<XLayer>,
    slots: Buffer,
    slot_bytes: usize,
    nslots: usize,
    /// `Mem::keep` index of the counters u32 [layers][E].
    counts: usize,
    prev: Vec<u32>,
    /// Slot of each (layer, expert).
    slot: Vec<Option<u32>>,
    score: Vec<f32>,
    decay: f32,
    margin: f32,
    max_swaps: usize,
    swaps: u64,
    hits: u64,
    reads: u64,
}

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

impl ExpertCache {
    fn new(vk: &Gpu, keep: &[Buffer], hz: bool, ne: usize, layers: Vec<XLayer>, budget: usize, counts: usize) -> Result<Self> {
        let slot_size = |p: &[(usize, usize)]| p.iter().fold(0usize, |o, x| o.next_multiple_of(256) + x.1);
        let slot_bytes = layers.iter().flat_map(|l| l.parts.iter().map(|p| slot_size(p))).max().unwrap_or(0).next_multiple_of(256).max(256);
        let nslots = (budget / slot_bytes).min(layers.len() * ne);
        let slots = vk.alloc((nslots * slot_bytes).max(256))?;
        let n = layers.len() * ne;
        let mut c = Self {
            hz,
            ne,
            prev: vec![0; n],
            slot: vec![None; n],
            score: vec![0.0; n],
            layers,
            slots,
            slot_bytes,
            nslots,
            counts,
            decay: env_or("AMAF_EC_DECAY", 0.95),
            margin: env_or("AMAF_EC_MARGIN", 0.5),
            max_swaps: env_or("AMAF_EC_SWAPS", 32),
            swaps: 0,
            hits: 0,
            reads: 0,
        };
        // Start with the same number of experts in every layer.
        let nl = c.layers.len();
        let moves: Vec<(usize, Option<u32>)> = (0..nslots).map(|s| ((s % nl) * ne + s / nl, Some(s as u32))).collect();
        c.apply(vk, keep, &moves)?;
        c.swaps = 0;
        Ok(c)
    }

    /// Copy experts into slots (`Some`) and point the tables at their new place (`None`: host).
    fn apply(&mut self, vk: &Gpu, keep: &[Buffer], moves: &[(usize, Option<u32>)]) -> Result<()> {
        let mut copies = Vec::new();
        let mut recs: Vec<(usize, usize, [u64; 6])> = Vec::new();
        for &(i, s) in moves {
            let (l, e) = (&self.layers[i / self.ne], i % self.ne);
            // Part addresses at the new place.
            let mut at = Vec::new();
            let mut o = 0usize;
            for &(off, len) in &l.parts[e] {
                match s {
                    Some(s) => {
                        o = o.next_multiple_of(256);
                        let dst = s as usize * self.slot_bytes + o;
                        copies.push((&keep[l.src], off, &self.slots, dst, len));
                        at.push(self.slots.addr + dst as u64);
                        o += len;
                    }
                    None => at.push(l.base + off as u64),
                }
            }
            for (t, mut r) in l.recs[e].into_iter().enumerate() {
                if self.hz {
                    (r[0], r[2]) = (at[2 * t], at[2 * t + 1]);
                } else {
                    r[0] = at[t];
                }
                recs.push((l.tabs[t], e, r));
            }
            self.slot[i] = s;
            self.swaps += s.is_some() as u64;
        }
        vk.copy_many(&copies)?;
        let rl = if self.hz { 6 } else { 1 };
        let writes: Vec<(&Buffer, usize, &[u8])> = recs.iter().map(|(b, e, r)| (&keep[*b], e * rl * 8, bytemuck::cast_slice(&r[..rl]))).collect();
        vk.write_many(&writes)
    }

    /// After a token: decay the scores, add the selections, swap the most used experts outside
    /// the slots for the least used inside (up to max_swaps, each by more than margin).
    fn update(&mut self, vk: &Gpu, keep: &[Buffer]) -> Result<()> {
        let now: Vec<u32> = bytemuck::pod_collect_to_vec(&keep[self.counts].host().context("counters not mapped")?[..self.prev.len() * 4]);
        for (i, (&n, p)) in now.iter().zip(self.prev.iter_mut()).enumerate() {
            let u = n.wrapping_sub(*p);
            *p = n;
            self.score[i] = self.score[i] * self.decay + u as f32;
            self.reads += u as u64;
            if self.slot[i].is_some() {
                self.hits += u as u64;
            }
        }
        let sc = &self.score;
        let mut cand: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_none() && sc[i] > 0.0).collect();
        let mut vict: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_some()).collect();
        let k = self.max_swaps.min(cand.len()).min(vict.len());
        if k == 0 {
            return Ok(());
        }
        cand.select_nth_unstable_by(k - 1, |a, b| sc[*b].total_cmp(&sc[*a]));
        cand.truncate(k);
        cand.sort_by(|a, b| sc[*b].total_cmp(&sc[*a]));
        vict.select_nth_unstable_by(k - 1, |a, b| sc[*a].total_cmp(&sc[*b]));
        vict.truncate(k);
        vict.sort_by(|a, b| sc[*a].total_cmp(&sc[*b]));
        let mut moves = Vec::new();
        for (&c, &v) in cand.iter().zip(&vict) {
            if sc[c] <= sc[v] + self.margin {
                break;
            }
            moves.extend([(v, None), (c, self.slot[v])]);
        }
        if moves.is_empty() {
            return Ok(());
        }
        self.apply(vk, keep, &moves)
    }
}
