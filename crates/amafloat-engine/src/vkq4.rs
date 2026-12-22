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

mod experts;
mod lanes;
mod load;
mod net;
use experts::*;
use net::*;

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
use crate::vkdflash::{DflashConfig, VkDflash, VkEmbed, VkHead};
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
    /// `AMAF_VK_PROFILE=1`: host time reading PLE rows, printed on drop.
    ple_time: Option<PleTime>,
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

    /// Load the DFlash drafter (`w`: its tensors), fed from the next token on (`enable_capture`
    /// first). It reads this model's embedding and lm_head.
    pub fn attach_dflash(&mut self, cfg: DflashConfig, w: &HashMap<String, RawTensor>) -> Result<()> {
        ensure!(self.cap_ids == cfg.target_layer_ids, "the captured layers are not the draft model's");
        ensure!(self.host_pos == 0, "attach_dflash at position {}", self.host_pos);
        let max_ctx = self.d.maxt + cfg.block;
        let net = &self.src.as_ref().context("no model")?.0;
        cfg.check_target(self.d.h, self.d.vocab, net.layers.len())?;
        let head = self.verify_body.iter().find(|b| b.op.ty == OP_GEMV && b.op.out_mode == OUT_LOGITS).context("no lm_head op")?;
        let (embed, head) = match &self.embed_hz {
            Some(g) => (VkEmbed::Hz(g), VkHead::Hz(head)),
            None => (VkEmbed::Bf16 { w: net.embed, k: self.d.h }, VkHead::Bf16(head.op.w)),
        };
        let d = VkDflash::sharing(&self.vk, cfg, w, embed, head, max_ctx, SPEC_T - 1)?;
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
        let t0 = std::time::Instant::now();
        // All layers' rows at once: each is a read from the (usually larger than RAM) table.
        let tables: Vec<&qwen4::Ple> = self.ples.iter().map(|(p, _)| p).collect();
        let (ctx, eos, hpn) = (self.ple_ctx, self.eos, self.hpn);
        let layers: Vec<Vec<u16>> = tables
            .par_iter()
            .map(|p| {
                let mut rows = vec![0u16; p.key_proj.shape[1]];
                p.fill_rows(ctx, t, eos, hpn, &mut rows)?;
                Ok(rows)
            })
            .collect::<Result<_>>()?;
        for ((_, emb), rows) in self.ples.iter_mut().zip(layers) {
            let at = |j: usize| j * row_stride(emb.size as usize);
            let (dst, off) = match to {
                PleRow::Prefill(j) => (self.pf.as_mut().and_then(|pf| pf.rows(emb.addr)).context("prefill PLE rows")?, at(j)),
                PleRow::Verify(j) => (self.spec.as_mut().and_then(|s| s.rows_mut(emb.addr)).context("verify PLE rows")?, at(j)),
                PleRow::Step => (emb, 0),
            };
            dst.host_mut().context("PLE rows not mapped")?[off..off + rows.len() * 2].copy_from_slice(bytemuck::cast_slice(&rows));
        }
        self.ple_ctx = [self.ple_ctx[1], t];
        if let Some(h) = &mut self.ple_time {
            h.secs += t0.elapsed().as_secs_f64();
            h.tokens += 1;
        }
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

/// Host time spent reading PLE rows (part of the gap between submissions).
#[derive(Default)]
struct PleTime {
    secs: f64,
    tokens: usize,
}

impl Drop for PleTime {
    fn drop(&mut self) {
        if self.tokens > 0 {
            eprintln!("vk profile: PLE rows read on the host: {:.3} ms per token over {} tokens", self.secs * 1e3 / self.tokens as f64, self.tokens);
        }
    }
}
