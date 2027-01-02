//! Qwen4 MoE on the CUDA megakernel (`mega.cu` built with `-DQ4`, ops in `q4.cuh`).
//!
//! One cooperative launch per token. The routed experts can live in page-locked host
//! memory mapped into the device (zero-copy over PCIe): only the selected experts' rows
//! are read. With `hz`, every matrix is Huffman-coded (lossless), so more of the experts
//! fit in VRAM and those in host memory cost less PCIe traffic. The n-gram (PLE) tables
//! stay in the mapped checkpoint: the host gathers the token's rows every step.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys as cu;
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use rayon::prelude::*;

use crate::expert_file::{ALIGN, ExpertFile, Writer};
use crate::fast::pipeline::{plan, transfer};
use crate::fast::{
    self, HZ_EVERY, HZ_LB, HZ_ROWS, IN_GATED, IN_PLAIN, KvzPool, OP_DELTA, OP_FEED, OP_GEMV, OUT_BF16, OUT_LOGITS, Op, Pinned, restore_rows, save_rows,
};
use crate::kvz::Layout;
use crate::loader::{Bytes, RawTensor};
use crate::qwen4::{self, Config};
use crate::sampling::Choose;
use crate::snapshot::{Q4Part, SnapReader, Snapshot, StateBuf};
use crate::spec::accept;
use crate::ssd_q4::SsdExperts;
pub use crate::ssd_q4::SsdStats;
use pass::{PfProf, cfg, dq_blocks, gemm};

mod experts;
mod lanes;
mod load;
mod mem;
mod net;
mod pass;
mod pipeline;
mod prefill;
mod spec;
use experts::*;
pub(crate) use experts::{env_or, guess_width};
use mem::*;
pub use pipeline::Q4Pipeline;
use prefill::*;
use spec::*;

const OP_HCNORM: i32 = 8;
const OP_MOE_UP: i32 = 9;
const OP_MOE_DOWN: i32 = 10;
const OP_QSA: i32 = 11;
const OP_QSA_SEL: i32 = 12;
const OP_QSA_ATTN: i32 = 13;
const OP_PLE4: i32 = 14;
const OP_ASK: i32 = 18;
const OP_PEEK: i32 = 19;
const OP_TELL: i32 = 20;
const OP_COLLECT: i32 = 21;
const OP_QSA_GET: i32 = 22;
const IN_HCMIX: i32 = 7;
const IN_HCUP: i32 = 8;

struct Hc {
    norm: u64,
    /// Split-K slices of `down` (0 = none).
    sp: i32,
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
    /// The router alone (the first rows of `w1`, same data), for the guess; 0 = no guess.
    router: u64,
    n_router: i32,
    /// Experts: BF16 `[E][2I][H]` / `[E][H][I]`, or `HMat[E]`.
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

/// Model dimensions the op tables need.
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
    proj_n: usize,
    /// Bytes of a token's capture rows (0 without a draft model).
    cap: usize,
}

impl Dims {
    /// bf16 values of the indexer's `part` to save at position `p`.
    fn index_len(&self, part: Q4Part, p: usize) -> usize {
        self.di * if part == Q4Part::Index { p / self.ratio } else { self.ratio + 8 }
    }

    /// Bytes of the activation buffers, in `Bufs::of` order: hs, xn, hcd, hcu, mixed, proj,
    /// act, yb, gu, ybuf, route, cap (a draft model's captures).
    fn buf_bytes(&self) -> [usize; 12] {
        let nsh = self.ns * self.h;
        [
            nsh * 2,
            nsh * 2,
            (self.lr + self.ns).next_multiple_of(HZ_ROWS) * 2,
            nsh * 2,
            self.h * 2,
            self.proj_n * 2,
            (self.nv * self.dv).max(self.nh * self.hd) * 2,
            self.h * 2,
            self.topk * 2 * self.im * 2,
            (self.topk + 1) * self.h * 2,
            32 * 4,
            // (Never empty: a zero-sized allocation fails.)
            self.cap.max(256),
        ]
    }
}

/// Device addresses of the activation buffers an op table runs on (decode: one set;
/// prefill: one per prompt token), its token id, position and n-gram rows (per PLE layer).
#[derive(Clone, Default)]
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
    tok: u64,
    pos: u64,
    emb: Vec<u64>,
    /// The token's embedding row (`Net::embed_host`).
    erow: u64,
    /// Capture rows `[cap id][hidden]` BF16 (used when `Net::cap_ids` is not empty).
    cap: u64,
}

impl Bufs {
    fn of(a: [u64; 11], tok: u64, pos: u64, emb: Vec<u64>) -> Self {
        let [hs, xn, hcd, hcu, mixed, proj, act, yb, gu, ybuf, route] = a;
        Bufs { hs, xn, hcd, hcu, mixed, proj, act, yb, gu, ybuf, route, tok, pos, emb, erow: 0, cap: 0 }
    }
}

/// The weights and shared state the op tables point at.
struct Net {
    d: Dims,
    layers: Vec<Layer>,
    mix: Hc,
    embed: u64,
    /// The embedding stays in the checkpoint; the host uploads each token's row (`Bufs::erow`).
    embed_host: bool,
    inv_freq: u64,
    /// Mailbox of experts streamed from the SSD (`SsdExperts`; 0 = they are in memory).
    ask: u64,
    /// The CPU computes some of them (`cpu_expert.rs`).
    cpu: bool,
    /// Buffers (xn, hcd, hcu, proj) for the guess of the next layer's routing.
    guess: Option<[u64; 4]>,
    /// For a better guess while experts are late (kernels/q4.cuh `peek_op`): a copy of the
    /// streams and the record of who is late.
    peek: Option<[u64; 2]>,
    /// QSA indexer scores and selection (shared: a token's QSA ops run one after the other).
    iscore: u64,
    isel: u64,
    /// Caches in host memory with experts from the SSD: K and V of the tokens attended to, in VRAM
    /// (OP_QSA_GET); 0: read where they are.
    near: [u64; 2],
    /// Split-K partial sums.
    part: u64,
    /// Routing counters `[layer][E]` (0 = none).
    counts: u64,
    /// Layers whose attention-side input (the hyper-connection mix) a draft model reads.
    cap_ids: Vec<usize>,
}

pub struct Q4Fast {
    _ctx: Arc<CudaContext>,
    net: Net,
    module: Arc<CudaModule>,
    hzinfo: HashMap<u64, HzInfo>,
    /// Routed experts by layer (static placement; the expert cache keeps its own).
    xl: Vec<XLayer>,
    /// Batched prefill (set up on the first long prompt).
    pf: Option<Q4Pf>,
    pf_tried: bool,
    /// KVZ caches (`kvz`): the overflow pool and the decode-step reservation.
    kvz: Option<KvzPool>,
    stream: Arc<CudaStream>,
    mem: Mem,
    func: CudaFunction,
    ops: CudaSlice<u8>,
    nops: i32,
    /// Prompt tokens but the last: lm_head replaced by OP_FEED (pos += 1 only).
    pre_ops: CudaSlice<u8>,
    pre_nops: i32,
    /// Both tables on the host (lanes repoint their caches).
    host: [Vec<Op>; 2],
    grid: u32,
    smem: u32,
    bar: CudaSlice<u64>,
    bar_base: u64,
    cnts: CudaSlice<u32>,
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    logits: CudaSlice<f32>,
    /// `mem.keep` indices of the (live lane's) recurrent / cache state and what they hold.
    state: Vec<(usize, Q4Part)>,
    ples: Vec<qwen4::Ple>,
    ple_upload: Option<PleUpload>,
    /// AMAF_Q4_EMBED_HOST: the embedding in the checkpoint and the current token's row.
    erow: Option<(qwen4::W, CudaSlice<u16>)>,
    ple_ctx: [u32; 2],
    eos: u32,
    hpn: usize,
    host_pos: usize,
    maxt: usize,
    last: Option<u32>,
    /// AMAF_Q4_PROFILE: per-op timer of block 0 (ns) and the totals per label.
    times: Option<CudaSlice<u64>>,
    labels: Vec<&'static str>,
    prof: Vec<(f64, usize)>,
    /// Expert bytes in VRAM and in mapped host memory.
    pub experts_dev: usize,
    pub experts_host: usize,
    routes: Option<Routes>,
    cache: Option<ExpertCache>,
    /// Experts streamed from the SSD (AMAF_Q4_SSD=<file>, written on first use).
    ssd: Option<SsdExperts>,
    /// `mem.keep` indices of lm_head's large buffers in VRAM.
    head_bufs: Vec<usize>,
    /// Steps since the routing counters were last read.
    since: usize,
    /// The decode table's lm_head op (verify tables copy it per token).
    lm: Op,
    sms: u32,
    /// The decode table's activation buffers.
    acts: [u64; 11],
    /// `hz_embed` (`--hz` builds), for the draft model.
    embed_row: Option<CudaFunction>,
    /// DFlash draft model fed the captures (`attach_dflash`) and the capture rows of the
    /// last decode step (row 0) or verify (a row per accepted token).
    dflash: Option<Box<crate::dflash::Dflash>>,
    cap_step: Option<CudaSlice<u16>>,
    /// Speculative verify (set up on first use).
    spec: Option<Q4Spec>,
    spec_tried: bool,
    /// `serve --parallel` (`enable_lanes`).
    lanes: Option<lanes::Lanes>,
}

/// Placement of the routed experts.
#[derive(Clone, Copy, Debug)]
pub enum ExpertMem {
    /// As many MoE layers' experts in VRAM as fit in this many bytes, the rest in host memory.
    Vram(usize),
    /// Fill VRAM, keeping this many bytes free.
    Auto { reserve: usize },
}

/// One contiguous, 256-byte aligned layout for both decode and speculative verification.
struct PleUpload {
    /// Pageable on purpose: the driver has taken the bytes when the copy call returns. From a
    /// pinned buffer it reads them later, when the next token's rows may already be there
    /// (cudarc records the buffer's event only in contexts with several streams).
    host: Vec<u16>,
    dev: CudaSlice<u16>,
    offsets: Vec<usize>,
}

impl PleUpload {
    fn new(stream: &Arc<CudaStream>, ples: &[qwen4::Ple]) -> Result<Option<Self>> {
        if ples.is_empty() {
            return Ok(None);
        }
        let mut len = 0;
        let mut offsets = Vec::with_capacity(ples.len());
        for p in ples {
            offsets.push(len);
            len += p.key_proj.shape[1].next_multiple_of(128);
        }
        Ok(Some(Self { host: vec![0; len], dev: stream.alloc_zeros(len)?, offsets }))
    }

    fn addresses(&self, base: u64) -> Vec<u64> {
        self.offsets.iter().map(|&off| base + (off * 2) as u64).collect()
    }

    fn fill(&mut self, ples: &[qwen4::Ple], ctx: [u32; 2], t: u32, eos: u32, hpn: usize) -> Result<()> {
        for (p, &off) in ples.iter().zip(&self.offsets) {
            p.fill_rows(ctx, t, eos, hpn, &mut self.host[off..off + p.key_proj.shape[1]])?;
        }
        Ok(())
    }
}

impl Q4Fast {
    fn upload_ple(&mut self, t: u32) -> Result<()> {
        if let Some(u) = &mut self.ple_upload {
            u.fill(&self.ples, self.ple_ctx, t, self.eos, self.hpn)?;
            self.stream.memcpy_htod(&u.host, &mut u.dev)?;
        }
        Ok(())
    }

    /// Bytes in VRAM and in mapped host memory (weights, caches, buffers).
    pub fn mem_bytes(&self) -> (usize, usize) {
        (self.mem.dev_bytes, self.mem.host_bytes)
    }

    pub fn context(&self) -> usize {
        self.maxt
    }

    /// As `Runner::prompt_chunk`.
    pub fn prompt_chunk(&self) -> usize {
        self.pass_tokens().max(512)
    }

    /// Upload `t` (and its n-gram rows) and launch the full table, or with `pre` the
    /// prefill table (no lm_head).
    fn launch(&mut self, t: u32, pre: bool) -> Result<()> {
        ensure!(self.host_pos < self.maxt, "context limit {} reached", self.maxt);
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&self.stream, k.step)?;
        }
        self.stream.memcpy_htod(&[t], &mut self.tok)?;
        if let Some((w, e)) = &mut self.erow {
            self.stream.memcpy_htod(&w.row(t as usize)?[..], e)?;
        }
        self.upload_ple(t)?;
        let cfg = LaunchConfig { grid_dim: (self.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: self.smem };
        let nops = if pre { self.pre_nops } else { self.nops };
        // SAFETY: arguments match mega_step's signature; the op table points at live buffers.
        unsafe {
            let mut b = self.stream.launch_builder(&self.func);
            let null = 0u64;
            b.arg(if pre { &self.pre_ops } else { &self.ops }).arg(&nops).arg(&mut self.bar).arg(&self.bar_base).arg(&null);
            b.arg(&mut self.cnts);
            b.launch_cooperative(cfg)?;
        }
        if let Some(x) = &mut self.ssd {
            x.serve(&self.stream)?;
        }
        self.bar_base += (nops as u64 - 1) * self.grid as u64;
        self.df_append_step(1, self.host_pos)?;
        self.ple_ctx = [self.ple_ctx[1], t];
        self.host_pos += 1;
        self.since += 1;
        Ok(())
    }

    /// Feed `token` (default: the last one generated); returns the greedy next token.
    pub fn step(&mut self, token: Option<u32>) -> Result<u32> {
        ensure!(self.host_pos < self.maxt, "context limit {} reached", self.maxt);
        let t = token.or(self.last).context("first step needs a token")?;
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&self.stream, k.step)?;
        }
        if token.is_some() {
            self.stream.memcpy_htod(&[t], &mut self.tok)?;
        }
        if let Some((w, e)) = &mut self.erow {
            self.stream.memcpy_htod(&w.row(t as usize)?[..], e)?;
        }
        self.upload_ple(t)?;
        let cfg = LaunchConfig { grid_dim: (self.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: self.smem };
        // SAFETY: arguments match mega_step's signature; the op table points at live buffers.
        unsafe {
            let mut b = self.stream.launch_builder(&self.func);
            let null = 0u64;
            b.arg(&self.ops).arg(&self.nops).arg(&mut self.bar).arg(&self.bar_base);
            match &mut self.times {
                Some(t) => b.arg(t),
                None => b.arg(&null),
            };
            b.arg(&mut self.cnts);
            b.launch_cooperative(cfg)?;
        }
        if let Some(x) = &mut self.ssd {
            x.serve(&self.stream)?;
        }
        self.bar_base += (self.nops as u64 - 1) * self.grid as u64;
        self.df_append_step(1, self.host_pos)?;
        self.ple_ctx = [self.ple_ctx[1], t];
        self.host_pos += 1;
        self.since += 1;
        let next = self.stream.clone_dtoh(&self.tok)?[0];
        if let Some(t) = &self.times {
            let t = self.stream.clone_dtoh(t)?;
            for (i, p) in self.prof.iter_mut().enumerate() {
                p.0 += (t[i + 1] - t[i]) as f64 * 1e-6;
                p.1 += 1;
            }
        }
        self.last = Some(next);
        self.after_step()?;
        Ok(next)
    }

    /// How experts streamed from the SSD fared so far.
    pub fn ssd_stats(&self) -> Option<SsdStats> {
        self.ssd.as_ref().map(|x| x.stats())
    }

    /// The CUDA context and stream (a draft model runs on the same stream).
    pub fn cuda(&self) -> (Arc<CudaContext>, Arc<CudaStream>) {
        (self._ctx.clone(), self.stream.clone())
    }

    /// Expert selections served from VRAM, all selections, experts copied into the cache.
    pub fn expert_stats(&self) -> Option<(u64, u64, u64)> {
        self.routes.as_ref().map(|r| (r.hits, r.reads, self.cache.as_ref().map_or(0, |c| c.swaps)))
    }

    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }

    /// AMAF_Q4_PROFILE: (label, ms per step) summed over ops with the same label, by time.
    pub fn profile(&self) -> Vec<(&'static str, f64)> {
        let mut agg: Vec<(&'static str, f64)> = Vec::new();
        for (l, (ms, n)) in self.labels.iter().zip(&self.prof) {
            let v = if *n > 0 { ms / *n as f64 } else { 0.0 };
            match agg.iter_mut().find(|a| a.0 == *l) {
                Some(a) => a.1 += v,
                None => agg.push((l, v)),
            }
        }
        agg.sort_by(|a, b| b.1.total_cmp(&a.1));
        agg
    }

    /// Logits of the last step.
    pub fn logits(&self) -> Result<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.logits)?)
    }

    fn kv_layout(&self) -> Layout {
        Layout { heads: self.net.d.nkv, ctx: self.maxt, hd: self.net.d.hd }
    }

    /// Copy the state (KV rows and indexer keys up to the position, recurrent states, the
    /// n-gram context) to host memory.
    pub fn save(&mut self) -> Result<Snapshot> {
        self._ctx.bind_to_thread()?;
        let (s, l, p) = (self.stream.clone(), self.kv_layout(), self.host_pos);
        s.synchronize()?;
        let pool = self.kvz.as_ref().map(|k| k.read(&s)).transpose()?;
        let (mut kv, mut state) = (Vec::new(), Vec::new());
        for &(i, part) in &self.state {
            let b = &self.mem.keep[i];
            match part {
                Q4Part::Kv => save_rows(&s, l, 0..p, pool.as_deref(), &mut kv, |r, out| b.read(&s, r, bytemuck::cast_slice_mut(out)))?,
                Q4Part::Index | Q4Part::Tail => {
                    let mut v = vec![0u16; self.net.d.index_len(part, p)];
                    b.read(&s, 0..v.len() * 2, bytemuck::cast_slice_mut(&mut v))?;
                    state.push(StateBuf::Bf16(v));
                }
                Q4Part::Full => {
                    let mut v = vec![0f32; b.len() / 4];
                    b.read(&s, 0..v.len() * 4, bytemuck::cast_slice_mut(&mut v))?;
                    state.push(StateBuf::F32(v));
                }
            }
        }
        s.synchronize()?;
        // After the copies have arrived: conv rings of bf16 inputs shrink to half.
        let state = state.into_iter().map(|b| if let StateBuf::F32(v) = b { StateBuf::pack(v) } else { b }).collect();
        let mut s = Snapshot::new(p, kv, state);
        s.tokens = self.ple_ctx.to_vec();
        Ok(s)
    }

    /// Load a state saved by `save` on this model.
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        self.restore_parts(&s.reader(), &mut 0, &mut 0)
    }

    fn restore_parts(&mut self, r: &SnapReader, kv: &mut usize, state: &mut usize) -> Result<()> {
        self._ctx.bind_to_thread()?;
        let (s, l, p) = (self.stream.clone(), self.kv_layout(), r.pos());
        ensure!(p <= self.maxt, "snapshot of {p} tokens, context {}", self.maxt);
        let ple_ctx = r.tokens().try_into().context("snapshot of another model")?;
        s.synchronize()?;
        // KVZ: the other lanes' overflow rows stay, this one's are appended.
        self.host_pos = 0;
        let mut pool = match (&self.kvz, &self.lanes) {
            (Some(_), Some(_)) => Some(self.kvz_compact()?),
            (k, _) => k.is_some().then(Vec::new),
        };
        let kept = pool.as_ref().map_or(0, Vec::len);
        for &(i, part) in &self.state {
            let b = &mut self.mem.keep[i];
            if part == Q4Part::Kv {
                restore_rows(&s, l, r, kv, pool.as_mut(), |r, rows| b.write(&s, r.start, bytemuck::cast_slice(rows)))?;
                continue;
            }
            if part == Q4Part::Full {
                b.write(&s, 0, bytemuck::cast_slice(&r.state(*state)?))?;
            } else {
                b.write(&s, 0, bytemuck::cast_slice(&r.state_bf16(*state)?))?;
            }
            *state += 1;
        }
        if let (Some(k), Some(rows)) = (self.kvz.as_mut(), &pool) {
            k.write(&s, rows, kept)?;
        }
        s.memcpy_htod(&[p as i32], &mut self.pos)?;
        s.synchronize()?;
        self.ple_ctx = ple_ctx;
        self.host_pos = p;
        self.last = None;
        if let Some(d) = self.dflash.as_mut() {
            // The snapshot has no draft context: no drafts until the next reset.
            d.truncate(0);
        }
        Ok(())
    }

    /// KVZ: bytes of rows stored raw in the overflow pool (None without --kvz).
    pub fn kvz_overflow_bytes(&self) -> Result<Option<usize>> {
        self.kvz.as_ref().map(|k| Ok(k.counters(&self.stream)?.0 * 16)).transpose()
    }

    /// Clear the caches and recurrent state.
    pub fn reset(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        for &(i, _) in &self.state {
            match &mut self.mem.keep[i] {
                Buf::Dev(s) => self.stream.memset_zeros(s)?,
                Buf::Host(p, n) => p.bytes_mut(*n).fill(0),
            }
        }
        self.stream.memset_zeros(&mut self.pos)?;
        self.ple_ctx = [self.eos; 2];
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
        self.last = None;
        Ok(())
    }
}
