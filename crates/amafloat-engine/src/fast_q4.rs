//! Qwen4 MoE on the CUDA megakernel (`mega.cu` built with `-DQ4`, ops in `q4.cuh`).
//!
//! One cooperative launch per token. The routed experts can live in page-locked host
//! memory mapped into the device (zero-copy over PCIe): only the selected experts' rows
//! are read. With `hz`, every matrix is Huffman-coded (lossless), so more of the experts
//! fit in VRAM and those in host memory cost less PCIe traffic. The n-gram (PLE) tables
//! stay in the mapped checkpoint: the host gathers the token's rows every step.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys as cu;
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use rayon::prelude::*;

use crate::fast::{self, KvzPool, HZ_EVERY, HZ_LB, HZ_ROWS, IN_GATED, IN_PLAIN, OP_DELTA, OP_FEED, OP_GEMV, OUT_BF16, OUT_LOGITS, Op, Pinned};
use crate::loader::RawTensor;
use crate::qwen4::{self, Config};

const OP_HCNORM: i32 = 8;
const OP_MOE_UP: i32 = 9;
const OP_MOE_DOWN: i32 = 10;
const OP_QSA: i32 = 11;
const OP_QSA_SEL: i32 = 12;
const OP_QSA_ATTN: i32 = 13;
const OP_PLE4: i32 = 14;
const IN_HCMIX: i32 = 7;
const IN_HCUP: i32 = 8;

/// Device or mapped host memory kept alive for the model's lifetime.
enum Buf {
    Dev(CudaSlice<u8>),
    Host(Pinned, usize),
}

struct Mem {
    stream: Arc<CudaStream>,
    keep: Vec<Buf>,
    dev_bytes: usize,
    host_bytes: usize,
}

impl Mem {
    fn put(&mut self, b: &[u8], host: bool) -> Result<u64> {
        if host {
            let p = Pinned::from_bytes(b)?;
            let d = p.dev;
            self.host_bytes += b.len();
            self.keep.push(Buf::Host(p, b.len()));
            Ok(d)
        } else {
            let s = self.stream.clone_htod(if b.is_empty() { &[0u8][..] } else { b })?;
            let d = s.device_ptr(&self.stream).0;
            self.dev_bytes += b.len();
            self.keep.push(Buf::Dev(s));
            Ok(d)
        }
    }

    /// Several arrays in one allocation (256-byte aligned); their pointers.
    fn pack(&mut self, parts: &[&[u8]], host: bool) -> Result<Vec<u64>> {
        let mut buf = Vec::new();
        let mut offs = Vec::with_capacity(parts.len());
        for p in parts {
            buf.resize(buf.len().next_multiple_of(256), 0);
            offs.push(buf.len() as u64);
            buf.extend_from_slice(p);
        }
        let base = self.put(&buf, host)?;
        Ok(offs.into_iter().map(|o| base + o).collect())
    }

    fn u16s(&mut self, v: &[u16], host: bool) -> Result<u64> {
        self.put(bytemuck::cast_slice(v), host)
    }

    fn f32s(&mut self, v: &[f32]) -> Result<u64> {
        self.put(bytemuck::cast_slice(v), false)
    }

    /// Zeroed state; returns (pointer, index for `reset`).
    fn zeros(&mut self, bytes: usize, host: bool) -> Result<(u64, usize)> {
        let p = if host {
            self.put(&vec![0u8; bytes], true)?
        } else {
            let s = self.stream.alloc_zeros::<u8>(bytes.max(1))?;
            let d = s.device_ptr(&self.stream).0;
            self.dev_bytes += bytes;
            self.keep.push(Buf::Dev(s));
            d
        };
        Ok((p, self.keep.len() - 1))
    }
}

/// Weights as the kernels take them: BF16 rows or Huffman-coded (`struct HMat`).
struct Enc {
    hz: bool,
    /// Warps of the megakernel grid (slice counts).
    nw: usize,
}

impl Enc {
    fn slices(&self, n: usize) -> usize {
        let g = n / HZ_ROWS;
        (self.nw * ((g as f64 / (self.nw * 16) as f64).round() as usize).max(1)).min(g)
    }

    /// Huffman layout of `[n, k]` with `slices` slices (`every`: embedding row offsets).
    fn encode(v: &[u16], n: usize, k: usize, slices: usize, every: usize) -> Result<(amafloat_core::hgemv::HgemvLayout, Vec<u16>)> {
        ensure!(k % 256 == 0, "qwen4 --hz needs K % 256 == 0 (got {k})");
        amafloat_core::hgemv::encode_with_offsets(v, n, k, HZ_ROWS, slices, HZ_LB, every)
    }

    /// Upload a layout; `host`: its stream and low bytes in mapped host memory.
    fn desc(mem: &mut Mem, l: &amafloat_core::hgemv::HgemvLayout, go: &[u16], n: usize, host: bool) -> Result<[u64; 6]> {
        let st = mem.put(bytemuck::cast_slice(&l.stream), host)?;
        let off = mem.put(bytemuck::cast_slice(&l.slice_off), false)?;
        let lo = mem.put(&l.lo, host)?;
        let lut = mem.u16s(&l.lut, false)?;
        let goff = if go.is_empty() { 0 } else { mem.u16s(go, false)? };
        Ok([st, off, lo, lut, l.slices as u64 | (n as u64) << 32, goff])
    }

    /// Split-K slices for a GEMV with too few row groups to occupy the grid (as
    /// `fast::split_slices`), 0 = none.
    fn split(&self, n: usize, k: usize) -> usize {
        let (g, nu) = (n / HZ_ROWS, k / 256);
        if k % 256 != 0 || g * 2 >= self.nw || g > 4096 || nu + 1 > 64 {
            return 0;
        }
        self.nw.min(g * nu / 2).max(g)
    }

    /// A split-K matrix (`split` slices): the BF16 data or its HMat descriptor.
    fn mat_split(&self, mem: &mut Mem, mut v: Vec<u16>, k: usize, sp: usize) -> Result<u64> {
        pad4(&mut v, k);
        let n = v.len() / k;
        if !self.hz {
            return mem.u16s(&v, false);
        }
        let l = amafloat_core::hgemv::encode_split(&v, n, k, HZ_ROWS, sp, HZ_LB)?;
        let d = Self::desc(mem, &l, &[], n, false)?;
        mem.put(bytemuck::cast_slice(&d), false)
    }

    /// One matrix: the BF16 data or its HMat descriptor.
    fn mat(&self, mem: &mut Mem, mut v: Vec<u16>, k: usize, embed: bool) -> Result<u64> {
        pad4(&mut v, k);
        let n = v.len() / k;
        if !self.hz {
            return mem.u16s(&v, false);
        }
        let (l, go) = Self::encode(&v, n, k, self.slices(n), if embed { HZ_EVERY } else { 0 })?;
        let d = Self::desc(mem, &l, &go, n, false)?;
        mem.put(bytemuck::cast_slice(&d), false)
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
    /// Host side: the tables and hashing (rows gathered every step).
    host: qwen4::Ple,
    emb: CudaSlice<u16>,
}

struct Layer {
    ple: Option<PleL>,
    attn_hc: Hc,
    mixer: Mixer,
    mlp_hc: Hc,
    moe: Moe,
}

/// One MoE layer's routed experts packed one after the other (256-byte aligned).
struct ExpertPack {
    buf: Vec<u8>,
    /// Per expert: offset in `buf`, size, offsets of its arrays from its start (hz: gate_up
    /// stream, gate_up low bytes, down stream, down low bytes; BF16: gate_up, down).
    off: Vec<usize>,
    size: Vec<usize>,
    parts: Vec<[u64; 4]>,
}

impl ExpertPack {
    fn new<'a>(experts: impl Iterator<Item = Vec<&'a [u8]>>) -> Self {
        let mut p = Self { buf: Vec::new(), off: Vec::new(), size: Vec::new(), parts: Vec::new() };
        for arrays in experts {
            p.buf.resize(p.buf.len().next_multiple_of(256), 0);
            let start = p.buf.len();
            let mut parts = [0u64; 4];
            for (j, a) in arrays.iter().enumerate() {
                p.buf.resize(p.buf.len().next_multiple_of(256), 0);
                parts[j] = (p.buf.len() - start) as u64;
                p.buf.extend_from_slice(a);
            }
            p.off.push(start);
            p.size.push(p.buf.len() - start);
            p.parts.push(parts);
        }
        p
    }

    /// Point expert `e`'s records (HMat, or the matrix pointer in element 0) at its copy at `at`.
    fn point(&self, hz: bool, e: usize, at: u64, gu: &mut [u64; 6], dn: &mut [u64; 6]) {
        let p = &self.parts[e];
        if hz {
            (gu[0], gu[2], dn[0], dn[2]) = (at + p[0], at + p[1], at + p[2], at + p[3]);
        } else {
            (gu[0], dn[0]) = (at + p[0], at + p[1]);
        }
    }
}

/// A MoE layer of the expert cache: every expert in mapped host memory.
struct CacheLayer {
    /// Host address (copy source) and device address of the packed experts.
    src: usize,
    host: u64,
    pack: ExpertPack,
    /// The records the kernel reads (VRAM) and their host copies.
    gu_tab: u64,
    dn_tab: u64,
    gu_rec: Vec<[u64; 6]>,
    dn_rec: Vec<[u64; 6]>,
}

/// Expert cache (`--expert-cache`): VRAM slots holding copies of the experts used most of
/// late (score = usage counts decayed per step). After each step the host reads the routing
/// counters, repoints evicted experts at host memory and copies the new ones on a side
/// stream; they are used from the step after next. Results do not depend on the placement.
struct ExpertCache {
    hz: bool,
    ne: usize,
    layers: Vec<CacheLayer>,
    slot_bytes: usize,
    _slots: CudaSlice<u8>,
    slot_base: u64,
    /// Slot of each (layer, expert) whose copy is ready, and the copies in flight.
    slot: Vec<Option<u32>>,
    pending: Vec<(usize, u32)>,
    side: Arc<CudaStream>,
    copied: Option<CudaEvent>,
    score: Vec<f32>,
    decay: f32,
    margin: f32,
    max_swaps: usize,
    swaps: u64,
}

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

impl ExpertCache {
    fn new(stream: &Arc<CudaStream>, hz: bool, ne: usize, layers: Vec<CacheLayer>, budget: usize) -> Result<Self> {
        let slot_bytes = layers.iter().flat_map(|l| l.pack.size.iter().copied()).max().unwrap_or(0).next_multiple_of(256).max(256);
        let n = (budget / slot_bytes).min(layers.len() * ne);
        let slots = stream.alloc_zeros::<u8>((n * slot_bytes).max(1))?;
        let slot_base = slots.device_ptr(stream).0;
        let mut c = Self {
            hz,
            ne,
            slot: vec![None; layers.len() * ne],
            layers,
            slot_bytes,
            _slots: slots,
            slot_base,
            pending: Vec::new(),
            side: stream.fork()?,
            copied: None,
            score: Vec::new(),
            decay: env_or("AMAF_EC_DECAY", 0.95),
            margin: env_or("AMAF_EC_MARGIN", 0.5),
            max_swaps: env_or("AMAF_EC_SWAPS", 32),
            swaps: 0,
        };
        c.score = vec![0.0; c.slot.len()];
        // Start with the same number of experts in every layer.
        let nl = c.layers.len();
        for s in 0..n {
            let i = (s % nl) * ne + s / nl;
            c.copy_in(i, s as u32)?;
            c.pending.push((i, s as u32));
        }
        c.side.synchronize()?;
        c.finish(stream)?;
        c.swaps = 0;
        Ok(c)
    }

    fn slots(&self) -> usize {
        self.slot.iter().filter(|s| s.is_some()).count() + self.pending.len()
    }

    /// Copy expert `i` (layer * E + expert) into slot `s` on the side stream.
    fn copy_in(&mut self, i: usize, s: u32) -> Result<()> {
        let l = &self.layers[i / self.ne];
        let e = i % self.ne;
        let dst = self.slot_base + s as u64 * self.slot_bytes as u64;
        // SAFETY: the source is page-locked and lives as long as the model; the slot holds
        // slot_bytes >= the expert's size; no step reads the slot (see `update`).
        unsafe {
            cu::cuMemcpyHtoDAsync_v2(dst, (l.src + l.pack.off[e]) as *const std::ffi::c_void, l.pack.size[e], self.side.cu_stream()).result()?;
        }
        self.swaps += 1;
        Ok(())
    }

    /// Point expert `i`'s records at slot `s` (or at host memory), ordered on `stream`.
    fn point(&mut self, stream: &CudaStream, i: usize, s: Option<u32>) -> Result<()> {
        let (hz, e) = (self.hz, i % self.ne);
        let at = match s {
            Some(s) => self.slot_base + s as u64 * self.slot_bytes as u64,
            None => self.layers[i / self.ne].host + self.layers[i / self.ne].pack.off[e] as u64,
        };
        let l = &mut self.layers[i / self.ne];
        let (mut gu, mut dn) = (l.gu_rec[e], l.dn_rec[e]);
        l.pack.point(hz, e, at, &mut gu, &mut dn);
        (l.gu_rec[e], l.dn_rec[e]) = (gu, dn);
        let rl = if hz { 6 } else { 1 };
        for (tab, rec) in [(l.gu_tab, gu), (l.dn_tab, dn)] {
            // SAFETY: the table holds E records of rl u64; a pageable source is staged before
            // the call returns.
            unsafe {
                cu::cuMemcpyHtoDAsync_v2(tab + (e * rl * 8) as u64, rec.as_ptr() as *const std::ffi::c_void, rl * 8, stream.cu_stream()).result()?;
            }
        }
        Ok(())
    }

    /// The copies issued after the previous step: wait for them on `stream`, point at them.
    fn finish(&mut self, stream: &CudaStream) -> Result<()> {
        if let Some(ev) = self.copied.take() {
            stream.wait(&ev)?;
        }
        for (i, s) in std::mem::take(&mut self.pending) {
            self.point(stream, i, Some(s))?;
            self.slot[i] = Some(s);
        }
        Ok(())
    }

    /// After `steps` steps (the GPU idle): `used` = selections per (layer, expert) since the
    /// last call. Swap the most used experts outside VRAM for the least used inside: up to
    /// max_swaps copies per step, at most 4 steps' worth at once (prompt chunks).
    fn update(&mut self, stream: &CudaStream, used: &[u32], steps: usize) -> Result<()> {
        self.finish(stream)?;
        let d = self.decay.powi(steps as i32);
        for (sc, &u) in self.score.iter_mut().zip(used) {
            *sc = *sc * d + u as f32;
        }
        let sc = &self.score;
        let mut cand: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_none() && sc[i] > 0.0).collect();
        if cand.is_empty() {
            return Ok(());
        }
        let k = (self.max_swaps * steps.min(4)).min(cand.len());
        cand.select_nth_unstable_by(k - 1, |a, b| sc[*b].total_cmp(&sc[*a]));
        cand.truncate(k);
        cand.sort_by(|a, b| sc[*b].total_cmp(&sc[*a]));
        let mut vict: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_some()).collect();
        if vict.is_empty() {
            return Ok(());
        }
        let k = k.min(vict.len());
        vict.select_nth_unstable_by(k - 1, |a, b| sc[*a].total_cmp(&sc[*b]));
        vict.truncate(k);
        vict.sort_by(|a, b| sc[*a].total_cmp(&sc[*b]));
        for (&c, &v) in cand.iter().zip(&vict) {
            if self.score[c] <= self.score[v] + self.margin {
                break;
            }
            // v's copy is unused from the next step on (the record write is ordered before
            // it on `stream`, and this step is done), so its slot can be overwritten now.
            let s = self.slot[v].take().unwrap();
            self.point(stream, v, None)?;
            self.copy_in(c, s)?;
            self.pending.push((c, s));
        }
        if !self.pending.is_empty() {
            self.copied = Some(self.side.record_event(None)?);
        }
        Ok(())
    }
}

/// Routing counters (expert cache, or `AMAF_Q4_ROUTES=file`: one line per step listing the
/// selected `layer * E + expert`, `*n` when selected n times since the last step).
struct Routes {
    counts: CudaSlice<u32>,
    prev: Vec<u32>,
    ne: usize,
    /// Static placement: layer in VRAM.
    on_dev: Vec<bool>,
    hits: u64,
    reads: u64,
    trace: Option<std::io::BufWriter<std::fs::File>>,
}

pub struct Q4Fast {
    _ctx: Arc<CudaContext>,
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
    grid: u32,
    smem: u32,
    bar: CudaSlice<u64>,
    bar_base: u64,
    cnts: CudaSlice<u32>,
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    logits: CudaSlice<f32>,
    /// `mem.keep` indices of the recurrent / cache state.
    state: Vec<usize>,
    ples: Vec<(qwen4::Ple, CudaSlice<u16>)>,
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
    /// Steps since the routing counters were last read.
    since: usize,
}

/// Placement of the routed experts.
#[derive(Clone, Copy, Debug)]
pub enum ExpertMem {
    /// As many MoE layers' experts in VRAM as fit in this many bytes, the rest in host memory.
    Vram(usize),
    /// Fill VRAM, keeping this many bytes free.
    Auto { reserve: usize },
}

impl Q4Fast {
    /// `w`: the checkpoint's tensors (`model.language_model.*`, `lm_head.weight`).
    /// `ctx`: KV cache length; `kv_host`: KV cache in mapped host memory; `kvz`: lossless
    /// compressed K / V caches (kvz.cuh); `cache`: all experts in host memory, the expert
    /// VRAM budget used as a cache of the most used ones (`ExpertCache`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(cfg: &Config, hz: bool, ctx: usize, mut w: HashMap<String, RawTensor>, experts: ExpertMem, cache: bool, kv_host: bool, kvz: bool) -> Result<Self> {
        let cctx = CudaContext::new(0)?;
        fast::check_device(&cctx)?;
        let stream = cctx.default_stream();
        let sms = cctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let c = cfg;
        let (h, ns) = (c.hidden_size, c.hc_count);
        let nsh = ns * h;
        let (nh, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (nk, nv, dk, dv) = (c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim);
        let (ne, topk, im, si) = (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.shared_expert_intermediate_size);
        let (ni, di, ratio) = (c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio);
        let lr = c.hc_lowrank;
        ensure!(hd == 256, "qwen4 fast: head_dim {hd} (the attention kernel needs 256)");
        ensure!(dk == 128 && dv == 128, "qwen4 fast: linear head dims must be 128");
        ensure!(di <= 256 && h <= 4096 && nv * dv <= 4096, "qwen4 fast: dims too large");
        ensure!(si == im, "qwen4 fast: shared expert size {si} != expert size {im}");
        ensure!(topk <= 16 && ne <= 1024, "qwen4 fast: at most 16 of 1024 experts");
        ensure!(c.ple_conv_kernel_size == 4, "qwen4 fast: PLE conv kernel 4 only");
        ensure!(c.linear_conv_kernel_dim == 4, "qwen4 fast: linear conv kernel 4 only");
        let maxt = ctx.next_multiple_of(ratio);
        let (budget_g, eps) = (c.indexer_budget / ratio, c.rms_norm_eps as f32);
        let nw = sms as usize * 16;
        let enc = Enc { hz, nw };
        let mut mem = Mem { stream: stream.clone(), keep: Vec::new(), dev_bytes: 0, host_bytes: 0 };
        let mut state = Vec::new();
        let p = "model.language_model";
        // One K or V cache: bf16 [nkv][maxt][hd], or KVZ (1.5 hd + 8 bytes per row).
        let kvb = if kvz { nkv * maxt * (hd * 3 / 2 + 8) } else { nkv * maxt * hd * 2 };
        let n_attn_layers = (0..c.num_hidden_layers).filter(|&l| c.is_attn(l)).count();
        let kv_bytes = n_attn_layers * (2 * kvb + di * maxt * 2);

        // Expert VRAM budget.
        let expert_budget = match experts {
            ExpertMem::Vram(b) => b,
            ExpertMem::Auto { reserve } => {
                let (free, _) = cudarc::driver::result::mem_get_info()?;
                // Everything else at BF16 size (an upper bound under --hz) + caches.
                let other: usize = w
                    .iter()
                    .filter(|(n, _)| !n.contains(".experts.") && !n.contains("ngram_embedding"))
                    .map(|(_, t)| t.shape.iter().product::<usize>() * 2)
                    .sum();
                free.saturating_sub(reserve + other + if kv_host { 0 } else { kv_bytes })
            }
        };

        // Shared activations (bf16 unless noted).
        let n_delta = 2 * nk * dk + 2 * nv * dv + 2 * nv;
        let n_attn = nh * 2 * hd + 2 * nkv * hd + ni * di + di;
        let n1 = (ne + 2 * si + 1).next_multiple_of(HZ_ROWS);
        let ple_rows = nsh + h;
        let proj_n = n_delta.max(n_attn).max(n1).max(ple_rows).next_multiple_of(HZ_ROWS);
        let z2 = |mem: &mut Mem, n: usize| -> Result<u64> { Ok(mem.zeros(n * 2, false)?.0) };
        let hs = z2(&mut mem, nsh)?;
        let xn = z2(&mut mem, nsh)?;
        let hcd = z2(&mut mem, (lr + ns).next_multiple_of(HZ_ROWS))?;
        let hcu = z2(&mut mem, nsh)?;
        let mixed = z2(&mut mem, h)?;
        let proj = z2(&mut mem, proj_n)?;
        let act = z2(&mut mem, (nv * dv).max(nh * hd))?;
        let yb = z2(&mut mem, h)?;
        let gu = z2(&mut mem, topk * 2 * im)?;
        let ybuf = z2(&mut mem, (topk + 1) * h)?;
        let route = mem.zeros(32 * 4, false)?.0;
        let iscore = mem.zeros(maxt / ratio * 4, false)?.0;
        let isel = mem.zeros(budget_g.max(1) * 4, false)?.0;
        let inv_freq = mem.f32s(&c.inv_freq())?;
        let rd = 2 * c.inv_freq().len();
        let mut tok = stream.alloc_zeros::<u32>(1)?;
        let pos = stream.alloc_zeros::<i32>(1)?;
        let logits = stream.alloc_zeros::<f32>(c.vocab_size)?;
        let _ = &mut tok;

        let bf = |t: RawTensor| t.bf16();
        let f32v = |t: RawTensor| t.f32();
        let hc = |mem: &mut Mem, w: &mut HashMap<String, RawTensor>, pre: &str, inject: bool| -> Result<Hc> {
            let norm = mem.f32s(&w1p(&f32v(rm(w, &format!("{pre}.hc_norm.weight"))?)?, nsh))?;
            let mut d = bf(rm(w, &format!("{pre}.input_mix_weight_down.weight"))?)?;
            pad4(&mut d, nsh);
            if inject {
                d.extend(bf(rm(w, &format!("{pre}.block_inject_weight.weight"))?)?);
            }
            let n_down = (d.len() / nsh).next_multiple_of(HZ_ROWS);
            let sp = enc.split(n_down, nsh);
            let down = if sp > 0 { enc.mat_split(mem, d, nsh, sp)? } else { enc.mat(mem, d, nsh, false)? };
            let (n_down, sp) = (n_down as i32, sp as i32);
            let up = enc.mat(mem, bf(rm(w, &format!("{pre}.input_mix_weight_up.weight"))?)?, lr, false)?;
            Ok(Hc { norm, sp, down, n_down, up })
        };

        let mut expert_used = 0usize;
        let (mut experts_dev, mut experts_host) = (0usize, 0usize);
        let (mut cache_layers, mut on_dev) = (Vec::new(), Vec::new());
        let trace = std::env::var_os("AMAF_Q4_ROUTES").map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
        let counts = if cache || trace.is_some() { Some(stream.alloc_zeros::<u32>(c.num_hidden_layers * ne)?) } else { None };
        let counts_p = counts.as_ref().map_or(0, |s| s.device_ptr(&stream).0);
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let l = format!("{p}.layers.{i}");
            let ple = if c.ple_layer_ids.contains(&(i + 1)) {
                let host = qwen4::load_ple(&mut w, &format!("{l}.ple"))?;
                let k_emb = host.key_proj.shape[1];
                let mut kv = host.key_proj.data().to_vec();
                kv.extend_from_slice(host.value_proj.data());
                let n_kv = kv.len() / k_emb;
                Some(PleL {
                    kv: enc.mat(&mut mem, kv, k_emb, false)?,
                    n_kv: n_kv as i32,
                    k_emb: k_emb as i32,
                    norm_key: mem.f32s(&w1p(&host.norm_key, nsh))?,
                    norm_query: mem.f32s(&w1p(&host.norm_query, nsh))?,
                    norm_conv: mem.f32s(&w1p(&host.norm_conv, nsh))?,
                    conv_w: mem.f32s(&host.conv_w)?,
                    ring: {
                        let (p, i) = mem.zeros(nsh * 9 * 4, false)?;
                        state.push(i);
                        p
                    },
                    emb: stream.alloc_zeros::<u16>(k_emb)?,
                    host,
                })
            } else {
                None
            };
            let attn_hc = hc(&mut mem, &mut w, &format!("{l}.attn_hyper_connection"), true)?;
            let mlp_hc = hc(&mut mem, &mut w, &format!("{l}.mlp_hyper_connection"), true)?;
            let w = &mut w;
            let mut tk = |n: &str| rm(w, n);
            let mixer = if c.is_attn(i) {
                let a = format!("{l}.self_attn");
                let mut v = Vec::new();
                for n in ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"] {
                    v.extend(bf(tk(&format!("{a}.{n}.weight"))?)?);
                }
                ensure!(v.len() == n_attn * h, "{a}: projection sizes");
                let (kc, ki) = mem.zeros(kvb, kv_host)?;
                let (vc, vi) = mem.zeros(kvb, kv_host)?;
                let (icomp, ii) = mem.zeros(maxt / ratio * di * 2, kv_host)?;
                let (itail, ti) = mem.zeros(ratio * di * 2, false)?;
                state.extend([ki, vi, ii, ti]);
                Mixer::Attn(Attn {
                    w_in: enc.mat(&mut mem, v, h, false)?,
                    n_in: n_attn.next_multiple_of(HZ_ROWS) as i32,
                    w_o: enc.mat(&mut mem, bf(tk(&format!("{a}.o_proj.weight"))?)?, nh * hd, false)?,
                    q_norm: mem.f32s(&w1p(&f32v(tk(&format!("{a}.q_norm.weight"))?)?, hd))?,
                    k_norm: mem.f32s(&w1p(&f32v(tk(&format!("{a}.k_norm.weight"))?)?, hd))?,
                    iq_norm: mem.f32s(&w1p(&f32v(tk(&format!("{a}.indexer.q_layernorm.weight"))?)?, di))?,
                    ik_norm: mem.f32s(&w1p(&f32v(tk(&format!("{a}.indexer.k_layernorm.weight"))?)?, di))?,
                    kc,
                    vc,
                    icomp,
                    itail,
                })
            } else {
                let a = format!("{l}.linear_attn");
                let mut v = Vec::new();
                for n in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"] {
                    v.extend(bf(tk(&format!("{a}.{n}.weight"))?)?);
                }
                ensure!(v.len() == n_delta * h, "{a}: projection sizes");
                let conv_dim = 2 * nk * dk + nv * dv;
                let (ring, ri) = mem.zeros(conv_dim * 4 * 4, false)?;
                let (st, si_) = mem.zeros(nv * dk * dv * 4, false)?;
                state.extend([ri, si_]);
                let a_log = f32v(tk(&format!("{a}.A_log"))?)?;
                Mixer::Delta(Delta {
                    w_in: enc.mat(&mut mem, v, h, false)?,
                    n_in: n_delta.next_multiple_of(HZ_ROWS) as i32,
                    w_out: enc.mat(&mut mem, bf(tk(&format!("{a}.out_proj.weight"))?)?, nv * dv, false)?,
                    conv_w: mem.f32s(&f32v(tk(&format!("{a}.conv1d.weight"))?)?)?,
                    neg_a: mem.f32s(&a_log.iter().map(|x| -x.exp()).collect::<Vec<_>>())?,
                    dt_bias: mem.f32s(&f32v(tk(&format!("{a}.dt_bias"))?)?)?,
                    norm_w: mem.f32s(&f32v(tk(&format!("{a}.norm.weight"))?)?)?,
                    ring,
                    state: st,
                })
            };
            // MoE: router + shared expert in one GEMV; the routed experts.
            let m = format!("{l}.mlp");
            let mut v = bf(tk(&format!("{m}.gate.weight"))?)?;
            for n in ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert_gate"] {
                v.extend(bf(tk(&format!("{m}.{n}.weight"))?)?);
            }
            let w1 = enc.mat(&mut mem, v, h, false)?;
            let gu_t = bf(tk(&format!("{m}.experts.gate_up_proj"))?)?;
            let dn_t = bf(tk(&format!("{m}.experts.down_proj"))?)?;
            ensure!(gu_t.len() == ne * 2 * im * h && dn_t.len() == ne * h * im, "{m}: expert sizes");
            let sh_dn = bf(tk(&format!("{m}.shared_expert.down_proj.weight"))?)?;
            let u_up = (2 * nw).div_ceil(topk).clamp(1, 2 * im / HZ_ROWS);
            let u_down = (2 * nw).div_ceil(topk + 1).clamp(1, h / HZ_ROWS);
            // The experts packed one after the other (each one copy for the expert cache), and
            // their records: HMat (hz) or one pointer per matrix (BF16).
            let (pack, mut gu_rec, mut dn_rec, sh_down) = if hz {
                let enc_all = |t: &[u16], n: usize, k: usize, s: usize| -> Result<Vec<amafloat_core::hgemv::HgemvLayout>> {
                    t.par_chunks(n * k).map(|e| Ok(Enc::encode(e, n, k, s, 0)?.0)).collect()
                };
                let lg = enc_all(&gu_t, 2 * im, h, u_up)?;
                let ld = enc_all(&dn_t, h, im, u_down)?;
                let pack = ExpertPack::new((0..ne).map(|e| {
                    vec![bytemuck::cast_slice(&lg[e].stream), &lg[e].lo[..], bytemuck::cast_slice(&ld[e].stream), &ld[e].lo[..]]
                }));
                let all: Vec<_> = lg.iter().map(|l| (l, 2 * im)).chain(ld.iter().map(|l| (l, h))).collect();
                let small: Vec<&[u8]> = all.iter().flat_map(|(l, _)| [bytemuck::cast_slice(&l.slice_off), bytemuck::cast_slice(&l.lut)]).collect();
                let sp = mem.pack(&small, false)?;
                let recs: Vec<[u64; 6]> = all.iter().enumerate().map(|(j, (l, n))| [0, sp[2 * j], 0, sp[2 * j + 1], l.slices as u64 | (*n as u64) << 32, 0]).collect();
                let (ls, _) = Enc::encode(&sh_dn, h, im, u_down, 0)?;
                let sd = Enc::desc(&mut mem, &ls, &[], h, false)?;
                (pack, recs[..ne].to_vec(), recs[ne..].to_vec(), mem.put(bytemuck::cast_slice(&sd), false)?)
            } else {
                let (gb, db): (&[u8], &[u8]) = (bytemuck::cast_slice(&gu_t), bytemuck::cast_slice(&dn_t));
                let (sg, sd) = (gb.len() / ne, db.len() / ne);
                let pack = ExpertPack::new((0..ne).map(|e| vec![&gb[e * sg..(e + 1) * sg], &db[e * sd..(e + 1) * sd]]));
                (pack, vec![[0u64; 6]; ne], vec![[0u64; 6]; ne], mem.u16s(&sh_dn, false)?)
            };
            let bytes = pack.buf.len();
            // Static placement: the whole layer in VRAM or in host memory. Expert cache: all in
            // host memory, copies of the hot experts in the cache's VRAM slots.
            let host = cache || expert_used + bytes > expert_budget;
            let base = mem.put(&pack.buf, host)?;
            let src = match (cache, mem.keep.last()) {
                (true, Some(Buf::Host(pin, _))) => pin.host_ptr() as usize,
                _ => 0,
            };
            for e in 0..ne {
                pack.point(hz, e, base + pack.off[e] as u64, &mut gu_rec[e], &mut dn_rec[e]);
            }
            let rl = if hz { 6 } else { 1 };
            let flat = |r: &[[u64; 6]]| r.iter().flat_map(|x| x[..rl].to_vec()).collect::<Vec<u64>>();
            let gate_up = mem.put(bytemuck::cast_slice(&flat(&gu_rec)), false)?;
            let down = mem.put(bytemuck::cast_slice(&flat(&dn_rec)), false)?;
            if host {
                experts_host += bytes;
            } else {
                expert_used += bytes;
                experts_dev += bytes;
            }
            if cache {
                cache_layers.push(CacheLayer { src, host: base, pack: ExpertPack { buf: Vec::new(), ..pack }, gu_tab: gate_up, dn_tab: down, gu_rec, dn_rec });
            }
            on_dev.push(!host);
            let moe = Moe { w1, n1: n1 as i32, gate_up, down, sh_down, u_up: u_up as i32, u_down: u_down as i32 };
            layers.push(Layer { ple, attn_hc, mixer, mlp_hc, moe });
        }
        let ecache = if cache {
            let ec = ExpertCache::new(&stream, hz, ne, cache_layers, expert_budget)?;
            experts_dev = ec.slots() * ec.slot_bytes;
            mem.dev_bytes += experts_dev;
            Some(ec)
        } else {
            None
        };
        let routes = counts.map(|counts| Routes { counts, prev: vec![0; c.num_hidden_layers * ne], ne, on_dev, hits: 0, reads: 0, trace });
        let embed = enc.mat(&mut mem, bf(rm(&mut w, &format!("{p}.embed_tokens.weight"))?)?, h, true)?;
        let lm_head = enc.mat(&mut mem, bf(rm(&mut w, "lm_head.weight")?)?, h, false)?;
        let mix = hc(&mut mem, &mut w, &format!("{p}.hyper_connection_mixer"), false)?;

        // ---- op table ----
        let a = |s: &CudaSlice<u32>| s.device_ptr(&stream).0;
        let (tok_p, pos_p) = (a(&tok), pos.device_ptr(&stream).0);
        let logits_p = logits.device_ptr(&stream).0;
        let (hi, nsi, inv_n) = (h as i32, ns as i32, 1.0 / ns as f32);
        let mut ops: Vec<Op> = Vec::new();
        // Norm weight of the first consumer of the streams of layer i (its PLE or attention HC).
        let first_norm = |l: &Layer| l.ple.as_ref().map_or(l.attn_hc.norm, |p| p.norm_query);
        // Hyper-connection block input: down + inject GEMV, then up.
        let part = mem.zeros(4096 * (1 + 64 * HZ_ROWS) * 4, false)?.0;
        let hc_ops = |ops: &mut Vec<Op>, hc: &Hc| {
            ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_BF16, n: hc.n_down, k: nsh as i32, w: hc.down, x: xn, y: hcd,
                          sp: hc.sp, part: if hc.sp > 0 { part } else { 0 }, ..Default::default() });
            ops.push(Op { ty: OP_GEMV, in_mode: IN_HCUP, out_mode: OUT_BF16, n: nsh as i32, k: lr as i32, f1: inv_n, w: hc.up, x: hcd, y: hcu, ..Default::default() });
        };
        let hcmix = |n: i32, w: u64, y: u64, store: u64| Op {
            ty: OP_GEMV, in_mode: IN_HCMIX, out_mode: OUT_BF16, n, k: hi, i0: nsi, f1: inv_n, w, x: hcu, y, s: [xn, store, 0], ..Default::default()
        };
        let inj = hcd + 2 * lr as u64;
        ops.push(Op { ty: OP_HCNORM, i0: hi, i1: nsi, i2: 0, f0: eps, f1: inv_n, x: embed, y: xn, p: [tok_p, hs, first_norm(&layers[0]), 0, 0, 0, 0], ..Default::default() });
        let qsa = |ty: i32, x: u64, y: u64, p: [u64; 7], s: [u64; 3], f1: f32| Op {
            ty, i0: nh as i32, i1: nkv as i32, i2: hd as i32, i3: ni as i32, i4: di as i32, n: maxt as i32, k: ratio as i32,
            sp_pad: budget_g as i32, sp: rd as i32, f0: eps, f1, x, y, p, s, ..Default::default()
        };
        let mut labels: Vec<&'static str> = vec!["embed"];
        for (i, l) in layers.iter().enumerate() {
            if let Some(pl) = &l.ple {
                let emb = pl.emb.device_ptr(&stream).0;
                ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_BF16, n: (pl.n_kv as usize).next_multiple_of(HZ_ROWS) as i32, k: pl.k_emb, w: pl.kv, x: emb, y: proj, ..Default::default() });
                ops.push(Op { ty: OP_PLE4, i0: hi, i1: nsi, f0: eps, x: proj, y: xn,
                              p: [xn, hs, pl.norm_key, pl.norm_conv, pl.conv_w, pl.ring, pos_p], s: [l.attn_hc.norm, 0, 0], ..Default::default() });
                labels.extend(["ple.proj", "ple.mix"]);
            }
            hc_ops(&mut ops, &l.attn_hc);
            labels.extend(["hc.down", "hc.up"]);
            match &l.mixer {
                Mixer::Delta(d) => {
                    ops.push(hcmix(d.n_in, d.w_in, proj, 0));
                    ops.push(Op { ty: OP_DELTA, i0: nv as i32, i1: nk as i32, x: proj, y: act, w: d.state,
                                  p: [d.ring, d.conv_w, d.neg_a, d.dt_bias, pos_p, 0, 0], ..Default::default() });
                    let z = proj + 2 * (2 * nk * dk + nv * dv) as u64;
                    ops.push(Op { ty: OP_GEMV, in_mode: IN_GATED, out_mode: OUT_BF16, n: hi, k: (nv * dv) as i32, f0: eps, w: d.w_out, x: act, y: yb,
                                  p: [z, d.norm_w, 0, 0, 0, 0, 0], ..Default::default() });
                    labels.extend(["delta.in_proj", "delta", "delta.out_proj"]);
                }
                Mixer::Attn(at) => {
                    ops.push(hcmix(at.n_in, at.w_in, proj, 0));
                    ops.push(qsa(OP_QSA, proj, 0, [at.k_norm, inv_freq, pos_p, at.kc, at.vc, at.icomp, at.itail], [at.iq_norm, at.ik_norm, iscore], 0.0));
                    ops.push(qsa(OP_QSA_SEL, proj, 0, [0, 0, pos_p, 0, 0, isel, 0], [0, 0, iscore], 0.0));
                    ops.push(qsa(OP_QSA_ATTN, proj, act, [at.q_norm, inv_freq, pos_p, at.kc, at.vc, isel, 0], [0; 3], 1.0 / (hd as f32).sqrt()));
                    ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_BF16, n: hi, k: (nh * hd) as i32, w: at.w_o, x: act, y: yb, ..Default::default() });
                    labels.extend(["attn.in_proj", "qsa.index", "qsa.select", "qsa.attn", "attn.o_proj"]);
                }
            }
            ops.push(Op { ty: OP_HCNORM, i0: hi, i1: nsi, i2: 1, f0: eps, f1: inv_n, x: yb, y: xn, p: [0, hs, l.mlp_hc.norm, 0, 0, inj, 0], ..Default::default() });
            hc_ops(&mut ops, &l.mlp_hc);
            labels.extend(["hc.inject", "hc.down", "hc.up"]);
            let m = &l.moe;
            ops.push(hcmix(m.n1, m.w1, proj, mixed));
            ops.push(Op { ty: OP_MOE_UP, n: 2 * im as i32, k: hi, i0: ne as i32, i1: topk as i32, i3: c.norm_topk_prob as i32, i4: m.u_up,
                          w: m.gate_up, x: mixed, y: gu, p: [proj, route, if counts_p != 0 { counts_p + (i * ne * 4) as u64 } else { 0 }, 0, 0, 0, 0],
                          ..Default::default() });
            ops.push(Op { ty: OP_MOE_DOWN, n: hi, k: im as i32, i1: topk as i32, i4: m.u_down, w: m.down, x: gu, y: ybuf,
                          p: [proj + 2 * ne as u64, route, 0, 0, 0, 0, 0], s: [m.sh_down, 0, 0], ..Default::default() });
            let next = layers.get(i + 1).map_or(mix.norm, first_norm);
            ops.push(Op { ty: OP_HCNORM, i0: hi, i1: nsi, i2: 2, i3: topk as i32, f0: eps, f1: inv_n, x: ybuf, y: xn,
                          p: [0, hs, next, route, proj + 2 * (ne + 2 * si) as u64, inj, 0], ..Default::default() });
            labels.extend(["moe.router", "moe.up", "moe.down", "moe.inject"]);
        }
        ops.push(Op { ty: OP_GEMV, in_mode: IN_PLAIN, out_mode: OUT_BF16, n: mix.n_down, k: nsh as i32, w: mix.down, x: xn, y: hcd,
                      sp: mix.sp, part: if mix.sp > 0 { part } else { 0 }, ..Default::default() });
        ops.push(Op { ty: OP_GEMV, in_mode: IN_HCUP, out_mode: OUT_BF16, n: nsh as i32, k: lr as i32, f1: inv_n, w: mix.up, x: hcd, y: hcu, ..Default::default() });
        labels.extend(["mixer.down", "mixer.up"]);

        // Kernel and grid.
        let name = format!("mega{}_q4{}", if hz { "_hz" } else { "" }, if kvz { "_kvz" } else { "" });
        let ptx = fast::mega_ptx(&name).with_context(|| format!("no megakernel build {name}"))?;
        let module = fast::load_ptx(&cctx, ptx)?;
        // KVZ: a step writes one k and one v row per kv head and attention layer (raw rows of
        // hd / 8 units when they overflow).
        let kvz = if kvz {
            let step = n_attn_layers * nkv * 2 * hd / 8;
            let mut k = KvzPool::new(&stream, step, step * 64)?;
            k.add_module(&stream, module.clone())?;
            Some(k)
        } else {
            None
        };
        let func = module.load_function("mega_step")?;
        let kc = |k: usize| k / 8;
        let hz_row = 32 * 4 * (((HZ_EVERY * kc(h) + 31) / 32) * 2 + 5) + 512;
        let tmax = budget_g * ratio + ratio;
        let smem = [
            nsh * 4,                                // GEMV input (hc down)
            h * 6 + hz_row,                         // seed (row decode)
            8 * h,                                  // PLE
            h * 4 + 4096,                           // MoE up
            (topk + 1) * im * 4 + 4096,             // MoE down
            (256 + ni * di) * 4,                    // QSA index
            (512 + 2 * tmax) * 4,                   // QSA attention
            (512 + 64 + 2048) * 4,                  // DeltaNet (as fast.rs)
            layers.iter().filter_map(|l| l.ple.as_ref()).map(|p| p.k_emb as usize * 4).max().unwrap_or(0),
        ]
        .into_iter()
        .max()
        .unwrap() as u32;
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0 && per_sm <= 8, "megakernel occupancy {per_sm} blocks per SM");
        let grid = sms * per_sm;
        let pv = mem.zeros(grid as usize * 4, false)?.0;
        let pi = mem.zeros(grid as usize * 4, false)?.0;
        let done = mem.zeros(4, false)?.0;
        ops.push(Op { ty: OP_GEMV, in_mode: IN_HCMIX, out_mode: OUT_LOGITS, n: c.vocab_size as i32, k: hi, i0: nsi, f1: inv_n, w: lm_head, x: hcu, y: logits_p,
                      p: [tok_p, pos_p, 0, pv, pi, done, 0], s: [xn, 0, 0], ..Default::default() });
        labels.push("lm_head");
        let profile = std::env::var_os("AMAF_Q4_PROFILE").is_some();
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops.as_slice())) };
        let ops_d = stream.clone_htod(bytes)?;
        let mut pre = ops[..ops.len() - 1].to_vec();
        pre.push(Op { ty: OP_FEED, p: [tok_p, pos_p, 0, 0, 0, 0, 0], ..Default::default() });
        // SAFETY: as above.
        let pre_bytes = unsafe { std::slice::from_raw_parts(pre.as_ptr() as *const u8, std::mem::size_of_val(pre.as_slice())) };
        let pre_d = stream.clone_htod(pre_bytes)?;
        let ples = layers.into_iter().filter_map(|l| l.ple).map(|p| (p.host, p.emb)).collect();
        Ok(Self {
            kvz,
            stream: stream.clone(),
            func,
            nops: ops.len() as i32,
            cnts: stream.alloc_zeros(ops.len())?,
            ops: ops_d,
            pre_ops: pre_d,
            pre_nops: pre.len() as i32,
            grid,
            smem,
            bar: stream.alloc_zeros(1)?,
            bar_base: 0,
            tok,
            pos,
            logits,
            state,
            ples,
            ple_ctx: [c.eos(); 2],
            eos: c.eos(),
            hpn: c.heads_per_ngram,
            host_pos: 0,
            maxt,
            last: None,
            times: if profile { Some(stream.alloc_zeros::<u64>(ops.len() + 1)?) } else { None },
            prof: vec![(0.0, 0); labels.len()],
            labels,
            experts_dev,
            experts_host,
            routes,
            cache: ecache,
            since: 0,
            mem,
            _ctx: cctx,
        })
    }

    /// Bytes in VRAM and in mapped host memory (weights, caches, buffers).
    pub fn mem_bytes(&self) -> (usize, usize) {
        (self.mem.dev_bytes, self.mem.host_bytes)
    }

    pub fn context(&self) -> usize {
        self.maxt
    }

    /// Feed a prompt chunk; returns the greedy next token after its last id. Every id but
    /// the last skips lm_head and the host round trip.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty chunk");
        if self.times.is_none() {
            // Expert cache: learn from the prompt too, every AMAF_EC_PREFILL tokens.
            let every = if self.cache.is_some() { env_or("AMAF_EC_PREFILL", 16usize).max(1) } else { usize::MAX };
            for (j, &t) in ids[..ids.len() - 1].iter().enumerate() {
                self.launch(t, true)?;
                if (j + 1) % every == 0 {
                    self.after_step()?;
                }
            }
        } else {
            for &t in &ids[..ids.len() - 1] {
                self.step(Some(t))?;
            }
        }
        self.step(Some(ids[ids.len() - 1]))
    }

    /// Upload `t` (and its n-gram rows) and launch the full table, or with `pre` the
    /// prefill table (no lm_head).
    fn launch(&mut self, t: u32, pre: bool) -> Result<()> {
        ensure!(self.host_pos < self.maxt, "context limit {} reached", self.maxt);
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&self.stream, k.step)?;
        }
        self.stream.memcpy_htod(&[t], &mut self.tok)?;
        for (p, emb) in &mut self.ples {
            let ids = p.ids(self.ple_ctx, t, self.eos, self.hpn);
            let rows: Vec<u16> = ids.par_iter().map(|&r| p.row(r).map(|v| v.into_owned())).collect::<Result<Vec<_>>>()?.concat();
            self.stream.memcpy_htod(&rows, emb)?;
        }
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
        self.bar_base += (nops as u64 - 1) * self.grid as u64;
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
        for (p, emb) in &mut self.ples {
            // The rows are scattered over the (mapped or coded) table: read them in parallel.
            let ids = p.ids(self.ple_ctx, t, self.eos, self.hpn);
            let rows: Vec<u16> = ids.par_iter().map(|&r| p.row(r).map(|v| v.into_owned())).collect::<Result<Vec<_>>>()?.concat();
            self.stream.memcpy_htod(&rows, emb)?;
        }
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
        self.bar_base += (self.nops as u64 - 1) * self.grid as u64;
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

    /// Read the routing counters (waits for the GPU): hit statistics, trace, expert cache.
    fn after_step(&mut self) -> Result<()> {
        use std::io::Write;
        let steps = std::mem::take(&mut self.since);
        let Some(r) = self.routes.as_mut() else { return Ok(()) };
        let now = self.stream.clone_dtoh(&r.counts)?;
        let used: Vec<u32> = now.iter().zip(&r.prev).map(|(a, b)| a.wrapping_sub(*b)).collect();
        r.prev = now;
        let mut line = String::new();
        for (i, &u) in used.iter().enumerate().filter(|x| *x.1 > 0) {
            r.reads += u as u64;
            let resident = match &self.cache {
                Some(c) => c.slot[i].is_some(),
                None => r.on_dev[i / r.ne],
            };
            if resident {
                r.hits += u as u64;
            }
            if r.trace.is_some() {
                line += &if u > 1 { format!("{i}*{u} ") } else { format!("{i} ") };
            }
        }
        if let Some(t) = r.trace.as_mut() {
            writeln!(t, "{}", line.trim_end())?;
        }
        if let Some(c) = self.cache.as_mut() {
            c.update(&self.stream, &used, steps.max(1))?;
        }
        Ok(())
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

    /// Clear the caches and recurrent state.
    pub fn reset(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        for &i in &self.state {
            match &mut self.mem.keep[i] {
                Buf::Dev(s) => self.stream.memset_zeros(s)?,
                Buf::Host(p, n) => p.bytes_mut(*n).fill(0),
            }
        }
        self.stream.memset_zeros(&mut self.pos)?;
        if let Some(k) = self.kvz.as_mut() {
            k.reset(&self.stream)?;
        }
        self.ple_ctx = [self.eos; 2];
        self.host_pos = 0;
        self.last = None;
        Ok(())
    }
}
