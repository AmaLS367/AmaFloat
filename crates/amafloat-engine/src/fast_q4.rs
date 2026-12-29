//! Qwen4 MoE on the CUDA megakernel (`mega.cu` built with `-DQ4`, ops in `q4.cuh`).
//!
//! One cooperative launch per token. The routed experts can live in page-locked host
//! memory mapped into the device (zero-copy over PCIe): only the selected experts' rows
//! are read. With `hz`, every matrix is Huffman-coded (lossless), so more of the experts
//! fit in VRAM and those in host memory cost less PCIe traffic. The n-gram (PLE) tables
//! stay in the mapped checkpoint: the host gathers the token's rows every step.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys as cu;
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use rayon::prelude::*;

use crate::expert_file::{ExpertFile, Writer};
use crate::fast::pipeline::{plan, transfer};
use crate::fast::{
    self, HZ_EVERY, HZ_LB, HZ_ROWS, IN_GATED, IN_PLAIN, KvzPool, OP_DELTA, OP_FEED, OP_GEMV, OUT_BF16, OUT_LOGITS, Op, Pinned, restore_rows, save_rows,
};
use crate::kvz::Layout;
use crate::loader::RawTensor;
use crate::qwen4::{self, Config};
use crate::snapshot::{Q4Part, SnapReader, Snapshot, StateBuf};
use crate::ssd_q4::SsdExperts;
pub use crate::ssd_q4::SsdStats;

mod lanes;

const OP_HCNORM: i32 = 8;
const OP_MOE_UP: i32 = 9;
const OP_MOE_DOWN: i32 = 10;
const OP_QSA: i32 = 11;
const OP_QSA_SEL: i32 = 12;
const OP_QSA_ATTN: i32 = 13;
const OP_PLE4: i32 = 14;
const OP_ASK: i32 = 18;
const IN_HCMIX: i32 = 7;
const IN_HCUP: i32 = 8;

/// Device or mapped host memory kept alive for the model's lifetime.
enum Buf {
    Dev(CudaSlice<u8>),
    Host(Pinned, usize),
}

impl Buf {
    fn len(&self) -> usize {
        match self {
            Buf::Dev(s) => s.len(),
            Buf::Host(_, n) => *n,
        }
    }

    fn addr(&self, s: &Arc<CudaStream>) -> u64 {
        match self {
            Buf::Dev(b) => b.device_ptr(s).0,
            Buf::Host(p, _) => p.dev,
        }
    }

    /// Copy the bytes `r` to `out` (nothing may be writing them: `synchronize` first).
    fn read(&self, s: &Arc<CudaStream>, r: std::ops::Range<usize>, out: &mut [u8]) -> Result<()> {
        match self {
            _ if r.is_empty() => {}
            Buf::Dev(b) => s.memcpy_dtoh(&b.slice(r), out)?,
            Buf::Host(p, n) => out.copy_from_slice(&p.bytes(*n)[r]),
        }
        Ok(())
    }

    /// Write `v` at byte `at` (nothing may be using the buffer).
    fn write(&mut self, s: &Arc<CudaStream>, at: usize, v: &[u8]) -> Result<()> {
        match self {
            _ if v.is_empty() => {}
            Buf::Dev(b) => s.memcpy_htod(v, &mut b.slice_mut(at..at + v.len()))?,
            Buf::Host(p, n) => p.bytes_mut(*n)[at..at + v.len()].copy_from_slice(v),
        }
        Ok(())
    }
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
    /// Huffman matrices by descriptor: (slices, rows, K, split-K layout), for prefill.
    info: RefCell<HashMap<u64, HzInfo>>,
}

/// A Huffman matrix as pf_dequant takes it: slices, rows, K, split-K layout.
type HzInfo = (usize, usize, usize, bool);

impl Enc {
    fn slices(&self, n: usize) -> usize {
        let g = n / HZ_ROWS;
        (self.nw * ((g as f64 / (self.nw * 16) as f64).round() as usize).max(1)).min(g)
    }

    /// Huffman layout of `[n, k]` with `slices` slices (`every`: embedding row offsets).
    fn encode(v: &[u16], n: usize, k: usize, slices: usize, every: usize) -> Result<(amafloat_core::hgemv::HgemvLayout, Vec<u16>)> {
        ensure!(k.is_multiple_of(256), "qwen4 --hz needs K % 256 == 0 (got {k})");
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
        if !k.is_multiple_of(256) || g * 2 >= self.nw || g > 4096 || nu + 1 > 64 {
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
        let p = mem.put(bytemuck::cast_slice(&d), false)?;
        self.info.borrow_mut().insert(p, (l.slices, n, k, true));
        Ok(p)
    }

    /// One `[n, k]` matrix with `slices` slices: the BF16 data or its HMat descriptor.
    fn mat_slices(&self, mem: &mut Mem, v: &[u16], n: usize, k: usize, slices: usize) -> Result<u64> {
        if !self.hz {
            return mem.u16s(v, false);
        }
        let (l, _) = Self::encode(v, n, k, slices, 0)?;
        let d = Self::desc(mem, &l, &[], n, false)?;
        let p = mem.put(bytemuck::cast_slice(&d), false)?;
        self.info.borrow_mut().insert(p, (l.slices, n, k, false));
        Ok(p)
    }

    /// One matrix: the BF16 data or its HMat descriptor (`host`: in mapped host memory).
    fn mat_in(&self, mem: &mut Mem, mut v: Vec<u16>, k: usize, embed: bool, host: bool) -> Result<u64> {
        pad4(&mut v, k);
        let n = v.len() / k;
        if !self.hz {
            return mem.u16s(&v, host);
        }
        let (l, go) = Self::encode(&v, n, k, self.slices(n), if embed { HZ_EVERY } else { 0 })?;
        let d = Self::desc(mem, &l, &go, n, host)?;
        let p = mem.put(bytemuck::cast_slice(&d), false)?;
        self.info.borrow_mut().insert(p, (l.slices, n, k, false));
        Ok(p)
    }

    /// One matrix (as `mat`) and its first `top` rows (a multiple of `HZ_ROWS`) as a matrix of
    /// their own on the same data.
    fn mat_top(&self, mem: &mut Mem, mut v: Vec<u16>, k: usize, top: usize) -> Result<(u64, u64)> {
        pad4(&mut v, k);
        let n = v.len() / k;
        if !self.hz {
            let p = mem.u16s(&v, false)?;
            return Ok((p, p));
        }
        // A slice per row group: the first slices are the first rows, whatever the row count.
        let (l, _) = Self::encode(&v, n, k, n / HZ_ROWS, 0)?;
        let d = Self::desc(mem, &l, &[], n, false)?;
        let mut t = d;
        t[4] = (top / HZ_ROWS) as u64 | (top as u64) << 32;
        let p = mem.put(bytemuck::cast_slice(&d), false)?;
        self.info.borrow_mut().insert(p, (l.slices, n, k, false));
        Ok((p, mem.put(bytemuck::cast_slice(&t), false)?))
    }

    /// One matrix: the BF16 data or its HMat descriptor.
    fn mat(&self, mem: &mut Mem, v: Vec<u16>, k: usize, embed: bool) -> Result<u64> {
        self.mat_in(mem, v, k, embed, false)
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

/// Bytes of a layer's K (or V) cache of `maxt` rows per head.
fn kv_bytes_of(c: &Config, maxt: usize, kvz: bool) -> usize {
    c.num_key_value_heads * maxt * if kvz { c.head_dim * 3 / 2 + 8 } else { c.head_dim * 2 }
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
    /// Buffers (xn, hcd, hcu, proj) for the guess of the next layer's routing.
    guess: Option<[u64; 4]>,
    /// QSA indexer scores and selection (shared: a token's QSA ops run one after the other).
    iscore: u64,
    isel: u64,
    /// Split-K partial sums.
    part: u64,
    /// Routing counters `[layer][E]` (0 = none).
    counts: u64,
    /// Layers whose attention-side input (the hyper-connection mix) a draft model reads.
    cap_ids: Vec<usize>,
}

impl Net {
    /// The op table of one token on buffers `b`, up to and including the final mixer (no
    /// lm_head), its labels, and where the final mixer starts.
    fn ops(&self, b: &Bufs) -> (Vec<Op>, Vec<&'static str>, usize) {
        self.ops_ask(b, self.ask, self.guess)
    }

    /// `ops` with experts from the SSD asked for through the mailbox `ask`, or (0, None) not:
    /// batched prompts, whose experts the host brings without being asked.
    fn ops_ask(&self, b: &Bufs, ask: u64, guess: Option<[u64; 4]>) -> (Vec<Op>, Vec<&'static str>, usize) {
        let d = &self.d;
        let nsh = d.ns * d.h;
        let (hi, nsi, inv_n, eps) = (d.h as i32, d.ns as i32, 1.0 / d.ns as f32, d.eps);
        let (ne, si, topk) = (d.ne, d.si, d.topk);
        let part = self.part;
        let mut ops: Vec<Op> = Vec::new();
        // Norm weight of the first consumer of the streams of layer i (its PLE or attention HC).
        let first_norm = |l: &Layer| l.ple.as_ref().map_or(l.attn_hc.norm, |p| p.norm_query);
        // Hyper-connection block input: down + inject GEMV, then up.
        let hc_ops = |ops: &mut Vec<Op>, b: &Bufs, hc: &Hc| {
            ops.push(Op {
                ty: OP_GEMV,
                in_mode: IN_PLAIN,
                out_mode: OUT_BF16,
                n: hc.n_down,
                k: nsh as i32,
                w: hc.down,
                x: b.xn,
                y: b.hcd,
                sp: hc.sp,
                part: if hc.sp > 0 { part } else { 0 },
                ..Default::default()
            });
            ops.push(Op {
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
        let hcmix = |b: &Bufs, n: i32, w: u64, y: u64, store: u64| Op {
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
            s: [b.xn, store, 0],
            ..Default::default()
        };
        let inj = b.hcd + 2 * d.lr as u64;
        if self.embed != 0 || self.embed_host {
            ops.push(Op {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 0,
                f0: eps,
                f1: inv_n,
                i3: self.embed_host as i32,
                x: if self.embed_host { b.erow } else { self.embed },
                y: b.xn,
                p: [b.tok, b.hs, first_norm(&self.layers[0]), 0, 0, 0, 0],
                ..Default::default()
            });
        }
        let qsa = |ty: i32, x: u64, y: u64, p: [u64; 7], s: [u64; 3], f1: f32| Op {
            ty,
            i0: d.nh as i32,
            i1: d.nkv as i32,
            i2: d.hd as i32,
            i3: d.ni as i32,
            i4: d.di as i32,
            n: d.maxt as i32,
            k: d.ratio as i32,
            sp_pad: d.budget_g as i32,
            sp: d.rd as i32,
            f0: eps,
            f1,
            x,
            y,
            p,
            s,
            ..Default::default()
        };
        let mut labels: Vec<&'static str> = if self.embed != 0 || self.embed_host { vec!["embed"] } else { vec![] };
        let mut pi = 0;
        for (i, l) in self.layers.iter().enumerate() {
            if let Some(pl) = &l.ple {
                let emb = b.emb[pi];
                pi += 1;
                ops.push(Op {
                    ty: OP_GEMV,
                    in_mode: IN_PLAIN,
                    out_mode: OUT_BF16,
                    n: (pl.n_kv as usize).next_multiple_of(HZ_ROWS) as i32,
                    k: pl.k_emb,
                    w: pl.kv,
                    x: emb,
                    y: b.proj,
                    ..Default::default()
                });
                ops.push(Op {
                    ty: OP_PLE4,
                    i0: hi,
                    i1: nsi,
                    f0: eps,
                    x: b.proj,
                    y: b.xn,
                    p: [b.xn, b.hs, pl.norm_key, pl.norm_conv, pl.conv_w, pl.ring, b.pos],
                    s: [l.attn_hc.norm, 0, 0],
                    ..Default::default()
                });
                labels.extend(["ple.proj", "ple.mix"]);
            }
            hc_ops(&mut ops, b, &l.attn_hc);
            labels.extend(["hc.down", "hc.up"]);
            let mix_at = ops.len();
            match &l.mixer {
                Mixer::Delta(dl) => {
                    ops.push(hcmix(b, dl.n_in, dl.w_in, b.proj, 0));
                    ops.push(Op {
                        ty: OP_DELTA,
                        i0: d.nv as i32,
                        i1: d.nk as i32,
                        x: b.proj,
                        y: b.act,
                        w: dl.state,
                        p: [dl.ring, dl.conv_w, dl.neg_a, dl.dt_bias, b.pos, 0, 0],
                        ..Default::default()
                    });
                    let z = b.proj + 2 * (2 * d.nk * d.dk + d.nv * d.dv) as u64;
                    ops.push(Op {
                        ty: OP_GEMV,
                        in_mode: IN_GATED,
                        out_mode: OUT_BF16,
                        n: hi,
                        k: (d.nv * d.dv) as i32,
                        f0: eps,
                        w: dl.w_out,
                        x: b.act,
                        y: b.yb,
                        p: [z, dl.norm_w, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    labels.extend(["delta.in_proj", "delta", "delta.out_proj"]);
                }
                Mixer::Attn(at) => {
                    ops.push(hcmix(b, at.n_in, at.w_in, b.proj, 0));
                    ops.push(qsa(
                        OP_QSA,
                        b.proj,
                        0,
                        [at.k_norm, self.inv_freq, b.pos, at.kc, at.vc, at.icomp, at.itail],
                        [at.iq_norm, at.ik_norm, self.iscore],
                        0.0,
                    ));
                    ops.push(qsa(OP_QSA_SEL, b.proj, 0, [0, 0, b.pos, 0, 0, self.isel, 0], [0, 0, self.iscore], 0.0));
                    ops.push(qsa(
                        OP_QSA_ATTN,
                        b.proj,
                        b.act,
                        [at.q_norm, self.inv_freq, b.pos, at.kc, at.vc, self.isel, 0],
                        [0; 3],
                        1.0 / (d.hd as f32).sqrt(),
                    ));
                    ops.push(Op {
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
            if let Some(j) = self.cap_ids.iter().position(|&c| c == i) {
                // The mixer's input GEMV stages the hyper-connection mix and stores it.
                ops[mix_at].s[1] = b.cap + (j * d.h * 2) as u64;
            }
            ops.push(Op {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 1,
                f0: eps,
                f1: inv_n,
                x: b.yb,
                y: b.xn,
                p: [0, b.hs, l.mlp_hc.norm, 0, 0, inj, 0],
                ..Default::default()
            });
            hc_ops(&mut ops, b, &l.mlp_hc);
            labels.extend(["hc.inject", "hc.down", "hc.up"]);
            let m = &l.moe;
            ops.push(hcmix(b, m.n1, m.w1, b.proj, b.mixed));
            // The next layer's router on the streams as they are now, without this MoE and the
            // next mixer (as moepath does): most of its experts, early enough to read them.
            let guessed = guess.zip(self.layers.get(i + 1)).map(|([xn, hcd, hcu, proj], n)| {
                let g = Bufs { xn, hcd, hcu, proj, ..b.clone() };
                ops.push(Op { ty: OP_HCNORM, i0: hi, i1: nsi, i2: 3, f0: eps, y: g.xn, p: [0, b.hs, n.mlp_hc.norm, 0, 0, 0, 0], ..Default::default() });
                hc_ops(&mut ops, &g, &n.mlp_hc);
                ops.push(hcmix(&g, n.moe.n_router, n.moe.router, g.proj, 0));
                g.proj
            });
            if ask != 0 {
                ops.push(Op {
                    ty: OP_ASK,
                    i0: ne as i32,
                    i1: topk as i32,
                    i2: guess_width(topk) as i32,
                    i3: d.norm_topk as i32,
                    w: m.gate_up,
                    p: [b.proj, ask, m.down, guessed.unwrap_or(0), 0, 0, 0],
                    ..Default::default()
                });
            }
            ops.push(Op {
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
                p: [b.proj, b.route, if self.counts != 0 { self.counts + (i * ne * 4) as u64 } else { 0 }, 0, 0, 0, 0],
                ..Default::default()
            });
            ops.push(Op {
                ty: OP_MOE_DOWN,
                n: hi,
                k: d.im as i32,
                i1: topk as i32,
                i4: m.u_down,
                w: m.down,
                x: b.gu,
                y: b.ybuf,
                p: [b.proj + 2 * ne as u64, b.route, 0, 0, 0, 0, 0],
                s: [m.sh_down, 0, 0],
                ..Default::default()
            });
            let next = self.layers.get(i + 1).map_or(self.mix.norm, first_norm);
            ops.push(Op {
                ty: OP_HCNORM,
                i0: hi,
                i1: nsi,
                i2: 2,
                i3: topk as i32,
                f0: eps,
                f1: inv_n,
                x: b.ybuf,
                y: b.xn,
                p: [0, b.hs, next, b.route, b.proj + 2 * (ne + 2 * si) as u64, inj, 0],
                ..Default::default()
            });
            labels.push("moe.router");
            if guessed.is_some() {
                labels.extend(["guess.norm", "guess.down", "guess.up", "guess.router"]);
            }
            if ask != 0 {
                labels.push("moe.ssd");
            }
            labels.extend(["moe.up", "moe.down", "moe.inject"]);
        }
        let body = ops.len();
        let mix = &self.mix;
        if mix.down == 0 {
            return (ops, labels, body);
        }
        ops.push(Op {
            ty: OP_GEMV,
            in_mode: IN_PLAIN,
            out_mode: OUT_BF16,
            n: mix.n_down,
            k: nsh as i32,
            w: mix.down,
            x: b.xn,
            y: b.hcd,
            sp: mix.sp,
            part: if mix.sp > 0 { part } else { 0 },
            ..Default::default()
        });
        ops.push(Op {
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
        (ops, labels, body)
    }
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

/// A MoE layer's routed experts: where they live and the records the kernels read.
struct XLayer {
    /// Host address (copy source; 0 = in VRAM) and device address of the packed experts.
    src: usize,
    base: u64,
    /// Layout only (the bytes were uploaded).
    pack: ExpertPack,
    /// The records the kernel reads (VRAM) and their host copies.
    gu_tab: u64,
    dn_tab: u64,
    gu_rec: Vec<[u64; 6]>,
    dn_rec: Vec<[u64; 6]>,
}

/// The expert file at `path` for this checkpoint, layout and GPU; written first if there is none.
/// A layer's `small` blob (hz): per matrix, the gate_ups then the downs, the offsets of its
/// slice offsets and code table and its slices and rows (u64 [3]); padded to 256; those arrays.
fn open_expert_file(path: &Path, w: &HashMap<String, RawTensor>, enc: &Enc, c: &Config, u: (usize, usize)) -> Result<ExpertFile> {
    let (ne, h, im) = (c.num_experts, c.hidden_size, c.moe_intermediate_size);
    let names: Vec<[String; 2]> =
        (0..c.num_hidden_layers).map(|i| ["gate_up_proj", "down_proj"].map(|n| format!("model.language_model.layers.{i}.mlp.experts.{n}"))).collect();
    let get = |n: &String| w.get(n).with_context(|| format!("missing tensor {n}"));
    let mut other: Vec<&String> = w.keys().filter(|n| !n.contains(".experts.") && !n.contains("ngram_embedding")).collect();
    other.sort();
    ensure!(!other.is_empty(), "checkpoint has no model weights");
    let mut sum = 0u64;
    for n in other {
        let id = ((crc32fast::hash(n.as_bytes()) as u64) << 32) | w[n].fingerprint()? as u64;
        sum = sum.rotate_left(7).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ id;
    }
    let layout = if enc.hz { format!("hz {HZ_ROWS} {HZ_LB} {} {}", u.0, u.1) } else { "bf16".into() };
    let key = format!("qwen4 {}x{ne} {h}x{im} {sum:016x} {layout}", names.len());
    let verify = env_or("AMAF_Q4_SSD_VERIFY", 1u32) != 0;
    if path.exists() {
        let file = ExpertFile::open_with_verify(path, &key, verify)?;
        ensure!(file.layers() == names.len() && file.entries().len() == names.len() * ne, "{}: expert count mismatch", path.display());
        // The key covers the other tensors: a checkpoint may come without its experts, but those
        // it has must be the ones in the file.
        for (j, n) in names.iter().flatten().enumerate() {
            if let Some(t) = w.get(n) {
                ensure!(file.sources().get(j) == Some(&t.fingerprint()?), "{}: made from another checkpoint ({n} differs)", path.display());
            }
        }
        return Ok(file);
    }
    for n in names.iter().flatten() {
        get(n)?;
    }
    crate::runtime::note!("writing the experts to {} (once)", path.display());
    let mut out = Writer::create(path, &key, ne)?;
    for n in names.iter().flatten() {
        out.source(get(n)?.fingerprint()?);
    }
    for [gu, dn] in &names {
        let (gu, dn) = (get(gu)?.bf16()?, get(dn)?.bf16()?);
        let (sg, sd) = (2 * im * h, h * im);
        ensure!(gu.len() == ne * sg && dn.len() == ne * sd, "expert sizes");
        let (mut recs, mut small) = (vec![[0u64; 3]; 2 * ne], Vec::new());
        // A few experts at a time: the coded ones wait in host memory.
        for e0 in (0..ne).step_by(16) {
            let es: Vec<usize> = (e0..ne.min(e0 + 16)).collect();
            let part = |e: usize| (&gu[e * sg..(e + 1) * sg], &dn[e * sd..(e + 1) * sd]);
            if !enc.hz {
                for (g, d) in es.into_iter().map(part) {
                    let p = ExpertPack::new(std::iter::once(vec![bytemuck::cast_slice(g), bytemuck::cast_slice(d)]));
                    out.expert(&p.buf, p.parts[0])?;
                }
                continue;
            }
            let coded: Vec<_> = es
                .par_iter()
                .map(|&e| {
                    let (g, d) = part(e);
                    Ok((Enc::encode(g, 2 * im, h, u.0, 0)?.0, Enc::encode(d, h, im, u.1, 0)?.0))
                })
                .collect::<Result<_>>()?;
            for (e, (g, d)) in es.into_iter().zip(&coded) {
                let p = ExpertPack::new(std::iter::once(vec![bytemuck::cast_slice(&g.stream), &g.lo, bytemuck::cast_slice(&d.stream), &d.lo]));
                out.expert(&p.buf, p.parts[0])?;
                for (j, l, n) in [(e, g, 2 * im), (ne + e, d, h)] {
                    let mut put = |b: &[u8]| {
                        small.resize(small.len().next_multiple_of(256), 0u8);
                        small.extend_from_slice(b);
                        (small.len() - b.len()) as u64
                    };
                    recs[j] = [put(bytemuck::cast_slice(&l.slice_off)), put(bytemuck::cast_slice(&l.lut)), l.slices as u64 | (n as u64) << 32];
                }
            }
        }
        let mut blob = Vec::new();
        if enc.hz {
            blob.extend_from_slice(bytemuck::cast_slice(&recs));
            blob.resize(blob.len().next_multiple_of(256), 0);
            blob.extend_from_slice(&small);
        }
        out.end_layer(&blob)?;
    }
    out.finish()?;
    ExpertFile::open(path, &key)
}

/// Room for one expert: device address, host address (0 = in VRAM) and bytes.
#[derive(Clone, Copy)]
struct Slot {
    at: u64,
    host: usize,
    cap: usize,
}

/// Take the smallest free slot that holds `size` bytes.
fn take_fit(free: &mut Vec<Slot>, size: usize) -> Option<Slot> {
    let j = (0..free.len()).filter(|&j| free[j].cap >= size).min_by_key(|&j| free[j].cap)?;
    Some(free.swap_remove(j))
}

/// Expert `i` on its way into VRAM slot `to`; `out`: the expert leaving VRAM and its new home.
struct Move {
    i: usize,
    to: Slot,
    out: Option<(usize, Slot)>,
}

/// Expert cache (`--expert-cache`): VRAM slots for the experts used most of late (score = usage
/// counts decayed per step), the others in mapped host memory. An expert is in one place only:
/// one that enters VRAM trades places with one that leaves it. After each step the host reads
/// the routing counters and starts the copies of such pairs, both ways at once, on side streams
/// into spare slots, in batches of COPY_BATCH with an event each. Both experts are read from
/// where they were until their batch has landed (checked at the next update, no waiting); the
/// slots they left are the next spares. Results do not depend on the placement.
///
/// AMAF_EC_COPIES=1: host memory keeps every expert, so nothing is written back (more RAM).
struct ExpertCache {
    hz: bool,
    ne: usize,
    layers: Vec<XLayer>,
    /// Host memory keeps every expert.
    copies: bool,
    /// Per (layer, expert): its VRAM slot once its copy has landed, its slot in host memory.
    slot: Vec<Option<Slot>>,
    home: Vec<Option<Slot>>,
    /// Spare slots (none with `copies`).
    free_dev: Vec<Slot>,
    free_host: Vec<Slot>,
    /// The copies in flight (batches and their events, the batch being filled) and the experts
    /// they move.
    pending: std::collections::VecDeque<(Vec<Move>, CudaEvent)>,
    batch: Vec<Move>,
    busy: Vec<bool>,
    /// AMAF_EC_BLOCK=1: wait for every copy in flight (A/B).
    block: bool,
    /// Copies into VRAM, copies out of it.
    side: Arc<CudaStream>,
    back: Arc<CudaStream>,
    score: Vec<f32>,
    decay: f32,
    margin: f32,
    max_swaps: usize,
    swaps: u64,
}

/// Expert cache copies per event.
const COPY_BATCH: usize = 64;
/// Spare slots in VRAM and in host memory: two steps' swaps.
const SPARE: usize = 64;

pub(crate) fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Experts of the next layer that are read ahead (at most 16: OP_ASK's mailbox). Not all it will
/// use: the least likely ones are often wrong and take SSD and PCIe time from those needed
/// (Qwen4-35B, RTX 3050: 6 of 8 +7 % tok/s over 8; 12 is 16 % slower).
pub(crate) fn guess_width(topk: usize) -> usize {
    env_or("AMAF_Q4_SSD_GUESS_K", (topk * 3).div_ceil(4)).clamp(1, 16)
}

/// Where the expert cache puts every expert while the layers load.
#[derive(Default)]
struct Places {
    slot: Vec<Option<Slot>>,
    home: Vec<Option<Slot>>,
    free_dev: Vec<Slot>,
    free_host: Vec<Slot>,
    /// Slot size: the largest expert so far. The spares come last, so they hold any expert.
    stride: usize,
    dev_bytes: usize,
    host_bytes: usize,
}

impl Places {
    /// Place a layer's experts, each once: an even share of the `budget` left in VRAM, the rest
    /// in host memory. `left`: layers to go, with this one.
    fn layer(&mut self, mem: &mut Mem, pack: &ExpertPack, budget: usize, left: usize) -> Result<()> {
        let ne = pack.off.len();
        self.stride = pack.size.iter().copied().max().unwrap_or(0).next_multiple_of(256).max(self.stride);
        let n_dev = (budget.saturating_sub(self.dev_bytes) / left / self.stride.max(1)).min(ne);
        // No spares when nothing is left outside VRAM.
        let all_in = n_dev == ne && self.home.iter().all(|h| h.is_none());
        let spare = if left == 1 && !all_in { n_dev.min(SPARE) } else { 0 };
        let inside = n_dev - spare;
        let one = |e: usize| &pack.buf[pack.off[e]..pack.off[e] + pack.size[e]];
        let stride = self.stride;
        if n_dev > 0 {
            let s = mem.stream.clone();
            let mut b = s.alloc_zeros::<u8>(n_dev * stride)?;
            for e in 0..inside {
                s.memcpy_htod(one(e), &mut b.slice_mut(e * stride..e * stride + pack.size[e]))?;
            }
            let at = b.device_ptr(&s).0;
            let slots = (0..n_dev).map(|j| Slot { at: at + (j * stride) as u64, host: 0, cap: stride });
            self.slot.extend(slots.clone().take(inside).map(Some));
            self.free_dev.extend(slots.skip(inside));
            self.dev_bytes += n_dev * stride;
            mem.dev_bytes += n_dev * stride;
            mem.keep.push(Buf::Dev(b));
        }
        self.slot.resize(self.home.len() + ne, None);
        self.home.resize(self.home.len() + inside, None);
        let n_host = ne - inside + spare;
        if n_host > 0 {
            let len = n_host * stride;
            let mut parts: Vec<(usize, &[u8])> = (inside..ne).map(|e| ((e - inside) * stride, one(e))).collect();
            parts.push((len, &[]));
            let p = Pinned::from_parts(&parts)?;
            let slots = (0..n_host).map(|j| Slot { at: p.dev + (j * stride) as u64, host: p.host_ptr() as usize + j * stride, cap: stride });
            self.home.extend(slots.clone().take(ne - inside).map(Some));
            self.free_host.extend(slots.skip(ne - inside));
            self.host_bytes += len;
            mem.host_bytes += len;
            mem.keep.push(Buf::Host(p, len));
        }
        Ok(())
    }

    /// AMAF_EC_COPIES: every expert in host memory (`layers`), `budget` bytes of empty slots.
    fn copies(mem: &mut Mem, layers: &[XLayer], budget: usize) -> Result<Self> {
        let stride = layers.iter().flat_map(|l| l.pack.size.iter().copied()).max().unwrap_or(0).next_multiple_of(256).max(256);
        let home: Vec<_> = layers
            .iter()
            .flat_map(|l| l.pack.off.iter().zip(&l.pack.size).map(|(&o, &n)| Some(Slot { at: l.base + o as u64, host: l.src + o, cap: n })))
            .collect();
        let n = (budget / stride).min(home.len());
        let at = mem.zeros(n * stride, false)?.0;
        Ok(Self {
            slot: vec![None; home.len()],
            free_dev: (0..n).map(|j| Slot { at: at + (j * stride) as u64, host: 0, cap: stride }).collect(),
            stride,
            dev_bytes: n * stride,
            home,
            ..Self::default()
        })
    }
}

impl ExpertCache {
    fn new(stream: &Arc<CudaStream>, hz: bool, ne: usize, layers: Vec<XLayer>, places: Places, copies: bool) -> Result<Self> {
        let n = places.slot.len();
        let mut c = Self {
            hz,
            ne,
            layers,
            copies,
            slot: places.slot,
            home: places.home,
            free_dev: places.free_dev,
            free_host: places.free_host,
            pending: Default::default(),
            batch: Vec::new(),
            busy: vec![false; n],
            block: env_or("AMAF_EC_BLOCK", 0u32) != 0,
            side: stream.fork()?,
            back: stream.fork()?,
            score: vec![0.0; n],
            decay: env_or("AMAF_EC_DECAY", 0.95),
            margin: env_or("AMAF_EC_MARGIN", 0.5),
            max_swaps: env_or("AMAF_EC_SWAPS", 32),
            swaps: 0,
        };
        if copies {
            // Start with the same number of experts in every layer.
            let nl = c.layers.len();
            for (s, to) in std::mem::take(&mut c.free_dev).into_iter().enumerate() {
                c.start(Move { i: (s % nl) * ne + s / nl, to, out: None })?;
            }
            c.settle(stream)?;
            c.swaps = 0;
        } else {
            for i in 0..n {
                c.point(stream, i)?;
            }
            stream.synchronize()?;
        }
        Ok(c)
    }

    fn size(&self, i: usize) -> usize {
        self.layers[i / self.ne].pack.size[i % self.ne]
    }

    /// Point expert `i`'s records at where it is, ordered on `stream`.
    fn point(&mut self, stream: &CudaStream, i: usize) -> Result<()> {
        let (hz, e) = (self.hz, i % self.ne);
        let at = self.slot[i].or(self.home[i]).context("an expert without a place")?.at;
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

    /// Start the copies of `m`.
    fn start(&mut self, m: Move) -> Result<()> {
        let from = self.home[m.i].context("an expert without a home")?;
        // SAFETY: host slots are page-locked and live as long as the model; both slots hold
        // the expert; no step reads the target slot (see `update`).
        unsafe {
            cu::cuMemcpyHtoDAsync_v2(m.to.at, from.host as *const std::ffi::c_void, self.size(m.i), self.side.cu_stream()).result()?;
        }
        self.busy[m.i] = true;
        if let Some((v, h)) = m.out {
            let from = self.slot[v].context("an expert without a slot")?;
            // SAFETY: as above.
            unsafe {
                cu::cuMemcpyDtoHAsync_v2(h.host as *mut std::ffi::c_void, from.at, self.size(v), self.back.cu_stream()).result()?;
            }
            self.busy[v] = true;
        }
        self.swaps += 1;
        self.batch.push(m);
        if self.batch.len() >= COPY_BATCH {
            self.close()?;
        }
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        if !self.batch.is_empty() {
            if !self.copies {
                self.side.join(&self.back)?;
            }
            let ev = self.side.record_event(None)?;
            self.pending.push_back((std::mem::take(&mut self.batch), ev));
        }
        Ok(())
    }

    /// Point at the copies that have landed (record writes ordered on `stream`).
    fn finish(&mut self, stream: &CudaStream) -> Result<()> {
        while let Some((_, ev)) = self.pending.front() {
            if self.block {
                ev.synchronize()?;
            } else if !ev.try_is_complete()? {
                break;
            }
            let (b, _) = self.pending.pop_front().unwrap();
            for m in b {
                self.slot[m.i] = Some(m.to);
                self.busy[m.i] = false;
                self.point(stream, m.i)?;
                if !self.copies {
                    self.free_host.extend(self.home[m.i].take());
                }
                if let Some((v, h)) = m.out {
                    self.home[v] = Some(h);
                    self.free_dev.extend(self.slot[v].take());
                    self.busy[v] = false;
                    self.point(stream, v)?;
                }
            }
        }
        Ok(())
    }

    /// Wait for every copy and point at it.
    fn settle(&mut self, stream: &CudaStream) -> Result<()> {
        self.close()?;
        self.side.synchronize()?;
        self.finish(stream)
    }

    /// After `steps` steps (the GPU idle): `used` = selections per (layer, expert) since the
    /// last call. Swap the most used experts outside VRAM for the least used inside: up to
    /// max_swaps per step, at most 4 steps' worth at once, but after a batched prompt as many
    /// as updates every 16 of its tokens would have made.
    fn update(&mut self, stream: &CudaStream, used: &[u32], steps: usize) -> Result<()> {
        self.finish(stream)?;
        let d = self.decay.powi(steps as i32);
        for (sc, &u) in self.score.iter_mut().zip(used) {
            *sc = *sc * d + u as f32;
        }
        let mut k = self.max_swaps * steps.min(4).max(steps / 4);
        loop {
            let n = self.swap(stream, k)?;
            k -= n;
            // After a prompt: rounds of as many swaps as there are spares.
            if self.copies || steps <= 16 || n == 0 || k == 0 {
                return Ok(());
            }
            self.settle(stream)?;
        }
    }

    /// Start up to `k` swaps; how many.
    fn swap(&mut self, stream: &CudaStream, k: usize) -> Result<usize> {
        let k = if self.copies { k } else { k.min(self.free_dev.len()).min(self.free_host.len()) };
        let sc = &self.score;
        let mut cand: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_none() && !self.busy[i] && sc[i] > 0.0).collect();
        let mut vict: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_some() && !self.busy[i]).collect();
        let k = k.min(cand.len()).min(vict.len());
        if k == 0 {
            return Ok(0);
        }
        cand.select_nth_unstable_by(k - 1, |a, b| sc[*b].total_cmp(&sc[*a]));
        cand.truncate(k);
        cand.sort_by(|a, b| sc[*b].total_cmp(&sc[*a]));
        vict.select_nth_unstable_by(k - 1, |a, b| sc[*a].total_cmp(&sc[*b]));
        vict.truncate(k);
        vict.sort_by(|a, b| sc[*a].total_cmp(&sc[*b]));
        let mut n = 0;
        for (&c, &v) in cand.iter().zip(&vict) {
            if self.score[c] <= self.score[v] + self.margin {
                break;
            }
            let m = if self.copies {
                // v's copy is unused from the next step on (the record write is ordered before
                // it on `stream`, and this step is done), so its slot can be overwritten now.
                let to = self.slot[v].take().unwrap();
                self.point(stream, v)?;
                Move { i: c, to, out: None }
            } else {
                // The spares were left at a `finish` before this step's end: nothing reads them.
                let (nc, nv) = (self.size(c), self.size(v));
                let Some(to) = take_fit(&mut self.free_dev, nc) else { continue };
                let Some(h) = take_fit(&mut self.free_host, nv) else {
                    self.free_dev.push(to);
                    continue;
                };
                Move { i: c, to, out: Some((v, h)) }
            };
            self.start(m)?;
            n += 1;
        }
        self.close()?;
        Ok(n)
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

/// Batched prefill (`Q4Fast::feed`): per prompt token a copy of the op table on its own
/// activation buffers. A chunk's GEMVs run as pf_stage -> cuBLAS GEMM -> pf_finish (hz:
/// pf_dequant to BF16 first), OP_HCNORM for all tokens at once, DeltaNet in pf_delta, the
/// MoE grouped by expert (every selected expert read once per chunk; experts outside VRAM
/// copied by DMA into a staging region ahead of their layer), the rest (PLE, QSA) token by
/// token in mega_step.
struct Q4Pf {
    t: usize,
    blas: cudarc::cublas::CudaBlas,
    f: PfFuncs,
    ops: CudaSlice<u8>,
    /// With lanes: the runs of `ops` (first op, ops) that use caches, and whose they name.
    host: Vec<(usize, Vec<Op>)>,
    lane: usize,
    steps: Vec<PfStep>,
    cnts: CudaSlice<u32>,
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    _acts: Vec<CudaSlice<u8>>,
    /// Capture rows of the chunk's tokens (contiguous).
    cap: u64,
    /// n-gram rows per PLE layer, `emb_st` u16 per token.
    emb: Vec<CudaSlice<u16>>,
    emb_st: usize,
    /// Embedding rows, H u16 per token (`Net::embed_host`).
    erow: Option<CudaSlice<u16>>,
    /// GEMM inputs (bf16; MoE: the experts' inputs), GEMM outputs (f32), experts' down inputs.
    x: CudaSlice<u16>,
    y: CudaSlice<f32>,
    a: CudaSlice<u16>,
    /// hz: a decoded dense matrix or a batch of `wb` experts (BF16: such a batch from the SSD).
    w: CudaSlice<u16>,
    wb: usize,
    /// MoE: slots (pf_q4_group), tokens per expert, the used experts (hz).
    slot: CudaSlice<i32>,
    cnt: CudaSlice<u32>,
    list: CudaSlice<i32>,
    /// hz: the experts' records for this chunk, `[layer][gate_up | down][E]` HMat.
    prec: CudaSlice<u64>,
    /// Staging regions for experts outside VRAM (copies on `dma`); per region the event after
    /// its last use.
    regions: Vec<CudaSlice<u8>>,
    free: Vec<Option<CudaEvent>>,
    dma: Arc<CudaStream>,
}

struct PfFuncs {
    stage: CudaFunction,
    finish: CudaFunction,
    dequant: CudaFunction,
    dequant_n: CudaFunction,
    delta: CudaFunction,
    delta_ring: CudaFunction,
    par: CudaFunction,
    route: CudaFunction,
    group: CudaFunction,
    gather: CudaFunction,
    act: CudaFunction,
    scatter: CudaFunction,
    qsa_kv: CudaFunction,
    qsa_comp: CudaFunction,
    qsa_tail: CudaFunction,
    qsa_attn: CudaFunction,
}

enum PfStep {
    /// Ops `[at, at + t)`: one GEMV per token.
    Gemm { at: usize, n: i32, k: i32, w: u64, hz: Option<HzInfo> },
    /// `m` ops per token, token-major from `at`: mega_step.
    Seq { at: usize, m: usize },
    /// One OP_HCNORM per token: pf_q4_par.
    Par { at: usize },
    /// One DeltaNet op per token: pf_delta over `items`, pf_delta_ring over `conv` channels.
    Delta { at: usize, items: u32, conv: u32 },
    /// MOE_UP ops from `at`, MOE_DOWN ops from `at + t`; MoE layer `layer`.
    Moe { at: usize, layer: usize },
    /// OP_QSA, OP_QSA_SEL, OP_QSA_ATTN per token, token-major from `at`: tokens that take every
    /// group batched (pf_qsa_*), the rest in mega_step.
    Qsa { at: usize },
}

/// Host ranges (address, offset in the staging region, bytes) to copy for a layer.
type Ranges = Vec<(usize, u64, usize)>;

/// Copy `ranges` into the staging region at `region` on `dma` (after `after`); the event when done.
fn stage_copy(dma: &CudaStream, region: u64, ranges: &Ranges, after: Option<&CudaEvent>) -> Result<CudaEvent> {
    if let Some(ev) = after {
        dma.wait(ev)?;
    }
    for &(src, dst, len) in ranges {
        // SAFETY: the source is page-locked expert memory that lives as long as the model; the
        // region holds the layer's whole pack; its previous readers are done (`after`).
        unsafe {
            cu::cuMemcpyHtoDAsync_v2(region + dst, src as *const std::ffi::c_void, len, dma.cu_stream()).result()?;
        }
    }
    Ok(dma.record_event(None)?)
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
    ples: Vec<(qwen4::Ple, CudaSlice<u16>)>,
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
    /// Steps since the routing counters were last read.
    since: usize,
    /// The decode table's lm_head op (verify tables copy it per token).
    lm: Op,
    sms: u32,
    /// The decode table's activation buffers.
    acts: [u64; 11],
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

/// Speculative verify (as fast.rs `Spec`): one launch runs `t` tokens; every GEMV once over
/// all of them (weights read once, per-token sums in decode order: bit-identical results),
/// other ops token by token. Token i's activations, n-gram rows, logits and argmax partials
/// live in `region` at i * ts bytes; DeltaNet layers write per-token state snapshots and the
/// host keeps the last accepted one. The PLE conv rings and the QSA indexer tails have room
/// for rejected tokens (q4.cuh), the caches are indexed by position.
struct Q4Spec {
    t: usize,
    func: CudaFunction,
    module: Arc<CudaModule>,
    ops: CudaSlice<u8>,
    nops: i32,
    /// `ops` on the host, and the token each belongs to (None: a GEMV or DeltaNet op, for all).
    host: Vec<Op>,
    who: Vec<Option<usize>>,
    grid: u32,
    smem: u32,
    cnts: CudaSlice<u32>,
    region: CudaSlice<u16>,
    ts: usize,
    /// Byte offset of the logits in a token's region.
    logits: usize,
    /// Byte offsets of the PLE layers' n-gram rows in a token's region.
    emb_off: Vec<usize>,
    /// The embedding row's offset (`Net::embed_host`).
    erow_off: usize,
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    _part: Option<CudaSlice<f32>>,
    /// DeltaNet layers: state and ring (address, bytes), their per-token snapshots.
    snaps: Vec<(u64, usize, u64, usize, CudaSlice<u8>, CudaSlice<u8>)>,
    /// Token 0's capture rows.
    cap: u64,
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
    /// compressed K / V caches (kvz.cuh); `cache`: the experts used most of late in the expert
    /// VRAM budget, the others in host memory (`ExpertCache`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &Config,
        hz: bool,
        ctx: usize,
        mut w: HashMap<String, RawTensor>,
        experts: ExpertMem,
        cache: bool,
        kv_host: bool,
        kvz: bool,
    ) -> Result<Self> {
        Self::stage(cfg, hz, ctx, &mut w, experts, cache, kv_host, kvz, 0, 0..cfg.num_hidden_layers)
    }

    fn stage(
        cfg: &Config,
        hz: bool,
        ctx: usize,
        w: &mut HashMap<String, RawTensor>,
        experts: ExpertMem,
        cache: bool,
        kv_host: bool,
        kvz: bool,
        device: usize,
        range: std::ops::Range<usize>,
    ) -> Result<Self> {
        let cctx = CudaContext::new(device)?;
        let first = range.start == 0;
        let last = range.end == cfg.num_hidden_layers;
        let nl = range.len();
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
        let embed_host = env_or("AMAF_Q4_EMBED_HOST", 0u32) != 0;
        let head_host = env_or("AMAF_Q4_HEAD_HOST", 0u32) != 0;
        let maxt = ctx.next_multiple_of(ratio);
        let (budget_g, eps) = (c.indexer_budget / ratio, c.rms_norm_eps as f32);
        let nw = sms as usize * 16;
        let enc = Enc { hz, nw, info: RefCell::new(HashMap::new()) };
        let mut mem = Mem { stream: stream.clone(), keep: Vec::new(), dev_bytes: 0, host_bytes: 0 };
        let mut state = Vec::new();
        let p = "model.language_model";
        // One K or V cache: bf16 [nkv][maxt][hd], or KVZ (1.5 hd + 8 bytes per row).
        let kvb = kv_bytes_of(c, maxt, kvz);
        let n_attn_layers = range.clone().filter(|&l| c.is_attn(l)).count();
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
                    .filter(|(name, _)| {
                        if let Some((_, suffix)) = name.split_once(".layers.") {
                            suffix.split('.').next().and_then(|v| v.parse::<usize>().ok()).is_some_and(|i| range.contains(&i))
                        } else if name.ends_with("embed_tokens.weight") {
                            first && !embed_host
                        } else if name.as_str() == "lm_head.weight" {
                            last && !head_host
                        } else {
                            last
                        }
                    })
                    .map(|(_, t)| t.shape.iter().product::<usize>() * 2)
                    .sum();
                free.saturating_sub(reserve + other + if kv_host { 0 } else { kv_bytes })
            }
        };

        let u_up = (2 * nw).div_ceil(topk).clamp(1, 2 * im / HZ_ROWS);
        let u_down = (2 * nw).div_ceil(topk + 1).clamp(1, h / HZ_ROWS);
        let guess_next = env_or("AMAF_Q4_SSD_GUESS", 1u32) != 0;
        // Experts on the SSD, the ones used most of late in AMAF_Q4_SSD_RAM MiB of host memory.
        let mut ssd = match std::env::var_os("AMAF_Q4_SSD").filter(|v| !v.is_empty()) {
            Some(path) => {
                ensure!(first && last && !cache, "experts from the SSD: one GPU, without --expert-cache");
                let file = Arc::new(open_expert_file(Path::new(&path), w, &enc, c, (u_up, u_down))?);
                Some(SsdExperts::new(file, env_or("AMAF_Q4_SSD_RAM", 6144usize) << 20, topk, ne, guess_next)?)
            }
            None => None,
        };

        // Shared activations (bf16 unless noted).
        let n_delta = 2 * nk * dk + 2 * nv * dv + 2 * nv;
        let n_attn = nh * 2 * hd + 2 * nkv * hd + ni * di + di;
        let n1 = (ne + 2 * si + 1).next_multiple_of(HZ_ROWS);
        let ple_rows = nsh + h;
        let proj_n = n_delta.max(n_attn).max(n1).max(ple_rows).next_multiple_of(HZ_ROWS);
        let rd = 2 * c.inv_freq().len();
        let dims = Dims {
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
            proj_n,
            cap: 0,
        };
        let mut acts = [0u64; 11];
        for (a, n) in acts.iter_mut().zip(dims.buf_bytes()) {
            *a = mem.zeros(n, false)?.0;
        }
        let guess = if ssd.is_some() && guess_next {
            let n = dims.buf_bytes();
            let mut g = [0u64; 4];
            for (a, j) in g.iter_mut().zip([1, 2, 3, 5]) {
                *a = mem.zeros(n[j], false)?.0;
            }
            Some(g)
        } else {
            None
        };
        let iscore = mem.zeros(maxt / ratio * 4, false)?.0;
        let isel = mem.zeros(budget_g.max(1) * 4, false)?.0;
        let inv_freq = mem.f32s(&c.inv_freq())?;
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
        let (mut xls, mut on_dev, mut ples) = (Vec::new(), Vec::new(), Vec::new());
        let trace = std::env::var_os("AMAF_Q4_ROUTES").map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
        let counts = if cache || trace.is_some() { Some(stream.alloc_zeros::<u32>(nl * ne)?) } else { None };
        let counts_p = counts.as_ref().map_or(0, |s| s.device_ptr(&stream).0);
        let (copies, mut places) = (env_or("AMAF_EC_COPIES", 0u32) != 0, Places::default());
        let mut layers = Vec::with_capacity(nl);
        for i in range.clone() {
            let l = format!("{p}.layers.{i}");
            let ple = if c.ple_layer_ids.contains(&(i + 1)) {
                let host = qwen4::load_ple(w, &format!("{l}.ple"))?;
                let k_emb = host.key_proj.shape[1];
                let mut kv = host.key_proj.data().to_vec();
                kv.extend_from_slice(host.value_proj.data());
                let n_kv = kv.len() / k_emb;
                let (norm_key, norm_query, norm_conv, conv_w) =
                    (w1p(&host.norm_key, nsh), w1p(&host.norm_query, nsh), w1p(&host.norm_conv, nsh), host.conv_w.clone());
                ples.push((host, stream.alloc_zeros::<u16>(k_emb)?));
                Some(PleL {
                    kv: enc.mat(&mut mem, kv, k_emb, false)?,
                    n_kv: n_kv as i32,
                    k_emb: k_emb as i32,
                    norm_key: mem.f32s(&norm_key)?,
                    norm_query: mem.f32s(&norm_query)?,
                    norm_conv: mem.f32s(&norm_conv)?,
                    conv_w: mem.f32s(&conv_w)?,
                    ring: {
                        let (p, i) = mem.zeros(nsh * 16 * 4, false)?;
                        state.push((i, Q4Part::Full));
                        p
                    },
                })
            } else {
                None
            };
            let attn_hc = hc(&mut mem, w, &format!("{l}.attn_hyper_connection"), true)?;
            let mlp_hc = hc(&mut mem, w, &format!("{l}.mlp_hyper_connection"), true)?;
            let w = &mut *w;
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
                let (itail, ti) = mem.zeros((ratio + 8) * di * 2, false)?; // q4.cuh QSA_TS
                state.extend([(ki, Q4Part::Kv), (vi, Q4Part::Kv), (ii, Q4Part::Index), (ti, Q4Part::Tail)]);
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
                state.extend([(ri, Q4Part::Full), (si_, Q4Part::Full)]);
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
            let n_router = ne.next_multiple_of(HZ_ROWS);
            let (w1, router) = if guess.is_some() { enc.mat_top(&mut mem, v, h, n_router)? } else { (enc.mat(&mut mem, v, h, false)?, 0) };
            let (gu_t, dn_t) = if ssd.is_some() {
                let _ = tk(&format!("{m}.experts.gate_up_proj"));
                let _ = tk(&format!("{m}.experts.down_proj"));
                Default::default()
            } else {
                (bf(tk(&format!("{m}.experts.gate_up_proj"))?)?, bf(tk(&format!("{m}.experts.down_proj"))?)?)
            };
            ensure!(ssd.is_some() || gu_t.len() == ne * 2 * im * h && dn_t.len() == ne * h * im, "{m}: expert sizes");
            let sh_dn = bf(tk(&format!("{m}.shared_expert.down_proj.weight"))?)?;
            // The experts packed one after the other (each one copy for the expert cache), and
            // their records: HMat (hz) or one pointer per matrix (BF16).
            let (pack, mut gu_rec, mut dn_rec, sh_down) = if let Some(x) = &ssd {
                // Only the records and `small`: OP_ASK fills in the addresses.
                let mut recs = vec![[0u64; 6]; 2 * ne];
                if hz {
                    let blob = x.file().small(i)?;
                    let (head, data) = blob.split_at((2 * ne * 24).next_multiple_of(256));
                    let at = mem.put(data, false)?;
                    for (r, v) in recs.iter_mut().zip(head.as_chunks::<24>().0) {
                        let v: [u64; 3] = bytemuck::pod_read_unaligned(v);
                        *r = [0, at + v[0], 0, at + v[1], v[2], 0];
                    }
                }
                let shp = enc.mat_slices(&mut mem, &sh_dn, h, im, u_down)?;
                (ExpertPack::new(std::iter::empty()), recs[..ne].to_vec(), recs[ne..].to_vec(), shp)
            } else if hz {
                let enc_all = |t: &[u16], n: usize, k: usize, s: usize| -> Result<Vec<amafloat_core::hgemv::HgemvLayout>> {
                    t.par_chunks(n * k).map(|e| Ok(Enc::encode(e, n, k, s, 0)?.0)).collect()
                };
                let lg = enc_all(&gu_t, 2 * im, h, u_up)?;
                let ld = enc_all(&dn_t, h, im, u_down)?;
                let pack = ExpertPack::new(
                    (0..ne).map(|e| vec![bytemuck::cast_slice(&lg[e].stream), &lg[e].lo[..], bytemuck::cast_slice(&ld[e].stream), &ld[e].lo[..]]),
                );
                let all: Vec<_> = lg.iter().map(|l| (l, 2 * im)).chain(ld.iter().map(|l| (l, h))).collect();
                let small: Vec<&[u8]> = all.iter().flat_map(|(l, _)| [bytemuck::cast_slice(&l.slice_off), bytemuck::cast_slice(&l.lut)]).collect();
                let sp = mem.pack(&small, false)?;
                let recs: Vec<[u64; 6]> =
                    all.iter().enumerate().map(|(j, (l, n))| [0, sp[2 * j], 0, sp[2 * j + 1], l.slices as u64 | (*n as u64) << 32, 0]).collect();
                let shp = enc.mat_slices(&mut mem, &sh_dn, h, im, u_down)?;
                (pack, recs[..ne].to_vec(), recs[ne..].to_vec(), shp)
            } else {
                let (gb, db): (&[u8], &[u8]) = (bytemuck::cast_slice(&gu_t), bytemuck::cast_slice(&dn_t));
                let (sg, sd) = (gb.len() / ne, db.len() / ne);
                let pack = ExpertPack::new((0..ne).map(|e| vec![&gb[e * sg..(e + 1) * sg], &db[e * sd..(e + 1) * sd]]));
                (pack, vec![[0u64; 6]; ne], vec![[0u64; 6]; ne], mem.u16s(&sh_dn, false)?)
            };
            let bytes = pack.buf.len();
            // Static placement: the whole layer in VRAM or in host memory. Expert cache: every
            // expert on its own (AMAF_EC_COPIES: all in host memory, the cache's slots empty).
            let host = cache || expert_used + bytes > expert_budget;
            let moves = cache && !copies;
            if moves {
                places.layer(&mut mem, &pack, expert_budget, range.end - i)?;
            }
            let base = if moves || ssd.is_some() { 0 } else { mem.put(&pack.buf, host)? };
            let src = match (host, mem.keep.last()) {
                (true, Some(Buf::Host(pin, _))) if !moves => pin.host_ptr() as usize,
                _ => 0,
            };
            for e in 0..pack.off.len() {
                pack.point(hz, e, base + pack.off[e] as u64, &mut gu_rec[e], &mut dn_rec[e]);
            }
            let rl = if hz { 6 } else { 1 };
            let flat = |r: &[[u64; 6]]| r.iter().flat_map(|x| x[..rl].to_vec()).collect::<Vec<u64>>();
            let gate_up = mem.put(bytemuck::cast_slice(&flat(&gu_rec)), false)?;
            let down = mem.put(bytemuck::cast_slice(&flat(&dn_rec)), false)?;
            if moves {
                experts_host = places.host_bytes;
            } else if host {
                experts_host += bytes;
            } else {
                expert_used += bytes;
                experts_dev += bytes;
            }
            xls.push(XLayer { src, base, pack: ExpertPack { buf: Vec::new(), ..pack }, gu_tab: gate_up, dn_tab: down, gu_rec, dn_rec });
            on_dev.push(!host && ssd.is_none());
            let moe = Moe { w1, n1: n1 as i32, router, n_router: n_router as i32, gate_up, down, sh_down, u_up: u_up as i32, u_down: u_down as i32 };
            layers.push(Layer { ple, attn_hc, mixer, mlp_hc, moe });
        }
        let ecache = if cache {
            if copies {
                places = Places::copies(&mut mem, &xls, expert_budget)?;
            }
            experts_dev = places.dev_bytes;
            Some(ExpertCache::new(&stream, hz, ne, std::mem::take(&mut xls), places, copies)?)
        } else {
            None
        };
        if let Some(x) = &ssd {
            experts_host = x.host_bytes();
            mem.host_bytes += experts_host;
        }
        let routes = counts.map(|counts| Routes { counts, prev: vec![0; nl * ne], ne, on_dev, hits: 0, reads: 0, trace });
        let embed_t = if first { Some(rm(w, &format!("{p}.embed_tokens.weight"))?) } else { None };
        let (embed, erow) = match embed_t {
            Some(t) if embed_host => (0, Some((qwen4::W::new_rows(t)?, stream.alloc_zeros::<u16>(h)?))),
            Some(t) => (enc.mat(&mut mem, bf(t)?, h, true)?, None),
            None => (0, None),
        };
        let lm_head = if last { enc.mat_in(&mut mem, bf(rm(w, "lm_head.weight")?)?, h, false, head_host)? } else { 0 };
        let mix = if last {
            hc(&mut mem, w, &format!("{p}.hyper_connection_mixer"), false)?
        } else {
            // The MoE injection also normalizes the streams for the next
            // layer. Keep that small norm here and send both hs and xn.
            let next = range.end;
            let norm = if c.ple_layer_ids.contains(&(next + 1)) { "ple.norm_query" } else { "attn_hyper_connection.hc_norm" };
            let name = format!("{p}.layers.{next}.{norm}.weight");
            let scale = w.get(&name).with_context(|| format!("missing {name}"))?.f32()?;
            Hc { norm: mem.f32s(&w1p(&scale, nsh))?, down: 0, up: 0, n_down: 0, sp: 0 }
        };

        // ---- op table ----
        let (tok_p, pos_p) = (tok.device_ptr(&stream).0, pos.device_ptr(&stream).0);
        let logits_p = logits.device_ptr(&stream).0;
        let (hi, nsi, inv_n) = (h as i32, ns as i32, 1.0 / ns as f32);
        let part = mem.zeros(4096 * (1 + 64 * HZ_ROWS) * 4, false)?.0;
        let net = Net {
            d: dims,
            layers,
            mix,
            embed,
            embed_host: erow.is_some(),
            inv_freq,
            ask: ssd.as_ref().map_or(0, |x| x.mailbox()),
            guess,
            iscore,
            isel,
            part,
            counts: counts_p,
            cap_ids: Vec::new(),
        };
        let mut bufs = Bufs::of(acts, tok_p, pos_p, ples.iter().map(|(_, e): &(qwen4::Ple, CudaSlice<u16>)| e.device_ptr(&stream).0).collect());
        bufs.erow = erow.as_ref().map_or(0, |(_, e)| e.device_ptr(&stream).0);
        let (mut ops, mut labels, _) = net.ops(&bufs);
        let (xn, hcu) = (bufs.xn, bufs.hcu);

        // Kernel and grid.
        let name = format!("mega{}_q4{}", if hz { "_hz" } else { "" }, if kvz { "_kvz" } else { "" });
        let ptx = fast::mega_ptx(&name).with_context(|| format!("no megakernel build {name}"))?;
        let alt = std::env::var("AMAF_MEGA_PTX").ok().map(std::fs::read_to_string).transpose()?;
        let module = fast::load_ptx(&cctx, alt.as_deref().unwrap_or(ptx))?;
        // KVZ: a step writes one k and one v row per kv head and attention layer (raw rows of
        // hd / 8 units when they overflow).
        let kvz = if kvz {
            let step = n_attn_layers * nkv * 2 * hd / 8;
            let mut k = KvzPool::new(&stream, step, (step * 64).max(1))?;
            k.add_module(&stream, module.clone())?;
            Some(k)
        } else {
            None
        };
        let func = module.load_function("mega_step")?;
        let kc = |k: usize| k / 8;
        let hz_row = 32 * 4 * ((HZ_EVERY * kc(h)).div_ceil(32) * 2 + 5) + 512;
        let tmax = budget_g * ratio + ratio;
        let smem = [
            nsh * 4,                    // GEMV input (hc down)
            h * 6 + hz_row,             // seed (row decode)
            8 * h,                      // PLE
            h * 4 + 4096,               // MoE up
            (topk + 1) * im * 4 + 4096, // MoE down
            (256 + ni * di) * 4,        // QSA index
            (512 + 2 * tmax) * 4,       // QSA attention
            (512 + 64 + 2048) * 4,      // DeltaNet (as fast.rs)
            net.layers.iter().filter_map(|l| l.ple.as_ref()).map(|p| p.k_emb as usize * 4).max().unwrap_or(0),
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
        ops.push(Op {
            ty: OP_GEMV,
            in_mode: IN_HCMIX,
            out_mode: OUT_LOGITS,
            n: c.vocab_size as i32,
            k: hi,
            i0: nsi,
            f1: inv_n,
            w: lm_head,
            x: hcu,
            y: logits_p,
            p: [tok_p, pos_p, 0, pv, pi, done, 0],
            s: [xn, 0, 0],
            ..Default::default()
        });
        labels.push("lm_head");
        let lm = *ops.last().unwrap();
        if !last {
            *ops.last_mut().unwrap() = Op { ty: OP_FEED, p: [tok_p, pos_p, 0, 0, 0, 0, 0], ..Default::default() };
            *labels.last_mut().unwrap() = "advance";
        }
        let profile = std::env::var_os("AMAF_Q4_PROFILE").is_some();
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops.as_slice())) };
        let ops_d = stream.clone_htod(bytes)?;
        let mut pre = ops[..ops.len() - 1].to_vec();
        pre.push(Op { ty: OP_FEED, p: [tok_p, pos_p, 0, 0, 0, 0, 0], ..Default::default() });
        // SAFETY: as above.
        let pre_bytes = unsafe { std::slice::from_raw_parts(pre.as_ptr() as *const u8, std::mem::size_of_val(pre.as_slice())) };
        let pre_d = stream.clone_htod(pre_bytes)?;
        // AMAF_Q4_SSD_VRAM=<MiB>: VRAM for the experts used most and those on their way.
        let vram = env_or("AMAF_Q4_SSD_VRAM", 0.0f64);
        if let Some(x) = ssd.as_mut().filter(|_| vram > 0.0) {
            experts_dev = x.add_vram(&stream, (vram * (1 << 20) as f64) as usize)?;
            mem.dev_bytes += experts_dev;
        }
        Ok(Self {
            net,
            module,
            hzinfo: enc.info.into_inner(),
            xl: xls,
            pf: None,
            pf_tried: false,
            kvz,
            stream: stream.clone(),
            func,
            nops: ops.len() as i32,
            cnts: stream.alloc_zeros(ops.len())?,
            ops: ops_d,
            pre_ops: pre_d,
            pre_nops: pre.len() as i32,
            host: [ops, pre],
            grid,
            smem,
            bar: stream.alloc_zeros(1)?,
            bar_base: 0,
            tok,
            pos,
            logits,
            state,
            ples,
            erow,
            ple_ctx: [c.eos(); 2],
            eos: c.eos(),
            hpn: c.heads_per_ngram,
            host_pos: 0,
            maxt,
            last: None,
            times: if profile { Some(stream.alloc_zeros::<u64>(labels.len() + 1)?) } else { None },
            prof: vec![(0.0, 0); labels.len()],
            labels,
            experts_dev,
            experts_host,
            routes,
            cache: ecache,
            ssd: ssd.take(),
            since: 0,
            lm,
            sms,
            acts,
            dflash: None,
            cap_step: None,
            spec: None,
            spec_tried: false,
            lanes: None,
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
    /// the last skips lm_head and the host round trip; from AMAF_Q4_PF_MIN (64) of them they
    /// run batched (`Q4Pf`, AMAF_PREFILL=0: never).
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty chunk");
        let (head, last) = ids.split_at(ids.len() - 1);
        let batched = self.times.is_none() && head.len() >= env_or("AMAF_Q4_PF_MIN", 64usize) && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0");
        // The VRAM of the experts from the SSD serves the batched prompt meanwhile: it reads them
        // from host memory, once per chunk.
        let lent = if batched && let Some(x) = &mut self.ssd {
            self.stream.synchronize()?;
            let n = x.drop_vram();
            // Freed in stream order: free for others once the stream has got there.
            self.stream.synchronize()?;
            n
        } else {
            0
        };
        if lent > 0 {
            self.pf_tried = false;
        }
        if batched && self.pf.is_none() && !self.pf_tried {
            self.pf_tried = true;
            if let Err(e) = self.prefill_setup() {
                crate::runtime::note!("batched prefill off ({e:#}): prompts run token by token");
            }
        }
        if batched && let Some(t) = self.pf.as_ref().map(|p| p.t) {
            ensure!(self.host_pos + ids.len() <= self.maxt, "context limit {} reached", self.maxt);
            // Equal chunks: every chunk reads the experts once.
            let nc = head.len().div_ceil(t);
            for c in head.chunks(head.len().div_ceil(nc)) {
                self.prefill_chunk(c)?;
            }
            self.take_back(lent)?;
            return self.step(Some(last[0]));
        }
        self.take_back(lent)?;
        if self.times.is_none() {
            // Expert cache: learn from the prompt too, every AMAF_EC_PREFILL tokens.
            let every = if self.cache.is_some() { env_or("AMAF_EC_PREFILL", 16usize).max(1) } else { usize::MAX };
            for (j, &t) in head.iter().enumerate() {
                self.launch(t, true)?;
                if (j + 1) % every == 0 {
                    self.after_step()?;
                }
            }
        } else {
            for &t in head {
                self.step(Some(t))?;
            }
        }
        self.step(Some(last[0]))
    }

    /// After a batched prompt: `lent` bytes of VRAM for the experts from the SSD again.
    fn take_back(&mut self, lent: usize) -> Result<()> {
        let Some(x) = self.ssd.as_mut().filter(|_| lent > 0) else { return Ok(()) };
        self.stream.synchronize()?;
        self.pf = None;
        self.stream.synchronize()?;
        let free = self._ctx.mem_get_info()?.0.saturating_sub(16 << 20);
        // Without it the kernel reads them from host memory: slower, the same results.
        if let Err(e) = x.add_vram(&self.stream, lent.min(free)) {
            crate::runtime::note!("no VRAM for experts after the prompt ({e:#}): they stay in host memory");
        }
        Ok(())
    }

    fn xls(&self) -> &[XLayer] {
        self.cache.as_ref().map_or(&self.xl, |c| &c.layers)
    }

    /// Set up batched prefill: chunks of up to AMAF_PREFILL_T tokens (default 2048, halved
    /// while the buffers would take more than half the free VRAM), staging regions for the
    /// experts outside VRAM (two, or one when two do not fit).
    fn prefill_setup(&mut self) -> Result<()> {
        ensure!(self.ssd.as_ref().is_none_or(|x| x.holds_a_layer()), "no host memory for a layer's experts from the SSD");
        let s = self.stream.clone();
        fast::check_bf16_gemm(&self._ctx, &s)?;
        let d = self.net.d;
        let (h, topk, im) = (d.h, d.topk, d.im);
        let hz = !self.hzinfo.is_empty();
        let dummy = Bufs { emb: vec![0; self.ples.len()], ..Default::default() };
        let (one, _, body) = self.net.ops_ask(&dummy, 0, None);
        let one = &one[..body];
        let gemms = || one.iter().filter(|o| o.ty == OP_GEMV);
        let kmax = gemms().map(|o| o.k as usize).max().unwrap_or(0);
        let nmax = gemms().map(|o| o.n as usize).max().unwrap_or(0);
        let ssd = self.ssd.is_some();
        let wb = if hz || ssd { env_or("AMAF_Q4_PF_WB", 16usize).max(1) } else { 0 };
        let mut wmax = if hz { gemms().filter_map(|o| self.hzinfo.get(&o.w)).map(|&(_, r, k, _)| r * k).max().unwrap_or(0).max(h * im) } else { 0 };
        if hz || ssd {
            wmax = wmax.max(wb * 2 * im * h);
        }
        // Staging regions.
        let region = self.xls().iter().map(|l| l.pack.off.last().unwrap_or(&0) + l.pack.size.last().unwrap_or(&0)).max().unwrap_or(0);
        let staged = self.cache.is_some() || self.xl.iter().any(|l| l.src != 0);
        let free = self._ctx.mem_get_info()?.0;
        // AMAF_Q4_PF_REGIONS=1: one staging region (tests; copies then wait for the previous layer).
        let nreg = if !staged {
            0
        } else if 2 * region <= free / 2 {
            env_or("AMAF_Q4_PF_REGIONS", 2usize).clamp(1, 2)
        } else {
            1
        };
        ensure!(nreg * region + (256 << 20) < free, "no VRAM for an expert staging region ({} MiB)", region >> 20);
        let free = free - nreg * region;
        // Per token.
        let strides = d.buf_bytes().map(|b| b.next_multiple_of(256));
        let emb_st = self.ples.iter().map(|(_, e)| e.len().next_multiple_of(128)).max().unwrap_or(0);
        let (xw, yw, aw) = (kmax.max(topk * h), nmax.max(topk * 2 * im).max((topk + 1) * h), (topk + 1) * im);
        let per_tok = strides.iter().sum::<usize>()
            + emb_st * 2 * self.ples.len()
            + if self.erow.is_some() { h * 2 } else { 0 }
            + 8
            + std::mem::size_of_val(one)
            + xw * 2
            + yw * 4
            + aw * 2
            + topk * 4;
        let fixed = wmax * 2 + (64 << 20);
        let mut t: usize = env_or("AMAF_PREFILL_T", 2048usize).max(1);
        while t > 16 && t * per_tok + fixed > free / 2 {
            t /= 2;
        }
        ensure!(t * per_tok + fixed <= free, "not enough free VRAM");
        let mut acts = Vec::new();
        for &st in &strides {
            acts.push(s.alloc_zeros::<u8>(t * st)?);
        }
        let tok = s.alloc_zeros::<u32>(t)?;
        let pos = s.alloc_zeros::<i32>(t)?;
        let erow = if self.erow.is_some() { Some(s.alloc_zeros::<u16>(t * h)?) } else { None };
        let erow_p = erow.as_ref().map_or(0, |e| e.device_ptr(&s).0);
        let mut emb = Vec::new();
        for _ in &self.ples {
            emb.push(s.alloc_zeros::<u16>(t * emb_st)?);
        }
        let base: Vec<u64> = acts.iter().map(|a| a.device_ptr(&s).0).collect();
        let (tok_p, pos_p) = (tok.device_ptr(&s).0, pos.device_ptr(&s).0);
        let emb_p: Vec<u64> = emb.iter().map(|e| e.device_ptr(&s).0).collect();
        let tables: Vec<Vec<Op>> = (0..t)
            .map(|i| {
                let a: [u64; 11] = std::array::from_fn(|k| base[k] + (i * strides[k]) as u64);
                let mut b = Bufs::of(a, tok_p + 4 * i as u64, pos_p + 4 * i as u64, emb_p.iter().map(|&e| e + (i * emb_st * 2) as u64).collect());
                b.cap = base[11] + (i * strides[11]) as u64;
                b.erow = erow_p + (i * h * 2) as u64;
                let mut o = self.net.ops_ask(&b, 0, None).0;
                o.truncate(body);
                o
            })
            .collect();
        let (mut flat, mut steps) = (Vec::<Op>::new(), Vec::new());
        let (mut seqmax, mut layer, mut i) = (0usize, 0usize, 0usize);
        let batched = |ty: i32| matches!(ty, OP_GEMV | OP_HCNORM | OP_DELTA | OP_MOE_UP);
        while i < body {
            let o = tables[0][i];
            let at = flat.len();
            let col = |flat: &mut Vec<Op>, i: usize| flat.extend(tables.iter().map(|tb| tb[i]));
            match o.ty {
                OP_GEMV => {
                    let hzi = self.hzinfo.get(&o.w).copied();
                    if let Some((_, rows, k, _)) = hzi {
                        ensure!(k == o.k as usize && rows >= o.n as usize, "prefill: op {i} shape");
                    }
                    ensure!(hz == hzi.is_some(), "prefill: op {i} has an unknown matrix");
                    steps.push(PfStep::Gemm { at, n: o.n, k: o.k, w: o.w, hz: hzi });
                    col(&mut flat, i);
                    i += 1;
                }
                OP_HCNORM => {
                    steps.push(PfStep::Par { at });
                    col(&mut flat, i);
                    i += 1;
                }
                OP_DELTA => {
                    steps.push(PfStep::Delta { at, items: (o.i0 * 4) as u32, conv: ((2 * o.i1 + o.i0) * 128) as u32 });
                    col(&mut flat, i);
                    i += 1;
                }
                OP_MOE_UP => {
                    ensure!(tables[0][i + 1].ty == OP_MOE_DOWN, "prefill: MOE_UP without MOE_DOWN");
                    steps.push(PfStep::Moe { at, layer });
                    col(&mut flat, i);
                    col(&mut flat, i + 1);
                    layer += 1;
                    i += 2;
                }
                _ => {
                    let j = (i..body).find(|&j| batched(tables[0][j].ty)).unwrap_or(body);
                    let qsa = j == i + 3 && [OP_QSA, OP_QSA_SEL, OP_QSA_ATTN].iter().enumerate().all(|(k, &ty)| tables[0][i + k].ty == ty);
                    steps.push(if qsa { PfStep::Qsa { at } } else { PfStep::Seq { at, m: j - i } });
                    for tb in &tables {
                        flat.extend_from_slice(&tb[i..j]);
                    }
                    seqmax = seqmax.max((j - i) * t);
                    i = j;
                }
            }
        }
        let m = &self.module;
        let f = PfFuncs {
            stage: m.load_function("pf_stage")?,
            finish: m.load_function("pf_finish")?,
            dequant: m.load_function("pf_dequant")?,
            dequant_n: m.load_function("pf_dequant_n")?,
            delta: m.load_function("pf_delta")?,
            delta_ring: m.load_function("pf_delta_ring")?,
            par: m.load_function("pf_q4_par")?,
            route: m.load_function("pf_q4_route")?,
            group: m.load_function("pf_q4_group")?,
            gather: m.load_function("pf_q4_gather")?,
            act: m.load_function("pf_q4_act")?,
            scatter: m.load_function("pf_q4_scatter")?,
            qsa_kv: m.load_function("pf_qsa_kv")?,
            qsa_comp: m.load_function("pf_qsa_comp")?,
            qsa_tail: m.load_function("pf_qsa_tail")?,
            qsa_attn: m.load_function("pf_qsa_attn")?,
        };
        for g in [&f.stage, &f.par, &f.qsa_kv, &f.qsa_comp, &f.qsa_attn] {
            g.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.smem as i32)?;
        }
        let mut regions = Vec::new();
        for _ in 0..nreg {
            regions.push(s.alloc_zeros::<u8>(region)?);
        }
        let nl = self.net.layers.len();
        // (Whatever lane is live, `net` names the caches of lane 0.)
        let host = if self.lanes.is_some() {
            let runs = steps.iter().filter_map(|st| match *st {
                PfStep::Delta { at, .. } => Some((at, t)),
                PfStep::Qsa { at } => Some((at, 3 * t)),
                PfStep::Seq { at, m } => Some((at, m * t)),
                _ => None,
            });
            runs.map(|(at, n)| (at, flat[at..at + n].to_vec())).collect()
        } else {
            Vec::new()
        };
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, std::mem::size_of_val(flat.as_slice())) };
        if std::env::var_os("AMAF_PF_PROF").is_some() {
            eprintln!("q4 prefill: chunk {t}, {} steps, staging {nreg} x {} MiB, {} MiB per token", steps.len(), region >> 20, per_tok >> 10 >> 10);
        }
        self.pf = Some(Q4Pf {
            t,
            blas: cudarc::cublas::CudaBlas::new(s.clone())?,
            f,
            ops: s.clone_htod(bytes)?,
            host,
            lane: 0,
            steps,
            cnts: s.alloc_zeros(seqmax.max(1))?,
            tok,
            pos,
            _acts: acts,
            cap: base[11],
            emb,
            emb_st,
            erow,
            x: s.alloc_zeros(t * xw)?,
            y: s.alloc_zeros(t * yw)?,
            a: s.alloc_zeros(t * aw)?,
            w: s.alloc_zeros(wmax.max(1))?,
            wb,
            slot: s.alloc_zeros(t * topk)?,
            cnt: s.alloc_zeros(d.ne)?,
            list: s.alloc_zeros(d.ne)?,
            prec: s.alloc_zeros(if hz { nl * 2 * d.ne * 6 } else { 1 })?,
            free: (0..nreg).map(|_| None).collect(),
            regions,
            dma: s.fork()?,
        });
        Ok(())
    }

    /// Where every expert is for the next chunk: its records (`[layer][gate_up | down][E]`;
    /// experts outside VRAM pointed at the staging region of their layer) and, per layer with
    /// such experts in order, the host ranges to copy (region = index % regions).
    fn expert_plan(&self) -> (Vec<[u64; 6]>, Vec<(usize, Ranges)>) {
        let pf = self.pf.as_ref().unwrap();
        let hz = !self.hzinfo.is_empty();
        let ne = self.net.d.ne;
        let (mut recs, mut plan) = (Vec::new(), Vec::new());
        for (li, l) in self.xls().iter().enumerate() {
            let resident = |e: usize| match &self.cache {
                Some(c) => c.slot[li * ne + e].is_some(),
                None => l.src == 0,
            };
            let (mut gu, mut dn) = (l.gu_rec.clone(), l.dn_rec.clone());
            let mut ranges: Ranges = Vec::new();
            if (0..ne).any(|e| !resident(e)) {
                let region = pf.regions[plan.len() % pf.regions.len()].device_ptr(&self.stream).0;
                for e in (0..ne).filter(|&e| !resident(e)) {
                    let (off, size) = (l.pack.off[e], l.pack.size[e]);
                    l.pack.point(hz, e, region + off as u64, &mut gu[e], &mut dn[e]);
                    let src = match &self.cache {
                        Some(c) => c.home[li * ne + e].expect("an expert outside VRAM has a home").host,
                        None => l.src + off,
                    };
                    // One copy for neighbours on both sides (with their padding).
                    match ranges.last_mut() {
                        Some(r) if e > 0 && !resident(e - 1) && src.wrapping_sub(r.0) == off - r.1 as usize => r.2 = off + size - r.1 as usize,
                        _ => ranges.push((src, off as u64, size)),
                    }
                }
                plan.push((li, ranges));
            }
            recs.extend(gu);
            recs.extend(dn);
        }
        (recs, plan)
    }

    /// Run a prompt chunk batched (no logits): caches and states advance by `ids.len()`.
    fn prefill_chunk(&mut self, ids: &[u32]) -> Result<()> {
        use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
        let n = ids.len();
        let p0 = self.host_pos;
        ensure!(p0 + n <= self.maxt, "context limit {} reached", self.maxt);
        self.prefill_lane()?;
        let s = self.stream.clone();
        let d = self.net.d;
        let (h, topk, im, ne) = (d.h, d.topk, d.im, d.ne);
        let hz = !self.hzinfo.is_empty();
        // KVZ: room for the chunk's worst case (set to the real use after it).
        if let Some(k) = self.kvz.as_mut() {
            let need = k.step * n;
            k.reserve(&s, need)?;
        }
        // The tokens, positions and n-gram rows.
        let mut ctxs = Vec::with_capacity(n);
        let mut ctx = self.ple_ctx;
        for &t in ids {
            ctxs.push(ctx);
            ctx = [ctx[1], t];
        }
        {
            let pf = self.pf.as_mut().unwrap();
            s.memcpy_htod(ids, &mut pf.tok.slice_mut(0..n))?;
            let posv: Vec<i32> = (0..n).map(|i| (p0 + i) as i32).collect();
            s.memcpy_htod(&posv, &mut pf.pos.slice_mut(0..n))?;
            if let (Some((w, _)), Some(e)) = (&self.erow, pf.erow.as_mut()) {
                let mut rows = Vec::with_capacity(n * h);
                for &t in ids {
                    rows.extend_from_slice(&w.row(t as usize)?);
                }
                s.memcpy_htod(&rows, &mut e.slice_mut(0..n * h))?;
            }
            let st = pf.emb_st;
            for ((p, _), e) in self.ples.iter().zip(pf.emb.iter_mut()) {
                let rows = (0..n)
                    .into_par_iter()
                    .map(|i| -> Result<Vec<u16>> {
                        let mut v = Vec::with_capacity(st);
                        for r in p.ids(ctxs[i], ids[i], self.eos, self.hpn) {
                            v.extend_from_slice(&p.row(r)?);
                        }
                        v.resize(st, 0);
                        Ok(v)
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                s.memcpy_htod(&rows, &mut e.slice_mut(0..rows.len()))?;
            }
        }
        // Experts: copies in flight first.
        if let Some(c) = self.cache.as_mut() {
            c.finish(&s)?;
        }
        let (mut recs, plan) = self.expert_plan();
        if let Some(x) = &mut self.ssd {
            x.pass(n);
        }
        let pf = self.pf.as_mut().unwrap();
        if hz {
            let flat: Vec<u64> = recs.iter().flatten().copied().collect();
            s.memcpy_htod(&flat, &mut pf.prec.slice_mut(0..flat.len()))?;
        }
        let nreg = pf.regions.len();
        let mut lq = vec![None; self.net.layers.len()];
        for (q, (l, _)) in plan.iter().enumerate() {
            lq[*l] = Some(q);
        }
        let region = |pf: &Q4Pf, q: usize| pf.regions[q % nreg].device_ptr(&s).0;
        let mut ready: Vec<Option<CudaEvent>> = (0..plan.len()).map(|_| None).collect();
        for q in 0..plan.len().min(nreg) {
            ready[q] = Some(stage_copy(&pf.dma, region(pf, q), &plan[q].1, pf.free[q % nreg].as_ref())?);
        }

        let t = pf.t;
        let ops0 = pf.ops.device_ptr(&s).0;
        let osz = std::mem::size_of::<Op>() as u64;
        let (x, y, a, wbuf) = (pf.x.device_ptr(&s).0, pf.y.device_ptr(&s).0, pf.a.device_ptr(&s).0, pf.w.device_ptr(&s).0);
        let (slot, cnt, list, prec) = (pf.slot.device_ptr(&s).0, pf.cnt.device_ptr(&s).0, pf.list.device_ptr(&s).0, pf.prec.device_ptr(&s).0);
        let handle = *pf.blas.handle();
        // C[n][m] (f32, column-major m x n) = W[m][k] (bf16 rows) . X[n][k].
        let gemm = |w: u64, m: i32, nn: i32, k: i32, xp: u64, yp: u64| -> Result<()> {
            let (one, zero) = (1.0f32, 0.0f32);
            // SAFETY: pointers to device buffers of at least these sizes.
            unsafe {
                cudarc::cublas::result::gemm_ex(
                    handle,
                    cublasOperation_t::CUBLAS_OP_T,
                    cublasOperation_t::CUBLAS_OP_N,
                    m,
                    nn,
                    k,
                    &one as *const f32 as *const _,
                    w as *const _,
                    cudaDataType::CUDA_R_16BF,
                    k,
                    xp as *const _,
                    cudaDataType::CUDA_R_16BF,
                    k,
                    &zero as *const f32 as *const _,
                    yp as *mut _,
                    cudaDataType::CUDA_R_32F,
                    m,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )?;
            }
            Ok(())
        };
        let dq_blocks = |slices: usize| ((slices * 32 * HZ_ROWS) as u32).div_ceil(128);
        let prof = std::env::var_os("AMAF_PF_PROF").is_some();
        let mut acc = [0f64; 9];
        let ev = |s: &Arc<CudaStream>| -> Result<Option<CudaEvent>> {
            Ok(if prof { Some(s.record_event(Some(cu::CUevent_flags::CU_EVENT_DEFAULT))?) } else { None })
        };
        let mut lastev = ev(&s)?;
        macro_rules! tick {
            ($i:expr) => {
                if prof {
                    let e = ev(&s)?;
                    acc[$i] += lastev.as_ref().unwrap().elapsed_ms(e.as_ref().unwrap())? as f64;
                    lastev = e;
                }
            };
        }
        let cfg = |g: (u32, u32), b: u32, sm: u32| LaunchConfig { grid_dim: (g.0, g.1, 1), block_dim: (b, 1, 1), shared_mem_bytes: sm };
        let nt = n as i32;
        // AMAF_Q4_PF_QSA=0: QSA token by token (A/B).
        let qsa_on = std::env::var("AMAF_Q4_PF_QSA").map_or(true, |v| v != "0");
        for st in &pf.steps {
            match *st {
                PfStep::Gemm { at, n: rows, k, w, hz: hzi } => {
                    let ops = ops0 + at as u64 * osz;
                    // SAFETY (launches below): arguments match the kernels; the tables point at live buffers.
                    unsafe { s.launch_builder(&pf.f.stage).arg(&ops).arg(&x).launch(cfg((n as u32, 1), 256, self.smem))? };
                    tick!(0);
                    let wd = match hzi {
                        None => w,
                        Some((sl, _, _, split)) => {
                            let sp = split as i32;
                            unsafe { s.launch_builder(&pf.f.dequant).arg(&w).arg(&k).arg(&sp).arg(&wbuf).launch(cfg((dq_blocks(sl), 1), 128, 0))? };
                            tick!(1);
                            wbuf
                        }
                    };
                    gemm(wd, rows, nt, k, x, y)?;
                    tick!(2);
                    unsafe { s.launch_builder(&pf.f.finish).arg(&ops).arg(&y).arg(&rows).launch(cfg(((rows as u32).div_ceil(256), n as u32), 256, 0))? };
                    tick!(3);
                }
                PfStep::Seq { at, m: per } => {
                    let ops = ops0 + at as u64 * osz;
                    let nops = (per * n) as i32;
                    let null = 0u64;
                    unsafe {
                        let mut b = s.launch_builder(&self.func);
                        b.arg(&ops).arg(&nops).arg(&mut self.bar).arg(&self.bar_base).arg(&null).arg(&mut pf.cnts);
                        b.launch_cooperative(cfg((self.grid, 1), 256, self.smem))?;
                    }
                    self.bar_base += (nops as u64 - 1) * self.grid as u64;
                    tick!(4);
                }
                PfStep::Qsa { at } => {
                    let ops = ops0 + at as u64 * osz;
                    // Tokens with nc = (pos + 1) / R <= B attend to every complete group.
                    let (r, b) = (d.ratio, d.budget_g);
                    let j0 = if qsa_on { n.min(((b + 1) * r - 1).saturating_sub(p0)) } else { 0 };
                    let st = 3i32;
                    if j0 > 0 {
                        let (g0, g1) = (p0 / r, (p0 + j0) / r);
                        let (j0i, g0i) = (j0 as i32, g0 as i32);
                        unsafe {
                            s.launch_builder(&pf.f.qsa_kv).arg(&ops).arg(&st).launch(cfg((d.nkv as u32, j0 as u32), 256, self.smem))?;
                            if g1 > g0 {
                                s.launch_builder(&pf.f.qsa_comp).arg(&ops).arg(&st).arg(&g0i).launch(cfg(((g1 - g0) as u32, 1), 256, self.smem))?;
                            }
                            s.launch_builder(&pf.f.qsa_tail).arg(&ops).arg(&st).arg(&j0i).launch(cfg((1, 1), 256, 0))?;
                            s.launch_builder(&pf.f.qsa_attn).arg(&ops).arg(&st).launch(cfg((d.nh as u32, j0 as u32), 256, self.smem))?;
                        }
                    }
                    if j0 < n {
                        let ops = ops + (3 * j0) as u64 * osz;
                        let nops = (3 * (n - j0)) as i32;
                        let null = 0u64;
                        unsafe {
                            let mut b = s.launch_builder(&self.func);
                            b.arg(&ops).arg(&nops).arg(&mut self.bar).arg(&self.bar_base).arg(&null).arg(&mut pf.cnts);
                            b.launch_cooperative(cfg((self.grid, 1), 256, self.smem))?;
                        }
                        self.bar_base += (nops as u64 - 1) * self.grid as u64;
                    }
                    tick!(4);
                }
                PfStep::Par { at } => {
                    let ops = ops0 + at as u64 * osz;
                    unsafe { s.launch_builder(&pf.f.par).arg(&ops).launch(cfg((d.ns as u32, n as u32), 256, self.smem))? };
                    tick!(5);
                }
                PfStep::Delta { at, items, conv } => {
                    let ops = ops0 + at as u64 * osz;
                    unsafe {
                        s.launch_builder(&pf.f.delta).arg(&ops).arg(&nt).launch(cfg((items, 1), 256, 0))?;
                        s.launch_builder(&pf.f.delta_ring).arg(&ops).arg(&nt).launch(cfg((conv.div_ceil(256), 1), 256, 0))?;
                    }
                    tick!(5);
                }
                PfStep::Moe { at, layer } => {
                    let (up, dn) = (ops0 + at as u64 * osz, ops0 + (at + t) as u64 * osz);
                    let moe = &self.net.layers[layer].moe;
                    unsafe {
                        s.launch_builder(&pf.f.route).arg(&up).launch(cfg((n as u32, 1), 256, 0))?;
                        s.launch_builder(&pf.f.group).arg(&up).arg(&nt).arg(&cnt).arg(&slot).launch(cfg((1, 1), 1024, 0))?;
                    }
                    let counts = s.clone_dtoh(&pf.cnt)?;
                    let tk = n * topk;
                    unsafe { s.launch_builder(&pf.f.gather).arg(&up).arg(&slot).arg(&x).launch(cfg((tk as u32, 1), 128, 0))? };
                    tick!(6);
                    let q = lq[layer];
                    if let Some(q) = q {
                        s.wait(ready[q].as_ref().unwrap())?;
                    }
                    tick!(7);
                    // Used experts: (expert, first slot, slots).
                    let mut used = Vec::new();
                    let mut o = 0usize;
                    for (e, &c) in counts.iter().enumerate() {
                        if c > 0 {
                            used.push((e, o, c as usize));
                        }
                        o += c as usize;
                    }
                    if let Some(x) = &mut self.ssd {
                        // `counts` has waited for the layers before: their slots are free again.
                        x.start_layer(layer, &used.iter().map(|u| (u.0, u.2)).collect::<Vec<_>>(), n)?;
                        used.sort_by_key(|u| !x.is_ready(layer, u.0));
                        for u in &used {
                            let (at, p) = (x.place(layer, u.0).0, x.file().entries()[layer * ne + u.0].parts);
                            let i = layer * 2 * ne + u.0;
                            (recs[i][0], recs[i + ne][0]) = if hz { (at + p[0], at + p[2]) } else { (at + p[0], at + p[1]) };
                            if hz {
                                (recs[i][2], recs[i + ne][2]) = (at + p[1], at + p[3]);
                            }
                        }
                        if hz {
                            let r = layer * 2 * ne..(layer + 1) * 2 * ne;
                            let flat: Vec<u64> = recs[r.clone()].iter().flatten().copied().collect();
                            s.memcpy_htod(&flat, &mut pf.prec.slice_mut(r.start * 6..r.end * 6))?;
                        }
                    }
                    let rec = |e: usize, half: usize| recs[(layer * 2 + half) * ne + e][0];
                    if hz {
                        let l: Vec<i32> = used.iter().map(|u| u.0 as i32).collect();
                        s.memcpy_htod(&l, &mut pf.list.slice_mut(0..l.len()))?;
                    }
                    // gate_up [2I x H], then down [H x I]: per expert, batches of wb decoded (hz).
                    for (half, rows, k, sl) in [(0usize, 2 * im, h, moe.u_up), (1, h, im, moe.u_down)] {
                        let (xin, stride) = if half == 0 { (x, h) } else { (a, im) };
                        let stride_w = (rows * k) as i64;
                        let tab = prec + ((layer * 2 + half) * ne * 6 * 8) as u64;
                        if half == 1 {
                            unsafe { s.launch_builder(&pf.f.act).arg(&dn).arg(&(tk as i32)).arg(&y).arg(&a).launch(cfg(((tk + n) as u32, 1), 256, 0))? };
                        }
                        for (bi, batch) in used.chunks(if pf.wb > 0 { pf.wb } else { usize::MAX }).enumerate() {
                            if let Some(x) = self.ssd.as_mut() {
                                for (j, &(e, ..)) in batch.iter().enumerate() {
                                    x.wait_for(layer, e)?;
                                    if !hz {
                                        let (dev, host) = x.place(layer, e);
                                        let from = host.wrapping_add((rec(e, half) - dev) as usize);
                                        // SAFETY: the expert's matrix in its page-locked slot, not refilled
                                        // before the next layer's `counts`; `w` holds a batch.
                                        unsafe {
                                            let to = wbuf + (j as u64) * stride_w as u64 * 2;
                                            cu::cuMemcpyHtoDAsync_v2(to, from as *const _, stride_w as usize * 2, s.cu_stream()).result()?;
                                        }
                                    }
                                }
                            }
                            if hz {
                                let lp = list + (bi * pf.wb * 4) as u64;
                                let ki = k as i32;
                                unsafe {
                                    s.launch_builder(&pf.f.dequant_n).arg(&tab).arg(&lp).arg(&ki).arg(&wbuf).arg(&stride_w).launch(cfg(
                                        (dq_blocks(sl as usize), batch.len() as u32),
                                        128,
                                        0,
                                    ))?
                                };
                            }
                            for (j, &(e, o, c)) in batch.iter().enumerate() {
                                let wp = if hz || self.ssd.is_some() { wbuf + (j as u64) * stride_w as u64 * 2 } else { rec(e, half) };
                                gemm(wp, rows as i32, c as i32, k as i32, xin + (o * stride * 2) as u64, y + (o * rows * 4) as u64)?;
                            }
                        }
                    }
                    // The shared expert's down on every token.
                    let shw = match self.hzinfo.get(&moe.sh_down) {
                        Some(&(sl, _, _, _)) => {
                            let (ki, sp) = (im as i32, 0i32);
                            unsafe { s.launch_builder(&pf.f.dequant).arg(&moe.sh_down).arg(&ki).arg(&sp).arg(&wbuf).launch(cfg((dq_blocks(sl), 1), 128, 0))? };
                            wbuf
                        }
                        None => moe.sh_down,
                    };
                    gemm(shw, h as i32, nt, im as i32, a + (tk * im * 2) as u64, y + (tk * h * 4) as u64)?;
                    if let Some(q) = q {
                        pf.free[q % nreg] = Some(s.record_event(None)?);
                        if q + nreg < plan.len() {
                            let r = q + nreg;
                            ready[r] = Some(stage_copy(&pf.dma, region(pf, r), &plan[r].1, pf.free[r % nreg].as_ref())?);
                        }
                    }
                    unsafe { s.launch_builder(&pf.f.scatter).arg(&dn).arg(&slot).arg(&(tk as i32)).arg(&y).launch(cfg(((tk + n) as u32, 1), 256, 0))? };
                    tick!(8);
                }
            }
        }
        if prof {
            s.synchronize()?;
            eprintln!(
                "q4 pf chunk {n}: stage {:.1} dequant {:.1} gemm {:.1} finish {:.1} seq {:.1} par+delta {:.1} route {:.1} dma wait {:.1} experts {:.1} ms",
                acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8]
            );
        }
        s.memcpy_htod(&[(p0 + n) as i32], &mut self.pos)?;
        if let Some(k) = self.kvz.as_mut() {
            let (cnt, err) = k.counters(&s)?;
            ensure!(err == 0, "KVZ overflow pool exhausted in a prefill chunk");
            k.used = cnt;
        }
        self.ple_ctx = ctx;
        let cap = self.pf.as_ref().unwrap().cap;
        self.df_append(cap, n, p0)?;
        self.host_pos += n;
        self.since += n;
        Ok(())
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
        self.ssd.as_ref().map(|x| x.stats)
    }

    /// The CUDA context and stream (a draft model runs on the same stream).
    pub fn cuda(&self) -> (Arc<CudaContext>, Arc<CudaStream>) {
        (self._ctx.clone(), self.stream.clone())
    }

    /// Feed the draft model `d`, from position 0 on, the attention-side inputs of its target
    /// layers.
    pub fn attach_dflash(&mut self, d: crate::dflash::Dflash) -> Result<()> {
        ensure!(self.host_pos == 0 && self.spec.is_none() && self.pf.is_none(), "attach_dflash before the first token");
        ensure!(self.ssd.is_none(), "--dflash: not with experts on the SSD");
        let h = self.net.d.h;
        d.check_target(h, self.logits.len(), self.net.layers.len())?;
        ensure!(h.is_multiple_of(128), "--dflash: hidden size {h} is not a multiple of 128");
        let ids = d.cfg.target_layer_ids.clone();
        let row = ids.len() * h * 2;
        let cap = self.stream.alloc_zeros::<u16>(fast::CAP_TOKENS * row / 2)?;
        self.net.d.cap = row;
        self.net.cap_ids = ids;
        // The same ops, the captured layers' with a store: patch the tables before lm_head.
        let emb = self.ples.iter().map(|(_, e)| e.device_ptr(&self.stream).0).collect();
        let mut b = Bufs::of(self.acts, self.tok.device_ptr(&self.stream).0, self.pos.device_ptr(&self.stream).0, emb);
        b.cap = cap.device_ptr(&self.stream).0;
        b.erow = self.erow.as_ref().map_or(0, |(_, e)| e.device_ptr(&self.stream).0);
        let ops = self.net.ops(&b).0;
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(ops.as_ptr() as *const u8, std::mem::size_of_val(ops.as_slice())) };
        self.stream.memcpy_htod(bytes, &mut self.ops.slice_mut(0..bytes.len()))?;
        self.stream.memcpy_htod(bytes, &mut self.pre_ops.slice_mut(0..bytes.len()))?;
        self.cap_step = Some(cap);
        self.dflash = Some(Box::new(d));
        Ok(())
    }

    pub fn dflash(&self) -> Option<&crate::dflash::Dflash> {
        self.dflash.as_deref()
    }

    /// Append `rows` capture rows at `ptr` (positions `pos0 ..`) to the drafter's context.
    fn df_append(&mut self, ptr: u64, rows: usize, pos0: usize) -> Result<()> {
        let Some(d) = self.dflash.as_mut() else { return Ok(()) };
        if d.len() > pos0 {
            d.truncate(pos0);
        }
        if d.len() == pos0 && rows > 0 {
            d.append(ptr, rows, pos0)?;
        }
        Ok(())
    }

    fn df_append_step(&mut self, rows: usize, pos0: usize) -> Result<()> {
        let Some(ptr) = self.cap_step.as_ref().map(|c| c.device_ptr(&self.stream).0) else { return Ok(()) };
        self.df_append(ptr, rows, pos0)
    }

    /// The capture rows of the last decode step / verify (`Step`) or prefill chunk
    /// (`Prefill`): `rows` x `[capture id][hidden]` BF16.
    pub fn captures(&self, which: fast::CapBuf, rows: usize) -> Result<Vec<u16>> {
        let ptr = match which {
            fast::CapBuf::Step => self.cap_step.as_ref().map(|c| c.device_ptr(&self.stream).0),
            fast::CapBuf::Prefill => self.cap_step.as_ref().and(self.pf.as_ref()).map(|p| p.cap),
        }
        .context("no capture rows (attach_dflash, batched prefill)")?;
        let max = if which == fast::CapBuf::Step { fast::CAP_TOKENS } else { self.pf.as_ref().map_or(0, |p| p.t) };
        ensure!(rows <= max, "{rows} capture rows: the buffer holds {max}");
        let mut out = vec![0u16; rows * self.net.d.cap / 2];
        self._ctx.bind_to_thread()?;
        // SAFETY: `ptr` holds `max` rows of `cap` bytes, `out` `rows` of them.
        unsafe { cu::cuMemcpyDtoH_v2(out.as_mut_ptr().cast(), ptr, out.len() * 2).result()? };
        Ok(out)
    }

    /// Draft tokens after `prev` (the token the last step / verify returned): `block_size - 1`
    /// of them, or none without a drafter in step with the position.
    pub fn dflash_drafts(&mut self, prev: u32) -> Result<Vec<u32>> {
        let (pos, maxt) = (self.host_pos, self.maxt);
        let Some(d) = self.dflash.as_mut() else { return Ok(Vec::new()) };
        if d.len() != pos || pos + d.cfg.block > maxt {
            return Ok(Vec::new());
        }
        d.propose(prev, pos)
    }

    /// Tokens one `verify` checks (0: not available; AMAF_SPEC_DBG prints why).
    pub fn spec_tokens(&mut self) -> usize {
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
        ensure!(self.times.is_none(), "not with AMAF_Q4_PROFILE");
        ensure!(self.ssd.is_none(), "not with experts on the SSD");
        let s = self.stream.clone();
        let hz = !self.hzinfo.is_empty();
        let name = format!("mega{}_q4_spec{}", if hz { "_hz" } else { "" }, if self.kvz.is_some() { "_kvz" } else { "" });
        let ptx = fast::mega_ptx(&name).with_context(|| format!("no verify build {name}"))?;
        let t = std::env::var("AMAF_SPEC_T").ok().and_then(|v| v.parse().ok()).unwrap_or(fast::SPEC_T);
        let alt = std::env::var("AMAF_SPEC_PTX").ok().map(std::fs::read_to_string).transpose()?;
        let module = fast::load_ptx(&self._ctx, alt.as_deref().unwrap_or(ptx))?;
        let func = module.load_function("mega_step")?;
        if let Some(k) = self.kvz.as_mut() {
            k.add_module(&s, module.clone())?;
        }
        // Shared memory: t packed inputs of the widest GEMV, or what the decode step needs.
        let dummy = Bufs { emb: vec![0; self.ples.len()], ..Default::default() };
        let one = self.net.ops(&dummy).0;
        let kmax = one.iter().filter(|o| o.ty == OP_GEMV).map(|o| o.k as usize).max().unwrap_or(0).max(self.lm.k as usize);
        let smem = (t * kmax * 2).max(self.smem as usize) as u32;
        let fixed = func.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as u32;
        let limit = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as u32;
        ensure!(smem + fixed <= limit, "{name}: {smem} + {fixed} shared bytes, limit {limit}");
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0, "{name}: occupancy 0");
        let grid = self.sms * per_sm;
        // Token region: activations, n-gram rows, logits, argmax partials and counter.
        let al = |b: usize| b.next_multiple_of(256);
        let mut r = 0usize;
        let mut offs = [0usize; 12];
        for (o, b) in offs.iter_mut().zip(self.net.d.buf_bytes()) {
            *o = r;
            r += al(b);
        }
        let mut emb_off = Vec::new();
        for (_, e) in &self.ples {
            emb_off.push(r);
            r += al(e.len() * 2);
        }
        let erow_off = r;
        if self.erow.is_some() {
            r += al(self.net.d.h * 2);
        }
        let vocab = self.logits.len();
        let (o_logits, o_pv) = (r, r + al(vocab * 4));
        let (o_pi, o_done) = (o_pv + al(grid as usize * 4), o_pv + 2 * al(grid as usize * 4));
        let ts = o_done + 256;
        let region = s.alloc_zeros::<u16>(ts * t / 2)?;
        let tok = s.alloc_zeros::<u32>(t)?;
        let pos = s.alloc_zeros::<i32>(t)?;
        let (rb, tb, pb) = (region.device_ptr(&s).0, tok.device_ptr(&s).0, pos.device_ptr(&s).0);
        let tables: Vec<Vec<Op>> = (0..t)
            .map(|i| {
                let base = rb + (i * ts) as u64;
                let a: [u64; 11] = std::array::from_fn(|k| base + offs[k] as u64);
                let mut b = Bufs::of(a, tb + 4 * i as u64, pb + 4 * i as u64, emb_off.iter().map(|&o| base + o as u64).collect());
                b.cap = base + offs[11] as u64;
                b.erow = base + erow_off as u64;
                let mut ops = self.net.ops(&b).0;
                let at = |o: usize| base + o as u64;
                if self.net.mix.down != 0 {
                    ops.push(Op { x: b.hcu, y: at(o_logits), p: [b.tok, b.pos, 0, at(o_pv), at(o_pi), at(o_done), 0], s: [b.xn, 0, 0], ..self.lm });
                }
                ops
            })
            .collect();
        // Split-K GEMVs: Huffman builds keep per-token partials (mega.cu SPLIT_PART); the BF16
        // build sums in split order inside one warp.
        let any_split = tables[0].iter().any(|o| o.ty == OP_GEMV && o.sp > 0);
        let part = if any_split && hz { Some(s.alloc_zeros::<f32>(t * fast::SPLIT_GMAX * (1 + fast::SPLIT_CMAX * HZ_ROWS))?) } else { None };
        let part_p = part.as_ref().map_or(0, |b| b.device_ptr(&s).0);
        // DeltaNet: one op for all tokens with snapshot buffers ((t - 1) states, t rings).
        let d = self.net.d;
        let (sb, rbytes) = (d.nv * d.dk * d.dv * 4, (2 * d.nk * d.dk + d.nv * d.dv) * 4 * 4);
        let mut snaps = Vec::new();
        let mut snap_of: HashMap<u64, (u64, u64)> = HashMap::new();
        for l in &self.net.layers {
            if let Mixer::Delta(dl) = &l.mixer {
                let st = s.alloc_zeros::<u8>(sb * (t - 1).max(1))?;
                let rg = s.alloc_zeros::<u8>(rbytes * t)?;
                snap_of.insert(dl.state, (st.device_ptr(&s).0, rg.device_ptr(&s).0));
                snaps.push((dl.state, sb, dl.ring, rbytes, st, rg));
            }
        }
        let n0 = tables[0].len();
        let mut flat: Vec<Op> = Vec::new();
        let mut who: Vec<Option<usize>> = Vec::new();
        let mut i = 0;
        while i < n0 {
            let o = tables[0][i];
            if o.ty == OP_GEMV {
                flat.push(Op { ts: ts as i64, part: if o.sp > 0 && hz { part_p } else { 0 }, ..o });
                who.push(None);
                i += 1;
            } else if o.ty == OP_DELTA {
                let &(st, rg) = snap_of.get(&o.w).context("DeltaNet op without its layer")?;
                flat.push(Op { ts: ts as i64, s: [st, rg, 0], ..o });
                who.push(None);
                i += 1;
            } else {
                let j = (i + 1..n0).find(|&j| tables[0][j].ty == OP_GEMV || tables[0][j].ty == OP_DELTA).unwrap_or(n0);
                for (k, tb) in tables.iter().enumerate() {
                    flat.extend_from_slice(&tb[i..j]);
                    who.extend(std::iter::repeat_n(Some(k), j - i));
                }
                i = j;
            }
        }
        // SAFETY: Op is repr(C) plain data.
        let bytes = unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const u8, std::mem::size_of_val(flat.as_slice())) };
        if std::env::var_os("AMAF_SPEC_DBG").is_some() {
            eprintln!("{name}: {t} tokens, {} ops, grid {grid}, shared {smem} + {fixed}, region {ts} B", flat.len());
        }
        self.spec = Some(Q4Spec {
            t,
            func,
            module,
            ops: s.clone_htod(bytes)?,
            nops: flat.len() as i32,
            grid,
            smem,
            cnts: s.alloc_zeros(flat.len())?,
            host: flat,
            who,
            region,
            ts,
            logits: o_logits,
            emb_off,
            erow_off,
            tok,
            pos,
            _part: part,
            snaps,
            cap: rb + offs[11] as u64,
        });
        Ok(())
    }

    /// Speculative step (fast.rs `FastModel::verify`): feed `prev` and the guesses `drafts`
    /// (at most `spec_tokens() - 1`), return the greedy tokens that follow, identical to as
    /// many `step` calls.
    pub fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        ensure!(self.spec_tokens() > 0, "speculative verify not available");
        let s = self.stream.clone();
        let sp = self.spec.as_mut().unwrap();
        let t = sp.t;
        let p0 = self.host_pos;
        ensure!(p0 + t <= self.maxt, "context limit {} reached", self.maxt);
        let mut ids = Vec::with_capacity(t);
        ids.push(prev);
        ids.extend(drafts.iter().take(t - 1));
        while ids.len() < t {
            ids.push(*ids.last().unwrap());
        }
        self.launch_verify(&ids)?;
        let sp = self.spec.as_ref().unwrap();
        let y = s.clone_dtoh(&sp.tok)?;
        let mut a = 1;
        while a < t && a <= drafts.len() && ids[a] == y[a - 1] {
            a += 1;
        }
        let out = y[..a].to_vec();
        self.commit_verify(&ids, &out)?;
        Ok(out)
    }

    /// Token `i` of the next verify launch: the embedding and n-gram rows of `id` after `ctx`.
    fn verify_rows(&mut self, i: usize, ctx: [u32; 2], id: u32) -> Result<()> {
        let (s, sp) = (&self.stream, self.spec.as_mut().unwrap());
        if let Some((w, _)) = &self.erow {
            let row = w.row(id as usize)?;
            let at = (i * sp.ts + sp.erow_off) / 2;
            s.memcpy_htod(&row[..], &mut sp.region.slice_mut(at..at + row.len()))?;
        }
        for ((p, _), &off) in self.ples.iter().zip(&sp.emb_off) {
            let rows: Vec<u16> = p.ids(ctx, id, self.eos, self.hpn).par_iter().map(|&r| p.row(r).map(|v| v.into_owned())).collect::<Result<Vec<_>>>()?.concat();
            let at = (i * sp.ts + off) / 2;
            s.memcpy_htod(&rows, &mut sp.region.slice_mut(at..at + rows.len()))?;
        }
        Ok(())
    }

    fn launch_verify(&mut self, ids: &[u32]) -> Result<()> {
        let s = self.stream.clone();
        let sp = self.spec.as_mut().unwrap();
        let (p0, t) = (self.host_pos, sp.t);
        let posv: Vec<i32> = (0..t).map(|i| (p0 + i) as i32).collect();
        s.memcpy_htod(ids, &mut sp.tok)?;
        s.memcpy_htod(&posv, &mut sp.pos)?;
        // n-gram rows of every token (each after the ones before it).
        let mut ctx = self.ple_ctx;
        for (i, &id) in ids.iter().enumerate() {
            self.verify_rows(i, ctx, id)?;
            ctx = [ctx[1], id];
        }
        let sp = self.spec.as_mut().unwrap();
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&s, t * k.step)?;
            k.copy_counters(&s, &k.mods[0].clone(), &sp.module)?;
        }
        let cfg = LaunchConfig { grid_dim: (sp.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: sp.smem };
        // SAFETY: arguments match mega_step's signature; the op table points at live buffers.
        unsafe {
            let mut b = s.launch_builder(&sp.func);
            let null = 0u64;
            b.arg(&sp.ops).arg(&sp.nops).arg(&mut self.bar).arg(&self.bar_base).arg(&null);
            b.arg(&mut sp.cnts);
            b.launch_cooperative(cfg)?;
        }
        self.bar_base += (sp.nops as u64 - 1) * sp.grid as u64;
        if let Some(k) = self.kvz.as_ref() {
            // Rejected tokens' overflow rows stay allocated (the pool only grows).
            k.copy_counters(&s, &sp.module, &k.mods[0])?;
        }
        Ok(())
    }

    fn commit_verify(&mut self, ids: &[u32], out: &[u32]) -> Result<()> {
        let s = self.stream.clone();
        self._ctx.bind_to_thread()?;
        let sp = self.spec.as_ref().unwrap();
        let (p0, t, a) = (self.host_pos, sp.t, out.len());
        // DeltaNet: the state and ring after the last accepted token.
        for (st, sn, rg, rn, sts, rgs) in &sp.snaps {
            let (sts, rgs) = (sts.device_ptr(&s).0, rgs.device_ptr(&s).0);
            // SAFETY: device buffers of these sizes (snapshots hold t - 1 states, t rings).
            unsafe {
                if a < t {
                    cu::cuMemcpyDtoDAsync_v2(*st, sts + ((a - 1) * sn) as u64, *sn, s.cu_stream()).result()?;
                }
                cu::cuMemcpyDtoDAsync_v2(*rg, rgs + ((a - 1) * rn) as u64, *rn, s.cu_stream()).result()?;
            }
        }
        for &id in &ids[..a] {
            self.ple_ctx = [self.ple_ctx[1], id];
        }
        if let Some(cap) = &self.cap_step {
            // The accepted tokens' capture rows, packed for the drafter.
            let (dst, from, ts, row) = (cap.device_ptr(&s).0, sp.cap, sp.ts, self.net.d.cap);
            for i in 0..a {
                // SAFETY: `cap_step` holds CAP_TOKENS >= t rows; the region holds t tokens.
                unsafe { cu::cuMemcpyDtoDAsync_v2(dst + (i * row) as u64, from + (i * ts) as u64, row, s.cu_stream()).result()? };
            }
        }
        self.df_append_step(a, p0)?;
        self.host_pos = p0 + a;
        self.since += a;
        s.memcpy_htod(&[(p0 + a) as i32], &mut self.pos)?;
        s.memcpy_htod(&[out[a - 1]], &mut self.tok)?;
        self.last = Some(out[a - 1]);
        self.after_step()?;
        Ok(())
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

/// Qwen4 carries both the residual streams and their normalized values.
/// Expert placement, PLE history, and QSA/DeltaNet state belong to each stage.
pub struct Q4Pipeline {
    stages: Vec<Q4Fast>,
    host: bool,
}

impl Q4Pipeline {
    pub(crate) fn new(
        cfg: &Config,
        hz: bool,
        ctx: usize,
        mut w: HashMap<String, RawTensor>,
        experts: ExpertMem,
        cache: bool,
        kv_host: bool,
        kvz: bool,
        devices: &[usize],
        counts: &[usize],
    ) -> Result<Self> {
        ensure!(
            std::env::var_os("AMAF_Q4_ROUTES").is_none() && std::env::var_os("AMAF_Q4_PROFILE").is_none(),
            "Qwen4 multi-GPU does not support route tracing or profiling"
        );
        let mut stages = Vec::new();
        for shard in plan(cfg.num_hidden_layers, devices, counts, false)? {
            let d = shard.device;
            let m = Q4Fast::stage(cfg, hz, ctx, &mut w, experts, cache, kv_host, kvz, d, shard.layers.clone())
                .with_context(|| format!("loading Qwen4 on CUDA {d}"))?;
            crate::runtime::status!(
                "CUDA {d} ({}): layers {:?}, {} MiB VRAM, expert weights {} MiB VRAM + {} MiB host",
                m._ctx.name()?,
                shard.layers,
                m.mem_bytes().0 >> 20,
                m.experts_dev >> 20,
                m.experts_host >> 20
            );
            stages.push(m);
        }
        Ok(Self { stages, host: std::env::var_os("AMAF_GPU_HOST_COPY").is_some() })
    }

    fn boundary(&mut self, i: usize, verify: bool) -> Result<()> {
        let [a, b] = self.stages.get_disjoint_mut([i - 1, i]).unwrap();
        let width = a.net.d.h * a.net.d.ns;
        if verify {
            let x = a.spec.as_ref().unwrap();
            let y = b.spec.as_mut().unwrap();
            for j in 0..x.t {
                for offset in [0, (2 * width).next_multiple_of(256) / 2] {
                    transfer(self.host, &x.region, j * x.ts / 2 + offset, &mut y.region, j * y.ts / 2 + offset, width)?;
                }
            }
        } else {
            // The first two allocations in Mem are hs and xn (Dims::buf_bytes).
            for slot in 0..2 {
                let (Buf::Dev(x), Buf::Dev(y)) = (&a.mem.keep[slot], &mut b.mem.keep[slot]) else { unreachable!() };
                transfer(self.host, x, 0, y, 0, width * 2)?;
            }
        }
        Ok(())
    }

    fn prompt_chunks(&mut self, ids: &[u32]) -> Result<()> {
        let t = self.stages.iter().map(|m| m.pf.as_ref().unwrap().t).min().unwrap();
        for chunk in ids.chunks(ids.len().div_ceil(ids.len().div_ceil(t))) {
            for i in 0..self.stages.len() {
                if i > 0 {
                    let [a, b] = self.stages.get_disjoint_mut([i - 1, i]).unwrap();
                    let stride = a.net.d.buf_bytes()[0].next_multiple_of(256);
                    for slot in 0..2 {
                        let src = &a.pf.as_ref().unwrap()._acts[slot];
                        let dst = &mut b.pf.as_mut().unwrap()._acts[slot];
                        transfer(self.host, src, 0, dst, 0, chunk.len() * stride)?;
                    }
                }
                let m = &mut self.stages[i];
                m._ctx.bind_to_thread()?;
                m.prefill_chunk(chunk)?;
            }
        }
        Ok(())
    }

    pub(crate) fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(!ids.is_empty() && ids.len() <= self.context() - self.stages[0].host_pos, "empty prompt or Qwen4 context limit reached");
        let (last, prompt) = ids.split_last().unwrap();
        let batched = prompt.len() >= env_or("AMAF_Q4_PF_MIN", 64usize).max(1) && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0");
        if batched && !self.stages[0].pf_tried {
            self.stages[0].pf_tried = true;
            let setup = self.stages.iter_mut().try_for_each(|m| -> Result<()> {
                m._ctx.bind_to_thread()?;
                ensure!(m._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? >= 8, "BF16 GEMM needs sm_80+");
                m.prefill_setup()
            });
            if let Err(e) = setup {
                crate::runtime::note!("Qwen4 multi-GPU batched prefill off ({e:#})");
                for m in &mut self.stages {
                    m._ctx.bind_to_thread()?;
                    m.pf = None;
                }
            }
        }
        let ids = if batched && self.stages[0].pf.is_some() {
            self.prompt_chunks(prompt)?;
            std::slice::from_ref(last)
        } else {
            ids
        };
        for (j, &token) in ids.iter().enumerate() {
            for i in 0..self.stages.len() {
                if i > 0 {
                    self.boundary(i, false)?;
                }
                let pre = i + 1 < self.stages.len() || j + 1 < ids.len();
                let m = &mut self.stages[i];
                m.launch(token, pre)?;
                if j + 1 == ids.len() || (m.cache.is_some() && (j + 1) % 16 == 0) {
                    m.after_step()?;
                }
            }
        }
        let m = self.stages.last().unwrap();
        Ok(m.stream.clone_dtoh(&m.tok)?[0])
    }
    pub(crate) fn spec_tokens(&mut self) -> usize {
        let mut t = 0;
        for m in &mut self.stages {
            if m._ctx.bind_to_thread().is_err() {
                return 0;
            }
            let n = m.spec_tokens();
            if n == 0 || (t != 0 && n != t) {
                return 0;
            }
            t = n;
        }
        t
    }
    pub(crate) fn verify(&mut self, prev: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        let t = self.spec_tokens();
        if t < 2 || self.stages[0].host_pos + t > self.context() {
            return Ok(vec![self.feed(&[prev])?]);
        }
        let mut ids = vec![prev];
        ids.extend(drafts.iter().take(t - 1));
        ids.resize(t, *ids.last().unwrap());
        for i in 0..self.stages.len() {
            if i > 0 {
                self.boundary(i, true)?;
            }
            self.stages[i].launch_verify(&ids)?;
        }
        let last = self.stages.last().unwrap();
        let mut out = last.stream.clone_dtoh(&last.spec.as_ref().unwrap().tok)?;
        out.truncate(1 + drafts.iter().take(t - 1).zip(&out).take_while(|(a, b)| a == b).count());
        for m in &mut self.stages {
            m.commit_verify(&ids, &out)?;
        }
        Ok(out)
    }
    pub(crate) fn reset(&mut self) -> Result<()> {
        self.stages.iter_mut().try_for_each(Q4Fast::reset)
    }
    pub(crate) fn save(&mut self) -> Result<Snapshot> {
        let mut s = self.stages[0].save()?;
        for m in &mut self.stages[1..] {
            let part = m.save()?;
            s.kv.extend(part.kv);
            s.state.extend(part.state);
        }
        Ok(s)
    }
    pub(crate) fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let (r, mut kv, mut state) = (s.reader(), 0, 0);
        self.stages.iter_mut().try_for_each(|m| m.restore_parts(&r, &mut kv, &mut state))
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        self.stages.iter().try_for_each(Q4Fast::synchronize)
    }
    pub(crate) fn context(&self) -> usize {
        self.stages[0].context()
    }
    pub(crate) fn logits(&self) -> Result<Vec<f32>> {
        self.stages.last().unwrap().logits()
    }
}

#[cfg(test)]
mod pipeline_tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA and AMAF_TEST_MODEL with Qwen4 weights"]
    fn split_qwen4() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("AMAF_TEST_MODEL")?);
        let arch = crate::Arch::from_dir(&path)?;
        let crate::Arch::Qwen4(c) = &arch else { anyhow::bail!("expected Qwen4") };
        let load = || crate::loader::load_raw(&amafloat_core::safetensors::find_files(&path)?, arch.prefix());
        let devices = if CudaContext::device_count()? >= 2 { [0, 1] } else { [0, 0] };
        let hz = std::env::var_os("AMAF_TEST_HZ").is_some();
        let kvz = std::env::var_os("AMAF_TEST_KVZ").is_some();
        let cache = std::env::var_os("AMAF_TEST_CACHE").is_some();
        let em = ExpertMem::Vram(32 << 20);
        let prompt: Vec<_> = (1..=23).collect();
        let mut reference = Vec::new();
        {
            let mut m = Q4Fast::new(c, hz, 128, load()?, em, cache, false, kvz)?;
            let mut t = m.feed(&prompt)?;
            for _ in 0..6 {
                reference.push((t, m.logits()?));
                t = m.step(None)?;
            }
        }
        let mut p = Q4Pipeline::new(c, hz, 128, load()?, em, cache, false, kvz, &devices, &[])?;
        let mut t = p.feed(&prompt)?;
        for (expected, logits) in &reference {
            assert_eq!(t, *expected);
            assert!(p.logits()?.iter().zip(logits).all(|(a, b)| a.to_bits() == b.to_bits()));
            t = p.feed(&[t])?;
        }
        // Saved, another chat, back: the split model goes on as the whole one.
        p.reset()?;
        p.feed(&prompt)?;
        let s = p.save()?;
        p.reset()?;
        p.feed(&prompt[5..])?;
        p.restore(&s)?;
        for w in reference.windows(2) {
            assert_eq!(p.feed(&[w[0].0])?, w[1].0);
            assert!(p.logits()?.iter().zip(&w[1].1).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        assert_eq!(p.spec_tokens(), 4);
        for accepted in 1..=4 {
            p.reset()?;
            let prev = p.feed(&prompt)?;
            let mut draft: Vec<_> = reference[1..4].iter().map(|x| x.0).collect();
            if accepted < 4 {
                draft[accepted - 1] ^= 1;
            }
            let out = p.verify(prev, &draft)?;
            assert_eq!(out, reference[1..=accepted].iter().map(|x| x.0).collect::<Vec<_>>());
            assert_eq!(p.feed(&[*out.last().unwrap()])?, reference[accepted + 1].0);
            assert!(p.logits()?.iter().zip(&reference[accepted + 1].1).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        Ok(())
    }
}
