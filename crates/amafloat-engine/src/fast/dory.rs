//! Dory 2.0 on the CUDA megakernel (`mega.cu` built with `-DDORY`, ops in `dory.cuh`).
//!
//! One cooperative launch per token over the unrolled plan (input layers, the recurrent layers
//! once per pass, output layers): the passes share their matrices, every visit of a layer has
//! its own cache and its own modulation vectors, computed on the host at load (`Cond`).
//! Prompts run batched: GEMVs as stage -> GEMM -> finish, the GDP token by token per head.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cudarc::driver::sys as cu;
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};

use super::lanes::{Addrs, Lanes};
use super::*;
use crate::bitsplit::BitSplit;
use crate::dory::{Cond, Config, Kind};
use crate::loader::RawTensor;
use crate::sampling::Choose;

pub(super) const OP_GDP: i32 = 8;
const OP_SEAM: i32 = 9;
pub(super) const OP_EMBED: i32 = 10;
const IN_RELU2: i32 = 7;
/// GDP shape the kernels are built for (dory.cuh): writes per token, value heads x dim, key heads x dim.
const GDP: [usize; 5] = [3, 96, 32, 8, 64];

/// A matrix as the op table takes it.
#[derive(Clone, Copy)]
struct W {
    ptr: u64,
    n: i32,
    k: i32,
    /// Split-K slices (0 = whole row groups).
    sp: i32,
}

enum Block {
    Gdp { w_in: W, w_out: W, conv: u64, neg_a: u64, dt: u64, norm: u64 },
    Attn { w_in: W, w_out: W },
    Mlp { up: W, down: W },
}

struct Layer {
    block: Block,
    norm: Vec<f32>,
    adapter: Option<(W, W)>,
}

/// Modulation vectors of a visit: norm weight times scale, shift, adapter gate, output gate.
#[derive(Clone, Copy)]
struct Mods {
    scale: u64,
    shift: u64,
    adapter: u64,
    gate: u64,
}

/// One visit of a layer: its modulation (`shift` = 0: none) and cache (GDP: ring, state; attention: K, V).
struct Visit {
    layer: usize,
    mods: Mods,
    cache: [u64; 2],
}

/// Activation buffers of one token, its id and position.
#[derive(Clone, Copy)]
struct Bufs {
    h: u64,
    inp: u64,
    st: u64,
    li: u64,
    u: u64,
    xn: u64,
    ad: u64,
    proj: u64,
    act: u64,
    tok: u64,
    pos: u64,
    /// `--bit-split`: a projection row per GDP visit (`Net::keep_row`), for replaying their
    /// states (0: they use `proj`).
    keep: u64,
}

struct Net {
    c: Config,
    ctx: usize,
    layers: Vec<Layer>,
    visits: Vec<Visit>,
    embed: u64,
    head: W,
    norm: u64,
    update: W,
    update_bias: u64,
    /// Per pass: entry scale (times the entry norm's weight), shift and input mix (0 for the first), exit.
    seams: Vec<[u64; 4]>,
    zero_freq: u64,
    part: u64,
    attn_part: u64,
}

impl Net {
    /// bf16 elements of the buffers h, inp, st, li, u, xn, ad, proj, act.
    fn lens(&self) -> [usize; 9] {
        let c = &self.c;
        let h = c.hidden_size;
        let proj = c.conv_dim() + h + (c.linear_num_householder + 1) * c.linear_num_value_heads;
        let attn = (c.num_attention_heads + 2 * c.num_key_value_heads) * c.head_dim;
        [h, h, h, h, h, h, c.loop_adapter_rank, proj.max(attn), c.intermediate_size.max(h)]
    }

    /// GDP visits, and the bytes of one's projection row.
    fn keep_row(&self) -> (usize, usize) {
        let n = self.visits.iter().filter(|v| matches!(self.layers[v.layer].block, Block::Gdp { .. })).count();
        (n, (self.lens()[7] * 2).next_multiple_of(256))
    }

    fn gemv(&self, w: W, in_mode: i32, out_mode: i32, x: u64, y: u64) -> Op {
        Op {
            ty: OP_GEMV,
            in_mode,
            out_mode,
            n: w.n,
            k: w.k,
            f0: self.c.rms_norm_eps as f32,
            w: w.ptr,
            x,
            y,
            sp: w.sp,
            part: if w.sp > 0 { self.part } else { 0 },
            ..Default::default()
        }
    }

    /// The op table of one token up to the lm_head (excluded), with labels.
    fn ops(&self, b: &Bufs) -> Vec<(Op, &'static str)> {
        let c = &self.c;
        let (hi, eps) = (c.hidden_size as i32, c.rms_norm_eps as f32);
        let (first, nr, loops) = (c.n_input_layers, c.n_recurrent_layers, c.n_recurrent_loops);
        let mut ops = vec![(Op { ty: OP_EMBED, k: hi, w: self.embed, y: b.h, p: [b.tok, 0, 0, 0, 0, 0, 0], ..Default::default() }, "embed")];
        let mut kept = 0;
        for (j, v) in self.visits.iter().enumerate() {
            if j >= first && j <= first + loops * nr && (j - first).is_multiple_of(nr) {
                ops.extend(self.seam((j - first) / nr, b));
            }
            let (l, m) = (&self.layers[v.layer], &v.mods);
            // The block's input GEMV: from h through the norm, or from the adapted row.
            let input = |w: W, y: u64| {
                if l.adapter.is_some() {
                    self.gemv(w, IN_PLAIN, OUT_BF16, b.xn, y)
                } else {
                    Op { p: [0, 0, m.scale, 0, 0, 0, 0], ..self.gemv(w, IN_RMS, OUT_BF16, b.h, y) }
                }
            };
            if let Some((down, up)) = l.adapter {
                ops.push((Op { p: [0, 0, m.scale, 0, 0, 0, 0], s: [0, m.shift, b.xn], ..self.gemv(down, IN_RMS, OUT_BF16, b.h, b.ad) }, "adapter down"));
                ops.push((Op { p: [0, 0, m.adapter, 0, 0, 0, 0], ..self.gemv(up, IN_PLAIN, OUT_RES, b.ad, b.xn) }, "adapter up"));
            }
            let out = |w: W, mode: i32, norm: u64| Op { p: [0, 0, norm, 0, 0, 0, m.gate], ..self.gemv(w, mode, OUT_RES, b.act, b.h) };
            match l.block {
                Block::Gdp { w_in, w_out, conv, neg_a, dt, norm } => {
                    let proj = if b.keep != 0 { b.keep + (kept * self.keep_row().1) as u64 } else { b.proj };
                    kept += 1;
                    ops.push((input(w_in, proj), "gdp in"));
                    let gdp = Op { ty: OP_GDP, w: v.cache[1], x: proj, y: b.act, p: [v.cache[0], conv, neg_a, dt, b.pos, 0, 0], ..Default::default() };
                    ops.push((gdp, "gdp"));
                    ops.push((Op { i1: (c.linear_num_key_heads as i32) << 8, ..out(w_out, IN_RMS, norm) }, "gdp out"));
                }
                Block::Attn { w_in, w_out } => {
                    ops.push((input(w_in, b.proj), "attention in"));
                    // No position embedding: zero frequencies make the rotation the identity.
                    let attn = Op {
                        ty: OP_ATTN_STD,
                        n: self.ctx as i32,
                        i0: c.num_attention_heads as i32,
                        i1: c.num_key_value_heads as i32,
                        i2: c.head_dim as i32,
                        f0: eps,
                        f1: 1.0 / (c.head_dim as f32).sqrt(),
                        x: b.proj,
                        y: b.act,
                        p: [0, 0, self.zero_freq, b.pos, v.cache[0], v.cache[1], 0],
                        sp: ATTN_PARTS as i32,
                        part: self.attn_part,
                        ..Default::default()
                    };
                    ops.push((attn, "attention"));
                    ops.push((out(w_out, IN_PLAIN, 0), "attention out"));
                }
                Block::Mlp { up, down } => {
                    ops.push((input(up, b.act), "mlp up"));
                    ops.push((out(down, IN_RELU2, 0), "mlp down"));
                }
            }
        }
        if self.visits.len() == first + loops * nr {
            ops.extend(self.seam(loops, b));
        }
        ops
    }

    /// `parts`: the argmax's values, indices and counter.
    fn head_op(&self, b: &Bufs, logits: u64, parts: [u64; 3]) -> Op {
        Op { p: [b.tok, b.pos, self.norm, parts[0], parts[1], parts[2], 0], ..self.gemv(self.head, IN_RMS, OUT_LOGITS, b.h, logits) }
    }

    /// The seam before pass `k` (= the number of passes: after the last).
    fn seam(&self, k: usize, b: &Bufs) -> Vec<(Op, &'static str)> {
        let mut ops = Vec::new();
        let mut op = Op {
            ty: OP_SEAM,
            i0: if k == 0 { 0 } else { 1 },
            k: self.c.hidden_size as i32,
            f0: self.c.rms_norm_eps as f32,
            x: b.h,
            y: b.h,
            p: [b.inp, b.st, b.li, b.u, 0, 0, 0],
            ..Default::default()
        };
        if k > 0 {
            ops.push((Op { p: [0, 0, 0, 0, 0, 0, self.update_bias], ..self.gemv(self.update, IN_PLAIN, OUT_BF16, b.li, b.u) }, "state update"));
            op.p[4] = self.seams[k - 1][3];
        }
        if let Some(s) = self.seams.get(k) {
            (op.p[5], op.p[6], op.s[0]) = (s[0], s[1], s[2]);
        } else {
            op.i0 = 2;
        }
        ops.push((op, "seam"));
        ops
    }
}

fn bytes_of(ops: &[Op]) -> &[u8] {
    // SAFETY: Op is repr(C) plain data without uninitialized padding (its pads are fields).
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast(), std::mem::size_of_val(ops)) }
}

/// What the loader keeps alive and counts.
struct Store {
    s: Arc<CudaStream>,
    lay: MatLayout,
    mats: Vec<Mat>,
    vecs: Vec<CudaSlice<f32>>,
}

impl Store {
    fn vec(&mut self, v: &[f32]) -> Result<u64> {
        let d = self.s.clone_htod(v)?;
        let p = d.device_ptr(&self.s).0;
        self.vecs.push(d);
        Ok(p)
    }

    fn mat(&mut self, v: Vec<u16>, k: usize, embed: bool) -> Result<W> {
        ensure!(v.len().is_multiple_of(k * HZ_ROWS) && k.is_multiple_of(256), "matrix shape: {} values, K = {k}", v.len());
        let (m, n) = self.lay.upload(&self.s, v, k, embed)?;
        let ptr = m.ptr(&self.s);
        self.mats.push(m);
        let sp = if embed { 0 } else { split_slices(n, k, self.lay.nw, self.lay.split) };
        Ok(W { ptr, n: n as i32, k: k as i32, sp: sp as i32 })
    }
}

/// Kernels and buffers of batched prefill (as `super::Prefill`).
struct Pf {
    t: usize,
    blas: cudarc::cublas::CudaBlas,
    f: PfFuncs,
    q: CudaSlice<f32>,
    ops: CudaSlice<u8>,
    /// `ops` on the host and the lane whose caches they name (without lanes: empty).
    host: Vec<Op>,
    lane: usize,
    steps: Vec<Step>,
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    _acts: CudaSlice<u16>,
    x: CudaSlice<u16>,
    y: CudaSlice<f32>,
    w: CudaSlice<u16>,
}

struct PfFuncs {
    stage: CudaFunction,
    finish: CudaFunction,
    dequant: CudaFunction,
    block: CudaFunction,
    gdp: CudaFunction,
    ring: CudaFunction,
    kq: CudaFunction,
    /// Attention: tensor cores (fattn.cu) with their shared memory, else pf_attn_q.
    fa: Option<(CudaFunction, u32)>,
    attn: CudaFunction,
}

/// One op of every token; the chunk's table holds step `i` at `[i * t, (i + 1) * t)`.
#[derive(Clone, Copy)]
enum Step {
    /// `hz`: slices and split layout of a Huffman matrix; `join`: a bit-split one.
    Gemm {
        n: i32,
        k: i32,
        w: u64,
        hz: Option<(usize, bool)>,
        join: Option<bitsplit::Part>,
    },
    Gdp,
    Attn,
    /// Embedding, seam: a block per token.
    Block,
}

/// Queries per warp of pf_attn_q at head_dim 128.
const PF_QW: u32 = 4;

pub struct DoryFast {
    net: Net,
    store: Store,
    module: Arc<CudaModule>,
    func: CudaFunction,
    ops: CudaSlice<u8>,
    nops: i32,
    /// The same table with the lm_head replaced by "next position".
    pre_ops: CudaSlice<u8>,
    /// Both on the host (lanes repoint their caches).
    host: [Vec<Op>; 2],
    grid: u32,
    smem: u32,
    bar: CudaSlice<u64>,
    bar_base: u64,
    cnts: CudaSlice<u32>,
    tok: CudaSlice<u32>,
    pos: CudaSlice<i32>,
    logits: CudaSlice<f32>,
    /// GDP rings and states (zeroed by `reset`), KV caches.
    state: Vec<CudaSlice<f32>>,
    kv: Vec<CudaSlice<u16>>,
    _acts: CudaSlice<u16>,
    _argmax: CudaSlice<u32>,
    host_pos: usize,
    last: Option<u32>,
    pf: Option<Pf>,
    pf_tried: bool,
    /// AMAF_DORY_PROFILE: per-op timestamps, labels and total ms.
    times: Option<(CudaSlice<u64>, Vec<(&'static str, f64)>, usize)>,
    /// `--bit-split`: the draft and the exact pass.
    split_bits: Option<Box<bitsplit::Split>>,
    /// `serve --parallel`: the lanes, and the verify build their batches run on.
    lanes: Option<Lanes>,
    spec: Option<Spec>,
    stream: Arc<CudaStream>,
    _ctx: Arc<CudaContext>,
}

impl DoryFast {
    pub fn new(cfg: &Config, hz: bool, ctx: usize, w: &HashMap<String, RawTensor>, split: Option<BitSplit>) -> Result<Self> {
        ensure!(!hz || split.is_none(), "--bit-split: not with --hz");
        if let Some(o) = &split {
            let values: usize = w.values().filter(|t| t.shape.len() == 2).map(|t| t.shape.iter().product::<usize>()).sum();
            bitsplit::check_host_ram((values as f64 * o.mode.host_bits() / 8.0) as usize)?;
        }
        let c = cfg.clone();
        let (h, m, hv) = (c.hidden_size, c.linear_num_householder, c.linear_num_value_heads);
        let gdp = [m, hv, c.linear_value_head_dim, c.linear_num_key_heads, c.linear_key_head_dim];
        ensure!(gdp == GDP && c.linear_conv_kernel_dim == 4, "dory2: the GDP kernels are built for {GDP:?}, not {gdp:?}");
        ensure!(c.head_dim == 128 && h <= 4096 && ctx > 0, "dory2: head_dim {} or hidden size {h} not supported", c.head_dim);
        let cctx = CudaContext::new(0)?;
        check_device(&cctx)?;
        // SAFETY: single stream; no cross-stream synchronisation needed.
        unsafe { cctx.disable_event_tracking() };
        let s = cctx.new_stream()?;
        let sms = cctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let lay = MatLayout { hz, hz2: hz, compact: false, nw: sms as usize * 16, gps: 16, split: 1, host: None, bits: split.map(|o| o.mode) };
        let mut store = Store { s: s.clone(), lay, mats: Vec::new(), vecs: Vec::new() };

        // ---- weights ----
        let get = |n: &str| w.get(n).with_context(|| format!("missing tensor {n}"));
        let f32s = |n: &str, len: usize| -> Result<Vec<f32>> {
            let v = get(n)?.f32()?;
            ensure!(v.len() == len, "{n}: {} values, expected {len}", v.len());
            Ok(v)
        };
        // Row-concatenated matrices of K columns.
        let rows = |names: &[(String, usize)], k: usize| -> Result<Vec<u16>> {
            let mut v = Vec::new();
            for (n, r) in names {
                let part = get(n)?.bf16()?;
                ensure!(part.len() == r * k, "{n}: {} values, expected {r} x {k}", part.len());
                v.extend_from_slice(&part);
            }
            Ok(v)
        };
        let kd = c.linear_num_key_heads * c.linear_key_head_dim;
        let mut layers = Vec::new();
        for i in 0..c.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let x = |n: &str, r: usize| (format!("{p}.mixer.{n}.weight"), r);
            let block = match c.layer_types[i] {
                Kind::Gdp => {
                    let parts = [x("v_proj", m * h), x("k_proj", m * kd), x("q_proj", kd), x("z_proj", h), x("a_proj", hv), x("b_proj", m * hv)];
                    let neg_a: Vec<f32> = f32s(&format!("{p}.mixer.A_log"), hv)?.iter().map(|a| -a.exp()).collect();
                    Block::Gdp {
                        w_in: store.mat(rows(&parts, h)?, h, false)?,
                        w_out: store.mat(rows(&[x("out_proj", h)], h)?, h, false)?,
                        conv: store.vec(&f32s(&format!("{p}.mixer.conv1d.weight"), c.conv_dim() * 4)?)?,
                        neg_a: store.vec(&neg_a)?,
                        dt: store.vec(&f32s(&format!("{p}.mixer.dt_bias"), hv)?)?,
                        norm: store.vec(&f32s(&format!("{p}.mixer.norm.weight"), h)?)?,
                    }
                }
                Kind::Attn => {
                    let (nq, nk) = (c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim);
                    Block::Attn {
                        w_in: store.mat(rows(&[x("q_proj", nq), x("k_proj", nk), x("v_proj", nk)], h)?, h, false)?,
                        w_out: store.mat(rows(&[x("o_proj", h)], nq)?, nq, false)?,
                    }
                }
                Kind::Mlp => Block::Mlp {
                    up: store.mat(rows(&[x("up_proj", c.intermediate_size)], h)?, h, false)?,
                    down: store.mat(rows(&[x("down_proj", h)], c.intermediate_size)?, c.intermediate_size, false)?,
                },
            };
            let adapter = if i >= c.n_input_layers {
                let r = c.loop_adapter_rank;
                let y = |n: &str, r: usize| (format!("{p}.loop_conditioning.{n}.weight"), r);
                Some((store.mat(rows(&[y("down_proj", r)], h)?, h, false)?, store.mat(rows(&[y("up_proj", h)], r)?, r, false)?))
            } else {
                None
            };
            layers.push(Layer { block, norm: f32s(&format!("{p}.norm.weight"), h)?, adapter });
        }
        let embed = rows(&[("model.embed_tokens.weight".into(), c.vocab_size)], h)?;
        let head = if c.tie_word_embeddings { embed.clone() } else { rows(&[("lm_head.weight".into(), c.vocab_size)], h)? };
        let embed = store.mat(embed, h, true)?.ptr;
        let head = store.mat(head, h, false)?;

        // ---- modulation and caches ----
        let cond = Cond::new(&c, w)?;
        let mul = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).collect::<Vec<f32>>();
        let (mut visits, mut state, mut kv) = (Vec::new(), Vec::<CudaSlice<f32>>::new(), Vec::<CudaSlice<u16>>::new());
        for (i, pass) in c.plan() {
            let norm = &layers[i].norm;
            let mods = match pass {
                Some(k) => {
                    let l = cond.layer(w, i, k)?;
                    Mods { scale: store.vec(&mul(norm, &l.scale))?, shift: store.vec(&l.shift)?, adapter: store.vec(&l.adapter)?, gate: store.vec(&l.gate)? }
                }
                None => Mods { scale: store.vec(norm)?, shift: 0, adapter: 0, gate: 0 },
            };
            let cache = match c.layer_types[i] {
                Kind::Gdp => {
                    state.push(s.alloc_zeros(c.conv_dim() * 4)?);
                    state.push(s.alloc_zeros(hv * c.linear_key_head_dim * c.linear_value_head_dim)?);
                    [state[state.len() - 2].device_ptr(&s).0, state[state.len() - 1].device_ptr(&s).0]
                }
                Kind::Attn => {
                    for _ in 0..2 {
                        kv.push(s.alloc_zeros(kv_len(c.num_key_value_heads, ctx, c.head_dim, false)).context("KV cache (a smaller --ctx needs less)")?);
                    }
                    [kv[kv.len() - 2].device_ptr(&s).0, kv[kv.len() - 1].device_ptr(&s).0]
                }
                Kind::Mlp => [0, 0],
            };
            visits.push(Visit { layer: i, mods, cache });
        }
        let entry_norm = f32s("model.loop_seam.entry_norm.weight", h)?;
        let mut seams = Vec::new();
        for k in 0..c.n_recurrent_loops {
            let sc = cond.seam(w, k)?;
            let [a, b, m] = match &sc.entry {
                Some((scale, shift, mix)) => [store.vec(&mul(&entry_norm, scale))?, store.vec(shift)?, store.vec(mix)?],
                None => [0; 3],
            };
            seams.push([a, b, m, store.vec(&sc.exit)?]);
        }
        let update = store.mat(rows(&[("model.state_update.proj.weight".into(), h)], h)?, h, false)?;
        let nh = c.num_attention_heads;
        let net = Net {
            update,
            update_bias: store.vec(&f32s("model.state_update.proj.bias", h)?)?,
            norm: store.vec(&f32s("model.norm_f.weight", h)?)?,
            zero_freq: store.vec(&vec![0.0; c.head_dim])?,
            part: store.vec(&vec![0.0; SPLIT_GMAX * (1 + SPLIT_CMAX * HZ_ROWS)])?,
            attn_part: store.vec(&vec![0.0; nh + nh * ATTN_PARTS * (c.head_dim + 2)])?,
            ctx,
            layers,
            visits,
            embed,
            head,
            seams,
            c,
        };

        // ---- kernel, grid and op tables ----
        let name = if hz { "mega_hz2_dory" } else { "mega_dory" };
        let module = load_ptx(&cctx, mega_ptx(name).with_context(|| format!("no megakernel build {name}"))?)?;
        let func = module.load_function("mega_step")?;
        let c = &net.c;
        // The MLP's down projection stages packed bf16, the others f32; the embedding row decodes
        // from its stream words (hz_row); attention as in fast.rs.
        let embed_row = h * 2 + 32 * 4 * ((HZ_EVERY * h / 8).div_ceil(32) * 2 + 5) + 512;
        let smem = (c.intermediate_size * 2).max(h * 4).max(embed_row).max((768 + 64 + 2048) * 4) as u32;
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0 && per_sm <= 8, "megakernel occupancy {per_sm} blocks per SM");
        let grid = sms * per_sm;
        let lens = net.lens();
        let acts = s.alloc_zeros::<u16>(lens.iter().sum())?;
        let (tok, pos) = (s.alloc_zeros::<u32>(1)?, s.alloc_zeros::<i32>(1)?);
        let logits = s.alloc_zeros::<f32>(c.vocab_size)?;
        let argmax = s.alloc_zeros::<u32>(2 * grid as usize + 1)?;
        let bufs = Self::bufs(&lens, acts.device_ptr(&s).0, tok.device_ptr(&s).0, pos.device_ptr(&s).0);
        let mut table = net.ops(&bufs);
        let am = argmax.device_ptr(&s).0;
        let pg = 4 * grid as u64;
        table.push((net.head_op(&bufs, logits.device_ptr(&s).0, [am, am + pg, am + 2 * pg]), "lm_head"));
        let (ops, labels): (Vec<Op>, Vec<&'static str>) = table.into_iter().unzip();
        let nops = ops.len();
        let ops_d = s.clone_htod(bytes_of(&ops))?;
        let mut pre = ops.clone();
        pre[nops - 1] = Op { ty: OP_FEED, p: [bufs.tok, bufs.pos, 0, 0, 0, 0, 0], ..Default::default() };
        let pre_ops = s.clone_htod(bytes_of(&pre))?;
        let times = if std::env::var_os("AMAF_DORY_PROFILE").is_some() {
            Some((s.alloc_zeros::<u64>(nops + 1)?, labels.into_iter().map(|l| (l, 0.0)).collect(), 0))
        } else {
            None
        };
        let mut m = Self {
            net,
            store,
            module,
            func,
            ops: ops_d,
            nops: nops as i32,
            pre_ops,
            host: [ops, pre],
            grid,
            smem,
            bar: s.alloc_zeros(1)?,
            bar_base: 0,
            cnts: s.alloc_zeros(nops)?,
            tok,
            pos,
            logits,
            state,
            kv,
            _acts: acts,
            _argmax: argmax,
            host_pos: 0,
            last: None,
            pf: None,
            pf_tried: false,
            times,
            split_bits: None,
            lanes: None,
            spec: None,
            stream: s,
            _ctx: cctx,
        };
        if let Some(o) = split {
            m.split_setup(o)?;
        }
        Ok(m)
    }

    /// `--bit-split`: this engine is the BF16 one, whose matrices no launch reads: the draft and
    /// the exact pass (and prefill) take their place.
    fn split_setup(&mut self, opt: BitSplit) -> Result<()> {
        let (s, c, lens) = (self.stream.clone(), self.net.c.clone(), self.net.lens());
        let name = format!("mega_hz2_dory{}", opt.mode.build());
        let module = load_ptx(&self._ctx, mega_ptx(&name).with_context(|| format!("no megakernel build {name}"))?)?;
        let func = module.load_function("mega_step")?;
        // The Huffman tables of a grid are longer than those `smem` counts (hz_row).
        let smem = self.smem + opt.mode.lut_bytes() as u32;
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem as usize, None)?;
        ensure!(per_sm > 0, "{name}: occupancy 0");
        let grid = self.sms()? * per_sm;
        let argmax = (s.alloc_zeros::<f32>(grid as usize)?, s.alloc_zeros::<i32>(grid as usize)?, s.alloc_zeros::<u32>(1)?);
        let bufs = Self::bufs(&lens, self._acts.device_ptr(&s).0, self.tok.device_ptr(&s).0, self.pos.device_ptr(&s).0);
        let mut ops: Vec<Op> = self.net.ops(&bufs).into_iter().map(|o| o.0).collect();
        let parts = [argmax.0.device_ptr(&s).0, argmax.1.device_ptr(&s).0, argmax.2.device_ptr(&s).0];
        ops.push(self.net.head_op(&bufs, self.logits.device_ptr(&s).0, parts));
        let draft =
            bitsplit::Draft { func, cnts: s.alloc_zeros(ops.len())?, host: ops, ops: Vec::new(), grid, smem, bar: (s.alloc_zeros(1)?, 0), _argmax: argmax };
        self.split_bits = Some(Box::new(bitsplit::Split::new(&s, opt, draft, &module, c.hidden_size)?));
        let spec = self.spec_build()?;
        self.split_exact(spec, None)
    }

    /// The exact pass over the lanes `caches` (None: one).
    fn split_exact(&mut self, spec: Spec, caches: Option<Arc<Addrs>>) -> Result<()> {
        let (s, c) = (self.stream.clone(), &self.net.c);
        let (gdp, ring) = (self.module.load_function("pf_gdp")?, self.module.load_function("pf_gdp_ring")?);
        let launches = |o: &Op| match o.ty {
            OP_GDP => vec![(gdp.clone(), GDP[1] as u32, 256), (ring.clone(), (c.conv_dim() as u32).div_ceil(256), 256)],
            _ => Vec::new(),
        };
        let own: Vec<(u64, usize)> = self.state.iter().map(|b| (b.device_ptr(&s).0, b.len())).collect();
        let states = caches.as_ref().map_or_else(|| vec![own], |c| c.states());
        let mut sp = self.split_bits.take().context("not a --bit-split model")?;
        let m = bitsplit::Checked { spec, mats: self.split_mats(), embed: self.net.embed, hp: c.hidden_size, states, launches: &launches, lanes: caches };
        let r = sp.set_exact(&s, m);
        self.split_bits = Some(sp);
        r
    }

    fn sms(&self) -> Result<u32> {
        Ok(self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32)
    }

    fn split_mats(&self) -> HashMap<u64, &bitsplit::SplitMat> {
        self.store.mats.iter().filter_map(|m| if let Mat::Split(x) = m { Some((m.ptr(&self.stream), &**x)) } else { None }).collect()
    }

    /// Lanes of the model (1 without `enable_lanes`).
    pub fn lanes(&self) -> usize {
        self.lanes.as_ref().map_or(1, |l| l.pos.len())
    }

    /// Allocate caches for `n` sequences; lane 0 is live. Before the first token.
    pub fn enable_lanes(&mut self, n: usize) -> Result<()> {
        ensure!(self.lanes.is_none(), "lanes are already set up");
        if n <= 1 {
            return Ok(());
        }
        ensure!(self.pf.is_none() && self.host_pos == 0, "lanes must be set up before the first token");
        let s = self.stream.clone();
        let kv: Vec<_> = self.kv.iter().map(|b| (b.device_ptr(&s).0, b.len())).collect();
        let states: Vec<_> = self.state.iter().map(|b| (b.device_ptr(&s).0, b.len())).collect();
        let l = Lanes::new(&s, n, &kv, &states, self.split_bits.as_ref().map_or(0, |b| b.lane_bytes()))?;
        if let Some(sp) = self.split_bits.as_mut() {
            // Its own check runs the lanes together.
            let spec = sp.take_spec(&s)?;
            self.split_exact(spec, Some(l.caches.clone()))?;
        } else {
            self.spec = Some(self.spec_build()?);
        }
        self.lanes = Some(l);
        Ok(())
    }

    /// Make `lane` the live one.
    pub fn select(&mut self, lane: usize) -> Result<()> {
        ensure!(lane < self.lanes(), "no lane {lane}");
        let Some(l) = self.lanes.as_mut().filter(|l| l.live() != lane) else { return Ok(()) };
        l.trade_states(lane, &mut self.state);
        self.host_pos = l.go_live(lane, (self.host_pos, RingPos::default()), &mut self.kv).0;
        self.last = None;
        for (host, dev) in self.host.iter_mut().zip([&mut self.ops, &mut self.pre_ops]) {
            l.caches.repoint(host, lane);
            self.stream.memcpy_htod(bytes_of(host), dev)?;
        }
        if let Some(sp) = self.split_bits.as_mut() {
            sp.select(lane);
        }
        Ok(self.stream.memcpy_htod(&[self.host_pos as i32], &mut self.pos)?)
    }

    /// Before a prefill chunk: its table (large, so not touched by `select`) on the live lane.
    fn prefill_lane(&mut self) -> Result<()> {
        let (Some(l), Some(pf)) = (&self.lanes, &mut self.pf) else { return Ok(()) };
        if pf.lane == l.live() {
            return Ok(());
        }
        let size = std::mem::size_of::<Op>();
        for i in (0..pf.steps.len()).filter(|&i| matches!(pf.steps[i], Step::Gdp | Step::Attn)) {
            let (a, b) = (i * pf.t, (i + 1) * pf.t);
            l.caches.repoint(&mut pf.host[a..b], l.live());
            self.stream.memcpy_htod(bytes_of(&pf.host[a..b]), &mut pf.ops.slice_mut(a * size..b * size))?;
        }
        pf.lane = l.live();
        Ok(())
    }

    /// Feed one token to each of several lanes; returns each one's greedy next token, the same
    /// as `select` and `step` on the lanes one by one. Their logits: `batch_logits`.
    pub fn batch_step(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        let mut l = self.lanes.take().context("lanes are not set up")?;
        let r = self.batch_run(&mut l, feeds);
        self.lanes = Some(l);
        r
    }

    fn batch_run(&mut self, l: &mut Lanes, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        let on = l.lanes_of(feeds, self.host_pos, self.net.ctx)?;
        let y = if let Some((sp, mut live)) = self.split_live() {
            sp.batch(&mut live, &l.at(feeds))?
        } else {
            let sp = self.spec.as_mut().context("no verify build")?;
            l.launch(&self.stream, (&mut self.bar, &mut self.bar_base), None, sp, (false, &on), feeds)?
        };
        self.host_pos = l.advance(false, on);
        self.last = None;
        self.stream.memcpy_htod(&[self.host_pos as i32], &mut self.pos)?;
        Ok(y)
    }

    /// Does `batch_step` have the answer to `t` on `lane` already (checked ahead: `--bit-split`)?
    pub fn batch_ready(&self, lane: usize, t: u32) -> bool {
        self.split_bits.as_ref().is_some_and(|sp| sp.covers(lane, t))
    }

    /// A lane's logits after a `batch_step` it took part in (until the next batch).
    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        let l = self.lanes.as_ref().context("lanes are not set up")?;
        if let Some(sp) = &self.split_bits {
            return sp.lane_logits(&self.stream, self.net.c.vocab_size, lane);
        }
        self.spec.as_ref().context("no batch step yet")?.logits_of(&self.stream, l.slot(lane)?.0, self.net.c.vocab_size)
    }

    /// The verify build: `SPEC_T` tokens per launch, bit-identical to as many steps.
    fn spec_build(&self) -> Result<Spec> {
        let (s, net, t) = (&self.stream, &self.net, SPEC_T);
        let c = &net.c;
        let hz = self.store.lay.hz;
        let name = if hz { "mega_hz2_dory_spec" } else { "mega_dory_spec" };
        let module = load_ptx(&self._ctx, mega_ptx(name).with_context(|| format!("no megakernel build {name}"))?)?;
        let func = module.load_function("mega_step")?;
        let fixed = func.get_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)? as usize;
        let limit = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        // The packed inputs of t tokens. Those of the MLP's down projection that do not fit go to
        // global memory (AMAF_SPEC_XCAP: less fits, as on a smaller GPU).
        let env = std::env::var("AMAF_SPEC_XCAP").ok().and_then(|v| v.parse().ok());
        let cap = (limit - fixed.min(limit)).min(env.unwrap_or(usize::MAX));
        let row = c.intermediate_size * 2;
        let xg_t = (cap / row).min(t);
        ensure!(xg_t > 0, "{name}: one input of the MLP ({row} bytes) exceeds {cap} bytes of shared memory");
        // (The decode step's shared memory: with --hz its embedding rows need the most.)
        let decode = if hz { self.smem as usize } else { 0 };
        let smem = (t * c.hidden_size * 2).max(xg_t * row).max((768 + 64 + 2048) * 4).max(decode);
        ensure!(smem + fixed <= limit, "{name}: {smem} + {fixed} shared bytes, limit {limit}");
        func.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(256, smem, None)?;
        ensure!(per_sm > 0, "{name}: occupancy 0");
        let grid = self.sms()? * per_sm;
        let xg = if xg_t < t { Some(s.alloc_zeros::<u8>(grid as usize * (t - xg_t) * row)?) } else { None };
        // A token's region: activations, logits, argmax partials and counter, GDP projections.
        let al = |b: usize| b.next_multiple_of(256);
        let lens = net.lens();
        let logits = al(lens.iter().sum::<usize>() * 2);
        let pv = logits + al(c.vocab_size * 4);
        let pi = pv + al(grid as usize * 4);
        let done = pi + al(grid as usize * 4);
        let (kept, keep_row) = net.keep_row();
        let ts = done + 256 + kept * keep_row;
        let region = s.alloc_zeros::<u8>(ts * t)?;
        let (tok, pos) = (s.alloc_zeros::<u32>(t)?, s.alloc_zeros::<i32>(t)?);
        let (r, t0, p0) = (region.device_ptr(s).0, tok.device_ptr(s).0, pos.device_ptr(s).0);
        let mut tables: Vec<Vec<Op>> = (0..t as u64)
            .map(|i| {
                let base = r + i * ts as u64;
                let b = Bufs { keep: base + (done + 256) as u64, ..Self::bufs(&lens, base, t0 + 4 * i, p0 + 4 * i) };
                let mut ops: Vec<Op> = net.ops(&b).into_iter().map(|o| o.0).collect();
                ops.push(net.head_op(&b, base + logits as u64, [pv, pi, done].map(|o| base + o as u64)));
                ops
            })
            .collect();
        let groups = (c.num_key_value_heads * (c.num_attention_heads / c.num_key_value_heads).div_ceil(2)) as i32;
        for o in tables.iter_mut().flatten().filter(|o| o.ty == OP_ATTN_STD) {
            // As many parts as in a decode step (mega.cu attn_parts).
            o.sp_pad = o.sp.min(self.grid as i32 / groups).max(1);
        }
        // --hz: every token sums a split-K GEMV in partials of its own (mega.cu SPLIT_PART); the
        // BF16 build inside one warp.
        let split_part = if hz { Some(s.alloc_zeros::<f32>(t * SPLIT_GMAX * (1 + SPLIT_CMAX * HZ_ROWS))?) } else { None };
        let part = split_part.as_ref().map_or(0, |b| b.device_ptr(s).0);
        // GEMVs once, for all tokens; runs of other ops token by token.
        let (mut host, mut i, n) = (Vec::<Op>::new(), 0, tables[0].len());
        let mut who = Vec::new();
        while i < n {
            let o = tables[0][i];
            if o.ty == OP_GEMV {
                let spill = o.in_mode == IN_RELU2 && xg_t < t;
                let g = if spill { xg.as_ref().unwrap().device_ptr(s).0 } else { 0 };
                host.push(Op { ts: ts as i64, part: if o.sp > 0 { part } else { 0 }, xg: g, xg_t: xg_t as i32, ..o });
                who.push(None);
                i += 1;
            } else {
                let j = (i..n).find(|&j| tables[0][j].ty == OP_GEMV).unwrap_or(n);
                for (k, tb) in tables.iter().enumerate() {
                    host.extend_from_slice(&tb[i..j]);
                    who.extend(std::iter::repeat_n(Some(k), j - i));
                }
                i = j;
            }
        }
        Ok(Spec {
            phases: Vec::new(),
            ts,
            offsets: Vec::new(),
            t,
            func,
            ops: s.alloc_zeros(1)?,
            who,
            logits,
            nops: host.len() as i32,
            host,
            grid,
            smem: smem as u32,
            cnts: s.alloc_zeros(1)?,
            _region: region,
            _split_part: split_part,
            _xg: xg,
            module,
            tok,
            pos,
            snaps: Vec::new(),
            mtp_tmp: Vec::new(),
            prof: None,
        })
    }

    fn split_live(&mut self) -> Option<(&mut bitsplit::Split, bitsplit::Live<'_>)> {
        let sp = self.split_bits.as_mut()?;
        let (s, c, e) = (&self.stream, &self.net.c, self.net.embed);
        let embed = self.store.mats.iter().find_map(|m| {
            if let Mat::Split(x) = m
                && m.ptr(s) == e
            {
                Some(&**x)
            } else {
                None
            }
        })?;
        let live = bitsplit::Live {
            s: s.clone(),
            ctx: self.net.ctx,
            hp: c.hidden_size,
            vocab: c.vocab_size,
            embed,
            host_pos: &mut self.host_pos,
            tok: &mut self.tok,
            pos: &mut self.pos,
            logits: &self.logits,
            ple: None,
        };
        Some((sp, live))
    }

    pub fn is_split(&self) -> bool {
        self.split_bits.is_some()
    }

    /// `Runner::advance`.
    pub fn split_advance(&mut self, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        let (sp, mut l) = self.split_live().context("not a --bit-split model")?;
        sp.advance(&mut l, t, most, choose)
    }

    pub fn split_stats(&self) -> Option<SplitStats> {
        self.split_bits.as_ref().map(|s| s.stats)
    }

    /// Page-locked host RAM of the weights, and VRAM of the check's buffers.
    pub fn split_bytes(&self) -> (usize, usize) {
        (self.split_mats().values().map(|m| m.host_bytes()).sum(), self.split_bits.as_ref().map_or(0, |s| s.buffer_bytes()))
    }

    fn bufs(lens: &[usize; 9], base: u64, tok: u64, pos: u64) -> Bufs {
        let mut at = base;
        let [h, inp, st, li, u, xn, ad, proj, act] = lens.map(|n| {
            at += 2 * n as u64;
            at - 2 * n as u64
        });
        Bufs { h, inp, st, li, u, xn, ad, proj, act, tok, pos, keep: 0 }
    }

    /// Blocks of the grid, ops per token.
    pub fn mega_info(&self) -> (u32, i32) {
        (self.grid, self.nops)
    }

    pub fn weight_bytes(&self) -> usize {
        self.store.mats.iter().map(Mat::bytes).sum()
    }

    pub fn cache_bytes(&self) -> usize {
        self.state.iter().map(|b| b.len() * 4).sum::<usize>() + self.kv.iter().map(|b| b.len() * 2).sum::<usize>()
    }

    pub fn context(&self) -> usize {
        self.net.ctx
    }

    pub fn logits(&self) -> Result<Vec<f32>> {
        if let Some(sp) = &self.split_bits {
            return sp.logits(&self.stream, self.net.c.vocab_size);
        }
        Ok(self.stream.clone_dtoh(&self.logits)?)
    }

    pub fn synchronize(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }

    pub fn reset(&mut self) -> Result<()> {
        if let Some(sp) = &mut self.split_bits {
            sp.clear();
        }
        for b in &mut self.state {
            self.stream.memset_zeros(b)?;
        }
        self.stream.memset_zeros(&mut self.pos)?;
        self.host_pos = 0;
        self.last = None;
        Ok(())
    }

    fn kv_layout(&self) -> Layout {
        let c = &self.net.c;
        Layout { heads: c.num_key_value_heads, ctx: self.net.ctx, hd: c.head_dim }
    }

    /// Copy the state (KV rows up to the position, GDP rings and states of every pass) to host memory.
    pub fn save(&mut self) -> Result<Snapshot> {
        if let Some((sp, l)) = self.split_live() {
            sp.settle(&l)?;
        }
        let (s, l, mut kv) = (&self.stream, self.kv_layout(), Vec::new());
        for c in &self.kv {
            save_rows(s, l, 0..self.host_pos, None, &mut kv, |r, b| Ok(s.memcpy_dtoh(&c.slice(r.start / 2..r.end / 2), b)?))?;
        }
        let state = self.state.iter().map(|b| Ok(StateBuf::pack(s.clone_dtoh(b)?))).collect::<Result<_>>()?;
        Ok(Snapshot::new(self.host_pos, kv, state))
    }

    /// Load a state saved by `save` on this model.
    pub fn restore(&mut self, snap: &Snapshot) -> Result<()> {
        let (s, l, r) = (self.stream.clone(), self.kv_layout(), snap.reader());
        ensure!(r.len() == (self.kv.len() * l.heads, self.state.len()) && r.pos() <= l.ctx, "snapshot of another model");
        if let Some(sp) = &mut self.split_bits {
            sp.clear();
        }
        let mut i = 0;
        for c in &mut self.kv {
            restore_rows(&s, l, &r, &mut i, None, |r, b| Ok(s.memcpy_htod(b, &mut c.slice_mut(r.start / 2..r.end / 2))?))?;
        }
        for (i, b) in self.state.iter_mut().enumerate() {
            s.memcpy_htod(&*r.state(i)?, b)?;
        }
        s.memcpy_htod(&[r.pos() as i32], &mut self.pos)?;
        s.synchronize()?;
        self.host_pos = r.pos();
        self.last = None;
        Ok(())
    }

    /// Run one token; `pre`: without the lm_head.
    fn launch(&mut self, token: Option<u32>, pre: bool) -> Result<()> {
        ensure!(self.host_pos < self.net.ctx, "context limit {} reached", self.net.ctx);
        if let Some(t) = token {
            self.stream.memcpy_htod(&[t], &mut self.tok)?;
        }
        let cfg = LaunchConfig { grid_dim: (self.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: self.smem };
        let null = 0u64;
        // SAFETY: the arguments match mega_step; the op table points at buffers self owns.
        unsafe {
            let mut b = self.stream.launch_builder(&self.func);
            b.arg(if pre { &self.pre_ops } else { &self.ops }).arg(&self.nops).arg(&mut self.bar).arg(&self.bar_base);
            match &mut self.times {
                Some((t, ..)) => b.arg(t),
                None => b.arg(&null),
            };
            b.arg(&mut self.cnts);
            b.launch_cooperative(cfg)?;
        }
        self.bar_base += (self.nops as u64 - 1) * self.grid as u64;
        self.host_pos += 1;
        Ok(())
    }

    /// Feed `token` (default: the last one generated); returns the greedy next token.
    pub fn step(&mut self, token: Option<u32>) -> Result<u32> {
        if let Some((sp, mut l)) = self.split_live() {
            return sp.step(&mut l, token);
        }
        ensure!(token.is_some() || self.last.is_some(), "first step needs a token");
        self.launch(token, false)?;
        let next = self.stream.clone_dtoh(&self.tok)?[0];
        self.last = Some(next);
        if let Some((t, sum, n)) = &mut self.times {
            let t = self.stream.clone_dtoh(t)?;
            sum.iter_mut().zip(t.windows(2)).for_each(|(s, w)| s.1 += (w[1] - w[0]) as f64 * 1e-6);
            *n += 1;
        }
        Ok(next)
    }

    /// Feed a prompt chunk; returns the greedy next token after its last id. All ids but the
    /// last run batched (AMAF_PREFILL=0: one by one).
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        let (&last, head) = ids.split_last().context("empty chunk")?;
        ensure!(self.host_pos + ids.len() <= self.net.ctx, "context limit {} reached", self.net.ctx);
        if let Some((sp, l)) = self.split_live() {
            sp.leave(&l)?;
        }
        if head.len() > 1 && !self.pf_tried && std::env::var("AMAF_PREFILL").map_or(true, |v| v != "0") {
            self.pf_tried = true;
            match self.prefill_setup() {
                Ok(p) => self.pf = Some(p),
                Err(e) => crate::runtime::note!("batched prefill off ({e:#}): prompts run token by token"),
            }
        }
        if let Some(t) = self.pf.as_ref().map(|p| p.t).filter(|_| head.len() > 1) {
            for c in head.chunks(t) {
                self.prefill_chunk(c)?;
            }
        } else if let Some((sp, mut l)) = self.split_live() {
            return sp.feed(&mut l, ids);
        } else {
            for &t in head {
                self.launch(Some(t), true)?;
            }
        }
        self.step(Some(last))
    }

    /// Chunks of AMAF_PREFILL_T tokens (default 512, --hz 1024; halved while the buffers would
    /// take more than half the free VRAM).
    fn prefill_setup(&mut self) -> Result<Pf> {
        let s = &self.stream.clone();
        check_bf16_gemm(&self._ctx, s)?;
        let joins: HashMap<u64, bitsplit::Part> = self.split_mats().into_iter().map(|(p, m)| (p, m.whole(s))).collect();
        let hzs: HashMap<u64, &HzMat> = self.store.mats.iter().filter_map(|m| if let Mat::Hz(h) = m { Some((m.ptr(s), h)) } else { None }).collect();
        let hz = !hzs.is_empty();
        let lens = self.net.lens();
        let one = self.net.ops(&Self::bufs(&lens, 0, 0, 0));
        let gemms = || one.iter().map(|(o, _)| o).filter(|o| o.ty == OP_GEMV);
        let max = |f: &dyn Fn(&Op) -> usize| gemms().map(f).max().unwrap_or(0);
        let (kmax, nmax) = (max(&|o| o.k as usize), max(&|o| o.n as usize));
        let wmax = if hz { max(&|o| o.k as usize * o.n as usize) } else { 1 };
        let c = &self.net.c;
        let (act, qn) = (lens.iter().sum::<usize>(), c.num_attention_heads * c.head_dim);
        let per_tok = (act + kmax) * 2 + (nmax + qn) * 4 + one.len() * std::mem::size_of::<Op>() + 8;
        let free = self._ctx.mem_get_info()?.0;
        let mut t: usize = std::env::var("AMAF_PREFILL_T").ok().and_then(|v| v.parse().ok()).unwrap_or(if hz { 1024 } else { 512 }).max(1);
        // + cuBLAS workspace and kernels.
        let need = |t: usize| t * per_tok + wmax * 2 + (64 << 20);
        while t > 16 && need(t) > free / 2 {
            t /= 2;
        }
        ensure!(need(t) <= free, "not enough free VRAM");
        let acts = s.alloc_zeros::<u16>(act * t)?;
        let (tok, pos) = (s.alloc_zeros::<u32>(t)?, s.alloc_zeros::<i32>(t)?);
        let (a0, t0, p0) = (acts.device_ptr(s).0, tok.device_ptr(s).0, pos.device_ptr(s).0);
        let mut tables: Vec<Vec<Op>> = (0..t as u64)
            .map(|i| self.net.ops(&Self::bufs(&lens, a0 + i * 2 * act as u64, t0 + 4 * i, p0 + 4 * i)).into_iter().map(|o| o.0).collect())
            .collect();
        if let Some(sp) = &mut self.split_bits {
            sp.pf_tables(s, self.net.c.hidden_size, tables.iter_mut().map(|t| &mut t[..]), None)?;
        }
        let mut flat = Vec::with_capacity(one.len() * t);
        let mut steps = Vec::with_capacity(one.len());
        for (i, (o, _)) in one.iter().enumerate() {
            flat.extend(tables.iter().map(|tb| tb[i]));
            steps.push(match o.ty {
                OP_GEMV => Step::Gemm { n: o.n, k: o.k, w: o.w, hz: hzs.get(&o.w).map(|h| (h.slices, h.split)), join: joins.get(&o.w).copied() },
                OP_GDP => Step::Gdp,
                OP_ATTN_STD => Step::Attn,
                _ => Step::Block,
            });
        }
        let load = |n: &str, smem: u32| -> Result<CudaFunction> {
            let f = self.module.load_function(n)?;
            if smem > 0 {
                f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem as i32)?;
            }
            Ok(f)
        };
        // Tensor-core attention: bf16 mma needs sm_80 (AMAF_PF_FA=0: off).
        let cc = self._ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let fa = if cc >= 8 && std::env::var("AMAF_PF_FA").map_or(true, |v| v != "0") {
            let f = load_ptx(&self._ctx, FATTN_PTX)?.load_function("fa_std_128s")?;
            let sz = fa_smem(c.head_dim as u32, 32);
            f.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, sz as i32)?;
            Some((f, sz))
        } else {
            None
        };
        Ok(Pf {
            t,
            blas: cudarc::cublas::CudaBlas::new(s.clone())?,
            f: PfFuncs {
                stage: load("pf_stage", self.smem)?,
                finish: load("pf_finish", 0)?,
                dequant: load("pf_dequant", 0)?,
                block: load("pf_block", self.smem)?,
                gdp: load("pf_gdp", 0)?,
                ring: load("pf_gdp_ring", 0)?,
                kq: load("pf_attn_kq", self.smem)?,
                fa,
                attn: load("pf_attn_q", pf_attn_smem(c.head_dim as u32, PF_QW))?,
            },
            q: s.alloc_zeros(t * qn)?,
            ops: s.clone_htod(bytes_of(&flat))?,
            host: if self.lanes.is_some() { flat } else { Vec::new() },
            // The table names the caches of the lane that is live now.
            lane: self.lanes.as_ref().map_or(0, |l| l.live()),
            steps,
            tok,
            pos,
            _acts: acts,
            x: s.alloc_zeros(t * kmax)?,
            y: s.alloc_zeros(t * nmax)?,
            w: s.alloc_zeros(wmax)?,
        })
    }

    /// Run up to `pf.t` prompt tokens batched (no logits): caches and states advance.
    fn prefill_chunk(&mut self, ids: &[u32]) -> Result<()> {
        use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
        self.prefill_lane()?;
        let (n, p0, s) = (ids.len(), self.host_pos, self.stream.clone());
        if let Some((sp, l)) = self.split_live() {
            let (s, embed, hp) = (l.s.clone(), l.embed, l.hp);
            sp.pf_embed_ids(&s, embed, hp, ids)?;
        }
        let c = &self.net.c;
        let pf = self.pf.as_mut().context("prefill not set up")?;
        ensure!(n <= pf.t, "prefill chunk of {n} tokens, at most {}", pf.t);
        s.memcpy_htod(ids, &mut pf.tok.slice_mut(0..n))?;
        let posv: Vec<i32> = (p0..p0 + n).map(|p| p as i32).collect();
        s.memcpy_htod(&posv, &mut pf.pos.slice_mut(0..n))?;
        let (x, y, q, wb) = (pf.x.device_ptr(&s).0, pf.y.device_ptr(&s).0, pf.q.device_ptr(&s).0, pf.w.device_ptr(&s).0);
        let (nt, nu, f) = (n as i32, n as u32, &pf.f);
        let grid = |x: u32, y: u32, threads: u32, smem: u32| LaunchConfig { grid_dim: (x, y, 1), block_dim: (threads, 1, 1), shared_mem_bytes: smem };
        let (nh, nkv, hd) = (c.num_attention_heads as u32, c.num_key_value_heads as u32, c.head_dim as u32);
        let conv = c.conv_dim() as u32;
        for (i, st) in pf.steps.iter().enumerate() {
            let ops = pf.ops.device_ptr(&s).0 + (i * pf.t * std::mem::size_of::<Op>()) as u64;
            // SAFETY: arguments match the kernels (mega.cu, dory.cuh, fattn.cu); `ops` holds a
            // descriptor per token, whose buffers and matrices self owns.
            unsafe {
                match *st {
                    Step::Gemm { n: rows, k, w, hz, join } => {
                        s.launch_builder(&f.stage).arg(&ops).arg(&x).launch(grid(nu, 1, 256, self.smem))?;
                        let mut wd = w;
                        if let Some((slices, split)) = hz {
                            let threads = (slices * 32 * HZ_ROWS) as u32;
                            s.launch_builder(&f.dequant).arg(&w).arg(&k).arg(&(split as i32)).arg(&wb).launch(grid(threads.div_ceil(128), 1, 128, 0))?;
                            wd = wb;
                        }
                        if let Some(p) = &join {
                            wd = self.split_bits.as_mut().unwrap().dequant(&s, p)?;
                        }
                        let (one, zero) = (1.0f32, 0.0f32);
                        cudarc::cublas::result::gemm_ex(
                            *pf.blas.handle(),
                            cublasOperation_t::CUBLAS_OP_T,
                            cublasOperation_t::CUBLAS_OP_N,
                            rows,
                            nt,
                            k,
                            (&raw const one).cast(),
                            wd as *const _,
                            cudaDataType::CUDA_R_16BF,
                            k,
                            x as *const _,
                            cudaDataType::CUDA_R_16BF,
                            k,
                            (&raw const zero).cast(),
                            y as *mut _,
                            cudaDataType::CUDA_R_32F,
                            rows,
                            cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        )?;
                        s.launch_builder(&f.finish).arg(&ops).arg(&y).arg(&rows).launch(grid((rows as u32).div_ceil(256), nu, 256, 0))?;
                    }
                    Step::Block => {
                        s.launch_builder(&f.block).arg(&ops).launch(grid(nu, 1, 256, self.smem))?;
                    }
                    Step::Gdp => {
                        s.launch_builder(&f.gdp).arg(&ops).arg(&nt).launch(grid(GDP[1] as u32, 1, 256, 0))?;
                        s.launch_builder(&f.ring).arg(&ops).arg(&nt).launch(grid(conv.div_ceil(256), 1, 256, 0))?;
                    }
                    Step::Attn => {
                        s.launch_builder(&f.kq).arg(&ops).arg(&q).launch(grid(nkv + nh, nu, 256, self.smem))?;
                        let queries = nu * (nh / nkv);
                        if let Some((fa, sz)) = &f.fa {
                            s.launch_builder(fa).arg(&ops).arg(&q).arg(&nt).launch(grid(nkv, queries.div_ceil(64), 128, *sz))?;
                        } else {
                            let cfg = grid(nkv, queries.div_ceil(8 * PF_QW), 256, pf_attn_smem(hd, PF_QW));
                            s.launch_builder(&f.attn).arg(&ops).arg(&q).arg(&nt).arg(&(PF_QW as i32)).launch(cfg)?;
                        }
                    }
                }
            }
        }
        s.memcpy_htod(&[(p0 + n) as i32], &mut self.pos)?;
        self.host_pos += n;
        Ok(())
    }
}

impl Drop for DoryFast {
    fn drop(&mut self) {
        let Some((_, ops, n)) = self.times.take().filter(|t| t.2 > 0) else { return };
        let mut by: Vec<(&str, usize, f64)> = Vec::new();
        for (l, ms) in ops {
            match by.iter_mut().find(|b| b.0 == l) {
                Some(b) => (b.1, b.2) = (b.1 + 1, b.2 + ms),
                None => by.push((l, 1, ms)),
            }
        }
        by.sort_by(|a, b| b.2.total_cmp(&a.2));
        eprintln!("dory2 profile, {n} tokens, {:.2} ms per token:", by.iter().map(|b| b.2).sum::<f64>() / n as f64);
        for (l, k, ms) in by {
            eprintln!("  {l:14} x{k:<4} {:8.3} ms", ms / n as f64);
        }
    }
}
