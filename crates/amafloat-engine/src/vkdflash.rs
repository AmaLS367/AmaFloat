//! The DFlash 2 drafter (dflash.rs) on the Vulkan engine: the same passes, the small kernels
//! in shaders/dflash.comp and the matrix products in the batched prefill's GEMM (`op_gemm`).
//! A block pass is one recorded graph; a context append one graph per row count. Weights are
//! BF16. Not built for Metal.

use std::collections::HashMap;

use amafloat_gpu::device::{Buffer, Gpu, Graph, Step};
use anyhow::{Context, Result, bail, ensure};

pub use crate::dflash_config::DflashConfig;
use crate::loader::RawTensor;
use crate::vkfast::VkOp;

/// Keys per attention split (dflash.comp K_ATTN).
const ATTN_CH: usize = 256;
/// Context rows projected per append pass.
const APPEND_ROWS: usize = 64;
/// State words (dflash.comp ST_*), then the row counts of the GEMMs.
const ST_ANCHOR: usize = 0;
const ST_POS: usize = 1;
const ST_POS0: usize = 3;
const M_BLOCK: usize = 4;
const M_DRAFTS: usize = 5;
const M_APPEND: usize = 6;
const STATE_WORDS: usize = 8;

struct Layer {
    ln1: Buffer,
    ln2: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    o: Buffer,
    qn: Buffer,
    kn: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    kp_attn: Buffer,
    kp_mlp: Buffer,
    base_attn: Buffer,
    base_mlp: Buffer,
    kc: Buffer,
    vc: Buffer,
}

/// An op table under construction with its dispatches.
#[derive(Default)]
struct Rec {
    ops: Vec<VkOp>,
    steps: Vec<(&'static str, [u32; 3], [u32; 2])>,
}

impl Rec {
    fn op(&mut self, kernel: &'static str, groups: [usize; 2], op: VkOp) {
        self.spec_op(kernel, [1, 1, 0], groups, op);
    }

    /// `op` with the kernel's specialization constants.
    fn spec_op(&mut self, kernel: &'static str, spec: [u32; 3], groups: [usize; 2], op: VkOp) {
        self.ops.push(op);
        self.steps.push((kernel, spec, groups.map(|g| g as u32)));
    }

    fn steps<'a>(&self) -> Vec<Step<'a>> {
        self.steps.iter().enumerate().map(|(i, &(kernel, spec, groups))| Step::OpGrid { kernel, spec, idx: i as i32, groups }).collect()
    }

    /// y f32 [m][n] = x [m][k] w[n][k]^T, m the word at `m_addr` (`rows` at most).
    fn gemm_f32(&mut self, x: u64, w: u64, y: u64, (rows, n, k): (usize, usize, usize), m_addr: u64) {
        let op = VkOp { n: n as i32, k: k as i32, x, w, y, p: [m_addr, 0, 0, 0, 0, 0, 0, 0], ..Default::default() };
        self.op("op_gemm", [n.div_ceil(64), rows.div_ceil(64)], op);
    }

    fn tobf(&mut self, x: u64, y: u64, n: usize) {
        self.op("op_df_tobf", [n.div_ceil(256).min(4096), 1], VkOp { n: n as i32, x, y, ..Default::default() });
    }

    /// `gemm_f32` into the scratch `tmp`, then rounded to the bf16 `y`.
    fn gemm(&mut self, x: u64, w: u64, y: u64, dims: (usize, usize, usize), m_addr: u64, tmp: u64) {
        self.gemm_f32(x, w, tmp, dims, m_addr);
        self.tobf(tmp, y, dims.0 * dims.1);
    }

    fn record(self, vk: &Gpu) -> Result<(Buffer, Graph)> {
        let table = vk.upload(&self.ops)?;
        let steps = self.steps();
        let graph = vk.record(table.addr, &steps)?;
        Ok((table, graph))
    }
}

/// A DFlash 2 drafter on a Vulkan device with its context KV cache (`len` positions). Its
/// graphs and buffers belong to the `Gpu` passed to `new`: drop it first.
pub struct VkDflash {
    // Graphs first: dropped before the buffers they use.
    block: (Graph, Buffer),
    appends: HashMap<usize, (Graph, Buffer)>,
    /// Weights and block-pass buffers only the block graph points at.
    _keep: Vec<Buffer>,
    pub cfg: DflashConfig,
    layers: Vec<Layer>,
    fc: Buffer,
    hidden_norm: Buffer,
    inv_freq: Buffer,
    /// `[state words]` (positions, anchor, row counts).
    state: Buffer,
    /// f32 GEMM outputs before rounding, and the MLP's second one.
    tmp: Buffer,
    _tmp2: Buffer,
    /// Capture rows of an append, then their projections.
    feats: Buffer,
    craw: Buffer,
    c: Buffer,
    ck: Buffer,
    cv: Buffer,
    out: Buffer,
    /// The block's top-k candidates and drafts.
    _tv: Buffer,
    _ti: Buffer,
    _toks: Buffer,
    readback: Buffer,
    max_ctx: usize,
    len: usize,
}

impl VkDflash {
    /// `w`: the drafter's tensors (checkpoint names); `embed`, `head`: the target's input
    /// embedding and lm_head, BF16 `[vocab][hidden]`. `max_ctx`: context positions.
    pub fn new(vk: &Gpu, cfg: DflashConfig, w: &HashMap<String, RawTensor>, embed: &[u16], head: &[u16], max_ctx: usize) -> Result<Self> {
        let c = &cfg;
        let (h, hd, nh, nkv, im, bk) = (c.hidden, c.head_dim, c.heads, c.kv_heads, c.inter, c.block);
        ensure!(h.is_multiple_of(8) && im.is_multiple_of(8) && (nh * hd).is_multiple_of(8), "--dflash: dims must be multiples of 8");
        ensure!(bk * hd <= 4096, "--dflash: block x head_dim {} > 4096 on Vulkan", bk * hd);
        let groups = h / c.conv_group;
        // Shared memory of the attention and top-k kernels (their arrays and a 1 KiB reduction).
        let shared = (bk * hd * 4 + bk * 256 * 4).max(128 * c.top_k * 8) + 2048;
        ensure!(shared <= vk.spec_shared(), "--dflash: needs {shared} B of shared memory, the device has {}", vk.spec_shared());
        let nf = c.target_layer_ids.len();
        let up = |name: &str, n: usize| -> Result<Buffer> {
            let t = w.get(name).with_context(|| format!("draft model: no {name}"))?;
            let v = t.bf16().with_context(|| name.to_string())?;
            ensure!(v.len() == n, "draft model: {name} has {} values, expected {n}", v.len());
            vk.upload(&v)
        };
        ensure!(embed.len() == c.vocab * h, "target embedding: {} values, expected {} x {h}", embed.len(), c.vocab);
        ensure!(head.len() == c.vocab * h, "target lm_head: {} values, expected {} x {h}", head.len(), c.vocab);
        let kv_len = nkv * max_ctx * hd;
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let p = format!("layers.{l}");
            layers.push(Layer {
                ln1: up(&format!("{p}.input_layernorm.weight"), h)?,
                ln2: up(&format!("{p}.post_attention_layernorm.weight"), h)?,
                q: up(&format!("{p}.self_attn.q_proj.weight"), nh * hd * h)?,
                k: up(&format!("{p}.self_attn.k_proj.weight"), nkv * hd * h)?,
                v: up(&format!("{p}.self_attn.v_proj.weight"), nkv * hd * h)?,
                o: up(&format!("{p}.self_attn.o_proj.weight"), h * nh * hd)?,
                qn: up(&format!("{p}.self_attn.q_norm.weight"), hd)?,
                kn: up(&format!("{p}.self_attn.k_norm.weight"), hd)?,
                gate: up(&format!("{p}.mlp.gate_proj.weight"), im * h)?,
                up: up(&format!("{p}.mlp.up_proj.weight"), im * h)?,
                down: up(&format!("{p}.mlp.down_proj.weight"), h * im)?,
                kp_attn: up(&format!("{p}.attention_conv.kernel_projection.weight"), 4 * groups * h)?,
                kp_mlp: up(&format!("{p}.mlp_conv.kernel_projection.weight"), 4 * groups * h)?,
                base_attn: up(&format!("{p}.attention_conv.base_kernel"), 4 * h)?,
                base_mlp: up(&format!("{p}.mlp_conv.base_kernel"), 4 * h)?,
                kc: vk.alloc(kv_len * 2)?,
                vc: vk.alloc(kv_len * 2)?,
            });
        }
        let cb = |name: &str| up(name, c.vocab * c.rank).or_else(|_| up(&format!("{name}.weight"), c.vocab * c.rank));
        let (fc, hidden_norm, norm) = (up("fc.weight", h * nf * h)?, up("hidden_norm.weight", h)?, up("norm.weight", h)?);
        let hproj = up("candidate_selector.hidden_projection.weight", c.rank * h)?;
        let (pred_cb, succ_cb) = (cb("candidate_selector.predecessor_codebook")?, cb("candidate_selector.successor_codebook")?);
        let (embed, head) = (vk.upload(embed)?, vk.upload(head)?);
        // transformers' default RoPE: inv_freq = 1 / theta^(2i / hd), in f32.
        let inv: Vec<f32> = (0..hd / 2).map(|i| 1.0 / (c.rope_theta as f32).powf((2 * i) as f32 / hd as f32)).collect();
        let inv_freq = vk.upload(&inv)?;

        let state = vk.alloc(STATE_WORDS * 4)?;
        let big = (bk * im).max(bk * nh * hd).max(bk * h).max(bk * 4 * groups).max(APPEND_ROWS * h).max(APPEND_ROWS * nkv * hd);
        let (tmp, tmp2) = (vk.alloc(big * 4)?, vk.alloc(bk * im * 4)?);
        let bf = |n: usize| vk.alloc(n * 2);
        let (hs, x, xc, dynb) = (bf(bk * h)?, bf(bk * h)?, bf(bk * h)?, bf(bk * 4 * groups)?);
        let (q, kb, vb, att, o) = (bf(bk * nh * hd)?, bf(bk * nkv * hd)?, bf(bk * nkv * hd)?, bf(bk * nh * hd)?, bf(bk * h)?);
        let (a, out) = (bf(bk * im)?, bf(bk * h)?);
        // Splits a block pass can need: the context's, or the window's.
        let all = (max_ctx + bk).div_ceil(ATTN_CH);
        let splits = if c.window > 0 { all.min((c.window + bk + ATTN_CH).div_ceil(ATTN_CH) + 1) } else { all };
        let (pm, pl, pacc) = (vk.alloc(nh * splits * bk * 4)?, vk.alloc(nh * splits * bk * 4)?, vk.alloc(nh * splits * bk * hd * 4)?);
        let logits = vk.alloc((bk - 1) * c.vocab * 4)?;
        let (tv, ti) = (vk.alloc((bk - 1) * c.top_k * 4)?, vk.alloc((bk - 1) * c.top_k * 4)?);
        let (gp, toks) = (vk.alloc((bk - 1) * c.rank * 4)?, vk.alloc((bk - 1) * 4)?);
        let readback = vk.alloc_host((bk - 1) * 4, false)?;

        let st = state.addr;
        let word = |i: usize| st + 4 * i as u64;
        let (eps, scale) = (c.eps, 1.0 / (hd as f32).sqrt());
        let mut r = Rec::default();
        let rms = |r: &mut Rec, x: u64, y: u64, w: u64| {
            r.op("op_df_rmsnorm", [bk, 1], VkOp { k: h as i32, f0: eps, x, y, w, ..Default::default() });
        };
        let conv = |r: &mut Rec, x: u64, base: u64, post: bool, y: u64| {
            let op = VkOp {
                k: h as i32,
                i0: c.conv_group as i32,
                i1: (4 * groups) as i32,
                i2: post as i32,
                out_mode: post as i32,
                x,
                y,
                p: [base, dynb.addr, 0, 0, 0, 0, 0, 0],
                ..Default::default()
            };
            r.op("op_df_conv", [bk, 1], op);
        };
        // Norm (and RoPE at the block's positions) of `heads` heads per row, into cache `y`.
        let rope = |r: &mut Rec, x: u64, w: u64, heads: usize, y: u64, cached: bool, plain: bool| {
            let op = VkOp {
                i0: heads as i32,
                i1: hd as i32,
                i2: ST_POS as i32,
                i3: if cached { max_ctx as i32 } else { 0 },
                in_mode: plain as i32,
                f0: eps,
                x,
                y,
                w,
                p: [inv_freq.addr, 0, 0, 0, 0, 0, 0, st],
                ..Default::default()
            };
            r.op("op_df_norm_rope", [bk, heads], op);
        };
        let gather = VkOp { k: h as i32, i0: c.mask_token as i32, w: embed.addr, y: hs.addr, p: [0, 0, 0, 0, 0, 0, 0, st], ..Default::default() };
        r.op("op_df_gather", [bk, 1], gather);
        let mb = word(M_BLOCK);
        for l in &layers {
            rms(&mut r, hs.addr, x.addr, l.ln1.addr);
            r.gemm(x.addr, l.kp_attn.addr, dynb.addr, (bk, 4 * groups, h), mb, tmp.addr);
            conv(&mut r, x.addr, l.base_attn.addr, false, xc.addr);
            r.gemm(xc.addr, l.q.addr, q.addr, (bk, nh * hd, h), mb, tmp.addr);
            r.gemm(xc.addr, l.k.addr, kb.addr, (bk, nkv * hd, h), mb, tmp.addr);
            r.gemm(xc.addr, l.v.addr, vb.addr, (bk, nkv * hd, h), mb, tmp.addr);
            rope(&mut r, q.addr, l.qn.addr, nh, q.addr, false, false);
            // The block's keys and values go to the cache rows after the context (scratch:
            // the next append overwrites them).
            rope(&mut r, kb.addr, l.kn.addr, nkv, l.kc.addr, true, false);
            rope(&mut r, vb.addr, 0, nkv, l.vc.addr, true, true);
            let attn = VkOp {
                n: splits as i32,
                i0: bk as i32,
                i1: nh as i32,
                i2: nkv as i32,
                i3: hd as i32,
                i4: max_ctx as i32,
                f1: scale,
                in_mode: c.causal as i32,
                out_mode: c.window as i32,
                x: q.addr,
                y: att.addr,
                p: [l.kc.addr, l.vc.addr, pm.addr, pl.addr, pacc.addr, 0, 0, st],
                ..Default::default()
            };
            r.spec_op("op_df_attn", [(bk * hd) as u32, bk as u32, 0], [nh, splits], attn);
            r.op("op_df_merge", [nh, bk], attn);
            r.gemm(att.addr, l.o.addr, o.addr, (bk, h, nh * hd), mb, tmp.addr);
            conv(&mut r, o.addr, l.base_attn.addr, true, hs.addr);
            rms(&mut r, hs.addr, x.addr, l.ln2.addr);
            r.gemm(x.addr, l.kp_mlp.addr, dynb.addr, (bk, 4 * groups, h), mb, tmp.addr);
            conv(&mut r, x.addr, l.base_mlp.addr, false, xc.addr);
            r.gemm_f32(xc.addr, l.gate.addr, tmp.addr, (bk, im, h), mb);
            r.gemm_f32(xc.addr, l.up.addr, tmp2.addr, (bk, im, h), mb);
            let silu = VkOp { n: (bk * im) as i32, x: tmp.addr, w: tmp2.addr, y: a.addr, ..Default::default() };
            r.op("op_df_silu_mul", [(bk * im).div_ceil(256).min(4096), 1], silu);
            r.gemm(a.addr, l.down.addr, o.addr, (bk, h, im), mb, tmp.addr);
            conv(&mut r, o.addr, l.base_mlp.addr, true, hs.addr);
        }
        rms(&mut r, hs.addr, out.addr, norm.addr);
        // Draft rows 1 .. block: logits over the target's lm_head, top-k, selector walk.
        let (rows, out1, md) = (bk - 1, out.addr + (h * 2) as u64, word(M_DRAFTS));
        r.gemm_f32(out1, head.addr, logits.addr, (rows, c.vocab, h), md);
        let topk = VkOp {
            n: c.vocab as i32,
            i0: c.top_k as i32,
            f1: c.output_multiplier,
            f2: c.softcap,
            x: logits.addr,
            p: [tv.addr, ti.addr, 0, 0, 0, 0, 0, 0],
            ..Default::default()
        };
        r.spec_op("op_df_topk", [c.top_k as u32, 1, 0], [rows, 1], topk);
        r.gemm_f32(out1, hproj.addr, gp.addr, (rows, c.rank, h), md);
        let select = VkOp {
            i0: c.top_k as i32,
            i1: rows as i32,
            i2: c.rank as i32,
            x: gp.addr,
            w: pred_cb.addr,
            y: toks.addr,
            p: [tv.addr, ti.addr, succ_cb.addr, 0, 0, 0, 0, st],
            ..Default::default()
        };
        r.op("op_df_select", [1, 1], select);
        let table = vk.upload(&r.ops)?;
        let mut steps = r.steps();
        steps.push(Step::Copy { src: &toks, src_off: 0, dst: &readback, dst_off: 0, size: (rows * 4) as u64 });
        let graph = vk.record(table.addr, &steps)?;
        drop(steps);
        // The block graph's buffers live as long as it does.
        let keep = vec![hs, x, xc, dynb, q, kb, vb, att, o, a, pm, pl, pacc, logits, gp, norm, hproj, pred_cb, succ_cb, embed, head];
        Ok(VkDflash {
            block: (graph, table),
            appends: HashMap::new(),
            _keep: keep,
            layers,
            fc,
            hidden_norm,
            inv_freq,
            state,
            tmp,
            _tmp2: tmp2,
            feats: vk.alloc(APPEND_ROWS * nf * h * 2)?,
            craw: vk.alloc(APPEND_ROWS * h * 2)?,
            c: vk.alloc(APPEND_ROWS * h * 2)?,
            ck: vk.alloc(APPEND_ROWS * nkv * hd * 2)?,
            cv: vk.alloc(APPEND_ROWS * nkv * hd * 2)?,
            out,
            _tv: tv,
            _ti: ti,
            _toks: toks,
            readback,
            max_ctx,
            len: 0,
            cfg,
        })
    }

    /// The target this drafter can run on: its hidden size, vocabulary and unrolled layer count.
    pub fn check_target(&self, hidden: usize, vocab: usize, unrolled_layers: usize) -> Result<()> {
        let c = &self.cfg;
        ensure!(hidden == c.hidden, "draft model hidden size {} != target hidden size {hidden}", c.hidden);
        ensure!(vocab == c.vocab, "draft model vocab {} != target vocab {vocab}", c.vocab);
        if let Some(&m) = c.target_layer_ids.iter().max()
            && m >= unrolled_layers
        {
            bail!("draft model target layer {m} >= the target's {unrolled_layers} layers");
        }
        Ok(())
    }

    /// Context positions in the drafter's KV cache.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forget the context from position `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// The append graph of `n` rows.
    fn record_append(&self, vk: &Gpu, n: usize) -> Result<(Graph, Buffer)> {
        let c = &self.cfg;
        let (h, hd, nkv) = (c.hidden, c.head_dim, c.kv_heads);
        let fw = c.target_layer_ids.len() * h;
        let st = self.state.addr;
        let m = st + 4 * M_APPEND as u64;
        let mut r = Rec::default();
        r.gemm(self.feats.addr, self.fc.addr, self.craw.addr, (n, h, fw), m, self.tmp.addr);
        let rms = VkOp { k: h as i32, f0: c.eps, x: self.craw.addr, y: self.c.addr, w: self.hidden_norm.addr, ..Default::default() };
        r.op("op_df_rmsnorm", [n, 1], rms);
        for l in &self.layers {
            for (proj, y, cache, norm) in [(&l.k, &self.ck, &l.kc, Some(&l.kn)), (&l.v, &self.cv, &l.vc, None)] {
                r.gemm(self.c.addr, proj.addr, y.addr, (n, nkv * hd, h), m, self.tmp.addr);
                let op = VkOp {
                    i0: nkv as i32,
                    i1: hd as i32,
                    i2: ST_POS0 as i32,
                    i3: self.max_ctx as i32,
                    in_mode: norm.is_none() as i32,
                    f0: c.eps,
                    x: y.addr,
                    y: cache.addr,
                    w: norm.map_or(0, |b| b.addr),
                    p: [self.inv_freq.addr, 0, 0, 0, 0, 0, 0, st],
                    ..Default::default()
                };
                r.op("op_df_norm_rope", [n, nkv], op);
            }
        }
        let (table, graph) = r.record(vk)?;
        Ok((graph, table))
    }

    /// Append the context features of positions `pos0 ..`: `rows` rows of
    /// `target_layer_ids.len() * hidden` BF16 values in `src`, `stride` bytes apart.
    pub fn append(&mut self, vk: &Gpu, src: &Buffer, stride: usize, rows: usize, pos0: usize) -> Result<()> {
        ensure!(pos0 == self.len, "draft context append at {pos0}, context has {}", self.len);
        ensure!(pos0 + rows + self.cfg.block <= self.max_ctx, "draft context full ({} positions)", self.max_ctx);
        let fw = self.cfg.target_layer_ids.len() * self.cfg.hidden * 2;
        let mut done = 0;
        while done < rows {
            let n = (rows - done).min(APPEND_ROWS);
            if !self.appends.contains_key(&n) {
                let g = self.record_append(vk, n)?;
                self.appends.insert(n, g);
            }
            vk.write_at(&self.state, 4 * ST_POS0, &[(pos0 + done) as u32])?;
            vk.write_at(&self.state, 4 * M_APPEND, &[n as u32])?;
            let copies: Vec<_> = (0..n).map(|i| (src, (done + i) * stride, &self.feats, i * fw, fw)).collect();
            vk.copy_many(&copies)?;
            vk.submit(&[(&self.appends[&n].0, 1)])?;
            done += n;
        }
        self.len += rows;
        Ok(())
    }

    /// Append `rows` capture rows of positions `pos0 ..` (`stride` bytes apart in `src`) to the
    /// context. A context ahead of `pos0` (after a rewind) is cut back first; one behind it
    /// (after a restore) is left out of step: no drafts until the next reset.
    pub(crate) fn catch_up(&mut self, vk: &Gpu, src: &Buffer, stride: usize, rows: usize, pos0: usize) -> Result<()> {
        self.truncate(pos0);
        if self.len != pos0 || rows == 0 || pos0 + rows + self.cfg.block > self.max_ctx {
            return Ok(());
        }
        self.append(vk, src, stride, rows, pos0)
    }

    /// `propose` after `prev` at `pos`, or no drafts where the context is out of step or the
    /// block does not fit.
    pub(crate) fn drafts(&mut self, vk: &Gpu, prev: u32, pos: usize) -> Result<Vec<u32>> {
        if self.len != pos || pos + self.cfg.block > self.max_ctx - self.cfg.block {
            return Ok(Vec::new());
        }
        self.propose(vk, prev, pos)
    }

    /// Draft `block_size - 1` tokens after `anchor`, the token at position `pos` (= the
    /// context length: the anchor itself is not in the context yet).
    pub fn propose(&mut self, vk: &Gpu, anchor: u32, pos: usize) -> Result<Vec<u32>> {
        ensure!(pos == self.len, "draft at position {pos}, context has {}", self.len);
        ensure!(pos + self.cfg.block <= self.max_ctx, "draft context full ({} positions)", self.max_ctx);
        let c = &self.cfg;
        // Keys behind every block token's window are skipped, whole splits at a time.
        let kbase = if c.window > 0 { (pos + 1).saturating_sub(c.window) / ATTN_CH * ATTN_CH } else { 0 };
        let st = [anchor, pos as u32, kbase as u32, 0, c.block as u32, c.block as u32 - 1];
        vk.write_at(&self.state, 4 * ST_ANCHOR, &st[..3])?;
        vk.write_at(&self.state, 4 * M_BLOCK, &st[4..])?;
        vk.submit(&[(&self.block.0, 1)])?;
        let b = self.readback.host().context("draft: readback not mapped")?;
        Ok(b[..(c.block - 1) * 4].as_chunks::<4>().0.iter().map(|&w| u32::from_le_bytes(w)).collect())
    }

    /// The last `propose`'s draft rows (after the final norm), `[block - 1][hidden]`.
    pub fn draft_hidden(&self, vk: &Gpu) -> Result<Vec<f32>> {
        let v: Vec<u16> = vk.read(&self.out, self.cfg.block * self.cfg.hidden)?;
        Ok(v[self.cfg.hidden..].iter().map(|&b| f32::from_bits((b as u32) << 16)).collect())
    }
}
