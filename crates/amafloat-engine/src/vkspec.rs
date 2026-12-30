//! Speculative verify of the Vulkan engine (vkfast.rs): one submission runs `SPEC_T` tokens.
//! The table holds a copy of every decode op per token (op-major, as the batched prefill,
//! vkprefill.rs), with the activation buffers, `state` and logits moved to per-token rows.
//! GEMVs run the decode shader reading the weights once for all tokens (`op_gemv_t4`; where
//! the inputs do not fit in shared memory, with workgroup y = token), so their sums are the
//! decode's;
//! the other ops run token by token, a run of them at a time (attention reads the K / V rows
//! of the tokens before it, the QSA indexer its tail). The DeltaNet layers' recurrent state is
//! copied after each token and the last accepted one restored. The results are bit-identical
//! to as many decode steps.

use amafloat_gpu::device::{Buffer, Gpu, Graph, HgemvGpu, Step};
use anyhow::{Context, Result};
use std::collections::HashMap;

use crate::vkfast::{OP_ARGMAX, OP_ATTN_STD, OP_DELTA, OP_GEMV, OP_MHC, OP_NORM, VkOp};
use crate::vkprefill::{Act, BodyOp, OP_HCNORM, OP_MOE_DOWN, OP_MOE_UP, OP_PLE4, OP_QSA, OP_QSA_ATTN, OP_QSA_SEL, row_stride};

/// Tokens per verify (as the CUDA `_spec` builds).
pub(crate) const SPEC_T: usize = 4;

/// Per-token copies of the decode's activation buffers and `state`, for `SPEC_T` tokens.
struct Rows {
    bufs: Vec<Buffer>,
    /// (decode address, bytes, address of token 0's copy, bytes between copies)
    map: Vec<(u64, u64, u64, u64)>,
    state: Buffer,
    readback: Buffer,
    ids: Buffer,
}

impl Rows {
    fn new(vk: &Gpu, acts: &[Act], state_src: u64) -> Result<Self> {
        let t = SPEC_T;
        let mut bufs = Vec::with_capacity(acts.len());
        let mut map = Vec::with_capacity(acts.len() + 1);
        for a in acts {
            let stride = row_stride(a.size);
            let mut b = if a.host { vk.alloc_host(stride * t, false)? } else { vk.alloc(stride * t)? };
            match b.host_mut() {
                Some(h) => h.fill(0),
                None => vk.fill_zero(&b)?,
            }
            map.push((a.addr, a.size as u64, b.addr, stride as u64));
            bufs.push(b);
        }
        let state = vk.alloc(16 * t)?;
        map.push((state_src, 16, state.addr, 16));
        Ok(Self { bufs, map, state, readback: vk.alloc_host(16 * t, false)?, ids: vk.alloc(4 * t)? })
    }

    /// `op` on token `i`'s copies.
    fn token(&self, op: &VkOp, i: usize) -> VkOp {
        let reloc = |a: &mut u64| {
            if let Some(&(b, _, pb, st)) = self.map.iter().find(|e| *a >= e.0 && *a < e.0 + e.1) {
                *a = pb + i as u64 * st + (*a - b);
            }
        };
        let mut o = *op;
        [&mut o.w, &mut o.x, &mut o.y].into_iter().for_each(reloc);
        o.p.iter_mut().chain(o.s.iter_mut()).for_each(reloc);
        o
    }

    /// The copies of the activation buffer at `addr`: (index in `bufs`, bytes between tokens).
    fn find(&self, addr: u64) -> Option<(usize, usize)> {
        self.map[..self.bufs.len()].iter().position(|e| e.0 == addr).map(|i| (i, self.map[i].3 as usize))
    }

    /// The Huffman embedding rows of the first `n` tokens.
    fn embed<'a>(&'a self, vk: &Gpu, (g, addr): (&'a HgemvGpu, u64), n: usize) -> Result<Step<'a>> {
        let (e, _) = self.find(addr).context("no embedding buffer")?;
        Ok(Step::Desc(vk.gather(g, &self.ids, n, &self.bufs[e], None)))
    }

    /// `len` floats of token `i`'s copy of the activation buffer at `addr`.
    fn read(&self, vk: &Gpu, addr: u64, i: usize, len: usize) -> Result<Vec<f32>> {
        let (b, stride) = self.find(addr).context("no such buffer")?;
        Ok(bytemuck::pod_collect_to_vec(&vk.read_ranges(&self.bufs[b], &[(i * stride, len * 4)])?))
    }

    fn read_back(&self) -> Step<'_> {
        Step::Copy { src: &self.state, src_off: 0, dst: &self.readback, dst_off: 0, size: 16 * SPEC_T as u64 }
    }

    /// Run `graph` on the (token, position) pairs `feeds`; returns the greedy token after each.
    fn run(&self, vk: &Gpu, graph: &Graph, feeds: &[(u32, usize)]) -> Result<Vec<u32>> {
        let st: Vec<u32> = feeds.iter().flat_map(|&(id, p)| [id, p as u32, 0, 0]).collect();
        let ids: Vec<u32> = feeds.iter().map(|f| f.0).collect();
        vk.write_at(&self.state, 0, &st)?;
        vk.write_at(&self.ids, 0, &ids)?;
        vk.submit(&[(graph, 1)])?;
        let b = self.readback.host().context("verify: readback not mapped")?;
        Ok((0..feeds.len()).map(|i| u32::from_le_bytes(b[16 * i..16 * i + 4].try_into().unwrap())).collect())
    }
}

/// Ops that run for every token at once.
fn batched(ty: i32) -> bool {
    matches!(ty, OP_GEMV | OP_NORM | OP_MHC)
}

/// Such an op over `t` tokens (its table copies from `base`; the first `live` ones matter): one
/// pass over a GEMV's weights where the inputs (and the LUT and reduction arrays) of all `t`
/// fit in shared memory, else workgroup y = token.
pub(crate) fn batched_step<'a>(vk: &Gpu, b: &BodyOp, base: usize, t: usize, live: usize) -> Vec<Step<'a>> {
    if let Some(kernel) = stage_kernel(b.kernel) {
        let grid = |kernel, gx| Step::OpGrid { kernel, spec: b.spec, idx: base as i32, groups: [gx, live as u32] };
        return vec![grid(kernel, 1), grid(b.kernel, b.groups)];
    }
    let step = if b.op.ty == OP_GEMV && 2 * t * b.op.k as usize + 2048 <= vk.spec_shared() {
        let kernel = match (b.kernel == "op_gemv_hz", t) {
            (true, 2) => "op_gemv_hz_t2",
            (true, _) => "op_gemv_hz_t4",
            (false, 2) => "op_gemv_t2",
            (false, _) => "op_gemv_t4",
        };
        Step::Op { kernel, spec: [b.spec[0] * t as u32, b.spec[1], b.spec[2]], idx: base as i32, groups: b.groups }
    } else {
        Step::OpGrid { kernel: b.kernel, spec: b.spec, idx: base as i32, groups: [b.groups, live as u32] }
    };
    vec![step]
}

/// The kernel that stages the input of a GEMV reading it from device memory (`_xg`), to run
/// before it.
pub(crate) fn stage_kernel(gemv: &str) -> Option<&'static str> {
    gemv.ends_with("_xg").then_some("op_gemv_pfs")
}

/// Where the caches and recurrent states of several sequences are: `[lane][cache]` device
/// addresses, and the cache an address is.
pub(crate) struct LaneAddrs {
    pub(crate) addr: Vec<Vec<u64>>,
    pub(crate) index: HashMap<u64, usize>,
}

impl LaneAddrs {
    pub(crate) fn new(addr: Vec<Vec<u64>>) -> Self {
        let index = addr.iter().flat_map(|a| a.iter().enumerate().map(|(i, &p)| (p, i))).collect();
        Self { addr, index }
    }

    /// Point `op` at `lane`'s caches (whatever lane's it names now).
    pub(crate) fn repoint(&self, op: &mut VkOp, lane: usize) {
        for a in std::iter::once(&mut op.w).chain(op.p.iter_mut()) {
            if let Some(&c) = self.index.get(a) {
                *a = self.addr[lane][c];
            }
        }
    }
}

/// One token each of several sequences (vkfast/lanes.rs, vkq4/lanes.rs): the verify's scheme with token `i`
/// on the caches of the `i`-th sequence of the batch, a table and graph per set of sequences.
pub(crate) struct VkBatch {
    // The graphs first: dropped before the buffers they use.
    graphs: HashMap<Vec<usize>, (Graph, Buffer)>,
    rows: Rows,
}

impl VkBatch {
    pub(crate) fn new(vk: &Gpu, acts: &[Act], state_src: u64) -> Result<Self> {
        Ok(Self { graphs: HashMap::new(), rows: Rows::new(vk, acts, state_src)? })
    }

    /// Run `feeds` (token, position) on the lanes `on` (as many, at most `SPEC_T`), with the
    /// decode ops `body`; `repoint` moves an op to a lane's caches.
    pub(crate) fn run(
        &mut self,
        vk: &Gpu,
        body: &[BodyOp],
        embed: Option<(&HgemvGpu, u64)>,
        on: &[usize],
        feeds: &[(u32, usize)],
        repoint: impl Fn(&mut VkOp, usize),
    ) -> Result<Vec<u32>> {
        self.prepare(vk, body, embed, on, repoint)?;
        self.rows.run(vk, &self.graphs[on].0, feeds)
    }

    /// Record the graph of the lanes `on` (the first of each size compiles its pipelines).
    pub(crate) fn prepare(
        &mut self,
        vk: &Gpu,
        body: &[BodyOp],
        embed: Option<(&HgemvGpu, u64)>,
        on: &[usize],
        repoint: impl Fn(&mut VkOp, usize),
    ) -> Result<()> {
        if !self.graphs.contains_key(on) {
            let g = self.record(vk, body, embed, on, repoint)?;
            self.graphs.insert(on.to_vec(), g);
        }
        Ok(())
    }

    fn record(&self, vk: &Gpu, body: &[BodyOp], embed: Option<(&HgemvGpu, u64)>, on: &[usize], repoint: impl Fn(&mut VkOp, usize)) -> Result<(Graph, Buffer)> {
        let (n, t) = (on.len(), if on.len() <= 2 { 2 } else { SPEC_T });
        let mut ops: Vec<VkOp> = Vec::with_capacity(body.len() * t);
        for b in body {
            for i in 0..t {
                let mut o = self.rows.token(&b.op, i);
                if let Some(&lane) = on.get(i) {
                    repoint(&mut o, lane);
                }
                ops.push(o);
            }
        }
        let table = vk.upload(&ops)?;
        let mut v = Vec::new();
        if let Some(e) = embed {
            v.push(self.rows.embed(vk, e, n)?);
        }
        let mut j = 0;
        while j < body.len() {
            if batched(body[j].op.ty) {
                v.extend(batched_step(vk, &body[j], j * t, t, n));
                j += 1;
                continue;
            }
            let end = (j..body.len()).find(|&e| batched(body[e].op.ty)).unwrap_or(body.len());
            for i in 0..n {
                v.extend((j..end).map(|k| Step::Op { kernel: body[k].kernel, spec: body[k].spec, idx: (k * t + i) as i32, groups: body[k].groups }));
            }
            j = end;
        }
        v.push(self.rows.read_back());
        Ok((vk.record(table.addr, &v)?, table))
    }

    /// The per-token copies of the activation buffer at `addr` (row t at t x `row_stride`).
    pub(crate) fn rows_mut(&mut self, addr: u64) -> Option<&mut Buffer> {
        self.rows.find(addr).map(|(i, _)| &mut self.rows.bufs[i])
    }

    /// Token `i`'s copy of the activation buffer at `addr` (`len` f32).
    pub(crate) fn read(&self, vk: &Gpu, addr: u64, i: usize, len: usize) -> Result<Vec<f32>> {
        self.rows.read(vk, addr, i, len)
    }
}

pub(crate) struct VkSpec {
    // The graphs first: dropped before the buffers they use. They copy the recurrent state, so
    // there is one per sequence (`live`: the first state's address, 0 without any).
    graphs: HashMap<u64, Graph>,
    live: u64,
    rows: Rows,
    ops: Vec<VkOp>,
    table: Buffer,
    /// DeltaNet layers: (state, ring) addresses and their copies after each token.
    snaps: Vec<([u64; 2], [Vec<Buffer>; 2])>,
}

impl VkSpec {
    /// `body`: the decode ops through lm_head and argmax; `embed`: the Huffman embedding,
    /// decoded into the activation buffer at `ebuf`; `recurrent`: the buffers holding the
    /// DeltaNet state and ring the ops name.
    pub(crate) fn new(vk: &Gpu, body: &[BodyOp], acts: &[Act], state_src: u64, embed: Option<(&HgemvGpu, u64)>, recurrent: &[Buffer]) -> Result<Self> {
        let t = SPEC_T;
        let rows = Rows::new(vk, acts, state_src)?;
        let ops: Vec<VkOp> = body.iter().flat_map(|b| (0..t).map(|i| rows.token(&b.op, i))).collect();
        let table = vk.upload(&ops)?;
        let find = |addr: u64| recurrent.iter().find(|b| b.addr == addr).context("verify: no recurrent state buffer");
        let mut snaps = Vec::new();
        for b in body.iter().filter(|b| b.op.ty == OP_DELTA) {
            let live = [b.op.w, b.op.p[0]];
            let copy = |a: u64| -> Result<Vec<Buffer>> {
                let size = find(a)?.size as usize;
                (0..t).map(|_| vk.alloc(size)).collect()
            };
            snaps.push((live, [copy(live[0])?, copy(live[1])?]));
        }
        let mut sp = Self { graphs: HashMap::new(), live: 0, rows, ops, table, snaps };
        sp.record(vk, body, embed, recurrent)?;
        Ok(sp)
    }

    /// The graph for the recurrent state the ops name now, if there is none yet.
    fn record(&mut self, vk: &Gpu, body: &[BodyOp], embed: Option<(&HgemvGpu, u64)>, recurrent: &[Buffer]) -> Result<()> {
        self.live = self.snaps.first().map_or(0, |s| s.0[0]);
        if self.graphs.contains_key(&self.live) {
            return Ok(());
        }
        let (t, rows, snaps) = (SPEC_T, &self.rows, &self.snaps);
        let find = |addr: u64| recurrent.iter().find(|b| b.addr == addr).context("verify: no recurrent state buffer");
        let mut v = Vec::new();
        if let Some(e) = embed {
            v.push(rows.embed(vk, e, t)?);
        }
        let (mut j, mut delta) = (0, 0);
        while j < body.len() {
            let b = &body[j];
            if batched(b.op.ty) {
                v.extend(batched_step(vk, b, j * t, t, t));
                j += 1;
                continue;
            }
            let end = (j..body.len()).find(|&e| batched(body[e].op.ty)).unwrap_or(body.len());
            let first = delta;
            for i in 0..t {
                delta = first;
                for (k, b) in body.iter().enumerate().take(end).skip(j) {
                    match b.op.ty {
                        OP_ATTN_STD | OP_ARGMAX | OP_DELTA | OP_HCNORM | OP_MOE_UP | OP_MOE_DOWN | OP_PLE4 | OP_QSA | OP_QSA_SEL | OP_QSA_ATTN => {}
                        op => anyhow::bail!("verify: op type {op}"),
                    }
                    v.push(Step::Op { kernel: b.kernel, spec: b.spec, idx: (k * t + i) as i32, groups: b.groups });
                    if b.op.ty == OP_DELTA {
                        let (live, copies) = &snaps[delta];
                        for (&a, c) in live.iter().zip(copies) {
                            let src = find(a)?;
                            v.push(Step::Copy { src, src_off: 0, dst: &c[i], dst_off: 0, size: src.size });
                        }
                        delta += 1;
                    }
                }
            }
            j = end;
        }
        v.push(rows.read_back());
        let graph = vk.record(self.table.addr, &v)?;
        drop(v);
        self.graphs.insert(self.live, graph);
        Ok(())
    }

    /// Change the ops in place (another sequence's caches and recurrent state); the other
    /// arguments as in `new`.
    pub(crate) fn repoint(&mut self, vk: &Gpu, body: &[BodyOp], embed: Option<(&HgemvGpu, u64)>, recurrent: &[Buffer], f: impl Fn(&mut VkOp)) -> Result<()> {
        self.ops.iter_mut().for_each(f);
        vk.write_at(&self.table, 0, &self.ops)?;
        let delta = self.ops.iter().step_by(SPEC_T).filter(|o| o.ty == OP_DELTA);
        self.snaps.iter_mut().zip(delta).for_each(|(s, o)| s.0 = [o.w, o.p[0]]);
        self.record(vk, body, embed, recurrent)
    }

    /// After a run of which the first `a` tokens are accepted: the DeltaNet state and ring as
    /// they were after token `a - 1`.
    pub(crate) fn restore(&self, vk: &Gpu, a: usize, recurrent: &[Buffer]) -> Result<()> {
        if a == SPEC_T || self.snaps.is_empty() {
            return Ok(());
        }
        let mut copies = Vec::new();
        for (live, c) in &self.snaps {
            for (&addr, c) in live.iter().zip(c) {
                let dst = recurrent.iter().find(|b| b.addr == addr).context("verify: no recurrent state buffer")?;
                copies.push((&c[a - 1], 0, dst, 0, dst.size as usize));
            }
        }
        vk.copy_many(&copies)
    }

    /// The per-token copies of the activation buffer at `addr` (row t at t x `row_stride`).
    pub(crate) fn rows(&self, addr: u64) -> Option<&Buffer> {
        self.rows.find(addr).map(|(i, _)| &self.rows.bufs[i])
    }

    pub(crate) fn rows_mut(&mut self, addr: u64) -> Option<&mut Buffer> {
        self.rows.find(addr).map(|(i, _)| &mut self.rows.bufs[i])
    }

    /// `len` floats of token `i`'s copy of the activation buffer at `addr` after the last `run`.
    pub(crate) fn read(&self, vk: &Gpu, addr: u64, i: usize, len: usize) -> Result<Vec<f32>> {
        self.rows.read(vk, addr, i, len)
    }

    /// Run `tok` (`SPEC_T` ids) at positions p0..; returns the greedy token after each.
    pub(crate) fn run(&self, vk: &Gpu, tok: &[u32], p0: usize) -> Result<Vec<u32>> {
        let feeds: Vec<_> = tok.iter().enumerate().map(|(i, &id)| (id, p0 + i)).collect();
        self.rows.run(vk, &self.graphs[&self.live], &feeds)
    }
}
