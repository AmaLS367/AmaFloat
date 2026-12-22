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

use crate::vkfast::{OP_ARGMAX, OP_ATTN_STD, OP_DELTA, OP_GEMV, OP_NORM, VkOp};
use crate::vkprefill::{Act, BodyOp, OP_HCNORM, OP_MOE_DOWN, OP_MOE_UP, OP_PLE4, OP_QSA, OP_QSA_ATTN, OP_QSA_SEL, row_stride};

/// Tokens per verify (as the CUDA `_spec` builds).
pub(crate) const SPEC_T: usize = 4;

pub(crate) struct VkSpec {
    // The graph first: dropped before the buffers it uses.
    graph: Graph,
    bufs: Vec<Buffer>,
    srcs: Vec<u64>,
    state: Buffer,
    readback: Buffer,
    ids: Buffer,
    _table: Buffer,
    /// DeltaNet layers: (state, ring) addresses and their copies after each token.
    snaps: Vec<([u64; 2], [Vec<Buffer>; 2])>,
}

impl VkSpec {
    /// `body`: the decode ops through lm_head and argmax; `embed`: the Huffman embedding,
    /// decoded into the activation buffer at `ebuf`; `recurrent`: the buffers holding the
    /// DeltaNet state and ring the ops name.
    pub(crate) fn new(vk: &Gpu, body: &[BodyOp], acts: &[Act], state_src: u64, embed: Option<(&HgemvGpu, u64)>, recurrent: &[Buffer]) -> Result<Self> {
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
        let reloc = |a: u64, i: usize| -> u64 { map.iter().find(|e| a >= e.0 && a < e.0 + e.1).map_or(a, |&(b, _, pb, st)| pb + i as u64 * st + (a - b)) };
        let ids = vk.alloc(4 * t)?;
        let mut ops: Vec<VkOp> = Vec::with_capacity(body.len() * t);
        for b in body {
            for i in 0..t {
                let mut o = b.op;
                o.w = reloc(o.w, i);
                o.x = reloc(o.x, i);
                o.y = reloc(o.y, i);
                o.p.iter_mut().chain(o.s.iter_mut()).for_each(|a| *a = reloc(*a, i));
                ops.push(o);
            }
        }
        let table = vk.upload(&ops)?;
        let readback = vk.alloc_host(16 * t, false)?;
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
        let mut v = Vec::new();
        if let Some((g, addr)) = embed {
            let e = acts.iter().position(|a| a.addr == addr).context("verify: no embedding buffer")?;
            v.push(Step::Desc(vk.gather(g, &ids, t, &bufs[e], None)));
        }
        let batched = |ty: i32| matches!(ty, OP_GEMV | OP_NORM);
        let (mut j, mut delta) = (0, 0);
        while j < body.len() {
            let b = &body[j];
            let base = (j * t) as i32;
            if batched(b.op.ty) {
                // One pass over the weights for all tokens, where their inputs (and the LUT and
                // reduction arrays) fit in shared memory.
                if b.op.ty == OP_GEMV && 2 * t * b.op.k as usize + 2048 <= vk.spec_shared() {
                    let kernel = if b.kernel == "op_gemv_hz" { "op_gemv_hz_t4" } else { "op_gemv_t4" };
                    let spec = [b.spec[0] * t as u32, b.spec[1], b.spec[2]];
                    v.push(Step::Op { kernel, spec, idx: base, groups: b.groups });
                } else {
                    v.push(Step::OpGrid { kernel: b.kernel, spec: b.spec, idx: base, groups: [b.groups, t as u32] });
                }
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
        v.push(Step::Copy { src: &state, src_off: 0, dst: &readback, dst_off: 0, size: 16 * t as u64 });
        let graph = vk.record(table.addr, &v)?;
        drop(v);
        let srcs = acts.iter().map(|a| a.addr).collect();
        Ok(Self { graph, bufs, srcs, state, readback, ids, _table: table, snaps })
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
        self.srcs.iter().position(|&a| a == addr).map(|i| &self.bufs[i])
    }

    pub(crate) fn rows_mut(&mut self, addr: u64) -> Option<&mut Buffer> {
        self.srcs.iter().position(|&a| a == addr).map(|i| &mut self.bufs[i])
    }

    /// Run `tok` (`SPEC_T` ids) at positions p0..; returns the greedy token after each.
    pub(crate) fn run(&self, vk: &Gpu, tok: &[u32], p0: usize) -> Result<Vec<u32>> {
        let st: Vec<u32> = tok.iter().enumerate().flat_map(|(i, &id)| [id, (p0 + i) as u32, 0, 0]).collect();
        vk.write_at(&self.state, 0, &st)?;
        vk.write_at(&self.ids, 0, tok)?;
        vk.submit(&[(&self.graph, 1)])?;
        let b = self.readback.host().context("verify: readback not mapped")?;
        Ok((0..tok.len()).map(|i| u32::from_le_bytes(b[16 * i..16 * i + 4].try_into().unwrap())).collect())
    }
}
