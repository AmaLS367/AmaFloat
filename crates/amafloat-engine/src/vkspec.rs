//! Speculative verify of the Vulkan engine (vkfast.rs): one submission runs `SPEC_T` tokens.
//! The table holds a copy of every decode op per token (op-major, as the batched prefill,
//! vkprefill.rs), with the activation buffers, `state` and logits moved to per-token rows.
//! GEMVs run the decode shader reading the weights once for all tokens (`op_gemv_t4`; where
//! the inputs do not fit in shared memory, with workgroup y = token), so their sums are the
//! decode's;
//! attention runs token by token (each token reads the K / V rows of those before it). The
//! results are bit-identical to as many decode steps.

use amafloat_gpu::device::{Buffer, Gpu, Graph, HgemvGpu, Step};
use anyhow::{Context, Result};

use crate::vkfast::{OP_ARGMAX, OP_ATTN_STD, OP_GEMV, OP_NORM, VkOp};
use crate::vkprefill::{Act, BodyOp, row_stride};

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
}

impl VkSpec {
    /// `body`: the decode ops through lm_head and argmax; `embed`: the Huffman embedding,
    /// decoded into the activation buffer at `ebuf`.
    pub(crate) fn new(vk: &Gpu, body: &[BodyOp], acts: &[Act], state_src: u64, embed: Option<(&HgemvGpu, u64)>) -> Result<Self> {
        let t = SPEC_T;
        let mut bufs = Vec::with_capacity(acts.len());
        let mut map = Vec::with_capacity(acts.len() + 1);
        for a in acts {
            let stride = row_stride(a.size);
            let b = vk.alloc(stride * t)?;
            vk.fill_zero(&b)?;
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
        let mut v = Vec::new();
        if let Some((g, addr)) = embed {
            let e = acts.iter().position(|a| a.addr == addr).context("verify: no embedding buffer")?;
            v.push(Step::Desc(vk.gather(g, &ids, t, &bufs[e], None)));
        }
        for (j, b) in body.iter().enumerate() {
            let base = (j * t) as i32;
            match b.op.ty {
                // One pass over the weights for all tokens, where their inputs (and the LUT and
                // reduction arrays) fit in shared memory.
                OP_GEMV if 2 * t * b.op.k as usize + 2048 <= vk.spec_shared() => {
                    let kernel = if b.kernel == "op_gemv_hz" { "op_gemv_hz_t4" } else { "op_gemv_t4" };
                    let spec = [b.spec[0] * t as u32, b.spec[1], b.spec[2]];
                    v.push(Step::Op { kernel, spec, idx: base, groups: b.groups });
                }
                OP_GEMV | OP_NORM => v.push(Step::OpGrid { kernel: b.kernel, spec: b.spec, idx: base, groups: [b.groups, t as u32] }),
                OP_ATTN_STD | OP_ARGMAX => v.extend((0..t as i32).map(|i| Step::Op { kernel: b.kernel, spec: b.spec, idx: base + i, groups: b.groups })),
                op => anyhow::bail!("verify: op type {op}"),
            }
        }
        v.push(Step::Copy { src: &state, src_off: 0, dst: &readback, dst_off: 0, size: 16 * t as u64 });
        let graph = vk.record(table.addr, &v)?;
        let srcs = acts.iter().map(|a| a.addr).collect();
        Ok(Self { graph, bufs, srcs, state, readback, ids, _table: table })
    }

    /// The per-token copies of the activation buffer at `addr` (row t at t x `row_stride`).
    #[allow(dead_code)]
    pub(crate) fn rows(&self, addr: u64) -> Option<&Buffer> {
        self.srcs.iter().position(|&a| a == addr).map(|i| &self.bufs[i])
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
