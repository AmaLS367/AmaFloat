//! Batched prompt prefill of the Vulkan engines (vkfast.rs, vkq4.rs): chunks of up to 256
//! tokens, one submission each. The prefill op table holds a copy of every op of the decode
//! body per token of the chunk (op-major: workgroup y of a dispatch runs copy y), the
//! activation buffers moved to per-token rows and the token / position words of `state`
//! to per-token words. Per op kind:
//! - GEMV: input stage (per token) → one GEMM over the chunk (Huffman weights decoded to a
//!   dense scratch matrix first) → row stores (bias, residual add);
//! - attention (vkfast): every token's K / V rows, then attention over them;
//! - recurrent / position-ordered ops (conv, delta, Qwen4 PLE conv and QSA): token by token,
//!   consecutive ones interleaved per token;
//! - the rest (norms, PLE, hyper-connection norms, MoE): every token at once.
//!
//! The last prompt token takes the decode graph (logits, argmax).

use std::collections::HashMap;

use amafloat_gpu::vulkan::{Buffer, Graph, HgemvGpu, Step, Vulkan};
use anyhow::{Result, bail};

use crate::vkfast::{OP_ATTN, OP_ATTN_G, OP_ATTN_STD, OP_CONV, OP_DELTA, OP_GEMV, OP_NORM, OP_PLE, VkOp};

/// Most tokens of a chunk.
pub(crate) const PF_TOKENS: usize = 256;
pub(crate) const OP_HCNORM: i32 = 8;
pub(crate) const OP_MOE_UP: i32 = 9;
pub(crate) const OP_MOE_DOWN: i32 = 10;
pub(crate) const OP_QSA: i32 = 11;
pub(crate) const OP_QSA_SEL: i32 = 12;
pub(crate) const OP_QSA_ATTN: i32 = 13;
pub(crate) const OP_PLE4: i32 = 14;

/// An op of the decode body with its dispatch.
pub(crate) struct BodyOp {
    pub op: VkOp,
    pub kernel: &'static str,
    pub spec: [u32; 3],
    pub groups: u32,
    /// GEMV on a Huffman matrix (op.w: its HMat record).
    pub hz: bool,
}

/// An activation buffer of the decode body: (address, bytes, host-mapped copies).
pub(crate) struct Act {
    pub addr: u64,
    pub size: usize,
    pub host: bool,
}

enum PStep {
    /// Every token at once: workgroup y = token.
    Grid { kernel: &'static str, spec: [u32; 3], idx: usize, gx: u32 },
    /// Token by token: for each token, these ops in order.
    Seq(Vec<(&'static str, [u32; 3], usize, u32)>),
    /// One op over the whole chunk (GEMM: y = row tiles of 64; dequant: y = 1).
    Whole { kernel: &'static str, idx: usize, gx: u32, tiles: bool },
}

/// Bytes between the per-token rows of an activation buffer of `size` bytes.
pub(crate) fn row_stride(size: usize) -> usize {
    size.next_multiple_of(256)
}

pub(crate) struct Prefill {
    // Graphs first: dropped before the buffers they use.
    graphs: HashMap<usize, Graph>,
    /// Current most tokens per chunk.
    cap: usize,
    limit: f64,
    debug: bool,
    table: Buffer,
    plan: Vec<PStep>,
    /// Per-token copies of the activation buffers (by `Act` order) and their sources.
    bufs: Vec<Buffer>,
    srcs: Vec<u64>,
    /// [tok, pos, 0, 0] per token, then the chunk's token count; token ids.
    state: Buffer,
    ids: Buffer,
    /// GEMM input rows (bf16 [256][K]) and output rows (f32 [256][N]); dequantized weights.
    _xy: [Buffer; 2],
    _deq: Option<Buffer>,
    /// Huffman embedding: gathered rows of `ids` into the copies of `ebuf`.
    ebuf: Option<usize>,
}

impl Prefill {
    /// `state`: the decode state buffer's address ([tok, pos, ...]); `ebuf`: the address of
    /// the Huffman embedding row buffer (one of `acts`), if any. `wgs`: workgroups for the
    /// Huffman decode.
    pub fn new(vk: &Vulkan, body: &[BodyOp], acts: &[Act], state: u64, ebuf: Option<u64>, wgs: u32) -> Result<Self> {
        let m = PF_TOKENS;
        let mut bufs = Vec::new();
        let mut map = Vec::new();
        for a in acts {
            // Rows 256-byte aligned (the shaders read uvec4s), zeroed (padding the ops never
            // write must read as zero).
            let stride = row_stride(a.size);
            let mut b = if a.host { vk.alloc_host(stride * m, false)? } else { vk.alloc(stride * m)? };
            match b.host_mut() {
                Some(h) => h.fill(0),
                None => vk.fill_zero(&b)?,
            }
            map.push((a.addr, a.size as u64, b.addr, stride as u64));
            bufs.push(b);
        }
        let st = vk.alloc(16 * m + 16)?;
        map.push((state, 16, st.addr, 16));
        let ids = vk.alloc(4 * m)?;
        let reloc = |a: u64, t: usize| -> u64 { map.iter().find(|e| a >= e.0 && a < e.0 + e.1).map_or(a, |&(b, _, pb, st)| pb + t as u64 * st + (a - b)) };
        let gemvs = || body.iter().filter(|b| b.op.ty == OP_GEMV).map(|b| &b.op);
        let (kmax, nmax) = gemvs().fold((8, 1), |(k, n), o| (k.max(o.k as usize), n.max(o.n as usize)));
        let deq_bytes = body.iter().filter(|b| b.hz).map(|b| b.op.n as usize * b.op.k as usize * 2).max().unwrap_or(0);
        let x = vk.alloc(m * kmax * 2)?;
        let y = vk.alloc(m * nmax * 4)?;
        let deq = if deq_bytes > 0 { Some(vk.alloc(deq_bytes)?) } else { None };
        let mut ops: Vec<VkOp> = Vec::new();
        let mut plan: Vec<PStep> = Vec::new();
        for b in body {
            let op = b.op;
            let base = ops.len();
            for t in 0..m {
                let mut o = op;
                o.w = reloc(o.w, t);
                o.x = reloc(o.x, t);
                o.y = reloc(o.y, t);
                o.p.iter_mut().chain(o.s.iter_mut()).for_each(|a| *a = reloc(*a, t));
                if op.ty == OP_GEMV {
                    o.p[5] = x.addr + (t * op.k as usize * 2) as u64;
                    o.p[7] = y.addr + (t * op.n as usize * 4) as u64;
                }
                ops.push(o);
            }
            match op.ty {
                OP_GEMV => {
                    let (n, k) = (op.n as usize, op.k as usize);
                    let w = if b.hz {
                        let d = deq.as_ref().unwrap().addr;
                        plan.push(PStep::Whole { kernel: "op_dequant", idx: ops.len(), gx: wgs, tiles: false });
                        ops.push(VkOp { ty: OP_GEMV, n: op.n, k: op.k, w: op.w, y: d, ..Default::default() });
                        d
                    } else {
                        op.w
                    };
                    let io = [b.spec[1], b.spec[2]];
                    plan.push(PStep::Grid { kernel: "op_gemv_pfs", spec: [(k as u32 / 8).max(1), io[0], io[1]], idx: base, gx: 1 });
                    plan.push(PStep::Whole { kernel: "op_gemm", idx: ops.len(), gx: n.div_ceil(64) as u32, tiles: true });
                    ops.push(VkOp {
                        ty: OP_GEMV,
                        n: op.n,
                        k: op.k,
                        w,
                        x: x.addr,
                        y: y.addr,
                        p: [st.addr + 16 * m as u64, 0, 0, 0, 0, 0, 0, 0],
                        ..Default::default()
                    });
                    plan.push(PStep::Grid { kernel: "op_gemv_pff", spec: [1, io[0], io[1]], idx: base, gx: n.div_ceil(256).min(1024) as u32 });
                }
                OP_ATTN_STD | OP_ATTN | OP_ATTN_G => {
                    // Mode 1: the chunk's K / V rows; mode 2: attention over them.
                    for mode in [1, 2] {
                        plan.push(PStep::Grid { kernel: b.kernel, spec: [b.spec[0], mode, 0], idx: base, gx: b.groups });
                    }
                }
                OP_DELTA | OP_CONV | OP_PLE4 | OP_QSA | OP_QSA_SEL | OP_QSA_ATTN => {
                    let s = (b.kernel, b.spec, base, b.groups);
                    match plan.last_mut() {
                        Some(PStep::Seq(v)) => v.push(s),
                        _ => plan.push(PStep::Seq(vec![s])),
                    }
                }
                OP_NORM | OP_PLE | OP_HCNORM | OP_MOE_UP | OP_MOE_DOWN => plan.push(PStep::Grid { kernel: b.kernel, spec: b.spec, idx: base, gx: b.groups }),
                t => bail!("prefill: op type {t}"),
            }
        }
        let table = vk.upload(&ops)?;
        let ebuf = ebuf.and_then(|e| acts.iter().position(|a| a.addr == e));
        Ok(Self {
            graphs: HashMap::new(),
            cap: 16,
            limit: std::env::var("AMAF_VK_PF_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            debug: std::env::var_os("AMAF_VK_PF_DEBUG").is_some(),
            table,
            plan,
            srcs: acts.iter().map(|a| a.addr).collect(),
            bufs,
            state: st,
            ids,
            _xy: [x, y],
            _deq: deq,
            ebuf,
        })
    }

    /// The per-token copies of the activation buffer at `addr` (row t at t x `row_stride`).
    pub fn rows(&mut self, addr: u64) -> Option<&mut Buffer> {
        self.srcs.iter().position(|&a| a == addr).map(|i| &mut self.bufs[i])
    }

    /// Tokens of the next chunk, `left` tokens to go.
    pub fn next(&self, left: usize) -> usize {
        left.min(self.cap)
    }

    fn record(&self, vk: &Vulkan, c: usize, embed: Option<&HgemvGpu>) -> Result<Graph> {
        let mut v = Vec::new();
        if let (Some(g), Some(e)) = (embed, self.ebuf) {
            v.push(Step::Desc(vk.gather(g, &self.ids, c, &self.bufs[e], None)));
        }
        let cy = c as u32;
        for s in &self.plan {
            match s {
                &PStep::Grid { kernel, spec, idx, gx } => v.push(Step::OpGrid { kernel, spec, idx: idx as i32, groups: [gx, cy] }),
                PStep::Seq(ops) => {
                    for t in 0..c {
                        v.extend(ops.iter().map(|&(kernel, spec, idx, gx)| Step::Op { kernel, spec, idx: (idx + t) as i32, groups: gx }));
                    }
                }
                &PStep::Whole { kernel, idx, gx, tiles } => {
                    v.push(Step::OpGrid { kernel, spec: [1, 0, 0], idx: idx as i32, groups: [gx, if tiles { cy.div_ceil(64) } else { 1 }] })
                }
            }
        }
        vk.record(self.table.addr, &v)
    }

    /// Run a chunk: `ids` at positions p0.. (`ids.len()` from `next`). Adapts the chunk size
    /// to ~1 s per submission at most (`AMAF_VK_PF_SECS`; i915 preempts compute after 7.5 s
    /// and kills contexts that miss heartbeats), at least 8 tokens.
    pub fn run(&mut self, vk: &Vulkan, ids: &[u32], p0: usize, embed: Option<&HgemvGpu>) -> Result<()> {
        let c = ids.len();
        let fresh = !self.graphs.contains_key(&c);
        if fresh {
            let g = self.record(vk, c, embed)?;
            self.graphs.insert(c, g);
        }
        let st: Vec<u32> = ids.iter().enumerate().flat_map(|(t, &id)| [id, (p0 + t) as u32, 0, 0]).collect();
        vk.write_at(&self.state, 0, &st)?;
        vk.write_at(&self.state, 16 * PF_TOKENS, &[c as u32])?;
        vk.write_at(&self.ids, 0, ids)?;
        let t = std::time::Instant::now();
        vk.submit(&[(&self.graphs[&c], 1)])?;
        let secs = t.elapsed().as_secs_f64();
        if self.debug {
            eprintln!("prefill chunk {c}: {:.1} ms", secs * 1e3);
        }
        // Twice the tokens take less than twice the time (weights read once per chunk); a new
        // graph's first run includes pipeline and page-in costs.
        if c == self.cap && 2.0 * secs < self.limit {
            self.cap = (self.cap * 2).min(PF_TOKENS);
        } else if secs > self.limit && !fresh {
            self.cap = (c / 2).max(8);
        }
        Ok(())
    }
}
