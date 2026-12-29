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
//! Buffers are allocated lazily on the first prompt starting from `PF_INIT` (16) tokens and
//! grow dynamically within the device's available VRAM budget (`AMAF_VK_PF_MB` overrides the
//! cap in MiB). If the budget cannot fit even `PF_MIN` (8) tokens or a Vulkan allocation fails,
//! prefill disables itself and callers fall back to token-by-token prefill. Recorded graphs
//! are kept in a bounded LRU cache (`GRAPH_CACHE_MAX`).
//!
//! The last prompt token takes the decode graph (logits, argmax).

use amafloat_gpu::device::{Buffer, Gpu, Graph, HgemvGpu, Step};
use anyhow::{Context, Result, bail};

use crate::vkfast::{OP_ATTN, OP_ATTN_G, OP_ATTN_STD, OP_CONV, OP_DELTA, OP_GEMV, OP_MHC, OP_NORM, OP_PLE, VkOp};

/// Most tokens of a chunk.
pub(crate) const PF_TOKENS: usize = 256;
const PF_INIT: usize = 16;
const PF_MIN: usize = 8;
/// Maximum number of recorded prefill graphs kept per slab (LRU-evicted).
pub(crate) const GRAPH_CACHE_MAX: usize = 16;
/// Minimum device-local headroom left untouched when sizing prefill buffers.
const VRAM_HEADROOM: usize = 64 << 20;

pub(crate) const OP_HCNORM: i32 = 8;
pub(crate) const OP_MOE_UP: i32 = 9;
pub(crate) const OP_MOE_DOWN: i32 = 10;
pub(crate) const OP_QSA: i32 = 11;
pub(crate) const OP_QSA_SEL: i32 = 12;
pub(crate) const OP_QSA_ATTN: i32 = 13;
pub(crate) const OP_PLE4: i32 = 14;

/// An op of the decode body with its dispatch.
#[derive(Clone, Copy)]
pub(crate) struct BodyOp {
    pub op: VkOp,
    pub kernel: &'static str,
    pub spec: [u32; 3],
    pub groups: u32,
    /// GEMV on a Huffman matrix (op.w: its HMat record).
    pub hz: bool,
}

/// An activation buffer of the decode body: (address, bytes, host-mapped copies).
#[derive(Clone, Copy)]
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

/// Ops of the vkfast.rs and vkq4.rs engines that name a sequence's caches or recurrent state.
fn has_cache(ty: i32) -> bool {
    matches!(ty, OP_ATTN_STD | OP_ATTN | OP_ATTN_G | OP_DELTA | OP_CONV | OP_PLE4 | OP_QSA | OP_QSA_ATTN)
}

/// Small bounded LRU cache keyed by chunk size (`usize`), oldest entry at index 0.
struct LruCache<V> {
    entries: Vec<(usize, V)>,
    max: usize,
}

impl<V> LruCache<V> {
    fn new(max: usize) -> Self {
        Self { entries: Vec::with_capacity(max), max: max.max(1) }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn contains(&self, key: usize) -> bool {
        self.entries.iter().any(|(k, _)| *k == key)
    }

    fn get(&mut self, key: usize) -> Option<&V> {
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;
        let last = self.entries.len() - 1;
        if pos != last {
            let item = self.entries.remove(pos);
            self.entries.push(item);
        }
        self.entries.last().map(|(_, v)| v)
    }

    fn insert(&mut self, key: usize, val: V) -> &V {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.max {
            // Drops the evicted Graph first, freeing its command buffer and descriptor pool.
            self.entries.remove(0);
        }
        self.entries.push((key, val));
        &self.entries.last().unwrap().1
    }
}

/// Pure helper: largest power-of-two chunk capacity in `[PF_MIN, max_cap]` fitting `allowed` bytes.
fn max_cap_for_budget(allowed: usize, fixed_dev: usize, per_tok_dev: usize, max_cap: usize) -> Option<usize> {
    if fixed_dev >= allowed || max_cap < PF_MIN {
        return None;
    }
    let mut m = max_cap.min(PF_TOKENS);
    if !m.is_power_of_two() {
        m = m.next_power_of_two() / 2;
    }
    while m >= PF_MIN {
        if fixed_dev.saturating_add(m.saturating_mul(per_tok_dev)) <= allowed {
            return Some(m);
        }
        m /= 2;
    }
    None
}

/// Allocated GPU buffers and recorded graphs for a given token capacity `cap`.
struct PfSlab {
    // Graphs first: dropped before the buffers they use.
    graphs: LruCache<Graph>,
    cap: usize,
    dev_bytes: usize,
    table: Buffer,
    /// The table's ops with KV caches or recurrent state, and whether `repoint` changed them
    /// since the table was written.
    caches: Vec<(usize, VkOp)>,
    stale: bool,
    plan: Vec<PStep>,
    bufs: Vec<Buffer>,
    state: Buffer,
    ids: Buffer,
    _xy: [Buffer; 2],
}

pub(crate) struct Prefill {
    // Slab first: its graphs are dropped before `deq`.
    slab: Option<PfSlab>,
    /// Shared dequantized-weights scratch for `--hz` (allocated once, reused across slab resizes).
    deq: Option<Buffer>,
    /// Current target tokens per chunk (starts at PF_INIT, adapts up to `max_cap`).
    cap: usize,
    /// Upper bound on chunk size (power-of-two capped by VRAM budget / allocation).
    max_cap: usize,
    disabled: bool,
    limit: f64,
    debug: bool,
    mem_limit: Option<usize>,
    body: Vec<BodyOp>,
    acts: Vec<Act>,
    srcs: Vec<u64>,
    state_src: u64,
    ebuf: Option<usize>,
    wgs: u32,
    kmax: usize,
    nmax: usize,
    deq_bytes: usize,
    per_tok_dev: usize,
    fixed_dev: usize,
}

impl Prefill {
    /// Validate the op plan and record buffer shapes without allocating any GPU memory yet.
    /// Buffers are allocated lazily on the first `prepare()` call.
    pub fn new(body: Vec<BodyOp>, acts: Vec<Act>, state_src: u64, ebuf: Option<u64>, wgs: u32) -> Result<Self> {
        for b in &body {
            match b.op.ty {
                OP_GEMV | OP_ATTN_STD | OP_ATTN | OP_ATTN_G | OP_DELTA | OP_CONV | OP_PLE4 | OP_QSA | OP_QSA_SEL | OP_QSA_ATTN | OP_NORM | OP_MHC | OP_PLE
                | OP_HCNORM | OP_MOE_UP | OP_MOE_DOWN => {}
                t => bail!("prefill: op type {t}"),
            }
        }
        let (kmax, nmax) = body.iter().filter(|b| b.op.ty == OP_GEMV).fold((8usize, 1usize), |(k, n), b| (k.max(b.op.k as usize), n.max(b.op.n as usize)));
        let deq_bytes = body.iter().filter(|b| b.hz).map(|b| b.op.n as usize * b.op.k as usize * 2).max().unwrap_or(0);
        let acts_dev: usize = acts.iter().filter(|a| !a.host).map(|a| row_stride(a.size)).sum();
        let per_tok_dev = acts_dev + 16 + 4 + kmax * 2 + nmax * 4 + body.len() * size_of::<VkOp>();
        let extra_ops: usize = body.iter().filter(|b| b.op.ty == OP_GEMV).map(|b| 1 + usize::from(b.hz)).sum();
        let fixed_dev = deq_bytes + 16 + extra_ops * size_of::<VkOp>();
        let srcs = acts.iter().map(|a| a.addr).collect();
        let ebuf = ebuf.and_then(|e| acts.iter().position(|a| a.addr == e));
        let mem_limit = std::env::var("AMAF_VK_PF_MB").ok().and_then(|v| v.parse::<usize>().ok()).map(|mb| mb << 20);
        Ok(Self {
            slab: None,
            deq: None,
            cap: PF_INIT,
            max_cap: PF_TOKENS,
            disabled: false,
            limit: std::env::var("AMAF_VK_PF_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
            debug: std::env::var_os("AMAF_VK_PF_DEBUG").is_some(),
            mem_limit,
            body,
            acts,
            srcs,
            state_src,
            ebuf,
            wgs,
            kmax,
            nmax,
            deq_bytes,
            per_tok_dev,
            fixed_dev,
        })
    }

    /// Override the device memory budget (bytes) allowed for prefill buffers (used by tests).
    pub fn set_mem_limit(&mut self, bytes: usize) {
        self.mem_limit = Some(bytes);
    }

    /// `(allocated_slab_tokens, cached_graphs)`: `(0, 0)` before first use or after fallback.
    pub fn stats(&self) -> (usize, usize) {
        self.slab.as_ref().map_or((0, 0), |s| (s.cap, s.graphs.len()))
    }

    /// Change the ops with KV caches or recurrent state (another sequence's). The table of the
    /// allocated chunk is large: it is written by the next `run`.
    pub fn repoint(&mut self, f: impl Fn(&mut VkOp)) {
        self.body.iter_mut().filter(|b| has_cache(b.op.ty)).for_each(|b| f(&mut b.op));
        if let Some(s) = self.slab.as_mut() {
            s.caches.iter_mut().for_each(|(_, o)| f(o));
            s.stale = true;
        }
    }

    /// The per-token copies of the activation buffer at `addr` (row t at t x `row_stride`).
    pub fn rows(&mut self, addr: u64) -> Option<&mut Buffer> {
        let pos = self.srcs.iter().position(|&a| a == addr)?;
        self.slab.as_mut().map(|s| &mut s.bufs[pos])
    }

    fn allowed_dev_bytes(&self, vk: &Gpu) -> usize {
        if let Some(lim) = self.mem_limit {
            return lim;
        }
        let cur_held = self.slab.as_ref().map_or(0, |s| s.dev_bytes) + self.deq.as_ref().map_or(0, |d| d.size as usize);
        if let Some((used, budget)) = vk.device_budget() {
            let avail = (budget.saturating_sub(used) as usize).saturating_add(cur_held);
            (avail / 2).min(avail.saturating_sub(VRAM_HEADROOM))
        } else {
            (vk.memory().0 as usize) / 4
        }
    }

    fn disable(&mut self) {
        self.slab = None;
        self.deq = None;
        self.disabled = true;
    }

    fn alloc_slab(&self, vk: &Gpu, m: usize) -> Result<PfSlab> {
        let mut bufs = Vec::with_capacity(self.acts.len());
        let mut map = Vec::with_capacity(self.acts.len() + 1);
        let mut dev_bytes = 0usize;
        for a in &self.acts {
            // Rows 256-byte aligned (the shaders read uvec4s), zeroed (padding the ops never
            // write must read as zero).
            let stride = row_stride(a.size);
            let bytes = stride * m;
            let mut b = if a.host {
                vk.alloc_host(bytes, false)?
            } else {
                dev_bytes += bytes;
                vk.alloc(bytes)?
            };
            match b.host_mut() {
                Some(h) => h.fill(0),
                None => vk.fill_zero(&b)?,
            }
            map.push((a.addr, a.size as u64, b.addr, stride as u64));
            bufs.push(b);
        }
        let st_bytes = 16 * m + 16;
        let st = vk.alloc(st_bytes)?;
        dev_bytes += st_bytes;
        map.push((self.state_src, 16, st.addr, 16));
        let ids_bytes = 4 * m;
        let ids = vk.alloc(ids_bytes)?;
        dev_bytes += ids_bytes;
        let reloc = |a: u64, t: usize| -> u64 { map.iter().find(|e| a >= e.0 && a < e.0 + e.1).map_or(a, |&(b, _, pb, st)| pb + t as u64 * st + (a - b)) };
        let x_bytes = m * self.kmax * 2;
        let y_bytes = m * self.nmax * 4;
        let x = vk.alloc(x_bytes)?;
        let y = vk.alloc(y_bytes)?;
        dev_bytes += x_bytes + y_bytes;
        let deq_addr = self.deq.as_ref().map(|d| d.addr);
        let mut ops: Vec<VkOp> = Vec::new();
        let mut plan: Vec<PStep> = Vec::new();
        for b in &self.body {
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
                        let d = deq_addr.context("prefill: missing dequant buffer")?;
                        plan.push(PStep::Whole { kernel: "op_dequant", idx: ops.len(), gx: self.wgs, tiles: false });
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
                OP_NORM | OP_MHC | OP_PLE | OP_HCNORM | OP_MOE_UP | OP_MOE_DOWN => {
                    plan.push(PStep::Grid { kernel: b.kernel, spec: b.spec, idx: base, gx: b.groups })
                }
                t => bail!("prefill: op type {t}"),
            }
        }
        dev_bytes += ops.len() * size_of::<VkOp>();
        let table = vk.upload(&ops)?;
        let caches = ops.iter().copied().enumerate().filter(|(_, o)| has_cache(o.ty)).collect();
        Ok(PfSlab { graphs: LruCache::new(GRAPH_CACHE_MAX), cap: m, dev_bytes, table, caches, stale: false, plan, bufs, state: st, ids, _xy: [x, y] })
    }

    /// Ensure buffers are allocated for the next chunk (`left` tokens to go) and return the
    /// chunk size `c >= 1`, or `None` if batched prefill does not fit and callers should fall
    /// back to token-by-token prefill.
    pub fn prepare(&mut self, vk: &Gpu, left: usize) -> Option<usize> {
        if self.disabled || left == 0 {
            return None;
        }
        if let Some(cur_cap) = self.slab.as_ref().map(|s| s.cap) {
            let want = left.min(self.cap).min(self.max_cap);
            if want <= cur_cap {
                return Some(want);
            }
            let allowed = self.allowed_dev_bytes(vk);
            let budget_cap = max_cap_for_budget(allowed, self.fixed_dev, self.per_tok_dev, self.max_cap).unwrap_or(cur_cap);
            if budget_cap <= cur_cap {
                self.max_cap = cur_cap;
                self.cap = self.cap.min(cur_cap);
                return Some(left.min(cur_cap));
            }
            let target = want.next_power_of_two().clamp(PF_MIN, budget_cap);
            // Drop the old slab before allocating the larger one so VRAM is not doubled.
            self.slab = None;
            match self.alloc_slab(vk, target) {
                Ok(s) => {
                    if self.debug {
                        eprintln!("prefill slab resized {cur_cap} -> {target} tokens ({:.1} MiB)", s.dev_bytes as f64 / (1 << 20) as f64);
                    }
                    self.slab = Some(s);
                    return Some(want.min(target));
                }
                Err(e) => {
                    if self.debug {
                        eprintln!("prefill resize {cur_cap} -> {target} failed ({e:#}), keeping {cur_cap}");
                    }
                    self.max_cap = cur_cap;
                    self.cap = cur_cap;
                    match self.alloc_slab(vk, cur_cap) {
                        Ok(s) => {
                            self.slab = Some(s);
                            return Some(left.min(cur_cap));
                        }
                        Err(e2) => {
                            crate::runtime::note!("vulkan batched prefill off ({e2:#}): prompts run token by token");
                            self.disable();
                            return None;
                        }
                    }
                }
            }
        }

        // Initial lazy allocation.
        let allowed = self.allowed_dev_bytes(vk);
        let Some(budget_cap) = max_cap_for_budget(allowed, self.fixed_dev, self.per_tok_dev, self.max_cap) else {
            let min_need = self.fixed_dev.saturating_add(PF_MIN.saturating_mul(self.per_tok_dev));
            crate::runtime::note!(
                "vulkan batched prefill off (needs {:.1} MiB, budget {:.1} MiB): prompts run token by token",
                min_need as f64 / (1 << 20) as f64,
                allowed as f64 / (1 << 20) as f64
            );
            self.disable();
            return None;
        };
        if self.deq_bytes > 0 && self.deq.is_none() {
            match vk.alloc(self.deq_bytes) {
                Ok(d) => self.deq = Some(d),
                Err(e) => {
                    crate::runtime::note!("vulkan batched prefill off ({e:#}): prompts run token by token");
                    self.disable();
                    return None;
                }
            }
        }
        let mut target = self.cap.min(budget_cap).max(PF_MIN);
        loop {
            match self.alloc_slab(vk, target) {
                Ok(s) => {
                    if self.debug {
                        eprintln!(
                            "prefill slab allocated for {target} tokens ({:.1} MiB, budget {:.1} MiB)",
                            s.dev_bytes as f64 / (1 << 20) as f64,
                            allowed as f64 / (1 << 20) as f64
                        );
                    }
                    self.slab = Some(s);
                    return Some(left.min(target));
                }
                Err(e) => {
                    if target <= PF_MIN {
                        crate::runtime::note!("vulkan batched prefill off ({e:#}): prompts run token by token");
                        self.disable();
                        return None;
                    }
                    target /= 2;
                    self.max_cap = target;
                    self.cap = self.cap.min(target);
                }
            }
        }
    }

    fn record(slab: &PfSlab, ebuf: Option<usize>, vk: &Gpu, c: usize, embed: Option<&HgemvGpu>) -> Result<Graph> {
        let mut v = Vec::new();
        if let (Some(g), Some(e)) = (embed, ebuf) {
            v.push(Step::Desc(vk.gather(g, &slab.ids, c, &slab.bufs[e], None)));
        }
        let cy = c as u32;
        for s in &slab.plan {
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
        vk.record(slab.table.addr, &v)
    }

    /// Run a chunk: `ids` at positions p0.. (`ids.len()` from `prepare`). Adapts the chunk size
    /// to ~1 s per submission at most (`AMAF_VK_PF_SECS`; i915 preempts compute after 7.5 s
    /// and kills contexts that miss heartbeats), at least 8 tokens.
    pub fn run(&mut self, vk: &Gpu, ids: &[u32], p0: usize, embed: Option<&HgemvGpu>) -> Result<()> {
        let c = ids.len();
        let ebuf = self.ebuf;
        let slab = self.slab.as_mut().context("prefill: run called before prepare")?;
        if c > slab.cap {
            bail!("prefill chunk {c} exceeds allocated slab capacity {}", slab.cap);
        }
        if slab.stale {
            let sz = size_of::<VkOp>();
            let at: Vec<_> = slab.caches.iter().map(|(i, _)| (i * sz, sz)).collect();
            let ops: Vec<VkOp> = slab.caches.iter().map(|c| c.1).collect();
            vk.write_ranges(&slab.table, &at, bytemuck::cast_slice(&ops))?;
            slab.stale = false;
        }
        let fresh = !slab.graphs.contains(c);
        if fresh {
            let g = Self::record(slab, ebuf, vk, c, embed)?;
            slab.graphs.insert(c, g);
        }
        let st: Vec<u32> = ids.iter().enumerate().flat_map(|(t, &id)| [id, (p0 + t) as u32, 0, 0]).collect();
        vk.write_at(&slab.state, 0, &st)?;
        vk.write_at(&slab.state, 16 * slab.cap, &[c as u32])?;
        vk.write_at(&slab.ids, 0, ids)?;
        let t = std::time::Instant::now();
        let graph = slab.graphs.get(c).context("prefill graph missing")?;
        vk.submit(&[(graph, 1)])?;
        let secs = t.elapsed().as_secs_f64();
        if self.debug {
            eprintln!("prefill chunk {c}: {:.1} ms (cached graphs: {})", secs * 1e3, slab.graphs.len());
        }
        // Twice the tokens take less than twice the time (weights read once per chunk); a new
        // graph's first run includes pipeline and page-in costs.
        if c == self.cap && 2.0 * secs < self.limit {
            self.cap = (self.cap * 2).min(self.max_cap);
        } else if secs > self.limit && !fresh {
            self.cap = (c / 2).max(PF_MIN.min(self.max_cap));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{GRAPH_CACHE_MAX, LruCache, PF_MIN, PF_TOKENS, max_cap_for_budget};

    #[test]
    fn lru_cache_evicts_oldest_and_promotes_hits() {
        let mut cache = LruCache::new(GRAPH_CACHE_MAX);
        for k in 1..=100 {
            cache.insert(k, k * 10);
            assert!(cache.len() <= GRAPH_CACHE_MAX);
        }
        assert_eq!(cache.len(), GRAPH_CACHE_MAX);
        // Keys 85..=100 remain. Promote key 85 before inserting 101 so 86 is evicted instead.
        assert_eq!(cache.get(85), Some(&850));
        cache.insert(101, 1010);
        assert!(cache.contains(85));
        assert!(!cache.contains(86));
        assert!(cache.contains(101));
    }

    #[test]
    fn budget_cap_scales_and_falls_back() {
        let fixed = 64 << 20;
        let per_tok = 1 << 20;
        assert_eq!(max_cap_for_budget(fixed + 300 * per_tok, fixed, per_tok, PF_TOKENS), Some(256));
        assert_eq!(max_cap_for_budget(fixed + 100 * per_tok, fixed, per_tok, PF_TOKENS), Some(64));
        assert_eq!(max_cap_for_budget(fixed + 20 * per_tok, fixed, per_tok, PF_TOKENS), Some(16));
        assert_eq!(max_cap_for_budget(fixed + PF_MIN * per_tok, fixed, per_tok, PF_TOKENS), Some(PF_MIN));
        assert_eq!(max_cap_for_budget(fixed + (PF_MIN - 1) * per_tok, fixed, per_tok, PF_TOKENS), None);
        assert_eq!(max_cap_for_budget(0, fixed, per_tok, PF_TOKENS), None);
    }
}
