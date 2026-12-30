//! Several sequences on one Qwen4 (`amafloat-serve --parallel`), as `fast::lanes`: every lane has
//! KV caches, indexer keys, DeltaNet states, n-gram context and position of its own. One lane is
//! live, and everything but `batch_step` works on it: `Q4Fast::state` names its buffers and the op
//! tables point at them. `batch_step` runs a token of each lane in one launch of the verify
//! build: the dense matrices are read once for all, the routed experts per token.
use super::*;

pub(super) struct Lanes {
    /// `[lane]`: the buffers of `Q4Fast::state`, as `mem.keep` indices.
    keep: Vec<Vec<usize>>,
    /// `[lane][state]` device addresses, and the state an address is.
    addr: Vec<Vec<u64>>,
    index: HashMap<u64, usize>,
    /// Positions and n-gram contexts (the live lane's: `host_pos`, `ple_ctx`).
    pos: Vec<usize>,
    ctx: Vec<[u32; 2]>,
    live: usize,
    /// Batch tables by the set of lanes they run (bit mask).
    tables: HashMap<u32, Table>,
    /// The lanes of the last batch, in token order.
    last: Vec<usize>,
}

/// A batch table: the verify table without the other lanes' ops, and its counters.
struct Table {
    ops: CudaSlice<u8>,
    nops: i32,
    cnts: CudaSlice<u32>,
}

impl Lanes {
    /// Does a lane other than the live one hold tokens?
    pub(super) fn others_hold(&self) -> bool {
        self.pos.iter().enumerate().any(|(i, &p)| i != self.live && p > 0)
    }

    fn to(&self, a: &mut u64, lane: usize) {
        if let Some(&c) = self.index.get(a) {
            *a = self.addr[lane][c];
        }
    }

    /// Point the ops that use caches at `lane`'s (whatever lane's they name now).
    fn repoint(&self, ops: &mut [Op], lane: usize) {
        for o in ops {
            match o.ty {
                // The conv ring.
                OP_PLE4 => self.to(&mut o.p[5], lane),
                // State and conv ring.
                OP_DELTA => [&mut o.w, &mut o.p[0]].into_iter().for_each(|a| self.to(a, lane)),
                // K, V, the indexer's keys and its unfinished group.
                OP_QSA => o.p[3..7].iter_mut().for_each(|a| self.to(a, lane)),
                OP_QSA_ATTN => o.p[3..5].iter_mut().for_each(|a| self.to(a, lane)),
                _ => {}
            }
        }
    }
}

fn op_bytes(ops: &[Op]) -> &[u8] {
    // SAFETY: Op is repr(C) plain data.
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<u8>(), std::mem::size_of_val(ops)) }
}

impl Q4Fast {
    /// VRAM that `n` lanes take besides the model's own caches, to be left free by the experts:
    /// `ExpertMem::Auto`'s reserve.
    pub fn lanes_bytes(c: &Config, ctx: usize, kv_host: bool, kvz: bool, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let maxt = ctx.next_multiple_of(c.indexer_compress_ratio);
        let (kv, rest, delta) = c.state_bytes(maxt, kv_bytes_of(c, maxt, kvz));
        let lane = rest + if kv_host { 0 } else { kv };
        // The verify build keeps the recurrent states after each of its tokens.
        (n - 1) * lane + fast::SPEC_T * delta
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
        ensure!(self.ssd.is_none(), "not with experts streamed from the SSD (AMAF_Q4_SSD)");
        ensure!(self.dflash.is_none(), "not with --dflash");
        ensure!(self.pf.is_none() && self.host_pos == 0, "lanes must be set up before the first token");
        let s = self.stream.clone();
        // The caches first: the verify build must not take their VRAM and fail later.
        let sizes: Vec<(usize, bool)> = self.state.iter().map(|&(i, _)| (self.mem.keep[i].len(), matches!(self.mem.keep[i], Buf::Host(..)))).collect();
        let bytes = |host: bool| (n - 1) * sizes.iter().filter(|b| b.1 == host).map(|b| b.0).sum::<usize>();
        let (need, free) = (bytes(false), self._ctx.mem_get_info()?.0);
        ensure!(
            need < free,
            "{n} sets of caches need {} MiB more VRAM, {} MiB are free: lower --ctx, --parallel or --expert-vram, or use --kv-host",
            need >> 20,
            free >> 20
        );
        if let Some(free) = fast::available_ram() {
            let need = bytes(true);
            ensure!(need < free, "{n} KV caches need {} MiB more host RAM, {} MiB are available: lower --ctx or --parallel", need >> 20, free >> 20);
        }
        let mut keep = vec![self.state.iter().map(|b| b.0).collect::<Vec<_>>()];
        for _ in 1..n {
            keep.push(sizes.iter().map(|&(len, host)| Ok(self.mem.zeros(len, host)?.1)).collect::<Result<_>>()?);
        }
        let addr: Vec<Vec<u64>> = keep.iter().map(|l| l.iter().map(|&i| self.mem.keep[i].addr(&s)).collect()).collect();
        let index = addr.iter().flat_map(|a| a.iter().enumerate().map(|(i, &p)| (p, i))).collect();
        let t = self.spec_tokens();
        ensure!(t > 0, "no batched decode for this model on this GPU (AMAF_SPEC_DBG=1 prints why)");
        ensure!(n <= t, "at most {t} parallel requests");
        self.lanes = Some(Lanes { keep, addr, index, pos: vec![0; n], ctx: vec![[self.eos; 2]; n], live: 0, tables: HashMap::new(), last: Vec::new() });
        Ok(())
    }

    /// Make `lane` the live one.
    pub fn select(&mut self, lane: usize) -> Result<()> {
        ensure!(lane < self.lanes(), "no lane {lane}");
        let Some(l) = self.lanes.as_mut().filter(|l| l.live != lane) else { return Ok(()) };
        let s = &self.stream;
        (l.pos[l.live], l.ctx[l.live]) = (self.host_pos, self.ple_ctx);
        l.live = lane;
        (self.host_pos, self.ple_ctx, self.last) = (l.pos[lane], l.ctx[lane], None);
        for (st, &i) in self.state.iter_mut().zip(&l.keep[lane]) {
            st.0 = i;
        }
        for (host, dev) in self.host.iter_mut().zip([&mut self.ops, &mut self.pre_ops]) {
            l.repoint(host, lane);
            s.memcpy_htod(op_bytes(host), dev)?;
        }
        if let Some(sp) = self.spec.as_mut() {
            l.repoint(&mut sp.host, lane);
            s.memcpy_htod(op_bytes(&sp.host), &mut sp.ops)?;
            for (state, _, ring, ..) in &mut sp.snaps {
                l.to(state, lane);
                l.to(ring, lane);
            }
        }
        Ok(s.memcpy_htod(&[self.host_pos as i32], &mut self.pos)?)
    }

    /// Before a prefill chunk: its table (large, so not touched by `select`) on the live lane.
    pub(super) fn prefill_lane(&mut self) -> Result<()> {
        let (Some(l), Some(pf)) = (&self.lanes, &mut self.pf) else { return Ok(()) };
        if pf.lane == l.live {
            return Ok(());
        }
        let size = std::mem::size_of::<Op>();
        for (at, ops) in &mut pf.host {
            l.repoint(ops, l.live);
            self.stream.memcpy_htod(op_bytes(ops), &mut pf.ops.slice_mut(*at * size..(*at + ops.len()) * size))?;
        }
        pf.lane = l.live;
        Ok(())
    }

    /// KVZ: drop the overflow rows that no lane's rows up to its position use. Returns the others.
    pub(super) fn kvz_compact(&mut self) -> Result<Vec<u16>> {
        let (s, layout) = (self.stream.clone(), self.kv_layout());
        let kv = |i: usize| self.state[i].1 == Q4Part::Kv;
        let caches: Vec<(u64, Layout, usize)> = match &self.lanes {
            Some(l) => {
                let pos = |k: usize| if k == l.live { self.host_pos } else { l.pos[k] };
                l.addr.iter().enumerate().flat_map(|(k, a)| (0..a.len()).filter(|&i| kv(i)).map(move |i| (a[i], layout, pos(k)))).collect()
            }
            None => self.state.iter().filter(|b| b.1 == Q4Part::Kv).map(|b| (self.mem.keep[b.0].addr(&s), layout, self.host_pos)).collect(),
        };
        self.kvz.as_mut().context("no KVZ caches")?.compact(&s, &caches)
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
        ensure!(!feeds.is_empty(), "empty batch");
        (l.pos[l.live], l.ctx[l.live]) = (self.host_pos, self.ple_ctx);
        let mut on = feeds.to_vec();
        on.sort_unstable();
        on.dedup_by_key(|f| f.0);
        ensure!(on.len() == feeds.len() && on.iter().all(|f| f.0 < l.pos.len()), "bad or repeated lanes in {feeds:?}");
        ensure!(on.iter().all(|f| l.pos[f.0] < self.maxt), "context limit {} reached", self.maxt);
        // Tokens without a lane: id 0 through the GEMVs (they run every token), no other op.
        let t = self.spec.as_ref().context("no verify build")?.t;
        let (mut ids, mut pos) = (vec![0u32; t], vec![0i32; t]);
        for (i, &(lane, id)) in on.iter().enumerate() {
            (ids[i], pos[i]) = (id, l.pos[lane] as i32);
            self.verify_rows(i, l.ctx[lane], id)?;
        }
        let s = self.stream.clone();
        let sp = self.spec.as_mut().unwrap();
        let mask = on.iter().fold(0u32, |m, f| m | 1 << f.0);
        if !l.tables.contains_key(&mask) {
            let mut ops = Vec::with_capacity(sp.host.len());
            for (o, &who) in sp.host.iter().zip(&sp.who) {
                match who {
                    Some(i) => {
                        if let Some(&(lane, _)) = on.get(i) {
                            let mut o = [*o];
                            l.repoint(&mut o, lane);
                            ops.extend(o);
                        }
                    }
                    // One state through all tokens in a verify: here a plain op per lane.
                    None if o.ty == OP_DELTA => {
                        for (i, &(lane, _)) in on.iter().enumerate() {
                            let at = (i * sp.ts) as u64;
                            let mut d = [Op { x: o.x + at, y: o.y + at, ts: 0, s: [0; 3], ..*o }];
                            d[0].p[4] += 4 * i as u64;
                            l.repoint(&mut d, lane);
                            ops.extend(d);
                        }
                    }
                    None => ops.push(*o),
                }
            }
            l.tables.insert(mask, Table { ops: s.clone_htod(op_bytes(&ops))?, nops: ops.len() as i32, cnts: s.alloc_zeros(ops.len())? });
        }
        let tb = l.tables.get_mut(&mask).unwrap();
        s.memcpy_htod(&ids, &mut sp.tok)?;
        s.memcpy_htod(&pos, &mut sp.pos)?;
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&s, on.len() * k.step)?;
            k.copy_counters(&s, &k.mods[0], &sp.module)?;
        }
        let cfg = LaunchConfig { grid_dim: (sp.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: sp.smem };
        let null = 0u64;
        // SAFETY: arguments match mega_step's signature; the op table points at live buffers.
        unsafe {
            let mut b = s.launch_builder(&sp.func);
            b.arg(&tb.ops).arg(&tb.nops).arg(&mut self.bar).arg(&self.bar_base).arg(&null).arg(&mut tb.cnts);
            b.launch_cooperative(cfg)?;
        }
        self.bar_base += (tb.nops as u64 - 1) * sp.grid as u64;
        if let Some(k) = self.kvz.as_ref() {
            k.copy_counters(&s, &sp.module, &k.mods[0])?;
        }
        let y = s.clone_dtoh(&sp.tok)?;
        for &(lane, id) in &on {
            l.pos[lane] += 1;
            l.ctx[lane] = [l.ctx[lane][1], id];
        }
        (self.host_pos, self.ple_ctx, self.last) = (l.pos[l.live], l.ctx[l.live], None);
        s.memcpy_htod(&[self.host_pos as i32], &mut self.pos)?;
        l.last = on.iter().map(|f| f.0).collect();
        self.since += on.len();
        self.after_step()?;
        Ok(feeds.iter().map(|f| y[l.last.iter().position(|&k| k == f.0).unwrap()]).collect())
    }

    /// A lane's logits after a `batch_step` it took part in (until the next verify or batch).
    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        let l = self.lanes.as_ref().context("lanes are not set up")?;
        let slot = l.last.iter().position(|&k| k == lane).with_context(|| format!("lane {lane} was not in the last batch"))?;
        self.spec.as_ref().context("no batch step yet")?.logits_of(&self.stream, slot, self.logits.len())
    }
}

impl Q4Spec {
    /// The logits of token `slot` of the last launch.
    pub(super) fn logits_of(&self, s: &Arc<CudaStream>, slot: usize, vocab: usize) -> Result<Vec<f32>> {
        let at = (slot * self.ts + self.logits) / 2;
        let b = s.clone_dtoh(&self.region.slice(at..at + vocab * 2))?;
        Ok(b.as_chunks::<2>().0.iter().map(|x| f32::from_bits(x[0] as u32 | (x[1] as u32) << 16)).collect())
    }
}
