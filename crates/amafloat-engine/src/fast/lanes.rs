//! Several sequences on one model (`amafloat-serve --parallel`): a lane is a set of KV caches
//! (and conv rings, DeltaNet states) with its own position. One lane is live: its caches sit in the layers, so
//! prefill, decode, verify, snapshots and rewind work on it as on a model without lanes.
//! `batch_step` advances several lanes by a token each in one launch of the verify build:
//! each token of its table runs on one lane's caches, so the GEMVs read (and decode) the weights
//! once for all of them, and every lane's logits are those of its own decode step, bit for bit.
//! One or two lanes take the 2-token build (`_spec2`), which carries no idle tokens along.
//! With `--bit-split` the lanes share the exact check of their drafts (bitsplit.rs).
use super::*;

pub(super) struct Lanes {
    /// Caches of the lanes that are not live, in `cache_views` order (the live lane's: empty).
    kv: Vec<Vec<CudaSlice<u16>>>,
    rings: Vec<Vec<CudaSlice<f32>>>,
    pub(super) caches: Arc<Addrs>,
    /// Positions (the live lane's: `host_pos`) and what the KV rings hold (`ring_pos`).
    pub(super) pos: Vec<usize>,
    pub(super) ring: Vec<RingPos>,
    live: usize,
    /// The 2-token build (None: not for this model or GPU, two lanes take the 4-token one).
    two: Option<Spec>,
    /// Batch tables by build (two tokens?) and the set of lanes they run (bit mask).
    tables: HashMap<(bool, u32), Table>,
    /// The last batch: its build and its lanes, in token order.
    last: (bool, Vec<usize>),
}

/// The caches of every lane: `[lane][cache]` device addresses, and the cache an address is.
pub(super) struct Addrs {
    addr: Vec<Vec<u64>>,
    index: HashMap<u64, usize>,
    /// Values of the last caches of a lane, the recurrent states.
    states: Vec<usize>,
}

impl Addrs {
    /// Point the ops that use caches at `lane`'s (whatever lane's they name now).
    pub(super) fn repoint(&self, ops: &mut [Op], lane: usize) {
        for o in ops {
            let to = |a: &mut u64| {
                if let Some(&c) = self.index.get(a) {
                    *a = self.addr[lane][c];
                }
            };
            match o.ty {
                OP_ATTN | OP_ATTN_STD | OP_ATTN_G => o.p[4..6].iter_mut().for_each(to),
                OP_CONV => to(&mut o.p[0]),
                OP_DELTA | dory::OP_GDP => [&mut o.w, &mut o.p[0]].into_iter().for_each(to),
                _ => {}
            }
        }
    }

    /// Each lane's recurrent states: address, values.
    pub(super) fn states(&self) -> Vec<Vec<(u64, usize)>> {
        self.addr.iter().map(|a| a[a.len() - self.states.len()..].iter().copied().zip(self.states.iter().copied()).collect()).collect()
    }
}

/// Swap the caches in the layers for the `held` ones.
fn exchange<'a, T: 'a>(held: &mut [CudaSlice<T>], live: impl IntoIterator<Item = &'a mut CudaSlice<T>>) {
    held.iter_mut().zip(live).for_each(|(a, b)| std::mem::swap(a, b));
}

/// A batch table: the verify table without the other lanes' ops. The kernel resets the last
/// op's counter by the table's length, so each table has its own counters.
struct Table {
    ops: CudaSlice<u8>,
    nops: i32,
    cnts: CudaSlice<u32>,
}

impl Lanes {
    pub(super) fn live(&self) -> usize {
        self.live
    }

    /// Does a lane other than the live one hold tokens?
    pub(super) fn others_hold(&self) -> bool {
        self.pos.iter().enumerate().any(|(i, &p)| i != self.live && p > 0)
    }

    /// The K and V caches (`layouts`: of every pair) of the lanes that are not live, with their
    /// positions.
    pub(super) fn held_kv(&self, layouts: &[Layout]) -> Vec<(u64, Layout, usize)> {
        let held = (0..self.pos.len()).filter(|&i| i != self.live);
        held.flat_map(|i| layouts.iter().flat_map(|&l| [l; 2]).zip(&self.caches.addr[i]).map(move |(l, &a)| (a, l, self.pos[i]))).collect()
    }

    /// Allocate the caches of `n` lanes like lane 0's, the live one: `kv` and `rings` (address,
    /// values). `more`: VRAM that every other lane takes besides them.
    pub(super) fn new(s: &Arc<CudaStream>, n: usize, kv: &[(u64, usize)], rings: &[(u64, usize)], more: usize) -> Result<Self> {
        ensure!(n <= SPEC_T, "at most {SPEC_T} parallel requests");
        let need = (n - 1) * (kv.iter().map(|c| c.1 * 2).sum::<usize>() + rings.iter().map(|c| c.1 * 4).sum::<usize>() + more);
        let free = s.context().mem_get_info()?.0;
        ensure!(need < free, "{n} KV caches need {} MiB more VRAM, {} MiB are free: lower --ctx or --parallel", need >> 20, free >> 20);
        let (mut held_kv, mut held_rings) = (vec![Vec::new()], vec![Vec::new()]);
        let mut addr: Vec<Vec<u64>> = vec![kv.iter().chain(rings).map(|c| c.0).collect()];
        for _ in 1..n {
            let k = kv.iter().map(|c| s.alloc_zeros::<u16>(c.1)).collect::<Result<Vec<_>, _>>()?;
            let r = rings.iter().map(|c| s.alloc_zeros::<f32>(c.1)).collect::<Result<Vec<_>, _>>()?;
            addr.push(k.iter().map(|b| b.device_ptr(s).0).chain(r.iter().map(|b| b.device_ptr(s).0)).collect());
            held_kv.push(k);
            held_rings.push(r);
        }
        let index = addr.iter().flat_map(|a| a.iter().enumerate().map(|(i, &p)| (p, i))).collect();
        Ok(Self {
            kv: held_kv,
            rings: held_rings,
            caches: Arc::new(Addrs { addr, index, states: rings.iter().map(|c| c.1).collect() }),
            pos: vec![0; n],
            ring: vec![RingPos::default(); n],
            live: 0,
            two: None,
            tables: HashMap::new(),
            last: (false, Vec::new()),
        })
    }

    /// First half of a switch to `lane`: trade its recurrent states for those in the layers.
    pub(super) fn trade_states<'a>(&mut self, lane: usize, live: impl IntoIterator<Item = &'a mut CudaSlice<f32>>) {
        exchange(&mut self.rings[lane], live);
        self.rings.swap(self.live, lane);
    }

    /// The second: make `lane` live, trading its caches for those in the layers (`kv`, `rings`; the live
    /// lane's position: `now`). Returns its position.
    pub(super) fn go_live<'a>(&mut self, lane: usize, now: (usize, RingPos), kv: impl IntoIterator<Item = &'a mut CudaSlice<u16>>) -> (usize, RingPos) {
        exchange(&mut self.kv[lane], kv);
        self.kv.swap(self.live, lane);
        (self.pos[self.live], self.ring[self.live]) = now;
        self.live = lane;
        (self.pos[lane], self.ring[lane])
    }

    /// The lanes of `feeds` in order (each at most once, with room for a token); the live one is at
    /// `host_pos`.
    pub(super) fn lanes_of(&mut self, feeds: &[(usize, u32)], host_pos: usize, ctx: usize) -> Result<Vec<usize>> {
        ensure!(!feeds.is_empty(), "empty batch");
        self.pos[self.live] = host_pos;
        let mut on: Vec<usize> = feeds.iter().map(|f| f.0).collect();
        on.sort_unstable();
        on.dedup();
        ensure!(on.len() == feeds.len() && on.iter().all(|&k| k < self.pos.len()), "bad or repeated lanes in {feeds:?}");
        ensure!(on.iter().all(|&k| self.pos[k] < ctx), "context limit {ctx} reached");
        Ok(on)
    }

    /// `feeds` with the lanes' positions.
    pub(super) fn at(&self, feeds: &[(usize, u32)]) -> Vec<(usize, u32, usize)> {
        feeds.iter().map(|&(k, t)| (k, t, self.pos[k])).collect()
    }

    /// The lanes `on` took a token (`small`: in the 2-token build). Returns the live lane's position.
    pub(super) fn advance(&mut self, small: bool, on: Vec<usize>) -> usize {
        for &k in &on {
            self.pos[k] += 1;
        }
        self.last = (small, on);
        self.pos[self.live]
    }

    /// A lane's token in the last batch, and whether the 2-token build ran it.
    pub(super) fn slot(&self, lane: usize) -> Result<(usize, bool)> {
        let slot = self.last.1.iter().position(|&k| k == lane);
        Ok((slot.with_context(|| format!("lane {lane} was not in the last batch"))?, self.last.0))
    }

    /// One launch of the verify build `sp` (`small`: the 2-token one): token `i` on lane `on[i]`;
    /// `feeds` in any order. `bar`: the engine's barrier counter and its base.
    pub(super) fn launch(
        &mut self,
        s: &Arc<CudaStream>,
        bar: (&mut CudaSlice<u64>, &mut u64),
        mut kvz: Option<&mut KvzPool>,
        sp: &mut Spec,
        (small, on): (bool, &[usize]),
        feeds: &[(usize, u32)],
    ) -> Result<Vec<u32>> {
        // Tokens without a lane: id 0 through the GEMVs (they run every token), no other op.
        let (mut ids, mut pos, mut mask) = (vec![0u32; sp.t], vec![0i32; sp.t], 0u32);
        let slot = |lane: usize| on.iter().position(|&k| k == lane).unwrap();
        for &(lane, t) in feeds {
            (ids[slot(lane)], pos[slot(lane)]) = (t, self.pos[lane] as i32);
            mask |= 1 << lane;
        }
        if !self.tables.contains_key(&(small, mask)) {
            let mut ops = Vec::with_capacity(sp.host.len());
            for (o, &who) in sp.host.iter().zip(&sp.who) {
                let mut o = [*o];
                match who {
                    Some(i) => {
                        if let Some(&lane) = on.get(i) {
                            self.caches.repoint(&mut o, lane);
                            ops.extend(o);
                        }
                    }
                    // The verify's DeltaNet op carries one state through all tokens: here a
                    // plain op per lane instead, updating the lane's state and ring in place.
                    None if o[0].ty == OP_DELTA => {
                        for (i, &lane) in on.iter().enumerate() {
                            let (mut d, at) = ([o[0]], (i * sp.ts) as u64);
                            (d[0].x, d[0].y, d[0].ts, d[0].s) = (o[0].x + at, o[0].y + at, 0, [0; 3]);
                            d[0].p[4] += 4 * i as u64;
                            self.caches.repoint(&mut d, lane);
                            ops.extend(d);
                        }
                    }
                    None => ops.extend(o),
                }
            }
            let t = Table { ops: s.clone_htod(op_bytes(&ops))?, nops: ops.len() as i32, cnts: s.alloc_zeros(ops.len() + 1)? };
            self.tables.insert((small, mask), t);
        }
        let tb = self.tables.get_mut(&(small, mask)).unwrap();
        s.memcpy_htod(&ids, &mut sp.tok)?;
        s.memcpy_htod(&pos, &mut sp.pos)?;
        // KVZ: every lane's overflow rows go to one pool (the kernels allocate atomically).
        if let Some(k) = kvz.as_mut() {
            k.reserve(s, on.len() * k.step)?;
            k.copy_counters(s, &k.mods[0], &sp.module)?;
        }
        let cfg = LaunchConfig { grid_dim: (sp.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: sp.smem };
        let null = 0u64;
        // SAFETY: the arguments of mega_step, as in launch_verify.
        unsafe {
            let mut b = s.launch_builder(&sp.func);
            b.arg(&tb.ops).arg(&tb.nops).arg(bar.0).arg(&*bar.1).arg(&null).arg(&mut tb.cnts);
            b.launch_cooperative(cfg)?;
        }
        *bar.1 += (tb.nops as u64 - 1) * sp.grid as u64;
        if let Some(k) = kvz {
            k.copy_counters(s, &sp.module, &k.mods[0])?;
        }
        let y = s.clone_dtoh(&sp.tok)?;
        Ok(feeds.iter().map(|&(lane, _)| y[slot(lane)]).collect())
    }
}

impl Spec {
    /// The logits of token `slot` of the last launch.
    pub(super) fn logits_of(&self, s: &Arc<CudaStream>, slot: usize, vocab: usize) -> Result<Vec<f32>> {
        let at = slot * self.ts + self.logits;
        let b = s.clone_dtoh(&self._region.slice(at..at + vocab * 4))?;
        Ok(b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
    }
}

pub(super) fn op_bytes(ops: &[Op]) -> &[u8] {
    // SAFETY: Op is repr(C) plain data.
    unsafe { std::slice::from_raw_parts(ops.as_ptr().cast::<u8>(), std::mem::size_of_val(ops)) }
}

impl FastModel {
    /// Lanes of the model (1 without `enable_lanes`).
    pub fn lanes(&self) -> usize {
        self.lanes.as_ref().map_or(1, |l| l.pos.len())
    }

    /// Allocate caches for `n` sequences; lane 0 is live. Right after `enable_mega`.
    pub fn enable_lanes(&mut self, n: usize) -> Result<()> {
        ensure!(self.lanes.is_none(), "lanes are already set up");
        if n <= 1 {
            return Ok(());
        }
        ensure!(self.mtp.is_none() && self.dflash.is_none() && self.assist.is_none() && self.cap_step.is_none(), "not with --mtp / --dflash / --assistant");
        ensure!(self.mega.is_some() && !self.shard.split(), "needs the CUDA megakernel on one GPU");
        ensure!(self.prefill.is_none() && self.spec.is_none() && self.host_pos == 0, "lanes must be set up before the first token");
        let s = self.stream.clone();
        let kv: Vec<_> = self.kv_views().iter().flat_map(|(k, v, ..)| [&**k, &**v]).map(|b| (b.device_ptr(&s).0, b.len())).collect();
        let rings: Vec<_> = self.state_views().iter().map(|b| (b.device_ptr(&s).0, b.len())).collect();
        let l = Lanes::new(&s, n, &kv, &rings, self.split_bits.as_ref().map_or(0, |b| b.lane_bytes()))?;
        let caches = l.caches.clone();
        self.lanes = Some(l);
        if self.split_bits.is_some() {
            // Its own check runs the lanes together.
            return self.split_lanes(caches);
        }
        let t = self.spec_tokens();
        if t < n {
            self.lanes = None;
            self.spec = None;
            self.spec_tried = false;
            ensure!(t > 0, "no batched decode for this model on this GPU (AMAF_SPEC_DBG=1 prints why)");
            anyhow::bail!("at most {t} parallel requests");
        }
        match self.spec_build(2) {
            Ok(sp) => self.lanes.as_mut().unwrap().two = Some(sp),
            Err(e) if std::env::var_os("AMAF_SPEC_DBG").is_some() => eprintln!("2-token batches off: {e:#}"),
            Err(_) => {}
        }
        Ok(())
    }

    /// Make `lane` the live one.
    pub fn select(&mut self, lane: usize) -> Result<()> {
        ensure!(lane < self.lanes(), "no lane {lane}");
        let Some(mut l) = self.lanes.take() else { return Ok(()) };
        let r = if l.live == lane { Ok(()) } else { self.swap_lane(&mut l, lane) };
        self.lanes = Some(l);
        r
    }

    fn swap_lane(&mut self, l: &mut Lanes, lane: usize) -> Result<()> {
        let s = self.stream.clone();
        l.trade_states(lane, self.state_views());
        let now = (self.host_pos, self.ring_pos);
        let kv = self.kv_views().into_iter().flat_map(|(k, v, ..)| [k, v]);
        (self.host_pos, self.ring_pos) = l.go_live(lane, now, kv);
        if let Some(sp) = self.split_bits.as_mut() {
            sp.select(lane);
        }
        let m = self.mega.as_mut().unwrap();
        for (host, dev) in [(&mut m.host.0, &mut m.ops), (&mut m.host.1, &mut m.pre_ops)] {
            l.caches.repoint(host, lane);
            s.memcpy_htod(op_bytes(host), dev)?;
        }
        if let Some(sp) = self.spec.as_mut() {
            l.caches.repoint(&mut sp.host, lane);
            s.memcpy_htod(op_bytes(&sp.host), &mut sp.ops)?;
        }
        s.memcpy_htod(&[self.host_pos as i32], &mut self.pos)?;
        Ok(())
    }

    /// Before a prefill chunk: its table (large, so not touched by `select`) on the live lane.
    pub(super) fn prefill_lane(&mut self) -> Result<()> {
        let (Some(l), Some(pf)) = (self.lanes.as_ref(), self.prefill.as_mut()) else { return Ok(()) };
        if pf.lane == l.live {
            return Ok(());
        }
        let osz = std::mem::size_of::<Op>();
        for st in &pf.steps {
            let (at, n) = match *st {
                PfStep::Attn { at, .. } | PfStep::Conv { at, .. } | PfStep::Delta { at, .. } => (at, pf.t),
                PfStep::Seq { at, m } => (at, m * pf.t),
                PfStep::Gemm { .. } | PfStep::Mhc { .. } => continue,
            };
            let ops = &mut pf.host[at..at + n];
            l.caches.repoint(ops, l.live);
            self.stream.memcpy_htod(op_bytes(ops), &mut pf.ops.slice_mut(at * osz..(at + n) * osz))?;
        }
        pf.lane = l.live;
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
        let on = l.lanes_of(feeds, self.host_pos, self.d.ctx)?;
        let (y, small) = if self.split_bits.is_some() {
            let (sp, mut live) = self.split_live();
            (sp.batch(&mut live, &l.at(feeds))?, false)
        } else {
            self.batch_verify(l, &on, feeds)?
        };
        self.host_pos = l.advance(small, on);
        // (The drafts of --bit-split move the position on the GPU, too.)
        self.stream.memcpy_htod(&[self.host_pos as i32], &mut self.pos)?;
        Ok(y)
    }

    /// One launch of the verify build; whether it was the 2-token one.
    fn batch_verify(&mut self, l: &mut Lanes, on: &[usize], feeds: &[(usize, u32)]) -> Result<(Vec<u32>, bool)> {
        let small = on.len() <= 2 && l.two.is_some();
        let mut two = l.two.take();
        let sp = if small { two.as_mut() } else { self.spec.as_mut() }.context("no verify build")?;
        let m = self.mega.as_mut().unwrap();
        let r = l.launch(&self.stream, (&mut m.bar, &mut m.bar_base), self.kvz.as_mut(), sp, (small, on), feeds);
        l.two = two;
        Ok((r?, small))
    }

    /// Does `batch_step` have the answer to `t` on `lane` already (checked ahead: `--bit-split`)?
    pub fn batch_ready(&self, lane: usize, t: u32) -> bool {
        self.split_bits.as_ref().is_some_and(|sp| sp.covers(lane, t))
    }

    /// A lane's logits after a `batch_step` it took part in (until the next verify or batch).
    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        let l = self.lanes.as_ref().context("lanes are not set up")?;
        if let Some(sp) = &self.split_bits {
            return sp.lane_logits(&self.stream, self.d.vocab, lane);
        }
        let (slot, small) = l.slot(lane)?;
        let sp = if small { l.two.as_ref() } else { self.spec.as_ref() }.context("no batch step yet")?;
        sp.logits_of(&self.stream, slot, self.d.vocab)
    }
}
