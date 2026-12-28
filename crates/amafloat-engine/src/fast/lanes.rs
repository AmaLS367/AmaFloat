//! Several sequences on one model (`amafloat-serve --parallel`): a lane is a set of KV caches
//! (and conv rings, DeltaNet states) with its own position. One lane is live: its caches sit in the layers, so
//! prefill, decode, verify, snapshots and rewind work on it as on a model without lanes.
//! `batch_step` advances several lanes by a token each in one launch of the verify build:
//! each token of its table runs on one lane's caches, so the GEMVs read (and decode) the weights
//! once for all of them, and every lane's logits are those of its own decode step, bit for bit.
//! One or two lanes take the 2-token build (`_spec2`), which carries no idle tokens along.
use super::*;

pub(super) struct Lanes {
    /// Caches of the lanes that are not live, in `cache_views` order (the live lane's: empty).
    kv: Vec<Vec<CudaSlice<u16>>>,
    rings: Vec<Vec<CudaSlice<f32>>>,
    /// `[lane][cache]` device addresses, and the cache an address is.
    addr: Vec<Vec<u64>>,
    index: HashMap<u64, usize>,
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

    /// Point the attention, conv and DeltaNet ops at `lane`'s caches (whatever lane's they are now).
    fn repoint(&self, ops: &mut [Op], lane: usize) {
        for o in ops {
            let to = |a: &mut u64| {
                if let Some(&c) = self.index.get(a) {
                    *a = self.addr[lane][c];
                }
            };
            match o.ty {
                OP_ATTN | OP_ATTN_STD | OP_ATTN_G => o.p[4..6].iter_mut().for_each(to),
                OP_CONV => to(&mut o.p[0]),
                OP_DELTA => [&mut o.w, &mut o.p[0]].into_iter().for_each(to),
                _ => {}
            }
        }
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
        ensure!(!self.kvz_on, "not with the compressed KV cache (--kvz)");
        ensure!(self.split_bits.is_none(), "not with --bit-split");
        ensure!(self.mtp.is_none() && self.dflash.is_none() && self.assist.is_none() && self.cap_step.is_none(), "not with --mtp / --dflash / --assistant");
        ensure!(self.mega.is_some() && !self.shard.split(), "needs the CUDA megakernel on one GPU");
        ensure!(self.prefill.is_none() && self.spec.is_none() && self.host_pos == 0, "lanes must be set up before the first token");
        let s = self.stream.clone();
        let kv_len: Vec<usize> = self.kv_views().iter().flat_map(|(k, v, ..)| [k.len(), v.len()]).collect();
        let ring_len: Vec<usize> = self.state_views().iter().map(|r| r.len()).collect();
        let need = (n - 1) * (kv_len.iter().sum::<usize>() * 2 + ring_len.iter().sum::<usize>() * 4);
        let free = self._ctx.mem_get_info()?.0;
        ensure!(need < free, "{n} KV caches need {} MiB more VRAM, {} MiB are free: lower --ctx or --parallel", need >> 20, free >> 20);
        let (mut kv, mut rings) = (vec![Vec::new()], vec![Vec::new()]);
        for _ in 1..n {
            kv.push(kv_len.iter().map(|&l| s.alloc_zeros::<u16>(l)).collect::<Result<Vec<_>, _>>()?);
            rings.push(ring_len.iter().map(|&l| s.alloc_zeros::<f32>(l)).collect::<Result<Vec<_>, _>>()?);
        }
        let mut live: Vec<u64> = self.kv_views().iter().flat_map(|(k, v, ..)| [k.device_ptr(&s).0, v.device_ptr(&s).0]).collect();
        live.extend(self.state_views().iter().map(|r| r.device_ptr(&s).0));
        let mut addr = vec![live];
        for l in 1..n {
            addr.push(kv[l].iter().map(|b| b.device_ptr(&s).0).chain(rings[l].iter().map(|b| b.device_ptr(&s).0)).collect());
        }
        let index = addr.iter().flat_map(|a| a.iter().enumerate().map(|(i, &p)| (p, i))).collect();
        self.lanes = Some(Lanes {
            kv,
            rings,
            addr,
            index,
            pos: vec![0; n],
            ring: vec![RingPos::default(); n],
            live: 0,
            two: None,
            tables: HashMap::new(),
            last: (false, Vec::new()),
        });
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
        let (mut kv, mut rings) = (std::mem::take(&mut l.kv[lane]), std::mem::take(&mut l.rings[lane]));
        for ((k, v, ..), new) in self.kv_views().into_iter().zip(kv.as_chunks_mut::<2>().0) {
            let [nk, nv] = new;
            std::mem::swap(k, nk);
            std::mem::swap(v, nv);
        }
        for (r, new) in self.state_views().into_iter().zip(&mut rings) {
            std::mem::swap(r, new);
        }
        (l.kv[l.live], l.rings[l.live]) = (kv, rings);
        (l.pos[l.live], l.ring[l.live]) = (self.host_pos, self.ring_pos);
        l.live = lane;
        (self.host_pos, self.ring_pos) = (l.pos[lane], l.ring[lane]);
        let m = self.mega.as_mut().unwrap();
        for (host, dev) in [(&mut m.host.0, &mut m.ops), (&mut m.host.1, &mut m.pre_ops)] {
            l.repoint(host, lane);
            s.memcpy_htod(op_bytes(host), dev)?;
        }
        if let Some(sp) = self.spec.as_mut() {
            l.repoint(&mut sp.host, lane);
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
            l.repoint(ops, l.live);
            self.stream.memcpy_htod(op_bytes(ops), &mut pf.ops.slice_mut(at * osz..(at + n) * osz))?;
        }
        pf.lane = l.live;
        Ok(())
    }

    /// Feed one token to each of several lanes; returns each one's greedy next token, the same
    /// as `select` and `step` on the lanes one by one. Their logits: `batch_logits`.
    pub fn batch_step(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        let n = self.lanes();
        let mut l = self.lanes.take().context("lanes are not set up")?;
        let r = self.batch_run(&mut l, n, feeds);
        self.lanes = Some(l);
        r
    }

    fn batch_run(&mut self, l: &mut Lanes, n: usize, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        ensure!(!feeds.is_empty(), "empty batch");
        l.pos[l.live] = self.host_pos;
        let mut on: Vec<usize> = feeds.iter().map(|f| f.0).collect();
        on.sort_unstable();
        on.dedup();
        ensure!(on.len() == feeds.len() && on.iter().all(|&k| k < n), "bad or repeated lanes in {feeds:?}");
        let small = on.len() <= 2 && l.two.is_some();
        // (Taken out: `repoint` reads the lanes.)
        let mut two = l.two.take();
        let sp = if small { two.as_mut() } else { self.spec.as_mut() };
        let r = Self::batch_launch(&self.stream, self.mega.as_mut().unwrap(), sp.context("no verify build")?, l, (small, &on), feeds, self.d.ctx);
        l.two = two;
        let y = r?;
        for &k in &on {
            l.pos[k] += 1;
        }
        if on.contains(&l.live) {
            self.host_pos = l.pos[l.live];
            self.stream.memcpy_htod(&[self.host_pos as i32], &mut self.pos)?;
        }
        l.last = (small, on);
        Ok(y)
    }

    /// Token `i` of `sp` on lane `on[i]`; `feeds` in any order.
    fn batch_launch(
        s: &Arc<CudaStream>,
        m: &mut Mega,
        sp: &mut Spec,
        l: &mut Lanes,
        (small, on): (bool, &[usize]),
        feeds: &[(usize, u32)],
        ctx: usize,
    ) -> Result<Vec<u32>> {
        // Tokens without a lane: id 0 through the GEMVs (they run every token), no other op.
        let (mut ids, mut pos, mut mask) = (vec![0u32; sp.t], vec![0i32; sp.t], 0u32);
        let slot = |lane: usize| on.iter().position(|&k| k == lane).unwrap();
        for &(lane, t) in feeds {
            ensure!(l.pos[lane] < ctx, "context limit {ctx} reached");
            (ids[slot(lane)], pos[slot(lane)]) = (t, l.pos[lane] as i32);
            mask |= 1 << lane;
        }
        if !l.tables.contains_key(&(small, mask)) {
            let mut ops = Vec::with_capacity(sp.host.len());
            for (o, &who) in sp.host.iter().zip(&sp.who) {
                let mut o = [*o];
                match who {
                    Some(i) => {
                        if let Some(&lane) = on.get(i) {
                            l.repoint(&mut o, lane);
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
                            l.repoint(&mut d, lane);
                            ops.extend(d);
                        }
                    }
                    None => ops.extend(o),
                }
            }
            let t = Table { ops: s.clone_htod(op_bytes(&ops))?, nops: ops.len() as i32, cnts: s.alloc_zeros(ops.len() + 1)? };
            l.tables.insert((small, mask), t);
        }
        let tb = l.tables.get_mut(&(small, mask)).unwrap();
        s.memcpy_htod(&ids, &mut sp.tok)?;
        s.memcpy_htod(&pos, &mut sp.pos)?;
        let cfg = LaunchConfig { grid_dim: (sp.grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: sp.smem };
        let null = 0u64;
        // SAFETY: the arguments of mega_step, as in launch_verify.
        unsafe {
            let mut b = s.launch_builder(&sp.func);
            b.arg(&tb.ops).arg(&tb.nops).arg(&mut m.bar).arg(&m.bar_base).arg(&null).arg(&mut tb.cnts);
            b.launch_cooperative(cfg)?;
        }
        m.bar_base += (tb.nops as u64 - 1) * sp.grid as u64;
        let y = s.clone_dtoh(&sp.tok)?;
        Ok(feeds.iter().map(|&(lane, _)| y[slot(lane)]).collect())
    }

    /// A lane's logits after a `batch_step` it took part in (until the next verify or batch).
    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        let l = self.lanes.as_ref().context("lanes are not set up")?;
        let slot = l.last.1.iter().position(|&k| k == lane).with_context(|| format!("lane {lane} was not in the last batch"))?;
        let sp = if l.last.0 { l.two.as_ref() } else { self.spec.as_ref() }.context("no batch step yet")?;
        let at = slot * sp.ts + sp.logits;
        let b = self.stream.clone_dtoh(&sp._region.slice(at..at + self.d.vocab * 4))?;
        Ok(b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
    }
}
