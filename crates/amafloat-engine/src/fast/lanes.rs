//! Several sequences on one model (`amafloat-serve --parallel`): a lane is a set of KV caches
//! (and conv rings) with its own position. One lane is live: its caches sit in the layers, so
//! prefill, decode, verify, snapshots and rewind work on it as on a model without lanes.
//! `batch_step` advances several lanes by a token each in one launch of the verify build:
//! token `i` of its table runs on lane `i`'s caches, so the GEMVs read (and decode) the weights
//! once for all of them, and every lane's logits are those of its own decode step, bit for bit.
use super::*;

pub(super) struct Lanes {
    /// Caches of the lanes that are not live, in `cache_views` order (the live lane's: empty).
    kv: Vec<Vec<CudaSlice<u16>>>,
    rings: Vec<Vec<CudaSlice<f32>>>,
    /// `[lane][cache]` device addresses, and the cache an address is.
    addr: Vec<Vec<u64>>,
    index: HashMap<u64, usize>,
    /// Positions (the live lane's: `host_pos`).
    pos: Vec<usize>,
    live: usize,
    /// Batch tables by the set of lanes they run (bit mask).
    tables: HashMap<u32, Table>,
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

    /// Point the attention and conv ops at `lane`'s caches (whatever lane's they are now).
    fn repoint(&self, ops: &mut [Op], lane: usize) {
        for o in ops {
            let at: &[usize] = match o.ty {
                OP_ATTN | OP_ATTN_STD | OP_ATTN_G => &[4, 5],
                OP_CONV => &[0],
                _ => continue,
            };
            for &i in at {
                if let Some(&c) = self.index.get(&o.p[i]) {
                    o.p[i] = self.addr[lane][c];
                }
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
        ensure!(self.mtp.is_none() && self.dflash.is_none() && self.cap_step.is_none(), "not with --mtp / --dflash");
        ensure!(self.mega.is_some() && !self.shard.split(), "needs the CUDA megakernel on one GPU");
        ensure!(self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_) | Mixer::Conv(_))), "this architecture has no batched decode");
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
        self.lanes = Some(Lanes { kv, rings, addr, index, pos: vec![0; n], live: 0, tables: HashMap::new() });
        let t = self.spec_tokens();
        if t < n {
            self.lanes = None;
            self.spec = None;
            self.spec_tried = false;
            ensure!(t > 0, "no batched decode for this model on this GPU (AMAF_SPEC_DBG=1 prints why)");
            anyhow::bail!("at most {t} parallel requests");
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
        l.pos[l.live] = self.host_pos;
        l.live = lane;
        self.host_pos = l.pos[lane];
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
                PfStep::Attn { at, .. } | PfStep::Conv { at, .. } => (at, pf.t),
                PfStep::Seq { at, m } => (at, m * pf.t),
                PfStep::Gemm { .. } | PfStep::Delta { .. } => continue,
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
        let sp = self.spec.as_mut().context("no verify build")?;
        // Lanes that sit out: token 0 through the GEMVs (their ops run for every token), no other op.
        let (mut ids, mut pos, mut mask) = (vec![0u32; sp.t], vec![0i32; sp.t], 0u32);
        for &(lane, t) in feeds {
            ensure!(lane < n && mask & (1 << lane) == 0, "bad or repeated lane {lane}");
            ensure!(l.pos[lane] < self.d.ctx, "context limit {} reached", self.d.ctx);
            (ids[lane], pos[lane]) = (t, l.pos[lane] as i32);
            mask |= 1 << lane;
        }
        let s = self.stream.clone();
        if !l.tables.contains_key(&mask) {
            let mut ops = Vec::with_capacity(sp.host.len());
            for (o, &who) in sp.host.iter().zip(&sp.who) {
                let Some(lane) = who else {
                    ops.push(*o);
                    continue;
                };
                if mask & (1 << lane) != 0 {
                    let mut o = [*o];
                    l.repoint(&mut o, lane);
                    ops.extend(o);
                }
            }
            let t = Table { ops: s.clone_htod(op_bytes(&ops))?, nops: ops.len() as i32, cnts: s.alloc_zeros(ops.len() + 1)? };
            l.tables.insert(mask, t);
        }
        let tb = l.tables.get_mut(&mask).unwrap();
        s.memcpy_htod(&ids, &mut sp.tok)?;
        s.memcpy_htod(&pos, &mut sp.pos)?;
        let m = self.mega.as_mut().unwrap();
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
        for &(lane, _) in feeds {
            l.pos[lane] += 1;
        }
        if mask & (1 << l.live) != 0 {
            self.host_pos = l.pos[l.live];
            s.memcpy_htod(&[self.host_pos as i32], &mut self.pos)?;
        }
        Ok(feeds.iter().map(|&(lane, _)| y[lane]).collect())
    }

    /// A lane's logits after a `batch_step` it took part in (until the next verify or batch).
    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        let sp = self.spec.as_ref().context("no batch step yet")?;
        ensure!(lane < self.lanes(), "no lane {lane}");
        let at = lane * sp.ts + sp.logits;
        let b = self.stream.clone_dtoh(&sp._region.slice(at..at + self.d.vocab * 4))?;
        Ok(b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
    }
}
