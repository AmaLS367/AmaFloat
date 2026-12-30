//! Exact BF16 verification pass over draft tokens using re-joined host bits.
use super::*;

/// The exact model over up to `groups * SPEC_T` tokens of every lane (one without `--parallel`),
/// each lane's in rows of its own: a check of one lane leaves what the others' left.
pub(super) struct Exact {
    /// Barrier counter of its launches.
    pub(super) bar: (CudaSlice<u64>, u64),
    /// The BF16 verify build; its table (one group) is the template of `tables`.
    pub(super) spec: Spec,
    pub(super) groups: usize,
    pub(super) chunks: Vec<Chunk>,
    /// Per chunk its template ops.
    pub(super) plan: Vec<Vec<Planned>>,
    /// By the groups of every lane: the ops of each chunk.
    pub(super) tables: HashMap<Vec<usize>, Vec<pipeline::Phase>>,
    /// The lanes' caches (None: one lane).
    pub(super) lanes: Option<Arc<lanes::Addrs>>,
    pub(super) rings: Rings,
    pub(super) cnts: CudaSlice<u32>,
    /// Activation regions, `spec.ts` bytes per token.
    pub(super) region: CudaSlice<u8>,
    /// Positions; the lm_head's outputs nobody reads.
    pub(super) pos: CudaSlice<i32>,
    pub(super) sink: CudaSlice<u32>,
    /// Exact embedding rows of the tokens, and the row indices the ops look up instead of ids.
    pub(super) rows: CudaSlice<u16>,
    /// Recurrent layers of each lane (none: empty).
    pub(super) replay: Vec<Replay>,
    /// DeltaNet rings after each group of a check.
    pub(super) _rings: Option<CudaSlice<f32>>,
    pub(super) iota: CudaSlice<u32>,
    /// Greedy token after each input token.
    pub(super) out: CudaSlice<u32>,
    /// The scratch buffer: a chunk's weights in BF16.
    pub(super) w: CudaSlice<u16>,
    /// Two chunks' host bits: one is read while the other fills.
    pub(super) low: [CudaSlice<u8>; 2],
    /// Chunks whose copies are done or on their way (the first ones, started ahead).
    pub(super) primed: Vec<CudaEvent>,
    pub(super) copy: Arc<CudaStream>,
}

/// Tables of a check kept at a time (one per set of lanes and their numbers of groups).
pub(super) const TABLES: usize = 64;

/// What a check runs: the verify build, the matrices by their address in its table (`embed`: the
/// embedding's), each lane's recurrent states (address, values), and the prefill kernels that run
/// a recurrent op (none for the others).
pub(in crate::fast) struct Checked<'a> {
    pub spec: Spec,
    pub mats: HashMap<u64, &'a SplitMat>,
    pub embed: u64,
    pub hp: usize,
    pub states: Vec<Vec<(u64, usize)>>,
    pub launches: &'a dyn Fn(&Op) -> Vec<Launch>,
    pub lanes: Option<Arc<lanes::Addrs>>,
}

/// Recurrent layers (DeltaNet, short convolutions): drafts and rejected tokens change their
/// states. They are kept from before the drafts, with every checked token's projections, so the
/// state after any checked token is a run of these layers alone.
pub(super) struct Replay {
    /// The states before the last draft, and the addresses of the lane's own.
    pub(super) base: Vec<(CudaSlice<f32>, u64)>,
    /// Per layer: its op for every token of a check, and the prefill kernels that run them.
    pub(super) ops: Vec<(CudaSlice<u8>, Vec<Launch>)>,
}

/// A prefill kernel over a layer's ops: function, blocks, threads per block.
pub(in crate::fast) type Launch = (CudaFunction, u32, u32);


pub(super) fn shift(v: &mut u64, from: u64, len: u64, to: u64) {
    if *v >= from && *v < from + len {
        *v = *v - from + to;
    }
}

pub(super) fn launch_table(
    s: &Arc<CudaStream>,
    f: &CudaFunction,
    (ops, nops): (&CudaSlice<u8>, i32),
    (grid, smem): (u32, u32),
    bar: (&mut CudaSlice<u64>, &mut u64),
    cnts: &mut CudaSlice<u32>,
) -> Result<()> {
    let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
    let null = 0u64;
    // SAFETY: the megakernel's signature; the table's buffers outlive the stream's work.
    unsafe {
        let mut b = s.launch_builder(f);
        b.arg(ops).arg(&nops).arg(bar.0).arg(&*bar.1).arg(&null).arg(cnts);
        b.launch_cooperative(cfg)?;
    }
    *bar.1 += (nops as u64 - 1) * grid as u64;
    Ok(())
}

impl Replay {
    /// `spec`: the check's build; `region`, `pos`: the activations and positions of the lane's `n`
    /// tokens; `states`: its recurrent states; `repoint` moves ops to its caches.
    pub(super) fn new(
        s: &Arc<CudaStream>,
        spec: &Spec,
        n: usize,
        (region, pos): (u64, u64),
        states: &[(u64, usize)],
        launches: &dyn Fn(&Op) -> Vec<Launch>,
        repoint: impl Fn(&mut [Op]),
    ) -> Result<Self> {
        let ts = spec.ts as u64;
        let opos = spec.pos.device_ptr(s).0;
        let old = spec._region.device_ptr(s).0;
        let mut r = Self { base: states.iter().map(|&(p, n)| Ok((s.alloc_zeros(n)?, p))).collect::<Result<_>>()?, ops: Vec::new() };
        for o in first_token(s, spec) {
            let f = launches(o);
            if f.is_empty() {
                continue;
            }
            let mut ops: Vec<Op> = (0..n as u64)
                .map(|i| {
                    let mut o = Op { ts: 0, ..*o };
                    shift(&mut o.x, old, ts, region + i * ts);
                    shift(&mut o.y, old, ts, region + i * ts);
                    shift(&mut o.p[4], opos, 4, pos + 4 * i);
                    o
                })
                .collect();
            repoint(&mut ops);
            r.ops.push((s.clone_htod(lanes::op_bytes(&ops))?, f));
        }
        Ok(r)
    }

    /// Keep the states as they are now.
    pub(super) fn hold(&self, s: &Arc<CudaStream>) -> Result<()> {
        self.copy(s, |base, live| (base, live))
    }

    /// The states after the first `n` tokens of the last check (0: before it).
    pub(super) fn go(&self, s: &Arc<CudaStream>, n: usize) -> Result<()> {
        self.copy(s, |base, live| (live, base))?;
        let nt = n as i32;
        for (ops, f) in self.ops.iter().filter(|_| n > 0) {
            for (f, grid, block) in f {
                let cfg = LaunchConfig { grid_dim: (*grid, 1, 1), block_dim: (*block, 1, 1), shared_mem_bytes: 0 };
                // SAFETY: these kernels take a layer's ops, one per token, and their count; the
                // buffers live in the model.
                unsafe { s.launch_builder(f).arg(ops).arg(&nt).launch(cfg)? };
            }
        }
        Ok(())
    }

    /// `way` (kept, live): copy to the first of the two from the second.
    pub(super) fn copy(&self, s: &Arc<CudaStream>, way: impl Fn(u64, u64) -> (u64, u64)) -> Result<()> {
        s.context().bind_to_thread()?;
        for (b, live) in &self.base {
            let (to, from) = way(b.device_ptr(s).0, *live);
            // SAFETY: two buffers of `b.len()` f32 that live as long as the model.
            unsafe { cu::cuMemcpyDtoDAsync_v2(to, from, b.len() * 4, s.cu_stream()).result()? };
        }
        Ok(())
    }
}

/// The first token's ops of a verify build (a DeltaNet op holds a whole group's).
pub(super) fn first_token<'a>(s: &Arc<CudaStream>, spec: &'a Spec) -> impl Iterator<Item = &'a Op> {
    let (old, ts) = (spec._region.device_ptr(s).0, spec.ts as u64);
    spec.host.iter().filter(move |o| (old..old + ts).contains(&o.x))
}

impl Exact {
    /// The check of up to `groups * spec.t` tokens per lane.
    pub(super) fn new(s: &Arc<CudaStream>, m: Checked, groups: usize) -> Result<Self> {
        let Checked { spec, mats, embed, hp: k, states, launches, lanes } = m;
        let (t, ts) = (spec.t, spec.ts);
        let own = groups * t;
        let all = states.len() * own;
        let region = s.alloc_zeros::<u8>(all * ts)?;
        let (pos, sink) = (s.alloc_zeros::<i32>(all)?, s.alloc_zeros::<u32>(2 * t)?);
        let rows = s.alloc_zeros::<u16>(all * k)?;
        let iota = s.clone_htod(&(0..all as u32).collect::<Vec<_>>())?;

        // Chunks: consecutive ops whose matrices fit the scratch buffer.
        let host = &spec.host;
        let is_head = |o: &Op| o.ty == OP_GEMV && o.out_mode == OUT_LOGITS;
        let mat = |o: &Op| mats.get(&o.w).copied().context("bit split: an op with an unknown matrix");
        let bf = |m: &SplitMat| (m.hz.n * m.hz.k * 2).next_multiple_of(256);
        let chunk: usize = std::env::var("AMAF_SPLIT_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK);
        let mut cap = chunk;
        for o in host.iter().filter(|o| o.ty == OP_GEMV) {
            // An lm_head summed in split-K order stays whole: its slices follow its row count.
            if !is_head(o) || o.sp > 0 {
                cap = cap.max(bf(mat(o)?));
            }
        }
        let mut chunks: Vec<Chunk> = Vec::new();
        let mut plan: Vec<Vec<Planned>> = Vec::new();
        let (mut parts, mut ops, mut at, mut low) = (Vec::<Part>::new(), Vec::new(), 0usize, 0usize);
        macro_rules! close {
            () => {
                if !ops.is_empty() {
                    chunks.push(Chunk { parts: std::mem::take(&mut parts), low_len: low });
                    plan.push(std::mem::take(&mut ops));
                    #[allow(unused_assignments)]
                    {
                        (at, low) = (0, 0);
                    }
                }
            };
        }
        for (i, o) in host.iter().enumerate() {
            if o.ty != OP_GEMV {
                ops.push((i, 0, 0, 0));
                continue;
            }
            let m = mat(o)?;
            let n = o.n as usize;
            ensure!(o.k as usize == m.hz.k && n <= m.hz.n, "bit split: op {i} does not match its matrix");
            let step = if is_head(o) && o.sp == 0 { (chunk / (m.hz.k * 2) / HEAD_ROWS * HEAD_ROWS).max(HEAD_ROWS) } else { n };
            for r0 in (0..n).step_by(step) {
                let r1 = (r0 + step).min(n);
                let len = ((r1 - r0) * m.hz.k * 2).next_multiple_of(256);
                if at + len > cap {
                    close!();
                }
                let p = Part { w_at: at, low_at: low, ..m.part(s, r0, r1) };
                ops.push((i, at, r0, r1 - r0));
                low += p.low_len.next_multiple_of(256);
                at += len;
                parts.push(p);
            }
        }
        close!();
        let w = s.alloc_zeros::<u16>(chunks.iter().flat_map(|c| c.parts.iter().map(|p| p.w_at / 2 + (p.rows.1 - p.rows.0) * p.k)).max().unwrap_or(1))?;
        let low_max = chunks.iter().map(|c| c.low_len).max().unwrap_or(1);
        let low = [s.alloc_zeros(low_max)?, s.alloc_zeros(low_max)?];

        ensure!(
            host.iter().all(|o| (o.ty != dory::OP_EMBED || o.w == embed) && (o.in_mode != IN_EMBED || o.ty != OP_GEMV || o.x == embed)),
            "bit split: an unknown embedding"
        );

        let (rp, pp) = (region.device_ptr(s).0, pos.device_ptr(s).0);
        let replay = states
            .iter()
            .enumerate()
            .map(|(l, st)| {
                let at = ((l * own * ts) as u64, (l * own * 4) as u64);
                let to_lane = |o: &mut [Op]| lanes.iter().for_each(|c| c.repoint(o, l));
                Replay::new(s, &spec, own, (rp + at.0, pp + at.1), st, launches, to_lane)
            })
            .collect::<Result<Vec<_>>>()?;
        // Where the DeltaNet rings of a check go.
        let deltas: Vec<usize> = first_token(s, &spec).filter(|o| o.ty == OP_DELTA).map(|o| ((2 * o.i1 + o.i0) * 128 * 4) as usize).collect();
        let (ring, slots) = (deltas.last().copied().unwrap_or(0), deltas.len() * groups * states.len() + t - 1);
        let ring_buf = if ring > 0 { Some(s.alloc_zeros::<f32>(slots * ring)?) } else { None };
        let base = ring_buf.as_ref().map_or(0, |b| b.device_ptr(s).0);
        let longest = plan.iter().map(Vec::len).max().unwrap_or(0) * groups * states.len() + 1;
        let mut e = Exact {
            bar: (s.alloc_zeros(1)?, 0),
            groups,
            chunks,
            plan,
            tables: HashMap::new(),
            rings: Rings { base, size: ring as u64 * 4, top: slots as u64, t: t as u64, last: HashMap::new() },
            cnts: s.alloc_zeros(longest)?,
            region,
            pos,
            sink,
            rows,
            replay,
            _rings: ring_buf,
            iota,
            out: s.alloc_zeros(all)?,
            w,
            low,
            primed: Vec::new(),
            copy: s.context().new_stream()?,
            spec,
            lanes,
        };
        // One lane: every table now. Several: the one of all lanes with all their drafts.
        let n = e.replay.len();
        for g in if n == 1 { 1 } else { groups }..=groups {
            e.table(s, &vec![g; n])?;
        }
        Ok(e)
    }

    /// Tokens of a lane.
    pub(super) fn own(&self) -> usize {
        self.groups * self.spec.t
    }

    /// A template op with every pointer of its token region moved to group `g`'s (of all lanes).
    pub(super) fn op(&self, s: &Arc<CudaStream>, g: usize, &(i, w_at, r0, n): &Planned) -> Op {
        let (spec, t) = (&self.spec, self.spec.t);
        let old = (spec._region.device_ptr(s).0, (t * spec.ts) as u64);
        let (otok, opos) = (spec.tok.device_ptr(s).0, spec.pos.device_ptr(s).0);
        let four = 4 * (g * t) as u64;
        let (ip, kp) = (self.iota.device_ptr(s).0 + four, self.sink.device_ptr(s).0);
        let mut o = spec.host[i];
        if o.ty == dory::OP_EMBED {
            // An op per token: the shift below makes its token id an index.
            o.w = self.rows.device_ptr(s).0;
        }
        if o.ty == OP_GEMV {
            if o.in_mode == IN_EMBED {
                o.x = self.rows.device_ptr(s).0;
                o.p[0] = ip;
            }
            if o.out_mode == OUT_LOGITS {
                o.p[0] = kp;
                o.p[1] = kp + 4 * t as u64;
                o.n = n as i32;
                o.y += 4 * r0 as u64;
            }
            o.w = self.w.device_ptr(s).0 + w_at as u64;
        }
        // (A per-layer lookup reads its token id at `tok + i`: the shift makes it an index.)
        let (to, pp) = (self.region.device_ptr(s).0 + (g * t * spec.ts) as u64, self.pos.device_ptr(s).0 + four);
        let Op { x, y, p, s: res, .. } = &mut o;
        for v in [x, y].into_iter().chain(p).chain(res) {
            shift(v, old.0, old.1, to);
            shift(v, otok, 4 * t as u64, ip);
            shift(v, opos, 4 * t as u64, pp);
        }
        o
    }

    /// Have the table of a check of `on[l]` groups of each lane `l`.
    pub(super) fn table(&mut self, s: &Arc<CudaStream>, on: &[usize]) -> Result<()> {
        if self.tables.contains_key(on) {
            return Ok(());
        }
        if self.tables.len() >= TABLES {
            s.synchronize()?;
            self.tables.clear();
        }
        let (mut per, mut rings) = (Vec::new(), self.rings.clone());
        for c in &self.plan {
            let mut flat: Vec<Op> = Vec::new();
            for (l, &groups) in on.iter().enumerate() {
                let at = flat.len();
                for g in 0..groups {
                    flat.extend(c.iter().map(|o| self.op(s, l * self.groups + g, o)));
                }
                if let Some(c) = &self.lanes {
                    c.repoint(&mut flat[at..], l);
                }
            }
            flat.iter_mut().filter(|o| o.ty == OP_DELTA).for_each(|o| rings.place(o));
            per.extend(pipeline::phases(s, &flat, &[flat.len()])?);
        }
        self.tables.insert(on.to_vec(), per);
        Ok(())
    }
}
