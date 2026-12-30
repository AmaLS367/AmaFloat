//! Position rewinding, KV/state buffer views, snapshots, and restore.
use super::*;

impl FastModel {
    /// Whether `save` / `restore` work: they need the megakernel.
    pub fn can_snapshot(&self) -> bool {
        self.mega.is_some()
    }

    /// Whether `rewind` works: snapshots work and every layer is attention (the KV cache
    /// is the only state, indexed by position).
    pub fn can_rewind(&self) -> bool {
        self.can_snapshot() && self.layers.iter().all(|l| matches!(l.mixer, Mixer::Std(_) | Mixer::Attn(_)))
    }

    /// Rows and window of the layers whose KV cache is a ring shorter than the context.
    pub(super) fn ring(&self) -> Option<(usize, usize)> {
        self.layers.iter().find_map(|l| match &l.mixer {
            Mixer::Std(a) if a.rows < self.d.ctx => Some((a.rows, a.window)),
            _ => None,
        })
    }

    /// The oldest position whose rows a ring still holds, for a sequence at `pos` (0: all).
    pub(super) fn ring_from(&self, r: RingPos, pos: usize) -> usize {
        self.ring().map_or(0, |(rows, _)| r.from.max((r.high.max(pos) + RING_SLACK).saturating_sub(rows)))
    }

    /// The first position `rewind` can go back to: the next token needs a whole window.
    pub(super) fn floor(&self, r: RingPos, pos: usize) -> usize {
        match (self.ring_from(r, pos), self.ring()) {
            (from, Some((_, window))) if from > 0 => from + window - 1,
            _ => 0,
        }
    }

    /// The first position of `lane` that `rewind` can go back to (0: any), if `can_rewind`. The
    /// current one is always fine.
    pub fn rewind_floor(&self, lane: usize) -> usize {
        match &self.lanes {
            Some(l) if l.live() != lane => self.floor(l.ring[lane], l.pos[lane]),
            _ => self.floor(self.ring_pos, self.host_pos),
        }
    }

    /// Tokens `rewind` can always go back (None: any number).
    pub fn rewind_reach(&self) -> Option<usize> {
        self.ring().map(|(rows, window)| rows - window - RING_SLACK)
    }

    /// Go back to position `p` (≤ the current one, ≥ `rewind_floor`): the KV rows after it are
    /// overwritten by the next tokens fed.
    pub fn rewind(&mut self, p: usize) -> Result<()> {
        ensure!(self.can_rewind() && p <= self.host_pos, "rewind not possible");
        let floor = self.floor(self.ring_pos, self.host_pos);
        ensure!(p >= floor || p == self.host_pos, "rewind to {p}: the attention windows are kept from {floor} on");
        self.ring_pos.high = self.ring_pos.high.max(self.host_pos);
        self.split_clear();
        self.assist_src = None;
        self.stream.memcpy_htod(&[p as i32], &mut self.pos)?;
        self.host_pos = p;
        if let Some(d) = self.dflash.as_mut() {
            d.truncate(p);
        }
        if let Some(k) = &self.kvz
            && k.stale(&self.stream)?
        {
            self.kvz_compact()?;
        }
        Ok(())
    }

    /// The position (tokens fed since the last reset).
    pub fn position(&self) -> usize {
        self.host_pos
    }

    /// The KV caches (K, V), Gemma's shared layers left out.
    pub(super) fn kv_views(&mut self) -> Vec<(&mut CudaSlice<u16>, &mut CudaSlice<u16>, Layout)> {
        let kvz = self.kvz_on;
        let at = |k: &CudaSlice<u16>, ctx: usize, hd: usize| Layout { heads: k.len() / kv_len(1, ctx, hd, kvz), ctx, hd };
        let hd = self.d.hd;
        let mut v = Vec::new();
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Std(a) if a.donor.is_none() => {
                    let l = at(&a.kc, a.rows, a.hd);
                    v.push((&mut a.kc, &mut a.vc, l));
                    for (k, vv) in &mut a.kv_loops {
                        v.push((k, vv, l));
                    }
                }
                Mixer::Attn(a) => {
                    let l = at(&a.kc, MAX_CONTEXT, hd);
                    v.push((&mut a.kc, &mut a.vc, l));
                }
                _ => {}
            }
        }
        if let Some(t) = &mut self.mtp {
            let l = at(&t.attn.kc, MAX_CONTEXT, hd);
            v.push((&mut t.attn.kc, &mut t.attn.vc, l));
        }
        v
    }

    /// KVZ: drop the overflow rows that no lane's rows up to its position use. Returns the others.
    pub(super) fn kvz_compact(&mut self) -> Result<Vec<u16>> {
        let (s, p) = (self.stream.clone(), self.host_pos);
        let views = self.kv_views();
        let layouts: Vec<Layout> = views.iter().map(|v| v.2).collect();
        let live = views.iter().flat_map(|(k, v, l)| [(k.device_ptr(&s).0, *l, p), (v.device_ptr(&s).0, *l, p)]);
        let mut caches: Vec<_> = live.collect();
        caches.extend(self.lanes.iter().flat_map(|l| l.held_kv(&layouts)));
        self.kvz.as_mut().context("no KVZ caches")?.compact(&s, &caches)
    }

    /// The recurrent states (DeltaNet, short convolution), whole. `conv_state` is left out:
    /// only the non-megakernel path uses it, and snapshots need the megakernel.
    pub(super) fn state_views(&mut self) -> Vec<&mut CudaSlice<f32>> {
        states_of(&mut self.layers)
    }

    /// Copy the state (KV rows up to the position, recurrent states) to host memory.
    pub fn save(&mut self) -> Result<Snapshot> {
        ensure!(self.can_snapshot(), "snapshots need the megakernel");
        self.split_settle()?;
        let p = self.host_pos;
        let (ctx, from) = (self.d.ctx, self.ring_from(self.ring_pos, p));
        let floor = self.floor(self.ring_pos, p);
        let stream = self.stream.clone();
        let mut kv = Vec::new();
        let pool = self.kvz.as_ref().map(|k| k.read(&stream)).transpose()?;
        for (k, vv, l) in self.kv_views() {
            let from = if l.ctx < ctx { from } else { 0 };
            for c in [&*k, &*vv] {
                save_rows(&stream, l, from..p, pool.as_deref(), &mut kv, |r, b| Ok(stream.memcpy_dtoh(&c.slice(r.start / 2..r.end / 2), b)?))?;
            }
        }
        let mut st = Vec::new();
        for s in self.state_views() {
            st.push(stream.clone_dtoh(&*s)?);
        }
        stream.synchronize()?;
        let mut s = Snapshot::new(p, kv, st.into_iter().map(StateBuf::pack).collect());
        s.floor = floor;
        Ok(s)
    }

    /// Load a state saved by `save` on this model.
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        ensure!(self.can_snapshot(), "snapshots need the megakernel");
        self.restore_parts(&s.reader(), &mut 0, &mut 0)
    }

    pub(super) fn restore_parts(&mut self, s: &SnapReader, kv: &mut usize, state: &mut usize) -> Result<()> {
        self.split_clear();
        let stream = self.stream.clone();
        let mut i = *kv;
        // KVZ: the other lanes' overflow rows stay, this one's are appended.
        self.host_pos = 0;
        let mut pool = match (&self.kvz, &self.lanes) {
            (Some(_), Some(_)) => Some(self.kvz_compact()?),
            (k, _) => k.is_some().then(Vec::new),
        };
        let kept = pool.as_ref().map_or(0, Vec::len);
        let mut from = 0;
        for (k, vv, l) in self.kv_views() {
            for c in [k, vv] {
                let first = restore_rows(&stream, l, s, &mut i, pool.as_mut(), |r, b| Ok(stream.memcpy_htod(b, &mut c.slice_mut(r.start / 2..r.end / 2))?))?;
                from = from.max(first);
            }
        }
        *kv = i;
        if let (Some(k), Some(rows)) = (self.kvz.as_mut(), &pool) {
            k.write(&stream, rows, kept)?;
        }
        for d in self.state_views() {
            stream.memcpy_htod(&*s.state(*state)?, d)?;
            *state += 1;
        }
        stream.memcpy_htod(&[s.pos() as i32], &mut self.pos)?;
        self.host_pos = s.pos();
        self.ring_pos = RingPos { from, high: 0 };
        self.assist_src = None;
        stream.synchronize()?;
        if let Some(d) = self.dflash.as_mut() {
            // The snapshot has no draft context: no drafts until the next reset.
            d.truncate(0);
            if s.pos() > 0 && std::env::var_os("AMAF_SPEC_DBG").is_some() {
                eprintln!("dflash: state restored at {}: no drafts until the next reset", s.pos());
            }
        }
        Ok(())
    }
}
