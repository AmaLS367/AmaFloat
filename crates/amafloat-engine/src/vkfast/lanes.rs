//! Several sequences on one model (`amafloat-serve --parallel`), as fast/lanes.rs on CUDA: a lane
//! is a set of KV caches and recurrent state with its own position. The live lane's sit in the
//! layers, and every other call works on it. `batch_step` advances several lanes by a token each
//! in one submission (vkspec.rs `VkBatch`): the GEMVs read the weights once for all of them, and
//! each lane's logits are those of its own decode step, bit for bit.
use super::*;
use crate::vkspec::{LaneAddrs, VkBatch};

pub(super) struct Lanes {
    // Its graphs go before the caches they use.
    batch: VkBatch,
    /// Caches of the lanes that are not live, in `caches_mut` order (the live lane's: empty).
    held: Vec<Vec<Buffer>>,
    at: LaneAddrs,
    /// Positions (the live lane's: `host_pos`).
    pos: Vec<usize>,
    live: usize,
    /// Lanes of the last batch, in token order.
    last: Vec<usize>,
}

impl Lanes {
    /// Does a lane other than the live one hold tokens?
    pub(super) fn others_hold(&self) -> bool {
        self.pos.iter().enumerate().any(|(i, &p)| i != self.live && p > 0)
    }

    /// The K and V caches of the lanes that are not live (`live`: that one's), with their positions.
    pub(super) fn held_kv(&self, live: &[(&Buffer, Layout, usize)]) -> Vec<(&Buffer, Layout, usize)> {
        let held = self.held.iter().zip(&self.pos).filter(|(h, _)| !h.is_empty());
        held.flat_map(|(h, &p)| live.iter().map(move |&(b, l, _)| (&h[self.at.index[&b.addr]], l, p))).collect()
    }
}

impl VkModel {
    /// The live lane's KV caches and recurrent state.
    fn caches_mut(&mut self) -> Vec<&mut Buffer> {
        let mut v = Vec::new();
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Std(a) => a.kv.iter_mut().for_each(|(k, vv)| v.extend([k, vv])),
                Mixer::Gated(a) => v.extend([&mut a.kc, &mut a.vc]),
                Mixer::Gemma(a) => a.kv.iter_mut().for_each(|(k, vv)| v.extend([k, vv])),
                Mixer::Delta(d) => v.extend([&mut d.ring, &mut d.state]),
                Mixer::Conv(c) => v.push(&mut c.ring),
            }
        }
        v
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
        ensure!(n <= SPEC_T, "at most {SPEC_T} parallel requests");
        ensure!(self.dflash.is_none() && self.cap.is_none(), "not with --dflash");
        ensure!(self.host_pos == 0, "lanes must be set up before the first token");
        let sizes: Vec<(u64, usize)> = self.caches_mut().iter().map(|b| (b.addr, b.size as usize)).collect();
        let need = (n - 1) * sizes.iter().map(|s| s.1).sum::<usize>();
        if let Some((used, budget)) = self.vk.device_budget() {
            let free = budget.saturating_sub(used) as usize;
            ensure!(need < free, "{n} KV caches need {} MiB more VRAM, {} MiB are free: lower --ctx or --parallel", need >> 20, free >> 20);
        }
        let mut held = vec![Vec::new()];
        for _ in 1..n {
            let b = sizes.iter().map(|s| self.vk.alloc(s.1)).collect::<Result<Vec<_>>>()?;
            for b in &b {
                self.vk.fill_zero(b)?;
            }
            held.push(b);
        }
        let mut addr: Vec<Vec<u64>> = held.iter().map(|l| l.iter().map(|b| b.addr).collect()).collect();
        addr[0] = sizes.iter().map(|s| s.0).collect();
        let at = LaneAddrs::new(addr);
        let mut batch = VkBatch::new(&self.vk, &self.token_acts(), self.state.addr)?;
        // Compile the pipelines now, not in the middle of the first requests.
        for k in [2, n] {
            let on: Vec<usize> = (0..k).collect();
            batch.prepare(&self.vk, &self.verify_body, self.embed_rows(), &on, |o, lane| at.repoint(o, lane))?;
        }
        self.lanes = Some(Lanes { batch, held, at, pos: vec![0; n], live: 0, last: Vec::new() });
        Ok(())
    }

    /// Make `lane` the live one. The next call on it is a `feed`, `verify`, `reset` or `restore`
    /// (`step` continues from the last token of whichever lane ran).
    pub fn select(&mut self, lane: usize) -> Result<()> {
        ensure!(lane < self.lanes(), "no lane {lane}");
        let Some(mut l) = self.lanes.take() else { return Ok(()) };
        let r = if l.live == lane { Ok(()) } else { self.swap_lane(&mut l, lane) };
        self.lanes = Some(l);
        r
    }

    fn swap_lane(&mut self, l: &mut Lanes, lane: usize) -> Result<()> {
        let mut new = std::mem::take(&mut l.held[lane]);
        for (a, b) in self.caches_mut().into_iter().zip(&mut new) {
            std::mem::swap(a, b);
        }
        l.held[l.live] = new;
        l.pos[l.live] = self.host_pos;
        l.live = lane;
        self.host_pos = l.pos[lane];
        let f = |o: &mut VkOp| l.at.repoint(o, lane);
        self.ops.iter_mut().for_each(f);
        self.vk.write_at(&self.table, 0, &self.ops)?;
        self.verify_body.iter_mut().for_each(|b| f(&mut b.op));
        let embed = match &self.embed {
            VMat::Hz { g, .. } => Some((g, self.ebuf.addr)),
            _ => None,
        };
        if let Some(s) = self.spec.as_mut() {
            s.repoint(&self.vk, &self.verify_body, embed, &[], f)?;
        }
        if let Some(p) = self.pf.as_mut() {
            p.repoint(f);
        }
        self.vk.write_at(&self.state, 0, &[0u32, self.host_pos as u32])
    }

    /// Feed one token to each of several lanes; returns each one's greedy next token, the same
    /// as `select` and `feed` on the lanes one by one. Their logits: `batch_logits`.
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
        let mut by_lane = feeds.to_vec();
        by_lane.sort_unstable();
        let on: Vec<usize> = by_lane.iter().map(|f| f.0).collect();
        ensure!(on.windows(2).all(|w| w[0] < w[1]) && on.iter().all(|&k| k < n), "bad or repeated lanes in {feeds:?}");
        ensure!(on.iter().all(|&k| l.pos[k] < self.d.ctx), "context full ({} positions)", self.d.ctx);
        let toks: Vec<(u32, usize)> = by_lane.iter().map(|&(k, t)| (t, l.pos[k])).collect();
        self.kvz_reserve(on.len())?;
        let at = &l.at;
        let y = l.batch.run(&self.vk, &self.verify_body, self.embed_rows(), &on, &toks, |o, lane| at.repoint(o, lane))?;
        on.iter().for_each(|&k| l.pos[k] += 1);
        if let Some(i) = on.iter().position(|&k| k == l.live) {
            self.host_pos = l.pos[l.live];
            self.vk.write_at(&self.state, 0, &[y[i], self.host_pos as u32])?;
        }
        let out = feeds.iter().map(|f| y[on.iter().position(|&k| k == f.0).unwrap()]).collect();
        l.last = on;
        Ok(out)
    }

    /// A lane's logits after a `batch_step` it took part in (until the next batch).
    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        let l = self.lanes.as_ref().context("lanes are not set up")?;
        let i = l.last.iter().position(|&k| k == lane).with_context(|| format!("lane {lane} was not in the last batch"))?;
        l.batch.read(&self.vk, self.logits.addr, i, self.d.vocab)
    }
}
