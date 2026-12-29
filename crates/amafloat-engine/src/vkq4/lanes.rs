//! Several sequences on one Qwen4 (`amafloat-serve --parallel`), as fast_q4/lanes.rs on CUDA:
//! every lane has KV caches, indexer keys, DeltaNet states, n-gram context and position of its
//! own. One lane is live, and everything but `batch_step` works on it: `VkQ4::state_bufs` names
//! its buffers and the op tables point at them. `batch_step` runs a token of each lane in one
//! submission (vkspec.rs `VkBatch`).
use super::*;
use crate::vkspec::{LaneAddrs, VkBatch};

pub(super) struct Lanes {
    batch: VkBatch,
    /// `[lane]`: the buffers of `VkQ4::state_bufs`, as `mem.keep` indices.
    keep: Vec<Vec<usize>>,
    at: LaneAddrs,
    /// Positions and n-gram contexts (the live lane's: `host_pos`, `ple_ctx`).
    pos: Vec<usize>,
    ctx: Vec<[u32; 2]>,
    live: usize,
    /// Lanes of the last batch, in token order.
    last: Vec<usize>,
}

impl Lanes {
    /// Does a lane other than the live one hold tokens?
    pub(super) fn others_hold(&self) -> bool {
        self.pos.iter().enumerate().any(|(i, &p)| i != self.live && p > 0)
    }
}

impl VkQ4 {
    /// Device memory that `n` lanes take besides the model's own caches, to be left free by the
    /// experts.
    pub fn lanes_bytes(c: &Config, ctx: usize, kv_host: bool, kvz: bool, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let maxt = ctx.next_multiple_of(c.indexer_compress_ratio);
        let (kv, rest, _) = c.state_bytes(maxt, kv_bytes(c.num_key_value_heads, maxt, c.head_dim, kvz));
        // And the batch's logits.
        (n - 1) * (rest + if kv_host { 0 } else { kv }) + SPEC_T * c.vocab_size * 4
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
        let sizes: Vec<(usize, bool)> =
            self.state_bufs.iter().map(|&(i, part)| (self.mem.keep[i].size as usize, self.kv_host && matches!(part, Q4Part::Kv | Q4Part::Index))).collect();
        let need = (n - 1) * sizes.iter().filter(|s| !s.1).map(|s| s.0).sum::<usize>();
        if let Some((used, budget)) = self.vk.device_budget() {
            let free = budget.saturating_sub(used) as usize;
            ensure!(
                need < free,
                "{n} sets of caches need {} MiB more VRAM, {} MiB are free: lower --ctx, --parallel or --expert-vram, or use --kv-host",
                need >> 20,
                free >> 20
            );
        }
        let mut keep = vec![self.state_bufs.iter().map(|b| b.0).collect::<Vec<_>>()];
        for _ in 1..n {
            let mut lane = Vec::with_capacity(sizes.len());
            for &(size, host) in &sizes {
                let i = if host { self.mem.zeros_host(&self.vk, size)?.1 } else { self.mem.zeros(&self.vk, size)?.1 };
                self.vk.fill_zero(&self.mem.keep[i])?;
                lane.push(i);
            }
            keep.push(lane);
        }
        let at = LaneAddrs::new(keep.iter().map(|l| l.iter().map(|&i| self.mem.keep[i].addr).collect()).collect());
        let mut batch = VkBatch::new(&self.vk, &self.token_acts()?, self.state.addr)?;
        // Compile the pipelines now, not in the middle of the first requests.
        for k in [2, n] {
            let on: Vec<usize> = (0..k).collect();
            batch.prepare(&self.vk, &self.verify_body, self.embed_rows(), &on, |o, lane| at.repoint(o, lane))?;
        }
        self.lanes = Some(Lanes { batch, keep, at, pos: vec![0; n], ctx: vec![[self.eos; 2]; n], live: 0, last: Vec::new() });
        Ok(())
    }

    /// Make `lane` the live one. The next call on it is a `feed`, `verify`, `reset` or `restore`.
    pub fn select(&mut self, lane: usize) -> Result<()> {
        ensure!(lane < self.lanes(), "no lane {lane}");
        let Some(l) = self.lanes.as_mut().filter(|l| l.live != lane) else { return Ok(()) };
        (l.pos[l.live], l.ctx[l.live]) = (self.host_pos, self.ple_ctx);
        l.live = lane;
        (self.host_pos, self.ple_ctx, self.last) = (l.pos[lane], l.ctx[lane], None);
        for (st, &i) in self.state_bufs.iter_mut().zip(&l.keep[lane]) {
            st.0 = i;
        }
        let f = |o: &mut VkOp| l.at.repoint(o, lane);
        self.ops.iter_mut().for_each(f);
        self.vk.write_at(&self.mem.keep[self.op_table], 0, &self.ops)?;
        self.verify_body.iter_mut().for_each(|b| f(&mut b.op));
        if let Some(s) = self.spec.as_mut() {
            let embed = self.embed_hz.as_ref().map(|g| (g, self.ebuf.addr));
            s.repoint(&self.vk, &self.verify_body, embed, &self.mem.keep, f)?;
        }
        if let Some(p) = self.pf.as_mut() {
            p.repoint(f);
        }
        self.vk.write_at(&self.state, 0, &[0u32, self.host_pos as u32])
    }

    /// KVZ: drop the overflow rows that no lane's rows up to its position use. Returns the others.
    pub(super) fn kvz_compact(&mut self) -> Result<Vec<u16>> {
        let layout = self.kv_layout();
        let kv = |lane: &[usize], pos: usize| -> Vec<(&Buffer, Layout, usize)> {
            let of = lane.iter().zip(&self.state_bufs).filter(|(_, b)| b.1 == Q4Part::Kv);
            of.map(|(&i, _)| (&self.mem.keep[i], layout, pos)).collect()
        };
        let live: Vec<usize> = self.state_bufs.iter().map(|b| b.0).collect();
        let mut caches = kv(&live, self.host_pos);
        if let Some(l) = &self.lanes {
            caches.extend((0..l.pos.len()).filter(|&k| k != l.live).flat_map(|k| kv(&l.keep[k], l.pos[k])));
        }
        self.kvz.as_mut().context("no KVZ caches")?.compact(&self.vk, &caches)
    }

    /// Feed one token to each of several lanes; returns each one's greedy next token, the same
    /// as `select` and `feed` on the lanes one by one. Their logits: `batch_logits`.
    pub fn batch_step(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        let mut l = self.lanes.take().context("lanes are not set up")?;
        let r = self.batch_run(&mut l, feeds);
        self.lanes = Some(l);
        r
    }

    fn batch_run(&mut self, l: &mut Lanes, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        ensure!(!feeds.is_empty(), "empty batch");
        (l.pos[l.live], l.ctx[l.live]) = (self.host_pos, self.ple_ctx);
        let mut by_lane = feeds.to_vec();
        by_lane.sort_unstable();
        let on: Vec<usize> = by_lane.iter().map(|f| f.0).collect();
        ensure!(on.windows(2).all(|w| w[0] < w[1]) && on.iter().all(|&k| k < l.pos.len()), "bad or repeated lanes in {feeds:?}");
        ensure!(on.iter().all(|&k| l.pos[k] < self.d.maxt), "context full ({} positions)", self.d.maxt);
        // Each lane's n-gram rows.
        for (p, emb) in &self.ples {
            let dst = l.batch.rows_mut(emb.addr).and_then(|b| b.host_mut()).context("batch PLE rows")?;
            for (i, &(k, t)) in by_lane.iter().enumerate() {
                let rows = ple_rows(p, &p.ids(l.ctx[k], t, self.eos, self.hpn))?;
                let off = i * row_stride(emb.size as usize);
                dst[off..off + rows.len() * 2].copy_from_slice(bytemuck::cast_slice(&rows));
            }
        }
        if let Some(k) = self.kvz.as_mut() {
            k.reserve(&self.vk, on.len())?;
        }
        let toks: Vec<(u32, usize)> = by_lane.iter().map(|&(k, t)| (t, l.pos[k])).collect();
        let (at, embed) = (&l.at, self.embed_hz.as_ref().map(|g| (g, self.ebuf.addr)));
        let y = l.batch.run(&self.vk, &self.verify_body, embed, &on, &toks, |o, lane| at.repoint(o, lane))?;
        for &(k, t) in &by_lane {
            l.pos[k] += 1;
            l.ctx[k] = [l.ctx[k][1], t];
        }
        (self.host_pos, self.ple_ctx, self.last) = (l.pos[l.live], l.ctx[l.live], None);
        self.vk.write_at(&self.state, 0, &[0u32, self.host_pos as u32])?;
        self.after_token()?;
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
