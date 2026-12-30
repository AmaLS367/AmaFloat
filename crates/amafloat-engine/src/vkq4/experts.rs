//! Hot MoE expert cache in VRAM and host-visible memory for `VkQ4`.
use super::*;

/// One MoE layer's routed experts in host-visible memory (expert cache).
pub(super) struct XLayer {
    /// `Mem::keep` index of the layer's expert buffer, and its address.
    pub(super) src: usize,
    pub(super) base: u64,
    /// `Mem::keep` indices of the gate_up / down expert tables.
    pub(super) tabs: [usize; 2],
    /// Per expert: its parts (offset in the buffer, bytes): BF16 [gate_up, down], Huffman
    /// [gate_up stream, lo, down stream, lo].
    pub(super) parts: Vec<Vec<(usize, usize)>>,
    /// Per expert: its gate_up / down table records (BF16: the pointer in [0]).
    pub(super) recs: Vec<[[u64; 6]; 2]>,
}

/// Expert cache (`--expert-cache`, fast_q4.rs `ExpertCache` without the side stream): device
/// slots holding copies of the experts used most of late (score = selection counts decayed
/// per token). After each token the host reads the routing counters, points evicted experts
/// back at host memory and copies the new ones in (between submissions: the GPU is idle).
/// Results do not depend on the placement.
pub(super) struct ExpertCache {
    pub(super) hz: bool,
    pub(super) ne: usize,
    pub(super) layers: Vec<XLayer>,
    pub(super) slots: Buffer,
    pub(super) slot_bytes: usize,
    pub(super) nslots: usize,
    /// `Mem::keep` index of the counters u32 [layers][E].
    pub(super) counts: usize,
    pub(super) prev: Vec<u32>,
    /// Slot of each (layer, expert).
    pub(super) slot: Vec<Option<u32>>,
    pub(super) score: Vec<f32>,
    pub(super) decay: f32,
    pub(super) margin: f32,
    pub(super) max_swaps: usize,
    pub(super) swaps: u64,
    pub(super) hits: u64,
    pub(super) reads: u64,
}

pub(super) fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

impl ExpertCache {
    pub(super) fn new(vk: &Gpu, keep: &[Buffer], hz: bool, ne: usize, layers: Vec<XLayer>, budget: usize, counts: usize) -> Result<Self> {
        let slot_size = |p: &[(usize, usize)]| p.iter().fold(0usize, |o, x| o.next_multiple_of(256) + x.1);
        let slot_bytes = layers.iter().flat_map(|l| l.parts.iter().map(|p| slot_size(p))).max().unwrap_or(0).next_multiple_of(256).max(256);
        let nslots = (budget / slot_bytes).min(layers.len() * ne);
        let slots = vk.alloc((nslots * slot_bytes).max(256))?;
        let n = layers.len() * ne;
        let mut c = Self {
            hz,
            ne,
            prev: vec![0; n],
            slot: vec![None; n],
            score: vec![0.0; n],
            layers,
            slots,
            slot_bytes,
            nslots,
            counts,
            decay: env_or("AMAF_EC_DECAY", 0.95),
            margin: env_or("AMAF_EC_MARGIN", 0.5),
            max_swaps: env_or("AMAF_EC_SWAPS", 32),
            swaps: 0,
            hits: 0,
            reads: 0,
        };
        // Start with the same number of experts in every layer.
        let nl = c.layers.len();
        let moves: Vec<(usize, Option<u32>)> = (0..nslots).map(|s| ((s % nl) * ne + s / nl, Some(s as u32))).collect();
        c.apply(vk, keep, &moves)?;
        c.swaps = 0;
        Ok(c)
    }

    /// Copy experts into slots (`Some`) and point the tables at their new place (`None`: host).
    pub(super) fn apply(&mut self, vk: &Gpu, keep: &[Buffer], moves: &[(usize, Option<u32>)]) -> Result<()> {
        let mut copies = Vec::new();
        let mut recs: Vec<(usize, usize, [u64; 6])> = Vec::new();
        for &(i, s) in moves {
            let (l, e) = (&self.layers[i / self.ne], i % self.ne);
            // Part addresses at the new place.
            let mut at = Vec::new();
            let mut o = 0usize;
            for &(off, len) in &l.parts[e] {
                match s {
                    Some(s) => {
                        o = o.next_multiple_of(256);
                        let dst = s as usize * self.slot_bytes + o;
                        copies.push((&keep[l.src], off, &self.slots, dst, len));
                        at.push(self.slots.addr + dst as u64);
                        o += len;
                    }
                    None => at.push(l.base + off as u64),
                }
            }
            for (t, mut r) in l.recs[e].into_iter().enumerate() {
                if self.hz {
                    (r[0], r[2]) = (at[2 * t], at[2 * t + 1]);
                } else {
                    r[0] = at[t];
                }
                recs.push((l.tabs[t], e, r));
            }
            self.slot[i] = s;
            self.swaps += s.is_some() as u64;
        }
        vk.copy_many(&copies)?;
        let rl = if self.hz { 6 } else { 1 };
        let writes: Vec<(&Buffer, usize, &[u8])> = recs.iter().map(|(b, e, r)| (&keep[*b], e * rl * 8, bytemuck::cast_slice(&r[..rl]))).collect();
        vk.write_many(&writes)
    }

    /// After a token: decay the scores, add the selections, swap the most used experts outside
    /// the slots for the least used inside (up to max_swaps, each by more than margin).
    pub(super) fn update(&mut self, vk: &Gpu, keep: &[Buffer]) -> Result<()> {
        let now: Vec<u32> = bytemuck::pod_collect_to_vec(&keep[self.counts].host().context("counters not mapped")?[..self.prev.len() * 4]);
        for (i, (&n, p)) in now.iter().zip(self.prev.iter_mut()).enumerate() {
            let u = n.wrapping_sub(*p);
            *p = n;
            self.score[i] = self.score[i] * self.decay + u as f32;
            self.reads += u as u64;
            if self.slot[i].is_some() {
                self.hits += u as u64;
            }
        }
        let sc = &self.score;
        let mut cand: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_none() && sc[i] > 0.0).collect();
        let mut vict: Vec<usize> = (0..sc.len()).filter(|&i| self.slot[i].is_some()).collect();
        let k = self.max_swaps.min(cand.len()).min(vict.len());
        if k == 0 {
            return Ok(());
        }
        cand.select_nth_unstable_by(k - 1, |a, b| sc[*b].total_cmp(&sc[*a]));
        cand.truncate(k);
        cand.sort_by(|a, b| sc[*b].total_cmp(&sc[*a]));
        vict.select_nth_unstable_by(k - 1, |a, b| sc[*a].total_cmp(&sc[*b]));
        vict.truncate(k);
        vict.sort_by(|a, b| sc[*a].total_cmp(&sc[*b]));
        let mut moves = Vec::new();
        for (&c, &v) in cand.iter().zip(&vict) {
            if sc[c] <= sc[v] + self.margin {
                break;
            }
            moves.extend([(v, None), (c, self.slot[v])]);
        }
        if moves.is_empty() {
            return Ok(());
        }
        self.apply(vk, keep, &moves)
    }
}
