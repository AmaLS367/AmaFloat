//! Bit-split weights (`--bit-split`): an approximation of every weight in VRAM, what makes it
//! exact in page-locked host RAM. Two formats:
//!
//! - `SplitMode::Bits`: the sign, the exponent and the top `k` mantissa bits in VRAM
//!   (Huffman-coded, amafloat-core `bitsplit.rs`), the `7 - k` others in host RAM.
//! - `SplitMode::Grid`: a uniform grid with a step per row in VRAM (amafloat-core
//!   `gridsplit.rs`), corrections of a length that follows from the grid level in host RAM.
//!
//! - Draft: the weights in VRAM run as a decode megakernel of their own (`_bs<k>` / `_bg`
//!   builds) and guess the next tokens, from the exact KV cache.
//! - Check: the exact model runs over the guesses. Its op table is cut into chunks; for each one
//!   the host bits are copied to VRAM, joined with the bits there into BF16 (`bs_join`), and the
//!   BF16 verify build runs its ops, `SPEC_T` tokens per pass. Same kernels, same weights, same
//!   order of every sum as the BF16 model: bit-identical logits. It rewrites the KV rows of the
//!   draft; the rows after the first wrong guess are overwritten by the tokens fed next.
//!
//! Only tokens of a check leave this module. To everything else the model is the BF16 one
//! (`FastModel::hz` is false): its builds, grid, prefill chunks and op tables.
use super::*;
use crate::bitsplit::{BitSplit, SplitMode};
use crate::sampling::Choose;
use amafloat_core::{bitsplit as planes, gridsplit, hgemv2};

/// BF16 weights joined at a time (more if a matrix is larger).
const CHUNK: usize = 64 << 20;
/// First rows of the lm_head's parts: multiples keep the GEMV's lane rotation.
const HEAD_ROWS: usize = 128;
/// Rows of Gemma's per-layer table: a check of the most lanes.
pub(super) const PLE_ROWS: usize = crate::bitsplit::MAX_CHECK * SPEC_T;
/// Host RAM left free.
const HOST_RESERVE: usize = 1 << 30;
mod exact;
mod mat;
use exact::*;
pub(super) use exact::Checked;
use mat::*;
pub(super) use mat::{Part, PleFile, SplitMat, check_host_ram};

/// Counters for the run's report.
#[derive(Clone, Copy, Debug, Default)]
pub struct SplitStats {
    pub checks: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Drafts and checks together.
    pub ms: f64,
}

/// A decode megakernel over the bits in VRAM.
pub(super) struct Draft {
    pub func: CudaFunction,
    pub host: Vec<Op>,
    /// The table on each lane's caches.
    pub ops: Vec<CudaSlice<u8>>,
    pub grid: u32,
    pub smem: u32,
    pub bar: (CudaSlice<u64>, u64),
    pub cnts: CudaSlice<u32>,
    /// The lm_head's argmax partials.
    pub _argmax: (CudaSlice<f32>, CudaSlice<i32>, CudaSlice<u32>),
}

/// The parts of an engine that drafts and checks work on: `Split` serves `FastModel` and Dory 2.0.
pub(super) struct Live<'a> {
    pub s: Arc<CudaStream>,
    pub ctx: usize,
    pub hp: usize,
    pub vocab: usize,
    pub embed: &'a SplitMat,
    pub host_pos: &'a mut usize,
    /// The decode table's token, position and logits.
    pub tok: &'a mut CudaSlice<u32>,
    pub pos: &'a mut CudaSlice<i32>,
    pub logits: &'a CudaSlice<f32>,
    /// Gemma: its per-layer table, and the rows in use.
    pub ple: Option<(&'a PleFile, &'a mut Pinned)>,
}

pub(super) struct Split {
    pub opt: BitSplit,
    /// The truncated model's decode megakernel.
    draft: Draft,
    join: CudaFunction,
    embed: CudaFunction,
    embed_smem: u32,
    argmax: CudaFunction,
    exact: Option<Exact>,
    /// Input tokens of the current check, `draft + 1` per lane: the last token, then the guesses.
    toks: CudaSlice<u32>,
    /// Every lane's last check, and the live lane.
    seqs: Vec<Seq>,
    live: usize,
    /// Prefill: exact embedding rows of a chunk, their indices, and Gemma's per-layer rows.
    pf_rows: Option<(CudaSlice<u16>, CudaSlice<u32>, Option<Pinned>)>,
    pub stats: SplitStats,
}

/// The last check of a lane.
#[derive(Clone, Default)]
struct Seq {
    /// Its input tokens and the greedy token after each. Empty: forgotten.
    guess: Vec<u32>,
    out: Vec<u32>,
    /// Row of the check that the last token came from.
    row: usize,
    last: u32,
    /// The recurrent states are not those after `row`: `settle` before they are used.
    dirty: bool,
    /// Milliseconds of its draft and (its share of the) check, not in `stats` yet.
    ms: f64,
}

/// A lane to draft for: the token to go on with and its position, tokens wanted at most.
struct Want {
    lane: usize,
    p0: usize,
    last: u32,
    most: usize,
}

/// A lane's part of a check: its first `n` tokens in `Split::toks`, at positions `p0 ..`. `ids`:
/// the same tokens on the host, for Gemma's per-layer rows.
struct Run {
    lane: usize,
    p0: usize,
    n: usize,
    ids: Vec<u32>,
}


impl Split {
    /// `module`: the draft's build; `embed` as in `exact`.
    pub fn new(s: &Arc<CudaStream>, opt: BitSplit, draft: Draft, module: &Arc<CudaModule>, hp: usize) -> Result<Self> {
        let embed = module.load_function("bs_embed")?;
        // hz_row: the row, its stream words, the Huffman table.
        let embed_smem = (hp * 2 + 32 * 4 * ((4 * hp / 8).div_ceil(32) * 2 + 5) + opt.mode.lut_bytes()) as u32;
        embed.set_attribute(cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, embed_smem as i32)?;
        Ok(Self {
            opt,
            draft,
            join: module.load_function("bs_join")?,
            embed,
            embed_smem,
            argmax: module.load_function("bs_argmax")?,
            exact: None,
            toks: s.alloc_zeros(opt.draft + 1)?,
            seqs: vec![Seq::default()],
            live: 0,
            pf_rows: None,
            stats: SplitStats::default(),
        })
    }

    /// Set up the check, and the drafts on every lane of `m`.
    pub fn set_exact(&mut self, s: &Arc<CudaStream>, m: Checked) -> Result<()> {
        let n = m.states.len();
        self.toks = s.alloc_zeros(n * (self.opt.draft + 1))?;
        self.seqs = vec![Seq::default(); n];
        let table = |l: usize| {
            let mut ops = self.draft.host.clone();
            m.lanes.iter().for_each(|c| c.repoint(&mut ops, l));
            Ok(s.clone_htod(lanes::op_bytes(&ops))?)
        };
        self.draft.ops = (0..n).map(table).collect::<Result<_>>()?;
        self.exact = Some(Exact::new(s, m, (self.opt.draft + 1) / SPEC_T)?);
        self.prime(s)
    }

    /// Take the check down, for one over more lanes (`set_exact`) with the same verify build.
    pub fn take_spec(&mut self, s: &Arc<CudaStream>) -> Result<Spec> {
        let e = self.exact.take().context("bit split: no check")?;
        e.copy.synchronize()?;
        s.synchronize()?;
        Ok(e.spec)
    }

    /// VRAM a check needs for each lane.
    pub fn lane_bytes(&self) -> usize {
        self.exact.as_ref().map_or(0, |e| (e.region.len() + e.rows.len() * 2) / e.replay.len())
    }

    /// Make `lane` the one that everything but `batch` works on.
    pub fn select(&mut self, lane: usize) {
        self.live = lane;
    }

    /// Bring the recurrent states to the position.
    pub fn settle(&mut self, l: &Live) -> Result<()> {
        self.settle_lane(&l.s, self.live)
    }

    fn settle_lane(&mut self, s: &Arc<CudaStream>, lane: usize) -> Result<()> {
        let q = &mut self.seqs[lane];
        if !std::mem::take(&mut q.dirty) {
            return Ok(());
        }
        self.exact.as_ref().unwrap().replay[lane].go(s, q.row + 1)
    }

    /// Before tokens are fed on their own: the states at the position, the last check forgotten.
    pub fn leave(&mut self, l: &Live) -> Result<()> {
        self.settle(l)?;
        self.clear();
        Ok(())
    }

    /// Forget the last check. The recurrent states are the caller's (`leave` else).
    pub fn clear(&mut self) {
        let q = &mut self.seqs[self.live];
        q.guess.clear();
        q.dirty = false;
    }

    /// Start the copies of the next check's first chunks.
    fn prime(&mut self, s: &Arc<CudaStream>) -> Result<()> {
        let e = self.exact.as_mut().unwrap();
        // Checks enqueued before read the buffers.
        e.copy.join(s)?;
        for c in 0..e.chunks.len().min(2) {
            let ev = copy_low(&e.copy, &e.chunks[c].parts, &mut e.low[c])?;
            e.primed.push(ev);
        }
        Ok(())
    }

    /// Run the exact model over the tokens `toks` holds for `runs` (one per lane): KV rows,
    /// logits, and the greedy tokens in `Exact::out`. Enqueued, not waited for.
    fn check(&mut self, l: &mut Live, runs: &[Run]) -> Result<()> {
        let (s, ctx) = (l.s.clone(), l.ctx);
        let e = self.exact.as_mut().unwrap();
        let (t, own) = (e.spec.t, e.own());
        if let Some((file, table)) = l.ple.as_mut() {
            s.synchronize()?;
            runs.iter().try_for_each(|r| file.fill(&r.ids, r.lane * own, PLE_ROWS, table))?;
        }
        let mut on = vec![0; e.replay.len()];
        for r in runs {
            let g = r.n.div_ceil(t);
            ensure!(r.n > 0 && g <= e.groups && r.p0 + r.n <= ctx, "bit split: {} tokens at {}", r.n, r.p0);
            on[r.lane] = g;
            // Inputs past the last token only fill the pass. At the end of the cache they reuse the
            // last position, whose own token is done with it by then.
            let pos: Vec<i32> = (0..g * t).map(|i| (r.p0 + i).min(ctx - 1) as i32).collect();
            let at = r.lane * own;
            s.memcpy_htod(&pos, &mut e.pos.slice_mut(at..at + g * t))?;
            let (toks, rows) = (self.toks.device_ptr(&s).0 + 4 * at as u64, e.rows.device_ptr(&s).0 + (2 * at * l.hp) as u64);
            embed_rows(&s, (&self.embed, self.embed_smem), l.embed, l.hp, toks, g * t, rows)?;
        }
        e.table(&s, &on)?;
        let mut done: [Option<CudaEvent>; 2] = [None, None];
        let primed = std::mem::take(&mut e.primed);
        // AMAF_SPLIT_PROF=2: every part on its own, one after another (copies, joins, passes).
        let alone = std::env::var("AMAF_SPLIT_PROF").is_ok_and(|v| v == "2");
        let mut took = [0.0f64; 3];
        let mut lap = |i: usize, e: &CudaStream, t: &mut std::time::Instant| -> Result<()> {
            if alone {
                e.synchronize()?;
                took[i] += t.elapsed().as_secs_f64() * 1e3;
                *t = std::time::Instant::now();
            }
            Ok(())
        };
        if alone {
            s.synchronize()?;
            e.copy.synchronize()?;
        }
        for (c, chunk) in e.chunks.iter().enumerate() {
            let b = c % 2;
            let mut t = std::time::Instant::now();
            if let Some(copied) = primed.get(c).filter(|_| !alone) {
                s.wait(copied)?;
            } else {
                match &done[b] {
                    Some(ev) => e.copy.wait(ev)?,
                    // Not primed (a prefill used the buffers): wait for the work before this check.
                    None => e.copy.join(&s)?,
                }
                s.wait(&copy_low(&e.copy, &chunk.parts, &mut e.low[b])?)?;
            }
            lap(0, &e.copy, &mut t)?;
            for p in &chunk.parts {
                join(&s, &self.join, p, e.low[b].device_ptr(&s).0 + p.low_at as u64, e.w.device_ptr(&s).0 + p.w_at as u64)?;
            }
            lap(1, &s, &mut t)?;
            done[b] = Some(s.record_event(None)?);
            let ph = &e.tables[&on][c];
            launch_table(&s, &e.spec.func, (&ph.ops, ph.len), (e.spec.grid, e.spec.smem), (&mut e.bar.0, &mut e.bar.1), &mut e.cnts)?;
            lap(2, &s, &mut t)?;
        }
        if alone {
            let mib: usize = e.chunks.iter().flat_map(|c| &c.parts).map(|p| p.low_len).sum::<usize>() >> 20;
            eprintln!("bit split: copies {:.2} ms ({mib} MiB), joins {:.2} ms, passes {:.2} ms", took[0], took[1], took[2]);
        }
        for r in runs {
            let at = r.lane * own;
            let (logits, out) = (e.region.device_ptr(&s).0 + (at * e.spec.ts + e.spec.logits) as u64, e.out.device_ptr(&s).0 + 4 * at as u64);
            let (stride, nv) = (e.spec.ts as i64, l.vocab as i32);
            let cfg = LaunchConfig { grid_dim: (r.n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            // SAFETY: bs_argmax(logits, stride, n, out) over n rows of the region.
            unsafe { s.launch_builder(&self.argmax).arg(&logits).arg(&stride).arg(&nv).arg(&out).launch(cfg)? };
        }
        self.prime(&s)
    }

    /// Draft for the lanes `wants`, one after the other, and check them all at once: the host bits
    /// are read once. Refills their `guess` and `out`. `choose` picks the drafts (one lane).
    fn round(&mut self, l: &mut Live, wants: &[Want], mut choose: Option<Choose>) -> Result<()> {
        let s = l.s.clone();
        for w in wants {
            ensure!(w.p0 < l.ctx, "context limit {} reached", l.ctx);
            let q = &mut self.seqs[w.lane];
            if q.guess.len() > 1 {
                // The previous check is used up: its rows reached are the drafts accepted.
                self.stats.checks += 1;
                self.stats.drafted += q.guess.len() - 1;
                self.stats.accepted += q.row;
                self.stats.ms += q.ms;
            }
            q.guess.clear();
            self.settle_lane(&s, w.lane)?;
            self.exact.as_ref().unwrap().replay[w.lane].hold(&s)?;
        }
        let t0 = std::time::Instant::now();
        let runs = wants.iter().map(|w| self.guesses(l, w, choose.as_mut())).collect::<Result<Vec<_>>>()?;
        let timing = std::env::var_os("AMAF_SPLIT_PROF").is_some();
        if timing {
            s.synchronize()?; // else the draft is only enqueued here
        }
        let t1 = std::time::Instant::now();
        self.check(l, &runs)?;
        let (out, toks) = (s.clone_dtoh(&self.exact.as_ref().unwrap().out)?, s.clone_dtoh(&self.toks)?);
        let ms = t0.elapsed().as_secs_f64() * 1e3 / runs.len() as f64;
        for r in &runs {
            let at = r.lane * (self.opt.draft + 1);
            let q = &mut self.seqs[r.lane];
            (q.out, q.guess) = (out[at..at + r.n].to_vec(), toks[at..at + r.n].to_vec());
            (q.row, q.dirty, q.ms) = (0, true, ms);
        }
        if timing {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            let n: usize = runs.iter().map(|r| r.n - 1).sum();
            eprintln!("bit split: {n} drafts of {} lanes {:.2} ms, check {:.2} ms", runs.len(), ms(t1 - t0), ms(t1.elapsed()));
        }
        Ok(())
    }

    /// The drafts of a lane, into `toks`; its recurrent states end up where they were.
    fn guesses(&mut self, l: &mut Live, w: &Want, mut choose: Option<&mut Choose>) -> Result<Run> {
        let (s, at) = (l.s.clone(), w.lane * (self.opt.draft + 1));
        let mut n = (self.opt.draft + 1).min(l.ctx - w.p0).min(w.most.max(1));
        s.memcpy_htod(&[w.last], l.tok)?;
        s.memcpy_htod(&[w.p0 as i32], l.pos)?;
        s.memcpy_dtod(&*l.tok, &mut self.toks.slice_mut(at..at + 1))?;
        let mut ids = vec![w.last];
        for i in 1..n {
            if let Some((file, table)) = l.ple.as_mut() {
                // The draft looks its token up in the first row.
                s.synchronize()?;
                file.fill(&ids[i - 1..], 0, PLE_ROWS, table)?;
            }
            let d = &mut self.draft;
            launch_table(&s, &d.func, (&d.ops[w.lane], d.host.len() as i32), (d.grid, d.smem), (&mut d.bar.0, &mut d.bar.1), &mut d.cnts)?;
            if let Some(choose) = choose.as_mut() {
                // The draft's logits, read the way the caller will read the exact ones.
                let Some(t) = choose(&mut s.clone_dtoh(l.logits)?) else {
                    n = i;
                    break;
                };
                s.memcpy_htod(&[t], l.tok)?;
            }
            s.memcpy_dtod(&*l.tok, &mut self.toks.slice_mut(at + i..at + i + 1))?;
            if l.ple.is_some() {
                ids.push(s.clone_dtoh(&*l.tok)?[0]);
            }
        }
        // The draft changed the recurrent states, even one that stopped at once.
        self.exact.as_ref().unwrap().replay[w.lane].go(&s, 0)?;
        Ok(Run { lane: w.lane, p0: w.p0, n, ids })
    }

    /// An engine's `step`: `Some` is a token fed on its own, `None` the greedy one.
    pub fn step(&mut self, l: &mut Live, token: Option<u32>) -> Result<u32> {
        match token {
            Some(t) => {
                self.leave(l)?;
                self.advance(l, t, 1, None)
            }
            None => self.advance(l, self.seqs[self.live].last, usize::MAX, None),
        }
    }

    /// Feed `t`, chosen from the last logits in any way; returns the greedy next token. A row of
    /// the last check stands for it when the draft guessed `t`: that row saw exactly the tokens
    /// fed so far. Else it drafts and checks again from `t`. (`Runner::advance`: afterwards
    /// `logits` are the exact model's after `t`.)
    pub fn advance(&mut self, l: &mut Live, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        ensure!(*l.host_pos < l.ctx, "context limit {} reached", l.ctx);
        if !self.take(self.live, t) {
            let w = Want { lane: self.live, p0: *l.host_pos, last: t, most };
            self.round(l, &[w], choose)?;
        }
        *l.host_pos += 1;
        Ok(self.taken(self.live))
    }

    /// Does the last check of `lane` hold what follows its next token `t`?
    pub fn covers(&self, lane: usize, t: u32) -> bool {
        let q = &self.seqs[lane];
        q.guess.get(q.row + 1) == Some(&t)
    }

    /// Go on to the row of `t` where the last check of `lane` `covers` it.
    fn take(&mut self, lane: usize, t: u32) -> bool {
        let ok = self.covers(lane, t);
        let q = &mut self.seqs[lane];
        q.row += ok as usize;
        q.dirty |= ok;
        ok
    }

    /// The greedy token after the row `lane` is at.
    fn taken(&mut self, lane: usize) -> u32 {
        let q = &mut self.seqs[lane];
        q.last = q.out[q.row];
        q.last
    }

    /// `advance` of several lanes (lane, token, position); those whose last check does not cover
    /// their token share the next one. The positions are the caller's.
    pub fn batch(&mut self, l: &mut Live, feeds: &[(usize, u32, usize)]) -> Result<Vec<u32>> {
        ensure!(feeds.iter().all(|f| f.2 < l.ctx), "context limit {} reached", l.ctx);
        let mut wants = Vec::new();
        for &(lane, last, p0) in feeds {
            if !self.take(lane, last) {
                wants.push(Want { lane, p0, last, most: usize::MAX });
            }
        }
        if !wants.is_empty() {
            self.round(l, &wants, None)?;
        }
        Ok(feeds.iter().map(|f| self.taken(f.0)).collect())
    }

    /// Prompt tokens without batched prefill, through the exact pass.
    pub fn feed(&mut self, l: &mut Live, ids: &[u32]) -> Result<u32> {
        self.leave(l)?;
        let (head, last) = ids.split_at(ids.len() - 1);
        let (lane, own) = (self.live, self.opt.draft + 1);
        for c in head.chunks(own) {
            l.s.memcpy_htod(c, &mut self.toks.slice_mut(lane * own..lane * own + c.len()))?;
            self.exact.as_ref().unwrap().replay[lane].hold(&l.s)?;
            self.check(l, &[Run { lane, p0: *l.host_pos, n: c.len(), ids: c.to_vec() }])?;
            self.exact.as_ref().unwrap().replay[lane].go(&l.s, c.len())?;
            *l.host_pos += c.len();
        }
        self.step(l, Some(last[0]))
    }

    /// The exact logits of the last token returned.
    pub fn logits(&self, s: &Arc<CudaStream>, vocab: usize) -> Result<Vec<f32>> {
        self.lane_logits(s, vocab, self.live)
    }

    /// The same of any lane.
    pub fn lane_logits(&self, s: &Arc<CudaStream>, vocab: usize, lane: usize) -> Result<Vec<f32>> {
        let e = self.exact.as_ref().unwrap();
        let at = (lane * e.own() + self.seqs[lane].row) * e.spec.ts + e.spec.logits;
        let b = s.clone_dtoh(&e.region.slice(at..at + 4 * vocab))?;
        Ok(b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect())
    }

    /// Prefill: point the embedding lookups of a chunk's tables (one per token) at exact rows
    /// (`pf_embed`).
    pub fn pf_tables<'a>(&mut self, s: &Arc<CudaStream>, hp: usize, tables: impl ExactSizeIterator<Item = &'a mut [Op]>, ple: Option<&PleFile>) -> Result<()> {
        let n = tables.len();
        let rows = s.alloc_zeros::<u16>(n * hp)?;
        let iota = s.clone_htod(&(0..n as u32).collect::<Vec<_>>())?;
        let ple = ple.map(|f| f.rows(n)).transpose()?;
        for (i, tb) in tables.enumerate() {
            let (rows, id) = (rows.device_ptr(s).0, iota.device_ptr(s).0 + 4 * i as u64);
            for o in tb {
                match (o.ty, &ple) {
                    (OP_GEMV, _) if o.in_mode == IN_EMBED => (o.x, o.p[0]) = (rows, id),
                    (dory::OP_EMBED, _) => (o.w, o.p[0]) = (rows, id),
                    (OP_PLE, Some(b)) => (o.p[0], o.p[1]) = (b.dev, id),
                    _ => {}
                }
            }
        }
        self.pf_rows = Some((rows, iota, ple));
        Ok(())
    }

    /// Prefill: the exact embedding rows of a chunk's `n` tokens.
    pub fn pf_embed(&self, s: &Arc<CudaStream>, embed: &SplitMat, hp: usize, toks: u64, n: usize) -> Result<()> {
        let rows = self.pf_rows.as_ref().unwrap().0.device_ptr(s).0;
        embed_rows(s, (&self.embed, self.embed_smem), embed, hp, toks, n, rows)
    }

    /// `pf_embed` of ids on the host.
    pub fn pf_embed_ids(&self, s: &Arc<CudaStream>, embed: &SplitMat, hp: usize, ids: &[u32]) -> Result<()> {
        let toks = s.clone_htod(ids)?;
        self.pf_embed(s, embed, hp, toks.device_ptr(s).0, ids.len())?;
        // `toks` is freed after the launch that reads it.
        s.synchronize()?;
        Ok(())
    }

    /// VRAM of the scratch, staging and activation buffers of the exact pass.
    pub fn buffer_bytes(&self) -> usize {
        self.exact.as_ref().map_or(0, |e| {
            let kept = e.replay.iter().flat_map(|r| r.base.iter().map(|b| &b.0));
            let states: usize = kept.chain(&e._rings).chain(e.spec.snaps.iter().map(|s| &s.1)).map(|b| b.len() * 4).sum();
            e.w.len() * 2 + e.low.iter().map(|l| l.len()).sum::<usize>() + e.region.len() + states
        })
    }
}

impl FastModel {
    /// After `enable_mega` (the BF16 build): the draft's megakernel and the exact pass.
    pub(super) fn split_setup(&mut self, opt: BitSplit) -> Result<()> {
        // AMAF_DRAFT_PTX: an alternative build of the draft's megakernel (A/B tests).
        let alt = std::env::var("AMAF_DRAFT_PTX").ok().map(std::fs::read_to_string).transpose()?;
        let (m, module) = self.build_mega(Some(opt.mode), alt.as_deref())?;
        let s = self.stream.clone();
        let draft = Draft {
            func: m.func,
            host: m.host.0,
            ops: Vec::new(),
            grid: m.grid,
            smem: m.smem,
            bar: (m.bar, 0),
            cnts: m.cnts,
            _argmax: (m._pv, m._pi, m._done),
        };
        self.split_bits = Some(Box::new(Split::new(&s, opt, draft, &module, self.d.hp)?));
        let spec = self.spec_build(SPEC_T)?;
        self.split_exact(spec, None)
    }

    /// The exact pass over the lanes `caches` (None: one).
    fn split_exact(&mut self, spec: Spec, caches: Option<Arc<lanes::Addrs>>) -> Result<()> {
        let s = self.stream.clone();
        let own: Vec<(u64, usize)> = self.state_views().iter().map(|v| (v.device_ptr(&s).0, v.len())).collect();
        let states = caches.as_ref().map_or_else(|| vec![own], |c| c.states());
        let mut sp = self.split_bits.take().context("not a --bit-split model")?;
        let pf = &self.mega.as_ref().unwrap().pf;
        let launches = |o: &Op| match (o.ty, &pf.3, &pf.6) {
            (OP_DELTA, Some((f, ring)), _) => {
                vec![(f.clone(), (o.i0 * 4) as u32, 256), (ring.clone(), (((2 * o.i1 + o.i0) * 128) as u32).div_ceil(256), 256)]
            }
            (OP_CONV, _, Some(f)) => vec![(f.clone(), (o.i0 as u32).div_ceil(128), 128)],
            _ => Vec::new(),
        };
        let embed = self.embed.as_ref().unwrap().ptr(&s);
        let m = Checked { spec, mats: self.split_mats(), embed, hp: self.d.hp, states, launches: &launches, lanes: caches };
        let r = sp.set_exact(&s, m);
        self.split_bits = Some(sp);
        r
    }

    /// Check several lanes at once.
    pub(super) fn split_lanes(&mut self, caches: Arc<lanes::Addrs>) -> Result<()> {
        let s = self.stream.clone();
        let spec = self.split_bits.as_mut().context("not a --bit-split model")?.take_spec(&s)?;
        self.split_exact(spec, Some(caches))
    }

    fn split_mats(&self) -> HashMap<u64, &SplitMat> {
        let s = &self.stream;
        let mut v: Vec<&Mat> = self.embed.iter().chain(&self.lm_head).collect();
        for l in &self.layers {
            let (a, b, _) = l.mixer.mats();
            v.extend([a, b, &l.w_gate_up, &l.w_down]);
            v.extend(l.ple.iter().flat_map(|p| [&p.gate, &p.proj]));
        }
        v.extend(self.gemma.iter().filter_map(|g| g.proj.as_ref()));
        v.into_iter().filter_map(|m| if let Mat::Split(x) = m.inner() { Some((m.ptr(s), &**x)) } else { None }).collect()
    }

    /// The bit-split state and what it works on.
    pub(super) fn split_live(&mut self) -> (&mut Split, Live<'_>) {
        let Mat::Split(embed) = self.embed.as_ref().unwrap().inner() else { unreachable!() };
        let live = Live {
            s: self.stream.clone(),
            ctx: self.d.ctx,
            hp: self.d.hp,
            vocab: self.d.vocab,
            embed,
            host_pos: &mut self.host_pos,
            tok: &mut self.tok,
            pos: &mut self.pos,
            logits: &self.logits,
            ple: self.gemma.as_mut().and_then(|g| Some((g.ple_file.as_ref()?, g.table.as_mut()?))),
        };
        (self.split_bits.as_mut().unwrap(), live)
    }

    /// Bring the recurrent states to the position.
    pub(super) fn split_settle(&mut self) -> Result<()> {
        if self.split_bits.is_none() {
            return Ok(());
        }
        let (sp, l) = self.split_live();
        sp.settle(&l)
    }

    /// Before tokens are fed on their own: the states at the position, the last check forgotten.
    pub(super) fn split_leave(&mut self) -> Result<()> {
        self.split_settle()?;
        self.split_clear();
        Ok(())
    }

    /// Forget the last check. The recurrent states are the caller's (`split_leave` else).
    pub(super) fn split_clear(&mut self) {
        if let Some(sp) = self.split_bits.as_mut() {
            sp.clear();
        }
    }

    /// `step` with bit-split weights: `Some` is a token fed on its own, `None` the greedy one.
    pub(super) fn split_step(&mut self, token: Option<u32>) -> Result<u32> {
        let (sp, mut l) = self.split_live();
        sp.step(&mut l, token)
    }

    /// `Runner::advance`.
    pub fn split_advance(&mut self, t: u32, most: usize, choose: Option<Choose>) -> Result<u32> {
        let (sp, mut l) = self.split_live();
        sp.advance(&mut l, t, most, choose)
    }

    pub fn is_split(&self) -> bool {
        self.split_bits.is_some()
    }

    /// Prompt tokens without batched prefill, through the exact pass.
    pub(super) fn split_feed(&mut self, ids: &[u32]) -> Result<u32> {
        let (sp, mut l) = self.split_live();
        sp.feed(&mut l, ids)
    }

    /// The exact logits of the last token returned.
    pub(super) fn split_logits(&self) -> Result<Vec<f32>> {
        self.split_bits.as_ref().unwrap().logits(&self.stream, self.d.vocab)
    }

    /// Prefill: point a chunk's embedding lookups at exact rows (`split_pf_embed`).
    pub(super) fn split_pf_tables(&mut self, tables: &mut [Vec<Op>]) -> Result<()> {
        let ple = self.gemma.as_ref().and_then(|g| g.ple_file.as_ref());
        self.split_bits.as_mut().unwrap().pf_tables(&self.stream, self.d.hp, tables.iter_mut().map(|t| &mut t[..]), ple)
    }

    /// Prefill: the exact embedding rows (and Gemma's per-layer rows) of the chunk's tokens.
    pub(super) fn split_pf_embed(&mut self, toks: u64, ids: &[u32]) -> Result<()> {
        if let Some(f) = self.gemma.as_ref().and_then(|g| g.ple_file.as_ref()) {
            self.stream.synchronize()?;
            let cap = self.prefill.as_ref().unwrap().t;
            f.fill(ids, 0, cap, self.split_bits.as_mut().unwrap().pf_rows.as_mut().unwrap().2.as_mut().unwrap())?;
        }
        let Mat::Split(embed) = self.embed.as_ref().unwrap().inner() else { unreachable!() };
        self.split_bits.as_ref().unwrap().pf_embed(&self.stream, embed, self.d.hp, toks, ids.len())
    }

    pub fn split_stats(&self) -> Option<SplitStats> {
        self.split_bits.as_ref().map(|s| s.stats)
    }

    /// Page-locked host RAM of the weights.
    pub fn split_host_bytes(&self) -> usize {
        self.split_mats().values().map(|m| m.host_bytes()).sum()
    }

    /// VRAM of the scratch, staging and activation buffers of the exact pass.
    pub fn split_buffer_bytes(&self) -> usize {
        self.split_bits.as_ref().map_or(0, |s| s.buffer_bytes())
    }
}

impl Split {
    /// Prefill: matrix `p` in BF16, in the scratch buffer.
    pub fn dequant(&mut self, s: &Arc<CudaStream>, p: &Part) -> Result<u64> {
        let e = self.exact.as_mut().unwrap();
        // The buffer holds the next check's bits: overwritten here, copied again there.
        e.primed.clear();
        s.join(&e.copy)?;
        copy_low(s, std::slice::from_ref(p), &mut e.low[0])?;
        let w = e.w.device_ptr(s).0;
        join(s, &self.join, p, e.low[0].device_ptr(s).0, w)?;
        Ok(w)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels give back every weight from its VRAM and host bits: all BF16 patterns, in
    /// both slice orders and cut at rows inside a slice.
    #[test]
    fn joined_on_the_gpu() -> Result<()> {
        let Ok(ctx) = CudaContext::new(0) else {
            eprintln!("no CUDA device: skipped");
            return Ok(());
        };
        let s = ctx.default_stream();
        let (n, k) = (512, 512);
        let v: Vec<u16> = (0..(n * k) as u32).map(|i| (i.wrapping_mul(40_503) >> 2) as u16 ^ (i >> 16) as u16).collect();
        let seen: std::collections::HashSet<u16> = v.iter().copied().collect();
        assert_eq!(seen.len(), 1 << 16, "every pattern");
        let even: Vec<u16> = (0..n * k).map(|i| ((0.01 * ((i as f32 * 0.7311).sin() + (i as f32 * 0.0137).cos().powi(5))).to_bits() >> 16) as u16).collect();
        for mode in
            [SplitMode::Bits(3), SplitMode::Bits(4), SplitMode::GRID, SplitMode::GRID_SMALL, SplitMode::Grid { step: 0.5 }, SplitMode::Grid { step: 0.02 }]
        {
            let f = load_ptx(&ctx, mega_ptx(&format!("mega_hz2{}", mode.build())).unwrap())?.load_function("bs_join")?;
            for (rows, nw, split) in [(true, 8, 0), (false, 8, 0), (false, 32, 1), (false, 256, 1)] {
                let lay = MatLayout { hz: false, hz2: false, compact: false, nw, gps: 4, split, host: None, bits: Some(mode) };
                // Random patterns, and rows of like magnitudes (few exceptions in a grid).
                for v in [&v, &even] {
                    let m = SplitMat::new(&s, v.clone(), k, rows, lay, mode)?;
                    let cuts = if m.hz.split { vec![(0, n)] } else { vec![(0, n), (0, 128), (128, 384), (384, 512)] };
                    for (r0, r1) in cuts {
                        let p = m.part(&s, r0, r1);
                        let mut low = s.alloc_zeros::<u8>(p.low_len)?;
                        let w = s.alloc_zeros::<u16>((r1 - r0) * k)?;
                        copy_low(&s, &[p], &mut low)?;
                        join(&s, &f, &p, low.device_ptr(&s).0, w.device_ptr(&s).0)?;
                        assert!(s.clone_dtoh(&w)? == v[r0 * k..r1 * k], "{mode} rows {rows} split {} [{r0}, {r1})", m.hz.split);
                    }
                }
            }
        }
        Ok(())
    }
}
