//! Draft tokens for speculative decoding (`FastModel::verify`).

use anyhow::Result;

use crate::sampling::Choose;

/// Prompt lookup: the tokens that followed the most recent earlier occurrence of the
/// longest suffix of `hist` (from `max_n` down to `min_n` tokens), at most `k` of them.
pub fn prompt_lookup(hist: &[u32], k: usize, max_n: usize, min_n: usize) -> Vec<u32> {
    let len = hist.len();
    for n in (min_n.max(1)..=max_n).rev() {
        if len <= n {
            continue;
        }
        let pat = &hist[len - n..];
        // Start of an earlier match, latest first; it must leave at least one token after it.
        for st in (0..len - n).rev() {
            if &hist[st..st + n] == pat {
                let from = st + n;
                return hist[from..(from + k).min(len)].to_vec();
            }
        }
    }
    Vec::new()
}

/// Positions of each token, newest first. Only committed history is indexed.
/// Catch up lazily after a verify, a plain decoding interval or an external push.
#[derive(Default)]
struct PromptIndex {
    last: std::collections::HashMap<u32, usize>,
    prev: Vec<Option<std::num::NonZeroUsize>>,
}

impl PromptIndex {
    /// As in prompt_lookup, prefer the latest match on ties. Positions point
    /// just past the matching token, so zero is available as a sentinel.
    fn lookup(&mut self, hist: &[u32], k: usize, max_n: usize, min_n: usize) -> Vec<u32> {
        let len = hist.len();
        let min_n = min_n.max(1);
        if len <= min_n || max_n < min_n || k == 0 {
            return Vec::new();
        }
        for (i, &token) in hist.iter().enumerate().skip(self.prev.len()) {
            let older = self.last.insert(token, i + 1);
            self.prev.push(older.and_then(std::num::NonZeroUsize::new));
        }

        let mut candidate = self.prev[len - 1];
        let mut needed = min_n;
        let mut best = None;
        while let Some(pos) = candidate {
            let end = pos.get();
            if end < needed {
                break;
            }
            if hist[end - needed..end] == hist[len - needed..] {
                let mut n = needed;
                while n < max_n && n < end && hist[end - n - 1] == hist[len - n - 1] {
                    n += 1;
                }
                best = Some(end);
                if n == max_n || n == end {
                    break;
                }
                needed = n + 1;
            }
            candidate = self.prev[end - 1];
        }
        best.map_or_else(Vec::new, |end| hist[end..end.saturating_add(k).min(len)].to_vec())
    }
}

/// The tokens a verify of `ids` (the token to feed, then its drafts and padding) produced: `y`
/// are the greedy ones after each id, `choose` (None: greedy) picks from the logits `row(i)`
/// after id i instead. Goes on past a draft only if it is the token chosen, and stops when
/// `choose` has nothing to go on with.
#[cfg(any(feature = "cuda", feature = "gpu", test))]
pub(crate) fn accept(ids: &[u32], drafts: usize, y: &[u32], choose: Option<Choose>, row: impl Fn(usize) -> Result<Vec<f32>>) -> Result<Vec<u32>> {
    let drafts = drafts.min(ids.len() - 1);
    let mut out = Vec::with_capacity(drafts + 1);
    let Some(choose) = choose else {
        let n = ids[1..=drafts].iter().zip(y).take_while(|(d, t)| d == t).count();
        out.extend_from_slice(&y[..=n]);
        return Ok(out);
    };
    for i in 0..=drafts {
        match choose(&mut row(i)?) {
            Some(t) => out.push(t),
            // (The position after `ids[0]` is fed either way.)
            None if i == 0 => out.push(y[0]),
            None => break,
        }
        if ids.get(i + 1) != Some(&out[i]) {
            break;
        }
    }
    Ok(out)
}

/// Decoding with speculation: prompt-lookup drafts from the context, the model's MTP
/// head's (`mtp`) or a DFlash draft model's (`dflash`), checked by
/// `Runner::verify`, used only while they pay. Per verify it tracks the tokens gained and the
/// time against a plain step's (EMAs); when verifies produce fewer tokens per second than plain
/// steps, it decodes plainly for a while (backoff doubles up to `MAX_BACKOFF` steps) and retries.
/// Sampled output is the same as without speculation too: every token is drawn from the exact
/// logits, and a draft counts only if it is the token drawn.
pub struct SpecDecoder {
    /// Tokens per verify (`Runner::spec_tokens`).
    pub t: usize,
    /// Longest / shortest suffix n-gram matched.
    pub max_n: usize,
    pub min_n: usize,
    hist: Vec<u32>,
    index: PromptIndex,
    step_ms: Option<f64>,
    verify_ms: Option<f64>,
    gain: f64,
    skip: usize,
    backoff: usize,
    /// Verify calls and the tokens they produced.
    pub verifies: usize,
    pub verified: usize,
    /// Draft with the model's MTP head (`Runner::mtp_drafts`) instead of prompt lookup.
    pub mtp: bool,
    /// Draft with the DFlash draft model (`Runner::dflash_drafts`) instead of prompt lookup.
    pub dflash: bool,
    /// Draft with the Gemma 4 assistant (`Runner::assist_drafts`) instead of prompt lookup.
    pub assist: bool,
    pick: Pick,
    /// Accepted drafts the assistant promised for this verify.
    hoped: f64,
    /// The MTP draft after the last token and its probability (`Runner::mtp_first`).
    first: Option<(u32, f32)>,
    /// How often the first MTP draft was right of late (every step tells).
    right: f64,
    /// MTP drafts after an accepted one: accepted, and expected at the rate `right` (decaying).
    later: [f64; 2],
    /// Passes seen, by kind: the first of each is slower (buffers, tables) and not timed.
    warm: [bool; 3],
    /// AMAF_MTP_FIXED=1: always the longest MTP chain, with pauses (A/B tests).
    fixed: bool,
    /// AMAF_MTP_DUMP: a JSON line per MTP draft (p, whether right, the pass, tokens, ms).
    mtp_dump: Option<std::fs::File>,
    /// AMAF_DFLASH_DUMP: a JSON line per DFlash verify (pos, anchor, drafts, accepted), and
    /// one with the whole sequence when dropped (`tokens`).
    dump: Option<std::fs::File>,
    /// AMAF_SPEC_TIME: summed ms of drafting, verifies and plain steps, and the step count;
    /// printed when dropped.
    time: Option<[f64; 4]>,
}

/// How many of the assistant's drafts to check: the pass (plain step, 2-token verify, full verify)
/// with the best expected `tokens - rate * ms`, `rate` being the tokens per ms of late.
#[derive(Default)]
struct Pick {
    /// EMA of ms per pass, once measured.
    ms: [Option<f64>; 3],
    /// Recent tokens and ms (decaying sums).
    tokens: f64,
    spent: f64,
    /// Drafts accepted of late, and how many the draft model's probabilities promised.
    hits: f64,
    hoped: f64,
}

/// Cost of the passes in plain steps until measured (Gemma 4 E2B --hz, RTX 3050).
const PASS_COST: [f64; 3] = [1.0, 1.35, 1.9];

impl Pick {
    fn cost(&self, i: usize) -> f64 {
        self.ms[i].unwrap_or_else(|| {
            let known = (0..3).find_map(|j| self.ms[j].map(|m| m / PASS_COST[j]));
            known.unwrap_or(1.0) * PASS_COST[i]
        })
    }

    /// Accepted drafts per promised one: the assistant is too sure of itself on free text.
    fn trust(&self) -> f64 {
        ((self.hits + 5.0) / (self.hoped + 5.0)).min(1.0)
    }

    fn checked(&mut self, hits: usize, hoped: f64) {
        self.hits = self.hits * 0.95 + hits as f64;
        self.hoped = self.hoped * 0.95 + hoped;
    }

    /// The pass to run given its expected tokens each (0: not available).
    fn best(&self, tokens: [f64; 3]) -> usize {
        let rate = if self.spent > 0.0 { self.tokens / self.spent } else { 1.0 / self.cost(0) };
        let score = |i: usize| tokens[i] - rate * self.cost(i);
        (1..3).filter(|&i| tokens[i] > 0.0).fold(0, |b, i| if score(i) > score(b) { i } else { b })
    }

    fn ran(&mut self, i: usize, tokens: usize, ms: f64) {
        self.ms[i] = Some(self.ms[i].map_or(ms, |e| e + EMA * (ms - e)));
        self.tokens = self.tokens * 0.95 + tokens as f64;
        self.spent = self.spent * 0.95 + ms;
    }
}

const EMA: f64 = 0.15;
const MAX_BACKOFF: usize = 64;

impl SpecDecoder {
    /// `t` = `Runner::spec_tokens()` (0 or 1: plain decoding); `hist` = the prompt.
    pub fn new(t: usize, hist: &[u32]) -> Self {
        SpecDecoder {
            t,
            max_n: 3,
            min_n: 1,
            hist: hist.to_vec(),
            index: PromptIndex::default(),
            step_ms: None,
            verify_ms: None,
            gain: 2.0,
            skip: 0,
            backoff: 4,
            verifies: 0,
            verified: 0,
            mtp: false,
            dflash: false,
            assist: false,
            pick: Pick::default(),
            hoped: 0.0,
            first: None,
            right: 0.7,
            later: [0.0; 2],
            warm: [false; 3],
            fixed: std::env::var("AMAF_MTP_FIXED").is_ok_and(|v| v == "1"),
            mtp_dump: std::env::var_os("AMAF_MTP_DUMP").and_then(|p| std::fs::File::create(p).ok()),
            dump: std::env::var_os("AMAF_DFLASH_DUMP").and_then(|p| std::fs::File::create(p).ok()),
            time: std::env::var_os("AMAF_SPEC_TIME").map(|_| [0.0; 4]),
        }
    }

    /// Record tokens that entered the context outside `next` (e.g. the first sampled token).
    pub fn push(&mut self, t: u32) {
        self.hist.push(t);
    }

    /// The assistant's drafts worth checking, most likely tokens first drafted one at a time.
    fn assist(&mut self, r: &mut crate::runtime::Runner, prev: u32) -> Result<Vec<u32>> {
        let pair = r.has_pair_verify() && self.t > 2;
        let mut d = r.assist_drafts(prev, 0, 1)?;
        let Some(p) = d.first().map(|x| x.1 as f64) else { return Ok(Vec::new()) };
        let trust = self.pick.trust();
        let two = if pair { 1.0 + p * trust } else { 0.0 };
        // Would the full verify pay if the later drafts were sure?
        let mut pass = self.pick.best([1.0, two, 1.0 + p * trust * (self.t - 1) as f64]);
        if pass == 2 && self.t > 2 {
            d.extend(r.assist_drafts(prev, 1, self.t - 1)?);
            let mut q = 1.0;
            let sum: f64 = d
                .iter()
                .map(|x| {
                    q *= x.1 as f64;
                    q
                })
                .sum();
            pass = self.pick.best([1.0, two, 1.0 + sum * trust]);
            self.hoped = sum;
        }
        if pass == 1 || d.len() == 1 {
            self.hoped = p;
        }
        d.truncate([0, 1, self.t - 1][pass]);
        Ok(d.into_iter().map(|x| x.0).collect())
    }

    /// The MTP head's drafts worth checking: its first one is ready with its probability, the
    /// later ones cost a chain and are as good as they were of late.
    fn mtp(&mut self, r: &mut crate::runtime::Runner, prev: Option<u32>) -> Result<Vec<u32>> {
        self.first = r.mtp_first(prev)?;
        let Some((d, p)) = self.first else { return r.mtp_drafts_after(prev, self.t - 1) };
        let p = p as f64 * self.pick.trust();
        let q = (self.right * (self.later[0] + 5.0) / (self.later[1] + 5.0)).min(1.0);
        let more: f64 = (0..self.t as i32 - 1).map(|k| q.powi(k)).sum();
        let two = if r.has_pair_verify() && self.t > 2 { 1.0 + p } else { 0.0 };
        match self.pick.best([1.0, two, 1.0 + p * more]) {
            0 => Ok(Vec::new()),
            1 => Ok(vec![d]),
            _ => r.mtp_drafts_after(prev, self.t - 1),
        }
    }

    /// What pass `i` over `got` tokens says about the MTP drafts.
    fn mtp_ran(&mut self, i: usize, drafts: usize, got: &[u32], ms: f64) -> Result<()> {
        if let Some((d, p)) = self.first.take() {
            let hit = got[0] == d;
            self.pick.checked(usize::from(hit), p as f64);
            if hit && drafts > 1 {
                let ok = got.len() - 2;
                self.later[0] = self.later[0] * 0.95 + ok as f64;
                self.later[1] = self.later[1] * 0.95 + (ok + 1).min(drafts - 1) as f64 * self.right;
            }
            self.right += 0.05 * (f64::from(u8::from(hit)) - self.right);
            if let Some(f) = self.mtp_dump.as_mut() {
                use std::io::Write;
                writeln!(f, "{}", serde_json::json!({"p": p, "hit": hit, "pass": i, "got": got.len(), "ms": ms}))?;
            }
        }
        if std::mem::replace(&mut self.warm[i], true) {
            self.pick.ran(i, got.len(), ms);
        }
        Ok(())
    }

    /// The tokens after `prev` (already in the context via `push`): one, or more when drafts
    /// were confirmed.
    pub fn next(&mut self, r: &mut crate::runtime::Runner, prev: u32) -> Result<Vec<u32>> {
        self.next_with(r, prev, None)
    }

    /// `next` with the tokens picked by `choose` from the logits, in order, once each.
    pub fn next_with(&mut self, r: &mut crate::runtime::Runner, prev: u32, mut choose: Option<Choose>) -> Result<Vec<u32>> {
        let t0 = std::time::Instant::now();
        let drafts = if self.t <= 1 || self.skip > 0 {
            Vec::new()
        } else if self.dflash {
            let mut d = r.dflash_drafts(prev)?;
            d.truncate(self.t - 1);
            d
        } else if self.assist {
            self.assist(r, prev)?
        } else if self.mtp {
            // (Prompt lookup first when it matches was worse even on code edits: the head
            // attends to the prompt too.)
            let prev = choose.is_some().then_some(prev);
            if self.fixed {
                if self.mtp_dump.is_some() {
                    self.first = r.mtp_first(prev)?;
                }
                r.mtp_drafts_after(prev, self.t - 1)?
            } else {
                self.mtp(r, prev)?
            }
        } else {
            // Avoid building the index for short prompts and other drafters.
            if self.hist.len() < 1024 && self.max_n <= 3 {
                prompt_lookup(&self.hist, self.t - 1, self.max_n, self.min_n)
            } else {
                self.index.lookup(&self.hist, self.t - 1, self.max_n, self.min_n)
            }
        };
        let t_draft = t0.elapsed().as_secs_f64() * 1e3;
        let got = if drafts.is_empty() {
            let mut n = r.feed(&[prev])?;
            if let Some(choose) = choose.as_mut() {
                n = choose(&mut r.logits()?).unwrap_or(n);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(t) = self.time.as_mut() {
                t[2] += ms;
                t[3] += 1.0;
            }
            self.step_ms = Some(self.step_ms.map_or(ms, |e| e + EMA * (ms - e)));
            self.skip = self.skip.saturating_sub(1);
            if self.assist {
                self.pick.ran(0, 1, ms);
            } else if self.mtp && !self.fixed {
                self.mtp_ran(0, 0, &[n], ms)?;
            }
            vec![n]
        } else {
            let g = r.verify_with(prev, &drafts, choose)?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(t) = self.time.as_mut() {
                t[0] += t_draft;
                t[1] += ms - t_draft;
            }
            self.verify_ms = Some(self.verify_ms.map_or(ms, |e| e + EMA * (ms - e)));
            self.gain += EMA * (g.len() as f64 - self.gain);
            self.verifies += 1;
            self.verified += g.len();
            if let Some(f) = self.dump.as_mut().filter(|_| self.dflash) {
                use std::io::Write;
                let line = serde_json::json!({"pos": self.hist.len() - 1, "anchor": prev, "drafts": drafts, "accepted": g.len() - 1});
                writeln!(f, "{line}")?;
            }
            if self.assist {
                // `Pick` weighs every verify by itself: no pauses.
                self.hist.extend_from_slice(&g);
                self.pick.checked(g.len() - 1, self.hoped);
                self.pick.ran(if drafts.len() == 1 && r.has_pair_verify() { 1 } else { 2 }, g.len(), ms);
                return Ok(g);
            }
            if self.mtp && !self.fixed {
                self.hist.extend_from_slice(&g);
                self.mtp_ran(if drafts.len() == 1 && r.has_pair_verify() { 1 } else { 2 }, drafts.len(), &g, ms)?;
                return Ok(g);
            }
            if self.fixed && self.mtp_dump.is_some() {
                let pick = std::mem::take(&mut self.pick);
                self.mtp_ran(2, drafts.len(), &g, ms)?;
                self.pick = pick;
            }
            // Plain steps (assumed 1.4x cheaper until measured) would be faster: back off.
            let step = self.step_ms.unwrap_or(self.verify_ms.unwrap() / 1.4);
            if self.gain * step < self.verify_ms.unwrap() {
                self.skip = self.backoff;
                self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
                // After the pause, start just above break-even: one poor verify backs off again.
                self.gain = self.verify_ms.unwrap() / step + 0.1;
            } else {
                self.backoff = (self.backoff / 2).max(4);
            }
            g
        };
        self.hist.extend_from_slice(&got);
        Ok(got)
    }
}

impl Drop for SpecDecoder {
    /// AMAF_DFLASH_DUMP: a last line with the whole sequence (prompt and output).
    fn drop(&mut self) {
        if let Some(t) = self.time {
            let v = self.verifies.max(1) as f64;
            eprintln!(
                "spec time: {} verifies, draft {:.2} ms + verify {:.2} ms each; {} plain steps, {:.2} ms each",
                self.verifies,
                t[0] / v,
                t[1] / v,
                t[3],
                t[2] / t[3].max(1.0)
            );
        }
        if let Some(f) = self.dump.as_mut().filter(|_| self.dflash) {
            use std::io::Write;
            let _ = writeln!(f, "{}", serde_json::json!({ "tokens": self.hist }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PASS_COST, Pick, accept, prompt_lookup};

    #[test]
    fn accepts_the_drafts_that_are_chosen() {
        let ids = [1, 5, 6, 7];
        let run = |drafts, y: &[u32]| accept(&ids, drafts, y, None, |_| unreachable!()).unwrap();
        assert_eq!(run(3, &[5, 6, 7, 8]), [5, 6, 7, 8]);
        assert_eq!(run(3, &[5, 9, 7, 8]), [5, 9]);
        assert_eq!(run(1, &[5, 6, 7, 8]), [5, 6], "padding is not a draft");
        assert_eq!(run(0, &[5, 6, 7, 8]), [5]);
        // Chosen tokens decide, not the greedy ones; each row is asked for once.
        let pick = |picks: &[Option<u32>], drafts| {
            let mut n = 0;
            let mut choose = |l: &mut [f32]| {
                assert_eq!(l[0], n as f32);
                n += 1;
                picks[n - 1]
            };
            accept(&ids, drafts, &[2, 2, 2, 2], Some(&mut choose), |i| Ok(vec![i as f32])).unwrap()
        };
        assert_eq!(pick(&[Some(5), Some(6), Some(7), Some(3)], 3), [5, 6, 7, 3]);
        assert_eq!(pick(&[Some(5), Some(2)], 3), [5, 2]);
        assert_eq!(pick(&[Some(5), Some(6)], 1), [5, 6]);
        assert_eq!(pick(&[Some(5), None], 3), [5]);
        assert_eq!(pick(&[None], 3), [2]);
    }

    #[test]
    fn assistant_checks_only_likely_drafts() {
        let mut p = Pick::default();
        assert_eq!(p.best([1.0, 1.1, 1.12]), 0);
        assert_eq!(p.best([1.0, 1.9, 2.0]), 1);
        assert_eq!(p.best([1.0, 1.95, 3.7]), 2);
        // No 2-token pass.
        assert_eq!(p.best([1.0, 0.0, 2.5]), 2);
        // Costs not measured yet follow the measured one.
        p.ran(0, 1, 20.0);
        assert!((p.cost(2) - 20.0 * PASS_COST[2]).abs() < 1e-9);
        assert_eq!(p.best([1.0, 1.1, 1.12]), 0);
        // A verify that turns out slow is no longer worth it.
        p.ran(2, 1, 200.0);
        p.ran(0, 1, 20.0);
        for _ in 0..200 {
            p.ran(0, 1, 20.0);
        }
        assert_eq!(p.best([1.0, 0.0, 3.0]), 0);
        // Broken promises lower the trust, kept ones restore it.
        assert_eq!(p.trust(), 1.0);
        for _ in 0..50 {
            p.checked(1, 2.0);
        }
        assert!((0.5..0.65).contains(&p.trust()));
        for _ in 0..200 {
            p.checked(2, 2.0);
        }
        assert!(p.trust() > 0.99);
    }

    #[test]
    fn indexed_lookup_matches_scan_across_commits() {
        let mut index = super::PromptIndex::default();
        let mut hist = Vec::new();
        let mut seed = 42u32;
        for i in 0..256 {
            for _ in 0..i % 5 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                hist.push(if i < 40 { 7 } else { seed >> 29 });
            }
            for (max, min) in [(0, 0), (1, 1), (3, 1), (32, 2), (32, 0), (3, 4)] {
                for k in [0, 3, 15] {
                    assert_eq!(index.lookup(&hist, k, max, min), prompt_lookup(&hist, k, max, min));
                }
            }
        }
    }

    #[test]
    fn finds_latest_longest_match() {
        let h = [1, 2, 3, 9, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3];
        assert_eq!(prompt_lookup(&h, 3, 3, 1), vec![4, 5, 6]);
        assert_eq!(prompt_lookup(&h, 10, 3, 1), vec![4, 5, 6, 7, 1, 2, 3]);
        assert_eq!(prompt_lookup(&[5, 6, 7], 3, 3, 1), Vec::<u32>::new());
        // Falls back to shorter suffixes.
        assert_eq!(prompt_lookup(&[8, 4, 2, 9, 9, 4], 2, 3, 1), vec![2, 9]);
    }
}
