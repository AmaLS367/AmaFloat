//! Draft tokens for speculative decoding (`FastModel::verify`).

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

/// Greedy decoding with speculation: prompt-lookup drafts from the context, the model's MTP
/// head's (`mtp`) or a DFlash draft model's (`dflash`), checked by
/// `Runner::verify`, used only while they pay. Per verify it tracks the tokens gained and the
/// time against a plain step's (EMAs); when verifies produce fewer tokens per second than plain
/// steps, it decodes plainly for a while (backoff doubles up to `MAX_BACKOFF` steps) and retries.
pub struct SpecDecoder {
    /// Tokens per verify (`Runner::spec_tokens`).
    pub t: usize,
    /// Longest / shortest suffix n-gram matched.
    pub max_n: usize,
    pub min_n: usize,
    hist: Vec<u32>,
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
    /// AMAF_DFLASH_DUMP: a JSON line per DFlash verify (pos, anchor, drafts, accepted), and
    /// one with the whole sequence when dropped (`tokens`).
    dump: Option<std::fs::File>,
    /// AMAF_SPEC_TIME: summed ms of drafting, verifies and plain steps, and the step count;
    /// printed when dropped.
    time: Option<[f64; 4]>,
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
            step_ms: None,
            verify_ms: None,
            gain: 2.0,
            skip: 0,
            backoff: 4,
            verifies: 0,
            verified: 0,
            mtp: false,
            dflash: false,
            dump: std::env::var_os("AMAF_DFLASH_DUMP").and_then(|p| std::fs::File::create(p).ok()),
            time: std::env::var_os("AMAF_SPEC_TIME").map(|_| [0.0; 4]),
        }
    }

    /// Record tokens that entered the context outside `next` (e.g. the first sampled token).
    pub fn push(&mut self, t: u32) {
        self.hist.push(t);
    }

    /// The tokens after `prev` (already in the context via `push`): one, or more when drafts
    /// were confirmed.
    pub fn next(&mut self, r: &mut crate::runtime::Runner, prev: u32) -> anyhow::Result<Vec<u32>> {
        let t0 = std::time::Instant::now();
        let drafts = if self.t <= 1 || self.skip > 0 {
            Vec::new()
        } else if self.dflash {
            let mut d = r.dflash_drafts(prev)?;
            d.truncate(self.t - 1);
            d
        } else if self.mtp {
            // (Prompt lookup first when it matches was worse even on code edits: the head
            // attends to the prompt too.)
            r.mtp_drafts(self.t - 1)?
        } else {
            prompt_lookup(&self.hist, self.t - 1, self.max_n, self.min_n)
        };
        let t_draft = t0.elapsed().as_secs_f64() * 1e3;
        let got = if drafts.is_empty() {
            let n = r.feed(&[prev])?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(t) = self.time.as_mut() {
                t[2] += ms;
                t[3] += 1.0;
            }
            self.step_ms = Some(self.step_ms.map_or(ms, |e| e + EMA * (ms - e)));
            self.skip = self.skip.saturating_sub(1);
            vec![n]
        } else {
            let g = r.verify(prev, &drafts)?;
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
    use super::prompt_lookup;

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
