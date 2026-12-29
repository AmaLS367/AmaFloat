//! Shared generation policy for interactive, one-shot and scheduled requests.
//!
//! Adapters own text streaming and request scheduling. A session selects the decoder,
//! tracks its prompt history and prevents speculative verifies from exceeding either
//! the context or the request's remaining token budget.

use anyhow::Result;

use crate::runtime::Runner;
use crate::sampling::Choose;
use crate::spec::SpecDecoder;

#[derive(Clone, Copy, Debug)]
pub struct GenerationOptions {
    /// Enable speculation when the runner supports it. Loaded draft models are selected
    /// automatically, so all adapters use the same draft source.
    pub speculate: bool,
    /// Logits are needed for sampling, grammars, bias or logprobs: greedy verifies cannot
    /// replace those choices.
    pub need_logits: bool,
    pub max_ngram: usize,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self { speculate: false, need_logits: false, max_ngram: 3 }
    }
}

pub struct GenerationSession {
    decoder: Option<SpecDecoder>,
    need_logits: bool,
}

impl GenerationSession {
    /// `history` has already been fed; `first` is its predicted next token, not yet fed.
    pub fn new(runner: &mut Runner, history: &[u32], first: u32, options: GenerationOptions) -> Self {
        let t = if options.speculate && !options.need_logits { runner.spec_tokens() } else { 0 };
        let decoder = (t > 1).then(|| {
            let mut d = SpecDecoder::new(t, history);
            d.max_n = options.max_ngram;
            d.mtp = runner.has_mtp();
            d.dflash = runner.has_dflash();
            d.assist = runner.has_assistant();
            d.push(first);
            d
        });
        Self { decoder, need_logits: options.need_logits }
    }

    pub fn decoder(&self) -> Option<&SpecDecoder> {
        self.decoder.as_ref()
    }

    /// Record a token produced by a scheduler's batched step instead of `advance`.
    pub fn observe(&mut self, token: u32) {
        if let Some(d) = &mut self.decoder {
            d.push(token);
        }
    }

    /// Feed `previous` and return one or more continuations. Every returned token except
    /// the last is already fed by a verify; adapters may stream them without another step.
    /// `fed` counts the live context before feeding `previous`; `remaining` is the maximum
    /// number of continuation tokens this request still wants.
    pub fn advance(&mut self, runner: &mut Runner, previous: u32, fed: usize, remaining: usize, choose: Option<Choose>) -> Result<Vec<u32>> {
        anyhow::ensure!(remaining > 0, "generation token budget exhausted");
        anyhow::ensure!(fed < runner.context(), "generation context exhausted");
        if let Some(d) = self.decoder.as_mut().filter(|d| remaining >= d.t && fed.saturating_add(d.t) < runner.context()) {
            return d.next(runner, previous);
        }
        let next = if self.decoder.is_none() && !self.need_logits && choose.is_none() {
            runner.advance_greedy(previous, remaining)?
        } else {
            runner.advance(previous, remaining, choose)?
        };
        self.observe(next);
        Ok(vec![next])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockModel, byte_tokenizer};

    fn runner(ctx: usize) -> (Runner, Vec<u32>) {
        let tok = byte_tokenizer(&["<|im_end|>"]);
        let prompt = tok.encode("<<reply>>abcabcabc<</reply>>abc", false).unwrap().get_ids().to_vec();
        (Runner::Mock(Box::new(MockModel::new(tok, 256, ctx))), prompt)
    }

    #[test]
    fn session_verifies_and_matches_plain_decode() {
        let (mut r, prompt) = runner(256);
        let first = r.feed(&prompt).unwrap();
        let mut session = GenerationSession::new(&mut r, &prompt, first, GenerationOptions { speculate: true, ..Default::default() });
        let got = session.advance(&mut r, first, prompt.len(), 8, None).unwrap();
        assert!(got.len() > 1, "the regression must exercise a verify, not plain fallback");
        assert_eq!(session.decoder().unwrap().verifies, 1);
        let (mut plain, _) = runner(256);
        let mut t = plain.feed(&prompt).unwrap();
        let expected: Vec<_> = (0..got.len())
            .map(|_| {
                t = plain.next(t).unwrap();
                t
            })
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn sampling_and_budgets_disable_verifies() {
        for (need_logits, remaining, ctx_room) in [(true, 8, 20), (false, 1, 20), (false, 8, 2)] {
            let (mut r, prompt) = runner(256);
            let ctx = prompt.len() + ctx_room;
            if ctx_room == 2 {
                (r, _) = runner(ctx);
            }
            let first = r.feed(&prompt).unwrap();
            let mut session = GenerationSession::new(&mut r, &prompt, first, GenerationOptions { speculate: true, need_logits, ..Default::default() });
            assert_eq!(session.advance(&mut r, first, prompt.len(), remaining, None).unwrap().len(), 1);
            assert!(session.decoder().is_none_or(|d| d.verifies == 0));
        }
    }
}
