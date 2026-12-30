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
    /// Tokens are chosen from the logits (sampling, grammars, bias, logprobs), by the `choose`
    /// of `advance` or by the caller.
    pub need_logits: bool,
    pub max_ngram: usize,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self { speculate: false, need_logits: false, max_ngram: 3 }
    }
}

/// What `GenerationSession::advance` produced.
pub struct Advance {
    /// Every token except the last is already fed by a verify; adapters may stream them
    /// without another step.
    pub tokens: Vec<u32>,
    /// The tokens are the ones `choose` picked, in order. Otherwise the one token is the
    /// greedy one: with `need_logits`, choose from `Runner::logits` instead and `observe` that.
    pub chosen: bool,
}

pub struct GenerationSession {
    decoder: Option<SpecDecoder>,
    need_logits: bool,
}

impl GenerationSession {
    /// `history` has already been fed; `first` is its predicted next token, not yet fed (with
    /// `need_logits`: `observe` the one chosen).
    pub fn new(runner: &mut Runner, history: &[u32], first: u32, options: GenerationOptions) -> Self {
        let t = if options.speculate { runner.spec_tokens() } else { 0 };
        let decoder = (t > 1).then(|| {
            let mut d = SpecDecoder::new(t, history);
            d.max_n = options.max_ngram;
            d.mtp = runner.has_mtp();
            d.dflash = runner.has_dflash();
            d.assist = runner.has_assistant();
            if !options.need_logits {
                d.push(first);
            }
            d
        });
        Self { decoder, need_logits: options.need_logits }
    }

    pub fn decoder(&self) -> Option<&SpecDecoder> {
        self.decoder.as_ref()
    }

    /// Whether `advance` may check drafts.
    pub fn speculates(&self) -> bool {
        self.decoder.is_some()
    }

    /// Record a token chosen outside `advance` (a scheduler's batched step, or see `Advance`).
    pub fn observe(&mut self, token: u32) {
        if let Some(d) = &mut self.decoder {
            d.push(token);
        }
    }

    /// Feed `previous` and return one or more continuations. `choose` picks them from their
    /// logits; it is called once per token of a speculative step, and as `Runner::advance` does
    /// otherwise.
    /// `fed` counts the live context before feeding `previous`; `remaining` is the maximum
    /// number of continuation tokens this request still wants.
    pub fn advance(&mut self, runner: &mut Runner, previous: u32, fed: usize, remaining: usize, choose: Option<Choose>) -> Result<Advance> {
        anyhow::ensure!(remaining > 0, "generation token budget exhausted");
        anyhow::ensure!(fed < runner.context(), "generation context exhausted");
        if let Some(d) = self.decoder.as_mut().filter(|d| remaining >= d.t && fed.saturating_add(d.t) < runner.context()) {
            // (Without `choose` the caller picks from the logits of one step.)
            if choose.is_some() || !self.need_logits {
                let chosen = choose.is_some();
                return Ok(Advance { tokens: d.next_with(runner, previous, choose)?, chosen });
            }
        }
        let next = if self.decoder.is_none() && !self.need_logits && choose.is_none() {
            runner.advance_greedy(previous, remaining)?
        } else {
            runner.advance(previous, remaining, choose)?
        };
        if !self.need_logits {
            self.observe(next);
        }
        Ok(Advance { tokens: vec![next], chosen: false })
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
        let got = session.advance(&mut r, first, prompt.len(), 8, None).unwrap().tokens;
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
    fn sampled_verifies_match_sampled_steps() {
        use crate::sampling::{Sampler, SamplingParams};
        // Hot enough for the mock's peaked logits to give other tokens now and then.
        let sampler = |seed| Sampler::new(SamplingParams { temperature: 5.0, repetition_penalty: 1.05, seed, ..Default::default() }, &[]);
        let (mut verifies, mut refused) = (0, 0);
        for seed in 0..20 {
            let (mut plain, prompt) = runner(256);
            let mut s = sampler(seed);
            plain.feed(&prompt).unwrap();
            let mut want = Vec::new();
            while want.len() < 40 {
                let t = s.sample(&mut plain.logits().unwrap());
                s.accept(t);
                want.push(t);
                plain.feed(&[t]).unwrap();
            }

            let (mut r, _) = runner(256);
            let mut s = sampler(seed);
            let greedy = r.feed(&prompt).unwrap();
            let mut session = GenerationSession::new(&mut r, &prompt, greedy, GenerationOptions { speculate: true, need_logits: true, ..Default::default() });
            let first = s.sample(&mut r.logits().unwrap());
            s.accept(first);
            session.observe(first);
            let mut got = vec![first];
            while got.len() < 36 {
                let mut choose = |l: &mut [f32]| {
                    let t = s.sample(l);
                    s.accept(t);
                    Some(t)
                };
                let step = session.advance(&mut r, *got.last().unwrap(), prompt.len() + got.len() - 1, 40 - got.len(), Some(&mut choose)).unwrap();
                assert!(step.chosen);
                got.extend(step.tokens);
            }
            assert_eq!(got, want[..got.len()], "seed {seed}");
            let d = session.decoder().unwrap();
            verifies += d.verifies;
            refused += usize::from(d.verified < d.verifies * d.t);
        }
        assert!(verifies > 20 && refused > 0, "{verifies} verifies, {refused} runs with refused drafts");
    }

    #[test]
    fn budgets_disable_verifies() {
        for (need_logits, remaining, ctx_room) in [(true, 8, 20), (false, 1, 20), (false, 8, 2)] {
            let (mut r, prompt) = runner(256);
            let ctx = prompt.len() + ctx_room;
            if ctx_room == 2 {
                (r, _) = runner(ctx);
            }
            let first = r.feed(&prompt).unwrap();
            let mut session = GenerationSession::new(&mut r, &prompt, first, GenerationOptions { speculate: true, need_logits, ..Default::default() });
            assert_eq!(session.advance(&mut r, first, prompt.len(), remaining, None).unwrap().tokens.len(), 1);
            assert!(session.decoder().is_none_or(|d| d.verifies == 0));
        }
    }
}
