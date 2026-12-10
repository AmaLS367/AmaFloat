//! A stand-in model for testing the server and its clients: no GPU, no weights.
//!
//! It answers with the text of the last `<<reply>>...<</reply>>` in the conversation
//! (default [`DEFAULT_REPLY`]), then the end-of-sequence token. `AMAF_MOCK_TOKEN_MS`
//! slows every step down by that many milliseconds (to test queues and timeouts). The next token is a function of
//! the tokens fed so far (the longest tail of them that is a prefix of the reply), so it
//! behaves like a real model under rewind, snapshots and the conversation cache.

use anyhow::{Result, ensure};
use tokenizers::Tokenizer;

pub const DEFAULT_REPLY: &str = "Hello from the mock model.";
const OPEN: &str = "<<reply>>";
const CLOSE: &str = "<</reply>>";
/// Logit of the scripted token (the others are 0): probability ~1 at any temperature.
const PEAK: f32 = 30.0;

pub struct MockModel {
    tok: Tokenizer,
    vocab: usize,
    eos: u32,
    ctx: usize,
    fed: Vec<u32>,
    next: u32,
    delay: std::time::Duration,
}

impl MockModel {
    pub fn new(tok: Tokenizer, eos: u32, ctx: usize) -> Self {
        let vocab = tok.get_vocab_size(true).max(eos as usize + 1);
        let ms = std::env::var("AMAF_MOCK_TOKEN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        MockModel { tok, vocab, eos, ctx, fed: Vec::new(), next: eos, delay: std::time::Duration::from_millis(ms) }
    }

    pub fn reset(&mut self) {
        self.fed.clear();
    }

    /// Feed tokens; returns the next (greedy) token.
    pub fn feed(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(self.fed.len() + ids.len() <= self.ctx, "mock: context of {} exceeded", self.ctx);
        ensure!(ids.iter().all(|&t| (t as usize) < self.vocab), "mock: token id out of range");
        std::thread::sleep(self.delay);
        self.fed.extend_from_slice(ids);
        self.next = self.predict()?;
        Ok(self.next)
    }

    pub fn logits(&self) -> Vec<f32> {
        let mut l = vec![0.0; self.vocab];
        l[self.next as usize] = PEAK;
        l
    }

    pub fn context(&self) -> usize {
        self.ctx
    }

    pub fn rewind(&mut self, p: usize) -> Result<()> {
        ensure!(p <= self.fed.len(), "mock: rewind past the end");
        self.fed.truncate(p);
        self.next = self.predict()?;
        Ok(())
    }

    pub fn tokens(&self) -> &[u32] {
        &self.fed
    }

    pub fn restore(&mut self, tokens: &[u32]) -> Result<()> {
        self.fed = tokens.to_vec();
        self.next = self.predict()?;
        Ok(())
    }

    fn predict(&self) -> Result<u32> {
        let text = self.tok.decode(&self.fed, false).map_err(anyhow::Error::msg)?;
        let reply = text
            .rfind(OPEN)
            .and_then(|a| text[a + OPEN.len()..].find(CLOSE).map(|b| &text[a + OPEN.len()..a + OPEN.len() + b]))
            .unwrap_or(DEFAULT_REPLY);
        let script = self.tok.encode(reply, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
        // Longest tail of the fed tokens that starts the reply: that much is said already.
        let said = (1..=script.len().min(self.fed.len())).rev().find(|&k| self.fed.ends_with(&script[..k])).unwrap_or(0);
        Ok(script.get(said).copied().unwrap_or(self.eos))
    }
}
