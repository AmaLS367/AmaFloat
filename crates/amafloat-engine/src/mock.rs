//! A stand-in model for testing the server and its clients: no GPU, no weights.
//!
//! It answers with the text of the last `<<reply>>...<</reply>>` in the conversation
//! (default [`DEFAULT_REPLY`]), then the end-of-sequence token. `AMAF_MOCK_TOKEN_MS`
//! slows every step down by that many milliseconds (to test queues and timeouts). The next token is a function of
//! the tokens fed so far (the longest tail of them that is a prefix of the reply), so it
//! behaves like a real model under rewind, snapshots and the conversation cache.

use anyhow::{Result, ensure};
use tokenizers::Tokenizer;

use crate::sampling::Choose;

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
    /// Parked lanes: (fed, next); the live lane's entry is stale.
    lanes: Vec<(Vec<u32>, u32)>,
    live: usize,
    delay: std::time::Duration,
    verification_count: usize,
}

impl MockModel {
    pub fn new(tok: Tokenizer, eos: u32, ctx: usize) -> Self {
        let vocab = tok.get_vocab_size(true).max(eos as usize + 1);
        let ms = std::env::var("AMAF_MOCK_TOKEN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        MockModel {
            tok,
            vocab,
            eos,
            ctx,
            fed: Vec::new(),
            next: eos,
            lanes: vec![(Vec::new(), eos)],
            live: 0,
            delay: std::time::Duration::from_millis(ms),
            verification_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.fed.clear();
    }

    pub fn enable_lanes(&mut self, n: usize) {
        self.lanes.resize(n.max(1), (Vec::new(), self.eos));
    }

    pub fn select(&mut self, lane: usize) -> Result<()> {
        ensure!(lane < self.lanes.len(), "mock: no lane {lane}");
        self.lanes[self.live] = (std::mem::take(&mut self.fed), self.next);
        (self.fed, self.next) = std::mem::take(&mut self.lanes[lane]);
        self.live = lane;
        Ok(())
    }

    /// One token on each of several lanes, for the time of one step.
    pub fn batch_step(&mut self, feeds: &[(usize, u32)]) -> Result<Vec<u32>> {
        let (live, delay) = (self.live, std::mem::take(&mut self.delay));
        std::thread::sleep(delay);
        let out = feeds
            .iter()
            .map(|&(lane, t)| {
                self.select(lane)?;
                self.feed(&[t])
            })
            .collect();
        self.delay = delay;
        self.select(live)?;
        out
    }

    pub fn batch_logits(&self, lane: usize) -> Result<Vec<f32>> {
        ensure!(lane < self.lanes.len(), "mock: no lane {lane}");
        Ok(self.peak(if lane == self.live { self.next } else { self.lanes[lane].1 }))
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

    /// Check guessed tokens with exactly the same state transitions as greedy decoding.
    pub fn verify_with(&mut self, previous: u32, drafts: &[u32], mut choose: Option<Choose>) -> Result<Vec<u32>> {
        self.verification_count += 1;
        let mut out = Vec::new();
        let mut feed = previous;
        for i in 0..=drafts.len() {
            // The model sees every draft; a refused one is taken back.
            let greedy = self.feed(&[feed])?;
            let next = match choose.as_mut() {
                Some(c) => c(&mut self.logits()),
                None => Some(greedy),
            };
            let Some(next) = next.or((i == 0).then_some(greedy)) else {
                self.rewind(self.fed.len() - 1)?;
                break;
            };
            out.push(next);
            if drafts.get(i) != Some(&next) {
                break;
            }
            feed = next;
        }
        Ok(out)
    }

    pub fn verification_count(&self) -> usize {
        self.verification_count
    }

    pub fn logits(&self) -> Vec<f32> {
        self.peak(self.next)
    }

    fn peak(&self, t: u32) -> Vec<f32> {
        let mut l = vec![0.0; self.vocab];
        l[t as usize] = PEAK;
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
        let reply =
            text.rfind(OPEN).and_then(|a| text[a + OPEN.len()..].find(CLOSE).map(|b| &text[a + OPEN.len()..a + OPEN.len() + b])).unwrap_or(DEFAULT_REPLY);
        let script = self.tok.encode(reply, false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
        // Longest tail of the fed tokens that starts the reply: that much is said already.
        let said = (1..=script.len().min(self.fed.len())).rev().find(|&k| self.fed.ends_with(&script[..k])).unwrap_or(0);
        Ok(script.get(said).copied().unwrap_or(self.eos))
    }
}

/// A byte-level tokenizer built in memory, for tests: token `b` is byte `b` (no merges),
/// then `special` as added special tokens with ids 256, 257, ... Decoding is exact, so
/// multi-byte UTF-8 characters span several tokens like in a real BPE vocabulary.
pub fn byte_tokenizer(special: &[&str]) -> Tokenizer {
    // GPT-2 byte -> printable char mapping (what the ByteLevel pre-tokenizer emits).
    let printable: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut chars = vec!['\0'; 256];
    let mut extra = 0;
    for b in 0..256u32 {
        let c = if printable.contains(&b) {
            b
        } else {
            extra += 1;
            256 + extra - 1
        };
        chars[b as usize] = char::from_u32(c).unwrap();
    }
    let vocab: serde_json::Map<String, serde_json::Value> = chars.iter().enumerate().map(|(i, c)| (c.to_string(), i.into())).collect();
    let added: Vec<serde_json::Value> = special
        .iter()
        .enumerate()
        .map(|(i, s)| {
            serde_json::json!({"id": 256 + i, "content": s, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    let byte_level = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true});
    let json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null,
        "pre_tokenizer": byte_level, "post_processor": null, "decoder": byte_level,
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": []},
    });
    json.to_string().parse().expect("byte tokenizer")
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: u32 = 256;

    fn model(ctx: usize) -> (MockModel, Tokenizer) {
        let tok = byte_tokenizer(&["<|im_end|>"]);
        (MockModel::new(tok.clone(), EOS, ctx), tok)
    }

    fn ids(tok: &Tokenizer, s: &str) -> Vec<u32> {
        tok.encode(s, false).unwrap().get_ids().to_vec()
    }

    /// Greedy generation from `prompt` until EOS.
    fn generate(m: &mut MockModel, tok: &Tokenizer, prompt: &[u32]) -> String {
        let mut out = Vec::new();
        let mut t = m.feed(prompt).unwrap();
        while t != EOS {
            out.push(t);
            t = m.feed(&[t]).unwrap();
        }
        tok.decode(&out, false).unwrap()
    }

    #[test]
    fn byte_tokenizer_roundtrip() {
        let tok = byte_tokenizer(&["<|im_end|>"]);
        let s = "héllo 🦀 <<reply>>x<</reply>>\n\ttabs";
        let v = ids(&tok, s);
        assert_eq!(v.len(), s.len(), "one token per byte");
        assert_eq!(tok.decode(&v, false).unwrap(), s);
        assert_eq!(tok.token_to_id("<|im_end|>"), Some(EOS));
    }

    #[test]
    fn default_and_scripted_reply() {
        let (mut m, tok) = model(4096);
        assert_eq!(generate(&mut m, &tok, &ids(&tok, "hi")), DEFAULT_REPLY);
        m.reset();
        // The last <<reply>> wins.
        let p = format!("{OPEN}first{CLOSE} then {OPEN}Ответ: 42 ✓{CLOSE}");
        assert_eq!(generate(&mut m, &tok, &ids(&tok, &p)), "Ответ: 42 ✓");
    }

    #[test]
    fn rewind_and_restore_continue_like_a_model() {
        let (mut m, tok) = model(4096);
        let p = ids(&tok, &format!("{OPEN}abcdef{CLOSE}"));
        m.feed(&p).unwrap();
        let abc = ids(&tok, "abc");
        let next = m.feed(&abc).unwrap();
        assert_eq!(next, b'd' as u32);
        let saved = m.tokens().to_vec();
        // Rewind into the reply: it is said again from there.
        m.rewind(p.len() + 1).unwrap();
        assert_eq!(m.feed(&[]).unwrap(), b'b' as u32);
        m.restore(&saved).unwrap();
        assert_eq!(m.feed(&[]).unwrap(), b'd' as u32);
        assert!(m.rewind(saved.len() + 1).is_err());
        // The logits put the scripted token on top.
        let l = m.logits();
        let top = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(top, b'd' as usize);
    }

    #[test]
    fn limits() {
        let (mut m, tok) = model(8);
        assert!(m.feed(&ids(&tok, "12345678")).is_ok());
        assert!(m.feed(&[b'9' as u32]).is_err(), "context exceeded");
        m.reset();
        assert!(m.feed(&[100_000]).is_err(), "token id out of range");
        assert_eq!(m.context(), 8);
    }
}
