//! The worker: owns the model, runs one job at a time (n choices each), keeps the fed
//! tokens and, when the engine can snapshot its state, a few saved conversations.

use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use amafloat_engine::grammar::{Constraint, Grammars};
use amafloat_engine::runtime::Runner;
use amafloat_engine::sampling::{Sampler, SamplingParams};
use amafloat_engine::snapshot::Snapshot;
use amafloat_engine::spec::SpecDecoder;
use amafloat_engine::tools::ToolFormat;
use anyhow::Result;
use serde_json::Value;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

/// A generation request.
pub struct Job {
    pub prompt: Vec<u32>,
    pub sampling: SamplingParams,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    /// Split <think>...</think> into reasoning; `think_open`: the prompt already opened it.
    pub split_think: bool,
    pub think_open: bool,
    /// A chat turn: the reply may be in addressed messages (Muse Glimmer) to unwrap.
    pub chat: bool,
    /// Parse tool calls in this format; the request's tool list.
    pub tools: Option<(ToolFormat, Value)>,
    /// Lark grammar the answer must follow (after any thinking).
    pub grammar: Option<String>,
    /// Where to save the state on engines that cannot rewind (the end of the
    /// conversation before the generation prompt); default: the prompt minus one token.
    pub save_at: Option<usize>,
    /// Log probabilities: the chosen token's and this many alternatives.
    pub logprobs: Option<usize>,
    /// Send the prompt back first (`Event::Prompt`), with its tokens' log probabilities
    /// when `logprobs` is set.
    pub echo: bool,
    pub logit_bias: Vec<(u32, f32)>,
    /// Choices (generated one after the other, seeds seed, seed + 1, ...).
    pub n: usize,
    pub tx: mpsc::UnboundedSender<Event>,
}

pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// A generated token's log probability and the most likely alternatives.
#[derive(Clone)]
pub struct TokLp {
    pub text: String,
    pub logprob: f32,
    pub top: Vec<(String, f32)>,
}

pub enum Event {
    /// The prompt's tokens (echo), once, before the first choice. The first token has no
    /// log probability (NaN, no alternatives); without `logprobs` the list is empty.
    Prompt {
        logprobs: Vec<TokLp>,
    },
    Delta {
        i: usize,
        content: String,
        reasoning: String,
        logprobs: Vec<TokLp>,
    },
    /// Sent once per choice, before its `End`.
    ToolCalls {
        i: usize,
        calls: Vec<Call>,
    },
    End {
        i: usize,
        finish: &'static str,
        tokens: usize,
    },
    /// After every choice.
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        prompt_secs: f64,
        gen_secs: f64,
    },
    Error(String),
}

/// Counters for /metrics.
#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub gen_tokens: AtomicU64,
    pub prompt_us: AtomicU64,
    pub gen_us: AtomicU64,
    pub processing: AtomicI64,
    pub queued: AtomicI64,
    pub slots: AtomicU64,
    pub slot_bytes: AtomicU64,
}

/// A saved conversation state.
struct Slot {
    tokens: Vec<u32>,
    snap: Snapshot,
    used: Instant,
}

pub struct Worker {
    pub r: Runner,
    pub tok: Tokenizer,
    pub eos: Vec<u32>,
    pub grammars: Option<Arc<Grammars>>,
    /// <think> and </think> token ids.
    pub think: Option<(u32, u32)>,
    pub max_slots: usize,
    pub slot_ram: usize,
    pub metrics: Arc<Metrics>,
    /// Speculative decoding of greedy requests (prompt-lookup drafts, `--spec`).
    pub spec: bool,
    /// Tokens fed since the last reset (the live state).
    fed: Vec<u32>,
    slots: Vec<Slot>,
}

/// Do not save states shorter than this (re-prefilling them is cheap).
const MIN_SAVE: usize = 64;
/// A state at most this many tokens past a saved one is not saved as well.
const NEAR: usize = 512;

impl Worker {
    #[allow(clippy::too_many_arguments)]
    pub fn new(r: Runner, tok: Tokenizer, eos: Vec<u32>, grammars: Option<Arc<Grammars>>, max_slots: usize, slot_ram: usize, metrics: Arc<Metrics>) -> Self {
        let think = tok.token_to_id("<think>").zip(tok.token_to_id("</think>"));
        Worker { r, tok, eos, grammars, think, max_slots, slot_ram, metrics, spec: false, fed: Vec::new(), slots: Vec::new() }
    }

    pub fn run(mut self, jobs: std_mpsc::Receiver<Job>) {
        while let Ok(job) = jobs.recv() {
            self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
            self.metrics.processing.fetch_add(1, Ordering::Relaxed);
            self.metrics.requests.fetch_add(1, Ordering::Relaxed);
            if let Err(e) = self.job(&job) {
                eprintln!("generation failed: {e:#}");
                // The state is unknown now: start over next time.
                self.fed.clear();
                let _ = self.r.reset();
                let _ = job.tx.send(Event::Error(format!("{e:#}")));
            }
            self.metrics.processing.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn job(&mut self, job: &Job) -> Result<()> {
        let (mut total, mut pf, mut dec) = (0, 0.0, 0.0);
        for i in 0..job.n {
            let Some(g) = self.generate(job, i)? else { return Ok(()) };
            total += g.0;
            pf += g.1;
            dec += g.2;
        }
        let m = &self.metrics;
        m.prompt_tokens.fetch_add(job.prompt.len() as u64, Ordering::Relaxed);
        m.gen_tokens.fetch_add(total as u64, Ordering::Relaxed);
        m.prompt_us.fetch_add((pf * 1e6) as u64, Ordering::Relaxed);
        m.gen_us.fetch_add((dec * 1e6) as u64, Ordering::Relaxed);
        let _ = job.tx.send(Event::Done { prompt_tokens: job.prompt.len(), completion_tokens: total, prompt_secs: pf, gen_secs: dec });
        Ok(())
    }

    /// How many leading tokens of `prompt` a state holding `have` can keep (at least one
    /// prompt token is always fed, for the logits).
    fn usable(have: &[u32], prompt: &[u32], rewind: bool) -> usize {
        let lcp = have.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
        if rewind || lcp == have.len() { lcp } else { 0 }
    }

    /// Save the live state as a slot (if it is worth it and fits). `advance`: a
    /// checkpoint of the conversation; it replaces the saved states it extends.
    fn stash(&mut self, advance: bool) -> Result<()> {
        if self.max_slots == 0 || self.fed.len() < MIN_SAVE || !self.r.can_snapshot() {
            return Ok(());
        }
        if advance {
            let fed = &self.fed;
            self.slots.retain(|s| !fed.starts_with(&s.tokens));
        } else if let Some(s) = self.slots.iter_mut().find(|s| self.fed.starts_with(&s.tokens) && self.fed.len() - s.tokens.len() < NEAR) {
            // A saved state that this one only extends a little (the answer after a
            // saved conversation) is enough: keep that one fresh instead.
            s.used = Instant::now();
            return Ok(());
        }
        let snap = self.r.save()?;
        let b = snap.bytes();
        if b > self.slot_ram {
            return Ok(());
        }
        while self.slots.len() >= self.max_slots || self.slots.iter().map(|s| s.snap.bytes()).sum::<usize>() + b > self.slot_ram {
            let old = self.slots.iter().enumerate().min_by_key(|(_, s)| s.used).map(|(i, _)| i).unwrap();
            self.slots.swap_remove(old);
        }
        self.slots.push(Slot { tokens: self.fed.clone(), snap, used: Instant::now() });
        self.metrics.slots.store(self.slots.len() as u64, Ordering::Relaxed);
        self.metrics.slot_bytes.store(self.slots.iter().map(|s| s.snap.bytes() as u64).sum(), Ordering::Relaxed);
        Ok(())
    }

    /// Bring the model to the longest reusable prefix of `prompt`; returns its length.
    fn prepare(&mut self, prompt: &[u32]) -> Result<usize> {
        let rw = self.r.can_rewind();
        let live = Self::usable(&self.fed, prompt, rw);
        let best = self.slots.iter().map(|s| Self::usable(&s.tokens, prompt, rw)).max();
        if let Some(n) = best
            && n > live + MIN_SAVE / 2
        {
            if self.fed.len() > live {
                self.stash(false)?;
            }
            // The stash may have evicted entries: find the slot again.
            if let Some(s) = self.slots.iter_mut().find(|s| Self::usable(&s.tokens, prompt, rw) == n) {
                s.used = Instant::now();
                self.r.restore(&s.snap)?;
                self.fed = s.tokens.clone();
                if n < self.fed.len() {
                    self.r.rewind(n)?;
                    self.fed.truncate(n);
                }
                return Ok(n);
            }
        }
        if live < self.fed.len() {
            if self.fed.len() - live >= MIN_SAVE {
                self.stash(false)?;
            }
            if live > 0 {
                self.r.rewind(live)?;
                self.fed.truncate(live);
            } else {
                self.r.reset()?;
                self.fed.clear();
            }
        }
        Ok(self.fed.len())
    }

    /// One choice. Returns (tokens, prefill secs, decode secs), or None if the client left.
    fn generate(&mut self, job: &Job, i: usize) -> Result<Option<(usize, f64, f64)>> {
        let ctx = self.r.context();
        let t0 = Instant::now();
        // Prompt log probabilities need the logits after every prompt token: start over.
        let score = job.echo && job.logprobs.is_some() && i == 0;
        let reuse = self.prepare(if score { &[] } else { &job.prompt })?;
        if i == 0 {
            self.metrics.cached_tokens.fetch_add(reuse as u64, Ordering::Relaxed);
        }
        // An engine that cannot rewind: save the state where the next turn (or another
        // choice, or a regenerated answer) will start from.
        let at = job.save_at.unwrap_or(job.prompt.len() - 1);
        let save = !self.r.can_rewind() && self.r.can_snapshot() && at > reuse && at >= MIN_SAVE;
        let rest = &job.prompt[reuse..];
        let split = if save { at - reuse } else { rest.len() };
        let mut next = 0;
        if score {
            // One token at a time, like `amafloat-run --ppl`: the same logits it scores.
            let k = job.logprobs.unwrap_or(0);
            let mut lps = Vec::with_capacity(rest.len());
            for (j, &t) in rest.iter().enumerate() {
                if job.tx.is_closed() {
                    return Ok(None);
                }
                if save && j == split {
                    self.stash(true)?;
                }
                if j == 0 {
                    lps.push(TokLp { text: self.tok.decode(&[t], false).unwrap_or_default(), logprob: f32::NAN, top: Vec::new() });
                } else {
                    let l = self.r.logits()?;
                    lps.push(self.token_lp(&l, log_softmax_norm(&l), t, k));
                }
                next = self.r.feed(&[t])?;
                self.fed.push(t);
            }
            let _ = job.tx.send(Event::Prompt { logprobs: lps });
        } else {
            if job.echo && i == 0 {
                let _ = job.tx.send(Event::Prompt { logprobs: Vec::new() });
            }
            for (k, chunk) in rest[..split].chunks(512).chain(rest[split..].chunks(512)).enumerate() {
                if job.tx.is_closed() {
                    return Ok(None);
                }
                if save && k == split.div_ceil(512) {
                    self.stash(true)?;
                }
                next = self.r.feed(chunk)?;
                self.fed.extend_from_slice(chunk);
            }
        }
        let t1 = Instant::now();
        if job.max_tokens == 0 {
            // Prompt only (scoring with echo): nothing to generate.
            let _ = job.tx.send(Event::End { i, finish: "length", tokens: 0 });
            return Ok(Some((0, (t1 - t0).as_secs_f64(), 0.0)));
        }

        let mut sp = job.sampling.clone();
        sp.seed = sp.seed.wrapping_add(i as u64);
        let mut sampler = Sampler::new(sp, &job.prompt);
        let mut cons: Option<Constraint> = match (&job.grammar, &self.grammars) {
            (Some(g), Some(gs)) => Some(gs.lark(g)?),
            _ => None,
        };
        // Constraint state: 0 off, 1 waiting for </think>, 2 on.
        let mut cstate = match (&cons, self.think) {
            (None, _) => 0,
            (Some(_), Some(_)) if job.think_open => 1,
            _ => 2,
        };
        let need_logits = !sampler.is_greedy() || cons.is_some() || job.logprobs.is_some() || !job.logit_bias.is_empty();
        // Muse Glimmer: addressed messages, read with their markup and turned into <think> + answer.
        let mut channels = amafloat_engine::chat::Channels::for_tokenizer(&self.tok).filter(|_| job.chat);
        let keep_special = channels.is_some() || job.tools.as_ref().is_some_and(|(f, _)| f.keeps_special());
        let mut decoder = Detok { keep_special, ..Detok::default() };
        let mut filter = Filter::new(job.stop.clone(), job.split_think, job.think_open);
        filter.tool_open = job.tools.as_ref().map(|(f, _)| f.open());
        let mut ids: Vec<u32> = Vec::new();
        let mut lps: Vec<TokLp> = Vec::new();
        let mut finish;
        // Speculation (greedy, unconstrained): `ahead` = tokens after the current one that the
        // model produced in the same verify; all but the last of them are already fed.
        let st = if self.spec && !need_logits { self.r.spec_tokens() } else { 0 };
        let mut sd = (st > 1).then(|| SpecDecoder::new(st, &self.fed));
        if let Some(sd) = sd.as_mut() {
            sd.push(next);
            sd.mtp = self.r.has_mtp();
            sd.dflash = self.r.has_dflash();
        }
        let mut ahead: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        let mut cur;
        loop {
            let t = if need_logits {
                let mut l = self.r.logits()?;
                let lp = job.logprobs.map(|k| (log_softmax_norm(&l), k, l.clone()));
                for &(id, b) in &job.logit_bias {
                    if let Some(x) = l.get_mut(id as usize) {
                        *x += b;
                    }
                }
                if cstate == 2 {
                    // At the very start the model may still open a thinking block.
                    let escape = ids.is_empty() && !job.think_open && self.think.is_some();
                    let keep = self.think.filter(|_| escape).map(|(o, _)| (o, l[o as usize]));
                    cons.as_mut().unwrap().mask(&mut l, &self.eos)?;
                    if let Some((o, v)) = keep {
                        l[o as usize] = v;
                    }
                }
                let t = sampler.sample(&mut l);
                if let Some((lse, k, raw)) = lp
                    && !self.eos.contains(&t)
                {
                    lps.push(self.token_lp(&raw, lse, t, k));
                }
                t
            } else {
                next
            };
            cur = t;
            match cstate {
                2 if ids.is_empty() && !job.think_open && self.think.is_some_and(|(o, _)| o == t) => cstate = 1,
                2 if !self.eos.contains(&t) => cons.as_mut().unwrap().accept(t)?,
                1 if self.think.is_some_and(|(_, c)| c == t) => cstate = 2,
                _ => {}
            }
            if self.eos.contains(&t) {
                finish = "stop";
                break;
            }
            ids.push(t);
            sampler.accept(t);
            let mut piece = decoder.push(&self.tok, &ids)?;
            if let Some(c) = channels.as_mut() {
                piece = c.push_think(&piece, false);
            }
            let (content, reasoning) = filter.push(&piece, false);
            if (!content.is_empty() || !reasoning.is_empty())
                && job.tx.send(Event::Delta { i, content, reasoning, logprobs: std::mem::take(&mut lps) }).is_err()
            {
                return Ok(None); // client gone
            }
            if filter.stopped || (cstate == 2 && cons.as_ref().is_some_and(|c| c.done())) {
                finish = "stop";
                break;
            }
            if ids.len() >= job.max_tokens || self.fed.len() >= ctx {
                finish = "length";
                break;
            }
            if let Some(n) = ahead.pop_front() {
                next = n; // t was fed by the verify that produced it
            } else if let Some(sd) = sd.as_mut().filter(|_| self.fed.len() + st < ctx) {
                let got = sd.next(&mut self.r, t)?;
                next = got[0];
                ahead.extend(&got[1..]);
            } else {
                next = self.r.feed(&[t])?;
            }
            self.fed.push(t);
        }
        if !ahead.is_empty() {
            // Stopped inside a verified run: the model has seen the current token and all but
            // the last of the ones after it.
            self.fed.push(cur);
            let n = ahead.len() - 1;
            self.fed.extend(ahead.iter().take(n));
        }
        let rest = channels.as_mut().map_or_else(String::new, |c| c.push_think("", true));
        let (mut content, reasoning) = filter.push(&rest, true);
        let mut calls = Vec::new();
        if let (Some(text), Some((fmt, tools))) = (filter.tool.take(), &job.tools) {
            match fmt.parse(&text, tools) {
                Some((parsed, rest)) => {
                    let id = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
                    calls =
                        parsed.into_iter().enumerate().map(|(k, c)| Call { id: format!("call_{id:x}{i}{k}"), name: c.name, arguments: c.arguments }).collect();
                    content.push_str(rest.trim_end());
                    finish = "tool_calls";
                }
                // Not a well-formed call: the client gets the text.
                None => content.push_str(&text),
            }
        }
        if !content.is_empty() || !reasoning.is_empty() || !lps.is_empty() {
            let _ = job.tx.send(Event::Delta { i, content, reasoning, logprobs: lps });
        }
        let n_calls = calls.len();
        if !calls.is_empty() {
            let _ = job.tx.send(Event::ToolCalls { i, calls });
        }
        let _ = job.tx.send(Event::End { i, finish, tokens: ids.len() });
        let (pf, dec) = ((t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
        let spec = sd.filter(|d| d.verifies > 0).map_or(String::new(), |d| format!(", spec {:.2} tok/verify", d.verified as f64 / d.verifies as f64));
        println!(
            "request: prompt {} tok ({} cached), prefill {:.1} tok/s; {} tok out, {:.1} tok/s{spec}; {finish}{}",
            job.prompt.len(),
            reuse,
            (job.prompt.len() - reuse) as f64 / pf.max(1e-9),
            ids.len(),
            ids.len() as f64 / dec.max(1e-9),
            if n_calls > 0 { format!(" ({n_calls} calls)") } else { String::new() }
        );
        Ok(Some((ids.len(), pf, dec)))
    }

    fn token_lp(&self, raw: &[f32], lse: f32, t: u32, k: usize) -> TokLp {
        let text = |id: u32| self.tok.decode(&[id], false).unwrap_or_default();
        let mut top = Vec::new();
        if k > 0 {
            let mut idx: Vec<u32> = (0..raw.len() as u32).collect();
            let k = k.min(idx.len());
            idx.select_nth_unstable_by(k - 1, |a, b| raw[*b as usize].total_cmp(&raw[*a as usize]));
            idx.truncate(k);
            idx.sort_unstable_by(|a, b| raw[*b as usize].total_cmp(&raw[*a as usize]));
            top = idx.into_iter().map(|id| (text(id), raw[id as usize] - lse)).collect();
        }
        TokLp { text: text(t), logprob: raw[t as usize] - lse, top }
    }
}

/// log-sum-exp of the logits.
fn log_softmax_norm(l: &[f32]) -> f32 {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f64 = l.iter().map(|&x| ((x - m) as f64).exp()).sum();
    m + s.ln() as f32
}

/// Incremental detokenization: decodes a window of recent tokens and returns the new
/// text once it is complete UTF-8.
#[derive(Default)]
pub struct Detok {
    prefix: usize,
    read: usize,
    pub keep_special: bool,
}

impl Detok {
    pub fn push(&mut self, tok: &Tokenizer, ids: &[u32]) -> Result<String> {
        let dec = |s: &[u32]| tok.decode(s, !self.keep_special).map_err(anyhow::Error::msg);
        let before = dec(&ids[self.prefix..self.read])?;
        let now = dec(&ids[self.prefix..])?;
        if now.len() > before.len() && !now.ends_with('\u{FFFD}') {
            let piece = now.get(before.len()..).map_or_else(|| now.clone(), str::to_string);
            self.prefix = self.read;
            self.read = ids.len();
            return Ok(piece);
        }
        Ok(String::new())
    }
}

/// Splits the output into reasoning and content and cuts it at stop strings, holding
/// back text that could be the start of a tag or a stop string.
pub struct Filter {
    buf: String,
    stop: Vec<String>,
    split_think: bool,
    in_think: bool,
    /// Nothing emitted yet (a leading <think> is still possible).
    at_start: bool,
    pub stopped: bool,
    /// The text that opens a tool call; from there on the output is collected in `tool`.
    pub tool_open: Option<&'static str>,
    pub tool: Option<String>,
}

pub const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl Filter {
    pub fn new(stop: Vec<String>, split_think: bool, think_open: bool) -> Self {
        let stop = stop.into_iter().filter(|s| !s.is_empty()).collect();
        Filter { buf: String::new(), stop, split_think, in_think: split_think && think_open, at_start: true, stopped: false, tool_open: None, tool: None }
    }

    /// Length of the longest suffix of `s` that is a proper prefix of one of `pats`.
    fn held(s: &str, pats: &[&str]) -> usize {
        let mut best = 0;
        for p in pats {
            for n in (1..p.len().min(s.len() + 1)).rev() {
                if n > best && s.is_char_boundary(s.len() - n) && p.as_bytes().starts_with(&s.as_bytes()[s.len() - n..]) {
                    best = n;
                    break;
                }
            }
        }
        best
    }

    pub fn push(&mut self, piece: &str, last: bool) -> (String, String) {
        let (mut content, mut reasoning) = (String::new(), String::new());
        if self.stopped {
            return (content, reasoning);
        }
        if let Some(t) = &mut self.tool {
            t.push_str(piece);
            return (content, reasoning);
        }
        self.buf.push_str(piece);
        loop {
            if self.in_think {
                if let Some(i) = self.buf.find(THINK_CLOSE) {
                    reasoning.push_str(&self.buf[..i]);
                    self.buf.drain(..i + THINK_CLOSE.len());
                    self.in_think = false;
                    // The content starts after the "\n\n" separator (trimmed below).
                    self.at_start = true;
                    continue;
                }
                let keep = if last { 0 } else { Self::held(&self.buf, &[THINK_CLOSE]) };
                let cut = self.buf.len() - keep;
                reasoning.push_str(&self.buf[..cut]);
                self.buf.drain(..cut);
                break;
            }
            if self.split_think && self.at_start {
                let t = self.buf.trim_start();
                if t.starts_with(THINK_OPEN) {
                    let skip = self.buf.len() - t.len() + THINK_OPEN.len();
                    self.buf.drain(..skip);
                    self.in_think = true;
                    continue;
                }
                if !last && THINK_OPEN.starts_with(t) {
                    break; // could still become <think>
                }
            }
            let stop_at = self.stop.iter().filter_map(|s| self.buf.find(s.as_str())).min();
            let tool_at = self.tool_open.and_then(|t| self.buf.find(t));
            if let Some(i) = tool_at.filter(|&i| stop_at.is_none_or(|s| i < s)) {
                let before = if self.at_start && self.split_think { self.buf[..i].trim_start_matches('\n') } else { &self.buf[..i] };
                content.push_str(before.trim_end());
                self.tool = Some(self.buf[i..].to_string());
                self.buf.clear();
                break;
            }
            if let Some(i) = stop_at {
                content.push_str(&self.buf[..i]);
                self.buf.clear();
                self.stopped = true;
                break;
            }
            let mut pats: Vec<&str> = self.stop.iter().map(String::as_str).collect();
            pats.extend(self.tool_open);
            let mut keep = if last { 0 } else { Self::held(&self.buf, &pats) };
            if self.tool_open.is_some() && !last {
                // Whitespace that may precede a call is not part of the content.
                let b = &self.buf[..self.buf.len() - keep];
                keep += b.len() - b.trim_end().len();
            }
            let cut = self.buf.len() - keep;
            if self.at_start && self.split_think {
                // Text after </think> starts without the blank lines.
                let t = self.buf[..cut].trim_start_matches('\n');
                let off = cut - t.len();
                if t.is_empty() && !last {
                    self.buf.drain(..off);
                    break;
                }
                self.buf.drain(..off);
                let cut = cut - off;
                content.push_str(&self.buf[..cut]);
                self.buf.drain(..cut);
                self.at_start = false;
                break;
            }
            content.push_str(&self.buf[..cut]);
            self.buf.drain(..cut);
            break;
        }
        (content, reasoning)
    }
}

#[cfg(test)]
mod tests {
    use super::Filter;

    /// Feed `pieces` one by one; return (content, reasoning, stopped).
    fn run(f: &mut Filter, pieces: &[&str]) -> (String, String, bool) {
        let (mut c, mut r) = (String::new(), String::new());
        for p in pieces {
            let (a, b) = f.push(p, false);
            c += &a;
            r += &b;
        }
        let (a, b) = f.push("", true);
        (c + &a, r + &b, f.stopped)
    }

    #[test]
    fn think_split() {
        let mut f = Filter::new(vec![], true, true);
        assert_eq!(run(&mut f, &["Let me", " think.\n</th", "ink>\n\n", "Hello", "!"]), ("Hello!".into(), "Let me think.\n".into(), false));
        let mut f = Filter::new(vec![], true, false);
        assert_eq!(run(&mut f, &["<thi", "nk>\nhmm</think>", "\n\nYes"]), ("Yes".into(), "\nhmm".into(), false));
        // No thinking at all.
        let mut f = Filter::new(vec![], true, false);
        assert_eq!(run(&mut f, &["<", "b>bold</b>"]), ("<b>bold</b>".into(), String::new(), false));
        // Split off: everything is content.
        let mut f = Filter::new(vec![], false, false);
        assert_eq!(run(&mut f, &["<think>x</think>y"]), ("<think>x</think>y".into(), String::new(), false));
        // Raw completions keep leading newlines.
        let mut f = Filter::new(vec![], false, false);
        assert_eq!(run(&mut f, &["\n\nx"]), ("\n\nx".into(), String::new(), false));
    }

    /// Muse Glimmer's addressed messages, as the worker feeds them to the filter.
    #[test]
    fn muse_channels() {
        let pieces = [" to=", "self<|mess", "age|>Rayleigh.<|eom|><|start|>assistant to=user<|message|>", "Scattering.", "<|eot|>"];
        for split in [true, false] {
            let mut c = amafloat_engine::chat::Channels::default();
            let mut f = Filter::new(vec![], split, false);
            let (mut content, mut reasoning) = (String::new(), String::new());
            for p in pieces {
                let (a, b) = f.push(&c.push_think(p, false), false);
                content += &a;
                reasoning += &b;
            }
            let (a, b) = f.push(&c.push_think("", true), true);
            content += &a;
            reasoning += &b;
            if split {
                assert_eq!((content.as_str(), reasoning.as_str()), ("Scattering.", "Rayleigh."));
            } else {
                assert_eq!((content.as_str(), reasoning.as_str()), ("<think>Rayleigh.</think>\n\nScattering.", ""));
            }
        }
    }

    #[test]
    fn tool_capture() {
        let mut f = Filter::new(vec![], true, true);
        f.tool_open = Some("<tool_call>");
        assert_eq!(run(&mut f, &["hm</think>\n\nLet me check.\n\n<tool", "_call>\n{\"name\"", ": \"f\"}"]), ("Let me check.".into(), "hm".into(), false));
        assert_eq!(f.tool.as_deref(), Some("<tool_call>\n{\"name\": \"f\"}"));
        // A held prefix that is not a call is released.
        let mut f = Filter::new(vec![], false, false);
        f.tool_open = Some("<tool_call>");
        assert_eq!(run(&mut f, &["a <tool", "s>"]), ("a <tools>".into(), String::new(), false));
        assert!(f.tool.is_none());
    }

    #[test]
    fn stop_strings() {
        let mut f = Filter::new(vec!["STOP".into(), "\n\n".into()], false, false);
        assert_eq!(run(&mut f, &["one ST", "OP two"]), ("one ".into(), String::new(), true));
        let mut f = Filter::new(vec!["STOP".into()], false, false);
        assert_eq!(run(&mut f, &["one ST", "ART"]), ("one START".into(), String::new(), false));
        let mut f = Filter::new(vec!["\n\n".into()], false, false);
        assert_eq!(run(&mut f, &["a\n", "\nb"]), ("a".into(), String::new(), true));
        // Multi-byte text before a held prefix.
        let mut f = Filter::new(vec!["éé".into()], false, false);
        assert_eq!(run(&mut f, &["ab é", "x"]), ("ab éx".into(), String::new(), false));
    }
}

/// The conversation cache (`prepare` / `stash`) and incremental detokenization, on the
/// mock engine: its state is the tokens fed, so a wrong restore or rewind shows directly.
#[cfg(test)]
mod cache_tests {
    use super::*;
    use amafloat_engine::mock::{MockModel, byte_tokenizer};

    const EOS: u32 = 256;

    fn worker(max_slots: usize) -> Worker {
        let tok = byte_tokenizer(&["<|im_end|>"]);
        let r = Runner::Mock(Box::new(MockModel::new(tok.clone(), EOS, 1 << 16)));
        Worker::new(r, tok, vec![EOS], None, max_slots, 1 << 30, Arc::new(Metrics::default()))
    }

    /// A prompt of `n` bytes, distinct per `seed`.
    fn prompt(seed: u8, n: usize) -> Vec<u32> {
        (0..n).map(|i| (b'a' + (seed + i as u8 % 7) % 26) as u32).collect()
    }

    /// What `generate` does before sampling: reuse a prefix, prefill the rest. Returns
    /// the reused length and checks the model state is exactly the prompt.
    fn prefill(w: &mut Worker, p: &[u32]) -> usize {
        let n = w.prepare(p).unwrap();
        assert_eq!(&w.fed[..], &p[..n], "kept state is a prefix of the prompt");
        w.r.feed(&p[n..]).unwrap();
        w.fed.extend_from_slice(&p[n..]);
        let Runner::Mock(m) = &w.r else { unreachable!() };
        assert_eq!(m.tokens(), p, "model state after prefill");
        n
    }

    #[test]
    fn usable_prefix() {
        assert_eq!(Worker::usable(&[1, 2, 3], &[1, 2, 3, 4], false), 3);
        assert_eq!(Worker::usable(&[1, 2, 3], &[1, 2, 3], true), 2, "one prompt token is always fed");
        assert_eq!(Worker::usable(&[1, 2, 3], &[1, 2, 3], false), 0, "... which needs a rewind");
        assert_eq!(Worker::usable(&[1, 2, 9], &[1, 2, 3], true), 2, "rewind to the common prefix");
        assert_eq!(Worker::usable(&[1, 2, 9], &[1, 2, 3], false), 0, "no rewind: all or nothing");
        assert_eq!(Worker::usable(&[], &[1], true), 0);
    }

    #[test]
    fn next_turn_reuses_the_live_state() {
        let mut w = worker(8);
        let a = prompt(0, 300);
        assert_eq!(prefill(&mut w, &a), 0);
        let mut a2 = a.clone();
        a2.extend(prompt(1, 50));
        assert_eq!(prefill(&mut w, &a2), 300);
        // Regenerate the same prompt: everything but the last token.
        assert_eq!(prefill(&mut w, &a2), 349);
        assert!(w.slots.is_empty(), "nothing evicted, nothing saved");
    }

    #[test]
    fn switching_chats_restores_a_saved_one() {
        let mut w = worker(8);
        let a = prompt(0, 300);
        let b = prompt(5, 400);
        prefill(&mut w, &a);
        assert_eq!(prefill(&mut w, &b), 0, "other chat: from scratch");
        assert_eq!(w.slots.len(), 1, "chat A saved");
        let mut a2 = a.clone();
        a2.extend(prompt(2, 40));
        assert_eq!(prefill(&mut w, &a2), 300, "back to chat A from the saved state");
        assert_eq!(w.slots.len(), 2, "chat B saved on the way");
        // A shared system prompt: only that part is reused, by rewinding.
        let mut c = a[..200].to_vec();
        c.extend(prompt(9, 30));
        assert_eq!(prefill(&mut w, &c), 200);
    }

    #[test]
    fn short_states_are_not_saved() {
        let mut w = worker(8);
        prefill(&mut w, &prompt(0, MIN_SAVE - 1));
        prefill(&mut w, &prompt(3, 100));
        assert!(w.slots.is_empty());
    }

    #[test]
    fn oldest_slot_is_evicted() {
        let mut w = worker(1);
        let (a, b, c) = (prompt(0, 200), prompt(4, 200), prompt(8, 200));
        prefill(&mut w, &a);
        prefill(&mut w, &b);
        prefill(&mut w, &c);
        assert_eq!(w.slots.len(), 1);
        assert_eq!(w.slots[0].tokens, b, "A evicted for B");
        let mut a2 = a.clone();
        a2.push(b'!' as u32);
        assert_eq!(prefill(&mut w, &a2), 0);
        let mut b2 = b.clone();
        b2.push(b'!' as u32);
        assert_eq!(prefill(&mut w, &b2), 0, "B was evicted when A's state was saved");
        assert_eq!(w.slots[0].tokens, a2);
        assert!(w.metrics.slots.load(Ordering::Relaxed) == 1 && w.metrics.slot_bytes.load(Ordering::Relaxed) > 0);
    }

    fn job(prompt: Vec<u32>, max_tokens: usize, logprobs: Option<usize>, echo: bool) -> (Job, mpsc::UnboundedReceiver<Event>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let job = Job {
            prompt,
            sampling: SamplingParams { temperature: 0.0, ..SamplingParams::default() },
            max_tokens,
            stop: Vec::new(),
            split_think: false,
            think_open: false,
            chat: false,
            tools: None,
            grammar: None,
            save_at: None,
            logprobs,
            echo,
            logit_bias: Vec::new(),
            n: 1,
            tx,
        };
        (job, rx)
    }

    #[test]
    fn echo_scores_every_prompt_token() {
        let mut w = worker(8);
        let p = prompt(3, 200);
        // A cached state must not hide prompt tokens from the scorer.
        prefill(&mut w, &p);
        let (j, mut rx) = job(p.clone(), 0, Some(2), true);
        w.job(&j).unwrap();
        let Ok(Event::Prompt { logprobs }) = rx.try_recv() else { panic!("Prompt first") };
        assert_eq!(logprobs.len(), p.len());
        assert!(logprobs[0].logprob.is_nan() && logprobs[0].top.is_empty());
        // Reference: the same model fed one token at a time, as amafloat-run --ppl does.
        let tok = byte_tokenizer(&["<|im_end|>"]);
        let mut m = MockModel::new(tok, EOS, 1 << 16);
        m.feed(&p[..1]).unwrap();
        for (k, &t) in p.iter().enumerate().skip(1) {
            let l = m.logits();
            let want = l[t as usize] - log_softmax_norm(&l);
            assert_eq!(logprobs[k].logprob, want, "token {k}");
            assert_eq!(logprobs[k].top.len(), 2);
            m.feed(&[t]).unwrap();
        }
        assert!(matches!(rx.try_recv(), Ok(Event::End { finish: "length", tokens: 0, .. })), "max_tokens 0: no generation");
        assert!(matches!(rx.try_recv(), Ok(Event::Done { prompt_tokens: 200, completion_tokens: 0, .. })));
        assert_eq!(w.fed, p, "the live state is the whole prompt");
    }

    #[test]
    fn echo_without_logprobs_keeps_the_cache() {
        let mut w = worker(8);
        let p = prompt(1, 100);
        prefill(&mut w, &p);
        let (j, mut rx) = job(p.clone(), 3, None, true);
        w.job(&j).unwrap();
        assert!(matches!(rx.try_recv(), Ok(Event::Prompt { logprobs }) if logprobs.is_empty()));
        assert_eq!(w.metrics.cached_tokens.load(Ordering::Relaxed), 99);
        let mut out = 0;
        while let Ok(ev) = rx.try_recv() {
            if let Event::End { tokens, .. } = ev {
                out = tokens;
            }
        }
        assert!(out > 0, "generates as usual");
    }

    #[test]
    fn detok_holds_partial_utf8() {
        let tok = byte_tokenizer(&["<|im_end|>"]);
        let all: Vec<u32> = tok.encode("a🦀b", false).unwrap().get_ids().iter().copied().chain([EOS]).collect();
        let mut d = Detok::default();
        let pieces: Vec<String> = (1..=all.len()).map(|n| d.push(&tok, &all[..n]).unwrap()).collect();
        assert_eq!(pieces, ["a", "", "", "", "🦀", "b", ""], "the crab only once all 4 bytes are in; EOS is skipped");
        let mut d = Detok { keep_special: true, ..Detok::default() };
        let text: String = (1..=all.len()).map(|n| d.push(&tok, &all[..n]).unwrap()).collect();
        assert_eq!(text, "a🦀b<|im_end|>");
    }
}
