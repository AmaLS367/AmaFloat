//! The worker: owns the model, serves a job per lane (`--parallel`; n choices each, one after
//! the other), keeps the fed tokens and, when the engine can snapshot its state, a few saved
//! conversations.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use amafloat_engine::generation::{GenerationOptions, GenerationSession};
use amafloat_engine::grammar::{Constraint, Grammars};
use amafloat_engine::runtime::Runner;
use amafloat_engine::sampling::{Sampler, SamplingParams};
use amafloat_engine::tools::ToolFormat;
use anyhow::{Context, Result};
use serde_json::Value;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::cache::Cache;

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
    /// Which weights: a `--variant`, or the model's own.
    pub variant: Option<usize>,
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
    pub slot_raw_bytes: AtomicU64,
}

/// A request being served, on a lane of its own.
struct Active {
    job: Job,
    lane: usize,
    /// The choice being generated.
    i: usize,
    stage: Stage,
    /// Tokens, prefill and decode seconds of the finished choices.
    total: usize,
    pf: f64,
    dec: f64,
}

enum Stage {
    Start,
    Prefill { t0: Instant, reuse: usize, save_at: Option<usize> },
    Decode(Box<Decode>),
}

/// What a request wants after its part of a round.
enum Flow {
    More,
    Finished,
    /// The client left.
    Gone,
}

/// Chooses the tokens of an answer. A copy of it guesses the choices ahead (`--bit-split`).
#[derive(Clone)]
struct Pick {
    sampler: Sampler,
    cons: Option<Constraint>,
    /// Constraint state: 0 off, 1 waiting for </think>, 2 on.
    cstate: u8,
    /// No token yet, and the model may still open a thinking block.
    may_think: bool,
    think: Option<(u32, u32)>,
}

impl Pick {
    fn choose(&mut self, l: &mut [f32], bias: &[(u32, f32)], eos: &[u32]) -> Result<u32> {
        for &(id, b) in bias {
            if let Some(x) = l.get_mut(id as usize) {
                *x += b;
            }
        }
        if self.cstate == 2 {
            let keep = self.think.filter(|_| self.may_think).map(|(o, _)| (o, l[o as usize]));
            self.cons.as_mut().unwrap().mask(l, eos)?;
            if let Some((o, v)) = keep {
                l[o as usize] = v;
            }
        }
        Ok(self.sampler.sample(l))
    }

    /// Record the token the answer goes on with (not an end-of-text one).
    fn accept(&mut self, t: u32) -> Result<()> {
        match self.cstate {
            2 if self.may_think && self.think.is_some_and(|(o, _)| o == t) => self.cstate = 1,
            2 => self.cons.as_mut().unwrap().accept(t)?,
            1 if self.think.is_some_and(|(_, c)| c == t) => self.cstate = 2,
            _ => {}
        }
        self.may_think = false;
        self.sampler.accept(t);
        Ok(())
    }

    /// The grammar is complete.
    fn done(&self) -> bool {
        self.cstate == 2 && self.cons.as_ref().is_some_and(|c| c.done())
    }
}

struct Decode {
    t0: Instant,
    t1: Instant,
    reuse: usize,
    pick: Pick,
    need_logits: bool,
    channels: Option<amafloat_engine::chat::Channels>,
    decoder: Detok,
    filter: Filter,
    ids: Vec<u32>,
    lps: Vec<TokLp>,
    /// Speculation: `ahead` = tokens after the current one that the model produced in the same
    /// verify; all but the last of them are already fed.
    session: GenerationSession,
    ahead: VecDeque<u32>,
    /// `next` and `ahead` were chosen by `pick` already (with their log probabilities, if
    /// asked for): nothing to take from the logits.
    chosen: bool,
    ahead_lps: VecDeque<TokLp>,
    /// The model's greedy next token, and the last one sent (to be fed).
    next: u32,
    cur: u32,
}

pub struct Worker {
    pub r: Runner,
    pub tok: Tokenizer,
    pub eos: Vec<u32>,
    pub grammars: Option<Arc<Grammars>>,
    /// <think> and </think> token ids.
    pub think: Option<(u32, u32)>,
    /// Earlier conversations.
    pub cache: Cache,
    pub metrics: Arc<Metrics>,
    /// Speculative decoding of greedy requests (prompt-lookup drafts, `--spec`).
    pub spec: bool,
    /// Tokens fed since the last reset (the live lane's state).
    fed: Vec<u32>,
    /// The same of the other lanes (the live lane's entry: empty), and when each was last given
    /// to a request.
    parked: Vec<Vec<u32>>,
    given: Vec<Instant>,
    live: usize,
    /// The weights the model runs now.
    variant: Option<usize>,
}

/// Do not save states shorter than this (re-prefilling them is cheap).
const MIN_SAVE: usize = 64;
/// A state at most this many tokens past a saved one is not saved as well.
const NEAR: usize = 512;

impl Worker {
    #[allow(clippy::too_many_arguments)]
    pub fn new(r: Runner, tok: Tokenizer, eos: Vec<u32>, grammars: Option<Arc<Grammars>>, max_slots: usize, slot_ram: usize, metrics: Arc<Metrics>) -> Self {
        let think = tok.token_to_id("<think>").zip(tok.token_to_id("</think>"));
        Worker {
            r,
            tok,
            eos,
            grammars,
            think,
            cache: Cache::new(max_slots, slot_ram, metrics.clone()),
            metrics,
            spec: false,
            fed: Vec::new(),
            parked: vec![Vec::new()],
            given: vec![Instant::now()],
            live: 0,
            variant: None,
        }
    }

    /// Serve up to `n` requests at a time (`Runner::enable_lanes`).
    pub fn set_lanes(&mut self, n: usize) {
        self.parked.resize(n, Vec::new());
        self.given.resize(n, Instant::now());
    }

    /// Serve jobs until every sender is gone.
    pub fn run(mut self, jobs: std_mpsc::Receiver<Job>) {
        let mut act: Vec<Active> = Vec::new();
        loop {
            while act.len() < self.parked.len() {
                let job = if act.is_empty() { jobs.recv().ok() } else { jobs.try_recv().ok() };
                match job {
                    Some(j) => {
                        self.metrics.queued.fetch_sub(1, Ordering::Relaxed);
                        self.admit(j, &mut act);
                    }
                    None if act.is_empty() => return,
                    None => break,
                }
            }
            self.turn(&mut act);
        }
    }

    /// Give a job a free lane.
    fn admit(&mut self, job: Job, act: &mut Vec<Active>) {
        self.metrics.processing.fetch_add(1, Ordering::Relaxed);
        self.metrics.requests.fetch_add(1, Ordering::Relaxed);
        let lane = self.pick_lane(&job.prompt, act);
        self.given[lane] = Instant::now();
        act.push(Active { job, lane, i: 0, stage: Stage::Start, total: 0, pf: 0.0, dec: 0.0 });
    }

    /// The free lane that already holds the most of `prompt`; else an empty one, else the one
    /// unused for longest.
    fn pick_lane(&self, prompt: &[u32], act: &[Active]) -> usize {
        let rw = self.r.can_rewind();
        (0..self.parked.len())
            .filter(|&l| act.iter().all(|a| a.lane != l))
            .max_by_key(|&l| {
                let fed = if l == self.live { &self.fed } else { &self.parked[l] };
                let n = Self::usable(fed, prompt, rw.then(|| self.r.rewind_floor(l)));
                // (A shared template header is not worth evicting a conversation.)
                (if n > MIN_SAVE / 2 { n } else { 0 }, fed.is_empty(), std::cmp::Reverse(self.given[l]))
            })
            .expect("a free lane")
    }

    /// Make `lane` the model's (and `fed`'s) live one.
    fn use_lane(&mut self, lane: usize) -> Result<()> {
        if lane != self.live {
            self.r.select(lane)?;
            self.parked[self.live] = std::mem::take(&mut self.fed);
            self.fed = std::mem::take(&mut self.parked[lane]);
            self.live = lane;
        }
        Ok(())
    }

    fn fed_mut(&mut self, lane: usize) -> &mut Vec<u32> {
        if lane == self.live { &mut self.fed } else { &mut self.parked[lane] }
    }

    /// One round: a prompt chunk of the oldest request still in prefill, then a token (or a
    /// verified run) for every request that generates.
    fn turn(&mut self, act: &mut Vec<Active>) {
        if let Some(a) = act.iter_mut().find(|a| !matches!(a.stage, Stage::Decode(_))) {
            let lane = a.lane;
            let f = self.prefill_turn(a);
            self.settle(act, lane, f);
        }
        let mut feeds: Vec<(usize, u32)> = act.iter().filter_map(|a| if let Stage::Decode(d) = &a.stage { Some((a.lane, d.cur)) } else { None }).collect();
        // --bit-split: the lanes with tokens checked ahead use them up first, so that the next
        // check (the slow part) is one for all.
        let ready: Vec<_> = feeds.iter().copied().filter(|&(l, t)| self.r.batch_ready(l, t)).collect();
        if !ready.is_empty() {
            feeds = ready;
        }
        match feeds[..] {
            [] => {}
            [(lane, t)] => {
                let a = act.iter_mut().find(|a| a.lane == lane).unwrap();
                let f = self.step_one(a, t).and_then(|()| self.emit(a, false));
                self.settle(act, lane, f);
            }
            _ => match self.r.batch_step(&feeds) {
                Ok(next) => {
                    for (&(lane, t), n) in feeds.iter().zip(next) {
                        self.fed_mut(lane).push(t);
                        let a = act.iter_mut().find(|a| a.lane == lane).unwrap();
                        let Stage::Decode(d) = &mut a.stage else { unreachable!() };
                        d.next = n;
                        d.chosen = false;
                        if !d.need_logits {
                            d.session.observe(n);
                        }
                        let f = self.emit(a, true);
                        self.settle(act, lane, f);
                    }
                }
                Err(e) => {
                    for &(lane, _) in &feeds {
                        self.settle(act, lane, Err(anyhow::anyhow!("{e:#}")));
                    }
                }
            },
        }
    }

    /// The token after `t` (just sent) for the only request that generates.
    fn step_one(&mut self, a: &mut Active, t: u32) -> Result<()> {
        self.use_lane(a.lane)?;
        let Stage::Decode(d) = &mut a.stage else { unreachable!() };
        // Choose with a copy of the state: --bit-split only guesses with it (same random
        // numbers as the real choice), after a speculative step it becomes the real one.
        let spec = d.session.speculates();
        let (pick, eos, bias) = (&d.pick, &self.eos, &a.job.logit_bias);
        let (mut ahead, mut lps, mut end, mut failed) = (None::<Pick>, VecDeque::new(), false, None);
        let logprobs = a.job.logprobs.filter(|_| spec);
        let tok = &self.tok;
        let mut choose = |l: &mut [f32]| {
            let p = ahead.get_or_insert_with(|| pick.clone());
            if end || p.done() {
                return None;
            }
            let raw = logprobs.map(|k| (log_softmax_norm(l), k, l.to_vec()));
            let t = p.choose(l, bias, eos).map_err(|e| failed = Some(e)).ok()?;
            end = eos.contains(&t);
            if end {
                return spec.then_some(t);
            }
            if let Some((lse, k, raw)) = raw {
                lps.push_back(token_lp(tok, &raw, lse, t, k));
            }
            p.accept(t).map_err(|e| failed = Some(e)).ok()?;
            Some(t)
        };
        let most = a.job.max_tokens.saturating_sub(d.ids.len());
        let got = d.session.advance(&mut self.r, t, self.fed.len(), most, if d.need_logits { Some(&mut choose) } else { None })?;
        d.next = got.tokens[0];
        d.ahead.extend(&got.tokens[1..]);
        d.chosen = got.chosen;
        self.fed.push(t);
        if got.chosen {
            if let Some(e) = failed {
                return Err(e);
            }
            d.pick = ahead.context("a speculative step chose no token")?;
            d.ahead_lps = lps;
        }
        Ok(())
    }

    /// After a request's part of a round: go on, start its next choice, or take it out.
    fn settle(&mut self, act: &mut Vec<Active>, lane: usize, f: Result<Flow>) {
        let k = act.iter().position(|a| a.lane == lane).unwrap();
        let a = &mut act[k];
        match f {
            Ok(Flow::More) => return,
            Ok(Flow::Finished) => {
                a.i += 1;
                a.stage = Stage::Start;
                if a.i < a.job.n {
                    return;
                }
                let m = &self.metrics;
                m.prompt_tokens.fetch_add(a.job.prompt.len() as u64, Ordering::Relaxed);
                m.gen_tokens.fetch_add(a.total as u64, Ordering::Relaxed);
                m.prompt_us.fetch_add((a.pf * 1e6) as u64, Ordering::Relaxed);
                m.gen_us.fetch_add((a.dec * 1e6) as u64, Ordering::Relaxed);
                let _ = a.job.tx.send(Event::Done { prompt_tokens: a.job.prompt.len(), completion_tokens: a.total, prompt_secs: a.pf, gen_secs: a.dec });
            }
            Ok(Flow::Gone) => {}
            Err(e) => {
                eprintln!("generation failed: {e:#}");
                // The lane's state is unknown now: start over next time.
                if self.use_lane(lane).is_ok() {
                    let _ = self.r.reset();
                }
                self.fed_mut(lane).clear();
                let _ = a.job.tx.send(Event::Error(format!("{e:#}")));
            }
        }
        act.remove(k);
        self.metrics.processing.fetch_sub(1, Ordering::Relaxed);
    }

    /// How many leading tokens of `prompt` a state holding `have` can keep (at least one
    /// prompt token is always fed, for the logits). `rewind`: the first position it can go back to.
    fn usable(have: &[u32], prompt: &[u32], rewind: Option<usize>) -> usize {
        let lcp = have.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
        if rewind.is_some_and(|floor| lcp >= floor) || lcp == have.len() { lcp } else { 0 }
    }

    /// Save the live state as a slot (if it is worth it and fits). `advance`: a
    /// checkpoint of the conversation; it replaces the saved states it extends.
    fn stash(&mut self, advance: bool) -> Result<()> {
        if !self.cache.enabled() || self.fed.len() < MIN_SAVE || !self.r.can_snapshot() {
            return Ok(());
        }
        if advance {
            self.cache.drop_prefixes(&self.fed, self.variant);
        } else if self.cache.has_near(&self.fed, self.variant, NEAR) {
            // A saved state that this one only extends a little (the answer after a
            // saved conversation) is enough.
            return Ok(());
        }
        let snap = self.r.save()?;
        self.cache.save(self.fed.clone(), self.variant, snap);
        Ok(())
    }

    /// Bring the model to the longest reusable prefix of `prompt`; returns its length.
    fn prepare(&mut self, prompt: &[u32]) -> Result<usize> {
        self.cache.pause(true);
        let n = self.switch(prompt);
        self.cache.pause(false);
        n
    }

    fn switch(&mut self, prompt: &[u32]) -> Result<usize> {
        let rw = self.r.can_rewind();
        let live = Self::usable(&self.fed, prompt, rw.then(|| self.r.rewind_floor(self.live)));
        let v = self.variant;
        let best = self.cache.best(v, |t, floor| Self::usable(t, prompt, rw.then_some(floor)));
        if let Some(n) = best
            && n > live + MIN_SAVE / 2
        {
            if self.fed.len() > live {
                self.stash(false)?;
            }
            // The stash may have evicted entries: find the slot again.
            if let Some(hit) = self.cache.find(v, |t, floor| Self::usable(t, prompt, rw.then_some(floor)) == n) {
                if let Err(e) = self.r.restore(&hit.snap) {
                    // The model's state may be half replaced: drop the entry, run the prompt anew.
                    eprintln!("saved conversation dropped: {e:#}");
                    self.cache.remove(hit.id);
                    self.fed.clear();
                    self.r.reset()?;
                    return Ok(0);
                }
                self.fed = hit.tokens;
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

    /// One prompt chunk of a choice (its first: also find what can be reused). After the last
    /// one, the choice's first token.
    fn prefill_turn(&mut self, a: &mut Active) -> Result<Flow> {
        self.use_lane(a.lane)?;
        let job = &a.job;
        if job.tx.is_closed() {
            return Ok(Flow::Gone);
        }
        if let Stage::Start = a.stage {
            let t0 = Instant::now();
            // Prompt log probabilities need the logits after every prompt token: start over.
            let score = job.echo && job.logprobs.is_some() && a.i == 0;
            if job.variant != self.variant {
                // Keep the conversation: the switch clears the model's state.
                self.stash(false)?;
                self.r.set_variant(job.variant)?;
                self.variant = job.variant;
                self.fed.clear();
            }
            let reuse = self.prepare(if score { &[] } else { &job.prompt })?;
            if a.i == 0 {
                self.metrics.cached_tokens.fetch_add(reuse as u64, Ordering::Relaxed);
            }
            // An engine that cannot rewind, or not over a long answer: save the state where the
            // next turn (or another choice, or a regenerated answer) will start from.
            let at = job.save_at.unwrap_or(job.prompt.len() - 1);
            let far = !self.r.can_rewind() || self.r.rewind_reach().is_some_and(|n| at > n);
            let save = far && self.r.can_snapshot() && at > reuse && at >= MIN_SAVE;
            if score {
                let next = self.score(job, save.then_some(at))?;
                let Some(next) = next else { return Ok(Flow::Gone) };
                return self.start_decode(a, t0, reuse, next);
            }
            if job.echo && a.i == 0 {
                let _ = job.tx.send(Event::Prompt { logprobs: Vec::new() });
            }
            a.stage = Stage::Prefill { t0, reuse, save_at: save.then_some(at) };
        }
        let Stage::Prefill { t0, reuse, save_at } = a.stage else { unreachable!() };
        let (done, len) = (self.fed.len(), job.prompt.len());
        if save_at == Some(done) {
            self.stash(true)?;
        }
        // Chunks end at the state to save.
        let end = save_at.filter(|&s| s > done).unwrap_or(len).min(done + self.r.prompt_chunk());
        let chunk = &job.prompt[done..end];
        let next = self.r.feed(chunk)?;
        self.fed.extend_from_slice(chunk);
        if end < len { Ok(Flow::More) } else { self.start_decode(a, t0, reuse, next) }
    }

    /// Feed the prompt one token at a time, like `amafloat-run --ppl` (the same logits it
    /// scores), and send its log probabilities. The other requests wait. None: client gone.
    fn score(&mut self, job: &Job, save_at: Option<usize>) -> Result<Option<u32>> {
        let k = job.logprobs.unwrap_or(0);
        let mut next = 0;
        let mut lps = Vec::with_capacity(job.prompt.len());
        for (j, &t) in job.prompt.iter().enumerate() {
            if job.tx.is_closed() {
                return Ok(None);
            }
            if save_at == Some(j) {
                self.stash(true)?;
            }
            if j == 0 {
                lps.push(TokLp { text: self.tok.decode(&[t], false).unwrap_or_default(), logprob: f32::NAN, top: Vec::new() });
            } else {
                let l = self.r.logits()?;
                lps.push(token_lp(&self.tok, &l, log_softmax_norm(&l), t, k));
            }
            next = self.r.feed(&[t])?;
            self.fed.push(t);
        }
        let _ = job.tx.send(Event::Prompt { logprobs: lps });
        Ok(Some(next))
    }

    /// The prompt is in (on the live lane): set up generation and send the first token.
    fn start_decode(&mut self, a: &mut Active, t0: Instant, reuse: usize, next: u32) -> Result<Flow> {
        let (job, i) = (&a.job, a.i);
        let t1 = Instant::now();
        if job.max_tokens == 0 {
            // Prompt only (scoring with echo): nothing to generate.
            let _ = job.tx.send(Event::End { i, finish: "length", tokens: 0 });
            a.pf += (t1 - t0).as_secs_f64();
            return Ok(Flow::Finished);
        }
        let mut sp = job.sampling.clone();
        sp.seed = sp.seed.wrapping_add(i as u64);
        let sampler = Sampler::new(sp, &job.prompt);
        let cons: Option<Constraint> = match (&job.grammar, &self.grammars) {
            (Some(g), Some(gs)) => Some(gs.lark(g)?),
            _ => None,
        };
        let cstate = match (&cons, self.think) {
            (None, _) => 0,
            (Some(_), Some(_)) if job.think_open => 1,
            _ => 2,
        };
        let need_logits = !sampler.is_greedy() || cons.is_some() || job.logprobs.is_some() || !job.logit_bias.is_empty();
        // Muse Glimmer: addressed messages, read with their markup and turned into <think> + answer.
        let channels = amafloat_engine::chat::Channels::for_tokenizer(&self.tok).filter(|_| job.chat);
        let keep_special = channels.is_some() || job.tools.as_ref().is_some_and(|(f, _)| f.keeps_special());
        let decoder = Detok { keep_special, ..Detok::default() };
        let mut filter = Filter::new(job.stop.clone(), job.split_think, job.think_open);
        filter.tool_open = job.tools.as_ref().map(|(f, _)| f.open());
        let session = GenerationSession::new(&mut self.r, &self.fed, next, GenerationOptions { speculate: self.spec, need_logits, ..Default::default() });
        a.stage = Stage::Decode(Box::new(Decode {
            t0,
            t1,
            reuse,
            pick: Pick { sampler, cons, cstate, may_think: !job.think_open, think: self.think },
            need_logits,
            channels,
            decoder,
            filter,
            ids: Vec::new(),
            lps: Vec::new(),
            session,
            ahead: VecDeque::new(),
            chosen: false,
            ahead_lps: VecDeque::new(),
            next,
            cur: next,
        }));
        self.emit(a, false)
    }

    /// Sample (or take) the next token and send its text, for as long as no model step is
    /// needed: `More` leaves the token to feed in `cur`. `batched`: the logits are the lane's
    /// of the last batch step, else the live lane's.
    fn emit(&mut self, a: &mut Active, batched: bool) -> Result<Flow> {
        let ctx = self.r.context();
        let (job, i, lane) = (&a.job, a.i, a.lane);
        let Stage::Decode(d) = &mut a.stage else { unreachable!() };
        let mut finish;
        loop {
            let picked = d.chosen;
            let t = if picked {
                if !self.eos.contains(&d.next) {
                    d.lps.extend(d.ahead_lps.pop_front());
                }
                d.next
            } else if d.need_logits {
                let mut l = if batched { self.r.batch_logits(lane)? } else { self.r.logits()? };
                let lp = job.logprobs.map(|k| (log_softmax_norm(&l), k, l.clone()));
                let t = d.pick.choose(&mut l, &job.logit_bias, &self.eos)?;
                if let Some((lse, k, raw)) = lp
                    && !self.eos.contains(&t)
                {
                    d.lps.push(token_lp(&self.tok, &raw, lse, t, k));
                }
                t
            } else {
                d.next
            };
            d.cur = t;
            if self.eos.contains(&t) {
                finish = "stop";
                break;
            }
            if !picked {
                d.pick.accept(t)?;
                if d.need_logits {
                    d.session.observe(t);
                }
            }
            d.ids.push(t);
            let mut piece = d.decoder.push(&self.tok, &d.ids)?;
            if let Some(c) = d.channels.as_mut() {
                piece = c.push_think(&piece, false);
            }
            let (content, reasoning) = d.filter.push(&piece, false);
            if (!content.is_empty() || !reasoning.is_empty())
                && job.tx.send(Event::Delta { i, content, reasoning, logprobs: std::mem::take(&mut d.lps) }).is_err()
            {
                return Ok(Flow::Gone);
            }
            if d.filter.stopped || (d.ahead.is_empty() && d.pick.done()) {
                finish = "stop";
                break;
            }
            let fed = if lane == self.live { &mut self.fed } else { &mut self.parked[lane] };
            if d.ids.len() >= job.max_tokens || fed.len() >= ctx {
                finish = "length";
                break;
            }
            let Some(n) = d.ahead.pop_front() else { return Ok(Flow::More) };
            d.next = n; // t was fed by the verify that produced it
            fed.push(t);
        }
        if !d.ahead.is_empty() {
            // Stopped inside a verified run: the model has seen the current token and all but
            // the last of the ones after it.
            let n = d.ahead.len() - 1;
            let fed = if lane == self.live { &mut self.fed } else { &mut self.parked[lane] };
            fed.push(d.cur);
            fed.extend(d.ahead.iter().take(n));
        }
        let rest = d.channels.as_mut().map_or_else(String::new, |c| c.push_think("", true));
        let (mut content, reasoning) = d.filter.push(&rest, true);
        let mut calls = Vec::new();
        if let (Some(text), Some((fmt, tools))) = (d.filter.tool.take(), &job.tools) {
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
        if !content.is_empty() || !reasoning.is_empty() || !d.lps.is_empty() {
            let _ = job.tx.send(Event::Delta { i, content, reasoning, logprobs: std::mem::take(&mut d.lps) });
        }
        let n_calls = calls.len();
        if !calls.is_empty() {
            let _ = job.tx.send(Event::ToolCalls { i, calls });
        }
        let _ = job.tx.send(Event::End { i, finish, tokens: d.ids.len() });
        let (pf, dec) = ((d.t1 - d.t0).as_secs_f64(), d.t1.elapsed().as_secs_f64());
        let spec =
            d.session.decoder().filter(|d| d.verifies > 0).map_or(String::new(), |d| format!(", spec {:.2} tok/verify", d.verified as f64 / d.verifies as f64));
        println!(
            "request: prompt {} tok ({} cached), prefill {:.1} tok/s; {} tok out, {:.1} tok/s{spec}; {finish}{}",
            job.prompt.len(),
            d.reuse,
            (job.prompt.len() - d.reuse) as f64 / pf.max(1e-9),
            d.ids.len(),
            d.ids.len() as f64 / dec.max(1e-9),
            if n_calls > 0 { format!(" ({n_calls} calls)") } else { String::new() }
        );
        a.total += d.ids.len();
        a.pf += pf;
        a.dec += dec;
        Ok(Flow::Finished)
    }
}

/// Token `t`'s log probability, with the `k` most likely ones.
fn token_lp(tok: &Tokenizer, raw: &[f32], lse: f32, t: u32, k: usize) -> TokLp {
    let text = |id: u32| tok.decode(&[id], false).unwrap_or_default();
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

/// log-sum-exp of the logits.
fn log_softmax_norm(l: &[f32]) -> f32 {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f64 = l.iter().map(|&x| ((x - m) as f64).exp()).sum();
    m + s.ln() as f32
}

mod filter;
pub use filter::{Detok, Filter, THINK_OPEN};

#[cfg(test)]
mod tests;
