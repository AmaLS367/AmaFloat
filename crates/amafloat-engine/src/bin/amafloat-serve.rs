//! OpenAI-compatible HTTP server over the AmaFloat engines: `/v1/chat/completions`,
//! `/v1/completions` (both with SSE streaming), `/v1/models`, `/health`.
//!
//! One worker thread owns the model and serves requests one at a time. It keeps the
//! tokens it has fed: a request whose prompt extends them (the next turn of the same
//! chat) only prefills the new part.

use std::sync::Arc;
use std::sync::mpsc as std_mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use amafloat_engine::chat::{ChatTemplate, content_text, normalize_roles};
use amafloat_engine::runtime::{self, EngineArgs, Runner};
use amafloat_engine::sampling::{Sampler, SamplingParams};
use amafloat_engine::tools::ToolFormat;
use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{Parser, ValueEnum};
use futures_util::stream::{self, Stream, StreamExt};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;
use tower_http::cors::CorsLayer;

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum ReasoningFormat {
    /// Text between <think> and </think> goes to `reasoning_content`.
    Deepseek,
    /// Leave the thinking in `content`.
    None,
}

#[derive(Parser)]
#[command(about = "OpenAI-compatible server for AmaFloat models")]
struct Args {
    #[command(flatten)]
    engine: EngineArgs,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Model id reported by /v1/models (default: the model directory's name).
    #[arg(long)]
    alias: Option<String>,
    /// Require `Authorization: Bearer <key>`.
    #[arg(long)]
    api_key: Option<String>,
    /// Default chat template variables, as JSON, e.g. '{"enable_thinking": true}'.
    /// Requests can override them with `chat_template_kwargs`.
    #[arg(long, default_value = "{}")]
    chat_template_kwargs: String,
    #[arg(long, value_enum, default_value_t = ReasoningFormat::Deepseek)]
    reasoning_format: ReasoningFormat,
}

/// A generation request for the worker.
struct Job {
    prompt: Vec<u32>,
    sampling: SamplingParams,
    max_tokens: usize,
    stop: Vec<String>,
    /// Split <think>...</think> into reasoning; `think_open`: the prompt already opened it.
    split_think: bool,
    think_open: bool,
    /// Parse tool calls in this format; the request's tool list.
    tools: Option<(ToolFormat, Value)>,
    tx: mpsc::UnboundedSender<Event>,
}

enum Event {
    Delta { content: String, reasoning: String },
    /// OpenAI `tool_calls` (sent once, before `Done`).
    ToolCalls(Vec<Value>),
    Done { finish: &'static str, prompt_tokens: usize, completion_tokens: usize },
    Error(String),
}

struct AppState {
    jobs: std::sync::Mutex<std_mpsc::Sender<Job>>,
    tok: Tokenizer,
    template: Option<ChatTemplate>,
    model_type: String,
    model_id: String,
    context: usize,
    api_key: Option<String>,
    template_kwargs: Map<String, Value>,
    reasoning: ReasoningFormat,
    /// generation_config.json sampling defaults.
    defaults: SamplingParams,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let template_kwargs: Map<String, Value> = serde_json::from_str(&a.chat_template_kwargs).context("--chat-template-kwargs")?;
    let model_id = a.alias.clone().unwrap_or_else(|| {
        a.engine.model.canonicalize().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "amafloat".into())
    });
    let defaults = generation_defaults(&a.engine.model);

    // The worker loads the model and owns it (the CUDA state stays on its thread).
    let (job_tx, job_rx) = std_mpsc::channel::<Job>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<(Tokenizer, String, usize, Vec<u32>)>>();
    let engine = a.engine;
    let model_dir = engine.model.clone();
    let worker_dir = model_dir.clone();
    std::thread::spawn(move || {
        let t0 = Instant::now();
        let loaded = match runtime::load(&engine) {
            Ok(l) => l,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let runtime::Loaded { runner: mut r, tok, model_type, weights, .. } = loaded;
        println!("weights: {}", weights.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
        // Warm-up: CUDA graph capture, megakernel load.
        // 16 tokens: also sets up batched prefill (buffers, cuBLAS).
        let warm = r.feed(&[0; 16]).and_then(|_| r.reset()).and_then(|_| r.sync());
        if let Err(e) = warm {
            let _ = ready_tx.send(Err(e));
            return;
        }
        println!("load: {:.2}s", t0.elapsed().as_secs_f64());
        let eos = runtime::eos_ids(&tok, &worker_dir);
        let _ = ready_tx.send(Ok((tok.clone(), model_type, r.context(), eos.clone())));
        worker(r, tok, eos, job_rx);
    });
    let (tok, model_type, context, _eos) = ready_rx.recv().context("worker died")??;

    let template = match ChatTemplate::from_dir(&model_dir, &tok, &model_type) {
        Ok(t) => {
            println!("chat template: {}", t.source);
            Some(t)
        }
        Err(e) => {
            println!("no chat template ({e:#}): /v1/chat/completions disabled");
            None
        }
    };
    let state = Arc::new(AppState {
        jobs: std::sync::Mutex::new(job_tx),
        tok,
        template,
        model_type,
        model_id,
        context,
        api_key: a.api_key,
        template_kwargs,
        reasoning: a.reasoning_format,
        defaults,
    });

    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/apply-template", post(apply_template))
        .layer(DefaultBodyLimit::max(64 << 20))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let addr = format!("{}:{}", a.host, a.port);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("bind {addr}"))?;
        println!("listening on http://{addr}/v1");
        axum::serve(listener, app).await?;
        anyhow::Ok(())
    })
}

/// Sampling defaults from generation_config.json (greedy when it says `do_sample: false`).
fn generation_defaults(dir: &std::path::Path) -> SamplingParams {
    let mut p = SamplingParams::default();
    let Some(g) = std::fs::read(dir.join("generation_config.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else {
        return p;
    };
    if let Some(t) = g["temperature"].as_f64() {
        p.temperature = t as f32;
    }
    if let Some(t) = g["top_k"].as_u64() {
        p.top_k = t as usize;
    }
    if let Some(t) = g["top_p"].as_f64() {
        p.top_p = t as f32;
    }
    if let Some(t) = g["min_p"].as_f64() {
        p.min_p = t as f32;
    }
    if let Some(t) = g["repetition_penalty"].as_f64() {
        p.repetition_penalty = t as f32;
    }
    if g["do_sample"] == false {
        p.temperature = 0.0;
    }
    p
}

// ---------------------------------------------------------------------------
// Worker

fn worker(mut r: Runner, tok: Tokenizer, eos: Vec<u32>, jobs: std_mpsc::Receiver<Job>) {
    // Tokens fed since the last reset.
    let mut fed: Vec<u32> = Vec::new();
    while let Ok(job) = jobs.recv() {
        let tx = job.tx.clone();
        if let Err(e) = generate(&mut r, &tok, &eos, &mut fed, job) {
            eprintln!("generation failed: {e:#}");
            // The state is unknown now: start over next time.
            fed.clear();
            let _ = r.reset();
            let _ = tx.send(Event::Error(format!("{e:#}")));
        }
    }
}

fn generate(r: &mut Runner, tok: &Tokenizer, eos: &[u32], fed: &mut Vec<u32>, job: Job) -> Result<()> {
    let ctx = r.context();
    let t0 = Instant::now();
    let reuse = if fed.len() < job.prompt.len() && job.prompt.starts_with(fed) {
        fed.len()
    } else {
        r.reset()?;
        fed.clear();
        0
    };
    // Prefill in chunks, stopping if the client goes away.
    let mut next = 0;
    for chunk in job.prompt[reuse..].chunks(512) {
        if job.tx.is_closed() {
            return Ok(());
        }
        next = r.feed(chunk)?;
        fed.extend_from_slice(chunk);
    }
    let t1 = Instant::now();

    let mut sampler = Sampler::new(job.sampling, &job.prompt);
    let greedy = sampler.is_greedy();
    let mut decoder = Detok { keep_special: job.tools.as_ref().is_some_and(|(f, _)| f.keeps_special()), ..Detok::default() };
    let mut filter = Filter::new(job.stop, job.split_think, job.think_open);
    filter.tool_open = job.tools.as_ref().map(|(f, _)| f.open());
    let mut ids: Vec<u32> = Vec::new();
    let mut t = if greedy { next } else { sampler.sample(&mut r.logits()?) };
    let finish = loop {
        if eos.contains(&t) {
            break "stop";
        }
        ids.push(t);
        sampler.accept(t);
        let piece = decoder.push(tok, &ids)?;
        let (content, reasoning) = filter.push(&piece, false);
        if (!content.is_empty() || !reasoning.is_empty()) && job.tx.send(Event::Delta { content, reasoning }).is_err() {
            return Ok(()); // client gone
        }
        if filter.stopped {
            break "stop";
        }
        if ids.len() >= job.max_tokens || fed.len() >= ctx {
            break "length";
        }
        next = r.feed(&[t])?;
        fed.push(t);
        t = if greedy { next } else { sampler.sample(&mut r.logits()?) };
    };
    let (mut content, reasoning) = filter.push("", true);
    let mut finish = finish;
    let mut calls = Vec::new();
    if let (Some(text), Some((fmt, tools))) = (filter.tool.take(), &job.tools) {
        match fmt.parse(&text, tools) {
            Some((parsed, rest)) => {
                let id = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
                calls = parsed
                    .into_iter()
                    .enumerate()
                    .map(|(i, c)| json!({"id": format!("call_{id:x}{i}"), "type": "function",
                                         "function": {"name": c.name, "arguments": c.arguments.to_string()}}))
                    .collect();
                content.push_str(rest.trim_end());
                finish = "tool_calls";
            }
            // Not a well-formed call: the client gets the text.
            None => content.push_str(&text),
        }
    }
    if !content.is_empty() || !reasoning.is_empty() {
        let _ = job.tx.send(Event::Delta { content, reasoning });
    }
    let n_calls = calls.len();
    if !calls.is_empty() {
        let _ = job.tx.send(Event::ToolCalls(calls));
    }
    let _ = job.tx.send(Event::Done { finish, prompt_tokens: job.prompt.len(), completion_tokens: ids.len() });
    let (pf, dec) = ((t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
    println!(
        "request: prompt {} tok ({} cached), prefill {:.1} tok/s; {} tok out, {:.1} tok/s; {finish}{}",
        job.prompt.len(),
        reuse,
        (job.prompt.len() - reuse) as f64 / pf.max(1e-9),
        ids.len(),
        ids.len() as f64 / dec.max(1e-9),
        if n_calls > 0 { format!(" ({n_calls} calls)") } else { String::new() }
    );
    Ok(())
}

/// Incremental detokenization: decodes a window of recent tokens and returns the new
/// text once it is complete UTF-8.
#[derive(Default)]
struct Detok {
    prefix: usize,
    read: usize,
    keep_special: bool,
}

impl Detok {
    fn push(&mut self, tok: &Tokenizer, ids: &[u32]) -> Result<String> {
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
struct Filter {
    buf: String,
    stop: Vec<String>,
    split_think: bool,
    in_think: bool,
    /// Nothing emitted yet (a leading <think> is still possible).
    at_start: bool,
    stopped: bool,
    /// The text that opens a tool call; from there on the output is collected in `tool`.
    tool_open: Option<&'static str>,
    tool: Option<String>,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

impl Filter {
    fn new(stop: Vec<String>, split_think: bool, think_open: bool) -> Self {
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

    fn push(&mut self, piece: &str, last: bool) -> (String, String) {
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

// ---------------------------------------------------------------------------
// HTTP

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let ty = if self.0 == StatusCode::UNAUTHORIZED { "authentication_error" } else if self.0.is_client_error() { "invalid_request_error" } else { "server_error" };
        (self.0, Json(json!({"error": {"message": self.1, "type": ty, "code": self.0.as_u16()}}))).into_response()
    }
}

fn bad(msg: impl std::fmt::Display) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.to_string())
}

fn check_key(s: &AppState, h: &HeaderMap) -> Result<(), ApiError> {
    let Some(key) = &s.api_key else { return Ok(()) };
    let got = h.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
    if got == Some(key.as_str()) { Ok(()) } else { Err(ApiError(StatusCode::UNAUTHORIZED, "invalid API key".into())) }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

async fn models(State(s): State<Arc<AppState>>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    Ok(Json(json!({
        "object": "list",
        "data": [{"id": s.model_id, "object": "model", "created": now(), "owned_by": "amafloat",
                  "meta": {"n_ctx": s.context, "model_type": s.model_type}}]
    })))
}

/// Request fields shared by both endpoints.
struct Common {
    sampling: SamplingParams,
    max_tokens: usize,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
}

fn common(s: &AppState, b: &Value, prompt_len: usize) -> Result<Common, ApiError> {
    let mut p = s.defaults.clone();
    let f = |k: &str| b[k].as_f64().map(|x| x as f32);
    if let Some(x) = f("temperature") {
        p.temperature = x;
    }
    if let Some(x) = f("top_p") {
        p.top_p = x;
    }
    if let Some(x) = b["top_k"].as_i64() {
        p.top_k = x.max(0) as usize;
    }
    if let Some(x) = f("min_p") {
        p.min_p = x;
    }
    if let Some(x) = f("repetition_penalty") {
        p.repetition_penalty = x;
    }
    if let Some(x) = f("presence_penalty") {
        p.presence_penalty = x;
    }
    if let Some(x) = f("frequency_penalty") {
        p.frequency_penalty = x;
    }
    p.seed = b["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1));
    if prompt_len >= s.context {
        return Err(bad(format!("prompt has {prompt_len} tokens; the context is {}", s.context)));
    }
    let room = s.context - prompt_len;
    let max_tokens = b["max_completion_tokens"].as_u64().or(b["max_tokens"].as_u64()).map_or(room, |m| (m as usize).min(room));
    let stop = match &b["stop"] {
        Value::String(x) => vec![x.clone()],
        Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    };
    Ok(Common {
        sampling: p,
        max_tokens,
        stop,
        stream: b["stream"].as_bool().unwrap_or(false),
        include_usage: b["stream_options"]["include_usage"].as_bool().unwrap_or(false),
    })
}

fn submit(s: &AppState, job: Job) -> Result<(), ApiError> {
    s.jobs.lock().unwrap().send(job).map_err(|_| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "model worker stopped".into()))
}

fn usage(p: usize, c: usize) -> Value {
    json!({"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c})
}

fn request_id(prefix: &str) -> String {
    format!("{prefix}-{:x}", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0))
}

/// The prompt text of a chat request, and the tools to parse calls to (when the request
/// has tools and the template's call format is one we parse).
fn render_chat(s: &AppState, b: &Value) -> Result<(String, Option<(ToolFormat, Value)>), ApiError> {
    let template = s.template.as_ref().ok_or_else(|| bad("this model has no chat template; use /v1/completions"))?;
    let msgs = b["messages"].as_array().filter(|m| !m.is_empty()).ok_or_else(|| bad("`messages` must be a non-empty array"))?;
    let mut norm = Vec::with_capacity(msgs.len());
    for m in msgs {
        let mut m = m.as_object().cloned().ok_or_else(|| bad("each message must be an object"))?;
        let text = content_text(m.get("content").unwrap_or(&Value::Null)).map_err(bad)?;
        m.insert("content".into(), Value::String(text));
        if m.get("role").and_then(|r| r.as_str()) == Some("developer") {
            m.insert("role".into(), "system".into());
        }
        // Templates want the arguments of earlier calls as an object; OpenAI sends a string.
        if let Some(Value::Array(calls)) = m.get_mut("tool_calls") {
            for c in calls {
                if let Some(a) = c["function"].get_mut("arguments")
                    && let Some(obj) = a.as_str().and_then(|t| serde_json::from_str::<Value>(t).ok())
                {
                    *a = obj;
                }
            }
        }
        norm.push(Value::Object(m));
    }
    let mut kwargs = s.template_kwargs.clone();
    if let Some(k) = b["chat_template_kwargs"].as_object() {
        kwargs.extend(k.clone());
    }
    let tools = b["tools"].as_array().filter(|t| !t.is_empty() && b["tool_choice"] != "none").map(|t| Value::Array(t.clone()));
    let text = match template.render(&Value::Array(norm.clone()), tools.as_ref(), &kwargs) {
        Ok(t) => t,
        // A strict template (system message placement, role alternation): retry with the
        // roles rearranged the way most templates accept, keep the first error otherwise.
        Err(e) => template.render(&Value::Array(normalize_roles(&norm)), tools.as_ref(), &kwargs).map_err(|_| bad(e))?,
    };
    Ok((text, template.tool_format.zip(tools)))
}

/// llama.cpp's `/apply-template`: the rendered prompt, without generating.
async fn apply_template(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    Ok(Json(json!({"prompt": render_chat(&s, &b)?.0})))
}

async fn chat_completions(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Response, ApiError> {
    check_key(&s, &h)?;
    let (text, tools) = render_chat(&s, &b)?;
    let prompt = runtime::encode_with(&s.tok, &text, &s.model_type, false).map_err(bad)?;
    let c = common(&s, &b, prompt.len())?;
    let split = s.reasoning == ReasoningFormat::Deepseek;
    let think_open = split && text.trim_end().ends_with(THINK_OPEN);
    let (tx, rx) = mpsc::unbounded_channel();
    submit(&s, Job { prompt, sampling: c.sampling, max_tokens: c.max_tokens, stop: c.stop, split_think: split, think_open, tools, tx })?;

    let id = request_id("chatcmpl");
    let (model, created) = (s.model_id.clone(), now());
    if !c.stream {
        let (content, reasoning, calls, finish, pt, ct) = collect(rx).await?;
        let mut msg = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = reasoning.into();
        }
        if !calls.is_empty() {
            if msg["content"] == "" {
                msg["content"] = Value::Null;
            }
            msg["tool_calls"] = Value::Array(calls);
        }
        return Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage(pt, ct),
        }))
        .into_response());
    }
    let chunk = move |delta: Value, finish: Option<&str>| {
        json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    let first = chunk(json!({"role": "assistant", "content": ""}), None);
    let usage_chunk = {
        let c2 = chunk.clone();
        move |p, n| {
            let mut v = c2(json!({}), None);
            v["choices"] = json!([]);
            v["usage"] = usage(p, n);
            v
        }
    };
    let body = sse(rx, first, c.include_usage, move |ev| match ev {
        Event::Delta { content, reasoning } => {
            let mut d = Map::new();
            if !reasoning.is_empty() {
                d.insert("reasoning_content".into(), reasoning.into());
            }
            if !content.is_empty() {
                d.insert("content".into(), content.into());
            }
            vec![chunk(Value::Object(d), None)]
        }
        Event::ToolCalls(calls) => {
            let calls: Vec<Value> = calls
                .into_iter()
                .enumerate()
                .map(|(i, mut c)| {
                    c["index"] = i.into();
                    c
                })
                .collect();
            vec![chunk(json!({"tool_calls": calls}), None)]
        }
        Event::Done { finish, .. } => vec![chunk(json!({}), Some(finish))],
        Event::Error(_) => vec![],
    }, usage_chunk);
    Ok(Sse::new(body).keep_alive(KeepAlive::default()).into_response())
}

async fn completions(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Response, ApiError> {
    check_key(&s, &h)?;
    let text = match &b["prompt"] {
        Value::String(p) => p.clone(),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap().to_string(),
        _ => return Err(bad("`prompt` must be a string")),
    };
    let prompt = runtime::encode(&s.tok, &text, &s.model_type).map_err(bad)?;
    let mut c = common(&s, &b, prompt.len())?;
    if b["max_tokens"].is_null() {
        c.max_tokens = c.max_tokens.min(16); // OpenAI's default for completions
    }
    let (tx, rx) = mpsc::unbounded_channel();
    submit(&s, Job { prompt, sampling: c.sampling, max_tokens: c.max_tokens, stop: c.stop, split_think: false, think_open: false, tools: None, tx })?;

    let id = request_id("cmpl");
    let (model, created) = (s.model_id.clone(), now());
    if !c.stream {
        let (content, _, _, finish, pt, ct) = collect(rx).await?;
        return Ok(Json(json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": content, "logprobs": null, "finish_reason": finish}],
            "usage": usage(pt, ct),
        }))
        .into_response());
    }
    let chunk = move |text: String, finish: Option<&str>| {
        json!({"id": id, "object": "text_completion", "created": created, "model": model,
               "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}]})
    };
    let c2 = chunk.clone();
    let usage_chunk = move |p, n| {
        let mut v = c2(String::new(), None);
        v["choices"] = json!([]);
        v["usage"] = usage(p, n);
        v
    };
    let body = sse(rx, Value::Null, c.include_usage, move |ev| match ev {
        Event::Delta { content, .. } => vec![chunk(content, None)],
        Event::ToolCalls(_) => vec![],
        Event::Done { finish, .. } => vec![chunk(String::new(), Some(finish))],
        Event::Error(_) => vec![],
    }, usage_chunk);
    Ok(Sse::new(body).keep_alive(KeepAlive::default()).into_response())
}

/// Wait for the whole generation.
#[allow(clippy::type_complexity)]
async fn collect(mut rx: mpsc::UnboundedReceiver<Event>) -> Result<(String, String, Vec<Value>, &'static str, usize, usize), ApiError> {
    let (mut content, mut reasoning, mut tool_calls) = (String::new(), String::new(), Vec::new());
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Delta { content: c, reasoning: r } => {
                content.push_str(&c);
                reasoning.push_str(&r);
            }
            Event::ToolCalls(c) => tool_calls = c,
            Event::Done { finish, prompt_tokens, completion_tokens } => return Ok((content, reasoning, tool_calls, finish, prompt_tokens, completion_tokens)),
            Event::Error(e) => return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e)),
        }
    }
    Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, "generation stopped".into()))
}

/// SSE body: `first` (unless null), the chunks `map` makes of each event, a usage chunk
/// when asked for, then `[DONE]`. A failure becomes an `error` object.
fn sse(
    rx: mpsc::UnboundedReceiver<Event>,
    first: Value,
    include_usage: bool,
    map: impl Fn(Event) -> Vec<Value> + Send + 'static,
    usage_chunk: impl Fn(usize, usize) -> Value + Send + 'static,
) -> impl Stream<Item = Result<SseEvent, std::convert::Infallible>> {
    let data = |v: &Value| Ok(SseEvent::default().data(v.to_string()));
    let head = stream::iter((!first.is_null()).then(|| data(&first)));
    let body = stream::unfold((rx, false, map, usage_chunk), move |(mut rx, done, map, uc)| async move {
        if done {
            return None;
        }
        let mut out: Vec<Value> = Vec::new();
        let fin = match rx.recv().await {
            None => {
                out.push(json!({"error": {"message": "generation stopped", "type": "server_error"}}));
                true
            }
            Some(Event::Error(e)) => {
                out.push(json!({"error": {"message": e, "type": "server_error"}}));
                true
            }
            Some(Event::Done { finish, prompt_tokens, completion_tokens }) => {
                out.extend(map(Event::Done { finish, prompt_tokens, completion_tokens }));
                if include_usage {
                    out.push(uc(prompt_tokens, completion_tokens));
                }
                true
            }
            Some(ev) => {
                out.extend(map(ev));
                false
            }
        };
        let mut evs: Vec<Result<SseEvent, std::convert::Infallible>> = out.iter().map(|v| Ok(SseEvent::default().data(v.to_string()))).collect();
        if fin {
            evs.push(Ok(SseEvent::default().data("[DONE]")));
        }
        Some((stream::iter(evs), (rx, fin, map, uc)))
    })
    .flatten();
    head.chain(body)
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
