//! HTTP server over the AmaFloat engines with three APIs: OpenAI (`/v1/chat/completions`,
//! `/v1/completions`, `/v1/models`), Ollama (`/api/*`) and Anthropic (`/v1/messages`),
//! plus `/health`, `/metrics`, `/tokenize`, `/detokenize` and `/apply-template`.
//!
//! One worker thread owns the model and serves requests one at a time (gen.rs). It keeps
//! the tokens it has fed and, when the engine can snapshot its state, a few earlier
//! conversations: a request that continues one of them only prefills the new part.

mod anthropic;
mod cache;
mod ollama;
mod openai;
#[cfg(any(feature = "cuda", feature = "gpu"))]
mod speech;
mod worker;

use std::collections::HashMap;
use std::ffi::OsString;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc as std_mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use amafloat_engine::chat::{ChatTemplate, content_text, normalize_roles};
use amafloat_engine::grammar::{self, Grammars};
use amafloat_engine::runtime::{self, EngineArgs};
use amafloat_engine::sampling::SamplingParams;
use amafloat_engine::tools::ToolFormat;
use anyhow::{Context, Result, ensure};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{Parser, ValueEnum};
use futures_util::stream::{self, Stream, StreamExt};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;
use tower_http::cors::{AllowOrigin, CorsLayer};
use worker::{Event, Job, Metrics, TokLp};

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum ReasoningFormat {
    /// Text between <think> and </think> goes to `reasoning_content`.
    Deepseek,
    /// Leave the thinking in `content`.
    None,
}

#[derive(Parser)]
#[command(
    about = "OpenAI-, Ollama- and Anthropic-compatible server for AmaFloat models",
    args_override_self = true,
    after_help = "Options can also come from a TOML or JSON file (--config): keys are the long option names, \
e.g. port = 8080, hz = true, api_key = [\"k1\", \"k2\"]. Command-line options win over the file."
)]
struct Args {
    /// Read options from this TOML (or .json) file.
    #[arg(long)]
    config: Option<std::path::PathBuf>,
    #[command(flatten)]
    engine: EngineArgs,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Model id reported by /v1/models (default: the model directory's name).
    #[arg(long)]
    alias: Option<String>,
    /// Require `Authorization: Bearer <key>` (or `x-api-key: <key>`); repeat for several keys.
    #[arg(long, env = "AMAFLOAT_API_KEY", value_delimiter = ',')]
    api_key: Vec<String>,
    /// Origins allowed by CORS, e.g. http://localhost:3000 (default: any).
    #[arg(long)]
    cors_origin: Vec<String>,
    /// Requests waiting for the model beyond this get 503 (0: no limit).
    #[arg(long, default_value_t = 64)]
    max_queue: usize,
    /// Requests per minute per client IP; more get 429 (0: no limit). /health and /metrics are exempt.
    #[arg(long, default_value_t = 0)]
    rate_limit: u32,
    /// Do not log one line per HTTP request.
    #[arg(long)]
    no_access_log: bool,
    /// Default chat template variables, as JSON, e.g. '{"enable_thinking": true}'.
    /// Requests can override them with `chat_template_kwargs`.
    #[arg(long, default_value = "{}")]
    chat_template_kwargs: String,
    #[arg(long, value_enum, default_value_t = ReasoningFormat::Deepseek)]
    reasoning_format: ReasoningFormat,
    /// Earlier conversations kept in host RAM, to switch between chats without a new
    /// prefill (0: off). Not with Qwen4 or Dory 2.0.
    #[arg(long, default_value_t = 8)]
    cache_slots: usize,
    /// Host RAM for those conversations, in MiB.
    #[arg(long, default_value_t = 4096)]
    cache_ram: usize,
    /// Lossless compression of those conversations: KV rows and recurrent states (DeltaNet,
    /// convolution) take about 2/3 of the RAM, and coming back to one is bit-identical.
    #[arg(long)]
    cachez: bool,
    /// Speculative decoding, sampled requests included: drafts looked up in the context (or from the
    /// MTP head with --mtp, the draft model with --dflash), checked several tokens per step
    /// (CUDA megakernel; output identical).
    #[arg(long)]
    spec: bool,
    /// Requests generated at the same time, one token each per step (1-4); more wait in the
    /// queue. Each has its own KV cache of --ctx tokens in VRAM (Qwen4 with --kv-host: in host
    /// RAM). CUDA megakernel or Vulkan; not with --mtp, --dflash, --assistant or --gpus.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=4))]
    parallel: u8,
}

pub struct AppState {
    jobs: std::sync::Mutex<std_mpsc::Sender<Job>>,
    tok: Tokenizer,
    template: Option<ChatTemplate>,
    grammars: Option<Arc<Grammars>>,
    model_type: String,
    model_id: String,
    /// `--variant` names: a request's `model` picks one.
    variants: Vec<String>,
    context: usize,
    api_keys: Vec<String>,
    max_queue: usize,
    template_kwargs: Map<String, Value>,
    reasoning: ReasoningFormat,
    /// generation_config.json sampling defaults.
    defaults: SamplingParams,
    metrics: Arc<Metrics>,
    /// Weight bytes on disk (Ollama's model size).
    size: u64,
    started: SystemTime,
}

/// The command line with the options of `--config` in front (so the command line wins).
fn args_with_config() -> Result<Vec<OsString>> {
    let argv: Vec<OsString> = std::env::args_os().collect();
    let mut path = None;
    for (i, a) in argv.iter().enumerate().skip(1) {
        let a = a.to_string_lossy();
        if a == "--config" {
            path = argv.get(i + 1).map(std::path::PathBuf::from);
        } else if let Some(p) = a.strip_prefix("--config=") {
            path = Some(p.into());
        }
    }
    let Some(path) = path else { return Ok(argv) };
    let text = std::fs::read_to_string(&path).with_context(|| format!("--config {}", path.display()))?;
    let table: Map<String, Value> = if path.extension().is_some_and(|e| e == "json") {
        serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?
    } else {
        let t: toml::Table = toml::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        serde_json::to_value(t)?.as_object().cloned().unwrap_or_default()
    };
    let mut out = vec![argv[0].clone()];
    for (k, v) in table {
        let flag = format!("--{}", k.replace('_', "-"));
        let scalar = |v: &Value| match v {
            Value::String(s) => Ok(s.clone()),
            Value::Number(n) => Ok(n.to_string()),
            Value::Bool(b) => Ok(b.to_string()),
            _ => anyhow::bail!("{}: `{k}` must be a string, number, boolean or list of them", path.display()),
        };
        match &v {
            Value::Bool(true) => out.push(flag.into()),
            Value::Bool(false) | Value::Null => {}
            Value::Array(items) => {
                for x in items {
                    out.push(flag.clone().into());
                    out.push(scalar(x)?.into());
                }
            }
            Value::Object(_) if k == "chat_template_kwargs" => {
                out.push(flag.into());
                out.push(v.to_string().into());
            }
            _ => {
                out.push(flag.into());
                out.push(scalar(&v)?.into());
            }
        }
    }
    out.extend(argv.into_iter().skip(1));
    Ok(out)
}

fn main() -> Result<()> {
    let a = Args::parse_from(args_with_config()?);
    let template_kwargs: Map<String, Value> = serde_json::from_str(&a.chat_template_kwargs).context("--chat-template-kwargs")?;
    let model_id = a.alias.clone().unwrap_or_else(|| {
        a.engine.model.canonicalize().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "amafloat".into())
    });
    let cors = if a.cors_origin.is_empty() {
        CorsLayer::permissive()
    } else {
        let origins = a.cors_origin.iter().map(|o| HeaderValue::from_str(o).with_context(|| format!("--cors-origin {o}"))).collect::<Result<Vec<_>>>()?;
        CorsLayer::permissive().allow_origin(AllowOrigin::list(origins))
    };
    if amafloat_engine::tts::is_tts(&a.engine.model) {
        #[cfg(any(feature = "cuda", feature = "gpu"))]
        return speech::serve(a, model_id, cors);
        #[cfg(not(any(feature = "cuda", feature = "gpu")))]
        anyhow::bail!("text to speech needs a CUDA or Vulkan build");
    }
    let defaults = generation_defaults(&a.engine.model);
    let metrics = Arc::new(Metrics::default());

    // The worker loads the model and owns it (the CUDA state stays on its thread).
    type Ready = (Tokenizer, String, usize, Option<Arc<Grammars>>, u64, Vec<String>);
    let (job_tx, job_rx) = std_mpsc::channel::<Job>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<Ready>>();
    let mut engine = a.engine;
    engine.offload.lanes = a.parallel as usize;
    let model_dir = engine.model.clone();
    let worker_dir = model_dir.clone();
    let wm = metrics.clone();
    let (slots, slot_ram, spec) = (a.cache_slots, a.cache_ram << 20, a.spec || engine.mtp || engine.dflash.is_some() || engine.assistant.is_some());
    let (parallel, cachez) = (a.parallel as usize, a.cachez);
    ensure!(engine.bit_split.bit_split.is_none() || !spec, "--bit-split: not with --spec");
    ensure!(engine.variants.is_empty() || (parallel == 1 && !spec), "--variant: not with --parallel or --spec");
    let worker = std::thread::spawn(move || {
        let t0 = Instant::now();
        let loaded = match runtime::load(&engine) {
            Ok(l) => l,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let runtime::Loaded { runner: mut r, tok, model_type, weights, variants, .. } = loaded;
        println!("weights: {}", weights.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
        let size = weights.iter().filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum();
        if let Err(e) = r.enable_lanes(parallel) {
            let _ = ready_tx.send(Err(e.context(format!("--parallel {parallel}"))));
            return;
        }
        if parallel > 1 {
            println!("parallel requests: {parallel}, {} tokens of context each", r.context());
        }
        // Warm-up: CUDA graph capture, megakernel load.
        // 16 tokens: also sets up batched prefill (buffers, cuBLAS).
        let warm = r.feed(&[0; 16]).and_then(|_| r.reset()).and_then(|_| r.sync());
        if let Err(e) = warm {
            let _ = ready_tx.send(Err(e));
            return;
        }
        let eos = runtime::eos_ids(&tok, &worker_dir);
        let grammars = match eos.first().map(|&e| Grammars::new(&worker_dir.join("tokenizer.json"), e)) {
            Some(Ok(g)) => Some(Arc::new(g)),
            Some(Err(e)) => {
                println!("structured output off: {e:#}");
                None
            }
            None => None,
        };
        println!("load: {:.2}s", t0.elapsed().as_secs_f64());
        if r.can_snapshot() && slots > 0 {
            println!(
                "conversation cache: {slots} slots, {} MiB{}{}",
                slot_ram >> 20,
                if r.can_rewind() { ", rewind" } else { "" },
                if cachez { ", compressed" } else { "" }
            );
        } else if cachez {
            println!("--cachez: no conversation cache here (--cache-slots 0, or an engine that cannot save its state)");
        }
        let _ = ready_tx.send(Ok((tok.clone(), model_type, r.context(), grammars.clone(), size, variants)));
        let mut w = worker::Worker::new(r, tok, eos, grammars, slots, slot_ram, wm);
        w.spec = spec;
        if cachez && let Err(e) = w.cache.compress() {
            eprintln!("--cachez off: {e}");
        }
        w.set_lanes(parallel);
        w.run(job_rx);
    });
    let (tok, model_type, context, grammars, size, variants) = ready_rx.recv().context("worker died")??;

    let template = match ChatTemplate::from_dir(&model_dir, &tok, &model_type) {
        Ok(t) => {
            println!("chat template: {}", t.source);
            Some(t)
        }
        Err(e) => {
            println!("no chat template ({e:#}): chat endpoints disabled");
            None
        }
    };
    let state = Arc::new(AppState {
        jobs: std::sync::Mutex::new(job_tx),
        tok,
        template,
        grammars,
        model_type,
        model_id,
        variants,
        context,
        api_keys: a.api_key.into_iter().filter(|k| !k.is_empty()).collect(),
        max_queue: a.max_queue,
        template_kwargs,
        reasoning: a.reasoning_format,
        defaults,
        metrics,
        size,
        started: SystemTime::now(),
    });

    let limiter = Arc::new(RateLimiter::new(a.rate_limit));
    let access_log = !a.no_access_log;

    let api = Router::new()
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/apply-template", post(apply_template))
        .route("/v1/models", get(openai::models))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/completions", post(openai::completions))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route("/api/version", get(|| async { Json(json!({"version": "0.12.0"})) }))
        .route("/api/tags", get(ollama::tags))
        .route("/api/ps", get(ollama::ps))
        .route("/api/show", post(ollama::show))
        .route("/api/chat", post(ollama::chat))
        .route("/api/generate", post(ollama::generate))
        .layer(middleware::from_fn_with_state(limiter, rate_limit));
    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_text))
        .merge(api)
        .layer(DefaultBodyLimit::max(64 << 20))
        .layer(cors)
        .layer(middleware::from_fn(move |r, n| log_request(access_log, r, n)))
        .with_state(state.clone());

    let addr = format!("{}:{}", a.host, a.port);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("bind {addr}"))?;
        println!("listening on http://{addr}/v1");
        axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).with_graceful_shutdown(shutdown_signal(state)).await?;
        anyhow::Ok(())
    });
    // Release all job senders, then let the worker destroy its GPU resources
    // before process teardown unloads the driver.
    drop(rt);
    worker.join().map_err(|_| anyhow::anyhow!("model worker panicked"))?;
    result?;
    println!("stopped");
    Ok(())
}

/// Ctrl-C or SIGTERM: stop accepting connections; requests in flight finish first.
async fn shutdown_signal(s: Arc<AppState>) {
    stop_signal().await;
    let m = &s.metrics;
    let busy = m.processing.load(Ordering::Relaxed) + m.queued.load(Ordering::Relaxed).max(0);
    if busy > 0 {
        println!("shutting down: finishing {busy} request(s) first");
    } else {
        println!("shutting down");
    }
}

/// Resolves on the first Ctrl-C or SIGTERM; a second Ctrl-C quits at once.
async fn stop_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        if let Ok(mut t) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            t.recv().await;
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {}
        _ = term => {}
    }
    tokio::spawn(async {
        let _ = tokio::signal::ctrl_c().await;
        println!("forced exit");
        std::process::exit(130);
    });
}

/// One line per request: client, method, path, status, time.
async fn log_request(on: bool, req: Request, next: Next) -> Response {
    if !on {
        return next.run(req).await;
    }
    let ip = req.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0.ip().to_string()).unwrap_or_else(|| "-".into());
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let t = Instant::now();
    let res = next.run(req).await;
    // Streams: the time to the response headers, not to the last token.
    println!("{ip} {method} {path} {} {:.1}ms", res.status().as_u16(), t.elapsed().as_secs_f64() * 1e3);
    res
}

/// Per-client-IP token bucket: `per_min` requests a minute, bursts up to `per_min`.
struct RateLimiter {
    per_min: u32,
    buckets: std::sync::Mutex<HashMap<IpAddr, (f64, Instant)>>,
}

impl RateLimiter {
    fn new(per_min: u32) -> Self {
        RateLimiter { per_min, buckets: Default::default() }
    }

    /// `Err(seconds to wait)` when over the limit.
    fn take(&self, ip: IpAddr) -> Result<(), u64> {
        if self.per_min == 0 {
            return Ok(());
        }
        let cap = self.per_min as f64;
        let rate = cap / 60.0;
        let now = Instant::now();
        let mut b = self.buckets.lock().unwrap();
        if b.len() > 10_000 {
            b.retain(|_, (tokens, at)| *tokens + now.duration_since(*at).as_secs_f64() * rate < cap);
        }
        let (tokens, at) = b.entry(ip).or_insert((cap, now));
        *tokens = (*tokens + now.duration_since(*at).as_secs_f64() * rate).min(cap);
        *at = now;
        if *tokens >= 1.0 {
            *tokens -= 1.0;
            Ok(())
        } else {
            Err(((1.0 - *tokens) / rate).ceil() as u64)
        }
    }
}

async fn rate_limit(State(l): State<Arc<RateLimiter>>, req: Request, next: Next) -> Response {
    let ip = req.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0.ip());
    if let Some(ip) = ip
        && let Err(wait) = l.take(ip)
    {
        let mut r = ApiError(StatusCode::TOO_MANY_REQUESTS, format!("rate limit of {} requests per minute exceeded", l.per_min)).into_response();
        r.headers_mut().insert("retry-after", HeaderValue::from(wait.max(1)));
        return r;
    }
    next.run(req).await
}

async fn health(State(s): State<Arc<AppState>>) -> Json<Value> {
    let m = &s.metrics;
    Json(json!({
        "status": "ok",
        "model": s.model_id,
        "context": s.context,
        "requests_processing": m.processing.load(Ordering::Relaxed),
        "requests_queued": m.queued.load(Ordering::Relaxed).max(0),
        "uptime_secs": s.started.elapsed().map(|d| d.as_secs()).unwrap_or(0),
    }))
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
// Shared request handling

pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let ty = match self.0 {
            StatusCode::UNAUTHORIZED => "authentication_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
            c if c.is_client_error() => "invalid_request_error",
            _ => "server_error",
        };
        let mut r = (self.0, Json(json!({"error": {"message": self.1, "type": ty, "code": self.0.as_u16()}}))).into_response();
        if self.0 == StatusCode::SERVICE_UNAVAILABLE {
            r.headers_mut().insert("retry-after", HeaderValue::from_static("1"));
        }
        r
    }
}

pub fn bad(msg: impl std::fmt::Display) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.to_string())
}

pub fn check_key(s: &AppState, h: &HeaderMap) -> Result<(), ApiError> {
    key_ok(&s.api_keys, h)
}

pub fn key_ok(keys: &[String], h: &HeaderMap) -> Result<(), ApiError> {
    if keys.is_empty() {
        return Ok(());
    }
    let bearer = h.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
    let x = h.get("x-api-key").and_then(|v| v.to_str().ok());
    let ok = [bearer, x].into_iter().flatten().any(|given| keys.iter().any(|k| eq_ct(k.as_bytes(), given.as_bytes())));
    if ok { Ok(()) } else { Err(ApiError(StatusCode::UNAUTHORIZED, "invalid API key".into())) }
}

/// Comparison in time independent of where the inputs differ.
fn eq_ct(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn request_id(prefix: &str) -> String {
    format!("{prefix}-{:x}", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0))
}

/// Generation settings, whatever API they came from.
pub struct Gen {
    pub sampling: SamplingParams,
    /// None: the rest of the context.
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    pub n: usize,
    pub logprobs: Option<usize>,
    /// Return the prompt too (OpenAI completions `echo`).
    pub echo: bool,
    pub logit_bias: Vec<(u32, f32)>,
    /// The weights to run: a `--variant`, or the model's own.
    pub variant: Option<usize>,
}

impl AppState {
    /// The variant a request's `model` names (any other name: the model's own weights).
    pub fn variant_of(&self, model: &Value) -> Option<usize> {
        let m = model.as_str()?;
        let m = m.strip_suffix(":latest").unwrap_or(m);
        self.variants.iter().position(|v| v == m)
    }

    /// The name of those weights, for responses.
    pub fn name_of(&self, variant: Option<usize>) -> String {
        variant.map_or_else(|| self.model_id.clone(), |v| self.variants[v].clone())
    }
}

impl Gen {
    pub fn new(s: &AppState) -> Self {
        let mut sampling = s.defaults.clone();
        sampling.seed = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
        Gen { sampling, max_tokens: None, stop: Vec::new(), n: 1, logprobs: None, echo: false, logit_bias: Vec::new(), variant: None }
    }
}

pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

/// A chat request in the server's own terms (OpenAI-style messages).
pub struct ChatIn {
    pub messages: Vec<Value>,
    pub tools: Option<Value>,
    pub tool_choice: ToolChoice,
    /// Template variables of this request (over the server's defaults).
    pub kwargs: Map<String, Value>,
    /// The answer must be JSON matching this schema.
    pub schema: Option<Value>,
    /// Or follow this Lark grammar.
    pub grammar: Option<String>,
}

/// A rendered prompt, ready to become a job.
pub struct Prepared {
    pub text: String,
    pub prompt: Vec<u32>,
    pub split_think: bool,
    pub think_open: bool,
    /// A chat turn (the reply is in the template's markup), not a raw completion.
    pub chat: bool,
    pub tools: Option<(ToolFormat, Value)>,
    pub grammar: Option<String>,
    /// Prompt length without the generation prompt (where the next turn will diverge).
    pub save_at: Option<usize>,
}

/// Render a chat request and work out its constraints.
pub fn prepare_chat(s: &AppState, c: ChatIn) -> Result<Prepared, ApiError> {
    let template = s.template.as_ref().ok_or_else(|| bad("this model has no chat template; use /v1/completions"))?;
    if c.messages.is_empty() {
        return Err(bad("`messages` must be a non-empty array"));
    }
    let mut norm = Vec::with_capacity(c.messages.len());
    for m in c.messages {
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
    kwargs.extend(c.kwargs);
    let had_tools = c.tools.as_ref().and_then(|t| t.as_array()).is_some_and(|a| !a.is_empty());
    let tools = c.tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty()) && !matches!(c.tool_choice, ToolChoice::None));
    let (text, msgs) = match template.render(&Value::Array(norm.clone()), tools.as_ref(), &kwargs) {
        Ok(t) => (t, norm),
        // A strict template (system message placement, role alternation): retry with the
        // roles rearranged the way most templates accept, keep the first error otherwise.
        Err(e) => {
            let n = normalize_roles(&norm);
            (template.render(&Value::Array(n.clone()), tools.as_ref(), &kwargs).map_err(|_| bad(e))?, n)
        }
    };
    // The conversation without the generation prompt: the next turn starts with it.
    let history = template.render_opts(&Value::Array(msgs), tools.as_ref(), &kwargs, false).ok().filter(|h| text.starts_with(h.as_str()));
    let tool_fmt = template.tool_format.zip(tools);
    let forced = match &c.tool_choice {
        ToolChoice::Required => Some(None),
        ToolChoice::Named(n) => Some(Some(n.as_str())),
        _ => None,
    };
    let grammar = match (forced, &tool_fmt) {
        (Some(only), Some((fmt, t))) => Some(grammar::tool_lark(*fmt, t, only).map_err(bad)?),
        (Some(_), None) if had_tools => return Err(bad("this model's tool call format is not supported, so tool_choice cannot be enforced")),
        (Some(_), None) => return Err(bad("tool_choice asks for a call but the request has no tools")),
        _ => match (c.schema, c.grammar) {
            // Muse Glimmer: the JSON is the answer message, after any reasoning.
            (Some(schema), _) if amafloat_engine::chat::Channels::for_tokenizer(&s.tok).is_some() => Some(grammar::muse_json_lark(&schema)),
            (Some(schema), _) => Some(grammar::json_lark(&schema)),
            (None, g) => g,
        },
    };
    let grammar = check_grammar(s, grammar)?;
    let prompt = runtime::encode_with(&s.tok, &text, &s.model_type, false).map_err(bad)?;
    let save_at = history.and_then(|h| runtime::encode_with(&s.tok, &h, &s.model_type, false).ok()).map(|h| h.len()).filter(|&n| n < prompt.len());
    let split = s.reasoning == ReasoningFormat::Deepseek;
    let think_open = text.trim_end().ends_with(worker::THINK_OPEN);
    Ok(Prepared { text, prompt, split_think: split, think_open: split && think_open, chat: true, tools: tool_fmt, grammar, save_at })
}

/// Compile a grammar once to report its errors as 400s (the worker compiles its own).
pub fn check_grammar(s: &AppState, g: Option<String>) -> Result<Option<String>, ApiError> {
    let Some(g) = g else { return Ok(None) };
    let gs = s.grammars.as_ref().ok_or_else(|| bad("structured output is not available for this model's tokenizer"))?;
    gs.lark(&g).map_err(|e| bad(format!("{e:#}")))?;
    Ok(Some(g))
}

/// Queue a job; checks the prompt fits the context and settles max_tokens.
pub fn submit(s: &AppState, p: Prepared, g: Gen, tx: mpsc::UnboundedSender<Event>) -> Result<(), ApiError> {
    let n = p.prompt.len();
    if n >= s.context {
        return Err(bad(format!("prompt has {n} tokens; the context is {}", s.context)));
    }
    if s.max_queue > 0 && s.metrics.queued.load(Ordering::Relaxed) >= s.max_queue as i64 {
        return Err(ApiError(StatusCode::SERVICE_UNAVAILABLE, format!("server busy: {} requests waiting", s.max_queue)));
    }
    let room = s.context - n;
    let job = Job {
        prompt: p.prompt,
        sampling: g.sampling,
        max_tokens: g.max_tokens.map_or(room, |m| m.min(room)),
        stop: g.stop,
        split_think: p.split_think,
        think_open: p.think_open,
        chat: p.chat,
        tools: p.tools,
        grammar: p.grammar,
        save_at: p.save_at,
        logprobs: g.logprobs,
        echo: g.echo,
        logit_bias: g.logit_bias,
        n: g.n.clamp(1, 16),
        variant: g.variant,
        tx,
    };
    s.metrics.queued.fetch_add(1, Ordering::Relaxed);
    s.jobs.lock().unwrap().send(job).map_err(|_| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "model worker stopped".into()))
}

/// A raw-text prompt (no chat template).
pub fn prepare_raw(s: &AppState, text: &str, grammar: Option<String>) -> Result<Prepared, ApiError> {
    let prompt = runtime::encode(&s.tok, text, &s.model_type).map_err(bad)?;
    Ok(Prepared {
        text: text.to_string(),
        prompt,
        split_think: false,
        think_open: false,
        chat: false,
        tools: None,
        grammar: check_grammar(s, grammar)?,
        save_at: None,
    })
}

/// One finished choice.
#[derive(Default)]
pub struct Out {
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<worker::Call>,
    pub finish: &'static str,
    pub logprobs: Vec<TokLp>,
    pub tokens: usize,
    /// The prompt's tokens (echo; on the first choice only).
    pub prompt_logprobs: Vec<TokLp>,
}

pub struct Usage {
    pub prompt: usize,
    pub completion: usize,
    pub prompt_secs: f64,
    pub gen_secs: f64,
}

/// Wait for the whole generation.
pub async fn collect(mut rx: mpsc::UnboundedReceiver<Event>, n: usize) -> Result<(Vec<Out>, Usage), ApiError> {
    let mut outs: Vec<Out> = (0..n.max(1)).map(|_| Out::default()).collect();
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Prompt { logprobs } => outs[0].prompt_logprobs = logprobs,
            Event::Delta { i, content, reasoning, logprobs } => {
                let o = &mut outs[i];
                o.content.push_str(&content);
                o.reasoning.push_str(&reasoning);
                o.logprobs.extend(logprobs);
            }
            Event::ToolCalls { i, calls } => outs[i].calls = calls,
            Event::End { i, finish, tokens } => {
                outs[i].finish = finish;
                outs[i].tokens = tokens;
            }
            Event::Done { prompt_tokens, completion_tokens, prompt_secs, gen_secs } => {
                return Ok((outs, Usage { prompt: prompt_tokens, completion: completion_tokens, prompt_secs, gen_secs }));
            }
            Event::Error(e) => return Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, e)),
        }
    }
    Err(ApiError(StatusCode::INTERNAL_SERVER_ERROR, "generation stopped".into()))
}

/// The events of a job, each mapped to output items, until `Done` or an error (a closed
/// channel counts as an error).
pub fn event_stream<T: Send + 'static>(rx: mpsc::UnboundedReceiver<Event>, map: impl FnMut(Event) -> Vec<T> + Send + 'static) -> impl Stream<Item = T> {
    stream::unfold((rx, map, false), |(mut rx, mut map, done)| async move {
        if done {
            return None;
        }
        let ev = rx.recv().await.unwrap_or_else(|| Event::Error("generation stopped".into()));
        let fin = matches!(ev, Event::Done { .. } | Event::Error(_));
        let out = map(ev);
        Some((stream::iter(out), (rx, map, fin)))
    })
    .flatten()
}

/// A JSON schema from OpenAI's `response_format`.
pub fn response_format_schema(rf: &Value) -> Result<Option<Value>, ApiError> {
    match rf["type"].as_str() {
        None | Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") => {
            let s = rf["json_schema"]["schema"].clone();
            Ok(Some(if s.is_null() { json!({}) } else { s }))
        }
        Some(t) => Err(bad(format!("response_format type {t:?} is not supported"))),
    }
}

// ---------------------------------------------------------------------------
// Small endpoints

async fn apply_template(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    let c = openai::chat_in(&b)?;
    Ok(Json(json!({"prompt": prepare_chat(&s, c)?.text})))
}

/// llama.cpp's /tokenize: `content`, `add_special`, `with_pieces`.
async fn tokenize(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    let text = b["content"].as_str().ok_or_else(|| bad("`content` must be a string"))?;
    let enc = s.tok.encode(text, b["add_special"].as_bool().unwrap_or(false)).map_err(bad)?;
    let ids = enc.get_ids();
    let tokens: Vec<Value> = if b["with_pieces"].as_bool().unwrap_or(false) {
        ids.iter().map(|&id| json!({"id": id, "piece": s.tok.decode(&[id], false).unwrap_or_default()})).collect()
    } else {
        ids.iter().map(|&id| json!(id)).collect()
    };
    Ok(Json(json!({"tokens": tokens})))
}

async fn detokenize(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    let ids: Vec<u32> = b["tokens"].as_array().ok_or_else(|| bad("`tokens` must be an array"))?.iter().filter_map(|t| t.as_u64().map(|x| x as u32)).collect();
    Ok(Json(json!({"content": s.tok.decode(&ids, false).map_err(bad)?})))
}

/// Prometheus text format.
async fn metrics_text(State(s): State<Arc<AppState>>) -> impl IntoResponse {
    let m = &s.metrics;
    let g = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
    let rows: [(&str, &str, &str, String); 11] = [
        ("requests_total", "counter", "Requests served", g(&m.requests).to_string()),
        ("prompt_tokens_total", "counter", "Prompt tokens", g(&m.prompt_tokens).to_string()),
        ("prompt_cached_tokens_total", "counter", "Prompt tokens reused from earlier requests", g(&m.cached_tokens).to_string()),
        ("completion_tokens_total", "counter", "Generated tokens", g(&m.gen_tokens).to_string()),
        ("prompt_seconds_total", "counter", "Time spent on prompts", format!("{:.6}", g(&m.prompt_us) as f64 / 1e6)),
        ("completion_seconds_total", "counter", "Time spent generating", format!("{:.6}", g(&m.gen_us) as f64 / 1e6)),
        ("requests_processing", "gauge", "Requests being generated", m.processing.load(Ordering::Relaxed).to_string()),
        ("requests_queued", "gauge", "Requests waiting", m.queued.load(Ordering::Relaxed).max(0).to_string()),
        ("cache_slots", "gauge", "Saved conversations", g(&m.slots).to_string()),
        ("cache_bytes", "gauge", "Host RAM of the saved conversations", g(&m.slot_bytes).to_string()),
        ("cache_raw_bytes", "gauge", "The same without --cachez", g(&m.slot_raw_bytes).to_string()),
    ];
    let mut out = String::new();
    for (name, ty, help, v) in rows {
        out += &format!("# HELP amafloat_{name} {help}\n# TYPE amafloat_{name} {ty}\namafloat_{name} {v}\n");
    }
    ([("content-type", "text/plain; version=0.0.4")], out)
}
