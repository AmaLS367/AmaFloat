//! `/v1/audio/speech` (OpenAI) for a text-to-speech model: `--model` is a Qwen3-TTS directory.
//! One request is spoken at a time, the others wait.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;

use amafloat_engine::sampling::SamplingParams;
use amafloat_engine::tts::{self, Options, Request as Speech, Sample, Tts};
use anyhow::{Context, Result, ensure};
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router, middleware};
use futures_util::{StreamExt, stream};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower_http::cors::CorsLayer;

use crate::{ApiError, Args, RateLimiter, bad, key_ok, log_request, now, rate_limit};

/// Frames per piece of a streamed answer (2 s; the first piece is shorter).
const PIECE: usize = 24;
/// Largest request: a minute of 48 kHz stereo in base64 fits.
const BODY: usize = 32 << 20;

/// Base64, with or without a `data:...;base64,` prefix, padding and line breaks.
fn base64(s: &str) -> Option<Vec<u8>> {
    let s = if s.starts_with("data:") { s.split_once(";base64,")?.1 } else { s };
    let (mut out, mut acc, mut bits) = (Vec::with_capacity(s.len() / 4 * 3), 0u32, 0);
    for c in s.trim_end().trim_end_matches('=').bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'\r' | b'\n' => continue,
            _ => return None,
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

struct Job {
    speech: Speech,
    temperature: Option<f32>,
    seed: u64,
    piece: usize,
    tx: mpsc::UnboundedSender<Result<Vec<u8>, String>>,
}

struct App {
    jobs: std::sync::Mutex<std_mpsc::Sender<Job>>,
    cfg: tts::Config,
    waiting: Arc<AtomicUsize>,
    max_queue: usize,
    api_keys: Vec<String>,
    model_id: String,
    rate: u32,
}

/// Takes the jobs one by one; a client that left stops its speech.
fn work(mut m: Tts, jobs: std_mpsc::Receiver<Job>, waiting: Arc<AtomicUsize>) {
    for j in jobs {
        waiting.fetch_sub(1, Ordering::Relaxed);
        if j.tx.is_closed() {
            continue;
        }
        let mut s: [SamplingParams; 2] = m.sampling.clone();
        for p in &mut s {
            p.seed = j.seed;
            p.temperature = j.temperature.unwrap_or(p.temperature);
        }
        match m.speak(&j.speech, &s, usize::MAX, j.piece, |wav| Ok(j.tx.send(Ok(tts::pcm16(&wav))).is_ok())) {
            Ok(st) => println!(
                "speech: {} rows, {} frames at {:.1}/s, first audio after {:.0} ms",
                st.prompt,
                st.frames,
                st.frames as f64 / st.frame_secs.max(1e-9),
                st.first_audio * 1e3
            ),
            Err(e) => {
                let _ = j.tx.send(Err(format!("{e:#}")));
            }
        }
    }
}

async fn speech(State(s): State<Arc<App>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Response, ApiError> {
    key_ok(&s.api_keys, &h)?;
    let text = |k: &str| -> Result<String, ApiError> {
        match &b[k] {
            Value::Null => Ok(String::new()),
            Value::String(x) => Ok(x.clone()),
            _ => Err(bad(format!("`{k}` must be a string"))),
        }
    };
    let format = match text("response_format")?.as_str() {
        "" | "wav" => "wav",
        "pcm" => "pcm",
        f => return Err(bad(format!("response_format {f:?} is not supported: use wav or pcm"))),
    };
    if b["speed"].as_f64().is_some_and(|x| x != 1.0) {
        return Err(bad("`speed` is not supported"));
    }
    let (audio, ref_text) = (text("ref_audio")?, text("ref_text")?);
    let sample = if audio.is_empty() {
        if !ref_text.is_empty() {
            return Err(bad("`ref_text` needs `ref_audio`"));
        }
        None
    } else {
        let wav = base64(&audio).ok_or_else(|| bad("`ref_audio` must be a .wav file in base64 (or a data: URL)"))?;
        Some(Sample { audio: tts::voice::read_wav(&wav).map_err(|e| bad(format!("`ref_audio`: {e:#}")))?.into(), text: ref_text })
    };
    let speech = Speech { sample, text: text("input")?, voice: text("voice")?, language: text("language")?, instruct: text("instructions")? };
    // Wrong voices and languages are the client's error: found before the queue.
    s.cfg.prompt(&speech, |_| Ok(Vec::new())).map_err(bad)?;
    let streamed = b["stream"].as_bool().unwrap_or(format == "pcm");
    if s.max_queue > 0 && s.waiting.load(Ordering::Relaxed) >= s.max_queue {
        return Err(ApiError(StatusCode::SERVICE_UNAVAILABLE, "the queue is full".into()));
    }
    let (tx, mut rx) = mpsc::unbounded_channel();
    let job = Job {
        speech,
        temperature: b["temperature"].as_f64().map(|x| x as f32),
        seed: b["seed"].as_u64().unwrap_or_else(now),
        piece: if streamed { PIECE } else { 0 },
        tx,
    };
    s.waiting.fetch_add(1, Ordering::Relaxed);
    let gone = || ApiError(StatusCode::INTERNAL_SERVER_ERROR, "the model worker stopped".into());
    s.jobs.lock().unwrap().send(job).map_err(|_| gone())?;
    let kind = if format == "wav" { "audio/wav" } else { "audio/pcm" };
    // An error before any audio still gets its status.
    let failed = |e: String| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e);
    let first = match rx.recv().await {
        Some(x) => x.map_err(failed)?,
        None => Vec::new(),
    };
    if streamed {
        let mut head = if format == "wav" { tts::wav_header(s.rate, None) } else { Vec::new() };
        head.extend(first);
        let rest = stream::poll_fn(move |cx| rx.poll_recv(cx)).map(|x| x.map(Bytes::from).map_err(std::io::Error::other));
        let body = Body::from_stream(stream::once(async { Ok(Bytes::from(head)) }).chain(rest));
        return Ok(([(header::CONTENT_TYPE, kind)], body).into_response());
    }
    let mut pcm = first;
    while let Some(x) = rx.recv().await {
        pcm.extend(x.map_err(failed)?);
    }
    let mut out = if format == "wav" { tts::wav_header(s.rate, Some(pcm.len() as u32)) } else { Vec::new() };
    out.extend(pcm);
    Ok(([(header::CONTENT_TYPE, kind)], out).into_response())
}

async fn voices(State(s): State<Arc<App>>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    key_ok(&s.api_keys, &h)?;
    Ok(Json(json!({"voices": s.cfg.voices(), "languages": s.cfg.languages(), "instructions": s.cfg.instruct, "ref_audio": s.cfg.kind == "base"})))
}

async fn models(State(s): State<Arc<App>>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    key_ok(&s.api_keys, &h)?;
    Ok(Json(
        json!({"object": "list", "data": [{"id": s.model_id, "object": "model", "created": now(), "owned_by": "amafloat", "meta": {"model_type": "qwen3_tts"}}]}),
    ))
}

pub fn serve(a: Args, model_id: String, cors: CorsLayer) -> Result<()> {
    let e = &a.engine;
    for (on, flag) in [
        (e.kvz, "--kvz"),
        (e.mtp || a.spec || e.dflash.is_some() || e.assistant.is_some(), "speculative decoding"),
        (!e.gpus.is_empty(), "--gpus"),
        (e.offload.offload.is_some(), "--offload"),
        (e.bit_split.bit_split.is_some(), "--bit-split"),
        (e.overlay.is_some(), "--overlay"),
        (!e.variants.is_empty(), "--variant"),
        (a.parallel > 1, "--parallel"),
        (e.backend == Some(amafloat_engine::runtime::Backend::Metal), "--backend metal"),
    ] {
        ensure!(!on, "text to speech: not with {flag}");
    }
    let cfg = tts::Config::from_file(&e.model.join("config.json"))?;
    let (dir, o) = (e.model.clone(), Options { weights: e.weights.clone(), hz: e.hz, ctx: e.ctx, codec_cpu: false, backend: e.backend, device: e.device });
    let (jobs, job_rx) = std_mpsc::channel();
    let (ready_tx, ready_rx) = std_mpsc::channel();
    let waiting = Arc::new(AtomicUsize::new(0));
    let w = waiting.clone();
    // The worker loads the model and owns it (the CUDA state stays on its thread).
    let worker = std::thread::spawn(move || match Tts::load(&dir, &o) {
        Ok(m) => {
            let (vram, host) = m.bytes();
            println!("weights: {} MiB in VRAM, embeddings {} MiB in RAM", vram >> 20, host >> 20);
            let _ = ready_tx.send(Ok(m.rate()));
            work(m, job_rx, w);
        }
        Err(e) => {
            let _ = ready_tx.send(Err(e));
        }
    });
    let rate = ready_rx.recv().context("worker died")??;
    match cfg.kind.as_str() {
        "base" => println!("voices: cloned from the `ref_audio` of a request"),
        "voice_design" => println!("voices: described in the `instructions` of a request"),
        _ => println!("voices: {}", cfg.voices().join(", ")),
    }
    let app = App {
        jobs: std::sync::Mutex::new(jobs),
        cfg,
        waiting,
        max_queue: a.max_queue,
        api_keys: a.api_key.into_iter().filter(|k| !k.is_empty()).collect(),
        model_id,
        rate,
    };
    let limiter = Arc::new(RateLimiter::new(a.rate_limit));
    let access_log = !a.no_access_log;
    let api = Router::new()
        .route("/v1/audio/speech", post(speech).layer(DefaultBodyLimit::max(BODY)))
        .route("/v1/audio/voices", get(voices))
        .route("/v1/models", get(models))
        .layer(middleware::from_fn_with_state(limiter, rate_limit));
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .merge(api)
        .layer(cors)
        .layer(middleware::from_fn(move |r, n| log_request(access_log, r, n)))
        .with_state(Arc::new(app));
    let addr = format!("{}:{}", a.host, a.port);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("bind {addr}"))?;
        println!("listening on http://{addr}/v1/audio/speech");
        axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).with_graceful_shutdown(crate::stop_signal()).await?;
        anyhow::Ok(())
    });
    // Release the job sender, then let the worker free its GPU memory.
    drop(rt);
    worker.join().map_err(|_| anyhow::anyhow!("model worker panicked"))?;
    result?;
    println!("stopped");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_forms() {
        for (s, want) in
            [("", &b""[..]), ("aGk=", b"hi"), ("aGk", b"hi"), ("data:audio/wav;base64,aGkh", b"hi!"), ("aG\r\nkh\n", b"hi!"), ("+/-_", &[0xfb, 0xff, 0xbf])]
        {
            assert_eq!(base64(s).as_deref(), Some(want), "{s}");
        }
        assert_eq!(base64("no spaces"), None);
        assert_eq!(base64("data:audio/wav,aGk"), None);
    }
}
