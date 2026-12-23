//! OpenAI API: /v1/models, /v1/chat/completions, /v1/completions.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::worker::{Call, Event, TokLp};
use crate::{
    ApiError, AppState, ChatIn, Gen, ToolChoice, bad, check_key, collect, event_stream, now, prepare_chat, prepare_raw, request_id, response_format_schema,
    submit,
};

pub async fn models(State(s): State<Arc<AppState>>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    let data: Vec<Value> = std::iter::once(&s.model_id)
        .chain(&s.variants)
        .map(|id| json!({"id": id, "object": "model", "created": now(), "owned_by": "amafloat", "meta": {"n_ctx": s.context, "model_type": s.model_type}}))
        .collect();
    Ok(Json(json!({"object": "list", "data": data})))
}

/// Sampling and output settings of an OpenAI request; `chat` selects the logprobs form.
fn gen_params(s: &AppState, b: &Value, chat: bool) -> Result<Gen, ApiError> {
    let mut g = Gen::new(s);
    g.variant = s.variant_of(&b["model"]);
    let p = &mut g.sampling;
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
    if let Some(x) = b["seed"].as_u64() {
        p.seed = x;
    }
    g.max_tokens = b["max_completion_tokens"].as_u64().or(b["max_tokens"].as_u64()).map(|m| m as usize);
    g.stop = match &b["stop"] {
        Value::String(x) => vec![x.clone()],
        Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    };
    g.n = b["n"].as_u64().unwrap_or(1) as usize;
    if g.n > 16 {
        return Err(bad("`n` is limited to 16"));
    }
    g.logprobs = if chat {
        b["logprobs"].as_bool().unwrap_or(false).then(|| b["top_logprobs"].as_u64().unwrap_or(0).min(20) as usize)
    } else {
        b["logprobs"].as_u64().map(|k| k.min(20) as usize)
    };
    if let Some(m) = b["logit_bias"].as_object() {
        for (k, v) in m {
            let id: u32 = k.parse().map_err(|_| bad(format!("logit_bias key {k:?} is not a token id")))?;
            g.logit_bias.push((id, v.as_f64().unwrap_or(0.0) as f32));
        }
    }
    Ok(g)
}

/// The chat part of an OpenAI request.
pub fn chat_in(b: &Value) -> Result<ChatIn, ApiError> {
    let messages = b["messages"].as_array().cloned().ok_or_else(|| bad("`messages` must be a non-empty array"))?;
    let tool_choice = match &b["tool_choice"] {
        Value::String(c) if c == "none" => ToolChoice::None,
        Value::String(c) if c == "required" => ToolChoice::Required,
        Value::Object(o) => {
            ToolChoice::Named(o.get("function").and_then(|f| f["name"].as_str()).ok_or_else(|| bad("tool_choice.function.name missing"))?.to_string())
        }
        _ => ToolChoice::Auto,
    };
    Ok(ChatIn {
        messages,
        tools: b.get("tools").cloned(),
        tool_choice,
        kwargs: b["chat_template_kwargs"].as_object().cloned().unwrap_or_default(),
        schema: response_format_schema(&b["response_format"])?.or_else(|| b.get("json_schema").cloned()),
        grammar: b["grammar"].as_str().map(String::from),
    })
}

fn call_json(c: &Call) -> Value {
    json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments.to_string()}})
}

fn bytes(s: &str) -> Value {
    json!(s.as_bytes())
}

/// Chat-style logprobs entries.
fn chat_lps(lps: &[TokLp]) -> Value {
    Value::Array(
        lps.iter()
            .map(|t| {
                json!({"token": t.text, "logprob": t.logprob, "bytes": bytes(&t.text),
                       "top_logprobs": t.top.iter().map(|(x, l)| json!({"token": x, "logprob": l, "bytes": bytes(x)})).collect::<Vec<_>>()})
            })
            .collect(),
    )
}

/// Legacy completions logprobs; `offset` is the text length before these tokens.
fn completion_lps(lps: &[TokLp], mut offset: usize) -> Value {
    let mut tokens = Vec::new();
    let mut lp = Vec::new();
    let mut top = Vec::new();
    let mut off = Vec::new();
    for t in lps {
        tokens.push(json!(t.text));
        // An echoed prompt's first token has no log probability.
        if t.logprob.is_nan() {
            lp.push(Value::Null);
            top.push(Value::Null);
        } else {
            lp.push(json!(t.logprob));
            top.push(Value::Object(t.top.iter().map(|(x, l)| (x.clone(), json!(l))).collect::<Map<_, _>>()));
        }
        off.push(json!(offset));
        offset += t.text.len();
    }
    json!({"tokens": tokens, "token_logprobs": lp, "top_logprobs": top, "text_offset": off})
}

fn usage(p: usize, c: usize) -> Value {
    json!({"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c})
}

fn sse_json(v: &Value) -> SseEvent {
    SseEvent::default().data(v.to_string())
}

fn sse_error(e: &str) -> Vec<SseEvent> {
    vec![sse_json(&json!({"error": {"message": e, "type": "server_error"}})), SseEvent::default().data("[DONE]")]
}

pub async fn chat_completions(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Response, ApiError> {
    check_key(&s, &h)?;
    let p = prepare_chat(&s, chat_in(&b)?)?;
    let g = gen_params(&s, &b, true)?;
    let (n, want_lp) = (g.n.max(1), g.logprobs.is_some());
    let stream = b["stream"].as_bool().unwrap_or(false);
    let include_usage = b["stream_options"]["include_usage"].as_bool().unwrap_or(false);
    let (tx, rx) = mpsc::unbounded_channel();
    submit(&s, p, g, tx)?;

    let id = request_id("chatcmpl");
    let (model, created) = (s.name_of(s.variant_of(&b["model"])), now());
    if !stream {
        let (outs, u) = collect(rx, n).await?;
        let choices: Vec<Value> = outs
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let mut msg = json!({"role": "assistant", "content": o.content});
                if !o.reasoning.is_empty() {
                    msg["reasoning_content"] = o.reasoning.clone().into();
                }
                if !o.calls.is_empty() {
                    if o.content.is_empty() {
                        msg["content"] = Value::Null;
                    }
                    msg["tool_calls"] = o.calls.iter().map(call_json).collect();
                }
                let lp = if want_lp { json!({"content": chat_lps(&o.logprobs)}) } else { Value::Null };
                json!({"index": i, "message": msg, "finish_reason": o.finish, "logprobs": lp})
            })
            .collect();
        return Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": choices, "usage": usage(u.prompt, u.completion),
        }))
        .into_response());
    }
    let chunk = move |i: usize, delta: Value, finish: Option<&str>, lp: Option<Value>| {
        let mut c = json!({"index": i, "delta": delta, "finish_reason": finish});
        if let Some(lp) = lp {
            c["logprobs"] = json!({"content": lp});
        }
        json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [c]})
    };
    let head: Vec<SseEvent> = (0..n).map(|i| sse_json(&chunk(i, json!({"role": "assistant", "content": ""}), None, None))).collect();
    let usage_head = chunk(0, json!({}), None, None);
    let body = event_stream(rx, move |ev| match ev {
        Event::Prompt { .. } => vec![],
        Event::Delta { i, content, reasoning, logprobs } => {
            let mut d = Map::new();
            if !reasoning.is_empty() {
                d.insert("reasoning_content".into(), reasoning.into());
            }
            if !content.is_empty() {
                d.insert("content".into(), content.into());
            }
            vec![sse_json(&chunk(i, Value::Object(d), None, want_lp.then(|| chat_lps(&logprobs))))]
        }
        Event::ToolCalls { i, calls } => {
            let calls: Vec<Value> = calls
                .iter()
                .enumerate()
                .map(|(k, c)| {
                    let mut v = call_json(c);
                    v["index"] = k.into();
                    v
                })
                .collect();
            vec![sse_json(&chunk(i, json!({"tool_calls": calls}), None, None))]
        }
        Event::End { i, finish, .. } => vec![sse_json(&chunk(i, json!({}), Some(finish), None))],
        Event::Done { prompt_tokens, completion_tokens, .. } => {
            let mut out = Vec::new();
            if include_usage {
                let mut v = usage_head.clone();
                v["choices"] = json!([]);
                v["usage"] = usage(prompt_tokens, completion_tokens);
                out.push(sse_json(&v));
            }
            out.push(SseEvent::default().data("[DONE]"));
            out
        }
        Event::Error(e) => sse_error(&e),
    });
    let body = futures_util::stream::iter(head).chain(body).map(Ok::<_, std::convert::Infallible>);
    Ok(Sse::new(body).keep_alive(KeepAlive::default()).into_response())
}

pub async fn completions(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Response, ApiError> {
    check_key(&s, &h)?;
    let text = match &b["prompt"] {
        Value::String(p) => p.clone(),
        Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap().to_string(),
        _ => return Err(bad("`prompt` must be a string")),
    };
    let schema = response_format_schema(&b["response_format"])?.or_else(|| b.get("json_schema").cloned());
    let grammar = schema.map(|s| amafloat_engine::grammar::json_lark(&s)).or_else(|| b["grammar"].as_str().map(String::from));
    let p = prepare_raw(&s, &text, grammar)?;
    let mut g = gen_params(&s, &b, false)?;
    if g.max_tokens.is_none() {
        g.max_tokens = Some(16); // OpenAI's default for completions
    }
    // `echo` + `max_tokens: 0` + `logprobs`: score the prompt (perplexity).
    g.echo = b["echo"].as_bool().unwrap_or(false);
    let echo = g.echo.then(|| text.clone());
    let (n, want_lp) = (g.n.max(1), g.logprobs.is_some());
    let stream = b["stream"].as_bool().unwrap_or(false);
    let include_usage = b["stream_options"]["include_usage"].as_bool().unwrap_or(false);
    let (tx, rx) = mpsc::unbounded_channel();
    submit(&s, p, g, tx)?;

    let id = request_id("cmpl");
    let (model, created) = (s.name_of(s.variant_of(&b["model"])), now());
    if !stream {
        let (outs, u) = collect(rx, n).await?;
        let prompt_lps = &outs[0].prompt_logprobs;
        let choices: Vec<Value> = outs
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let lp = match (want_lp, &echo) {
                    (false, _) => Value::Null,
                    (true, None) => completion_lps(&o.logprobs, 0),
                    (true, Some(_)) => completion_lps(&prompt_lps.iter().chain(&o.logprobs).cloned().collect::<Vec<_>>(), 0),
                };
                let text = echo.as_ref().map_or_else(|| o.content.clone(), |p| format!("{p}{}", o.content));
                json!({"index": i, "text": text, "logprobs": lp, "finish_reason": o.finish})
            })
            .collect();
        return Ok(Json(json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": choices, "usage": usage(u.prompt, u.completion),
        }))
        .into_response());
    }
    let chunk = move |i: usize, text: String, finish: Option<&str>, lp: Value| {
        json!({"id": id, "object": "text_completion", "created": created, "model": model,
               "choices": [{"index": i, "text": text, "logprobs": lp, "finish_reason": finish}]})
    };
    let mut offsets = vec![0usize; n];
    let body = event_stream(rx, move |ev| match ev {
        Event::Prompt { logprobs } => {
            // The prompt opens every choice.
            let p = echo.clone().unwrap_or_default();
            (0..n)
                .map(|i| {
                    let lp = if want_lp { completion_lps(&logprobs, 0) } else { Value::Null };
                    offsets[i] = logprobs.iter().map(|t| t.text.len()).sum();
                    sse_json(&chunk(i, p.clone(), None, lp))
                })
                .collect()
        }
        Event::Delta { i, content, logprobs, .. } => {
            let lp = if want_lp { completion_lps(&logprobs, offsets[i]) } else { Value::Null };
            offsets[i] += logprobs.iter().map(|t| t.text.len()).sum::<usize>();
            vec![sse_json(&chunk(i, content, None, lp))]
        }
        Event::ToolCalls { .. } => vec![],
        Event::End { i, finish, .. } => vec![sse_json(&chunk(i, String::new(), Some(finish), Value::Null))],
        Event::Done { prompt_tokens, completion_tokens, .. } => {
            let mut out = Vec::new();
            if include_usage {
                let mut v = chunk(0, String::new(), None, Value::Null);
                v["choices"] = json!([]);
                v["usage"] = usage(prompt_tokens, completion_tokens);
                out.push(sse_json(&v));
            }
            out.push(SseEvent::default().data("[DONE]"));
            out
        }
        Event::Error(e) => sse_error(&e),
    })
    .map(Ok::<_, std::convert::Infallible>);
    Ok(Sse::new(body).keep_alive(KeepAlive::default()).into_response())
}
