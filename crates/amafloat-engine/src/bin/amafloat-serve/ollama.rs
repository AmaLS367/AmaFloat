//! Ollama API: /api/tags, /api/ps, /api/show, /api/chat, /api/generate (NDJSON streaming,
//! on by default as in Ollama).

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::worker::Event;
use crate::{ApiError, AppState, ChatIn, Gen, Prepared, ToolChoice, bad, check_key, collect, event_stream, prepare_chat, prepare_raw, submit};

/// RFC 3339 UTC time, as Ollama writes `created_at`.
fn rfc3339(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let (secs, nanos) = (d.as_secs() as i64, d.subsec_nanos());
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{day:02}T{:02}:{:02}:{:02}.{nanos:09}Z", rem / 3600, rem / 60 % 60, rem % 60)
}

fn details(s: &AppState) -> Value {
    json!({"parent_model": "", "format": "amaf", "family": s.model_type, "families": [s.model_type],
           "parameter_size": "", "quantization_level": "BF16 (lossless)"})
}

fn model_entry(s: &AppState, name: &str) -> Value {
    json!({"name": name, "model": name, "modified_at": rfc3339(s.started), "size": s.size,
           "digest": "", "details": details(s)})
}

pub async fn tags(State(s): State<Arc<AppState>>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    let models: Vec<Value> = std::iter::once(&s.model_id).chain(&s.variants).map(|n| model_entry(&s, n)).collect();
    Ok(Json(json!({"models": models})))
}

pub async fn ps(State(s): State<Arc<AppState>>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    let mut m = model_entry(&s, &s.model_id);
    m["size_vram"] = s.size.into();
    m["context_length"] = s.context.into();
    m["expires_at"] = "2100-01-01T00:00:00Z".into();
    Ok(Json(json!({"models": [m]})))
}

pub async fn show(State(s): State<Arc<AppState>>, h: HeaderMap) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    let mut caps = vec!["completion"];
    if s.template.as_ref().is_some_and(|t| t.tool_format.is_some()) {
        caps.push("tools");
    }
    if s.tok.token_to_id("<think>").is_some() {
        caps.push("thinking");
    }
    let mut info = Map::new();
    info.insert("general.architecture".into(), s.model_type.clone().into());
    info.insert(format!("{}.context_length", s.model_type), s.context.into());
    Ok(Json(json!({
        "license": "", "modelfile": "", "parameters": "", "template": "",
        "details": details(&s), "model_info": info, "capabilities": caps,
        "modified_at": rfc3339(s.started),
    })))
}

/// Ollama `options` (and `format`) to generation settings.
fn gen_params(s: &AppState, b: &Value) -> Gen {
    let mut g = Gen::new(s);
    g.variant = s.variant_of(&b["model"]);
    let o = &b["options"];
    let p = &mut g.sampling;
    let f = |k: &str| o[k].as_f64().map(|x| x as f32);
    if let Some(x) = f("temperature") {
        p.temperature = x;
    }
    if let Some(x) = f("top_p") {
        p.top_p = x;
    }
    if let Some(x) = o["top_k"].as_i64() {
        p.top_k = x.max(0) as usize;
    }
    if let Some(x) = f("min_p") {
        p.min_p = x;
    }
    if let Some(x) = f("repeat_penalty") {
        p.repetition_penalty = x;
    }
    if let Some(x) = f("presence_penalty") {
        p.presence_penalty = x;
    }
    if let Some(x) = f("frequency_penalty") {
        p.frequency_penalty = x;
    }
    if let Some(x) = o["seed"].as_i64() {
        p.seed = x as u64;
    }
    g.max_tokens = o["num_predict"].as_i64().filter(|&n| n >= 0).map(|n| n as usize);
    g.stop = o["stop"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    g
}

/// `format`: "json" or a JSON schema.
fn format_schema(b: &Value) -> Option<Value> {
    match &b["format"] {
        Value::String(f) if f == "json" => Some(json!({})),
        Value::Object(_) => Some(b["format"].clone()),
        _ => None,
    }
}

/// `think`: true / false, or "low" / "medium" / "high" (all on).
fn think_kwargs(b: &Value) -> Map<String, Value> {
    let mut k = Map::new();
    match &b["think"] {
        Value::Bool(t) => {
            k.insert("enable_thinking".into(), (*t).into());
        }
        Value::String(_) => {
            k.insert("enable_thinking".into(), true.into());
        }
        _ => {}
    }
    k
}

/// Ollama messages to the server's (OpenAI-style) messages.
fn messages(b: &Value) -> Result<Vec<Value>, ApiError> {
    let msgs = b["messages"].as_array().ok_or_else(|| bad("`messages` must be an array"))?;
    let mut out = Vec::with_capacity(msgs.len());
    for (k, m) in msgs.iter().enumerate() {
        if m["images"].as_array().is_some_and(|a| !a.is_empty()) {
            return Err(bad("images are not supported"));
        }
        let mut o = json!({"role": m["role"], "content": m["content"].as_str().unwrap_or("")});
        if let Some(t) = m["thinking"].as_str() {
            o["reasoning_content"] = t.into();
        }
        if let Some(calls) = m["tool_calls"].as_array() {
            o["tool_calls"] =
                calls.iter().enumerate().map(|(i, c)| json!({"id": format!("call_{k}_{i}"), "type": "function", "function": c["function"]})).collect();
        }
        if let Some(n) = m["tool_name"].as_str() {
            o["name"] = n.into();
        }
        out.push(o);
    }
    Ok(out)
}

fn line(v: &Value) -> Bytes {
    let mut s = v.to_string();
    s.push('\n');
    Bytes::from(s)
}

/// What /api/chat and /api/generate differ in: the text field and the message wrapper.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Chat,
    Generate,
}

/// The NDJSON stream or the single response of a job.
async fn respond(s: &AppState, kind: Kind, p: Prepared, g: Gen, stream: bool) -> Result<Response, ApiError> {
    let (tx, rx) = mpsc::unbounded_channel();
    let model = s.name_of(g.variant);
    submit(s, p, g, tx)?;
    let piece = move |content: &str, thinking: &str, calls: Option<Value>| -> Value {
        let mut v = json!({"model": model, "created_at": rfc3339(SystemTime::now())});
        if kind == Kind::Chat {
            let mut m = json!({"role": "assistant", "content": content});
            if !thinking.is_empty() {
                m["thinking"] = thinking.into();
            }
            if let Some(c) = calls {
                m["tool_calls"] = c;
            }
            v["message"] = m;
        } else {
            v["response"] = content.into();
            if !thinking.is_empty() {
                v["thinking"] = thinking.into();
            }
        }
        v
    };
    let ns = |secs: f64| (secs * 1e9) as u64;
    let finish = move |v: &mut Value, reason: &str, p: usize, c: usize, pf: f64, dec: f64| {
        v["done"] = true.into();
        v["done_reason"] = (if reason == "length" { "length" } else { "stop" }).into();
        v["total_duration"] = ns(pf + dec).into();
        v["load_duration"] = 0.into();
        v["prompt_eval_count"] = p.into();
        v["prompt_eval_duration"] = ns(pf).into();
        v["eval_count"] = c.into();
        v["eval_duration"] = ns(dec).into();
    };
    let calls_json = |calls: &[crate::worker::Call]| -> Value {
        calls.iter().enumerate().map(|(i, c)| json!({"id": c.id, "function": {"index": i, "name": c.name, "arguments": c.arguments}})).collect()
    };
    if !stream {
        let (outs, u) = collect(rx, 1).await?;
        let o = &outs[0];
        let mut v = piece(&o.content, &o.reasoning, (!o.calls.is_empty()).then(|| calls_json(&o.calls)));
        finish(&mut v, o.finish, u.prompt, u.completion, u.prompt_secs, u.gen_secs);
        return Ok(Json(v).into_response());
    }
    let mut reason = "stop";
    let body = event_stream(rx, move |ev| match ev {
        Event::Prompt { .. } => vec![],
        Event::Delta { content, reasoning, .. } => vec![line(&{
            let mut v = piece(&content, &reasoning, None);
            v["done"] = false.into();
            v
        })],
        Event::ToolCalls { calls, .. } => vec![line(&{
            let mut v = piece("", "", Some(calls_json(&calls)));
            v["done"] = false.into();
            v
        })],
        Event::End { finish, .. } => {
            reason = finish;
            vec![]
        }
        Event::Done { prompt_tokens, completion_tokens, prompt_secs, gen_secs } => {
            let mut v = piece("", "", None);
            finish(&mut v, reason, prompt_tokens, completion_tokens, prompt_secs, gen_secs);
            vec![line(&v)]
        }
        Event::Error(e) => vec![line(&json!({"error": e}))],
    })
    .map(Ok::<_, std::convert::Infallible>);
    Ok(([("content-type", "application/x-ndjson")], Body::from_stream(body)).into_response())
}

pub async fn chat(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Response, ApiError> {
    check_key(&s, &h)?;
    let msgs = messages(&b)?;
    if msgs.is_empty() {
        // Ollama loads the model on an empty chat.
        return Ok(Json(json!({"model": s.model_id, "created_at": rfc3339(SystemTime::now()),
                               "message": {"role": "assistant", "content": ""}, "done": true, "done_reason": "load"}))
        .into_response());
    }
    let c = ChatIn {
        messages: msgs,
        tools: b.get("tools").cloned(),
        tool_choice: ToolChoice::Auto,
        kwargs: think_kwargs(&b),
        schema: format_schema(&b),
        grammar: None,
    };
    let p = prepare_chat(&s, c)?;
    respond(&s, Kind::Chat, p, gen_params(&s, &b), b["stream"].as_bool().unwrap_or(true)).await
}

pub async fn generate(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Response, ApiError> {
    check_key(&s, &h)?;
    if b["images"].as_array().is_some_and(|a| !a.is_empty()) {
        return Err(bad("images are not supported"));
    }
    let prompt = b["prompt"].as_str().unwrap_or("");
    if prompt.is_empty() {
        return Ok(
            Json(json!({"model": s.model_id, "created_at": rfc3339(SystemTime::now()), "response": "", "done": true, "done_reason": "load"})).into_response()
        );
    }
    let schema = format_schema(&b);
    let p = if b["raw"].as_bool().unwrap_or(false) {
        prepare_raw(&s, prompt, schema.map(|x| amafloat_engine::grammar::json_lark(&x)))?
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = b["system"].as_str() {
            msgs.push(json!({"role": "system", "content": sys}));
        }
        msgs.push(json!({"role": "user", "content": prompt}));
        prepare_chat(&s, ChatIn { messages: msgs, tools: None, tool_choice: ToolChoice::Auto, kwargs: think_kwargs(&b), schema, grammar: None })?
    };
    respond(&s, Kind::Generate, p, gen_params(&s, &b), b["stream"].as_bool().unwrap_or(true)).await
}

#[cfg(test)]
mod tests {
    #[test]
    fn rfc3339() {
        let t = std::time::UNIX_EPOCH + std::time::Duration::new(1_765_400_000, 5);
        assert_eq!(super::rfc3339(t), "2025-12-10T20:53:20.000000005Z");
    }
}
