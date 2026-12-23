//! Anthropic Messages API: /v1/messages (with SSE streaming) and /v1/messages/count_tokens.

use std::collections::HashMap;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::worker::Event;
use crate::{ApiError, AppState, ChatIn, Gen, ToolChoice, bad, check_key, collect, event_stream, prepare_chat, request_id, submit};

/// The text of a string or a list of blocks (text blocks only).
fn blocks_text(c: &Value) -> Result<String, ApiError> {
    match c {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(a) => {
            let mut s = String::new();
            for b in a {
                match b["type"].as_str() {
                    Some("text") => s.push_str(b["text"].as_str().unwrap_or("")),
                    Some(t) => return Err(bad(format!("content block of type {t:?} is not supported here"))),
                    None => return Err(bad("content block without a type")),
                }
            }
            Ok(s)
        }
        _ => Err(bad("content must be a string or a list of blocks")),
    }
}

/// An Anthropic request to the server's chat request.
fn chat_in(b: &Value) -> Result<ChatIn, ApiError> {
    let mut msgs = Vec::new();
    let system = blocks_text(&b["system"])?;
    if !system.is_empty() {
        msgs.push(json!({"role": "system", "content": system}));
    }
    let mut names: HashMap<String, String> = HashMap::new();
    for m in b["messages"].as_array().ok_or_else(|| bad("`messages` must be an array"))? {
        let role = m["role"].as_str().ok_or_else(|| bad("message without a role"))?;
        let blocks: Vec<Value> = match &m["content"] {
            Value::String(s) => vec![json!({"type": "text", "text": s})],
            Value::Array(a) => a.clone(),
            _ => return Err(bad("content must be a string or a list of blocks")),
        };
        let (mut text, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
        for bl in &blocks {
            match bl["type"].as_str().unwrap_or("") {
                "text" => text.push_str(bl["text"].as_str().unwrap_or("")),
                "thinking" => reasoning.push_str(bl["thinking"].as_str().unwrap_or("")),
                "redacted_thinking" => {}
                "tool_use" => {
                    let (id, name) = (bl["id"].as_str().unwrap_or(""), bl["name"].as_str().unwrap_or(""));
                    names.insert(id.to_string(), name.to_string());
                    calls.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": bl["input"]}}));
                }
                "tool_result" => {
                    let id = bl["tool_use_id"].as_str().unwrap_or("");
                    let mut t = json!({"role": "tool", "tool_call_id": id, "content": blocks_text(&bl["content"])?});
                    if let Some(n) = names.get(id) {
                        t["name"] = n.clone().into();
                    }
                    msgs.push(t);
                }
                t => return Err(bad(format!("content block of type {t:?} is not supported"))),
            }
        }
        if role == "assistant" {
            let mut a = json!({"role": "assistant", "content": text});
            if !reasoning.is_empty() {
                a["reasoning_content"] = reasoning.into();
            }
            if !calls.is_empty() {
                a["tool_calls"] = calls.into();
            }
            msgs.push(a);
        } else if !text.is_empty() {
            msgs.push(json!({"role": role, "content": text}));
        }
    }
    let tools: Vec<Value> = b["tools"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|t| t.get("input_schema").is_some())
                .map(|t| json!({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}))
                .collect()
        })
        .unwrap_or_default();
    let tool_choice = match b["tool_choice"]["type"].as_str() {
        Some("none") => ToolChoice::None,
        Some("any") => ToolChoice::Required,
        Some("tool") => ToolChoice::Named(b["tool_choice"]["name"].as_str().ok_or_else(|| bad("tool_choice.name missing"))?.to_string()),
        _ => ToolChoice::Auto,
    };
    let mut kwargs = Map::new();
    match b["thinking"]["type"].as_str() {
        Some("enabled") | Some("adaptive") => {
            kwargs.insert("enable_thinking".into(), true.into());
        }
        Some("disabled") => {
            kwargs.insert("enable_thinking".into(), false.into());
        }
        _ => {}
    }
    Ok(ChatIn { messages: msgs, tools: (!tools.is_empty()).then_some(Value::Array(tools)), tool_choice, kwargs, schema: None, grammar: None })
}

fn gen_params(s: &AppState, b: &Value) -> Gen {
    let mut g = Gen::new(s);
    g.variant = s.variant_of(&b["model"]);
    let f = |k: &str| b[k].as_f64().map(|x| x as f32);
    if let Some(x) = f("temperature") {
        g.sampling.temperature = x;
    }
    if let Some(x) = f("top_p") {
        g.sampling.top_p = x;
    }
    if let Some(x) = b["top_k"].as_i64() {
        g.sampling.top_k = x.max(0) as usize;
    }
    g.max_tokens = b["max_tokens"].as_u64().map(|m| m as usize);
    g.stop = b["stop_sequences"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    g
}

fn stop_reason(finish: &str) -> &'static str {
    match finish {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    }
}

fn ev(name: &str, v: Value) -> SseEvent {
    SseEvent::default().event(name).data(v.to_string())
}

pub async fn count_tokens(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Json<Value>, ApiError> {
    check_key(&s, &h)?;
    Ok(Json(json!({"input_tokens": prepare_chat(&s, chat_in(&b)?)?.prompt.len()})))
}

/// Which content block is open while streaming.
#[derive(PartialEq, Clone, Copy)]
enum Block {
    None,
    Thinking,
    Text,
}

pub async fn messages(State(s): State<Arc<AppState>>, h: HeaderMap, Json(b): Json<Value>) -> Result<Response, ApiError> {
    check_key(&s, &h)?;
    let p = prepare_chat(&s, chat_in(&b)?)?;
    let n_prompt = p.prompt.len();
    let stream = b["stream"].as_bool().unwrap_or(false);
    let (tx, rx) = mpsc::unbounded_channel();
    submit(&s, p, gen_params(&s, &b), tx)?;
    let id = request_id("msg");
    let model = s.name_of(s.variant_of(&b["model"]));

    if !stream {
        let (outs, u) = collect(rx, 1).await?;
        let o = &outs[0];
        let mut content = Vec::new();
        if !o.reasoning.is_empty() {
            content.push(json!({"type": "thinking", "thinking": o.reasoning, "signature": ""}));
        }
        if !o.content.is_empty() {
            content.push(json!({"type": "text", "text": o.content}));
        }
        for c in &o.calls {
            content.push(json!({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}));
        }
        return Ok(Json(json!({
            "id": id, "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop_reason(o.finish), "stop_sequence": null,
            "usage": {"input_tokens": u.prompt, "output_tokens": u.completion},
        }))
        .into_response());
    }

    let start = ev(
        "message_start",
        json!({"type": "message_start", "message": {
        "id": id, "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": n_prompt, "output_tokens": 0}}}),
    );
    let (mut open, mut index, mut finish) = (Block::None, 0usize, "stop");
    let body = event_stream(rx, move |e| {
        let mut out = Vec::new();
        // Close the open block and open `want` (if it differs).
        let switch = |out: &mut Vec<SseEvent>, want: Block, open: &mut Block, index: &mut usize| {
            if *open == want {
                return;
            }
            if *open != Block::None {
                if *open == Block::Thinking {
                    out.push(ev(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": *index, "delta": {"type": "signature_delta", "signature": ""}}),
                    ));
                }
                out.push(ev("content_block_stop", json!({"type": "content_block_stop", "index": *index})));
                *index += 1;
            }
            match want {
                Block::Thinking => out.push(ev(
                    "content_block_start",
                    json!({"type": "content_block_start", "index": *index, "content_block": {"type": "thinking", "thinking": ""}}),
                )),
                Block::Text => {
                    out.push(ev("content_block_start", json!({"type": "content_block_start", "index": *index, "content_block": {"type": "text", "text": ""}})))
                }
                Block::None => {}
            }
            *open = want;
        };
        match e {
            Event::Delta { content, reasoning, .. } => {
                if !reasoning.is_empty() {
                    switch(&mut out, Block::Thinking, &mut open, &mut index);
                    out.push(ev(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": index, "delta": {"type": "thinking_delta", "thinking": reasoning}}),
                    ));
                }
                if !content.is_empty() {
                    switch(&mut out, Block::Text, &mut open, &mut index);
                    out.push(ev(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": content}}),
                    ));
                }
            }
            Event::ToolCalls { calls, .. } => {
                switch(&mut out, Block::None, &mut open, &mut index);
                for c in calls {
                    out.push(ev(
                        "content_block_start",
                        json!({"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": c.id, "name": c.name, "input": {}}}),
                    ));
                    out.push(ev(
                        "content_block_delta",
                        json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": c.arguments.to_string()}}),
                    ));
                    out.push(ev("content_block_stop", json!({"type": "content_block_stop", "index": index})));
                    index += 1;
                }
            }
            Event::Prompt { .. } => {}
            Event::End { finish: f, .. } => finish = f,
            Event::Done { completion_tokens, .. } => {
                switch(&mut out, Block::None, &mut open, &mut index);
                out.push(ev("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": stop_reason(finish), "stop_sequence": null}, "usage": {"output_tokens": completion_tokens}})));
                out.push(ev("message_stop", json!({"type": "message_stop"})));
            }
            Event::Error(e) => out.push(ev("error", json!({"type": "error", "error": {"type": "api_error", "message": e}}))),
        }
        out
    });
    let body = futures_util::stream::iter([start]).chain(body).map(Ok::<_, std::convert::Infallible>);
    Ok(Sse::new(body).keep_alive(KeepAlive::default()).into_response())
}
