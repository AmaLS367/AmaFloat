//! Chat prompts: the model's Jinja chat template (as Hugging Face renders it), or a
//! built-in ChatML / Llama 3 template for models that ship none.

use std::borrow::Cow;
use std::path::Path;

use anyhow::{Context, Result, bail};
use minijinja::{Environment, Error, ErrorKind, Value};
use serde_json::{Map, Value as Json};
use tokenizers::Tokenizer;

pub struct ChatTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
    /// Where the template came from (for the startup log).
    pub source: String,
    /// How the template writes tool calls, if it is a format we parse.
    pub tool_format: Option<crate::tools::ToolFormat>,
}

const CHATML: &str = "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
{%- if add_generation_prompt %}<|im_start|>assistant\n{{ think_prefix }}{% endif %}";

const LLAMA3: &str = "{{- bos_token }}{%- for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content | trim }}<|eot_id|>{% endfor %}\
{%- if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}";

/// Minijinja environment configured as transformers renders chat templates, with `src`
/// compiled as the `chat` template.
fn template_env(src: &str) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    // As transformers renders them.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
    env.add_function("strftime_now", strftime_now);
    env.add_filter("tojson", tojson);
    env.add_template_owned("chat", src.to_owned()).map_err(|e| anyhow::anyhow!("chat template: {e:#}"))?;
    Ok(env)
}

/// Rewrite transformers-only statement tags as comments (minijinja rejects them as unknown
/// statements): `{% generation %}` / `{% endgeneration %}` only mark assistant spans for
/// training, and render nothing. Whitespace controls (`-`/`+`) are kept in place, so trimming
/// matches the Python rendering.
fn normalize_template(src: &str) -> Cow<'_, str> {
    if !src.contains("{%") {
        return Cow::Borrowed(src);
    }
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        let Some(end) = after.find("%}") else {
            out.push_str(&rest[i..]);
            return Cow::Owned(out);
        };
        let body = &after[..end];
        match body.trim_matches([' ', '\t', '\r', '\n', '-', '+']) {
            "generation" | "endgeneration" => {
                out.push_str("{#");
                out.push_str(body);
                out.push_str("#}");
            }
            _ => out.push_str(&rest[i..i + 2 + end + 2]),
        }
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    if out == src { Cow::Borrowed(src) } else { Cow::Owned(out) }
}

impl ChatTemplate {
    /// The template of the model in `dir`: `chat_template.jinja`, else tokenizer_config.json's
    /// `chat_template`, else a built-in one chosen from the tokenizer's special tokens.
    pub fn from_dir(dir: &Path, tok: &Tokenizer, model_type: &str) -> Result<Self> {
        let cfg: Json = std::fs::read(dir.join("tokenizer_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Json::Null);
        let special = |k: &str| match &cfg[k] {
            Json::String(s) => s.clone(),
            Json::Object(o) => o.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string(),
            _ => String::new(),
        };
        let (bos, eos) = (special("bos_token"), special("eos_token"));

        let (src, source) = if let Ok(s) = std::fs::read_to_string(dir.join("chat_template.jinja")) {
            (s, "chat_template.jinja".to_string())
        } else if let Some(s) = cfg["chat_template"].as_str() {
            (s.to_string(), "tokenizer_config.json".to_string())
        } else if let Some(list) = cfg["chat_template"].as_array() {
            // Named templates: [{"name": "default", "template": ...}, ...].
            let t = list.iter().find(|t| t["name"] == "default").or(list.first()).context("empty chat_template list")?;
            (t["template"].as_str().context("chat_template without template")?.to_string(), "tokenizer_config.json".to_string())
        } else if tok.token_to_id("<|im_start|>").is_some() {
            // Qwen3 / Qwen4 without a template: thinking off unless asked for.
            let think = if model_type.starts_with("qwen3") {
                "{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}"
            } else if model_type.starts_with("qwen4") {
                "{% if not enable_thinking %}<think></think>{% endif %}"
            } else {
                ""
            };
            (CHATML.replace("{{ think_prefix }}", think), "built-in ChatML".to_string())
        } else if tok.token_to_id("<|start_header_id|>").is_some() {
            (LLAMA3.to_string(), "built-in Llama 3".to_string())
        } else {
            bail!("no chat template in {} and none built in for this tokenizer", dir.display());
        };

        let src = normalize_template(&src).into_owned();
        let tool_format = crate::tools::ToolFormat::from_template(&src);
        let env = template_env(&src)?;
        Ok(ChatTemplate { env, bos, eos, source, tool_format })
    }

    /// Render `messages` (OpenAI format, content already plain text) with a generation
    /// prompt. `kwargs` become template variables (`enable_thinking`, ...).
    pub fn render(&self, messages: &Json, tools: Option<&Json>, kwargs: &Map<String, Json>) -> Result<String> {
        self.render_opts(messages, tools, kwargs, true)
    }

    /// `render`, with or without the generation prompt.
    pub fn render_opts(&self, messages: &Json, tools: Option<&Json>, kwargs: &Map<String, Json>, generation_prompt: bool) -> Result<String> {
        let mut ctx = kwargs.clone();
        ctx.insert("messages".into(), messages.clone());
        ctx.insert("add_generation_prompt".into(), Json::Bool(generation_prompt));
        ctx.insert("bos_token".into(), Json::String(self.bos.clone()));
        ctx.insert("eos_token".into(), Json::String(self.eos.clone()));
        if let Some(t) = tools {
            ctx.insert("tools".into(), t.clone());
        }
        let t = self.env.get_template("chat")?;
        t.render(Value::from_serialize(&ctx)).map_err(|e| {
            // raise_exception's message is the useful part.
            let mut msg = e.to_string();
            if let Some(d) = e.detail() {
                msg = d.to_string();
            }
            anyhow::anyhow!("chat template: {msg}")
        })
    }
}

/// `tojson` as transformers defines it: Python's `json.dumps(x, ensure_ascii=False,
/// indent=indent)`, so `", "` and `": "` separators and no HTML escaping.
fn tojson(v: Value, indent: Option<usize>) -> Result<Value, Error> {
    let j: Json = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let mut out = String::new();
    py_dumps(&j, indent, 0, &mut out);
    Ok(Value::from_safe_string(out))
}

fn py_dumps(v: &Json, indent: Option<usize>, level: usize, out: &mut String) {
    let nl = |out: &mut String, level: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', n * level));
        }
    };
    let (item_sep, key_sep) = if indent.is_some() { (",", ": ") } else { (", ", ": ") };
    match v {
        Json::Array(a) if !a.is_empty() => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                nl(out, level + 1);
                py_dumps(x, indent, level + 1, out);
            }
            nl(out, level);
            out.push(']');
        }
        Json::Object(o) if !o.is_empty() => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                nl(out, level + 1);
                out.push_str(&Json::String(k.clone()).to_string());
                out.push_str(key_sep);
                py_dumps(x, indent, level + 1, out);
            }
            nl(out, level);
            out.push('}');
        }
        x => out.push_str(&x.to_string()),
    }
}

/// `strftime_now(fmt)` (Llama 3.x templates): the current UTC date for %d %m %Y %b %B.
fn strftime_now(fmt: String) -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() / 86400).unwrap_or(0) as i64;
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let name = MONTHS[(m - 1) as usize];
    fmt.replace("%d", &format!("{d:02}")).replace("%m", &format!("{m:02}")).replace("%Y", &y.to_string()).replace("%B", name).replace("%b", &name[..3])
}

/// A message list most chat templates accept, for clients that send what strict
/// templates reject (SillyTavern sends system messages mid-conversation, Gemma's
/// template wants alternating roles): the leading system messages become one, later
/// system messages become user messages, and consecutive messages of the same role are
/// joined. Without any user message, the system text becomes the user message. Messages
/// must have plain-text content; ones with tool calls are kept as they are.
pub fn normalize_roles(msgs: &[Json]) -> Vec<Json> {
    let role = |m: &Json| m["role"].as_str().unwrap_or("").to_string();
    let mut out: Vec<Json> = Vec::with_capacity(msgs.len());
    for m in msgs {
        let mut m = m.clone();
        let r = role(&m);
        if r == "system" && out.iter().any(|x| role(x) != "system") {
            m["role"] = "user".into();
        }
        let joinable = |x: &Json| x.get("tool_calls").is_none() && role(x) != "tool";
        if let Some(last) = out.last_mut()
            && role(last) == role(&m)
            && joinable(last)
            && joinable(&m)
        {
            let a = last["content"].as_str().unwrap_or("").to_string();
            let b = m["content"].as_str().unwrap_or("");
            last["content"] = Json::String(if a.is_empty() {
                b.to_string()
            } else if b.is_empty() {
                a
            } else {
                format!("{a}\n\n{b}")
            });
            continue;
        }
        out.push(m);
    }
    if !out.iter().any(|m| role(m) == "user")
        && let Some(first) = out.iter_mut().find(|m| role(m) == "system")
    {
        first["role"] = "user".into();
    }
    out
}

/// OpenAI message content to plain text: a string, or the text parts of a list.
pub fn content_text(c: &Json) -> Result<String> {
    match c {
        Json::Null => Ok(String::new()),
        Json::String(s) => Ok(s.clone()),
        Json::Array(parts) => {
            let mut s = String::new();
            for p in parts {
                match p["type"].as_str() {
                    Some("text") | None if p["text"].is_string() => s.push_str(p["text"].as_str().unwrap()),
                    Some(t) => bail!("content part of type {t:?} is not supported (text only)"),
                    None => bail!("content part without a type"),
                }
            }
            Ok(s)
        }
        _ => bail!("message content must be a string or a list of parts"),
    }
}

/// Where a piece of an addressed reply (Muse Glimmer) goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Channel {
    /// `to=self`: private reasoning.
    Reasoning,
    /// `to=user`: the answer.
    Answer,
    /// Any other recipient (`commentary`, a tool name).
    Other(String),
}

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const ENDS: [&str; 3] = ["<|eom|>", "<|eot|>", START];

/// Splits Muse Glimmer's addressed messages, decoded with special tokens kept:
/// `[<|start|>assistant] to=R<|message|>body<|eom|>` or `...<|eot|>`. The generation prompt
/// ends with `<|start|>assistant`, so the first header arrives without it. Text is fed in
/// arbitrary chunks; a marker cut between two chunks is held until it completes.
#[derive(Default)]
pub struct Channels {
    buf: String,
    /// The current message's recipient, once its header is complete.
    to: Option<Channel>,
    /// `push_think`: inside the reasoning.
    in_think: bool,
}

impl Channels {
    /// A splitter for tokenizers with Muse Glimmer's markup, `None` otherwise.
    pub fn for_tokenizer(tok: &Tokenizer) -> Option<Self> {
        ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"].iter().all(|t| tok.token_to_id(t).is_some()).then(Self::default)
    }

    /// Feed decoded text; returns the bodies completed so far, with their channels.
    pub fn push(&mut self, text: &str) -> Vec<(Channel, String)> {
        self.buf.push_str(text);
        self.drain(false)
    }

    /// The rest at the end of generation (an unclosed body, or a header without a body).
    pub fn finish(&mut self) -> Vec<(Channel, String)> {
        self.drain(true)
    }

    /// As `push`, but as plain text with the reasoning in `<think>...</think>` (the form
    /// the server's reasoning split reads); `last` closes an open think block.
    pub fn push_think(&mut self, text: &str, last: bool) -> String {
        let mut parts = self.push(text);
        if last {
            parts.extend(self.finish());
        }
        let mut out = String::new();
        for (ch, body) in parts {
            let think = ch == Channel::Reasoning;
            if think != self.in_think {
                out.push_str(if think { "<think>" } else { "</think>\n\n" });
                self.in_think = think;
            }
            out.push_str(&body);
        }
        if last && self.in_think {
            out.push_str("</think>");
            self.in_think = false;
        }
        out
    }

    fn drain(&mut self, last: bool) -> Vec<(Channel, String)> {
        let mut out = Vec::new();
        loop {
            match &self.to {
                None => {
                    let Some(i) = self.buf.find(MESSAGE) else {
                        if last && !self.buf.trim().is_empty() {
                            out.push((Channel::Answer, std::mem::take(&mut self.buf)));
                        }
                        break;
                    };
                    let head = self.buf[..i].trim_start_matches(START).trim();
                    let head = head.strip_prefix("assistant").unwrap_or(head).trim();
                    self.to = Some(match head.strip_prefix("to=").map(str::trim) {
                        Some("self") => Channel::Reasoning,
                        Some("user") | None => Channel::Answer,
                        Some(r) => Channel::Other(r.to_string()),
                    });
                    self.buf.drain(..i + MESSAGE.len());
                }
                Some(to) => {
                    let end = ENDS.iter().filter_map(|m| self.buf.find(m).map(|i| (i, m.len()))).min();
                    let (body, rest) = match end {
                        Some((i, n)) => (i, i + n),
                        None if last => (self.buf.len(), self.buf.len()),
                        None => {
                            // Emit all but a possible marker prefix at the end.
                            let keep = ENDS.iter().map(|m| held(&self.buf, m)).max().unwrap_or(0);
                            let n = self.buf.len() - keep;
                            if n > 0 {
                                out.push((to.clone(), self.buf.drain(..n).collect()));
                            }
                            break;
                        }
                    };
                    if body > 0 {
                        out.push((to.clone(), self.buf[..body].to_string()));
                    }
                    // `<|start|>` opens the next header; keep it there.
                    let rest = if self.buf[body..].starts_with(START) { body } else { rest };
                    self.buf.drain(..rest);
                    self.to = None;
                    if last && self.buf.is_empty() {
                        break;
                    }
                }
            }
        }
        out
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of `marker`.
fn held(s: &str, marker: &str) -> usize {
    (1..marker.len().min(s.len() + 1)).rev().find(|&n| s.is_char_boundary(s.len() - n) && marker.starts_with(&s[s.len() - n..])).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(chunks: &[&str]) -> Vec<(Channel, String)> {
        let mut c = Channels::default();
        let mut out: Vec<(Channel, String)> = Vec::new();
        let mut parts: Vec<_> = chunks.iter().flat_map(|s| c.push(s)).collect();
        parts.extend(c.finish());
        for p in parts {
            match out.last_mut() {
                Some((ch, s)) if *ch == p.0 => s.push_str(&p.1),
                _ => out.push(p),
            }
        }
        out
    }

    #[test]
    fn channels() {
        let r = |s: &str| (Channel::Reasoning, s.to_string());
        let a = |s: &str| (Channel::Answer, s.to_string());
        let whole = " to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Blue.<|eot|>";
        assert_eq!(split(&[whole]), vec![r("Think."), a("Blue.")]);
        // Every split point, markers cut in half included.
        for i in 1..whole.len() {
            assert_eq!(split(&[&whole[..i], &whole[i..]]), vec![r("Think."), a("Blue.")], "split at {i}");
        }
        // Answer only, unclosed at the end (max tokens).
        assert_eq!(split(&[" to=user<|message|>Bl", "ue"]), vec![a("Blue")]);
        // A tool recipient, and text after the last message (--ignore-eos).
        assert_eq!(
            split(&[" to=get_weather<|message|><atem:function_calls/><|eot|>more"]),
            vec![(Channel::Other("get_weather".into()), "<atem:function_calls/>".into()), a("more")]
        );
        // A header that never gets its body.
        assert_eq!(split(&[" to=se"]), vec![a(" to=se")]);
    }

    /// A tool round trip in Muse Glimmer's template (when its tokenizer is under models/):
    /// the call as the server returns it, then the tool's result.
    #[test]
    fn muse_tool_round_trip() {
        let d = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/muse-glimmer-tok"));
        let Ok(tok) = Tokenizer::from_file(d.join("tokenizer.json")) else { return };
        let t = ChatTemplate::from_dir(d, &tok, "muse_glimmer").unwrap();
        assert_eq!(t.tool_format, Some(crate::tools::ToolFormat::Atem));
        let tools = serde_json::json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
        let msgs = serde_json::json!([
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": null, "reasoning_content": "Call the tool.",
             "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C"}
        ]);
        let mut kw = Map::new();
        kw.insert("current_date".into(), Json::String("2026-12-21".into()));
        let s = t.render(&msgs, Some(&tools), &kw).unwrap();
        let call = "<|start|>assistant to=self<|message|>Call the tool.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
                    <atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        assert!(s.contains(call), "{s}");
        assert!(s.contains("<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nSunny, 21 C\n</tool_output><|eot|>"), "{s}");
        assert!(s.ends_with("<|start|>assistant"));
        // What the model writes for that call parses back to it.
        let mut c = Channels::default();
        let text = c.push_think(" to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", true);
        let (calls, rest) = crate::tools::ToolFormat::Atem.parse(&text, &tools).unwrap();
        assert_eq!((calls[0].name.as_str(), &calls[0].arguments, rest.as_str()), ("get_weather", &serde_json::json!({"city": "Paris"}), ""));
    }

    #[test]
    fn channels_as_think() {
        let whole = " to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Blue.<|eot|>";
        for i in 1..whole.len() {
            let mut c = Channels::default();
            let s = c.push_think(&whole[..i], false) + &c.push_think(&whole[i..], false) + &c.push_think("", true);
            assert_eq!(s, "<think>Think.</think>\n\nBlue.", "split at {i}");
        }
        // Cut off while reasoning (max tokens).
        let mut c = Channels::default();
        assert_eq!(c.push_think(" to=self<|message|>Hm", false) + &c.push_think("", true), "<think>Hm</think>");
    }

    /// Renders the conversations of `$AMAF_TEMPLATE_CASES` (JSON: [{messages, kwargs}])
    /// with every model under ../../models into `$AMAF_TEMPLATE_OUT/<model>.json`, for
    /// comparison with the Python (jinja2) rendering.
    #[test]
    #[ignore]
    fn render_models() {
        let (Ok(cases), Ok(out)) = (std::env::var("AMAF_TEMPLATE_CASES"), std::env::var("AMAF_TEMPLATE_OUT")) else { return };
        let cases: Vec<Json> = serde_json::from_slice(&std::fs::read(cases).unwrap()).unwrap();
        for d in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")).unwrap() {
            let d = d.unwrap().path();
            let Ok(tok) = Tokenizer::from_file(d.join("tokenizer.json")) else { continue };
            let cfg: Json = serde_json::from_slice(&std::fs::read(d.join("config.json")).unwrap()).unwrap();
            let ty = cfg["model_type"].as_str().unwrap_or("").to_string();
            let t = match ChatTemplate::from_dir(&d, &tok, &ty) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("{}: {e:#}", d.display());
                    continue;
                }
            };
            let r: Vec<Json> = cases
                .iter()
                .map(|c| match t.render(&c["messages"], None, c["kwargs"].as_object().unwrap_or(&Map::new())) {
                    Ok(s) => Json::String(s),
                    Err(e) => json_err(e),
                })
                .collect();
            let name = d.file_name().unwrap().to_string_lossy().to_string();
            std::fs::write(format!("{out}/{name}.json"), serde_json::to_string_pretty(&json_obj(&t.source, r)).unwrap()).unwrap();
        }
    }

    fn render_raw(src: &str) -> Result<String> {
        let env = template_env(src)?;
        let ctx = Json::Object(Map::new());
        Ok(env.get_template("chat")?.render(Value::from_serialize(&ctx))?)
    }

    /// Renders `src` the way `ChatTemplate::from_dir` compiles a model template.
    fn render_src(src: &str) -> Result<String> {
        render_raw(&normalize_template(src))
    }

    #[test]
    fn generation_tags_become_comments() {
        let n = |s: &str| normalize_template(s).into_owned();
        assert_eq!(n("a{% generation %}b{% endgeneration %}c"), "a{# generation #}b{# endgeneration #}c");
        assert_eq!(n("a{%- generation -%}b{%- endgeneration -%}c"), "a{#- generation -#}b{#- endgeneration -#}c");
        assert_eq!(n("a{% generation %}b"), "a{# generation #}b");
        assert_eq!(n("plain {{ x }} text"), "plain {{ x }} text");
        // Close, but not a generation tag: copied as is (and still a syntax error).
        assert_eq!(n("{% generation_count %}"), "{% generation_count %}");
    }

    #[test]
    fn generation_tags_render() {
        let r = |s: &str| render_src(s).unwrap();
        assert_eq!(r("a{% generation %}b{% endgeneration %}c"), "abc");
        assert_eq!(r("a {%- generation -%} b {%- endgeneration -%} c"), "abc");
        // trim_blocks / lstrip_blocks behave as for any other block.
        assert_eq!(r("A\n{% generation %}\nB{% endgeneration %}\nC"), "A\nBC");
        assert_eq!(r("A\n  {%- generation -%}\n  B\n  {%- endgeneration %}\nC"), "ABC");
    }

    #[test]
    fn unknown_statement_still_errors() {
        assert!(render_src("{% not_a_tag %}").is_err());
        assert!(render_src("{% generation_count %}").is_err());
    }

    #[test]
    fn from_dir_normalizes_template() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), "A{% generation %}{{ messages[0].content }}{% endgeneration %}").unwrap();
        let tok_json = r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"</w>":0},"unk_token":"</w>"}}"#;
        let tok = Tokenizer::from_bytes(tok_json).unwrap();
        let t = ChatTemplate::from_dir(dir.path(), &tok, "qwen4").unwrap();
        let msgs = serde_json::json!([{"role": "user", "content": "hi"}]);
        assert_eq!(t.render(&msgs, None, &Map::new()).unwrap(), "Ahi");
    }

    #[test]
    fn normalize() {
        let m = |r: &str, c: &str| serde_json::json!({"role": r, "content": c});
        let got = normalize_roles(&[m("system", "a"), m("system", "b"), m("user", "q"), m("system", "c"), m("assistant", "x"), m("assistant", "y")]);
        assert_eq!(got, vec![m("system", "a\n\nb"), m("user", "q\n\nc"), m("assistant", "x\n\ny")]);
        assert_eq!(normalize_roles(&[m("system", "only")]), vec![m("user", "only")]);
    }

    fn json_err(e: anyhow::Error) -> Json {
        let mut m = Map::new();
        m.insert("error".into(), Json::String(format!("{e:#}")));
        Json::Object(m)
    }

    fn json_obj(source: &str, r: Vec<Json>) -> Json {
        let mut m = Map::new();
        m.insert("source".into(), Json::String(source.into()));
        m.insert("renders".into(), Json::Array(r));
        Json::Object(m)
    }
}
