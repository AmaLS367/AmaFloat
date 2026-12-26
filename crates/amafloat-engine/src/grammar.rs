//! Constrained decoding (llguidance): JSON mode, JSON schemas and forced tool calls.
//! A `Constraint` masks the logits of each step to the tokens its grammar allows.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use serde_json::{Value, json};
use toktrie::{ApproximateTokEnv, TokRxInfo, TokTrie};

use crate::tools::ToolFormat;

/// Compiles grammars for one tokenizer.
pub struct Grammars {
    factory: Arc<ParserFactory>,
    vocab: usize,
}

impl Grammars {
    /// From the model's tokenizer.json; `eos` is the end-of-turn token the grammar may
    /// end with.
    pub fn new(tokenizer_json: &std::path::Path, eos: u32) -> Result<Self> {
        let j: Value = serde_json::from_slice(&std::fs::read(tokenizer_json)?)?;
        // The llguidance helper panics on tokenizer types it does not know.
        let bytes =
            std::panic::catch_unwind(|| llguidance::token_bytes_from_tokenizer_json(&j)).map_err(|_| anyhow::anyhow!("unsupported tokenizer type"))??;
        let vocab = bytes.len();
        let trie = TokTrie::from(&TokRxInfo::new(vocab as u32, eos), &bytes);
        let env: toktrie::TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut f = ParserFactory::new_simple(&env)?;
        f.quiet();
        Ok(Grammars { factory: Arc::new(f), vocab })
    }

    /// A constraint from a Lark grammar (llguidance's dialect).
    pub fn lark(&self, src: &str) -> Result<Constraint> {
        let p = self.factory.create_parser(TopLevelGrammar::from_lark(src.to_string()))?;
        let m = Matcher::new(Ok(p));
        if let Some(e) = m.get_error() {
            bail!("grammar: {e}");
        }
        Ok(Constraint { m, vocab: self.vocab })
    }
}

#[derive(Clone)]
pub struct Constraint {
    m: Matcher,
    vocab: usize,
}

impl Constraint {
    /// Set the logits of the tokens the grammar does not allow next to -inf. Once the
    /// grammar may end, every token of `eos` stays allowed.
    pub fn mask(&mut self, logits: &mut [f32], eos: &[u32]) -> Result<()> {
        let v = self.m.compute_mask().map_err(|e| anyhow::anyhow!("grammar: {e}"))?;
        let end = self.m.is_accepting().unwrap_or(false);
        for (i, l) in logits.iter_mut().enumerate() {
            if (i >= self.vocab || !v.is_allowed(i as u32)) && !(end && eos.contains(&(i as u32))) {
                *l = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    pub fn accept(&mut self, t: u32) -> Result<()> {
        self.m.consume_token(t).map_err(|e| anyhow::anyhow!("grammar: {e}"))
    }

    /// The grammar is complete and allows nothing more.
    pub fn done(&self) -> bool {
        self.m.is_stopped()
    }
}

/// Lark for any JSON value matching `schema` (leading whitespace allowed).
pub fn json_lark(schema: &Value) -> String {
    format!("start: WS? %json {schema}\nWS: /[ \\t\\n]+/\n")
}

/// Muse Glimmer's addressed messages before the constrained one: private reasoning
/// (`to=self`) or commentary, each closed by <|eom|> and followed by the next header. The
/// generation prompt ends with `<|start|>assistant`.
const MUSE_PRE: &str = "pre: \" to=\" (\"self\" | \"commentary\") <|message|> FREE? <|eom|> <|start|> \"assistant\"\nFREE: /(?s:.+)/\n";

/// As `json_lark`, for Muse Glimmer: the JSON is the body of the `to=user` message.
pub fn muse_json_lark(schema: &Value) -> String {
    format!("start: pre* \" to=user\" <|message|> WS? %json {schema}\nWS: /[ \\t\\n]+/\n{MUSE_PRE}")
}

/// As the Muse template's `esc_attr`.
fn esc_attr(s: &str) -> String {
    s.replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Lark string literal.
fn lit(s: &str) -> String {
    serde_json::to_string(s).unwrap()
}

/// Lark for one or more calls to the `tools` (OpenAI format) in the template's format;
/// `only`: the one function that must be called.
pub fn tool_lark(fmt: ToolFormat, tools: &Value, only: Option<&str>) -> Result<String> {
    let fns: Vec<&Value> =
        tools.as_array().context("tools must be an array")?.iter().map(|t| &t["function"]).filter(|f| only.is_none_or(|n| f["name"] == n)).collect();
    if fns.is_empty() {
        bail!("tool_choice names a function that is not in tools");
    }
    let name = |f: &Value| -> Result<String> { f["name"].as_str().map(String::from).context("tool without a name") };
    let params = |f: &Value| f.get("parameters").cloned().unwrap_or(json!({"type": "object"}));
    Ok(match fmt {
        ToolFormat::QwenJson => {
            let alts: Vec<Value> = fns
                .iter()
                .map(|f| {
                    Ok(json!({"type": "object", "properties": {"name": {"const": name(f)?}, "arguments": params(f)},
                              "required": ["name", "arguments"], "additionalProperties": false}))
                })
                .collect::<Result<_>>()?;
            let schema = if alts.len() == 1 { alts[0].clone() } else { json!({"anyOf": alts}) };
            format!("start: WS? tc (\"\\n\" tc)*\ntc: \"<tool_call>\\n\" %json {schema} \"\\n</tool_call>\"\nWS: /[ \\t\\n]+/\n")
        }
        ToolFormat::QwenXml => {
            // <function=f>\n<parameter=k>\nvalue\n</parameter>\n...</function>
            let mut g = String::from("start: WS? tc (\"\\n\" tc)*\ntc: \"<tool_call>\\n<function=\" fn \"</function>\\n</tool_call>\"\n");
            g += "val[lazy]: /(?s:.*)/ \"\\n</parameter>\\n\"\nWS: /[ \\t\\n]+/\n";
            let mut alts = Vec::new();
            for (i, f) in fns.iter().enumerate() {
                let keys: Vec<String> = f["parameters"]["properties"].as_object().map(|p| p.keys().map(|k| lit(k)).collect()).unwrap_or_default();
                alts.push(format!("{} p{i}*", lit(&format!("{}>\n", name(f)?))));
                if keys.is_empty() {
                    g += &format!("p{i}: \"<parameter=\" /[^>\\n]+/ \">\\n\" val\n");
                } else {
                    g += &format!("p{i}: \"<parameter=\" ({}) \">\\n\" val\n", keys.join(" | "));
                }
            }
            g += &format!("fn: {}\n", alts.join(" | "));
            g
        }
        ToolFormat::Atem => {
            // Muse Glimmer: each call its own message to the function,
            // ` to=f<|message|><atem:function_calls>\n<atem:invoke name="f">\n` params
            // `</atem:invoke>\n</atem:function_calls>`, the next one after <|eom|><|start|>assistant.
            let mut g = String::from("start: pre* tc (<|eom|> <|start|> \"assistant\" tc)*\ntc: \" to=\" fn\n");
            g += "val[lazy]: /(?s:.*)/ \"</atem:parameter>\\n\"\n";
            g += MUSE_PRE;
            let mut alts = Vec::new();
            for (i, f) in fns.iter().enumerate() {
                let n = name(f)?;
                let keys: Vec<String> = f["parameters"]["properties"].as_object().map(|p| p.keys().map(|k| lit(&esc_attr(k))).collect()).unwrap_or_default();
                let head = lit(&format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(&n)));
                alts.push(format!("{} <|message|> {head} p{i}* \"</atem:invoke>\\n</atem:function_calls>\"", lit(&n)));
                let key = if keys.is_empty() { "/[^\"]+/".to_string() } else { format!("({})", keys.join(" | ")) };
                g += &format!("p{i}: \"<atem:parameter name=\\\"\" {key} \"\\\">\" val\n");
            }
            g += &format!("fn: {}\n", alts.join(" | "));
            g
        }
        ToolFormat::Gemma => {
            // <|tool_call>call:f{...}<tool_call|>; strings in <|"|>.
            let names: Vec<String> = fns.iter().map(|f| name(f).map(|n| lit(&n))).collect::<Result<_>>()?;
            format!(
                "start: tc+\ntc: <|tool_call> \"call:\" ({}) \"{{\" body* \"}}\" <tool_call|>\nbody: TEXT | <|\"|>\nTEXT: /[^{{}}]+/ | \"{{\" | \"}}\"\n",
                names.join(" | ")
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::Tokenizer;

    fn models() -> std::path::PathBuf {
        std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"))
    }

    /// Feed `text` (tokenized as the model would write it) through the constraint;
    /// returns whether every token was allowed.
    fn passes(dir: &str, lark: &str, text: &str) -> Option<bool> {
        let d = models().join(dir);
        let tok = Tokenizer::from_file(d.join("tokenizer.json")).ok()?;
        let g = Grammars::new(&d.join("tokenizer.json"), 0).unwrap();
        let mut c = g.lark(lark).unwrap();
        let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
        for &t in &ids {
            let mut l = vec![0f32; g.vocab];
            c.mask(&mut l, &[]).unwrap();
            if l[t as usize] == f32::NEG_INFINITY {
                eprintln!("{dir}: token {t} {:?} rejected", tok.id_to_token(t));
                return Some(false);
            }
            c.accept(t).unwrap();
        }
        Some(true)
    }

    #[test]
    fn json_schema() {
        let s = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
        let Some(ok) = passes("qwen3-0.6b", &json_lark(&s), "\n{\"a\": 5}") else { return };
        assert!(ok);
        assert_eq!(passes("qwen3-0.6b", &json_lark(&s), "{\"a\": \"x\"}"), Some(false));
        let g = muse_json_lark(&s);
        if let Some(ok) = passes("muse-glimmer-tok", &g, " to=user<|message|>{\"a\": 5}") {
            assert!(ok);
        }
        if let Some(ok) = passes("muse-glimmer-tok", &g, " to=self<|message|>Think {\"a\"}.<|eom|><|start|>assistant to=user<|message|>\n{\"a\": 5}") {
            assert!(ok);
        }
        assert_eq!(passes("muse-glimmer-tok", &g, " to=user<|message|>Five"), Some(false));
    }

    #[test]
    fn tool_grammars() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
        let g = tool_lark(ToolFormat::QwenJson, &tools, None).unwrap();
        if let Some(ok) = passes("qwen3-0.6b", &g, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>") {
            assert!(ok);
        }
        let g = tool_lark(ToolFormat::QwenXml, &tools, None).unwrap();
        if let Some(ok) =
            passes("qwen3.5-0.8B", &g, "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis, FR\n</parameter>\n</function>\n</tool_call>")
        {
            assert!(ok);
        }
        let g = tool_lark(ToolFormat::Atem, &tools, None).unwrap();
        let call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        for text in [
            format!(" to=get_weather<|message|>{call}"),
            format!(
                " to=self<|message|>The user wants weather.<|eom|><|start|>assistant to=get_weather<|message|>{call}<|eom|><|start|>assistant to=get_weather<|message|>{call}"
            ),
        ] {
            if let Some(ok) = passes("muse-glimmer-tok", &g, &text) {
                assert!(ok, "{text}");
            }
        }
        assert_ne!(passes("muse-glimmer-tok", &g, " to=user<|message|>Sunny."), Some(true));
        let g = tool_lark(ToolFormat::Gemma, &tools, None).unwrap();
        if let Some(ok) = passes("gemma-4-e2b-it", &g, "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>") {
            assert!(ok);
        }
    }
}
