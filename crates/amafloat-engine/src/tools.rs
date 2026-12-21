//! Tool calls in model output, in the formats the supported chat templates teach the
//! model, turned into OpenAI `tool_calls`.

use serde_json::{Map, Value};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ToolFormat {
    /// `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` (Qwen2.5, Qwen3, Hermes).
    QwenJson,
    /// `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
    /// (Qwen3.5, Qwen4, Qwen3-Coder). Either Qwen format parses both.
    QwenXml,
    /// `<|tool_call>call:name{k:v,...}<tool_call|>`, strings quoted with `<|"|>` (Gemma 4).
    Gemma,
    /// `<atem:function_calls>\n<atem:invoke name="f">\n<atem:parameter name="k">v</atem:parameter>\n
    /// </atem:invoke>\n</atem:function_calls>`, one call per addressed message (Muse Glimmer).
    Atem,
}

/// A parsed call: the function name and its arguments (a JSON object).
#[derive(Debug, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: Value,
}

const GQ: &str = "<|\"|>";

impl ToolFormat {
    /// The format a chat template writes tool calls in, if it is one we parse.
    pub fn from_template(src: &str) -> Option<Self> {
        if src.contains("<atem:function_calls>") {
            Some(ToolFormat::Atem)
        } else if src.contains("<|tool_call>") {
            Some(ToolFormat::Gemma)
        } else if src.contains("<tool_call>") && src.contains("<function=") {
            Some(ToolFormat::QwenXml)
        } else if src.contains("<tool_call>") {
            Some(ToolFormat::QwenJson)
        } else {
            None
        }
    }

    /// The text that opens a call.
    pub fn open(self) -> &'static str {
        match self {
            ToolFormat::QwenJson | ToolFormat::QwenXml => "<tool_call>",
            ToolFormat::Gemma => "<|tool_call>",
            ToolFormat::Atem => "<atem:function_calls>",
        }
    }

    fn close(self) -> &'static str {
        match self {
            ToolFormat::QwenJson | ToolFormat::QwenXml => "</tool_call>",
            ToolFormat::Gemma => "<tool_call|>",
            ToolFormat::Atem => "</atem:function_calls>",
        }
    }

    /// Whether the special tokens must stay in the decoded text (Gemma's markers are
    /// special tokens).
    pub fn keeps_special(self) -> bool {
        self == ToolFormat::Gemma
    }

    /// Parses `text`, which starts with the opening marker: the calls, and the text
    /// after the last one. `None` if it is not well-formed. `tools` (the request's tool
    /// list) gives the parameter types of the XML format, whose values are untyped.
    pub fn parse(self, text: &str, tools: &Value) -> Option<(Vec<Call>, String)> {
        let mut rest = text.trim_start();
        let mut calls = Vec::new();
        while let Some(r) = rest.strip_prefix(self.open()) {
            // A missing close is fine at the very end (EOS right after the call).
            let (body, after) = match r.find(self.close()) {
                Some(i) => (&r[..i], &r[i + self.close().len()..]),
                None => (r, ""),
            };
            calls.push(match self {
                ToolFormat::QwenJson | ToolFormat::QwenXml => qwen_call(body, tools)?,
                ToolFormat::Gemma => gemma_call(body)?,
                ToolFormat::Atem => atem_call(body, tools)?,
            });
            rest = after.trim_start();
        }
        (!calls.is_empty()).then(|| (calls, rest.to_string()))
    }
}

fn qwen_call(body: &str, tools: &Value) -> Option<Call> {
    let b = body.trim();
    if b.starts_with('{') {
        let v: Value = serde_json::from_str(b).ok()?;
        let name = v["name"].as_str()?.to_string();
        let mut arguments = v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or(Value::Object(Map::new()));
        if let Value::String(s) = &arguments {
            arguments = serde_json::from_str(s).ok()?;
        }
        return arguments.is_object().then_some(Call { name, arguments });
    }
    // XML: <function=name>\n<parameter=k>\nvalue\n</parameter>\n...</function>
    let r = b.strip_prefix("<function=")?;
    let i = r.find('>')?;
    let name = r[..i].trim().to_string();
    let mut r = &r[i + 1..];
    let props = properties(tools, &name);
    let mut args = Map::new();
    loop {
        r = r.trim_start();
        if r.is_empty() || r.starts_with("</function>") {
            break;
        }
        let p = r.strip_prefix("<parameter=")?;
        let j = p.find('>')?;
        let key = p[..j].trim().to_string();
        let p = &p[j + 1..];
        let end = p.find("</parameter>")?;
        let raw = &p[..end];
        // The template writes "\n" + value + "\n".
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let ty = props.and_then(|p| p[&key]["type"].as_str());
        let val = if ty == Some("string") { None } else { serde_json::from_str::<Value>(raw).ok() };
        args.insert(key, val.unwrap_or_else(|| Value::String(raw.to_string())));
        r = &p[end + "</parameter>".len()..];
    }
    Some(Call { name, arguments: Value::Object(args) })
}

/// The parameter types of function `name` in the request's tools.
fn properties<'a>(tools: &'a Value, name: &str) -> Option<&'a Value> {
    tools.as_array().and_then(|t| t.iter().find(|t| t["function"]["name"] == name).map(|t| &t["function"]["parameters"]["properties"]))
}

/// An attribute value as the Muse template escapes it (`esc_attr`).
fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

/// `<atem:invoke name="f">` with `<atem:parameter name="k">v</atem:parameter>` values: JSON
/// for non-string parameters (the template writes objects and lists as JSON, booleans as
/// true / false, None as null), the text itself otherwise.
fn atem_call(body: &str, tools: &Value) -> Option<Call> {
    let r = body.trim().strip_prefix("<atem:invoke name=\"")?;
    let i = r.find("\">")?;
    let name = unescape_attr(&r[..i]);
    let props = properties(tools, &name);
    let mut r = &r[i + 2..];
    let mut args = Map::new();
    loop {
        r = r.trim_start();
        if r.is_empty() || r.starts_with("</atem:invoke>") {
            break;
        }
        let p = r.strip_prefix("<atem:parameter name=\"")?;
        let j = p.find("\">")?;
        let key = unescape_attr(&p[..j]);
        let p = &p[j + 2..];
        let end = p.find("</atem:parameter>")?;
        let raw = &p[..end];
        let ty = props.and_then(|p| p[&key]["type"].as_str());
        let val = if ty == Some("string") { None } else { serde_json::from_str::<Value>(raw).ok() };
        args.insert(key, val.unwrap_or_else(|| Value::String(raw.to_string())));
        r = &p[end + "</atem:parameter>".len()..];
    }
    Some(Call { name, arguments: Value::Object(args) })
}

fn gemma_call(body: &str) -> Option<Call> {
    let b = body.trim().strip_prefix("call:")?;
    let i = b.find('{')?;
    let name = b[..i].trim().to_string();
    let mut p = Gemma { s: &b[i..] };
    let arguments = p.object()?;
    p.s.trim().is_empty().then_some(Call { name, arguments })
}

/// Gemma 4's argument syntax: `{key:value,...}`, `[a,b]`, `<|"|>string<|"|>`, numbers,
/// `true`, `false`, `null`.
struct Gemma<'a> {
    s: &'a str,
}

impl Gemma<'_> {
    fn eat(&mut self, c: char) -> bool {
        self.s = self.s.trim_start();
        if let Some(r) = self.s.strip_prefix(c) {
            self.s = r;
            true
        } else {
            false
        }
    }

    fn string(&mut self) -> Option<String> {
        let r = self.s.strip_prefix(GQ)?;
        let i = r.find(GQ)?;
        self.s = &r[i + GQ.len()..];
        Some(r[..i].to_string())
    }

    fn object(&mut self) -> Option<Value> {
        if !self.eat('{') {
            return None;
        }
        let mut m = Map::new();
        if self.eat('}') {
            return Some(Value::Object(m));
        }
        loop {
            self.s = self.s.trim_start();
            let key = if self.s.starts_with(GQ) {
                self.string()?
            } else {
                let i = self.s.find(':')?;
                let k = self.s[..i].trim().to_string();
                self.s = &self.s[i..];
                k
            };
            if !self.eat(':') {
                return None;
            }
            m.insert(key, self.value()?);
            if self.eat('}') {
                return Some(Value::Object(m));
            }
            if !self.eat(',') {
                return None;
            }
        }
    }

    fn value(&mut self) -> Option<Value> {
        self.s = self.s.trim_start();
        if self.s.starts_with(GQ) {
            return self.string().map(Value::String);
        }
        if self.s.starts_with('{') {
            return self.object();
        }
        if self.eat('[') {
            let mut a = Vec::new();
            if self.eat(']') {
                return Some(Value::Array(a));
            }
            loop {
                a.push(self.value()?);
                if self.eat(']') {
                    return Some(Value::Array(a));
                }
                if !self.eat(',') {
                    return None;
                }
            }
        }
        let i = self.s.find([',', '}', ']']).unwrap_or(self.s.len());
        let raw = self.s[..i].trim();
        self.s = &self.s[i..];
        Some(serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(name: &str, arguments: Value) -> Call {
        Call { name: name.into(), arguments }
    }

    #[test]
    fn qwen_json() {
        let t = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>\n<tool_call>\n{\"name\": \"now\", \"arguments\": \"{}\"}\n</tool_call>";
        let (c, rest) = ToolFormat::QwenJson.parse(t, &Value::Null).unwrap();
        assert_eq!(c, vec![call("get_weather", json!({"city": "Paris", "days": 3})), call("now", json!({}))]);
        assert_eq!(rest, "");
        // Unclosed at the end, text after the calls.
        let (c, _) = ToolFormat::QwenJson.parse("<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n", &Value::Null).unwrap();
        assert_eq!(c, vec![call("f", json!({}))]);
        let (_, rest) = ToolFormat::QwenJson.parse("<tool_call>{\"name\": \"f\"}</tool_call>\nDone.", &Value::Null).unwrap();
        assert_eq!(rest, "Done.");
        // Broken JSON (cut by max_tokens): not a call.
        assert!(ToolFormat::QwenJson.parse("<tool_call>\n{\"name\": \"f\", \"argu", &Value::Null).is_none());
    }

    #[test]
    fn qwen_xml() {
        let tools = json!([{"type": "function", "function": {"name": "search", "parameters": {"type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}, "code": {"type": "string"}}}}}]);
        let t = "<tool_call>\n<function=search>\n<parameter=query>\nrust\nlang\n</parameter>\n<parameter=limit>\n5\n</parameter>\n<parameter=code>\n42\n</parameter>\n<parameter=opts>\n{\"a\": [1]}\n</parameter>\n</function>\n</tool_call>";
        let (c, _) = ToolFormat::QwenJson.parse(t, &tools).unwrap();
        assert_eq!(c, vec![call("search", json!({"query": "rust\nlang", "limit": 5, "code": "42", "opts": {"a": [1]}}))]);
    }

    #[test]
    fn atem() {
        let tools = json!([{"type": "function", "function": {"name": "search", "parameters": {"type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}, "code": {"type": "string"}}}}}]);
        // Two calls (each its own message, the markup between them already removed).
        let t = "<atem:function_calls>\n<atem:invoke name=\"search\">\n<atem:parameter name=\"query\">rust\nlang</atem:parameter>\n\
                 <atem:parameter name=\"limit\">5</atem:parameter>\n<atem:parameter name=\"code\">42</atem:parameter>\n\
                 <atem:parameter name=\"opts\">{\"a\": [1]}</atem:parameter>\n<atem:parameter name=\"on\">true</atem:parameter>\n\
                 </atem:invoke>\n</atem:function_calls><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>";
        let (c, rest) = ToolFormat::Atem.parse(t, &tools).unwrap();
        assert_eq!(c, vec![call("search", json!({"query": "rust\nlang", "limit": 5, "code": "42", "opts": {"a": [1]}, "on": true})), call("now", json!({}))]);
        assert_eq!(rest, "");
        // Unclosed at the end (EOS right after the invoke).
        let (c, _) = ToolFormat::Atem.parse("<atem:function_calls>\n<atem:invoke name=\"a&amp;b\">\n</atem:invoke>\n", &tools).unwrap();
        assert_eq!(c, vec![call("a&b", json!({}))]);
        assert!(ToolFormat::Atem.parse("<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"k\">v", &tools).is_none());
    }

    #[test]
    fn gemma() {
        let t = "<|tool_call>call:get_weather{city:<|\"|>Paris, FR<|\"|>,days:3,opts:{<|\"|>deep<|\"|>:true,tags:[<|\"|>a<|\"|>,2]},x:null}<tool_call|><|tool_call>call:now{}<tool_call|>";
        let (c, _) = ToolFormat::Gemma.parse(t, &Value::Null).unwrap();
        assert_eq!(
            c,
            vec![call("get_weather", json!({"city": "Paris, FR", "days": 3, "opts": {"deep": true, "tags": ["a", 2]}, "x": null})), call("now", json!({}))]
        );
    }
}
