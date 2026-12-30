//! What PEFT adapters of all kinds share: the config and the names.

use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use serde_json::Value;

use super::Edits;
use crate::ops::{Op, Step, View};
use crate::source::{Dense, Source};
use crate::space::{Found, Space};

pub(super) struct Config(pub Value);

/// Whether a config field is absent or off.
fn off(v: &Value) -> bool {
    match v {
        Value::Null | Value::Bool(false) => true,
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        Value::String(s) => s.is_empty(),
        _ => false,
    }
}

impl Config {
    /// The config of `src`, checked: every field must be one of `known` or be off.
    pub fn read(src: &Source, kind: &str, known: &[&str]) -> Result<Option<Self>> {
        const COMMON: &[&str] = &[
            "peft_type",
            "auto_mapping",
            "base_model_name_or_path",
            "revision",
            "task_type",
            "inference_mode",
            "peft_version",
            "target_modules",
            "exclude_modules",
            "modules_to_save",
            "fan_in_fan_out",
        ];
        let Some(v) = &src.config else { return Ok(None) };
        let o = v.as_object().context("the adapter config is not an object")?;
        // diffusers prefixes the fields with the component's name.
        let fields: serde_json::Map<String, Value> =
            o.iter().map(|(k, v)| (["transformer.", "unet."].iter().find_map(|p| k.strip_prefix(p)).unwrap_or(k).to_owned(), v.clone())).collect();
        if let Some(t) = fields.get("peft_type").and_then(Value::as_str) {
            ensure!(t.eq_ignore_ascii_case(kind), "a PEFT adapter of type {t}, not {kind}");
        }
        for (k, v) in &fields {
            ensure!(off(v) || COMMON.contains(&k.as_str()) || known.contains(&k.as_str()), "adapter config: {k} = {v} is not supported");
        }
        Ok(Some(Self(Value::Object(fields))))
    }

    pub fn flag(&self, name: &str) -> bool {
        self.0[name].as_bool().unwrap_or(false)
    }

    /// `<field>` for this module: the pattern that matches it, else the common value.
    pub fn number(&self, field: &str, pattern: &str, module: &str) -> Result<Option<f64>> {
        for (p, v) in self.0[pattern].as_object().into_iter().flatten() {
            if matches(p, module)? {
                return Ok(v.as_f64());
            }
        }
        Ok(self.0[field].as_f64())
    }

    pub fn note(&self, out: &mut Edits) {
        if let Some(b) = self.0["base_model_name_or_path"].as_str().filter(|b| !b.is_empty()) {
            out.notes.push(format!("made for {b} (names and shapes are checked, the base weights cannot be)"));
        }
    }
}

/// A module pattern of PEFT: the name's end, or a regular expression.
fn matches(pattern: &str, module: &str) -> Result<bool> {
    Ok(Regex::new(&format!(r"^(.*\.)?({pattern})$")).with_context(|| format!("pattern {pattern}"))?.is_match(module))
}

/// A key without what PEFT puts around the model's own names.
pub(super) fn bare(key: &str) -> String {
    let k = key.strip_prefix("base_model.model.").unwrap_or(key);
    k.replace(".base_layer.", ".").replace(".modules_to_save.default.", ".").replace(".modules_to_save.", ".")
}

/// How a module's weight is seen by a per-layer adapter: its matrices and the part it covers.
pub(super) fn target(f: &Found, ops: Vec<Op>) -> Step {
    match &f.expert {
        Some((e, rows)) => Step { view: View::stack(&f.info.shape), mats: *e..e + 1, rows: rows.clone(), ops },
        None => Step::whole(View::matrix(&f.info.shape), ops),
    }
}

/// `T` in place of a tensor, or part of the way to it.
pub(super) fn replacement(f: &Found, t: std::sync::Arc<Dense>, scale: f32) -> Step {
    let ops = if scale == 1.0 { vec![Op::Replace { t }] } else { vec![Op::Save, Op::Replace { t }, Op::Blend { weight: scale }] };
    target(f, ops)
}

/// Keys that hold whole tensors (`modules_to_save`, trained biases): replacements.
pub(super) fn full_tensors(src: &Source, model: &Space, keys: Vec<String>, scale: f32, out: &mut Edits) -> Result<()> {
    let mut unknown = Vec::new();
    for key in keys {
        let name = bare(&key);
        let adapter = ["lora_", "ia3_", "hada_", "lokr_", "oft_", "vera_", "trainable_tokens", "prompt_"].iter().any(|p| name.contains(p));
        let found = if adapter { None } else { model.tensor(&name)? };
        let Some(f) = found else {
            unknown.push(key);
            continue;
        };
        let shape = src.file.shape(&key).unwrap_or_default();
        ensure!(shape == f.info.shape, "{key}: shape {shape:?}, the model has {:?}", f.info.shape);
        let step = replacement(&f, Dense::new(&src.file, &key)?, scale);
        out.push(f.tensor, step);
    }
    super::none_left("tensors have no place in the model or are not supported", &unknown)
}

pub(super) fn need(found: Option<Found>, module: &str) -> Result<Found> {
    match found {
        Some(f) => Ok(f),
        None => bail!("the model has no weight for {module}"),
    }
}
