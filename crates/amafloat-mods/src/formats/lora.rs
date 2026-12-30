//! LoRA, rsLoRA and DoRA from PEFT, diffusers and kohya files: linear, embedding and
//! convolution layers, single experts, and stacks of experts.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};

use super::peft::{Config, bare, full_tensors, need, target};
use super::{Edits, Format, listed};
use crate::ops::{Axis, Factors, Norm, Op, Step, View};
use crate::source::{Dense, Source};
use crate::space::{Found, Space};

pub struct Lora;

/// Key endings, longer ones before those they end in.
const ENDINGS: &[(&str, Part)] = &[
    (".lora_A.weight.alpha", Part::Alpha),
    (".lora_down.weight.alpha", Part::Alpha),
    (".lora.down.weight.alpha", Part::Alpha),
    (".lora_A.default.weight", Part::Down),
    (".lora_B.default.weight", Part::Up),
    (".lora_A.weight", Part::Down),
    (".lora_B.weight", Part::Up),
    (".lora_down.weight", Part::Down),
    (".lora_up.weight", Part::Up),
    (".lora.down.weight", Part::Down),
    (".lora.up.weight", Part::Up),
    (".lora_B.default.bias", Part::UpBias),
    (".lora_B.bias", Part::UpBias),
    (".lora_embedding_A.default", Part::EmbedDown),
    (".lora_embedding_B.default", Part::EmbedUp),
    (".lora_embedding_A", Part::EmbedDown),
    (".lora_embedding_B", Part::EmbedUp),
    (".lora_magnitude_vector.default.weight", Part::Magnitude),
    (".lora_magnitude_vector.weight", Part::Magnitude),
    (".lora_magnitude_vector", Part::Magnitude),
    (".dora_scale", Part::Magnitude),
    (".lora_mid.weight", Part::Mid),
    (".alpha", Part::Alpha),
    (".diff_b", Part::BiasDiff),
    (".diff", Part::Diff),
];

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Part {
    Down,
    Up,
    UpBias,
    EmbedDown,
    EmbedUp,
    Magnitude,
    Mid,
    Alpha,
    Diff,
    BiasDiff,
}

fn split(key: &str) -> Option<(&str, Part)> {
    ENDINGS.iter().find_map(|(e, p)| Some((key.strip_suffix(e)?, *p)))
}

/// Fields that do not change what the saved factors mean.
const KNOWN: &[&str] = &[
    "r",
    "lora_alpha",
    "lora_dropout",
    "bias",
    "use_rslora",
    "use_dora",
    "init_lora_weights",
    "layers_to_transform",
    "layers_pattern",
    "rank_pattern",
    "alpha_pattern",
    "eva_config",
    "runtime_config",
    "lora_bias",
    "target_parameters",
    "ensure_weight_tying",
    "loftq_config",
    "megatron_core",
    "qalora_group_size",
];

type Parts = BTreeMap<Part, String>;

impl Format for Lora {
    fn name(&self) -> &'static str {
        "lora"
    }

    fn detect(&self, src: &Source) -> bool {
        src.file.names().any(|n| matches!(split(n), Some((_, Part::Down | Part::EmbedDown))))
    }

    fn edits(&self, src: &Source, model: &Space, scale: f32) -> Result<Edits> {
        let config = Config::read(src, "LORA", KNOWN)?;
        if let Some(c) = &config {
            // These start from other base weights than the checkpoint's.
            if let Some(i) = c.0["init_lora_weights"].as_str() {
                let own = ["pissa", "olora", "corda", "loftq", "lora_ga"].iter().any(|p| i.starts_with(p));
                ensure!(
                    !own,
                    "init_lora_weights = {i}: such an adapter also changes the base weights; save it again with path_initial_model_for_weight_conversion"
                );
            }
        }
        let mut out = Edits::default();
        if let Some(c) = &config {
            c.note(&mut out);
        }
        let mut modules: BTreeMap<String, Parts> = BTreeMap::new();
        let mut full = Vec::new();
        for key in src.file.names() {
            match split(key) {
                Some((module, part)) => {
                    let old = modules.entry(module.to_owned()).or_default().insert(part, key.to_owned());
                    ensure!(old.is_none(), "{module}: {part:?} is given twice");
                }
                None => full.push(key.to_owned()),
            }
        }
        let (mut missing, mut unscaled) = (Vec::new(), 0);
        for (module, parts) in &modules {
            let mut one = Module { src, model, config: config.as_ref(), scale, module, parts, unscaled: false };
            if !one.edits(&mut out).with_context(|| module.clone())? {
                missing.push(module.clone());
            }
            unscaled += one.unscaled as usize;
        }
        super::none_left("modules are not in the model", &missing)?;
        if unscaled > 0 {
            out.notes.push(format!("{unscaled} modules without alpha or a config: applied as alpha = rank"));
        }
        full_tensors(src, model, full, scale, &mut out)?;
        Ok(out)
    }
}

struct Module<'a> {
    src: &'a Source,
    model: &'a Space,
    config: Option<&'a Config>,
    scale: f32,
    module: &'a str,
    parts: &'a Parts,
    unscaled: bool,
}

/// `[rows, cols]` row-major to `[cols, rows]`.
fn transpose(v: &[f32], rows: usize) -> Vec<f32> {
    let cols = v.len() / rows.max(1);
    let mut out = Vec::with_capacity(v.len());
    (0..cols).for_each(|j| out.extend((0..rows).map(|i| v[i * cols + j])));
    out
}

impl Module<'_> {
    fn values(&self, p: Part) -> Result<Vec<f32>> {
        self.src.file.f32(&self.parts[&p])
    }

    fn shape(&self, p: Part) -> Vec<usize> {
        self.src.file.shape(&self.parts[&p]).unwrap_or_default().iter().map(|&d| d as usize).collect()
    }

    fn has(&self, p: Part) -> bool {
        self.parts.contains_key(&p)
    }

    /// alpha / rank (or its square root), before the user's strength.
    fn scaling(&mut self, name: &str, rank: usize) -> Result<f32> {
        if self.has(Part::Alpha) {
            let a = self.values(Part::Alpha)?;
            ensure!(a.len() == 1, "alpha is not one number");
            let root = self.config.is_some_and(|c| c.flag("use_rslora"));
            return Ok((a[0] as f64 / if root { (rank as f64).sqrt() } else { rank as f64 }) as f32);
        }
        let Some(c) = self.config else {
            self.unscaled = true;
            return Ok(1.0);
        };
        if let Some(r) = c.number("r", "rank_pattern", name)? {
            ensure!(r as usize == rank, "rank {rank}, the adapter config says {r}");
        }
        let alpha = c.number("lora_alpha", "alpha_pattern", name)?.context("the adapter config has no lora_alpha")?;
        Ok((alpha / if c.flag("use_rslora") { (rank as f64).sqrt() } else { rank as f64 }) as f32)
    }

    /// Push this module's edits; false if the model has no such module.
    fn edits(&mut self, out: &mut Edits) -> Result<bool> {
        ensure!(!self.has(Part::Mid), "LoCon with a middle tensor (lora_mid) is not supported");
        let name = bare(&format!("{}.", self.module)).trim_end_matches('.').to_owned();
        if self.has(Part::Diff) || self.has(Part::BiasDiff) {
            ensure!(!self.has(Part::Down) && !self.has(Part::EmbedDown), "both a difference and low-rank factors");
            let Some(f) = self.model.weight(&name)? else { return Ok(false) };
            if self.has(Part::Diff) {
                self.dense(Part::Diff, &f, self.scale, out)?;
            }
            if self.has(Part::BiasDiff) {
                let b = self.bias(&f)?;
                self.dense(Part::BiasDiff, &b, self.scale, out)?;
            }
            return Ok(true);
        }
        let embed = self.has(Part::EmbedDown);
        let (down, up) = if embed { (Part::EmbedDown, Part::EmbedUp) } else { (Part::Down, Part::Up) };
        ensure!(self.has(down) && self.has(up), "incomplete: only {:?}", self.parts.keys().collect::<Vec<_>>());
        let (a, b) = (self.shape(down), self.shape(up));
        ensure!(a.len() >= 2 && b.len() >= 2, "factors of shapes {a:?} and {b:?}");

        let stacked = self.config.is_some_and(|c| !c.0["target_parameters"].as_array().is_none_or(Vec::is_empty));
        let found = self.model.weight(&name)?;
        if found.as_ref().is_none_or(|f| f.expert.is_none() && f.info.shape.len() == 3 && a.len() == 2) {
            return self.stack(&name, found, stacked, &a, &b, out);
        }
        let f = need(found, &name)?;
        let view = match &f.expert {
            Some((_, rows)) => View { mats: 1, rows: rows.len(), cols: f.info.shape[2] as usize },
            None => View::matrix(&f.info.shape),
        };
        let rank = a[0];
        ensure!(rank > 0 && b[1..].iter().product::<usize>() == rank, "factors of shapes {a:?} and {b:?} do not match");
        let (inner, outer) = (a[1..].iter().product::<usize>(), b[0]);
        // The weight as [out, in], or [in, out]: embeddings and Conv1D of GPT-2.
        let turned = embed || self.config.is_some_and(|c| c.flag("fan_in_fan_out"));
        let fits = if turned { (inner, outer) } else { (outer, inner) };
        ensure!(fits == (view.rows, view.cols), "factors for a weight of {}x{}, the model has {:?}", fits.0, fits.1, f.info.shape);
        if a.len() > 2 {
            ensure!(f.info.shape[1..] == a[1..].iter().map(|&d| d as u64).collect::<Vec<_>>()[..], "kernel {a:?} for a weight {:?}", f.info.shape);
        }
        let s = self.scaling(&name, rank)?;
        let (down, up) = (self.values(down)?, self.values(up)?);
        let (left, right) = if turned { (transpose(&down, rank), transpose(&up, outer)) } else { (up, down) };
        let f4 = Factors { n: 1, rank, left: Arc::new(left), right: Arc::new(right) };
        let dora = self.config.is_some_and(|c| c.flag("use_dora"));
        ensure!(!dora || self.has(Part::Magnitude), "DoRA without its magnitudes");
        if self.has(Part::Magnitude) {
            let shape = self.shape(Part::Magnitude);
            let m = self.values(Part::Magnitude)?;
            // Per output of the layer; older LyCORIS files: [1, in], per input.
            let per_input = shape.len() >= 2 && shape[0] == 1 && m.len() == inner && m.len() > 1;
            ensure!(per_input || m.len() == outer, "{} magnitudes for {outer} outputs", m.len());
            let axis = if per_input != turned { Axis::Cols } else { Axis::Rows };
            let mut ops = vec![Op::LowRank { f: f4, scale: s }, Op::Renorm { axis, target: Norm::Given(Arc::new(m)), eps: f32::MIN_POSITIVE }];
            if self.scale != 1.0 {
                ops.insert(0, Op::Save);
                ops.push(Op::Blend { weight: self.scale });
            }
            out.push(f.tensor.clone(), target(&f, ops));
        } else {
            out.push(f.tensor.clone(), target(&f, vec![Op::LowRank { f: f4, scale: s * self.scale }]));
        }
        if self.has(Part::UpBias) {
            let b = self.bias(&f)?;
            self.dense(Part::UpBias, &b, s * self.scale, out)?;
        }
        Ok(true)
    }

    fn bias(&self, f: &Found) -> Result<Found> {
        let name = f.tensor.strip_suffix(".weight").filter(|_| f.expert.is_none()).map(|m| format!("{m}.bias"));
        let info = name.as_ref().and_then(|n| self.model.get(n)).with_context(|| format!("it changes a bias, and {} has none", f.tensor))?;
        Ok(Found { tensor: name.unwrap(), info: info.clone(), expert: None })
    }

    fn dense(&self, p: Part, f: &Found, scale: f32, out: &mut Edits) -> Result<()> {
        let t = Dense::new(&self.src.file, &self.parts[&p])?;
        let want = f.expert.as_ref().map_or(f.info.shape.iter().product::<u64>() as usize, |(_, r)| r.len() * f.info.shape[2] as usize);
        ensure!(t.len() == want, "{:?} of shape {:?}, the model has {:?}", p, self.shape(p), f.info.shape);
        out.push(f.tensor.clone(), target(f, vec![Op::Add { t, scale }]));
        Ok(())
    }

    /// PEFT's `target_parameters`: one adapter for a stack `[experts, out, in]`, `A [r * experts,
    /// in]` and `B [out, r * experts]`. Its key names the module that holds the parameter, not
    /// the parameter, which the shapes and the config tell.
    fn stack(&mut self, name: &str, found: Option<Found>, listed_in_config: bool, a: &[usize], b: &[usize], out: &mut Edits) -> Result<bool> {
        let targets: Vec<String> =
            self.config.and_then(|c| c.0["target_parameters"].as_array()).into_iter().flatten().filter_map(|v| v.as_str().map(str::to_owned)).collect();
        let mut fits: Vec<(String, View, bool)> = Vec::new();
        let candidates: Vec<String> = match found {
            Some(f) => vec![f.tensor],
            None => {
                let lead = self.model.names().filter_map(|t| {
                    let (module, _) = t.rsplit_once('.')?;
                    let known = !listed_in_config || targets.iter().any(|p| t == p || t.ends_with(&format!(".{p}")));
                    (known && (module == name || module.ends_with(&format!(".{name}")) || same_module(module, name))).then(|| t.to_owned())
                });
                lead.collect()
            }
        };
        if candidates.is_empty() {
            return Ok(false);
        }
        for t in &candidates {
            let shape = &self.model.get(t).context("no such tensor")?.shape;
            let v = if shape.len() == 3 { View::stack(shape) } else { View::matrix(shape) };
            if a.len() != 2 || b.len() != 2 || a[0] != b[1] || !a[0].is_multiple_of(v.mats) {
                continue;
            }
            // `is_transposed` models keep [experts, in, out].
            for turned in [false, true] {
                let (o, i) = if turned { (v.cols, v.rows) } else { (v.rows, v.cols) };
                if (o, i) == (b[0], a[1]) && !(turned && shape.len() != 3) {
                    fits.push((t.clone(), v, turned));
                }
            }
        }
        let (t, v, turned) = match fits.len() {
            1 => fits.remove(0),
            0 => bail!("factors of shapes {a:?} and {b:?} fit none of {}", listed(&candidates)),
            _ => bail!(
                "factors of shapes {a:?} and {b:?} may belong to {}",
                listed(&fits.into_iter().map(|f| if f.2 { format!("{} (transposed)", f.0) } else { f.0 }).collect::<Vec<_>>())
            ),
        };
        ensure!(!self.has(Part::Magnitude) && !self.has(Part::UpBias), "DoRA or a bias on stacked experts");
        let (e, rank) = (v.mats, a[0] / v.mats);
        let s = self.scaling(&t, rank)?;
        let (down, up) = (if self.has(Part::Down) { self.values(Part::Down)? } else { bail!("an embedding adapter on experts") }, self.values(Part::Up)?);
        // B's columns: rank by rank, all experts of each.
        let (inner, outer) = (a[1], b[0]);
        let mut b_e = vec![0f32; e * outer * rank];
        for o in 0..outer {
            for r in 0..rank {
                for x in 0..e {
                    b_e[(x * outer + o) * rank + r] = up[o * rank * e + r * e + x];
                }
            }
        }
        let (left, right) = if turned {
            let each = |v: &[f32], rows: usize, n: usize| v.chunks_exact(n).flat_map(|m| transpose(m, rows)).collect::<Vec<_>>();
            (each(&down, rank, rank * inner), each(&b_e, outer, outer * rank))
        } else {
            (b_e, down)
        };
        let f = Factors { n: e, rank, left: Arc::new(left), right: Arc::new(right) };
        out.push(t, Step::whole(v, vec![Op::LowRank { f, scale: s * self.scale }]));
        Ok(true)
    }
}

/// `a` and `b` name one module under different known prefixes.
fn same_module(a: &str, b: &str) -> bool {
    let cut = |s: &str| s.find("layers.").map(|i| s[i..].to_owned());
    // Only the text model: a vision tower or a draft head has `layers.` of its own.
    let text =
        |s: &str| s.starts_with("layers.") || s.starts_with("model.layers.") || s.starts_with("model.language_model.") || s.starts_with("language_model.");
    text(a) && text(b) && cut(a).is_some() && cut(a) == cut(b)
}
