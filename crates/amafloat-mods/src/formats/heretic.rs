//! Heretic edits kept as a basis (`edit_basis.safetensors`): in layers `start_layer..end_layer`
//! the matrices that write to the residual stream lose a share of a small subspace, and keep
//! their column (or row) norms. The arithmetic is that of the publisher's apply_edit_basis.py.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use super::{Edits, Format};
use crate::ops::{Axis, Norm, Op, Step, View};
use crate::source::Source;
use crate::space::Space;

pub struct Heretic;

/// As the reference: smaller strengths change nothing.
const NONE: f64 = 1e-9;
const EPS: f32 = 1e-8;

/// Share of the strength layer `l` gets: a half sine over the range.
fn taper(l: i64, start: i64, end: i64, taper: f64) -> f64 {
    if taper <= 1e-6 || end - start <= 2 {
        return 1.0;
    }
    let pos = (l - start) as f64 / (end - start - 1).max(1) as f64;
    (1.0 - taper) + taper * (std::f64::consts::PI * pos).sin()
}

fn step(view: View, basis: &Arc<Vec<f32>>, rank: usize, alpha: Vec<f32>, norm: Option<Axis>) -> Step {
    let mut ops = vec![Op::Project { basis: basis.clone(), rank, alpha: Arc::new(alpha) }];
    if let Some(axis) = norm {
        ops.insert(0, Op::SaveNorm { axis, eps: EPS });
        ops.push(Op::Renorm { axis, target: Norm::Saved, eps: EPS });
    }
    Step::whole(view, ops)
}

impl Format for Heretic {
    fn name(&self) -> &'static str {
        "heretic"
    }

    fn detect(&self, src: &Source) -> bool {
        src.file.metadata.contains_key("params_json") && src.file.names().any(|n| n.starts_with("layer_") && n.ends_with(".basis"))
    }

    fn edits(&self, src: &Source, model: &Space, scale: f32) -> Result<Edits> {
        let mut out = Edits::default();
        let params: Value = serde_json::from_str(src.file.metadata.get("params_json").context("no params_json in the metadata")?).context("params_json")?;
        let number = |k: &str| params[k].as_f64().with_context(|| format!("params_json: no {k}"));
        let whole = |k: &str| params[k].as_i64().with_context(|| format!("params_json: no {k}"));
        let (start, end) = (whole("start_layer")?, whole("end_layer")?);
        ensure!(0 <= start && start < end, "layers {start}..{end}");
        let (attn, shared, bend) = (number("alpha_attn")?, number("alpha_shared")?, number("layer_taper")?);
        let norm = match params["norm_mode"].as_str() {
            Some("col") => Some(Axis::Cols),
            Some("row") => Some(Axis::Rows),
            Some("none") => None,
            other => bail!("params_json: norm_mode {other:?} is not known"),
        };
        if let Some(s) = src.file.metadata.get("source") {
            out.notes.push(format!("made for {s} (names and shapes are checked, the base weights cannot be)"));
        }
        let prefix = ["model.language_model.layers", "model.layers", "language_model.model.layers", "layers"]
            .into_iter()
            .find(|p| model.names().any(|n| n.starts_with(&format!("{p}.{start}."))))
            .with_context(|| format!("the model has no layer {start}"))?;
        let mut used = Vec::new();
        for l in start..end {
            let key = format!("layer_{l}.basis");
            let &[rows, rank] = src.file.shape(&key).with_context(|| format!("no {key}"))? else { bail!("{key}: not a matrix") };
            let (rows, rank) = (rows as usize, rank as usize);
            if let Some(r) = params["basis_rank"].as_u64() {
                ensure!(r as usize == rank, "{key}: rank {rank}, params_json says {r}");
            }
            let basis = Arc::new(src.file.f32(&key)?);
            let w = taper(l, start, end, bend);
            let at = format!("{prefix}.{l}");
            let mut hits = 0;
            let fits = |name: &str, r: usize| -> Result<()> {
                ensure!(r == rows, "{name}: {r} rows, the basis is for {rows}");
                Ok(())
            };
            let mut matrix = |suffix: &str, strength: f64, hits: &mut usize| -> Result<()> {
                let name = format!("{at}.{suffix}");
                let Some(i) = model.get(&name) else { return Ok(()) };
                *hits += 1;
                if strength.abs() > NONE {
                    ensure!(i.shape.len() == 2, "{name}: shape {:?}", i.shape);
                    let v = View::matrix(&i.shape);
                    fits(&name, v.rows)?;
                    out.push(name, step(v, &basis, rank, vec![(strength * scale as f64) as f32], norm));
                }
                Ok(())
            };
            matrix("linear_attn.out_proj.weight", attn * w, &mut hits)?;
            matrix("self_attn.o_proj.weight", attn * w, &mut hits)?;
            ensure!(hits > 0 || attn.abs() <= NONE, "{at}: no attention output (linear_attn.out_proj or self_attn.o_proj)");
            let mut ff = 0;
            matrix("mlp.shared_expert.down_proj.weight", shared * w, &mut ff)?;
            ensure!(ff > 0 || shared.abs() <= NONE, "{at}: no mlp.shared_expert.down_proj");
            used.push(key);

            let key = format!("layer_{l}.routed_alpha");
            if src.file.shape(&key).is_none() {
                continue;
            }
            let mut alpha = src.file.f32(&key)?;
            alpha.iter_mut().for_each(|a| *a *= scale);
            used.push(key);
            let stack = ["mlp.experts.down_proj", "mlp.experts.down_proj.weight"].iter().map(|s| format!("{at}.{s}")).find(|n| model.get(n).is_some());
            if let Some(name) = stack {
                let shape = &model.get(&name).unwrap().shape;
                let v = View::stack(shape);
                ensure!(shape.len() == 3 && v.mats == alpha.len(), "{name}: shape {shape:?} for {} experts", alpha.len());
                fits(&name, v.rows)?;
                if alpha.iter().any(|a| a.abs() as f64 > NONE) {
                    out.push(name, step(v, &basis, rank, alpha, norm));
                }
                continue;
            }
            // Experts one by one.
            for (e, a) in alpha.into_iter().enumerate() {
                let name = format!("{at}.mlp.experts.{e}.down_proj.weight");
                let i = model.get(&name).with_context(|| format!("{at}: no routed expert {e}"))?;
                let v = View::matrix(&i.shape);
                fits(&name, v.rows)?;
                if a.abs() as f64 > NONE {
                    out.push(name, step(v, &basis, rank, vec![a], norm));
                }
            }
        }
        let extra: Vec<String> = src.file.names().filter(|n| !used.iter().any(|u| u == n)).map(str::to_owned).collect();
        super::none_left("tensors are not of this format", &extra)?;
        Ok(out)
    }
}
