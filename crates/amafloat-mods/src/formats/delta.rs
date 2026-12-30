//! Whole tensors: differences to add, or new values. Neither can be told from the file, so
//! they are always named: `delta:<path>`, `replace:<path>`.

use anyhow::{Result, ensure};

use super::peft::{replacement, target};
use super::{Edits, Format, none_left};
use crate::ops::Op;
use crate::source::{Dense, Source};
use crate::space::{Found, Space};

/// `W += scale * D`.
pub struct Delta;
/// `W = T`, or part of the way at a strength other than 1.
pub struct Replace;

fn each(src: &Source, find: impl Fn(&str) -> Result<Option<Found>>, mut f: impl FnMut(&str, Found) -> Result<()>) -> Result<()> {
    let mut missing = Vec::new();
    for key in src.file.names() {
        let Some(t) = find(key)? else {
            missing.push(key.to_owned());
            continue;
        };
        let shape = src.file.shape(key).unwrap_or_default();
        let want = match &t.expert {
            Some((_, rows)) => vec![rows.len() as u64, t.info.shape[2]],
            None => t.info.shape.clone(),
        };
        ensure!(shape == want, "{key}: shape {shape:?}, the model has {want:?}");
        f(key, t)?;
    }
    none_left("tensors are not in the model", &missing)
}

fn find(model: &Space, key: &str) -> Result<Option<Found>> {
    match model.tensor(key)? {
        Some(f) => Ok(Some(f)),
        // One expert of a stack.
        None => model.weight(key.strip_suffix(".weight").unwrap_or(key)),
    }
}

impl Format for Delta {
    fn name(&self) -> &'static str {
        "delta"
    }

    fn detect(&self, _: &Source) -> bool {
        false
    }

    fn edits(&self, src: &Source, model: &Space, scale: f32) -> Result<Edits> {
        let mut out = Edits::default();
        let bare = |k: &str| -> Result<Option<Found>> {
            if let Some(m) = k.strip_suffix(".diff_b") {
                return find(model, &format!("{m}.bias"));
            }
            match [".diff", ".delta"].iter().find_map(|s| k.strip_suffix(s)) {
                Some(m) => Ok(find(model, m)?.or(find(model, &format!("{m}.weight"))?)),
                None => find(model, k),
            }
        };
        each(src, bare, |key, f| {
            let step = target(&f, vec![Op::Add { t: Dense::new(&src.file, key)?, scale }]);
            out.push(f.tensor, step);
            Ok(())
        })?;
        Ok(out)
    }
}

impl Format for Replace {
    fn name(&self) -> &'static str {
        "replace"
    }

    fn detect(&self, _: &Source) -> bool {
        false
    }

    fn edits(&self, src: &Source, model: &Space, scale: f32) -> Result<Edits> {
        let mut out = Edits::default();
        each(
            src,
            |k| find(model, k),
            |key, f| {
                let step = replacement(&f, Dense::new(&src.file, key)?, scale);
                out.push(f.tensor, step);
                Ok(())
            },
        )?;
        Ok(out)
    }
}
