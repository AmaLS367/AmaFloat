//! From modifications in the user's order to one edit per tensor.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};

use crate::dtype;
use crate::formats::{self, Format};
use crate::ops::TensorEdit;
use crate::source::Source;
use crate::space::Space;

/// The formats a program knows.
pub struct Registry(Vec<Box<dyn Format + Send>>);

impl Default for Registry {
    fn default() -> Self {
        Self(vec![Box::new(formats::Heretic), Box::new(formats::Ia3), Box::new(formats::Lora), Box::new(formats::Delta), Box::new(formats::Replace)])
    }
}

impl Registry {
    /// Add a format; it is asked before the others.
    pub fn with(mut self, f: impl Format + Send + 'static) -> Self {
        self.0.insert(0, Box::new(f));
        self
    }

    pub fn names(&self) -> Vec<&'static str> {
        self.0.iter().map(|f| f.name()).collect()
    }

    fn pick(&self, spec: &ModSpec, src: &Source) -> Result<&dyn Format> {
        if let Some(k) = &spec.kind {
            // Variants PEFT keeps in one file format.
            let k = if ["rslora", "dora"].contains(&k.as_str()) { "lora" } else { k };
            return match self.0.iter().find(|f| f.name() == k) {
                Some(f) => Ok(f.as_ref()),
                None => bail!("unknown modification {k} (known: {})", self.names().join(", ")),
            };
        }
        match self.0.iter().find(|f| f.detect(src)) {
            Some(f) => Ok(f.as_ref()),
            None => bail!("{}: not a LoRA, IA3 or Heretic file; say what it is: delta:<path> (to add) or replace:<path>", spec.path.display()),
        }
    }
}

/// One modification as the user gives it.
#[derive(Clone, Debug, PartialEq)]
pub struct ModSpec {
    /// Format name, or `None` to tell from the file.
    pub kind: Option<String>,
    pub path: PathBuf,
    /// 1: as published.
    pub scale: f32,
}

impl ModSpec {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { kind: None, path: path.into(), scale: 1.0 }
    }

    pub fn kind(mut self, kind: &str) -> Self {
        self.kind = Some(kind.into());
        self
    }

    pub fn scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// `[kind:]path[@scale]`.
    pub fn parse(s: &str, registry: &Registry) -> Result<Self> {
        let (kind, rest) = match s.split_once(':') {
            Some((k, r)) if registry.names().contains(&k) || ["rslora", "dora"].contains(&k) => (Some(k.to_owned()), r),
            // Not a drive letter, and there is no such file: a mistyped kind.
            Some((k, _)) if k.len() > 1 && !std::path::Path::new(s).exists() && !k.contains(['/', '\\', '.']) => {
                bail!("unknown modification {k} (known: {})", registry.names().join(", "))
            }
            _ => (None, s),
        };
        let (path, scale): (&str, f32) = match rest.rsplit_once('@') {
            Some((p, x)) if x.parse::<f32>().is_ok() => (p, x.parse()?),
            _ => (rest, 1.0),
        };
        ensure!(!path.is_empty(), "{s}: expected [kind:]path[@scale]");
        ensure!(scale.is_finite(), "{s}: the scale is not a finite number");
        Ok(Self { kind, path: path.into(), scale })
    }
}

/// What one modification does to the model.
#[derive(Clone, Debug)]
pub struct ModSummary {
    pub path: PathBuf,
    pub kind: &'static str,
    pub scale: f32,
    pub tensors: usize,
    pub notes: Vec<String>,
}

/// The edits of all modifications, by tensor.
#[derive(Default)]
pub struct Plan {
    pub edits: BTreeMap<String, TensorEdit>,
    pub mods: Vec<ModSummary>,
}

impl Plan {
    /// Read the modifications and fit them to the model. They apply in the order given, each
    /// to what the ones before left, in f32; the result is rounded to the tensor's dtype once.
    /// Nothing is skipped: whatever does not fit is an error.
    pub fn new(model: &Space, mods: &[ModSpec], registry: &Registry) -> Result<Self> {
        let mut plan = Self::default();
        for m in mods {
            plan.add(model, m, registry).with_context(|| m.path.display().to_string())?;
        }
        for (name, e) in &plan.edits {
            let i = model.get(name).with_context(|| format!("no tensor {name}"))?;
            ensure!(
                dtype::editable(&i.dtype) || e.verbatim(&i.dtype).is_some(),
                "{name}: {} weights can only be replaced, by a tensor of the same dtype",
                i.dtype
            );
        }
        Ok(plan)
    }

    fn add(&mut self, model: &Space, m: &ModSpec, registry: &Registry) -> Result<()> {
        let src = Source::open(&m.path)?;
        let f = registry.pick(m, &src)?;
        let edits = f.edits(&src, model, m.scale).with_context(|| f.name())?;
        ensure!(!edits.steps.is_empty(), "it changes nothing in this model");
        let mut names: Vec<&String> = edits.steps.iter().map(|(n, _)| n).collect();
        names.sort();
        names.dedup();
        self.mods.push(ModSummary { path: m.path.clone(), kind: f.name(), scale: m.scale, tensors: names.len(), notes: edits.notes });
        for (name, step) in edits.steps {
            let i = model.get(&name).with_context(|| format!("no tensor {name}"))?;
            ensure!(step.view.len() as u64 == i.shape.iter().product::<u64>(), "{name}: a step over {} values", step.view.len());
            step.check().with_context(|| name.clone())?;
            if m.scale != 0.0 {
                self.edits.entry(name).or_default().steps.push(step);
            }
        }
        Ok(())
    }
}
