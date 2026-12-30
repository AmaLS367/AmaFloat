//! The model's tensors by name, and how the names in a modification find them.

use std::collections::BTreeMap;
use std::ops::Range;

use anyhow::{Result, bail, ensure};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Info {
    pub dtype: String,
    pub shape: Vec<u64>,
}

/// Names, dtypes and shapes of every tensor of a model.
#[derive(Clone, Debug, Default)]
pub struct Space {
    tensors: BTreeMap<String, Info>,
    /// Module names with `_` for `.` (kohya's way), `None` where two modules collide.
    flat: BTreeMap<String, Option<String>>,
}

/// Where a module of a modification is in the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub tensor: String,
    pub info: Info,
    /// One expert of a stack `[experts, rows, cols]`, and the rows of it.
    pub expert: Option<(usize, Range<usize>)>,
}

/// Prefixes under which the same module goes in different programs.
const PREFIXES: &[&str] = &[
    "",
    "model.",
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.language_model.model.",
    "transformer.",
    "diffusion_model.",
    "model.diffusion_model.",
    "unet.",
    "base_model.model.",
];
const FLAT_PREFIXES: &[&str] = &["lora_unet_", "lora_transformer_", "lora_te_", "lora_te1_", "lora_te2_", "lycoris_"];

impl Space {
    pub fn new(tensors: impl IntoIterator<Item = (String, Info)>) -> Self {
        let tensors: BTreeMap<String, Info> = tensors.into_iter().collect();
        let mut flat = BTreeMap::new();
        for module in tensors.keys().filter_map(|n| n.strip_suffix(".weight")) {
            let inner = module.strip_prefix("model.diffusion_model.").or_else(|| module.strip_prefix("diffusion_model.")).unwrap_or(module);
            flat.entry(inner.replace('.', "_")).and_modify(|m| *m = None).or_insert_with(|| Some(module.to_owned()));
        }
        Self { tensors, flat }
    }

    pub fn get(&self, name: &str) -> Option<&Info> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// The names `name` may have here: as it is, then under other known prefixes.
    fn spellings(name: &str) -> Vec<String> {
        let mut out = vec![name.to_owned()];
        let mut bare = vec![name];
        bare.extend(PREFIXES.iter().filter(|p| !p.is_empty()).filter_map(|p| name.strip_prefix(p)));
        for b in bare {
            for p in PREFIXES {
                let s = format!("{p}{b}");
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        }
        out
    }

    /// The tensor called `name`, up to a known prefix. An error if several fit.
    pub fn tensor(&self, name: &str) -> Result<Option<Found>> {
        self.first(name, |s| Ok(self.whole(s)))
    }

    /// The weight of `module` (`<module>.weight`, a bare parameter, or an expert inside a stack).
    pub fn weight(&self, module: &str) -> Result<Option<Found>> {
        if !module.contains('.') {
            let bare = FLAT_PREFIXES.iter().find_map(|p| module.strip_prefix(p)).unwrap_or(module);
            if let Some(m) = self.flat.get(bare) {
                let Some(m) = m else { bail!("{module} may mean several tensors of the model") };
                return Ok(self.whole(&format!("{m}.weight")));
            }
        }
        self.first(module, |s| match self.whole(&format!("{s}.weight")).or_else(|| self.whole(s)) {
            Some(f) => Ok(Some(f)),
            None => self.expert(s),
        })
    }

    fn whole(&self, name: &str) -> Option<Found> {
        self.get(name).map(|i| Found { tensor: name.to_owned(), info: i.clone(), expert: None })
    }

    fn first(&self, name: &str, f: impl Fn(&str) -> Result<Option<Found>>) -> Result<Option<Found>> {
        if let Some(x) = f(name)? {
            return Ok(Some(x));
        }
        let mut hits = Vec::new();
        for s in Self::spellings(name) {
            hits.extend(f(&s)?);
        }
        hits.dedup();
        ensure!(hits.len() <= 1, "{name} may mean {} or {}", hits[0].tensor, hits[1].tensor);
        Ok(hits.pop())
    }

    /// `<..>.experts.<n>.<proj>` in a model that stacks its experts: `<..>.experts.<proj>`, or
    /// half of a fused `gate_up_proj` (the gate first).
    fn expert(&self, module: &str) -> Result<Option<Found>> {
        let Some((lead, proj)) = module.rsplit_once('.') else { return Ok(None) };
        let Some((stack, n)) = lead.rsplit_once('.') else { return Ok(None) };
        let (true, Ok(n)) = (stack.ends_with("experts"), n.parse::<usize>()) else { return Ok(None) };
        let half = match proj {
            "gate_proj" => Some(0),
            "up_proj" => Some(1),
            _ => None,
        };
        let find = |p: &str| self.whole(&format!("{stack}.{p}.weight")).or_else(|| self.whole(&format!("{stack}.{p}")));
        let (mut f, half) = match (find(proj), half) {
            (Some(f), _) => (f, None),
            (None, Some(h)) => match find("gate_up_proj") {
                Some(f) => (f, Some(h)),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        let &[count, rows, _] = &f.info.shape[..] else { return Ok(None) };
        ensure!((n as u64) < count, "{module}: the model has {count} experts");
        let rows = rows as usize;
        ensure!(half.is_none() || rows.is_multiple_of(2), "{}: odd number of rows", f.tensor);
        let part = half.map_or(0..rows, |h| h * rows / 2..(h + 1) * rows / 2);
        f.expert = Some((n, part));
        Ok(Some(f))
    }
}
