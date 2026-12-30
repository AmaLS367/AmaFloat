//! Modifications kept beside a model and applied when it is loaded.
//!
//! An overlay is a directory: `overlay.json` and copies of the modification files (or links to
//! where they are). It says which model it was made for, by the names, dtypes and shapes of the
//! tensors it changes and the CRC-32 of a few of them.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::plan::{ModSpec, Plan, Registry};
use crate::source::Source;
use crate::space::Space;

const FORMAT: &str = "amafloat-overlay";
const VERSION: u32 = 1;
const FILE: &str = "overlay.json";
/// Tensors whose contents are checked: the smallest ones.
const SAMPLES: usize = 4;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FileSum {
    /// Relative to the overlay, or absolute.
    path: PathBuf,
    len: u64,
    crc32: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayMod {
    pub name: String,
    pub kind: String,
    pub scale: f32,
    pub enabled: bool,
    /// The weights file first.
    files: Vec<FileSum>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Sample {
    tensor: String,
    crc32: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Overlay {
    format: String,
    version: u32,
    /// CRC-32 over the names, dtypes and shapes of the changed tensors.
    base_layout: u32,
    base_samples: Vec<Sample>,
    pub mods: Vec<OverlayMod>,
    #[serde(skip)]
    dir: PathBuf,
}

fn layout<'a>(model: &Space, names: impl Iterator<Item = &'a String>) -> Result<u32> {
    let mut h = crc32fast::Hasher::new();
    for n in names {
        let i = model.get(n).with_context(|| format!("the model has no {n}"))?;
        h.update(format!("{n} {} {:?}\n", i.dtype, i.shape).as_bytes());
    }
    Ok(h.finalize())
}

fn sum(path: &Path) -> Result<(u64, u32)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let (mut h, mut b, mut n) = (crc32fast::Hasher::new(), vec![0u8; 1 << 20], 0);
    loop {
        match f.read(&mut b)? {
            0 => return Ok((n, h.finalize())),
            r => {
                h.update(&b[..r]);
                n += r as u64;
            }
        }
    }
}

impl Overlay {
    /// Check `mods` against the model and write an overlay to the new directory `dir`. `read`
    /// gives a tensor's original bytes. With `link` the files stay where they are.
    pub fn create(dir: &Path, model: &Space, read: impl Fn(&str) -> Result<Vec<u8>>, mods: &[ModSpec], registry: &Registry, link: bool) -> Result<Self> {
        ensure!(!mods.is_empty(), "no modifications");
        ensure!(!dir.exists(), "{} exists", dir.display());
        // At full strength, so that switching a modification on later cannot fail.
        let full: Vec<ModSpec> = mods.iter().map(|m| ModSpec { scale: if m.scale == 0.0 { 1.0 } else { m.scale }, ..m.clone() }).collect();
        let plan = Plan::new(model, &full, registry)?;
        let mut names: Vec<&String> = plan.edits.keys().collect();
        let base_layout = layout(model, names.iter().copied())?;
        names.sort_by_key(|n| model.get(n).map(|i| i.shape.iter().product::<u64>()));
        let base_samples =
            names.into_iter().take(SAMPLES).map(|n| Ok(Sample { tensor: n.clone(), crc32: crc32fast::hash(&read(n)?) })).collect::<Result<_>>()?;

        let mut bytes = 0;
        let sources: Vec<Vec<PathBuf>> = mods.iter().map(|m| Ok(Source::open(&m.path)?.files())).collect::<Result<_>>()?;
        for p in sources.iter().flatten() {
            bytes += p.metadata()?.len();
        }
        let parent = std::path::absolute(dir)?.parent().map(Path::to_path_buf).context("no parent directory")?;
        std::fs::create_dir_all(&parent)?;
        if !link {
            let free = fs2::available_space(&parent)?;
            ensure!(bytes + (16 << 20) <= free, "the overlay needs {} MiB, {} MiB are free", bytes >> 20, free >> 20);
        }
        let mut me = Self { format: FORMAT.into(), version: VERSION, base_layout, base_samples, mods: Vec::new(), dir: dir.into() };
        std::fs::create_dir(dir).with_context(|| format!("create {}", dir.display()))?;
        let r = me.fill(mods, &plan, &sources, link);
        if r.is_err() {
            let _ = std::fs::remove_dir_all(dir);
        }
        r?;
        Ok(me)
    }

    fn fill(&mut self, mods: &[ModSpec], plan: &Plan, sources: &[Vec<PathBuf>], link: bool) -> Result<()> {
        for (i, ((m, s), files)) in mods.iter().zip(&plan.mods).zip(sources).enumerate() {
            let stem = std::path::absolute(&m.path)?.file_stem().map_or_else(|| s.kind.into(), |n| n.to_string_lossy().into_owned());
            let mut name = stem.clone();
            let mut n = 2;
            while self.mods.iter().any(|x| x.name == name) {
                name = format!("{stem}-{n}");
                n += 1;
            }
            let mut sums = Vec::new();
            for f in files {
                let path = if link {
                    f.canonicalize()?
                } else {
                    let rel = Path::new("mods").join(i.to_string()).join(f.file_name().context("file name")?);
                    let to = self.dir.join(&rel);
                    std::fs::create_dir_all(to.parent().context("parent")?)?;
                    std::fs::copy(f, &to).with_context(|| format!("copy {}", f.display()))?;
                    rel
                };
                let (len, crc32) = sum(&self.dir.join(&path))?;
                sums.push(FileSum { path, len, crc32 });
            }
            self.mods.push(OverlayMod { name, kind: s.kind.into(), scale: m.scale, enabled: true, files: sums });
        }
        self.save()
    }

    /// Open an overlay directory; its files are checked against their CRC-32.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join(FILE);
        let text = std::fs::read(&path).with_context(|| format!("{}: not an overlay", dir.display()))?;
        let mut me: Self = serde_json::from_slice(&text).with_context(|| path.display().to_string())?;
        ensure!(me.format == FORMAT, "{}: not an overlay", path.display());
        ensure!(me.version <= VERSION, "{}: made by a newer amafloat", path.display());
        me.dir = dir.into();
        for f in me.mods.iter().flat_map(|m| &m.files) {
            let p = dir.join(&f.path);
            ensure!(sum(&p)? == (f.len, f.crc32), "{}: changed since the overlay was made", p.display());
        }
        Ok(me)
    }

    pub fn save(&self) -> Result<()> {
        let tmp = self.dir.join("overlay.json.part");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(&tmp, self.dir.join(FILE))?;
        Ok(())
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Bytes of the modification files.
    pub fn bytes(&self) -> u64 {
        self.mods.iter().flat_map(|m| &m.files).map(|f| f.len).sum()
    }

    /// Change a modification's strength or switch it; `save` keeps it.
    pub fn set(&mut self, name: &str, scale: Option<f32>, enabled: Option<bool>) -> Result<()> {
        let names = self.mods.iter().map(|m| m.name.clone()).collect::<Vec<_>>().join(", ");
        let Some(m) = self.mods.iter_mut().find(|m| m.name == name) else { bail!("no modification {name} (there are: {names})") };
        if let Some(s) = scale {
            ensure!(s.is_finite(), "the scale is not a finite number");
            m.scale = s;
        }
        m.enabled = enabled.unwrap_or(m.enabled);
        Ok(())
    }

    /// The enabled modifications in order.
    pub fn specs(&self) -> Vec<ModSpec> {
        let on = self.mods.iter().filter(|m| m.enabled);
        on.map(|m| ModSpec { kind: Some(m.kind.clone()), path: self.dir.join(&m.files[0].path), scale: m.scale }).collect()
    }

    /// Tells the weights this overlay gives from those of others: over the enabled
    /// modifications, their files, strengths and order.
    pub fn key(&self) -> u32 {
        let mut h = crc32fast::Hasher::new();
        h.update(b"arithmetic 1");
        for m in self.mods.iter().filter(|m| m.enabled) {
            h.update(m.kind.as_bytes());
            h.update(&m.scale.to_le_bytes());
            m.files.iter().for_each(|f| h.update(&f.crc32.to_le_bytes()));
        }
        h.finalize()
    }

    /// Check that the model is the one the overlay was made for.
    pub fn check_base(&self, model: &Space, read: impl Fn(&str) -> Result<Vec<u8>>, registry: &Registry) -> Result<()> {
        let all: Vec<ModSpec> = self.mods.iter().map(|m| ModSpec { kind: Some(m.kind.clone()), path: self.dir.join(&m.files[0].path), scale: 1.0 }).collect();
        let plan = Plan::new(model, &all, registry)?;
        let other = || format!("{}: made for another model", self.dir.display());
        ensure!(layout(model, plan.edits.keys())? == self.base_layout, other());
        for s in &self.base_samples {
            ensure!(crc32fast::hash(&read(&s.tensor)?) == s.crc32, "{} ({} differs)", other(), s.tensor);
        }
        Ok(())
    }
}
