//! Tensors of a modification file (.safetensors or .amaf).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use amafloat_core::container::AmafFile;
use amafloat_core::safetensors::SafeTensorsFile;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::dtype;

enum File {
    St(SafeTensorsFile),
    Amaf(AmafFile),
}

/// One file of tensors.
pub struct ModFile {
    file: File,
    index: BTreeMap<String, usize>,
    pub metadata: BTreeMap<String, String>,
}

impl ModFile {
    pub fn open(path: &Path) -> Result<Self> {
        let (file, header) = match path.extension().and_then(|e| e.to_str()) {
            Some("amaf") => {
                let f = AmafFile::open(path)?;
                ensure!(!f.needs_base(), "{}: stored against a base model", path.display());
                let h = f.manifest.source_header.clone();
                (File::Amaf(f), h)
            }
            Some("safetensors") => {
                let f = SafeTensorsFile::open(path)?;
                let h = f.header.clone();
                (File::St(f), h)
            }
            Some("bin" | "pt" | "pth" | "ckpt") => bail!("{}: a pickle file; convert it to .safetensors first", path.display()),
            _ => bail!("{}: expected .safetensors or .amaf", path.display()),
        };
        let index = match &file {
            File::St(f) => f.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect(),
            File::Amaf(f) => f.manifest.tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect(),
        };
        let header: Value = serde_json::from_str(&header)?;
        let meta = header["__metadata__"].as_object().into_iter().flatten();
        let metadata = meta.filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect();
        Ok(Self { file, index, metadata })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    fn info(&self, i: usize) -> (&str, &[u64]) {
        match &self.file {
            File::St(f) => (&f.tensors[i].dtype, &f.tensors[i].shape),
            File::Amaf(f) => (&f.manifest.tensors[i].dtype, &f.manifest.tensors[i].shape),
        }
    }

    pub fn shape(&self, name: &str) -> Option<&[u64]> {
        self.index.get(name).map(|&i| self.info(i).1)
    }

    fn bytes(&self, i: usize) -> Result<Cow<'_, [u8]>> {
        Ok(match &self.file {
            File::St(f) => Cow::Borrowed(f.data(&f.tensors[i])),
            File::Amaf(f) => {
                let t = &f.manifest.tensors[i];
                let mut v = vec![0u8; t.src_len() as usize];
                f.decode_tensor(t, &mut v)?;
                Cow::Owned(v)
            }
        })
    }

    /// A tensor as f32. Values that are not finite are refused: they would spread.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let i = *self.index.get(name).with_context(|| format!("no tensor {name}"))?;
        let v = dtype::to_f32(self.info(i).0, &self.bytes(i)?).with_context(|| name.to_owned())?;
        ensure!(v.iter().all(|x| x.is_finite()), "{name}: values that are not finite");
        Ok(v)
    }
}

/// A full-size operand, read in pieces and not held in memory (from .safetensors).
pub struct Dense {
    file: Arc<ModFile>,
    index: usize,
    name: String,
    len: usize,
    /// A tensor of an .amaf, decoded on first use, until [`Dense::release`].
    decoded: Mutex<Option<Arc<Vec<u8>>>>,
}

impl std::fmt::Debug for Dense {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Dense({})", self.name)
    }
}

impl Dense {
    pub fn new(file: &Arc<ModFile>, name: &str) -> Result<Arc<Self>> {
        let index = *file.index.get(name).with_context(|| format!("no tensor {name}"))?;
        let len = file.info(index).1.iter().product::<u64>() as usize;
        Ok(Arc::new(Self { file: file.clone(), index, name: name.into(), len, decoded: Mutex::new(None) }))
    }

    pub fn dtype(&self) -> &str {
        self.file.info(self.index).0
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn with<R>(&self, f: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        if matches!(self.file.file, File::St(_)) {
            return f(&self.file.bytes(self.index)?);
        }
        // Decoded with the lock free: the decoder runs on the threads that may wait here.
        let have = self.decoded.lock().unwrap().clone();
        let data = match have {
            Some(v) => v,
            None => {
                let v = Arc::new(self.file.bytes(self.index)?.into_owned());
                *self.decoded.lock().unwrap() = Some(v.clone());
                v
            }
        };
        f(&data)
    }

    /// Values `at..at + out.len()`.
    pub(crate) fn read(&self, at: usize, out: &mut [f32]) -> Result<()> {
        let size = dtype::size(self.dtype())?;
        self.with(|b| dtype::load(self.dtype(), b.get(at * size..(at + out.len()) * size).context("read past the end")?, out))
            .with_context(|| self.name.clone())
    }

    pub(crate) fn copy_to(&self, out: &mut [u8]) -> Result<()> {
        self.with(|b| {
            ensure!(b.len() == out.len(), "{}: size", self.name);
            out.copy_from_slice(b);
            Ok(())
        })
    }

    pub(crate) fn release(&self) {
        *self.decoded.lock().unwrap() = None;
    }
}

/// A modification as the user names it: a file, or a directory such as PEFT writes.
pub struct Source {
    pub path: PathBuf,
    pub file: Arc<ModFile>,
    /// `adapter_config.json`, or the config diffusers keeps in the file's metadata.
    pub config: Option<Value>,
}

impl Source {
    pub fn open(path: &Path) -> Result<Self> {
        let file = if path.is_dir() {
            let known = ["adapter_model.safetensors", "adapter_model.amaf", "edit_basis.safetensors"];
            known.iter().map(|n| path.join(n)).find(|p| p.is_file()).map_or_else(
                || {
                    ensure!(
                        !path.join("adapter_model.bin").exists(),
                        "{}: adapter_model.bin is a pickle file; convert it to .safetensors first",
                        path.display()
                    );
                    let mut all: Vec<_> = std::fs::read_dir(path)?.flatten().map(|e| e.path()).collect();
                    all.retain(|p| p.extension().is_some_and(|e| e == "safetensors" || e == "amaf"));
                    ensure!(all.len() == 1, "{}: expected one .safetensors file, found {}", path.display(), all.len());
                    Ok(all.remove(0))
                },
                Ok,
            )?
        } else {
            path.to_path_buf()
        };
        let f = ModFile::open(&file)?;
        let side = file.with_file_name("adapter_config.json");
        let named = file.file_stem().is_some_and(|s| s == "adapter_model");
        let config = if let Some(m) = f.metadata.get("lora_adapter_metadata") {
            Some(serde_json::from_str(m).context("lora_adapter_metadata")?)
        } else if (path.is_dir() || named) && side.exists() {
            Some(serde_json::from_slice(&std::fs::read(&side)?).with_context(|| side.display().to_string())?)
        } else {
            None
        };
        Ok(Self { path: file, file: Arc::new(f), config })
    }

    /// The files it is made of.
    pub fn files(&self) -> Vec<PathBuf> {
        let mut v = vec![self.path.clone()];
        let side = self.path.with_file_name("adapter_config.json");
        if self.config.is_some() && side.exists() {
            v.push(side);
        }
        v
    }
}
