//! Weight loading from `.safetensors` or `.amaf` into a candle `VarBuilder`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use amafloat_core::safetensors::SafeTensorsFile;

use amafloat_core::container::{AmafFile, BaseTensor, BaseTensors};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

fn dtype(s: &str) -> Result<DType> {
    Ok(match s {
        "BF16" => DType::BF16,
        "F16" => DType::F16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "U8" => DType::U8,
        "U32" => DType::U32,
        "I64" => DType::I64,
        other => bail!("unsupported dtype {other}"),
    })
}

/// Where a tensor's bytes are. Nothing is copied at load: a `.safetensors` tensor is a
/// view of the mapped file, an `.amaf` one is decoded when used, so a model larger than
/// host RAM still loads.
pub enum Bytes {
    Owned(Vec<u8>),
    Mapped(Arc<SafeTensorsFile>, usize),
    Amaf(Arc<AmafFile>, usize),
    /// Changed by an overlay (`--overlay`): the tensor as it is in the model, and its edit, applied
    /// each time the bytes are read.
    Edited(Box<RawTensor>, Arc<Edits>, String),
}

/// A tensor's original bytes (see `RawTensor::data`).
pub struct RawTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: Bytes,
    /// Not read (`bytes` empty, see `LAZY`): where to read it with `read_into`.
    pub file: Option<Lazy>,
}

/// Source of a tensor left on disk.
#[derive(Clone, Debug)]
pub enum Lazy {
    /// .safetensors: file and byte offset of the data.
    St(std::path::PathBuf, u64),
    /// .amaf: file and tensor name.
    Amaf(std::path::PathBuf, String),
}

/// An overlay fitted to the model it is applied to.
pub struct Edits {
    plan: amafloat_mods::Plan,
    exec: amafloat_mods::Executor,
    key: u32,
    dir: PathBuf,
}

impl Edits {
    /// Open the overlay `dir` for the model in `paths` and check that it was made for it.
    pub fn open(dir: &Path, paths: &[impl AsRef<Path>]) -> Result<Arc<Self>> {
        use amafloat_mods::{Device, Executor, Info, Limits, Overlay, Plan, Registry, Space};
        // Every tensor of the files: an overlay may also change some that this engine does not use.
        let (mut infos, mut home) = (Vec::new(), HashMap::new());
        for p in paths {
            let p = p.as_ref();
            let mut add = |name: &str, dtype: &str, shape: &[u64]| {
                infos.push((name.to_owned(), Info { dtype: dtype.into(), shape: shape.to_vec() }));
                home.insert(name.to_owned(), p.to_path_buf());
            };
            if p.extension().is_some_and(|e| e == "amaf") {
                AmafFile::open(p)?.manifest.tensors.iter().for_each(|t| add(&t.name, &t.dtype, &t.shape));
            } else {
                SafeTensorsFile::open(p)?.tensors.iter().for_each(|t| add(&t.name, &t.dtype, &t.shape));
            }
        }
        let space = Space::new(infos);
        let read = |name: &str| -> Result<Vec<u8>> {
            let p = home.get(name).with_context(|| format!("no tensor {name}"))?;
            if p.extension().is_some_and(|e| e == "amaf") {
                let f = AmafFile::open(p)?;
                let t = f.manifest.tensors.iter().find(|t| t.name == name).with_context(|| format!("no tensor {name}"))?;
                let mut v = vec![0u8; t.src_len() as usize];
                f.decode_tensor(t, &mut v)?;
                return Ok(v);
            }
            let f = SafeTensorsFile::open(p)?;
            let t = f.tensors.iter().find(|t| t.name == name).with_context(|| format!("no tensor {name}"))?;
            Ok(f.data(t).to_vec())
        };
        let (o, registry) = (Overlay::open(dir)?, Registry::default());
        o.check_base(&space, read, &registry)?;
        let plan = Plan::new(&space, &o.specs(), &registry)?;
        Ok(Arc::new(Self { plan, exec: Executor::new(Device::Auto, Limits::default())?, key: o.key(), dir: dir.into() }))
    }

    /// Put the edits on the tensors of `map` they are for.
    pub fn attach(self: &Arc<Self>, map: &mut HashMap<String, RawTensor>) -> Result<()> {
        for name in self.plan.edits.keys() {
            let Some(t) = map.remove(name) else { continue };
            anyhow::ensure!(t.file.is_none(), "{name} is read from its file row by row: merge the overlay instead (amafloat mod merge)");
            let (dtype, shape) = (t.dtype.clone(), t.shape.clone());
            map.insert(name.clone(), RawTensor { dtype, shape, bytes: Bytes::Edited(Box::new(t), self.clone(), name.clone()), file: None });
        }
        Ok(())
    }

    /// The modifications, and how many tensors of `prefix` they change.
    pub fn describe(&self, prefix: &str) -> String {
        let mods: Vec<String> = self.plan.mods.iter().map(|m| format!("{} @ {}", m.kind, m.scale)).collect();
        let (n, used) = (self.plan.edits.len(), self.plan.edits.keys().filter(|n| wanted(n, prefix)).count());
        let rest = if used < n { format!(" ({} more are not used by this engine)", n - used) } else { String::new() };
        let mods = if mods.is_empty() { "nothing enabled".into() } else { mods.join(" + ") };
        format!("overlay {}: {mods}, {used} tensors{rest}", self.dir.display())
    }
}

/// `load_raw` with an overlay's edits.
pub fn load_edited(paths: &[impl AsRef<Path>], prefix: &str, edits: Option<&Arc<Edits>>) -> Result<HashMap<String, RawTensor>> {
    let mut map = load_raw(paths, prefix)?;
    if let Some(e) = edits {
        e.attach(&mut map)?;
    }
    Ok(map)
}

/// Tensors too large to copy to host memory here, read later by their user
/// (Gemma 4 per-layer embeddings, 4.7 GB in E2B).
const LAZY: &[&str] = &["embed_tokens_per_layer.weight"];

/// The model's tensors: names under `prefix`, and an untied `lm_head` (outside the
/// `model.language_model.` prefix in Qwen3.5 / Gemma checkpoints).
fn wanted(name: &str, prefix: &str) -> bool {
    name.starts_with(prefix) || name.starts_with("lm_head.")
}

/// Views of all tensors `wanted` for the model.
pub fn load_raw(paths: &[impl AsRef<Path>], prefix: &str) -> Result<HashMap<String, RawTensor>> {
    let mut map = HashMap::new();
    for p in paths {
        let p = p.as_ref();
        if p.extension().is_some_and(|e| e == "amaf") {
            let f = Arc::new(AmafFile::open(p)?);
            for (i, t) in f.manifest.tensors.iter().enumerate().filter(|(_, t)| wanted(&t.name, prefix)) {
                if LAZY.iter().any(|s| t.name.ends_with(s)) {
                    let shape = t.shape.iter().map(|&d| d as usize).collect();
                    let file = Some(Lazy::Amaf(p.to_path_buf(), t.name.clone()));
                    map.insert(t.name.clone(), RawTensor { dtype: t.dtype.clone(), shape, bytes: Bytes::Owned(Vec::new()), file });
                    continue;
                }
                let shape = t.shape.iter().map(|&d| d as usize).collect();
                map.insert(t.name.clone(), RawTensor { dtype: t.dtype.clone(), shape, bytes: Bytes::Amaf(f.clone(), i), file: None });
            }
        } else {
            let f = Arc::new(SafeTensorsFile::open(p)?);
            for (i, t) in f.tensors.iter().enumerate().filter(|(_, t)| wanted(&t.name, prefix)) {
                let shape = t.shape.iter().map(|&d| d as usize).collect();
                if LAZY.iter().any(|s| t.name.ends_with(s)) {
                    let file = Some(Lazy::St(p.to_path_buf(), (f.data_start as u64) + t.start));
                    map.insert(t.name.clone(), RawTensor { dtype: t.dtype.clone(), shape, bytes: Bytes::Owned(Vec::new()), file });
                    continue;
                }
                map.insert(t.name.clone(), RawTensor { dtype: t.dtype.clone(), shape, bytes: Bytes::Mapped(f.clone(), i), file: None });
            }
        }
    }
    Ok(map)
}

impl RawTensor {
    /// The tensor's bytes; decoded now if it is in an `.amaf`.
    pub fn data(&self) -> Result<std::borrow::Cow<'_, [u8]>> {
        use std::borrow::Cow;
        Ok(match &self.bytes {
            Bytes::Owned(v) => Cow::Borrowed(v.as_slice()),
            Bytes::Mapped(f, i) => Cow::Borrowed(f.data(&f.tensors[*i])),
            Bytes::Amaf(f, i) => {
                let t = &f.manifest.tensors[*i];
                let mut v = vec![0u8; (t.src_end - t.src_start) as usize];
                f.decode_tensor(t, &mut v)?;
                Cow::Owned(v)
            }
            Bytes::Edited(t, e, name) => {
                let mut v = t.data()?.into_owned();
                e.exec.apply(&e.plan.edits[name], &t.dtype, &mut v).with_context(|| format!("overlay: {name}"))?;
                Cow::Owned(v)
            }
        })
    }

    /// The tensor as it is in the model, without an overlay.
    pub fn unedited(&self) -> &RawTensor {
        if let Bytes::Edited(t, ..) = &self.bytes { t } else { self }
    }

    /// Tells this tensor's contents from others' (the CRC an `.amaf` records, else one of
    /// samples: not every change shows).
    pub fn fingerprint(&self) -> Result<u32> {
        if let Bytes::Amaf(f, i) = &self.bytes
            && let Some(crc) = f.manifest.tensors[*i].crc32
        {
            return Ok(crc);
        }
        if let Bytes::Edited(t, e, _) = &self.bytes {
            return Ok(crc32fast::hash(&[t.fingerprint()?.to_le_bytes(), e.key.to_le_bytes()].concat()));
        }
        let d = self.data()?;
        let (n, piece) = (16, 64 << 10);
        let mut h = crc32fast::Hasher::new();
        h.update(&(d.len() as u64).to_le_bytes());
        for j in 0..n {
            let at = d.len().saturating_sub(piece) / (n - 1) * j;
            h.update(&d[at..d.len().min(at + piece)]);
        }
        Ok(h.finalize())
    }

    /// Data of a lazily loaded tensor into `dst` (its exact size).
    pub fn read_into(&self, dst: &mut [u8]) -> Result<()> {
        match self.file.as_ref() {
            Some(Lazy::St(path, off)) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    std::fs::File::open(path)?.read_exact_at(dst, *off)?;
                }
                // No positioned read in std off Unix (Windows `seek_read` may return short): seek, then read.
                #[cfg(not(unix))]
                {
                    use std::io::{Read, Seek, SeekFrom};
                    let mut file = std::fs::File::open(path)?;
                    file.seek(SeekFrom::Start(*off))?;
                    file.read_exact(dst)?;
                }
            }
            Some(Lazy::Amaf(path, name)) => {
                let f = AmafFile::open(path)?;
                let t = f.manifest.tensors.iter().find(|t| &t.name == name).with_context(|| format!("{name} not in {}", path.display()))?;
                anyhow::ensure!((t.src_end - t.src_start) as usize == dst.len(), "{name}: size");
                f.decode_tensor(t, dst)?;
            }
            None => {
                let d = self.data()?;
                anyhow::ensure!(d.len() == dst.len(), "tensor size");
                dst.copy_from_slice(&d);
            }
        }
        Ok(())
    }

    /// Bytes `off..off + dst.len()` of the tensor into `dst`, without reading the rest when it
    /// is lazily loaded from a .safetensors file (an .amaf tensor is decoded whole).
    pub fn read_range(&self, off: usize, dst: &mut [u8]) -> Result<()> {
        if let Some(Lazy::St(path, start)) = self.file.as_ref() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                std::fs::File::open(path)?.read_exact_at(dst, *start + off as u64)?;
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut file = std::fs::File::open(path)?;
                file.seek(SeekFrom::Start(*start + off as u64))?;
                file.read_exact(dst)?;
            }
            return Ok(());
        }
        let elem = match self.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" | "I32" => 4,
            "F64" | "I64" => 8,
            "U8" | "I8" => 1,
            d => bail!("read_range: dtype {d}"),
        };
        let mut v = vec![0u8; self.shape.iter().product::<usize>() * elem];
        self.read_into(&mut v)?;
        anyhow::ensure!(off + dst.len() <= v.len(), "read past the tensor's end");
        dst.copy_from_slice(&v[off..off + dst.len()]);
        Ok(())
    }

    /// Values as BF16 bits.
    pub fn bf16(&self) -> Result<Vec<u16>> {
        match self.dtype.as_str() {
            "BF16" => Ok(self.data()?.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()),
            d => bail!("expected BF16, got {d}"),
        }
    }

    /// Values widened to f32 (BF16 or F32 sources).
    pub fn f32(&self) -> Result<Vec<f32>> {
        match self.dtype.as_str() {
            "BF16" => Ok(self.bf16()?.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect()),
            "F32" => Ok(self.data()?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
            d => bail!("expected BF16 or F32, got {d}"),
        }
    }
}

/// Loaded tensors as the base of a delta.
struct Base<'a>(&'a HashMap<String, RawTensor>);

impl BaseTensors for Base<'_> {
    fn tensor(&self, name: &str) -> Result<Option<BaseTensor<'_>>> {
        let Some(t) = self.0.get(name) else { return Ok(None) };
        Ok(Some(BaseTensor { dtype: t.dtype.clone(), shape: t.shape.iter().map(|&d| d as u64).collect(), data: t.data()? }))
    }
}

/// The tensors of a variant's weights that differ from `base`: what has to go to the GPU.
/// `paths`: the derived model's .safetensors or .amaf files, or a delta .amaf.
pub fn changed_tensors(paths: &[impl AsRef<Path>], prefix: &str, base: &HashMap<String, RawTensor>) -> Result<HashMap<String, RawTensor>> {
    let mut changed = HashMap::new();
    let mut seen = 0;
    let mut check = |name: &str, dtype: &str, shape: Vec<usize>, data: std::borrow::Cow<'_, [u8]>| -> Result<()> {
        let b = base.get(name).with_context(|| format!("{name}: not in the base model"))?;
        anyhow::ensure!(b.dtype == dtype && b.shape == shape, "{name}: dtype or shape differs from the base model");
        if *b.data()? != *data {
            changed.insert(name.to_owned(), RawTensor { dtype: dtype.to_owned(), shape, bytes: Bytes::Owned(data.into_owned()), file: None });
        }
        seen += 1;
        Ok(())
    };
    for p in paths {
        let p = p.as_ref();
        let delta = p.extension().is_some_and(|e| e == "amaf").then(|| AmafFile::open(p)).transpose()?.filter(|f| f.needs_base());
        match delta {
            Some(f) => {
                for t in f.manifest.tensors.iter().filter(|t| wanted(&t.name, prefix)) {
                    let mut buf = vec![0u8; (t.src_end - t.src_start) as usize];
                    f.decode_tensor_with(t, Some(&Base(base)), &mut buf)?;
                    check(&t.name, &t.dtype, t.shape.iter().map(|&d| d as usize).collect(), buf.into())?;
                }
            }
            None => {
                for (name, t) in load_raw(&[p], prefix)? {
                    anyhow::ensure!(t.file.is_none(), "{name}: not supported in a variant");
                    check(&name, &t.dtype, t.shape.clone(), t.data()?)?;
                }
            }
        }
    }
    anyhow::ensure!(seen == base.len(), "the variant has {seen} tensors, the base model {}", base.len());
    Ok(changed)
}

/// Load tensors whose names start with `prefix`. `.amaf` files are decoded on the
/// CPU and uploaded as plain tensors (phase a: compressed on disk only).
pub fn load<'a>(paths: &[impl AsRef<Path>], prefix: &str, dev: &Device) -> Result<VarBuilder<'a>> {
    load_with(paths, prefix, None, dev)
}

/// `load` with an overlay's edits.
pub fn load_with<'a>(paths: &[impl AsRef<Path>], prefix: &str, edits: Option<&Arc<Edits>>, dev: &Device) -> Result<VarBuilder<'a>> {
    if edits.is_some() {
        let mut map = HashMap::new();
        for (name, t) in load_edited(paths, prefix, edits)?.into_iter().filter(|(n, _)| n.starts_with(prefix)) {
            let data = if t.file.is_some() {
                let mut v = vec![0u8; t.shape.iter().product::<usize>() * dtype(&t.dtype)?.size_in_bytes()];
                t.read_into(&mut v)?;
                v
            } else {
                t.data()?.into_owned()
            };
            map.insert(name, Tensor::from_raw_buffer(&data, dtype(&t.dtype)?, &t.shape, dev)?);
        }
        return Ok(VarBuilder::from_tensors(map, DType::BF16, dev));
    }
    let p0 = paths.first().context("no weight files")?.as_ref();
    if p0.extension().is_some_and(|e| e == "amaf") {
        let mut map = HashMap::new();
        for p in paths {
            let f = AmafFile::open(p.as_ref())?;
            for t in f.manifest.tensors.iter().filter(|t| t.name.starts_with(prefix)) {
                let mut buf = vec![0u8; (t.src_end - t.src_start) as usize];
                f.decode_tensor(t, &mut buf)?;
                let shape: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
                let tensor = Tensor::from_raw_buffer(&buf, dtype(&t.dtype)?, &shape, dev)?;
                map.insert(t.name.clone(), tensor);
            }
        }
        Ok(VarBuilder::from_tensors(map, DType::BF16, dev))
    } else {
        // SAFETY: files are not modified while mapped.
        Ok(unsafe { VarBuilder::from_mmaped_safetensors(paths, DType::BF16, dev)? })
    }
}
