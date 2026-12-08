//! Weight loading from `.safetensors` or `.amaf` into a candle `VarBuilder`.

use std::collections::HashMap;
use std::path::Path;

use amafloat_core::container::AmafFile;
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

/// A tensor's original bytes, decoded if it came from an `.amaf`.
pub struct RawTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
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

/// Tensors too large to copy to host memory here, read later by their user
/// (Gemma 4 per-layer embeddings, 4.7 GB in E2B).
const LAZY: &[&str] = &["embed_tokens_per_layer.weight"];

/// Host copies of all tensors whose names start with `prefix`.
pub fn load_raw(paths: &[impl AsRef<Path>], prefix: &str) -> Result<HashMap<String, RawTensor>> {
    let mut map = HashMap::new();
    for p in paths {
        let p = p.as_ref();
        if p.extension().is_some_and(|e| e == "amaf") {
            let f = AmafFile::open(p)?;
            for t in f.manifest.tensors.iter().filter(|t| t.name.starts_with(prefix)) {
                if LAZY.iter().any(|s| t.name.ends_with(s)) {
                    let shape = t.shape.iter().map(|&d| d as usize).collect();
                    let file = Some(Lazy::Amaf(p.to_path_buf(), t.name.clone()));
                    map.insert(t.name.clone(), RawTensor { dtype: t.dtype.clone(), shape, bytes: Vec::new(), file });
                    continue;
                }
                let mut bytes = vec![0u8; (t.src_end - t.src_start) as usize];
                f.decode_tensor(t, &mut bytes)?;
                let shape = t.shape.iter().map(|&d| d as usize).collect();
                map.insert(t.name.clone(), RawTensor { dtype: t.dtype.clone(), shape, bytes, file: None });
            }
        } else {
            let f = amafloat_core::safetensors::SafeTensorsFile::open(p)?;
            for t in f.tensors.iter().filter(|t| t.name.starts_with(prefix)) {
                let shape = t.shape.iter().map(|&d| d as usize).collect();
                if LAZY.iter().any(|s| t.name.ends_with(s)) {
                    let file = Some(Lazy::St(p.to_path_buf(), (f.data_start as u64) + t.start));
                    map.insert(t.name.clone(), RawTensor { dtype: t.dtype.clone(), shape, bytes: Vec::new(), file });
                    continue;
                }
                map.insert(t.name.clone(), RawTensor { dtype: t.dtype.clone(), shape, bytes: f.data(t).to_vec(), file: None });
            }
        }
    }
    Ok(map)
}

impl RawTensor {
    /// Data of a lazily loaded tensor into `dst` (its exact size).
    pub fn read_into(&self, dst: &mut [u8]) -> Result<()> {
        match self.file.as_ref() {
            Some(Lazy::St(path, off)) => {
                use std::os::unix::fs::FileExt;
                std::fs::File::open(path)?.read_exact_at(dst, *off)?;
            }
            Some(Lazy::Amaf(path, name)) => {
                let f = AmafFile::open(path)?;
                let t = f.manifest.tensors.iter().find(|t| &t.name == name).with_context(|| format!("{name} not in {}", path.display()))?;
                anyhow::ensure!((t.src_end - t.src_start) as usize == dst.len(), "{name}: size");
                f.decode_tensor(t, dst)?;
            }
            None => {
                anyhow::ensure!(self.bytes.len() == dst.len(), "tensor size");
                dst.copy_from_slice(&self.bytes);
            }
        }
        Ok(())
    }

    /// Values as BF16 bits.
    pub fn bf16(&self) -> Result<Vec<u16>> {
        match self.dtype.as_str() {
            "BF16" => Ok(self.bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()),
            d => bail!("expected BF16, got {d}"),
        }
    }

    /// Values widened to f32 (BF16 or F32 sources).
    pub fn f32(&self) -> Result<Vec<f32>> {
        match self.dtype.as_str() {
            "BF16" => Ok(self.bf16()?.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect()),
            "F32" => Ok(self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()),
            d => bail!("expected BF16 or F32, got {d}"),
        }
    }
}

/// Load tensors whose names start with `prefix`. `.amaf` files are decoded on the
/// CPU and uploaded as plain tensors (phase a: compressed on disk only).
pub fn load<'a>(paths: &[impl AsRef<Path>], prefix: &str, dev: &Device) -> Result<VarBuilder<'a>> {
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
