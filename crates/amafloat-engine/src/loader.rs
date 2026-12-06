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
