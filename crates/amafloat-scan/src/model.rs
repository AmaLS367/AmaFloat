//! A model on disk, memory-mapped: `.gguf`, `.safetensors` or a directory of shards.

use std::fs::File;
use std::path::Path;

use amafloat_core::safetensors::{SafeTensorsFile, find_files};
use anyhow::{Context, Result};
use memmap2::Mmap;

use crate::gguf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Gguf,
    Safetensors,
}

pub struct TensorRef {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub stored_bytes: u64,
}

pub struct Model {
    pub name: String,
    pub format: Format,
    pub tensors: Vec<TensorRef>,
    maps: Vec<Source>,
    /// `(source, start, end)` per tensor.
    ranges: Vec<(usize, usize, usize)>,
}

enum Source {
    Gguf(Mmap),
    Safetensors(SafeTensorsFile),
}

impl Model {
    pub fn open(path: &Path) -> Result<Model> {
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        if path.is_file() && path.extension().is_some_and(|e| e == "gguf") {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            // SAFETY: read-only map; we assume the file is not modified while open.
            let map = unsafe { Mmap::map(&file)? };
            let (tensors, ranges) = gguf::parse(&map).with_context(|| path.display().to_string())?;
            let ranges = ranges.into_iter().map(|(s, e)| (0, s, e)).collect();
            return Ok(Model { name, format: Format::Gguf, tensors, maps: vec![Source::Gguf(map)], ranges });
        }

        let mut m = Model { name, format: Format::Safetensors, tensors: Vec::new(), maps: Vec::new(), ranges: Vec::new() };
        for file in find_files(path)? {
            let st = SafeTensorsFile::open(&file).with_context(|| file.display().to_string())?;
            for t in &st.tensors {
                let start = st.data_start + t.start as usize;
                m.ranges.push((m.maps.len(), start, st.data_start + t.end as usize));
                m.tensors.push(TensorRef { name: t.name.clone(), dtype: t.dtype.clone(), shape: t.shape.clone(), stored_bytes: t.end - t.start });
            }
            m.maps.push(Source::Safetensors(st));
        }
        Ok(m)
    }

    pub fn data(&self, i: usize) -> &[u8] {
        let (source, start, end) = self.ranges[i];
        match &self.maps[source] {
            Source::Gguf(map) => &map[start..end],
            Source::Safetensors(st) => &st.bytes()[start..end],
        }
    }
}
