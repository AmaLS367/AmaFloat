//! A model on disk, memory-mapped: `.gguf`, `.amaf`, `.safetensors` or a directory of shards.

use std::fs::File;
use std::path::Path;

use amafloat_core::container::AmafFile;
use amafloat_core::safetensors::{SafeTensorsFile, find_files};
use anyhow::{Context, Result};
use memmap2::Mmap;

use crate::gguf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Gguf,
    Safetensors,
    /// Tensors stay coded: their dtype is `amaf:<encoding>` and [`Model::data`] is empty.
    Amaf,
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
    amaf: Option<AmafFile>,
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
            return Ok(Model { name, format: Format::Gguf, tensors, maps: vec![Source::Gguf(map)], ranges, amaf: None });
        }

        if path.is_file() && path.extension().is_some_and(|e| e == "amaf") {
            let file = AmafFile::open(path)?;
            let tensors = file
                .manifest
                .tensors
                .iter()
                .map(|t| TensorRef { name: t.name.clone(), dtype: format!("amaf:{}", t.encoding()), shape: t.shape.clone(), stored_bytes: t.stored_bytes() })
                .collect();
            return Ok(Model { name, format: Format::Amaf, tensors, maps: Vec::new(), ranges: Vec::new(), amaf: Some(file) });
        }

        let mut m = Model { name, format: Format::Safetensors, tensors: Vec::new(), maps: Vec::new(), ranges: Vec::new(), amaf: None };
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

    /// The container, when the model is one.
    pub fn amaf(&self) -> Option<&AmafFile> {
        self.amaf.as_ref()
    }

    pub fn data(&self, i: usize) -> &[u8] {
        if self.amaf.is_some() {
            return &[];
        }
        let (source, start, end) = self.ranges[i];
        match &self.maps[source] {
            Source::Gguf(map) => &map[start..end],
            Source::Safetensors(st) => &st.bytes()[start..end],
        }
    }
}
