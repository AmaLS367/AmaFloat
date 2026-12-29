//! A model on disk, memory-mapped: `.gguf`, `.amaf`, `.safetensors` or a directory of shards.

use std::fs::File;
use std::path::Path;

use amafloat_core::container::AmafFile;
use amafloat_core::safetensors::{SafeTensorsFile, find_files};
use anyhow::{Context, Result};
use memmap2::Mmap;

use crate::allocation::AllocationPolicy;
use crate::gguf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Gguf,
    Safetensors,
    /// Tensors stay coded: their dtype is `amaf:<encoding>` and [`Model::data`] is empty.
    Amaf,
}

pub use crate::formats::TensorRef;

pub struct Model {
    pub name: String,
    pub format: Format,
    pub tensors: Vec<TensorRef>,
    maps: Vec<Source>,
    /// `(source, start, end)` per tensor.
    ranges: Vec<(usize, usize, usize)>,
    amaf: Option<AmafFile>,
    /// Runtime output-head alias, according to the explicit allocation policy.
    pub tied: Option<(usize, usize)>,
    /// Equal stored embedding/head values; this only establishes a disk deduplication opportunity.
    pub duplicate_embeddings: Option<(usize, usize)>,
    pub allocation: AllocationPolicy,
}

enum Source {
    Gguf(Mmap),
    Safetensors(SafeTensorsFile),
}

impl Model {
    /// Open stored tensors with separate allocations; runtime callers can supply a policy.
    pub fn open(path: &Path) -> Result<Model> {
        Self::open_with_policy(path, AllocationPolicy::Separate)
    }

    /// Open using the caller's runtime allocation contract, without consulting config.json.
    pub fn open_with_policy(path: &Path, allocation: AllocationPolicy) -> Result<Model> {
        let mut m = Model::load(path)?;
        m.allocation = allocation;
        m.duplicate_embeddings = m.embedding_pair().filter(|&(a, b)| m.same_values(a, b));
        m.tied = if allocation == AllocationPolicy::TiedEmbeddings { m.embedding_pair() } else { None };
        Ok(m)
    }

    fn embedding_pair(&self) -> Option<(usize, usize)> {
        let named = |suffix: &str| self.tensors.iter().position(|t| t.name.ends_with(suffix));
        Some((named("lm_head.weight")?, named("embed_tokens.weight")?))
    }

    fn same_values(&self, copy: usize, source: usize) -> bool {
        let (a, b) = (&self.tensors[copy], &self.tensors[source]);
        if a.shape != b.shape {
            return false;
        }
        match &self.amaf {
            Some(f) => {
                let (a, b) = (&f.manifest.tensors[copy], &f.manifest.tensors[source]);
                a.dtype == b.dtype && a.crc32.is_some() && a.crc32 == b.crc32
            }
            None => a.dtype == b.dtype && self.data(copy) == self.data(source),
        }
    }

    /// Whether tensor `i` takes no VRAM of its own.
    pub fn is_tied_copy(&self, i: usize) -> bool {
        self.tied.is_some_and(|(copy, _)| copy == i)
    }

    /// Bytes of every tensor the runtime loads.
    pub fn vram_model_bytes(&self) -> u64 {
        self.tensors.iter().enumerate().filter(|&(i, _)| !self.is_tied_copy(i)).map(|(_, t)| t.stored_bytes).sum()
    }

    fn load(path: &Path) -> Result<Model> {
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        if path.is_file() && path.extension().is_some_and(|e| e == "gguf") {
            let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
            // SAFETY: read-only map; we assume the file is not modified while open.
            let map = unsafe { Mmap::map(&file)? };
            let (tensors, ranges) = gguf::parse(&map).with_context(|| path.display().to_string())?;
            let ranges = ranges.into_iter().map(|(s, e)| (0, s, e)).collect();
            return Ok(Model {
                name,
                format: Format::Gguf,
                tensors,
                maps: vec![Source::Gguf(map)],
                ranges,
                amaf: None,
                tied: None,
                duplicate_embeddings: None,
                allocation: AllocationPolicy::Separate,
            });
        }

        if path.is_file() && path.extension().is_some_and(|e| e == "amaf") {
            let file = AmafFile::open(path)?;
            let tensors = file
                .manifest
                .tensors
                .iter()
                .map(|t| TensorRef { name: t.name.clone(), dtype: format!("amaf:{}", t.encoding()), shape: t.shape.clone(), stored_bytes: t.stored_bytes() })
                .collect();
            return Ok(Model {
                name,
                format: Format::Amaf,
                tensors,
                maps: Vec::new(),
                ranges: Vec::new(),
                amaf: Some(file),
                tied: None,
                duplicate_embeddings: None,
                allocation: AllocationPolicy::Separate,
            });
        }

        let mut m = Model {
            name,
            format: Format::Safetensors,
            tensors: Vec::new(),
            maps: Vec::new(),
            ranges: Vec::new(),
            amaf: None,
            tied: None,
            duplicate_embeddings: None,
            allocation: AllocationPolicy::Separate,
        };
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
