//! An `.amaf` model on disk.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use amafloat_core::container::{AmafFile, TensorEntry};
use anyhow::{Context, Result, ensure};

use crate::space::{Info, Space};

pub struct Shard {
    pub path: PathBuf,
    pub file: AmafFile,
}

pub struct Model {
    /// The directory or the file it was opened from.
    pub path: PathBuf,
    pub shards: Vec<Shard>,
    pub space: Space,
    index: BTreeMap<String, (usize, usize)>,
}

impl Model {
    /// A directory of `.amaf` shards, or one file.
    pub fn open(path: &Path) -> Result<Self> {
        let paths = if path.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(path)?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "amaf")).collect();
            v.sort();
            ensure!(!v.is_empty(), "no .amaf files in {}", path.display());
            v
        } else {
            vec![path.to_path_buf()]
        };
        let mut shards = Vec::new();
        for p in paths {
            let file = AmafFile::open(&p)?;
            ensure!(!file.needs_base(), "{}: stored against a base model (compress --base); decompress and compress it whole first", p.display());
            shards.push(Shard { path: p, file });
        }
        let mut index = BTreeMap::new();
        for (s, shard) in shards.iter().enumerate() {
            for (i, t) in shard.file.manifest.tensors.iter().enumerate() {
                let old = index.insert(t.name.clone(), (s, i));
                ensure!(old.is_none(), "{} is in several files of {}", t.name, path.display());
            }
        }
        let infos = shards.iter().flat_map(|s| &s.file.manifest.tensors);
        let space = Space::new(infos.map(|t| (t.name.clone(), Info { dtype: t.dtype.clone(), shape: t.shape.clone() })));
        Ok(Self { path: path.into(), shards, space, index })
    }

    pub fn entry(&self, name: &str) -> Option<(&Shard, &TensorEntry)> {
        let &(s, i) = self.index.get(name)?;
        Some((&self.shards[s], &self.shards[s].file.manifest.tensors[i]))
    }

    /// A tensor's original bytes.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let (s, t) = self.entry(name).with_context(|| format!("no tensor {name}"))?;
        let mut v = vec![0u8; t.src_len() as usize];
        s.file.decode_tensor(t, &mut v)?;
        Ok(v)
    }
}
