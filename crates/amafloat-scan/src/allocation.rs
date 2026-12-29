//! Runtime placement contract, resolved separately from model file contents.

use std::path::Path;

use anyhow::{Context, Result};

/// Runtime allocation is a caller/configuration decision, independent of stored bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AllocationPolicy {
    /// Count each tensor separately; the conservative choice without runtime metadata.
    #[default]
    Separate,
    /// The runtime uses the token embedding for its output head.
    TiedEmbeddings,
}

impl AllocationPolicy {
    /// Resolve effective model metadata alongside a model. Missing config.json counts tensors separately.
    pub fn from_path(path: &Path) -> Result<Self> {
        let dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
        let path = dir.join("config.json");
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::Separate),
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        };
        let v: serde_json::Value = serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        Ok(if amafloat_core::model_config::tied_embeddings(&v) { Self::TiedEmbeddings } else { Self::Separate })
    }
}
