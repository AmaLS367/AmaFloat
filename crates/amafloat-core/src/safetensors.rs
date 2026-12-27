//! Minimal memory-mapped `.safetensors` reader that keeps the header bytes
//! verbatim, so a decompressed file can be byte-identical to the original.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use serde_json::Value;

pub struct StTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Byte range within the data section.
    pub start: u64,
    pub end: u64,
}

pub struct SafeTensorsFile {
    mmap: Mmap,
    /// Header JSON exactly as stored, including any trailing padding.
    pub header: String,
    pub data_start: usize,
    /// Sorted by `start`; they tile the data section without gaps.
    pub tensors: Vec<StTensor>,
}

impl SafeTensorsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: read-only map; we assume the file is not modified while open.
        let mmap = unsafe { Mmap::map(&file)? };
        ensure!(mmap.len() >= 8, "file too small for safetensors");
        let hlen = u64::from_le_bytes(mmap[..8].try_into().unwrap());
        ensure!(hlen <= mmap.len() as u64 - 8, "header length out of range: not a .safetensors file?");
        let hlen = hlen as usize;
        let header = std::str::from_utf8(&mmap[8..8 + hlen]).context("header is not UTF-8")?.to_owned();
        let json: Value = serde_json::from_str(&header).context("parse header JSON")?;
        let obj = json.as_object().context("header is not a JSON object")?;

        let mut tensors = Vec::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().context("missing dtype")?.to_owned();
            let shape = v["shape"].as_array().context("missing shape")?.iter().map(|x| x.as_u64().context("bad shape")).collect::<Result<_>>()?;
            let off = v["data_offsets"].as_array().context("missing data_offsets")?;
            ensure!(off.len() == 2, "bad data_offsets for {name}");
            let (start, end) = (off[0].as_u64().unwrap_or(u64::MAX), off[1].as_u64().unwrap_or(0));
            ensure!(start <= end, "bad data_offsets for {name}");
            tensors.push(StTensor { name: name.clone(), dtype, shape, start, end });
        }
        // Empty tensors at an offset must precede a nonempty tensor starting there,
        // regardless of the order of the header entries.
        tensors.sort_by_key(|t| (t.start, t.end));

        let data_start = 8 + hlen;
        let data_len = (mmap.len() - data_start) as u64;
        let mut pos = 0;
        for t in &tensors {
            if t.start != pos {
                bail!("gap or overlap before tensor {} (unsupported)", t.name);
            }
            pos = t.end;
        }
        ensure!(pos == data_len, "data section has {} trailing bytes (unsupported)", data_len - pos);
        Ok(Self { mmap, header, data_start, tensors })
    }

    pub fn data(&self, t: &StTensor) -> &[u8] {
        &self.mmap[self.data_start + t.start as usize..self.data_start + t.end as usize]
    }

    pub fn data_len(&self) -> u64 {
        (self.mmap.len() - self.data_start) as u64
    }

    pub fn file_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }
}

/// `path` itself if it is a file, else every `*.safetensors` inside it, sorted.
pub fn find_files(path: &Path) -> Result<Vec<std::path::PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut v: Vec<_> = std::fs::read_dir(path)
        .with_context(|| format!("read dir {}", path.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    v.sort();
    ensure!(!v.is_empty(), "no .safetensors files in {}", path.display());
    Ok(v)
}
