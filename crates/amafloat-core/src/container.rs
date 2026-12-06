//! `.amaf` container, format version 1.
//!
//! ```text
//! "AMAF" | version u32 | zero pad to 64
//! sections, each 64-byte aligned
//! manifest JSON
//! footer: manifest_offset u64 | manifest_len u64 | "AMAFTAIL"
//! ```
//!
//! The manifest is written last so compression streams to disk. It keeps the
//! source safetensors header verbatim: decompression rebuilds the original
//! file byte for byte.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::codec::{self, Bf16View};
use crate::safetensors::SafeTensorsFile;

pub const MAGIC: &[u8; 4] = b"AMAF";
pub const TAIL: &[u8; 8] = b"AMAFTAIL";
pub const VERSION: u32 = 1;
const ALIGN: u64 = 64;

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct Section {
    pub offset: u64,
    pub len: u64,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum Payload {
    Raw { data: Section },
    /// Codec v1, see [`crate::codec`].
    Bf16HiHuff { n: u64, block_size: u32, lengths: Vec<u8>, offsets: Section, stream: Section, lo: Section },
}

#[derive(Serialize, Deserialize, Debug)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Byte range in the source safetensors data section.
    pub src_start: u64,
    pub src_end: u64,
    #[serde(flatten)]
    pub payload: Payload,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Manifest {
    pub format_version: u32,
    pub source_header: String,
    pub source_data_len: u64,
    pub tensors: Vec<TensorEntry>,
}

struct Out {
    w: BufWriter<File>,
    pos: u64,
}

impl Out {
    fn write(&mut self, b: &[u8]) -> Result<()> {
        self.w.write_all(b)?;
        self.pos += b.len() as u64;
        Ok(())
    }
    fn align(&mut self) -> Result<()> {
        let pad = self.pos.next_multiple_of(ALIGN) - self.pos;
        self.write(&vec![0u8; pad as usize])
    }
    fn section(&mut self, b: &[u8]) -> Result<Section> {
        self.align()?;
        let s = Section { offset: self.pos, len: b.len() as u64 };
        self.write(b)?;
        Ok(s)
    }
}

pub struct CompressReport {
    pub src_bytes: u64,
    pub out_bytes: u64,
    pub bf16_src_bytes: u64,
    pub bf16_out_bytes: u64,
}

pub fn compress(src: &SafeTensorsFile, dst: &Path, block_size: u32) -> Result<CompressReport> {
    let file = File::create(dst).with_context(|| format!("create {}", dst.display()))?;
    let mut out = Out { w: BufWriter::with_capacity(8 << 20, file), pos: 0 };
    out.write(MAGIC)?;
    out.write(&VERSION.to_le_bytes())?;
    out.align()?;

    let (mut bf16_src, mut bf16_out) = (0u64, 0u64);
    let mut tensors = Vec::with_capacity(src.tensors.len());
    for t in &src.tensors {
        let data = src.data(t);
        let payload = if t.dtype == "BF16" && !data.is_empty() {
            let enc = codec::encode_bf16(data, block_size)?;
            let start = out.pos;
            let offsets = out.section(bytemuck::cast_slice(&enc.offsets))?;
            let stream = out.section(bytemuck::cast_slice(&enc.stream))?;
            let lo = out.section(&enc.lo)?;
            bf16_src += data.len() as u64;
            bf16_out += out.pos - start;
            Payload::Bf16HiHuff {
                n: enc.n,
                block_size,
                lengths: enc.lengths.to_vec(),
                offsets,
                stream,
                lo,
            }
        } else {
            Payload::Raw { data: out.section(data)? }
        };
        tensors.push(TensorEntry {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            src_start: t.start,
            src_end: t.end,
            payload,
        });
    }

    let manifest = Manifest {
        format_version: VERSION,
        source_header: src.header.clone(),
        source_data_len: src.data_len(),
        tensors,
    };
    let json = serde_json::to_vec(&manifest)?;
    out.align()?;
    let moff = out.pos;
    out.write(&json)?;
    out.write(&moff.to_le_bytes())?;
    out.write(&(json.len() as u64).to_le_bytes())?;
    out.write(TAIL)?;
    out.w.flush()?;
    Ok(CompressReport {
        src_bytes: src.file_len(),
        out_bytes: out.pos,
        bf16_src_bytes: bf16_src,
        bf16_out_bytes: bf16_out,
    })
}

pub struct AmafFile {
    mmap: Mmap,
    pub manifest: Manifest,
}

impl AmafFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: read-only map; we assume the file is not modified while open.
        let mmap = unsafe { Mmap::map(&file)? };
        let len = mmap.len();
        ensure!(len >= 64 + 24 && &mmap[..4] == MAGIC, "not an .amaf file");
        let ver = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        ensure!(ver == VERSION, "unsupported .amaf version {ver}");
        ensure!(&mmap[len - 8..] == TAIL, "missing .amaf footer (truncated file?)");
        let moff = u64::from_le_bytes(mmap[len - 24..len - 16].try_into().unwrap()) as usize;
        let mlen = u64::from_le_bytes(mmap[len - 16..len - 8].try_into().unwrap()) as usize;
        ensure!(moff.checked_add(mlen).is_some_and(|e| e <= len - 24), "bad manifest range");
        let manifest: Manifest =
            serde_json::from_slice(&mmap[moff..moff + mlen]).context("parse manifest")?;
        Ok(Self { mmap, manifest })
    }

    fn bytes(&self, s: Section) -> Result<&[u8]> {
        let end = s.offset.checked_add(s.len).context("section overflow")?;
        ensure!(end <= self.mmap.len() as u64, "section out of range");
        Ok(&self.mmap[s.offset as usize..end as usize])
    }

    fn words(&self, s: Section) -> Result<&[u32]> {
        bytemuck::try_cast_slice(self.bytes(s)?).map_err(|e| anyhow::anyhow!("misaligned section: {e}"))
    }

    /// Decode one tensor into `out` (its original bytes).
    pub fn decode_tensor(&self, t: &TensorEntry, out: &mut [u8]) -> Result<()> {
        ensure!(out.len() as u64 == t.src_end - t.src_start, "output size mismatch for {}", t.name);
        match &t.payload {
            Payload::Raw { data } => out.copy_from_slice(self.bytes(*data)?),
            Payload::Bf16HiHuff { n, block_size, lengths, offsets, stream, lo } => {
                let lengths: &[u8; 256] =
                    lengths.as_slice().try_into().context("codebook must have 256 lengths")?;
                let v = Bf16View {
                    n: *n,
                    block_size: *block_size,
                    lengths,
                    offsets: self.words(*offsets)?,
                    stream: self.words(*stream)?,
                    lo: self.bytes(*lo)?,
                };
                codec::decode_bf16(&v, out)?;
            }
        }
        Ok(())
    }

    /// Rebuild the source `.safetensors` file.
    pub fn decompress_to(&self, dst: &Path) -> Result<u64> {
        let file = File::create(dst).with_context(|| format!("create {}", dst.display()))?;
        let mut w = BufWriter::with_capacity(8 << 20, file);
        let h = self.manifest.source_header.as_bytes();
        w.write_all(&(h.len() as u64).to_le_bytes())?;
        w.write_all(h)?;
        let mut pos = 0;
        let mut buf = Vec::new();
        for t in &self.manifest.tensors {
            if t.src_start != pos {
                bail!("manifest tensors do not tile the data section at {}", t.name);
            }
            buf.resize((t.src_end - t.src_start) as usize, 0);
            self.decode_tensor(t, &mut buf)?;
            w.write_all(&buf)?;
            pos = t.src_end;
        }
        ensure!(pos == self.manifest.source_data_len, "manifest does not cover the data section");
        w.flush()?;
        Ok(8 + h.len() as u64 + pos)
    }

    /// Compare against the source file without writing anything.
    /// Returns the number of tensors checked.
    pub fn verify_against(&self, src: &SafeTensorsFile) -> Result<usize> {
        ensure!(self.manifest.source_header == src.header, "header differs");
        ensure!(self.manifest.tensors.len() == src.tensors.len(), "tensor count differs");
        self.manifest.tensors.par_iter().zip(&src.tensors).try_for_each(|(t, s)| {
            ensure!(t.name == s.name && t.src_start == s.start, "tensor order differs at {}", t.name);
            let mut buf = vec![0u8; (t.src_end - t.src_start) as usize];
            self.decode_tensor(t, &mut buf)?;
            if buf != src.data(s) {
                let i = buf.iter().zip(src.data(s)).position(|(a, b)| a != b).unwrap_or(0);
                bail!("tensor {} differs at byte {i}", t.name);
            }
            Ok(())
        })?;
        Ok(self.manifest.tensors.len())
    }
}
