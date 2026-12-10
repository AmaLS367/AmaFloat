//! `.amaf` container, format versions 1 to 3 (written: 3).
//!
//! ```text
//! "AMAF" | version u32 | zero pad to 64
//! sections, each 64-byte aligned
//! manifest JSON
//! footer v1/v2: manifest_offset u64 | manifest_len u64 | "AMAFTAIL"
//! footer v3:    manifest_offset u64 | manifest_len u64 | manifest_crc32 u32 | 0 u32 | "AMAFTAIL"
//! ```
//!
//! The manifest is written last so compression streams to disk. It keeps the
//! source safetensors header verbatim: decompression rebuilds the original
//! file byte for byte. From v3 every tensor carries the CRC-32 of its original
//! bytes, checked on every decode, and the manifest its own CRC-32 in the footer.
//!
//! [`AmafFile::open`] validates the whole manifest (tensor tiling, payload sizes,
//! section ranges) before anything is decoded, so a damaged file fails with an
//! error instead of a panic or a huge allocation.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::codec::{self, Bf16View};
use crate::safetensors::SafeTensorsFile;
use crate::varbit::{self, EncodedPlane, PlaneSpec, PlaneView, VarBitView};

pub const MAGIC: &[u8; 4] = b"AMAF";
pub const TAIL: &[u8; 8] = b"AMAFTAIL";
pub const VERSION: u32 = 3;
/// Oldest format version this build reads.
pub const MIN_VERSION: u32 = 1;
const ALIGN: u64 = 64;

fn footer_len(version: u32) -> usize {
    if version >= 3 { 32 } else { 24 }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct Section {
    pub offset: u64,
    pub len: u64,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PlanePayload {
    Constant {
        bit_offset: u8,
        bit_width: u8,
        value: u8,
    },
    Raw {
        bit_offset: u8,
        bit_width: u8,
        data: Section,
    },
    Huffman {
        bit_offset: u8,
        bit_width: u8,
        lengths: Vec<u8>,
        offsets: Section,
        stream: Section,
    },
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum Payload {
    Raw { data: Section },
    /// Codec v1 (BF16), see [`crate::codec`].
    Bf16HiHuff { n: u64, block_size: u32, lengths: Vec<u8>, offsets: Section, stream: Section, lo: Section },
    /// Generalized arbitrary bit-width codec (1..=64 bits), see [`crate::varbit`].
    VarBit { n: u64, bit_width: u8, block_size: u32, planes: Vec<PlanePayload> },
}

#[derive(Serialize, Deserialize, Debug)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Byte range in the source safetensors data section.
    pub src_start: u64,
    pub src_end: u64,
    /// CRC-32 (IEEE) of the original bytes; absent in files before v3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crc32: Option<u32>,
    #[serde(flatten)]
    pub payload: Payload,
}

impl TensorEntry {
    /// Size of the original tensor in bytes.
    pub fn src_len(&self) -> u64 {
        self.src_end.saturating_sub(self.src_start)
    }

    /// Bytes its sections take in the file (alignment padding excluded).
    pub fn stored_bytes(&self) -> u64 {
        self.sections().iter().map(|s| s.len).sum()
    }

    pub fn encoding(&self) -> &'static str {
        match self.payload {
            Payload::Raw { .. } => "raw",
            Payload::Bf16HiHuff { .. } => "bf16_hi_huff",
            Payload::VarBit { .. } => "var_bit",
        }
    }

    fn sections(&self) -> Vec<Section> {
        match &self.payload {
            Payload::Raw { data } => vec![*data],
            Payload::Bf16HiHuff { offsets, stream, lo, .. } => vec![*offsets, *stream, *lo],
            Payload::VarBit { planes, .. } => planes
                .iter()
                .flat_map(|p| match p {
                    PlanePayload::Constant { .. } => vec![],
                    PlanePayload::Raw { data, .. } => vec![*data],
                    PlanePayload::Huffman { offsets, stream, .. } => vec![*offsets, *stream],
                })
                .collect(),
        }
    }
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
    pub compressed_src_bytes: u64,
    pub compressed_out_bytes: u64,
    /// Per-dtype `(src_bytes, out_bytes)` across all tensors.
    pub by_dtype: BTreeMap<String, (u64, u64)>,
}

pub fn compress(src: &SafeTensorsFile, dst: &Path, block_size: u32) -> Result<CompressReport> {
    let file = File::create(dst).with_context(|| format!("create {}", dst.display()))?;
    let mut out = Out { w: BufWriter::with_capacity(8 << 20, file), pos: 0 };
    out.write(MAGIC)?;
    out.write(&VERSION.to_le_bytes())?;
    out.align()?;

    let (mut bf16_src, mut bf16_out) = (0u64, 0u64);
    let (mut comp_src, mut comp_out) = (0u64, 0u64);
    let mut by_dtype: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut tensors = Vec::with_capacity(src.tensors.len());
    for t in &src.tensors {
        let data = src.data(t);
        let start = out.pos;
        let mut was_compressed = false;
        let payload = if t.dtype == "BF16" && !data.is_empty() {
            let enc = codec::encode_bf16(data, block_size)?;
            if enc.encoded_bytes() < data.len() as u64 {
                let offsets = out.section(bytemuck::cast_slice(&enc.offsets))?;
                let stream = out.section(bytemuck::cast_slice(&enc.stream))?;
                let lo = out.section(&enc.lo)?;
                was_compressed = true;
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
            }
        } else if let Some(bw) = varbit::dtype_bit_width(&t.dtype).filter(|_| !data.is_empty()) {
            let enc = varbit::encode_bytes(data, bw, block_size)?;
            if enc.encoded_bytes() < data.len() as u64 {
                let mut planes = Vec::with_capacity(enc.planes.len());
                for p in &enc.planes {
                    let pp = match p {
                        EncodedPlane::Constant { spec, value } => PlanePayload::Constant {
                            bit_offset: spec.bit_offset,
                            bit_width: spec.bit_width,
                            value: *value,
                        },
                        EncodedPlane::Raw { spec, data } => PlanePayload::Raw {
                            bit_offset: spec.bit_offset,
                            bit_width: spec.bit_width,
                            data: out.section(data)?,
                        },
                        EncodedPlane::Huffman { spec, lengths, offsets, stream } => {
                            PlanePayload::Huffman {
                                bit_offset: spec.bit_offset,
                                bit_width: spec.bit_width,
                                lengths: lengths.to_vec(),
                                offsets: out.section(bytemuck::cast_slice(offsets))?,
                                stream: out.section(bytemuck::cast_slice(stream))?,
                            }
                        }
                    };
                    planes.push(pp);
                }
                was_compressed = true;
                Payload::VarBit { n: enc.n, bit_width: enc.bit_width, block_size, planes }
            } else {
                Payload::Raw { data: out.section(data)? }
            }
        } else {
            Payload::Raw { data: out.section(data)? }
        };
        let written = out.pos - start;
        let entry = by_dtype.entry(t.dtype.clone()).or_default();
        entry.0 += data.len() as u64;
        entry.1 += written;
        if t.dtype == "BF16" {
            bf16_src += data.len() as u64;
            bf16_out += written;
        }
        if was_compressed {
            comp_src += data.len() as u64;
            comp_out += written;
        }
        tensors.push(TensorEntry {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            src_start: t.start,
            src_end: t.end,
            crc32: Some(crc32fast::hash(data)),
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
    out.write(&crc32fast::hash(&json).to_le_bytes())?;
    out.write(&0u32.to_le_bytes())?;
    out.write(TAIL)?;
    out.w.flush()?;
    Ok(CompressReport {
        src_bytes: src.file_len(),
        out_bytes: out.pos,
        bf16_src_bytes: bf16_src,
        bf16_out_bytes: bf16_out,
        compressed_src_bytes: comp_src,
        compressed_out_bytes: comp_out,
        by_dtype,
    })
}

pub struct AmafFile {
    mmap: Mmap,
    pub manifest: Manifest,
}

/// Result of [`AmafFile::check`].
pub struct CheckReport {
    pub tensors: usize,
    /// Tensors whose CRC-32 was checked (all of them from format v3 on).
    pub checksummed: usize,
    pub bytes: u64,
}

impl AmafFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: read-only map; we assume the file is not modified while open.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(mmap).with_context(|| format!("{}", path.display()))
    }

    /// An in-memory copy of a file's bytes (tests, data from the network).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure!(!bytes.is_empty(), "not an .amaf file (empty)");
        let mut m = memmap2::MmapMut::map_anon(bytes.len())?;
        m.copy_from_slice(bytes);
        Self::from_mmap(m.make_read_only()?)
    }

    fn from_mmap(mmap: Mmap) -> Result<Self> {
        let manifest = parse(&mmap)?;
        let f = Self { mmap, manifest };
        f.validate()?;
        Ok(f)
    }

    /// Format version the file was written with.
    pub fn version(&self) -> u32 {
        self.manifest.format_version
    }

    /// Size of the file in bytes.
    pub fn file_len(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// Structural checks that need no decoding.
    fn validate(&self) -> Result<()> {
        let m = &self.manifest;
        let mut pos = 0u64;
        for t in &m.tensors {
            let name = &t.name;
            ensure!(t.src_start <= t.src_end, "tensor {name}: bad source range");
            ensure!(t.src_start == pos, "tensor {name}: tensors do not tile the data section");
            pos = t.src_end;
            ensure!(pos <= m.source_data_len, "tensor {name}: past the end of the data section");
            for s in t.sections() {
                self.bytes(s).with_context(|| format!("tensor {name}"))?;
            }
            let size = t.src_len();
            match &t.payload {
                Payload::Raw { data } => ensure!(data.len == size, "tensor {name}: raw size mismatch"),
                Payload::Bf16HiHuff { n, block_size, lengths, offsets, stream, lo } => {
                    ensure!(n.checked_mul(2) == Some(size), "tensor {name}: element count mismatch");
                    ensure!(*block_size > 0, "tensor {name}: block_size is 0");
                    ensure!(lengths.len() == 256, "tensor {name}: codebook must have 256 lengths");
                    let nb = n.div_ceil(*block_size as u64);
                    ensure!(offsets.len == (nb + 1) * 4, "tensor {name}: offset table size mismatch");
                    ensure!(stream.len % 4 == 0, "tensor {name}: stream is not whole words");
                    ensure!(lo.len == *n, "tensor {name}: low-byte plane size mismatch");
                }
                Payload::VarBit { n, bit_width, block_size, .. } => {
                    ensure!((1..=64).contains(bit_width), "tensor {name}: bit_width {bit_width} out of 1..=64");
                    ensure!(*block_size > 0, "tensor {name}: block_size is 0");
                    let packed = (*n as u128 * *bit_width as u128).div_ceil(8);
                    ensure!(packed == size as u128, "tensor {name}: element count mismatch");
                }
            }
        }
        ensure!(pos == m.source_data_len, "tensors do not cover the data section");
        let h = &m.source_header;
        ensure!(
            serde_json::from_str::<serde_json::Value>(h).is_ok_and(|v| v.is_object()),
            "stored safetensors header is not a JSON object"
        );
        Ok(())
    }

    /// Decode every tensor and check its CRC-32 (v3 files), without the source file.
    pub fn check(&self) -> Result<CheckReport> {
        self.manifest.tensors.par_iter().try_for_each(|t| {
            let mut buf = vec![0u8; t.src_len() as usize];
            self.decode_tensor(t, &mut buf)
        })?;
        let checksummed = self.manifest.tensors.iter().filter(|t| t.crc32.is_some()).count();
        Ok(CheckReport {
            tensors: self.manifest.tensors.len(),
            checksummed,
            bytes: self.manifest.source_data_len,
        })
    }

    fn bytes(&self, s: Section) -> Result<&[u8]> {
        let end = s.offset.checked_add(s.len).context("section overflow")?;
        ensure!(end <= self.mmap.len() as u64, "section out of range");
        Ok(&self.mmap[s.offset as usize..end as usize])
    }

    fn words(&self, s: Section) -> Result<&[u32]> {
        bytemuck::try_cast_slice(self.bytes(s)?).map_err(|e| anyhow::anyhow!("misaligned section: {e}"))
    }

    /// A BF16 tensor's coded planes, for random access (`codec::decode_bf16_range`);
    /// `None` if it is not stored with the BF16 codec.
    pub fn bf16_view<'a>(&'a self, t: &'a TensorEntry) -> Result<Option<Bf16View<'a>>> {
        let Payload::Bf16HiHuff { n, block_size, lengths, offsets, stream, lo } = &t.payload else {
            return Ok(None);
        };
        let lengths: &[u8; 256] = lengths.as_slice().try_into().context("codebook must have 256 lengths")?;
        Ok(Some(Bf16View {
            n: *n,
            block_size: *block_size,
            lengths,
            offsets: self.words(*offsets)?,
            stream: self.words(*stream)?,
            lo: self.bytes(*lo)?,
        }))
    }

    /// Decode one tensor into `out` (its original bytes); checks its CRC-32 when the
    /// file has one.
    pub fn decode_tensor(&self, t: &TensorEntry, out: &mut [u8]) -> Result<()> {
        ensure!(out.len() as u64 == t.src_len(), "output size mismatch for {}", t.name);
        self.decode_payload(t, out).with_context(|| format!("tensor {}", t.name))?;
        if let Some(want) = t.crc32 {
            let got = crc32fast::hash(out);
            ensure!(got == want, "tensor {}: checksum mismatch (file is corrupt)", t.name);
        }
        Ok(())
    }

    fn decode_payload(&self, t: &TensorEntry, out: &mut [u8]) -> Result<()> {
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
            Payload::VarBit { n, bit_width, block_size, planes } => {
                let mut views = Vec::with_capacity(planes.len());
                for p in planes {
                    let pv = match p {
                        PlanePayload::Constant { bit_offset, bit_width, value } => {
                            PlaneView::Constant {
                                spec: PlaneSpec { bit_offset: *bit_offset, bit_width: *bit_width },
                                value: *value,
                            }
                        }
                        PlanePayload::Raw { bit_offset, bit_width, data } => PlaneView::Raw {
                            spec: PlaneSpec { bit_offset: *bit_offset, bit_width: *bit_width },
                            data: self.bytes(*data)?,
                        },
                        PlanePayload::Huffman {
                            bit_offset,
                            bit_width,
                            lengths,
                            offsets,
                            stream,
                        } => {
                            let lengths: &[u8; 256] = lengths
                                .as_slice()
                                .try_into()
                                .context("codebook must have 256 lengths")?;
                            PlaneView::Huffman {
                                spec: PlaneSpec { bit_offset: *bit_offset, bit_width: *bit_width },
                                lengths,
                                offsets: self.words(*offsets)?,
                                stream: self.words(*stream)?,
                            }
                        }
                    };
                    views.push(pv);
                }
                let v = VarBitView {
                    n: *n,
                    bit_width: *bit_width,
                    block_size: *block_size,
                    planes: views,
                };
                varbit::decode_packed(&v, out)?;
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
            buf.resize(t.src_len() as usize, 0);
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
            let mut buf = vec![0u8; t.src_len() as usize];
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

/// Header, footer and manifest of a mapped file.
fn parse(m: &[u8]) -> Result<Manifest> {
    let len = m.len();
    ensure!(len >= 8 && &m[..4] == MAGIC, "not an .amaf file (bad magic)");
    let ver = u32::from_le_bytes(m[4..8].try_into().unwrap());
    if ver > VERSION {
        bail!("format v{ver} was written by a newer amafloat; this build reads v{MIN_VERSION} to v{VERSION}");
    }
    ensure!(ver >= MIN_VERSION, "bad format version {ver} (corrupt header)");
    let foot = footer_len(ver);
    ensure!(len >= 64 + foot, "file too short ({len} bytes): truncated?");
    ensure!(&m[len - 8..] == TAIL, "missing .amaf footer: truncated or incomplete file");
    let f = &m[len - foot..];
    let moff = u64::from_le_bytes(f[..8].try_into().unwrap());
    let mlen = u64::from_le_bytes(f[8..16].try_into().unwrap());
    ensure!(
        moff >= 64 && moff.checked_add(mlen).is_some_and(|e| e <= (len - foot) as u64),
        "manifest range out of bounds (corrupt footer)"
    );
    let json = &m[moff as usize..(moff + mlen) as usize];
    if ver >= 3 {
        let want = u32::from_le_bytes(f[16..20].try_into().unwrap());
        ensure!(crc32fast::hash(json) == want, "manifest checksum mismatch (file is corrupt)");
    }
    let manifest: Manifest = serde_json::from_slice(json).context("parse manifest")?;
    ensure!(
        manifest.format_version == ver,
        "manifest says format v{}, header says v{ver}",
        manifest.format_version
    );
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::DEFAULT_BLOCK_SIZE;

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[u64], &[u8])]) {
        let mut header_map = serde_json::Map::new();
        let mut offset = 0u64;
        for &(name, dtype, shape, bytes) in tensors {
            let end = offset + bytes.len() as u64;
            header_map.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        for &(_, _, _, bytes) in tensors {
            f.write_all(bytes).unwrap();
        }
    }

    #[test]
    fn roundtrip_multi_dtype_container() {
        let n = 8192usize;
        let mut x = 987654321u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let gs: Vec<f64> = (0..n)
            .map(|_| {
                let (u1, u2) = (next().max(1e-300), next());
                (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * 0.02
            })
            .collect();

        let i8_data: Vec<u8> = gs
            .iter()
            .map(|&g| (g * 500.0).clamp(-127.0, 127.0).round() as i8 as u8)
            .collect();
        let bf16_data: Vec<u8> = gs
            .iter()
            .flat_map(|&g| (((g as f32).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let f32_data: Vec<u8> = gs.iter().flat_map(|&g| (g as f32).to_le_bytes()).collect();
        let i32_data: Vec<u8> = gs
            .iter()
            .flat_map(|&g| ((g * 1000.0).round() as i32).to_le_bytes())
            .collect();
        let f64_data: Vec<u8> = gs.iter().flat_map(|&g| g.to_le_bytes()).collect();

        let dir = std::env::temp_dir().join(format!("amaf_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("multi.safetensors");
        let amaf_path = dir.join("multi.amaf");
        let dst_path = dir.join("rebuilt.safetensors");

        let shape = [n as u64];
        write_test_safetensors(
            &src_path,
            &[
                ("w_i8", "I8", &shape, &i8_data),
                ("w_bf16", "BF16", &shape, &bf16_data),
                ("w_f32", "F32", &shape, &f32_data),
                ("w_i32", "I32", &shape, &i32_data),
                ("w_f64", "F64", &shape, &f64_data),
            ],
        );

        let st = SafeTensorsFile::open(&src_path).unwrap();
        let report = compress(&st, &amaf_path, DEFAULT_BLOCK_SIZE).unwrap();
        assert!(report.out_bytes < report.src_bytes, "expected compression");
        assert!(report.by_dtype["I8"].1 < report.by_dtype["I8"].0);
        assert!(report.by_dtype["BF16"].1 < report.by_dtype["BF16"].0);
        assert!(report.by_dtype["F32"].1 < report.by_dtype["F32"].0);
        assert!(report.by_dtype["I32"].1 < report.by_dtype["I32"].0);
        assert!(report.by_dtype["F64"].1 < report.by_dtype["F64"].0);

        let amaf = AmafFile::open(&amaf_path).unwrap();
        assert_eq!(amaf.verify_against(&st).unwrap(), 5);
        amaf.decompress_to(&dst_path).unwrap();
        assert_eq!(std::fs::read(&src_path).unwrap(), std::fs::read(&dst_path).unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
