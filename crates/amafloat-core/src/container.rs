//! `.amaf` container, format versions 1 to 6 (written: 3; 4 when a tensor uses the
//! `row_int` encoding; 5 for a delta against a base model; 6 when
//! one uses `tile_book`), so a file stays readable by the oldest build that can decode it.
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

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::codec::{self, Bf16View};
use crate::delta;
use crate::rowint::{self, Codebook, Layout};
use crate::safetensors::{SafeTensorsFile, StTensor};
use crate::tilebook::{self, TileBookView, Tiling};
use crate::varbit::{self, EncodedPlane, EncodedVarBit, PlaneSpec, PlaneView, VarBitView};

pub const MAGIC: &[u8; 4] = b"AMAF";
pub const TAIL: &[u8; 8] = b"AMAFTAIL";
/// Newest format version this build reads and writes.
pub const VERSION: u32 = 6;
/// Version written when a tensor needs `tile_book`.
const TILEBOOK_VERSION: u32 = 6;
/// Version written for a delta against a base model.
const DELTA_VERSION: u32 = 5;
/// Version written when a tensor needs `row_int` or `f32_wide`.
const ROWINT_VERSION: u32 = 4;
/// Version written when no tensor needs a v4 encoding.
const BASE_VERSION: u32 = 3;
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

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PlanePayload {
    Constant { bit_offset: u8, bit_width: u8, value: u8 },
    Raw { bit_offset: u8, bit_width: u8, data: Section },
    Huffman { bit_offset: u8, bit_width: u8, lengths: Vec<u8>, offsets: Section, stream: Section },
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "encoding", rename_all = "snake_case")]
pub enum Payload {
    Raw {
        data: Section,
    },
    /// Codec v1 (BF16), see [`crate::codec`].
    Bf16HiHuff {
        n: u64,
        block_size: u32,
        lengths: Vec<u8>,
        offsets: Section,
        stream: Section,
        lo: Section,
    },
    /// Generalized arbitrary bit-width codec (1..=64 bits), see [`crate::varbit`].
    VarBit {
        n: u64,
        bit_width: u8,
        block_size: u32,
        planes: Vec<PlanePayload>,
    },
    /// Integer codes times a shared `f32` scale per row, column or group, see
    /// [`crate::rowint`] (format v4).
    RowInt {
        n: u64,
        layout: Layout,
        /// What the codes stand for (integers when absent).
        #[serde(default, skip_serializing_if = "Codebook::is_int")]
        codebook: Codebook,
        /// Tile height of [`Layout::Tile`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tile_h: Option<u64>,
        rows: u64,
        cols: u64,
        unit_len: u64,
        code_min: i32,
        /// Symbol standing for `-0.0`, when the tensor has any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        neg_zero: Option<u8>,
        /// Per-unit code offsets (`i16`), when one byte cannot span every unit's codes.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        offsets: Option<Section>,
        block_size: u32,
        codes: Vec<PlanePayload>,
        scales: Section,
        exc_idx: Section,
        exc_val: Section,
    },
    /// An F32 tensor whose values are (nearly all) BF16 values: the high halves are coded
    /// as a BF16 tensor by `inner`, the few non-zero low halves are exceptions (format v4).
    F32Wide {
        n: u64,
        inner: Box<Payload>,
        exc_idx: Section,
        exc_lo: Section,
    },
    /// Quantized weights with a Huffman table per tile, see [`crate::tilebook`] (format v6).
    TileBook {
        rows: u64,
        row_bytes: u64,
        tile_rows: u32,
        lane_bits: u32,
        block_size: u32,
        /// Code lengths, 256 bytes per table.
        lengths: Section,
        /// Table of every tile, one byte each once decoded.
        ids: Box<Payload>,
        offsets: Section,
        stream: Section,
    },
    /// Equal to the base model's tensor of the same name.
    Same {
        base_crc32: u32,
    },
    /// A rank-1 edit of the base's `n x k` BF16 tensor (delta.rs). `gaps` and `vals`
    /// code the residual's two byte streams.
    Delta {
        base_crc32: u32,
        n: u64,
        k: u64,
        u: Section,
        v: Section,
        gaps_len: u64,
        gaps: Box<Payload>,
        vals_len: u64,
        vals: Box<Payload>,
        exc_idx: Section,
        exc_val: Section,
    },
}

/// An F32 tensor is coded as [`Payload::F32Wide`] only if at most this share of its low
/// halves are non-zero.
const F32_WIDE_MAX_EXCEPTIONS: f64 = 0.01;

/// [`Payload::TileBook`] is used only if it saves more than `1 / TILEBOOK_MIN_GAIN` over the
/// other codecs, so files stay readable by older builds unless the gain is real.
const TILEBOOK_MIN_GAIN: u64 = 400;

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

    /// Name of the encoding, e.g. `bf16_hi_huff`, `group_int`, `tile_e4m3`, `f32_wide+row_int`.
    pub fn encoding(&self) -> String {
        payload_encoding(&self.payload)
    }

    /// Whether two tensors are stored once: their entries name the same sections.
    pub fn shares_storage(&self, other: &TensorEntry) -> bool {
        let at = |t: &TensorEntry| t.sections().iter().map(|s| (s.offset, s.len)).collect::<Vec<_>>();
        at(self) == at(other)
    }

    fn sections(&self) -> Vec<Section> {
        payload_sections(&self.payload)
    }
}

/// One tensor of the base model a delta refers to.
pub struct BaseTensor<'a> {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data: Cow<'a, [u8]>,
}

/// The model a delta `.amaf` is written against and decoded with.
pub trait BaseTensors: Sync {
    /// `None` if the model has no tensor of that name.
    fn tensor(&self, name: &str) -> Result<Option<BaseTensor<'_>>>;
}

impl BaseTensors for SafeTensorsFile {
    fn tensor(&self, name: &str) -> Result<Option<BaseTensor<'_>>> {
        let t = self.tensors.iter().find(|t| t.name == name);
        Ok(t.map(|t| BaseTensor { dtype: t.dtype.clone(), shape: t.shape.clone(), data: Cow::Borrowed(self.data(t)) }))
    }
}

impl BaseTensors for AmafFile {
    fn tensor(&self, name: &str) -> Result<Option<BaseTensor<'_>>> {
        let Some(t) = self.manifest.tensors.iter().find(|t| t.name == name) else { return Ok(None) };
        let mut data = vec![0u8; t.src_len() as usize];
        self.decode_tensor(t, &mut data).context("base model")?;
        Ok(Some(BaseTensor { dtype: t.dtype.clone(), shape: t.shape.clone(), data: Cow::Owned(data) }))
    }
}

fn payload_encoding(p: &Payload) -> String {
    match p {
        Payload::Same { .. } => "same".into(),
        Payload::Delta { .. } => "delta".into(),
        Payload::Raw { .. } => "raw".into(),
        Payload::Bf16HiHuff { .. } => "bf16_hi_huff".into(),
        Payload::VarBit { .. } => "var_bit".into(),
        Payload::TileBook { .. } => "tile_book".into(),
        Payload::RowInt { layout, codebook, .. } => {
            let l = match layout {
                Layout::Row => "row",
                Layout::Col => "col",
                Layout::Group => "group",
                Layout::Tile => "tile",
            };
            let c = match codebook {
                Codebook::Int => "int",
                Codebook::E4m3 => "e4m3",
                Codebook::E2m1 => "e2m1",
            };
            format!("{l}_{c}")
        }
        Payload::F32Wide { inner, .. } => format!("f32_wide+{}", payload_encoding(inner)),
    }
}

fn payload_sections(p: &Payload) -> Vec<Section> {
    {
        match p {
            Payload::Same { .. } => Vec::new(),
            Payload::Delta { u, v, gaps, vals, exc_idx, exc_val, .. } => {
                let mut s = vec![*u, *v, *exc_idx, *exc_val];
                s.extend(payload_sections(gaps));
                s.extend(payload_sections(vals));
                s
            }
            Payload::Raw { data } => vec![*data],
            Payload::Bf16HiHuff { offsets, stream, lo, .. } => vec![*offsets, *stream, *lo],
            Payload::VarBit { planes, .. } => plane_sections(planes),
            Payload::TileBook { lengths, ids, offsets, stream, .. } => {
                let mut v = payload_sections(ids);
                v.extend([*lengths, *offsets, *stream]);
                v
            }
            Payload::RowInt { codes, scales, exc_idx, exc_val, offsets, .. } => {
                let mut v = plane_sections(codes);
                v.extend([*scales, *exc_idx, *exc_val]);
                v.extend(*offsets);
                v
            }
            Payload::F32Wide { inner, exc_idx, exc_lo, .. } => {
                let mut v = payload_sections(inner);
                v.extend([*exc_idx, *exc_lo]);
                v
            }
        }
    }
}

/// Every section a payload names, to point it at another file.
fn payload_sections_mut(p: &mut Payload) -> Vec<&mut Section> {
    fn planes_mut(planes: &mut [PlanePayload]) -> impl Iterator<Item = &mut Section> {
        planes.iter_mut().flat_map(|p| match p {
            PlanePayload::Constant { .. } => vec![],
            PlanePayload::Raw { data, .. } => vec![data],
            PlanePayload::Huffman { offsets, stream, .. } => vec![offsets, stream],
        })
    }
    match p {
        Payload::Same { .. } => Vec::new(),
        Payload::Delta { u, v, gaps, vals, exc_idx, exc_val, .. } => {
            let mut s = vec![u, v, exc_idx, exc_val];
            s.extend(payload_sections_mut(gaps));
            s.extend(payload_sections_mut(vals));
            s
        }
        Payload::Raw { data } => vec![data],
        Payload::Bf16HiHuff { offsets, stream, lo, .. } => vec![offsets, stream, lo],
        Payload::VarBit { planes, .. } => planes_mut(planes).collect(),
        Payload::TileBook { lengths, ids, offsets, stream, .. } => {
            let mut v = payload_sections_mut(ids);
            v.extend([lengths, offsets, stream]);
            v
        }
        Payload::RowInt { codes, scales, exc_idx, exc_val, offsets, .. } => {
            let mut v: Vec<_> = planes_mut(codes).collect();
            v.extend([scales, exc_idx, exc_val]);
            v.extend(offsets);
            v
        }
        Payload::F32Wide { inner, exc_idx, exc_lo, .. } => {
            let mut v = payload_sections_mut(inner);
            v.extend([exc_idx, exc_lo]);
            v
        }
    }
}

/// The oldest format version whose readers know this payload.
fn payload_version(p: &Payload) -> u32 {
    match p {
        Payload::Raw { .. } | Payload::Bf16HiHuff { .. } | Payload::VarBit { .. } => BASE_VERSION,
        Payload::RowInt { .. } | Payload::F32Wide { .. } => ROWINT_VERSION,
        Payload::Same { .. } | Payload::Delta { .. } => DELTA_VERSION,
        Payload::TileBook { .. } => TILEBOOK_VERSION,
    }
}

fn plane_sections(planes: &[PlanePayload]) -> Vec<Section> {
    planes
        .iter()
        .flat_map(|p| match p {
            PlanePayload::Constant { .. } => vec![],
            PlanePayload::Raw { data, .. } => vec![*data],
            PlanePayload::Huffman { offsets, stream, .. } => vec![*offsets, *stream],
        })
        .collect()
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
    /// A new container; its version is patched in by `finish`.
    fn create(dst: &Path) -> Result<Self> {
        let file = File::create(dst).with_context(|| format!("create {}", dst.display()))?;
        let mut out = Out { w: BufWriter::with_capacity(8 << 20, file), pos: 0 };
        out.write(MAGIC)?;
        out.write(&BASE_VERSION.to_le_bytes())?;
        out.align()?;
        Ok(out)
    }

    /// Write the manifest and the footer.
    fn finish(&mut self, manifest: &Manifest) -> Result<()> {
        let json = serde_json::to_vec(manifest)?;
        self.align()?;
        let moff = self.pos;
        self.write(&json)?;
        self.write(&moff.to_le_bytes())?;
        self.write(&(json.len() as u64).to_le_bytes())?;
        self.write(&crc32fast::hash(&json).to_le_bytes())?;
        self.write(&0u32.to_le_bytes())?;
        self.write(TAIL)?;
        self.w.flush()?;
        if manifest.format_version != BASE_VERSION {
            use std::io::{Seek, SeekFrom};
            let f = self.w.get_mut();
            f.seek(SeekFrom::Start(4))?;
            f.write_all(&manifest.format_version.to_le_bytes())?;
            f.flush()?;
        }
        Ok(())
    }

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

impl Out {
    fn planes(&mut self, enc: &EncodedVarBit) -> Result<Vec<PlanePayload>> {
        let mut planes = Vec::with_capacity(enc.planes.len());
        for p in &enc.planes {
            planes.push(match p {
                EncodedPlane::Constant { spec, value } => PlanePayload::Constant { bit_offset: spec.bit_offset, bit_width: spec.bit_width, value: *value },
                EncodedPlane::Raw { spec, data } => PlanePayload::Raw { bit_offset: spec.bit_offset, bit_width: spec.bit_width, data: self.section(data)? },
                EncodedPlane::Huffman { spec, lengths, offsets, stream } => PlanePayload::Huffman {
                    bit_offset: spec.bit_offset,
                    bit_width: spec.bit_width,
                    lengths: lengths.to_vec(),
                    offsets: self.section(bytemuck::cast_slice(offsets))?,
                    stream: self.section(bytemuck::cast_slice(stream))?,
                },
            });
        }
        Ok(planes)
    }
}

/// Rows and columns of a tensor seen as a matrix (first axis × the rest).
/// Ways to see a tensor as a `rows × cols` matrix: first dimension × the rest (a conv's
/// output channels), and for 3+ dimensions also all but the last × the last (a stack of
/// expert matrices, whose groups run inside each matrix).
pub fn matrix_shapes(shape: &[u64]) -> Vec<(usize, usize)> {
    let Some((&r, rest)) = shape.split_first() else { return Vec::new() };
    if rest.is_empty() {
        return Vec::new();
    }
    let mut v = vec![(r as usize, rest.iter().product::<u64>() as usize)];
    if shape.len() >= 3 {
        let (&last, lead) = shape.split_last().unwrap();
        v.push((lead.iter().product::<u64>() as usize, last as usize));
    }
    v
}

/// Grid-code a BF16 tensor if that beats `limit` bytes and decodes back exactly.
fn try_rowint(data: &[u8], shape: &[u64], block_size: u32, limit: u64) -> Result<Option<rowint::EncodedRowInt>> {
    let mut best: Option<rowint::EncodedRowInt> = None;
    for (rows, cols) in matrix_shapes(shape) {
        let Some(e) = rowint::encode(data, rows, cols, block_size)? else { continue };
        if e.encoded_bytes() >= best.as_ref().map_or(limit, |b| b.encoded_bytes()) {
            continue;
        }
        // Round trip before trusting it: a fitter bug must cost bytes, never the original data.
        let mut syms = vec![0u8; rows * cols];
        varbit::decode_packed(&e.codes.view(), &mut syms)?;
        let mut back = vec![0u8; data.len()];
        let sh = rowint::Shape { layout: e.layout, codebook: e.codebook, rows, cols, unit_len: e.unit_len as usize, tile_h: e.tile_h as usize };
        rowint::decode(sh, &syms, e.code_min, e.offsets.as_deref(), e.neg_zero, &e.scales, &e.exc_idx, &e.exc_val, &mut back)?;
        if back == data {
            best = Some(e);
        }
    }
    Ok(best)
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

enum EncodedBf16 {
    RowInt(rowint::EncodedRowInt),
    HiHuff(codec::EncodedBf16),
    Raw,
}

impl EncodedBf16 {
    fn encoded_bytes(&self, raw_len: u64) -> u64 {
        match self {
            EncodedBf16::RowInt(g) => g.encoded_bytes(),
            EncodedBf16::HiHuff(enc) => enc.encoded_bytes(),
            EncodedBf16::Raw => raw_len,
        }
    }
}

/// Code BF16 bytes in memory: grid codec if it fits, else hi-byte Huffman codec, else raw.
fn encode_bf16(data: &[u8], shape: &[u64], block_size: u32) -> Result<EncodedBf16> {
    let enc = codec::encode_bf16(data, block_size)?;
    let limit = enc.encoded_bytes().min(data.len() as u64);
    if let Some(g) = try_rowint(data, shape, block_size, limit)? {
        Ok(EncodedBf16::RowInt(g))
    } else if enc.encoded_bytes() < data.len() as u64 {
        Ok(EncodedBf16::HiHuff(enc))
    } else {
        Ok(EncodedBf16::Raw)
    }
}

/// Write an encoded BF16 payload to `out`; returns the payload and whether it is compressed.
fn write_bf16_payload(out: &mut Out, enc: EncodedBf16, data: &[u8], block_size: u32, version: &mut u32) -> Result<(Payload, bool)> {
    match enc {
        EncodedBf16::RowInt(g) => {
            let codes = out.planes(&g.codes)?;
            let offsets = g.offsets.as_ref().map(|o| out.section(bytemuck::cast_slice(o))).transpose()?;
            let scales = out.section(bytemuck::cast_slice(&g.scales))?;
            let exc_idx = out.section(bytemuck::cast_slice(&g.exc_idx))?;
            let exc_val = out.section(bytemuck::cast_slice(&g.exc_val))?;
            *version = (*version).max(ROWINT_VERSION);
            let p = Payload::RowInt {
                n: g.rows * g.cols,
                layout: g.layout,
                codebook: g.codebook,
                tile_h: (g.tile_h > 0).then_some(g.tile_h),
                rows: g.rows,
                cols: g.cols,
                unit_len: g.unit_len,
                code_min: g.code_min,
                neg_zero: g.neg_zero,
                offsets,
                block_size,
                codes,
                scales,
                exc_idx,
                exc_val,
            };
            Ok((p, true))
        }
        EncodedBf16::HiHuff(enc) => {
            let offsets = out.section(bytemuck::cast_slice(&enc.offsets))?;
            let stream = out.section(bytemuck::cast_slice(&enc.stream))?;
            let lo = out.section(&enc.lo)?;
            Ok((Payload::Bf16HiHuff { n: enc.n, block_size, lengths: enc.lengths.to_vec(), offsets, stream, lo }, true))
        }
        EncodedBf16::Raw => Ok((Payload::Raw { data: out.section(data)? }, false)),
    }
}

/// An F32 tensor holding BF16 values (low halves zero, bar a few): its high halves as a
/// BF16 tensor plus exceptions. `None` if too many low halves are non-zero or it does not
/// strictly beat `limit_bytes` (so constant/plain F32 tensors stay `var_bit` and format v3).
fn try_f32_wide(out: &mut Out, data: &[u8], shape: &[u64], block_size: u32, limit_bytes: u64, version: &mut u32) -> Result<Option<Payload>> {
    let words = data.as_chunks::<4>().0;
    let n = words.len();
    let limit = (n as f64 * F32_WIDE_MAX_EXCEPTIONS) as usize;
    let mut exc_idx: Vec<u32> = Vec::new();
    let mut exc_lo: Vec<u16> = Vec::new();
    for (i, w) in words.iter().enumerate() {
        let lo = u16::from_le_bytes([w[0], w[1]]);
        if lo != 0 {
            if exc_idx.len() == limit || n > u32::MAX as usize {
                return Ok(None);
            }
            exc_idx.push(i as u32);
            exc_lo.push(lo);
        }
    }
    let hi: Vec<u8> = words.iter().flat_map(|w| [w[2], w[3]]).collect();
    let inner = encode_bf16(&hi, shape, block_size)?;
    let total = inner.encoded_bytes(hi.len() as u64) + exc_idx.len() as u64 * 6;
    if total >= limit_bytes {
        return Ok(None);
    }
    let (inner, _) = write_bf16_payload(out, inner, &hi, block_size, version)?;
    let exc_idx = out.section(bytemuck::cast_slice(&exc_idx))?;
    let exc_lo = out.section(bytemuck::cast_slice(&exc_lo))?;
    *version = (*version).max(ROWINT_VERSION);
    Ok(Some(Payload::F32Wide { n: n as u64, inner: Box::new(inner), exc_idx, exc_lo }))
}

/// Tables per tile for a matrix of quantized codes (packed int4, INT8, FP8), if that beats
/// `limit` bytes by enough to be worth a newer format.
fn try_tile_book(out: &mut Out, dtype: &str, data: &[u8], shape: &[u64], block_size: u32, limit: u64) -> Result<Option<Payload>> {
    if shape.len() < 2 || !matches!(dtype, "I8" | "U8" | "F8_E4M3" | "F8_E5M2" | "I32" | "U32") {
        return Ok(None);
    }
    let rows = shape[0] as usize;
    let Some(e) = tilebook::encode(data, rows, data.len() / rows, block_size)? else { return Ok(None) };
    let total = e.encoded_bytes() - e.ids.len() as u64 + coded_len(&e.ids, block_size)?;
    if total >= limit - limit / TILEBOOK_MIN_GAIN {
        return Ok(None);
    }
    Ok(Some(Payload::TileBook {
        rows: e.tiling.rows as u64,
        row_bytes: e.tiling.row_bytes as u64,
        tile_rows: e.tiling.tile_rows as u32,
        lane_bits: e.tiling.lane_bits as u32,
        block_size,
        lengths: out.section(&e.lengths)?,
        ids: Box::new(byte_stream(out, &e.ids, block_size)?),
        offsets: out.section(bytemuck::cast_slice(&e.offsets))?,
        stream: out.section(bytemuck::cast_slice(&e.stream))?,
    }))
}

pub fn compress(src: &SafeTensorsFile, dst: &Path, block_size: u32) -> Result<CompressReport> {
    write_container(src, None, dst, block_size)
}

/// Compress `src` against `base`: tensors equal to the base's are references, BF16
/// matrices close to theirs are stored as a delta, the rest as in [`compress`].
pub fn compress_delta(src: &SafeTensorsFile, base: &dyn BaseTensors, dst: &Path, block_size: u32) -> Result<CompressReport> {
    write_container(src, Some(base), dst, block_size)
}

/// Bytes as a coded section: Huffman planes if that is smaller, else as they are.
fn byte_stream(out: &mut Out, data: &[u8], block_size: u32) -> Result<Payload> {
    if !data.is_empty() {
        let enc = varbit::encode_bytes(data, 8, block_size)?;
        if enc.encoded_bytes() < data.len() as u64 {
            let planes = out.planes(&enc)?;
            return Ok(Payload::VarBit { n: enc.n, bit_width: enc.bit_width, block_size, planes });
        }
    }
    Ok(Payload::Raw { data: out.section(data)? })
}

/// `Same` or `Delta` if the base has a tensor worth referring to.
fn against_base(out: &mut Out, t: &StTensor, data: &[u8], base: &dyn BaseTensors, block_size: u32) -> Result<Option<Payload>> {
    let Some(b) = base.tensor(&t.name)? else { return Ok(None) };
    if b.dtype != t.dtype || b.shape != t.shape || b.data.len() != data.len() {
        return Ok(None);
    }
    let base_crc32 = crc32fast::hash(&b.data);
    if b.data[..] == data[..] {
        return Ok(Some(Payload::Same { base_crc32 }));
    }
    let &[n, k] = &t.shape[..] else { return Ok(None) };
    if t.dtype != "BF16" || data.len() as u64 > u64::from(u32::MAX) {
        return Ok(None);
    }
    let d = delta::TensorDelta::encode(&words16(&b.data), &words16(data), n as usize, k as usize)?;
    let (gaps, vals) = delta::pack_residual(&d.idx, &d.val);
    // A dense residual (an ordinary fine-tune) is no better than the tensor itself.
    let cost = (d.u.len() + d.v.len()) as u64 * 4 + coded_len(&gaps, block_size)? + coded_len(&vals, block_size)? + d.exc.len() as u64 * 6;
    let plain = encode_bf16(data, &t.shape, block_size)?.encoded_bytes(data.len() as u64);
    if cost >= plain {
        return Ok(None);
    }
    let exc_idx: Vec<u8> = d.exc.iter().flat_map(|e| e.0.to_le_bytes()).collect();
    let exc_val: Vec<u8> = d.exc.iter().flat_map(|e| e.1.to_le_bytes()).collect();
    Ok(Some(Payload::Delta {
        base_crc32,
        n,
        k,
        u: out.section(bytemuck::cast_slice(&d.u))?,
        v: out.section(bytemuck::cast_slice(&d.v))?,
        gaps_len: gaps.len() as u64,
        gaps: Box::new(byte_stream(out, &gaps, block_size)?),
        vals_len: vals.len() as u64,
        vals: Box::new(byte_stream(out, &vals, block_size)?),
        exc_idx: out.section(&exc_idx)?,
        exc_val: out.section(&exc_val)?,
    }))
}

fn coded_len(data: &[u8], block_size: u32) -> Result<u64> {
    if data.is_empty() {
        return Ok(0);
    }
    Ok(varbit::encode_bytes(data, 8, block_size)?.encoded_bytes().min(data.len() as u64))
}

fn words16(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>().0.iter().map(|x| u16::from_le_bytes(*x)).collect()
}

/// Code one tensor with the best codec for its dtype; returns the payload and whether it is
/// compressed. Raises `version` to what readers of the payload need.
fn write_tensor(out: &mut Out, dtype: &str, shape: &[u64], data: &[u8], block_size: u32, version: &mut u32) -> Result<(Payload, bool)> {
    if data.is_empty() {
        return Ok((Payload::Raw { data: out.section(data)? }, false));
    }
    if dtype == "BF16" {
        let enc = encode_bf16(data, shape, block_size)?;
        return write_bf16_payload(out, enc, data, block_size, version);
    }
    let Some(bw) = varbit::dtype_bit_width(dtype) else {
        return Ok((Payload::Raw { data: out.section(data)? }, false));
    };
    let enc = varbit::encode_bytes(data, bw, block_size)?;
    let limit = enc.encoded_bytes().min(data.len() as u64);
    let better = if dtype == "F32" {
        try_f32_wide(out, data, shape, block_size, limit, version)?
    } else {
        let p = try_tile_book(out, dtype, data, shape, block_size, limit)?;
        if p.is_some() {
            *version = (*version).max(TILEBOOK_VERSION);
        }
        p
    };
    if let Some(p) = better {
        return Ok((p, true));
    }
    if enc.encoded_bytes() < data.len() as u64 {
        let planes = out.planes(&enc)?;
        return Ok((Payload::VarBit { n: enc.n, bit_width: enc.bit_width, block_size, planes }, true));
    }
    Ok((Payload::Raw { data: out.section(data)? }, false))
}

/// What [`rewrite`] did.
#[derive(Clone, Copy, Debug, Default)]
pub struct RewriteReport {
    pub changed: usize,
    /// Original and stored bytes of the changed tensors.
    pub changed_src_bytes: u64,
    pub changed_out_bytes: u64,
    /// Coded bytes copied as they were.
    pub copied_bytes: u64,
    pub out_bytes: u64,
}

/// Write a copy of `src` to `dst` with some tensors replaced: `change` returns a tensor's new
/// bytes (same dtype and shape), or `None` to keep it. Kept tensors are copied in coded form,
/// without decoding; a replaced one is coded and gets its own CRC-32. One tensor is in memory
/// at a time. Tensors stored once under several names stay so unless one of them changes.
pub fn rewrite(src: &AmafFile, dst: &Path, block_size: u32, mut change: impl FnMut(&TensorEntry) -> Result<Option<Vec<u8>>>) -> Result<RewriteReport> {
    let mut out = Out::create(dst)?;
    let mut version = BASE_VERSION;
    let mut r = RewriteReport::default();
    // Sections already copied, by their place in `src`.
    let mut moved: BTreeMap<(u64, u64), Section> = BTreeMap::new();
    let mut tensors = Vec::with_capacity(src.manifest.tensors.len());
    for t in &src.manifest.tensors {
        let (payload, crc32) = match change(t).with_context(|| format!("tensor {}", t.name))? {
            Some(data) => {
                ensure!(data.len() as u64 == t.src_len(), "tensor {}: {} new bytes for {}", t.name, data.len(), t.src_len());
                let start = out.pos;
                let (p, _) = write_tensor(&mut out, &t.dtype, &t.shape, &data, block_size, &mut version)?;
                r.changed += 1;
                r.changed_src_bytes += t.src_len();
                r.changed_out_bytes += out.pos - start;
                (p, Some(crc32fast::hash(&data)))
            }
            None => {
                let mut p = t.payload.clone();
                version = version.max(payload_version(&p));
                for s in payload_sections_mut(&mut p) {
                    let at = (s.offset, s.len);
                    *s = match moved.get(&at) {
                        Some(m) => *m,
                        None => {
                            let m = out.section(src.bytes(*s)?)?;
                            r.copied_bytes += m.len;
                            moved.insert(at, m);
                            m
                        }
                    };
                }
                (p, t.crc32)
            }
        };
        tensors.push(TensorEntry {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            src_start: t.src_start,
            src_end: t.src_end,
            crc32,
            payload,
        });
    }
    let m = &src.manifest;
    out.finish(&Manifest { format_version: version, source_header: m.source_header.clone(), source_data_len: m.source_data_len, tensors })?;
    r.out_bytes = out.pos;
    Ok(r)
}

fn write_container(src: &SafeTensorsFile, base: Option<&dyn BaseTensors>, dst: &Path, block_size: u32) -> Result<CompressReport> {
    let mut out = Out::create(dst)?;
    // Raised by the first tensor that needs a newer one; patched into the header at the end.
    let mut version = BASE_VERSION;

    let (mut bf16_src, mut bf16_out) = (0u64, 0u64);
    let (mut comp_src, mut comp_out) = (0u64, 0u64);
    let mut by_dtype: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut tensors: Vec<TensorEntry> = Vec::with_capacity(src.tensors.len());
    // Index of the first self-contained tensor with each checksum, to store tied weights once.
    let mut seen: BTreeMap<u32, usize> = BTreeMap::new();
    for t in &src.tensors {
        let data = src.data(t);
        let start = out.pos;
        let was_compressed;
        let crc = crc32fast::hash(data);
        // Sections may be named by several entries, so readers need nothing new for this.
        let same = seen.get(&crc).copied().filter(|&i| {
            let first = &src.tensors[i];
            !data.is_empty() && first.dtype == t.dtype && first.shape == t.shape && src.data(first) == data
        });
        let referred = match base {
            Some(base) if same.is_none() => against_base(&mut out, t, data, base, block_size).with_context(|| format!("tensor {}", t.name))?,
            _ => None,
        };
        let payload = if let Some(i) = same {
            was_compressed = true;
            tensors[i].payload.clone()
        } else if let Some(p) = referred {
            version = version.max(DELTA_VERSION);
            was_compressed = true;
            p
        } else {
            let (p, c) = write_tensor(&mut out, &t.dtype, &t.shape, data, block_size, &mut version)?;
            was_compressed = c;
            p
        };
        // Base-dependent payloads refer to a tensor by its own name, not a stored section.
        // Sharing one under another name may decode against a missing or different base tensor.
        if !matches!(&payload, Payload::Same { .. } | Payload::Delta { .. }) {
            seen.entry(crc).or_insert(tensors.len());
        }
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
            crc32: Some(crc),
            payload,
        });
    }

    let manifest = Manifest { format_version: version, source_header: src.header.clone(), source_data_len: src.data_len(), tensors };
    out.finish(&manifest)?;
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
    /// Tensors stored against a base model: only their sections were checked.
    pub need_base: usize,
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
            self.validate_payload(&t.payload, t.src_len()).with_context(|| format!("tensor {name}"))?;
        }
        ensure!(pos == m.source_data_len, "tensors do not cover the data section");
        let h = &m.source_header;
        ensure!(serde_json::from_str::<serde_json::Value>(h).is_ok_and(|v| v.is_object()), "stored safetensors header is not a JSON object");
        Ok(())
    }

    fn validate_payload(&self, p: &Payload, size: u64) -> Result<()> {
        match p {
            Payload::Same { .. } => ensure!(self.manifest.format_version >= 5, "a base reference needs format v5"),
            Payload::Delta { n, k, u, v, gaps_len, gaps, vals_len, vals, exc_idx, exc_val, .. } => {
                ensure!(self.manifest.format_version >= 5, "a delta needs format v5");
                ensure!(n.checked_mul(*k).and_then(|e| e.checked_mul(2)) == Some(size), "element count mismatch");
                ensure!(n.checked_mul(4) == Some(u.len) && k.checked_mul(4) == Some(v.len), "factor size mismatch");
                for (len, stream) in [(gaps_len, gaps), (vals_len, vals)] {
                    ensure!(*len <= size.saturating_mul(3), "residual longer than the tensor");
                    ensure!(matches!(**stream, Payload::Raw { .. } | Payload::VarBit { .. }), "residual stream encoding");
                    self.validate_payload(stream, *len)?;
                }
                ensure!(exc_idx.len % 4 == 0 && exc_val.len * 2 == exc_idx.len, "exception tables mismatch");
            }
            Payload::Raw { data } => ensure!(data.len == size, "raw size mismatch"),
            Payload::Bf16HiHuff { n, block_size, lengths, offsets, stream, lo } => {
                ensure!(n.checked_mul(2) == Some(size), "element count mismatch");
                ensure!(*block_size > 0, "block_size is 0");
                ensure!(lengths.len() == 256, "codebook must have 256 lengths");
                let nb = n.div_ceil(*block_size as u64);
                ensure!(offsets.len == (nb + 1) * 4, "offset table size mismatch");
                ensure!(stream.len % 4 == 0, "stream is not whole words");
                ensure!(lo.len == *n, "low-byte plane size mismatch");
            }
            Payload::VarBit { n, bit_width, block_size, .. } => {
                ensure!((1..=64).contains(bit_width), "bit_width {bit_width} out of 1..=64");
                ensure!(*block_size > 0, "block_size is 0");
                let packed = (*n as u128 * *bit_width as u128).div_ceil(8);
                ensure!(packed == size as u128, "element count mismatch");
            }
            Payload::TileBook { rows, row_bytes, tile_rows, lane_bits, block_size, lengths, ids, offsets, stream } => {
                ensure!(self.manifest.format_version >= 6, "tile_book needs format v6");
                ensure!(rows.checked_mul(*row_bytes) == Some(size), "element count mismatch");
                ensure!(*block_size > 0, "block_size is 0");
                let t = tiling(*rows, *row_bytes, *tile_rows, *lane_bits)?;
                ensure!(lengths.len % 256 == 0 && (1..=tilebook::MAX_BOOKS as u64).contains(&(lengths.len / 256)), "code table size mismatch");
                ensure!(matches!(**ids, Payload::Raw { .. } | Payload::VarBit { .. }), "tile table encoding");
                self.validate_payload(ids, t.tiles() as u64)?;
                ensure!(offsets.len == (t.blocks(*block_size) as u64 + 1) * 4, "offset table size mismatch");
                ensure!(stream.len % 4 == 0, "stream is not whole words");
            }
            Payload::RowInt { n, layout, codebook, tile_h, rows, cols, unit_len, block_size, scales, exc_idx, exc_val, offsets, .. } => {
                ensure!(self.manifest.format_version >= 4, "row_int needs format v4");
                ensure!(n.checked_mul(2) == Some(size), "element count mismatch");
                ensure!(rows.checked_mul(*cols) == Some(*n), "rows × cols ≠ element count");
                ensure!(*block_size > 0, "block_size is 0");
                let units = rowint_shape(*layout, *codebook, *rows, *cols, *unit_len, *tile_h)?.units()?;
                ensure!(scales.len == units as u64 * 4, "scale table size mismatch");
                if let Some(o) = offsets {
                    ensure!(o.len == units as u64 * 2, "offset table size mismatch");
                }
                ensure!(exc_idx.len % 4 == 0 && exc_val.len * 2 == exc_idx.len, "exception tables mismatch");
            }
            Payload::F32Wide { n, inner, exc_idx, exc_lo } => {
                ensure!(self.manifest.format_version >= 4, "f32_wide needs format v4");
                ensure!(n.checked_mul(4) == Some(size), "element count mismatch");
                ensure!(!matches!(**inner, Payload::F32Wide { .. }), "nested f32_wide");
                self.validate_payload(inner, n * 2)?;
                ensure!(exc_idx.len % 4 == 0 && exc_lo.len * 2 == exc_idx.len, "exception tables mismatch");
            }
        }
        Ok(())
    }

    /// Decode every tensor and check its CRC-32 (v3 files), without the source file.
    pub fn check(&self) -> Result<CheckReport> {
        // What refers to a base cannot be decoded without it: only its sections were checked.
        let own = |t: &&TensorEntry| !matches!(t.payload, Payload::Same { .. } | Payload::Delta { .. });
        self.manifest.tensors.par_iter().filter(own).try_for_each(|t| {
            let mut buf = vec![0u8; t.src_len() as usize];
            self.decode_tensor(t, &mut buf)
        })?;
        let checksummed = self.manifest.tensors.iter().filter(own).filter(|t| t.crc32.is_some()).count();
        let need_base = self.manifest.tensors.iter().filter(|t| !own(t)).count();
        Ok(CheckReport { tensors: self.manifest.tensors.len(), checksummed, need_base, bytes: self.manifest.source_data_len })
    }

    /// The bytes of one section, bounds-checked.
    pub fn bytes(&self, s: Section) -> Result<&[u8]> {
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
        Ok(Some(Bf16View { n: *n, block_size: *block_size, lengths, offsets: self.words(*offsets)?, stream: self.words(*stream)?, lo: self.bytes(*lo)? }))
    }

    /// Decode one tensor into `out` (its original bytes); checks its CRC-32 when the
    /// file has one.
    pub fn decode_tensor(&self, t: &TensorEntry, out: &mut [u8]) -> Result<()> {
        self.decode_tensor_with(t, None, out)
    }

    /// [`Self::decode_tensor`] for a file that may refer to a base model.
    pub fn decode_tensor_with(&self, t: &TensorEntry, base: Option<&dyn BaseTensors>, out: &mut [u8]) -> Result<()> {
        ensure!(out.len() as u64 == t.src_len(), "output size mismatch for {}", t.name);
        self.decode_payload(t, base, out).with_context(|| format!("tensor {}", t.name))?;
        if let Some(want) = t.crc32 {
            let got = crc32fast::hash(out);
            ensure!(got == want, "tensor {}: checksum mismatch (file is corrupt)", t.name);
        }
        Ok(())
    }

    fn plane_views<'a>(&'a self, planes: &'a [PlanePayload]) -> Result<Vec<PlaneView<'a>>> {
        let mut views = Vec::with_capacity(planes.len());
        for p in planes {
            views.push(match p {
                PlanePayload::Constant { bit_offset, bit_width, value } => {
                    PlaneView::Constant { spec: PlaneSpec { bit_offset: *bit_offset, bit_width: *bit_width }, value: *value }
                }
                PlanePayload::Raw { bit_offset, bit_width, data } => {
                    PlaneView::Raw { spec: PlaneSpec { bit_offset: *bit_offset, bit_width: *bit_width }, data: self.bytes(*data)? }
                }
                PlanePayload::Huffman { bit_offset, bit_width, lengths, offsets, stream } => {
                    let lengths: &[u8; 256] = lengths.as_slice().try_into().context("codebook must have 256 lengths")?;
                    PlaneView::Huffman {
                        spec: PlaneSpec { bit_offset: *bit_offset, bit_width: *bit_width },
                        lengths,
                        offsets: self.words(*offsets)?,
                        stream: self.words(*stream)?,
                    }
                }
            });
        }
        Ok(views)
    }

    /// Whether `t` here and `u` in `other` are stored as the same coded bytes.
    pub fn same_stored(&self, t: &TensorEntry, other: &AmafFile, u: &TensorEntry) -> Result<bool> {
        let (a, b) = (t.sections(), u.sections());
        if t.name != u.name || t.dtype != u.dtype || t.shape != u.shape || t.crc32 != u.crc32 || t.encoding() != u.encoding() || a.len() != b.len() {
            return Ok(false);
        }
        for (x, y) in a.into_iter().zip(b) {
            if self.bytes(x)? != other.bytes(y)? {
                return Ok(false);
            }
        }
        // The rest of the payload (code lengths, sizes): equal once the offsets are.
        let (mut p, mut q) = (t.payload.clone(), u.payload.clone());
        payload_sections_mut(&mut p).into_iter().chain(payload_sections_mut(&mut q)).for_each(|s| s.offset = 0);
        Ok(serde_json::to_value(&p)? == serde_json::to_value(&q)?)
    }

    /// Whether decoding needs the base model (a delta).
    pub fn needs_base(&self) -> bool {
        self.manifest.tensors.iter().any(|t| matches!(t.payload, Payload::Same { .. } | Payload::Delta { .. }))
    }

    fn decode_payload(&self, t: &TensorEntry, base: Option<&dyn BaseTensors>, out: &mut [u8]) -> Result<()> {
        let (Payload::Same { base_crc32 } | Payload::Delta { base_crc32, .. }) = &t.payload else {
            return self.decode_any(&t.payload, out);
        };
        let base = base.context("stored against a base model: pass it (--base)")?;
        let b = base.tensor(&t.name)?.context("the base model has no such tensor")?;
        ensure!(b.data.len() == out.len() && crc32fast::hash(&b.data) == *base_crc32, "the base tensor differs from the one the delta was made against");
        match &t.payload {
            Payload::Delta { n, k, u, v, gaps_len, gaps, vals_len, vals, exc_idx, exc_val, .. } => {
                let floats = |s: Section| -> Result<Vec<f32>> { Ok(self.bytes(s)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
                let stream = |p: &Payload, len: u64| -> Result<Vec<u8>> {
                    let mut b = vec![0u8; len as usize];
                    self.decode_any(p, &mut b)?;
                    Ok(b)
                };
                let (idx, val) = delta::unpack_residual(&stream(gaps, *gaps_len)?, &stream(vals, *vals_len)?)?;
                let exc = self.bytes(*exc_idx)?.as_chunks::<4>().0.iter().zip(self.bytes(*exc_val)?.as_chunks::<2>().0);
                let exc = exc.map(|(i, w)| (u32::from_le_bytes(*i), u16::from_le_bytes(*w))).collect();
                let d = delta::TensorDelta { n: *n as usize, k: *k as usize, u: floats(*u)?, v: floats(*v)?, idx, val, exc };
                let mut w = vec![0u16; d.n * d.k];
                d.apply(&words16(&b.data), &mut w)?;
                out.copy_from_slice(bytemuck::cast_slice(&w));
            }
            _ => out.copy_from_slice(&b.data),
        }
        Ok(())
    }

    fn decode_any(&self, p: &Payload, out: &mut [u8]) -> Result<()> {
        match p {
            Payload::Same { .. } | Payload::Delta { .. } => bail!("a base reference cannot be nested"),
            Payload::Raw { data } => out.copy_from_slice(self.bytes(*data)?),
            Payload::Bf16HiHuff { n, block_size, lengths, offsets, stream, lo } => {
                let lengths: &[u8; 256] = lengths.as_slice().try_into().context("codebook must have 256 lengths")?;
                let v =
                    Bf16View { n: *n, block_size: *block_size, lengths, offsets: self.words(*offsets)?, stream: self.words(*stream)?, lo: self.bytes(*lo)? };
                codec::decode_bf16(&v, out)?;
            }
            Payload::VarBit { n, bit_width, block_size, planes } => {
                let v = VarBitView { n: *n, bit_width: *bit_width, block_size: *block_size, planes: self.plane_views(planes)? };
                varbit::decode_packed(&v, out)?;
            }
            Payload::TileBook { rows, row_bytes, tile_rows, lane_bits, block_size, lengths, ids, offsets, stream } => {
                let tiling = tiling(*rows, *row_bytes, *tile_rows, *lane_bits)?;
                let mut id = vec![0u8; tiling.tiles()];
                self.decode_any(ids, &mut id)?;
                let (lengths, offsets, stream) = (self.bytes(*lengths)?, self.words(*offsets)?, self.words(*stream)?);
                tilebook::decode(&TileBookView { tiling, block_size: *block_size, lengths, ids: &id, offsets, stream }, out)?;
            }
            Payload::RowInt { n, layout, codebook, tile_h, rows, cols, unit_len, code_min, neg_zero, offsets, block_size, codes, scales, exc_idx, exc_val } => {
                let v = VarBitView { n: *n, bit_width: 8, block_size: *block_size, planes: self.plane_views(codes)? };
                let mut syms = vec![0u8; *n as usize];
                varbit::decode_packed(&v, &mut syms)?;
                let scales: Vec<f32> = self.bytes(*scales)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                let idx: Vec<u32> = self.bytes(*exc_idx)?.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
                let val: Vec<u16> = self.bytes(*exc_val)?.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
                let offs: Option<Vec<i16>> =
                    offsets.map(|o| self.bytes(o).map(|b| b.as_chunks::<2>().0.iter().map(|x| i16::from_le_bytes(*x)).collect())).transpose()?;
                rowint::decode(
                    rowint_shape(*layout, *codebook, *rows, *cols, *unit_len, *tile_h)?,
                    &syms,
                    *code_min,
                    offs.as_deref(),
                    *neg_zero,
                    &scales,
                    &idx,
                    &val,
                    out,
                )?;
            }
            Payload::F32Wide { n, inner, exc_idx, exc_lo } => {
                let n = *n as usize;
                ensure!(out.len() == n * 4, "f32_wide: output size mismatch");
                let mut hi = vec![0u8; n * 2];
                self.decode_any(inner, &mut hi)?;
                out.par_chunks_mut(4).zip(hi.par_chunks(2)).for_each(|(o, h)| {
                    o[..2].fill(0);
                    o[2..].copy_from_slice(h);
                });
                let idx = self.bytes(*exc_idx)?.as_chunks::<4>().0;
                let lo = self.bytes(*exc_lo)?.as_chunks::<2>().0;
                ensure!(idx.len() == lo.len(), "f32_wide: exception tables differ in length");
                for (i, l) in idx.iter().zip(lo) {
                    let i = u32::from_le_bytes(*i) as usize;
                    ensure!(i < n, "f32_wide: exception index {i} out of range");
                    out[4 * i..4 * i + 2].copy_from_slice(l);
                }
            }
        }
        Ok(())
    }

    /// Rebuild the source `.safetensors` file.
    pub fn decompress_to(&self, dst: &Path) -> Result<u64> {
        ensure!(!self.needs_base(), "a delta against a base model: pass it (--base)");
        self.write_safetensors(None, dst)
    }

    /// [`Self::decompress_to`] for a delta; nothing is left behind if the base does not fit.
    pub fn decompress_with(&self, base: &dyn BaseTensors, dst: &Path) -> Result<u64> {
        self.write_safetensors(Some(base), dst).inspect_err(|_| {
            std::fs::remove_file(dst).ok();
        })
    }

    fn write_safetensors(&self, base: Option<&dyn BaseTensors>, dst: &Path) -> Result<u64> {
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
            self.decode_tensor_with(t, base, &mut buf)?;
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
        self.verify_against_with(src, None)
    }

    /// [`Self::verify_against`] for a file that may refer to a base model.
    pub fn verify_against_with(&self, src: &SafeTensorsFile, base: Option<&dyn BaseTensors>) -> Result<usize> {
        ensure!(self.manifest.source_header == src.header, "header differs");
        ensure!(self.manifest.tensors.len() == src.tensors.len(), "tensor count differs");
        self.manifest.tensors.par_iter().zip(&src.tensors).try_for_each(|(t, s)| {
            ensure!(t.name == s.name && t.src_start == s.start, "tensor order differs at {}", t.name);
            let mut buf = vec![0u8; t.src_len() as usize];
            self.decode_tensor_with(t, base, &mut buf)?;
            if buf != src.data(s) {
                let i = buf.iter().zip(src.data(s)).position(|(a, b)| a != b).unwrap_or(0);
                bail!("tensor {} differs at byte {i}", t.name);
            }
            Ok(())
        })?;
        Ok(self.manifest.tensors.len())
    }
}

fn tiling(rows: u64, row_bytes: u64, tile_rows: u32, lane_bits: u32) -> Result<Tiling> {
    let u = |x: u64| usize::try_from(x).context("tile_book: size does not fit in memory");
    let t = Tiling { rows: u(rows)?, row_bytes: u(row_bytes)?, tile_rows: tile_rows as usize, lane_bits: lane_bits as usize };
    t.validate()?;
    Ok(t)
}

fn rowint_shape(layout: Layout, codebook: Codebook, rows: u64, cols: u64, unit_len: u64, tile_h: Option<u64>) -> Result<rowint::Shape> {
    let u = |x: u64| usize::try_from(x).context("rowint: size does not fit in memory");
    Ok(rowint::Shape { layout, codebook, rows: u(rows)?, cols: u(cols)?, unit_len: u(unit_len)?, tile_h: u(tile_h.unwrap_or(0))? })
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
    ensure!(moff >= 64 && moff.checked_add(mlen).is_some_and(|e| e <= (len - foot) as u64), "manifest range out of bounds (corrupt footer)");
    let json = &m[moff as usize..(moff + mlen) as usize];
    if ver >= 3 {
        let want = u32::from_le_bytes(f[16..20].try_into().unwrap());
        ensure!(crc32fast::hash(json) == want, "manifest checksum mismatch (file is corrupt)");
    }
    let manifest: Manifest = serde_json::from_slice(json).context("parse manifest")?;
    ensure!(manifest.format_version == ver, "manifest says format v{}, header says v{ver}", manifest.format_version);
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
    fn identical_tensors_are_stored_once() {
        let dir = std::env::temp_dir().join(format!("amaf_dedup_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, dst, back) = (dir.join("m.safetensors"), dir.join("m.amaf"), dir.join("back.safetensors"));
        let data: Vec<u8> = (0..65_536u32).flat_map(|i| (i.wrapping_mul(2_654_435_761) as u16).to_le_bytes()).collect();
        let shape = [65_536u64];
        write_test_safetensors(&src, &[("embed", "BF16", &shape, &data), ("head", "BF16", &shape, &data)]);
        compress(&SafeTensorsFile::open(&src).unwrap(), &dst, DEFAULT_BLOCK_SIZE).unwrap();

        let file = AmafFile::open(&dst).unwrap();
        let t = &file.manifest.tensors;
        assert!(t[0].shares_storage(&t[1]));
        assert!(file.file_len() < data.len() as u64 * 3 / 2, "both copies were written: {}", file.file_len());
        file.check().unwrap();
        file.decompress_to(&back).unwrap();
        assert_eq!(std::fs::read(&back).unwrap(), std::fs::read(&src).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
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

        let i8_data: Vec<u8> = gs.iter().map(|&g| (g * 500.0).clamp(-127.0, 127.0).round() as i8 as u8).collect();
        let bf16_data: Vec<u8> = gs.iter().flat_map(|&g| (((g as f32).to_bits() >> 16) as u16).to_le_bytes()).collect();
        let f32_data: Vec<u8> = gs.iter().flat_map(|&g| (g as f32).to_le_bytes()).collect();
        let i32_data: Vec<u8> = gs.iter().flat_map(|&g| ((g * 1000.0).round() as i32).to_le_bytes()).collect();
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

    #[test]
    fn grid_tensors_use_row_int_and_v4() {
        let (rows, cols) = (96usize, 256usize);
        let mut x = 42u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // int2 codes times a scale per row, one value off the grid.
        let mut grid = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows {
            let scale = 1e-3 * (1.0 + (next() % 500) as f32 / 50.0);
            for _ in 0..cols {
                let c = (next() % 4) as i64 - 2;
                grid.extend(rowint::bf16_rne(c as f32 * scale).to_le_bytes());
            }
        }
        grid[100..102].copy_from_slice(&0x3f80u16.to_le_bytes());
        let plain = crate::codec::tests::fake_weights(rows * cols, 9);

        let dir = std::env::temp_dir().join(format!("amaf_rowint_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, amaf, back) = (dir.join("g.safetensors"), dir.join("g.amaf"), dir.join("back.safetensors"));
        let shape = [rows as u64, cols as u64];
        write_test_safetensors(&src, &[("grid", "BF16", &shape, &grid), ("plain", "BF16", &shape, &plain)]);
        let st = SafeTensorsFile::open(&src).unwrap();
        compress(&st, &amaf, DEFAULT_BLOCK_SIZE).unwrap();
        let f = AmafFile::open(&amaf).unwrap();
        assert_eq!(f.version(), 4);
        assert_eq!(f.manifest.tensors[0].encoding(), "row_int");
        assert_eq!(f.manifest.tensors[1].encoding(), "bf16_hi_huff");
        assert!(f.manifest.tensors[0].stored_bytes() * 8 < (rows * cols * 3) as u64);
        assert_eq!(f.verify_against(&st).unwrap(), 2);
        f.check().unwrap();
        f.decompress_to(&back).unwrap();
        assert_eq!(std::fs::read(&src).unwrap(), std::fs::read(&back).unwrap());

        // Without a grid tensor the file stays v3.
        write_test_safetensors(&src, &[("plain", "BF16", &shape, &plain)]);
        let st = SafeTensorsFile::open(&src).unwrap();
        compress(&st, &amaf, DEFAULT_BLOCK_SIZE).unwrap();
        assert_eq!(AmafFile::open(&amaf).unwrap().version(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bf16_values_in_f32_use_f32_wide() {
        let (rows, cols) = (64usize, 128usize);
        let bf = crate::codec::tests::fake_weights(rows * cols, 3);
        // Widen BF16 to F32; two values get non-zero low halves.
        let mut wide: Vec<u8> = bf.as_chunks::<2>().0.iter().flat_map(|h| [0, 0, h[0], h[1]]).collect();
        wide[40..42].copy_from_slice(&0x1234u16.to_le_bytes());
        wide[4000..4002].copy_from_slice(&0x0001u16.to_le_bytes());
        // Genuine F32 (random low halves) stays var_bit.
        let real: Vec<u8> = bf.as_chunks::<2>().0.iter().enumerate().flat_map(|(i, h)| [(i * 7) as u8, (i * 13) as u8 | 1, h[0], h[1]]).collect();

        let dir = std::env::temp_dir().join(format!("amaf_f32wide_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, amaf, back) = (dir.join("w.safetensors"), dir.join("w.amaf"), dir.join("back.safetensors"));
        let shape = [rows as u64, cols as u64];
        write_test_safetensors(&src, &[("wide", "F32", &shape, &wide), ("real", "F32", &shape, &real)]);
        let st = SafeTensorsFile::open(&src).unwrap();
        compress(&st, &amaf, DEFAULT_BLOCK_SIZE).unwrap();
        let f = AmafFile::open(&amaf).unwrap();
        assert_eq!(f.version(), 4);
        assert_eq!(f.manifest.tensors[0].encoding(), "f32_wide+bf16_hi_huff");
        assert_eq!(f.manifest.tensors[1].encoding(), "var_bit");
        // Under 11 bits a weight, where var_bit on the zero low halves alone cannot get.
        assert!(f.manifest.tensors[0].stored_bytes() * 8 < (rows * cols * 11) as u64);
        assert_eq!(f.verify_against(&st).unwrap(), 2);
        f.check().unwrap();
        f.decompress_to(&back).unwrap();
        assert_eq!(std::fs::read(&src).unwrap(), std::fs::read(&back).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn float_codebook_tensors_roundtrip_in_the_container() {
        use rowint::Codebook;
        let mut x = 7u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut sym = |cb: Codebook, n: u64| loop {
            let v = cb.value((next() % n) as u8);
            if v.is_finite() {
                break v;
            }
        };
        // FP8 E4M3, one f32 scale per 128 × 128 block.
        let (rows, cols) = (256usize, 256usize);
        let mut fp8 = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let s = 2.1e-4 * (1.0 + ((r / 128) * 2 + c / 128) as f32 * 0.31);
                fp8.extend(rowint::bf16_rne(sym(Codebook::E4m3, 256) * s).to_le_bytes());
            }
        }
        // MXFP4 experts [4, 64, 96]: E2M1 times 2^e per 32 weights down each column.
        let (e, a, b) = (4usize, 64usize, 96usize);
        let mut mx = Vec::with_capacity(e * a * b * 2);
        for i in 0..e * a {
            for c in 0..b {
                // Exponents spread wider than E4M3 covers: only per-group scales fit.
                let s = 2f32.powi(-2 - ((i / 32 * 7 + c * 5) % 26) as i32);
                mx.extend(rowint::bf16_rne(sym(Codebook::E2m1, 16) * s).to_le_bytes());
            }
        }
        let dir = std::env::temp_dir().join(format!("amaf_float_cb_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, amaf, back) = (dir.join("f.safetensors"), dir.join("f.amaf"), dir.join("back.safetensors"));
        write_test_safetensors(&src, &[("fp8", "BF16", &[rows as u64, cols as u64], &fp8), ("mx", "BF16", &[e as u64, a as u64, b as u64], &mx)]);
        let st = SafeTensorsFile::open(&src).unwrap();
        compress(&st, &amaf, DEFAULT_BLOCK_SIZE).unwrap();
        let f = AmafFile::open(&amaf).unwrap();
        assert_eq!(f.manifest.tensors[0].encoding(), "tile_e4m3");
        assert_eq!(f.manifest.tensors[1].encoding(), "tile_e2m1");
        assert_eq!(f.verify_against(&st).unwrap(), 2);
        f.check().unwrap();
        f.decompress_to(&back).unwrap();
        assert_eq!(std::fs::read(&src).unwrap(), std::fs::read(&back).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn constant_f32_stays_var_bit_and_v3() {
        let n = 1024usize;
        let ones: Vec<u8> = (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let zeros: Vec<u8> = (0..n).flat_map(|_| 0.0f32.to_le_bytes()).collect();
        let dir = std::env::temp_dir().join(format!("amaf_f32const_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, amaf) = (dir.join("c.safetensors"), dir.join("c.amaf"));
        let shape = [n as u64];
        write_test_safetensors(&src, &[("ones", "F32", &shape, &ones), ("zeros", "F32", &shape, &zeros)]);
        let st = SafeTensorsFile::open(&src).unwrap();
        compress(&st, &amaf, DEFAULT_BLOCK_SIZE).unwrap();
        let f = AmafFile::open(&amaf).unwrap();
        assert_eq!(f.version(), 3);
        assert_eq!(f.manifest.tensors[0].encoding(), "var_bit");
        assert_eq!(f.manifest.tensors[1].encoding(), "var_bit");
        assert_eq!(f.verify_against(&st).unwrap(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn grid_bf16_in_f32_uses_f32_wide_row_int_and_v4() {
        let (rows, cols) = (96usize, 256usize);
        let mut x = 123u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut wide = Vec::with_capacity(rows * cols * 4);
        for _ in 0..rows {
            let scale = 1e-3 * (1.0 + (next() % 500) as f32 / 50.0);
            for _ in 0..cols {
                let c = (next() % 4) as i64 - 2;
                let h = rowint::bf16_rne(c as f32 * scale).to_le_bytes();
                wide.extend([0, 0, h[0], h[1]]);
            }
        }
        let dir = std::env::temp_dir().join(format!("amaf_f32wide_grid_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (src, amaf, back) = (dir.join("wg.safetensors"), dir.join("wg.amaf"), dir.join("back.safetensors"));
        let shape = [rows as u64, cols as u64];
        write_test_safetensors(&src, &[("grid_f32", "F32", &shape, &wide)]);
        let st = SafeTensorsFile::open(&src).unwrap();
        compress(&st, &amaf, DEFAULT_BLOCK_SIZE).unwrap();
        let f = AmafFile::open(&amaf).unwrap();
        assert_eq!(f.version(), 4);
        assert_eq!(f.manifest.tensors[0].encoding(), "f32_wide+row_int");
        assert_eq!(f.verify_against(&st).unwrap(), 1);
        f.check().unwrap();
        f.decompress_to(&back).unwrap();
        assert_eq!(std::fs::read(&src).unwrap(), std::fs::read(&back).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
