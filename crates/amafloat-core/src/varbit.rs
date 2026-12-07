//! Arbitrary bit-width lossless variable-length codec (1..=64 bits).
//!
//! Generalizes AmaFloat's byte-plane Huffman codec from BF16 (16-bit) to any
//! element width `bit_width` in `1..=64` (8-bit FP8/INT8, 12-bit, 16-bit
//! BF16/FP16/INT16, 24-bit, 32-bit FP32/INT32, 64-bit FP64/INT64, etc.).
//!
//! Each `bit_width`-bit value is partitioned MSB-first into planes of at most
//! 8 bits (`[8, 8, ..., rem]`). For each plane independently, the encoder
//! measures its symbol distribution and automatically selects the most compact
//! lossless representation:
//!
//! - [`PlaneEncoding::Constant`] — all values in the plane are identical (0 payload bytes).
//! - [`PlaneEncoding::Huffman`] — canonical length-limited Huffman (`MAX_LEN = 12`),
//!   cut into independent `block_size`-element blocks on `u32` word boundaries.
//! - [`PlaneEncoding::Raw`] — raw bits packed at the plane's exact width (byte-aligned
//!   when the plane is 8 bits wide).
//!
//! Packed byte buffers use LSB-first bit packing, which is byte-for-byte
//! identical to native little-endian layout for every multiple of 8 bits
//! (`8, 16, 24, 32, 40, 48, 56, 64`).

use anyhow::{Result, bail, ensure};
use rayon::prelude::*;

use crate::bits::{BitReader, BitWriter};
use crate::codec::{DEFAULT_BLOCK_SIZE, n_blocks};
use crate::huffman::{Codebook, MAX_LEN, code_lengths};

/// Bit width in bits for standard `.safetensors` dtypes.
pub fn dtype_bit_width(dtype: &str) -> Option<u8> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Some(8),
        "BF16" | "F16" | "I16" | "U16" => Some(16),
        "F32" | "I32" | "U32" => Some(32),
        "F64" | "I64" | "U64" => Some(64),
        _ => None,
    }
}

/// Number of bytes required to store `n` elements packed at `bit_width` bits each.
pub fn packed_bytes(n: u64, bit_width: u8) -> usize {
    ((n as u128 * bit_width as u128).div_ceil(8)) as usize
}

/// Bit slice of an element: `[bit_offset .. bit_offset + bit_width)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneSpec {
    pub bit_offset: u8,
    pub bit_width: u8,
}

/// Partition `bit_width` (1..=64) into MSB-first planes of at most 8 bits.
///
/// MSB-first keeps sign and exponent bits together in the top plane(s) even
/// for non-byte-aligned widths like 10-bit (`[8, 2]`) or 12-bit (`[8, 4]`).
pub fn plan_planes(bit_width: u8) -> Result<Vec<PlaneSpec>> {
    ensure!((1..=64).contains(&bit_width), "bit_width must be in 1..=64, got {bit_width}");
    let mut planes = Vec::with_capacity((bit_width as usize).div_ceil(8));
    let mut rem = bit_width;
    while rem > 0 {
        let w = rem.min(8);
        rem -= w;
        planes.push(PlaneSpec { bit_offset: rem, bit_width: w });
    }
    Ok(planes)
}

/// Owned encoded data for a single bit plane.
#[derive(Clone, Debug)]
pub enum EncodedPlane {
    Constant {
        spec: PlaneSpec,
        value: u8,
    },
    Raw {
        spec: PlaneSpec,
        /// Packed LSB-first at `spec.bit_width` bits per element.
        data: Vec<u8>,
    },
    Huffman {
        spec: PlaneSpec,
        lengths: [u8; 256],
        /// `n_blocks + 1` word offsets into `stream`.
        offsets: Vec<u32>,
        stream: Vec<u32>,
    },
}

impl EncodedPlane {
    pub fn spec(&self) -> PlaneSpec {
        match *self {
            Self::Constant { spec, .. } | Self::Raw { spec, .. } | Self::Huffman { spec, .. } => {
                spec
            }
        }
    }

    pub fn encoded_bytes(&self) -> u64 {
        match self {
            Self::Constant { .. } => 1,
            Self::Raw { data, .. } => data.len() as u64,
            Self::Huffman { offsets, stream, .. } => {
                (offsets.len() * 4 + stream.len() * 4 + 256) as u64
            }
        }
    }
}

/// Borrowed view of a single encoded plane, for zero-copy decoding from mmap.
#[derive(Clone, Copy, Debug)]
pub enum PlaneView<'a> {
    Constant {
        spec: PlaneSpec,
        value: u8,
    },
    Raw {
        spec: PlaneSpec,
        data: &'a [u8],
    },
    Huffman {
        spec: PlaneSpec,
        lengths: &'a [u8; 256],
        offsets: &'a [u32],
        stream: &'a [u32],
    },
}

impl<'a> PlaneView<'a> {
    pub fn spec(&self) -> PlaneSpec {
        match *self {
            Self::Constant { spec, .. } | Self::Raw { spec, .. } | Self::Huffman { spec, .. } => {
                spec
            }
        }
    }
}

impl EncodedPlane {
    pub fn view(&self) -> PlaneView<'_> {
        match self {
            Self::Constant { spec, value } => PlaneView::Constant { spec: *spec, value: *value },
            Self::Raw { spec, data } => PlaneView::Raw { spec: *spec, data },
            Self::Huffman { spec, lengths, offsets, stream } => {
                PlaneView::Huffman { spec: *spec, lengths, offsets, stream }
            }
        }
    }
}

/// Owned encoded representation of `n` values of width `bit_width` (1..=64).
#[derive(Clone, Debug)]
pub struct EncodedVarBit {
    pub n: u64,
    pub bit_width: u8,
    pub block_size: u32,
    pub planes: Vec<EncodedPlane>,
}

impl EncodedVarBit {
    pub fn encoded_bytes(&self) -> u64 {
        self.planes.iter().map(EncodedPlane::encoded_bytes).sum()
    }

    pub fn view(&self) -> VarBitView<'_> {
        VarBitView {
            n: self.n,
            bit_width: self.bit_width,
            block_size: self.block_size,
            planes: self.planes.iter().map(EncodedPlane::view).collect(),
        }
    }
}

/// Borrowed view for decoding directly from memory-mapped `.amaf` sections.
#[derive(Clone, Debug)]
pub struct VarBitView<'a> {
    pub n: u64,
    pub bit_width: u8,
    pub block_size: u32,
    pub planes: Vec<PlaneView<'a>>,
}

/// Read element `elem_idx` (width `bit_width` in `1..=64`) from an LSB-first packed buffer.
#[inline]
pub fn read_packed_elem(data: &[u8], elem_idx: usize, bit_width: u8) -> u64 {
    let w = bit_width as usize;
    let bit_pos = elem_idx * w;
    let byte_pos = bit_pos >> 3;
    let bit_off = bit_pos & 7;

    let avail = (data.len() - byte_pos).min(8);
    let mut tmp = [0u8; 8];
    tmp[..avail].copy_from_slice(&data[byte_pos..byte_pos + avail]);
    let mut val = u64::from_le_bytes(tmp) >> bit_off;
    if bit_off + w > 64 {
        val |= (data[byte_pos + 8] as u64) << (64 - bit_off);
    }
    if w < 64 {
        val &= (1u64 << w) - 1;
    }
    val
}

/// Write element `elem_idx` (width `bit_width` in `1..=64`) into a zeroed LSB-first packed buffer.
#[inline]
pub fn write_packed_elem_or(out: &mut [u8], elem_idx: usize, bit_width: u8, val: u64) {
    let w = bit_width as usize;
    let masked = if w < 64 { val & ((1u64 << w) - 1) } else { val };
    if masked == 0 {
        return;
    }
    let bit_pos = elem_idx * w;
    let byte_pos = bit_pos >> 3;
    let bit_off = bit_pos & 7;

    let shifted = (masked as u128) << bit_off;
    let bytes_needed = (bit_off + w).div_ceil(8);
    let src = shifted.to_le_bytes();
    for b in 0..bytes_needed {
        out[byte_pos + b] |= src[b];
    }
}

/// Extract the plane symbol (`0..(1 << spec.bit_width)`) from a full element value.
#[inline]
fn extract_plane_sym(val: u64, spec: PlaneSpec) -> u8 {
    let mask = ((1u16 << spec.bit_width) - 1) as u64;
    ((val >> spec.bit_offset) & mask) as u8
}

/// Compute per-plane 256-bin histograms over packed data in a single parallel pass.
pub fn plane_histograms_packed(data: &[u8], n: u64, bit_width: u8) -> Result<Vec<(PlaneSpec, [u64; 256])>> {
    let planes = plan_planes(bit_width)?;
    let expected = packed_bytes(n, bit_width);
    ensure!(
        data.len() == expected,
        "packed buffer length {} != expected {} for {n} elements of {bit_width} bits",
        data.len(),
        expected
    );
    let n_usize = n as usize;
    let n_planes = planes.len();
    if n_usize == 0 {
        return Ok(planes.into_iter().map(|s| (s, [0u64; 256])).collect());
    }

    let hists: Vec<[u64; 256]> = if bit_width % 8 == 0 {
        let stride = (bit_width / 8) as usize;
        let chunk_elems = (1 << 18) / stride.max(1);
        let chunk_bytes = chunk_elems.max(1) * stride;
        data.par_chunks(chunk_bytes)
            .map(|chunk| {
                let mut h = vec![[0u64; 256]; n_planes];
                for elem in chunk.chunks_exact(stride) {
                    for (p, spec) in planes.iter().enumerate() {
                        let byte_idx = (spec.bit_offset / 8) as usize;
                        h[p][elem[byte_idx] as usize] += 1;
                    }
                }
                h
            })
            .reduce(
                || vec![[0u64; 256]; n_planes],
                |mut a, b| {
                    for p in 0..n_planes {
                        for s in 0..256 {
                            a[p][s] += b[p][s];
                        }
                    }
                    a
                },
            )
    } else {
        let chunk_elems = 1usize << 16;
        let n_chunks = n_usize.div_ceil(chunk_elems);
        (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * chunk_elems;
                let end = (start + chunk_elems).min(n_usize);
                let mut h = vec![[0u64; 256]; n_planes];
                for i in start..end {
                    let v = read_packed_elem(data, i, bit_width);
                    for (p, &spec) in planes.iter().enumerate() {
                        h[p][extract_plane_sym(v, spec) as usize] += 1;
                    }
                }
                h
            })
            .reduce(
                || vec![[0u64; 256]; n_planes],
                |mut a, b| {
                    for p in 0..n_planes {
                        for s in 0..256 {
                            a[p][s] += b[p][s];
                        }
                    }
                    a
                },
            )
    };

    Ok(planes.into_iter().zip(hists).collect())
}

/// Encode a single plane from a byte-aligned input buffer (`bit_width % 8 == 0`).
fn encode_plane_byte_aligned(
    data: &[u8],
    n: u64,
    stride: usize,
    spec: PlaneSpec,
    hist: &[u64; 256],
    block_size: u32,
) -> Result<EncodedPlane> {
    let byte_idx = (spec.bit_offset / 8) as usize;
    let raw_bytes = n;

    // 1. Constant check (0 or 1 distinct symbol).
    let mut distinct = 0usize;
    let mut last_sym = 0u8;
    for (s, &c) in hist.iter().enumerate() {
        if c > 0 {
            distinct += 1;
            last_sym = s as u8;
            if distinct > 1 {
                break;
            }
        }
    }
    if distinct <= 1 {
        return Ok(EncodedPlane::Constant { spec, value: last_sym });
    }

    // 2. Check if Huffman beats raw.
    let lengths = code_lengths(hist, MAX_LEN);
    let cb = Codebook::from_lengths(&lengths)?;
    let nb = n_blocks(n, block_size) as u64;
    let est_stream_bytes = cb.cost(hist).div_ceil(8) + nb * 4;
    let est_total = est_stream_bytes + (nb + 1) * 4 + 256;

    if est_total < raw_bytes {
        let blocks: Vec<Vec<u32>> = data
            .par_chunks(block_size as usize * stride)
            .map(|chunk| {
                let mut w = BitWriter::with_capacity(chunk.len() / (stride * 4).max(1));
                for elem in chunk.chunks_exact(stride) {
                    let s = elem[byte_idx] as usize;
                    w.put(cb.codes[s] as u32, cb.lengths[s] as u32);
                }
                w.finish()
            })
            .collect();

        let mut offsets = Vec::with_capacity(blocks.len() + 1);
        let mut total_words: u64 = 0;
        offsets.push(0);
        for b in &blocks {
            total_words += b.len() as u64;
            ensure!(total_words <= u32::MAX as u64, "plane stream exceeds 16 GiB");
            offsets.push(total_words as u32);
        }
        let actual_total = total_words * 4 + (offsets.len() as u64) * 4 + 256;
        if actual_total < raw_bytes {
            let mut stream = Vec::with_capacity(total_words as usize);
            for b in &blocks {
                stream.extend_from_slice(b);
            }
            return Ok(EncodedPlane::Huffman { spec, lengths, offsets, stream });
        }
    }

    // 3. Raw plane (1 byte per element).
    let raw: Vec<u8> = data
        .par_chunks(stride)
        .map(|elem| elem[byte_idx])
        .collect();
    Ok(EncodedPlane::Raw { spec, data: raw })
}

/// Encode a single plane from an arbitrary bit-width packed buffer.
fn encode_plane_general(
    data: &[u8],
    n: u64,
    bit_width: u8,
    spec: PlaneSpec,
    hist: &[u64; 256],
    block_size: u32,
) -> Result<EncodedPlane> {
    let raw_bytes = packed_bytes(n, spec.bit_width) as u64;
    let n_usize = n as usize;

    // 1. Constant check.
    let mut distinct = 0usize;
    let mut last_sym = 0u8;
    for (s, &c) in hist.iter().enumerate() {
        if c > 0 {
            distinct += 1;
            last_sym = s as u8;
            if distinct > 1 {
                break;
            }
        }
    }
    if distinct <= 1 {
        return Ok(EncodedPlane::Constant { spec, value: last_sym });
    }

    // 2. Check if Huffman beats raw.
    let lengths = code_lengths(hist, MAX_LEN);
    let cb = Codebook::from_lengths(&lengths)?;
    let nb = n_blocks(n, block_size);
    let est_stream_bytes = cb.cost(hist).div_ceil(8) + nb as u64 * 4;
    let est_total = est_stream_bytes + (nb as u64 + 1) * 4 + 256;

    if est_total < raw_bytes {
        let bs = block_size as usize;
        let blocks: Vec<Vec<u32>> = (0..nb)
            .into_par_iter()
            .map(|b| {
                let start = b * bs;
                let end = (start + bs).min(n_usize);
                let mut w = BitWriter::with_capacity((end - start) / 4);
                for i in start..end {
                    let s = extract_plane_sym(read_packed_elem(data, i, bit_width), spec) as usize;
                    w.put(cb.codes[s] as u32, cb.lengths[s] as u32);
                }
                w.finish()
            })
            .collect();

        let mut offsets = Vec::with_capacity(blocks.len() + 1);
        let mut total_words: u64 = 0;
        offsets.push(0);
        for b in &blocks {
            total_words += b.len() as u64;
            ensure!(total_words <= u32::MAX as u64, "plane stream exceeds 16 GiB");
            offsets.push(total_words as u32);
        }
        let actual_total = total_words * 4 + (offsets.len() as u64) * 4 + 256;
        if actual_total < raw_bytes {
            let mut stream = Vec::with_capacity(total_words as usize);
            for b in &blocks {
                stream.extend_from_slice(b);
            }
            return Ok(EncodedPlane::Huffman { spec, lengths, offsets, stream });
        }
    }

    // 3. Raw plane packed at `spec.bit_width` bits per element.
    let mut raw = vec![0u8; raw_bytes as usize];
    if spec.bit_width == 8 {
        raw.par_iter_mut().enumerate().for_each(|(i, dst)| {
            *dst = extract_plane_sym(read_packed_elem(data, i, bit_width), spec);
        });
    } else {
        for i in 0..n_usize {
            let s = extract_plane_sym(read_packed_elem(data, i, bit_width), spec) as u64;
            write_packed_elem_or(&mut raw, i, spec.bit_width, s);
        }
    }
    Ok(EncodedPlane::Raw { spec, data: raw })
}

/// Encode `n` values packed LSB-first at `bit_width` (`1..=64`) bits per value.
pub fn encode_packed(
    data: &[u8],
    n: u64,
    bit_width: u8,
    block_size: u32,
) -> Result<EncodedVarBit> {
    ensure!(block_size > 0, "block_size must be > 0");
    let plane_hists = plane_histograms_packed(data, n, bit_width)?;
    let mut planes = Vec::with_capacity(plane_hists.len());
    if bit_width % 8 == 0 {
        let stride = (bit_width / 8) as usize;
        for (spec, hist) in &plane_hists {
            planes.push(encode_plane_byte_aligned(data, n, stride, *spec, hist, block_size)?);
        }
    } else {
        for (spec, hist) in &plane_hists {
            planes.push(encode_plane_general(data, n, bit_width, *spec, hist, block_size)?);
        }
    }
    Ok(EncodedVarBit { n, bit_width, block_size, planes })
}

/// Convenience encoder for byte-aligned widths (`8, 16, 24, 32, 40, 48, 56, 64`).
pub fn encode_bytes(data: &[u8], bit_width: u8, block_size: u32) -> Result<EncodedVarBit> {
    ensure!(
        (8..=64).contains(&bit_width) && bit_width % 8 == 0,
        "encode_bytes requires a multiple-of-8 bit_width in 8..=64, got {bit_width}"
    );
    let stride = (bit_width / 8) as usize;
    ensure!(
        data.len().is_multiple_of(stride),
        "byte length {} is not a multiple of {} bytes ({bit_width} bits)",
        data.len(),
        stride
    );
    let n = (data.len() / stride) as u64;
    encode_packed(data, n, bit_width, block_size)
}

/// Convenience encoder for unpacked `u64` values (each masked to its low `bit_width` bits).
pub fn encode_u64(values: &[u64], bit_width: u8, block_size: u32) -> Result<EncodedVarBit> {
    ensure!((1..=64).contains(&bit_width), "bit_width must be in 1..=64, got {bit_width}");
    let n = values.len() as u64;
    let mut packed = vec![0u8; packed_bytes(n, bit_width)];
    for (i, &v) in values.iter().enumerate() {
        write_packed_elem_or(&mut packed, i, bit_width, v);
    }
    encode_packed(&packed, n, bit_width, block_size)
}

/// Decode one plane's block `b` (`count` elements starting at global element `elem_start`)
/// into `syms[..count]`.
fn decode_plane_block(
    plane: &PlaneView<'_>,
    cb: Option<&Codebook>,
    b: usize,
    elem_start: usize,
    syms: &mut [u8],
) -> Result<()> {
    match *plane {
        PlaneView::Constant { value, .. } => {
            syms.fill(value);
        }
        PlaneView::Raw { spec, data } => {
            if spec.bit_width == 8 {
                syms.copy_from_slice(&data[elem_start..elem_start + syms.len()]);
            } else {
                for (i, dst) in syms.iter_mut().enumerate() {
                    *dst = read_packed_elem(data, elem_start + i, spec.bit_width) as u8;
                }
            }
        }
        PlaneView::Huffman { offsets, stream, .. } => {
            let cb = cb.expect("codebook built for Huffman plane");
            let (s, e) = (offsets[b] as usize, offsets[b + 1] as usize);
            if s > e || e > stream.len() {
                bail!("corrupt offset table at block {b}");
            }
            let mut r = BitReader::new(&stream[s..e]);
            for dst in syms.iter_mut() {
                let entry = cb.lut[r.peek(MAX_LEN) as usize];
                let len = (entry >> 8) as u32;
                if len == 0 {
                    bail!("invalid Huffman code in block {b}");
                }
                r.consume(len);
                *dst = entry as u8;
            }
        }
    }
    Ok(())
}

/// Validate a [`VarBitView`] and build codebooks for its Huffman planes.
fn prepare_decode(v: &VarBitView<'_>) -> Result<Vec<Option<Codebook>>> {
    ensure!((1..=64).contains(&v.bit_width), "bit_width must be in 1..=64, got {}", v.bit_width);
    ensure!(v.block_size > 0, "block_size must be > 0");
    let nb = n_blocks(v.n, v.block_size);
    let mut covered_mask: u64 = 0;
    let mut codebooks = Vec::with_capacity(v.planes.len());

    for plane in &v.planes {
        let spec = plane.spec();
        ensure!((1..=8).contains(&spec.bit_width), "plane bit_width {} out of 1..=8", spec.bit_width);
        ensure!(
            spec.bit_offset as u32 + spec.bit_width as u32 <= v.bit_width as u32,
            "plane [{}, +{}) exceeds element bit_width {}",
            spec.bit_offset,
            spec.bit_width,
            v.bit_width
        );
        let plane_mask = (((1u16 << spec.bit_width) - 1) as u64) << spec.bit_offset;
        ensure!(covered_mask & plane_mask == 0, "overlapping bit planes");
        covered_mask |= plane_mask;

        match plane {
            PlaneView::Constant { value, .. } => {
                if spec.bit_width < 8 {
                    ensure!((*value as u16) < (1u16 << spec.bit_width), "constant value out of plane range");
                }
                codebooks.push(None);
            }
            PlaneView::Raw { data, .. } => {
                let expected = packed_bytes(v.n, spec.bit_width);
                ensure!(
                    data.len() == expected,
                    "raw plane length {} != expected {expected}",
                    data.len()
                );
                codebooks.push(None);
            }
            PlaneView::Huffman { lengths, offsets, .. } => {
                ensure!(offsets.len() == nb + 1, "offset table size mismatch");
                codebooks.push(Some(Codebook::from_lengths(lengths)?));
            }
        }
    }

    let full_mask = if v.bit_width == 64 { u64::MAX } else { (1u64 << v.bit_width) - 1 };
    ensure!(covered_mask == full_mask, "planes do not cover all {} bits", v.bit_width);
    Ok(codebooks)
}

/// Decode into `out` (LSB-first packed bytes, length `packed_bytes(v.n, v.bit_width)`).
pub fn decode_packed(v: &VarBitView<'_>, out: &mut [u8]) -> Result<()> {
    let expected = packed_bytes(v.n, v.bit_width);
    ensure!(out.len() == expected, "output size {} != expected {expected}", out.len());
    let codebooks = prepare_decode(v)?;
    if v.n == 0 {
        return Ok(());
    }

    let bs = v.block_size as usize;
    let n_usize = v.n as usize;

    // Fast path: byte-aligned element width (8, 16, 24, 32, 40, 48, 56, 64) with byte-aligned planes.
    let all_byte_planes = v.bit_width % 8 == 0
        && v.planes.iter().all(|p| p.spec().bit_width == 8 && p.spec().bit_offset % 8 == 0);
    if all_byte_planes {
        let stride = (v.bit_width / 8) as usize;
        return out.par_chunks_mut(bs * stride).enumerate().try_for_each(|(b, chunk)| {
            let elem_start = b * bs;
            let count = chunk.len() / stride;
            let mut syms = vec![0u8; count];
            for (p, plane) in v.planes.iter().enumerate() {
                decode_plane_block(plane, codebooks[p].as_ref(), b, elem_start, &mut syms)?;
                let byte_idx = (plane.spec().bit_offset / 8) as usize;
                for (i, dst) in chunk.chunks_exact_mut(stride).enumerate() {
                    dst[byte_idx] = syms[i];
                }
            }
            Ok(())
        });
    }

    // General path for arbitrary bit widths (1..=64).
    out.fill(0);
    let block_bits = bs * v.bit_width as usize;
    if block_bits % 8 == 0 {
        let block_bytes = block_bits / 8;
        out.par_chunks_mut(block_bytes).enumerate().try_for_each(|(b, chunk)| {
            let elem_start = b * bs;
            let count = (n_usize - elem_start).min(bs);
            let mut vals = vec![0u64; count];
            let mut syms = vec![0u8; count];
            for (p, plane) in v.planes.iter().enumerate() {
                decode_plane_block(plane, codebooks[p].as_ref(), b, elem_start, &mut syms)?;
                let shift = plane.spec().bit_offset;
                for i in 0..count {
                    vals[i] |= (syms[i] as u64) << shift;
                }
            }
            for (i, &val) in vals.iter().enumerate() {
                write_packed_elem_or(chunk, i, v.bit_width, val);
            }
            Ok(())
        })
    } else {
        // Rare case: non-byte-aligned block boundary (e.g., odd block_size with 12-bit elements).
        let nb = n_blocks(v.n, v.block_size);
        let decoded_blocks: Vec<Vec<u64>> = (0..nb)
            .into_par_iter()
            .map(|b| -> Result<Vec<u64>> {
                let elem_start = b * bs;
                let count = (n_usize - elem_start).min(bs);
                let mut vals = vec![0u64; count];
                let mut syms = vec![0u8; count];
                for (p, plane) in v.planes.iter().enumerate() {
                    decode_plane_block(plane, codebooks[p].as_ref(), b, elem_start, &mut syms)?;
                    let shift = plane.spec().bit_offset;
                    for i in 0..count {
                        vals[i] |= (syms[i] as u64) << shift;
                    }
                }
                Ok(vals)
            })
            .collect::<Result<_>>()?;
        for (b, vals) in decoded_blocks.iter().enumerate() {
            let elem_start = b * bs;
            for (i, &val) in vals.iter().enumerate() {
                write_packed_elem_or(out, elem_start + i, v.bit_width, val);
            }
        }
        Ok(())
    }
}

/// Decode directly into unpacked `u64` values (`out.len() == v.n`).
pub fn decode_u64(v: &VarBitView<'_>, out: &mut [u64]) -> Result<()> {
    ensure!(out.len() as u64 == v.n, "output length {} != {}", out.len(), v.n);
    let codebooks = prepare_decode(v)?;
    if v.n == 0 {
        return Ok(());
    }
    let bs = v.block_size as usize;
    out.par_chunks_mut(bs).enumerate().try_for_each(|(b, chunk)| {
        let elem_start = b * bs;
        let count = chunk.len();
        chunk.fill(0);
        let mut syms = vec![0u8; count];
        for (p, plane) in v.planes.iter().enumerate() {
            decode_plane_block(plane, codebooks[p].as_ref(), b, elem_start, &mut syms)?;
            let shift = plane.spec().bit_offset;
            for i in 0..count {
                chunk[i] |= (syms[i] as u64) << shift;
            }
        }
        Ok(())
    })
}

/// Convenience wrapper using [`DEFAULT_BLOCK_SIZE`].
pub fn encode_bytes_default(data: &[u8], bit_width: u8) -> Result<EncodedVarBit> {
    encode_bytes(data, bit_width, DEFAULT_BLOCK_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng_gaussian(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed | 1;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let (u1, u2) = (next().max(1e-300), next());
                (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * 0.02
            })
            .collect()
    }

    #[test]
    fn roundtrip_every_bit_width_1_to_64() {
        let n = 1027usize;
        let gs = prng_gaussian(n, 12345);
        for bw in 1u8..=64 {
            let mask = if bw == 64 { u64::MAX } else { (1u64 << bw) - 1 };
            let values: Vec<u64> = gs
                .iter()
                .enumerate()
                .map(|(i, &g)| {
                    // Mix skewed float-like top bits and pseudo-random low bits.
                    let bits = g.to_bits();
                    let shifted = if bw >= 12 {
                        bits >> (64 - bw)
                    } else {
                        ((g * 200.0).round() as i64 as u64).wrapping_add((i & 1) as u64)
                    };
                    shifted & mask
                })
                .collect();

            // Test u64 API with default and non-byte-aligned block sizes.
            for bs in [DEFAULT_BLOCK_SIZE, 256, 73] {
                let enc = encode_u64(&values, bw, bs).unwrap();
                let mut out_u64 = vec![0u64; n];
                decode_u64(&enc.view(), &mut out_u64).unwrap();
                assert_eq!(out_u64, values, "u64 roundtrip failed for bw={bw}, bs={bs}");

                let mut packed_in = vec![0u8; packed_bytes(n as u64, bw)];
                for (i, &v) in values.iter().enumerate() {
                    write_packed_elem_or(&mut packed_in, i, bw, v);
                }
                let enc_p = encode_packed(&packed_in, n as u64, bw, bs).unwrap();
                let mut packed_out = vec![0u8; packed_in.len()];
                decode_packed(&enc_p.view(), &mut packed_out).unwrap();
                assert_eq!(packed_out, packed_in, "packed roundtrip failed for bw={bw}, bs={bs}");
            }
        }
    }

    #[test]
    fn compression_ratios_8_12_16_32_64() {
        let n = 65_536usize;
        let gs = prng_gaussian(n, 42);

        // 8-bit INT8 Gaussian weights
        let i8_bytes: Vec<u8> = gs
            .iter()
            .map(|&g| (g * 500.0).clamp(-127.0, 127.0).round() as i8 as u8)
            .collect();
        let enc8 = encode_bytes(&i8_bytes, 8, DEFAULT_BLOCK_SIZE).unwrap();
        let mut dec8 = vec![0u8; i8_bytes.len()];
        decode_packed(&enc8.view(), &mut dec8).unwrap();
        assert_eq!(dec8, i8_bytes);
        let r8 = enc8.encoded_bytes() as f64 / i8_bytes.len() as f64;
        assert!(r8 < 0.75, "8-bit ratio {r8}");

        // 12-bit float-like (top 12 bits of f32)
        let v12: Vec<u64> = gs.iter().map(|&g| ((g as f32).to_bits() >> 20) as u64).collect();
        let enc12 = encode_u64(&v12, 12, DEFAULT_BLOCK_SIZE).unwrap();
        let mut dec12 = vec![0u64; n];
        decode_u64(&enc12.view(), &mut dec12).unwrap();
        assert_eq!(dec12, v12);
        let r12 = enc12.encoded_bytes() as f64 / packed_bytes(n as u64, 12) as f64;
        assert!(r12 < 0.65, "12-bit ratio {r12}");

        // 16-bit BF16
        let bf16_bytes: Vec<u8> = gs
            .iter()
            .flat_map(|&g| (((g as f32).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let enc16 = encode_bytes(&bf16_bytes, 16, DEFAULT_BLOCK_SIZE).unwrap();
        let mut dec16 = vec![0u8; bf16_bytes.len()];
        decode_packed(&enc16.view(), &mut dec16).unwrap();
        assert_eq!(dec16, bf16_bytes);
        let r16 = enc16.encoded_bytes() as f64 / bf16_bytes.len() as f64;
        assert!(r16 < 0.72, "16-bit BF16 ratio {r16}");

        // 32-bit F32
        let f32_bytes: Vec<u8> = gs.iter().flat_map(|&g| (g as f32).to_le_bytes()).collect();
        let enc32 = encode_bytes(&f32_bytes, 32, DEFAULT_BLOCK_SIZE).unwrap();
        let mut dec32 = vec![0u8; f32_bytes.len()];
        decode_packed(&enc32.view(), &mut dec32).unwrap();
        assert_eq!(dec32, f32_bytes);
        let r32 = enc32.encoded_bytes() as f64 / f32_bytes.len() as f64;
        assert!(r32 < 0.86, "32-bit F32 ratio {r32}");

        // 32-bit BF16-promoted-to-F32 (lower 16 bits zero -> Constant planes!)
        let bf16_in_f32: Vec<u8> = gs
            .iter()
            .flat_map(|&g| ((g as f32).to_bits() & 0xFFFF_0000).to_le_bytes())
            .collect();
        let enc32_z = encode_bytes(&bf16_in_f32, 32, DEFAULT_BLOCK_SIZE).unwrap();
        let mut dec32_z = vec![0u8; bf16_in_f32.len()];
        decode_packed(&enc32_z.view(), &mut dec32_z).unwrap();
        assert_eq!(dec32_z, bf16_in_f32);
        let r32_z = enc32_z.encoded_bytes() as f64 / bf16_in_f32.len() as f64;
        assert!(r32_z < 0.36, "32-bit BF16-in-F32 ratio {r32_z}");

        // 64-bit F64
        let f64_bytes: Vec<u8> = gs.iter().flat_map(|&g| g.to_le_bytes()).collect();
        let enc64 = encode_bytes(&f64_bytes, 64, DEFAULT_BLOCK_SIZE).unwrap();
        let mut dec64 = vec![0u8; f64_bytes.len()];
        decode_packed(&enc64.view(), &mut dec64).unwrap();
        assert_eq!(dec64, f64_bytes);
        let r64 = enc64.encoded_bytes() as f64 / f64_bytes.len() as f64;
        assert!(r64 < 0.92, "64-bit F64 ratio {r64}");
    }

    #[test]
    fn edge_cases() {
        for bw in [1u8, 4, 7, 8, 12, 16, 24, 32, 64] {
            let enc_empty = encode_packed(&[], 0, bw, 64).unwrap();
            let mut out_empty = Vec::new();
            decode_packed(&enc_empty.view(), &mut out_empty).unwrap();

            // Constant all-ones value
            let mask = if bw == 64 { u64::MAX } else { (1u64 << bw) - 1 };
            let vals = vec![mask; 513];
            let enc = encode_u64(&vals, bw, 128).unwrap();
            assert!(enc.planes.iter().all(|p| matches!(p, EncodedPlane::Constant { .. })));
            let mut out = vec![0u64; 513];
            decode_u64(&enc.view(), &mut out).unwrap();
            assert_eq!(out, vals);
        }
    }
}
