//! Detectors on the stored sections of a coded `.amaf` tensor (AmaBits `amafDetectors.ts`, deep depth).

use std::collections::{HashMap, HashSet};
use std::hash::Hash;

use amafloat_core::bits::BitReader;
use amafloat_core::container::{AmafFile, Payload, PlanePayload, Section, TensorEntry};
use amafloat_core::huffman::{Codebook, MAX_LEN};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use super::arith::{Block, Matrix, row_picker};
use super::dtype::{Arith, dtype_of};
use super::exp_context::ExpContext;
use super::finding::{Draft, Tensor, finding};
use super::hilo::{ColPred, LoContext, LoResult, Winner};
use super::inter::Sketch;
use super::stats::*;
use super::{low_rank, quant_grid, row_sim};
use crate::report::Finding;

const LAGS: [usize; 5] = [2, 4, 8, 16, 32];
const MAX_HASHES: usize = 65536;
const MAX_ELEMS: usize = 262_144;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Stream,
    Offsets,
    RawPlane,
    Scales,
    UnitOffsets,
    ExcIdx,
    ExcVal,
    RawInner,
}

struct Sec<'a> {
    key: String,
    label: String,
    description: String,
    kind: Kind,
    data: Section,
    /// `(bit offset, bit width)` of the plane this section belongs to.
    bits: Option<(u8, u8)>,
    grid: Option<(usize, usize)>,
    /// Holds float values (scales, BF16 halves).
    float: bool,
    /// Huffman streams: code lengths, block offsets, block size and element count.
    stream: Option<(&'a [u8], Section, usize, usize)>,
}

impl<'a> Sec<'a> {
    fn new(key: &str, label: &str, description: String, kind: Kind, data: Section) -> Sec<'a> {
        Sec { key: key.into(), label: label.into(), description, kind, data, bits: None, grid: None, float: false, stream: None }
    }
}

fn plane_sections<'a>(planes: &'a [PlanePayload], block: u32, n: u64, grid: (usize, usize), prefix: &str, label: &str, out: &mut Vec<Sec<'a>>) {
    for p in planes {
        let (b0, width) = match p {
            PlanePayload::Constant { bit_offset, bit_width, .. }
            | PlanePayload::Raw { bit_offset, bit_width, .. }
            | PlanePayload::Huffman { bit_offset, bit_width, .. } => (*bit_offset, *bit_width),
        };
        let b1 = b0 + width - 1;
        let (tag, range) = if b0 == b1 { (format!("b{b0}"), format!("B{b0}")) } else { (format!("b{b0}_{b1}"), format!("B{b0}–{b1}")) };
        let key = format!("{prefix}{tag}");
        let named = |suffix: &str| if label.is_empty() { format!("{range} {suffix}") } else { format!("{label} {suffix}") };
        match p {
            PlanePayload::Raw { data, .. } => {
                let name = if label.is_empty() { format!("{range} (raw)") } else { format!("{label} {range}") };
                let mut s = Sec::new(&key, &name, format!("Raw {width}-bit plane covering bits {b0}..{b1}"), Kind::RawPlane, *data);
                s.bits = Some((b0, width));
                s.grid = (width == 8).then_some(grid);
                out.push(s);
            }
            PlanePayload::Huffman { lengths, offsets, stream, .. } => {
                let mut off =
                    Sec::new(&format!("{key}_off"), &named("off"), format!("Huffman block offsets (u32) for bits {b0}..{b1}"), Kind::Offsets, *offsets);
                off.bits = Some((b0, width));
                out.push(off);
                let mut s = Sec::new(&format!("{key}_stream"), &named("huff"), format!("Huffman bitstream for bits {b0}..{b1}"), Kind::Stream, *stream);
                s.bits = Some((b0, width));
                s.stream = Some((lengths, *offsets, block as usize, n as usize));
                out.push(s);
            }
            PlanePayload::Constant { .. } => {}
        }
    }
}

fn payload_sections<'a>(p: &'a Payload, grid: (usize, usize), out: &mut Vec<Sec<'a>>, wide: bool) {
    let (w, h) = grid;
    match p {
        // References to a base model: nothing here to scan without the base.
        Payload::Same { .. } | Payload::Delta { .. } => {}
        Payload::Raw { data } => {
            if wide {
                let mut s = Sec::new("inner_raw", "Inner BF16", "Raw BF16 high halves inside f32_wide".into(), Kind::RawInner, *data);
                (s.grid, s.float) = (Some(grid), true);
                out.push(s);
            }
        }
        Payload::Bf16HiHuff { n, block_size, lengths, offsets, stream, lo } => {
            let mut off = Sec::new("offsets", "Offsets", format!("Huffman block word offsets (u32, block={block_size})"), Kind::Offsets, *offsets);
            off.bits = Some((8, 8));
            out.push(off);
            let mut s = Sec::new("stream", "Stream (huff)", "Canonical Huffman stream for BF16 high bytes (bits 8..15)".into(), Kind::Stream, *stream);
            s.bits = Some((8, 8));
            s.stream = Some((lengths, *offsets, *block_size as usize, *n as usize));
            out.push(s);
            let mut l = Sec::new("lo", "Lo (raw)", "Raw BF16 low bytes (E0 + M6..M0)".into(), Kind::RawPlane, *lo);
            (l.bits, l.grid) = (Some((0, 8)), Some(grid));
            out.push(l);
        }
        Payload::VarBit { n, block_size, planes, .. } => plane_sections(planes, *block_size, *n, grid, "", "", out),
        // The stream switches tables per tile, so it has no single code to scan it with.
        Payload::TileBook { offsets, .. } => {
            out.push(Sec::new("offsets", "Offsets", "tile_book block word offsets (u32)".into(), Kind::Offsets, *offsets));
        }
        Payload::RowInt { n, layout, tile_h, rows, cols, unit_len, block_size, codes, scales, offsets, exc_idx, exc_val, .. } => {
            use amafloat_core::rowint::Layout;
            let (rows, cols, unit) = (*rows as usize, *cols as usize, (*unit_len as usize).max(1));
            let code_grid = if *layout == Layout::Col { (rows, cols) } else { (cols, rows) };
            plane_sections(codes, *block_size, *n, code_grid, "codes_", "Codes", out);
            let (grid, units) = match layout {
                Layout::Group => ((cols.div_ceil(unit), rows), cols.div_ceil(unit) * rows),
                Layout::Tile => {
                    let (a, b) = (cols.div_ceil(unit), rows.div_ceil(tile_h.unwrap_or(1) as usize));
                    ((a, b), a * b)
                }
                Layout::Row | Layout::Col => {
                    let units = if *layout == Layout::Row { rows } else { cols };
                    let width = units.clamp(1, 512);
                    ((width, units.div_ceil(width).max(1)), units)
                }
            };
            let name = match layout {
                Layout::Row => "row",
                Layout::Col => "col",
                Layout::Group => "group",
                Layout::Tile => "tile",
            };
            let mut s = Sec::new("scales", "Scales", format!("F32 per-{name} scales ({units} units)"), Kind::Scales, *scales);
            (s.grid, s.float) = (Some(grid), true);
            out.push(s);
            if let Some(o) = offsets {
                out.push(Sec::new("unit_offsets", "Offsets", "Per-unit i16 code offsets".into(), Kind::UnitOffsets, *o));
            }
            out.push(Sec::new("exc_idx", "Exc Idx", "Exception element indices (u32)".into(), Kind::ExcIdx, *exc_idx));
            let mut v = Sec::new("exc_val", "Exc Val", "Exception original BF16 values".into(), Kind::ExcVal, *exc_val);
            v.float = true;
            out.push(v);
        }
        Payload::F32Wide { inner, exc_idx, exc_lo, .. } => {
            payload_sections(inner, (w, h), out, true);
            out.push(Sec::new("exc_idx", "Exc Idx", "f32_wide exception indices (u32)".into(), Kind::ExcIdx, *exc_idx));
            out.push(Sec::new("exc_lo", "Exc Lo", "f32_wide non-zero low 16-bit halves".into(), Kind::ExcVal, *exc_lo));
        }
    }
}

fn words(data: &[u8]) -> Vec<u32> {
    data.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

/// Symbols `first..end` of a block-coded Huffman stream.
fn decode_range(stream: &[u32], offsets: &[u32], block: usize, cb: &Codebook, first: usize, end: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(end - first);
    for b in first / block..end.div_ceil(block) {
        let (s, e) = (*offsets.get(b).context("short offset table")? as usize, *offsets.get(b + 1).context("short offset table")? as usize);
        let mut r = BitReader::new(stream.get(s..e).context("corrupt offset table")?);
        for j in b * block..end.min((b + 1) * block) {
            let entry = cb.lut[r.peek(MAX_LEN) as usize];
            let len = u32::from(entry >> 8);
            ensure!(len > 0, "invalid Huffman code");
            r.consume(len);
            if j >= first {
                out.push(entry as u8);
            }
        }
    }
    Ok(out)
}

fn codebook(lengths: &[u8]) -> Result<Codebook> {
    Codebook::from_lengths(lengths.try_into().context("codebook must have 256 lengths")?)
}

/// Counts in first-seen order, as a JS `Map` iterates: the entropy sum depends on it.
struct Counter<K> {
    index: HashMap<K, usize>,
    counts: Vec<u32>,
}

impl<K: Hash + Eq> Counter<K> {
    fn new() -> Counter<K> {
        Counter { index: HashMap::new(), counts: Vec::new() }
    }

    fn add(&mut self, key: K) {
        let next = self.counts.len();
        let i = *self.index.entry(key).or_insert(next);
        if i == next {
            self.counts.push(0);
        }
        self.counts[i] += 1;
    }

    fn len(&self) -> usize {
        self.counts.len()
    }
}

/// Byte statistics of one plane or stream.
struct Bytes {
    hist: [u32; 256],
    markov: [u32; 256],
    markov_pairs: u64,
    samples: u64,
    zeros: u64,
    lag_match: [u64; 5],
    lag_total: [u64; 5],
    row_hashes: HashSet<u64>,
    rows_sampled: u64,
    row_dups: u64,
}

struct Amaf<'a> {
    t: &'a Tensor<'a>,
    file: &'a AmafFile,
    height: usize,
    width: usize,
    out: Vec<Finding>,
    sketch: Sketch,
}

fn pick_grid_width(len: usize, align: usize) -> usize {
    if align > 1 {
        let target = if len >= 256 { 256 } else { len };
        let aligned = target / align * align;
        return if aligned == 0 { align } else { aligned }.min(2048).max(align);
    }
    len.clamp(1, 1024)
}

/// The first 512×256 cells of the matrix in the decompressed view.
fn matrix_target(name: &str, mode: &str, height: usize, width: usize) -> Value {
    json!({ "tensorName": name, "ggufMode": "dequantized", "viewMode": { "kind": mode }, "row": 0, "col": 0,
        "region": { "row": 0, "col": 0, "height": height.min(256), "width": width.min(512) } })
}

impl<'a> Amaf<'a> {
    fn push(&mut self, draft: Draft) {
        self.out.extend(finding(self.t, draft));
    }

    fn data(&self, s: &Sec) -> Result<&'a [u8]> {
        self.file.bytes(s.data)
    }

    fn target(&self, s: &Sec) -> Value {
        let name = self.t.name;
        if s.kind == Kind::Scales {
            let (w, h) = s.grid.unwrap_or((1, 1));
            return json!({ "tensorName": name, "ggufMode": "scales", "viewMode": { "kind": "exp_value" }, "row": 0, "col": 0,
                "region": { "row": 0, "col": 0, "height": h.clamp(1, 256), "width": w.clamp(1, 512) } });
        }
        if s.float {
            return json!({ "tensorName": name, "ggufMode": format!("section:{}", s.key), "viewMode": { "kind": "exp_value" }, "row": 0, "col": 0 });
        }
        let len = s.data.len as usize;
        let align = if matches!(s.kind, Kind::Offsets | Kind::ExcIdx) { 4 } else { 1 };
        let w = s.grid.map_or_else(|| pick_grid_width(len, align), |g| g.0);
        let h = s.grid.map_or_else(|| len.max(1).div_ceil(w).max(1), |g| g.1);
        json!({ "tensorName": name, "ggufMode": format!("section:{}", s.key), "viewMode": { "kind": "raw_byte_value" }, "row": 0, "col": 0,
            "region": { "row": 0, "col": 0, "height": h.clamp(1, 256), "width": w.clamp(1, 512) } })
    }

    fn bit_target(&self, s: &Sec, index: usize) -> Value {
        let mut t = self.target(s);
        t["viewMode"] = json!({ "kind": "raw_byte_bit", "index": index });
        t
    }

    /// The fields every finding about one section starts from.
    fn draft(&self, s: &Sec, suffix: &str, family: String, detector: &'static str, category: &'static str) -> Draft {
        Draft {
            id: format!("{}:amaf:{}:{suffix}", self.t.name, s.key),
            family,
            partition: format!("{}:amaf:{}", self.t.name, s.key),
            detector,
            category,
            location: format!("{} · {}", self.t.name, s.label),
            baseline: s.data.len as f64,
            coverage: 1.0,
            target: self.target(s),
            ..Draft::default()
        }
    }

    fn byte_statistics(&self, s: &Sec) -> Result<(Bytes, usize)> {
        let data = self.data(s)?;
        let width = s.grid.map_or_else(|| pick_grid_width(data.len(), 1), |g| g.0).max(1);
        let raw = s.kind == Kind::RawPlane;
        let mut b = Bytes {
            hist: [0; 256],
            markov: [0; 256],
            markov_pairs: 0,
            samples: 0,
            zeros: 0,
            lag_match: [0; 5],
            lag_total: [0; 5],
            row_hashes: HashSet::new(),
            rows_sampled: 0,
            row_dups: 0,
        };
        let mut previous = None::<usize>;
        for row in data.chunks(width) {
            if raw && row.len() == width && b.row_hashes.len() < MAX_HASHES {
                b.rows_sampled += 1;
                b.row_dups += u64::from(!b.row_hashes.insert(hash_pair(row)));
            }
            for (c, &byte) in row.iter().enumerate() {
                b.hist[usize::from(byte)] += 1;
                b.zeros += u64::from(byte == 0);
                b.samples += 1;
                let nibble = usize::from(byte >> 4);
                if let Some(p) = previous {
                    b.markov[p * 16 + nibble] += 1;
                    b.markov_pairs += 1;
                }
                previous = Some(nibble);
                if !raw {
                    continue;
                }
                for (li, &lag) in LAGS.iter().enumerate() {
                    if c >= lag {
                        b.lag_total[li] += 1;
                        b.lag_match[li] += u64::from(byte == row[c - lag]);
                    }
                }
            }
        }
        Ok((b, data.len().div_ceil(width).max(1)))
    }

    fn byte_findings(&mut self, s: &Sec, b: &Bytes, total_rows: usize) {
        if b.samples < 64 {
            return;
        }
        let (name, enc, key, label) = (self.t.name, self.t.encoding, s.key.as_str(), s.label.as_str());
        let n = b.samples;
        let baseline = s.data.len as f64;
        let len = s.data.len as usize;
        let h = entropy(&b.hist, n);
        let unique = b.hist.iter().filter(|&&c| c > 0).count();
        let saved = 8.0 - h - RANS_LOSS;
        let is_stream = s.kind == Kind::Stream;
        let (entropy_detector, markov_detector) =
            if is_stream { ("amaf_stream_entropy", "amaf_stream_markov") } else { ("amaf_plane_entropy", "amaf_plane_markov") };
        let ln2 = std::f64::consts::LN_2;

        if saved > 0.03 {
            self.push(Draft {
                title: format!("{enc} {label} byte entropy {} / 8 bits", fixed(h, 3)),
                description: format!(
                    "{}. Only {unique}/256 byte values appear in {label}, leaving {} bits/byte recoverable via lossless entropy coding.",
                    s.description,
                    fixed(saved, 3)
                ),
                gross: saved / 8.0 * baseline,
                overhead: overhead(unique, baseline, 24.0, 2.0),
                overhead_note: format!("{unique}-symbol table + 4 B/64KB framing"),
                codec_hint: "Columnar rANS".into(),
                z: chi_to_z(2.0 * n as f64 * (8.0 - h).max(0.0) * ln2, (unique as f64 - 1.0).clamp(1.0, 255.0)),
                samples: n,
                method: "G-test vs Uniform(256)",
                metrics: json!({ "section": key, "entropyBits": fx(h, 4), "uniqueValues": unique, "savedBitsPerByte": fx(saved, 4) }),
                ..self.draft(
                    s,
                    "entropy",
                    format!("{entropy_detector}:{enc}:{key}"),
                    entropy_detector,
                    if key.starts_with("codes_") { "quant_code" } else { "structure" },
                )
            });
        }

        if b.markov_pairs > 512 {
            let mi = joint(&b.markov, 16, 16, b.markov_pairs).mi;
            if mi > 0.04 {
                self.push(Draft {
                    title: format!("{enc} {label} local Markov dependency"),
                    description: format!(
                        "Adjacent bytes in {label} share I={} bits (high-nibble order-1 Markov), indicating local context-coding / LZ potential.",
                        fixed(mi, 3)
                    ),
                    gross: (mi - RANS_LOSS).max(0.0) / 8.0 * baseline,
                    overhead: overhead(64, baseline, 64.0, 2.0),
                    overhead_note: "Order-1 context model + framing".into(),
                    codec_hint: "Order-1 rANS / LZ".into(),
                    z: chi_to_z(2.0 * b.markov_pairs as f64 * mi * ln2, 225.0),
                    samples: b.markov_pairs,
                    method: "G-test order-1 MI (df=225)",
                    metrics: json!({ "section": key, "miBits": fx(mi, 4) }),
                    additive: true,
                    ..self.draft(s, "markov", format!("{markov_detector}:{enc}:{key}"), markov_detector, "spatial")
                });
            }
        }
        if is_stream {
            return;
        }

        // Bit-plane bias and pairwise MI, from the byte histogram.
        let mut ones = [0u64; 8];
        let mut both = [0u64; 64];
        for (byte, &count) in b.hist.iter().enumerate() {
            for i in (0..8).filter(|i| byte >> i & 1 == 1) {
                ones[i] += u64::from(count);
                for j in (i + 1..8).filter(|j| byte >> j & 1 == 1) {
                    both[i * 8 + j] += u64::from(count);
                }
            }
        }
        let total = n as f64;
        let mut bias: Option<(usize, f64, f64)> = None;
        let (mut deviation, mut bias_saved) = (0f64, 0f64);
        let mut pair: Option<(usize, usize, f64)> = None;
        for i in 0..8 {
            let pi = ones[i] as f64 / total;
            let gain = (1.0 - binary_entropy(pi) - RANS_LOSS).max(0.0);
            if gain > 0.03 {
                bias_saved += gain;
                if (pi - 0.5).abs() > deviation {
                    deviation = (pi - 0.5).abs();
                    let p = pi.clamp(1e-9, 1.0 - 1e-9);
                    bias = Some((i, pi, 2.0 * total * (p * (p / 0.5).ln() + (1.0 - p) * ((1.0 - p) / 0.5).ln())));
                }
            }
            for j in i + 1..8 {
                let p11 = both[i * 8 + j] as f64 / total;
                let pj = ones[j] as f64 / total;
                let (p10, p01) = ((pi - p11).max(0.0), (pj - p11).max(0.0));
                let p00 = (1.0 - p11 - p10 - p01).max(0.0);
                let mi = [(p11, pi, pj), (p10, pi, 1.0 - pj), (p01, 1.0 - pi, pj), (p00, 1.0 - pi, 1.0 - pj)]
                    .iter()
                    .filter(|c| c.0 > 1e-12 && c.1 > 1e-12 && c.2 > 1e-12)
                    .fold(0.0, |mi, &(xy, x, y)| mi + xy * (xy / (x * y)).log2());
                if mi > pair.map_or(0.0, |p| p.2) {
                    pair = Some((i, j, mi));
                }
            }
        }

        if let Some((bit, ratio, g)) = bias.filter(|_| bias_saved > 0.08 && n >= 256) {
            let percent = fixed(ratio * 100.0, 1);
            self.push(Draft {
                title: format!("{enc} {label} biased bit planes (B{bit}={percent}%)"),
                description: format!("Bit plane B{bit} in {label} has {percent}% ones (vs 50%), allowing per-plane entropy coding."),
                location: format!("{name} · {label} · B{bit}"),
                gross: bias_saved / 8.0 * baseline,
                overhead: overhead(2, baseline, 24.0, 2.0),
                overhead_note: "Bit-plane coder table + framing".into(),
                codec_hint: "Bit-plane rANS / RLE".into(),
                z: chi_to_z(g, 1.0),
                samples: n,
                method: "G-test vs p=0.5",
                metrics: json!({ "section": key, "bit": format!("B{bit}"), "onesPct": format!("{}%", fixed(ratio * 100.0, 2)) }),
                target: self.bit_target(s, bit),
                ..self.draft(s, "bp_bias", format!("amaf_plane_bp_bias:{enc}:{key}"), "amaf_plane_bp_bias", "bit_plane")
            });
        }

        if let Some((i, j, mi)) = pair.filter(|p| p.2 > 0.03 && n >= 256) {
            self.push(Draft {
                title: format!("{enc} {label} coupled bits B{i} ↔ B{j}"),
                description: format!("Bits B{i} and B{j} in {label} share mutual information I={} bits/byte.", fixed(mi, 3)),
                location: format!("{name} · {label} · B{i} vs B{j}"),
                gross: (mi - RANS_LOSS).max(0.0) / 8.0 * baseline,
                overhead: overhead(4, baseline, 28.0, 2.0),
                overhead_note: "2-bit joint model + framing".into(),
                codec_hint: "XOR / Joint 2-bit rANS".into(),
                z: chi_to_z(2.0 * total * mi * ln2, 1.0),
                samples: n,
                method: "G-test mutual information (df=1)",
                metrics: json!({ "section": key, "pair": format!("B{i}↔B{j}"), "miBits": fx(mi, 4) }),
                target: self.bit_target(s, i),
                ..self.draft(s, "bp_mi", format!("amaf_plane_bp_mi:{enc}:{key}:B{i}_B{j}"), "amaf_plane_bp_mi", "bit_plane")
            });
        }

        let zero_share = b.zeros as f64 / total;
        if zero_share >= 0.05 {
            let gain = (8.0 * zero_share - binary_entropy(zero_share) - RANS_LOSS).max(0.0);
            self.push(Draft {
                title: format!("{enc} {label} {}% exact zeros", fixed(zero_share * 100.0, 1)),
                description: format!("{}% of bytes in {label} are 0x00, compressible with a 1-bit presence bitmap.", fixed(zero_share * 100.0, 1)),
                gross: gain / 8.0 * baseline,
                overhead: len.div_ceil(8) as f64 + 24.0,
                overhead_note: "1-bit sparsity bitmap".into(),
                codec_hint: "Bitmap sparsity".into(),
                z: (b.zeros as f64 * 10.0).sqrt(),
                samples: n,
                method: "Exact zero fraction",
                metrics: json!({ "section": key, "zeroPct": format!("{}%", fixed(zero_share * 100.0, 2)) }),
                ..self.draft(s, "zeros", format!("amaf_plane_zeros:{enc}:{key}"), "amaf_plane_zeros", "repetition")
            });
        }

        if b.rows_sampled >= 8 && b.row_dups >= 4 {
            let share = b.row_dups as f64 / b.rows_sampled as f64;
            self.push(Draft {
                title: format!("{enc} {label}: {}% duplicate rows", fixed(share * 100.0, 2)),
                description: format!("{} of {} sampled rows in {label} are exact duplicates.", b.row_dups, b.rows_sampled),
                location: format!("{name} · {label} ({total_rows} rows)"),
                gross: baseline * share,
                overhead: js_round(total_rows as f64 * share) * 4.0 + 32.0,
                overhead_note: "Duplicate row index map".into(),
                codec_hint: "Row deduplication".into(),
                z: (b.row_dups as f64 * 16.0).sqrt(),
                samples: b.rows_sampled,
                method: "Exact 64-bit row hash",
                metrics: json!({ "section": key, "dupRows": b.row_dups, "dupPct": format!("{}%", fixed(share * 100.0, 2)) }),
                ..self.draft(s, "dup_rows", format!("amaf_plane_dup_rows:{enc}:{key}"), "amaf_plane_dup_rows", "repetition")
            });
        }

        // Horizontal byte periodicity.
        let expected = b.hist.iter().filter(|&&c| c > 0).fold(0.0, |a, &c| a + (f64::from(c) / total).powi(2));
        let mut best: Option<(usize, f64, f64, u64)> = None;
        for ((&lag, &m), &pairs) in LAGS.iter().zip(&b.lag_match).zip(&b.lag_total) {
            if pairs < 256 {
                continue;
            }
            let rate = m as f64 / pairs as f64;
            let z = (rate - expected) / (expected * (1.0 - expected) / pairs as f64).max(1e-9).sqrt();
            if z > best.map_or(0.0, |x| x.2) && rate > expected + 0.05 {
                best = Some((lag, rate, z, pairs));
            }
        }
        if let Some((lag, rate, z, pairs)) = best.filter(|x| x.2 >= MIN_Z) {
            self.push(Draft {
                title: format!("{enc} {label} byte periodicity lag={lag} ({}%)", fixed(rate * 100.0, 1)),
                description: format!(
                    "Bytes in {label} repeat at lag {lag} well above chance ({}% vs {}%).",
                    fixed(rate * 100.0, 1),
                    fixed(expected * 100.0, 1)
                ),
                location: format!("{name} · {label} · lag {lag}"),
                gross: ((rate - expected) * (h - 1.0).max(0.0) - RANS_LOSS).max(0.0) / 8.0 * baseline,
                overhead: 32.0 + len.div_ceil(65536) as f64 * 4.0,
                overhead_note: "Period flag + framing".into(),
                codec_hint: "Periodic LZ / stride rANS".into(),
                z,
                samples: pairs,
                method: "Binomial Z-test vs indep.",
                metrics: json!({ "section": key, "lag": lag, "matchPct": format!("{}%", fixed(rate * 100.0, 2)) }),
                ..self.draft(s, &format!("period_{lag}"), format!("amaf_plane_period:{enc}:{key}:{lag}"), "amaf_plane_period", "periodicity")
            });
        }
    }

    fn offset_deltas(&mut self, s: &Sec) -> Result<()> {
        let values = words(self.data(s)?);
        if values.len() < 2 {
            return Ok(());
        }
        let (name, enc, label) = (self.t.name, self.t.encoding, s.label.as_str());
        let blocks = values.len() - 1;
        let mut deltas = Counter::new();
        values.windows(2).for_each(|w| deltas.add(w[1].wrapping_sub(w[0])));
        let h = entropy(&deltas.counts, blocks as u64);
        let saved = 32.0 - h - RANS_LOSS;
        if saved <= 1.0 || blocks < 8 {
            return Ok(());
        }
        let len = s.data.len as f64;
        let unique = deltas.len();
        self.push(Draft {
            title: format!("{enc} {label} block-length Δ {} / 32 bits", fixed(h, 2)),
            description: format!(
                "Storing consecutive block word-lengths instead of absolute u32 offsets drops entropy from 32 to {} bits/block ({unique} unique sizes).",
                fixed(h, 2)
            ),
            location: format!("{name} · {label}"),
            gross: saved / 32.0 * ((s.data.len / 4 - 1) * 4) as f64,
            overhead: overhead(unique.min(512), len, 24.0, 2.0),
            overhead_note: "Block-length delta table + framing".into(),
            codec_hint: "Delta-coded block offsets + rANS".into(),
            z: chi_to_z(2.0 * blocks as f64 * (32.0 - h) * std::f64::consts::LN_2, unique.clamp(1, 255) as f64),
            samples: blocks as u64,
            coverage: ((values.len() * 4) as f64 / len).min(1.0),
            method: "G-test vs Uniform(2^32)",
            metrics: json!({ "hDeltaBits": fx(h, 3), "uniqueDeltas": unique, "blocks": blocks }),
            ..self.draft(s, "delta", format!("amaf_offsets_delta:{enc}:{}", s.key), "amaf_offsets_delta", "structure")
        });
        Ok(())
    }

    fn scales(&mut self, s: &Sec) -> Result<()> {
        let values = words(self.data(s)?);
        let units = values.len();
        let (name, enc) = (self.t.name, self.t.encoding);
        let wanted = 128 - self.sketch.scales.len();
        self.sketch.scales.extend(values.iter().step_by((units / 128).max(1)).take(wanted).map(|&u| {
            let v = f32::from_bits(u);
            if v.is_finite() { f64::from(v) } else { 0.0 }
        }));
        self.sketch.has_scales = units >= 16;
        let width = s.grid.map_or(units.min(512), |g| g.0).max(1);
        let len = s.data.len as f64;
        let (mut counts, mut dh, mut dv) = (Counter::new(), Counter::new(), Counter::new());
        let mut ones = [0u64; 32];
        let mut previous = vec![0u32; width.min(4096)];
        for (i, &u) in values.iter().enumerate() {
            counts.add(u);
            (0..32).for_each(|b| ones[b] += u64::from(u >> b & 1));
            let ord = if u & 0x8000_0000 != 0 { !u } else { u ^ 0x8000_0000 };
            let col = i % width;
            if col >= previous.len() {
                continue;
            }
            let zigzag = |d: u32| {
                let d = d as i32;
                ((d << 1) ^ (d >> 31)) as u32
            };
            if col > 0 {
                dh.add(zigzag(ord.wrapping_sub(previous[col - 1])));
            }
            if i >= width {
                dv.add(zigzag(ord.wrapping_sub(previous[col])));
            }
            previous[col] = ord;
        }
        let h = entropy(&counts.counts, units as u64);
        let unique = counts.len();
        let ln2 = std::f64::consts::LN_2;

        let saved = 32.0 - h - RANS_LOSS;
        if saved > 0.25 {
            self.push(Draft {
                id: format!("{name}:amaf:scales:entropy"),
                title: format!("{enc} F32 scale entropy {} / 32 bits", fixed(h, 2)),
                description: format!("Only {unique} unique F32 scales appear across {} units.", commas(units as u64)),
                location: format!("{name} · Scales"),
                gross: saved / 32.0 * len,
                overhead: overhead(unique, len, 32.0, 4.0),
                overhead_note: format!("{unique}-entry F32 codebook + framing"),
                codec_hint: "Dictionary / rANS".into(),
                z: chi_to_z(2.0 * units as f64 * (32.0 - h) * ln2, unique.clamp(1, 255) as f64),
                samples: units as u64,
                method: "G-test vs Uniform(2^32)",
                metrics: json!({ "entropyBits": fx(h, 3), "uniqueScales": unique }),
                ..self.draft(s, "entropy", format!("amaf_scale_entropy:{enc}"), "amaf_scale_entropy", "scale")
            });
        }

        let sides = [
            (&dh, "delta_h", "amaf_scale_delta_h", "horizontal", "Adjacent horizontal", "Horiz.", "Delta table + framing", "hDeltaH"),
            (&dv, "delta_v", "amaf_scale_delta_v", "vertical", "Vertically adjacent", "Vert.", "Vertical Δ table + framing", "hDeltaV"),
        ];
        for (deltas, suffix, detector, side, adjacent, short, note, metric) in sides {
            let n: u64 = deltas.counts.iter().map(|&c| u64::from(c)).sum();
            if n < 32 {
                continue;
            }
            let hd = entropy(&deltas.counts, n);
            let gain = h - hd - RANS_LOSS;
            if gain <= 0.1 {
                continue;
            }
            let mut metrics = json!({ "hOrder0": fx(h, 3) });
            metrics[metric] = fx(hd, 3).into();
            self.push(Draft {
                id: format!("{name}:amaf:scales:{suffix}"),
                title: format!("{enc} {side} scale Δ −{} bits/scale", fixed(gain, 2)),
                description: format!("{adjacent} F32 scales drop entropy from {} to {} bits/scale.", fixed(h, 2), fixed(hd, 2)),
                location: format!("{name} · Scales · {side} Δ"),
                gross: gain / 32.0 * len,
                overhead: overhead(deltas.len().min(512), len, 28.0, 2.0),
                overhead_note: note.into(),
                codec_hint: format!("{short} Δ + rANS"),
                z: chi_to_z(2.0 * n as f64 * (h - hd) * ln2, deltas.len().clamp(1, 255) as f64),
                samples: n,
                method: "G-test Δ vs order-0",
                metrics,
                additive: true,
                ..self.draft(s, suffix, format!("{detector}:{enc}"), detector, "spatial")
            });
        }

        let dead = ones.iter().filter(|&&k| binary_entropy(k as f64 / units as f64) < 0.05).count();
        if dead >= 2 {
            let mut target = self.target(s);
            target["viewMode"] = json!({ "kind": "sign" });
            self.push(Draft {
                id: format!("{name}:amaf:scales:dead_bits"),
                title: format!("{enc} {dead} near-constant F32 scale bits"),
                description: format!("{dead} of 32 bits in F32 scales have H < 0.05 bits."),
                location: format!("{name} · Scales · bit planes"),
                gross: (dead as f64 * 0.95 - RANS_LOSS).max(0.0) / 32.0 * len,
                overhead: 24.0 + (s.data.len as usize).div_ceil(65536) as f64 * 4.0,
                overhead_note: "Bit-mask header + framing".into(),
                codec_hint: "Bit-mask stripping".into(),
                z: (units as f64 * dead as f64 * 0.5).sqrt(),
                samples: units as u64,
                method: "Bit-plane entropy test",
                metrics: json!({ "deadBits": dead }),
                target,
                ..self.draft(s, "dead_bits", format!("amaf_scale_dead_bits:{enc}"), "amaf_scale_dead_bits", "bit_plane")
            });
        }
        Ok(())
    }

    fn exception_gaps(&mut self, s: &Sec) -> Result<()> {
        let values = words(self.data(s)?);
        let n = values.len();
        let (name, enc, label) = (self.t.name, self.t.encoding, s.label.as_str());
        let mut gaps = Counter::new();
        let mut previous = 0;
        for &i in &values {
            gaps.add(i.saturating_sub(previous));
            previous = i;
        }
        let h = entropy(&gaps.counts, n as u64);
        let saved = 32.0 - h - RANS_LOSS;
        if saved <= 1.0 {
            return Ok(());
        }
        let len = s.data.len as f64;
        let unique = gaps.len();
        self.push(Draft {
            title: format!("{enc} {label} gap Δ {} / 32 bits", fixed(h, 2)),
            description: format!("Sorted exception indices can be gap-coded at {} bits/exception instead of raw u32.", fixed(h, 2)),
            location: format!("{name} · {label}"),
            gross: saved / 32.0 * len,
            overhead: overhead(unique.min(512), len, 24.0, 2.0),
            overhead_note: "Gap table + framing".into(),
            codec_hint: "Gap-delta + rANS / Elias-Fano".into(),
            z: chi_to_z(2.0 * n as f64 * (32.0 - h) * std::f64::consts::LN_2, unique.clamp(1, 255) as f64),
            samples: n as u64,
            coverage: ((n * 4) as f64 / len).min(1.0),
            method: "G-test vs Uniform(2^32)",
            metrics: json!({ "hGapBits": fx(h, 3), "uniqueGaps": unique }),
            ..self.draft(s, "gap", format!("amaf_exc_idx_delta:{enc}"), "amaf_exc_idx_delta", "structure")
        });
        Ok(())
    }

    /// Offsets, exception values and raw inner halves: byte entropy only.
    fn auxiliary(&mut self, s: &Sec) -> Result<()> {
        let data = self.data(s)?;
        if data.len() < 64 {
            return Ok(());
        }
        let mut hist = [0u32; 256];
        data.iter().for_each(|&b| hist[usize::from(b)] += 1);
        let n = data.len() as u64;
        let h = entropy(&hist, n);
        let unique = hist.iter().filter(|&&c| c > 0).count();
        let saved = 8.0 - h - RANS_LOSS;
        if saved <= 0.05 {
            return Ok(());
        }
        let detector = match s.kind {
            Kind::UnitOffsets => "amaf_unit_offsets_entropy",
            Kind::ExcVal => "amaf_exc_val_entropy",
            _ => "amaf_inner_entropy",
        };
        let (enc, key, label) = (self.t.encoding, s.key.as_str(), s.label.as_str());
        let len = data.len() as f64;
        self.push(Draft {
            title: format!("{enc} {label} byte entropy {} / 8 bits", fixed(h, 3)),
            description: format!("{}. Entropy is {} bits/byte ({unique}/256 unique bytes).", s.description, fixed(h, 3)),
            gross: saved / 8.0 * len,
            overhead: overhead(unique, len, 24.0, 2.0),
            overhead_note: format!("{unique}-symbol table + framing"),
            codec_hint: "Entropy coding (rANS)".into(),
            z: chi_to_z(2.0 * len * (8.0 - h) * std::f64::consts::LN_2, (unique as f64 - 1.0).clamp(1.0, 255.0)),
            samples: n,
            method: "G-test vs Uniform(256)",
            metrics: json!({ "section": key, "entropyBits": fx(h, 4), "uniqueValues": unique }),
            ..self.draft(s, "entropy", format!("{detector}:{enc}:{key}"), detector, "structure")
        });
        Ok(())
    }

    fn low_bytes(&mut self, s: &Sec, low_bits: usize, total: usize, result: LoResult) {
        let winners: [(Option<Winner>, &str, &'static str, &'static str); 3] = [
            (result.hi_only, "e0_given_hi", "amaf_lo_given_hi", "G-test vs uniform top-K lo window within contexts"),
            (result.hi_prev, "lo_given_hi_prev", "amaf_lo_given_hi_prev", "Conditional G-test of (hi7, hi_prev) vs hi7"),
            (result.hi_row, "lo_given_hi_row_ctx", "amaf_lo_given_hi_row_ctx", "Conditional G-test of (hi7, row_ctx) vs hi7"),
        ];
        for (i, (w, suffix, detector, method)) in winners.into_iter().enumerate() {
            let Some(w) = w else { continue };
            let (name, enc, k, mode) = (self.t.name, self.t.encoding, w.k, w.mode);
            let label = match (low_bits, k) {
                (8, 1) => "E0".to_string(),
                (8, 2) => "E0+M6".to_string(),
                (8, _) => format!("E0+M6..M{}", 8 - k),
                (_, 1) => "M6".to_string(),
                _ => format!("M6..M{}", 7 - k),
            };
            let mut metrics = json!({ "bits": k, "contextMode": mode, "activeContexts": w.active, "marginalEntropy": fx(w.h_marginal, 4),
                "conditionalEntropy": fx(w.h_conditional, 4), "savedBitsPerWeight": fx(w.gain, 4), "sampledElems": result.samples });
            if let Some((more, z)) = w.extra {
                metrics["extraGainVsHi7"] = fx(more, 4).into();
                metrics["zExtraVsHi7"] = fx(z, 2).into();
            }
            let description = if i == 0 {
                format!(
                    "Top {k} bit(s) of Lo ({label}) conditioned on decoded {mode} drop entropy from {} to {} bits/weight (saving {} bits/weight).",
                    fixed(w.h_marginal, 3),
                    fixed(w.h_conditional, 3),
                    fixed(w.gain, 3)
                )
            } else {
                format!(
                    "Top {k} bit(s) of Lo ({label}) conditioned on ({mode}) drop entropy to {} bits/weight (extra −{} b/w vs hi7 alone).",
                    fixed(w.h_conditional, 3),
                    fixed(w.extra.map_or(0.0, |e| e.0), 3)
                )
            };
            let target = if k == 1 { self.bit_target(s, low_bits - 1) } else { self.target(s) };
            self.push(Draft {
                title: format!("{enc} {label} | {mode} · {} / {k} bits", fixed(w.h_conditional, 3)),
                description,
                location: format!("{name} · {} · {label} | {mode}", s.label),
                gross: w.gain / 8.0 * total as f64,
                overhead: w.overhead,
                overhead_note: format!("{}×{} conditional table + framing", w.active, 1 << k),
                codec_hint: format!("Conditional rANS on {label} given {mode}"),
                z: w.z,
                samples: result.samples,
                coverage: (result.samples as f64 / total as f64).min(1.0),
                method,
                metrics,
                target,
                ..self.draft(s, suffix, format!("{detector}:{enc}:{k}b:{mode}"), detector, "bit_plane")
            });
        }
    }

    /// The signed column predictor against the hi-byte section it would replace.
    fn column_predictor(&mut self, s: &Sec, pred: &ColPred, total: usize, detector: &'static str, decoded: &str) {
        let Some(p) = pred.evaluate(s.data.len as f64) else { return };
        let (name, enc) = (self.t.name, self.t.encoding);
        self.push(Draft {
            title: format!("{enc} signed column predictor (−{} b/w)", fixed(p.gain, 3)),
            description: format!(
                "Causal signed column-mean + vertical AR(1) float predictor drops {decoded}hi-byte entropy from {} to {} bits/weight (no side map needed).",
                fixed(p.h0, 3),
                fixed(p.h_conditional, 3)
            ),
            location: format!("{name} · {} · signed column/vertical structure", s.label),
            gross: p.gain / 8.0 * total as f64,
            overhead: p.overhead,
            overhead_note: "Sparse context tables + framing (causal predictor)".into(),
            codec_hint: "Vector-space column/AR(1) conditioned rANS".into(),
            z: p.z,
            samples: p.samples,
            coverage: (p.samples as f64 / total as f64).min(1.0),
            method: "G-test signed column predictor vs marginal hi",
            metrics: json!({ "activeBins": p.active, "seenRows": p.rows, "hOrder0": fx(p.h0, 4), "hPredicted": fx(p.h_conditional, 4), "gainBitsPerWeight": fx(p.gain, 4) }),
            target: matrix_target(name, "sign", self.height, self.width),
            additive: true,
            ..self.draft(s, "signed_col_pred", format!("{detector}:{enc}"), detector, "spatial")
        });
    }

    fn matrix(&self, format: Arith) -> Matrix<'a> {
        Matrix {
            tensor: self.t.name,
            format,
            encoding: self.t.encoding,
            full_height: self.height,
            full_width: self.width,
            stored_bytes: self.t.bytes,
            width: self.width,
            blocks: Vec::new(),
            rows: Vec::new(),
            values: Vec::new(),
            bits: Vec::new(),
            row_stored: Vec::new(),
        }
    }

    fn vector(&mut self, m: &Matrix) {
        for mut draft in [quant_grid::detect(m), row_sim::detect(m), low_rank::detect(m)].into_iter().flatten() {
            // The same detectors, on rows that had to be decoded first.
            draft.detector = match draft.detector {
                "float_quant_grid" => "amaf_quant_grid",
                "float_row_similarity" => "amaf_row_similarity",
                _ => "amaf_low_rank",
            };
            draft.family = draft.family.replacen("float_", "amaf_", 1);
            draft.target["ggufMode"] = "dequantized".into();
            self.push(draft);
        }
    }

    /// Huffman-specific detectors, on sampled blocks of a decoded stream.
    fn stream(&mut self, s: &Sec, lo: Option<&Sec>) -> Result<()> {
        let Some((lengths, offsets, block, n)) = s.stream else { return Ok(()) };
        let total_blocks = n.div_ceil(block);
        let lo = lo.filter(|l| s.key == "stream" && l.data.len == n as u64);
        let hilo = lo.is_some();
        let (width, height) = (self.width, self.height);
        let preferred = if hilo && height >= 16 && width >= 16 { (width * 16).div_ceil(block).clamp(1, 32) } else { 1 };
        let runs = sample_runs(total_blocks, preferred.max(64), preferred);
        if runs.is_empty() || offsets.len != 4 * (total_blocks as u64 + 1) {
            return Ok(());
        }
        let cb = codebook(lengths)?;
        let offsets = words(self.file.bytes(offsets)?);
        let coded = words(self.data(s)?);
        let lo_bytes = lo.map(|l| self.data(l)).transpose()?;

        let mut hist = [0u32; 256];
        let mut markov = vec![0u32; 256 * 256];
        let mut low = hilo.then(|| LoContext::new(8));
        let two_d = hilo && height > 1 && (16..=65536).contains(&width);
        let mut exps = two_d.then(|| ExpContext::new(width, 128));
        let mut columns = two_d.then(|| ColPred::new(width));
        let mut exp_hist = [0u32; 128];
        let max_rows = if two_d { height.min(192).min((MAX_ELEMS / width).max(1)) } else { 0 };
        let mut m = self.matrix(Arith::Bf16);
        let complete: usize = runs.iter().map(|&(start, count)| (n.min((start + count) * block) / width).saturating_sub((start * block).div_ceil(width))).sum();
        let pick = row_picker(complete, max_rows);
        let (mut candidate, mut elements, mut exp_elements, mut pairs) = (0usize, 0u64, 0u64, 0u64);
        let (mut stream_words, mut blocks) = (0u64, 0usize);

        for &(start, count) in &runs {
            let (first, end) = (start * block, n.min((start + count) * block));
            blocks += count;
            let words_read = u64::from(offsets[start + count].saturating_sub(offsets[start]));
            stream_words += words_read;
            let decoded = decode_range(&coded, &offsets, block, &cb, first, end)?;
            let chunk = lo_bytes.map(|l| &l[first..end]);

            decoded.iter().for_each(|&x| hist[usize::from(x)] += 1);
            if hilo {
                decoded.iter().step_by((block / 16).max(1)).for_each(|&x| self.sketch.push_sign(x & 0x80 != 0));
            }
            for w in decoded.windows(2) {
                markov[usize::from(w[0]) * 256 + usize::from(w[1])] += 1;
                pairs += 1;
            }
            elements += decoded.len() as u64;

            match (&mut exps, &mut columns) {
                (Some(exps), Some(columns)) => {
                    let stored = (words_read * 4 + (count as u64 + 1) * 4 + chunk.map_or(0, <[u8]>::len) as u64) as f64;
                    let row_stored = stored * width as f64 / (end - first).max(1) as f64;
                    columns.reset_run();
                    for r in first.div_ceil(width)..end / width {
                        let base = r * width - first;
                        let hi = &decoded[base..base + width];
                        for (c, &x) in hi.iter().enumerate() {
                            let e = usize::from(x & 0x7f);
                            exps.observe(c, e);
                            exp_hist[e] += 1;
                        }
                        exp_elements += width as u64;
                        let low_row = chunk.map(|l| &l[base..base + width]);
                        if let (Some(low), Some(l)) = (&mut low, low_row) {
                            low.observe_row(hi.iter().zip(l).map(|(&h, &l)| (h, l)));
                        }
                        let low_at = |i: usize| low_row.map_or(0, |l| l[i]);
                        columns.observe_row(|i| hi[i], low_row.map(|_| &low_at as &dyn Fn(usize) -> u8));
                        if let Some(l) = low_row {
                            let kept = pick(candidate);
                            candidate += 1;
                            if kept {
                                for (&h, &l) in hi.iter().zip(l) {
                                    let bits = u32::from(u16::from_le_bytes([l, h]));
                                    m.bits.push(bits);
                                    m.values.push(m.format.value(bits));
                                }
                                m.add_row(r, row_stored);
                            }
                        }
                    }
                }
                _ => {
                    if let (Some(low), Some(l)) = (&mut low, chunk) {
                        low.observe_row(decoded.iter().zip(l).map(|(&h, &l)| (h, l)));
                    }
                }
            }
        }

        if elements < 256 {
            return Ok(());
        }
        let coverage = (elements as f64 / n as f64).min(1.0);
        let h = entropy(&hist, elements);
        let per_symbol = (stream_words * 32) as f64 / elements as f64;
        let gap = per_symbol - h - RANS_LOSS;
        let unique = hist.iter().filter(|&&c| c > 0).count();
        let (name, enc, key) = (self.t.name, self.t.encoding, s.key.as_str());
        let len = s.data.len as f64;
        let ln2 = std::f64::consts::LN_2;

        if gap > 0.025 {
            self.push(Draft {
                title: format!("{enc} {} Huffman gap −{} bits/sym", s.label, fixed(gap, 3)),
                description: format!(
                    "Stored Huffman codes use {} bits/sym on sampled blocks vs true symbol entropy {} bits/sym (canonical code-length rounding + 32-bit block padding recoverable by rANS).",
                    fixed(per_symbol, 3),
                    fixed(h, 3)
                ),
                gross: gap / per_symbol.max(0.1) * len,
                overhead: overhead(unique, len, 24.0, 2.0),
                overhead_note: format!("{unique}-symbol rANS table + framing"),
                codec_hint: "rANS / arithmetic coding".into(),
                z: (elements as f64 * gap * 2.0 * ln2).sqrt(),
                samples: elements,
                coverage,
                method: "Sampled block stored bits vs Shannon entropy",
                metrics: json!({ "storedBitsPerSym": fx(per_symbol, 4), "entropyBits": fx(h, 4), "gapBits": fx(gap, 4), "uniqueSymbols": unique, "sampledBlocks": blocks }),
                ..self.draft(s, "huff_gap", format!("amaf_stream_huff_gap:{enc}:{key}"), "amaf_stream_huff_gap", "structure")
            });
        }

        if pairs >= 512 {
            let j = joint(&markov, 256, 256, pairs);
            let gain = j.mi - RANS_LOSS;
            if gain > 0.04 {
                self.push(Draft {
                    title: format!("{enc} {} order-1 symbol context (−{} b/sym)", s.label, fixed(gain, 3)),
                    description: format!(
                        "Consecutive decoded symbols share I={} bits/sym (order-1 conditional entropy {} vs {} bits/sym).",
                        fixed(j.mi, 3),
                        fixed(j.h_y_given_x, 3),
                        fixed(h, 3)
                    ),
                    location: format!("{name} · {} (decoded symbols)", s.label),
                    gross: gain / per_symbol.max(0.1) * len,
                    overhead: overhead((unique * unique).min(4096), len, 64.0, 1.0),
                    overhead_note: "Order-1 conditional table + framing".into(),
                    codec_hint: "Order-1 context rANS".into(),
                    z: chi_to_z(2.0 * pairs as f64 * j.mi * ln2, (unique as f64 - 1.0).clamp(1.0, 255.0)),
                    samples: pairs,
                    coverage,
                    method: "G-test order-1 symbol MI",
                    metrics: json!({ "miBits": fx(j.mi, 4), "hOrder0": fx(h, 4), "hOrder1": fx(j.h_y_given_x, 4) }),
                    additive: true,
                    ..self.draft(s, "sym_context", format!("amaf_stream_sym_context:{enc}:{key}"), "amaf_stream_sym_context", "spatial")
                });
            }
        }

        if let Some(exps) = exps.as_ref().filter(|_| exp_elements >= 1024) {
            let h_exp = entropy(&exp_hist, exp_elements);
            let unique_exp = exp_hist.iter().filter(|&&c| c > 0).count();
            if let Some(c) = exps.best(exp_elements, h_exp, unique_exp, &exp_hist).filter(|c| c.gain > 0.015) {
                let mode = c.mode;
                self.push(Draft {
                    title: format!("{enc} {mode} hi-byte context (−{} b/w)", fixed(c.gain, 3)),
                    description: format!(
                        "Causal {mode} exponent context reduces decoded hi-byte magnitude entropy from {} to {} bits/weight (no side map needed).",
                        fixed(h_exp, 3),
                        fixed(h_exp - c.gain, 3)
                    ),
                    location: format!("{name} · {} · {mode} context", s.label),
                    gross: c.gain / 8.0 * n as f64,
                    overhead: c.overhead + (s.data.len as usize).div_ceil(65536) as f64 * 4.0,
                    overhead_note: "Context selector, bin sizes and sparse frequency tables".into(),
                    codec_hint: "Causal row/col context rANS".into(),
                    z: c.z,
                    samples: exp_elements,
                    coverage: (exp_elements as f64 / n as f64).min(1.0),
                    method: "Approximate G-test of context vs exponent independence",
                    metrics: json!({ "mode": mode, "activeBins": c.active, "gainBitsPerWeight": fx(c.gain, 4), "hExpHi": fx(h_exp, 4) }),
                    additive: true,
                    ..self.draft(s, "hi_context", format!("amaf_stream_hi_context:{enc}:{mode}"), "amaf_stream_hi_context", "spatial")
                });
            }
        }

        if let Some(columns) = &columns {
            self.column_predictor(s, columns, n, "amaf_stream_signed_col_pred", "decoded ");
        }
        if let (Some(low), Some(l)) = (&low, lo)
            && let Some(result) = low.evaluate(n as u64)
        {
            self.low_bytes(l, 8, n, result);
        }
        if m.sample_rows() >= 16 {
            self.vector(&m);
        }
        Ok(())
    }

    /// Arithmetic and context detectors over a few row runs rebuilt from `var_bit` planes.
    fn var_bit(&mut self, entry: &TensorEntry, sections: &[Sec]) -> Result<()> {
        let Payload::VarBit { bit_width, block_size, planes, .. } = &entry.payload else { return Ok(()) };
        let Some(format) = dtype_of(&entry.dtype).and_then(Arith::of) else { return Ok(()) };
        let (width, height) = (self.width, self.height);
        let n = width * height;
        if height < 1 || width < 16 || n < 64 {
            return Ok(());
        }
        let target = height.min(192).min((MAX_ELEMS / width).max(1));
        let runs: Vec<(usize, usize)> = if target >= height {
            vec![(0, height)]
        } else if target >= 64 {
            let (a, b) = (target / 2, target - target / 2);
            vec![(0, a), (a.max((height - b) / 2), b)]
        } else {
            vec![(0, target)]
        };
        let block = *block_size as usize;
        let bf16 = format == Arith::Bf16 && *bit_width == 16;
        let plane_bits = |p: &PlanePayload| match p {
            PlanePayload::Constant { bit_offset, bit_width, .. }
            | PlanePayload::Raw { bit_offset, bit_width, .. }
            | PlanePayload::Huffman { bit_offset, bit_width, .. } => (*bit_offset, *bit_width),
        };
        let low_width = planes.iter().find_map(|p| match p {
            PlanePayload::Raw { bit_offset: 0, bit_width: w @ (7 | 8), .. } if bf16 => Some(*w),
            _ => None,
        });
        let low_sec = low_width.and_then(|w| sections.iter().find(|s| s.kind == Kind::RawPlane && s.bits == Some((0, w))));
        let mut low = low_sec.and(low_width).map(|w| LoContext::new(u32::from(w)));
        let mut columns = (bf16 && height > 1 && width <= 65536).then(|| ColPred::new(width));
        let exact_hi = planes.iter().find(|p| bf16 && plane_bits(p) == (8, 8));

        let mut m = self.matrix(format);
        let (mut upper_bytes, mut sampled) = (0f64, 0usize);
        for &(start, rows) in &runs {
            let (first, end) = (start * width, (start + rows) * width);
            let count = end - first;
            let mut values = vec![0u32; count];
            let mut stored = 0f64;
            for p in planes {
                let (shift, bits) = plane_bits(p);
                let upper = bf16 && u32::from(shift) + u32::from(bits) > 7;
                let mask = (1u32 << bits) - 1;
                let bytes = match p {
                    PlanePayload::Constant { value, .. } => {
                        values.iter_mut().for_each(|v| *v |= (u32::from(*value) & mask) << shift);
                        continue;
                    }
                    PlanePayload::Raw { data, .. } => {
                        let data = self.file.bytes(*data)?;
                        ensure!(data.len() == (n * usize::from(bits)).div_ceil(8), "plane size mismatch");
                        let (begin, stop) = (first * usize::from(bits) / 8, (end * usize::from(bits)).div_ceil(8));
                        for (i, v) in values.iter_mut().enumerate() {
                            let at = (first + i) * usize::from(bits);
                            let pair = u32::from(data[at / 8]) | u32::from(data.get(at / 8 + 1).copied().unwrap_or(0)) << 8;
                            *v |= (pair >> (at % 8) & mask) << shift;
                        }
                        (stop - begin) as f64
                    }
                    PlanePayload::Huffman { lengths, offsets, stream, .. } => {
                        let offsets = words(self.file.bytes(*offsets)?);
                        ensure!(offsets.len() == n.div_ceil(block) + 1, "offset table size mismatch");
                        let (b0, b1) = (first / block, end.div_ceil(block));
                        let decoded = decode_range(&words(self.file.bytes(*stream)?), &offsets, block, &codebook(lengths)?, first, end)?;
                        for (v, &x) in values.iter_mut().zip(&decoded) {
                            *v |= (u32::from(x) & mask) << shift;
                        }
                        let coded = u64::from(offsets[b1].saturating_sub(offsets[b0])) * 4 + (b1 - b0) as u64 * 4;
                        coded as f64 * (count as f64 / ((b1 - b0) * block).max(1) as f64).min(1.0)
                    }
                };
                stored += bytes;
                if upper {
                    upper_bytes += bytes;
                }
            }

            let sample = m.sample_rows();
            m.blocks.push(Block { sample, full: start, rows });
            let row_stored = stored / rows as f64;
            if let Some(p) = &mut columns {
                p.reset_run();
            }
            for (r, row) in values.chunks_exact(width).enumerate() {
                m.rows.push(start + r);
                m.row_stored.push(row_stored);
                for &bits in row {
                    m.bits.push(bits);
                    m.values.push(m.format.value(bits));
                }
                if bf16 {
                    if let Some(low) = &mut low {
                        low.observe_row(row.iter().map(|&b| ((b >> 8) as u8, b as u8)));
                    }
                    if let Some(columns) = &mut columns {
                        let low_at = |i: usize| row[i] as u8;
                        columns.observe_row(|i| (row[i] >> 8) as u8, Some(&low_at));
                    }
                }
            }
            sampled += count;
        }

        self.vector(&m);
        if let (Some(low), Some(s), Some(w)) = (&low, low_sec, low_width)
            && let Some(result) = low.evaluate(n as u64)
        {
            self.low_bytes(s, usize::from(w), n, result);
        }

        let Some(columns) = &columns else { return Ok(()) };
        if let Some(hi) = exact_hi {
            let section = sections.iter().find(|s| matches!(s.kind, Kind::Stream | Kind::RawPlane) && s.bits == Some((8, 8)));
            if let Some(s) = section {
                let detector = if matches!(hi, PlanePayload::Huffman { .. }) { "amaf_stream_signed_col_pred" } else { "amaf_plane_signed_col_pred" };
                self.column_predictor(s, columns, n, detector, "");
            }
            return Ok(());
        }
        // No separate hi plane: price sign, exponent and top mantissa bit jointly.
        let upper: Vec<&Sec> = sections.iter().filter(|s| s.bits.is_some_and(|(o, w)| u32::from(o) + u32::from(w) > 7)).collect();
        let upper_total: u64 = upper.iter().map(|s| s.data.len).sum();
        if upper_total == 0 || upper_bytes <= 0.0 {
            return Ok(());
        }
        let Some(p) = columns.evaluate(upper_total as f64) else { return Ok(()) };
        let joint_bits = p.h_conditional + p.h_e0 + 2.0 * RANS_LOSS;
        let stored_bits = upper_bytes * 8.0 / sampled.max(1) as f64;
        let gain = stored_bits - joint_bits;
        if gain <= 0.05 {
            return Ok(());
        }
        let (name, enc) = (self.t.name, self.t.encoding);
        let keys: Vec<&str> = upper.iter().map(|s| s.key.as_str()).collect();
        let listed = keys.join(" + ");
        self.push(Draft {
            id: format!("{name}:amaf:upper:signed_col_pred_joint"),
            family: format!("amaf_signed_col_pred_joint:{enc}"),
            partition: format!("{name}:amaf:{}", keys.join("+")),
            detector: "amaf_signed_col_pred_joint",
            category: "spatial",
            title: format!("{enc} joint signed col predictor (−{} b/w)", fixed(gain, 3)),
            description: format!(
                "Causal signed column-mean + vertical AR(1) predictor codes (S, E7..E0) at {} b/w vs {} b/w stored across {listed}.",
                fixed(joint_bits, 2),
                fixed(stored_bits, 2)
            ),
            location: format!("{name} · {listed} · signed col pred"),
            baseline: upper_total as f64,
            gross: gain / 8.0 * n as f64,
            overhead: p.overhead + overhead(512, n as f64 / 8.0, 24.0, 2.0),
            overhead_note: "Sparse context tables + E0|hi table + framing".into(),
            codec_hint: "Joint (S, E7..E0) column/AR(1) rANS".into(),
            z: p.z,
            samples: p.samples,
            coverage: (p.samples as f64 / n as f64).min(1.0),
            method: "Joint (S, E7..E0) causal column predictor vs stored",
            metrics: json!({ "activeBins": p.active, "seenRows": p.rows, "jointBitsPerWeight": fx(joint_bits, 4), "storedBitsPerWeight": fx(stored_bits, 4), "gainBitsPerWeight": fx(gain, 4) }),
            target: matrix_target(name, "sign", height, width),
            rounded_gross: true,
            ..Draft::default()
        });
        Ok(())
    }
}

/// Blocks to decode: everything, or up to three bands at the head, middle and tail.
fn sample_runs(total: usize, max: usize, preferred: usize) -> Vec<(usize, usize)> {
    let max = max.min(256);
    if total == 0 {
        return Vec::new();
    }
    if total <= max {
        return vec![(0, total)];
    }
    let bands = (max / preferred.max(1)).clamp(1, 3);
    let per = (max / bands).max(1);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for i in 0..bands {
        let frac = if bands == 1 { 0.0 } else { i as f64 / (bands - 1) as f64 };
        let start = js_round(frac * total.saturating_sub(per) as f64) as usize;
        let start = start.max(runs.last().map_or(0, |r| r.0 + r.1));
        if start >= total {
            break;
        }
        runs.push((start, per.min(total - start)));
    }
    runs
}

/// The first stored section of a coded tensor, which other tensors are compared against.
pub(crate) fn first_section<'a>(file: &'a AmafFile, entry: &TensorEntry) -> Result<&'a [u8]> {
    let mut sections = Vec::new();
    payload_sections(&entry.payload, (entry.shape.last().map_or(1, |&x| x as usize), 1), &mut sections, false);
    sections.retain(|s| s.data.len > 0);
    Ok(match sections.iter().min_by_key(|s| s.data.offset) {
        Some(s) => file.bytes(s.data)?,
        None => &[],
    })
}

pub(crate) fn analyze(file: &AmafFile, entry: &TensorEntry, t: &Tensor) -> Result<(Vec<Finding>, Sketch)> {
    if dtype_of(&entry.dtype).is_none() {
        return Ok(Default::default());
    }
    let width = entry.shape.last().map_or(1, |&x| x as usize);
    let height: usize = entry.shape.iter().rev().skip(1).map(|&x| x as usize).product();
    let mut sections = Vec::new();
    payload_sections(&entry.payload, (width, height), &mut sections, false);
    sections.retain(|s| s.data.len > 0);
    sections.sort_by_key(|s| s.data.offset);

    let mut a = Amaf { t, file, height, width, out: Vec::new(), sketch: Sketch::default() };
    let mut hashed = false;
    let lo = matches!(entry.payload, Payload::Bf16HiHuff { .. }).then(|| sections.iter().find(|s| s.key == "lo")).flatten();
    for s in &sections {
        let len = s.data.len;
        match s.kind {
            Kind::RawPlane | Kind::Stream => {
                let data = a.data(s)?;
                if !hashed {
                    (a.sketch.hash, hashed) = (hash_pair(&data[..data.len().min(65_536)]), true);
                }
                let step = (data.len().min(t.bytes as usize) / 256).max(1);
                let wanted = 256 - a.sketch.values.len();
                a.sketch.values.extend(data.iter().step_by(step).take(wanted).map(|&b| f64::from(b)));
                let (stats, rows) = a.byte_statistics(s)?;
                a.byte_findings(s, &stats, rows);
                if s.kind == Kind::Stream {
                    a.stream(s, lo)?;
                }
            }
            Kind::Offsets if len >= 8 => a.offset_deltas(s)?,
            Kind::Scales if len >= 16 => a.scales(s)?,
            Kind::ExcIdx if len >= 16 => a.exception_gaps(s)?,
            _ => {
                if !hashed {
                    let data = a.data(s)?;
                    (a.sketch.hash, hashed) = (hash_pair(&data[..data.len().min(65_536)]), true);
                }
                a.auxiliary(s)?;
            }
        }
    }
    a.var_bit(entry, &sections)?;
    Ok((a.out, a.sketch))
}

/// `TensorEntry::encoding` as a static label: there are only a few of them.
pub(crate) fn label(encoding: &str) -> &'static str {
    static LABELS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut labels = LABELS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&l) = labels.iter().find(|&&l| l == encoding) {
        return l;
    }
    let l: &'static str = Box::leak(encoding.to_owned().into_boxed_str());
    labels.push(l);
    l
}
