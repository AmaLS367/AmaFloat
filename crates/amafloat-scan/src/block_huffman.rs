//! Compare lossless stream codecs on the same native data, including decode tables.

use std::cmp::Reverse;

use amafloat_core::blockcodec::{Kind, Tables, WINDOW_BYTES};
use anyhow::{Context, Result, ensure};
use serde_json::json;

use crate::Hit;
use crate::model::Model;

const KINDS: &[(&str, Kind, &str)] = &[
    ("ggml:34", Kind::Tq1, "TQ1_0"),
    ("ggml:10", Kind::Q2K, "Q2_K"),
    ("ggml:11", Kind::Q3K, "Q3_K"),
    ("ggml:12", Kind::Q4K, "Q4_K"),
    ("ggml:13", Kind::Q5K, "Q5_K"),
    ("ggml:14", Kind::Q6K, "Q6_K"),
    ("ggml:2", Kind::Q4_0, "Q4_0"),
    ("ggml:6", Kind::Q5_0, "Q5_0"),
    ("ggml:8", Kind::Q8_0, "Q8_0"),
    ("BF16", Kind::Half, "BF16"),
    ("F16", Kind::Half, "F16"),
    ("I8", Kind::Byte, "I8"),
    ("F8_E4M3", Kind::Byte, "F8_E4M3"),
    ("F8_E5M2", Kind::Byte, "F8_E5M2"),
    ("F8_E8M0", Kind::Byte, "F8_E8M0"),
    ("F8_E4M3FNUZ", Kind::Byte, "F8_E4M3FNUZ"),
    ("F8_E5M2FNUZ", Kind::Byte, "F8_E5M2FNUZ"),
];

/// The block codec for a tensor type, if there is one.
pub fn kind_of(dtype: &str) -> Option<Kind> {
    KINDS.iter().find(|k| k.0 == dtype).map(|k| k.1)
}

pub(crate) fn detect(m: &Model) -> Result<Vec<Hit>> {
    let mut hits = Vec::new();
    for &(dtype, kind, label) in KINDS {
        let members: Vec<usize> = (0..m.tensors.len())
            .filter(|&i| !m.is_tied_copy(i) && m.tensors[i].dtype == dtype && !m.data(i).is_empty() && m.data(i).len().is_multiple_of(kind.block_bytes()))
            .collect();
        let data: Vec<&[u8]> = members.iter().map(|&i| m.data(i)).collect();
        let Some(tables) = Tables::build(kind, &data)? else { continue };
        let baseline = data.iter().map(|x| x.len() as u64).sum::<u64>();
        let largest = data.iter().map(|x| x.len() as u64).max().unwrap_or(0);
        let checked_size = |tables: &Tables| -> Result<u64> {
            let mut coded = 0;
            for (&i, original) in members.iter().zip(&data) {
                for chunk in original.chunks(kind.chunk_bytes()) {
                    let c = tables.encode(chunk).with_context(|| m.tensors[i].name.clone())?;
                    ensure!(tables.decode(&c)? == chunk, "{}: block coding did not restore it", m.tensors[i].name);
                    coded += c.bytes();
                }
            }
            Ok(coded)
        };
        let mut coded = checked_size(&tables)?;
        let mut table_bytes = tables.bytes();
        let mut metrics = json!({});
        let mut codec = "Huffman";
        if let Some(ans) = Tables::build_rans(kind, &data, dtype == "I8")?
            && ans.bytes() < baseline.min(coded + table_bytes)
        {
            let size = checked_size(&ans)?;
            metrics = json!({"huffmanBytes": coded + table_bytes, "ransBytes": size + ans.bytes()});
            if size + ans.bytes() < coded + table_bytes {
                codec = "rANS";
                coded = size;
                table_bytes = ans.bytes();
            }
        }
        let (category, fields) = match kind {
            Kind::Tq1 => ("quant_code", "paired 256-trit ranks and differences of FP16 scales"),
            Kind::Half => ("bit_plane", "high byte and conditional low byte"),
            Kind::Byte => ("bit_plane", "byte values"),
            Kind::Q4K | Kind::Q5K => ("quant_code", "scales, minima and code pairs grouped by zero point"),
            _ => ("quant_code", "codes and scales"),
        };
        let fields = match (codec, kind) {
            ("rANS", Kind::Half | Kind::Byte) => "groups of 256 values classified by average magnitude",
            ("rANS", Kind::Q6K) => "six-bit values conditioned on sub-block scale",
            ("rANS", _) => "first extreme position and codes conditioned on scale or zero point",
            _ => fields,
        };
        let hit = Hit {
            detector: if codec == "rANS" { "block_rans" } else { "block_huffman" },
            category,
            encoding: label,
            group: format!("{label} blocks"),
            title: format!("Block {codec}: {label}"),
            description: format!("{} {label} tensors with shared {codec} tables for {fields}", members.len()),
            members,
            baseline,
            data_bytes: coded,
            table_bytes,
            scratch_bytes: largest.min(WINDOW_BYTES),
            params: json!({ "streamBlocks": kind.stream_blocks(), "chunkBytes": kind.chunk_bytes() }),
            metrics,
        };
        if hit.data_bytes + hit.table_bytes < hit.baseline {
            hits.push(hit);
        }
    }
    share_window(&mut hits);
    Ok(hits)
}

/// Layers run one after another, so the model needs one decode window, not one per type.
/// The findings that save the most carry it; none of them if together they cannot pay.
fn share_window(hits: &mut Vec<Hit>) {
    // A marginally profitable new type can require a much larger window
    // than the others. Choose the window that maximizes the combined gain.
    let gain = |h: &Hit| h.baseline - h.data_bytes - h.table_bytes;
    let Some((_, mut left)) = hits
        .iter()
        .map(|h| {
            let window = h.scratch_bytes;
            let total: u64 = hits.iter().filter(|x| x.scratch_bytes <= window).map(gain).sum();
            (total.saturating_sub(window), window)
        })
        .max()
    else {
        return;
    };
    hits.retain(|h| h.scratch_bytes <= left);
    hits.sort_by_key(|h| Reverse(gain(h)));
    for h in hits.iter_mut() {
        h.scratch_bytes = left.min(gain(h) - 1);
        left -= h.scratch_bytes;
    }
    if left > 0 {
        hits.clear();
    }
}
