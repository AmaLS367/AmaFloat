//! GGUF quantized tensors coded block by block with Huffman tables shared by their type.

use std::cmp::Reverse;

use amafloat_core::blockcodec::{Kind, Tables};
use anyhow::{Context, Result, ensure};
use serde_json::json;

use crate::Hit;
use crate::model::Model;

/// Most weight bytes a decoder has to hold at once: streams decode on their own, so large
/// tensors are decoded and used one window at a time.
pub const WINDOW_BYTES: u64 = 8 << 20;

const KINDS: [(&str, Kind, &str); 3] = [("ggml:34", Kind::Tq1, "TQ1_0"), ("ggml:10", Kind::Q2K, "Q2_K"), ("ggml:11", Kind::Q3K, "Q3_K")];

/// The codec for a GGUF tensor type, if there is one.
pub fn kind_of(dtype: &str) -> Option<Kind> {
    KINDS.iter().find(|k| k.0 == dtype).map(|k| k.1)
}

pub(crate) fn detect(m: &Model) -> Result<Vec<Hit>> {
    let mut hits = Vec::new();
    for (dtype, kind, label) in KINDS {
        let members: Vec<usize> = (0..m.tensors.len()).filter(|&i| m.tensors[i].dtype == dtype && m.data(i).len().is_multiple_of(kind.block_bytes())).collect();
        let data: Vec<&[u8]> = members.iter().map(|&i| m.data(i)).collect();
        let Some(tables) = Tables::build(kind, &data)? else { continue };
        let (mut baseline, mut coded, mut largest) = (0u64, 0u64, 0u64);
        // One tensor at a time: encoded, decoded, compared and dropped.
        for (&i, original) in members.iter().zip(&data) {
            let c = tables.encode(original).with_context(|| m.tensors[i].name.clone())?;
            ensure!(tables.decode(&c)? == *original, "{}: block coding did not restore it", m.tensors[i].name);
            baseline += original.len() as u64;
            coded += c.bytes();
            largest = largest.max(original.len() as u64);
        }
        let hit = Hit {
            detector: "block_huffman",
            category: "quant_code",
            encoding: label,
            group: format!("{label} blocks"),
            title: format!("Block Huffman: {label}"),
            description: format!("codes and scales of {} {label} tensors are skewed enough to entropy-code", members.len()),
            members,
            baseline,
            data_bytes: coded,
            table_bytes: tables.bytes(),
            scratch_bytes: largest.min(WINDOW_BYTES),
            params: json!({ "streamBlocks": amafloat_core::blockcodec::STREAM_BLOCKS }),
            metrics: json!({}),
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
    let mut left = hits.iter().map(|h| h.scratch_bytes).max().unwrap_or(0);
    hits.sort_by_key(|h| Reverse(h.baseline - h.data_bytes - h.table_bytes));
    for h in hits.iter_mut() {
        h.scratch_bytes = left.min(h.baseline - h.data_bytes - h.table_bytes - 1);
        left -= h.scratch_bytes;
    }
    if left > 0 {
        hits.clear();
    }
}
