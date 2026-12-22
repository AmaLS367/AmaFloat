//! `.amaf` BF16 tensors keep their low bytes raw: code them by the high byte.

use amafloat_core::lohi;
use anyhow::{Result, ensure};
use serde_json::json;

use crate::Hit;
use crate::model::Model;

/// `TensorRef::dtype` of the `.amaf` tensors this codec applies to.
pub const LOW_BYTE_ENCODING: &str = "amaf:bf16_hi_huff";

pub(crate) fn detect(m: &Model) -> Result<Vec<Hit>> {
    let Some(file) = m.amaf() else { return Ok(Vec::new()) };
    let (mut members, mut baseline, mut data_bytes, mut table_bytes) = (Vec::new(), 0u64, 0u64, 0u64);
    for (i, t) in file.manifest.tensors.iter().enumerate() {
        if m.tensors[i].dtype != LOW_BYTE_ENCODING || m.is_tied_copy(i) {
            continue;
        }
        let Some(view) = file.bf16_view(t)? else { continue };
        // A chunk at a time: decoded, encoded, checked and dropped.
        let (mut coded_bytes, mut coded_tables) = (0u64, 0u64);
        lohi::for_each_chunk(&view, t.crc32, lohi::CHUNK_VALUES, |_, hi, lo| {
            let coded = lohi::encode(hi, lo, view.block_size)?;
            ensure!(coded.decode(hi)? == lo, "{}: low-byte coding did not restore it", t.name);
            coded_bytes += coded.bytes();
            coded_tables += 4 * coded.tables.len() as u64;
            Ok(())
        })?;
        if coded_bytes < view.n {
            members.push(i);
            baseline += view.n;
            table_bytes += coded_tables;
            data_bytes += coded_bytes - coded_tables;
        }
    }
    if members.is_empty() {
        return Ok(Vec::new());
    }
    Ok(vec![Hit {
        detector: "lo_given_hi",
        category: "bit_plane",
        encoding: "AMAF BF16 low bytes",
        group: "BF16 low bytes".into(),
        title: "Low byte coded by the high byte".into(),
        description: format!("the top bits of the low byte depend on the high byte in {} tensors", members.len()),
        members,
        baseline,
        data_bytes,
        table_bytes,
        scratch_bytes: 0,
        params: json!({ "topBits": lohi::TOP_BITS }),
        metrics: json!({}),
    }])
}
