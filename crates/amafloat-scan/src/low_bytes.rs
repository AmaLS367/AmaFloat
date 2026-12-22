//! `.amaf` BF16 tensors keep their low bytes raw: code them by the high byte.

use amafloat_core::container::{AmafFile, TensorEntry};
use amafloat_core::lohi;
use anyhow::{Result, ensure};
use serde_json::json;

use crate::Hit;
use crate::model::Model;

/// `TensorRef::dtype` of the `.amaf` tensors this codec applies to.
pub const LOW_BYTE_ENCODING: &str = "amaf:bf16_hi_huff";

/// The high and low bytes of a tensor, decoded from the container (CRC checked).
pub fn planes(file: &AmafFile, t: &TensorEntry) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut data = vec![0u8; usize::try_from(t.src_len())?];
    file.decode_tensor(t, &mut data)?;
    Ok(data.as_chunks::<2>().0.iter().map(|b| (b[1], b[0])).unzip())
}

pub(crate) fn detect(m: &Model) -> Result<Vec<Hit>> {
    let Some(file) = m.amaf() else { return Ok(Vec::new()) };
    let (mut members, mut baseline, mut data_bytes, mut table_bytes) = (Vec::new(), 0u64, 0u64, 0u64);
    // One tensor at a time: decoded, encoded, checked and dropped.
    for (i, t) in file.manifest.tensors.iter().enumerate() {
        if m.tensors[i].dtype != LOW_BYTE_ENCODING {
            continue;
        }
        let Some(view) = file.bf16_view(t)? else { continue };
        let block_size = view.block_size;
        let (hi, lo) = planes(file, t)?;
        let coded = lohi::encode(&hi, &lo, block_size)?;
        ensure!(coded.decode(&hi)? == lo, "{}: low-byte coding did not restore it", t.name);
        if coded.bytes() < lo.len() as u64 {
            members.push(i);
            baseline += lo.len() as u64;
            table_bytes += 4 * coded.tables.len() as u64;
            data_bytes += coded.bytes() - 4 * coded.tables.len() as u64;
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
