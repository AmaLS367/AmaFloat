//! F32 tensors of the same role across layers that draw on one small set of values.

use std::collections::BTreeMap;

use amafloat_core::shared_dict;
use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde_json::json;

use crate::Hit;
use crate::model::Model;

/// The tensor name with its first layer index replaced by `*`.
pub fn group_key(name: &str) -> String {
    let mut masked = false;
    name.split('.')
        .map(|s| {
            if !masked && !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()) {
                masked = true;
                "*"
            } else {
                s
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Whether an F32 value converts to FP16 and back bit for bit.
fn is_fp16(x: u32) -> bool {
    let (exp, mant) = ((x >> 23) & 0xff, x & 0x007f_ffff);
    match exp {
        0 => mant == 0,
        255 | 113..=142 => mant & 0x1fff == 0,
        // FP16 subnormals: fewer mantissa bits the smaller the value.
        103..=112 => mant.trailing_zeros() >= 126 - exp,
        _ => false,
    }
}

/// F32 data that only holds BF16 or FP16 values: AmaFloat already stores those as 16-bit
/// weights (`f32_wide`, `var_bit`), far below what a dictionary over F32 could be compared to.
fn holds_16_bits(data: &[u8]) -> bool {
    let words = || data.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b));
    words().all(|x| x & 0xffff == 0) || words().all(is_fp16)
}

pub(crate) fn detect(m: &Model) -> Result<Vec<Hit>> {
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, t) in m.tensors.iter().enumerate() {
        if t.dtype == "F32" && !m.is_tied_copy(i) && !holds_16_bits(m.data(i)) {
            groups.entry(group_key(&t.name)).or_default().push(i);
        }
    }
    let hits: Vec<Option<Hit>> = groups
        .into_par_iter()
        .map(|(group, members)| {
            let data: Vec<&[u8]> = members.iter().map(|&i| m.data(i)).collect();
            let Some(d) = shared_dict::encode(&data)? else { return Ok(None) };
            for (k, original) in data.iter().enumerate() {
                ensure!(d.decode(k)? == *original, "{group}: shared_dict did not restore {}", m.tensors[members[k]].name);
            }
            let baseline: u64 = data.iter().map(|d| d.len() as u64).sum();
            let cost = d.cost();
            let n = baseline / 4;
            Ok(Some(Hit {
                detector: "shared_dict",
                category: "repetition",
                encoding: "F32",
                title: format!("Shared values: {group}"),
                description: format!("{n} F32 weights in {} tensors use only {} distinct values", members.len(), d.dict.len()),
                group,
                members,
                baseline,
                data_bytes: cost.index_bytes + cost.offset_bytes,
                table_bytes: cost.dict_bytes,
                scratch_bytes: cost.scratch_bytes,
                params: json!({ "bitWidth": d.bit_width }),
                metrics: json!({ "uniqueValues": d.dict.len(), "bitWidth": d.bit_width }),
            }))
        })
        .collect::<Result<_>>()?;
    Ok(hits.into_iter().flatten().collect())
}
