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

pub(crate) fn detect(m: &Model) -> Result<Vec<Hit>> {
    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, t) in m.tensors.iter().enumerate() {
        if t.dtype == "F32" {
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
            let baseline = data.iter().map(|d| d.len() as u64).sum();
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
