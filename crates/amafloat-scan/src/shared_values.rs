//! F32 tensors of the same role across layers that draw on one small set of values.

use std::collections::BTreeMap;

use amafloat_core::shared_dict;
use anyhow::{Result, ensure};
use rayon::prelude::*;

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

pub(crate) struct Hit {
    pub group: String,
    /// Tensor indices in the model.
    pub members: Vec<usize>,
    pub baseline: u64,
    pub cost: shared_dict::VramCost,
    pub unique: usize,
    pub bit_width: u8,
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
            Ok(Some(Hit { group, baseline, cost: d.cost(), unique: d.dict.len(), bit_width: d.bit_width, members }))
        })
        .collect::<Result<_>>()?;
    Ok(hits.into_iter().flatten().collect())
}
