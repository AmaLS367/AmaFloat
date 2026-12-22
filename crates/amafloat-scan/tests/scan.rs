use std::path::Path;

use amafloat_scan::{group_key, scan};

fn safetensors(path: &Path, tensors: &[(String, &str, Vec<u8>)]) {
    let mut at = 0;
    let entries: Vec<String> = tensors
        .iter()
        .map(|(name, dtype, data)| {
            let (start, n) = (at, data.len() / if *dtype == "F32" { 4 } else { 2 });
            at += data.len();
            format!(r#""{name}":{{"dtype":"{dtype}","shape":[{n}],"data_offsets":[{start},{at}]}}"#)
        })
        .collect();
    let header = format!("{{{}}}", entries.join(","));
    let mut b = (header.len() as u64).to_le_bytes().to_vec();
    b.extend(header.bytes());
    tensors.iter().for_each(|t| b.extend(&t.2));
    std::fs::write(path, b).unwrap();
}

fn model() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let words = |f: fn(u32) -> u32| (0..1024).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<u8>>();
    let mut t: Vec<(String, &str, Vec<u8>)> =
        (0..3).map(|l| (format!("model.layers.{l}.norm.weight"), "F32", words(|i| 0x3f80_0000 + i % 16))).collect();
    t.push(("unique.weight".into(), "F32", words(|i| i)));
    t.push(("half.weight".into(), "BF16", vec![0; 2048]));
    safetensors(&path, &t);
    (dir, path)
}

#[test]
fn group_key_masks_layer_index() {
    assert_eq!(group_key("blk.12.attn_norm.weight"), "blk.*.attn_norm.weight");
    assert_eq!(group_key("model.layers.3.mlp.w1"), "model.layers.*.mlp.w1");
    assert_eq!(group_key("output_norm.weight"), "output_norm.weight");
}

#[test]
fn finds_shared_values_across_layers() {
    let (_dir, path) = model();
    let r = scan(&path).unwrap();
    assert_eq!(r.findings.len(), 1);
    let f = &r.findings[0];
    assert_eq!(f.members.len(), 3);
    assert_eq!(f.vram_bytes, 64 + 1536 + 12 + 4096);
    assert_eq!(f.savings.net_bytes, 12288 - 5708);
    assert_eq!(r.tensors_skipped, 1);
}

#[test]
fn report_json_uses_amabits_names() {
    let (_dir, path) = model();
    let v = serde_json::to_value(scan(&path).unwrap()).unwrap();
    assert_eq!(v["findings"][0]["target"]["viewMode"]["kind"], "exp_value");
    assert!(v["overlapAccounting"]["nonOverlappingTotalBytes"].is_u64());
    assert_eq!(v["findings"][0]["status"], "encoded");
    assert!(v["findings"][0]["significance"]["log10P"].is_number());
}
