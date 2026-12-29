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
    let mut t: Vec<(String, &str, Vec<u8>)> = (0..3).map(|l| (format!("model.layers.{l}.norm.weight"), "F32", words(|i| 0x3f80_0000 + i % 16))).collect();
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
    let coded: Vec<_> = r.findings.iter().filter(|f| f.status != "potential").collect();
    assert_eq!(coded.len(), 1);
    let f = coded[0];
    assert_eq!(f.members.len(), 3);
    assert_eq!(f.vram_bytes, 64 + 1536 + 12 + 4096);
    assert_eq!(f.savings.net_bytes, 12288 - 5708);
    assert_eq!(r.tensors_skipped, 0);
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

/// GGUF of all-zero quantized tensors: `(name, ggml type, block bytes, blocks)`.
fn zero_gguf(path: &Path, tensors: &[(&str, u32, u64, u64)]) {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(0u64.to_le_bytes()); // metadata
    let mut at = 0u64;
    for (name, ty, bytes, blocks) in tensors {
        b.extend((name.len() as u64).to_le_bytes());
        b.extend(name.bytes());
        b.extend(2u32.to_le_bytes());
        b.extend(256u64.to_le_bytes());
        b.extend(blocks.to_le_bytes());
        b.extend(ty.to_le_bytes());
        b.extend(at.to_le_bytes());
        at += (bytes * blocks).next_multiple_of(32);
    }
    b.resize(b.len().next_multiple_of(32) + at as usize, 0);
    std::fs::write(path, b).unwrap();
}

#[test]
fn codes_gguf_blocks_and_counts_one_scratch_window() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    zero_gguf(&path, &[("blk.0.a.weight", 10, 84, 400), ("blk.1.a.weight", 10, 84, 400)]);

    let r = scan(&path).unwrap();
    let coded: Vec<_> = r.findings.iter().filter(|f| f.status != "potential").collect();
    assert_eq!(coded.len(), 1);
    let f = coded[0];
    assert_eq!((f.detector.as_str(), f.location.as_str(), f.member_count), ("block_huffman", "Q2_K blocks", 2));
    assert_eq!(f.status, "encoded");
    assert_eq!(f.savings.baseline_bytes, 2 * 400 * 84);
    assert_eq!(f.vram_bytes + f.savings.net_bytes, f.savings.baseline_bytes);
    // Scratch is one tensor (smaller than the window), not the sum of both.
    let scratch = f.metrics["scratchBytes"].as_u64().unwrap();
    assert_eq!(scratch, 400 * 84);
    let data = f.metrics["dataBytes"].as_u64().unwrap();
    let tables = f.metrics["tableBytes"].as_u64().unwrap();
    assert_eq!(f.vram_bytes, data + tables + scratch);
    assert_eq!(r.tensors_skipped, 0);
    assert_eq!(r.bytes_read, r.total_model_bytes);
}

#[test]
fn the_decode_window_is_counted_once_per_model() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    zero_gguf(&path, &[("a", 10, 84, 800), ("b", 11, 110, 400)]);
    let r = scan(&path).unwrap();
    let coded: Vec<_> = r.findings.iter().filter(|f| f.status != "potential").collect();
    assert_eq!(coded.len(), 2);
    let scratch: u64 = coded.iter().map(|f| f.metrics["scratchBytes"].as_u64().unwrap()).sum();
    assert_eq!(scratch, 800 * 84);
}

#[test]
fn f32_that_holds_16_bit_values_is_left_to_the_16_bit_codecs() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let words = |f: fn(u32) -> u32| (0..1024).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<u8>>();
    // BF16 values (low 16 bits zero) and FP16 values (low 13 bits zero, FP16 exponent range).
    let bf = words(|i| (0x3f80 + i % 16) << 16);
    let fp = words(|i| 0x3f80_0000 + ((i % 16) << 13));
    let real = words(|i| 0x3f80_0001 + i % 16);
    let tensors: Vec<(String, &str, Vec<u8>)> =
        [("bf", bf), ("fp", fp), ("real", real)].iter().flat_map(|(name, data)| (0..3).map(move |l| (format!("l.{l}.{name}"), "F32", data.clone()))).collect();
    safetensors(&path, &tensors);
    let r = scan(&path).unwrap();
    let found: Vec<&str> = r.findings.iter().filter(|f| f.status != "potential").map(|f| f.location.as_str()).collect();
    assert_eq!(found, ["l.*.real"]);
}

#[test]
fn reads_amaf_and_codes_its_low_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let (src, amaf) = (dir.path().join("m.safetensors"), dir.path().join("m.amaf"));
    let mut s = 0x9e37_79b9u32;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    // Two hi bytes, low bytes skewed to small values.
    let data: Vec<u8> = (0..200_000)
        .flat_map(|_| {
            let hi = 0x3b + (r() % 2) as u8;
            [(r() % 256).min(r() % 256).min(r() % 256) as u8, hi]
        })
        .collect();
    safetensors(&src, &[("w".into(), "BF16", data)]);
    let st = amafloat_core::safetensors::SafeTensorsFile::open(&src).unwrap();
    amafloat_core::container::compress(&st, &amaf, 4096).unwrap();

    let report = scan(&amaf).unwrap();
    assert_eq!(report.format_label, "AMAF");
    let coded: Vec<_> = report.findings.iter().filter(|f| f.status != "potential").collect();
    assert_eq!(coded.len(), 1);
    let f = coded[0];
    assert_eq!((f.detector.as_str(), f.members.len()), ("lo_given_hi", 1));
    assert_eq!(f.savings.baseline_bytes, 200_000);
    assert!(f.savings.net_bytes > 5_000, "{}", f.savings.net_bytes);
    assert_eq!(report.tensors_skipped, 0);
    assert!(report.total_model_bytes > 200_000 && report.total_model_bytes < 400_000);
}

#[test]
fn tied_lm_head_is_a_disk_saving_only() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let data: Vec<u8> = (0..4096u32).flat_map(|i| (i.wrapping_mul(2_654_435_761) as u16).to_le_bytes()).collect();
    let t = vec![("model.embed_tokens.weight".to_string(), "BF16", data.clone()), ("lm_head.weight".to_string(), "BF16", data.clone())];
    safetensors(&path, &t);
    std::fs::write(dir.path().join("config.json"), r#"{"tie_word_embeddings":true}"#).unwrap();
    let r = scan(&path).unwrap();

    // The runtime holds one copy of tied weights: VRAM counts it once.
    assert_eq!(r.total_model_bytes, data.len() as u64);
    let disk: Vec<_> = r.findings.iter().filter(|f| f.status == "disk").collect();
    assert_eq!(disk.len(), 1);
    assert_eq!(disk[0].members, ["model.embed_tokens.weight", "lm_head.weight"]);
    assert_eq!(disk[0].savings.net_bytes, data.len() as u64);
    assert_eq!(disk[0].vram_bytes, 0);
    assert!(r.findings.iter().all(|f| f.status == "disk" || (f.tensor_name != "lm_head.weight" && f.detector != "inter_tensor_duplicate")));
    assert_eq!(r.summary["vramNetBytes"], 0);
}

#[test]
fn equal_untied_embeddings_keep_both_runtime_allocations() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let data = vec![0; 2048];
    safetensors(&path, &[("model.embed_tokens.weight".into(), "BF16", data.clone()), ("lm_head.weight".into(), "BF16", data.clone())]);
    // A standalone file has no runtime contract: equal bytes establish disk savings only.
    for config in [None, Some(r#"{"tie_word_embeddings":false}"#)] {
        if let Some(config) = config {
            std::fs::write(dir.path().join("config.json"), config).unwrap();
        }
        let r = amafloat_scan::scan_codecs(&path).unwrap();
        assert_eq!(r.total_model_bytes, 4096);
        assert_eq!(r.tensors_scanned, 2);
        assert_eq!(r.detector_config["allocationPolicy"], "separate");
        let disk = r.findings.iter().find(|f| f.status == "disk").unwrap();
        assert_eq!(disk.savings.net_bytes, 2048);
        assert!(disk.description.contains("allocations remain separate"));
    }
}

#[test]
fn configured_tie_is_independent_of_stored_head_values() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    safetensors(&path, &[("model.embed_tokens.weight".into(), "BF16", vec![0; 2048]), ("lm_head.weight".into(), "BF16", vec![1; 2048])]);
    std::fs::write(dir.path().join("config.json"), r#"{"tie_word_embeddings":true}"#).unwrap();
    let r = amafloat_scan::scan_codecs(&path).unwrap();
    assert_eq!(r.total_model_bytes, 2048);
    assert_eq!(r.tensors_scanned, 1);
    assert_eq!(r.detector_config["allocationPolicy"], "tied_embeddings");
    // The runtime ignores the stored head, but unequal contents cannot be disk-deduplicated.
    assert!(!r.findings.iter().any(|f| f.status == "disk"));
    let independent = amafloat_scan::scan_with_policy(&path, None, amafloat_scan::allocation::AllocationPolicy::Separate).unwrap();
    assert_eq!(independent.total_model_bytes, 4096);
    assert_eq!(independent.tensors_scanned, 2);
}

#[test]
fn mixed_gguf_uses_one_window_and_counts_only_verified_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    zero_gguf(&path, &[("a", 12, 144, 200), ("b", 13, 176, 200), ("c", 14, 210, 200)]);
    let r = amafloat_scan::scan_codecs(&path).unwrap();
    assert_eq!(r.findings.len(), 3);
    assert_eq!(r.tensors_scanned, 3);
    let mut cost = 210 * 200;
    for f in &r.findings {
        assert_eq!(f.status, "encoded");
        cost += f.metrics["dataBytes"].as_u64().unwrap() + f.metrics["tableBytes"].as_u64().unwrap();
    }
    assert_eq!(r.summary["vramNetBytes"], r.total_model_bytes - cost);
}

#[test]
fn conditional_low_bytes_save_space_even_when_both_planes_look_uniform() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let words: Vec<u8> = (0..32768u32).flat_map(|i| [((i & 15) | ((i >> 4) & 240)) as u8, i as u8]).collect();
    let tensors = (0..6).map(|i| (format!("w.{i}"), "BF16", words.clone())).collect::<Vec<_>>();
    safetensors(&path, &tensors);
    let r = amafloat_scan::scan_codecs(&path).unwrap();
    assert_eq!(r.findings.len(), 1);
    assert_eq!(r.findings[0].member_count, 6);
    assert_eq!(r.findings[0].category, "bit_plane");
    assert!(r.summary["vramNetBytes"].as_u64().unwrap() > 20000);

    // All possible values equally frequent. No false saving from the tables.
    let uniform: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    safetensors(&path, &[("a".into(), "BF16", uniform.clone()), ("b".into(), "BF16", uniform)]);
    assert!(amafloat_scan::scan_codecs(&path).unwrap().findings.is_empty());
}

#[test]
fn local_magnitude_classes_win_over_one_shared_histogram() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let mut data = Vec::new();
    for i in 0..4096u32 {
        let exp = 80 + ((i / 64 + i) % 16) as u16;
        for value in 0..256u16 {
            data.extend(((exp << 7) | (value & 127) | ((value & 128) << 8)).to_le_bytes());
        }
    }
    let tensors = (0..3).map(|i| (format!("w.{i}"), "BF16", data.clone())).collect::<Vec<_>>();
    safetensors(&path, &tensors);
    let report = amafloat_scan::scan_codecs(&path).unwrap();
    assert_eq!(report.findings.len(), 1);
    let f = &report.findings[0];
    assert_eq!(f.detector, "block_rans");
    assert!(f.metrics["huffmanBytes"].as_u64().unwrap() > f.metrics["ransBytes"].as_u64().unwrap() + 500000);
    assert_eq!(f.vram_bytes, f.metrics["ransBytes"].as_u64().unwrap() + f.metrics["scratchBytes"].as_u64().unwrap());
}
