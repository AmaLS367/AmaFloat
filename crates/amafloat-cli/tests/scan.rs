use std::process::Command;

#[test]
fn scans_good_paths_and_fails_on_bad_one() {
    let dir = tempfile::tempdir().unwrap();
    let header = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut b = (header.len() as u64).to_le_bytes().to_vec();
    b.extend(header.bytes());
    b.extend([0; 8]);
    std::fs::write(dir.path().join("good.safetensors"), b).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_amafloat"))
        .current_dir(dir.path())
        .args(["scan", "good.safetensors", "missing.gguf", "--json", "out.json"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(!out.status.success());
    assert!(stdout.contains("FAIL") && stdout.contains("missing.gguf"), "{stdout}");
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join("out.json")).unwrap()).unwrap();
    assert_eq!(json.as_array().unwrap().len(), 1);
}

#[test]
#[cfg(not(feature = "cuda"))]
fn gpu_needs_the_cuda_build() {
    let out = Command::new(env!("CARGO_BIN_EXE_amafloat")).args(["scan", "x.gguf", "--gpu"]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--features cuda"));
}

#[test]
fn codecs_only_skips_the_pattern_search_and_counts_i8() {
    let dir = tempfile::tempdir().unwrap();
    let header = r#"{"a":{"dtype":"I8","shape":[8192],"data_offsets":[0,8192]},"b":{"dtype":"I8","shape":[8192],"data_offsets":[8192,16384]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.bytes());
    bytes.extend([0; 16384]);
    std::fs::write(dir.path().join("weights.safetensors"), bytes).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_amafloat"))
        .current_dir(dir.path())
        .args(["scan", "--codecs-only", "weights.safetensors", "--json", "out.json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join("out.json")).unwrap()).unwrap();
    assert_eq!(json["depth"], "codecs");
    assert_eq!(json["tensorsScanned"], 2);
    assert_eq!(json["bytesRead"], 16384);
    assert_eq!(json["findings"].as_array().unwrap().len(), 1);
    assert_eq!(json["findings"][0]["status"], "encoded");
    assert_eq!(json["summary"]["vramNetBytes"], json["findings"][0]["savings"]["netBytes"]);
}
