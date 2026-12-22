use std::path::Path;

use amafloat_scan::model::Model;

fn string(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// GGUF v3 with `(name, ggml type, dims, data)` tensors, 32-byte aligned.
fn gguf(split: Option<u16>, tensors: &[(&str, u32, &[u64], Vec<u8>)]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(u64::from(split.is_some()).to_le_bytes());
    if let Some(n) = split {
        string(&mut b, "split.count");
        b.extend(2u32.to_le_bytes()); // u16
        b.extend(n.to_le_bytes());
    }
    let mut data = Vec::new();
    for (name, ty, dims, d) in tensors {
        string(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|x| b.extend(x.to_le_bytes()));
        b.extend(ty.to_le_bytes());
        b.extend((data.len() as u64).to_le_bytes());
        data.extend(d);
        data.resize(data.len().next_multiple_of(32), 0);
    }
    // No padding after the last tensor, so every truncation cuts something needed.
    let last = tensors.last().map_or(0, |t| t.3.len().next_multiple_of(32) - t.3.len());
    data.truncate(data.len() - last);
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(data);
    b
}

fn open(bytes: &[u8]) -> anyhow::Result<Model> {
    let dir = tempfile::tempdir()?;
    let p = dir.path().join("m.gguf");
    std::fs::write(&p, bytes)?;
    Model::open(&p)
}

fn f32s() -> Vec<u8> {
    (0..6).flat_map(|i| (i as f32).to_le_bytes()).collect()
}

fn two_tensors() -> Vec<u8> {
    gguf(None, &[("odd", 34, &[10], vec![1; 40]), ("w", 0, &[3, 2], f32s())])
}

#[test]
fn reads_gguf_f32_and_unknown_type() {
    let m = open(&two_tensors()).unwrap();
    assert_eq!(m.tensors[1].shape, vec![2, 3]);
    assert_eq!(m.data(1), f32s());
    assert_eq!(m.tensors[0].dtype, "ggml:34");
    assert_eq!(m.tensors[0].stored_bytes, 64);
}

#[test]
fn truncated_gguf_is_an_error() {
    let bytes = two_tensors();
    for cut in 0..bytes.len() {
        assert!(open(&bytes[..cut]).is_err(), "cut at {cut}");
    }
}

#[test]
fn split_gguf_is_refused() {
    let err = open(&gguf(Some(2), &[("w", 0, &[6], f32s())])).err().unwrap();
    assert!(format!("{err:#}").contains("split"));
}

#[test]
fn reads_safetensors_directory() {
    let dir = tempfile::tempdir().unwrap();
    for (file, name) in [("a.safetensors", "x"), ("b.safetensors", "y")] {
        let header = format!(r#"{{"{name}":{{"dtype":"F32","shape":[6],"data_offsets":[0,24]}}}}"#);
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend(header.bytes());
        b.extend(f32s());
        std::fs::write(dir.path().join(file), b).unwrap();
    }
    let m = Model::open(Path::new(dir.path())).unwrap();
    assert_eq!(m.tensors.len(), 2);
    assert_eq!(m.data(1), f32s());
}

#[test]
fn quantized_blocks_have_their_exact_size() {
    // Two Q2_K blocks; the file pads them to the next 32 bytes.
    let m = open(&gguf(None, &[("q", 10, &[256, 2], vec![0; 168]), ("w", 0, &[3, 2], f32s())])).unwrap();
    assert_eq!(m.tensors[0].stored_bytes, 168);
}
