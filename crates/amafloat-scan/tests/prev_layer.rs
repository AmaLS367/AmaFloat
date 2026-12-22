//! Tensors that the same tensor of the previous layer predicts.

use amafloat_scan::scan;

#[test]
fn finds_a_layer_that_follows_the_previous_one() {
    let mut x = 7u64;
    let mut noise = move || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    };
    let n = 1024;
    let first: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * noise()).collect();
    // Layer 1 repeats layer 0 closely; layer 2 is unrelated.
    let second: Vec<f32> = first.iter().map(|v| v + 0.005 * noise()).collect();
    let third: Vec<f32> = (0..n).map(|_| 1.0 + 0.5 * noise()).collect();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let entry = |l: usize| format!(r#""model.layers.{l}.norm.weight":{{"dtype":"F32","shape":[{n}],"data_offsets":[{},{}]}}"#, l * 4 * n, (l + 1) * 4 * n);
    let header = format!("{{{},{},{}}}", entry(0), entry(1), entry(2));
    let mut b = (header.len() as u64).to_le_bytes().to_vec();
    b.extend(header.bytes());
    [first, second, third].iter().flatten().for_each(|v| b.extend(v.to_le_bytes()));
    std::fs::write(&path, b).unwrap();

    let report = scan(&path).unwrap();
    let found: Vec<_> = report.findings.iter().filter(|f| f.detector == "prev_layer").collect();
    assert_eq!(found.len(), 1);
    let f = found[0];
    assert_eq!(f.tensor_name, "model.layers.0.norm.weight");
    assert_eq!(f.secondary_tensor_name.as_deref(), Some("model.layers.1.norm.weight"));
    // The residual is about 100 times smaller than the spread: over 4 of 32 bits saved.
    assert!((500..1500).contains(&f.savings.net_bytes), "{}", f.savings.net_bytes);
}
