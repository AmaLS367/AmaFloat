//! MLP neurons whose input and output vectors predict each other.

use amafloat_scan::scan;

#[test]
fn finds_neurons_linked_across_the_mlp() {
    let mut x = 11u64;
    let mut noise = move || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    };
    // 32 neurons, 512 wide. The first 16 have `up` and `down` following `gate`.
    let (neurons, dim) = (32, 512);
    let gate: Vec<f32> = (0..neurons * dim).map(|_| noise()).collect();
    let follow = |i: usize, noise: &mut dyn FnMut() -> f32| if i / dim < 16 { 0.8 * gate[i] + 0.3 * noise() } else { noise() };
    let up: Vec<f32> = (0..neurons * dim).map(|i| follow(i, &mut noise)).collect();
    // `down` is [dim, neurons]: a neuron is a column.
    let down: Vec<f32> = (0..dim * neurons).map(|i| follow(i % neurons * dim + i / neurons, &mut noise)).collect();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let size = neurons * dim * 4;
    let entry = |at: usize, name: &str, rows: usize, cols: usize| {
        format!(r#""model.layers.0.mlp.{name}.weight":{{"dtype":"F32","shape":[{rows},{cols}],"data_offsets":[{},{}]}}"#, at * size, (at + 1) * size)
    };
    let header = format!("{{{},{},{}}}", entry(0, "gate_proj", neurons, dim), entry(1, "up_proj", neurons, dim), entry(2, "down_proj", dim, neurons));
    let mut b = (header.len() as u64).to_le_bytes().to_vec();
    b.extend(header.bytes());
    [gate, up, down].iter().flatten().for_each(|v| b.extend(v.to_le_bytes()));
    std::fs::write(&path, b).unwrap();

    let report = scan(&path).unwrap();
    let found: Vec<_> = report.findings.iter().filter(|f| f.detector == "neuron_link").collect();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].metrics["predicted"], 16);
    assert_eq!(found[0].members.len(), 3);
    // Two of three vectors at over one bit per weight.
    assert!((1500..6000).contains(&found[0].savings.net_bytes), "{}", found[0].savings.net_bytes);
}
