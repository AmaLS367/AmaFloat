//! Rows that a short formula of other rows predicts.

use amafloat_scan::scan;

/// Uniform noise in [-1, 1), seeded.
fn noise(seed: u64) -> impl FnMut() -> f32 {
    let mut x = seed;
    move || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// Scan one `rows × 1024` F32 matrix for findings of one detector.
fn findings(values: &[f32], detector: &str) -> Vec<(String, u64, u64)> {
    let rows = values.len() / 1024;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    let header = format!(r#"{{"w.weight":{{"dtype":"F32","shape":[{rows},1024],"data_offsets":[0,{}]}}}}"#, values.len() * 4);
    let mut b = (header.len() as u64).to_le_bytes().to_vec();
    b.extend(header.bytes());
    values.iter().for_each(|v| b.extend(v.to_le_bytes()));
    std::fs::write(&path, b).unwrap();
    let report = scan(&path).unwrap();
    report
        .findings
        .iter()
        .filter(|f| f.detector == detector)
        .map(|f| (f.status.clone(), f.metrics["predicted"].as_u64().unwrap(), f.savings.net_bytes))
        .collect()
}

#[test]
fn finds_a_row_made_of_other_rows() {
    let mut r = noise(1);
    let mut m: Vec<f32> = (0..64 * 1024).map(|_| r()).collect();
    for j in 0..1024 {
        m[5 * 1024 + j] = 0.8 * m[9 * 1024 + j] - 0.6 * m[20 * 1024 + j] + 0.05 * r();
    }
    let f = findings(&m, "row_formula");
    assert_eq!(f.len(), 1, "{f:?}");
    let (status, predicted, net) = &f[0];
    assert_eq!(status, "potential");
    // Of the three related rows only one can be predicted: the other two feed its formula.
    assert_eq!(*predicted, 1);
    // 1024 weights, residual about 1/17 of the spread: about 4 bits each.
    assert!((300..800).contains(net), "{net}");
}

#[test]
fn noise_has_no_formula() {
    let mut r = noise(2);
    let m: Vec<f32> = (0..64 * 1024).map(|_| r()).collect();
    assert_eq!(findings(&m, "row_formula"), []);
}

#[test]
fn finds_heads_that_repeat_their_partner() {
    // Four heads of 64 rows: head 1 follows head 0 and head 3 follows head 2.
    let mut r = noise(3);
    let mut m: Vec<f32> = (0..256 * 1024).map(|_| r()).collect();
    for (to, from, w) in [(1, 0, -0.9), (3, 2, 0.7)] {
        for j in 0..64 * 1024 {
            m[to * 64 * 1024 + j] = w * m[from * 64 * 1024 + j] + 0.2 * r();
        }
    }
    let f = findings(&m, "head_pair");
    assert_eq!(f.len(), 1, "{f:?}");
    assert_eq!(f[0].1, 128);
    // 128 rows of 1024 weights at about 2 bits each.
    assert!((20_000..50_000).contains(&f[0].2), "{}", f[0].2);
}

#[test]
fn noise_has_no_head_pairs() {
    let mut r = noise(4);
    let m: Vec<f32> = (0..256 * 1024).map(|_| r()).collect();
    assert_eq!(findings(&m, "head_pair"), []);
}

#[test]
fn finds_groups_of_more_than_two_heads() {
    // Eight heads of 64 rows in two groups of four: each follows the first of its group.
    let mut r = noise(5);
    let mut m: Vec<f32> = (0..512 * 1024).map(|_| r()).collect();
    for group in [0, 4] {
        for k in 1..4 {
            for j in 0..64 * 1024 {
                m[(group + k) * 64 * 1024 + j] = 0.8 * m[group * 64 * 1024 + j] + 0.2 * r();
            }
        }
    }
    let f = findings(&m, "head_pair");
    assert_eq!(f.len(), 1, "{f:?}");
    assert_eq!(f[0].1, 384);
}
