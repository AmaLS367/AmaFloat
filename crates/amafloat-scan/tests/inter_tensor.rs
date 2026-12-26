//! Relations between tensors: found wherever they are, not only where a constant step looks.

use std::path::Path;

use amafloat_scan::scan;

#[derive(serde::Deserialize)]
struct Expected {
    totals: (u64, u64),
    findings: Vec<(String, String, u64)>,
}

/// The files hold planted pairs (see `make_inter.py`); the numbers are this scanner's own.
/// They left AmaBits' when sampling stopped keeping to one column and the head of a tensor.
fn check(kind: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let expected: Expected = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("inter.{kind}.expected.json"))).unwrap()).unwrap();
    let (got, totals) = found(&dir.join(format!("inter.{kind}")));
    if std::env::var_os("UPDATE_EXPECTED").is_some() {
        let rows: Vec<String> = got.iter().map(|g| serde_json::to_string(g).unwrap()).collect();
        let text = format!("{{\"totals\": [{}, {}], \"findings\": [\n{}\n]}}\n", totals.0, totals.1, rows.join(",\n"));
        std::fs::write(dir.join(format!("inter.{kind}.expected.json")), text).unwrap();
        return;
    }
    assert_eq!(got, expected.findings, "{kind}");
    assert_eq!(totals, expected.totals, "{kind}");
}

type Found = (Vec<(String, String, u64)>, (u64, u64));

fn found(path: &Path) -> Found {
    let report = scan(path).unwrap();
    let mut got: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.detector.starts_with("inter_tensor") || f.detector.ends_with("_inter_region"))
        .map(|f| (f.id.clone(), f.detector.clone(), f.savings.net_bytes))
        .collect();
    got.sort();
    let total = |key: &str| report.overlap_accounting[key].as_u64().unwrap();
    (got, (total("rawSumInterTensorBytes"), total("nonOverlappingTotalBytes")))
}

#[test]
fn finds_the_planted_pairs_in_safetensors() {
    check("safetensors");
}

#[test]
fn finds_the_planted_pairs_in_gguf() {
    check("gguf");
}

#[test]
fn finds_the_planted_pairs_in_amaf() {
    check("amaf");
}

/// The same weights, coded: every pair of the uncoded file is seen, unrelated tensors are not.
#[test]
fn coding_does_not_hide_pairs() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let ids =
        |kind: &str| -> Vec<String> { found(&dir.join(format!("inter.{kind}"))).0.into_iter().map(|f| f.0).filter(|id| id.starts_with("inter_")).collect() };
    assert_eq!(ids("amaf"), ids("safetensors"));
    assert!(ids("amaf").iter().all(|id| !id.contains("unrelated")));
}

const ROWS: usize = 512;
const COLS: usize = 1024;

/// Scan two BF16 layers of `ROWS × COLS`: 256 values at a constant step are all of column 0.
fn two_layers(weight: impl Fn(usize, usize, &mut dyn FnMut() -> f32) -> f32) -> Vec<(String, String, u64)> {
    let mut x = 9u64;
    let mut noise = move || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    };
    let size = 2 * ROWS * COLS;
    let entry =
        |layer: usize| format!(r#""blk.{layer}.w.weight":{{"dtype":"BF16","shape":[{ROWS},{COLS}],"data_offsets":[{},{}]}}"#, layer * size, (layer + 1) * size);
    let header = format!("{{{},{}}}", entry(0), entry(1));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.bytes());
    for layer in 0..2 {
        for i in 0..ROWS * COLS {
            file.extend(((weight(layer, i, &mut noise).to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.safetensors");
    std::fs::write(&path, file).unwrap();
    found(&path).0
}

/// A sign both layers share, different at every position.
fn shared_sign(i: usize) -> f32 {
    if (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 63 == 1 { 1.0 } else { -1.0 }
}

#[test]
fn one_shared_column_is_not_a_related_tensor() {
    let f = two_layers(|_, i, noise| if i.is_multiple_of(COLS) { shared_sign(i) * noise().abs() } else { noise() });
    assert_eq!(f, []);
}

#[test]
fn a_relation_outside_the_first_column_is_found() {
    let f = two_layers(|_, i, noise| if i.is_multiple_of(COLS) { noise() } else { shared_sign(i) * noise().abs() });
    assert_eq!(f.len(), 1, "{f:?}");
}

#[test]
fn a_relation_of_the_first_rows_only_is_not_priced_for_all() {
    let f = two_layers(|_, i, noise| if i < 32 * COLS { shared_sign(i) * noise().abs() } else { noise() });
    // A sixteenth of the signs is worth at most an eighth of a bit times a sixteenth.
    let whole = (ROWS * COLS / 8) as u64;
    assert!(f.iter().all(|f| f.2 < whole / 10), "{f:?}");
}
