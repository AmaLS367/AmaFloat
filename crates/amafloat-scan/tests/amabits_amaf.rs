//! The `.amaf` detectors must report exactly what AmaBits reports on the same files.

use std::path::Path;

use amafloat_scan::scan;

fn check(name: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let expected: Vec<(String, String, u64)> = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}.expected.json"))).unwrap()).unwrap();
    let report = scan(&dir.join(format!("{name}.amaf"))).unwrap();
    let mut got: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.status == "potential" && !["row_formula", "head_pair", "prev_layer", "neuron_link"].contains(&f.detector.as_str()))
        .map(|f| (f.id.clone(), f.detector.clone(), f.savings.net_bytes))
        .collect();
    got.sort();
    let missing: Vec<_> = expected.iter().filter(|e| !got.contains(e)).collect();
    let extra: Vec<_> = got.iter().filter(|g| !expected.contains(g)).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "{name}: {} expected, {} got\nmissing: {:#?}\nextra: {:#?}",
        expected.len(),
        got.len(),
        &missing[..missing.len().min(12)],
        &extra[..extra.len().min(12)]
    );
}

#[test]
fn matches_amabits_on_what_the_compressor_writes() {
    check("coded");
}

#[test]
fn matches_amabits_on_the_older_encodings() {
    check("crafted");
}
