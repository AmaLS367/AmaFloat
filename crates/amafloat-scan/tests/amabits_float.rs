//! The float detectors must report exactly what AmaBits reports on the same file.

use std::path::Path;

use amafloat_scan::scan;

#[test]
fn matches_amabits_findings_on_every_float_detector() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let expected: Vec<(String, String, u64)> = serde_json::from_str(&std::fs::read_to_string(dir.join("floats.expected.json")).unwrap()).unwrap();
    let report = scan(&dir.join("floats.safetensors")).unwrap();
    let mut got: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.status == "potential" && f.detector.starts_with("float_"))
        .map(|f| (f.id.clone(), f.detector.clone(), f.savings.net_bytes))
        .collect();
    got.sort();
    let missing: Vec<_> = expected.iter().filter(|e| !got.contains(e)).collect();
    let extra: Vec<_> = got.iter().filter(|g| !expected.contains(g)).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "{} expected, {} got\nmissing: {:#?}\nextra: {:#?}",
        expected.len(),
        got.len(),
        &missing[..missing.len().min(12)],
        &extra[..extra.len().min(12)]
    );
}
