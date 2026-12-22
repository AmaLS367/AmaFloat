//! The inter-tensor detectors must report exactly what AmaBits reports on the same files.

use std::path::Path;

use amafloat_scan::scan;

#[derive(serde::Deserialize)]
struct Expected {
    totals: (u64, u64),
    findings: Vec<(String, String, u64)>,
}

fn check(kind: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let expected: Expected = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("inter.{kind}.expected.json"))).unwrap()).unwrap();
    let report = scan(&dir.join(format!("inter.{kind}"))).unwrap();
    let mut got: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.detector.starts_with("inter_tensor") || f.detector.ends_with("_inter_region"))
        .map(|f| (f.id.clone(), f.detector.clone(), f.savings.net_bytes))
        .collect();
    got.sort();
    let missing: Vec<_> = expected.findings.iter().filter(|e| !got.contains(e)).collect();
    let extra: Vec<_> = got.iter().filter(|g| !expected.findings.contains(g)).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "{kind}: {} expected, {} got\nmissing: {missing:#?}\nextra: {extra:#?}",
        expected.findings.len(),
        got.len()
    );
    let totals =
        (report.overlap_accounting["rawSumInterTensorBytes"].as_u64().unwrap(), report.overlap_accounting["nonOverlappingTotalBytes"].as_u64().unwrap());
    assert_eq!(totals, expected.totals, "{kind}");
}

#[test]
fn matches_amabits_on_safetensors() {
    check("safetensors");
}

#[test]
fn matches_amabits_on_gguf() {
    check("gguf");
}

#[test]
fn matches_amabits_on_amaf() {
    check("amaf");
}
