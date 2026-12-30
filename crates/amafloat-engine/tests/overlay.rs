//! What the loader gives with an overlay, on the CPU, against a merged model:
//! AMAF_OVERLAY_BASE, AMAF_OVERLAY_DIR and AMAF_OVERLAY_MERGED, `cargo test --test overlay -- --ignored`.

use std::path::PathBuf;

use amafloat_engine::loader::{Bytes, Edits, load_edited, load_raw};

#[test]
#[ignore = "needs a model, its overlay and the merged model"]
fn overlaid_weights_are_the_merged_ones() {
    let dir = |v: &str| PathBuf::from(std::env::var_os(v).unwrap_or_else(|| panic!("{v}")));
    let files = |d: PathBuf| -> Vec<PathBuf> {
        let mut v: Vec<_> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "amaf")).collect();
        v.sort();
        v
    };
    let (base, merged) = (files(dir("AMAF_OVERLAY_BASE")), files(dir("AMAF_OVERLAY_MERGED")));
    let t0 = std::time::Instant::now();
    let edits = Edits::open(&dir("AMAF_OVERLAY_DIR"), &base).unwrap();
    println!("{} ({:.2} s)", edits.describe(""), t0.elapsed().as_secs_f64());
    let (a, b) = (load_edited(&base, "", Some(&edits)).unwrap(), load_raw(&merged, "").unwrap());
    let (mut n, mut bytes, mut s) = (0, 0, 0.0);
    for (name, t) in a.iter().filter(|(_, t)| matches!(t.bytes, Bytes::Edited(..))) {
        let t0 = std::time::Instant::now();
        let x = t.data().unwrap();
        s += t0.elapsed().as_secs_f64();
        assert!(*x == *b[name].data().unwrap(), "{name}");
        assert!(t.fingerprint().unwrap() != t.unedited().fingerprint().unwrap());
        (n, bytes) = (n + 1, bytes + x.len());
    }
    assert!(n > 0);
    println!("{n} tensors, {:.2} GB: the merged bytes; read and edited at {:.2} GB/s", bytes as f64 / 1e9, bytes as f64 / 1e9 / s);
}
