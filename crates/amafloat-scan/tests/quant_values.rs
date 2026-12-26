//! The detectors that predict weights also read quantized GGUF tensors.

use amafloat_scan::{report::ScanReport as Report, scan};

/// Gaussian-like noise (sum of 4 uniforms), seeded, variance 1.
fn noise(seed: u64) -> impl FnMut() -> f32 {
    let mut x = seed;
    move || {
        let mut s = 0.0;
        for _ in 0..4 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            s += ((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
        }
        s * 0.75f32.sqrt()
    }
}

fn f16(x: f32) -> [u8; 2] {
    // Positive normal values only.
    let b = x.to_bits();
    ((((b >> 23) - 112) << 10 | (b >> 13 & 0x3ff)) as u16).to_le_bytes()
}

/// Q4_K as ggml packs it, with plain min/max scales.
fn q4_k(w: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in w.chunks(256) {
        let range: Vec<(f32, f32)> = block
            .chunks(32)
            .map(|s| {
                let low = s.iter().fold(0f32, |a, &v| a.min(v));
                ((s.iter().fold(low, |a, &v| a.max(v)) - low) / 15.0, -low)
            })
            .collect();
        let d = range.iter().fold(1e-3f32, |a, r| a.max(r.0)) / 63.0;
        let dmin = range.iter().fold(1e-3f32, |a, r| a.max(r.1)) / 63.0;
        let s: Vec<u8> = range.iter().map(|r| (r.0 / d).round().clamp(1.0, 63.0) as u8).collect();
        let m: Vec<u8> = range.iter().map(|r| (r.1 / dmin).round().min(63.0) as u8).collect();
        out.extend(f16(d));
        out.extend(f16(dmin));
        out.extend((0..4).map(|i| s[i] | s[i + 4] >> 4 << 6));
        out.extend((0..4).map(|i| m[i] | m[i + 4] >> 4 << 6));
        out.extend((0..4).map(|i| s[i + 4] & 15 | (m[i + 4] & 15) << 4));
        let code = |i: usize| ((block[i] + dmin * f32::from(m[i / 32])) / (d * f32::from(s[i / 32]))).round().clamp(0.0, 15.0) as u8;
        for j in (0..256).step_by(64) {
            out.extend((j..j + 32).map(|i| code(i) | code(i + 32) << 4));
        }
    }
    out
}

/// Scan a GGUF file of Q4_K matrices.
fn scan_q4_k(tensors: &[(&str, usize, usize, Vec<f32>)]) -> Report {
    let (mut b, mut data) = (b"GGUF".to_vec(), Vec::new());
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(0u64.to_le_bytes());
    for (name, rows, cols, w) in tensors {
        assert_eq!(w.len(), rows * cols);
        b.extend((name.len() as u64).to_le_bytes());
        b.extend(name.bytes());
        b.extend(2u32.to_le_bytes());
        b.extend((*cols as u64).to_le_bytes());
        b.extend((*rows as u64).to_le_bytes());
        b.extend(12u32.to_le_bytes());
        b.extend((data.len() as u64).to_le_bytes());
        data.extend(q4_k(w));
        data.resize(data.len().next_multiple_of(32), 0);
    }
    b.resize(b.len().next_multiple_of(32), 0);
    b.extend(data);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m.gguf");
    std::fs::write(&path, b).unwrap();
    scan(&path).unwrap()
}

/// Net bytes and `predicted` of a detector's findings.
fn found(r: &Report, detector: &str) -> Vec<(u64, u64)> {
    r.findings.iter().filter(|f| f.detector == detector).map(|f| (f.savings.net_bytes, f.metrics["predicted"].as_u64().unwrap_or(0))).collect()
}

const PREDICTORS: [&str; 4] = ["row_formula", "head_pair", "prev_layer", "neuron_link"];

/// Information a predictor of correlation `r` gives about a Gaussian weight, in bits.
fn bits(r: f64) -> f64 {
    -0.5 * (1.0 - r * r).log2()
}

#[test]
fn finds_a_quantized_row_made_of_others() {
    let mut r = noise(1);
    let mut m: Vec<f32> = (0..64 * 1024).map(|_| r()).collect();
    for j in 0..1024 {
        m[5 * 1024 + j] = 0.8 * m[9 * 1024 + j] - 0.6 * m[20 * 1024 + j] + 0.3 * r();
    }
    let f = found(&scan_q4_k(&[("blk.0.attn_q.weight", 64, 1024, m)]), "row_formula");
    assert_eq!(f.len(), 1, "{f:?}");
    assert_eq!(f[0].1, 1);
    // At most what the unquantized relation holds: 1.8 bits per weight.
    assert!((100..=(1.8 * 128.0) as u64).contains(&f[0].0), "{f:?}");
}

#[test]
fn an_exact_copy_saves_no_more_than_its_codes() {
    let mut r = noise(2);
    let mut m: Vec<f32> = (0..64 * 1024).map(|_| r()).collect();
    m.copy_within(9 * 1024..10 * 1024, 5 * 1024);
    let f = found(&scan_q4_k(&[("blk.0.attn_q.weight", 64, 1024, m)]), "row_formula");
    assert_eq!(f.len(), 1, "{f:?}");
    assert!((350..=512).contains(&f[0].0), "4 bits of 1024 codes are 512 bytes: {f:?}");
}

#[test]
fn finds_quantized_heads_that_repeat_their_partner() {
    let mut r = noise(3);
    let mut m: Vec<f32> = (0..256 * 1024).map(|_| r()).collect();
    for (to, from) in [(1, 0), (3, 2)] {
        for j in 0..64 * 1024 {
            m[to * 64 * 1024 + j] = 0.8 * m[from * 64 * 1024 + j] + 0.6 * r();
        }
    }
    let f = found(&scan_q4_k(&[("blk.0.attn_q.weight", 256, 1024, m)]), "head_pair");
    assert_eq!(f.len(), 1, "{f:?}");
    assert_eq!(f[0].1, 128);
    let ideal = bits(0.8) * 128.0 * 1024.0 / 8.0;
    assert!((0.8 * ideal..=ideal).contains(&(f[0].0 as f64)), "{f:?} of {ideal}");
}

#[test]
fn finds_a_quantized_layer_that_follows_the_previous_one() {
    let mut r = noise(4);
    let (rows, cols) = (256, 2048);
    let first: Vec<f32> = (0..rows * cols).map(|_| r()).collect();
    let second: Vec<f32> = first.iter().map(|v| 0.6 * v + 0.8 * r()).collect();
    let third: Vec<f32> = (0..rows * cols).map(|_| r()).collect();
    let report =
        scan_q4_k(&[("blk.0.ffn_up.weight", rows, cols, first), ("blk.1.ffn_up.weight", rows, cols, second), ("blk.2.ffn_up.weight", rows, cols, third)]);
    let f: Vec<_> = report.findings.iter().filter(|f| f.detector == "prev_layer").collect();
    assert_eq!(f.len(), 1);
    assert_eq!(f[0].secondary_tensor_name.as_deref(), Some("blk.1.ffn_up.weight"));
    // The codes keep most of the relation and cannot hold more; the tables are paid for.
    let (gross, ideal) = (f[0].savings.gross_bytes as f64, bits(0.6) * (rows * cols) as f64 / 8.0);
    assert!((0.8 * ideal..=ideal).contains(&gross), "{gross} of {ideal}");
    assert!((1000..8000).contains(&f[0].savings.overhead_bytes), "{}", f[0].savings.overhead_bytes);
}

#[test]
fn finds_linked_neurons_by_their_gguf_names() {
    let mut r = noise(5);
    let (neurons, dim) = (256, 512);
    let gate: Vec<f32> = (0..neurons * dim).map(|_| r()).collect();
    let up: Vec<f32> = gate.iter().map(|v| 0.8 * v + 0.6 * r()).collect();
    let down: Vec<f32> = (0..dim * neurons).map(|i| 0.8 * gate[i % neurons * dim + i / neurons] + 0.6 * r()).collect();
    let report =
        scan_q4_k(&[("blk.0.ffn_gate.weight", neurons, dim, gate), ("blk.0.ffn_up.weight", neurons, dim, up), ("blk.0.ffn_down.weight", dim, neurons, down)]);
    let f = found(&report, "neuron_link");
    assert_eq!(f.len(), 1, "{f:?}");
    assert_eq!(f[0].1, neurons as u64);
}

#[test]
fn unrelated_quantized_weights_predict_nothing() {
    let mut r = noise(6);
    let mut m = |rows: usize, cols: usize| -> Vec<f32> {
        // Rows of different scale, as in real matrices.
        (0..rows * cols).map(|i| r() * (1.0 + (i / cols % 7) as f32)).collect()
    };
    let mut t = Vec::new();
    for (gate, up, down, q) in [
        ("blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.weight"),
        ("blk.1.ffn_gate.weight", "blk.1.ffn_up.weight", "blk.1.ffn_down.weight", "blk.1.attn_q.weight"),
    ] {
        t.extend([(gate, 256, 512, m(256, 512)), (up, 256, 512, m(256, 512)), (down, 512, 256, m(512, 256)), (q, 256, 512, m(256, 512))]);
    }
    let report = scan_q4_k(&t);
    for detector in PREDICTORS {
        assert_eq!(found(&report, detector), [], "{detector}");
    }
}
