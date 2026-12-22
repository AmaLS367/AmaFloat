//! Rows predicted from a similar row along a spanning forest (AmaBits `rowSimilarity.ts`).

use serde_json::json;

use super::arith::{ALPHABET, Matrix, observe, payload, residual, zero_bits};
use super::dtype::round_f16;
use super::finding::Draft;
use super::stats::fixed;
use super::stats::{fx, js_round, overhead};

const SKETCH: usize = 64;
const MIN_COS: f64 = 0.45;
const TOP: usize = 6;
const CHUNKS: usize = 8;

pub(crate) fn detect(m: &Matrix) -> Option<Draft> {
    let (rows, w) = (m.sample_rows(), m.width);
    if rows < 16 || w < 16 {
        return None;
    }
    let row = |r: usize| &m.values[r * w..(r + 1) * w];
    let mut norms = vec![0f64; rows];
    let mut valid = vec![false; rows];
    let mut non_finite = 0usize;
    for r in 0..rows {
        let mut sum = 0f64;
        let mut bad = false;
        for &v in row(r) {
            if !v.is_finite() {
                non_finite += 1;
                bad = true;
                continue;
            }
            let v = f64::from(v);
            if v.abs() > 1e18 {
                return None;
            }
            sum += v * v;
        }
        norms[r] = sum.sqrt();
        valid[r] = !bad && norms[r] > 1e-12;
    }
    if non_finite as f64 > (rows * w) as f64 * 0.02 || valid.iter().filter(|&&v| v).count() < 8 {
        return None;
    }

    // A deterministic count sketch per row finds candidate neighbours.
    let buckets: Vec<(usize, f64)> =
        (1..=w as u32).map(|c| ((c.wrapping_mul(2_654_435_761) >> 26) as usize, if c.wrapping_mul(1_597_334_677) >> 31 != 0 { -1.0 } else { 1.0 })).collect();
    let mut sketch = vec![0f32; rows * SKETCH];
    for r in (0..rows).filter(|&r| valid[r]) {
        let s = &mut sketch[r * SKETCH..(r + 1) * SKETCH];
        for (&v, &(bucket, sign)) in row(r).iter().zip(&buckets) {
            s[bucket] = (f64::from(s[bucket]) + sign * f64::from(v)) as f32;
        }
        let norm = s.iter().fold(0f64, |a, &x| a + f64::from(x) * f64::from(x));
        let inverse = if norm > 1e-24 { 1.0 / norm.sqrt() } else { 0.0 };
        s.iter_mut().for_each(|x| *x = (f64::from(*x) * inverse) as f32);
    }

    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f64, |d, (&x, &y)| d + f64::from(x) * f64::from(y));
    let mut adjacent: Vec<Vec<(usize, f64)>> = vec![Vec::new(); rows];
    for r in 0..rows {
        if !valid[r] {
            continue;
        }
        let mut ids = [usize::MAX; TOP];
        let mut scores = [-1f32; TOP];
        let own = &sketch[r * SKETCH..(r + 1) * SKETCH];
        for q in (0..rows).filter(|&q| q != r && valid[q]) {
            let score = dot(own, &sketch[q * SKETCH..(q + 1) * SKETCH]).abs();
            if score > f64::from(scores[TOP - 1]) {
                let mut at = TOP - 1;
                while at > 0 && score > f64::from(scores[at - 1]) {
                    (scores[at], ids[at]) = (scores[at - 1], ids[at - 1]);
                    at -= 1;
                }
                (scores[at], ids[at]) = (score as f32, q);
            }
        }
        let previous = if r > 0 { r - 1 } else { usize::MAX };
        for q in ids.into_iter().chain([previous]) {
            if q >= rows || q == r || !valid[q] || norms[r] * norms[q] <= 1e-24 {
                continue;
            }
            let cos = dot(row(r), row(q)) / (norms[r] * norms[q]);
            // Undirected: both ends list the edge.
            if cos.abs() >= MIN_COS && !adjacent[r].iter().any(|e| e.0 == q) {
                adjacent[r].push((q, cos));
                adjacent[q].push((r, cos));
            }
        }
    }

    // Causal maximum spanning forest (Prim).
    let mut visited = vec![false; rows];
    let mut parent = vec![usize::MAX; rows];
    let mut edge = vec![0f32; rows];
    let mut alpha = vec![0f32; rows];
    let mut clusters = 0;
    loop {
        let mut seed = None;
        let mut score = MIN_COS;
        for r in (0..rows).filter(|&r| !visited[r] && valid[r]) {
            for &(to, cos) in &adjacent[r] {
                if !visited[to] && cos.abs() >= score {
                    (score, seed) = (cos.abs(), Some(r));
                }
            }
        }
        let Some(seed) = seed else { break };
        let mut members = vec![seed];
        visited[seed] = true;
        loop {
            let mut next = None;
            let mut strongest = MIN_COS;
            for &u in &members {
                for &(to, cos) in &adjacent[u] {
                    if !visited[to] && cos.abs() > strongest {
                        (strongest, next) = (cos.abs(), Some((u, to, cos)));
                    }
                }
            }
            let Some((u, v, cos)) = next else { break };
            visited[v] = true;
            parent[v] = u;
            edge[v] = cos as f32;
            let denom = norms[u] * norms[u];
            let raw = if denom > 1e-24 { dot(row(v), row(u)) / denom } else { 0.0 };
            let sign = if raw == 0.0 { 0.0 } else { raw.signum() };
            alpha[v] = if (raw - sign).abs() < 0.01 { sign as f32 } else { round_f16(raw) };
            members.push(v);
        }
        clusters += usize::from(members.len() >= 2);
    }

    let meta_bytes = if m.full_height <= 65536 { 4 } else { 6 };
    let predicted = |r: usize, c: usize| m.format.round(f64::from(alpha[r]) * f64::from(m.values[parent[r] * w + c]));
    let mut kept = Vec::new();
    for r in (0..rows).filter(|&r| parent[r] != usize::MAX) {
        let mut hist = [0; ALPHABET];
        let extra = (0..w).map(|c| residual(m.format, m.bits[r * w + c], predicted(r, c), &mut hist)).sum();
        let cost = payload(&hist, w, extra).0 + (meta_bytes * 8) as f64;
        if cost < m.row_stored[r] * 8.0 && cost < zero_bits(m.format, &m.bits[r * w..(r + 1) * w]) - w as f64 * 0.2 {
            kept.push(r);
        }
    }
    if kept.len() < 4.max((rows as f64 * 0.08).ceil() as usize) {
        return None;
    }

    // Pooled accounting over the kept rows.
    let (mut hist, mut zero_hist) = ([0; ALPHABET], [0; ALPHABET]);
    let zero = i64::from(m.format.zero_ordered());
    let (mut extra, mut zero_extra, mut stored) = (0u64, 0u64, 0f64);
    let (mut sum_cos, mut max_cos, mut best_row, mut best_cos) = (0f64, 0f64, kept[0], -1f64);
    for &r in &kept {
        let cos = f64::from(edge[r]).abs();
        sum_cos += cos;
        max_cos = max_cos.max(cos);
        if cos > best_cos {
            (best_cos, best_row) = (cos, r);
        }
        stored += m.row_stored[r];
        for c in 0..w {
            let original = m.bits[r * w + c];
            extra += residual(m.format, original, predicted(r, c), &mut hist);
            zero_extra += observe(i64::from(m.format.ordered(original)), zero, &mut zero_hist);
        }
    }
    let n = kept.len() * w;
    let (bits, unique) = payload(&hist, n, extra);
    let (zero_total, _) = payload(&zero_hist, n, zero_extra);
    let (predicted_bytes, zero_bytes) = (bits / 8.0, zero_total / 8.0);
    let table = overhead(unique, predicted_bytes, 24.0, 2.0);
    let meta = (kept.len() * meta_bytes) as f64 + (rows as f64 / 8.0).ceil();
    let net_stored = stored - predicted_bytes - meta - table;
    let net_order0 = zero_bytes - predicted_bytes - meta - table;
    let mean_cos = sum_cos / kept.len() as f64;
    let gain = net_order0 * 8.0 / n as f64;
    if net_stored < 16.0 || net_order0 < 16.0 || gain < 0.2 || mean_cos < 0.5 {
        return None;
    }

    // Extrapolate the median hit rate over equal chunks: a local cluster must not be scaled up.
    let (mut hits, mut sizes) = ([0usize; CHUNKS], [0usize; CHUNKS]);
    (0..rows).for_each(|r| sizes[r * CHUNKS / rows] += 1);
    kept.iter().for_each(|&r| hits[r * CHUNKS / rows] += 1);
    let mut rates: Vec<f64> = hits.iter().zip(&sizes).map(|(&h, &s)| h as f64 / s as f64).collect();
    rates.sort_by(f64::total_cmp);
    let median = (rates[CHUNKS / 2 - 1] + rates[CHUNKS / 2]) / 2.0;
    let full_exact = kept.len() as f64 + median * m.full_height.saturating_sub(rows) as f64;
    let scale = full_exact / kept.len() as f64;
    let full_rows = js_round(full_exact);
    let full_payload = predicted_bytes * scale;
    let detector = "float_row_similarity";
    let pct = 100.0 * kept.len() as f64 / rows as f64;
    let full_row = m.rows[best_row];
    let (residual_bits, order0_bits) = (bits / n as f64, zero_total / n as f64);
    Some(Draft {
        id: format!("{}:row_similarity", m.tensor),
        family: format!("{detector}:{}", m.encoding),
        partition: format!("{}:all", m.tensor),
        detector,
        category: "repetition",
        title: format!("{} inter-row prediction: {}% rows (|cos|={}, −{} b/w)", m.encoding, fixed(pct, 1), fixed(mean_cos, 2), fixed(gain, 2)),
        description: format!(
            "{} of {rows} sampled rows form {clusters} similarity cluster(s) and predict losslessly via causal spanning forest w[r] ≈ α·w[parent] (residual {} vs order-0 {} bits/weight).",
            kept.len(),
            fixed(residual_bits, 2),
            fixed(order0_bits, 2)
        ),
        location: format!("{} · row {full_row} (max |cos|={})", m.tensor, fixed(max_cos, 2)),
        baseline: m.stored_bytes as f64,
        gross: (stored * scale - full_payload).max(0.0),
        overhead: full_rows * meta_bytes as f64 + (m.full_height as f64 / 8.0).ceil() + overhead(unique, full_payload, 24.0, 2.0),
        overhead_note: format!("{full_rows} parent+α entries + selector bitmap + {unique}-symbol table"),
        codec_hint: "Spanning-forest row prediction + residual rANS".into(),
        z: (net_order0 * 8.0 * 2.0 * std::f64::consts::LN_2).max(0.0).sqrt(),
        samples: n as u64,
        coverage: (rows as f64 / m.full_height as f64).min(1.0),
        method: "Pooled lossless residual vs stored & order-0",
        metrics: json!({ "predictedRows": kept.len(), "sampledRows": rows, "predictedPct": fx(pct, 2), "meanAbsCosine": fx(mean_cos, 4), "maxAbsCosine": fx(max_cos, 4),
            "clusters": clusters, "avgResidualBits": fx(residual_bits, 4), "order0Bits": fx(order0_bits, 4), "gainOverOrder0Bits": fx(gain, 4) }),
        target: json!({ "tensorName": m.tensor, "viewMode": { "kind": "exp_value" }, "row": full_row, "col": 0,
            "region": { "row": full_row, "col": 0, "height": (m.full_height - full_row).min(256), "width": m.full_width.min(512) } }),
        rounded_gross: true,
        ..Draft::default()
    })
}
