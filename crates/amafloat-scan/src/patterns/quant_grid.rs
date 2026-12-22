//! Weights that are exactly `k * scale` over a row, column, group or tile (AmaBits `quantGrid.ts`).

use serde_json::json;

use super::arith::Matrix;
use super::dtype::Arith;
use super::finding::Draft;
use super::stats::fixed;
use super::stats::{RANS_LOSS, binary_entropy, entropy, fx, js_round, overhead};

#[derive(Default)]
struct Fit {
    asymmetric: bool,
    exact: usize,
    non_zero_exact: usize,
}

#[derive(Default)]
struct Scratch {
    values: Vec<f32>,
    bits: Vec<u32>,
    codes: Vec<u8>,
}

fn fit(format: Arith, values: &[f32], bits: &[u32], codes: &mut [u8]) -> Fit {
    let len = values.len();
    let mut absolute = Vec::with_capacity(len);
    let (mut non_finite, mut min, mut max, mut max_abs) = (0usize, f64::INFINITY, f64::NEG_INFINITY, 0f64);
    for &v in values {
        if !v.is_finite() {
            non_finite += 1;
            continue;
        }
        let v = f64::from(v);
        (min, max) = (min.min(v), max.max(v));
        if v.abs() > 0.0 {
            absolute.push(v.abs());
            max_abs = max_abs.max(v.abs());
        }
    }
    // The codes of the previous unit stay, as they do in AmaBits.
    if non_finite as f64 > len as f64 * 0.25 {
        return Fit::default();
    }
    let zero = format.round(0.0);
    let non_zero = absolute.len();
    if non_zero == 0 {
        codes[..len].fill(128);
        return Fit { exact: bits.iter().filter(|&&b| b == zero).count(), ..Fit::default() };
    }
    absolute.sort_unstable_by(f64::total_cmp);
    let mut distinct: Vec<f64> = Vec::new();
    for &a in &absolute {
        if distinct.last() != Some(&a) {
            distinct.push(a);
            if distinct.len() >= 512 {
                break;
            }
        }
    }
    if distinct.last().is_some_and(|&d| d < max_abs) {
        distinct.push(max_abs);
    }

    // About a dozen positive candidate scales.
    let mut candidates: Vec<f64> = Vec::new();
    let mut add = |s: f64| {
        if s.is_finite() && s > 0.0 && !candidates.iter().any(|&c| (c - s).abs() <= c.max(s) * 1e-4) {
            candidates.push(s);
        }
    };
    add(distinct[0]);
    if distinct.len() >= 2 {
        let smallest = max_abs / 260.0;
        let mut gaps: Vec<f64> = distinct.windows(2).map(|w| w[1] - w[0]).filter(|&d| d > smallest).collect();
        if !gaps.is_empty() {
            gaps.sort_unstable_by(f64::total_cmp);
            for q in [0.0, 0.1, 0.25, 0.5] {
                add(gaps[(gaps.len() as f64 * q).floor() as usize]);
            }
        }
    }
    for k in [3.0, 7.0, 15.0, 31.0, 63.0, 127.0] {
        add(max_abs / k);
    }

    let short = format != Arith::F32;
    let tolerance = match format {
        Arith::Bf16 => 0.012,
        Arith::F16 => 0.002,
        Arith::F32 => 1e-5,
    };
    let enough = 2.0f64.max((non_zero as f64 * 0.4).floor());
    let finite = || values.iter().zip(bits).filter(|(v, _)| v.is_finite()).map(|(&v, &b)| (f64::from(v), b));

    let (mut best_exact, mut best_non_zero, mut scale, mut offset, mut asymmetric, mut max_k) = (-1i64, 0usize, 0f64, 0f64, false, 0f64);
    for &s0 in &candidates {
        let (mut sum_kw, mut sum_kk, mut inliers, mut low, mut high) = (0f64, 0f64, 0usize, 0f64, f64::INFINITY);
        for (v, b) in finite() {
            if v == 0.0 {
                continue;
            }
            let k = js_round(v / s0);
            if k == 0.0 || k.abs() > 127.0 || (v - k * s0).abs() > (v.abs() * tolerance).max(0.22 * s0) {
                continue;
            }
            sum_kw += k * v;
            sum_kk += k * k;
            inliers += 1;
            if !short {
                continue;
            }
            // The scales that still round to these bits.
            let ord = format.ordered(b);
            let below = if ord > 0 { f64::from(format.value(format.unordered(ord - 1))) } else { f64::NEG_INFINITY };
            let above = if ord < 0xffff { f64::from(format.value(format.unordered(ord + 1))) } else { f64::INFINITY };
            if below.is_finite() && above.is_finite() {
                let (a, b) = (0.5 * (below + v) / k, 0.5 * (v + above) / k);
                low = low.max(a.min(b));
                high = high.min(a.max(b));
            }
        }
        if (inliers as f64) < enough {
            continue;
        }
        let s = if short && low > 0.0 && low <= high && high.is_finite() { 0.5 * (low + high) } else { sum_kw / sum_kk };
        let s = f64::from(s as f32);
        if !s.is_finite() || s <= 0.0 {
            continue;
        }
        let (mut exact, mut non_zero_exact, mut largest) = (0i64, 0usize, 0f64);
        for (v, b) in finite() {
            if v == 0.0 {
                exact += i64::from(b == zero);
                continue;
            }
            let k = js_round(v / s);
            if k.abs() <= 127.0 && format.round(k * s) == b {
                exact += 1;
                non_zero_exact += 1;
                largest = largest.max(k.abs());
            }
        }
        if exact > best_exact || (exact == best_exact && largest < max_k) {
            (best_exact, best_non_zero, scale, offset, asymmetric, max_k) = (exact, non_zero_exact, s, 0.0, false, largest);
        }
    }

    // Asymmetric fallback: k * scale + offset.
    if (best_exact as f64) < len as f64 * 0.8 && min.is_finite() && max.is_finite() && max > min {
        let base = f64::from(min as f32);
        let range = max - base;
        for k_max in [7.0, 15.0, 31.0, 63.0, 127.0, 255.0] {
            let s0 = range / k_max;
            if !s0.is_finite() || s0 <= 0.0 {
                continue;
            }
            let (mut sum_kd, mut sum_kk, mut inliers) = (0f64, 0f64, 0usize);
            for (v, _) in finite() {
                let d = v - base;
                let k = js_round(d / s0);
                if (0.0..=255.0).contains(&k) && (d - k * s0).abs() <= (v.abs() * tolerance).max(0.22 * s0) {
                    sum_kd += k * d;
                    sum_kk += k * k;
                    inliers += 1;
                }
            }
            if (inliers as f64) < enough || sum_kk <= 0.0 {
                continue;
            }
            let s = f64::from((sum_kd / sum_kk) as f32);
            if !s.is_finite() || s <= 0.0 {
                continue;
            }
            let mut exact = 0i64;
            for (v, b) in finite() {
                let k = js_round((v - base) / s);
                if (0.0..=255.0).contains(&k) && format.round(k * s + base) == b {
                    exact += 1;
                }
            }
            if exact as f64 >= best_exact as f64 + (len as f64 * 0.1).ceil() {
                (best_exact, best_non_zero, scale, offset, asymmetric) = (exact, exact as usize, s, base, true);
            }
        }
    }

    for (code, &v) in codes.iter_mut().zip(values) {
        *code = if scale <= 0.0 || !v.is_finite() {
            128
        } else if asymmetric {
            js_round((f64::from(v) - offset) / scale).clamp(0.0, 255.0) as u8
        } else {
            let k = if v == 0.0 { 0.0 } else { js_round(f64::from(v) / scale) };
            (k + 128.0).clamp(0.0, 255.0) as u8
        };
    }
    Fit { asymmetric, exact: best_exact.max(0) as usize, non_zero_exact: best_non_zero }
}

#[derive(Clone, Copy)]
struct Layout {
    name: &'static str,
    unit: usize,
    height: usize,
    width: usize,
    full_units: usize,
}

impl Layout {
    fn label(&self) -> String {
        match self.name {
            "row" => "per-row".into(),
            "col" => "per-col".into(),
            "group" => format!("per-group({})", self.width),
            _ => format!("per-tile({}×{})", self.height, self.width),
        }
    }
}

fn layouts(m: &Matrix) -> Vec<Layout> {
    let (rows, width, height, full_width) = (m.sample_rows(), m.width, m.full_height, m.full_width);
    let tallest = m.longest().map_or(0, |b| b.rows);
    let mut out = Vec::new();
    if width >= 16 {
        out.push(Layout { name: "row", unit: width, height: 1, width, full_units: height });
    }
    for g in [128, 64, 32] {
        if width >= g && width >= 32 {
            out.push(Layout { name: "group", unit: g, height: 1, width: g, full_units: height * full_width.div_ceil(g) });
        }
    }
    if rows >= 32 && width >= 16 && (rows == height || tallest >= 32) {
        let h = if rows == height { rows } else { tallest };
        out.push(Layout { name: "col", unit: h, height: h, width: 1, full_units: full_width });
    }
    for t in [16, 32] {
        if tallest >= t && width >= t {
            out.push(Layout { name: "tile", unit: t * t, height: t, width: t, full_units: height.div_ceil(t) * full_width.div_ceil(t) });
        }
    }
    out
}

/// A rectangle of the sample: `rows × cols` starting at sample row `top`, column `left`.
struct Unit {
    top: usize,
    left: usize,
    rows: usize,
    cols: usize,
    full_row: usize,
    stored: f64,
}

fn units(m: &Matrix, lay: &Layout) -> Vec<Unit> {
    const MAX: usize = 256;
    let (rows, width) = (m.sample_rows(), m.width);
    let mut out = Vec::new();
    match lay.name {
        "row" => out.extend((0..rows.min(MAX)).map(|r| Unit { top: r, left: 0, rows: 1, cols: width, full_row: m.rows[r], stored: m.row_stored[r] })),
        "group" => {
            let g = lay.width;
            for r in 0..rows {
                let per_element = m.row_stored[r] / width as f64;
                out.extend((0..width / g).map(|i| Unit { top: r, left: i * g, rows: 1, cols: g, full_row: m.rows[r], stored: per_element * g as f64 }));
                if out.len() >= MAX {
                    break;
                }
            }
        }
        "col" => {
            let block = match m.longest() {
                _ if rows == m.full_height => super::arith::Block { sample: 0, full: 0, rows },
                Some(b) => b,
                None => return out,
            };
            let stored = m.row_stored[block.sample..block.sample + block.rows].iter().sum::<f64>() / width as f64;
            out.extend((0..width.min(MAX)).map(|c| Unit { top: block.sample, left: c, rows: block.rows, cols: 1, full_row: block.full, stored }));
        }
        _ => {
            let (th, tw) = (lay.height, lay.width);
            for block in m.blocks.iter().filter(|b| b.rows >= th) {
                for tr in 0..block.rows / th {
                    if out.len() >= MAX {
                        break;
                    }
                    let top = block.sample + tr * th;
                    let stored = m.row_stored[top..top + th].iter().sum::<f64>() * tw as f64 / width as f64;
                    out.extend((0..width / tw).map(|tc| Unit { top, left: tc * tw, rows: th, cols: tw, full_row: block.full + tr * th, stored }));
                }
            }
        }
    }
    out.truncate(MAX);
    out
}

struct Evaluation {
    layout: Layout,
    units: usize,
    sampled: usize,
    exact: usize,
    exceptions: usize,
    asymmetric: usize,
    entropy: f64,
    codes: usize,
    net: f64,
    code_payload: f64,
    scale_bytes: f64,
    exception_bytes: f64,
    table_bytes: f64,
    row: usize,
    col: usize,
}

impl Scratch {
    /// Copy one unit out of the sample and fit a grid to it.
    fn fit(&mut self, m: &Matrix, u: &Unit) -> Fit {
        self.values.clear();
        self.bits.clear();
        for r in u.top..u.top + u.rows {
            let start = r * m.width + u.left;
            self.values.extend_from_slice(&m.values[start..start + u.cols]);
            self.bits.extend_from_slice(&m.bits[start..start + u.cols]);
        }
        fit(m.format, &self.values, &self.bits, &mut self.codes[..self.values.len()])
    }
}

pub(crate) fn detect(m: &Matrix) -> Option<Draft> {
    if m.sample_rows() * m.width < 64 {
        return None;
    }
    let layouts = layouts(m);
    let mut scratch = Scratch { codes: vec![0; layouts.iter().map(|l| l.unit).max()?], ..Scratch::default() };
    let elem = m.format.bytes() as f64;
    let full_total = (m.full_height * m.full_width) as f64;
    let mut best: Option<Evaluation> = None;

    for lay in layouts {
        let units = units(m, &lay);
        // Scout a few units before fitting them all.
        let (mut exact, mut total) = (0usize, 0usize);
        for u in units.iter().take(6) {
            exact += scratch.fit(m, u).exact;
            total += u.rows * u.cols;
        }
        if total == 0 || (exact as f64 / total as f64) < 0.5 {
            continue;
        }

        let mut hist = [0u32; 256];
        let (mut exact, mut non_zero, mut elements, mut stored, mut asymmetric) = (0usize, 0usize, 0usize, 0f64, 0usize);
        let (mut row, mut col, mut rate) = (units[0].full_row, units[0].left, -1.0);
        for u in &units {
            let f = scratch.fit(m, u);
            let len = u.rows * u.cols;
            exact += f.exact;
            non_zero += f.non_zero_exact;
            elements += len;
            stored += u.stored;
            asymmetric += usize::from(f.asymmetric);
            let r = f.exact as f64 / len as f64;
            if r > rate {
                (rate, row, col) = (r, u.full_row, u.left);
            }
            scratch.codes[..len].iter().for_each(|&c| hist[usize::from(c)] += 1);
        }
        if elements < 64 || (exact as f64 / elements as f64) < 0.6 || (non_zero as f64 / elements as f64) < 0.1 {
            continue;
        }
        let codes = hist.iter().filter(|&&n| n > 0).count();
        if codes - usize::from(hist[128] > 0) < 2 {
            continue;
        }
        let exceptions = elements - exact;
        let scale_each = if asymmetric > 0 { 8 } else { 4 };
        let h = entropy(&hist, elements as u64);
        let code_payload = elements as f64 * (h + RANS_LOSS) / 8.0;
        let scales = (units.len() * scale_each) as f64;
        let share = exceptions as f64 / elements as f64;
        let index_bytes = if exceptions == 0 { 0.0 } else { ((exceptions * 4) as f64).min((elements as f64 * (binary_entropy(share) + 0.05) / 8.0).ceil()) };
        let value_bytes = exceptions as f64 * elem;
        let table = overhead(codes, code_payload, 32.0, 2.0);
        let net = stored - code_payload - scales - index_bytes - value_bytes - table;
        if net < 16.0 || net < stored * 0.015 {
            continue;
        }
        let ratio = full_total / elements as f64;
        let code_payload = code_payload * ratio;
        if best.as_ref().is_none_or(|b| net * ratio > b.net * (full_total / b.sampled as f64)) {
            best = Some(Evaluation {
                layout: lay,
                units: units.len(),
                sampled: elements,
                exact,
                exceptions,
                asymmetric,
                entropy: h,
                codes,
                net,
                code_payload,
                scale_bytes: (lay.full_units * scale_each) as f64,
                exception_bytes: (index_bytes + value_bytes) * ratio,
                table_bytes: overhead(codes, code_payload, 32.0, 2.0),
                row,
                col,
            });
        }
    }

    let b = best?;
    let match_pct = 100.0 * b.exact as f64 / b.sampled as f64;
    let exception_pct = 100.0 * b.exceptions as f64 / b.sampled as f64;
    let label = b.layout.label();
    let stored = m.stored_bytes as f64;
    Some(Draft {
        id: format!("{}:quant_grid", m.tensor),
        family: format!("float_quant_grid:{}:{label}", m.encoding),
        partition: format!("{}:all", m.tensor),
        detector: "float_quant_grid",
        category: "quant_code",
        title: format!("{} hidden {label} quant grid ({}% exact, {} codes)", m.encoding, fixed(match_pct, 1), b.codes),
        description: format!(
            "{}% of sampled weights match exact bit-for-bit w = k·scale{} on a {label} grid ({} bits/code, {}% exact exceptions included).",
            fixed(match_pct, 1),
            if b.asymmetric > 0 { "+offset" } else { "" },
            fixed(b.entropy, 2),
            fixed(exception_pct, 2)
        ),
        location: format!("{} · {label} · ({}, {})", m.tensor, b.row, b.col),
        baseline: stored,
        gross: (stored - b.code_payload).max(0.0),
        overhead: b.scale_bytes + b.exception_bytes + b.table_bytes,
        overhead_note: format!("{} scales + {}% exceptions + {}-symbol table", b.layout.full_units, fixed(exception_pct, 2), b.codes),
        codec_hint: format!("Lossless {label} int+scale+exceptions + rANS"),
        z: (b.net * 8.0 * 2.0 * std::f64::consts::LN_2).max(0.0).sqrt(),
        samples: b.sampled as u64,
        coverage: (b.sampled as f64 / full_total).min(1.0),
        method: "Exact bit-verified grid residual vs stored bytes",
        metrics: json!({ "layout": b.layout.name, "unitLen": b.layout.unit, "exactMatchPct": fx(match_pct, 2), "exceptionPct": fx(exception_pct, 2),
            "codeEntropyBits": fx(b.entropy, 4), "uniqueCodes": b.codes, "asymmetric": if b.asymmetric > 0 { "true" } else { "false" }, "sampledUnits": b.units }),
        target: json!({ "tensorName": m.tensor, "viewMode": { "kind": "exp_value" }, "row": b.row, "col": b.col,
            "region": { "row": b.row, "col": b.col, "height": (m.full_height - b.row).min(256), "width": (m.full_width - b.col).min(512) } }),
        rounded_gross: true,
        ..Draft::default()
    })
}
