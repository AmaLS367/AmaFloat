//! Rows (or columns) of a matrix that a short linear formula of other rows predicts.
//!
//! The formula is picked on half of the positions, its length on a quarter and the saving
//! is measured on the last quarter, so chance fits among thousands of candidates do not
//! count. Predictors stay as stored: a predicted row never feeds another formula.

use rayon::prelude::*;
use serde_json::json;

use super::finding::{Draft, Tensor, finding};
use super::stats::chi_to_z;
use crate::report::Finding;

/// Longest formula tried.
const MAX_TERMS: usize = 32;
/// Positions read per row: enough to fit and judge [`MAX_TERMS`] terms.
const MAX_SAMPLES: usize = 4096;
/// Shortest rows judged and most rows searched.
const MIN_LEN: usize = 256;
const MAX_ROWS: usize = 4096;
/// An index and a coefficient.
const BYTES_PER_TERM: f64 = 4.0;

struct Formula {
    row: usize,
    terms: Vec<usize>,
    /// Bytes saved by coding the residual instead of the row.
    gain: f64,
    /// Share of the held-out spread the formula explains.
    r2: f64,
}

impl Formula {
    fn net(&self) -> f64 {
        self.gain - BYTES_PER_TERM * self.terms.len() as f64
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    let mut lanes = [0f32; 8];
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    f64::from(lanes.iter().sum::<f32>()) + a_rest.iter().zip(b_rest).map(|(x, y)| f64::from(x * y)).sum::<f64>()
}

/// Solve `l lᵀ w = b` for a lower-triangular `l`.
fn solve(l: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let k = l.len();
    let mut w = b.to_vec();
    for i in 0..k {
        w[i] = (w[i] - (0..i).map(|j| l[i][j] * w[j]).sum::<f64>()) / l[i][i];
    }
    for i in (0..k).rev() {
        w[i] = (w[i] - (i + 1..k).map(|j| l[j][i] * w[j]).sum::<f64>()) / l[i][i];
    }
    w
}

/// Positions of a row split into the three sets, the fit set first.
struct Split {
    rows: usize,
    len: usize,
    fit: usize,
    choose: usize,
    data: Vec<f32>,
}

impl Split {
    fn new(values: &[f32], rows: usize, cols: usize) -> Split {
        let len = cols.min(MAX_SAMPLES);
        // A seeded shuffle: no set gets a contiguous block of positions.
        let mut at: Vec<usize> = (0..cols).collect();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for i in (1..cols).rev() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            at.swap(i, (x % (i as u64 + 1)) as usize);
        }
        let data = (0..rows).flat_map(|r| at[..len].iter().map(move |&c| values[r * cols + c])).collect();
        Split { rows, len, fit: len / 2, choose: len / 4, data }
    }

    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.len..(r + 1) * self.len]
    }

    /// Greedy forward selection (OMP) on the fit set; the best length by the choose set.
    fn formula(&self, gram: &[f64], target: usize, cols: usize) -> Option<Formula> {
        let n = self.rows;
        let y = self.row(target);
        let (fit, rest) = y.split_at(self.fit);
        let (choose, score) = rest.split_at(self.choose);
        let against = &gram[target * n..(target + 1) * n];
        let mut left: Vec<f64> = against.to_vec();
        let mut terms: Vec<usize> = Vec::new();
        let mut l: Vec<Vec<f64>> = Vec::new();
        let mut best: Option<(f64, usize, Vec<f64>)> = None;
        let error = |part: &[f32], from: usize, terms: &[usize], w: &[f64]| -> f64 {
            part.iter()
                .enumerate()
                .map(|(i, &v)| {
                    let p: f64 = terms.iter().zip(w).map(|(&t, &w)| w * f64::from(self.row(t)[from + i])).sum();
                    (f64::from(v) - p).powi(2)
                })
                .sum()
        };
        let empty = error(choose, self.fit, &[], &[]);
        for _ in 0..MAX_TERMS.min(n - 1) {
            let next = (0..n)
                .filter(|&c| c != target && !terms.contains(&c) && gram[c * n + c] > 0.0)
                .max_by(|&a, &b| (left[a] * left[a] / gram[a * n + a]).total_cmp(&(left[b] * left[b] / gram[b * n + b])))?;
            let mut new: Vec<f64> = Vec::with_capacity(terms.len() + 1);
            for (i, &t) in terms.iter().enumerate() {
                let v = (gram[next * n + t] - (0..i).map(|j| l[i][j] * new[j]).sum::<f64>()) / l[i][i];
                new.push(v);
            }
            let diagonal = gram[next * n + next] - new.iter().map(|v| v * v).sum::<f64>();
            if diagonal <= 1e-9 * gram[next * n + next] {
                break;
            }
            new.push(diagonal.sqrt());
            l.push(new);
            terms.push(next);
            let b: Vec<f64> = terms.iter().map(|&t| against[t]).collect();
            let weights = solve(&l, &b);
            for (c, v) in left.iter_mut().enumerate() {
                *v = against[c] - terms.iter().zip(&weights).map(|(&t, &w)| w * gram[c * n + t]).sum::<f64>();
            }
            let e = error(choose, self.fit, &terms, &weights);
            if e < best.as_ref().map_or(empty, |b| b.0) {
                best = Some((e, terms.len(), weights.clone()));
            } else if terms.len() >= 4 && best.as_ref().is_none_or(|b| terms.len() >= 2 * b.1) {
                break;
            }
        }
        debug_assert_eq!(fit.len(), self.fit);
        let (_, k, w) = best?;
        terms.truncate(k);
        let from = self.fit + self.choose;
        let (with, without) = (error(score, from, &terms, &w), error(score, from, &[], &[]));
        if !(without > 0.0 && with < without) {
            return None;
        }
        let ratio = (with / without).max(1e-12);
        // Gaussian residual: half a bit per halving of the variance.
        let gain = -0.5 * ratio.log2() * cols as f64 / 8.0;
        Some(Formula { row: target, terms, gain, r2: 1.0 - ratio })
    }
}

/// Formulas that pay for their coefficients, none reading a predicted row.
fn search(values: &[f32], rows: usize, cols: usize) -> Vec<Formula> {
    let s = Split::new(values, rows, cols);
    let gram: Vec<f64> =
        (0..rows).into_par_iter().flat_map_iter(|a| (0..rows).map(|b| dot(&s.row(a)[..s.fit], &s.row(b)[..s.fit])).collect::<Vec<_>>()).collect();
    let mut found: Vec<Formula> = (0..rows)
        .into_par_iter()
        .filter_map(|t| s.formula(&gram, t, cols))
        // Twice its own cost: a smaller held-out gain is within chance.
        .filter(|f| f.gain > 2.0 * BYTES_PER_TERM * f.terms.len() as f64 + 8.0)
        .collect();
    found.sort_by(|a, b| b.net().total_cmp(&a.net()).then(a.row.cmp(&b.row)));
    let (mut predicted, mut used) = (vec![false; rows], vec![false; rows]);
    found.retain(|f| {
        let ok = !used[f.row] && f.terms.iter().all(|&t| !predicted[t]);
        if ok {
            predicted[f.row] = true;
            f.terms.iter().for_each(|&t| used[t] = true);
        }
        ok
    });
    found
}

/// `values`: a `rows × cols` matrix, row major.
/// Whether a matrix is small enough along one axis to search, and whole enough to hold.
pub(crate) fn searchable(rows: usize, cols: usize) -> bool {
    rows.min(cols) <= MAX_ROWS && rows.saturating_mul(cols) <= 1 << 29
}

pub(crate) fn analyze(t: &Tensor, values: &[f32], rows: usize, cols: usize) -> Option<Finding> {
    if values.len() != rows * cols || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let turned: Vec<f32> = (0..cols).flat_map(|c| (0..rows).map(move |r| values[r * cols + c])).collect();
    let (axis, found, rows, cols) = [("rows", values, rows, cols), ("columns", &turned[..], cols, rows)]
        .into_iter()
        .filter(|&(_, _, n, len)| (8..=MAX_ROWS).contains(&n) && len >= MIN_LEN)
        .map(|(axis, v, n, len)| (axis, search(v, n, len), n, len))
        .max_by(|a, b| a.1.iter().map(Formula::net).sum::<f64>().total_cmp(&b.1.iter().map(Formula::net).sum()))?;
    let top = found.first()?;
    let gain: f64 = found.iter().map(|f| f.gain).sum();
    let terms: usize = found.iter().map(|f| f.terms.len()).sum();
    let overhead = BYTES_PER_TERM * terms as f64 + 16.0;
    let name = t.name;
    let best: Vec<_> = found.iter().take(8).map(|f| json!({ "index": f.row, "from": f.terms, "r2": f.r2, "bytes": f.net() as i64 })).collect();
    finding(
        t,
        Draft {
            id: format!("{name}:row_formula"),
            partition: format!("{name}:all"),
            detector: "row_formula",
            category: "structure",
            title: format!("{} of {rows} {axis} follow a formula of other {axis}", found.len()),
            description: format!(
                "Best: {axis} {} = a weighted sum of {} others, explaining {:.0}% of weights it was not fitted on.",
                top.row,
                top.terms.len(),
                100.0 * top.r2
            ),
            location: name.into(),
            baseline: t.bytes as f64,
            gross: gain,
            overhead,
            overhead_note: "an index and a coefficient per term".into(),
            codec_hint: "Predict, then code the residual".into(),
            // The held-out residual is what a chance fit would not shrink.
            z: chi_to_z(2.0 * std::f64::consts::LN_2 * 8.0 * gain, terms as f64),
            samples: (found.len() * cols.min(MAX_SAMPLES) / 4) as u64,
            coverage: found.len() as f64 / rows as f64,
            method: "held-out residual variance",
            metrics: json!({ "axis": axis, "predicted": found.len(), "terms": terms, "best": best }),
            target: json!({ "tensorName": name, "ggufMode": "dequantized", "viewMode": { "kind": "exp_value" },
                "row": if axis == "rows" { top.row } else { 0 }, "col": if axis == "rows" { 0 } else { top.row } }),
            ..Draft::default()
        },
    )
}

/// Attention head sizes in use.
const HEAD_DIMS: [usize; 4] = [64, 96, 128, 256];
/// Most query heads per key/value head searched.
const MAX_GROUP: usize = 16;
/// A scale per predicted row.
const BYTES_PER_PAIR: f64 = 1.0;

/// Bytes saved by predicting row `to` of every head from the same row of head `from`.
fn head_gain(unit: &[f32], len: usize, dim: usize, heads: &[(usize, usize)]) -> (f64, Vec<(usize, f64)>) {
    let row = |r: usize| &unit[r * len..(r + 1) * len];
    let rows: Vec<(usize, f64, f64)> = heads
        .iter()
        .flat_map(|&(from, to)| (0..dim).map(move |d| (from * dim + d, to * dim + d)))
        .filter_map(|(from, to)| {
            let r2 = dot(row(from), row(to)).powi(2).min(1.0 - 1e-12);
            let gain = -0.5 * (1.0 - r2).log2() * len as f64 / 8.0;
            (gain > BYTES_PER_PAIR).then_some((to, gain, r2))
        })
        .collect();
    (rows.iter().map(|r| r.1).sum(), rows.iter().map(|r| (r.0, r.2)).collect())
}

/// Heads that share a key/value head (GQA) keep like rows: the architecture names the
/// predictor, so only a scale per row is stored. Found when the heads of a group are much
/// more like their first head than like another group's.
pub(crate) fn head_pairs(t: &Tensor, values: &[f32], rows: usize, cols: usize) -> Option<Finding> {
    if values.len() != rows * cols || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut best: Option<(f64, &str, usize, usize, usize, Vec<(usize, f64)>)> = None;
    for (axis, n, len) in [("rows", rows, cols), ("columns", cols, rows)] {
        if len < MIN_LEN {
            continue;
        }
        let mut unit: Vec<f32> = if axis == "rows" { values.to_vec() } else { (0..cols).flat_map(|c| (0..rows).map(move |r| values[r * cols + c])).collect() };
        for row in unit.chunks_mut(len) {
            let norm = dot(row, row).sqrt();
            if norm > 0.0 {
                row.iter_mut().for_each(|v| *v = (f64::from(*v) / norm) as f32);
            }
        }
        for dim in HEAD_DIMS {
            let heads = n / dim;
            if n % dim != 0 {
                continue;
            }
            for group in (2..=MAX_GROUP).filter(|g| heads % g == 0 && heads / g >= 2) {
                let groups = heads / group;
                // Every head of a group from its first one; the control takes the next group's.
                let from_group = |shift: usize| -> Vec<(usize, usize)> {
                    (0..groups).flat_map(|i| (1..group).map(move |k| ((i + shift) % groups * group, i * group + k))).collect()
                };
                let (pairs, control) = (from_group(0), from_group(1));
                let (gain, found) = head_gain(&unit, len, dim, &pairs);
                let (chance, _) = head_gain(&unit, len, dim, &control);
                if gain > 4.0 * chance + 256.0 && best.as_ref().is_none_or(|b| gain > b.0) {
                    best = Some((gain, axis, dim, group, len, found));
                }
            }
        }
    }
    let (gain, axis, dim, group, len, found) = best?;
    let &(top, r2) = found.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let name = t.name;
    finding(
        t,
        Draft {
            id: format!("{name}:head_pair"),
            partition: format!("{name}:all"),
            detector: "head_pair",
            category: "structure",
            title: format!("{} {axis} repeat the first head of their group ({group} heads of {dim})", found.len()),
            description: format!(
                "Heads in groups of {group} keep like {axis}: {axis} {top} is {axis} {} times a scale, explaining {:.0}% of it. The predictor needs no index.",
                top / (group * dim) * group * dim + top % dim,
                100.0 * r2
            ),
            location: name.into(),
            baseline: t.bytes as f64,
            gross: gain,
            overhead: BYTES_PER_PAIR * found.len() as f64 + 16.0,
            overhead_note: "a scale per predicted row".into(),
            codec_hint: "Predict from the paired head, then code the residual".into(),
            z: chi_to_z(2.0 * std::f64::consts::LN_2 * 8.0 * gain, found.len() as f64),
            samples: (found.len() * len) as u64,
            coverage: found.len() as f64 / if axis == "rows" { rows } else { cols } as f64,
            method: "residual variance of one scale per row",
            metrics: json!({ "axis": axis, "headDim": dim, "group": group, "predicted": found.len() }),
            target: json!({ "tensorName": name, "ggufMode": "dequantized", "viewMode": { "kind": "exp_value" },
                "row": if axis == "rows" { top } else { 0 }, "col": if axis == "rows" { 0 } else { top } }),
            ..Draft::default()
        },
    )
}
