//! Rows (or columns) of a matrix that a short linear formula of other rows predicts.
//!
//! The formula is picked on half of the positions, its length on a quarter and the saving
//! is measured on the last quarter, so chance fits among thousands of candidates do not
//! count. Predictors stay as stored: a predicted row never feeds another formula.

use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde_json::json;

use super::finding::{Draft, Tensor, finding};
use super::stats::chi_to_z;
use crate::report::Finding;

/// Longest formula tried.
pub const MAX_TERMS: usize = 32;
/// Positions read per row: enough to fit and judge [`MAX_TERMS`] terms.
const MAX_SAMPLES: usize = 4096;
/// Shortest rows judged and most rows searched.
const MIN_LEN: usize = 256;
const MAX_ROWS: usize = 4096;
/// An index and a coefficient.
const BYTES_PER_TERM: f64 = 4.0;

/// What a formula leaves of a row on positions it never saw.
#[derive(Clone, Debug)]
pub struct Fit {
    pub terms: Vec<usize>,
    /// Squared error of the held-out quarter with the formula and without it.
    pub with: f64,
    pub without: f64,
}

/// Sampled rows for a [`Search`]: `rows × len`, the first `fit` positions to fit on, the next
/// `choose` to pick the length on, the rest to score.
pub struct Samples<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub len: usize,
    pub fit: usize,
    pub choose: usize,
    /// The only rows formulas may read, when given.
    pub base: Option<&'a [bool]>,
}

/// Another device for the formula search; it must select as `Split::formula` does.
pub trait Search {
    /// Most rows it takes at once.
    fn max_rows(&self) -> usize;
    /// The best formula of every row.
    fn formulas(&self, s: &Samples) -> Result<Vec<Option<Fit>>>;
}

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
        let mut data = vec![0f32; rows * len];
        data.par_chunks_mut(len).zip(values.par_chunks(cols)).for_each(|(out, row)| {
            for (v, &c) in out.iter_mut().zip(&at[..len]) {
                *v = row[c];
            }
        });
        Split { rows, len, fit: len / 2, choose: len / 4, data }
    }

    fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.len..(r + 1) * self.len]
    }

    /// Rows with a partner explaining a quarter of them, judged on a few positions: far beyond
    /// chance even among thousands of pairs.
    fn alike(&self) -> Vec<bool> {
        let look = self.fit.min(256);
        let head = |r: usize| &self.row(r)[..look];
        let own: Vec<f64> = (0..self.rows).into_par_iter().map(|r| dot(head(r), head(r))).collect();
        let close = |a: usize| (0..self.rows).any(|b| b != a && dot(head(a), head(b)).powi(2) > 0.25 * own[a] * own[b]);
        (0..self.rows).into_par_iter().map(|a| own[a] > 0.0 && close(a)).collect()
    }

    /// Greedy forward selection (OMP) on the fit set; the best length by the choose set.
    fn formula(&self, gram: &[f64], target: usize, base: Option<&[bool]>) -> Option<Fit> {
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
            let Some(next) = (0..n)
                .filter(|&c| c != target && base.is_none_or(|b| b[c]) && !terms.contains(&c) && gram[c * n + c] > 0.0)
                .max_by(|&a, &b| (left[a] * left[a] / gram[a * n + a]).total_cmp(&(left[b] * left[b] / gram[b * n + b])))
            else {
                break;
            };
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
        (without > 0.0 && with < without).then_some(Fit { terms, with, without })
    }

    fn gram(&self) -> Vec<f64> {
        let rows = self.rows;
        // Symmetric: compute the lower half, mirror the rest.
        let mut gram = vec![0f64; rows * rows];
        gram.par_chunks_mut(rows).enumerate().for_each(|(a, out)| {
            for (b, v) in out[..=a].iter_mut().enumerate() {
                *v = dot(&self.row(a)[..self.fit], &self.row(b)[..self.fit]);
            }
        });
        for a in 0..rows {
            for b in 0..a {
                gram[b * rows + a] = gram[a * rows + b];
            }
        }
        gram
    }
}

fn search(values: &[f32], rows: usize, cols: usize, grain: f64, device: Option<&dyn Search>) -> Result<Vec<Formula>> {
    formulas_of(Split::new(values, rows, cols), cols, grain, device, None)
}

/// The formulas of a matrix with any number of rows, and how many groups of rows were left out.
///
/// Too many rows for one search go in groups of like strength: rows that copy each other are
/// mostly weak ones, spread over the whole matrix. The CPU works out only the rows a quick look
/// finds a partner for.
fn search_groups(values: &[f32], rows: usize, cols: usize, grain: f64, device: Option<&dyn Search>) -> Result<(Vec<Formula>, usize)> {
    let most = max_rows(device);
    if rows <= most {
        return Ok((search(values, rows, cols, grain, device)?, 0));
    }
    let strength = strengths(values, cols);
    let mut order: Vec<usize> = (0..rows).collect();
    order.sort_by(|&a, &b| strength[a].total_cmp(&strength[b]).then(a.cmp(&b)));
    let (mut found, mut quiet) = (Vec::new(), 0);
    for group in order.chunks(rows.div_ceil(rows.div_ceil(most))) {
        let picked: Vec<f32> = group.iter().flat_map(|&r| &values[r * cols..(r + 1) * cols]).copied().collect();
        let s = Split::new(&picked, group.len(), cols);
        let alike = if device.is_none() { Some(s.alike()) } else { None };
        if alike.as_ref().is_some_and(|a| a.iter().filter(|&&a| a).count() < 4) {
            quiet += 1;
            continue;
        }
        found.extend(formulas_of(s, cols, grain, device, alike.as_deref())?.into_iter().map(|f| Formula {
            row: group[f.row],
            terms: f.terms.iter().map(|&t| group[t]).collect(),
            ..f
        }));
    }
    found.sort_by(|a, b| b.net().total_cmp(&a.net()).then(a.row.cmp(&b.row)));
    Ok((found, quiet))
}

/// Mean square of every row.
fn strengths(values: &[f32], cols: usize) -> Vec<f64> {
    values.par_chunks(cols).map(|r| dot(r, r) / cols as f64).collect()
}

/// The formulas of all rows, or on the CPU of the `targets`.
fn formulas_of(s: Split, cols: usize, grain: f64, device: Option<&dyn Search>, targets: Option<&[bool]>) -> Result<Vec<Formula>> {
    let rows = s.rows;
    let gram = if device.is_none() { s.gram() } else { Vec::new() };
    let fits = |base: Option<&[bool]>| -> Result<Vec<Option<Fit>>> {
        let fits = match device {
            Some(d) => d.formulas(&Samples { data: &s.data, rows, len: s.len, fit: s.fit, choose: s.choose, base })?,
            None => (0..rows).into_par_iter().map(|t| if targets.is_none_or(|on| on[t]) { s.formula(&gram, t, base) } else { None }).collect(),
        };
        ensure!(fits.len() == rows, "{} formulas for {rows} rows", fits.len());
        Ok(fits)
    };
    let net = |found: &[Formula]| found.iter().map(Formula::net).sum::<f64>();
    let all = worthwhile(&s, fits(None)?, cols, grain);
    let possible = net(&all);
    let mut read = vec![0usize; rows];
    all.iter().flat_map(|f| &f.terms).for_each(|&t| read[t] += 1);
    let mut base = vec![true; rows];
    all.iter().for_each(|f| base[f.row] = false);
    let found = independent(all, rows);
    // Rows that all copy each other shut one another out: let the most read ones stay as
    // stored and predict the others from those.
    if possible > 1.25 * net(&found) + 256.0 {
        let mut rest: Vec<usize> = (0..rows).filter(|&r| !base[r]).collect();
        rest.sort_by(|&a, &b| read[b].cmp(&read[a]).then(a.cmp(&b)));
        rest[..rest.len().div_ceil(8)].iter().for_each(|&r| base[r] = true);
        let again = independent(worthwhile(&s, fits(Some(&base))?, cols, grain), rows);
        if net(&again) > net(&found) {
            return Ok(again);
        }
    }
    Ok(found)
}

/// Formulas that pay for their coefficients.
fn worthwhile(s: &Split, fits: Vec<Option<Fit>>, cols: usize, grain: f64) -> Vec<Formula> {
    let rounding = grain * (s.len - s.fit - s.choose) as f64;
    fits.into_iter()
        .enumerate()
        .filter_map(|(row, fit)| {
            let Fit { terms, with, without } = fit?;
            let ratio = ((with + rounding) / (without + rounding)).max(1e-12);
            // Gaussian residual: half a bit per halving of the variance.
            let gain = -0.5 * ratio.log2() * cols as f64 / 8.0;
            Some(Formula { row, terms, gain, r2: 1.0 - with / without })
        })
        // Twice its own cost: a smaller held-out gain is within chance.
        .filter(|f| f.gain > 2.0 * BYTES_PER_TERM * f.terms.len() as f64 + 8.0)
        .collect()
}

/// The best of them, none reading a predicted row.
fn independent(mut found: Vec<Formula>, rows: usize) -> Vec<Formula> {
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

fn max_rows(device: Option<&dyn Search>) -> usize {
    device.map_or(MAX_ROWS, Search::max_rows)
}

/// `values` with rows and columns swapped, in tiles that fit the cache.
pub(crate) fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    const TILE: usize = 32;
    let mut out = vec![0f32; rows * cols];
    out.par_chunks_mut(TILE * rows).enumerate().for_each(|(i, out)| {
        for from in (0..rows).step_by(TILE) {
            for (k, column) in out.chunks_mut(rows).enumerate() {
                for r in from..rows.min(from + TILE) {
                    column[r] = values[r * cols + i * TILE + k];
                }
            }
        }
    });
    out
}

/// Whether a matrix is small enough to hold.
pub(crate) fn searchable(rows: usize, cols: usize) -> bool {
    rows.saturating_mul(cols) <= 1 << 29
}

/// Bits per weight from which a row counts as a place of its own.
const DENSE: f64 = 0.5;

/// The rows that save the most, told apart from the many that save next to nothing.
fn place(values: &[f32], cols: usize, found: &[Formula]) -> serde_json::Value {
    let mut dense: Vec<&Formula> = found.iter().filter(|f| 8.0 * f.net() / cols as f64 >= DENSE).collect();
    if dense.is_empty() {
        return serde_json::Value::Null;
    }
    dense.sort_by_key(|f| f.row);
    let strength = strengths(values, cols);
    let mut sorted = strength.clone();
    sorted.sort_by(f64::total_cmp);
    let weak = dense.iter().filter(|f| strength[f.row] < sorted[sorted.len() / 2]).count();
    let bytes: f64 = dense.iter().map(|f| f.net()).sum();
    json!({
        "count": dense.len(),
        "first": dense[0].row,
        "last": dense[dense.len() - 1].row,
        "bytes": bytes as u64,
        "bitsPerWeight": 8.0 * bytes / (dense.len() * cols) as f64,
        "weakShare": weak as f64 / dense.len() as f64,
    })
}

/// `values`: a `rows × cols` matrix, row major. `grain`: the mean square of the rounding error
/// already in them, 0 for floats. `turned`: [`transpose`] of `values`.
pub(crate) fn analyze(
    t: &Tensor,
    values: &[f32],
    turned: &[f32],
    rows: usize,
    cols: usize,
    grain: f64,
    device: Option<&dyn Search>,
) -> Result<Option<Finding>> {
    if values.len() != rows * cols || values.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    let mut best: Option<(&str, Vec<Formula>, usize, usize)> = None;
    let mut quiet = 0;
    let net = |found: &[Formula]| found.iter().map(Formula::net).sum::<f64>();
    for (axis, v, n, len) in [("rows", values, rows, cols), ("columns", turned, cols, rows)] {
        if n >= 8 && len >= MIN_LEN {
            let (found, left_out) = search_groups(v, n, len, grain, device)?;
            quiet += left_out;
            if best.as_ref().is_none_or(|b| net(&found) >= net(&b.1)) {
                best = Some((axis, found, n, len));
            }
        }
    }
    let Some((axis, found, rows, cols)) = best else { return Ok(None) };
    let Some(top) = found.first() else { return Ok(None) };
    let place = place(if axis == "rows" { values } else { turned }, cols, &found);
    let gain: f64 = found.iter().map(|f| f.gain).sum();
    let terms: usize = found.iter().map(|f| f.terms.len()).sum();
    let overhead = BYTES_PER_TERM * terms as f64 + 16.0;
    let name = t.name;
    let best: Vec<_> = found.iter().take(8).map(|f| json!({ "index": f.row, "from": f.terms, "r2": f.r2, "bytes": f.net() as i64 })).collect();
    Ok(finding(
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
            metrics: json!({ "axis": axis, "predicted": found.len(), "terms": terms, "best": best, "place": place, "quietGroups": quiet }),
            target: json!({ "tensorName": name, "ggufMode": "dequantized", "viewMode": { "kind": "exp_value" },
                "row": if axis == "rows" { top.row } else { 0 }, "col": if axis == "rows" { 0 } else { top.row } }),
            ..Draft::default()
        },
    ))
}

/// A mean square as a share of the mean square of `values`.
pub(crate) fn relative(square: f64, values: &[f32]) -> f64 {
    let all: f64 = values.iter().map(|&v| f64::from(v).powi(2)).sum();
    if square > 0.0 && all > 0.0 { square * values.len() as f64 / all } else { 0.0 }
}

/// Attention head sizes in use.
const HEAD_DIMS: [usize; 4] = [64, 96, 128, 256];
/// Most query heads per key/value head searched.
const MAX_GROUP: usize = 16;
/// A scale per predicted row.
const BYTES_PER_PAIR: f64 = 1.0;

/// Bytes saved by predicting row `to` of every head from the same row of head `from`.
/// `grain` is relative to the mean square of the weights.
fn head_gain(unit: &[f32], len: usize, dim: usize, heads: &[(usize, usize)], grain: f64) -> (f64, Vec<(usize, f64)>) {
    let row = |r: usize| &unit[r * len..(r + 1) * len];
    let rows: Vec<(usize, f64, f64)> = heads
        .par_iter()
        .flat_map_iter(|&(from, to)| (0..dim).map(move |d| (from * dim + d, to * dim + d)))
        .filter_map(|(from, to)| {
            let r2 = dot(row(from), row(to)).powi(2).min(1.0 - 1e-12);
            let gain = -0.5 * ((1.0 - r2 + grain) / (1.0 + grain)).log2() * len as f64 / 8.0;
            (gain > BYTES_PER_PAIR).then_some((to, gain, r2))
        })
        .collect();
    (rows.iter().map(|r| r.1).sum(), rows.iter().map(|r| (r.0, r.2)).collect())
}

/// Heads that share a key/value head (GQA) keep like rows: the architecture names the
/// predictor, so only a scale per row is stored. Found when the heads of a group are much
/// more like their first head than like another group's.
pub(crate) fn head_pairs(t: &Tensor, values: &[f32], turned: &[f32], rows: usize, cols: usize, grain: f64) -> Option<Finding> {
    if values.len() != rows * cols || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let grain = relative(grain, values);
    let mut best: Option<(f64, &str, usize, usize, usize, Vec<(usize, f64)>)> = None;
    for (axis, v, n, len) in [("rows", values, rows, cols), ("columns", turned, cols, rows)] {
        if len < MIN_LEN || HEAD_DIMS.iter().all(|dim| n % dim != 0) {
            continue;
        }
        let mut unit = v.to_vec();
        unit.par_chunks_mut(len).for_each(|row| {
            let norm = dot(row, row).sqrt();
            if norm > 0.0 {
                row.iter_mut().for_each(|v| *v = (f64::from(*v) / norm) as f32);
            }
        });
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
                let (gain, found) = head_gain(&unit, len, dim, &pairs, grain);
                let (chance, _) = head_gain(&unit, len, dim, &control, grain);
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
