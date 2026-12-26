//! An MLP neuron has a gate row, an up row and a down column: predict each from the ones
//! already decoded. The architecture names the predictors, so only scales are stored.

use rayon::prelude::*;
use serde_json::json;

use super::finding::{Draft, Tensor, finding};
use super::formula::relative;
use super::stats::chi_to_z;
use crate::report::Finding;

/// Three scales of two bytes.
const BYTES_PER_NEURON: f64 = 6.0;

/// Unit-length vectors, one per neuron, all of one width.
pub(crate) struct Side {
    pub v: Vec<f32>,
    pub dim: usize,
    /// Mean square of the rounding error, relative to the weights: 0 for floats.
    pub grain: f64,
}

impl Side {
    /// `values`: `rows × cols`; neurons are its rows, or its columns when `by_column`.
    pub fn new(values: &[f32], rows: usize, cols: usize, by_column: bool, grain: f64) -> Side {
        let (n, dim) = if by_column { (cols, rows) } else { (rows, cols) };
        let mut v: Vec<f32> = if by_column { (0..n).flat_map(|c| (0..dim).map(move |r| values[r * cols + c])).collect() } else { values.to_vec() };
        for row in v.chunks_mut(dim.max(1)) {
            let norm = row.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
            if norm > 0.0 {
                row.iter_mut().for_each(|x| *x = (f64::from(*x) / norm) as f32);
            }
        }
        Side { v, dim, grain: relative(grain, values) }
    }

    fn row(&self, i: usize) -> &[f32] {
        &self.v[i * self.dim..(i + 1) * self.dim]
    }

    fn neurons(&self) -> usize {
        self.v.len() / self.dim.max(1)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

/// `t` describes the last of `names`, the MLP's matrices in the order they are decoded.
pub(crate) fn analyze(t: &Tensor, names: &[&str], sides: &[Side]) -> Option<Finding> {
    let (n, dim) = (sides.first()?.neurons(), sides[0].dim);
    if sides.len() < 2 || dim < 256 || sides.iter().any(|s| s.dim != dim || s.neurons() != n || s.v.iter().any(|v| !v.is_finite())) {
        return None;
    }
    let scales = (sides.len() * (sides.len() - 1) / 2) as f64 / 3.0;
    let cost = BYTES_PER_NEURON * scales;
    let gains: Vec<f64> = (0..n)
        .into_par_iter()
        .filter_map(|i| {
            // The determinant of the correlation matrix, by its Cholesky factor.
            let mut l = vec![vec![0.0f64; sides.len()]; sides.len()];
            let mut log2_det = 0.0;
            for a in 0..sides.len() {
                for b in 0..a {
                    let s = dot(sides[a].row(i), sides[b].row(i)) - (0..b).map(|k| l[a][k] * l[b][k]).sum::<f64>();
                    l[a][b] = if l[b][b] > 0.0 { s / l[b][b] } else { 0.0 };
                }
                let left = (1.0 - (0..a).map(|k| l[a][k] * l[a][k]).sum::<f64>()).max(1e-9);
                l[a][a] = left.sqrt();
                let grain = sides[a].grain;
                log2_det += ((left + grain) / (1.0 + grain)).log2();
            }
            let gain = -0.5 * log2_det * dim as f64 / 8.0;
            // Twice the cost of its scales: less is within chance.
            (gain > 2.0 * cost).then_some(gain)
        })
        .collect();
    let gain: f64 = gains.iter().sum();
    if gains.is_empty() {
        return None;
    }
    let name = t.name;
    let mut f = finding(
        t,
        Draft {
            id: format!("{name}:neuron_link"),
            partition: format!("{name}:all"),
            detector: "neuron_link",
            category: "inter_tensor",
            title: format!("{} of {n} neurons predict their own weights", gains.len()),
            description: format!("Row or column i of {} belongs to neuron i; each is predicted from the ones decoded before it.", names.join(", ")),
            location: names.join(" + "),
            baseline: (t.bytes * names.len() as u64) as f64,
            gross: gain,
            overhead: cost * gains.len() as f64 + 16.0,
            overhead_note: "scales per predicted neuron".into(),
            codec_hint: "Predict from the same neuron, then code the residual".into(),
            z: chi_to_z(2.0 * std::f64::consts::LN_2 * 8.0 * gain, gains.len() as f64),
            samples: (gains.len() * dim) as u64,
            coverage: gains.len() as f64 / n as f64,
            method: "Gaussian residual variance",
            metrics: json!({ "predicted": gains.len(), "neurons": n }),
            target: json!({ "tensorName": name, "ggufMode": "dequantized", "viewMode": { "kind": "exp_value" }, "row": 0, "col": 0 }),
            ..Draft::default()
        },
    )?;
    f.scope = "inter_tensor".into();
    f.secondary_tensor_name = Some(name.into());
    f.tensor_name = names[0].into();
    f.member_count = names.len();
    f.members = names.iter().map(|&n| n.into()).collect();
    Some(f)
}
