//! What an edit is made of: a few matrix operations that every executor implements.
//!
//! A format (see [`crate::formats`]) turns its file into [`Step`]s over the target tensors, so
//! a new one that these operations can express needs no executor code. [`Op::Custom`] is there
//! for the rest (host only).
//!
//! The arithmetic is fixed to the last bit (order of the sums, their precision, where
//! rounding happens), so the CPU and CUDA executors give the same weights, and a model with an
//! overlay is bit-identical to the merged one.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Result, ensure};

use crate::source::Dense;

/// A tensor seen as `mats` matrices of `rows x cols`, row-major.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub mats: usize,
    pub rows: usize,
    pub cols: usize,
}

impl View {
    /// One matrix: the first dimension by the rest (a vector is a column).
    pub fn matrix(shape: &[u64]) -> Self {
        let rows = shape.first().map_or(1, |&d| d as usize);
        Self { mats: 1, rows, cols: shape.iter().skip(1).map(|&d| d as usize).product() }
    }

    /// The last two dimensions as matrices, the leading one counting them (stacked experts).
    pub fn stack(shape: &[u64]) -> Self {
        match shape {
            [m, r, c] => Self { mats: *m as usize, rows: *r as usize, cols: *c as usize },
            _ => Self::matrix(shape),
        }
    }

    pub fn len(&self) -> usize {
        self.mats * self.rows * self.cols
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Which index a per-line value or norm belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// One value per row.
    Rows,
    /// One value per column.
    Cols,
}

#[derive(Clone, Debug)]
pub enum Norm {
    /// What the last [`Op::SaveNorm`] of this step kept.
    Saved,
    Given(Arc<Vec<f32>>),
}

/// Low-rank factors `left [n, rows, rank]` and `right [n, rank, cols]`; `n` is 1 (shared by all
/// matrices) or one pair per matrix.
#[derive(Clone, Debug)]
pub struct Factors {
    pub n: usize,
    pub rank: usize,
    pub left: Arc<Vec<f32>>,
    pub right: Arc<Vec<f32>>,
}

/// One operation on `W` (f32), the matrices a step covers.
#[derive(Clone, Debug)]
pub enum Op {
    /// `W += scale * (left @ right)`.
    LowRank {
        f: Factors,
        scale: f32,
    },
    /// `W -= alpha * (B @ (B^T @ W))`; `basis [rows, rank]`, one `alpha` or one per matrix.
    Project {
        basis: Arc<Vec<f32>>,
        rank: usize,
        alpha: Arc<Vec<f32>>,
    },
    /// Remember the L2 norms, at least `eps` each.
    SaveNorm {
        axis: Axis,
        eps: f32,
    },
    /// `W *= target / max(norm(W), eps)` per row or column.
    Renorm {
        axis: Axis,
        target: Norm,
        eps: f32,
    },
    /// Multiply each row or column by its value.
    Scale {
        axis: Axis,
        by: Arc<Vec<f32>>,
    },
    /// `W += scale * T`.
    Add {
        t: Arc<Dense>,
        scale: f32,
    },
    /// `W = T`.
    Replace {
        t: Arc<Dense>,
    },
    /// Remember `W` for `Blend`.
    Save,
    /// `W = saved + weight * (W - saved)`.
    Blend {
        weight: f32,
    },
    Custom(Arc<dyn CustomOp>),
}

/// An operation of a format's own, run on the CPU over whole matrices.
pub trait CustomOp: Send + Sync + fmt::Debug {
    /// Change matrix `mat` of the step in place.
    fn apply(&self, mat: usize, rows: usize, cols: usize, w: &mut [f32]) -> Result<()>;
}

impl Op {
    /// Whether matrices may be cut into row blocks / column blocks for it.
    pub(crate) fn splits(&self) -> (bool, bool) {
        match self {
            Op::Project { .. } => (false, true),
            Op::SaveNorm { axis, .. } | Op::Renorm { axis, .. } => (*axis == Axis::Rows, *axis == Axis::Cols),
            Op::Custom(_) => (false, false),
            _ => (true, true),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Op::LowRank { .. } => "low-rank",
            Op::Project { .. } => "project",
            Op::SaveNorm { .. } => "save-norm",
            Op::Renorm { .. } => "renorm",
            Op::Scale { .. } => "scale",
            Op::Add { .. } => "add",
            Op::Replace { .. } => "replace",
            Op::Save => "save",
            Op::Blend { .. } => "blend",
            Op::Custom(_) => "custom",
        }
    }
}

/// Operations of one modification on a part of a tensor: rows `rows` of matrices `mats`.
/// Data in the operations is indexed from the start of that part.
#[derive(Clone, Debug)]
pub struct Step {
    pub view: View,
    pub mats: Range<usize>,
    pub rows: Range<usize>,
    pub ops: Vec<Op>,
}

impl Step {
    /// A step over the whole tensor.
    pub fn whole(view: View, ops: Vec<Op>) -> Self {
        Self { view, mats: 0..view.mats, rows: 0..view.rows, ops }
    }

    pub(crate) fn is_whole(&self) -> bool {
        self.mats == (0..self.view.mats) && self.rows == (0..self.view.rows)
    }

    pub(crate) fn splits(&self) -> (bool, bool) {
        let whole_rows = self.rows == (0..self.view.rows);
        self.ops.iter().map(Op::splits).fold((whole_rows, true), |a, b| (a.0 && b.0, a.1 && b.1))
    }

    /// Sizes of all operands against the part they apply to.
    pub(crate) fn check(&self) -> Result<()> {
        let v = self.view;
        ensure!(self.mats.end <= v.mats && self.rows.end <= v.rows && !self.mats.is_empty() && !self.rows.is_empty(), "part outside the tensor");
        let (m, r, c) = (self.mats.len(), self.rows.len(), v.cols);
        let line = |axis: &Axis| if *axis == Axis::Rows { r } else { c };
        let (mut norm, mut saved) = (None, false);
        for op in &self.ops {
            match op {
                Op::LowRank { f, .. } => {
                    ensure!(f.rank > 0 && (f.n == 1 || f.n == m), "low-rank factors for {} matrices, not {m}", f.n);
                    ensure!(f.left.len() == f.n * r * f.rank && f.right.len() == f.n * f.rank * c, "low-rank factors do not fit {r}x{c}");
                }
                Op::Project { basis, rank, alpha } => {
                    ensure!(*rank > 0 && basis.len() == r * rank, "a basis of {} values does not fit {r} rows", basis.len());
                    ensure!(alpha.len() == 1 || alpha.len() == m, "{} strengths for {m} matrices", alpha.len());
                }
                Op::SaveNorm { axis, .. } => norm = Some(*axis),
                Op::Renorm { axis, target: Norm::Saved, .. } => ensure!(norm == Some(*axis), "no norms were saved"),
                Op::Renorm { axis, target: Norm::Given(t), .. } => ensure!(t.len() == line(axis), "{} norms for {}", t.len(), line(axis)),
                Op::Scale { axis, by } => ensure!(by.len() == line(axis), "{} factors for {}", by.len(), line(axis)),
                Op::Add { t, .. } | Op::Replace { t } => ensure!(t.len() == m * r * c, "{} values for {}", t.len(), m * r * c),
                Op::Save => saved = true,
                Op::Blend { .. } => ensure!(saved, "nothing was saved to blend with"),
                Op::Custom(_) => {}
            }
        }
        Ok(())
    }
}

/// Everything that happens to one tensor, in order.
#[derive(Clone, Debug, Default)]
pub struct TensorEdit {
    pub steps: Vec<Step>,
}

impl TensorEdit {
    /// The tensor whose bytes the result is, when the edit ends in a plain replacement.
    pub(crate) fn verbatim(&self, dtype: &str) -> Option<&Arc<Dense>> {
        let s = self.steps.last()?;
        match (s.is_whole(), &s.ops[..]) {
            (true, [Op::Replace { t }]) if t.dtype() == dtype => Some(t),
            _ => None,
        }
    }

    /// Free what the operands decoded for this edit.
    pub(crate) fn release(&self) {
        for op in self.steps.iter().flat_map(|s| &s.ops) {
            if let Op::Add { t, .. } | Op::Replace { t } = op {
                t.release();
            }
        }
    }
}
