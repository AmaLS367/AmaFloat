//! Running edits over a tensor's bytes in blocks, on the GPU or the CPU.

use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "cuda")]
use anyhow::Context;
use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::dtype;
use crate::ops::{Axis, Norm, Op, Step, TensorEdit};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Device {
    /// CUDA for large tensors when there is a GPU with room, else the CPU.
    #[default]
    Auto,
    Cpu,
    /// CUDA or an error.
    Cuda,
}

/// Memory for the f32 blocks in flight; `None`: a share of what is free when a tensor starts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    pub ram: Option<usize>,
    pub vram: Option<usize>,
}

/// What the executor did so far.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExecStats {
    pub cuda_bytes: u64,
    pub cpu_bytes: u64,
    /// Most memory held for blocks at once.
    pub peak_vram: u64,
    pub peak_ram: u64,
}

/// A part of the tensor computed at once.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block {
    pub mat: usize,
    pub mats: usize,
    pub row: usize,
    pub rows: usize,
    pub col: usize,
    pub cols: usize,
}

impl Block {
    pub fn len(&self) -> usize {
        self.mats * self.rows * self.cols
    }
}

/// Blocks of at most about `max` values, each with the steps that touch it.
pub(crate) fn blocks(edit: &TensorEdit, max: usize) -> Vec<(Block, Vec<usize>)> {
    let Some(first) = edit.steps.first() else { return Vec::new() };
    let v = first.view;
    if edit.steps.iter().any(|s| s.view != v) {
        // Different views of the same values: one block, which each step sees its own way.
        let all = Block { mat: 0, mats: 1, row: 0, rows: 1, col: 0, cols: v.len() };
        return vec![(all, (0..edit.steps.len()).collect())];
    }
    let touching = |m: usize| -> Vec<usize> { (0..edit.steps.len()).filter(|&i| edit.steps[i].mats.contains(&m)).collect() };
    let mut out = Vec::new();
    let size = v.rows * v.cols;
    let mut m = 0;
    while m < v.mats {
        let steps = touching(m);
        if steps.is_empty() {
            m += 1;
            continue;
        }
        if size > max {
            let (by_row, by_col) = steps.iter().map(|&i| edit.steps[i].splits()).fold((true, true), |a, b| (a.0 && b.0, a.1 && b.1));
            let whole = Block { mat: m, mats: 1, row: 0, rows: v.rows, col: 0, cols: v.cols };
            if by_row {
                let n = (max / v.cols).max(1);
                out.extend((0..v.rows).step_by(n).map(|r| (Block { row: r, rows: n.min(v.rows - r), ..whole }, steps.clone())));
            } else if by_col {
                let n = (max / v.rows).max(1);
                out.extend((0..v.cols).step_by(n).map(|c| (Block { col: c, cols: n.min(v.cols - c), ..whole }, steps.clone())));
            } else {
                out.push((whole, steps));
            }
            m += 1;
            continue;
        }
        let mut n = 1;
        while m + n < v.mats && (n + 1) * size <= max && touching(m + n) == steps {
            n += 1;
        }
        out.push((Block { mat: m, mats: n, row: 0, rows: v.rows, col: 0, cols: v.cols }, steps));
        m += n;
    }
    out
}

/// The part of `step` inside a block: matrices, rows and columns, relative to the block
/// (`at`: first value) and to the step's own data.
pub(crate) struct Part {
    /// Block values between two matrices, and where the first row of the part is.
    pub at: usize,
    pub stride: usize,
    pub mats: usize,
    pub rows: usize,
    pub cols: usize,
    /// The part's origin in the step's data.
    pub mat0: usize,
    pub row0: usize,
    pub col0: usize,
}

pub(crate) fn part(step: &Step, b: &Block, reshaped: bool) -> Part {
    let v = step.view;
    if reshaped {
        let at = (step.mats.start * v.rows + step.rows.start) * v.cols;
        return Part { at, stride: v.rows * v.cols, mats: step.mats.len(), rows: step.rows.len(), cols: v.cols, mat0: 0, row0: 0, col0: 0 };
    }
    // A block cut by rows only has steps that cover all rows (`Step::splits`).
    let (row0, rows, skip) = if b.rows < v.rows { (b.row, b.rows, 0) } else { (0, step.rows.len(), step.rows.start) };
    let first = b.mat.max(step.mats.start);
    let last = (b.mat + b.mats).min(step.mats.end);
    Part {
        at: ((first - b.mat) * b.rows + skip) * b.cols,
        stride: b.rows * b.cols,
        mats: last - first,
        rows,
        cols: b.cols,
        mat0: first - step.mats.start,
        row0,
        col0: b.col,
    }
}

/// `acc += a * r` in f32 with one rounding, wherever it runs.
fn axpy(acc: &mut [f32], a: f32, r: &[f32]) {
    #[inline(always)]
    fn body(acc: &mut [f32], a: f32, r: &[f32]) {
        acc.iter_mut().zip(r).for_each(|(s, &x)| *s = a.mul_add(x, *s));
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn fast(acc: &mut [f32], a: f32, r: &[f32]) {
            body(acc, a, r);
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: both features were just checked.
            return unsafe { fast(acc, a, r) };
        }
    }
    body(acc, a, r);
}

/// Norms of the rows or columns of `w`, summed in f64.
fn norms(w: &[f32], cols: usize, axis: Axis) -> Vec<f32> {
    match axis {
        Axis::Rows => w.chunks_exact(cols).map(|r| r.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt() as f32).collect(),
        Axis::Cols => {
            let mut n = vec![0f64; cols];
            for r in w.chunks_exact(cols) {
                n.iter_mut().zip(r).for_each(|(s, &x)| *s += x as f64 * x as f64);
            }
            n.into_iter().map(|s| s.sqrt() as f32).collect()
        }
    }
}

fn scale_lines(w: &mut [f32], cols: usize, axis: Axis, by: impl Fn(usize) -> f32) {
    match axis {
        Axis::Rows => w.chunks_exact_mut(cols).enumerate().for_each(|(i, r)| {
            let f = by(i);
            r.iter_mut().for_each(|x| *x *= f);
        }),
        Axis::Cols => {
            let f: Vec<f32> = (0..cols).map(by).collect();
            w.chunks_exact_mut(cols).for_each(|r| r.iter_mut().zip(&f).for_each(|(x, f)| *x *= f));
        }
    }
}

/// One matrix of a step on the CPU.
fn run_matrix(step: &Step, p: &Part, m: usize, w: &mut [f32]) -> Result<()> {
    let (rows, cols) = (p.rows, p.cols);
    let (all_rows, all_cols) = (step.rows.len(), step.view.cols);
    let mat = p.mat0 + m;
    let origin = |axis: Axis| if axis == Axis::Rows { p.row0 } else { p.col0 };
    let (mut norm, mut saved) = (Vec::new(), Vec::new());
    for op in &step.ops {
        match op {
            Op::LowRank { f, scale } => {
                let g = if f.n == 1 { 0 } else { mat };
                let (left, right) = (&f.left[g * all_rows * f.rank..], &f.right[g * f.rank * all_cols..]);
                let mut acc = vec![0f32; cols];
                for (i, r) in w.chunks_exact_mut(cols).enumerate() {
                    acc.fill(0.0);
                    for k in 0..f.rank {
                        axpy(&mut acc, left[(p.row0 + i) * f.rank + k], &right[k * all_cols + p.col0..][..cols]);
                    }
                    r.iter_mut().zip(&acc).for_each(|(x, &a)| *x += scale * a);
                }
            }
            Op::Project { basis, rank, alpha } => {
                let a = alpha[if alpha.len() == 1 { 0 } else { mat }];
                let mut c = vec![0f64; rank * cols];
                for (i, r) in w.chunks_exact(cols).enumerate() {
                    for (k, c) in c.chunks_exact_mut(cols).enumerate() {
                        let b = basis[i * rank + k] as f64;
                        c.iter_mut().zip(r).for_each(|(s, &x)| *s += b * x as f64);
                    }
                }
                let c: Vec<f32> = c.into_iter().map(|x| x as f32).collect();
                let mut acc = vec![0f32; cols];
                for (i, r) in w.chunks_exact_mut(cols).enumerate() {
                    acc.fill(0.0);
                    for k in 0..*rank {
                        axpy(&mut acc, basis[i * rank + k], &c[k * cols..][..cols]);
                    }
                    r.iter_mut().zip(&acc).for_each(|(x, &d)| *x -= a * d);
                }
            }
            Op::SaveNorm { axis, eps } => {
                norm = norms(w, cols, *axis);
                norm.iter_mut().for_each(|x| *x = x.max(*eps));
            }
            Op::Renorm { axis, target, eps } => {
                let now = norms(w, cols, *axis);
                let o = origin(*axis);
                match target {
                    Norm::Saved => scale_lines(w, cols, *axis, |i| norm[i] / now[i].max(*eps)),
                    Norm::Given(t) => scale_lines(w, cols, *axis, |i| t[o + i] / now[i].max(*eps)),
                }
            }
            Op::Scale { axis, by } => {
                let o = origin(*axis);
                scale_lines(w, cols, *axis, |i| by[o + i]);
            }
            Op::Add { t, scale } => {
                let mut line = vec![0f32; cols];
                for (i, r) in w.chunks_exact_mut(cols).enumerate() {
                    t.read((mat * all_rows + p.row0 + i) * all_cols + p.col0, &mut line)?;
                    r.iter_mut().zip(&line).for_each(|(x, &d)| *x += scale * d);
                }
            }
            Op::Replace { t } => {
                for (i, r) in w.chunks_exact_mut(cols).enumerate() {
                    t.read((mat * all_rows + p.row0 + i) * all_cols + p.col0, r)?;
                }
            }
            Op::Save => saved = w.to_vec(),
            Op::Blend { weight } => w.iter_mut().zip(&saved).for_each(|(x, &s)| *x = s + weight * (*x - s)),
            Op::Custom(c) => c.apply(mat, rows, cols, w)?,
        }
    }
    Ok(())
}

pub(crate) struct Raw(pub *mut u8, pub usize);
// SAFETY: blocks of one tensor do not overlap, and every thread keeps to its own block.
unsafe impl Send for Raw {}
unsafe impl Sync for Raw {}

/// Rows of a block in the tensor's bytes: (first byte, length).
pub(crate) fn spans(b: &Block, rows: usize, cols: usize, size: usize) -> Vec<(usize, usize)> {
    let at = |m: usize, r: usize| ((m * rows + r) * cols + b.col) * size;
    if b.cols == cols {
        // Whole rows of neighbouring matrices are one span.
        if b.rows == rows {
            return vec![(at(b.mat, 0), b.len() * size)];
        }
        return (0..b.mats).map(|m| (at(b.mat + m, b.row), b.rows * cols * size)).collect();
    }
    (0..b.mats).flat_map(|m| (0..b.rows).map(move |r| (m, r))).map(|(m, r)| (at(b.mat + m, b.row + r), b.cols * size)).collect()
}

fn run_block_cpu(edit: &TensorEdit, b: &Block, steps: &[usize], reshaped: bool, dt: &str, data: &Raw) -> Result<usize> {
    let size = dtype::size(dt)?;
    let v = edit.steps[0].view;
    let spans = if reshaped { vec![(0, b.len() * size)] } else { spans(b, v.rows, v.cols, size) };
    let mut w = vec![0f32; b.len()];
    // SAFETY: the spans are inside the tensor (checked here) and belong to this block alone.
    let piece = |s: &(usize, usize)| -> &mut [u8] {
        assert!(s.0 + s.1 <= data.1);
        unsafe { std::slice::from_raw_parts_mut(data.0.add(s.0), s.1) }
    };
    let mut at = 0;
    for s in &spans {
        let n = s.1 / size;
        dtype::load(dt, piece(s), &mut w[at..at + n])?;
        at += n;
    }
    for &i in steps {
        let step = &edit.steps[i];
        let p = part(step, b, reshaped);
        for m in 0..p.mats {
            run_matrix(step, &p, m, &mut w[p.at + m * p.stride..][..p.rows * p.cols])?;
        }
    }
    let (mut at, mut bad) = (0, 0);
    for s in &spans {
        let n = s.1 / size;
        bad += dtype::store(dt, &w[at..at + n], piece(s))?;
        at += n;
    }
    Ok(bad)
}

/// Values per CPU block: small enough for the caches of one thread to matter.
const CPU_BLOCK: usize = 1 << 20;
/// Smaller tensors are done before a GPU copy would pay off.
#[cfg(feature = "cuda")]
const CUDA_MIN: usize = 1 << 20;

/// Free host memory (`MemAvailable`), where the system says.
pub fn free_ram() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    Some(line.split_whitespace().nth(1)?.parse::<u64>().ok()? << 10)
}

/// Applies edits to tensors.
pub struct Executor {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    device: Device,
    limits: Limits,
    #[cfg(feature = "cuda")]
    gpu: Option<std::sync::Mutex<crate::cuda::Gpu>>,
    stats: std::sync::Mutex<ExecStats>,
}

impl Executor {
    pub fn new(device: Device, limits: Limits) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let gpu = match device {
            Device::Cpu => None,
            Device::Cuda => Some(crate::cuda::Gpu::new().context("--device cuda")?),
            Device::Auto => crate::cuda::Gpu::new().ok(),
        };
        #[cfg(not(feature = "cuda"))]
        ensure!(device != Device::Cuda, "this build has no CUDA executor (build with the `cuda` feature)");
        Ok(Self {
            device,
            limits,
            #[cfg(feature = "cuda")]
            gpu: gpu.map(std::sync::Mutex::new),
            stats: Default::default(),
        })
    }

    pub fn stats(&self) -> ExecStats {
        *self.stats.lock().unwrap()
    }

    /// The GPU it uses, if any.
    pub fn gpu_name(&self) -> Option<String> {
        #[cfg(feature = "cuda")]
        return self.gpu.as_ref().map(|g| g.lock().unwrap().name());
        #[cfg(not(feature = "cuda"))]
        None
    }

    /// Edit a tensor in place: `data` holds its values as `dtype`. On an error `data` is
    /// partly changed.
    pub fn apply(&self, edit: &TensorEdit, dtype: &str, data: &mut [u8]) -> Result<()> {
        let r = self.run(edit, dtype, data);
        edit.release();
        r
    }

    fn run(&self, edit: &TensorEdit, dt: &str, data: &mut [u8]) -> Result<()> {
        if let Some(t) = edit.verbatim(dt) {
            return t.copy_to(data);
        }
        let Some(first) = edit.steps.first() else { return Ok(()) };
        ensure!(dtype::editable(dt), "dtype {dt} cannot be edited, only replaced by a tensor of the same dtype");
        ensure!(data.len() == first.view.len() * dtype::size(dt)?, "size mismatch");
        edit.steps.iter().try_for_each(Step::check)?;
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu
            && (self.device == Device::Cuda || first.view.len() >= CUDA_MIN)
        {
            // Another thread's tensor is on the GPU: this one needs no waiting for it.
            let r = match self.device {
                Device::Cuda => gpu.lock().unwrap().apply(edit, dt, data, self.limits.vram)?,
                _ => gpu.try_lock().ok().map(|g| g.apply(edit, dt, data, self.limits.vram)).transpose()?.flatten(),
            };
            match r {
                Some(peak) => {
                    let mut s = self.stats.lock().unwrap();
                    s.cuda_bytes += data.len() as u64;
                    s.peak_vram = s.peak_vram.max(peak);
                    return Ok(());
                }
                None => ensure!(self.device != Device::Cuda, "not enough free VRAM for a block of this tensor, or it needs the CPU"),
            }
        }
        self.run_cpu(edit, dt, data)
    }

    fn run_cpu(&self, edit: &TensorEdit, dt: &str, data: &mut [u8]) -> Result<()> {
        let v = edit.steps[0].view;
        let reshaped = edit.steps.iter().any(|s| s.view != v);
        let budget = self.limits.ram.unwrap_or_else(|| free_ram().map_or(1 << 30, |f| (f / 4) as usize));
        let blocks = blocks(edit, CPU_BLOCK.min(budget / 8).max(1));
        // A block's values, a saved copy and room for the rest.
        let largest = blocks.iter().map(|(b, _)| b.len()).max().unwrap_or(0) * 8;
        if let Some(free) = free_ram() {
            ensure!(largest as u64 <= free, "a block needs {} MiB of RAM, {} MiB are free", largest >> 20, free >> 20);
        }
        let at_once = (budget / largest.max(1)).clamp(1, rayon::current_num_threads());
        let raw = Raw(data.as_mut_ptr(), data.len());
        let bad = AtomicUsize::new(0);
        for group in blocks.chunks(if at_once == rayon::current_num_threads() { blocks.len().max(1) } else { at_once }) {
            group.par_iter().try_for_each(|(b, steps)| {
                bad.fetch_add(run_block_cpu(edit, b, steps, reshaped, dt, &raw)?, Ordering::Relaxed);
                anyhow::Ok(())
            })?;
        }
        finite(bad.into_inner())?;
        let mut s = self.stats.lock().unwrap();
        s.cpu_bytes += data.len() as u64;
        s.peak_ram = s.peak_ram.max((largest * at_once.min(blocks.len())) as u64);
        Ok(())
    }
}

pub(crate) fn finite(bad: usize) -> Result<()> {
    ensure!(bad == 0, "{bad} weights would become infinite or NaN: a damaged or incompatible modification, or too large a strength");
    Ok(())
}
