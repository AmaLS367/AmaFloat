//! `amafloat scan`'s formula search on the GPU (kernels/formula.cuh).

use std::ffi::c_void;

use anyhow::{Result, ensure};

use crate::gguf::{Buf, Gpu, THREADS};

/// As in the kernel.
pub const MAX_TERMS: usize = 32;
/// Rows searched per launch.
const BATCH: usize = 1024;

/// The terms of one row's formula and its held-out squared error with and without them.
pub type Fit = (Vec<usize>, f64, f64);

impl Gpu {
    /// The best formula of each row of `data` (`rows × len`), if one helps; it reads only `base` rows, when given.
    pub fn formulas(&self, data: &[f32], rows: usize, len: usize, fit: usize, choose: usize, base: Option<&[bool]>) -> Result<Vec<Option<Fit>>> {
        ensure!(rows > 0 && data.len() == rows * len && fit + choose <= len, "wrong sample sizes");
        let (x, gram, diagonal) = (Buf::holding(bytemuck::cast_slice(data))?, Buf::alloc(rows * rows * 4)?, Buf::alloc(rows * 8)?);
        let batch = BATCH.min(rows);
        let (left, lengths, terms, scores) =
            (Buf::alloc(batch * rows * 4)?, Buf::alloc(batch * 4)?, Buf::alloc(batch * MAX_TERMS * 4)?, Buf::alloc(batch * 16)?);
        let (mut n, mut l, mut f, mut c) = (i32::try_from(rows)?, i32::try_from(len)?, i32::try_from(fit)?, i32::try_from(choose)?);
        let p = |v: &mut u64| -> *mut c_void { (&raw mut *v).cast() };
        let i = |v: &mut i32| -> *mut c_void { (&raw mut *v).cast() };
        let (mut px, mut pg, mut pd, mut pl) = (x.0, gram.0, diagonal.0, left.0);
        let (mut pk, mut pt, mut ps) = (lengths.0, terms.0, scores.0);
        let tiles = rows.div_ceil(16);
        self.run("formula_gram", tiles * tiles * THREADS as usize, &mut [p(&mut px), p(&mut pg), p(&mut pd), i(&mut n), i(&mut l), i(&mut f)])?;
        if let Some(base) = base {
            ensure!(base.len() == rows, "a base flag per row");
            // The kernel passes over rows of no length.
            let mut lengths = vec![0f64; rows];
            diagonal.download(bytemuck::cast_slice_mut(&mut lengths))?;
            lengths.iter_mut().zip(base).filter(|b| !b.1).for_each(|(v, _)| *v = 0.0);
            diagonal.upload(0, bytemuck::cast_slice(&lengths))?;
        }
        let mut out = Vec::with_capacity(rows);
        for first in (0..rows).step_by(batch) {
            let count = batch.min(rows - first);
            let mut from = i32::try_from(first)?;
            self.run(
                "formula_select",
                count * THREADS as usize,
                &mut [
                    p(&mut px),
                    p(&mut pg),
                    p(&mut pd),
                    p(&mut pl),
                    p(&mut pk),
                    p(&mut pt),
                    p(&mut ps),
                    i(&mut n),
                    i(&mut l),
                    i(&mut f),
                    i(&mut c),
                    i(&mut from),
                ],
            )?;
            let (mut k, mut t, mut s) = (vec![0i32; count], vec![0i32; count * MAX_TERMS], vec![0f64; count * 2]);
            lengths.download(bytemuck::cast_slice_mut(&mut k))?;
            terms.download(bytemuck::cast_slice_mut(&mut t))?;
            scores.download(bytemuck::cast_slice_mut(&mut s))?;
            for row in 0..count {
                let picked = &t[row * MAX_TERMS..][..k[row] as usize];
                out.push((k[row] > 0).then(|| (picked.iter().map(|&v| v as usize).collect(), s[2 * row], s[2 * row + 1])));
            }
        }
        Ok(out)
    }
}
