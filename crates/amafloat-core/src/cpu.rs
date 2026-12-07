//! CPU inference kernels for [`HgemvLayout`].
//!
//! Decodes the same bit-exact layout used by the CUDA GEMV kernel so a single
//! compressed representation works across CPU and GPU backends.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::hgemv::{self, Hgemv8Layout, Hgemv32Layout, HgemvLayout};

/// Default slice count for CPU execution: ~16 row groups per slice, rounded to
/// a multiple of `threads` and clamped to `[1, n / rows]`.
pub fn default_slices(n: usize, rows: usize, threads: usize) -> usize {
    let g = (n / rows).max(1);
    let t = threads.max(1);
    let s = ((g as f64 / 16.0 / t as f64).round().max(1.0) as usize) * t;
    s.clamp(1, g)
}

#[inline]
fn walk_slice(h: &HgemvLayout, s: usize, mut f: impl FnMut(usize, usize, &[u16; 8])) {
    let (g0, g1) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
    if g0 == g1 {
        return;
    }
    let nc = 32 * h.rows;
    let st = &h.stream[h.slice_off[s] as usize..];
    let gs = hgemv::group(h.lb);
    let need = gs as u32 * h.lb;
    let nu = h.k / 256;

    let mut buf = vec![0u64; nc];
    let mut cnt = vec![64u32; nc];
    let mut next = vec![2usize; nc];
    for c in 0..nc {
        buf[c] = ((st[c] as u64) << 32) | (st[nc + c] as u64);
    }

    for g in g0..g1 {
        for u in 0..nu {
            for lane in 0..32 {
                for r in 0..h.rows {
                    let c = r * 32 + lane;
                    let row = g * h.rows + r;
                    let col = (lane + 32 * u) * 8;
                    let mut vals = [0u16; 8];
                    let lo_base = row * h.k + col;
                    for j in 0..8 {
                        if j % gs == 0 && cnt[c] < need {
                            buf[c] |= (st[nc * next[c] + c] as u64) << (32 - cnt[c]);
                            next[c] += 1;
                            cnt[c] += 32;
                        }
                        let ent = h.lut[(buf[c] >> (64 - h.lb)) as usize];
                        let len = (ent & 0xff) as u32;
                        buf[c] <<= len;
                        cnt[c] -= len;
                        vals[j] = (ent & 0xff00) | (h.lo[lo_base + j] as u16);
                    }
                    f(row, col, &vals);
                }
            }
        }
    }
}

/// Split `buf` into per-slice mutable chunks aligned to `slice_groups` rows * `stride`.
fn split_slice_chunks<T>(buf: &mut [T], n: usize, rows: usize, slices: usize, stride: usize) -> Vec<&mut [T]> {
    let mut rest = buf;
    let mut chunks = Vec::with_capacity(slices);
    let mut prev_g = 0usize;
    for s in 0..slices {
        let (g0, g1) = hgemv::slice_groups(n, rows, slices, s);
        debug_assert_eq!(g0, prev_g);
        prev_g = g1;
        let elems = (g1 - g0) * rows * stride;
        let (head, tail) = rest.split_at_mut(elems);
        chunks.push(head);
        rest = tail;
    }
    debug_assert!(rest.is_empty());
    chunks
}

/// Matrix-vector product `y[n] = W * x[k]` decoding compressed weights on the fly.
pub fn gemv(h: &HgemvLayout, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), h.k, "input vector length mismatch");
    assert_eq!(y.len(), h.n, "output vector length mismatch");

    let chunks = split_slice_chunks(y, h.n, h.rows, h.slices, 1);
    chunks.into_par_iter().enumerate().for_each(|(s, y_slice)| {
        let (g0, _g1) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
        let row0 = g0 * h.rows;
        let mut acc = vec![[0.0f32; 8]; h.rows];
        let mut cur_g = g0;
        walk_slice(h, s, |row, col, vals| {
            let g = row / h.rows;
            if g != cur_g {
                let base = (cur_g - g0) * h.rows;
                for r in 0..h.rows {
                    y_slice[base + r] = acc[r].iter().sum();
                    acc[r] = [0.0f32; 8];
                }
                cur_g = g;
            }
            let r = row - g * h.rows;
            let xr = &x[col..col + 8];
            for j in 0..8 {
                let w = f32::from_bits((vals[j] as u32) << 16);
                acc[r][j] += w * xr[j];
            }
        });
        if !y_slice.is_empty() {
            let base = cur_g * h.rows - row0;
            for r in 0..h.rows {
                y_slice[base + r] = acc[r].iter().sum();
            }
        }
    });
}

/// Parallel CPU decompression of `h` into row-major BF16 bits (`[n][k]`).
pub fn dequant(h: &HgemvLayout) -> Vec<u16> {
    let mut out = vec![0u16; h.n * h.k];
    let chunks = split_slice_chunks(&mut out, h.n, h.rows, h.slices, h.k);
    chunks.into_par_iter().enumerate().for_each(|(s, out_slice)| {
        let (g0, _) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
        let row0 = g0 * h.rows;
        walk_slice(h, s, |row, col, vals| {
            let dst = (row - row0) * h.k + col;
            out_slice[dst..dst + 8].copy_from_slice(vals);
        });
    });
    out
}

/// Decode selected rows `ids` into `out` (`[ids.len()][k]`) without full decompression.
pub fn decode_rows(h: &HgemvLayout, ids: &[u32], out: &mut [u16]) -> Result<()> {
    ensure!(
        out.len() == ids.len() * h.k,
        "output buffer length {} != ids.len() * k ({})",
        out.len(),
        ids.len() * h.k
    );
    for (idx, &id) in ids.iter().enumerate() {
        ensure!(
            (id as usize) < h.n,
            "row id {} at index {} out of bounds (n = {})",
            id,
            idx,
            h.n
        );
    }
    ids.par_iter()
        .zip(out.par_chunks_mut(h.k))
        .for_each(|(&id, dst)| {
            let row = hgemv::decode_row(h, &[], usize::MAX, id as usize);
            dst.copy_from_slice(&row);
        });
    Ok(())
}

/// Matrix-vector product `y[n] = W * x[k]` decoding compressed `F16` weights on the fly.
pub fn gemv_f16(h: &HgemvLayout, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), h.k, "input vector length mismatch");
    assert_eq!(y.len(), h.n, "output vector length mismatch");

    let chunks = split_slice_chunks(y, h.n, h.rows, h.slices, 1);
    chunks.into_par_iter().enumerate().for_each(|(s, y_slice)| {
        let (g0, _g1) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
        let row0 = g0 * h.rows;
        let mut acc = vec![[0.0f32; 8]; h.rows];
        let mut cur_g = g0;
        walk_slice(h, s, |row, col, vals| {
            let g = row / h.rows;
            if g != cur_g {
                let base = (cur_g - g0) * h.rows;
                for r in 0..h.rows {
                    y_slice[base + r] = acc[r].iter().sum();
                    acc[r] = [0.0f32; 8];
                }
                cur_g = g;
            }
            let r = row - g * h.rows;
            let xr = &x[col..col + 8];
            for j in 0..8 {
                let w = hgemv::f16_to_f32(vals[j]);
                acc[r][j] += w * xr[j];
            }
        });
        if !y_slice.is_empty() {
            let base = cur_g * h.rows - row0;
            for r in 0..h.rows {
                y_slice[base + r] = acc[r].iter().sum();
            }
        }
    });
}

#[inline]
fn walk_slice_u8(h: &Hgemv8Layout, s: usize, mut f: impl FnMut(usize, usize, &[u8; 8])) {
    let (g0, g1) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
    if g0 == g1 {
        return;
    }
    let nc = 32 * h.rows;
    let st = &h.stream[h.slice_off[s] as usize..];
    let gs = hgemv::group(h.lb);
    let need = gs as u32 * h.lb;
    let nu = h.k / 256;

    let mut buf = vec![0u64; nc];
    let mut cnt = vec![64u32; nc];
    let mut next = vec![2usize; nc];
    for c in 0..nc {
        buf[c] = ((st[c] as u64) << 32) | (st[nc + c] as u64);
    }

    for g in g0..g1 {
        for u in 0..nu {
            for lane in 0..32 {
                for r in 0..h.rows {
                    let c = r * 32 + lane;
                    let row = g * h.rows + r;
                    let col = (lane + 32 * u) * 8;
                    let mut vals = [0u8; 8];
                    for j in 0..8 {
                        if j % gs == 0 && cnt[c] < need {
                            buf[c] |= (st[nc * next[c] + c] as u64) << (32 - cnt[c]);
                            next[c] += 1;
                            cnt[c] += 32;
                        }
                        let ent = h.lut[(buf[c] >> (64 - h.lb)) as usize];
                        let len = (ent & 0xff) as u32;
                        buf[c] <<= len;
                        cnt[c] -= len;
                        vals[j] = (ent >> 8) as u8;
                    }
                    f(row, col, &vals);
                }
            }
        }
    }
}

/// Matrix-vector product `y[n] = W * x[k]` decoding compressed 8-bit weights
/// (`FP8 E4M3`, `FP8 E5M2`, `I8`, `U8`) on the fly, with optional per-row scales.
pub fn gemv_u8_scaled(h: &Hgemv8Layout, x: &[f32], y: &mut [f32], row_scales: Option<&[f32]>) {
    assert_eq!(x.len(), h.k, "input vector length mismatch");
    assert_eq!(y.len(), h.n, "output vector length mismatch");
    if let Some(sc) = row_scales {
        assert_eq!(sc.len(), h.n, "row_scales length mismatch");
    }
    let val_lut = h.value_lut();

    let chunks = split_slice_chunks(y, h.n, h.rows, h.slices, 1);
    chunks.into_par_iter().enumerate().for_each(|(s, y_slice)| {
        let (g0, _g1) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
        let row0 = g0 * h.rows;
        let mut acc = vec![[0.0f32; 8]; h.rows];
        let mut cur_g = g0;
        walk_slice_u8(h, s, |row, col, vals| {
            let g = row / h.rows;
            if g != cur_g {
                let base = (cur_g - g0) * h.rows;
                for r in 0..h.rows {
                    let sum: f32 = acc[r].iter().sum();
                    y_slice[base + r] = match row_scales {
                        Some(sc) => sum * sc[row0 + base + r],
                        None => sum,
                    };
                    acc[r] = [0.0f32; 8];
                }
                cur_g = g;
            }
            let r = row - g * h.rows;
            let xr = &x[col..col + 8];
            for j in 0..8 {
                acc[r][j] += val_lut[vals[j] as usize] * xr[j];
            }
        });
        if !y_slice.is_empty() {
            let base = cur_g * h.rows - row0;
            for r in 0..h.rows {
                let sum: f32 = acc[r].iter().sum();
                y_slice[base + r] = match row_scales {
                    Some(sc) => sum * sc[row0 + base + r],
                    None => sum,
                };
            }
        }
    });
}

/// Unscaled 8-bit on-the-fly GEMV `y[n] = W * x[k]`.
pub fn gemv_u8(h: &Hgemv8Layout, x: &[f32], y: &mut [f32]) {
    gemv_u8_scaled(h, x, y, None);
}

/// Parallel CPU decompression of [`Hgemv8Layout`] into row-major `[n][k]` bytes.
pub fn dequant_u8(h: &Hgemv8Layout) -> Vec<u8> {
    let mut out = vec![0u8; h.n * h.k];
    let chunks = split_slice_chunks(&mut out, h.n, h.rows, h.slices, h.k);
    chunks.into_par_iter().enumerate().for_each(|(s, out_slice)| {
        let (g0, _) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
        let row0 = g0 * h.rows;
        walk_slice_u8(h, s, |row, col, vals| {
            let dst = (row - row0) * h.k + col;
            out_slice[dst..dst + 8].copy_from_slice(vals);
        });
    });
    out
}

/// Decode selected 8-bit rows `ids` into `out` (`[ids.len()][k]`).
pub fn decode_rows_u8(h: &Hgemv8Layout, ids: &[u32], out: &mut [u8]) -> Result<()> {
    ensure!(out.len() == ids.len() * h.k, "output buffer length mismatch");
    for (idx, &id) in ids.iter().enumerate() {
        ensure!((id as usize) < h.n, "row id {id} at index {idx} out of bounds (n = {})", h.n);
    }
    ids.par_iter()
        .zip(out.par_chunks_mut(h.k))
        .for_each(|(&id, dst)| {
            let row = hgemv::decode_row_u8(h, &[], usize::MAX, id as usize);
            dst.copy_from_slice(&row);
        });
    Ok(())
}

#[inline]
fn walk_slice_f32(h: &Hgemv32Layout, s: usize, mut f: impl FnMut(usize, usize, &[f32; 8])) {
    let (g0, g1) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
    if g0 == g1 {
        return;
    }
    let nc = 32 * h.rows;
    let st = &h.stream[h.slice_off[s] as usize..];
    let gs = hgemv::group(h.lb);
    let need = gs as u32 * h.lb;
    let nu = h.k / 256;

    let mut buf = vec![0u64; nc];
    let mut cnt = vec![64u32; nc];
    let mut next = vec![2usize; nc];
    for c in 0..nc {
        buf[c] = ((st[c] as u64) << 32) | (st[nc + c] as u64);
    }

    for g in g0..g1 {
        for u in 0..nu {
            for lane in 0..32 {
                for r in 0..h.rows {
                    let c = r * 32 + lane;
                    let row = g * h.rows + r;
                    let col = (lane + 32 * u) * 8;
                    let mut vals = [0.0f32; 8];
                    let lo_base = (row * h.k + col) * 3;
                    for j in 0..8 {
                        if j % gs == 0 && cnt[c] < need {
                            buf[c] |= (st[nc * next[c] + c] as u64) << (32 - cnt[c]);
                            next[c] += 1;
                            cnt[c] += 32;
                        }
                        let ent = h.lut[(buf[c] >> (64 - h.lb)) as usize];
                        let len = (ent & 0xff) as u32;
                        buf[c] <<= len;
                        cnt[c] -= len;
                        let o = lo_base + j * 3;
                        vals[j] = f32::from_le_bytes([h.lo[o], h.lo[o + 1], h.lo[o + 2], (ent >> 8) as u8]);
                    }
                    f(row, col, &vals);
                }
            }
        }
    }
}

/// Matrix-vector product `y[n] = W * x[k]` decoding compressed `F32` weights on the fly.
pub fn gemv_f32(h: &Hgemv32Layout, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), h.k, "input vector length mismatch");
    assert_eq!(y.len(), h.n, "output vector length mismatch");

    let chunks = split_slice_chunks(y, h.n, h.rows, h.slices, 1);
    chunks.into_par_iter().enumerate().for_each(|(s, y_slice)| {
        let (g0, _g1) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
        let row0 = g0 * h.rows;
        let mut acc = vec![[0.0f32; 8]; h.rows];
        let mut cur_g = g0;
        walk_slice_f32(h, s, |row, col, vals| {
            let g = row / h.rows;
            if g != cur_g {
                let base = (cur_g - g0) * h.rows;
                for r in 0..h.rows {
                    y_slice[base + r] = acc[r].iter().sum();
                    acc[r] = [0.0f32; 8];
                }
                cur_g = g;
            }
            let r = row - g * h.rows;
            let xr = &x[col..col + 8];
            for j in 0..8 {
                acc[r][j] += vals[j] * xr[j];
            }
        });
        if !y_slice.is_empty() {
            let base = cur_g * h.rows - row0;
            for r in 0..h.rows {
                y_slice[base + r] = acc[r].iter().sum();
            }
        }
    });
}

/// Parallel CPU decompression of [`Hgemv32Layout`] into row-major `[n][k]` `f32` values.
pub fn dequant_f32(h: &Hgemv32Layout) -> Vec<f32> {
    let mut out = vec![0.0f32; h.n * h.k];
    let chunks = split_slice_chunks(&mut out, h.n, h.rows, h.slices, h.k);
    chunks.into_par_iter().enumerate().for_each(|(s, out_slice)| {
        let (g0, _) = hgemv::slice_groups(h.n, h.rows, h.slices, s);
        let row0 = g0 * h.rows;
        walk_slice_f32(h, s, |row, col, vals| {
            let dst = (row - row0) * h.k + col;
            out_slice[dst..dst + 8].copy_from_slice(vals);
        });
    });
    out
}

/// Decode selected `F32` rows `ids` into `out` (`[ids.len()][k]`).
pub fn decode_rows_f32(h: &Hgemv32Layout, ids: &[u32], out: &mut [f32]) -> Result<()> {
    ensure!(out.len() == ids.len() * h.k, "output buffer length mismatch");
    for (idx, &id) in ids.iter().enumerate() {
        ensure!((id as usize) < h.n, "row id {id} at index {idx} out of bounds (n = {})", h.n);
    }
    ids.par_iter()
        .zip(out.par_chunks_mut(h.k))
        .for_each(|(&id, dst)| {
            let row = hgemv::decode_row_f32(h, &[], usize::MAX, id as usize);
            dst.copy_from_slice(&row);
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(n: usize, seed: u64) -> Vec<u16> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 11) as f64 / (1u64 << 53) as f64;
                let g = (u - 0.5) * 0.06 * (1.0 + 30.0 * (u - 0.5).powi(4));
                ((g as f32).to_bits() >> 16) as u16
            })
            .collect()
    }

    #[test]
    fn dequant_matches_original() {
        for (n, k, rows, slices) in [
            (64, 256, 2, 4),
            (70, 512, 2, 7),
            (36, 768, 4, 9),
            (8, 256, 2, 4),
        ] {
            let w = weights(n * k, (n * k) as u64);
            for lb in [8, 12] {
                let h = hgemv::encode(&w, n, k, rows, slices, lb).unwrap();
                assert_eq!(dequant(&h), w, "{n}x{k} rows {rows} slices {slices} lb {lb}");
            }
        }
    }

    #[test]
    fn gemv_matches_f64_reference() {
        for (n, k, rows, slices) in [(64, 256, 4, 3), (72, 512, 4, 5), (36, 768, 4, 9)] {
            let w = weights(n * k, (n * 31 + k) as u64);
            let x_bits = weights(k, (n + k * 7) as u64);
            let x: Vec<f32> = x_bits
                .iter()
                .map(|&b| f32::from_bits((b as u32) << 16))
                .collect();
            for lb in [8, 12] {
                let h = hgemv::encode(&w, n, k, rows, slices, lb).unwrap();
                let mut y = vec![0.0f32; n];
                gemv(&h, &x, &mut y);
                for r in 0..n {
                    let mut ref_sum = 0.0f64;
                    let mut abs_sum = 0.0f64;
                    for c in 0..k {
                        let wf = f32::from_bits((w[r * k + c] as u32) << 16) as f64;
                        let xf = x[c] as f64;
                        ref_sum += wf * xf;
                        abs_sum += (wf * xf).abs();
                    }
                    let diff = (y[r] as f64 - ref_sum).abs();
                    let tol = 1e-4 * abs_sum + 1e-6;
                    assert!(
                        diff <= tol,
                        "row {r} diff {diff} > tol {tol} ({n}x{k} slices {slices} lb {lb})"
                    );
                }
            }
        }
    }

    #[test]
    fn decode_rows_matches_all_rows() {
        for (n, k, rows, slices) in [(64, 256, 4, 3), (72, 512, 4, 5)] {
            let w = weights(n * k, (n + k * 13) as u64);
            let h = hgemv::encode(&w, n, k, rows, slices, 8).unwrap();
            let ids: Vec<u32> = (0..n as u32).rev().collect();
            let mut out = vec![0u16; n * k];
            decode_rows(&h, &ids, &mut out).unwrap();
            for (idx, &id) in ids.iter().enumerate() {
                let r = id as usize;
                assert_eq!(
                    &out[idx * k..(idx + 1) * k],
                    &w[r * k..(r + 1) * k],
                    "row {r} mismatch"
                );
            }
            let mut bad = vec![0u16; k];
            assert!(decode_rows(&h, &[n as u32], &mut bad).is_err());
        }
    }

    #[test]
    fn default_slices_in_bounds() {
        for (n, rows, threads) in [(256, 4, 1), (256, 4, 12), (4, 4, 12), (4096, 4, 12)] {
            let g = (n / rows).max(1);
            let s = default_slices(n, rows, threads);
            assert!((1..=g).contains(&s), "s={s} out of [1, {g}]");
        }
    }

    #[test]
    fn gemv_u8_all_dtypes_and_scales() {
        use crate::hgemv::WeightDtype;
        let (n, k, rows, slices) = (64, 512, 4, 4);
        let x: Vec<f32> = weights(k, 101).into_iter().map(hgemv::bf16_to_f32).collect();
        let scales: Vec<f32> = (0..n).map(|i| 0.01 + (i as f32) * 0.001).collect();

        for dtype in [WeightDtype::F8E4M3, WeightDtype::F8E5M2, WeightDtype::I8, WeightDtype::U8] {
            // Avoid NaN/Inf bit patterns for FP8 tests.
            let w: Vec<u8> = weights(n * k, 333 + dtype as u64)
                .into_iter()
                .map(|b| {
                    let v = (b >> 8) as u8;
                    match dtype {
                        WeightDtype::F8E4M3 if (v & 0x7F) == 0x7F => 0x38,
                        WeightDtype::F8E5M2 if ((v >> 2) & 0x1F) == 0x1F => 0x3C,
                        _ => v,
                    }
                })
                .collect();
            let lut = dtype.lut_256().unwrap();
            for lb in [8, 12] {
                let h = hgemv::encode_u8(&w, dtype, n, k, rows, slices, lb).unwrap();
                assert_eq!(dequant_u8(&h), w);
                let mut y = vec![0.0f32; n];
                gemv_u8_scaled(&h, &x, &mut y, Some(&scales));
                for r in 0..n {
                    let mut ref_sum = 0.0f64;
                    let mut abs_sum = 0.0f64;
                    for c in 0..k {
                        let wf = lut[w[r * k + c] as usize] as f64;
                        let xf = x[c] as f64;
                        ref_sum += wf * xf;
                        abs_sum += (wf * xf).abs();
                    }
                    ref_sum *= scales[r] as f64;
                    abs_sum *= scales[r] as f64;
                    let diff = (y[r] as f64 - ref_sum).abs();
                    let tol = 1e-4 * abs_sum + 1e-6;
                    assert!(diff <= tol, "dtype={dtype:?} lb={lb} row {r}: diff={diff} > tol={tol}");
                }
                let ids: Vec<u32> = vec![0, (n - 1) as u32, (n / 2) as u32];
                let mut rows_out = vec![0u8; ids.len() * k];
                decode_rows_u8(&h, &ids, &mut rows_out).unwrap();
                for (i, &id) in ids.iter().enumerate() {
                    let r = id as usize;
                    assert_eq!(&rows_out[i * k..(i + 1) * k], &w[r * k..(r + 1) * k]);
                }
            }
        }
    }

    #[test]
    fn gemv_f16_and_f32_match_reference() {
        let (n, k, rows, slices) = (32, 256, 4, 4);
        let x: Vec<f32> = weights(k, 777).into_iter().map(hgemv::bf16_to_f32).collect();

        // F16 (small finite exponents 10..15)
        let w16: Vec<u16> = weights(n * k, 555)
            .into_iter()
            .map(|b| {
                let sign = b & 0x8000;
                let exp = ((b >> 10) & 0x03) + 12;
                let mant = b & 0x03FF;
                sign | (exp << 10) | mant
            })
            .collect();
        let h16 = hgemv::encode(&w16, n, k, rows, slices, 8).unwrap();
        let mut y16 = vec![0.0f32; n];
        gemv_f16(&h16, &x, &mut y16);
        for r in 0..n {
            let ref_sum: f64 = (0..k).map(|c| hgemv::f16_to_f32(w16[r * k + c]) as f64 * x[c] as f64).sum();
            let abs_sum: f64 = (0..k).map(|c| (hgemv::f16_to_f32(w16[r * k + c]) as f64 * x[c] as f64).abs()).sum();
            assert!((y16[r] as f64 - ref_sum).abs() <= 1e-4 * abs_sum + 1e-6);
        }

        // F32
        let w32: Vec<f32> = weights(n * k, 888)
            .into_iter()
            .enumerate()
            .map(|(i, b)| f32::from_bits(((b as u32) << 16) | (i as u32 & 0xFFFF)))
            .collect();
        let h32 = hgemv::encode_f32(&w32, n, k, rows, slices, 8).unwrap();
        assert_eq!(dequant_f32(&h32), w32);
        let mut y32 = vec![0.0f32; n];
        gemv_f32(&h32, &x, &mut y32);
        for r in 0..n {
            let ref_sum: f64 = (0..k).map(|c| w32[r * k + c] as f64 * x[c] as f64).sum();
            let abs_sum: f64 = (0..k).map(|c| (w32[r * k + c] as f64 * x[c] as f64).abs()).sum();
            assert!((y32[r] as f64 - ref_sum).abs() <= 1e-4 * abs_sum + 1e-6);
        }
    }
}
