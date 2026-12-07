//! CPU inference kernels for [`HgemvLayout`].
//!
//! Decodes the same bit-exact layout used by the CUDA GEMV kernel so a single
//! compressed representation works across CPU and GPU backends.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use crate::hgemv::{self, HgemvLayout};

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
}
