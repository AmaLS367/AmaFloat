//! The KVZ cache format (kernels/kvz.cuh, ops.comp) on the host: `--kvz` caches are saved as
//! plain bf16 rows and encoded again when they are restored, exactly as the kernels would.

use anyhow::{Result, ensure};
use rayon::prelude::*;

/// u16 values per unit of the overflow pool (16 bytes).
pub(crate) const UNIT: usize = 8;
/// Rows converted by one task.
const ROWS: usize = 64;

/// One K or V cache: `heads` x `ctx` rows of `hd` values.
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub(crate) heads: usize,
    pub(crate) ctx: usize,
    pub(crate) hd: usize,
}

impl Layout {
    /// Rows wider than 256 values are stored as sub-rows of 256: (sub-rows per row, their width).
    fn sub(self) -> (usize, usize) {
        let sub = if self.hd > 256 { self.hd / 256 } else { 1 };
        (sub, self.hd / sub)
    }

    /// Byte ranges (offset, length) of physical rows `rows` of head `h` in the three planes:
    /// signs and mantissas, exponent codes, headers. All even.
    pub(crate) fn ranges_slice(self, h: usize, rows: std::ops::Range<usize>) -> [(usize, usize); 3] {
        let (sub, w) = self.sub();
        let (all, first, n) = (self.heads * self.ctx * sub, (h * self.ctx + rows.start) * sub, rows.len() * sub);
        [(first * w, n * w), (all * w + first * w / 2, n * w / 2), (all * w / 2 * 3 + first * 8, n * 8)]
    }

    /// Byte ranges (offset, length) of the first `p` rows of head `h` in the three planes:
    /// signs and mantissas, exponent codes, headers. All even.
    pub(crate) fn ranges(self, h: usize, p: usize) -> [(usize, usize); 3] {
        self.ranges_slice(h, 0..p)
    }

    /// The bf16 rows of what `ranges` covers (the planes one after the other).
    pub(crate) fn decode(self, planes: &[u8], pool: &[u16]) -> Result<Vec<u16>> {
        let (_, w) = self.sub();
        let n = planes.len() / (w * 3 / 2 + 8);
        let (sm, rest) = planes.split_at(n * w);
        let (nib, meta) = rest.split_at(n * w / 2);
        let mut out = vec![0u16; n * w];
        out.par_chunks_mut(w * ROWS).enumerate().try_for_each(|(c, out)| {
            for (i, row) in out.chunks_exact_mut(w).enumerate() {
                let r = c * ROWS + i;
                let m = u64::from_le_bytes(meta[r * 8..][..8].try_into().unwrap());
                if m >> 63 == 1 {
                    let at = (m >> 8 & 0xffff_ffff) as usize * UNIT;
                    ensure!(at + w <= pool.len(), "KVZ row outside the overflow pool");
                    row.copy_from_slice(&pool[at..at + w]);
                    continue;
                }
                let (sm, nib) = (&sm[r * w..][..w], &nib[r * w / 2..][..w / 2]);
                for (k, v) in row.iter_mut().enumerate() {
                    let b = sm[k] as u16;
                    let e = (m as u8).wrapping_sub(code(nib, k)) as u16;
                    *v = b << 15 | e << 7 | b >> 1;
                }
                // Escapes: codes of 15. An unused slot reads as position 0, so the first
                // slot, the only one that can really mean it, goes last.
                for q in (0..3).rev() {
                    let s = m >> (8 + 16 * q);
                    let k = s as u8 as usize;
                    if k < w && code(nib, k) == 15 {
                        row[k] = row[k] & 0x807f | ((s >> 8 & 0xff) as u16) << 7;
                    }
                }
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// The planes of `rows`; rows with more than three escapes are appended to `pool`.
    pub(crate) fn encode(self, rows: &[u16], pool: &mut Vec<u16>) -> Vec<u16> {
        let (_, w) = self.sub();
        let n = rows.len() / w;
        // u16 values, so that the bytes can be copied to a bf16 buffer.
        let mut out = vec![0u16; n * (w * 3 / 2 + 8) / 2];
        let (sm, rest) = bytemuck::cast_slice_mut::<u16, u8>(&mut out).split_at_mut(n * w);
        let (nib, meta) = rest.split_at_mut(n * w / 2);
        sm.par_chunks_mut(w * ROWS).zip(nib.par_chunks_mut(w / 2 * ROWS)).zip(meta.par_chunks_mut(8 * ROWS)).zip(rows.par_chunks(w * ROWS)).for_each(
            |(((sm, nib), meta), rows)| {
                for (((row, sm), nib), meta) in
                    rows.chunks_exact(w).zip(sm.chunks_exact_mut(w)).zip(nib.chunks_exact_mut(w / 2)).zip(meta.as_chunks_mut::<8>().0)
                {
                    meta.copy_from_slice(&encode_row(row, sm, nib).to_le_bytes());
                }
            },
        );
        for (row, meta) in rows.chunks_exact(w).zip(meta.as_chunks_mut::<8>().0) {
            if meta[7] >> 7 == 1 {
                *meta = raw_header(pool);
                pool.extend_from_slice(row);
            }
        }
        out
    }

    /// Copy the overflow rows that the headers `meta` name from `pool` to the end of `to`, and
    /// point the headers at the copies. Returns whether there were any.
    pub(crate) fn remap(self, meta: &mut [u8], pool: &[u16], to: &mut Vec<u16>) -> Result<bool> {
        let (_, w) = self.sub();
        let mut any = false;
        for m in meta.as_chunks_mut::<8>().0.iter_mut().filter(|m| m[7] >> 7 == 1) {
            let at = (u64::from_le_bytes(*m) >> 8 & 0xffff_ffff) as usize * UNIT;
            ensure!(at + w <= pool.len(), "KVZ row outside the overflow pool");
            *m = raw_header(to);
            to.extend_from_slice(&pool[at..at + w]);
            any = true;
        }
        Ok(any)
    }
}

/// The header of a row about to be appended to `pool`.
fn raw_header(pool: &[u16]) -> [u8; 8] {
    (1u64 << 63 | ((pool.len() / UNIT) as u64) << 8).to_le_bytes()
}

/// Bit offset of value `k`'s exponent code in the 32-bit word of its eight: 16 (k & 1) + 4 (k >> 1).
#[inline(always)]
fn code(nib: &[u8], k: usize) -> u8 {
    let j = k & 7;
    nib[k / 8 * 4 + (j & 1) * 2 + (j >> 2)] >> (4 * (j >> 1 & 1)) & 15
}

/// Returns the header (bit 63: the row goes to the pool).
fn encode_row(row: &[u16], sm: &mut [u8], nib: &mut [u8]) -> u64 {
    let mut top = row.iter().map(|v| v >> 7 & 0xff).max().unwrap_or(0);
    let mut total = row.iter().filter(|&&v| top - (v >> 7 & 0xff) > 14).count();
    if total > 3 {
        let mut cur = top;
        for _ in 0..3 {
            if cur == 0 {
                break;
            }
            let cand = row.iter().map(|v| v >> 7 & 0xff).filter(|&e| e < cur).max().unwrap_or(0);
            let above = row.iter().filter(|&&v| (v >> 7 & 0xff) > cand).count();
            let tot = row
                .iter()
                .filter(|&&v| {
                    let e = v >> 7 & 0xff;
                    e > cand || cand - e > 14
                })
                .count();
            if tot <= 3 {
                top = cand;
                total = tot;
                break;
            }
            if above >= 3 {
                break;
            }
            cur = cand;
        }
    }
    if total > 3 {
        return 1 << 63;
    }
    let (mut meta, mut escapes) = (top as u64, 0);
    for (k, &v) in row.iter().enumerate() {
        let e = v >> 7 & 0xff;
        let c = if e > top || top - e > 14 {
            meta |= (k as u64 | (e as u64) << 8) << (8 + 16 * escapes);
            escapes += 1;
            15
        } else {
            top - e
        };
        sm[k] = ((v & 0x7f) << 1 | v >> 15) as u8;
        let j = k & 7;
        nib[k / 8 * 4 + (j & 1) * 2 + (j >> 2)] |= (c as u8) << (4 * (j >> 1 & 1));
    }
    meta
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let mut x = 88172645463325252u64;
        let mut bits = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for hd in [64, 96, 128, 256, 512] {
            let l = Layout { heads: 3, ctx: 100, hd };
            // Rows with 0 to 5 far exponents, one of them at position 0, and random bits.
            let rows: Vec<u16> = (0..70 * hd)
                .map(|i| {
                    let (r, k) = (i / hd, i % hd);
                    let e = if r % 7 == 6 {
                        bits() as u16 & 0xff
                    } else if k % (hd / 8) == 0 && k / (hd / 8) < r % 7 {
                        3
                    } else {
                        110 + bits() as u16 % 15
                    };
                    (bits() as u16 & 0x807f) | e << 7
                })
                .collect();
            let mut pool = vec![7u16; UNIT * 2];
            let planes = l.encode(&rows, &mut pool);
            assert!(pool.len() > UNIT * 2 && pool.len() < rows.len());
            assert_eq!(planes.len() * 2, l.ranges(1, 70).iter().map(|r| r.1).sum::<usize>());
            assert!(l.decode(bytemuck::cast_slice(&planes), &pool).unwrap() == rows, "hd {hd}");
            assert!(l.decode(bytemuck::cast_slice(&planes), &pool[..UNIT * 2]).is_err());
            // Moved to another pool: the same rows, and none that no header names.
            let (mut moved, mut to) = (planes.clone(), vec![9u16; UNIT * 5]);
            let headers = moved.len() - l.ranges(0, 70)[2].1 / 2;
            assert!(l.remap(bytemuck::cast_slice_mut(&mut moved[headers..]), &pool, &mut to).unwrap());
            assert_eq!(to.len() - UNIT * 5, pool.len() - UNIT * 2);
            assert!(l.decode(bytemuck::cast_slice(&moved), &to).unwrap() == rows, "hd {hd}, moved");
        }
    }

    #[test]
    fn ranges_tile_the_cache() {
        for hd in [64, 512] {
            let l = Layout { heads: 2, ctx: 10, hd };
            let mut r: Vec<_> = (0..2).flat_map(|h| l.ranges(h, 10)).collect();
            r.sort();
            let end = r.iter().fold(0, |at, &(o, n)| {
                assert_eq!(o, at);
                o + n
            });
            let (sub, w) = l.sub();
            assert_eq!(end, 20 * sub * (w * 3 / 2 + 8));
        }
    }

    #[test]
    fn high_outliers_avoid_overflow() {
        let hd = 64;
        let l = Layout { heads: 1, ctx: 16, hd };
        let mut rows = Vec::new();
        // 1, 2, and 3 high-exponent outliers above a normal [110..124] row.
        for n_hi in 1..=3 {
            let mut row: Vec<u16> = (0..hd).map(|k| ((k * 3) as u16 & 0x807f) | ((110 + (k % 15)) as u16) << 7).collect();
            for j in 0..n_hi {
                row[j * 7] = (row[j * 7] & 0x807f) | ((140 + j * 5) as u16) << 7;
            }
            rows.extend(row);
        }
        let mut pool = Vec::new();
        let planes = l.encode(&rows, &mut pool);
        assert!(pool.is_empty(), "1..3 high outliers should not overflow pool, got {} u16s", pool.len());
        assert_eq!(l.decode(bytemuck::cast_slice(&planes), &pool).unwrap(), rows);

        // 4 high outliers still overflow and round-trip bit-exactly.
        let mut row4: Vec<u16> = (0..hd).map(|k| ((k * 5) as u16 & 0x807f) | ((110 + (k % 15)) as u16) << 7).collect();
        for j in 0..4 {
            row4[j * 7] = (row4[j * 7] & 0x807f) | ((140 + j * 5) as u16) << 7;
        }
        let mut pool4 = Vec::new();
        let planes4 = l.encode(&row4, &mut pool4);
        assert_eq!(pool4.len(), hd);
        assert_eq!(l.decode(bytemuck::cast_slice(&planes4), &pool4).unwrap(), row4);
    }

    #[test]
    fn ranges_slice_splits_ctx() {
        let l = Layout { heads: 2, ctx: 10, hd: 128 };
        for h in 0..2 {
            let full = l.ranges(h, 10);
            let a = l.ranges_slice(h, 0..4);
            let b = l.ranges_slice(h, 4..10);
            for p in 0..3 {
                assert_eq!(a[p].0, full[p].0);
                assert_eq!(a[p].0 + a[p].1, b[p].0);
                assert_eq!(a[p].1 + b[p].1, full[p].1);
            }
        }
    }
}
