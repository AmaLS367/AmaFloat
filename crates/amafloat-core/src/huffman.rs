//! Length-limited canonical Huffman codes over a byte alphabet.

use anyhow::{Result, bail};

/// Longest code. Decoding uses a single `1 << MAX_LEN` lookup table (8 KiB of `u16`).
pub const MAX_LEN: u32 = 12;

/// Optimal code lengths with every length `<= max_len` (package-merge).
/// Symbols with zero frequency get length 0.
pub fn code_lengths(freq: &[u64; 256], max_len: u32) -> [u8; 256] {
    let mut lengths = [0u8; 256];
    let mut syms: Vec<(u64, usize)> =
        freq.iter().enumerate().filter(|(_, f)| **f > 0).map(|(s, f)| (*f, s)).collect();
    match syms.len() {
        0 => return lengths,
        1 => {
            lengths[syms[0].1] = 1;
            return lengths;
        }
        _ => {}
    }
    assert!((8..=32).contains(&max_len), "max_len must fit 256 symbols");
    syms.sort();
    let n = syms.len();

    // An item is (weight, leaf indices it contains, with repetition).
    let leaves: Vec<(u64, Vec<u16>)> =
        syms.iter().enumerate().map(|(i, &(w, _))| (w, vec![i as u16])).collect();
    let mut cur = leaves.clone();
    for _ in 1..max_len {
        let packages = cur.as_chunks::<2>().0.iter().map(|p| {
            let mut v = Vec::with_capacity(p[0].1.len() + p[1].1.len());
            v.extend_from_slice(&p[0].1);
            v.extend_from_slice(&p[1].1);
            (p[0].0 + p[1].0, v)
        });
        let mut merged: Vec<(u64, Vec<u16>)> = leaves.iter().cloned().chain(packages).collect();
        merged.sort_by_key(|it| it.0); // stable: leaves win ties
        cur = merged;
    }
    let mut counts = vec![0u8; n];
    for item in &cur[..2 * n - 2] {
        for &i in &item.1 {
            counts[i as usize] += 1;
        }
    }
    for (i, &(_, s)) in syms.iter().enumerate() {
        lengths[s] = counts[i];
    }
    lengths
}

/// Canonical code built from lengths, plus its decode table.
pub struct Codebook {
    pub lengths: [u8; 256],
    pub codes: [u16; 256],
    /// Indexed by the next `MAX_LEN` bits: `symbol | len << 8`; `len == 0` is invalid.
    pub lut: Vec<u16>,
}

impl Codebook {
    pub fn from_lengths(lengths: &[u8; 256]) -> Result<Self> {
        let mut kraft: u64 = 0;
        for &l in lengths {
            if l as u32 > MAX_LEN {
                bail!("code length {l} exceeds {MAX_LEN}");
            }
            if l > 0 {
                kraft += 1 << (MAX_LEN - l as u32);
            }
        }
        if kraft > 1 << MAX_LEN {
            bail!("code lengths violate the Kraft inequality");
        }

        let mut order: Vec<usize> = (0..256).filter(|&s| lengths[s] > 0).collect();
        order.sort_by_key(|&s| (lengths[s], s));
        let mut codes = [0u16; 256];
        let mut lut = vec![0u16; 1 << MAX_LEN];
        let mut code: u32 = 0;
        let mut prev = 0u32;
        for &s in &order {
            let l = lengths[s] as u32;
            code <<= l - prev;
            prev = l;
            codes[s] = code as u16;
            let lo = (code << (MAX_LEN - l)) as usize;
            let hi = ((code + 1) << (MAX_LEN - l)) as usize;
            lut[lo..hi].fill(s as u16 | (l as u16) << 8);
            code += 1;
        }
        Ok(Self { lengths: *lengths, codes, lut })
    }

    /// Total coded bits for symbols with the given frequencies.
    pub fn cost(&self, freq: &[u64; 256]) -> u64 {
        freq.iter().zip(&self.lengths).map(|(&f, &l)| f * l as u64).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kraft(l: &[u8; 256]) -> f64 {
        l.iter().filter(|&&x| x > 0).map(|&x| 0.5f64.powi(x as i32)).sum()
    }

    #[test]
    fn limited_and_complete() {
        // Fibonacci frequencies force a deep unbounded tree.
        let mut f = [0u64; 256];
        let (mut a, mut b) = (1u64, 1u64);
        for s in 0..40 {
            f[s] = a;
            (a, b) = (b, a + b);
        }
        let l = code_lengths(&f, MAX_LEN);
        assert!(l.iter().all(|&x| x as u32 <= MAX_LEN));
        assert!((kraft(&l) - 1.0).abs() < 1e-12);
        assert!(l[39] <= l[0]);
        Codebook::from_lengths(&l).unwrap();
    }

    #[test]
    fn matches_plain_huffman_when_unconstrained() {
        let mut f = [0u64; 256];
        f[..5].copy_from_slice(&[1, 1, 2, 4, 8]);
        let l = code_lengths(&f, MAX_LEN);
        assert_eq!(&l[..5], &[4, 4, 3, 2, 1]);
        let cb = Codebook::from_lengths(&l).unwrap();
        assert_eq!(cb.cost(&f), 4 + 4 + 6 + 8 + 8);
    }

    #[test]
    fn single_symbol() {
        let mut f = [0u64; 256];
        f[77] = 1000;
        let l = code_lengths(&f, MAX_LEN);
        assert_eq!(l[77], 1);
        assert_eq!(l.iter().map(|&x| x as u32).sum::<u32>(), 1);
    }
}
