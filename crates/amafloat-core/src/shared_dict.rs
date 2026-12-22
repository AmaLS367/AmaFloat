//! Shared value dictionary for a group of F32 tensors: each distinct bit pattern is kept
//! once, every weight becomes a fixed-width index (cheap to decode on a GPU).

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};

/// Largest dictionary tried: 16 MiB in VRAM, and it bounds the RAM spent building it.
const MAX_DICT: usize = 1 << 22;

pub struct PackedTensor {
    pub n: usize,
    /// Indices packed LSB-first; every tensor starts on a new word.
    pub words: Vec<u32>,
}

pub struct SharedDict {
    /// Distinct F32 bit patterns, ascending.
    pub dict: Vec<u32>,
    pub bit_width: u8,
    pub tensors: Vec<PackedTensor>,
}

/// Bytes the encoded group takes in VRAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramCost {
    pub dict_bytes: u64,
    pub index_bytes: u64,
    pub offset_bytes: u64,
    /// Buffer the largest tensor is decoded into right before its layer runs.
    pub scratch_bytes: u64,
}

impl VramCost {
    pub fn total(&self) -> u64 {
        self.dict_bytes + self.index_bytes + self.offset_bytes + self.scratch_bytes
    }
}

fn values(t: &[u8]) -> impl Iterator<Item = u32> {
    t.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b))
}

/// `tensors`: little-endian F32 bytes. `None` when the encoding would not be smaller than them.
pub fn encode(tensors: &[&[u8]]) -> Result<Option<SharedDict>> {
    ensure!(tensors.iter().all(|t| t.len().is_multiple_of(4)), "shared_dict: F32 data length is not a multiple of 4");
    let total_n: usize = tensors.iter().map(|t| t.len() / 4).sum();
    // A dictionary over half the values cannot pay off: stop before it costs that much RAM.
    let max_uniques = (total_n / 2).min(MAX_DICT + 1);
    let mut index: HashMap<u32, u32> = HashMap::new();
    for t in tensors {
        for v in values(t) {
            index.insert(v, 0);
            if index.len() >= max_uniques {
                return Ok(None);
            }
        }
    }
    if index.is_empty() {
        return Ok(None);
    }
    let mut dict: Vec<u32> = index.keys().copied().collect();
    dict.sort_unstable();
    for (i, v) in dict.iter().enumerate() {
        index.insert(*v, i as u32);
    }
    let bit_width = (usize::BITS - (dict.len() - 1).leading_zeros()).max(1) as u8;

    let packed = tensors
        .iter()
        .map(|t| {
            let n = t.len() / 4;
            let mut words = vec![0u32; (n * bit_width as usize).div_ceil(32)];
            for (i, v) in values(t).enumerate() {
                let bit = i * bit_width as usize;
                let x = u64::from(index[&v]) << (bit % 32);
                words[bit / 32] |= x as u32;
                if x >> 32 != 0 {
                    words[bit / 32 + 1] |= (x >> 32) as u32;
                }
            }
            PackedTensor { n, words }
        })
        .collect();

    let d = SharedDict { dict, bit_width, tensors: packed };
    Ok((d.cost().total() < total_n as u64 * 4).then_some(d))
}

impl SharedDict {
    /// The original bytes of tensor `i`.
    pub fn decode(&self, i: usize) -> Result<Vec<u8>> {
        let t = self.tensors.get(i).context("shared_dict: no such tensor")?;
        let w = self.bit_width as usize;
        ensure!((1..=32).contains(&w) && t.words.len() == (t.n * w).div_ceil(32), "shared_dict: bad index stream");
        let mask = u64::MAX >> (64 - w);
        let mut out = Vec::with_capacity(t.n * 4);
        for k in 0..t.n {
            let bit = k * w;
            let hi = t.words.get(bit / 32 + 1).copied().unwrap_or(0);
            let x = (u64::from(t.words[bit / 32]) | u64::from(hi) << 32) >> (bit % 32);
            let v = self.dict.get((x & mask) as usize).context("shared_dict: index out of range")?;
            out.extend(v.to_le_bytes());
        }
        Ok(out)
    }

    pub fn cost(&self) -> VramCost {
        VramCost {
            dict_bytes: self.dict.len() as u64 * 4,
            index_bytes: self.tensors.iter().map(|t| t.words.len() as u64 * 4).sum(),
            offset_bytes: self.tensors.len() as u64 * 4,
            scratch_bytes: self.tensors.iter().map(|t| t.n as u64 * 4).max().unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(v: impl IntoIterator<Item = u32>) -> Vec<u8> {
        v.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn roundtrip_keeps_bits() {
        let pats = [1.0f32.to_bits(), (-0.0f32).to_bits(), 0, 0x7fc0_1234];
        let a = bytes((0..4000).map(|i| pats[i % 4]));
        let b = bytes((0..4000).map(|i| pats[(i / 3) % 4]));
        let d = encode(&[&a, &b]).unwrap().unwrap();
        assert_eq!(d.decode(0).unwrap(), a);
        assert_eq!(d.decode(1).unwrap(), b);
        assert!(d.decode(2).is_err());
    }

    #[test]
    fn cost_of_known_shape() {
        let t: Vec<Vec<u8>> = (0..64u32).map(|l| bytes((0..5120).map(|i| 0x3f00_0000 + (l * 5120 + i) % 3401))).collect();
        let refs: Vec<&[u8]> = t.iter().map(Vec::as_slice).collect();
        let d = encode(&refs).unwrap().unwrap();
        let c = d.cost();
        assert_eq!((c.dict_bytes, c.index_bytes, c.offset_bytes, c.scratch_bytes), (13_604, 491_520, 256, 20_480));
        assert_eq!(c.total(), 525_860);
        assert_eq!(d.decode(63).unwrap(), t[63]);
    }

    #[test]
    fn unique_values_are_not_encoded() {
        let a = bytes(0..4096);
        assert!(encode(&[&a]).unwrap().is_none());
    }

    #[test]
    fn single_value_and_empty() {
        // Two tensors: one alone cannot pay for its own scratch buffer.
        let a = bytes([7u32; 100]);
        let d = encode(&[&a, &a]).unwrap().unwrap();
        assert_eq!(d.bit_width, 1);
        assert_eq!(d.decode(1).unwrap(), a);
        assert!(encode(&[&a]).unwrap().is_none());
        assert!(encode(&[]).unwrap().is_none());
        assert!(encode(&[&[0u8; 3][..]]).is_err());
    }

    #[test]
    fn oversized_dictionary_is_refused() {
        // Would pay off on paper, but the dictionary (and the RAM to build it) is too big.
        let a = bytes(0..(1 << 22) + 1);
        assert!(encode(&[&a[..]; 8]).unwrap().is_none());
    }
}
