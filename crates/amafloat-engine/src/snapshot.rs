//! Model state saved to host memory: the fast engine's KV cache and recurrent state, or
//! the mock engine's tokens. Not tied to CUDA, so the server builds without it.

use std::borrow::Cow;

use amafloat_core::statez::{Reader, Rows, StateZ};
use anyhow::Result;

/// A model state in host memory (`FastModel::save`, `VkModel::save`), as it was on the GPU or
/// compressed without loss (`compress`).
#[cfg_attr(not(any(feature = "cuda", feature = "gpu", feature = "opengl")), allow(dead_code))]
pub struct Snapshot {
    pub(crate) pos: usize,
    /// Restored, the model can rewind to this position and those after it (`rewind_floor`).
    pub(crate) floor: usize,
    pub(crate) kv: Vec<KvRows>,
    pub(crate) state: Vec<StateBuf>,
    /// The mock engine's whole state; Qwen4: the last tokens, which its n-gram embedding reads.
    pub(crate) tokens: Vec<u32>,
    /// After `compress`: what `kv` and `state` held.
    packed: Option<Packed>,
}

/// KV cache rows of one head, `hd` values each: of the last positions before `pos` (all, but in a
/// ring).
pub(crate) struct KvRows {
    pub(crate) hd: usize,
    pub(crate) data: Vec<u16>,
}

struct Packed {
    z: StateZ,
    /// KV buffers: the first bf16 buffers of `z`.
    kv: usize,
    /// Where each state is in `z`: a bf16 buffer or an f32 one.
    state: Vec<Place>,
    raw: usize,
}

#[derive(Clone, Copy)]
enum Place {
    Bf16(usize),
    F32(usize),
}

impl Snapshot {
    #[cfg_attr(not(any(feature = "cuda", feature = "gpu", feature = "opengl")), allow(dead_code))]
    pub(crate) fn new(pos: usize, kv: Vec<KvRows>, state: Vec<StateBuf>) -> Self {
        Snapshot { pos, floor: 0, kv, state, tokens: Vec::new(), packed: None }
    }

    /// The first position a model with this state can rewind to (0: any), if it can rewind.
    pub fn rewind_floor(&self) -> usize {
        self.floor
    }

    /// Host memory it takes.
    pub fn bytes(&self) -> usize {
        self.plain_bytes() + self.packed.as_ref().map_or(0, |p| p.z.bytes())
    }

    /// `bytes` without `compress`.
    pub fn raw_bytes(&self) -> usize {
        self.plain_bytes() + self.packed.as_ref().map_or(0, |p| p.raw)
    }

    fn plain_bytes(&self) -> usize {
        self.kv.iter().map(|v| v.data.len() * 2).sum::<usize>() + self.state.iter().map(StateBuf::bytes).sum::<usize>() + self.tokens.len() * 4
    }

    /// `compressed` in place, if that makes it smaller.
    pub fn compress(&mut self) {
        if let Some(z) = self.compressed() {
            *self = z;
        }
    }

    /// The same state with its KV rows and recurrent states compressed, bit-exactly
    /// (`--cachez`). None: no smaller, or compressed already.
    pub fn compressed(&self) -> Option<Self> {
        if self.packed.is_some() || (self.kv.is_empty() && self.state.is_empty()) {
            return None;
        }
        let raw = self.plain_bytes() - self.tokens.len() * 4;
        let mut rows: Vec<Rows> = self.kv.iter().map(|k| Rows { data: &k.data, rows: k.data.len() / k.hd, channels: k.hd }).collect();
        let (mut full, mut state) = (Vec::new(), Vec::new());
        for s in &self.state {
            match s {
                // Conv rings: a few slots per channel, no long rows to learn a channel from.
                StateBuf::Bf16(v) => {
                    state.push(Place::Bf16(rows.len()));
                    let channels = if v.len().is_multiple_of(4) { 4 } else { 1 };
                    rows.push(Rows { data: v, rows: v.len() / channels, channels });
                }
                StateBuf::F32(v) => {
                    state.push(Place::F32(full.len()));
                    full.push(&v[..]);
                }
            }
        }
        let z = StateZ::compress(&rows, &full);
        if z.bytes() >= raw {
            return None; // a tiny state: smaller than the tables
        }
        let packed = Some(Packed { z, kv: self.kv.len(), state, raw });
        Some(Snapshot { pos: self.pos, floor: self.floor, kv: Vec::new(), state: Vec::new(), tokens: self.tokens.clone(), packed })
    }

    /// Reads the buffers, compressed or not.
    #[cfg_attr(not(any(feature = "cuda", feature = "gpu", feature = "opengl")), allow(dead_code))]
    pub(crate) fn reader(&self) -> SnapReader<'_> {
        SnapReader { s: self, z: self.packed.as_ref().map(|p| (p, p.z.reader())) }
    }

    /// The uncompressed bytes of the state, one buffer after the other (for tests).
    #[doc(hidden)]
    pub fn for_each_buffer(&self, mut f: impl FnMut(&[u8])) -> Result<()> {
        let r = self.reader();
        let (kv, state) = r.len();
        (0..kv).try_for_each(|i| r.kv(i).map(|b| f(bytemuck::cast_slice(&b))))?;
        (0..state).try_for_each(|i| r.state(i).map(|b| f(bytemuck::cast_slice(&b))))?;
        f(bytemuck::cast_slice(&self.tokens));
        Ok(())
    }

    /// A state of one KV buffer with `pos` rows, each channel around a value of its own (for tests).
    #[doc(hidden)]
    pub fn synthetic(pos: usize) -> Self {
        let hd = 64;
        let data = (0..2 * pos * hd).map(|i| 0x3e00 + (i % hd) as u16 * 8 + ((i as u32).wrapping_mul(2654435761) >> 26) as u16).collect();
        Snapshot { pos, floor: 0, kv: vec![KvRows { hd, data }], state: Vec::new(), tokens: Vec::new(), packed: None }
    }

    pub(crate) fn of_tokens(tokens: Vec<u32>) -> Self {
        Snapshot { pos: tokens.len(), floor: 0, kv: Vec::new(), state: Vec::new(), tokens, packed: None }
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

pub(crate) struct SnapReader<'a> {
    s: &'a Snapshot,
    z: Option<(&'a Packed, Reader<'a>)>,
}

#[allow(dead_code)] // each engine uses a part
impl<'a> SnapReader<'a> {
    pub(crate) fn pos(&self) -> usize {
        self.s.pos
    }

    /// The number of KV buffers and of states.
    pub(crate) fn len(&self) -> (usize, usize) {
        self.z.as_ref().map_or((self.s.kv.len(), self.s.state.len()), |(p, _)| (p.kv, p.state.len()))
    }

    pub(crate) fn kv(&self, i: usize) -> Result<Cow<'a, [u16]>> {
        Ok(match &self.z {
            Some((_, r)) => r.kv(i)?.into(),
            None => self.s.kv[i].data.as_slice().into(),
        })
    }

    /// State `i`, saved as `StateBuf::Bf16`.
    pub(crate) fn state_bf16(&self, i: usize) -> Result<Vec<u16>> {
        Ok(self.state(i)?.iter().map(|x| (x.to_bits() >> 16) as u16).collect())
    }

    pub(crate) fn tokens(&self) -> &'a [u32] {
        &self.s.tokens
    }

    pub(crate) fn state(&self, i: usize) -> Result<Cow<'a, [f32]>> {
        Ok(match &self.z {
            Some((p, r)) => match p.state[i] {
                Place::Bf16(k) => widen(&r.kv(k)?).into(),
                Place::F32(k) => r.state(k)?.into(),
            },
            None => self.s.state[i].unpack(),
        })
    }
}

/// bf16 values as f32.
fn widen(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect()
}

/// What a buffer of Qwen4's state holds.
#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Q4Part {
    /// A K or V cache.
    Kv,
    /// Compressed indexer keys: a bf16 row per complete group of positions.
    Index,
    /// Raw indexer keys of the last positions (bf16).
    Tail,
    /// DeltaNet state, conv ring (f32).
    Full,
}

/// A recurrent-state buffer. Buffers whose values are all bfloat16 (conv rings hold bf16
/// inputs widened to f32) keep only the high halves: half the memory, bit-exact.
#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
pub(crate) enum StateBuf {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
}

#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
impl StateBuf {
    pub(crate) fn pack(v: Vec<f32>) -> Self {
        if v.iter().all(|x| x.to_bits() & 0xFFFF == 0) { StateBuf::Bf16(v.iter().map(|x| (x.to_bits() >> 16) as u16).collect()) } else { StateBuf::F32(v) }
    }

    pub(crate) fn unpack(&self) -> Cow<'_, [f32]> {
        match self {
            StateBuf::F32(v) => v.as_slice().into(),
            StateBuf::Bf16(v) => widen(v).into(),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            StateBuf::F32(v) => v.len() * 4,
            StateBuf::Bf16(v) => v.len() * 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_buf_round_trip() {
        let bf = vec![0.0f32, -1.5, 0.59375, f32::from_bits(0x3F81_0000)];
        let p = StateBuf::pack(bf.clone());
        assert!(matches!(p, StateBuf::Bf16(_)));
        assert_eq!(p.unpack().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), bf.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        let full = vec![0.5f32, 1.0e-7];
        let p = StateBuf::pack(full.clone());
        assert!(matches!(p, StateBuf::F32(_)));
        assert_eq!(&*p.unpack(), &full[..]);
    }

    #[test]
    fn compressed_round_trip() {
        let kv = |h: u16| (0..2 * 9 * 64u32).map(|i| (i.wrapping_mul(2654435761) >> 18) as u16 ^ h).collect::<Vec<_>>();
        let ring: Vec<f32> = (0..240).map(|i| f32::from_bits((0x3f80 + i * 7) << 16)).collect();
        let state: Vec<f32> = (0..128 * 128 * 2).map(|i| (i as f32 * 0.37).sin() * 1e-3).collect();
        let new = || {
            Snapshot::new(
                9,
                vec![KvRows { hd: 64, data: kv(0) }, KvRows { hd: 64, data: kv(5) }],
                vec![StateBuf::pack(ring.clone()), StateBuf::pack(state.clone())],
            )
        };
        let (plain, mut z) = (new(), new());
        z.compress();
        z.compress(); // again: nothing to do
        assert!(z.kv.is_empty() && z.raw_bytes() == plain.bytes() && z.bytes() != plain.bytes());
        for s in [&plain, &z] {
            let r = s.reader();
            assert_eq!((r.pos(), r.len()), (9, (2, 2)));
            assert!(*r.kv(0).unwrap() == kv(0) && *r.kv(1).unwrap() == kv(5));
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert!(bits(&r.state(0).unwrap()) == bits(&ring) && bits(&r.state(1).unwrap()) == bits(&state));
        }
        let mut t = Snapshot::of_tokens(vec![1, 2]);
        t.compress();
        assert_eq!((t.tokens(), t.bytes()), (&[1, 2][..], 8));
        let mut tiny = Snapshot::new(1, vec![KvRows { hd: 64, data: kv(0)[..64].to_vec() }], Vec::new());
        tiny.compress();
        assert_eq!((tiny.bytes(), tiny.kv.len()), (128, 1), "kept as it is");
    }

    #[test]
    fn compressed_ring_round_trip() {
        let (pos, floor, hd, retained) = (512, 319, 128, 256);
        // A full-context head and a wrapped sliding-window head retaining only its last rows.
        let kv =
            |rows: usize, base: u16| (0..rows * hd).map(|i| base + (i % hd % 16) as u16 * 128 + ((i / hd * 17 + i % hd * 7) % 64) as u16).collect::<Vec<_>>();
        let mut plain = Snapshot::new(pos, vec![KvRows { hd, data: kv(pos, 0x3e80) }, KvRows { hd, data: kv(retained, 0xbe80) }], Vec::new());
        plain.floor = floor;
        let z = plain.compressed().expect("the fixture must exercise the packed path");
        assert!(z.bytes() < plain.bytes());
        assert_eq!(z.raw_bytes(), plain.bytes());
        assert_eq!(z.rewind_floor(), floor);
        let r = z.reader();
        assert_eq!((r.pos(), r.len()), (pos, (2, 0)));
        for (i, rows) in [pos, retained].into_iter().enumerate() {
            let data = r.kv(i).unwrap();
            assert_eq!(data.len(), rows * hd);
            assert!(data.as_ref() == plain.kv[i].data.as_slice(), "KV buffer {i} changed");
        }
    }
}
