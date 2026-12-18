//! Model state saved to host memory: the fast engine's KV cache and recurrent state, or
//! the mock engine's tokens. Not tied to CUDA, so the server builds without it.

/// A model state in host memory (`FastModel::save`, `VkModel::save`).
#[cfg_attr(not(any(feature = "cuda", feature = "gpu")), allow(dead_code))]
pub struct Snapshot {
    pub(crate) pos: usize,
    pub(crate) kv: Vec<Vec<u16>>,
    pub(crate) state: Vec<StateBuf>,
    /// The mock engine's whole state.
    pub(crate) tokens: Vec<u32>,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.kv.iter().map(|v| v.len() * 2).sum::<usize>() + self.state.iter().map(StateBuf::bytes).sum::<usize>() + self.tokens.len() * 4
    }

    pub(crate) fn of_tokens(tokens: Vec<u32>) -> Self {
        Snapshot { pos: tokens.len(), kv: Vec::new(), state: Vec::new(), tokens }
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }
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

    pub(crate) fn unpack(&self) -> std::borrow::Cow<'_, [f32]> {
        match self {
            StateBuf::F32(v) => v.as_slice().into(),
            StateBuf::Bf16(v) => v.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect::<Vec<_>>().into(),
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
    use super::StateBuf;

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
}
