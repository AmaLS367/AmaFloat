//! Model state saved to host memory: the fast engine's KV cache and recurrent state, or
//! the mock engine's tokens. Not tied to CUDA, so the server builds without it.

/// A model state in host memory (`FastModel::save`, `VkModel::save`).
#[cfg_attr(not(any(feature = "cuda", feature = "vulkan")), allow(dead_code))]
pub struct Snapshot {
    pub(crate) pos: usize,
    pub(crate) kv: Vec<Vec<u16>>,
    pub(crate) state: Vec<Vec<f32>>,
    /// The mock engine's whole state.
    pub(crate) tokens: Vec<u32>,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.kv.iter().map(|v| v.len() * 2).sum::<usize>() + self.state.iter().map(|v| v.len() * 4).sum::<usize>() + self.tokens.len() * 4
    }

    pub(crate) fn of_tokens(tokens: Vec<u32>) -> Self {
        Snapshot { pos: tokens.len(), kv: Vec::new(), state: Vec::new(), tokens }
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}
