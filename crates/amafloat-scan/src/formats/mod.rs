//! Native storage descriptions shared by readers and analysis.

pub(crate) mod ggml;

pub struct TensorRef {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub stored_bytes: u64,
}
