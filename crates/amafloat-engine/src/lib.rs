//! AmaFloat inference engine: pure-Rust model code. `qwen35` is the candle
//! reference implementation; `fast` is the hand-written CUDA decode runtime.

#[cfg(feature = "cuda")]
pub mod fast;
pub mod loader;
pub mod qwen35;
