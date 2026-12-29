//! AmaFloat core: lossless compression of LLM weights.
//!
//! Phase 1: CPU reference codec for BF16 tensors and the `.amaf` container.

#[cfg(target_endian = "big")]
compile_error!("amafloat assumes a little-endian target");

pub mod bits;
pub mod bitsplit;
pub mod blockcodec;
pub mod codec;
pub mod container;
pub mod cpu;
pub mod delta;
pub mod gridsplit;
pub mod hgemv;
pub mod hgemv2;
pub mod hgemv_cb;
pub mod huffman;
pub mod lohi;
pub mod model_config;
pub mod rowint;
pub mod safetensors;
pub mod shared_dict;
pub mod statez;
pub mod stats;
pub mod tilebook;
pub mod varbit;
