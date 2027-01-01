//! AmaFloat kernels on Vulkan and Metal: Huffman-coded BF16 / 8-bit GEMV,
//! dequantization to BF16 and row gather (embedding lookup), decoded in
//! registers like the CUDA kernels (layout: [`amafloat_core::hgemv`], `rows = 4`).
//!
//! Both backends sum in the CUDA kernels' order (per-lane FMA chain, then the
//! xor butterfly 16..1 over 32 lanes); outputs match [`reference`] bit for bit.

pub mod reference;

#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;

#[cfg(all(feature = "metal-emu", not(target_vendor = "apple")))]
pub mod emu;

#[cfg(any(feature = "vulkan", feature = "metal-emu", all(feature = "metal", target_vendor = "apple")))]
pub mod device;

#[cfg(feature = "opengl")]
pub mod gl;

/// Threads per workgroup / threadgroup.
pub const NT: u32 = 256;
/// Warps (32-lane clusters) per workgroup.
pub const WPB: u32 = NT / 32;
/// Rows per group the kernels are built for.
pub const ROWS: usize = 4;
/// x is staged as f32 up to this many bytes, as bf16 above (same rule as mistral.rs).
pub const XS_F32_MAX_BYTES: usize = 24 * 1024;

/// Whether a GEMV with this `k` stages x as bf16.
pub fn half_xs(k: usize) -> bool {
    k * 4 > XS_F32_MAX_BYTES
}

/// Output of the 8-bit GEMV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum OutMode {
    Bf16 = 0,
    /// `y += W x` into bf16 `y`.
    ResidualBf16 = 1,
    F32 = 2,
}

/// Slices for a matrix: a multiple of the warp count, about `gps` row groups each
/// (the CUDA benches' rule).
pub fn suggest_slices(n: usize, warps: usize, gps: usize) -> usize {
    let groups = n / ROWS;
    let warps = warps.max(1);
    (warps * ((groups as f64 / (warps * gps) as f64).round().max(1.0) as usize)).min(groups).max(1)
}

/// Shapes the kernels accept: `n % 4 == 0`, `k % 256 == 0`.
pub fn check_shape(n: usize, k: usize) -> anyhow::Result<()> {
    anyhow::ensure!(n.is_multiple_of(ROWS) && n > 0, "n = {n} must be a positive multiple of {ROWS}");
    anyhow::ensure!(k.is_multiple_of(256) && k > 0, "k = {k} must be a positive multiple of 256");
    Ok(())
}
