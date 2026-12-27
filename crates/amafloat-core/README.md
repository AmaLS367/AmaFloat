# amafloat-core

Lossless compression of BF16 LLM weights, in pure Rust. This is the codec behind
[AmaFloat](https://github.com/AmaLS367/AmaFloat).

A BF16 weight's exponent carries little information, so AmaFloat Huffman-codes the high byte (the sign
and the top 7 exponent bits) and keeps the low byte (the last exponent bit and the mantissa) as it is. Weights take about two thirds of their BF16 size and decode back to
the original bits exactly.

## What's in the crate

- `codec`, `varbit`, `rowint`, `container`, `safetensors`: compress safetensors into the `.amaf`
  container (arbitrary 1–64 bit widths, hidden-quantization grid codes & `f32_wide`, CRC-32 per
  tensor and manifest; written as v3 unless a newer encoding is needed, up to v6) and restore them bit for bit.
- `hgemv`, `hgemv2`: the GPU weight layouts (single-stream v1 and paired-stream v2). Rows are
  grouped and split into slices that decode independently, so a GEMV kernel can decode weights
  while it reads them.
- `cpu`: a CPU decoder over the same layout: GEMV, full dequantization and single-row decode
  (for embedding lookups).

```rust
use amafloat_core::{cpu, hgemv};

// `w`: a row-major [n, k] BF16 matrix as u16 bits, k % 256 == 0, n % 4 == 0.
let layout = hgemv::encode(&w, n, k, 4, cpu::default_slices(n, 4, threads), 8)?;
assert_eq!(cpu::dequant(&layout), w); // lossless
cpu::gemv(&layout, &x, &mut y);       // y = W x, decoding on the fly
```

The CUDA, Vulkan and Metal kernels that read this layout live in the main repository. The layout is
also used by the [`--isq amaf`](https://github.com/EricLBuehler/mistral.rs/issues/2594)
integration in mistral.rs.

## License

Apache-2.0
