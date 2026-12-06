# AmaFloat

Lossless compression of LLM weights in pure Rust: same outputs, same speed, less memory.

Each number gets the bits it actually needs instead of a flat 16. Phase 1 entropy-codes the
BF16 exponent byte (length-limited canonical Huffman, independent 4096-weight blocks for parallel
decoding) and stores the mantissa byte raw.

## Status

| Model | BF16 | `.amaf` | Ratio | Round trip |
|---|---|---|---|---|
| Qwen3.5-0.8B | 1.747 GB | 1.177 GB | 67.4 % | bit-identical (sha256) |
| LFM3-1.7B | 3.458 GB | 2.325 GB | 67.2 % | bit-identical |

Qwen3.5-0.8B inference (own Rust implementation on candle, RTX 3050 Laptop 4 GB):
58.6 tok/s from `.amaf`, same as from `.safetensors`, logits bit-identical.

## Roadmap

- [x] (a) codec: `.safetensors` <-> `.amaf`, CPU reference
- [x] Qwen3.5 inference baseline in Rust
- [ ] faster BF16 baseline (fused DeltaNet kernel, CUDA graphs)
- [ ] (b) weights stay compressed in VRAM, decoded inside the matvec kernel
- [ ] other savings beyond per-weight entropy (correlations across weights)

## Layout

- `crates/amafloat-core`: codec, `.amaf` container, safetensors reader, entropy stats
- `crates/amafloat-cli`: `amafloat analyze | compress | decompress | verify`
- `crates/amafloat-engine`: Qwen3.5 (Gated DeltaNet + gated attention) on candle, `amafloat-run`

## Usage

```bash
cargo build --release                      # needs the CUDA toolkit in /opt/cuda (see .cargo/config.toml)
amafloat analyze models/qwen3.5-0.8B
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat-run --model models/qwen3.5-0.8B --weights model.amaf --chat --prompt "Hi"
```

## Prior art

DFloat11, [NWC](https://github.com/parda21/NWC), [nf12](https://github.com/dphnAI/nf12),
[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26).

License: Apache-2.0.
