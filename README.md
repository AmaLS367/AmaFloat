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

Qwen3.5-0.8B decode, batch 1, BF16, RTX 3050 Laptop 4 GB (~172 GB/s measured peak):

| Engine | tok/s | ms/token | of memory roofline |
|---|---|---|---|
| candle reference | 58.6 | 17.1 | 51 % |
| per-op CUDA kernels + CUDA graph | 94 | 10.6 | 82 % |
| persistent megakernel (`amafloat-run` default) | ~102.5 | ~9.75 | 90 % |

Roofline: 1.505 GB of weights read per token / 172 GB/s = 8.75 ms. DeltaNet states add
~36 MB of f32 reads and writes per token (8.96 ms, of which the megakernel reaches 92 %). WikiText-2 perplexity
(2048 tokens): 9.52 megakernel, 9.52 per-op, 9.48 candle. `.amaf` and `.safetensors` load the
same weights, so speed and outputs are identical.

## Roadmap

- [x] (a) codec: `.safetensors` <-> `.amaf`, CPU reference
- [x] Qwen3.5 inference baseline in Rust
- [x] fast BF16 baseline: hand-written CUDA, persistent megakernel (88 % of roofline)
- [ ] (b) weights stay compressed in VRAM, decoded inside the matvec kernel
- [ ] other savings beyond per-weight entropy (correlations across weights)

## Layout

- `crates/amafloat-core`: codec, `.amaf` container, safetensors reader, entropy stats
- `crates/amafloat-cli`: `amafloat analyze | compress | decompress | verify`
- `crates/amafloat-engine`: Qwen3.5 (Gated DeltaNet + gated attention)
  - `qwen35.rs`: candle reference implementation
  - `fast.rs` + `kernels/mega.cu`: decode runtime, one cooperative kernel per token: op table,
    grid barriers, next-op weight prefetch before each barrier
  - `kernels/decode.cu`: the same step as separate kernels in a CUDA graph (`--no-mega`)
  - `amafloat-run` (`--profile`, `--ppl`, `--ref-logits`), `gemv-bench`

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
