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
| megakernel, Huffman-coded weights in VRAM (`--hz`) | ~120 | ~8.3 | above the BF16 roofline |

Roofline: 1.505 GB of weights read per token / 172 GB/s = 8.75 ms. DeltaNet states add
~36 MB of f32 reads and writes per token (8.96 ms, of which the megakernel reaches 92 %). WikiText-2 perplexity
(2048 tokens): 9.52 megakernel, 9.52 `--hz`, 9.52 per-op, 9.48 candle. `.amaf` and `.safetensors` load the
same weights, so speed and outputs are identical.

`--hz` keeps every matvec weight (and the tied embedding / lm_head) Huffman-coded in VRAM and decodes
it in registers inside the megakernel's GEMVs. Outputs are bit-identical to BF16 (logits and 400-token
greedy text); VRAM 1638 -> 1222 MiB (matrices 1434 -> 1006 MiB), +17 % decode speed (interleaved A/B,
3 x 400 tokens: 102.7 vs 120.3 tok/s). Details:

- Layout (`amafloat-core` `hgemv.rs`), built at load time: canonical Huffman on the high byte (sign +
  exponent), codes <= 8 bits so a 256-entry LUT decodes one code per lookup; the low byte stays raw.
  Rows in groups of 4, groups in slices; per lane and row one bit stream, stored as word columns.
- Decode loop: each lane runs 4 independent bit streams (one per row) interleaved, with a 64-bit
  buffer refilled one word ahead; FMAs follow `dot8`'s order, hence bit-exact results.
- Slices come from the megakernel's atomic work queue; the first one per warp is warmed into L2
  before the barrier.
- Embedding row: random access through bit offsets of every 4th group (~3.8 MB).
- 128 registers, 2 blocks/SM, 0 spills. 3 blocks/SM (80 registers) measured slower on every op.
- Limit: the 3050 Laptop runs at its 40 W power cap; the decoder is ALU-bound, so `--hz` runs at
  ~1360 MHz vs ~1560 MHz for BF16. The loop takes ~15-17 instructions per weight (~8 is the floor).
- `gemv-bench hg`: the decoder alone vs BF16 per matrix; `--profile` with a `-DHZ_TRACE` build
  (`AMAF_MEGA_PTX`, `AMAF_TRACE=file`) gives per-block timelines.

## Roadmap

- [x] (a) codec: `.safetensors` <-> `.amaf`, CPU reference
- [x] Qwen3.5 inference baseline in Rust
- [x] fast BF16 baseline: hand-written CUDA, persistent megakernel (88 % of roofline)
- [x] (b) weights stay compressed in VRAM, decoded inside the matvec kernel (`--hz`)
- [ ] fewer instructions per decoded weight (the decoder is power-bound)
- [ ] other savings beyond per-weight entropy (correlations across weights)

## Layout

- `crates/amafloat-core`: codec, `.amaf` container, safetensors reader, entropy stats
- `crates/amafloat-cli`: `amafloat analyze | compress | decompress | verify`
- `crates/amafloat-engine`: Qwen3.5 (Gated DeltaNet + gated attention)
  - `qwen35.rs`: candle reference implementation
  - `fast.rs` + `kernels/mega.cu`: decode runtime, one cooperative kernel per token: op table,
    grid barriers, next-op weight prefetch before each barrier; built twice, BF16 and `-DHZ`
    (Huffman-coded weights)
  - `kernels/hgemv.cu`: standalone Huffman GEMV prototype for `gemv-bench`
  - `kernels/decode.cu`: the same step as separate kernels in a CUDA graph (`--no-mega`)
  - `amafloat-run` (`--profile`, `--ppl`, `--ref-logits`), `gemv-bench`

## Usage

```bash
cargo build --release                      # needs the CUDA toolkit in /opt/cuda (see .cargo/config.toml)
amafloat analyze models/qwen3.5-0.8B
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat-run --model models/qwen3.5-0.8B --weights model.amaf --chat --prompt "Hi"
amafloat-run --model models/qwen3.5-0.8B --hz --chat --prompt "Hi"   # compressed weights in VRAM
```

## Prior art

DFloat11, [NWC](https://github.com/parda21/NWC), [nf12](https://github.com/dphnAI/nf12),
[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26).

License: Apache-2.0.
