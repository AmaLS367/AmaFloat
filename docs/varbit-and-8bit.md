# Arbitrary Bit-Width Compression & 8-Bit Inference Benchmarks

AmaFloat generalizes its lossless variable-length entropy coding beyond 16-bit `BF16` to **any bit width from 1 to 64 bits** (`4`, `8`, `12`, `16`, `24`, `32`, `64`, etc.), with both container-level compression (`.amaf` v2) and on-the-fly CPU/CUDA GEMV inference for 8-bit (`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), 16-bit (`BF16`, `F16`), and 32-bit (`F32`) weights.

---

## Architecture Overview

### 1. Universal Bit-Width Codec (`amafloat-core::varbit`, `.amaf` v2)

- **MSB-first plane decomposition**: Every `W`-bit value (`1..=64`) is split from MSB to LSB into planes of at most 8 bits (e.g., `8 -> [8]`, `12 -> [8, 4]`, `16 -> [8, 8]`, `32 -> [8, 8, 8, 8]`, `64 -> 8×[8]`).
- **Automatic per-plane mode selection**: For each plane independently, the encoder measures symbol frequencies and picks the smallest lossless representation:
  - `Constant` — all values identical (`0` payload bytes; eliminates zero lower bytes in promoted `F32`/`I32`/`I64`).
  - `Huffman` — canonical length-limited Huffman (`MAX_LEN = 12`), cut into independent `block_size` blocks on `u32` word boundaries for parallel decode.
  - `Raw` — exact bit-packed raw storage when entropy is too high to benefit from coding.
- **Container integration**: `amafloat analyze`, `compress`, `decompress`, and `verify` automatically handle all standard `.safetensors` dtypes (`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`) while remaining backward-compatible with `.amaf` v1 files.

### 2. Dynamic `LB = 8 / 12` Selection for On-the-Fly GEMV

In warp-interleaved `HgemvLayout` / `Hgemv8Layout`, the Huffman code length limit `LB` (`8` or `12`) is chosen **dynamically per matrix** via `hgemv::choose_lb(&hist)`:

- **16-bit `BF16`** uses `LB = 8` (256-entry LUT, 4 symbols per refill check, fastest throughput).
- **8-bit `FP8` / `INT8`** uses `LB = 12` (4096-entry LUT, 2 symbols per refill check). With a dense 256-symbol 8-bit alphabet, `LB = 8` hits the Kraft inequality ($2^8 = 256$) and collapses to 8 bits/symbol (`100%` size), whereas `LB = 12` unlocks the full lossless VRAM reduction.
- Both `hgemv8_lb8` and `hgemv8_lb12` are compiled into the same PTX (`kernels/hgemv.cu`) and dispatched at runtime according to each matrix's `lb`, so 16-bit and 8-bit workloads coexist without recompilation.

---

## Benchmarks

All measurements were taken on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, 40 W power cap)**.
8-bit models were produced from the original BF16 weights using standard per-row symmetric absmax quantization (`I8` and OCP `F8_E4M3`) with `F32` per-row scales (`*_scale`), keeping 1D norm/bias tensors untouched.

### 1. Lossless `.safetensors` → `.amaf` Compression (8-Bit Models)

| Model | 8-Bit Format | Source Size | `.amaf` Size | Ratio | 8-Bit Bits/Weight | Roundtrip Verification |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | `0.878 GB` | `0.782 GB` | **89.04%** | `7.127` | Bit-identical (734/734 tensors, `2.39 GB/s`) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | `0.878 GB` | `0.725 GB` | **82.56%** | `6.610` | Bit-identical (734/734 tensors, `2.45 GB/s`) |
| **LFM3-1.7B** | `INT8 (I8)` | `1.732 GB` | `1.530 GB` | **88.33%** | `7.067` | Bit-identical (440/440 tensors, `1.41 GB/s`) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | `1.732 GB` | `1.434 GB` | **82.82%** | `6.628` | Bit-identical (440/440 tensors, `1.59 GB/s`) |

- **`FP8 (F8_E4M3)`** compresses by an additional **~17.2–17.4%** losslessly on top of 8-bit quantization (~`6.61–6.63` bits/weight) due to its skewed 4-bit exponent distribution.
- **`INT8 (I8)`** compresses by an additional **~11.0–11.7%** losslessly (~`7.07–7.13` bits/weight).
- `F32` scale tensors inside the same checkpoints are also automatically compressed to **43–71%**.

### 2. End-to-End GPU Inference (`amafloat-run`, Qwen3.5-0.8B)

Prompt: `"The capital of France is"` (greedy decoding, 64 tokens, CUDA Graphs active).

| Mode | GEMV Weights VRAM | Process Used VRAM | Free GPU VRAM | Decode Speed | Greedy Output |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **BF16 (plain)** | `1434.1 MiB` | `1638 MiB` | `2140 / 4096 MiB` | `93.77 tok/s` (`10.67 ms/tok`) | `Paris.` (identical) |
| **BF16 + AmaFloat (`--hz`, `lb=8`)** | `1006.2 MiB` (**−428 MiB**) | `1222 MiB` (**−416 MiB**) | `2556 / 4096 MiB` (**+416 MiB**) | `101.62 tok/s` (**+8.4%**) | `Paris.` (identical) |
| **FP8 E4M3 (plain 8-bit)** | `719.6 MiB` | `934 MiB` | `2844 / 4096 MiB` | `150.84 tok/s` (`6.63 ms/tok`) | `Paris.` (identical) |
| **FP8 E4M3 + AmaFloat (`--hz`, `lb=12`)** | `627.0 MiB` (**−92.6 MiB / −12.9%**) | `838 MiB` (**−96 MiB**) | `2940 / 4096 MiB` (**+96 MiB**) | `82.55 tok/s` (`12.11 ms/tok`) | `Paris.` (identical) |
| **INT8 (plain 8-bit)** | `719.6 MiB` | `934 MiB` | `2844 / 4096 MiB` | `147.49 tok/s` (`6.78 ms/tok`) | `Paris.` (identical) |
| **INT8 + AmaFloat (`--hz`, `lb=12`)** | `681.6 MiB` (**−38.0 MiB / −5.3%**) | `902 MiB` (**−32 MiB**) | `2876 / 4096 MiB` (**+32 MiB**) | `78.91 tok/s` (`12.67 ms/tok`) | `Paris.` (identical) |

### 3. Per-Matrix CUDA Kernel Microbenchmark (`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=12`)

| Matrix | Shape | Compressed Ratio | `pgemv8` (Plain) | `hgemv8_lb12` (Huff) | Mismatches |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `embed_tokens.weight` | `248320 × 1024` | `84.4%` | `1891.0 µs` (`134.5 GB/s`) | `3833.6 µs` (`56.0 GB/s eff`) | `0` |
| `layers.0.linear_attn.in_proj_qkv` | `6144 × 1024` | `88.3%` | `48.4 µs` (`130.1 GB/s`) | `96.6 µs` (`57.5 GB/s eff`) | `0` |
| `layers.0.linear_attn.in_proj_z` | `2048 × 1024` | `95.4%` | `19.5 µs` (`107.4 GB/s`) | `36.4 µs` (`55.0 GB/s eff`) | `0` |
| `layers.0.linear_attn.out_proj` | `1024 × 2048` | `95.0%` | `18.6 µs` (`112.7 GB/s`) | `32.6 µs` (`61.1 GB/s eff`) | `0` |
| `layers.0.mlp.down_proj` | `1024 × 3584` | `88.7%` | `30.7 µs` (`119.6 GB/s`) | `56.4 µs` (`57.8 GB/s eff`) | `0` |

---

## Performance Analysis & Next Optimization

- **Exactness**: All 6 end-to-end modes produce identical greedy outputs, and `hgemv8_lb12` matches `pgemv8` with **0 mismatches** across every matrix.
- **VRAM savings**: On `FP8 E4M3`, AmaFloat saves **96 MiB** of live VRAM on a 0.8B model (scaling to ~0.5–0.9 GiB on 4B–7B FP8 models) with zero quantization loss beyond FP8 itself.
- **Why `hgemv8_lb12` is slower than plain 8-bit today**:
  1. Plain 8-bit (`pgemv8`) already halves memory bandwidth vs BF16 (`~151 tok/s`).
  2. With `LB = 12`, refills happen twice as often (`GS = 32 / 12 = 2` symbols vs `4` for `LB = 8`).
  3. Each decoded weight currently performs **two dependent shared-memory lookups** (`lut[hi >> 20]` → `val_lut[sym]`), making the kernel ALU/shared-memory-bound (`~56–61 GB/s` effective).
- **Planned speedup**: Fusing the decoded `bf16` weight value directly into a single `u32` LUT entry `(len | bf16_bits << 16)` eliminates the second dependent shared-memory load (`val_lut`) and cuts per-weight latency.
