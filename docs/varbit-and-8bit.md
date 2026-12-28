# 🔢 Any bit width, and 8-bit inference

🌐 **English** · [Русский](i18n/ru/varbit-and-8bit.md) · [简体中文](i18n/zh-CN/varbit-and-8bit.md) · [日本語](i18n/ja/varbit-and-8bit.md) · [한국어](i18n/ko/varbit-and-8bit.md) · [Español](i18n/es/varbit-and-8bit.md) · [Português (Brasil)](i18n/pt-BR/varbit-and-8bit.md) · [Français](i18n/fr/varbit-and-8bit.md) · [Deutsch](i18n/de/varbit-and-8bit.md) · [Italiano](i18n/it/varbit-and-8bit.md) · [Türkçe](i18n/tr/varbit-and-8bit.md)

AmaFloat's lossless entropy coding is not limited to 16-bit `BF16`: it handles **any bit width from 1 to 64**
(`4`, `8`, `12`, `16`, `24`, `32`, `64`, ...). The `.amaf` container compresses all of them, and the CPU
and CUDA GEMVs decode on the fly 8-bit (`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), 16-bit (`BF16`, `F16`)
and 32-bit (`F32`) weights.

[How it works](#how-it-works) · [Compression](#compression) · [GPU inference](#gpu-inference) · [Kernel microbenchmark](#kernel-microbenchmark) · [Analysis](#analysis)

<a id="how-it-works"></a>

## ⚙️ How it works

### 1. Universal bit-width codec (`amafloat-core::varbit`, `.amaf` v2 and newer)

- **MSB-first planes.** Every `W`-bit value (`1..=64`) is split from MSB to LSB into planes of at most
  8 bits: `8 → [8]`, `12 → [8, 4]`, `16 → [8, 8]`, `32 → [8, 8, 8, 8]`, `64 → 8 × [8]`.
- **A mode per plane.** For each plane the encoder counts symbol frequencies and picks the smallest
  lossless representation:

  | Mode | When | Payload |
  | :--- | :--- | :--- |
  | `Constant` | all values identical | 0 bytes; removes the zero low bytes of promoted `F32` / `I32` / `I64` |
  | `Huffman` | skewed distribution | canonical length-limited Huffman (`MAX_LEN = 12`), cut into independent `block_size` blocks on `u32` word boundaries for parallel decode |
  | `Raw` | entropy too high to gain | exact bit-packed values |

- **Container.** `amafloat analyze`, `compress`, `decompress` and `verify` handle every standard
  `.safetensors` dtype (`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`,
  `I32`, `U32`, `I64`, `U64`, `BOOL`) and still read `.amaf` v1 files.

### 2. `LB = 8 / 10 / 12`, chosen per matrix for the GEMV

In the warp-interleaved `HgemvLayout` / `Hgemv8Layout` the Huffman code length limit `LB` is chosen
**per matrix** by `hgemv::choose_lb(&hist)`:

| Weights | `LB` | LUT | Symbols per refill check | Why |
| :--- | ---: | ---: | ---: | :--- |
| 16-bit `BF16` | 8 | 256 entries | 4 | fastest |
| 8-bit `FP8` / `INT8` | 10 | 1024 entries | 3 | a dense 256-symbol alphabet hits the Kraft limit at `LB = 8` ($2^8 = 256$) and stays at 8 bits/symbol (100 % size); `LB = 10` keeps almost all of the reduction (+0.6–1.3 pp size vs `LB = 12`) and decodes ~15 % faster |
| 8-bit, very skewed | 12 | 4096 entries | 2 | only when `LB = 12` saves another > 2 % over `LB = 10` |

`hgemv8_lb8`, `hgemv8_lb10` and `hgemv8_lb12` are all compiled into the same PTX (`kernels/hgemv.cu`) and
picked at run time from each matrix's `lb`, so 16-bit and 8-bit weights run side by side without
recompiling. With `LB = 10` the 8 weights of a chunk are decoded in groups of 3, 3, 2; the bit stream itself does
not depend on the grouping. Vulkan, Metal and the CPU decoders support all three.

## 📊 Benchmarks

All measurements: **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB, `sm_86`, 40 W power cap).
The 8-bit models were made from the original BF16 weights with per-row symmetric absmax quantization
(`I8` and OCP `F8_E4M3`) and `F32` per-row scales (`*_scale`); 1D norm / bias tensors are left as they are.

<a id="compression"></a>

### 🗜️ 1. Lossless `.safetensors` → `.amaf` (8-bit models)

| Model | 8-bit format | Source | `.amaf` | Ratio | Bits / weight | Roundtrip |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | bit-identical (734/734 tensors, 2.39 GB/s) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | bit-identical (734/734 tensors, 2.45 GB/s) |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | bit-identical (440/440 tensors, 1.41 GB/s) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | bit-identical (440/440 tensors, 1.59 GB/s) |

- **`FP8 (F8_E4M3)`** shrinks by another **17.2–17.4 %** on top of 8-bit quantization (6.61–6.63
  bits/weight): its 4-bit exponent is strongly skewed.
- **`INT8 (I8)`** shrinks by another **11.0–11.7 %** (7.07–7.13 bits/weight).
- The `F32` scale tensors in the same checkpoints compress to **43–71 %**.

<a id="gpu-inference"></a>

### ⚡ 2. End-to-end GPU inference (`amafloat-run`, Qwen3.5-0.8B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/8bit-benchmarks-dark.svg">
  <img src="assets/8bit-benchmarks-light.svg" alt="Qwen3.5-0.8B on an RTX 3050: GEMV weight VRAM and decode speed for BF16, FP8 E4M3 and INT8, plain and with AmaFloat --hz" width="900">
</picture>

Prompt `"The capital of France is"`, greedy, 64 tokens, mean of 3 interleaved rounds (2026-12-18). 8-bit
weights run on the per-op CUDA Graphs path (`--no-mega`); BF16 `--hz` runs only in the persistent megakernel,
so the BF16 rows show both paths.

| Mode | GEMV weights | Process VRAM | Free VRAM | Decode | Output |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** (per-op) | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.` (identical) |
| **BF16** (megakernel) | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.` (identical) |
| **BF16 + `--hz`** (megakernel, `lb=8`) | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.` (identical) |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.` (identical) |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.` (identical) |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.` (identical) |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.` (identical) |

<a id="kernel-microbenchmark"></a>

### 🔬 3. Per-matrix CUDA kernel microbenchmark

`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=10` (the default):

| Matrix | Shape | Compressed | `pgemv8` (plain) | `hgemv8_lb10` (Huffman) | Mismatches |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 Analysis and next step

- ✅ **Exact.** All 7 end-to-end runs give the same greedy output, and `hgemv8_lb10` matches `pgemv8`
  with **0 mismatches** on every matrix.
- 💾 **VRAM.** On `FP8 E4M3` AmaFloat saves **96 MiB** of live VRAM on a 0.8B model (~0.5–0.9 GiB on
  4B–7B FP8 models), with no loss beyond FP8 itself.
- 🐢 **Why Huffman 8-bit is slower than plain 8-bit:**
  1. Plain 8-bit (`pgemv8`) already halves the memory traffic of BF16 (~167 tok/s).
  2. Longer codes mean more refills: `LB = 12` checks every 2 symbols, `LB = 10` every 3, `LB = 8` every 4.
  3. The decode is ALU / shared-memory bound: even `LB = 8` (4 symbols per refill, no size gain)
     reaches only x0.77–0.87 of `pgemv8`.
- ⚡ **Fused LUT (done).** Each `u32` LUT entry now holds the decoded value and the code length
  (`bf16_bits << 16 | len`, exact for every 8-bit format), so a weight costs one shared-memory load
  instead of two dependent ones (`lut` → `val_lut`). Kernel speed vs `pgemv8` went from x0.50–0.60 to
  **x0.59–0.67** (0 mismatches); Qwen3.5-0.8B FP8 `--hz` decodes at 111 tok/s vs 163 tok/s plain.
- 🚀 **`LB = 10` (done).** 3 symbols per refill check instead of 2: kernel speed x0.67–0.79 of `pgemv8`
  (CUDA, fused LUT included), x0.58–0.62 on Vulkan (was x0.45 at `LB = 12`); Qwen3.5-0.8B `--hz` decodes at
  **125 tok/s** (FP8 and INT8), vs 167 / 165 tok/s plain, with the same output. `LB = 10` gives up a
  little size (FP8 `627.0 → 634.9 MiB` of GEMV weights vs `LB = 12`). The tables above include both
  changes.

The charts are drawn from [`assets/benchmarks.json`](assets/benchmarks.json) by
`python3 scripts/render_benchmarks.py`; CI runs it with `--check`, which fails when a chart or a
table above no longer matches the JSON.
