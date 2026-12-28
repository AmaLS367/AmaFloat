# 🕵️ Hidden quantization: quantized weights shipped as BF16 / F32

🌐 **English** · [Русский](i18n/ru/hidden-quantization.md) · [简体中文](i18n/zh-CN/hidden-quantization.md) · [日本語](i18n/ja/hidden-quantization.md) · [한국어](i18n/ko/hidden-quantization.md) · [Español](i18n/es/hidden-quantization.md) · [Português (Brasil)](i18n/pt-BR/hidden-quantization.md) · [Français](i18n/fr/hidden-quantization.md) · [Deutsch](i18n/de/hidden-quantization.md) · [Italiano](i18n/it/hidden-quantization.md) · [Türkçe](i18n/tr/hidden-quantization.md)

Many checkpoints on the Hub look like plain `BF16` or `F32` but are not: they were quantized
(GPTQ, QAT, FP8, MXFP4) and then **dequantized back** to a wide dtype before upload, or a `BF16`
model was saved as `F32`. Every value is still exactly `bf16(code × scale)` or a `BF16` value padded
to 32 bits, so most of the stored bits carry no information.

AmaFloat finds these weights **automatically, with no metadata**, and stores them as what they
really are: small codes plus shared scales. Decoding rebuilds every value bit for bit, both on disk
(`.amaf` v4) and in VRAM (`amafloat-torch`).

> [!NOTE]
> Full-model GPU benchmarks for checkpoints larger than 4 GB are still to come; the numbers here
> are whole files on disk, single tensors cut out of large checkpoints, and small models run on an
> RTX 3050 Laptop GPU (4 GB).

[What it finds](#what-it-finds) · [Results on disk](#results-on-disk) · [Results in VRAM](#results-in-vram) · [Under the hood](#under-the-hood) · [Limitations](#limitations) · [Reproduce](#reproduce)

<a id="what-it-finds"></a>

## 🔎 What it finds

| Case | Seen in | How it is stored |
| :--- | :--- | :--- |
| **Integer codes × scale** per row, column or group of 32 / 64 / 128 (symmetric or with a zero point, int2 … int8) | Gemma 4 E2B audio / vision towers, GPTQ diffusion UNets, QAT int4 checkpoints | `row_int`, `col_int`, `group_int` |
| **FP8 E4M3 × scale** per 128 × 128 block or per row | FP8 checkpoints dequantized to BF16 (DeepSeek / Qwen FP8 style) | `tile_e4m3`, `row_e4m3` |
| **FP4 E2M1 × 2^e** per 32 weights along a row or down a column | MXFP4 / NVFP4 checkpoints dequantized to BF16 (gpt-oss) | `group_e2m1`, `tile_e2m1` |
| **BF16 values stored as F32** (the low 16 bits are zero) | Z-Image-Turbo transformer | `f32_wide+…` (the high halves go through every BF16 codec) |
| **FP16 values stored as F32** | Whisper, CLIP (in VRAM) | decoded straight to F32 in `amafloat-torch` |

Ordinary `BF16` weights are left to the usual Huffman codec (`bf16_hi_huff`). The detector only
switches when the grid is smaller and decodes back exactly. On real trained weights it never fires:
LFM3-1.7B and Qwen3.5-0.8B are unchanged, and the `F32` decoder of taesd is left alone.

<a id="results-on-disk"></a>

## 🗜️ Results on disk (`.safetensors` → `.amaf`)

**Saved** is the share of the original file that is gone (higher is better).

### Whole files

| Model | What is hidden inside | Original | Before (Huffman) | **With detection** | **Saved** | Roundtrip |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | audio tower int2 / int4 per row, vision tower int8 per row (232 tensors) | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | bit-identical |
| **EdgeDiffusion UNet** (SD-Turbo, GPTQ) | 107 int8 + 45 int4 layers, group 128 with zero points: all 152 found | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | bit-identical |
| **Z-Image-Turbo** transformer, shard 3/3 | `BF16` stored as `F32` (98 tensors, low halves 100% zero) | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | bit-identical, 98/98 |
| LFM3-1.7B | nothing (control) | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | nothing (control) | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### Single tensors from fully quantized checkpoints

| Checkpoint | Tensor | Found | BF16 | Huffman | **Grid** | **Saved** | Exceptions |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj` (attention is not quantized) | — | 2.9 MB | Huffman | — | — | — |

Inside the Gemma 4 E2B towers: int2 rows cost **1.9–2.0 b/w** (Huffman: ~10.5), int4 rows **~3.6**,
int8 rows **~6.35** (Huffman: 10.8); 0–0.08% exceptions.

**Reading the numbers**

- 🧩 **Partly quantized models gain a few points.** Gemma 4 E2B quantized only its audio and vision
  encoders (~1 GB of 10); the language model is ordinary `BF16` at the usual ~33%. In EdgeDiffusion
  most layers are int8, which needs about 8 bits.
- 🚀 **Fully quantized models gain the most.** When every matrix is a dequantized int4 / FP4 / FP8
  checkpoint, the saving jumps from ~33% to **57–71%**: the file shrinks to roughly the size of the
  original quantized model, yet it still restores the exact `BF16` bytes.
- 📦 **`BF16` stored as `F32`** was already ~66% smaller with the plane codec (zero low halves cost
  nothing). `f32_wide` activates only when it strictly beats `var_bit` (for example, low-half
  exceptions or a grid in the high halves), while plain 0-exception BF16-in-F32 stays `.amaf` v3.
  Its VRAM gain is shown below.
- ✅ **Every file is verified.** Each grid is decoded back and compared before it is written; a
  per-tensor CRC-32 is checked on every read.

<a id="results-in-vram"></a>

## 🎮 Results in VRAM (`amafloat-torch`)

`amafloat.compress(module)` now also takes `F32` and `FP16` weights and finds grids by itself.
`F32` weights holding `BF16` / `FP16` values are decoded **straight to `F32`**, so the model keeps
computing in its own precision and its outputs stay **bit-identical**. Grid weights live in VRAM as
packed 2 / 4 / 8-bit codes plus scales, and a dequantizing kernel rebuilds the exact weight right
before each layer.

### Whole models (RTX 3050 Laptop GPU, 4 GB)

| Model | Weights | Baseline weights → AmaFloat | Peak VRAM | Forward time | Output |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | `FP16` values in `F32` (219 layers) | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **bit-identical** |
| **whisper-tiny** | `FP16` values in `F32` (69 layers, tied embedding) | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **bit-identical** |
| **Qwen3-0.6B** | `BF16` (197 layers, tied embedding) | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **bit-identical** |
| taesd (control) | genuine `F32` | untouched | 273 = 273 MiB | 47.6 ≈ 47.3 ms | identical |

### One layer, real tensors: decode + GEMM vs a plain `BF16` GEMM

| Tensor | Stored as | VRAM (BF16 → Huffman → **grid**) | Decode | 4096 tokens (GEMM) | 1 token (GEMV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| gpt-oss-20b expert `down_proj` | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

Outputs are bit-identical to the `BF16` layer in every row of both tables.

**Reading the numbers**

- 🎯 **Diffusion runs GEMMs, and there the decode hides.** At 4096 tokens a decode costs
  0.12–0.19 ms against a 4–5 ms GEMM: **1.01–1.03×** the plain layer (Huffman: 0.98–1.04×), while the grid weight takes **3× less VRAM than `BF16`** and up to 2.3× less than
  Huffman.
- 🧮 **`F32` models get the biggest VRAM cut.** CLIP-L keeps computing in `F32` with 46% less weight
  memory. For Z-Image-Turbo (24.6 GB of `F32` weights) this means roughly 8.4 GB in VRAM (not yet
  run end to end).
- 🐢 **One token at a time is not the target yet.** Decoding a whole weight before a single-token
  GEMV costs 2.4–2.6×. LLM decoding needs the codes read inside the GEMV itself (the engine's
  megakernel does this for Huffman weights); a fused grid GEMV is the next step.

<a id="under-the-hood"></a>

## 🔧 Under the hood

### The grid codec (`amafloat-core::rowint`)

Every value is rebuilt as

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

with an IEEE `f32` multiply and round-to-nearest-even, the same rule on the CPU and in the CUDA
kernel. `value(code)` is the integer `code + base` (base = `code_min`, or a per-unit `i16` offset
for asymmetric GPTQ groups), or an entry of a float codebook (FP8 E4M3: 256 patterns; FP4 E2M1: 16).

- **Units are tiles of the matrix.** Row (`1 × cols`), column (`rows × 1`), group (`1 × g`,
  g = 32 / 64 / 128, a shorter last group when g does not divide the row) and tile (`h × w`:
  128 × 128 FP8 blocks, 32 × 1 MXFP4 groups). 3D tensors are tried both as `[d0, d1·d2]` (conv) and
  `[d0·d1, d2]` (stacked experts).
- **Fitting the scale.** Each value with its code allows an interval of scales (its BF16 rounding
  interval divided by the code); the scale is put where most intervals overlap. Stray values then
  become exceptions instead of dragging the fit. Fits are ranked by their cost in bits (a finer
  grid never misses more, so ranking by misses would pick `s/2` and double the codes).
- **Cheap rejection.** Each layout / codebook is first tried on 16 sampled units (with a quick
  distinct-value count). Ordinary weights fail there, so a whole model with nothing to find costs
  seconds (LFM3-1.7B: 2 s).
- **`-0.0`.** It gets its own symbol for integer codes (fake-quantized tensors are full of it); float
  codebooks have it natively.
- **Exceptions.** At most 1% of a tensor (index `u32` + original bits); 0–0.24% on the
  checkpoints above.
- **Two metrics.** On disk the codes are entropy-coded (`Metric::Coded`); in VRAM they are packed
  at a fixed 2 / 4 / 8 bits (`Metric::Packed`), which can pick a different layout (gpt-oss experts:
  `col_int` on disk would cost 8-bit codes in VRAM, `tile_e2m1` costs 4).

### `.amaf` v4

New payloads `row_int` / `col_int` / `group_int` / `tile_int`, `row_e4m3` / `tile_e4m3`,
`group_e2m1` / `tile_e2m1` and `f32_wide` (an `F32` tensor whose high halves are an inner `BF16`
payload, plus low-half exceptions). A file is written as v4 only when it uses one of them;
otherwise it stays v3, readable by older builds. (v5 and v6 add deltas against a base model and
per-group tables for packed quantized weights.)

### `amafloat-torch`

| Source weight | In VRAM | Decoded to |
| :--- | :--- | :--- |
| `BF16` | Huffman blob, or grid codes when the weight is a grid | `BF16` (or `FP16` with `set_dtype`) |
| `FP16` | Huffman blob of the 16-bit values | `FP16` |
| `F32` holding `BF16` values (≤ 1% exceptions) | Huffman blob of the high halves + exceptions | `F32` (exact) |
| `F32` holding `FP16` values (≤ 1% exceptions) | Huffman blob of the `FP16` values + exceptions | `F32` (exact) |
| genuine `F32` | untouched | — |

Tied weights (embedding + LM head) are one entry for all their modules. Scratch slots are sized to
the model, and the largest weights stay decoded when streaming them would cost more VRAM than they
save (`pin_large=True`).

<a id="limitations"></a>

## ⚠️ Limitations

- **Fully quantized checkpoints were measured on single tensors**, not whole files (gpt-oss-20b,
  Gemma 4 12B QAT, Qwen3-32B FP8). Z-Image-Turbo was checked on shard 3 of 3.
- **No full-model GPU benchmark yet** for the large cases (Z-Image-Turbo `F32`, gpt-oss-20b): the
  baselines do not fit a 4 GB GPU.
- **The LLM engine does not use grids in VRAM yet.** `amafloat-run` decodes `.amaf` v4 files
  exactly, but grid tensors are expanded to `BF16` / Huffman on load; a fused grid GEMV is planned.
- **`amafloat-torch` grids need row-major contiguous weights**; other layouts fall back to Huffman.
- FP8 weights dequantized with a non-`f32` scale rule, or FP4 with `E4M3` group scales (NVFP4) that
  are not exact in `f32`, may show more exceptions or not be detected.

<a id="reproduce"></a>

## 🔁 Reproduce

```bash
# On disk: compress, verify bit for bit, inspect the encodings
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf

# What the detector finds in a file (no file written)
cargo run --release -p amafloat-core --example rowint_scan -- model.safetensors

# In VRAM: baseline vs amafloat (bit-identical outputs, peak VRAM, time)
python scripts/bench_torch_wide.py clip models/clip-vit-large-patch14
python scripts/bench_torch_wide.py whisper models/whisper-tiny
python scripts/bench_torch_wide.py taesd models/taesd
python scripts/bench_torch_wide.py lm models/qwen3-0.6b

# One layer: decode + GEMM / GEMV vs BF16, grid vs Huffman (one tensor per file)
python scripts/bench_grid_layers.py tensor.safetensors --tokens 4096,1
```

Measured on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`), CUDA 13, PyTorch 2.14. Layer
times are averages over 50 runs after warm-up; the first configuration measured in a process can
read a few percent slow (cold clocks), so runs were repeated in both orders.
