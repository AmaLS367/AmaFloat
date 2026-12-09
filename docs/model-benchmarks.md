# Model benchmarks: BF16 `.safetensors` vs `.amaf`

Standalone megakernel (`amafloat-run`), one model per row, three ways to run the same weights:

- **safetensors → BF16**: the original checkpoint, BF16 weights in VRAM.
- **`.amaf` → BF16**: the AmaFloat file on disk, decoded to BF16 on load (`--weights model.amaf`).
- **`.amaf` → `--hz`**: the weights stay Huffman-coded in VRAM and are decoded inside the megakernel's GEMVs (`--weights model.amaf --hz`).

## Setup

- RTX 3050 Laptop GPU, 4 GB, `sm_86`, driver 620.73, CUDA 13.5.
- Decode: batch 1, greedy, default prompt, 400 tokens (`--ignore-eos`), 3 rounds with the variants interleaved. Before every run the GPU cools down to 55 °C (a laptop GPU slows down by ~10 % when hot). The table shows the mean, with min–max in brackets.
- Perplexity: WikiText-2 test, 1023 tokens (`--ppl out/wikitext2_test.txt --ppl-tokens 1024`).
- Logits: last-position logits of the default prompt, compared with the safetensors BF16 run (`--dump-logits` / `--ref-logits`).

## Size on disk

`amafloat compress` then `amafloat verify`. Every file decodes back to the original `.safetensors`, byte for byte.

| Model | `.safetensors` | `.amaf` | Ratio | `verify` decode |
| :--- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 723.7 MB | 486.9 MB | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 988.1 MB | 664.6 MB | 67.3 % | 0.76 s |
| Qwen3-0.6B | 1503.3 MB | 1015.0 MB | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 1746.9 MB | 1177.3 MB | 67.4 % | 0.81 s |
| LFM3-1.7B | 3457.6 MB | 2324.7 MB | 67.2 % | 1.70 s |
| Gemma-4-E2B-it | 10246.6 MB | 6869.1 MB | 67.0 % | 12.19 s |

The Gemma 4 file includes the vision and audio towers; the megakernel loads only the text decoder from it.

## Decode speed, VRAM, quality

| Model | Variant | Load | VRAM (total) | GEMV weights | Decode, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.64 s | 934 MiB | 690 MiB | 193.9 (193.6–194.6) | — | 9.2723 | — |
| | `.amaf` → BF16 | 0.67 s | 934 MiB | 690 MiB | 194.1 (193.7–194.8) | +0.1 % | — | identical |
| | `.amaf` → `--hz` | 1.03 s | **774 MiB** | 525 MiB | 193.2 (187.3–196.2) | −0.4 % | 9.2723 | identical |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.88 s | 1062 MiB | 942 MiB | 152.9 (152.9–152.9) | — | 8.2040 | — |
| | `.amaf` → BF16 | 0.85 s | 1062 MiB | 942 MiB | 152.5 (152.4–152.6) | −0.3 % | — | identical |
| | `.amaf` → `--hz` | 1.28 s | **806 MiB** | 664 MiB | **163.2** (161.5–164.5) | +6.7 % | 8.2040 | identical |
| **Qwen3-0.6B** | safetensors → BF16 | 0.98 s | 1670 MiB | 1137 MiB | 124.1 (124.1–124.2) | — | 12.2372 | — |
| | `.amaf` → BF16 | 1.08 s | 1670 MiB | 1137 MiB | 123.8 (123.5–124.3) | −0.2 % | — | identical |
| | `.amaf` → `--hz` | 1.60 s | **1350 MiB** | 802 MiB | **140.6** (140.0–141.1) | +13.3 % | 12.2372 | identical |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.30 s | 1638 MiB | 1434 MiB | 102.0 (102.0–102.1) | — | 10.7724 | — |
| | `.amaf` → BF16 | 1.38 s | 1638 MiB | 1434 MiB | 102.0 (101.9–102.0) | 0.0 % | — | identical |
| | `.amaf` → `--hz` | 1.94 s | **1222 MiB** | 1006 MiB | **117.7** (117.3–118.2) | +15.4 % | 10.7724 | identical |
| **LFM3-1.7B** | safetensors → BF16 | 4.38 s | 3462 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6433 | — |
| | `.amaf` → BF16 | 3.95 s | 3462 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | identical |
| | `.amaf` → `--hz` | 5.23 s | **2438 MiB** | 2273 MiB | **56.4** (56.2–56.6) | +19.5 % | 9.6433 | identical |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | does not fit | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | does not fit | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 10.95 s | **3174 MiB** | 2959 MiB | **40.8** (40.6–41.1) | — | 69.94 | see below |

"GEMV weights" counts the matrices the megakernel streams per token (layers, plus the embedding / `lm_head`). "VRAM (total)" adds the KV cache (4096 tokens for Llama-like models), activations and the CUDA context.

## Gemma 4 E2B in 4 GB

"E2B" counts the *effective* parameters (about 2 B per token). The text decoder holds about 4.7 B:

| Part | Parameters | BF16 | With AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 decoder layers | ~1.9 B | 3590 MiB | |
| Embedding (262144 × 1536, tied `lm_head`) | ~0.4 B | 768 MiB | |
| Per-layer input projection | ~14 M | 26 MiB | |
| **GEMV weights read every token (VRAM)** | | **4384 MiB** | **2959 MiB** |
| Per-layer embedding table (one row per token) | ~2.35 B | 4.7 GB, pinned host memory | same |
| **Total VRAM** | | **does not fit in 4 GB** (out of memory) | **3174 MiB** (≈ 600 MiB free) |

The per-layer embedding table is read one 17.5 KB row per token, so it stays in host memory in both cases. Even without it, BF16 exceeds the 4 GB card before any KV cache or activations. AmaFloat stores the same weights losslessly in 67 % of the space, so the model fits with room to spare and decodes at 40.8 tok/s.

## Reading the numbers

- **Lossless end to end.** With `--hz`, logits match the BF16 run bit for bit and perplexity is identical on every model that fits in BF16. The `.amaf` file is byte-identical to the checkpoint after decoding.
- **`.amaf` → BF16** saves only disk: about 33 %. After loading, the run is the same as the safetensors one: same VRAM, same speed. Load time is roughly equal: CPU decoding at 1–3 GB/s costs about what reading the larger file saves.
- **`.amaf` → `--hz`** also saves VRAM: 160–1024 MiB; the GEMV weights shrink by 24–31 %. Decode gets faster because each token reads fewer bytes, and the gain grows with model size: +7 % on Qwen2.5-0.5B, +15 % on Qwen3.5-0.8B, +20 % on LFM3-1.7B. Load is about 0.4–1.3 s slower because the matrices are re-encoded into the GEMV layout on load.
- SmolLM2-360M is too small to profit: its GEMVs are short, so fixed costs (barriers, attention, norms) dominate the step.
- **Gemma-4-E2B-it only runs with `--hz` on a 4 GB card**: its BF16 GEMV weights (4384 MiB) do not fit. The per-layer embedding table (4.7 GB) stays in pinned host memory; each token reads one row of it over PCIe. With no BF16 run to compare against, the megakernel was checked against an independent `f32` NumPy implementation of the `transformers` model: the same top-5 next tokens on test prompts, log-probabilities within bf16 rounding of the logits, and perplexity 93.6 vs 93.2 on the first 64 tokens. The high WikiText perplexity comes from the instruction-tuned checkpoint scoring raw text, not from the kernel.

## Tesla T4 16 GB: 7–9B models that only fit with AmaFloat

Free Colab T4 (`sm_75`, 15360 MiB, ~320 GB/s), driver 580.82, CUDA 13.0, 2 CPU cores and 12 GB of host RAM.
Decode: 400 tokens, greedy; Qwen2.5-7B and Qwen3-8B averaged over 3 runs (spread < 2.5 %), Qwen3.5-9B one run.
`.amaf` files of every shard verified byte for byte, and `--hz` from the `.amaf` gives the same logits as
`--hz` from the original `.safetensors`.

| Model | `.safetensors` → `.amaf` | BF16 GEMV weights | BF16 | `--hz` GEMV weights | `--hz` VRAM (total) | `--hz` decode | PPL (`--hz`) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Qwen2.5-7B-Instruct** | 15.231 → 10.257 GB (67.3 %) | 14525 MiB | **does not fit** | 9990 MiB | **10344 MiB** | **16.7 tok/s** (16.5–16.9) | 5.5902 |
| **Qwen3-8B** | 16.382 → 11.088 GB (67.7 %) | ~15620 MiB | **does not fit** (out of memory) | 10834 MiB | **11528 MiB** | **15.4 tok/s** (15.35–15.36) | 5.8158 |
| **Qwen3.5-9B** | 19.306 → 12.938 GB (67.0 %) | ~17400 MiB | **does not fit** (out of memory) | 11681 MiB | **12104 MiB** | **15.2 tok/s** | 5.4372 |

BF16 GEMV sizes marked ~ are computed from the shapes (the BF16 run stops before printing them).
Load takes 130–150 s on the T4 VM: the weights are re-encoded into the GEMV layout on 2 CPU cores.
Host RAM peaks at 7–8 GB: tensors are read straight from the mapped `.safetensors`, or decoded one by one
from the `.amaf`, so a model larger than RAM still loads.

Qwen3.5-9B uses grouped DeltaNet heads (32 value heads on 16 key heads). The same kernel path was checked
on Qwen3.5-4B, which has the same grouping and fits in BF16, against `transformers` on the T4: the same
top-5 next tokens, logits within 0.16 (bf16 rounding at logit ~18), perplexity 5.6205 vs 5.6339 over
1023 WikiText tokens.

**Speed where BF16 fits.** On the T4 `--hz` decodes about 10 % *slower* than BF16 (Qwen3-0.6B: 171 →
153 tok/s; Qwen3.5-0.8B: 144 → 132). The T4 has little compute per byte of bandwidth, so decoding
the Huffman stream, not reading memory, becomes the limit. On the laptop RTX 3050 above the same
kernels are 7–20 % faster than BF16. On a T4 the gain is memory: 7–9B models that do not fit otherwise.

## Qwen4-35B-A3B: routed experts in host RAM

Qwen4 MoE: 40 layers (Gated DeltaNet + QSA sparse attention), 4 hyper-connection streams, 256 experts
(top 8) + a shared expert, n-gram embeddings. 114 GB in BF16, of which 64 GB are routed experts.
The megakernel keeps everything except the experts in VRAM and places the experts layer by layer: in
VRAM while `--expert-vram` (MiB) lasts, the rest in page-locked host RAM that the GPU reads over PCIe,
only the 8 selected experts per layer and token. The n-gram tables (~40 GB) are not loaded: the
16 rows a token needs are read from the mapped checkpoint; from an `.amaf` only the coded blocks that
hold those rows are decoded.

NVIDIA L40S 48 GB (`sm_89`, PCIe 4.0 x16) on Modal, driver 620.70, CUDA 12.8, 16 vCPU.
Decode: batch 1, greedy, default prompt, 400 tokens (`--ignore-eos`), 3 rounds with the variants
interleaved; mean, min–max in brackets. Perplexity: WikiText-2 test, 1023 tokens. Logits: last-position
logits of the default prompt vs the safetensors BF16 run with the same expert placement.
"RTX 5090 budget" emulates the 32 GB card: `--expert-vram 24000` gives the experts 24000 MiB, and the
rest of the model, the cache and the CUDA context bring the total to ~28 GB.

**Size on disk.** 33 shards, 113.647 GB → 76.309 GB `.amaf` (67.1 %); `amafloat verify`: every shard
bit-identical, 113.6 GB decoded in 20.8 s. Ready to download:
[AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

| Variant | Experts: VRAM + host RAM | VRAM (ours) | Host RAM (ours) | Load | Decode, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, 5090 budget | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 4.3787 | — |
| `.amaf` → BF16, 5090 budget | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | identical |
| safetensors → `--hz`, 5090 budget | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | identical |
| `.amaf` → `--hz`, 5090 budget | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 4.3787 | identical |
| `.amaf` → `--hz`, VRAM full (85 % of experts) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | identical |
| `.amaf` → `--hz`, all experts in host RAM | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | identical |

- **Lossless end to end.** Every variant gives the BF16 logits bit for bit and the same perplexity.
  The CPU reference implementation (`qwen4.rs`, checked against `transformers` on a small random Qwen4:
  mean |diff| of the logits 0.005 vs fp32, the same as `transformers` BF16 itself) differs from the
  megakernel by 0.11 on average (max 0.73) after 40 layers of different summation order, argmax the same.
- **Experts compress to 73 %**: 44920 MiB instead of 61440 MiB. With the same VRAM budget that is
  17 GB less host RAM (on a 64 GB machine: KV cache for ~800k more tokens at ~20 KB per token, as QSA
  reads only the selected ~2k tokens per step), and 45 % faster decode, since fewer bytes cross PCIe.
- **The PCIe reads are the limit.** The expert GEMVs on host RAM take most of the step; the zero-copy
  reads reach about 10 GB/s of PCIe 4.0's 25 (`AMAF_Q4_PROFILE=1` for the time per op). With 85 % of
  the experts in VRAM the same model decodes at 42.6 tok/s.
- `.amaf` → `--hz` runs as fast as safetensors → `--hz`: reading the n-gram rows from the coded file
  costs nothing measurable. `.amaf` → BF16 loads 13 s slower (decoding on load).
- Chat (`--chat`, thinking off) answers coherently, e.g. "Explain in two sentences why the sky is blue."
  gives the Rayleigh-scattering explanation in two sentences.

```bash
amafloat compress Qwen4-35B-A3B/model-00001-of-00033.safetensors amaf/model-00001-of-00033.amaf     # each shard
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --max-tokens 400 --ignore-eos  # experts beyond 24000 MiB in host RAM
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --ppl wikitext2_test.txt --ppl-tokens 1024
```

## Reproduce

```bash
cargo build --release
amafloat compress models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat verify   models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat-run --model models/qwen3-0.6b --max-tokens 400 --ignore-eos                                            # safetensors -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --max-tokens 400 --ignore-eos       # .amaf -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --max-tokens 400 --ignore-eos  # .amaf -> --hz
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --ppl wikitext2_test.txt --ppl-tokens 1024
```
