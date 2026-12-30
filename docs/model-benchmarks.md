# 📊 Model benchmarks

🌐 **English** · [Русский](i18n/ru/model-benchmarks.md) · [简体中文](i18n/zh-CN/model-benchmarks.md) · [日本語](i18n/ja/model-benchmarks.md) · [한국어](i18n/ko/model-benchmarks.md) · [Español](i18n/es/model-benchmarks.md) · [Português (Brasil)](i18n/pt-BR/model-benchmarks.md) · [Français](i18n/fr/model-benchmarks.md) · [Deutsch](i18n/de/model-benchmarks.md) · [Italiano](i18n/it/model-benchmarks.md) · [Türkçe](i18n/tr/model-benchmarks.md)

The standalone megakernel (`amafloat-run`) runs every model below in three ways, from the same weights.
These are measured results for these models and GPUs, not a general speedup claim.

[RTX 3050](#rtx-3050) · [Speculative &amp; MTP](#speculative-decoding) · [Gemma 4 in 4 GB](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [Size on disk](#size-on-disk) · [Quality](#quality) · [Methodology](#methodology) · [Reproduce](#reproduce)

## ⚙️ Three ways to run the same weights

| Variant | Command | On disk | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | original checkpoint | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16, decoded on load |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | Huffman-coded, decoded inside the GEMVs |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/rtx-3050-benchmarks-dark.svg">
  <img src="assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050: total VRAM and decode speed, BF16 vs AmaFloat --hz, for SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B and Gemma-4-E2B-it" width="900">
</picture>

| Model | Variant | Load | VRAM (total) | GEMV weights | Decode, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | identical |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | identical |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | identical |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | identical |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | identical |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | identical |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | identical |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | identical |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | identical |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | identical |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | does not fit | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | does not fit | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [see Quality](#quality) |

*GEMV weights* are the matrices the megakernel streams per token (layers, plus the embedding / `lm_head`).
*VRAM (total)* adds the KV cache (4096 tokens for Llama-like models), activations and the CUDA context.
Decode is the mean of 3 rounds, min–max in brackets.

**Reading the numbers**

- 💾 **`.amaf` → BF16 saves only disk**, about 33 %. After loading the run is the same as from safetensors:
  same VRAM, same speed. Load is 0.2–0.7 s slower than from a cached safetensors file: the weights are
  decoded at 1–4 GB/s on the CPU.
- ⚡ **`.amaf` → `--hz` also saves VRAM**: 192–1056 MiB, the GEMV weights shrink by 26–32 %. Decode gets
  faster because each token reads fewer bytes, and the gain grows with model size: +3 % on SmolLM2-360M,
  +14 % on Qwen2.5-0.5B, +16 % on Qwen3-0.6B, +19 % on Qwen3.5-0.8B, **+23 % on LFM3-1.7B**. Load is
  0.5–1.5 s slower: the matrices are re-encoded into the GEMV layout.
- 🐢 **SmolLM2-360M gains least**: its GEMVs are short, so fixed costs (barriers, attention, norms)
  dominate the step.
- 🆕 **Measured on the current engine** (2026-12-18, `fad432e`): default HZ2 layout (paired
  forward/backward streams, per-pair heights, `L2::128B` prefetch hints) and the kernel work since the
  first suite run. Against that run (HZ v1) `--hz` is 3–7 % faster on every model (Qwen3.5-0.8B
  `117.7 → 121.3`, LFM3-1.7B `56.4 → 58.2`, Qwen2.5-0.5B `163.2 → 174.3 tok/s`), BF16 moved by 0–2 %,
  the `--hz` GEMV weights are ~2 % smaller, and Gemma-4-E2B-it loads in 7.5 s instead of 11 s.

<a id="speculative-decoding"></a>

### ⚡ Speculative decoding (`--spec` / `--mtp`) on RTX 3050

The CUDA megakernel supports T-token verification (`SPEC_T = 4`, BF16, `--hz`, `--kvz`, and split-K)
with **byte-identical greedy output** to plain decoding: `--spec` drafts via prompt lookup from context
on every supported model but Dory 2.0, and `--mtp` (Qwen3.5 and SenseNova-Loop, implies `--spec`, not with `--kvz`) drafts with
the model's built-in `mtp.*` head.

| Model &amp; Mode | Workload | Plain | Speculative | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Code edit | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | Repeated list | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | Code edit / Repeated list | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Code edit | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | Code edit | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Story / Summary / Code / Code edit | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Story / Summary / Code / Code edit | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | up to ×1.90 |

Greedy, `--chat`, up to 400 tokens, mean of 3 interleaved plain / speculative rounds; the output is
byte-identical in every round. With `--hz` the verify step is ALU-bound, so drafts pay off less on prose.
The DFlash 2 draft model (`--dflash`) is measured on the T4: [Nanbeige4.3-3B with DFlash 2](#nanbeige-dflash2).

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 Gemma 4 E2B in 4 GB

"E2B" counts the *effective* parameters, about 2 B per token. The text decoder holds about 4.7 B:

| Part | Parameters | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 decoder layers | ~1.9 B | 3590 MiB | |
| Embedding (262144 × 1536, tied `lm_head`) | ~0.4 B | 768 MiB | |
| Per-layer input projection | ~14 M | 26 MiB | |
| **GEMV weights read every token (VRAM)** | | **4384 MiB** | **2925 MiB** |
| Per-layer embedding table (one row per token) | ~2.35 B | 4.7 GB, pinned host RAM | same |
| **Total VRAM** | | **does not fit in 4 GB** | **3144 MiB** (≈ 600 MiB free) |

The per-layer embedding table is read one 17.5 KB row per token over PCIe, so it stays in host RAM in both
cases. Even without it, BF16 exceeds the 4 GB card before any KV cache or activations. With `--hz` the
same weights fit with room to spare and decode at **42.5 tok/s**.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB: 7–9B models that only fit with AmaFloat

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/t4-benchmarks-dark.svg">
  <img src="assets/t4-benchmarks-light.svg" alt="Tesla T4: total VRAM and decode speed with AmaFloat --hz for Qwen2.5-7B, Qwen3-8B and Qwen3.5-9B; BF16 runs out of memory" width="900">
</picture>

| Model | BF16 GEMV weights | BF16 | `--hz` GEMV weights | `--hz` VRAM (total) | `--hz` decode, tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **does not fit** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **does not fit** (out of memory) | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **does not fit** (out of memory) | 11681 MiB | **12104 MiB** | **15.2** (one run) | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **does not fit** | 11549 MiB | **12754 MiB** | **8.3** (one run) | — |

BF16 GEMV sizes marked ~ are computed from the shapes: the BF16 run stops before printing them.

³ [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) runs 24 of its 32 layers twice, so a token takes
56 layer passes, and its VRAM includes a KV cache per pass (448 MiB). 250 tokens; measured on the build just before
the `--kvz` split change in the [changelog](../CHANGELOG.md). With `--mtp` (13556 MiB) the text is the same. Against
the model's own `transformers` code (BF16) the engine picks the same greedy token on 64 of 64 steps. `--kvz` takes
347 MiB instead of 448 MiB, with bit-identical logits over 100 tokens.

- ⏱️ **Load takes 130–150 s** on the T4 VM: the weights are re-encoded into the GEMV layout on 2 CPU cores.
  Host RAM peaks at 7–8 GB: tensors are read straight from the mapped `.safetensors`, or decoded one by
  one from the `.amaf`, so a model larger than RAM still loads.
- 🐢 **Where BF16 fits, `--hz` is about 10 % slower on a T4** (Qwen3-0.6B: 171 → 153 tok/s; Qwen3.5-0.8B:
  144 → 132). The T4 has little compute per byte of bandwidth, so decoding the Huffman stream, not reading
  memory, becomes the limit. On the RTX 3050 the same kernels are 3–23 % faster than BF16. On a T4 the
  gain is memory: 7–9B models that do not fit otherwise.

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B: looped layers

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) runs its 22 Llama layers **twice per token**
(`num_loops: 2`): the same weights, a KV cache per pass, the final norm applied to the residual between
passes. Every token streams the layers twice, so per token it reads about as much as a 6–7B model.

| Variant | Load | VRAM (total) | GEMV weights | Decode, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | identical |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | identical |

- 💾 **`--hz` saves 2.2 GB of VRAM** (GEMV weights −31 %). Decode is 20 % slower on the T4: each weight is
  decoded twice per token, and the T4 is compute-bound on the Huffman stream (see above). On GPUs with more
  compute per byte the same kernels beat BF16 on other models (RTX 3050: +3–23 %); this 3B model does not
  fit in 4 GB even with `--hz` (6.7 GB), so it was measured on the T4 only.
- 🧾 **`transformers` on the same T4** (BF16, eager attention): the same top-5 next tokens for the default
  prompt (the 4th and 5th swapped), logits within 0.83 (mean 0.19) at a top logit of 26.9, perplexity
  21.5536 vs 21.5205 over the same 1023 tokens (NLL −0.05 %), after 44 layer passes with a different
  summation order. On a small random Nanbeige (3 layers × 2 loops) the megakernel is as close to the `fp32`
  model as `transformers` BF16 itself (NLL 12.8998 vs fp32 12.8995, BF16 12.9024), for decode, batched
  prefill, `--hz` and `--kvz`.
- 🧩 The FP8 / INT8 / INT4 / GGUF variants are already quantized: AmaFloat compresses BF16 only.

<a id="nanbeige-dflash2"></a>

#### ⚡ Speculative decoding with the DFlash 2 draft model (T4)

[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) is a 5-layer block-diffusion
drafter (1.745 GB → **1.173 GB** as `.amaf`, 67.2 %). With `--dflash` it reads the target's hidden states from
the megakernel and drafts a block of 7 tokens; the 4-token verify checks the first 3. `--spec` (prompt lookup)
and `--dflash` are separate modes, each against plain decoding of the same target:

| Target | Workload | Plain | `--spec` (prompt lookup) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | Chat (sky colours) | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | Code (ISO 8601 parser) | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | Math (two trains) | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | Chat | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | Code | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | Math | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **Reading the numbers.** "tok/verify" is the tokens one verify step produces (the accepted drafts plus
> the target's own next token, at most 4). A DFlash cycle on the T4 costs about **18 ms of drafting + 68 ms
> of verify** (BF16; 82–87 ms with `--hz`) against a 53 ms plain step, so it pays off from about 1.6 tokens
> per verify. Prompt lookup drafts for free and breaks even at about 1.3, which it passes only on code and
> math. The output is **byte-identical** to plain
> decoding in all 6 runs (and in 6 more of an earlier build), and the drafts agree with the z-lab PyTorch
> reference drafter on 95 % of positions.

- 📏 Greedy, `--chat`, 400 tokens, `--ctx 2048`, graphics clock locked at 1590 MHz, one run per cell (plain and
  `--spec` match an earlier 2-round run within 1 %). VRAM: 8.4 GB plain, 12.1 GB with the drafter (BF16).
  Since then the drafter no longer copies the embedding and `lm_head`: 10.6 GB with BF16, 7.9 GB with `--hz`.
- 🔩 **Two T4 fixes made this work:** the 4-token verify of the MLP down projection (4 × 10752 BF16 inputs,
  86 KB) exceeded the T4's 64 KB of shared memory, so the tokens that do not fit are staged in global memory
  (the `_xg` verify builds, same summation order); and cuBLAS BF16 GEMMs on `sm_75` (no BF16 tensor cores)
  ran at 30–55 GB/s, so the drafter's 8-row GEMMs use an own GEMV kernel (a draft 78 ms → 18 ms).
- 🧪 **An 8-token verify** (all 7 drafts) produces more tokens per verify (2.44 / 3.84 / 4.16) but takes
  108–111 ms on the T4, so it is slower on all three prompts (18.8 / 29.7 / 32.4 tok/s): the 4-token verify stays.

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini and Phi-3.5-mini

Both are 3.8 B Phi-3 decoders (`model_type` `phi3`, fused `qkv_proj` / `gate_up_proj`, `longrope`).
[Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) has grouped-query attention,
RoPE on 96 of its 128 head dims and a 200k vocabulary with a tied embedding.
[Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) has 32 KV heads of
96 dims, so its KV cache takes 1.5 GB at context 4096.

| Model | Variant | Load | VRAM (total) | GEMV weights | Decode, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | identical |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | identical |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3 (one run) | | | argmax same ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | identical |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | identical |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0 (one run) | | | identical |

¹ Measured before 0.3.0, when `--kvz` split the attention keys differently (logits within 0.25). Since 0.3.0 both use the
same split and the logits are bit-identical ([changelog](../CHANGELOG.md)).

- 💾 **`--hz` saves 2.1 GB of VRAM** on both (GEMV weights −31 %); `--kvz` shrinks the KV cache at context 4096
  `512 → 406 MiB` (Phi-4-mini) and `1536 → 1222 MiB` (Phi-3.5-mini). Decode is 13–14 % slower on the T4, as for
  the other models there: the Huffman stream, not memory, is the limit. Neither fits in 4 GB even with `--hz`,
  so both were measured on the T4 only.
- 🧾 **`transformers` 5.27.1 on the same T4** (BF16, eager attention): the same next token (` Paris`) for the
  default prompt, logits within 0.375 / 0.25 (mean 0.045 / 0.058), perplexity `6.5616` vs `6.5479` (Phi-4-mini,
  NLL −0.11 %) and `4.4608` vs `4.4566` (Phi-3.5-mini, NLL −0.06 %) over the same 1023 tokens. The engine uses
  the short longrope factors up to `--ctx 4096` (the default), as `transformers` does for such sequences; a larger
  `--ctx` uses the long factors for the whole context.
- 📥 Ready to download: [AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat),
  [AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat).

<a id="kvz-t4"></a>

### 🗜️ Lossless KV cache (`--kvz`) on the T4

BF16 cache vs `--kvz`, `--ctx 8192`, a 3255-token WikiText-2 prompt (batched prefill), then 256 decode
tokens. SM clock locked at 1590 MHz (`nvidia-smi -lgc 1590`); without the lock the same run varied by up
to 35 % between rounds. Decode: binary `95f6fc7`; perplexity re-measured on `wiki.test.raw` with `cf90abe`.

| Model | KV cache at `--ctx 8192` | Decode at ~3.3k context, ms/token | PPL BF16 cache → `--kvz` | Overflow pool |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **The bigger the model, the less `--kvz` costs**: attention is a smaller share of the step, so
  decoding the cache rows is lost in the weight reads (+0.4–1.6 % on 7–9B, +15.6 % on Qwen3-0.6B).
- 📦 **The overflow pool stays nearly empty** on all five models (at most 0.67 MiB, < 0.1 % of the cache):
  their K/V rows fit the fixed-stride format. Llama 3.2 and Qwen2.5-7B (7 q heads per KV head, so one
  head of each group runs unpaired) are new families for KVZ.
- 🎯 **Perplexity within 0.2 %**: the cache itself is bit-exact; the difference was the summation order of
  the split decode attention. Since 0.3.0 `--kvz` uses the same split as the plain cache, so the logits are bit-identical
  (see [README](../README.md#kvz)).

Decode: median of 4 rounds, BF16 and `--kvz` interleaved. Perplexity: WikiText-2 test, the first 1024
tokens prefilled, the next 1024 scored (`--ppl-tokens 2048 --ppl-prefill 1024`), so not comparable with
the PPL column above.

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B: routed experts in host RAM

Qwen4 MoE: 40 layers (Gated DeltaNet + QSA sparse attention), 4 hyper-connection streams, 256 experts
(top 8) + a shared expert, n-gram embeddings. 114 GB in BF16, of which 64 GB are routed experts.
The megakernel keeps everything except the experts in VRAM and places the experts layer by layer: in
VRAM while `--expert-vram` (MiB) lasts, the rest in page-locked host RAM that the GPU reads over PCIe,
only the 8 selected experts per layer and token. The n-gram tables (~40 GB) are not loaded: the 16 rows
a token needs are read from the mapped checkpoint; from an `.amaf` only the coded blocks that hold those
rows are decoded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/qwen4-benchmarks-dark.svg">
  <img src="assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B on an L40S: host RAM used by the routed experts and decode speed for BF16 and --hz expert placements" width="900">
</picture>

**"RTX 5090 budget"** emulates the 32 GB card: `--expert-vram 24000` gives the experts 24000 MiB, and the
rest of the model, the cache and the CUDA context bring the total to ~28 GB.

| Variant | Experts: VRAM + host RAM | VRAM (ours) | Host RAM (ours) | Load | Decode, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, 5090 budget | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16, 5090 budget | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | identical |
| safetensors → `--hz`, 5090 budget | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | identical |
| `.amaf` → `--hz`, 5090 budget | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | identical |
| `.amaf` → `--hz`, VRAM full (85 % of experts) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | identical |
| `.amaf` → `--hz`, all experts in host RAM | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | identical |

- 🗜️ **Experts compress to 73 %**: 44920 MiB instead of 61440 MiB. With the same VRAM budget that is
  17 GB less host RAM (on a 64 GB machine: KV cache for ~800k more tokens at ~20 KB per token, as QSA
  reads only the selected ~2k tokens per step), and 45 % faster decode, since fewer bytes cross PCIe.
- 🔌 **The PCIe reads are the limit.** The expert GEMVs on host RAM take most of the step; the zero-copy
  reads reach about 10 GB/s of PCIe 4.0's 25 (`AMAF_Q4_PROFILE=1` prints the time per op). With 85 % of
  the experts in VRAM the same model decodes at 42.6 tok/s.
- 📄 **`.amaf` → `--hz` runs as fast as safetensors → `--hz`**: reading the n-gram rows from the coded file
  costs nothing measurable. `.amaf` → BF16 loads 13 s slower (decoding on load).
- 💬 **Chat** (`--chat`, thinking off) answers coherently, e.g. "Explain in two sentences why the sky is
  blue." gives the Rayleigh-scattering explanation in two sentences.

### ⚡ Expert cache: `--expert-cache`

With `--expert-cache` the expert VRAM becomes a cache of the experts used most recently. After each token
the host reads how often each expert was picked (decayed counts), then copies up to 32 hot experts into
VRAM over DMA (~2.5x faster than the zero-copy reads) on a side stream, in place of the coldest ones. The
copies run during the next token and are used from the token after that. A conversation keeps choosing the
same few experts, so the cache quickly holds most of them.

**On CUDA every expert is kept once**, in VRAM or in host RAM: one that enters VRAM trades places with one
that leaves it. Before that, host RAM held a copy of all of them (still the case on Vulkan and Metal, and on
CUDA with `AMAF_EC_COPIES=1`).

L40S, `.amaf` → `--hz`, one binary and one container, the chat prompt below, 400 tokens:

| Expert VRAM | Host RAM, kept once | Host RAM, copies of all | Decode, kept once | Decode, copies of all |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB, 2337-token prompt | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 **Half the host RAM at a 24 GB budget**, for 0–3 % of the decode speed. At 10500 MiB the logits of all 400 tokens are bit-identical. The 2337-token prompt takes 3.0 s instead
  of 2.8 s. A first run, with a cold disk cache for the n-gram rows, decoded at 48.1 tok/s and is left out.
- ↔️ The evicted experts cross PCIe the other way at the same time as the new ones come in. 64 spare
  slots on each side (~1 % of the experts) hold the copies in flight.

The measurements below are from the version that kept copies of all experts.

L40S, 5090 budget (`--expert-vram 24000`), `.amaf` → `--hz`, `--chat` with *"Write a detailed technical
explanation of how a CPU cache hierarchy works, with code examples in C."*, 400 tokens, 2 rounds,
variants interleaved:

| Placement | Experts: VRAM + host RAM | Host RAM (ours) | Selections from VRAM | Decode, tok/s | vs static | Text |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| Static: whole layers in VRAM | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998 (cache) + 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | identical |

The cache also learns from the prompt: every 16 prompt tokens (`AMAF_EC_PREFILL`) it reads the counts
and copies experts, so the answer starts with a warm cache and the prompt itself runs faster (Qwen4
feeds the prompt token by token). Same setup, a 2146-token prompt (the first 6000 characters of this
project's README, then *"Summarize the document above in detail, section by section."*), 400 tokens,
2 rounds:

| Placement | Prompt, s | Prompt, tok/s | Decode, tok/s | Selections from VRAM | Text |
| :--- | ---: | ---: | :--- | ---: | :--- |
| Static: whole layers in VRAM | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`, not learning from the prompt | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | identical |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | identical |

- 🎯 **The cache warms up within ~100 tokens.** Replaying the routing trace: ~80 % hits in the first 100
  tokens, ~95 % after that. 5701 experts copied over the 400 tokens (~14 per token, ~60 MiB).
- 💾 **The price was host RAM**: 44920 MiB, 23.6 GB more than with the static placement. On CUDA it is now
  22217 MiB, about the same as the static placement (table above).
- ✅ **Same output**: placement only changes where the bytes are read from. The 400-token text is
  identical to the static run.
- 🎛️ Tuning (env): `AMAF_EC_SWAPS` copies per token (32), `AMAF_EC_DECAY` per-token decay of the
  counts (0.95), `AMAF_EC_MARGIN` how much hotter a new expert must be than the evicted one (0.5).
  `AMAF_EC_COPIES=1` keeps a copy of every expert in host RAM. `AMAF_Q4_ROUTES=file` writes the routing of every step.


📥 Ready to download: [AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B: full precision in 48 GB

Muse Glimmer 1.5 (`muse_glimmer`, text decoder): dense, 52 layers of hidden 6656, 39 sliding-window
(2048) RoPE layers and 13 global NoPE layers, GQA 32 / 2 with a per-channel sigmoid gate on the
attention output, weightless q / k norms (q times 3.87), sandwich `(1 + w)` norms, a weightless norm on
the embeddings, logits times 0.196 under a softcap of 20. 59.6 GB in BF16, 53126 MiB of it in the text
decoder's matrices: with the KV cache and the CUDA context BF16 needs an 80 GB card. With `--hz` the
matrices take 36343 MiB and the model runs on a 48 GB one. The numbers below are CUDA; `--backend vulkan` / `metal`
run the same model (checked on small random Muse Glimmer models against CUDA and `transformers`; the 30B
itself not yet run on a Vulkan GPU or a Mac).

NVIDIA A100-SXM4 80 GB and L40S 48 GB (Modal), driver 620.70, CUDA 12.8; decode: batch 1, greedy, default
prompt, 400 tokens, 3 rounds, variants interleaved.

| GPU | Variant | VRAM (in use) | Load | Decode, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | identical |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | identical |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | identical |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53 (1 round) | −12.7 % | — | identical |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16 does not fit | 4.8882 | |

- 💾 **16064 MiB less VRAM** for the same logits: the step from an 80 GB GPU to a 48 GB one (L40S,
  RTX 6000 Ada, A6000) for the unquantized model.
- 🧮 **On the A100 `--hz` is 4 % slower.** Its 2 TB/s HBM reads the 53 GB of BF16 weights fast enough
  that the Huffman decode costs more than the bytes it saves (25.8 tok/s is 70 % of the A100's roofline
  for 53 GB per token). On slower memory the balance tips the other way, as on the smaller models above.
- 🔁 **PPL 4.8861 on the A100, 4.8882 on the L40S**: on one GPU BF16 and `--hz` sum in the same order;
  between GPUs the split of the work over the SMs differs.
- 🗜️ `--kvz`: KV cache 208.0 → 175.5 MiB at the default 4096 context (0.84×), logits identical, no
  overflow rows.
- ✅ Checked against `transformers` 5.28.0.dev0 (BF16, A100) on the real checkpoint: perplexity 4.8935
  vs 4.8861 over the same 1023 tokens (0.1 % NLL), the same top-4 next tokens of the default prompt,
  last-position logits within 0.020 on average (max 0.19). On small random Muse Glimmer models
  (`scripts/make_tiny_muse.py`, hidden 512 and 6656) the megakernel is as close to the `f32`
  `transformers` model as `transformers` BF16 itself.
- 💬 `--chat` renders the model's own template (the same text as `transformers`' `apply_chat_template`);
  at the default reasoning effort (`xhigh`) the model reasons privately before answering.
- The `.amaf` shards hold the whole checkpoint, perception encoder included; the megakernel loads only
  the text decoder.

📥 Ready to download: [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B: four loops on a T4

NVIDIA Nemotron-Labs-Dory2.0-4B (`dory2`): 52 single-block layers of hidden 3072, of which the middle 24 run up to
four times per token with shared weights. At 4 loops that is 124 block passes: 56 Gated DeltaProduct, 53 ReLU² MLP and
15 attention ones. Each pass has its own recurrent state or KV cache and its own modulation.

Tesla T4 16 GB (free Colab), driver 580.82, clocks set to 1590 MHz; batch 1, greedy, one chat prompt, 177 tokens (the
model stops by itself), 5 runs per variant, interleaved, from the original `.safetensors`.

| Variant | VRAM (in use) | Matrices | Load | Decode, tok/s (median, range) | vs BF16 | Logits vs BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | identical |

| Loops (`AMAF_LOOPS`, `--hz`, one run) | 1 | 2 | 3 | 4 (default) |
| :--- | ---: | ---: | ---: | ---: |
| Decode, tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 Reading the numbers

- 💾 **`--hz` saves 2176 MiB, not time.** On the T4 it is 23 % slower than BF16, so use it when memory is short: a
  smaller card, or another model on the same GPU. BF16 fits a 16 GB card as it is.
- 🔁 **Fewer loops are faster.** The model is trained for 1 to 4 loops, and NVIDIA recommends two as a starting point:
  `AMAF_LOOPS=2`. Its [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) compares the
  quality; we measured only the speed.
- 📥 **Batched prefill:** a prompt of 1956 tokens takes 16.1 s with `--hz` (15.8 s in BF16) instead of 172 s token by
  token, ×10.7.
- ✅ **Checked against llama.cpp** (the open Dory pull request, BF16 GGUF, CPU) on the 4B at 4 loops: the same next token
  at 39 of 41 positions, mean KL 8.8e-4. The engine keeps activations in BF16 and llama.cpp rounds other values, so the
  last digits differ.
- 🧱 CUDA on one GPU only. Not yet: `--kvz`, speculative decoding, `--offload`, Vulkan, Metal.

📥 Ready to download: [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).

<a id="size-on-disk"></a>

## 📦 Size on disk

`amafloat compress`, then `amafloat verify`: every file decodes back to the original `.safetensors`,
byte for byte.

| Model | `.safetensors` | `.amaf` | Ratio | `verify` decode |
| :--- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 723.7 MB | 486.9 MB | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 988.1 MB | 664.6 MB | 67.3 % | 0.76 s |
| Qwen3-0.6B | 1503.3 MB | 1015.0 MB | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 1746.9 MB | 1177.3 MB | 67.4 % | 0.81 s |
| LFM3-1.7B | 3457.6 MB | 2324.7 MB | 67.2 % | 1.70 s |
| Gemma-4-E2B-it ³ | 10246.6 MB | 6869.1 MB | 67.0 % | 12.19 s |
| Qwen2.5-7B-Instruct | 15.231 GB | 10.257 GB | 67.3 % | |
| Qwen3-8B | 16.382 GB | 11.088 GB | 67.7 % | |
| Qwen3.5-9B | 19.306 GB | 12.938 GB | 67.0 % | |
| SenseNova-Loop-9B (12 files) | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B (2 shards) | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B (2 shards) | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct (2 shards) | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct (2 shards) | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B (33 shards) | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B (12 shards) | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ On the Colab T4 VM (2 CPU cores); ² on Modal (16 vCPU); the other times are from the laptop.

³ Before [hidden quantization](hidden-quantization.md) was detected: its audio and vision towers are quantized, and
`compress` now writes 6.494 GB (63.4 %).

The Gemma 4 file includes the vision and audio towers, the Muse Glimmer shards the perception encoder; the megakernel loads only the text decoder from it.

<a id="quality"></a>

## 🔍 Quality

- ✅ **RTX 3050, every model that fits in BF16** (SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B,
  LFM3-1.7B): with `--hz` and with `.amaf` → BF16 the last-position logits match the BF16 run bit for bit,
  and the `--hz` perplexity equals the BF16 one.
- ✅ **Qwen4-35B-A3B**: every variant gives the BF16 logits bit for bit and the same perplexity. The CPU
  reference implementation (`qwen4.rs`, checked against `transformers` on a small random Qwen4: mean
  |diff| of the logits 0.005 vs fp32, the same as `transformers` BF16 itself) differs from the megakernel
  by 0.11 on average (max 0.73) after 40 layers of different summation order, argmax the same.
- 🔬 **Gemma-4-E2B-it** has no BF16 run on a 4 GB card to compare against. The megakernel was checked
  against an independent `f32` NumPy implementation of the `transformers` model: the same top-5 next
  tokens on test prompts, log-probabilities within BF16 rounding of the logits, and perplexity 93.6 vs
  93.2 on the same 64 tokens (from the earlier WikiText-2 file, see [Methodology](#methodology)). The high WikiText perplexity (62.23) comes from the instruction-tuned
  checkpoint scoring raw text, not from the kernel.
- 🔬 **T4, 7–9B models**: every `.amaf` shard was verified byte for byte, and `--hz` from the `.amaf` gives
  the same logits as `--hz` from the original `.safetensors`. Qwen3.5-9B uses grouped DeltaNet heads
  (32 value heads on 16 key heads); the same kernel path was checked on Qwen3.5-4B, which has the same
  grouping and fits in BF16, against `transformers` on the T4: the same top-5 next tokens, logits within
  0.16 (BF16 rounding at logit ~18), perplexity 6.4536 vs 6.4487 (`transformers` 5.27.1) over the same 1023 tokens.

<a id="methodology"></a>

## 🧪 Methodology

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **Where** | local laptop | free Colab | Modal | Modal |
| **Driver, CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU, host RAM** | | 2 cores, 12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **Rounds** | 3, variants interleaved | 3 (Qwen3.5-9B: 1), spread < 2.5 % | 3, variants interleaved | 3, variants interleaved |

- **Decode**: batch 1, greedy, default prompt, 400 tokens (`--ignore-eos`). Mean, with min–max in
  brackets. On the RTX 3050 the GPU cools down to 55 °C before every run (at most 90 s, its idle floor is
  ~56 °C): the laptop GPU slows down by ~10 % when hot. The RTX 3050 suite was last run on 2026-12-18
  (`fad432e`).
- **Perplexity**: WikiText-2 test as released (`wiki.test.raw` from wikitext-2-raw-v1, SHA-256 `173c87a5…7dd08`, the file
  llama.cpp scores), first 1024 tokens, 1023 scored (`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024`;
  `scripts/benchmark.py --ppl wikitext2` downloads and checks it).
  Until 2026-12-19 the suite used a copy of the same test split with the articles in another order (the same
  text, other first 1024 tokens); every perplexity on this page is re-measured on `wiki.test.raw` (T4: Colab,
  `cf90abe`; L40S: Modal), decode and VRAM numbers are unchanged.
- **Logits**: last-position logits of the default prompt, compared with the safetensors BF16 run
  (`--dump-logits` / `--ref-logits`). For Qwen4 the BF16 run uses the same expert placement.

<a id="reproduce"></a>

## 🔁 Reproduce

```bash
cargo build --release
amafloat compress models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat verify   models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat-run --model models/qwen3-0.6b --max-tokens 400 --ignore-eos                                            # safetensors -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --max-tokens 400 --ignore-eos       # .amaf -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --max-tokens 400 --ignore-eos  # .amaf -> --hz
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
```

Qwen4-35B-A3B:

```bash
amafloat compress Qwen4-35B-A3B/model-00001-of-00033.safetensors amaf/model-00001-of-00033.amaf     # each shard
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --max-tokens 400 --ignore-eos  # experts beyond 24000 MiB in host RAM
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --expert-cache --chat --prompt "..." --max-tokens 400 --ignore-eos  # expert cache
```

To measure your own GPU or CPU in one command, see [community benchmarks](community-benchmarks.md).

The charts are drawn from [`assets/benchmarks.json`](assets/benchmarks.json) by
`python3 scripts/render_benchmarks.py` (standard library only). Change the numbers there and in the
tables above together: CI runs the script with `--check`, which fails when a chart or a table no
longer matches the JSON.
