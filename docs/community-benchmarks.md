# 🌍 Community benchmarks

🌐 **English** · [Русский](i18n/ru/community-benchmarks.md) · [简体中文](i18n/zh-CN/community-benchmarks.md) · [日本語](i18n/ja/community-benchmarks.md) · [한국어](i18n/ko/community-benchmarks.md) · [Español](i18n/es/community-benchmarks.md) · [Português (Brasil)](i18n/pt-BR/community-benchmarks.md) · [Français](i18n/fr/community-benchmarks.md) · [Deutsch](i18n/de/community-benchmarks.md) · [Italiano](i18n/it/community-benchmarks.md) · [Türkçe](i18n/tr/community-benchmarks.md)

Community measurements and maintainer reference runs. Except for the [ComfyUI reports](#comfyui-results), each independent result comes from
[`scripts/benchmark.py`](../scripts/benchmark.py) and a
[benchmark issue](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) with the full
JSON attached. Curated maintainer runs: [model-benchmarks.md](model-benchmarks.md).

[Results](#results) · [RTX 5080 chart](#rtx-5080-4b-9b) · [GPU table](#gpu-results) · [CPU & codec](#cpu-results) · [ComfyUI](#comfyui-results) · [Submissions](#submissions) · [Run it](#run-it) · [Options](#options) · [Methodology](#what-is-measured)

> [!TIP]
> **Measure your machine:** run `python3 scripts/benchmark.py` (one command, GPU or CPU-only) and submit via the link it prints — see [Run it](#run-it).

---

<a id="results"></a>

# 📊 Results

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/rtx-5080-benchmarks-dark.svg">
  <img src="assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB community benchmarks: total VRAM and decode speed, BF16 vs AmaFloat --hz, for Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B and Qwen3.5-9B" width="900">
</picture>

- **4B–7B models in VRAM (RTX 5080 16 GB):** `--hz` speeds up decode by **+16.8% to +27.2%** (`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) while saving **2.0–3.7 GiB** VRAM.
- **8B–9B models on 16 GB cards:** BF16 weights + KV cache spill into host RAM on Windows WDDM (`2.6–5.3 tok/s`); `--hz` keeps everything in VRAM for **70.6–79.4 tok/s** (**×15.0 to ×27.1** faster).
- **19 GB model on 16 GB:** `SenseNova-Loop-9B` in BF16 does not load (out of memory); `--hz` runs it at **41.4 tok/s** ([#11](#11-nvidia-geforce-rtx-5080)).
- **Tiny 0.6B models & CPUs:** on `Qwen3-0.6B`, fixed kernel / Huffman overhead dominates on fast or low-ALU GPUs (`+15.9%` on RTX 3050 ref, `+2.0%` on RTX 4080 Laptop, `−8.3%` on RTX 5080, `−34.8%` on RTX 2050). On CPU GEMV, AmaFloat trades speed (`−69% to −84%`) for `~31%` RAM savings. Every run verified bit-identical `.amaf` compression (`66.9–67.7%` of BF16 size; `53.6%` where a duplicate `lm_head` is stored once).
- **Vulkan on an RX 9070 16 GB:** `--hz` is slightly faster than BF16 on `Qwen3-4B` (+4.8%) and `Qwen3-8B` (+6.0%) with 2.1–4.4 GiB less VRAM, and 13.5% slower on the tiny `Qwen3.5-0.8B`.
- **Apple M3 Max, the first run of the Metal engine on real hardware:** BF16 and `--hz` give identical logits. `--hz` cuts weight memory by 28–30% but decodes at 35–42% of the BF16 speed: the Metal kernels are not tuned yet.

<a id="gpu-results"></a>

## 💻 GPU decode (BF16 vs `--hz`)

Compare rows only within the same model and GPU. `×N` marks runs where BF16 spills to host RAM on Windows WDDM while `--hz` stays inside VRAM; `OOM` marks runs where BF16 does not load at all.

| GPU | Model | BF16 tok/s | `--hz` tok/s | Speedup | VRAM Δ | Logits | Run |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | identical | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | identical | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | identical | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(spills)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(spills)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(spills)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | identical | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | identical | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | identical | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | identical | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(weights)* | identical | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(weights)* | identical | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | identical | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 CPU GEMV & 🗜️ Codec

All 14 submissions passed bit-identical `.amaf` verification (`66.85–67.68%` of BF16 size, `53.57%` for Qwen3-0.6B since its duplicate `lm_head` is stored once; see individual submissions for per-model codec speeds). Note that `amafloat bench` compares against a vectorized AVX2+FMA / NEON BF16 GEMV kernel (memory-bound), whereas end-to-end `mistral.rs --cpu` matches BF16 decode speed while cutting steady-state RAM by ~46% ([README](../README.md#cpu-benchmarks)).

| CPU | Model | BF16 | AmaFloat | Δ | Codec (comp / verify) | Run |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770 (8T, no AVX2) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 Images in ComfyUI

Reported by users in their own posts, not measured with `scripts/benchmark.py`.

| GPU | Model | File | Estimated peak VRAM ¹ | Time per image | Image | Report |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | identical, every pixel | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ The author's estimate from ComfyUI's `/system_stats`, read every 0.2 s. 880×1184, 25 steps, cfg 2.5, er_sde, same seed, two runs each from an unloaded model.</sub>

- 🎯 **Lossless on top of INT8:** all 756 tensors verified, and the unpacked file has the SHA-256 of the original. A second person
  confirmed the file size and the identical pixels.
- 💾 **Not all of the VRAM difference is compression.** The weights shrink by about 730 MiB. The rest probably comes from idle
  models, such as the text encoder, being unloaded for the sampler; this was not measured separately.

---

<a id="submissions"></a>

## 📋 Submissions by machine

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**Contributor:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080 (`16303 MiB`, `sm_120`, driver `621.47`, CUDA `13.5`, `360.00 W`) · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor (`16` threads) · **RAM / OS:** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**Submitted by:** @watchowski in [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Date:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Model:** Qwen3-0.6B

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (whole GPU) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (whole GPU) | 840.4 MiB | 2.24 s | identical |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

The `-dirty` suffix is the Windows `loader.rs` portability fix documented in [#13](https://github.com/AmaLS367/AmaFloat/issues/13) and merged in [#14](https://github.com/AmaLS367/AmaFloat/pull/14).

#### 🧮 CPU: GEMV pass

Qwen3-0.6B, 596 M params, weights 1137 → 785 MiB, 16 threads, median of 10 passes.

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | yes |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**Submitted by:** @watchowski in [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Date:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Model:** Qwen3.5-9B

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (whole GPU) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (whole GPU) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, argmax same |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

Same `-dirty` `loader.rs` fix as [#12](https://github.com/AmaLS367/AmaFloat/issues/12) ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). The BF16 GEMV weights (`17076.0 MiB`) exceed the GPU's `16303 MiB` VRAM and spill into system RAM on Windows WDDM, whereas `--hz` (`11750.0 MiB`) stays inside VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | yes |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**Submitted by:** @watchowski in [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Date:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** gemma-4-E4B-it

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (whole GPU) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (whole GPU) | 6102.0 MiB | 20.18 s | identical |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` is the PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) commit (merged into `master` as `4c0726c`). In the submitted JSON, `tok_s` aggregates 2 completed rounds (`runs: 2`).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | yes |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**Submitted by:** @watchowski in [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **Date:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** Qwen3-4B-Instruct-2507

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (whole GPU) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (whole GPU) | 5404.8 MiB | 10.07 s | 175.8 tok/s | identical |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` is the PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) commit (merged into `master` as `4c0726c`). Both variants fit in 16 GB VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | yes |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**Submitted by:** @watchowski in [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **Date:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** Mistral-7B-Instruct-v0.2

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (whole GPU) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (whole GPU) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, argmax same |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` is the PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) commit (merged into `master` as `4c0726c`). Both variants fit in 16 GB VRAM (BF16 sits near the 16303 MiB ceiling at 16043 MiB).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | yes |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**Submitted by:** @watchowski in [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **Date:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** Qwen3-8B

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (whole GPU) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (whole GPU) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, argmax same |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` is the PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) commit (merged into `master` as `4c0726c`). BF16 GEMV weights (`15622.0 MiB`) plus KV cache and runtime buffers exceed `16303 MiB` VRAM and spill to host RAM on Windows WDDM, whereas `--hz` (`10910.3 MiB` weights, `13625 MiB` total) stays inside VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | yes |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**Submitted by:** @watchowski in [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **Date:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** Llama-3.1-8B-Instruct

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (whole GPU) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (whole GPU) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, argmax same |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` is the PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) commit (merged into `master` as `4c0726c`). BF16 GEMV weights (`15316.0 MiB`) plus KV cache and runtime buffers spill to host RAM on Windows WDDM, whereas `--hz` (`10569.0 MiB` weights, `13333 MiB` total) stays inside VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | yes |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 out of memory, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**Submitted by:** @watchowski in [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **Date:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **Model:** SenseNova-Loop-9B

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **failed**: out of memory (does not fit) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (whole GPU) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | yes |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**Contributor:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU (`12282 MiB`, `sm_89`, driver `596.36`, CUDA `13.2` driver / `12.6` toolkit, stock laptop power limit) · **CPU:** Intel Core Ultra 9 185H (`22` logical CPUs) · **RAM / OS:** `31.4 GiB`, Windows 11 (native)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**Submitted by:** @compwiz21 in [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **Date:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **Model:** Qwen3-0.6B

#### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (whole GPU) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (whole GPU) | 831.4 MiB | 17.71 s | 61.8 tok/s | identical |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

Notes from the [submission](https://github.com/AmaLS367/AmaFloat/issues/21): native Windows build (MSVC + CUDA 12.6, `--no-build`); no `--cool-to`, so laptop thermal variance shows across `--hz` rounds (`244.9–287.1 tok/s`); `--hz` prefill was ~3.5× slower (`61.8` vs `214.0 tok/s`) and load ~1.8× longer (`17.71` vs `9.75 s`). Machine was not guaranteed idle during the run (22-thread hybrid CPU scheduling may also affect the CPU GEMV throughput below).

#### 🧮 CPU: GEMV pass

Qwen3-0.6B, 596 M params, weights 1136.8 → 785.6 MiB, 22 threads, median of 10 passes, lossless (max rel diff `7.8e-4`).

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | yes |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**Contributor:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050 (`4096 MiB`, `sm_86`, driver `617.14`, CUDA `13.4`) · **CPU:** Intel Core i7-12650H (`16` threads) · **RAM / OS:** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), +320 MiB free VRAM · <code>5114e0b010cf-dirty</code> · #4</summary>

**Submitted by:** @wizardpro417-design in [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Date:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Model:** Qwen3-0.6B

#### 💻 GPU: decode, BF16 vs `--hz`

Decode was measured over 3 interleaved rounds of 400 tokens. Free VRAM and load time come from a separate `amafloat-run.exe --ctx 4096` check that also confirmed bit-identical output.

| Variant | Decode, tok/s | Free VRAM | GEMV weights | Load time | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | baseline |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | identical |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

The [submission notes](https://github.com/AmaLS367/AmaFloat/issues/4) explain the `-dirty` suffix: for Windows compatibility, the contributor replaced Unix-only `read_exact_at` in `loader.rs` with portable seek and read operations.

#### 🧮 CPU: GEMV pass

Qwen3-0.6B, 596 M params, weights 1137 → 785 MiB, 16 threads, median of 10 passes.

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | yes |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**Contributor:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**Submitted by:** @juanda-097 in [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **Date:** 2026-12-30 (`benchmark.py`), 2026-12-29 (4B and 8B)

#### 💻 GPU: Qwen3.5-0.8B with `benchmark.py --suite vulkan,codec`

400 tokens × 3 interleaved rounds, AmaFloat `29681d087419`.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | identical |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU: Qwen3-4B-Instruct-2507 and Qwen3-8B with `amafloat-run`

PyPI 0.3.0, a 400-token prompt and 255 decoded tokens, `--ctx 4096`, mean of 3 fresh runs in alternating order.

| Model | Variant | Decode, tok/s | VRAM | Load | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

BF16 Qwen3-8B leaves no VRAM for batched prefill and reads the prompt token by token, which rounds differently (max \|diff\| 0.4062). With `AMAF_VK_PREFILL=0` on both, the logits are identical.

#### 💻 GPU: Re-measured on 2027-01-01

`benchmark.py --suite vulkan` (`--suite vulkan,codec` for Qwen3.5-0.8B) at `24e9e5f178fb` (v0.4.0), 400 tokens. The Gemma and Llama logits are identical to BF16. With `--hz` the Qwen3.5-0.8B decode went from 215.0 to 236.0 tok/s, BF16 did not change.

| Model | BF16 tok/s | `--hz` tok/s | Speedup | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | yes |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**Contributor:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores (integrated, Metal 4) · **CPU:** Apple M3 Max (`16` threads) · **RAM / OS:** `128 GiB` unified, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB weights · <code>a9bfac396195</code> · #49</summary>

**Submitted by:** @MarchLiu in [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **Date:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Model:** Qwen3-0.6B

#### 💻 GPU: decode, BF16 vs `--hz` (`--backend metal`)

128 tokens, median of 3 runs after a warm-up, `--ctx 8192`. Measured with `amafloat-run`: `benchmark.py` has no Metal suite yet.

| Variant | Decode, tok/s | GEMV weights | Peak footprint | Prefill (23 tok) | Prefill (361 tok) | Logits vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | identical |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

The submission also compares with llama.cpp on the same weights as BF16: 179.4 tok/s decode, and the same text.

#### 🧮 CPU: GEMV pass

Qwen3-0.6B, 596 M params, weights 1136.8 → 785.3 MiB, 16 threads, median of 10 passes.

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | yes |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB weights · <code>a9bfac396195</code> · #50</summary>

**Submitted by:** @MarchLiu in [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **Date:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Model:** Qwen3-8B

#### 💻 GPU: decode, BF16 vs `--hz` (`--backend metal`)

128 tokens, median of 3 runs after a warm-up, `--ctx 8192`. Measured with `amafloat-run`: `benchmark.py` has no Metal suite yet.

| Variant | Decode, tok/s | GEMV weights | Peak footprint | Prefill (23 tok) | Prefill (361 tok) | Logits vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | identical |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

The submission also compares with llama.cpp on the same weights as BF16: 21.3 tok/s decode, and the same text.

#### 🧮 CPU: GEMV pass

Qwen3-8B, 7568 M params, weights 14435.0 → 9927.4 MiB, 16 threads, median of 10 passes.

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | yes |

</details>

---

### 🧮 CPU-only · Intel Core i7-3770 (*ref*)

**Contributor:** maintainer (*ref*, not a development machine) · **CPU:** Intel Core i7-3770 (`8` threads, no AVX2) · **RAM / OS:** `16 GB`, Linux · **GPU:** none

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**Submitted by:** maintainer (*ref*, not a development machine) · **AmaFloat:** `878f45b` · **Model:** Qwen3-0.6B

#### 🧮 CPU: GEMV pass

Qwen3-0.6B, 596 M params, weights 1137 → 785 MiB.

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | yes |

</details>

---

# 📖 How it works

<a id="run-it"></a>

## 🏃 Run it

Requirements: Python 3.8+ (standard library only), Rust (stable, `rustup update stable`), git.
For the GPU suite also the CUDA toolkit (driver at least as new as the toolkit; see
[Source builds](cli.md#source-builds) and [CUDA build instructions](serving.md#2-build)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

That downloads [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (1.75 GB) into `models/`, builds
the binaries, runs every suite the machine supports (5–10 min on a laptop, most of it the build) and prints:

- a summary block and a link that opens the issue form already filled in;
- `bench-results/<model>-<device>-<time>.json`: everything measured, plus CPU / GPU / OS / driver /
  commit. No host names, user names or paths.

<a id="options"></a>

## 🎛️ Options

| Option | What it does |
| :--- | :--- |
| `--model DIR` | Use a local model directory or comma-separated directories (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Download another Hugging Face model or comma-separated repos (`HF_TOKEN` for gated repos, `HF_ENDPOINT` for a mirror). |
| `--group NAME` | Run a model group: `auto` (picks a tier for your GPU VRAM & RAM), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit`, or comma-separated catalog keys/repos. |
| `--list-groups` | Print detected hardware, auto-selected group, tuned parameters, and catalog models without running. |
| `--dry-run` | Print the planned models and parameters without downloading, building, or running. |
| `--suite codec,cpu,gpu,vulkan` | Run only these suites (default: `codec` + `cpu`, plus `gpu` when `nvidia-smi` sees a GPU, else `vulkan` when a Vulkan driver is present). |
| `--vk-device N` | Vulkan: device index (as `gpu-bench list`; default: first discrete GPU). |
| `--kvz` | GPU / Vulkan: pass `--kvz` (lossless compressed KV cache). |
| `--cool-to 55` | GPU: wait until the GPU cools to 55 °C before every run. Recommended on laptops. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU: also compute perplexity with both variants: `wikitext2` downloads WikiText-2 test (`wiki.test.raw`, SHA-256 checked); or give a text file. |
| `--tokens 400 --rounds 3` | GPU: tokens decoded per run, interleaved rounds per variant (auto-lowered to `128` × `2` on slow iGPUs when unset). |
| `--ctx N` | GPU: KV cache length (engine default 4096, auto-reduced to 2048 when VRAM headroom is tight). |
| `--threads N`, `--cpu-iters 10` | CPU: worker threads (default all), timed passes. |
| `--no-build` | Reuse the binaries already in `target/release`. |

Results are comparable only on the same model, so please run the default model first; other models are
welcome as extra runs. Supported architectures: Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3,
Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini (GPU suite); the codec and CPU suites accept any BF16 `.safetensors` checkpoint.

<a id="what-is-measured"></a>

## 📏 What is measured

| Suite | Binary | Measurement |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | `.safetensors` → `.amaf` size, compression speed, and a byte-for-byte check that the `.amaf` decodes back to the original file. |
| 🧮 **cpu** | `amafloat bench` | One GEMV with every linear weight of the model (the weight traffic of one decoded token), plain BF16 vs the AmaFloat layout used by `mistral.rs --cpu --isq amaf`. Median of 10 passes, the two variants interleaved; the AmaFloat layout is first decoded back and checked bit for bit. The BF16 baseline is a straightforward vectorized kernel (AVX2+FMA / NEON), so it runs near memory bandwidth. |
| 💻 **gpu** | `amafloat-run` | Batch-1 greedy decode with the CUDA megakernel: original `.safetensors` in BF16 vs the `.amaf` with `--hz` (weights stay Huffman-coded in VRAM). 400 tokens (`--ignore-eos`), 3 interleaved rounds, mean (min–max). VRAM as reported by `nvidia-smi` for the process. Last-position logits of the `--hz` run are compared with the BF16 run: `identical` means bit for bit. |

<a id="how-results-are-added"></a>

## 📜 How results are added

- One submission = one issue = one entry under [Submissions](#submissions), plus one row in the
  [GPU](#gpu-results) or [CPU](#cpu-results) table. The entry links the issue.
- Both are generated from the JSON attached to the issue, so the numbers are not edited by hand:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  It prints the overview row and the section; paste them into the table and machine group.
- Runs from a modified checkout (`-dirty` commit) go in only when the change is explained in the issue.
- A result that disagrees with the others is not dropped: we ask for a rerun and add a note.
- Submissions marked *ref* were run by the maintainer on a machine that is not used for development.
