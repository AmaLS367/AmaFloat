<p align="center">
  <img src="docs/readme/amafloat-avatar.webp" width="260" height="260" alt="AmaFloat project emblem">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center">🌐 <strong>English</strong> ·
  <a href="docs/i18n/ru/README.md">Русский</a> ·
  <a href="docs/i18n/zh-CN/README.md">简体中文</a> ·
  <a href="docs/i18n/ja/README.md">日本語</a> ·
  <a href="docs/i18n/ko/README.md">한국어</a> ·
  <a href="docs/i18n/es/README.md">Español</a> ·
  <a href="docs/i18n/pt-BR/README.md">Português (Brasil)</a> ·
  <a href="docs/i18n/fr/README.md">Français</a> ·
  <a href="docs/i18n/de/README.md">Deutsch</a> ·
  <a href="docs/i18n/it/README.md">Italiano</a> ·
  <a href="docs/i18n/tr/README.md">Türkçe</a></p>

<p align="center"><strong>Lossless BF16 weight compression &amp; inference runtime — bit-exact weights, ~33% less VRAM, faster decode</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/amafloat/"><img src="https://img.shields.io/badge/PyPI-pip%20install%20amafloat-3775A9?style=flat-square&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#vulkan-engine"><img src="https://img.shields.io/badge/Vulkan-1.2-AC162C?style=flat-square&logo=vulkan&logoColor=white" alt="Vulkan 1.2"></a>
  <a href="#metal-engine"><img src="https://img.shields.io/badge/Metal-3%20(Apple%20Silicon)-000000?style=flat-square&logo=apple&logoColor=white" alt="Metal 3"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5 — from 4 GB laptops to Qwen3.5-9B on a 16 GB T4, Qwen4-35B-A3B and Muse Glimmer 1.5 30B</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Try it in the browser: prebuilt CUDA archive on Colab, compare BF16 and <code>--hz</code> on a free T4</sub>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#speculative-decoding">Speculative &amp; MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">Model Variants</a> ·
  <a href="#diffusion">Diffusion &amp; ComfyUI</a> ·
  <a href="#speech">Speech</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="docs/serving.md">Server</a> ·
  <a href="docs/older-gpus.md">Older GPUs</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

**AmaFloat** is a lossless compression codec and multi-backend inference runtime for BF16 LLMs and diffusion models written in pure Rust, CUDA, Vulkan, and Metal: **bit-identical outputs, ~33% less VRAM, faster decode**.

Each BF16 weight gets only the bits its exponent actually needs instead of a flat 16 bits. Weights stay Huffman-coded in VRAM and are decoded on the fly in registers inside the GEMV kernel — with zero calibration data, zero perplexity loss, and zero quantization error.

- 🎯 **Bit-exact lossless BF16 (~67% size).** Compresses weights to **66.9–67.7%** of their BF16 size in `.amaf` (CRC-32 per tensor; files are v3, and v4–v6 only when [hidden quantization](docs/hidden-quantization.md), a delta against a base model or packed quantized weights need it) with a **SHA-256 bit-identical** roundtrip, zero perplexity loss, and no calibration dataset.
- 🚀 **Faster decode — and models that didn't fit now run at full speed.**
  - **RTX 5080 16 GB:** **+16.8% to +27.2%** faster on 4B–7B models in VRAM (`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, saving **2.0–3.7 GiB**), and **×15.0 to ×27.1** on 8B–9B models by keeping all weights in VRAM instead of spilling (`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB:** **Gemma 4 E2B** runs losslessly at **42.5 tok/s** in `3144 MiB` (BF16 needs `4384 MiB` for weights alone and cannot fit); **LFM3-1.7B** runs **+23.3%** faster in the megakernel (`47.2 → 58.2 tok/s`) and **×16.7** faster in `mistral.rs` by keeping all 24 layers on GPU.
  - *Honest boundary:* tiny 0.6B models can be ALU-bound on very fast or low-ALU GPUs (`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4) — the biggest speedups come on 1.7B+ models or whenever VRAM is tight.
- ⚡ **Full lossless acceleration stack.** **Speculative decoding (`--spec` / `--mtp`)** reaches **×2.5–×2.7** (`102 → 277 tok/s` on Qwen3.5-0.8B code edits, byte-identical output), **lossless KV cache (`--kvz`)** trims KV VRAM to **0.77–0.81×**, and **MoE expert caching (`--expert-cache`)** runs 114 GB **Qwen4-35B-A3B** at **57.1 tok/s** (**×2.6**) on a 32 GB GPU budget.
- 🎨 **Bit-identical diffusion in `diffusers` & ComfyUI.** Drop-in `amafloat-torch` saves **−280 MiB** on SANA 600M (`+0.7%` step at 2048²) and **−896 MiB** peak VRAM on Wan2.1 1.3B on a 4 GB card, with adaptive VRAM budgeting (`set_budget`).
- 🗣️ **Speech on a 4 GB laptop.** Qwen3-TTS speaks 10 languages through `amafloat-tts` or the OpenAI speech API; the 1.7B model runs at **1.8× real time** where BF16 does not fit ([more](#speech)).
- 🌐 **One-line install & broad ecosystem.** `pip install amafloat` (Vulkan on Windows & Linux), portable CUDA megakernel (`sm_75+`), Metal 3 for Apple Silicon, OpenAI / Ollama / Anthropic API server (`amafloat serve`), `mistral.rs --isq amaf`, and pure-Rust `.amaf` codec (`amafloat-core`, zero ML/GPU dependencies).

---

<a id="quick-start"></a>

## 🚀 Quick Start

Install [AmaFloat from PyPI](https://pypi.org/project/amafloat/) and start a terminal chat. The PyPI wheels bundle the **Vulkan** engine for **Windows x64** and **Linux x86-64 (glibc 2.39+)** — no Rust compiler or CUDA toolkit required (just a Vulkan GPU driver and `curl`).

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Replace the example with **any compatible Hugging Face model ID, shortcut (`amafloat models`), or local directory**. On the first Hub run, AmaFloat downloads ready-made `.amaf` weights if available, or downloads BF16 `.safetensors` and losslessly compresses them shard by shard into the local cache (`~/.amafloat/models`).

Type a message and press Enter. Use `/clear` to start a new conversation or `/exit` to quit.

### Start an OpenAI / Ollama / Anthropic API server

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Point any OpenAI client to `http://127.0.0.1:8080/v1` (the same server also handles Ollama `/api/chat` and Anthropic `/v1/messages`).

> [!TIP]
> **Want the CUDA megakernel (`--mtp`, `--offload`, `--bit-split`, several GPUs, maximum NVIDIA throughput)?** Build from source with `cargo build --release -p amafloat-cli -p amafloat-engine` — see [Source builds](docs/cli.md#source-builds).
>
> 🕰️ **GTX 1060 or another older card?** See what fits and how to run it: [Old GPU, full-precision weights](docs/older-gpus.md).
>
> 🧟 **Even Fermi runs.** A GT 730 from 2010, with no Vulkan and no CUDA, chats at 18 tok/s on full-precision BF16 weights: [OpenGL backend](docs/older-gpus.md#opengl).
>
> **[CLI package guide](docs/cli.md)** · [Standalone ZIP downloads](https://github.com/AmaLS367/AmaFloat/releases/latest) · [Server & clients guide](docs/serving.md) · [vLLM plugin](docs/vllm.md) · [Text to speech](docs/speech.md) · [Diffusion & ComfyUI](docs/diffusion.md) · [Hidden quantization](docs/hidden-quantization.md)

---

### Backend Support

| Backend | Status | Notes |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Supported | Persistent megakernel (`amafloat-run` / `amafloat-serve`), speculative decoding (`--spec` / `--mtp` / `--dflash`; `--spec` / `--dflash` also on Vulkan), and `mistral.rs --isq amaf`. One build runs on any NVIDIA GPU from Turing up (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx) via `sm_75` PTX (`sm_70` V100 untested with CUDA 12). **Pascal** (GTX 10xx, P100) has its own build: [`sm_60` with CUDA 12](docs/older-gpus.md), 🧪 not run on such a GPU yet. |
| **Vulkan** (`1.2`) | ✅ Supported | Powers `pip install amafloat` & standalone ZIPs (`--backend vulkan` on AMD, Intel, NVIDIA): Llama-like, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, Qwen4 MoE with host-visible experts; BF16, `--hz`, `--kvz`, batched prefill, snapshots ([details](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ Supported | Apple Silicon (`--backend metal`): same engine and generated MSL kernels (`ops.comp` → SPIR-V → MSL), all Vulkan models and options ([details](#metal-engine)). On an M3 Max BF16 and `--hz` give identical logits ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). Not tuned for speed yet. |
| **OpenGL** (`4.3`) | ✅ Supported | Linux, `--backend opengl`, source build: GPUs with no Vulkan and no current CUDA. Llama-like models in BF16 (no `--hz`). A GT 730 from the Fermi family runs SmolLM2-135M at 18 tok/s ([guide](docs/older-gpus.md#opengl)). New, meant for very old GPUs. |
| **CPU** | ✅ Supported | `mistral.rs --cpu --dtype bf16 --isq amaf` (~46% RAM reduction over shared `HgemvLayout`), `amafloat-run --engine candle --cpu`, and `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ Supported | `amafloat-torch` (`crates/amafloat-torch`, `import amafloat`) + [`comfyui/`](comfyui) nodes for `diffusers` / Wan2.1 / SANA ([details](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 Benchmarks

Unless otherwise noted, maintainer GPU measurements were taken on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, ~172 GB/s measured peak, 40 W power cap)**.

> [!TIP]
> **Measure it on your machine:** run `python3 scripts/benchmark.py` (GPU or CPU-only, one command) and share the result. Full community submissions: [docs/community-benchmarks.md](docs/community-benchmarks.md).
>
> **Want another model?** [Request its compression / benchmarks](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml): just type the model name.

### RTX 5080 16 GB (4B–9B): Faster in VRAM, ×15–×27 When BF16 Spills

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/rtx-5080-benchmarks-dark.svg">
  <img src="docs/assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB community benchmarks: total VRAM and decode speed, BF16 vs AmaFloat --hz, for Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B and Qwen3.5-9B" width="900">
</picture>

Batch 1 greedy decode, 400 tokens, Windows 11 ([community runs #4–#9](docs/community-benchmarks.md#rtx-5080-4b-9b)):

| Model | BF16 Decode | `--hz` Decode | Speedup | VRAM Δ | Logits vs BF16 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | identical |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | identical |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(spills)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(spills)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(spills)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### Lossless Weight Compression (`.safetensors` → `.amaf`)

<p align="center">
  <img src="docs/readme/compression.webp" width="960" alt="BF16 .safetensors weights compressed to .amaf: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, SHA-256 bit-identical roundtrip">
</p>

| Model | BF16 Size | `.amaf` Size | Ratio | Roundtrip Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Bit-identical (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Bit-identical |

Full disk compression table (up to **Qwen4-35B-A3B**: `113.647 → 76.309 GB`, **67.1%**; **Muse Glimmer 1.5 30B**: `59.553 → 40.126 GB`, **67.4%**): [docs/model-benchmarks.md#size-on-disk](docs/model-benchmarks.md#size-on-disk).

> [!TIP]
> **8-bit (`FP8` / `INT8`), arbitrary bit widths (`1..=64`), & hidden quantization**: `.amaf` handles every `.safetensors` dtype (`~82.6%` on `FP8 E4M3`, `~88.3–89.0%` on `INT8`, per-tensor CRC-32; see [docs/varbit-and-8bit.md](docs/varbit-and-8bit.md)) and automatically detects dequantized grids (`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`) and BF16-in-F32 weights (`57–71%` saved on fully quantized checkpoints; see [docs/hidden-quantization.md](docs/hidden-quantization.md)). Files that need no newer encoding stay v3.

<a id="mistralrs"></a>

### End-to-End in `mistral.rs` (`--features cuda`, without `flash-attn`)

Integrated as `IsqType::AmaFloat` (`--isq amaf`), compressing linear projections and tied embeddings while automatically falling back to `UnquantLinear` for incompatible shapes/dtypes.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 skipped, CUDA Graphs active)

<p align="center">
  <img src="docs/readme/mistral-qwen.webp" width="960" alt="Qwen3.5-0.8B in mistral.rs: 512 MiB less VRAM, 420 MiB more free, 2.2–2.6x KV cache context, decode 6.8% faster">
</p>

| Metric | Pure BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Delta |
| :--- | :--- | :--- | :--- |
| **VRAM occupancy (startup)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **Free VRAM after startup (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Auto KV cache budget** | `48 MiB` (`4,096` tok) | `107–127 MiB` (`9,056–10,784` tok) | **×2.2–2.6 context** |
| **Decode (`bench`, 128 tok @ d4, 3 iters)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % faster** |
| **Prefill / TTFT (`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (temp unpack) |
| **Prefill / TTFT (`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (temp unpack) |

#### LFM3-1.7B (`3.3 GB` BF16 — 4 GB VRAM Fit Showcase)

<p align="center">
  <img src="docs/readme/mistral-lfm3.webp" width="960" alt="LFM3-1.7B on a 4 GB GPU: BF16 offloads 6 of 24 layers to CPU, AmaFloat keeps all 24 on GPU, decode 16.7x faster">
</p>

| Metric | Pure BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Delta |
| :--- | :--- | :--- | :--- |
| **Fits 100% on 4 GB GPU (24/24 layers)** | **No** (`3439 MiB`, `0 MiB` left for KV) | **Yes** (`ISQ AmaFloat x154`, all 24 on GPU) | **Fits in 4 GB** |
| **VRAM occupancy (24 layers on GPU)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **Free VRAM after startup** | `0 MiB` (cannot launch all-GPU) | `1345 MiB` (with `16 MiB` KV / `512` ctx) | **+1345 MiB** |
| **Working layer placement** | `18 GPU + 6 CPU` (auto-offload) | `24 GPU + 0 CPU` | **Zero CPU offload** |
| **Decode (`bench`, 64 tok @ d4, 2 iters)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 faster** |
| **Prefill / TTFT (`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 faster** |
| **Prefill / TTFT (`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 faster** |

> [!NOTE]
> **Accuracy in `mistral.rs`**: `dequantize_w()`, `M > 1` cuBLAS matmul, and `embedding_forward` are verified **bit-for-bit identical** to BF16 in `mistralrs-quant` CUDA tests. Greedy factual decoding matches word-for-word; long greedy continuations can only diverge on near-tied logits due to BF16 FMA summation order differences between `hgemv` and `UnquantLinear`'s `gemv`/cuBLAS.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Qwen3.5-0.8B on Intel Core i5-11400H, 6C/12T)

<p align="center">
  <img src="docs/readme/cpu.webp" width="960" alt="Qwen3.5-0.8B on CPU: 46% less RAM, same decode speed">
</p>

Measured with `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` (`ISQ AmaFloat x187`); memory sampled via `/proc/<pid>/status` (`--prompt-len 16 --gen-len 16`). End-to-end `mistral.rs --cpu` cuts steady-state RAM by **~46%** at the same decode speed (whereas in isolated `amafloat bench`, decoding on the fly trades speed — `−79%` to `−84%` vs a vectorized AVX2+FMA memory-bandwidth BF16 GEMV — for `~31%` smaller weights; see [community CPU results](docs/community-benchmarks.md#cpu-results)).

| Metric | Pure BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Delta |
| :--- | :--- | :--- | :--- |
| **Steady-state RSS (loaded / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **Load peak RSS (`VmHWM`, transient)** | `~3.88 GiB` | `~3.92 GiB` | Transient during ISQ encoding |
| **TTFT / Prefill (`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % slower (temp unpack) |
| **Decode (`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Same decode speed |

<a id="megakernel"></a>

### Standalone Persistent Megakernel (`amafloat-run --hz`)

<p align="center">
  <img src="docs/readme/megakernel.webp" width="960" alt="Earlier standalone megakernel benchmark with Huffman-coded weights"><br>
  <em>Earlier run. The table below uses the <a href="docs/model-benchmarks.md#rtx-3050">RTX 3050 benchmark suite</a>.</em>
</p>

Qwen3.5-0.8B decode, batch 1, BF16, RTX 3050 Laptop 4 GB (~172 GB/s measured peak):

| Engine | tok/s | ms/token | Of BF16 Memory Roofline |
| :--- | :--- | :--- | :--- |
| candle reference | `58.1` | `17.2` | 51 % |
| per-op CUDA kernels + CUDA graph | `93.6` | `10.7` | 82 % |
| persistent megakernel (`amafloat-run` default) | `101.9` | `9.81` | 89 % |
| **megakernel, Huffman-coded weights in VRAM (`--hz`)** | **`121.2`** | **`8.25`** | **Above the BF16 roofline** |

- **Roofline**: 1.505 GB of weights read per token / 172 GB/s = 8.75 ms; DeltaNet states add ~36 MB of `f32` reads and writes per token (8.96 ms, of which the megakernel reaches 91%). Mean of 3 interleaved rounds × 400 tokens, 2026-12-18.
- **Bit-exactness & VRAM (`--hz`)**: Logits and 400-token greedy text are bit-identical to BF16; VRAM `1640 → 1192 MiB` (matrices `1434 → 989 MiB` with the default HZ2 layout), **+19.0% decode speed** (`101.9 vs 121.3 tok/s` in the [benchmark suite](docs/model-benchmarks.md#rtx-3050)).
- **WikiText-2 perplexity** (`wiki.test.raw`, 2047 tokens): `12.6243` megakernel, `12.6243` `--hz`, `12.6377` per-op, `12.6363` candle (`10.8164` in [model-benchmarks.md](docs/model-benchmarks.md#rtx-3050) scores the first 1023 tokens).

---

### Supported Models (CUDA, Vulkan & Metal)

One engine stack runs all major open-weight architectures — BF16, `--hz` (compressed in VRAM), `--kvz` (compressed KV cache), and batched prefill — with bit-identical logits to BF16 (Dory 2.0: `--hz` and batched prefill on CUDA, no `--kvz` yet):

| Family | `model_type` | Key Architecture Features | Measured Highlights |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm (incl. grouped RMSNorm), GQA, RoPE (`default` / `linear` / `llama3`), optional q/k/v bias & q/k norm, sliding window, SwiGLU, native `K % 256 ≠ 0` | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B (`10344 MiB`) & Qwen3-8B (`11528 MiB`) fit losslessly |
| **Qwen3.5** | `qwen3_5*` | Hybrid Gated DeltaNet + gated attention, optional MTP head (`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Qwen3.5 layers with a range run twice per token (shared weights, own caches per pass), two residual streams mixed by hyper-connections, YaRN RoPE, optional MTP head (`--mtp`) | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `8.3 tok/s` in `12754 MiB` (BF16 does not fit); same greedy token as the model's own code on 64 of 64 steps |
| **Dory 2.0** | `dory2` | Looped hybrid: 24 of 52 single-block layers run up to 4 times per token (shared weights, own states per pass), Gated DeltaProduct, attention and ReLU² MLP blocks, per-pass modulation. CUDA, one GPU; no `--kvz` or speculative decoding yet | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, bit-identical logits (`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | Gated short-conv (width ≤ 8), per-head sigmoid attention gate, partial-rotary/sliding layers, sandwich norms | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4 (dense)** | `gemma4` | GeGLU, sandwich norms, q/k/v RMSNorm, sliding (`head_dim 256`) + global (`head_dim 512`, proportional RoPE), shared KV, per-layer inputs in pinned host RAM, logit softcap | **RTX 3050 4 GB:** **Gemma-4-E2B-it** `42.5 tok/s` in `3144 MiB` (BF16 needs `4384 MiB` weights & doesn't fit)<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | Fused `qkv_proj` / `gate_up_proj`, partial rotary, LongRoPE (short/long factors), `head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, bit-identical logits |
| **Nanbeige 4.3** | `nanbeige` | Looped Llama layers (`num_loops` passes/token, shared weights, KV cache per pass) | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB` (`−2.2 GB`), bit-identical logits |
| **Qwen4 MoE** | `qwen4_moe*` | 40 layers (DeltaNet + QSA sparse attention), 4 hyper-connection streams, 256 routed experts (top 8), n-gram embeddings | **L40S (32 GB budget):** **Qwen4-35B-A3B** `57.1 tok/s` with `--expert-cache` (**×2.6** vs static) |
| **Muse Glimmer 1.5** | `muse_glimmer` | Dense 52 layers (sliding-window RoPE + global NoPE, 3:1), per-channel sigmoid attention gate, weightless q/k norms, sandwich `(1 + w)` norms, normed embeddings, hidden 6656, logit multiplier + softcap | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** `17.6 tok/s` in `38551 MiB` (BF16 needs `54747 MiB` and doesn't fit)<br>**A100 80 GB:** BF16 `25.8` vs `--hz` `24.7 tok/s`, `−16064 MiB` |

All RTX 3050, T4, and L40S numbers side by side: [docs/model-benchmarks.md](docs/model-benchmarks.md).

<details>
<summary><strong>Megakernel implementation details &amp; current limits</strong></summary>

- **Stream layout v2 (HZ2, default) + `L2::128B` prefetch**: the CUDA megakernel decodes rows in pairs (forward + backward from the same region, each pair with its own height) and uses `L2::128B` prefetch hints on `sm_75+` (`HZ_L2B=0` disables). Compared to v1 (`AMAF_HZ2=0`), weights shrink ~2% (Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) and load ~9% faster with bit-identical logits; on T4 Qwen3-4B `--hz`, `L2::128B` cut DRAM reads `7.87 → 7.49 GB/tok` (`26.3 → 26.8 tok/s`). See [research/hz2/README.md](research/hz2/README.md).
- **Native `K % 256 ≠ 0`** (SmolLM2 hidden 960, Qwen2.5 hidden 896): `HgemvLayout` numbers 8-value chunks consecutively and rotates lanes so no zero padding is stored (`mega_hz_anyk`). The engine estimates decode windows and picks native or zero-padded K (`AMAF_HZ_KPAD=0/1` forces it): Qwen2.5-0.5B goes native (earlier padded vs native check: `147.7 → 158.2 tok/s`, `870 → 806 MiB`; current suite: `174.3 tok/s`, `776 MiB`); SmolLM2 stays padded.
- **Decode attention over idle blocks**: when there are fewer heads than megakernel blocks, each head's keys are split over several blocks, into the same number of parts with and without `--kvz` (the rounding of the sums follows it). Qwen3-0.6B at ~3.6k context: `13.5 → 11.0 ms/token`.
- **Not yet supported**: Gemma 4 MoE / `attention_k_eq_v` variants, `head_dim` other than 64 / 96 / 128 / 256 (plus 512 for Gemma 4 global attention), `yarn` RoPE for Llama-like models, `hidden_size > 4096`, 8-bit weights and `--no-mega` for Llama-like models.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ Speculative Decoding (`--spec`) & MTP (`--mtp`)

The CUDA megakernel includes a **T-token verify path (`SPEC_T = 4`)** across Llama-like models, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer, and Qwen4 MoE (BF16, `--hz`, `--kvz`, and split-K). Every GEMV reads or decodes its weights once for all candidate tokens while keeping the exact decode summation order — so **greedy output stays byte-identical** to plain decoding. `amafloat-serve` speculates on **sampled requests** too: every token is drawn from the exact logits, and a draft counts only if it is the token drawn, so the same seed gives the same text.

- **`--spec` (Prompt Lookup)**: zero-overhead n-gram drafting from the current context with automatic EMA backoff on low acceptance. Works on every supported model but Dory 2.0.
- **`--mtp` (Multi-Token Prediction, Qwen3.5 and SenseNova-Loop)**: loads the model's built-in `mtp.*` head (implied `--spec`; BF16 and `--hz`, not `--kvz`) to draft multi-token continuations across free text, summaries, and code.
- **`--dflash <dir>` (DFlash 2 draft model)**: runs, on CUDA or `--backend vulkan`, a [DFlash 2](https://github.com/z-lab/dflash) block-diffusion drafter (e.g. [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), as `.amaf` or `.safetensors`) next to a Llama-like, Muse Glimmer or Qwen4 target (e.g. [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant); these two on one GPU; the drafter uses the target's own embedding and `lm_head`, and with `--hz` most of its matrices stay compressed on CUDA); it reads the target's hidden states from the megakernel and drafts a block of 7 tokens, of which the 4-token verify checks 3 (implied `--spec`; BF16 and `--hz`, not `--kvz`).
- **`--assistant <dir>` (Gemma 4 assistant)**: Google's small draft model ([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)) next to Gemma 4 on one CUDA GPU. It attends to the target's own KV cache, takes about 0.4 ms per draft, and its confidence decides whether a step checks 0, 1 or 3 drafts (implied `--spec`; BF16 and `--hz`, not `--kvz` or `--bit-split`).

Measured on **RTX 3050 Laptop (4 GB)**, greedy decoding, **byte-identical output**:

| Model & Mode | Workload | Baseline | Speculative | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Code edit | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | Repeated list | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | Code edit / Repeated list | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Code edit | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | Code edit | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Story / Summary / Code / Code edit | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Story / Summary / Code / Code edit | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **up to ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | Story / Explanation / Code | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

**Sampled requests** through `amafloat-serve` on the same GPU (`top_p 0.95`, up to 300 tokens, one run each, **same text as without speculation**):

| Model & Mode | Workload | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | Story | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | Code | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | Code edit | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | Story | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | Code | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | Code edit | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | Story | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | Code | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | Code edit | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**Nanbeige4.3-3B on a T4** (`.amaf`, 400 tokens), prompt lookup and DFlash 2 measured separately against plain decoding:

| Target | Workload | Plain | `--spec` (prompt lookup) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | Chat / Code / Math | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | Chat / Code / Math | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

Details, costs per cycle and the 8-token verify probe: [Nanbeige4.3-3B with DFlash 2](docs/model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # greedy and sampled API requests
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ Under Half the Weight VRAM, Same Output (`--bit-split`)

`--bit-split` keeps only the top bits of every weight in VRAM, **43–44 % of the BF16 size**, and moves the other bits to host RAM. The truncated model in VRAM drafts the next tokens, then the exact model checks all of them in one pass. Every token comes from the exact weights, so the greedy output is **bit-identical** to a normal run.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | Mode | Weights in VRAM | Peak VRAM | Decode | Bit-identical |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | does not fit | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | does not fit | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **Reading the numbers:** at the same peak VRAM, Qwen3-0.6B decodes **×2.2 faster** than with `--offload` over PCIe, because one trip over the bus checks up to 12 tokens. On these prompts 77–97 % of the drafts were right; a wrong one costs time, never accuracy.
- **When to use it:** when the model does not fit with `--hz`. If it fits, `--hz` is faster.
- **Less VRAM still:** `--bit-split grid` keeps a coarse grid of the weights in VRAM, **34 % of the BF16 size** (`grid-small`: 30–31 %), with the same exact output. Qwen3-0.6B peaks at `1126 MiB` and decodes at 65 tok/s, Gemma 4 E2B at `1930 MiB` and 21 tok/s: 15–18 % slower than `--bit-split` in the same runs, with 40 % more host RAM ([numbers](docs/cli.md#smaller-still---bit-split-grid)).
- **💎 Gemma 4 E4B on a 4 GB laptop:** 8.7 GiB of BF16 weights run with `--bit-split grid` at 10.4 tok/s, with 3.0 GiB of page-locked host RAM ([numbers](docs/cli.md#smaller-still---bit-split-grid)).
- **What it costs:** this moves bits, it does not compress better. Host RAM holds half a byte per weight, page-locked: `284 MiB` for Qwen3-0.6B, `1.1 GiB` for Gemma 4 E2B. Prompts take about 1.4× as long as in BF16.
- **In the API server:** sampling, structured output, tool calls and logprobs work, with the answers of the BF16 server for the same seed. The draft guesses with a copy of the request's sampler: Qwen3-0.6B gives 80 tok/s greedy, 59–69 at temperature 0.6 and 45 at 1.0.
- **Scope:** one CUDA GPU, one request at a time, every dense model: attention-only ones, LFM3, Qwen3.5, and the looped Nanbeige, SenseNova-Loop and Dory 2.0. Qwen4 MoE has `--expert-cache` instead. On a T4, Dory 2.0 4B takes 2665 MiB of weights with `grid` instead of 7666 ([numbers](docs/cli.md#bit-split-recurrent)). Unsupported combinations stop with an error. Details: [docs/cli.md](docs/cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong>How <code>--bit-split</code> works</strong></summary>

- **In VRAM:** sign, exponent and the top 3 of 7 mantissa bits. The sign and the high exponent bits are Huffman-coded as with `--hz`. The draft fills the missing bits with the middle of their range.
- **In host RAM:** the low 4 mantissa bits. For a check they go to the GPU in chunks, are joined with the bits in VRAM into the original BF16 weights, used and dropped.
- **Exact by construction:** the check runs the BF16 kernels with the same summation order as a normal run, so the logits match bit for bit and not just the tokens.
- **Checked:** every BF16 bit pattern survives the split; tokens and all logits compared on five real models and on synthetic ones with many rejected drafts. Gemma 4 E2B was compared with `--hz`, since its BF16 weights do not fit. Gemma 4 E4B was not compared with a reference run; it uses the same code.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 Large MoE on Consumer Hardware: Qwen4-35B-A3B

**Qwen4-35B-A3B** (40 layers, 256 routed experts top-8, n-gram embeddings) takes **114 GB in BF16** (`76.3 GB` as `.amaf` on disk). AmaFloat keeps shared layers in VRAM, streams only the 8 active experts per layer from host RAM over PCIe, and with **`--hz`** compresses routed experts to **73%** (`61440 → 44920 MiB`) — cutting host RAM by **17 GiB** and boosting decode by **+45%** (`15.3 → 22.3 tok/s`) on a 32 GB GPU budget (`--expert-vram 24000`).

Adding **`--expert-cache`** turns the expert VRAM budget into a dynamic hot-expert cache over DMA: **89.8%** of expert selections hit VRAM, pushing decode to **`57.1 tok/s` (×2.6)** with identical output. On CUDA each expert is kept once, in VRAM or in host RAM: **`22217 MiB`** of host RAM at that budget instead of `44920 MiB`, for about 2% of the speed. With all experts in host RAM, the model runs in just **`4129 MiB` VRAM** (`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qwen4-benchmarks-dark.svg">
  <img src="docs/assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B on an L40S: host RAM used by the routed experts and decode speed for BF16 and --hz expert placements" width="900">
</picture>

Full placement & prefill benchmarks: [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 The same model on a 4 GB laptop

On an **RTX 3050 4 GB with 16 GB of RAM** the experts are streamed from the NVMe SSD, the hottest ones cached in RAM and VRAM, and the next layer's experts read ahead: **about 7 tok/s**, no quantization (CUDA build from source).

```bash
python3 scripts/run_qwen4.py   # picks the settings for your GPU and RAM
```

How it works, measurements and limits: [Big models on a 4 GB laptop](docs/big-models-laptop.md#qwen4).

### 🎬 Video with sound on the same laptop

**MiniMax H3 pruned** and its 32B text encoder, **91.7 GB in BF16**, make a 5-second clip with sound (960×544) in **about 11 minutes** in ComfyUI: no quantization, a 4-step turbo LoRA, the weights read from the SSD. Workflow and measurements: [Big models on a 4 GB laptop](docs/big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ Lossless KV Cache (`--kvz`)

`--kvz` compresses K and V cache rows **bit-exactly** on the fly (`1.5 × head_dim + 8` bytes per row instead of `2 × head_dim` → **0.77–0.81×** KV VRAM; 0.84× on Muse Glimmer), with an on-demand overflow pool for rare outliers. Supported across **CUDA, Vulkan, and Metal** on Llama-like models, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer, and Qwen4 (not Dory 2.0).

| Model | Context | KV Cache (BF16 → `--kvz`) | Ratio | Decode Impact | Overflow Pool |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok` (~3.9k ctx) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%` (`27.18 → 27.19 ms/tok`, ~3.9k ctx) | `0.05 MiB` |

<details>
<summary><strong>How <code>--kvz</code> works &amp; per-model details</strong></summary>

- Each row stores one byte of sign + mantissa and a 4-bit exponent code relative to the row's largest exponent, plus an 8-byte header with up to 3 escaped exponents; rows with more escapes go raw into an overflow pool that grows on demand (a prefill chunk that runs out is rerun after growth).
- Batched prefill writes a bit-identical cache to BF16. Decode attention fetches and decodes each K/V row once per pair of GQA query heads and splits keys across blocks. Since 0.3.0 the split is the same with and without `--kvz`, so the logits are bit-identical; before that the summation order could differ (`|ΔPPL| ≤ 0.2%`).
- At `8192` context on RTX 3050, Qwen3.5-0.8B (`head_dim 256`, `0.77×`) drops `96 → 74 MiB` and decodes `12.66 → 11.15 ms/tok` at ~6.7k tokens (KVZ splits keys over idle blocks). On Qwen4 (also with `--kv-host`), QSA writes and decodes only selected KVZ rows.

</details>

---

<a id="cachez"></a>

## 💬 Compressed Conversation Cache (`--cachez`)

`amafloat-serve` keeps earlier chats in host RAM, so coming back to one skips its prefill. `--cachez` stores them **bit-exactly in about ⅔ of the space**: `--cache-ram` holds 1.5× as many chats, and a restored chat continues with the same tokens and logits. It compresses KV rows and recurrent states (Gated DeltaNet, short convolutions) on every engine with a conversation cache: CUDA, Vulkan and Metal.

| RTX 3050 Laptop, i5-11400H | Cached chat | RAM per chat (plain → `--cachez`) | Ratio | Decode | Extra time to switch chats |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (DeltaNet + attention) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B** (attention only) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **What compresses:** KV rows to **0.65×**, Gated DeltaNet states (18 MiB per Qwen3.5-0.8B chat, however short) to **0.73–0.74×**.
- **What it costs:** a saved chat is compressed in the background, on low-priority threads, and can be restored before that is done. Only decompression is left to wait for when you come back to a chat. The first half second of an answer after a switch, while the previous chat is being compressed, can decode up to 3 % slower (the table shows exactly that part: 48 tokens). Until they are compressed, up to two saved chats take their full size on top of `--cache-ram`.
- **With `--kvz`:** both work together, so the live chat takes less VRAM and the saved ones less RAM. `--kvz` rows are saved as plain rows and encoded again on restore. On Qwen3.5-0.8B, coming back to a chat of 1.0k–2.7k tokens takes 0.10–0.13 s with both.
- **Checked:** SHA-256 of every state after save → compress → restore, and all logits of a 200-token greedy run on Qwen3.5-0.8B with ten evictions in the middle, in BF16 and `--hz`, with and without `--kvz`.

<details>
<summary><strong>How <code>--cachez</code> works</strong></summary>

- **KV rows:** the exponent relative to its channel's mean, the sign relative to the channel's usual one and the top mantissa bit are rANS-coded; the context is the shape of the channel's distribution. The other six mantissa bits look random and are stored as they are.
- **DeltaNet states:** a state is a decaying sum of outer products, and in some layers it is close to low rank. Each 128 × 128 matrix is stored either as quantized low-rank factors plus the exact integer distance to every value, or as exponents predicted from row and column scales, whichever is smaller.
- **Safety:** every piece carries a CRC-32. If one does not match, the server drops that entry and runs the prompt again.
- **Not in VRAM:** the live states stay raw. A fixed-size format would save about 2 MiB of a 1.5 GB model, and the kernel updates the state in place, so a value that did not fit could not be recovered.

</details>

---

<a id="variants"></a>

## 🧬 Model Variants (`--base`, `--variant`)

An edited copy of a model (abliteration and other low-rank edits) costs almost nothing on disk and a fraction of the model in VRAM. Both are **bit-exact**: the delta restores the derived `.safetensors` byte for byte.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | Without variants | With variants |
| :--- | ---: | ---: |
| Second model on disk | `3.458 GB` | **`17.2 MB`** |
| Weights of both in VRAM (`--hz`) | `4500 MiB` (does not fit 4 GB) | **`2805 MiB`** |
| Decode, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **Disk:** tensors equal to the base's are references; an edited matrix is stored as a rank-1 factor pair plus the exact correction per weight. 242 of the 286 tensors are identical here, 44 are deltas; encoding takes 13 s.
- **VRAM:** identical tensors are loaded once; only the edited matrices get their own compressed copy. The kernels are unchanged, and the variant's output equals the derived model's own run.

> [!NOTE]
> A delta pays off when the edit is low-rank. An ordinary fine-tune changes every weight independently, so `compress --base` then stores those tensors as usual. `--variant` is for LFM3 on the CUDA megakernel, without `--kvz`, `--spec`, `--parallel` or `--gpus`.

---

<a id="diffusion"></a>

## 🧩 LoRA, DoRA & Heretic on Compressed Models (`amafloat mod`)

Apply LoRA, rsLoRA, DoRA, IA³, Heretic, delta or replacement weights to an `.amaf` model without unpacking it: merged into a new
model, or as an overlay beside it.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

Weights the modification does not touch keep their exact bits, and an overlay gives the same bits as a merge.
Guide and measurements: [docs/modifications.md](docs/modifications.md).

---

## 🎨 Diffusion Models: `diffusers` & ComfyUI

**`amafloat-torch`** keeps BF16 weights of any PyTorch `Linear`, `Conv`, or `Embedding` layer Huffman-coded in VRAM (~69% of BF16) and prefetches/decodes each group on a side CUDA stream right before execution — producing **bit-identical latents and byte-identical PNGs**. Use **`set_budget()`** to keep the hottest layers decoded in BF16 whenever free VRAM allows.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/diffusion-benchmarks-dark.svg">
  <img src="docs/assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: denoiser weights in VRAM and peak VRAM while generating, BF16 vs AmaFloat, for SANA 600M in diffusers and Wan2.1 1.3B in ComfyUI" width="900">
</picture>

| Workload (RTX 3050 4 GB) | Denoiser VRAM | Peak VRAM | Step Overhead | Output vs BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%` (`+0.7%` at 2048²) | **Byte-identical PNG** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%` (`+1.0%` w/ 768 MiB budget) | **Bit-identical latents** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

Full `diffusers` API, `save`/`load`, ComfyUI nodes, and speed-vs-budget curves: [docs/diffusion.md](docs/diffusion.md) & [comfyui/README.md](comfyui/README.md).

<sub>🎨 Several LoRAs at once, stored losslessly compressed, with no VRAM for the inactive ones: <a href="docs/diffusion.md#lora">Multi-LoRA</a> (from <code>amafloat-torch</code> 0.3.0).</sub>

### Install the ComfyUI nodes

One command in the ComfyUI folder, nothing to compile ([Windows portable](comfyui/README.md#-install), [illustrated guide](comfyui/README.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### Community checkpoints for ComfyUI

[GavChap](https://github.com/GavChap) converted OpenMOSS-Team’s [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) and [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) to AmaFloat. Each checkpoint is 7.00 GB, down from 10.16 GB (31.18% smaller).

In GavChap’s tests, SFT produced pixel-identical images to the BF16 reference with and without LoRAs. See the [model card](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat) for setup instructions and verification details.

---

<a id="speech"></a>

## 🗣️ Text to Speech: Qwen3-TTS

**`amafloat-tts`** and **`/v1/audio/speech`** in `amafloat-serve` speak 10 languages with [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts), faster than real time on a 4 GB laptop. The weights stay Huffman-coded in VRAM. **The 1.7B model does not fit in 4 GB as BF16; compressed, it runs there at 1.8× real time.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speech-benchmarks-dark.svg">
  <img src="docs/assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: weights in VRAM and speed of Qwen3-TTS, BF16 vs AmaFloat" width="900">
</picture>

| Model (RTX 3050 4 GB) | Weights in VRAM | Speed, × real time | First audio | Output vs BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 ready voices | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **Byte-identical audio** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, a voice from your description | BF16 does not fit → `1982 MiB` | `1.8` | `414 ms` | **Byte-identical audio** (T4) |

Also ready: [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat) with the 9 voices and style instructions, and [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) / [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat), which **copy a voice from a short recording** (`--ref-audio`).

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 Listen on the model pages](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · Voices, server options and the comparison with the original: [docs/speech.md](docs/speech.md)

<sub><code>pip install -U amafloat</code> (0.4.0 or newer) installs <code>amafloat-tts</code> for Vulkan on Windows and Linux. Faster on NVIDIA under Linux: the CUDA programs in <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a>, which need the CUDA 13 libraries.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 Cross-Platform Backends: Vulkan & Metal

### Vulkan Engine (`amafloat-run --backend vulkan` / `pip install amafloat`)

Runs the fast engine's op list on **AMD, Intel, and NVIDIA** GPUs with the same GEMV summation order for BF16 and `--hz`, so their logits are bit-identical. Supports Llama-like models, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4 (dense), Muse Glimmer 1.5, and Qwen4 MoE (`--expert-vram`, `--expert-cache`, `--kv-host`), plus `--kvz`, batched prefill, and conversation snapshots.

| Model (RTX 3050 Laptop, Vulkan) | BF16 Decode | `--hz` Decode | Batched Prefill (`~2.3k` tok) | vs CPU ref (200 steps) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B** (`--hz` only) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | max \|Δlogit\| 0.94 (vs CUDA) |
| **Qwen4 MoE** (6-layer test) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Vulkan engine technical details &amp; device requirements</strong></summary>

- **Execution model**: every op of a token is one compute dispatch (`shaders/ops.comp`, reading an op table via buffer device addresses), recorded once into a command buffer with barriers between dispatches. On the RTX 3050 the CUDA megakernel remains faster (`127/147` vs `112/116` on Qwen3-0.6B, BF16/`--hz`) because dispatch barriers idle the GPU between ops.
- **Batched prefill**: prompts run in chunks up to 256 tokens (`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, lazy buffer growth starting at 16 tokens with automatic fallback, 16-entry LRU graph cache, `AMAF_VK_PREFILL=0` disables). On Intel UHD (TGL) prefill speeds up `10 → 28 tok/s` (534 tokens). A batched prompt rounds differently from a token-by-token one: when BF16 has no VRAM left for batching and `--hz` does, their logits can differ; with `AMAF_VK_PREFILL=0` on both they are bit-identical.
- **`--kvz` & snapshots**: bit-identical KVZ (`Gemma 4 E2B` at `--ctx 2048`: KV `36 → 27.6 MiB`; `Qwen3-0.6B` at 300 tokens: 109 KB overflow). Snapshots work on all models, with `--kvz` too.
- **Requirements**: Vulkan 1.2 with buffer device address, scalar block layout, 16-bit storage, `shaderInt64`, and subgroup size 32 (wave64 runs as two 32-lane clusters). `glslc` needed to build (`GLSLC=path`). `lavapipe` is unsupported. On AMD it runs but is not tuned yet: reports from a Strix Halo in [#25](https://github.com/AmaLS367/AmaFloat/issues/25) and a Radeon RX 9070 in [#48](https://github.com/AmaLS367/AmaFloat/issues/48). Intel UHD (TGL) runs correctly (`0.2 tok/s` on Gemma 4 E2B).
- **Validation**: `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan` (mirrored in `.github/workflows/vulkan-hw.yml`).

</details>

<a id="metal-engine"></a>

### Metal Engine (`amafloat-run --backend metal`)

> [!NOTE]
> Developed without a Mac: the generated MSL 3.0 is tested in a CPU emulator and the Metal host code is compiled for `aarch64-apple-darwin`. The first runs on real hardware (M3 Max, Qwen3-0.6B and Qwen3-8B) give identical logits for BF16 and `--hz`; `--hz` saves 28–30% of the weight memory but decodes at 35–42% of the BF16 speed ([results](docs/community-benchmarks.md#12-apple-m3-max)). Benchmarks & tuning are welcome!

Shares the exact same Rust engine (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) over `amafloat-gpu`'s `device.rs` API, with `ops.comp` compiled at build time (`glslc` → `spirv-cross --force-temporary` → MSL 3.0). On unified-memory Apple Silicon, all buffers use shared storage (zero-copy Qwen4 experts, `--kv-host`, and prefill scratch). Supports all Vulkan models and flags (`--hz`, `--kvz`, batched prefill, snapshots, `amafloat-serve`).

| Metal Path Verification (CPU MSL Emulator) | vs Reference (teacher-forced) | BF16 vs `--hz` | KVZ vs Plain KV |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | max \|Δlogit\| 0.28 (CPU ref), greedy identical | bit-identical | bit-identical |
| **Qwen3.5-0.8B** | max \|Δlogit\| 0.47, greedy identical | bit-identical | bit-identical |
| **Gemma 4 E2B** `--hz` | max \|Δlogit\| 0.63 vs CUDA megakernel | — | — |
| **Qwen4 MoE** (6-layer test) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | bit-identical | — |
| **2-layer synthetic suite** (Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | Full `cargo test` suite (`KVZ`, `--kv-host`, `--expert-cache`, prefill fallback, snapshots) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Metal emulator &amp; macOS build notes</strong></summary>

- Threadgroup memory is 32 KB on Apple GPUs (a matrix input staged as bf16 fits up to `K` = 15360; wider ones, such as the MLP of Muse Glimmer 30B, are staged in device memory). `AMAF_MTL_CORES` overrides guessed GPU core count; `AMAF_MTL_U64=1` selects 64-bit stream builds.
- Linux CPU emulator check: `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### Standalone GPU Kernels (`amafloat-gpu`)

The `mistral.rs` kernel set (`hgemv` + bias, `dequant_bf16`, `gather_rows`) and 8-bit `hgemv8` (`LB = 8 / 10 / 12`) implemented in Vulkan compute (GLSL → SPIR-V) and Metal (MSL) with bit-exact parity against `reference.rs`.

`gpu-bench` (Vulkan, RTX 3050 Laptop, Qwen3.5-0.8B layer-0 matrices — Huffman vs plain BF16):

| Matrix | BF16 | Huffman (Vulkan) | Vulkan Speedup | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us` (`71.5 us` at `--gps 32`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong><code>amafloat-gpu</code> commands &amp; hardware notes</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- Verified bit-exact on RTX 3050 (FTZ replica) and Intel UHD (TGL) iGPU (`DenormPreserve`). Intel UHD runs ~10× slower than BF16 due to SIMD32 register spills (333 spills).
- 8-bit (`LB = 10`, the default for FP8 / INT8): x0.58–0.62 vs plain 8-bit on Vulkan (x0.45 at `LB = 12`); CUDA x0.67–0.79. `AMAF_VK_STATS=1` prints pipeline stats.
- `AMAF_VK_PROFILE=1` writes a GPU timestamp after every step of the recorded decode and prefill graphs and prints, at exit, the time per kernel, the GPU vs wall time per token and the host gap between submissions (on Qwen4 also the host time spent reading PLE rows). `AMAF_VK_BARRIERS=0` drops the barriers between steps (all but those around the token state), which gives invalid output and is meant only to time their cost (RTX 3050, Qwen3-0.6B `--hz`: 118.8 → 131.5 tok/s).

</details>

---

<a id="how-it-works"></a>

## ⚙️ How It Works

Each BF16 value consists of an **8-bit high byte** (sign + top 7 of 8 exponent bits — highly skewed in trained neural networks) and an **8-bit low byte** (last exponent bit + 7 mantissa bits — near-uniform entropy).

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

In `mistral.rs` (`AmaFloatLayer`), weights remain compressed in VRAM and dispatch cleanly by operation:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Technical deep-dive: GPU layout, register decoding, batched prefill &amp; speculative verify</strong></summary>

- **Layout (`crates/amafloat-core/src/hgemv.rs` &amp; `hgemv2.rs`)**: canonical Huffman on the high byte (`≤ 8` bits → 256-entry shared-memory LUT), raw low byte. Rows grouped in `R = 4`, groups in slices, 4 independent bit streams per lane in word columns for coalesced loads. HZ2 (default in CUDA megakernel) pairs forward and backward streams with per-pair heights and `L2::128B` prefetch hints.
- **Decode loop & scheduling**: 64-bit left-aligned register buffer refilled one word ahead; FMAs preserve `dot8` evaluation order. Megakernel warps pull slices from an atomic work queue, warming the first slice into L2 before the grid barrier.
- **Random row access (embeddings)**: bit offsets every 4th group (~3.8 MB) in the megakernel, or O(1) slice seek + warp-per-row decode in `mistral.rs` (`amafloat_gather_rows`) with zero extra VRAM.
- **Register / power profile**: `128` registers, `2` blocks/SM, `0` spills. On the 40 W RTX 3050 Laptop, the decoder is ALU-bound (`~1360 MHz` vs `~1560 MHz` for BF16).
- **Batched prefill**: per-token op tables in chunks of `AMAF_PREFILL_T` (512; one decode of a matrix serves 2 chunks with `--hz`, one copy 4 with `--offload`); GEMVs become `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish`; `sm_80+` uses FlashAttention-2-style tensor-core attention (`fattn.cu`).
- **Speculative verify (`SPEC_T = 4`)**: decodes each weight once across 4 candidate tokens in the exact decode summation order; DeltaNet/conv rings snapshot and restore accepted states so greedy outputs stay byte-identical.
- **Microbenchmarking**: `gemv-bench hg` isolates Huffman vs BF16 (`x1.17–1.31` on RTX 3050); `--profile` with `-DHZ_TRACE` gives per-block timelines.

</details>

---

<a id="architecture"></a>

## 🏗️ Architecture & Repository Layout

| Component | Role |
| :--- | :--- |
| [`crates/amafloat-core`](crates/amafloat-core) | Pure-Rust (zero ML/GPU deps) Huffman, varbit (`1..=64` bits) & hidden-quantization grid codec (`rowint.rs`), `.amaf` container (v3–v6, reads v1 and v2; per-tensor CRC-32), safetensors reader, entropy stats, GPU layouts (`hgemv.rs`, `hgemv2.rs`), and rayon CPU GEMV / dequant / row gather (`cpu.rs`) |
| [`crates/amafloat-cli`](crates/amafloat-cli) | `amafloat` CLI: `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`, `mod` ([guide](docs/cli.md)) |
| [`crates/amafloat-mods`](crates/amafloat-mods) | Weight modifications (LoRA, DoRA, IA³, Heretic, delta, replacement) for `.amaf` models: merge and overlay, on the CPU and CUDA ([docs](docs/modifications.md)) |
| [`crates/amafloat-scan`](crates/amafloat-scan) | Pattern scanner behind `amafloat scan`: finds compressible structure in `.gguf`, `.safetensors` and `.amaf` models and prices it in bytes ([docs](docs/cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](crates/amafloat-engine) | CUDA persistent megakernel (`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, batched prefill), Vulkan & Metal engines (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), candle references (`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, OpenAI/Ollama/Anthropic `amafloat-serve`, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](crates/amafloat-gpu) | Vulkan (`amafloat.comp`, `vulkan.rs`) & Metal (`amafloat.metal`, `metal.rs`) kernels (BF16 / 8-bit GEMV, dequant, gather); unified engine kernels (`ops.comp` → SPIR-V / MSL) behind `device.rs`; CPU replica (`reference.rs`), `gpu-bench`, MSL CPU emulators (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](crates/amafloat-cuda) | Shared CUDA block/dictionary decoders, VRAM measurements and formula search used by the CLI and PyTorch adapter; builds independently of Python and PyTorch |
| [`crates/amafloat-torch`](crates/amafloat-torch) | PyTorch / `diffusers` package **`amafloat-torch`** (`import amafloat`, separate from the `amafloat` CLI package on PyPI): Huffman-coded BF16/FP16/F32 and packed pre-quantized grid weights in VRAM decoded per group (`kernels/flat.cu`) with side-stream prefetch, tied-weight sharing, `pin_large`, `save` / `load`, `set_budget`, and ComfyUI nodes in [`comfyui/`](comfyui) ([docs/diffusion.md](docs/diffusion.md), [docs/hidden-quantization.md](docs/hidden-quantization.md)) |
| `mistralrs-quant` integration | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), CUDA kernels (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), CPU path via `amafloat_core::cpu`, and `UnquantLinear` fallback |

---

<a id="roadmap"></a>

## 🗺️ Roadmap

### ⚡ Speed

Where BF16 decode already runs into the memory bandwidth, `--hz` should be clearly faster than BF16. Outside CUDA it is not yet, because the Huffman decoder is the limit. The output stays bit-identical in all of this.

- [ ] Decoder benchmark: several GEMV kernel variants timed by one short command, for testers with AMD and Apple GPUs
- [ ] Metal `--hz` decode: 32–42% of the BF16 speed on an M3 Max ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). First 64-bit streams (`AMAF_MTL_U64=1`), then a per-kernel profile
- [ ] Metal BF16 decode of Muse Glimmer 30B: 2.0 tok/s over 128 tokens on an M3 Max, llama.cpp ~7.1 ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). First measure what reading wide GEMV inputs from device memory costs: a smaller model with and without it (`AMAF_VK_XCAP`)
- [ ] Metal, long runs of large models: the same model does 4.1 tok/s over 16 tokens and 2.0 over 128. Find out why (memory pressure, heat or our code)
- [ ] Vulkan `--hz` decode on AMD: only +4.8% / +6.0% over BF16 for Qwen3-4B / 8B on an RX 9070 ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), 13.9 tok/s for Qwen4-35B-A3B on Strix Halo ([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). The SGPR spills in `op_gemv_hz` are gone (64-bit divisions); measure again on a real card
- [ ] Tiny models with `--hz`: −13.5% for Qwen3.5-0.8B on an RX 9070, −57.9% for Qwen3-0.6B on an M3 Max
- [ ] Prefill on Metal: SIMD-group matrix instructions for the GEMM (Qwen3-8B BF16 reads 241 tok/s on an M3 Max, llama.cpp 827 on a longer prompt; Muse Glimmer 30B 5–24 tok/s on 177 tokens, varying between runs)
- [ ] Prefill on Vulkan: cooperative-matrix GEMM and a prefill attention kernel
- [ ] Prefill with `--hz`: every chunk decodes each matrix to BF16 first (−8% to −30% for Qwen3-4B on an RX 9070)
- [ ] Load time with `--hz`: store the GPU layout in `.amaf` instead of compressing the weights again at every start (Qwen3-8B on an RX 9070: 12.4 s, BF16 5.1 s)

### Next Up

- [ ] Support for the basalt / strata engines
- [ ] Vulkan: `--offload` for dense models
- [ ] Windows: run the TUI and the ComfyUI installer on a real PC

### Later

- [ ] Diffusion: FLUX.1 / Wan 14B / SD3.5 benchmarks, with LoRA speed on wide models
- [ ] Compressed N-gram tables beyond Qwen4's block-wise `.amaf` reads: fast O(1) entry lookup for general workloads

### `--bit-split` on more fronts

- [ ] MoE larger than RAM: the exact bits of rarely used experts on the SSD
- [ ] With `--offload`: some layers of the grid in host RAM too, for 7–8B dense models on 4 GB
- [ ] With `--kvz`, for longer contexts in the same VRAM
- [ ] Gemma 4 from `.amaf`: read single rows of the per-layer embedding
- [ ] `--gpus`
- [ ] Vulkan and Metal

### Waiting for hardware

- [ ] Metal: multi-token GEMVs for `--parallel`

### Research

- [ ] Predicting weights from other rows, beyond per-weight entropy

### Experiments

Ideas to build and measure, not commitments. They stay only if they turn out faster with the same output.

- 🧪 `--bit-split`: a draft of plain 5–6-bit weights without Huffman codes. Drafting takes more than half of the time and is limited by decoding, not by memory bandwidth
- 🧪 `--bit-split`: check 8 tokens per pass over the weights instead of 4, which could make longer drafts pay off

<details>
<summary><strong>Shipped milestones (19 completed)</strong></summary>

- [x] Codec & container: `.safetensors` ↔ `.amaf` (per-tensor CRC-32, `1..=64` arbitrary bit widths, 8-bit `FP8`/`INT8` GEMV, hidden quantization `rowint` / `f32_wide`), CPU reference (`amafloat-core`)
- [x] `amafloat` CLI on PyPI (`pip install amafloat`) + standalone GitHub Release ZIPs with `run`, `serve`, `benchmark`, `pull`, `doctor`, and codec tools
- [x] Fast BF16 persistent CUDA megakernel (~90% of roofline) & `--hz` in-VRAM Huffman decode (HZ2 paired streams + `L2::128B` prefetch)
- [x] Native `K % 256 ≠ 0` in `HgemvLayout` (no zero padding)
- [x] Architectures: Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5 (DeltaNet + Gated Attn), LFM3, Gemma 4 (dense), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3 (looped layers), Dory 2.0 (looped layers, CUDA), Qwen4-35B-A3B MoE (`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] Speculative decoding (`--spec` prompt lookup across all megakernel models but Dory 2.0), MTP heads of Qwen3.5 and SenseNova-Loop (`--mtp`) & DFlash 2 draft models (`--dflash`, ×1.24–×1.90 on Nanbeige4.3-3B), byte-identical output
- [x] Concurrent request batching in `amafloat-serve` (`--parallel`, up to 4 requests per step, bit-identical logits; every model on CUDA and Vulkan, Qwen4 MoE included; also with `--kvz`, and on CUDA with `--bit-split`)
- [x] Multi-GPU layer splitting (`--gpus 0,1`, uneven splits with `--gpu-layers`) in the CUDA megakernel, `serve` and `benchmark`
- [x] CPU/RAM layer offloading for dense models (`--offload`): over PCIe, bit-identical, or on the CPU; CUDA megakernel
- [x] Bit-split weights ([`--bit-split`](#bit-split)): 43–44 % of the BF16 weight size in VRAM (34 % with `grid`), the other bits in host RAM, bit-identical greedy output, every dense model; CUDA megakernel
- [x] Batched prefill (cuBLAS GEMM + `sm_80+` FlashAttention-2-style tensor-core kernel)
- [x] Lossless compressed KV cache (`--kvz`) across CUDA, Vulkan, and Metal
- [x] OpenAI / Ollama / Anthropic server (`amafloat-serve`): streaming, tool calls, structured output (`llguidance`), logprobs, `n`, conversation cache (`--cachez`: losslessly compressed)
- [x] `mistral.rs` integration (`--isq amaf` on CUDA & CPU)
- [x] Vulkan backend (`amafloat-run` / `amafloat-serve --backend vulkan` + `amafloat-gpu` kernels): batched prefill (×4.7–×8.9), `--kvz`, snapshots, Qwen4 MoE
- [x] Metal backend (`--backend metal`): MSL 3.0 kernels & engine verified in CPU emulation and `aarch64-apple-darwin` build
- [x] OpenGL backend (`--backend opengl`, Linux): Llama-like models in BF16 on GPUs without Vulkan, tested on a Fermi GT 730
- [x] Diffusion (`amafloat-torch` + ComfyUI nodes): SANA 600M (`−280 MiB`), Wan2.1 1.3B (`−896 MiB`), `set_budget` VRAM hybrid
- [x] GPU-free CI: rustfmt, clippy `-D warnings`, tests, SDK verification with `--engine mock`, CUDA PTX container builds

</details>

---

<a id="contributing"></a>

## 🤝 Contributing

Bug reports, benchmarks on your hardware (especially Apple Silicon and AMD GPUs), and new architectures are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
`scripts/check.sh` runs what CI runs, without a GPU. What changed and when: [CHANGELOG.md](CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Prior Art & License

| Project | Relation |
| :--- | :--- |
| **DFloat11** | Entropy-coded lossless weight compression for LLMs |
| **[NWC](https://github.com/parda21/NWC)** | Neural weight compression |
| **[nf12](https://github.com/dphnAI/nf12)** | Lossless/near-lossless floating-point weight compression |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Fast GPU decompression for LLM serving |
| **[q12h](https://github.com/wcarsond/q12h)** | Fixed-stride lossless bf16 for weights and FlashAttention KV cache (Q12KV); inspired AmaFloat's lossless KV-cache compression |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | High-performance Rust LLM inference engine hosting the `--isq amaf` integration |

Licensed under [Apache-2.0](LICENSE).
