🌐 [English](../../../README.md) · [Русский](../ru/README.md) · **简体中文** · [日本語](../ja/README.md) · [한국어](../ko/README.md) · [Español](../es/README.md) · [Português (Brasil)](../pt-BR/README.md) · [Français](../fr/README.md) · [Deutsch](../de/README.md) · [Italiano](../it/README.md) · [Türkçe](../tr/README.md)

**概览** · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../../README.md)不一致，以原文为准。

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="AmaFloat 项目徽标">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>BF16 权重无损压缩与推理运行时：权重逐位一致，显存减少约 ~33%，解码更快</strong></p>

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
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5 — 从 4 GB 笔记本，到 16 GB T4 上的 Qwen3.5-9B，再到 Qwen4-35B-A3B 和 Muse Glimmer 1.5 30B</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>在浏览器中试用：Colab 上有预编译的 CUDA 包，可在免费的 T4 上对比 BF16 与 <code>--hz</code></sub>
</p>

<p align="center">
  <a href="#quick-start">快速开始</a> ·
  <a href="#benchmarks">基准测试</a> ·
  <a href="#speculative-decoding">推测解码与 MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">模型变体</a> ·
  <a href="#diffusion">扩散模型与 ComfyUI</a> ·
  <a href="#speech">语音</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">服务器</a> ·
  <a href="older-gpus.md">旧款 GPU</a> ·
  <a href="#how-it-works">工作原理</a> ·
  <a href="#roadmap">路线图</a>
</p>

**AmaFloat** 是面向 BF16 大语言模型和扩散模型的无损压缩编解码器与多后端推理运行时，用纯 Rust、CUDA、Vulkan 和 Metal 编写：**输出逐位一致，显存减少约 ~33%，解码更快**。

每个 BF16 权重只占用其指数实际需要的位数，而不是固定的 16 位。权重以霍夫曼编码的形式留在显存中，在 GEMV 内核里直接于寄存器中即时解码：无需校准数据，困惑度零损失，量化误差为零。

- 🎯 **逐位精确的无损 BF16（约 ~67% 大小）。** 在 `.amaf` 中把权重压缩到 BF16 大小的 **66.9–67.7%**（每个张量带 CRC-32；文件为 v3，只有在[隐藏的量化](hidden-quantization.md)、相对基础模型的增量或打包的量化权重需要时才使用 v4–v6），往返后 **SHA-256 逐位一致**，困惑度零损失，也不需要校准数据集。
- 🚀 **解码更快，过去放不下的模型现在也能全速运行。**
  - **RTX 5080 16 GB：** 显存放得下的 4B–7B 模型快 **+16.8% 至 +27.2%**（`Qwen3-4B` `108.5 → 131.2`，`Gemma 4 E4B` `83.7 → 97.8`，`Mistral-7B-v0.2` `65.7 → 83.6 tok/s`，节省 **2.0–3.7 GiB**）；8B–9B 模型的全部权重都留在显存中而不溢出，快 **×15.0 至 ×27.1**（`Llama-3.1-8B` `5.3 → 79.4`，`Qwen3-8B` `2.6 → 70.6`，`Qwen3.5-9B` `3.0 → 71.1 tok/s`）。
  - **RTX 3050 4 GB：** **Gemma 4 E2B** 以 `3144 MiB` 无损运行，速度 **42.5 tok/s**（BF16 仅权重就需要 `4384 MiB`，放不下）；**LFM3-1.7B** 在巨型内核中快 **+23.3%**（`47.2 → 58.2 tok/s`），在 `mistral.rs` 中因 24 层全部留在 GPU 上而快 **×16.7**。
  - *实话实说：* 在速度极快或 ALU 较弱的 GPU 上，0.6B 的微型模型可能受限于 ALU（`+15.9%` RTX 3050，`+2.0%` RTX 4080M，`−8.3%` RTX 5080，`−34.8%` RTX 2050，`~−10%` T4）。提速最明显的是 1.7B 以上的模型，或显存紧张的场合。
- ⚡ **完整的无损加速方案。** **推测解码（`--spec` / `--mtp`）** 达到 **×2.5–×2.7**（Qwen3.5-0.8B 修改代码时 `102 → 277 tok/s`，输出逐字节一致），**无损 KV 缓存（`--kvz`）** 把 KV 显存降到 **0.77–0.81×**，**MoE 专家缓存（`--expert-cache`）** 让 114 GB 的 **Qwen4-35B-A3B** 在 32 GB GPU 预算下达到 **57.1 tok/s**（**×2.6**）。
- 🎨 **在 `diffusers` 和 ComfyUI 中逐位一致的扩散推理。** 即插即用的 `amafloat-torch` 在 SANA 600M 上节省 **−280 MiB**（2048² 时每步 `+0.7%`），在 4 GB 显卡上运行 Wan2.1 1.3B 时峰值显存减少 **−896 MiB**，并支持自适应显存预算（`set_budget`）。
- 🗣️ **4 GB 笔记本上的语音。** Qwen3-TTS 通过 `amafloat-tts` 或 OpenAI 语音 API 说 10 种语言；1.7B 模型在 BF16 放不下的显卡上以 **1.8 倍实时速度**运行（[详情](#speech)）。
- 🌐 **一行安装，生态广泛。** `pip install amafloat`（Windows 和 Linux 上的 Vulkan）、可移植的 CUDA 巨型内核（`sm_75+`）、面向 Apple Silicon 的 Metal 3、OpenAI / Ollama / Anthropic API 服务器（`amafloat serve`）、`mistral.rs --isq amaf`，以及纯 Rust 的 `.amaf` 编解码器（`amafloat-core`，不依赖任何 ML/GPU 库）。

---

<a id="quick-start"></a>

## 🚀 快速开始

从 [PyPI 安装 AmaFloat](https://pypi.org/project/amafloat/)，即可在终端中聊天。PyPI 的 wheel 包内置 **Vulkan** 引擎，支持 **Windows x64** 和 **Linux x86-64 (glibc 2.39+)**：不需要 Rust 编译器或 CUDA 工具包，只要有支持 Vulkan 的 GPU 驱动和 `curl`。

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

可以把示例换成**任何兼容的 Hugging Face 模型 ID、简称（`amafloat models`）或本地目录**。首次从 Hub 运行时，如果有现成的 `.amaf` 权重，AmaFloat 会直接下载；否则下载 BF16 `.safetensors`，并逐个分片无损压缩到本地缓存（`~/.amafloat/models`）。

输入消息后按 Enter。用 `/clear` 开始新对话，用 `/exit` 退出。

### 启动 OpenAI / Ollama / Anthropic API 服务器

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

把任何 OpenAI 客户端指向 `http://127.0.0.1:8080/v1`（同一服务器也处理 Ollama 的 `/api/chat` 和 Anthropic 的 `/v1/messages`）。

> [!TIP]
> **想用 CUDA 巨型内核（`--mtp`、`--offload`、`--bit-split`、多 GPU、NVIDIA 上的最高吞吐）？** 用 `cargo build --release -p amafloat-cli -p amafloat-engine` 从源码构建，见[源码构建](cli.md#source-builds)。
>
> 🕰️ **手头是 GTX 1060 或其他旧卡？** 看看放得下什么、怎么运行：[旧 GPU，全精度权重](older-gpus.md)。
>
> 🧟 **连 Fermi 都能跑。** 一张 2010 年的 GT 730（没有 Vulkan，也没有 CUDA）用全精度 BF16 权重以 18 tok/s 对话：[OpenGL 后端](older-gpus.md#opengl)。
>
> **[CLI 使用指南](cli.md)** · [独立 ZIP 下载](https://github.com/AmaLS367/AmaFloat/releases/latest) · [服务器与客户端指南](serving.md) · [vLLM](vllm.md) · [文本转语音](speech.md) · [扩散模型与 ComfyUI](diffusion.md) · [隐藏的量化](hidden-quantization.md)

---

### 后端支持

| 后端 | 状态 | 说明 |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ 支持 | 常驻巨型内核（`amafloat-run` / `amafloat-serve`）、推测解码（`--spec` / `--mtp` / `--dflash`；`--spec` / `--dflash` 也支持 Vulkan）以及 `mistral.rs --isq amaf`。一次构建即可通过 `sm_75` PTX 在 Turing 及以后的任何 NVIDIA GPU 上运行（T4、A10/A10G、A100、L4、H100、B200、RTX 20xx–50xx；`sm_70` 的 V100 尚未用 CUDA 12 测试）。**Pascal**（GTX 10xx、P100）有单独的构建：[`sm_60` 搭配 CUDA 12](older-gpus.md)，🧪 尚未在这类 GPU 上运行过。 |
| **Vulkan** (`1.2`) | ✅ 支持 | 支撑 `pip install amafloat` 和独立 ZIP（`--backend vulkan`，适用于 AMD、Intel、NVIDIA）：类 Llama 模型、LFM3、Nanbeige、Phi-3/3.5/4-mini、Qwen3.5、SenseNova-Loop、Gemma 4、Muse Glimmer 1.5、专家位于主机可见内存的 Qwen4 MoE；支持 BF16、`--hz`、`--kvz`、批量预填充和快照（[详情](#vulkan-engine)）。 |
| **Metal** (`Metal 3`) | ✅ 支持 | Apple Silicon（`--backend metal`）：相同的引擎和生成的 MSL 内核（`ops.comp` → SPIR-V → MSL），支持 Vulkan 的全部模型和选项（[详情](#metal-engine)）。在 M3 Max 上，BF16 与 `--hz` 的 logits 完全一致（[#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)）。速度尚未调优。 |
| **OpenGL** (`4.3`) | ✅ 支持 | Linux，`--backend opengl`，源码构建：适用于没有 Vulkan、也没有当前版本 CUDA 的 GPU。支持 BF16 的类 Llama 模型（无 `--hz`）。Fermi 家族的 GT 730 以 18 tok/s 运行 SmolLM2-135M（[指南](older-gpus.md#opengl)）。新增，面向非常老的 GPU。 |
| **CPU** | ✅ 支持 | `mistral.rs --cpu --dtype bf16 --isq amaf`（借助共享的 `HgemvLayout`，内存减少 ~46%）、`amafloat-run --engine candle --cpu` 和 `amafloat bench`。 |
| **PyTorch / ComfyUI** | ✅ 支持 | `amafloat-torch`（`crates/amafloat-torch`，`import amafloat`）以及用于 `diffusers` / Wan2.1 / SANA 的 [`comfyui/`](../../../comfyui) 节点（[详情](#diffusion)）。 |

---

<a id="benchmarks"></a>

## 📊 基准测试

除非另有说明，维护者的 GPU 数据均在 **NVIDIA GeForce RTX 3050 Laptop GPU（4 GB，`sm_86`，实测峰值 ~172 GB/s，功耗上限 40 W）** 上测得。

> [!TIP]
> **在你的机器上测一测：** 运行 `python3 scripts/benchmark.py`（一条命令，GPU 或仅 CPU 均可）并分享结果。全部社区提交见 [docs/community-benchmarks.md](community-benchmarks.md)。
>
> **想要其他模型？** [申请压缩或基准测试](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml)：只需填写模型名称。

### RTX 5080 16 GB（4B–9B）：显存内更快，BF16 溢出时快 ×15–×27

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB 社区基准测试：总显存与解码速度，BF16 对比 AmaFloat --hz，涵盖 Qwen3-4B、Gemma-4-E4B-it、Mistral-7B-v0.2、Llama-3.1-8B、Qwen3-8B 和 Qwen3.5-9B" width="900">
</picture>

批大小 1，贪心解码，400 个 token，Windows 11（[社区运行 #4–#9](community-benchmarks.md#rtx-5080-4b-9b)）：

| 模型 | BF16 解码 | `--hz` 解码 | 加速比 | VRAM Δ | logits 与 BF16 对比 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | 一致 |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | 一致 |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *（溢出）* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *（溢出）* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *（溢出）* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### 无损权重压缩（`.safetensors` → `.amaf`）

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="BF16 .safetensors 权重压缩为 .amaf：Qwen3.5-0.8B 1.747 → 1.177 GB，LFM3-1.7B 3.458 → 2.325 GB，往返后 SHA-256 逐位一致">
</p>

| 模型 | BF16 大小 | `.amaf` 大小 | 比例 | 往返验证 |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | 逐位一致（SHA-256） |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | 逐位一致 |

完整的磁盘压缩表（最大到 **Qwen4-35B-A3B**：`113.647 → 76.309 GB`，**67.1%**；**Muse Glimmer 1.5 30B**：`59.553 → 40.126 GB`，**67.4%**）：[docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk)。

> [!TIP]
> **8 位（`FP8` / `INT8`）、任意位宽（`1..=64`）与隐藏的量化**：`.amaf` 支持 `.safetensors` 的所有 dtype（`FP8 E4M3` 约 `~82.6%`，`INT8` 约 `~88.3–89.0%`，每个张量带 CRC-32；见 [docs/varbit-and-8bit.md](varbit-and-8bit.md)），并自动识别反量化后的网格（`int2`–`int8`、`FP8 E4M3`、`FP4 E2M1`）和以 F32 存储的 BF16 权重（完全量化的检查点可节省 `57–71%`；见 [docs/hidden-quantization.md](hidden-quantization.md)）。不需要新编码的文件仍为 v3。

<a id="mistralrs"></a>

### `mistral.rs` 端到端（`--features cuda`，不含 `flash-attn`）

以 `IsqType::AmaFloat`（`--isq amaf`）集成，压缩线性投影和共享的嵌入层，遇到不兼容的形状或 dtype 时自动回退到 `UnquantLinear`。

#### Qwen3.5-0.8B（`ISQ AmaFloat x187`，跳过 0 个，启用 CUDA Graphs）

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="mistral.rs 中的 Qwen3.5-0.8B：显存少用 512 MiB，空闲多 420 MiB，KV 缓存上下文为 2.2–2.6 倍，解码快 6.8%">
</p>

| 指标 | 纯 BF16（`--dtype bf16`） | AmaFloat（`--dtype bf16 --isq amaf`） | 差值 |
| :--- | :--- | :--- | :--- |
| **显存占用（启动时）** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **启动后的空闲显存（`run`）** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **自动 KV 缓存预算** | `48 MiB`（`4,096` tok） | `107–127 MiB`（`9,056–10,784` tok） | **上下文 ×2.2–2.6** |
| **解码（`bench`，128 tok @ d4，3 次）** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **快 +6.8 %** |
| **预填充 / TTFT（`bench`，64 tok）** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms（临时解包） |
| **预填充 / TTFT（`bench`，256 tok）** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms（临时解包） |

#### LFM3-1.7B（BF16 `3.3 GB`：4 GB 显存容纳示例）

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="4 GB GPU 上的 LFM3-1.7B：BF16 要把 24 层中的 6 层卸载到 CPU，AmaFloat 让 24 层全部留在 GPU，解码快 16.7 倍">
</p>

| 指标 | 纯 BF16（`--dtype bf16`） | AmaFloat（`--dtype bf16 --isq amaf -n 0:24`） | 差值 |
| :--- | :--- | :--- | :--- |
| **100% 放入 4 GB GPU（24/24 层）** | **否**（`3439 MiB`，留给 KV 的为 `0 MiB`） | **是**（`ISQ AmaFloat x154`，24 层全在 GPU） | **放得进 4 GB** |
| **显存占用（24 层在 GPU 上）** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **启动后的空闲显存** | `0 MiB`（无法全部在 GPU 上启动） | `1345 MiB`（含 `16 MiB` KV / `512` 上下文） | **+1345 MiB** |
| **可运行的层分布** | `18 GPU + 6 CPU`（自动卸载） | `24 GPU + 0 CPU` | **无需卸载到 CPU** |
| **解码（`bench`，64 tok @ d4，2 次）** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **快 ×16.7** |
| **预填充 / TTFT（`bench`，64 tok）** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **快 ×6.2** |
| **预填充 / TTFT（`bench`，256 tok）** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **快 ×7.5** |

> [!NOTE]
> **`mistral.rs` 中的精度**：`mistralrs-quant` 的 CUDA 测试验证了 `dequantize_w()`、`M > 1` 的 cuBLAS matmul 和 `embedding_forward` 与 BF16 **逐位一致**。事实类问题的贪心解码逐词一致；较长的贪心续写只会在 logits 几乎相等时出现分歧，因为 `hgemv` 与 `UnquantLinear` 的 `gemv`/cuBLAS 在 BF16 FMA 求和顺序上不同。

<a id="cpu-benchmarks"></a>

#### CPU（`mistral.rs --cpu --dtype bf16`，Intel Core i5-11400H 上的 Qwen3.5-0.8B，6C/12T）

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="CPU 上的 Qwen3.5-0.8B：内存减少 46%，解码速度不变">
</p>

使用 `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` 测量（`ISQ AmaFloat x187`）；内存通过 `/proc/<pid>/status` 采样（`--prompt-len 16 --gen-len 16`）。端到端的 `mistral.rs --cpu` 在解码速度相同的情况下把稳态内存减少 **~46%**；而在单独的 `amafloat bench` 中，即时解码是以速度换空间：相比受内存带宽限制的 AVX2+FMA 向量化 BF16 GEMV 慢 `−79%` 至 `−84%`，权重小 `~31%`（见[社区 CPU 结果](community-benchmarks.md#cpu-results)）。

| 指标 | 纯 BF16（`--dtype bf16`） | AmaFloat（`--dtype bf16 --isq amaf`） | 差值 |
| :--- | :--- | :--- | :--- |
| **稳态 RSS（加载后 / bench）** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **加载峰值 RSS（`VmHWM`，瞬时）** | `~3.88 GiB` | `~3.92 GiB` | ISQ 编码期间的瞬时值 |
| **TTFT / 预填充（`bench`，64 tok）** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | 慢 ~25 %（临时解包） |
| **解码（`bench`，32 tok @ d4）** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | 解码速度相同 |

<a id="megakernel"></a>

### 独立常驻巨型内核（`amafloat-run --hz`）

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="早期使用霍夫曼编码权重的独立巨型内核基准测试"><br>
  <em>早期运行。下表使用 <a href="model-benchmarks.md#rtx-3050">RTX 3050 基准测试套件</a>。</em>
</p>

Qwen3.5-0.8B 解码，批大小 1，BF16，RTX 3050 Laptop 4 GB（实测峰值 ~172 GB/s）：

| 引擎 | tok/s | ms/token | 占 BF16 内存带宽上限 |
| :--- | :--- | :--- | :--- |
| candle 参考实现 | `58.1` | `17.2` | 51 % |
| 逐算子 CUDA 内核 + CUDA graph | `93.6` | `10.7` | 82 % |
| 常驻巨型内核（`amafloat-run` 默认） | `101.9` | `9.81` | 89 % |
| **巨型内核，显存中为霍夫曼编码权重（`--hz`）** | **`121.2`** | **`8.25`** | **超过 BF16 上限** |

- **带宽上限（roofline）**：每个 token 读取 1.505 GB 权重 / 172 GB/s = 8.75 ms；DeltaNet 状态每个 token 另有 ~36 MB 的 `f32` 读写（合计 8.96 ms，巨型内核达到其 91%）。3 轮交错 × 400 个 token 的平均值，2026-12-18。
- **逐位精确与显存（`--hz`）**：logits 和 400 个 token 的贪心文本与 BF16 逐位一致；显存 `1640 → 1192 MiB`（默认 HZ2 布局下矩阵为 `1434 → 989 MiB`），**解码速度 +19.0%**（[基准测试套件](model-benchmarks.md#rtx-3050)中为 `101.9 vs 121.3 tok/s`）。
- **WikiText-2 困惑度**（`wiki.test.raw`，2047 个 token）：巨型内核 `12.6243`，`--hz` `12.6243`，逐算子 `12.6377`，candle `12.6363`（[model-benchmarks.md](model-benchmarks.md#rtx-3050) 中的 `10.8164` 只对前 1023 个 token 评分）。

---

### 支持的模型（CUDA、Vulkan 与 Metal）

一套引擎运行所有主流开放权重架构：BF16、`--hz`（显存内压缩）、`--kvz`（压缩 KV 缓存）和批量预填充，logits 与 BF16 逐位一致（Dory 2.0：CUDA 上支持 `--hz` 和批量预填充，暂无 `--kvz`）：

| 系列 | `model_type` | 主要架构特性 | 实测亮点 |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm（含分组 RMSNorm）、GQA、RoPE（`default` / `linear` / `llama3`）、可选的 q/k/v 偏置与 q/k 归一化、滑动窗口、SwiGLU、原生支持 `K % 256 ≠ 0` | **RTX 3050：** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`，Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`，SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB：** Qwen2.5-7B（`10344 MiB`）和 Qwen3-8B（`11528 MiB`）可无损放入 |
| **Qwen3.5** | `qwen3_5*` | 混合架构：Gated DeltaNet + 门控注意力，可选 MTP 头（`--mtp`） | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Qwen3.5 的层，其中一段每个 token 运行两遍（共享权重，每遍各有缓存），两条残差流由超连接混合，YaRN RoPE，可选 MTP 头（`--mtp`） | **T4 16 GB：** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `8.3 tok/s`，占用 `12754 MiB`（BF16 放不下）；64 步中有 64 步的贪心 token 与模型官方代码相同 |
| **Dory 2.0** | `dory2` | 循环混合架构：52 个单块层中有 24 个每个 token 最多运行 4 遍（共享权重，每遍各有状态），包含 Gated DeltaProduct、注意力和 ReLU² MLP 块，逐遍调制。仅 CUDA 单 GPU；暂无 `--kvz` 和推测解码 | **T4 16 GB：** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`，logits 逐位一致（`13.9 → 10.7 tok/s`） |
| **LFM3** | `lfm3` | 门控短卷积（宽度 ≤ 8）、逐头 sigmoid 注意力门、部分旋转 / 滑动窗口层、三明治归一化 | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4（稠密）** | `gemma4` | GeGLU、三明治归一化、q/k/v RMSNorm、滑动窗口（`head_dim 256`）+ 全局（`head_dim 512`，比例 RoPE）层、共享 KV、逐层输入存于固定的主机内存、logit softcap | **RTX 3050 4 GB：** **Gemma-4-E2B-it** `42.5 tok/s`，占用 `3144 MiB`（BF16 权重需要 `4384 MiB`，放不下）<br>**RTX 5080：** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | 合并的 `qkv_proj` / `gate_up_proj`、部分旋转、LongRoPE（短 / 长因子）、`head_dim 96` | **T4：** Phi-4-mini `8050 → 5938 MiB`，Phi-3.5-mini `9042 → 6930 MiB`，logits 逐位一致 |
| **Nanbeige 4.3** | `nanbeige` | 循环 Llama 层（每个 token 运行 `num_loops` 遍，共享权重，每遍各有 KV 缓存） | **T4：** Nanbeige4.3-3B `8914 → 6706 MiB`（`−2.2 GB`），logits 逐位一致 |
| **Qwen4 MoE** | `qwen4_moe*` | 40 层（DeltaNet + QSA 稀疏注意力）、4 条超连接流、256 个路由专家（top 8）、n-gram 嵌入 | **L40S（32 GB 预算）：** **Qwen4-35B-A3B** 使用 `--expert-cache` 达到 `57.1 tok/s`（相比静态放置 **×2.6**） |
| **Muse Glimmer 1.5** | `muse_glimmer` | 稠密 52 层（滑动窗口 RoPE + 全局 NoPE，3:1）、逐通道 sigmoid 注意力门、无权重 q/k 归一化、`(1 + w)` 三明治归一化、归一化嵌入、hidden 6656、logit 乘数 + softcap | **L40S 48 GB：** **Muse-Glimmer-1.5-30B** `17.6 tok/s`，占用 `38551 MiB`（BF16 需要 `54747 MiB`，放不下）<br>**A100 80 GB：** BF16 `25.8`，`--hz` `24.7 tok/s`，`−16064 MiB` |

RTX 3050、T4 和 L40S 的全部数据并列于 [docs/model-benchmarks.md](model-benchmarks.md)。

<details>
<summary><strong>巨型内核实现细节与当前限制</strong></summary>

- **流布局 v2（HZ2，默认）+ `L2::128B` 预取**：CUDA 巨型内核成对解码各行（同一区域中的正向流 + 反向流，每对有自己的高度），并在 `sm_75+` 上使用 `L2::128B` 预取提示（`HZ_L2B=0` 可关闭）。与 v1（`AMAF_HZ2=0`）相比，权重缩小 ~2%（Qwen3-0.6B `802.5 → 785.8 MiB`，Qwen3.5-0.8B `1006.4 → 988.6 MiB`，Gemma 4 E2B `2959.3 → 2924.7 MiB`），加载快 ~9%，logits 逐位一致；在 T4 上的 Qwen3-4B `--hz` 中，`L2::128B` 把 DRAM 读取量从 `7.87 → 7.49 GB/tok`（`26.3 → 26.8 tok/s`）。见 [research/hz2/README.md](../../../research/hz2/README.md)。
- **原生 `K % 256 ≠ 0`**（SmolLM2 hidden 960，Qwen2.5 hidden 896）：`HgemvLayout` 对每 8 个值的块连续编号并轮转通道，因此不存储零填充（`mega_hz_anyk`）。引擎会估算解码窗口，在原生 K 与零填充 K 之间选择（`AMAF_HZ_KPAD=0/1` 可强制指定）：Qwen2.5-0.5B 采用原生方式（早期填充与原生的对比：`147.7 → 158.2 tok/s`，`870 → 806 MiB`；当前套件：`174.3 tok/s`，`776 MiB`）；SmolLM2 仍使用填充。
- **让空闲块参与解码注意力**：当注意力头少于巨型内核的块时，每个头的键会拆分到多个块上，有无 `--kvz` 时拆分份数相同（求和的舍入取决于此）。Qwen3-0.6B 在约 ~3.6k 上下文时：`13.5 → 11.0 ms/token`。
- **尚不支持**：Gemma 4 MoE / `attention_k_eq_v` 变体、64 / 96 / 128 / 256 之外的 `head_dim`（Gemma 4 全局注意力另支持 512）、类 Llama 模型的 `yarn` RoPE、`hidden_size > 4096`、8 位权重，以及类 Llama 模型的 `--no-mega`。

</details>

---

<a id="speculative-decoding"></a>

## ⚡ 推测解码（`--spec`）与 MTP（`--mtp`）

CUDA 巨型内核包含 **T token 验证路径（`SPEC_T = 4`）**，覆盖类 Llama 模型、Qwen3.5、SenseNova-Loop、LFM3、Gemma 4、Phi-3/4、Nanbeige、Muse Glimmer 和 Qwen4 MoE（BF16、`--hz`、`--kvz` 和 split-K）。每个 GEMV 只为所有候选 token 读取或解码一次权重，并保持与解码完全相同的求和顺序，因此**贪心输出与普通解码逐字节一致**。`amafloat-serve` 对**采样请求**同样做推测解码：每个 token 都从精确的 logits 中采样，只有草稿正是采到的 token 时才算数，因此相同的 seed 给出相同的文本。

- **`--spec`（提示查找）**：从当前上下文以 n-gram 零开销起草，接受率低时按 EMA 自动退避。除 Dory 2.0 外，所有支持的模型都可用。
- **`--mtp`（多 token 预测，Qwen3.5 和 SenseNova-Loop）**：加载模型自带的 `mtp.*` 头（隐含 `--spec`；支持 BF16 和 `--hz`，不支持 `--kvz`），为自由文本、摘要和代码起草多个 token。
- **`--dflash <dir>`（DFlash 2 草稿模型）**：在 CUDA 或 `--backend vulkan` 上，让 [DFlash 2](https://github.com/z-lab/dflash) 块扩散草稿模型（例如 [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2)，`.amaf` 或 `.safetensors`）与类 Llama、Muse Glimmer 或 Qwen4 目标模型一起运行（例如 [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)、[Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)；后两者限单 GPU；草稿模型使用目标模型自己的嵌入和 `lm_head`，配合 `--hz` 时它的大部分矩阵在 CUDA 上保持压缩）。它从巨型内核读取目标模型的隐藏状态，每次起草 7 个 token 的块，4 token 验证会检查其中 3 个（隐含 `--spec`；支持 BF16 和 `--hz`，不支持 `--kvz`）。
- **`--assistant <dir>`（Gemma 4 助手模型）**：Google 的小型草稿模型（[E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant)、[E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)），在单个 CUDA GPU 上配合 Gemma 4。它直接关注目标模型自己的 KV 缓存，每次草稿约 0.4 ms，并由其置信度决定这一步验证 0、1 还是 3 个草稿（隐含 `--spec`；支持 BF16 和 `--hz`，不支持 `--kvz` 或 `--bit-split`）。

在 **RTX 3050 Laptop (4 GB)** 上测量，贪心解码，**输出逐字节一致**：

| 模型与模式 | 任务 | 基线 | 推测解码 | 加速比 |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | 代码修改 | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | 重复列表 | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | 代码修改 / 重复列表 | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | 代码修改 | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | 代码修改 | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B**（`BF16 --mtp`，400 tok） | 故事 / 摘要 / 代码 / 代码修改 | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B**（`--hz --mtp`，400 tok） | 故事 / 摘要 / 代码 / 代码修改 | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **最高 ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | 故事 / 解释 / 代码 | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

同一 GPU 上经 `amafloat-serve` 的**采样请求**（`top_p 0.95`，最多 300 token，各运行一次，**文本与不做推测时相同**）：

| 模型与模式 | 任务 | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | 故事 | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | 代码 | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | 代码修改 | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | 故事 | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | 代码 | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | 代码修改 | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | 故事 | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | 代码 | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | 代码修改 | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**T4 上的 Nanbeige4.3-3B**（`.amaf`，400 个 token），提示查找与 DFlash 2 分别对比普通解码：

| 目标模型 | 任务 | 普通 | `--spec`（提示查找） | `--dflash`（DFlash 2） |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | 聊天 / 代码 / 数学 | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | 聊天 / 代码 / 数学 | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

细节、每个周期的开销以及 8 token 验证实验：[Nanbeige4.3-3B 与 DFlash 2](model-benchmarks.md#nanbeige-dflash2)。

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # 贪心和采样 API 请求
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ 权重显存不到一半，输出不变（`--bit-split`）

`--bit-split` 只把每个权重的高位留在显存中，占 **BF16 大小的 43–44 %**，其余位移到主机内存。显存中的截断模型起草后续 token，然后精确模型一次性检查全部草稿。每个 token 都来自精确权重，因此贪心输出与正常运行**逐位一致**。

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | 模式 | 显存中的权重 | 峰值显存 | 解码 | 逐位一致 |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | 放不下 | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | 放不下 | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **数据解读：** 在峰值显存相同时，Qwen3-0.6B 的解码速度比通过 PCIe 使用 `--offload` **快 ×2.2**，因为一次总线往返最多检查 12 个 token。在这些提示上，77–97 % 的草稿是正确的；猜错只会损失时间，不会损失精度。
- **何时使用：** 模型用 `--hz` 也放不下时。如果放得下，`--hz` 更快。
- **显存还能更少：** `--bit-split grid` 只在显存中保留权重的粗网格，占 **BF16 大小的 34 %**（`grid-small`：30–31 %），输出同样精确。Qwen3-0.6B 峰值 `1126 MiB`，解码 65 tok/s；Gemma 4 E2B 峰值 `1930 MiB`，21 tok/s：在同一批运行中比 `--bit-split` 慢 15–18 %，主机内存多用 40 %（[数据](cli.md#smaller-still---bit-split-grid)）。
- **💎 4 GB 笔记本上的 Gemma 4 E4B：** 8.7 GiB 的 BF16 权重用 `--bit-split grid` 以 10.4 tok/s 运行，占用 3.0 GiB 页锁定主机内存（[数据](cli.md#smaller-still---bit-split-grid)）。
- **代价：** 这只是移动了位，并没有压缩得更好。主机内存中每个权重占半个字节，且为页锁定内存：Qwen3-0.6B 为 `284 MiB`，Gemma 4 E2B 为 `1.1 GiB`。处理提示的时间约为 BF16 的 1.4×。
- **在 API 服务器中：** 采样、结构化输出、工具调用和 logprobs 均可用，相同种子下的回答与 BF16 服务器相同。草稿使用请求采样器的副本来猜测：Qwen3-0.6B 贪心时 80 tok/s，温度 0.6 时 59–69，温度 1.0 时 45。
- **适用范围：** 单个 CUDA GPU，一次一个请求，所有稠密模型：纯注意力模型、LFM3、Qwen3.5，以及循环结构的 Nanbeige、SenseNova-Loop 和 Dory 2.0。Qwen4 MoE 请改用 `--expert-cache`。在 T4 上，Dory 2.0 4B 使用 `grid` 时权重占 2665 MiB，而不是 7666（[数据](cli.md#bit-split-recurrent)）。不支持的组合会报错停止。详情：[docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split)。

<details>
<summary><strong><code>--bit-split</code> 的工作原理</strong></summary>

- **在显存中：** 符号、指数和 7 位尾数中的高 3 位。符号和指数高位与 `--hz` 一样采用霍夫曼编码。草稿用缺失位取值范围的中间值来填补。
- **在主机内存中：** 尾数的低 4 位。检查时它们分块送到 GPU，与显存中的位合成原始 BF16 权重，用完即丢弃。
- **由构造保证精确：** 检查使用 BF16 内核，求和顺序与正常运行相同，因此不仅 token 一致，logits 也逐位一致。
- **已验证：** 所有 BF16 位模式在拆分后都能还原；在五个真实模型以及草稿大量被拒的合成模型上比较了 token 和全部 logits。Gemma 4 E2B 与 `--hz` 对比，因为其 BF16 权重放不下。Gemma 4 E4B 没有与参考运行对比；它使用相同的代码。

</details>

---

<a id="qwen4-moe"></a>

## 🧩 消费级硬件上的大型 MoE：Qwen4-35B-A3B

**Qwen4-35B-A3B**（40 层，256 个路由专家取 top-8，n-gram 嵌入）的 BF16 体积为 **114 GB**（磁盘上的 `.amaf` 为 `76.3 GB`）。AmaFloat 把共享层留在显存中，每层只通过 PCIe 从主机内存读取 8 个活跃专家；使用 **`--hz`** 时，路由专家压缩到 **73%**（`61440 → 44920 MiB`），在 32 GB GPU 预算（`--expert-vram 24000`）下主机内存减少 **17 GiB**，解码提升 **+45%**（`15.3 → 22.3 tok/s`）。

加上 **`--expert-cache`** 后，专家显存预算变为通过 DMA 更新的动态热门专家缓存：**89.8%** 的专家选择命中显存，解码达到 **`57.1 tok/s`（×2.6）**，输出不变。在 CUDA 上每个专家只保存一份，位于显存或主机内存：该预算下主机内存为 **`22217 MiB`**，而不是 `44920 MiB`，速度代价约 2%。如果所有专家都放在主机内存中，模型只需 **`4129 MiB` 显存**（`12.6 tok/s`）。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="L40S 上的 Qwen4-35B-A3B：BF16 与 --hz 不同专家放置方式下路由专家占用的主机内存和解码速度" width="900">
</picture>

完整的放置与预填充基准测试：[docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)。

### 💻 同一模型跑在 4 GB 笔记本上

在 **RTX 3050 4 GB + 16 GB 内存**上,专家从 NVMe SSD 流式读取,最热的缓存在内存和显存中,下一层的专家提前读取:**约 7 tok/s**,不做量化(从源码进行 CUDA 构建)。

```bash
python3 scripts/run_qwen4.py   # 按你的 GPU 和内存选择设置
```

原理、实测与限制: [docs/i18n/zh-CN/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 同一台笔记本上生成带声音的视频

**MiniMax H3 pruned** 连同 32B 文本编码器，**BF16 共 91.7 GB**，在 ComfyUI 中**约 11 分钟**生成一段 5 秒带声音的视频（960×544）：无量化，使用 4 步 turbo LoRA，权重从 SSD 读取。工作流与实测（英文）：[docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ 无损 KV 缓存（`--kvz`）

`--kvz` 即时对 K、V 缓存行做**逐位精确**的压缩（每行 `1.5 × head_dim + 8` 字节，而不是 `2 × head_dim` → KV 显存 **0.77–0.81×**；Muse Glimmer 为 0.84×），罕见的异常值进入按需增长的溢出池。在 **CUDA、Vulkan 和 Metal** 上支持类 Llama 模型、LFM3、Qwen3.5、SenseNova-Loop、Gemma 4、Muse Glimmer 和 Qwen4（不支持 Dory 2.0）。

| 模型 | 上下文 | KV 缓存（BF16 → `--kvz`） | 比例 | 对解码的影响 | 溢出池 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok`（上下文 ~3.9k） | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%`（`27.18 → 27.19 ms/tok`，上下文 ~3.9k） | `0.05 MiB` |

<details>
<summary><strong><code>--kvz</code> 的工作原理与各模型细节</strong></summary>

- 每行为每个值存储一个字节的符号 + 尾数，以及相对于该行最大指数的 4 位指数码，外加 8 字节的行头，最多容纳 3 个转义指数；转义更多的行原样进入按需增长的溢出池（空间不足的预填充块会在扩容后重新计算）。
- 批量预填充写入的缓存与 BF16 逐位一致。解码注意力对每两个 GQA 查询头只读取并解码一次每个 K/V 行，并把键拆分到各个块。从 0.3.0 起，有无 `--kvz` 时拆分方式相同，因此 logits 逐位一致；此前求和顺序可能不同（`|ΔPPL| ≤ 0.2%`）。
- 在 RTX 3050 上，上下文为 `8192` 时，Qwen3.5-0.8B（`head_dim 256`，`0.77×`）从 `96 → 74 MiB`，在约 ~6.7k 个 token 处解码 `12.66 → 11.15 ms/tok`（KVZ 把键拆分到空闲块上）。在 Qwen4 上（包括使用 `--kv-host` 时），QSA 只写入和解码被选中的 KVZ 行。

</details>

---

<a id="cachez"></a>

## 💬 压缩的对话缓存（`--cachez`）

`amafloat-serve` 把较早的聊天保存在主机内存中，切回时无需重新预填充。`--cachez` 把它们**逐位精确地存进约 ⅔ 的空间**：`--cache-ram` 能容纳 1.5× 的聊天数，恢复后的聊天以相同的 token 和 logits 继续。它压缩 KV 行和循环状态（Gated DeltaNet、短卷积），适用于所有带对话缓存的引擎：CUDA、Vulkan 和 Metal。

| RTX 3050 Laptop, i5-11400H | 缓存的聊天 | 每个聊天的内存（普通 → `--cachez`） | 比例 | 解码 | 切换聊天的额外时间 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B**（DeltaNet + 注意力） | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B**（仅注意力） | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **压缩了什么：** KV 行压缩到 **0.65×**，Gated DeltaNet 状态（每个 Qwen3.5-0.8B 聊天无论多短都占 18 MiB）压缩到 **0.73–0.74×**。
- **代价：** 保存的聊天由低优先级线程在后台压缩，未压缩完也能恢复。切回聊天时只需等待解压。切换后回答的前半秒里，由于上一个聊天正在压缩，解码最多会慢 3 %（表中展示的正是这一段：48 个 token）。在压缩完成之前，最多有两个保存的聊天按完整大小占用 `--cache-ram` 之外的空间。
- **与 `--kvz` 一起使用：** 两者可以配合，活跃聊天占用更少显存，保存的聊天占用更少内存。`--kvz` 行保存为普通行，恢复时重新编码。在 Qwen3.5-0.8B 上同时启用两者，切回 1.0k–2.7k token 的聊天需要 0.10–0.13 s。
- **已验证：** 每个状态经过“保存 → 压缩 → 恢复”后的 SHA-256，以及 Qwen3.5-0.8B 上 200 个 token 贪心运行（中途发生十次逐出）的全部 logits，覆盖 BF16 和 `--hz`，有无 `--kvz`。

<details>
<summary><strong><code>--cachez</code> 的工作原理</strong></summary>

- **KV 行：** 相对于通道均值的指数、相对于通道常见符号的符号位以及最高尾数位用 rANS 编码；上下文是该通道分布的形状。其余六个尾数位看起来是随机的，原样存储。
- **DeltaNet 状态：** 状态是外积的衰减和，在某些层中接近低秩。每个 128 × 128 矩阵有两种存法：量化的低秩因子加上到每个值的精确整数距离，或根据行、列尺度预测的指数，取较小者。
- **安全性：** 每个片段都带 CRC-32。若不匹配，服务器会丢弃该条目并重新处理提示。
- **不用于显存：** 活跃状态保持原样。固定大小的格式只能为 1.5 GB 的模型节省约 2 MiB，而内核会原地更新状态，放不下的值将无法恢复。

</details>

---

<a id="variants"></a>

## 🧬 模型变体（`--base`、`--variant`）

模型的修改副本（abliteration 及其他低秩修改）在磁盘上几乎不占空间，在显存中也只占模型的一小部分。两者都是**逐位精确**的：增量能逐字节还原派生的 `.safetensors`。

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | 不使用变体 | 使用变体 |
| :--- | ---: | ---: |
| 磁盘上的第二个模型 | `3.458 GB` | **`17.2 MB`** |
| 两者在显存中的权重（`--hz`） | `4500 MiB`（4 GB 放不下） | **`2805 MiB`** |
| 解码，RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **磁盘：** 与基础模型相同的张量只存引用；被修改的矩阵存为一对秩 1 因子加上每个权重的精确修正。这里 286 个张量中有 242 个相同，44 个为增量；编码耗时 13 s。
- **显存：** 相同的张量只加载一次；只有被修改的矩阵拥有自己的压缩副本。内核不变，变体的输出与单独运行派生模型相同。

> [!NOTE]
> 修改为低秩时增量才划算。普通微调会独立改变每个权重，此时 `compress --base` 按常规方式存储这些张量。`--variant` 适用于 CUDA 巨型内核上的 LFM3，不能与 `--kvz`、`--spec`、`--parallel` 或 `--gpus` 同用。

---

## 🧩 压缩模型上的 LoRA、DoRA 与 Heretic（`amafloat mod`）

无需解包即可对 `.amaf` 模型应用 LoRA、rsLoRA、DoRA、IA³、Heretic、增量或替换权重：合并成新模型，
或作为旁挂的叠加层。

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

未被修改触及的权重保持原样的位，叠加层与合并给出相同的位。
指南与测量：[docs/modifications.md](modifications.md)。

---

<a id="diffusion"></a>

## 🎨 扩散模型：`diffusers` 与 ComfyUI

**`amafloat-torch`** 让任何 PyTorch `Linear`、`Conv` 或 `Embedding` 层的 BF16 权重以霍夫曼编码留在显存中（约为 BF16 的 ~69%），并在执行前用单独的 CUDA 流预取并解码每一组：**潜变量逐位一致，PNG 逐字节一致**。空闲显存允许时，可用 **`set_budget()`** 让最热的层保持 BF16 解码状态。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB：去噪器权重显存与生成时的峰值显存，BF16 对比 AmaFloat，包括 diffusers 中的 SANA 600M 和 ComfyUI 中的 Wan2.1 1.3B" width="900">
</picture>

| 任务（RTX 3050 4 GB） | 去噪器显存 | 峰值显存 | 每步开销 | 输出与 BF16 对比 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%`（2048² 时 `+0.7%`） | **PNG 逐字节一致** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%`（768 MiB 预算时 `+1.0%`） | **潜变量逐位一致** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

完整的 `diffusers` API、`save`/`load`、ComfyUI 节点以及速度与预算曲线：[docs/diffusion.md](diffusion.md) 和 [comfyui/README.md](comfyui.md)。

<sub>🎨 同时使用多个 LoRA，无损压缩存储，未启用的不占显存：<a href="diffusion.md#lora">Multi-LoRA</a>（<code>amafloat-torch</code> 0.3.0 起）。</sub>

### 安装 ComfyUI 节点

在 ComfyUI 文件夹中运行一条命令，无需编译（[Windows 便携版](comfyui.md#-install)，[图文指南](comfyui.md)）：

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### 面向 ComfyUI 的社区检查点

[GavChap](https://github.com/GavChap) 把 OpenMOSS-Team 的 [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) 和 [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) 转换为 AmaFloat。每个检查点从 10.16 GB 降到 7.00 GB（小 31.18%）。

在 GavChap 的测试中，无论是否使用 LoRA，SFT 生成的图像都与 BF16 参考逐像素一致。安装说明和验证细节见[模型卡](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat)。

---

<a id="speech"></a>

## 🗣️ 文本转语音：Qwen3-TTS

**`amafloat-tts`** 和 `amafloat-serve` 中的 **`/v1/audio/speech`** 使用 [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) 说 10 种语言，在 4 GB 笔记本上快于实时。权重在显存中保持 Huffman 编码。**1.7B 模型以 BF16 运行时放不进 4 GB；压缩后可在其上以 1.8 倍实时速度运行。**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: Qwen3-TTS 的显存权重与速度，BF16 对比 AmaFloat" width="900">
</picture>

| 模型（RTX 3050 4 GB） | 显存中的权重 | 速度，× 实时 | 首段音频 | 与 BF16 的输出对比 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 种现成声音 | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **音频逐字节相同** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, 按描述生成声音 | BF16 放不下 → `1982 MiB` | `1.8` | `414 ms` | **音频逐字节相同** (T4) |

另有：[1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat)，含同样 9 种声音并支持风格指令；以及 [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) 和 [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat)，可**用一小段录音克隆声音**（`--ref-audio`）。

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 在模型页面试听](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · 声音、服务器选项以及与原版的比较: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code>（0.4.0 或更高版本）会在 Windows 和 Linux 上安装 Vulkan 版 <code>amafloat-tts</code>。在 Linux 的 NVIDIA 显卡上，<a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a> 中的 CUDA 程序更快，需要 CUDA 13 库。</sub>

---

<a id="vulkan-engine"></a>

## 🌐 跨平台后端：Vulkan 与 Metal

### Vulkan 引擎（`amafloat-run --backend vulkan` / `pip install amafloat`）

在 **AMD、Intel 和 NVIDIA** GPU 上运行快速引擎的算子列表，BF16 与 `--hz` 使用相同的 GEMV 求和顺序，因此 logits 逐位一致。支持类 Llama 模型、LFM3、Nanbeige、Phi-3/3.5/4-mini、Qwen3.5、SenseNova-Loop、Gemma 4（稠密）、Muse Glimmer 1.5 和 Qwen4 MoE（`--expert-vram`、`--expert-cache`、`--kv-host`），以及 `--kvz`、批量预填充和对话快照。

| 模型（RTX 3050 Laptop，Vulkan） | BF16 解码 | `--hz` 解码 | 批量预填充（`~2.3k` tok） | 对比 CPU 参考（200 步） |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B**（仅 `--hz`） | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | max \|Δlogit\| 0.94（对比 CUDA） |
| **Qwen4 MoE**（6 层测试） | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Vulkan 引擎技术细节与设备要求</strong></summary>

- **执行模型**：一个 token 的每个算子对应一次 compute dispatch（`shaders/ops.comp`，通过缓冲区设备地址读取算子表），一次性录制到命令缓冲区，dispatch 之间设有屏障。在 RTX 3050 上 CUDA 巨型内核仍然更快（Qwen3-0.6B，BF16/`--hz`：`127/147` 对 `112/116`），因为算子之间的屏障会让 GPU 空闲。
- **批量预填充**：提示按最多 256 个 token 的块处理（`AMAF_VK_PF_SECS`、`AMAF_VK_PF_MB`；缓冲区从 16 个 token 起按需增长并可自动回退；16 项的 LRU 图缓存；`AMAF_VK_PREFILL=0` 可关闭）。在 Intel UHD (TGL) 上，预填充从 `10 → 28 tok/s`（534 个 token）。批量处理的提示词与逐 token 处理的舍入不同：当 BF16 没有剩余显存做批处理而 `--hz` 有时，两者的 logits 可能不同；双方都设 `AMAF_VK_PREFILL=0` 时逐位一致。
- **`--kvz` 与快照**：KVZ 逐位一致（`Gemma 4 E2B`，`--ctx 2048`：KV `36 → 27.6 MiB`；`Qwen3-0.6B`，300 个 token：溢出 109 KB）。快照适用于所有模型，也可配合 `--kvz`。
- **要求**：Vulkan 1.2，具备缓冲区设备地址、标量块布局、16 位存储、`shaderInt64`，子组大小为 32（wave64 作为两个 32 通道簇运行）。构建需要 `glslc`（`GLSLC=path`）。不支持 `lavapipe`。AMD 上可以运行但尚未调优：Strix Halo 的报告见 [#25](https://github.com/AmaLS367/AmaFloat/issues/25)，Radeon RX 9070 见 [#48](https://github.com/AmaLS367/AmaFloat/issues/48)。Intel UHD (TGL) 运行正确（Gemma 4 E2B 为 `0.2 tok/s`）。
- **验证**：`AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan`（与 `.github/workflows/vulkan-hw.yml` 一致）。

</details>

<a id="metal-engine"></a>

### Metal 引擎（`amafloat-run --backend metal`）

> [!NOTE]
> 在没有 Mac 的情况下开发：生成的 MSL 3.0 在 CPU 模拟器中测试，Metal 宿主代码针对 `aarch64-apple-darwin` 编译。首批真机运行（M3 Max，Qwen3-0.6B 和 Qwen3-8B）中 BF16 与 `--hz` 的 logits 完全一致；`--hz` 节省 28–30% 的权重内存，但解码速度只有 BF16 的 35–42%（[结果](../../community-benchmarks.md#12-apple-m3-max)）。欢迎提交基准测试与调优！

通过 `amafloat-gpu` 的 `device.rs` API 共用完全相同的 Rust 引擎（`vkfast.rs`、`vkq4.rs`、`vkprefill.rs`），`ops.comp` 在构建时编译（`glslc` → `spirv-cross --force-temporary` → MSL 3.0）。在统一内存的 Apple Silicon 上，所有缓冲区使用共享存储（Qwen4 专家、`--kv-host` 和预填充临时区零拷贝）。支持 Vulkan 的所有模型和选项（`--hz`、`--kvz`、批量预填充、快照、`amafloat-serve`）。

| Metal 路径验证（CPU MSL 模拟器） | 对比参考（teacher forcing） | BF16 对比 `--hz` | KVZ 对比普通 KV |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | max \|Δlogit\| 0.28（CPU 参考），贪心一致 | 逐位一致 | 逐位一致 |
| **Qwen3.5-0.8B** | max \|Δlogit\| 0.47，贪心一致 | 逐位一致 | 逐位一致 |
| **Gemma 4 E2B** `--hz` | max \|Δlogit\| 0.63，对比 CUDA 巨型内核 | — | — |
| **Qwen4 MoE**（6 层测试） | max \|Δlogit\| 0.06 (Vulkan: 0.06) | 逐位一致 | — |
| **2 层合成测试套件**（Qwen3、LFM3、Nanbeige、Phi-3、Qwen4） | 完整的 `cargo test` 套件（`KVZ`、`--kv-host`、`--expert-cache`、预填充回退、快照） | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Metal 模拟器与 macOS 构建说明</strong></summary>

- Apple GPU 的 threadgroup 内存为 32 KB（以 bf16 暂存的矩阵输入最多支持 `K` = 15360；更宽的输入，例如 Muse Glimmer 30B 的 MLP，暂存在设备内存中）。`AMAF_MTL_CORES` 覆盖自动猜测的 GPU 核心数；`AMAF_MTL_U64=1` 选择 64 位流的构建。
- Linux 上的 CPU 模拟器检查：`AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`。

</details>

<a id="vulkan-metal"></a>

### 独立 GPU 内核（`amafloat-gpu`）

`mistral.rs` 的内核集合（`hgemv` + 偏置、`dequant_bf16`、`gather_rows`）和 8 位 `hgemv8`（`LB = 8 / 10 / 12`），以 Vulkan compute（GLSL → SPIR-V）和 Metal（MSL）实现，与 `reference.rs` 逐位一致。

`gpu-bench`（Vulkan，RTX 3050 Laptop，Qwen3.5-0.8B 第 0 层矩阵，霍夫曼对比普通 BF16）：

| 矩阵 | BF16 | 霍夫曼（Vulkan） | Vulkan 加速比 | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us`（`--gps 32` 时 `71.5 us`） | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong><code>amafloat-gpu</code> 命令与硬件说明</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- 已在 RTX 3050（FTZ 复制实现）和 Intel UHD (TGL) 核显（`DenormPreserve`）上验证逐位精确。由于 SIMD32 寄存器溢出（333 次），Intel UHD 比 BF16 慢 ~10×。
- 8 位（`LB = 10`，FP8 / INT8 的默认值）：Vulkan 上为普通 8 位的 x0.58–0.62（`LB = 12` 时 x0.45）；CUDA 上为 x0.67–0.79。`AMAF_VK_STATS=1` 打印管线统计信息。

</details>

---

<a id="how-it-works"></a>

## ⚙️ 工作原理

每个 BF16 值由一个 **8 位高字节**（符号 + 8 位指数中的高 7 位，在训练好的神经网络中分布高度偏斜）和一个 **8 位低字节**（指数最后一位 + 7 位尾数，熵接近均匀分布）组成。

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

在 `mistral.rs`（`AmaFloatLayer`）中，权重在显存里保持压缩，按操作类型分派：

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>技术深入：GPU 布局、寄存器解码、批量预填充与推测验证</strong></summary>

- **布局（`crates/amafloat-core/src/hgemv.rs` &amp; `hgemv2.rs`）**：高字节采用规范霍夫曼编码（`≤ 8` 位 → 共享内存中的 256 项查找表），低字节原样存储。行按 `R = 4` 分组，组再合成切片，每条通道有 4 条独立位流，按字列排列以便合并读取。HZ2（CUDA 巨型内核的默认布局）把正向流与反向流配对，每对有自己的高度，并使用 `L2::128B` 预取提示。
- **解码循环与调度**：64 位左对齐的寄存器缓冲区提前一个字补充；FMA 保持 `dot8` 的求值顺序。巨型内核的 warp 从原子工作队列中领取切片，并在网格屏障之前把第一个切片预热到 L2。
- **随机行访问（嵌入层）**：巨型内核为每第 4 组保存位偏移（~3.8 MB）；`mistral.rs`（`amafloat_gather_rows`）则以 O(1) 定位切片，每个 warp 解码一行，不占额外显存。
- **寄存器 / 功耗**：`128` 个寄存器，每个 SM `2` 个块，`0` 次溢出。在 40 W 的 RTX 3050 Laptop 上，解码器受限于 ALU（`~1360 MHz`，BF16 为 `~1560 MHz`）。
- **批量预填充**：逐 token 算子表按 `AMAF_PREFILL_T` 分块（512；使用 `--hz` 时一次解码的矩阵供 2 个块使用，使用 `--offload` 时一次复制的矩阵供 4 个块使用）；GEMV 变为 `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish`；`sm_80+` 使用 FlashAttention-2 风格的张量核心注意力（`fattn.cu`）。
- **推测验证（`SPEC_T = 4`）**：每个权重只为 4 个候选 token 解码一次，求和顺序与解码完全一致；DeltaNet 状态和卷积环会做快照并恢复到已接受的 token，因此贪心输出保持逐字节一致。
- **微基准测试**：`gemv-bench hg` 单独对比霍夫曼与 BF16（RTX 3050 上 `x1.17–1.31`）；`--profile` 配合 `-DHZ_TRACE` 给出每个块的时间线。

</details>

---

<a id="architecture"></a>

## 🏗️ 架构与仓库结构

| 组件 | 作用 |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | 纯 Rust（不依赖 ML/GPU）的霍夫曼、varbit（`1..=64` 位）和隐藏量化网格编解码器（`rowint.rs`），`.amaf` 容器（v3–v6，可读 v1 和 v2；每个张量带 CRC-32），safetensors 读取器，熵统计，GPU 布局（`hgemv.rs`、`hgemv2.rs`），以及基于 rayon 的 CPU GEMV / 反量化 / 行收集（`cpu.rs`） |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | `amafloat` CLI：`run`、`serve`、`benchmark`、`pull`、`models`、`list`、`doctor`、`analyze`、`compress`、`decompress`、`verify`、`check`、`info`、`bench`、`scan`、`mod`（[指南](cli.md)） |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | `.amaf` 模型的权重修改（LoRA、DoRA、IA³、Heretic、增量、替换）：在 CPU 和 CUDA 上合并与叠加（[文档](modifications.md)） |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | `amafloat scan` 背后的模式扫描器：在 `.gguf`、`.safetensors` 和 `.amaf` 模型中寻找可压缩的结构，并以字节计价（[文档](cli.md#pattern-scan)） |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | CUDA 常驻巨型内核（`fast.rs`、`fast_q4.rs`、`mega.cu`、`--spec`/`--mtp`、`--kvz`、批量预填充），Vulkan 与 Metal 引擎（`vkfast.rs`、`vkq4.rs`、`vkprefill.rs`），candle 参考实现（`qwen35.rs`、`llama.rs`、`qwen4.rs`），`amafloat-run`，支持 OpenAI/Ollama/Anthropic 的 `amafloat-serve`，`gemv-bench`，`vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Vulkan（`amafloat.comp`、`vulkan.rs`）与 Metal（`amafloat.metal`、`metal.rs`）内核（BF16 / 8 位 GEMV、反量化、收集）；`device.rs` 之后的统一引擎内核（`ops.comp` → SPIR-V / MSL）；CPU 复制实现（`reference.rs`）、`gpu-bench`、CPU 上的 MSL 模拟器（`tools/metal-emu`、`emu.rs`） |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | CLI 与 PyTorch 适配器共用的 CUDA 块/字典解码器、显存测量和公式搜索；构建不依赖 Python 和 PyTorch |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | PyTorch / `diffusers` 包 **`amafloat-torch`**（`import amafloat`，与 PyPI 上的 CLI 包 `amafloat` 相互独立）：显存中的霍夫曼编码 BF16/FP16/F32 权重和打包的预量化网格权重，按组解码（`kernels/flat.cu`），支持旁路流预取、共享权重、`pin_large`、`save` / `load`、`set_budget`，以及 [`comfyui/`](../../../comfyui) 中的 ComfyUI 节点（[docs/diffusion.md](diffusion.md)、[docs/hidden-quantization.md](hidden-quantization.md)） |
| `mistralrs-quant` 集成 | `AmaFloatLayer`（`QuantMethod`）、`IsqType::AmaFloat`（`--isq amaf`）、CUDA 内核（`amafloat_hgemv`、`amafloat_dequant_bf16`、`amafloat_gather_rows`）、经由 `amafloat_core::cpu` 的 CPU 路径，以及 `UnquantLinear` 回退 |

---

<a id="roadmap"></a>

## 🗺️ 路线图

### ⚡ 速度

在 BF16 解码已经受限于内存带宽的地方，`--hz` 应当明显快于 BF16。在 CUDA 之外目前还做不到，因为瓶颈是 Huffman 解码器。以下所有工作都保持输出逐位一致。

- [ ] 解码器基准测试：用一条简短命令给几种 GEMV 内核变体计时，供 AMD 和 Apple GPU 用户测试
- [ ] Metal 上的 `--hz` 解码：在 M3 Max 上只有 BF16 速度的 32–42%（[#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)）。先试 64 位流（`AMAF_MTL_U64=1`），再逐内核分析
- [ ] Muse Glimmer 30B 在 Metal 上的 BF16 解码：M3 Max 上 128 个 token 为 2.0 tok/s，llama.cpp 约 7.1（[#51](https://github.com/AmaLS367/AmaFloat/issues/51)）。先测量从设备内存读取宽 GEMV 输入的开销：用较小的模型分别开启和关闭（`AMAF_VK_XCAP`）
- [ ] Metal 上大模型长时间运行：同一模型 16 个 token 时为 4.1 tok/s，128 个时为 2.0。查明原因（内存压力、发热还是我们的代码）
- [ ] AMD 上的 Vulkan `--hz` 解码：RX 9070 上 Qwen3-4B / 8B 只比 BF16 快 4.8% / 6.0%（[#48](https://github.com/AmaLS367/AmaFloat/issues/48)），Strix Halo 上 Qwen4-35B-A3B 为 13.9 tok/s（[#25](https://github.com/AmaLS367/AmaFloat/issues/25)）。`op_gemv_hz` 中的 SGPR 溢出已消除（64 位除法）；需要在真实显卡上重新测量
- [ ] 使用 `--hz` 的超小模型：RX 9070 上 Qwen3.5-0.8B 慢 13.5%，M3 Max 上 Qwen3-0.6B 慢 57.9%
- [ ] Metal 上的 prefill：GEMM 使用 SIMD-group 矩阵指令（M3 Max 上 Qwen3-8B BF16 读入 241 tok/s，llama.cpp 在更长的提示词上为 827；Muse Glimmer 30B 在 177 个 token 上为 5–24 tok/s，各次运行差异较大）
- [ ] Vulkan 上的 prefill：cooperative matrix GEMM 和 prefill attention 内核
- [ ] 带 `--hz` 的 prefill：目前每个分块都先把每个矩阵解码为 BF16（RX 9070 上 Qwen3-4B 慢 8% 到 30%）
- [ ] 带 `--hz` 的加载时间：把 GPU 布局存进 `.amaf`，而不是每次启动都重新压缩权重（RX 9070 上 Qwen3-8B：12.4 秒，BF16 为 5.1 秒）

### 下一步

- [ ] 支持 basalt / strata 引擎
- [ ] Vulkan：稠密模型的 `--offload`
- [ ] Windows：在真实 PC 上测试 TUI 和 ComfyUI 安装程序

### 以后

- [ ] 扩散模型：FLUX.1 / Wan 14B / SD3.5 基准测试，包括宽模型上的 LoRA 速度
- [ ] Qwen4 按块读取 `.amaf` 之外的压缩 n-gram 表：为通用负载提供 O(1) 快速查找

### `--bit-split` 的更多场景

- [ ] 大于内存的 MoE：不常用专家的精确位放在 SSD 上
- [ ] 配合 `--offload`：grid 的部分层也放在主机内存，使 4 GB 显卡可跑 7–8B 稠密模型
- [ ] 配合 `--kvz`，在相同显存中支持更长上下文
- [ ] 从 `.amaf` 加载 Gemma 4：按行读取逐层嵌入
- [ ] `--gpus`
- [ ] Vulkan 和 Metal

### 等待硬件

- [ ] Metal：用于 `--parallel` 的多 token GEMV

### 研究

- [ ] 根据其他行预测权重，超越逐权重熵

### 实验

值得实现并测量的想法，而非承诺。只有在输出相同且更快时才会保留。

- 🧪 `--bit-split`：用不带 Huffman 编码的普通 5–6 位权重做草稿。草稿占一半以上时间，受限于解码而非内存带宽
- 🧪 `--bit-split`：每遍权重检查 8 个 token 而不是 4 个，让更长的草稿变得划算

<details>
<summary><strong>已完成的里程碑（19 项）</strong></summary>

- [x] 编解码器与容器：`.safetensors` ↔ `.amaf`（每张量 CRC-32、`1..=64` 任意位宽、8 位 `FP8`/`INT8` GEMV、隐藏的量化 `rowint` / `f32_wide`），CPU 参考实现（`amafloat-core`）
- [x] PyPI 上的 `amafloat` CLI（`pip install amafloat`）以及 GitHub Release 独立 ZIP，包含 `run`、`serve`、`benchmark`、`pull`、`doctor` 和编解码工具
- [x] 快速的 BF16 常驻 CUDA 巨型内核（约为带宽上限的 ~90%）与显存内霍夫曼解码 `--hz`（HZ2 配对流 + `L2::128B` 预取）
- [x] `HgemvLayout` 原生支持 `K % 256 ≠ 0`（无零填充）
- [x] 架构：Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon、Qwen3.5（DeltaNet + 门控注意力）、LFM3、Gemma 4（稠密）、Phi-3 / Phi-3.5 / Phi-4-mini、Nanbeige 4.3（循环层）、Dory 2.0（循环层，CUDA）、Qwen4-35B-A3B MoE（`--expert-cache`、`--kv-host`）、Muse Glimmer 1.5 30B
- [x] 推测解码（`--spec` 提示查找，覆盖除 Dory 2.0 外的所有巨型内核模型）、Qwen3.5 与 SenseNova-Loop 的 MTP 头（`--mtp`）以及 DFlash 2 草稿模型（`--dflash`，Nanbeige4.3-3B 上 ×1.24–×1.90），输出逐字节一致
- [x] `amafloat-serve` 的并发请求批处理（`--parallel`，每步最多 4 个请求，logits 逐位一致；CUDA 和 Vulkan 上支持所有模型，包括 Qwen4 MoE；也可配合 `--kvz`，CUDA 上还可配合 `--bit-split`）
- [x] CUDA 巨型内核、`serve` 和 `benchmark` 中的多 GPU 分层（`--gpus 0,1`，用 `--gpu-layers` 不均匀划分）
- [x] 稠密模型的 CPU/内存层卸载（`--offload`）：经由 PCIe 逐位一致，或在 CPU 上计算；CUDA 巨型内核
- [x] 位拆分权重（[`--bit-split`](#bit-split)）：显存中保留 BF16 权重大小的 43–44 %（`grid` 为 34 %），其余位在主机内存，贪心输出逐位一致，支持所有稠密模型；CUDA 巨型内核
- [x] 批量预填充（cuBLAS GEMM + `sm_80+` 上 FlashAttention-2 风格的张量核心内核）
- [x] CUDA、Vulkan 和 Metal 上的无损压缩 KV 缓存（`--kvz`）
- [x] OpenAI / Ollama / Anthropic 服务器（`amafloat-serve`）：流式输出、工具调用、结构化输出（`llguidance`）、logprobs、`n`、对话缓存（`--cachez`：无损压缩）
- [x] `mistral.rs` 集成（CUDA 和 CPU 上的 `--isq amaf`）
- [x] Vulkan 后端（`amafloat-run` / `amafloat-serve --backend vulkan` + `amafloat-gpu` 内核）：批量预填充（×4.7–×8.9）、`--kvz`、快照、Qwen4 MoE
- [x] Metal 后端（`--backend metal`）：MSL 3.0 内核与引擎已通过 CPU 模拟和 `aarch64-apple-darwin` 构建验证
- [x] OpenGL 后端（`--backend opengl`，Linux）：在没有 Vulkan 的 GPU 上运行 BF16 类 Llama 模型，已在 Fermi GT 730 上测试
- [x] 扩散模型（`amafloat-torch` + ComfyUI 节点）：SANA 600M（`−280 MiB`）、Wan2.1 1.3B（`−896 MiB`）、`set_budget` 混合显存预算
- [x] 无 GPU 的 CI：rustfmt、clippy `-D warnings`、测试、用 `--engine mock` 验证 SDK、在容器中构建 CUDA PTX

</details>

---

<a id="contributing"></a>

## 🤝 参与贡献

欢迎提交错误报告、你的硬件上的基准测试（尤其是 Apple Silicon 和 AMD GPU）以及新架构：见 [CONTRIBUTING.md](../../../CONTRIBUTING.md)。`scripts/check.sh` 可在没有 GPU 的情况下运行 CI 的全部检查。变更记录：[CHANGELOG.md](../../../CHANGELOG.md)。

---

<a id="prior-art"></a>

## 📚 相关工作与许可证

| 项目 | 关系 |
| :--- | :--- |
| **DFloat11** | 面向 LLM 的熵编码无损权重压缩 |
| **[NWC](https://github.com/parda21/NWC)** | 神经权重压缩 |
| **[nf12](https://github.com/dphnAI/nf12)** | 无损 / 近无损的浮点权重压缩 |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | 用于 LLM 服务的快速 GPU 解压 |
| **[q12h](https://github.com/wcarsond/q12h)** | 用于权重和 FlashAttention KV 缓存的固定步长无损 bf16（Q12KV）；启发了 AmaFloat 的无损 KV 缓存压缩 |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | 高性能 Rust LLM 推理引擎，`--isq amaf` 集成所在的项目 |

采用 [Apache-2.0](../../../LICENSE) 许可证。

---

[🌐 所有语言](../README.md) · [命令行](cli.md) ➡️
