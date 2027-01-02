🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · **简体中文** · [日本語](../ja/community-benchmarks.md) · [한국어](../ko/community-benchmarks.md) · [Español](../es/community-benchmarks.md) · [Português (Brasil)](../pt-BR/community-benchmarks.md) · [Français](../fr/community-benchmarks.md) · [Deutsch](../de/community-benchmarks.md) · [Italiano](../it/community-benchmarks.md) · [Türkçe](../tr/community-benchmarks.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · **社区基准测试**

> 本页为译文。如与[英文原文](../../community-benchmarks.md)不一致，以原文为准。

---

# 🌍 社区基准测试

社区测量结果和维护者的参考运行。除 [ComfyUI 报告](#comfyui-results)外，每个独立结果都来自 [`scripts/benchmark.py`](../../../scripts/benchmark.py) 和附有完整 JSON 的[基准测试 issue](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml)。维护者精选的运行：[model-benchmarks.md](model-benchmarks.md)。

[结果](#results) · [RTX 5080 图表](#rtx-5080-4b-9b) · [GPU 表](#gpu-results) · [CPU 与编解码器](#cpu-results) · [ComfyUI](#comfyui-results) · [提交记录](#submissions) · [运行方法](#run-it) · [选项](#options) · [测试方法](#what-is-measured)

> [!TIP]
> **测一测你的机器：** 运行 `python3 scripts/benchmark.py`（一条命令，GPU 或仅 CPU 均可），并通过它打印的链接提交 — 见[运行方法](#run-it)。

---

<a id="results"></a>

# 📊 结果

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="RTX 5080 16 GB 社区基准测试：总显存与解码速度，BF16 对比 AmaFloat --hz，涵盖 Qwen3-4B、Gemma-4-E4B-it、Mistral-7B-v0.2、Llama-3.1-8B、Qwen3-8B 和 Qwen3.5-9B" width="900">
</picture>

- **显存放得下的 4B–7B 模型（RTX 5080 16 GB）：** `--hz` 使解码加快 **+16.8% 至 +27.2%**（`Qwen3-4B` +21.0%，`Gemma 4 E4B` +16.8%，`Mistral-7B-v0.2` +27.2%），同时节省 **2.0–3.7 GiB** 显存。
- **16 GB 显卡上的 8B–9B 模型：** 在 Windows WDDM 上，BF16 权重加 KV 缓存会溢出到主机内存（`2.6–5.3 tok/s`）；`--hz` 把一切留在显存中，达到 **70.6–79.4 tok/s**（快 **×15.0 至 ×27.1**）。
- **16 GB 上的 19 GB 模型：** `SenseNova-Loop-9B` 的 BF16 无法加载（内存不足）；`--hz` 以 **41.4 tok/s** 运行（[#11](#11-nvidia-geforce-rtx-5080)）。
- **0.6B 微型模型与 CPU：** 在 `Qwen3-0.6B` 上，内核与霍夫曼的固定开销在快速或 ALU 较弱的 GPU 上占主导（参考 RTX 3050 为 `+15.9%`，RTX 4080 Laptop 为 `+2.0%`，RTX 5080 为 `−8.3%`，RTX 2050 为 `−34.8%`）。在 CPU GEMV 上，AmaFloat 以速度（`−69% to −84%`）换取 `~31%` 的内存节省。每次运行都验证了逐位一致的 `.amaf` 压缩（BF16 大小的 `66.9–67.7%`；重复的 `lm_head` 只存一次时为 `53.6%`）。
- **RX 9070 16 GB 上的 Vulkan：** `--hz` 在 `Qwen3-4B`（+4.8%）和 `Qwen3-8B`（+6.0%）上略快于 BF16，且少用 2.1–4.4 GiB 显存；在超小的 `Qwen3.5-0.8B` 上慢 13.5%。
- **Apple M3 Max，Metal 引擎首次在真实硬件上运行：** BF16 与 `--hz` 的 logits 一致。`--hz` 让权重内存减少 28–30%，但解码速度只有 BF16 的 35–42%：Metal 内核尚未调优。

<a id="gpu-results"></a>

## 💻 GPU 解码（BF16 对比 `--hz`）

只应在模型和 GPU 都相同的行之间比较。`×N` 表示 BF16 在 Windows WDDM 上溢出到主机内存而 `--hz` 留在显存中的运行；`OOM` 表示 BF16 完全无法加载的运行。

| GPU | 模型 | BF16 tok/s | `--hz` tok/s | 加速比 | VRAM Δ | Logits | 运行 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | 一致 | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | 一致 | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | 一致 | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *（溢出）* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *（溢出）* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *（溢出）* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | 一致 | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | 一致 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | 一致 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | 一致 | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(权重)* | 一致 | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(权重)* | 一致 | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | 一致 | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 CPU GEMV 与 🗜️ 编解码器

全部 14 份提交都通过了 `.amaf` 逐位一致验证（BF16 大小的 `66.85–67.68%`，Qwen3-0.6B 因重复的 `lm_head` 只存一次而为 `53.57%`；各模型的编解码速度见各份提交）。请注意，`amafloat bench` 对比的是 AVX2+FMA / NEON 向量化的 BF16 GEMV 内核（受限于内存），而端到端的 `mistral.rs --cpu` 解码速度与 BF16 相同，同时稳态内存减少约 ~46%（[README](README.md#cpu-benchmarks)）。

| CPU | 模型 | BF16 | AmaFloat | Δ | 编解码器（压缩 / 验证） | 运行 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770（8T，无 AVX2） | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 ComfyUI 中的图像

由用户在自己的帖子中报告，并非用 `scripts/benchmark.py` 测量。

| GPU | 模型 | 文件 | 估计显存峰值 ¹ | 每张图时间 | 图像 | 报告 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | 逐像素一致 | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ 作者根据 ComfyUI 的 `/system_stats`（每 0.2 秒读取一次）估算。880×1184，25 步，cfg 2.5，er_sde，相同种子，每组在模型卸载状态下运行两次。</sub>

- 🎯 **在 INT8 之上无损：** 全部 756 个张量通过校验，解压文件的 SHA-256 与原文件一致。另一位用户确认了文件大小和像素一致。
- 💾 **显存差异并非全部来自压缩。** 权重缩小约 730 MiB。其余可能是因为采样时卸载了空闲模型（如文本编码器）；这一点没有单独测量。

---

<a id="submissions"></a>

## 📋 按机器列出的提交

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**贡献者：** @watchowski · **GPU：** NVIDIA GeForce RTX 5080（`16303 MiB`，`sm_120`，驱动 `621.47`，CUDA `13.5`，`360.00 W`）· **CPU：** AMD Ryzen 7 5700X3D 8-Core Processor（`16` 线程）· **内存 / 操作系统：** `31.9 GiB`，Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**提交者：** @watchowski，见 [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **日期：** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **模型：** Qwen3-0.6B

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB （整个 GPU） | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB （整个 GPU） | 840.4 MiB | 2.24 s | 一致 |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

`-dirty` 后缀指 [#13](https://github.com/AmaLS367/AmaFloat/issues/13) 中记录、并在 [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 中合并的 Windows `loader.rs` 可移植性修复。

#### 🧮 CPU：GEMV 遍历

Qwen3-0.6B，596 M 参数，权重 1137 → 785 MiB，16 线程，10 次遍历的中位数。

| 方式 | 遍历，ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | 是 |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**提交者：** @watchowski，见 [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **日期：** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **模型：** Qwen3.5-9B

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB （整个 GPU） | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB （整个 GPU） | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, argmax 相同 |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

与 [#12](https://github.com/AmaLS367/AmaFloat/issues/12) 相同的 `-dirty` `loader.rs` 修复（[#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)）。BF16 的 GEMV 权重（`17076.0 MiB`）超过该 GPU 的 `16303 MiB` 显存，在 Windows WDDM 上溢出到系统内存，而 `--hz`（`11750.0 MiB`）留在显存中。

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | 是 |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**提交者：** @watchowski，见 [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **日期：** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **模型：** gemma-4-E4B-it

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB （整个 GPU） | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB （整个 GPU） | 6102.0 MiB | 20.18 s | 一致 |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` 是 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 的提交（已作为 `4c0726c` 合并到 `master`）。在提交的 JSON 中，`tok_s` 汇总了 2 个完成的轮次（`runs: 2`）。

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | 是 |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**提交者：** @watchowski，见 [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **日期：** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **模型：** Qwen3-4B-Instruct-2507

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | 预填充 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB （整个 GPU） | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB （整个 GPU） | 5404.8 MiB | 10.07 s | 175.8 tok/s | 一致 |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` 是 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 的提交（已作为 `4c0726c` 合并到 `master`）。两种方式都能放进 16 GB 显存。

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | 是 |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**提交者：** @watchowski，见 [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **日期：** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **模型：** Mistral-7B-Instruct-v0.2

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | 预填充 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB （整个 GPU） | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB （整个 GPU） | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, argmax 相同 |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` 是 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 的提交（已作为 `4c0726c` 合并到 `master`）。两种方式都能放进 16 GB 显存（BF16 为 16043 MiB，接近 16303 MiB 的上限）。

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | 是 |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**提交者：** @watchowski，见 [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **日期：** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **模型：** Qwen3-8B

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | 预填充 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB （整个 GPU） | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB （整个 GPU） | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, argmax 相同 |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` 是 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 的提交（已作为 `4c0726c` 合并到 `master`）。BF16 的 GEMV 权重（`15622.0 MiB`）加上 KV 缓存和运行时缓冲区超过 `16303 MiB` 显存，在 Windows WDDM 上溢出到主机内存，而 `--hz`（权重 `10910.3 MiB`，总计 `13625 MiB`）留在显存中。

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | 是 |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**提交者：** @watchowski，见 [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **日期：** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **模型：** Llama-3.1-8B-Instruct

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | 预填充 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB （整个 GPU） | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB （整个 GPU） | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, argmax 相同 |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` 是 PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) 的提交（已作为 `4c0726c` 合并到 `master`）。BF16 的 GEMV 权重（`15316.0 MiB`）加上 KV 缓存和运行时缓冲区在 Windows WDDM 上溢出到主机内存，而 `--hz`（权重 `10569.0 MiB`，总计 `13333 MiB`）留在显存中。

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | 是 |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 内存不足，<code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**提交者：** @watchowski，见 [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **日期：** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **模型：** SenseNova-Loop-9B

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | 预填充 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **失败**：内存不足（放不下） | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB （整个 GPU） | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | 是 |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**贡献者：** @compwiz21 · **GPU：** NVIDIA GeForce RTX 4080 Laptop GPU（`12282 MiB`，`sm_89`，驱动 `596.36`，CUDA 驱动 `13.2` / 工具包 `12.6`，笔记本默认功耗上限）· **CPU：** Intel Core Ultra 9 185H（`22` 个逻辑 CPU）· **内存 / 操作系统：** `31.4 GiB`，Windows 11（原生）

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**提交者：** @compwiz21，见 [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **日期：** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **模型：** Qwen3-0.6B

#### 💻 GPU：解码，BF16 对比 `--hz`

400 个 token × 3 轮交错。

| 方式 | 解码，tok/s | VRAM | GEMV 权重 | 加载 | 预填充 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB （整个 GPU） | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB （整个 GPU） | 831.4 MiB | 17.71 s | 61.8 tok/s | 一致 |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

[提交](https://github.com/AmaLS367/AmaFloat/issues/21)中的说明：Windows 原生构建（MSVC + CUDA 12.6，`--no-build`）；未使用 `--cool-to`，因此各轮 `--hz` 之间可见笔记本的温度波动（`244.9–287.1 tok/s`）；`--hz` 的预填充慢约 ~3.5×（`61.8` 对 `214.0 tok/s`），加载时间约为 ~1.8×（`17.71` 对 `9.75 s`）。运行期间不保证机器空闲（22 线程混合架构 CPU 的调度也可能影响下面的 CPU GEMV 吞吐）。

#### 🧮 CPU：GEMV 遍历

Qwen3-0.6B，596 M 参数，权重 1136.8 → 785.6 MiB，22 线程，10 次遍历的中位数，无损（最大相对差 `7.8e-4`）。

| 方式 | 遍历，ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | 是 |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**贡献者：** @wizardpro417-design · **GPU：** NVIDIA GeForce RTX 2050（`4096 MiB`，`sm_86`，驱动 `617.14`，CUDA `13.4`）· **CPU：** Intel Core i7-12650H（`16` 线程）· **内存 / 操作系统：** `31.7 GiB`，Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s（−34.8%），空闲显存 +320 MiB · <code>5114e0b010cf-dirty</code> · #4</summary>

**提交者：** @wizardpro417-design，见 [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **日期：** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **模型：** Qwen3-0.6B

#### 💻 GPU：解码，BF16 对比 `--hz`

解码在 3 轮交错、每轮 400 个 token 中测量。空闲显存和加载时间来自单独的 `amafloat-run.exe --ctx 4096` 检查，该检查也确认了输出逐位一致。

| 方式 | 解码，tok/s | 空闲显存 | GEMV 权重 | 加载时间 | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | 基线 |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | 一致 |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

[提交说明](https://github.com/AmaLS367/AmaFloat/issues/4)解释了 `-dirty` 后缀：为兼容 Windows，贡献者把 `loader.rs` 中仅限 Unix 的 `read_exact_at` 换成了可移植的 seek 和 read 操作。

#### 🧮 CPU：GEMV 遍历

Qwen3-0.6B，596 M 参数，权重 1137 → 785 MiB，16 线程，10 次遍历的中位数。

| 方式 | 遍历，ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | 是 |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**贡献者：** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**提交者：** @juanda-097 于 [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **日期：** 2026-12-30 (`benchmark.py`), 2026-12-29 （4B 和 8B）

#### 💻 GPU：用 `benchmark.py --suite vulkan,codec` 测 Qwen3.5-0.8B

400 个 token × 3 轮交错运行，AmaFloat `29681d087419`。

| 变体 | 解码，tok/s | 显存 | GEMV 权重 | 加载 | Prefill | Logits 对比 BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | 一致 |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU：用 `amafloat-run` 测 Qwen3-4B-Instruct-2507 和 Qwen3-8B

PyPI 0.3.0，400 token 的提示词，解码 255 个 token，`--ctx 4096`，交替顺序下 3 次全新运行的平均值。

| 模型 | 变体 | 解码，tok/s | 显存 | 加载 | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

BF16 的 Qwen3-8B 没有留出批量 prefill 所需的显存，只能逐 token 读取提示词，舍入方式不同（最大 \|diff\| 0.4062）。两边都设 `AMAF_VK_PREFILL=0` 时，logits 完全一致。

#### 💻 GPU: 2027-01-01 复测

在 `24e9e5f178fb`（v0.4.0）上运行 `benchmark.py --suite vulkan`（Qwen3.5-0.8B 用 `--suite vulkan,codec`），400 个 token。Gemma 和 Llama 的 logits 与 BF16 一致。Qwen3.5-0.8B 的 `--hz` 解码从 215.0 提升到 236.0 tok/s，BF16 不变。

| 模型 | BF16 tok/s | `--hz` tok/s | 提速 | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比率 | 压缩 | 校验（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | 是 |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**贡献者：** @MarchLiu · **GPU:** Apple M3 Max, 40 cores （集成显卡，Metal 4） · **CPU:** Apple M3 Max （`16` 线程） · **RAM / OS:** `128 GiB` 统一内存, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB 权重 · <code>a9bfac396195</code> · #49</summary>

**提交者：** @MarchLiu 于 [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **日期：** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **模型：** Qwen3-0.6B

#### 💻 GPU：解码，BF16 对比 `--hz`（`--backend metal`）

128 个 token，预热后 3 次运行的中位数，`--ctx 8192`。用 `amafloat-run` 测量：`benchmark.py` 还没有 Metal 套件。

| 变体 | 解码，tok/s | GEMV 权重 | 内存峰值 | Prefill (23 tok) | Prefill (361 tok) | Logits 对比 BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | 一致 |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

该提交还与 llama.cpp 在相同 BF16 权重上做了对比：解码 179.4 tok/s，文本相同。

#### 🧮 CPU：GEMV 单次遍历

Qwen3-0.6B，596 M 参数，权重 1136.8 → 785.3 MiB，16 线程，10 次遍历的中位数。

| 变体 | 每次，ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比率 | 压缩 | 校验（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | 是 |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB 权重 · <code>a9bfac396195</code> · #50</summary>

**提交者：** @MarchLiu 于 [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **日期：** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **模型：** Qwen3-8B

#### 💻 GPU：解码，BF16 对比 `--hz`（`--backend metal`）

128 个 token，预热后 3 次运行的中位数，`--ctx 8192`。用 `amafloat-run` 测量：`benchmark.py` 还没有 Metal 套件。

| 变体 | 解码，tok/s | GEMV 权重 | 内存峰值 | Prefill (23 tok) | Prefill (361 tok) | Logits 对比 BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | 一致 |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

该提交还与 llama.cpp 在相同 BF16 权重上做了对比：解码 21.3 tok/s，文本相同。

#### 🧮 CPU：GEMV 单次遍历

Qwen3-8B，7568 M 参数，权重 14435.0 → 9927.4 MiB，16 线程，10 次遍历的中位数。

| 变体 | 每次，ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比率 | 压缩 | 校验（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | 是 |

</details>

---

### 🧮 仅 CPU · Intel Core i7-3770（*ref*）

**贡献者：** 维护者（*ref*，非开发用机器）· **CPU：** Intel Core i7-3770（`8` 线程，无 AVX2）· **内存 / 操作系统：** `16 GB`，Linux · **GPU：** 无

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**提交者：** 维护者（*ref*，非开发用机器）· **AmaFloat:** `878f45b` · **模型：** Qwen3-0.6B

#### 🧮 CPU：GEMV 遍历

Qwen3-0.6B，596 M 参数，权重 1137 → 785 MiB。

| 方式 | 遍历，ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ 编解码器

| `.safetensors` → `.amaf` | 比例 | 压缩 | 验证（解码） | 逐位一致 |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | 是 |

</details>

---

# 📖 工作方式

<a id="run-it"></a>

## 🏃 运行方法

要求：Python 3.8+（仅标准库）、Rust（stable，`rustup update stable`）、git。GPU 套件还需要 CUDA 工具包（驱动至少与工具包一样新；见[源码构建](cli.md#source-builds)和 [CUDA 构建说明](serving.md#2-build)）。

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

该命令把 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)（1.75 GB）下载到 `models/`，构建可执行文件，运行机器支持的所有套件（笔记本上 5–10 分钟，大部分是构建），并输出：

- 一段摘要，以及一个打开已预填 issue 表单的链接；
- `bench-results/<model>-<device>-<time>.json`：所有测量数据，加上 CPU / GPU / 操作系统 / 驱动 / 提交。不含主机名、用户名或路径。

<a id="options"></a>

## 🎛️ 选项

| 选项 | 作用 |
| :--- | :--- |
| `--model DIR` | 使用本地模型目录，或以逗号分隔的多个目录（`config.json`、`tokenizer.json`、`*.safetensors`）。 |
| `--hf REPO` | 下载另一个 Hugging Face 模型，或以逗号分隔的多个仓库（受限仓库用 `HF_TOKEN`，镜像用 `HF_ENDPOINT`）。 |
| `--group NAME` | 运行一组模型：`auto`（根据显存和内存选择档位）、`quick`、`4gb`、`8gb`、`12gb`、`16gb`、`all-fit`，或以逗号分隔的目录键 / 仓库。 |
| `--list-groups` | 打印检测到的硬件、自动选择的分组、调整后的参数和目录中的模型，不实际运行。 |
| `--dry-run` | 打印计划运行的模型和参数，不下载、构建或运行。 |
| `--suite codec,cpu,gpu,vulkan` | 只运行这些套件（默认：`codec` + `cpu`；`nvidia-smi` 能看到 GPU 时加上 `gpu`，否则在有 Vulkan 驱动时加上 `vulkan`）。 |
| `--vk-device N` | Vulkan：设备索引（同 `gpu-bench list`；默认：第一个独立 GPU）。 |
| `--kvz` | GPU / Vulkan：传入 `--kvz`（无损压缩的 KV 缓存）。 |
| `--cool-to 55` | GPU：每次运行前等待 GPU 冷却到 55 °C。建议在笔记本上使用。 |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU：同时计算两种方式的困惑度：`wikitext2` 下载 WikiText-2 测试集（`wiki.test.raw`，校验 SHA-256）；也可给出文本文件。 |
| `--tokens 400 --rounds 3` | GPU：每次运行解码的 token 数、每种方式的交错轮数（未设置时，在较慢的核显上自动降为 `128` × `2`）。 |
| `--ctx N` | GPU：KV 缓存长度（引擎默认 4096，显存余量不足时自动降为 2048）。 |
| `--threads N`, `--cpu-iters 10` | CPU：工作线程数（默认全部）、计时遍历次数。 |
| `--no-build` | 复用 `target/release` 中已有的可执行文件。 |

只有相同模型的结果才可比较，因此请先运行默认模型；也欢迎额外运行其他模型。支持的架构：Qwen3.5、SenseNova-Loop、Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3、LFM3、Gemma 4、Nanbeige 4.3、Phi-3 / Phi-3.5 / Phi-4-mini（GPU 套件）；codec 和 CPU 套件接受任何 BF16 `.safetensors` 检查点。

<a id="what-is-measured"></a>

## 📏 测量内容

| 套件 | 可执行文件 | 测量 |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | `.safetensors` → `.amaf` 的大小、压缩速度，以及 `.amaf` 能否逐字节解码回原文件的检查。 |
| 🧮 **cpu** | `amafloat bench` | 用模型的每个线性权重做一次 GEMV（即解码一个 token 的权重流量），对比普通 BF16 与 `mistral.rs --cpu --isq amaf` 使用的 AmaFloat 布局。10 次遍历的中位数，两种方式交错；AmaFloat 布局会先解码回来并逐位检查。BF16 基线是直接的向量化内核（AVX2+FMA / NEON），因此接近内存带宽上限。 |
| 💻 **gpu** | `amafloat-run` | 用 CUDA 巨型内核进行批大小 1 的贪心解码：BF16 的原始 `.safetensors` 对比 `.amaf` 加 `--hz`（权重在显存中保持霍夫曼编码）。400 个 token（`--ignore-eos`），3 轮交错，平均值（最小–最大）。显存为 `nvidia-smi` 报告的进程占用。`--hz` 运行的最后位置 logits 与 BF16 运行比较：`identical` 表示逐位一致。 |

<a id="how-results-are-added"></a>

## 📜 如何添加结果

- 一份提交 = 一个 issue = [提交记录](#submissions)下的一个条目，外加 [GPU](#gpu-results) 或 [CPU](#cpu-results) 表中的一行。条目链接到该 issue。
- 两者都由 issue 所附的 JSON 生成，因此数字不经手工编辑：

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  它会打印概览行和对应小节；请把它们粘贴到表格和机器分组中。
- 来自修改过的源码（`-dirty` 提交）的运行，只有在 issue 中解释了改动时才会收录。
- 与其他结果不一致的结果不会被丢弃：我们会请求重新运行并添加说明。
- 标有 *ref* 的提交由维护者在非开发用机器上运行。

---

⬅️ [模型基准测试](model-benchmarks.md) · [🌐 所有语言](../README.md)
