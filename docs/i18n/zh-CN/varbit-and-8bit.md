🌐 [English](../../../docs/varbit-and-8bit.md) · [Русский](../ru/varbit-and-8bit.md) · **简体中文** · [日本語](../ja/varbit-and-8bit.md) · [한국어](../ko/varbit-and-8bit.md) · [Español](../es/varbit-and-8bit.md) · [Português (Brasil)](../pt-BR/varbit-and-8bit.md) · [Français](../fr/varbit-and-8bit.md) · [Deutsch](../de/varbit-and-8bit.md) · [Italiano](../it/varbit-and-8bit.md) · [Türkçe](../tr/varbit-and-8bit.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · **任意位宽与 8 位** · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../varbit-and-8bit.md)不一致，以原文为准。

---

# 🔢 任意位宽与 8 位推理

AmaFloat 的无损熵编码不限于 16 位 `BF16`：它支持 **1 到 64 的任意位宽**（`4`、`8`、`12`、`16`、`24`、`32`、`64` 等）。`.amaf` 容器可压缩所有这些格式，CPU 和 CUDA 的 GEMV 可即时解码 8 位（`FP8 E4M3`、`FP8 E5M2`、`INT8`、`UINT8`）、16 位（`BF16`、`F16`）和 32 位（`F32`）权重。

[工作原理](#how-it-works) · [压缩](#compression) · [GPU 推理](#gpu-inference) · [内核微基准测试](#kernel-microbenchmark) · [分析](#analysis)

<a id="how-it-works"></a>

## ⚙️ 工作原理

### 1. 通用位宽编解码器（`amafloat-core::varbit`，`.amaf` v2 及更新）

- **高位优先的平面。** 每个 `W` 位的值（`1..=64`）从最高位到最低位拆分为最多 8 位的平面：`8 → [8]`、`12 → [8, 4]`、`16 → [8, 8]`、`32 → [8, 8, 8, 8]`、`64 → 8 × [8]`。
- **每个平面一种模式。** 编码器统计每个平面的符号频率，并选择最小的无损表示：

  | 模式 | 何时 | 载荷 |
  | :--- | :--- | :--- |
  | `Constant` | 所有值相同 | 0 字节；去除提升后的 `F32` / `I32` / `I64` 中为零的低字节 |
  | `Huffman` | 分布偏斜 | 限长的规范霍夫曼编码（`MAX_LEN = 12`），按 `u32` 字边界切成独立的 `block_size` 块以便并行解码 |
  | `Raw` | 熵太高，没有收益 | 精确的按位打包值 |

- **容器。** `amafloat analyze`、`compress`、`decompress` 和 `verify` 支持 `.safetensors` 的所有标准 dtype（`BF16`、`F16`、`F32`、`F64`、`F8_E4M3`、`F8_E5M2`、`I8`、`U8`、`I16`、`U16`、`I32`、`U32`、`I64`、`U64`、`BOOL`），并仍可读取 `.amaf` v1 文件。

### 2. `LB = 8 / 10 / 12`，为 GEMV 按矩阵选择

在按 warp 交错的 `HgemvLayout` / `Hgemv8Layout` 中，霍夫曼码长上限 `LB` 由 `hgemv::choose_lb(&hist)` **按矩阵**选择：

| 权重 | `LB` | LUT | 每次补充检查的符号数 | 原因 |
| :--- | ---: | ---: | ---: | :--- |
| 16 位 `BF16` | 8 | 256 项 | 4 | 最快 |
| 8 位 `FP8` / `INT8` | 10 | 1024 项 | 3 | 稠密的 256 符号字母表在 `LB = 8` 时达到 Kraft 上限（$2^8 = 256$），停留在每符号 8 位（100 % 大小）；`LB = 10` 保留了几乎全部压缩效果（相比 `LB = 12` 大小 +0.6–1.3 个百分点），解码快约 ~15 % |
| 8 位，非常偏斜 | 12 | 4096 项 | 2 | 仅当 `LB = 12` 比 `LB = 10` 再节省 > 2 % 时 |

`hgemv8_lb8`、`hgemv8_lb10` 和 `hgemv8_lb12` 都编译进同一个 PTX（`kernels/hgemv.cu`），运行时根据每个矩阵的 `lb` 选择，因此 16 位和 8 位权重可并存运行而无需重新编译。`LB = 10` 时，一个块的 8 个权重按 3、3、2 分组解码；位流本身与分组无关。Vulkan、Metal 和 CPU 解码器支持全部三种。

## 📊 基准测试

所有测量均在 **NVIDIA GeForce RTX 3050 Laptop GPU**（4 GB，`sm_86`，功耗上限 40 W）上进行。8 位模型由原始 BF16 权重经逐行对称 absmax 量化得到（`I8` 和 OCP `F8_E4M3`），带 `F32` 逐行比例（`*_scale`）；一维（1D）归一化 / 偏置张量保持原样。

<a id="compression"></a>

### 🗜️ 1. 无损 `.safetensors` → `.amaf`（8 位模型）

| 模型 | 8 位格式 | 源文件 | `.amaf` | 比例 | 位 / 权重 | 往返验证 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | 逐位一致（734/734 个张量，2.39 GB/s） |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | 逐位一致（734/734 个张量，2.45 GB/s） |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | 逐位一致（440/440 个张量，1.41 GB/s） |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | 逐位一致（440/440 个张量，1.59 GB/s） |

- **`FP8 (F8_E4M3)`** 在 8 位量化之上再缩小 **17.2–17.4 %**（6.61–6.63 位/权重）：其 4 位指数分布高度偏斜。
- **`INT8 (I8)`** 再缩小 **11.0–11.7 %**（7.07–7.13 位/权重）。
- 同一检查点中的 `F32` 比例张量压缩到 **43–71 %**。

<a id="gpu-inference"></a>

### ⚡ 2. 端到端 GPU 推理（`amafloat-run`，Qwen3.5-0.8B）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/8bit-benchmarks-dark.svg">
  <img src="../../assets/8bit-benchmarks-light.svg" alt="RTX 3050 上的 Qwen3.5-0.8B：BF16、FP8 E4M3 和 INT8 的 GEMV 权重显存与解码速度，普通方式与 AmaFloat --hz" width="900">
</picture>

提示 `"The capital of France is"`，贪心，64 个 token，3 轮交错的平均值（2026-12-18）。8 位权重在逐算子的 CUDA Graphs 路径上运行（`--no-mega`）；BF16 `--hz` 只能在常驻巨型内核中运行，因此 BF16 各行展示了两条路径。

| 模式 | GEMV 权重 | 进程显存 | 空闲显存 | 解码 | 输出 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16**（逐算子） | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.`（一致） |
| **BF16**（巨型内核） | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.`（一致） |
| **BF16 + `--hz`**（巨型内核，`lb=8`） | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.`（一致） |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.`（一致） |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.`（一致） |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.`（一致） |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.`（一致） |

<a id="kernel-microbenchmark"></a>

### 🔬 3. 逐矩阵 CUDA 内核微基准测试

`gemv-bench hg8`，Qwen3.5-0.8B `F8_E4M3`，`lb=10`（默认）：

| 矩阵 | 形状 | 压缩后 | `pgemv8`（普通） | `hgemv8_lb10`（霍夫曼） | 不匹配 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 分析与下一步

- ✅ **精确。** 全部 7 次端到端运行给出相同的贪心输出，`hgemv8_lb10` 在每个矩阵上都与 `pgemv8` 匹配，**0 个不匹配**。
- 💾 **显存。** 在 `FP8 E4M3` 上，AmaFloat 为 0.8B 模型节省 **96 MiB** 的实际显存（4B–7B 的 FP8 模型约 ~0.5–0.9 GiB），除 FP8 本身外没有额外损失。
- 🐢 **为什么霍夫曼 8 位比普通 8 位慢：**
  1. 普通 8 位（`pgemv8`）已把 BF16 的内存流量减半（~167 tok/s）。
  2. 编码越长，补充越频繁：`LB = 12` 每 2 个符号检查一次，`LB = 10` 每 3 个，`LB = 8` 每 4 个。
  3. 解码受限于 ALU / 共享内存：即使 `LB = 8`（每次补充 4 个符号，大小无收益）也只达到 `pgemv8` 的 x0.77–0.87。
- ⚡ **融合查找表（已完成）。** 每个 `u32` 表项现在同时保存解码值和码长（`bf16_bits << 16 | len`，对所有 8 位格式都精确），因此每个权重只需一次共享内存读取，而不是两次相互依赖的读取（`lut` → `val_lut`）。内核速度相对 `pgemv8` 从 x0.50–0.60 提高到 **x0.59–0.67**（0 个不匹配）；Qwen3.5-0.8B FP8 `--hz` 以 111 tok/s 解码，普通方式为 163 tok/s。
- 🚀 **`LB = 10`（已完成）。** 每次补充检查 3 个符号而不是 2 个：内核速度为 `pgemv8` 的 x0.67–0.79（CUDA，含融合查找表），Vulkan 上为 x0.58–0.62（`LB = 12` 时为 x0.45）；Qwen3.5-0.8B `--hz` 以 **125 tok/s** 解码（FP8 和 INT8），普通方式为 167 / 165 tok/s，输出相同。`LB = 10` 牺牲了一点大小（FP8 的 GEMV 权重 `627.0 → 634.9 MiB`，相比 `LB = 12`）。上面的表格包含这两项改动。

图表由 `python3 scripts/render_benchmarks.py` 根据 [`assets/benchmarks.json`](../../assets/benchmarks.json) 绘制；CI 以 `--check` 运行它，图表或上面的表格与 JSON 不一致时会失败。

---

⬅️ [隐藏的量化](hidden-quantization.md) · [🌐 所有语言](../README.md) · [模型基准测试](model-benchmarks.md) ➡️
