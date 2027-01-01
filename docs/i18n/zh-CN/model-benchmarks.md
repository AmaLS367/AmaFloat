🌐 [English](../../../docs/model-benchmarks.md) · [Русский](../ru/model-benchmarks.md) · **简体中文** · [日本語](../ja/model-benchmarks.md) · [한국어](../ko/model-benchmarks.md) · [Español](../es/model-benchmarks.md) · [Português (Brasil)](../pt-BR/model-benchmarks.md) · [Français](../fr/model-benchmarks.md) · [Deutsch](../de/model-benchmarks.md) · [Italiano](../it/model-benchmarks.md) · [Türkçe](../tr/model-benchmarks.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · **模型基准测试** · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../model-benchmarks.md)不一致，以原文为准。

---

# 📊 模型基准测试

独立巨型内核（`amafloat-run`）用同一份权重以三种方式运行下面的每个模型。这些是针对这些模型和 GPU 的实测结果，并非普遍的加速承诺。

[RTX 3050](#rtx-3050) · [推测解码与 MTP](#speculative-decoding) · [4 GB 上的 Gemma 4](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [磁盘大小](#size-on-disk) · [质量](#quality) · [测试方法](#methodology) · [复现](#reproduce)

## ⚙️ 运行同一份权重的三种方式

| 方式 | 命令 | 磁盘上 | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | 原始检查点 | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16，加载时解码 |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | 霍夫曼编码，在 GEMV 内部解码 |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-3050-benchmarks-dark.svg">
  <img src="../../assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050：总显存与解码速度，BF16 对比 AmaFloat --hz，涵盖 SmolLM2-360M、Qwen2.5-0.5B、Qwen3-0.6B、Qwen3.5-0.8B、LFM3-1.7B 和 Gemma-4-E2B-it" width="900">
</picture>

| 模型 | 方式 | 加载 | 显存（总计） | GEMV 权重 | 解码，tok/s | 对比 BF16 | PPL | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | 一致 |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | 一致 |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | 一致 |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | 一致 |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | 一致 |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | 一致 |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | 一致 |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | 一致 |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | 一致 |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | 一致 |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | 放不下 | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | 放不下 | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [见“质量”](#quality) |

*GEMV 权重*是巨型内核为每个 token 流式读取的矩阵（各层，加上嵌入层 / `lm_head`）。*显存（总计）*还包括 KV 缓存（类 Llama 模型为 4096 个 token）、激活和 CUDA 上下文。解码为 3 轮的平均值，括号内为最小–最大。

**数据解读**

- 💾 **`.amaf` → BF16 只节省磁盘**，约 33 %。加载之后与从 safetensors 运行完全一样：显存相同，速度相同。加载比从已缓存的 safetensors 文件慢 0.2–0.7 s：权重在 CPU 上以 1–4 GB/s 解码。
- ⚡ **`.amaf` → `--hz` 还能节省显存**：192–1056 MiB，GEMV 权重缩小 26–32 %。解码变快是因为每个 token 读取的字节更少，而且收益随模型增大而增长：SmolLM2-360M 为 +3 %，Qwen2.5-0.5B 为 +14 %，Qwen3-0.6B 为 +16 %，Qwen3.5-0.8B 为 +19 %，**LFM3-1.7B 为 +23 %**。加载慢 0.5–1.5 s：矩阵要重新编码为 GEMV 布局。
- 🐢 **SmolLM2-360M 收益最小**：它的 GEMV 很短，因此固定开销（屏障、注意力、归一化）占了每一步的大头。
- 🆕 **在当前引擎上测量**（2026-12-18，`fad432e`）：默认的 HZ2 布局（正向/反向配对流、每对单独的高度、`L2::128B` 预取提示），以及首次运行套件以来的内核改进。与那次运行（HZ v1）相比，`--hz` 在每个模型上都快 3–7 %（Qwen3.5-0.8B `117.7 → 121.3`，LFM3-1.7B `56.4 → 58.2`，Qwen2.5-0.5B `163.2 → 174.3 tok/s`），BF16 变化 0–2 %，`--hz` 的 GEMV 权重小约 ~2 %，Gemma-4-E2B-it 的加载时间从 11 s 降到 7.5 s。

<a id="speculative-decoding"></a>

### ⚡ RTX 3050 上的推测解码（`--spec` / `--mtp`）

CUDA 巨型内核支持 T token 验证（`SPEC_T = 4`，BF16、`--hz`、`--kvz` 和 split-K），**贪心输出与普通解码逐字节一致**：`--spec` 通过提示查找从上下文起草，适用于除 Dory 2.0 外的所有支持模型；`--mtp`（Qwen3.5 和 SenseNova-Loop，隐含 `--spec`，不能与 `--kvz` 同用）用模型内置的 `mtp.*` 头起草。

| 模型与模式 | 任务 | 普通 | 推测解码 | 加速比 |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | 代码修改 | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | 重复列表 | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | 代码修改 / 重复列表 | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | 代码修改 | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | 代码修改 | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B**（`BF16 --mtp`，400 tok） | 故事 / 摘要 / 代码 / 代码修改 | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B**（`--hz --mtp`，400 tok） | 故事 / 摘要 / 代码 / 代码修改 | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | 最高 ×1.90 |

贪心，`--chat`，最多 400 个 token，3 轮普通 / 推测交错运行的平均值；每一轮的输出都逐字节一致。使用 `--hz` 时，验证步骤受限于 ALU，因此草稿在散文类文本上收益较小。DFlash 2 草稿模型（`--dflash`）在 T4 上测量：[Nanbeige4.3-3B 与 DFlash 2](#nanbeige-dflash2)。

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 4 GB 上的 Gemma 4 E2B

“E2B”指的是*有效*参数，每个 token 约 2 B。文本解码器约有 4.7 B：

| 部分 | 参数量 | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 个解码层 | ~1.9 B | 3590 MiB | |
| 嵌入层（262144 × 1536，与 `lm_head` 共享） | ~0.4 B | 768 MiB | |
| 逐层输入投影 | ~14 M | 26 MiB | |
| **每个 token 读取的 GEMV 权重（显存）** | | **4384 MiB** | **2925 MiB** |
| 逐层嵌入表（每个 token 一行） | ~2.35 B | 4.7 GB，页锁定主机内存 | 相同 |
| **总显存** | | **4 GB 放不下** | **3144 MiB**（≈ 600 MiB 空闲） |

逐层嵌入表每个 token 经由 PCIe 读取 17.5 KB 的一行，因此两种情况下都留在主机内存中。即使不算它，BF16 在加上任何 KV 缓存或激活之前就已超出 4 GB 显卡的容量。使用 `--hz` 时，同样的权重放得下且有余量，解码速度为 **42.5 tok/s**。

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB：只有用 AmaFloat 才放得下的 7–9B 模型

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/t4-benchmarks-dark.svg">
  <img src="../../assets/t4-benchmarks-light.svg" alt="Tesla T4：使用 AmaFloat --hz 时 Qwen2.5-7B、Qwen3-8B 和 Qwen3.5-9B 的总显存与解码速度；BF16 内存不足" width="900">
</picture>

| 模型 | BF16 的 GEMV 权重 | BF16 | `--hz` 的 GEMV 权重 | `--hz` 显存（总计） | `--hz` 解码，tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **放不下** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **放不下**（内存不足） | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **放不下**（内存不足） | 11681 MiB | **12104 MiB** | **15.2**（单次运行） | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **放不下** | 11549 MiB | **12754 MiB** | **8.3**（单次运行） | — |

标有 ~ 的 BF16 GEMV 大小由形状计算得出：BF16 运行在打印它们之前就停止了。

³ [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) 的 32 层中有 24 层运行两遍，因此一个 token 要经过 56 次层计算，其显存中每一遍都有一个 KV 缓存（448 MiB）。250 个 token；在[更新日志](../../../CHANGELOG.md)中 `--kvz` 拆分变更之前的构建上测量。使用 `--mtp`（13556 MiB）时文本相同。与模型自带的 `transformers` 代码（BF16）相比，引擎在 64 步中有 64 步选择了相同的贪心 token。`--kvz` 占 347 MiB 而不是 448 MiB，100 个 token 的 logits 逐位一致。

- ⏱️ T4 虚拟机上**加载需要 130–150 s**：权重在 2 个 CPU 核上重新编码为 GEMV 布局。主机内存峰值为 7–8 GB：张量直接从映射的 `.safetensors` 读取，或从 `.amaf` 逐个解码，因此大于内存的模型也能加载。
- 🐢 **在 BF16 放得下的情况下，`--hz` 在 T4 上约慢 10 %**（Qwen3-0.6B：171 → 153 tok/s；Qwen3.5-0.8B：144 → 132）。T4 每字节带宽对应的算力很少，因此瓶颈变成了解码霍夫曼流，而不是读取内存。在 RTX 3050 上，同样的内核比 BF16 快 3–23 %。T4 上的收益在于内存：能运行原本放不下的 7–9B 模型。

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B：循环层

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) 的 22 个 Llama 层**每个 token 运行两遍**（`num_loops: 2`）：权重相同，每遍各有一个 KV 缓存，两遍之间对残差应用最终归一化。每个 token 都要流式读取两次各层，因此每个 token 的读取量与 6–7B 模型差不多。

| 方式 | 加载 | 显存（总计） | GEMV 权重 | 解码，tok/s | 对比 BF16 | PPL | logits 与 BF16 对比 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | 一致 |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | 一致 |

- 💾 **`--hz` 节省 2.2 GB 显存**（GEMV 权重 −31 %）。在 T4 上解码慢 20 %：每个权重在每个 token 中要解码两次，而 T4 在霍夫曼流上受限于算力（见上文）。在每字节算力更高的 GPU 上，同样的内核在其他模型上胜过 BF16（RTX 3050：+3–23 %）；这个 3B 模型即使用 `--hz`（6.7 GB）也放不进 4 GB，因此只在 T4 上测量。
- 🧾 **同一块 T4 上的 `transformers`**（BF16，eager attention）：默认提示的后续 token top-5 相同（第 4 和第 5 互换），在最高 logit 为 26.9 时 logits 相差不超过 0.83（平均 0.19），在相同的 1023 个 token 上困惑度为 21.5536 对 21.5205（NLL −0.05 %），这是经过 44 次层计算且求和顺序不同的结果。在一个小型随机 Nanbeige（3 层 × 2 循环）上，巨型内核与 `fp32` 模型的接近程度与 `transformers` BF16 自身相当（NLL 12.8998，fp32 为 12.8995，BF16 为 12.9024），解码、批量预填充、`--hz` 和 `--kvz` 均如此。
- 🧩 FP8 / INT8 / INT4 / GGUF 变体已经量化：AmaFloat 只压缩 BF16。

<a id="nanbeige-dflash2"></a>

#### ⚡ 使用 DFlash 2 草稿模型的推测解码（T4）

[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) 是一个 5 层的块扩散草稿模型（1.745 GB → 作为 `.amaf` 为 **1.173 GB**，67.2 %）。使用 `--dflash` 时，它从巨型内核读取目标模型的隐藏状态，并起草 7 个 token 的块；4 token 验证检查前 3 个。`--spec`（提示查找）和 `--dflash` 是两种独立模式，分别与同一目标模型的普通解码对比：

| 目标模型 | 任务 | 普通 | `--spec`（提示查找） | `--dflash`（DFlash 2） |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | 聊天（天空的颜色） | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | 代码（ISO 8601 解析器） | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | 数学（两列火车） | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | 聊天 | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | 代码 | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | 数学 | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **数据解读。** “tok/verify”是一次验证步骤产生的 token 数（被接受的草稿加上目标模型自己的下一个 token，最多 4 个）。在 T4 上，一个 DFlash 周期约耗时 **18 ms 起草 + 68 ms 验证**（BF16；使用 `--hz` 时为 82–87 ms），而普通一步为 53 ms，因此每次验证约 1.6 个 token 起就划算。提示查找的起草没有成本，约 1.3 即可持平，只有在代码和数学上才超过这一点。在全部 6 次运行中（以及早期构建的另外 6 次），输出与普通解码**逐字节一致**，草稿与 z-lab 的 PyTorch 参考草稿模型在 95 % 的位置上一致。

- 📏 贪心，`--chat`，400 个 token，`--ctx 2048`，图形时钟锁定在 1590 MHz，每格运行一次（普通和 `--spec` 与早期 2 轮运行的差异在 1 % 以内）。显存：普通 8.4 GB，带草稿模型 12.1 GB（BF16）。此后草稿模型不再复制嵌入和 `lm_head`：BF16 为 10.6 GB，`--hz` 为 7.9 GB。
- 🔩 **两处针对 T4 的修复使其可行：** MLP 下投影的 4 token 验证（4 × 10752 个 BF16 输入，86 KB）超出了 T4 的 64 KB 共享内存，因此放不下的 token 暂存在全局内存中（`_xg` 验证构建，求和顺序相同）；而 `sm_75` 上的 cuBLAS BF16 GEMM（没有 BF16 张量核心）只有 30–55 GB/s，因此草稿模型的 8 行 GEMM 使用自有的 GEMV 内核（一次起草 78 ms → 18 ms）。
- 🧪 **8 token 验证**（全部 7 个草稿）每次验证产生更多 token（2.44 / 3.84 / 4.16），但在 T4 上需要 108–111 ms，因此在三个提示上都更慢（18.8 / 29.7 / 32.4 tok/s）：保留 4 token 验证。

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini 与 Phi-3.5-mini

两者都是 3.8 B 的 Phi-3 解码器（`model_type` 为 `phi3`，合并的 `qkv_proj` / `gate_up_proj`，`longrope`）。[Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) 使用分组查询注意力，128 个头维度中有 96 个使用 RoPE，词表 200k 且共享嵌入。[Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) 有 32 个 96 维的 KV 头，因此上下文为 4096 时 KV 缓存占 1.5 GB。

| 模型 | 方式 | 加载 | 显存（总计） | GEMV 权重 | 解码，tok/s | 对比 BF16 | PPL | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | 一致 |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | 一致 |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3（单次运行） | | | argmax 相同 ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | 一致 |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | 一致 |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0（单次运行） | | | 一致 |

¹ 在 0.3.0 之前测量，当时 `--kvz` 对注意力键的拆分方式不同（logits 相差 0.25 以内）。从 0.3.0 起两者使用相同的拆分，logits 逐位一致（[更新日志](../../../CHANGELOG.md)）。

- 💾 **`--hz` 在两者上都节省 2.1 GB 显存**（GEMV 权重 −31 %）；`--kvz` 在上下文 4096 时把 KV 缓存从 `512 → 406 MiB`（Phi-4-mini）和 `1536 → 1222 MiB`（Phi-3.5-mini）。在 T4 上解码慢 13–14 %，与那里的其他模型一样：瓶颈是霍夫曼流，而不是内存。即使用 `--hz`，两者也放不进 4 GB，因此只在 T4 上测量。
- 🧾 **同一块 T4 上的 `transformers` 5.27.1**（BF16，eager attention）：默认提示的下一个 token 相同（` Paris`），logits 相差 0.375 / 0.25 以内（平均 0.045 / 0.058），在相同的 1023 个 token 上困惑度为 `6.5616` 对 `6.5479`（Phi-4-mini，NLL −0.11 %）和 `4.4608` 对 `4.4566`（Phi-3.5-mini，NLL −0.06 %）。引擎在 `--ctx 4096`（默认）以内使用 longrope 短因子，与 `transformers` 对这类序列的处理相同；更大的 `--ctx` 则对整个上下文使用长因子。
- 📥 可直接下载：[AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat)、[AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat)。

<a id="kvz-t4"></a>

### 🗜️ T4 上的无损 KV 缓存（`--kvz`）

BF16 缓存对比 `--kvz`，`--ctx 8192`，3255 个 token 的 WikiText-2 提示（批量预填充），然后解码 256 个 token。SM 时钟锁定在 1590 MHz（`nvidia-smi -lgc 1590`）；不锁定时，同一运行在各轮之间最多相差 35 %。解码：可执行文件 `95f6fc7`；困惑度用 `cf90abe` 在 `wiki.test.raw` 上重新测量。

| 模型 | `--ctx 8192` 时的 KV 缓存 | 上下文约 ~3.3k 时的解码，ms/token | PPL：BF16 缓存 → `--kvz` | 溢出池 |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **模型越大，`--kvz` 的代价越小**：注意力在每一步中占比更小，因此解码缓存行的开销淹没在权重读取中（7–9B 上为 +0.4–1.6 %，Qwen3-0.6B 上为 +15.6 %）。
- 📦 **溢出池几乎是空的**，五个模型均如此（最多 0.67 MiB，不到缓存的 0.1 %）：它们的 K/V 行符合固定步长格式。Llama 3.2 和 Qwen2.5-7B（每个 KV 头对应 7 个 q 头，因此每组有一个头不成对运行）是 KVZ 新支持的系列。
- 🎯 **困惑度相差 0.2 % 以内**：缓存本身逐位精确；差异来自拆分解码注意力的求和顺序。从 0.3.0 起，`--kvz` 使用与普通缓存相同的拆分，因此 logits 逐位一致（见 [README](README.md#kvz)）。

解码：4 轮的中位数，BF16 与 `--kvz` 交错运行。困惑度：WikiText-2 测试集，前 1024 个 token 预填充，后 1024 个评分（`--ppl-tokens 2048 --ppl-prefill 1024`），因此不能与上面的 PPL 列比较。

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B：主机内存中的路由专家

Qwen4 MoE：40 层（Gated DeltaNet + QSA 稀疏注意力）、4 条超连接流、256 个专家（top 8）加一个共享专家、n-gram 嵌入。BF16 为 114 GB，其中 64 GB 是路由专家。巨型内核把专家以外的一切都保存在显存中，并逐层放置专家：在 `--expert-vram`（MiB）用完之前放在显存中，其余放在页锁定的主机内存，由 GPU 经由 PCIe 读取，每层每个 token 只读选中的 8 个专家。n-gram 表（~40 GB）不加载：每个 token 所需的 16 行从映射的检查点读取；对于 `.amaf`，只解码包含这些行的编码块。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="L40S 上的 Qwen4-35B-A3B：BF16 与 --hz 不同专家放置方式下路由专家占用的主机内存和解码速度" width="900">
</picture>

**“RTX 5090 预算”**模拟 32 GB 显卡：`--expert-vram 24000` 给专家 24000 MiB，模型其余部分、缓存和 CUDA 上下文使总量达到约 ~28 GB。

| 方式 | 专家：显存 + 主机内存 | 显存（我们的） | 主机内存（我们的） | 加载 | 解码，tok/s | 对比 BF16 | PPL | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16，5090 预算 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16，5090 预算 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | 一致 |
| safetensors → `--hz`，5090 预算 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | 一致 |
| `.amaf` → `--hz`，5090 预算 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | 一致 |
| `.amaf` → `--hz`，显存占满（85 % 的专家） | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | 一致 |
| `.amaf` → `--hz`，所有专家在主机内存 | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | 一致 |

- 🗜️ **专家压缩到 73 %**：44920 MiB 而不是 61440 MiB。在相同显存预算下，主机内存减少 17 GB（在 64 GB 的机器上相当于多出约 ~800k 个 token 的 KV 缓存，每个 token 约 ~20 KB，因为 QSA 每步只读取选中的 ~2k 个 token），解码快 45 %，因为经由 PCIe 的字节更少。
- 🔌 **瓶颈是 PCIe 读取。** 主机内存上的专家 GEMV 占每一步的大部分；零拷贝读取约达到 PCIe 4.0 的 25 GB/s 中的 10 GB/s（`AMAF_Q4_PROFILE=1` 打印每个算子的耗时）。当 85 % 的专家在显存中时，同一模型以 42.6 tok/s 解码。
- 📄 **`.amaf` → `--hz` 与 safetensors → `--hz` 一样快**：从编码文件读取 n-gram 行没有可测量的代价。`.amaf` → BF16 加载慢 13 s（加载时解码）。
- 💬 **聊天**（`--chat`，关闭思考）的回答连贯，例如 "Explain in two sentences why the sky is blue." 会得到两句话的瑞利散射解释。

### ⚡ 专家缓存：`--expert-cache`

使用 `--expert-cache` 时，专家显存变为最近使用专家的缓存。每个 token 之后，主机读取每个专家被选中的频率（带衰减的计数），然后在旁路流上通过 DMA（比零拷贝读取快 ~2.5x）把最多 32 个热门专家复制到显存，替换最冷的专家。复制在下一个 token 期间进行，从再下一个 token 起生效。一段对话总是选择同样的少数专家，因此缓存很快就容纳了其中的大多数。

**在 CUDA 上每个专家只保存一份**，位于显存或主机内存：进入显存的专家与离开的专家交换位置。此前主机内存保存着全部专家的副本（在 Vulkan 和 Metal 上，以及在 CUDA 上使用 `AMAF_EC_COPIES=1` 时仍是如此）。

L40S，`.amaf` → `--hz`，同一可执行文件和同一容器，使用下面的聊天提示，400 个 token：

| 专家显存 | 主机内存，只存一份 | 主机内存，全部副本 | 解码，只存一份 | 解码，全部副本 |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB，2337 个 token 的提示 | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 **24 GB 预算下主机内存减半**，代价是 0–3 % 的解码速度。在 10500 MiB 时，全部 400 个 token 的 logits 逐位一致。2337 个 token 的提示需要 3.0 s 而不是 2.8 s。首次运行时 n-gram 行的磁盘缓存是冷的，解码速度为 48.1 tok/s，未计入。
- ↔️ 被逐出的专家在新专家进入的同时，沿相反方向穿过 PCIe。两侧各有 64 个备用槽位（约 ~1 % 的专家）存放传输中的副本。

以下测量来自保存全部专家副本的版本。

L40S，5090 预算（`--expert-vram 24000`），`.amaf` → `--hz`，`--chat`，提示为 *"Write a detailed technical explanation of how a CPU cache hierarchy works, with code examples in C."*，400 个 token，2 轮，各变体交错：

| 放置方式 | 专家：显存 + 主机内存 | 主机内存（我们的） | 命中显存的选择 | 解码，tok/s | 对比静态 | 文本 |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| 静态：整层放在显存 | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998（缓存）+ 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | 一致 |

缓存也从提示中学习：每 16 个提示 token（`AMAF_EC_PREFILL`）读取一次计数并复制专家，因此回答开始时缓存已经预热，提示本身也处理得更快（Qwen4 逐 token 输入提示）。同样的设置，2146 个 token 的提示（本项目 README 的前 6000 个字符，然后是 *"Summarize the document above in detail, section by section."*），400 个 token，2 轮：

| 放置方式 | 提示，s | 提示，tok/s | 解码，tok/s | 命中显存的选择 | 文本 |
| :--- | ---: | ---: | :--- | ---: | :--- |
| 静态：整层放在显存 | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`，不从提示学习 | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | 一致 |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | 一致 |

- 🎯 **缓存在约 ~100 个 token 内预热完成。** 重放路由轨迹：前 100 个 token 命中率约 ~80 %，之后约 ~95 %。400 个 token 期间复制了 5701 个专家（每个 token 约 ~14 个，~60 MiB）。
- 💾 **当时的代价是主机内存**：44920 MiB，比静态放置多 23.6 GB。现在在 CUDA 上为 22217 MiB，与静态放置大致相同（见上表）。
- ✅ **输出相同**：放置方式只改变从哪里读取字节。400 个 token 的文本与静态运行一致。
- 🎛️ 调优（环境变量）：`AMAF_EC_SWAPS` 每个 token 的复制数（32），`AMAF_EC_DECAY` 计数的逐 token 衰减（0.95），`AMAF_EC_MARGIN` 新专家必须比被逐出者热多少（0.5）。`AMAF_EC_COPIES=1` 在主机内存中保留每个专家的副本。`AMAF_Q4_ROUTES=file` 写出每一步的路由。


📥 可直接下载：[AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat)。

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B：48 GB 中的全精度

Muse Glimmer 1.5（`muse_glimmer`，文本解码器）：稠密，52 层，hidden 6656，39 个滑动窗口（2048）RoPE 层和 13 个全局 NoPE 层，GQA 32 / 2，注意力输出带逐通道 sigmoid 门，无权重 q / k 归一化（q 乘以 3.87），`(1 + w)` 三明治归一化，嵌入上的无权重归一化，logits 乘以 0.196 并受 20 的 softcap 限制。BF16 为 59.6 GB，其中文本解码器的矩阵占 53126 MiB：加上 KV 缓存和 CUDA 上下文，BF16 需要 80 GB 的显卡。使用 `--hz` 时矩阵占 36343 MiB，模型可在 48 GB 显卡上运行。以下数据为 CUDA；`--backend vulkan` / `metal` 可运行同一模型（已在小型随机 Muse Glimmer 模型上与 CUDA 和 `transformers` 对照检查；30B 本身尚未在 Vulkan GPU 或 Mac 上运行）。

NVIDIA A100-SXM4 80 GB 和 L40S 48 GB（Modal），驱动 620.70，CUDA 12.8；解码：批大小 1，贪心，默认提示，400 个 token，3 轮，各变体交错。

| GPU | 方式 | 显存（占用） | 加载 | 解码，tok/s | 对比 BF16 | PPL | logits 与 BF16 对比 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | 一致 |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | 一致 |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | 一致 |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53（1 轮） | −12.7 % | — | 一致 |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16 放不下 | 4.8882 | |

- 💾 logits 相同而**显存少用 16064 MiB**：未量化的模型从 80 GB GPU 降到 48 GB GPU（L40S、RTX 6000 Ada、A6000）。
- 🧮 **在 A100 上 `--hz` 慢 4 %。** 其 2 TB/s 的 HBM 读取 53 GB 的 BF16 权重足够快，霍夫曼解码的开销超过了节省的字节（25.8 tok/s 相当于每个 token 53 GB 时 A100 带宽上限的 70 %）。在较慢的内存上，天平会倾向另一边，如上面较小的模型所示。
- 🔁 **A100 上的 PPL 为 4.8861，L40S 上为 4.8882**：在同一 GPU 上，BF16 和 `--hz` 以相同顺序求和；不同 GPU 之间，工作在各 SM 上的划分不同。
- 🗜️ `--kvz`：默认 4096 上下文时 KV 缓存 208.0 → 175.5 MiB（0.84×），logits 一致，没有溢出行。
- ✅ 已用真实检查点与 `transformers` 5.28.0.dev0（BF16，A100）对照：相同的 1023 个 token 上困惑度为 4.8935 对 4.8861（NLL 相差 0.1 %），默认提示的后续 token top-4 相同，最后位置的 logits 平均相差 0.020 以内（最大 0.19）。在小型随机 Muse Glimmer 模型上（`scripts/make_tiny_muse.py`，hidden 512 和 6656），巨型内核与 `f32` 的 `transformers` 模型的接近程度与 `transformers` BF16 自身相当。
- 💬 `--chat` 使用模型自带的模板渲染（文本与 `transformers` 的 `apply_chat_template` 相同）；在默认推理强度（`xhigh`）下，模型会先在内部推理再回答。
- `.amaf` 分片包含整个检查点，也包括感知编码器；巨型内核只加载文本解码器。

📥 可直接下载：[AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat)。

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B：T4 上的四次循环

NVIDIA Nemotron-Labs-Dory2.0-4B（`dory2`）：52 个单块层，hidden 3072，其中中间 24 层以共享权重在每个 token 中最多运行四次。4 次循环时共 124 次块计算：56 次 Gated DeltaProduct、53 次 ReLU² MLP 和 15 次注意力。每一遍都有自己的循环状态或 KV 缓存以及自己的调制。

Tesla T4 16 GB（免费 Colab），驱动 580.82，时钟设为 1590 MHz；批大小 1，贪心，一条聊天提示，177 个 token（模型自行停止），每个变体运行 5 次，交错进行，来自原始 `.safetensors`。

| 方式 | 显存（占用） | 矩阵 | 加载 | 解码，tok/s（中位数，范围） | 对比 BF16 | logits 与 BF16 对比 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | 一致 |

| 循环数（`AMAF_LOOPS`，`--hz`，单次运行） | 1 | 2 | 3 | 4（默认） |
| :--- | ---: | ---: | ---: | ---: |
| 解码，tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 数据解读

- 💾 **`--hz` 节省 2176 MiB，但不节省时间。** 在 T4 上它比 BF16 慢 23 %，因此请在内存紧张时使用：显卡更小，或同一 GPU 上还有另一个模型。BF16 本身就能放进 16 GB 显卡。
- 🔁 **循环越少越快。** 该模型针对 1 到 4 次循环训练，NVIDIA 建议从两次开始：`AMAF_LOOPS=2`。其[模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)对比了质量；我们只测量了速度。
- 📥 **批量预填充：** 1956 个 token 的提示用 `--hz` 需要 16.1 s（BF16 为 15.8 s），而逐 token 需要 172 s，×10.7。
- ✅ **已与 llama.cpp 对照**（尚未合并的 Dory pull request，BF16 GGUF，CPU），使用 4B、4 次循环：41 个位置中有 39 个的下一个 token 相同，平均 KL 8.8e-4。引擎以 BF16 保存激活，而 llama.cpp 对其他值舍入，因此最后几位不同。
- 🧱 仅支持单 GPU 上的 CUDA。尚不支持：`--kvz`、推测解码、`--offload`、Vulkan、Metal。

📥 可直接下载：[AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat)。

<a id="size-on-disk"></a>

## 📦 磁盘大小

先 `amafloat compress`，再 `amafloat verify`：每个文件都能逐字节解码回原始 `.safetensors`。

| 模型 | `.safetensors` | `.amaf` | 比例 | `verify` 解码 |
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
| SenseNova-Loop-9B（12 个文件） | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B（2 个分片） | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B（2 个分片） | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct（2 个分片） | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct（2 个分片） | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B（33 个分片） | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B（12 个分片） | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ 在 Colab T4 虚拟机上（2 个 CPU 核）；² 在 Modal 上（16 vCPU）；其他时间来自笔记本。

³ 在能够检测[隐藏的量化](hidden-quantization.md)之前：它的音频塔和视觉塔是量化过的，现在 `compress` 写出 6.494 GB（63.4 %）。

Gemma 4 文件包含视觉塔和音频塔，Muse Glimmer 分片包含感知编码器；巨型内核只从中加载文本解码器。

<a id="quality"></a>

## 🔍 质量

- ✅ **RTX 3050，所有 BF16 放得下的模型**（SmolLM2-360M、Qwen2.5-0.5B、Qwen3-0.6B、Qwen3.5-0.8B、LFM3-1.7B）：使用 `--hz` 和 `.amaf` → BF16 时，最后位置的 logits 与 BF16 运行逐位一致，`--hz` 的困惑度等于 BF16 的困惑度。
- ✅ **Qwen4-35B-A3B**：每种方式都给出与 BF16 逐位一致的 logits 和相同的困惑度。CPU 参考实现（`qwen4.rs`，已在小型随机 Qwen4 上与 `transformers` 对照：平均
  |diff| 为 logits 相对 fp32 的差 0.005，与 `transformers` BF16 自身相同）与巨型内核的差异
  平均为 0.11（最大 0.73），这是经过 40 层不同求和顺序的结果，argmax 相同。
- 🔬 **Gemma-4-E2B-it** 在 4 GB 显卡上没有可供比较的 BF16 运行。巨型内核与 `transformers` 模型的独立 `f32` NumPy 实现进行了对照：测试提示的后续 token top-5 相同，对数概率在 logits 的 BF16 舍入范围内，相同的 64 个 token 上困惑度为 93.6 对 93.2（来自早期的 WikiText-2 文件，见[测试方法](#methodology)）。较高的 WikiText 困惑度（62.23）源于用指令微调的检查点为原始文本评分，而非内核所致。
- 🔬 **T4，7–9B 模型**：每个 `.amaf` 分片都经过逐字节验证，从 `.amaf` 运行的 `--hz` 与从原始 `.safetensors` 运行的 `--hz` 给出相同的 logits。Qwen3.5-9B 使用分组的 DeltaNet 头（16 个键头对应 32 个值头）；同一内核路径在 Qwen3.5-4B 上做了检查，它的分组相同且 BF16 放得下，在 T4 上与 `transformers` 对照：后续 token top-5 相同，logits 相差 0.16 以内（logit ~18 处的 BF16 舍入），相同的 1023 个 token 上困惑度为 6.4536 对 6.4487（`transformers` 5.27.1）。

<a id="methodology"></a>

## 🧪 测试方法

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **地点** | 本地笔记本 | 免费 Colab | Modal | Modal |
| **驱动，CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU，主机内存** | | 2 核，12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **轮数** | 3，各变体交错 | 3（Qwen3.5-9B：1），离散度 < 2.5 % | 3，各变体交错 | 3，各变体交错 |

- **解码**：批大小 1，贪心，默认提示，400 个 token（`--ignore-eos`）。为平均值，括号内为最小–最大。在 RTX 3050 上，每次运行前 GPU 先冷却到 55 °C（最多 90 s，其空闲下限约 ~56 °C）：笔记本 GPU 发热时会慢约 ~10 %。RTX 3050 套件最近一次运行于 2026-12-18（`fad432e`）。
- **困惑度**：按发布原样使用的 WikiText-2 测试集（wikitext-2-raw-v1 中的 `wiki.test.raw`，SHA-256 `173c87a5…7dd08`，即 llama.cpp 评分所用文件），前 1024 个 token，评分 1023 个（`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024`；`scripts/benchmark.py --ppl wikitext2` 会下载并校验它）。2026-12-19 之前，套件使用的是同一测试划分的另一份副本，文章顺序不同（文本相同，但前 1024 个 token 不同）；本页的所有困惑度均已在 `wiki.test.raw` 上重新测量（T4：Colab，`cf90abe`；L40S：Modal），解码和显存数据不变。
- **Logits**：默认提示最后位置的 logits，与 safetensors 的 BF16 运行比较（`--dump-logits` / `--ref-logits`）。对于 Qwen4，BF16 运行使用相同的专家放置。

<a id="reproduce"></a>

## 🔁 复现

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

要用一条命令测量你自己的 GPU 或 CPU，见[社区基准测试](community-benchmarks.md)。

图表由 `python3 scripts/render_benchmarks.py`（仅用标准库）根据 [`assets/benchmarks.json`](../../assets/benchmarks.json) 绘制。请同时修改那里和上面表格中的数字：CI 以 `--check` 运行该脚本，图表或表格与 JSON 不一致时会失败。

---

⬅️ [任意位宽与 8 位](varbit-and-8bit.md) · [🌐 所有语言](../README.md) · [社区基准测试](community-benchmarks.md) ➡️
