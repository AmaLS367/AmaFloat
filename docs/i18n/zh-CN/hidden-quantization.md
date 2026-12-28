🌐 [English](../../../docs/hidden-quantization.md) · [Русский](../ru/hidden-quantization.md) · **简体中文** · [日本語](../ja/hidden-quantization.md) · [한국어](../ko/hidden-quantization.md) · [Español](../es/hidden-quantization.md) · [Português (Brasil)](../pt-BR/hidden-quantization.md) · [Français](../fr/hidden-quantization.md) · [Deutsch](../de/hidden-quantization.md) · [Italiano](../it/hidden-quantization.md) · [Türkçe](../tr/hidden-quantization.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · **隐藏的量化** · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../hidden-quantization.md)不一致，以原文为准。

---

# 🕵️ 隐藏的量化：以 BF16 / F32 发布的量化权重

Hub 上的许多检查点看起来是普通的 `BF16` 或 `F32`，其实不然：它们曾被量化（GPTQ、QAT、FP8、MXFP4），然后在上传前**反量化回**较宽的 dtype，或者 `BF16` 模型被存成了 `F32`。每个值仍然恰好等于 `bf16(code × scale)`，或是填充到 32 位的 `BF16` 值，因此大部分存储的位不携带信息。

AmaFloat **自动发现这些权重，不需要元数据**，并按其真实面貌存储：短码加共享比例。解码会逐位还原每个值，磁盘上（`.amaf` v4）和显存中（`amafloat-torch`）均是如此。

> [!NOTE]
> 大于 4 GB 的检查点尚无完整模型的 GPU 基准测试；此处的数据来自磁盘上的完整文件、从大型检查点中取出的单个张量，以及在 RTX 3050 Laptop GPU（4 GB）上运行的小模型。

[能发现什么](#what-it-finds) · [磁盘结果](#results-on-disk) · [显存结果](#results-in-vram) · [技术细节](#under-the-hood) · [限制](#limitations) · [复现](#reproduce)

<a id="what-it-finds"></a>

## 🔎 能发现什么

| 情形 | 出现于 | 存储方式 |
| :--- | :--- | :--- |
| **整数码 × 比例**，按行、列或 32 / 64 / 128 的组（对称或带零点，int2 … int8） | Gemma 4 E2B 的音频 / 视觉塔、GPTQ 扩散 UNet、QAT int4 检查点 | `row_int`, `col_int`, `group_int` |
| **FP8 E4M3 × 比例**，按 128 × 128 块或按行 | 反量化为 BF16 的 FP8 检查点（DeepSeek / Qwen FP8 风格） | `tile_e4m3`, `row_e4m3` |
| **FP4 E2M1 × 2^e**，沿行或沿列每 32 个权重 | 反量化为 BF16 的 MXFP4 / NVFP4 检查点（gpt-oss） | `group_e2m1`, `tile_e2m1` |
| **以 F32 存储的 BF16 值**（低 16 位为零） | Z-Image-Turbo transformer | `f32_wide+…`（高半部分经过所有 BF16 编解码器） |
| **以 F32 存储的 FP16 值** | Whisper、CLIP（显存中） | 在 `amafloat-torch` 中直接解码为 F32 |

普通的 `BF16` 权重交给常规的霍夫曼编解码器（`bf16_hi_huff`）。只有当网格更小且能精确解码回来时，检测器才会切换。它在真实训练的权重上从不触发：LFM3-1.7B 和 Qwen3.5-0.8B 没有变化，taesd 的 `F32` 解码器也保持原样。

<a id="results-on-disk"></a>

## 🗜️ 磁盘结果（`.safetensors` → `.amaf`）

**节省**指原文件中被去掉的比例（越高越好）。

### 完整文件

| 模型 | 内部隐藏了什么 | 原始 | 之前（霍夫曼） | **启用检测** | **节省** | 往返验证 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | 音频塔 int2 / int4 按行，视觉塔 int8 按行（232 个张量） | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | 逐位一致 |
| **EdgeDiffusion UNet**（SD-Turbo，GPTQ） | 107 个 int8 + 45 个 int4 层，128 一组并带零点：152 个全部找到 | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | 逐位一致 |
| **Z-Image-Turbo** transformer，分片 3/3 | 以 `F32` 存储的 `BF16`（98 个张量，低半部分 100% 为零） | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | 逐位一致，98/98 |
| LFM3-1.7B | 无（对照） | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | 无（对照） | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### 完全量化检查点中的单个张量

| 检查点 | 张量 | 发现 | BF16 | 霍夫曼 | **网格** | **节省** | 例外 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj`（注意力未量化） | — | 2.9 MB | 霍夫曼 | — | — | — |

在 Gemma 4 E2B 的塔内：int2 行占 **1.9–2.0 b/w**（霍夫曼：~10.5），int4 行 **~3.6**，int8 行 **~6.35**（霍夫曼：10.8）；例外 0–0.08%。

**数据解读**

- 🧩 **部分量化的模型多省几个百分点。** Gemma 4 E2B 只量化了音频和视觉编码器（10 GB 中的 ~1 GB）；语言模型是普通 `BF16`，照常节省约 ~33%。EdgeDiffusion 中大多数层是 int8，约需 8 位。
- 🚀 **完全量化的模型收益最大。** 当每个矩阵都来自反量化的 int4 / FP4 / FP8 检查点时，节省从 ~33% 跃升到 **57–71%**：文件缩小到大约与原始量化模型相当，却仍能还原精确的 `BF16` 字节。
- 📦 **以 `F32` 存储的 `BF16`** 之前用位平面编解码器就已小约 ~66%（为零的低半部分不占空间）。`f32_wide` 只有在严格优于 `var_bit` 时才启用（例如低半部分有例外或高半部分为网格），而没有例外（0 个）的普通 BF16-in-F32 仍为 `.amaf` v3。它在显存上的收益见下文。
- ✅ **每个文件都经过验证。** 每个网格在写入前都会解码回来比较；每次读取都会检查各张量的 CRC-32。

<a id="results-in-vram"></a>

## 🎮 显存结果（`amafloat-torch`）

`amafloat.compress(module)` 现在也接受 `F32` 和 `FP16` 权重，并自行寻找网格。内含 `BF16` / `FP16` 值的 `F32` 权重**直接解码为 `F32`**，因此模型继续以自身精度计算，输出保持**逐位一致**。网格权重在显存中以打包的 2 / 4 / 8 位码加比例存放，反量化内核在每层运行前还原精确权重。

### 完整模型（RTX 3050 Laptop GPU，4 GB）

| 模型 | 权重 | 基线权重 → AmaFloat | 峰值显存 | 前向时间 | 输出 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | `F32` 中的 `FP16` 值（219 层） | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **逐位一致** |
| **whisper-tiny** | `F32` 中的 `FP16` 值（69 层，共享嵌入） | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **逐位一致** |
| **Qwen3-0.6B** | `BF16`（197 层，共享嵌入） | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **逐位一致** |
| taesd（对照） | 真正的 `F32` | 未改动 | 273 = 273 MiB | 47.6 ≈ 47.3 ms | 一致 |

### 单层，真实张量：解码 + GEMM 对比普通 `BF16` GEMM

| 张量 | 存储为 | 显存（BF16 → 霍夫曼 → **网格**） | 解码 | 4096 个 token（GEMM） | 1 个 token（GEMV） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| gpt-oss-20b 专家 `down_proj` | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

两张表的每一行中，输出都与 `BF16` 层逐位一致。

**数据解读**

- 🎯 **扩散运行的是 GEMM，解码可以隐藏其中。** 在 4096 个 token 时，解码耗时 0.12–0.19 ms，而 GEMM 为 4–5 ms：为普通层的 **1.01–1.03×**（霍夫曼：0.98–1.04×），而网格权重占用的显存**是 `BF16` 的三分之一（少 3×）**，最多比霍夫曼少 2.3×。
- 🧮 **`F32` 模型的显存降幅最大。** CLIP-L 继续以 `F32` 计算，权重内存减少 46%。对于 Z-Image-Turbo（24.6 GB 的 `F32` 权重），这意味着显存约 8.4 GB（尚未端到端运行）。
- 🐢 **逐 token 处理还不是目标。** 在单 token GEMV 之前解码整个权重，耗时为 2.4–2.6×。LLM 解码需要在 GEMV 内部读取编码（引擎的巨型内核对霍夫曼权重就是这样做的）；融合的网格 GEMV 是下一步。

<a id="under-the-hood"></a>

## 🔧 技术细节

### 网格编解码器（`amafloat-core::rowint`）

每个值按下式还原

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

使用 IEEE `f32` 乘法并按最近偶数舍入，CPU 与 CUDA 内核规则相同。`value(code)` 是整数 `code + base`（base = `code_min`，或非对称 GPTQ 组的每单元 `i16` 偏移），或浮点码本中的一项（FP8 E4M3：256 种模式；FP4 E2M1：16 种）。

- **单元是矩阵的块。** 行（`1 × cols`）、列（`rows × 1`）、组（`1 × g`，g = 32 / 64 / 128，g 不能整除行时最后一组较短）和矩形块（`h × w`：128 × 128 的 FP8 块、32 × 1 的 MXFP4 组）。3D 张量同时尝试 `[d0, d1·d2]`（卷积）和 `[d0·d1, d2]`（堆叠的专家）。
- **拟合比例。** 每个值与其编码允许一个比例区间（其 BF16 舍入区间除以编码）；比例取在最多区间重叠之处。这样离群值就成为例外，而不会带偏拟合。各拟合按位成本排序（更细的网格从不会漏掉更多，因此按漏掉数排序会选中 `s/2` 并使编码翻倍）。
- **低成本排除。** 每种布局 / 码本先在 16 个抽样单元上尝试（并快速统计不同值的数量）。普通权重在此就会失败，因此什么也找不到的完整模型只需几秒（LFM3-1.7B：2 s）。
- **`-0.0`。** 对于整数编码，它有自己的符号（伪量化张量中到处都是）；浮点码本本来就包含它。
- **例外。** 最多占张量的 1%（索引 `u32` + 原始位）；上述检查点为 0–0.24%。
- **两种度量。** 磁盘上编码经过熵编码（`Metric::Coded`）；显存中以固定的 2 / 4 / 8 位打包（`Metric::Packed`），可能选择不同的布局（gpt-oss 专家：磁盘上的 `col_int` 在显存中需要 8 位编码，`tile_e2m1` 只需 4 位）。

### `.amaf` v4

新的载荷类型：`row_int` / `col_int` / `group_int` / `tile_int`、`row_e4m3` / `tile_e4m3`、`group_e2m1` / `tile_e2m1` 以及 `f32_wide`（高半部分为内层 `BF16` 载荷的 `F32` 张量，加上低半部分的例外）。只有用到其中之一时，文件才写为 v4；否则保持 v3，旧版构建可读。（v5 和 v6 增加了相对基础模型的增量以及打包量化权重的每组编码表。）

### `amafloat-torch`

| 源权重 | In VRAM | 解码为 |
| :--- | :--- | :--- |
| `BF16` | 霍夫曼数据块；权重为网格时则为网格编码 | `BF16`（使用 `set_dtype` 时为 `FP16`） |
| `FP16` | 16 位值的霍夫曼数据块 | `FP16` |
| 内含 `BF16` 值的 `F32`（≤ 1% 例外） | 高半部分的霍夫曼数据块 + 例外 | `F32`（精确） |
| 内含 `FP16` 值的 `F32`（≤ 1% 例外） | `FP16` 值的霍夫曼数据块 + 例外 | `F32`（精确） |
| 真正的 `F32` | 未改动 | — |

共享权重（嵌入 + LM head）对其所有模块只是一个条目。临时槽位按模型确定大小；当流式解码最大权重所需显存超过所省显存时，它们保持解码状态（`pin_large=True`）。

<a id="limitations"></a>

## ⚠️ 限制

- **完全量化的检查点是在单个张量上测量的**，而非完整文件（gpt-oss-20b、Gemma 4 12B QAT、Qwen3-32B FP8）。Z-Image-Turbo 在 3 个分片中的第 3 个上检查。
- 大型案例（Z-Image-Turbo `F32`、gpt-oss-20b）**尚无完整模型的 GPU 基准测试**：基线放不进 4 GB GPU。
- **LLM 引擎尚未在显存中使用网格。** `amafloat-run` 能精确解码 `.amaf` v4 文件，但网格张量在加载时会展开为 `BF16` / 霍夫曼；计划实现融合的网格 GEMV。
- **`amafloat-torch` 的网格要求行优先的连续权重**；其他布局回退到霍夫曼。
- 以非 `f32` 比例规则反量化的 FP8 权重，或组比例为 `E4M3`（NVFP4）且在 `f32` 中不精确的 FP4，可能出现更多例外或无法检测到。

<a id="reproduce"></a>

## 🔁 复现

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

在 NVIDIA GeForce RTX 3050 Laptop GPU（4 GB，`sm_86`）、CUDA 13、PyTorch 2.14 上测量。层时间为预热后 50 次运行的平均值；进程中最先测量的配置可能偏慢几个百分点（时钟尚冷），因此按两种顺序重复运行。

---

⬅️ [旧款 GPU](older-gpus.md) · [🌐 所有语言](../README.md) · [任意位宽与 8 位](varbit-and-8bit.md) ➡️
