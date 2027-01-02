🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · **简体中文** · [日本語](../ja/big-models-laptop.md) · [한국어](../ko/big-models-laptop.md) · [Español](../es/big-models-laptop.md) · [Português (Brasil)](../pt-BR/big-models-laptop.md) · [Français](../fr/big-models-laptop.md) · [Deutsch](../de/big-models-laptop.md) · [Italiano](../it/big-models-laptop.md) · [Türkçe](../tr/big-models-laptop.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页是译文。若与[英文原文](../../big-models-laptop.md)不一致,以原文为准。

---

# 💻 4 GB 笔记本上的大模型

比显卡大许多倍的模型，**不做量化**，在一台普通笔记本上运行：
**4 GB 显存的 RTX 3050、16 GB 内存、一块 NVMe SSD**。AmaFloat 以无损压缩方式保存权重，
放不下的部分在模型运行时从 SSD 读取。

| 模型 | 原始 BF16 权重 | AmaFloat 下的磁盘占用 | 笔记本上的结果 |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3)：带声音的视频 | 91.7 GB ¹ | 63.5 GB | **约 11 分钟生成一段 5 秒片段** |
| 💬 [**Qwen4-35B-A3B**](#qwen4)：文本 | 114 GB | 76.3 GB ² | **每秒约 7 个 token** |

<sub>¹ 视频模型 40.2 GB，文本编码器 51.5 GB。² 另有一个 44.8 GB 的专家文件，首次运行时写出。</sub>

> [!TIP]
> 两者都需要 Linux 和 NVMe SSD；把笔记本放在硬质表面上并接通电源，会轻松一些。

<a id="minimax-h3"></a>

## 🎬 MiniMax H3：带声音的视频

[结果](#h3-results) · [运行方法](#h3-run) · [如何放得下](#h3-how) · [限制](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 同时生成视频和配套音轨。这里用的是
[Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) 的**剪枝版**，配合 4 步的 **turbo LoRA**，在 ComfyUI 中运行。
提示词、视频模型和 VAE 全部在笔记本上运行，一键完成。

<img src="../../assets/h3-laptop-fox.webp" alt="片段中的六帧：夜晚雪林中的一只红狐观看新年烟花" width="900">

<a id="h3-results"></a>

### 📊 结果

960×544，24 fps 共 124 帧，带声音，从按下 *Run* 到生成 MP4：

| 阶段 | 时间 |
| :--- | ---: |
| 加载模型、读取提示词（32B 文本编码器） | 21 s |
| 生成，4 步，每步约 130 s | 8 min 38 s |
| 解码视频和声音、写出 MP4 | 2 min 3 s |
| **整个片段** | **11 min 2 s** |

显存峰值：**3554 MiB**，包含显卡上的一切。内存：最多 8.4 GiB，不含系统的文件缓存。

**如何读这些数字**

- 🎯 **没有任何量化。** 视频模型和文本编码器的每一层在运行前都恢复成精确的 BF16 值。
- ⚡ **turbo LoRA 让它变得可用。** 不用它时，仅 20 步就花了 50 分钟。8 步时片段耗时 21 分钟，
  而在同一提示词和种子下，我们看不出与 4 步的差别。
- 🔁 **可重复。** 第二个场景耗时 10 min 51 s。

<a id="h3-run"></a>

### 🚀 运行方法

需要约 75 GB 可用磁盘空间、最新的 ComfyUI，以及安装了 `amafloat-torch` **0.4.1 或更新版本**的
[AmaFloat 节点](comfyui.md#-install)。

**1. 下载文件**到 ComfyUI 的 `models` 文件夹：

| 文件 | 文件夹 | 大小 |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

这个 LoRA 名字里带 *8step*，但其作者也推荐用于 4 步。

**2. 打开工作流。** 把 [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json) 拖到 ComfyUI
画布上。上面的结果就是用这个文件得到的。

**3. 写下提示词**，在节点 *Prompt, size and length* 中填写，然后按 **Run**。声音也要描述。

> [!IMPORTANT]
> **先查看许可证。** MiniMax H3 许可证不涵盖在欧盟、英国、韩国或美国的使用，无论是权重还是用它生成的视频。

<a id="h3-how"></a>

### ⚙️ 如何放得下

- 💾 **权重留在 SSD 上。** 每一步中，各层绕过系统文件缓存读取（提前读几层），以压缩状态发送到 GPU，
  并在运行前才在那里解码。
- 🧠 **空闲内存用作缓存。** 能放下多少层，就在各步之间留在内存里多少层。缓存在 VAE 启动前归还。
- 📖 **文本编码器每个提示词只读一次。** 它的 token 表留在内存中，只查找提示词用到的行。
- 🎨 **LoRA 从内存中在各层旁路运行**，所以 SSD 上的权重从不改动。

这一切都是自动的：当权重放不进空闲内存时，节点会切换到 SSD。

<a id="h3-limitations"></a>

### ⚠️ 限制

- 🐧 **仅限 Linux。** 在其他系统上权重必须放得进内存。
- 🏃 **4 步时的快速运动**可能出现颗粒感，例如行走中狐狸的爪子。
- 🔈 **声音可能偏小。** 那是模型自己的音轨，未做放大。
- 🔍 **精确性：** 权重逐位精确。成品视频没有与 BF16 运行做过比较，因为后者在这里放不下。
- 🌡️ **GPU 达到 87 °C**，并受 35 W 功耗上限限制。在这些运行中，生成步骤期间 CPU 被限制为半个核心，
  使其在相同 GPU 频率下温度低约 15 °C。

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B：文本

[结果](#results) · [运行方法](#run-it) · [内部机制](#under-the-hood) · [什么让它变快](#what-made-it-faster) · [限制](#limitations)

一个 35B 的专家混合模型，**BF16 下 114 GB**，在配备 **RTX 3050 4 GB** 和 **16 GB 内存**的笔记本上以
**每秒约 7 个 token** 解码。不做量化：每个权重都保持其 BF16 值。放不进显存和内存的部分在模型运行时从 SSD 读取。

> [!NOTE]
> 此模式从 NVMe SSD 流式读取被路由到的专家。需要从源码进行 CUDA 构建和一张 NVIDIA GPU。如果主机内存足以放下
> 全部专家，请改用 [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)：快得多。

<a id="results"></a>

### 📊 结果

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="RTX 3050 4 GB 笔记本上 Qwen4-35B-A3B 在每项优化后的解码速度：从每秒 3.85 到 7.07 个 token" width="900">
</picture>

RTX 3050 Laptop 4 GB（PCIe 4.0 x8），Intel Core i5-11400H，16 GB 内存，Kingston NV3 1 TB NVMe，Linux。
`.amaf` 权重配合 `--hz`，上下文 1024，8000 MiB 内存和 400 MiB 显存用于专家。

| 阶段 | 解码，tok/s |
| :--- | ---: |
| 专家从 SSD 读入内存，GPU 经 PCIe 读取 | 3.85 |
| + 猜测下一层的专家并提前读取 | 4.32 |
| + 热门专家经 DMA 复制到显存 | 6.1–6.3 |
| + 猜测的复制一次只排队一个 | 6.6 |
| + 每层猜 6 个专家而不是 8 个 | **7.07** |

**如何读这些数字**

- 🎯 **每个阶段生成的文本相同。** 放置、猜测和复制顺序只改变字节到达的*时间*。
- 🏆 **7.07 是最好的一次运行**（27 个 token 的提示之后生成 127 个 token）。加上让笔记本降温的空闲小憩，
  预期约 6.7。
- ⏳ **启动：** 加载 34 s。第一版中，27 个 token 的提示耗时 6.1 s。
- 📚 **长提示：** 3730 个 token 用 12.6 s 读完（296 tok/s），10,480 个 token 用 28.6 s（366 tok/s，上下文
  11264，6000 MiB 内存和 104 MiB 显存用于专家）。
- 🧠 **32K 上下文：** 使用 `--ctx 32768` 时，启动器把 KV 缓存放在内存中（`--kv-host`）：读取 13,207 个 token 用 43 s，
  31,677 个 token 用 112 s，生成速度约 6.6 tok/s（各测一次，`--kvz`，8500 MiB 内存和 320 MiB 显存用于专家）。
- 📦 **磁盘：** 72 GiB 的 `.amaf` 检查点加一个 44.8 GB 的专家文件，后者约用 100 s 写一次。

<a id="run-it"></a>

### 🚀 运行方法

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) 查看空闲显存和内存，当专家放不下时选择 SSD 模式，
确定两个缓存的大小，并在缺少二进制时构建它。在这台笔记本上它选择带 `--kvz` 的 4096 token 上下文、
8448 MiB 内存和 320 MiB 显存用于专家。上面的速度是用下面的手动设置测得的，不是启动器的设置：

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> 先关闭浏览器和其他占用 GPU 的程序。引擎在专家缓存之前约需 3.3 GB 显存，每腾出 1 GB 内存可多放约 230 个专家。

<a id="under-the-hood"></a>

### ⚙️ 内部机制

#### 为什么能放得下

模型有 40 层：30 层使用 Gated DeltaNet（固定大小的循环状态），10 层使用 QSA 稀疏注意力。每层有 256 个专家，
而一个 token **每层只用其中 8 个**：10240 个中的 320 个专家，约 1.4 GB。因此每个 token 都需要的部分留在 GPU 附近，
专家按需移动。

| 数据 | 大小 | 存放位置 |
| :--- | ---: | :--- |
| 共享权重、循环状态、缓冲区、CUDA 上下文 | ~2.6 GB | 显存 |
| 输出头（`lm_head`） | ~0.7 GB | 显存 |
| 10 个注意力层的 KV 缓存 | < 0.1 GB | 显存 |
| 最热的约 90 个专家 | 400 MiB | 显存 |
| 其次热门的约 1800 个专家（18 %） | 8000 MiB | 页锁定内存 |
| 全部 10240 个专家 | 44.8 GB | SSD（专家文件） |
| token 嵌入、n-gram 表（~40 GB） | 仅行 | 从检查点读取 |

#### 更小的专家：`--hz`

每个专家矩阵分成两部分：每个 BF16 权重的高位部分（符号、指数、尾数高位）做 Huffman 编码，低位原样存储。
GPU 在矩阵向量乘法内部完成解码。这是无损的，把专家压到 BF16 大小的 **73 %**：从 SSD 读得更少，经 PCIe 传得更少。

#### 专家文件

首次使用时，专家被一次性写入单独的文件，已是 GPU 读取的布局，每个从 4096 字节对齐的偏移开始。加载一个专家只需
一次 `O_DIRECT` 读取，直接进入页锁定槽位，不经过操作系统页缓存。该文件与其检查点和布局绑定，每个专家在首次读取时
用 CRC-32 校验。

#### 一个会停下来询问的内核

整个 token 在一个常驻 CUDA 内核中完成。在某层的路由器运行之前，内核无法知道该层需要哪些专家，所以它通过映射的
主机内存中的信箱与 CPU 对话：

```mermaid
sequenceDiagram
    participant G as GPU kernel
    participant C as CPU
    participant S as SSD
    G->>G: run the layer's router, pick 8 experts
    G->>C: mailbox: these 8, and my guess for the next layer
    C->>S: read the ones missing from RAM
    C->>G: DMA into VRAM, then answer with 8 addresses
    C-->>S: meanwhile read the guessed ones
    G->>G: compute the experts, go to the next layer
```

由于内核仍在运行时槽位就可能被重新填充，内核读取专家权重时绕过 L1 缓存，且在读取某槽位的那一步内绝不复用它。

#### 两个缓存，一条规则

内存槽位和显存槽位都保留**使用最多的专家，近期使用权重更高**（每个 token 衰减 0.98）。一段对话反复选中相同的专家，
所以缓存很快预热。

#### 猜测下一层

某层刚选出专家后，内核立即在当前的隐藏状态上（尚未加入本层专家的输出）运行**下一层的路由器**
（该想法取自 MIT 许可的项目 moepath）。CPU 在 GPU 仍在计算时就开始读取这些专家。

猜测只影响时间。算什么由真正的路由器决定；猜错只是一次白读。必需的读取总是排在猜测之前，尚未开始的猜测会被取消。
这也是为什么只猜 8 个中的 6 个：最不可能的那些常常猜错，还会占用正确者的 SSD 和 PCIe 时间。

#### n-gram 嵌入与 token 嵌入

Qwen4 在第 2 层加入对哈希 2-gram 和 3-gram 的查找：每个 token 从约 40 GB 的表中取 16 行。这些表从不整体加载。
CPU 从映射的检查点读取这 16 行，只解码包含它们的 `.amaf` 块。token 嵌入同理，每个 token 一行
（`AMAF_Q4_EMBED_HOST=1`），可省下近 1 GB 显存。

#### 长提示

64 个 token 及以上的提示按层处理：数千个 token（一趟）走完一层后才开始下一层，所以每个专家每趟读一次，而不是每个
token 读一次。在此期间，专家缓存的显存（更长的提示还有 `lm_head` 的显存）借给缓冲区使用，之后收回。

#### 让笔记本保持凉爽

等待时两边都不满功率空转：内核每 10 µs 轮询信箱，CPU 线程每 20 µs 轮询一次（`AMAF_Q4_SSD_NAP`）。在一次对比中，
这使 CPU 从 19 降到 16–17.5 W、从 72 降到 63–68 °C，GPU 从 36 降到 33–35 W，代价是 0–3 % 的速度。

<a id="what-made-it-faster"></a>

### 🔬 什么让它变快

在 4.3 tok/s 时，瓶颈不是 SSD，而是 GPU 经 PCIe 从内存读取专家，约 8 GB/s。DMA 复制可达 12.4 GB/s，并且能跑在
需要它的层之前，这就是小小的显存缓存帮助如此之大的原因。在 7 tok/s 时一个 token 约需 141 ms：**67 ms 等 SSD，
36 ms 等复制**，其余是计算。

| 尝试过的做法 | 结果 |
| :--- | :--- |
| 每层猜 4 / 6 / 8 / 12 / 16 个专家 | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| 在每个内核屏障处睡眠而非空转 | 速度相同，功耗少 1.3 W |
| 其他缓存淘汰规则（LRU、其他衰减） | SSD 读取量相差约 10 % 以内 |
| 进一步压缩专家 | 除 `--hz` 已利用的之外没有发现结构 |

<a id="limitations"></a>

### ⚠️ 限制

- 🔒 **CUDA，单 GPU。** 不支持 Vulkan、Metal、`--gpus` 或 `--expert-cache`。
- 🚫 **没有投机解码：** 专家在 SSD 上时 `--spec` 和 `--dflash` 不可用。
- 🔍 **精确性：** 流式读取在 `qwen4-tiny` 和一个合成模型上与内存运行做过逐位比较。35B 运行本身的 logits
  没有与参考实现比较过。
- 📝 **批量处理的提示**给出的 logits 与逐 token 处理略有不同，无论是否流式读取。要比较两次运行，请设置相同的
  `AMAF_PREFILL_T`，或 `AMAF_PREFILL=0`。
- 🌡️ **SSD 速度很重要。** 发热降速的硬盘会拖慢解码。

### 🎛️ 设置

| 变量 | 默认值 | 含义 |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | 关 | 专家文件；首次使用时写出 |
| `AMAF_Q4_SSD_RAM` | 6144 | 用于专家的页锁定内存（MiB） |
| `AMAF_Q4_SSD_VRAM` | 0 | 用于专家的显存（MiB） |
| `AMAF_Q4_CPU` | 0 | 与 GPU 一起计算专家的 CPU 线程数，例如 6。需要 `--hz` 和 `AMAF_Q4_SSD_VRAM`；支持 AVX2 的 x86-64，使用 AVX-512 VBMI 时快得多 |
| `AMAF_Q4_EMBED_HOST` | 0 | 把 token 嵌入留在检查点中 |
| `AMAF_Q4_HEAD_HOST` | 0 | 把 `lm_head` 放在内存：省约 0.7 GB 显存，更慢 |
| `AMAF_Q4_SSD_GUESS` | 1 | 提前读取下一层的专家 |
| `AMAF_Q4_SSD_GUESS_K` | 6 | 猜测个数 |
| `AMAF_Q4_SSD_THREADS` | 8 | 读取线程数；每个线程一次读取专家的一块 |
| `AMAF_Q4_SSD_PIECE` | 256 | 每次读取专家的 KiB 数 |
| `AMAF_Q4_SSD_PEEK` | 1 | 1：使用 `AMAF_Q4_CPU` 时，在等待 SSD 读取期间，用不含未到专家的状态重新预测下一层的专家（更准确）。不适用于 `--kvz`。0：关闭 |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | 复用 SSD 请求中的专家 ID 和权重。设为 0 则在 MoE up 中重新计算 |
| `AMAF_Q4_SSD_NAP` | 20 | CPU 轮询间隔（µs）；0 表示空转 |
| `AMAF_Q4_PROFILE` | 关 | 打印各操作耗时 |

要在 CUDA GPU 上比较两条路由路径，运行
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture`。
该测试将 logits 与内存中的模型逐位比较。在 `guess 1`、相同缓存大小下比较 `reuse 0` 和 `reuse 1` 的运行。
要测笔记本模型上的解码时间，在上面的命令中交替这两种设置，并加上 `--ignore-eos --max-tokens 128`。
另开一次带 `AMAF_Q4_PROFILE=1` 的运行，一起查看 `moe.ssd` 和 `moe.up`。

### 📐 测试方法

- ⏱️ **解码速度**指提示之后的贪心解码，在一台机器上，`--hz`，上下文 1024。前两个阶段用比后三个更早的构建测得。
- 🔁 **运行间波动**为百分之几；这种量级的差异不算结果。
- 🌡️ 每次运行前让笔记本冷却。

### 🔁 复现

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

把这些加在[运行方法](#run-it)中的命令前面，并添加 `--max-tokens 128`。图表由
`python3 scripts/render_benchmarks.py` 根据 [`assets/benchmarks.json`](../../assets/benchmarks.json) 绘制。
