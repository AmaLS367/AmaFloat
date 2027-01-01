🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · **简体中文** · [日本語](../ja/cli.md) · [한국어](../ko/cli.md) · [Español](../es/cli.md) · [Português (Brasil)](../pt-BR/cli.md) · [Français](../fr/cli.md) · [Deutsch](../de/cli.md) · [Italiano](../it/cli.md) · [Türkçe](../tr/cli.md)

[概览](README.md) · **命令行** · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../cli.md)不一致，以原文为准。

---

# 💻 AmaFloat 命令行：聊天、服务与压缩

**一次 `pip install`，一条命令，全精度模型就在终端里回答你。** `amafloat` 可以下载模型、聊天、提供 API 并压缩权重。没有任何量化：权重以无损压缩的形式留在 GPU 上，解码后就是原始的 BF16 位。

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**第 1 部分 · 使用：** [安装与聊天](#install-and-chat) · [选择模型](#choose-a-model) · [下载](#downloads-and-offline-use) · [API 服务器](#start-a-local-api-server) · [全部命令](#commands)

**第 2 部分 · 装下更大的模型：** [选哪个选项？](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [多个 GPU](#several-gpus)

**第 3 部分 · 处理文件：** [编解码器](#codec-commands) · [模式扫描](#pattern-scan)

**第 4 部分 · 构建与排错：** [源码构建](#source-builds) · [故障排除](#troubleshooting)

> [!TIP]
> **一句话概括：** `amafloat run owner/model` 可与任何兼容的 Hugging Face 模型聊天，`amafloat serve owner/model` 则通过 OpenAI、Ollama 和 Anthropic API 提供同一个模型。

---

# 🚀 第 1 部分 · 使用

<a id="install-and-chat"></a>

## 📦 安装与聊天

wheel 包支持 **Windows x64** 和 **Linux x86-64（glibc 2.39 或更新）**，通过 **Vulkan** 运行。你需要支持 Vulkan 1.2 的 GPU 驱动，以及 PATH 中用于下载的 `curl`。不需要 Rust 编译器，也不需要 CUDA 工具包。

输入消息后按 Enter。回答会流式显示，标题、列表、表格和代码都已排版，末尾附上 token 数和速度。模型在各轮之间保持加载，聊天历史在整个会话期间有效。

| 按键或命令 | 作用 |
| :--- | :--- |
| `Alt+Enter`、`Ctrl+J`，或先 `\` 再 `Enter` | 换行 |
| `Up` / `Down` | 之前的消息 |
| `Esc` | 停止回答并保留已写出的内容 |
| `Ctrl+C` | 停止回答或清空输入，按两次退出 |
| `/clear` | 开始新对话 |
| `/help`, `/exit` | 显示所有按键；卸载模型并退出 |

输入或输出经过管道时，`run` 只打印纯文本，不显示界面。设置 `NO_COLOR=1` 可关闭颜色。

<details>
<summary><b>不用 Python：独立 ZIP</b></summary>

从 [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) 下载对应平台的 ZIP，把三个可执行文件解压到同一文件夹。在该文件夹中，把下文的 `amafloat` 换成 Linux 上的 `./amafloat` 或 Windows PowerShell 中的 `.\amafloat.exe`。

</details>

| 可执行文件 | 用途 |
| :--- | :--- |
| `amafloat` | 聊天、下载、服务与压缩 |
| `amafloat-run` | 单条提示或基准测试，带全部推理设置 |
| `amafloat-serve` | API 服务器，带全部服务器设置（[指南](serving.md)） |

> [!NOTE]
> PyTorch / diffusers / ComfyUI 扩展是单独的包 `amafloat-torch`：见[扩散模型指南](diffusion.md)。

<a id="choose-a-model"></a>

## 🤗 选择模型

`amafloat models` 列出的简称并非必需。你可以直接使用 [AmaFloat 合集](https://hf.co/collections/AmaLS367/amafloat)之外的兼容仓库，无需事先登记。

| 输入 | 示例 |
| :--- | :--- |
| Hugging Face 仓库 | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| Hugging Face URL | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| 简称 | `amafloat run lfm3:1.7b` |
| 本地目录 | `amafloat run ./models/my-model` |
| 单个权重文件 | `amafloat run ./models/my-model/model.amaf` |

分片检查点请使用目录。本地目录需要包含 `config.json`、`tokenizer.json` 和权重。单个 `.amaf` 或 `.safetensors` 文件旁边也需要同样的配置和分词器。如果模型提供了 `tokenizer_config.json`、`chat_template.jinja` 和 `generation_config.json`，请一并保留。

引擎支持以下系列的配置：Llama、Mistral、Qwen2/2.5、Qwen3、Qwen3.5、SenseNova-Loop、Dory 2.0（仅 CUDA）、Qwen4 MoE、LFM3、Gemma 4、Muse Glimmer 1.5、Nanbeige、Phi-3 和 K2 Horizon。见[架构分派](../../../crates/amafloat-engine/src/lib.rs)和[模型类型](../../../crates/amafloat-engine/src/llama.rs)。聊天请选择经过指令微调的模型。

> [!IMPORTANT]
> 聊天和服务需要完整的 BF16 或 AmaFloat 权重。GGUF 文件、预量化的检查点以及只含适配器的仓库不能直接使用。

<a id="downloads-and-offline-use"></a>

## 📥 下载与离线使用

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull` 只准备模型而不启动推理，并在最后一行打印其目录。之后用同一个模型 ID 执行 `run`、`serve` 或 `benchmark`，即可离线复用。

1. AmaFloat 会固定 Hub 上的修订版本，并在下载权重前检查模型配置。配置、分词器和权重必须位于仓库根目录。
2. 如果仓库中有 `.amaf` 文件，AmaFloat 会直接下载。否则它逐个下载 BF16 `.safetensors` 分片，写出无损压缩的 `.amaf` 文件，并在压缩成功后删除临时的源分片。
3. AmaFloat 会检查下载大小，并在 Hub 提供摘要时校验 SHA-256。传输中断时，重复执行命令即可续传大文件。

💾 **磁盘空间：** 转换期间需要容纳压缩后的模型加上最大的一个原始分片。首次下载 BF16 检查点仍会传输原始权重。现成的 `.amaf` 仓库还能节省下载流量。

📁 **缓存：** 主目录下的 `~/.amafloat/models`。运行 CLI 前设置 `AMAFLOAT_MODELS` 可选择其他目录。

🔑 **私有或受限仓库：** 先在 Hugging Face 上获得访问权限，再在环境中设置 `HF_TOKEN`。

> [!NOTE]
> **本地输入保持不变。** 运行本地 BF16 检查点时，压缩后的权重只存在于 GPU 内存中，不会在原文件旁写出新的 `.amaf` 文件。要保存压缩副本，请使用[编解码命令](#codec-commands)。

<a id="start-a-local-api-server"></a>

## 🛰️ 启动本地 API 服务器

先退出终端聊天以释放 GPU 内存。启动服务器，并让终端保持打开。

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

把 `http://127.0.0.1:8080/v1` 用作 OpenAI 的 base URL。对于 Hub 模型，服务器使用你传入的模型参数作为名称，包括简称。确切的 ID 可在 `http://127.0.0.1:8080/v1/models` 查看。

在第二个终端中，用 Bash 或 PowerShell 7.3+ 试试这个请求。

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

同一进程还在 `/api/chat` 提供 Ollama 接口，在 `/v1/messages` 提供 Anthropic 接口。按 Ctrl+C 停止。需要自定义端口时，直接运行附带的服务器，并传入 `amafloat pull` 打印的目录。把下面两处路径都换成该目录。

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

如果本地目录只有原始 safetensors，请省略 `--weights`。客户端设置、身份验证、流式输出和高级选项见[服务器指南](serving.md)。服务器可执行文件已包含在 wheel 和 ZIP 中。

<a id="commands"></a>

## 📋 全部命令

| 命令 | 用途 |
| :--- | :--- |
| `amafloat run owner/model` | 在终端中开始对话 |
| `amafloat serve owner/model` | 通过本地 API 提供模型 |
| `amafloat benchmark owner/model` | 测量 128 个输出 token 的压缩权重 GPU 生成速度 |
| `amafloat pull owner/model` | 下载并准备模型，但不开始聊天 |
| `amafloat list` | 列出当前缓存中的完整模型 |
| `amafloat models` | 列出简称及其 Hub 仓库 |
| `amafloat doctor` | 检查可执行文件路径、curl 和 GPU；显示缓存位置，并在驱动报告时显示可用 GPU 内存 |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | 处理权重文件（[编解码命令](#codec-commands)） |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | 对 `.amaf` 模型应用 LoRA、DoRA、IA³、Heretic 等修改（[指南](../../modifications.md)） |
| `amafloat scan` | 在模型中寻找可压缩的模式（[模式扫描](#pattern-scan)） |

省略模型时，`run`、`serve` 和 `benchmark` 使用 `qwen3:0.6b`，并共享以下选项：

| 选项 | 含义 |
| :--- | :--- |
| `--ctx N` | 上下文长度；默认根据可用内存估算 |
| `--backend NAME` | `cuda`、`vulkan`、`metal` 或 `opengl`，前提是已编译进所安装的引擎 |
| `--offload [N]`, `--offload-mode MODE` | 最后若干层放在主机内存（[详情](#models-larger-than-vram)），CUDA 构建 |
| `--bit-split [MODE]` | 每个权重的一部分放在主机内存（[详情](#half-the-vram-for-the-weights---bit-split)），CUDA 构建 |
| `--gpus 0,1`, `--gpu-layers 10,18` | 把各层分到多个 GPU（[详情](#several-gpus)），CUDA 构建 |
| `--overlay DIR` | 加载模型时应用的 LoRA 及其他修改（[指南](../../modifications.md)） |

运行 `amafloat help` 或 `amafloat run --help` 查看用法。

---

# 🎒 第 2 部分 · 装下更大的模型

<a id="fit-a-bigger-model"></a>

## 🧭 选哪个选项？

`amafloat run`、`serve` 和 `benchmark` 本来就把权重压缩保存在显存中（即引擎程序的 `--hz`）。如果这还不够：

| 你的情况 | 使用 | 输出 |
| :--- | :--- | :--- |
| 有几层放不下 | [`--offload`](#models-larger-than-vram) | 经由 PCIe，逐位一致 |
| 差得更多，稠密模型 | 先试 [`--bit-split`](#half-the-vram-for-the-weights---bit-split)，再试 [`grid`](#smaller-still---bit-split-grid) | 贪心输出与 BF16 相同 |
| 你有第二块 NVIDIA GPU | [`--gpus`](#several-gpus) | 权重相同，各层拆分 |
| Qwen4 MoE | `amafloat-run` 和 `amafloat-serve` 的 `--expert-vram`、`--expert-cache`（[选项](serving.md#options)）；Vulkan 上也可用 | 一致 |

> [!IMPORTANT]
> `--offload`、`--bit-split` 和 `--gpus` 需要从源码进行 **CUDA 构建**：见[源码构建](#source-builds)。PyPI wheel 和 release ZIP 使用 Vulkan，不包含这些功能。

<a id="models-larger-than-vram"></a>

## 🧳 大于显存的模型：`--offload`

`--offload` 把稠密模型的最后若干层放在主机内存中。

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

不带数字时，引擎在加载过程中测量空闲显存，并卸载放不下的层。带数字时，就卸载指定的层数。KV 缓存、归一化层、嵌入层和输出头留在显存中。这些参数同样适用于 `serve`、`benchmark`、`amafloat-run` 和 `amafloat-serve`。

| `--offload-mode` | 由谁计算被卸载的层 | 主机内存 | 输出 |
| :--- | :--- | :--- | :--- |
| `pcie`（默认） | GPU，经由 PCIe 读取权重 | 配合 `--hz` 时为压缩形式 | 与模型在显存中时逐位一致 |
| `cpu` | CPU，使用 BF16 权重 | 完整的 BF16 大小 | 权重相同，求和顺序不同 |
| `cpu-hz` | CPU，使用霍夫曼编码的权重 | 约为 BF16 的 70 % | 权重相同，求和顺序不同 |

在 RTX 3050 Laptop（PCIe 4.0 x8）、i5-11400H 和双通道 DDR4-3200 上测量：

| 模型 | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`，28 层全部卸载 | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16，`--ctx 4096`，由 `--offload` 选择层 | 未测量 | 20.0 tok/s | 32.6 tok/s | 未测量 |

**数据解读**

- 🔌 **速度取决于每个 token 读取的字节数。** `pcie` 受限于 PCIe 链路，`cpu` 受限于内存带宽。
- 🐢 **`cpu-hz` 适用面很窄。** 它占用的内存与 `pcie --hz` 相同，而在这里更慢，因此只有 PCIe 链路慢而 CPU 快时才值得一试。
- 🧹 使用 `cpu` 和 `cpu-hz` 时，请关闭其他占用 CPU 的程序。

**须知**

- 📥 批量提示始终在 GPU 上运行。每个被卸载的矩阵在每个块中复制到显存一次。
- 🎯 提示块的长度取决于权重格式和空闲显存，可能改变 logits 的最后几位。做逐位比较时，请在两次运行中把 `AMAF_PREFILL_T` 设为相同的值。
- ⚡ `--spec`、`--mtp`、`--dflash` 和 `--parallel` 需要 `pcie`。它们读取一次被卸载的权重即可用于多个 token。
- 💾 如果卸载的层会使空闲主机内存不足 1 GiB，加载会报错停止（Linux）。
- 🧱 不能与 `--gpus`、`--variant`、8 位权重、SenseNova-Loop 或 Dory 2.0 同用。Qwen4 MoE 改为卸载专家（`--expert-vram`、`--expert-cache`）。

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ 权重显存减半：`--bit-split`

`--bit-split` 把每个 BF16 权重切成两部分。符号、指数和尾数的高 3 位留在显存中，与 `--hz` 一样进行熵编码。其余 4 位移到页锁定的主机内存。

> [!IMPORTANT]
> 这是一种节省显存的模式，而不是更高的压缩率。这些位离开了 GPU，但没有消失：显存与主机内存合计，与 `--hz` 单独在显存中保存的量差不多。如果模型用 `--hz` 放得下，就用 `--hz`：它更快。

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**工作原理**

1. 仅凭显存中的权重就构成一个截断模型。它起草后续 token（默认 11 个）。
2. 随后 GPU 让精确模型一次性处理全部草稿。它以最多 64 MiB BF16 的块（若某个矩阵更大则更多）从主机内存复制低位，与显存中的位拼合，用完即丢弃该块。
3. 草稿 token 会一直保留到精确模型首次不同意的位置，那个 token 则换成精确模型的选择。

每个 token 都来自精确权重，因此贪心输出就是正常 BF16 运行的输出。草稿猜错只损失时间。

| 选项 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | 关闭；不带值时为 `3` | 留在显存中的内容：尾数的高 `3` 位或 `4` 位（`4` 占 BF16 大小的一半以上，在这里也更慢），或[网格](#smaller-still---bit-split-grid)：`grid`、`grid-small` |
| `--split-draft N` | `11` | 每次检查起草的 token 数：3、7、11、… 31（仅 `amafloat-run`） |

在 RTX 3050 Laptop 4 GB（PCIe 4.0 x8）和 i5-11400H 上测量。3 个提示的平均值，各运行交错进行。峰值显存指整个 GPU：权重、KV 缓存、缓冲区和 CUDA 上下文。

**Qwen3-0.6B**，160 个 token，BF16 权重 1136.8 MiB：

| 模式 | 显存中的权重 | 峰值显存 | 解码 | 权重与求和均精确 |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | 是 |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | 是 |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **是** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | 是 |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | 是 |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | 否，求和顺序不同 |

**Gemma 4 E2B**，96 个 token，`--ctx 1024`，BF16 权重 4384 MiB（4 GB 放不下）：

| 模式 | 显存中的权重 | 峰值显存 | 解码 | 权重与求和均精确 |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | 是 |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **是** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | 是 |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | 否，求和顺序不同 |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | 是 |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | 否，求和顺序不同 |

**数据解读**

- 🚀 **相比 `--offload` 为 ×2.2。** 峰值显存相同时，`--bit-split` 解码 Qwen3-0.6B 的速度是经由 PCIe 的 `--offload` 的 2.2 倍，因为一次总线往返最多服务 12 个 token。
- 🎯 **速度随草稿接受率变化**，因此取决于文本：三个 Qwen3 提示为 77–89 % 和 74–89 tok/s，Gemma 4 为 80–97 % 和 23–25 tok/s。
- ⚖️ ***实话实说：*** 如果只需移动两三层就能放下，`--offload-mode cpu` 可能更快。
- 💾 **主机内存：** 每个权重半个字节，运行期间始终页锁定：Qwen3-0.6B 为 284 MiB，Gemma 4 E2B 为 1.1 GiB。整个进程在解码时占用约 0.6–0.9 GiB 和 1.5–1.6 GiB 内存，加载时最高 1.2 GiB 和 3.1 GiB。如果空闲内存会不足 1 GiB，则报错停止（Linux）。
- 🧮 **检查缓冲区：** Qwen3-0.6B 占 103 MiB 显存，Gemma 4 E2B 占 122 MiB，在权重之外另计，已包含在峰值中。它们随最大矩阵增长：以 Qwen2.5-7B 的矩阵为例是 397 MiB。
- 📄 **Gemma 4：** 逐层嵌入（E2B 中为 4.4 GiB）留在 `.safetensors` 文件中，每个 token 读取一行，因此不接受 `.amaf` 权重，磁盘慢也会拖慢解码。
- 🎲 **API 服务器：** `amafloat serve ./models/my-model --bit-split` 支持采样、惩罚项、结构化输出、工具调用、logprobs 和对话缓存。相同种子下的回答与 BF16 服务器相同。草稿使用请求采样器及其随机数的副本来选择 token，因此大多数猜测仍然命中：Qwen3-0.6B 贪心为 80 tok/s，温度 0.6 时为 59–69 tok/s，1.0 时为 45 tok/s（BF16：116–123）。
- ⏱️ token 以最多 12 个一批的方式到达，处理提示的时间约为 BF16 的 1.4 倍。
- 🧱 **适用范围：** 单 GPU 的 CUDA 巨型内核、稠密模型，服务器中也可配合 `--parallel`。其他组合都会报错停止：`--hz`、`--kvz`、`--offload`、`--gpus`、`--variant`、`--spec`、`--mtp`、`--dflash`、`--profile`，以及 Qwen4 MoE（在那里 `--expert-cache` 经由 PCIe 读取的数据更少）。

<a id="smaller-still---bit-split-grid"></a>

### 🔬 更小：`--bit-split grid`

`--bit-split grid` 在显存中保留**约 34 % 的 BF16 大小**，而不是 44 %；`grid-small` 为 30–31 %。两者解码都比 `--bit-split 3` 慢，主机内存也占得更多，因此请在默认模式放不下时使用。

- **在显存中：** 每个权重向下取整到一个网格，每行一个步长，为接近该行 RMS 的 0.12（`grid`）或 0.18（`grid-small`）的 二的幂。网格位置的高位用霍夫曼编码，最低 2 位原样存储。
- **在主机内存中：** 网格略去的部分。大权重只需几位，接近零的权重最多 10 位，平均每个权重 5.7（`grid`）或 6.1（`grid-small`）位。两部分合起来可还原所有 BF16 位模式，包括零、次正规数、Inf 和 NaN。
- **检查方式不变：** GPU 逐块还原精确的 BF16 权重，由它们决定每个 token。

> [!IMPORTANT]
> 这并没有压缩得更好，只是把更多的位移到主机内存。显存与内存合计约为 BF16 大小的 70 %，略多于 `--hz` 单独在显存中保存的量。

在同一台笔记本上测量，所有模式交错运行，3 个提示的平均值。主机内存在整个运行期间页锁定。

**Qwen3-0.6B**，160 个 token：

| 模式 | 显存中的权重 | 峰值显存 | 主机内存 | 解码 | 草稿接受率 | 加载 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**，96 个 token，`--ctx 1024`：

| 模式 | 显存中的权重 | 峰值显存 | 主机内存 | 解码 | 草稿接受率 | 加载 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**，96 个 token，`--ctx 1024`，BF16 权重 8859 MiB，是显卡显存的两倍多：

| 模式 | 显存中的权重 | 峰值显存 | 主机内存 | 解码 | 草稿接受率 | 加载 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | 放不下 | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**数据解读**

- 💾 与 `--bit-split 3` 相比，`grid` 在 Qwen3-0.6B 上节省 96 MiB 峰值显存，在 Gemma 4 E2B 上节省 416 MiB，代价是 15–18 % 的速度。
- 💎 **4 GB 显卡上的 8.7 GiB BF16 权重。** Gemma 4 E4B 使用 `grid` 以 10.0–11.1 tok/s 解码。`grid-small` 节省 224 MiB 峰值显存，但草稿错得更多：8.4–11.3 tok/s。两者在三个提示上给出相同的文本；由于放不下，没有 BF16 运行可供比较。
- 🚀 与经由 PCIe 的 `--offload` 相比，它快一倍以上，显存还更少。
- 📏 Gemma 4 的权重大小包含其小型的逐层矩阵，而上面较早表格中的 `--hz` 和 `--offload` 行没有计入（使用 `--hz` 时为 58 MiB）。
- ⏱️ **时间花在哪里：** Qwen3-0.6B 的一次检查经由 PCIe 复制的数据比 `--bit-split 3` 多 40 %，还原权重的时间则是两倍：29 ms 而不是 14 ms，约合每秒 40 GB 的 BF16。Gemma 4 E2B 上是 99 ms 而不是 58 ms。
- 📈 **加载时的内存：** 进程峰值为 Qwen3-0.6B 1.2 GiB、Gemma 4 E2B 3.2 GiB、Gemma 4 E4B 5.6 GiB（`grid`），不含映射的模型文件。
- 🧮 **检查缓冲区：** Qwen3-0.6B 占 117 MiB 显存，Gemma 4 E2B 占 136 MiB，Gemma 4 E4B 占 187 MiB，已包含在峰值中。

<a id="kv-rings"></a>

### 🛟 更长的上下文：KV 环

使用滑动窗口注意力的层只读取最后若干 token（Gemma 4 E4B 为 512 个）。在 CUDA 上，它们的 KV 缓存是一个环：只容纳窗口和一个提示块，与 `--ctx` 无关。对于带窗口的 Gemma 4、Muse Glimmer、LFM3 和 Mistral 模型，它默认启用，适用于任何权重格式。

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | KV 缓存，完整 | KV 缓存，环 | 使用环时的峰值显存 |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB，放不下 | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB，放不下 | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB，放不下 | **618.5 MiB** | 3631 MiB (`grid-small`) |

**数据解读**

- 🎯 **输出相同。** 在提示块长度（`AMAF_PREFILL_T`）相同时，token 和 logits 与完整缓存逐位一致，已在越过环末尾的 E4B 以及全部四个系列的合成模型上验证。
- 🚀 **速度相同：** Gemma 4 E2B `--hz` 使用环时以 37.1 tok/s 解码，不使用时为 37.0。
- 🐢 **显存几乎占满时，长提示会很慢。** 提示块随空闲显存缩小，而 `--bit-split` 每个块都要复制一次权重：使用 `grid` 的 E4B 在 `--ctx 4096`、块最多为 64 时以 124 tok/s 读取提示，块为 16 时为 33 tok/s。20480 和 36864 两行是用短提示运行的：它们说明上下文放得下，而不是填满它的速度。
- 🗜️ **`--kvz` 会关闭环。** 它以压缩形式保存整个上下文；对这些模型来说，当上下文远长于窗口时，它比环占用更多显存。
- 🔧 `AMAF_KV_RING=0` 恢复完整缓存。使用 `--gpus`、Vulkan 或 Metal 时不使用环。

<a id="bit-split-recurrent"></a>

### 🔁 循环状态模型与循环层模型

`--bit-split` 也能运行 LFM3、Qwen3.5、Nanbeige、SenseNova-Loop 和 Dory 2.0。草稿会改变 LFM3、Qwen3.5、SenseNova-Loop 和 Dory 2.0 的循环状态，因此 AmaFloat 保留起草前的副本，在检查得出结论后只重放被接受的 token。循环层模型在每一遍中读取同一矩阵，而检查每次都要经由 PCIe 复制它的低位。

3 个提示的平均值，160 个 token，`--ctx 1024`。**RTX 3050 Laptop 4 GB：**

| 模型 | 模式 | 显存中的权重 | 峰值显存 | 主机内存 | 解码 | 草稿接受率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LFM3-1.7B** | BF16 | 3296.7 MiB | 3527 MiB | – | 46.9 tok/s | – |
| | `--hz` | 2250.0 MiB | 2631 MiB | – | 57.6 tok/s | – |
| | **`--bit-split 3`** | **1425.8 MiB (43 %)** | **1769 MiB** | **824 MiB** | **31.9 tok/s** | 81 % |
| | `--bit-split grid` | 1163.7 MiB (35 %) | 1515 MiB | 1097 MiB | 28.3 tok/s | 86 % |
| **Qwen3.5-0.8B** | BF16 | 1434.1 MiB | 1735 MiB | – | 99.8 tok/s | – |
| | `--hz` | 988.6 MiB | 1351 MiB | – | 117.4 tok/s | – |
| | **`--bit-split 3`** | **630.0 MiB (44 %)** | **1063 MiB** | **359 MiB** | **68.2 tok/s** | 82 % |
| | `--bit-split grid` | 499.5 MiB (35 %) | 935 MiB | 492 MiB | 52.8 tok/s | 73 % |

**Tesla T4 16 GB** (Colab):

| 模型 | 模式 | 显存中的权重 | 峰值显存 | 主机内存 | 解码 | 草稿接受率 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Dory 2.0 4B** | BF16 | 7665.8 MiB | 8053 MiB | – | 14.1 tok/s | – |
| | `--hz` | 5267.4 MiB | 5909 MiB | – | 10.7 tok/s | – |
| | **`--bit-split 3`** | **3350.9 MiB (44 %)** | **3993 MiB** | **1916 MiB** | **6.9 tok/s** | 80 % |
| | `--bit-split grid` | 2665.1 MiB (35 %) | 3321 MiB | 2631 MiB | 6.2 tok/s | 77 % |
| **Nanbeige4.3-3B** | BF16 | 7953.0 MiB | 8405 MiB | – | 18.6 tok/s | – |
| | `--hz` | 5435.6 MiB | 6133 MiB | – | 13.6 tok/s | – |
| | **`--bit-split 3`** | **3447.4 MiB (43 %)** | **4091 MiB** | **1988 MiB** | **7.1 tok/s** | 65 % |
| | `--bit-split grid` | 2619.5 MiB (33 %) | 3293 MiB | 2828 MiB | 6.9 tok/s | 60 % |
| **SenseNova-Loop 9B** | `--hz` | 11549.3 MiB | 12757 MiB | – | 9.1 tok/s | – |
| | **`--bit-split 3`** | **7280.3 MiB (43 %)** | **8575 MiB** | **4269 MiB** | **5.5 tok/s** | 88 % |
| | `--bit-split grid` | 5763.1 MiB (34 %) | 7107 MiB | 5942 MiB | 4.2 tok/s | 86 % |

**数据解读**

- 🎯 **逐位一致：** 在每个模型和两种模式下，第一个提示的 96 个贪心 token 及其全部 logits 都与 BF16 运行相同。SenseNova-Loop 与 `--hz` 对比，因为它的 BF16 权重在 T4 上放不下。
- 💾 **换来的是显存，付出的是速度。** 解码速度为 BF16 的 37–68 %。大部分时间用于起草，而不是 PCIe：RTX 3050 上 LFM3-1.7B 占一轮的 57 %，T4 上 Dory 2.0 和 Nanbeige 约占 65 %。
- 🧮 **检查缓冲区**连同状态副本，在 3050 的模型上占 106–151 MiB，在 Dory 2.0 和 Nanbeige 上占 198–225 MiB，在 SenseNova-Loop 上占 424–466 MiB。它们已包含在峰值中。

<a id="several-gpus"></a>

## 🔗 把模型拆分到多个 CUDA GPU：`--gpus`

`--gpus` 在多块 NVIDIA 显卡上运行同一个模型，用于任何单卡都放不下的模型。

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

同样的参数适用于 `serve`、`amafloat-run` 和 `amafloat-serve`。按执行顺序列出至少两个不同的 CUDA 序号，序号相对于 `CUDA_VISIBLE_DEVICES`。默认情况下，引擎把连续的层平均分配。对于容量不等的显卡，请为每个 GPU 给出一个正的层数，总和等于模型层数。第一个 GPU 保存嵌入层以及任何共享的输出权重。未共享的输出头位于最后一个 GPU，除非 MTP 需要它在第一个 GPU 上。每块卡还需要为自己的缓存和临时空间留出余量。

各阶段对每个 token 依次执行。这会增加可容纳的模型大小，也可能增加传输延迟。使用 `AMAF_GPU_HOST_COPY=1` 可让传输经过主机内存。要与单 GPU 逐位比较，请在两次运行中都设置 `AMAF_PREFILL=0`，并使用相同型号的 GPU。轨迹对比见 [Kaggle notebook](../../../notebooks/amafloat_kaggle.ipynb)。

CUDA 流水线支持 BF16 和 `--hz` 权重以及可选的 `--kvz`，适用于类 Llama 模型、Qwen3.5、SenseNova-Loop、LFM3、Muse Glimmer、Gemma 4 和 Qwen4 MoE。

- 💎 **Gemma 4：** 共享的 KV 行会按需跨越 GPU 边界。使用 `--kvz` 时，自动拆分会把共享层及其 KV 来源留在最后一个 GPU 上。手动拆分也必须如此。
- 🔁 **循环层模型**，例如 Nanbeige 和 SenseNova-Loop：在 `--gpu-layers` 中每个物理层只计一次。每一遍复用权重，并有自己的 KV 状态。Dory 2.0 只能在一个 GPU 上运行。
- 🧩 **Qwen4 MoE：** `--expert-vram` 和 `--reserve` 按每个 GPU 生效。每个阶段管理自己的专家和缓存。

**推测解码。** 在引擎程序中使用 `--spec` 即可启用提示查找式推测解码。例如：

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

带 MTP 权重的 Qwen3.5 和 SenseNova-Loop 模型可以使用 `--mtp`。兼容的 pre-norm 类 Llama 模型，以及 Muse Glimmer 和 Qwen4（单 GPU），可以使用 `--dflash /path/to/draft`（CUDA 或 `--backend vulkan`；不支持 Metal）。两种起草方式都使用第一个 GPU，并要求关闭 `--kvz`。Gemma 4 有自己的草稿模型：`--assistant /path/to/gemma-4-E2B-it-assistant`（CUDA，单 GPU；BF16 或 `--hz`）。循环层模型和 MTP 在多 GPU 上逐 token 处理提示。

多 GPU 执行不支持 8 位权重、逐算子性能分析和 `--no-mega`。

<details>
<summary><b>贡献者测试</b></summary>

要在 CUDA 源码树中检查推测验证与回滚，请运行合成的 Gemma 4 和循环层模型测试。可用时它们使用 CUDA 设备 0 和 1。只有一个 GPU 时，两个阶段都在同一设备上运行，因此请查看打印出的序号。

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

对于 Qwen4 MoE，把 `AMAF_TEST_MODEL` 设为一个小型 BF16 检查点的绝对路径，并在 `AMAF_PREFILL=0` 下运行 `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture`。参考模型在卸载专家后必须能放进一个 GPU。

</details>

---

# 🗜️ 第 3 部分 · 处理文件

<a id="codec-commands"></a>

## 📦 编解码命令

这些命令直接处理本地文件，不需要 GPU。`compress`、`decompress`、`check` 和 `info` 也接受分片目录。

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> 在 `verify` 通过之前，请保留原文件。

`verify` 与原文件比较。`check` 解码文件并检查已有的张量校验和。CPU GEMV 对比请使用 `amafloat bench model.safetensors`。

如果某个模型只是另一个模型的小幅修改，`--base` 只存储差异（仅限单文件；解码时需要基础模型）：

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 模式扫描

`amafloat scan` 在 `.gguf`、`.safetensors` 和 `.amaf` 模型中寻找无损编码可以利用的结构，并以字节统计净显存节省。它从不修改模型。

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only` 对权重进行编码、解码并统计节省量，不做统计搜索。普通的 `scan` 除此之外还会寻找可能支持未来编解码器的模式。

显存基准遵循模型旁 `config.json` 中实际生效的 `tie_word_embeddings` 设置，默认值与引擎相同。没有该元数据时，每个存储的张量单独计算。嵌入和输出头字节相同是另一项磁盘去重机会；仅凭相等并不意味着共享显存。JSON 报告在 `detectorConfig.allocationPolicy` 中记录这一假设。

| 状态 | 含义 |
| :--- | :--- |
| `encoded` | 每个张量都已在 CPU 上编码并逐位解码 |
| `measured` | 使用 `--gpu` 时：还在 GPU 上解码并比较，且驱动的空闲内存计数器在最多 1 GiB 的样本上显示至少达到计算节省量的 90 % |
| `potential` | 有估计节省量但尚无编解码器的结构：单独列出，从不计入显存总计 |
| `disk` | 只节省文件大小，例如相同的嵌入和 `lm_head` 字节只存一次；运行时是否共享另行判断 |

> [!NOTE]
> 这是一个研究工具：目前还没有运行时在推理中使用这些编解码器，而更小的表示可能需要更长的解码时间。

### 🧩 计入显存总计的编解码器

| 编解码器 | 作用 |
| :--- | :--- |
| `shared_dict` | 供各层中相同角色的 F32 张量共用的字典 |
| `block_huffman` | 由同类型张量共享的霍夫曼表 |
| `block_rans` | 范围非对称数字系统（rANS），每组权重一个上下文 |
| `lo_given_hi` | `.amaf` BF16 张量中每个原始低字节的高五位，所用的表由高字节选择 |

### 🔭 作为潜力报告的模式

| 模式 | 寻找什么 |
| :--- | :--- |
| `row_formula` | 可由其他行或列的简短加权和表示的行或列，例如一个 GQA 组的两个查询头中的同一维度。在未参与公式拟合的位置上测量，并扣除系数。正因如此，扫描 0.6B 模型约需三分钟 |
| `head_pair` | 直接检查同样的结构：在分组查询注意力中，头 `2i` 和 `2i+1` 具有相似的 `q_proj` 行和 `o_proj` 列，因此每行只需存一个比例，无需索引 |
| `prev_layer` | 由低一层的同名张量预测每个张量（`a · previous + b`），只计算比用均值预测多节省的部分：LayerNorm 权重彼此跟随 |
| `neuron_link` | 逐神经元匹配的 MLP 矩阵（`gate_proj` 和 `up_proj` 的第 `i` 行，`down_proj` 的第 `i` 列），每个向量由在它之前解码的向量预测 |

对于浮点张量（safetensors 和 GGUF）、量化的 GGUF 张量以及 `.amaf` 张量中存储的各部分，扫描还会运行 AmaBits 的检测器，并比较张量之间的关系（重复、相关的成对张量、相似的行带）。ID 和字节数与 AmaBits 的深度扫描一致。`row_formula` 并非来自 AmaBits。

<details>
<summary><b>技术细节：编解码器以及数字包含的内容</b></summary>

- **`block_huffman`** 针对每个字段，把不同大小的限长霍夫曼表与定宽存储进行比较。Q2_K 把超级块的最小值与其比例分开编码。Q4_K 和 Q5_K 利用由各组比例和最小值推出的零点，对相邻的成对值编码。Q3_K 的子比例和 Q6_K 的权重由拆开的位平面重新组合后成对编码。对于未打包的 BF16 和 F16，高字节的四位为低字节选择编码表。
- **TQ1_0 上的 `block_huffman`：** 对于零的个数固定的规范块，它对全部 256 个三进制位中零的位置统一编号。有 84 个零时，两个块使用 803 位（含符号），另加比例。每条流以独立编码的 FP16 比例重新开始，后续比例则存为位模式之差。
- **`block_rans`：** 对于 Q4_0、Q5_0、Q8_0、Q4_K 和 Q5_K，它记录每个 32 权重组中第一个极值码的位置，没有极值码的组有专门的情形。该位置之前和之后使用不同的分布。Q6_K 使用其子块比例。对于 BF16、F16、I8 和 FP8，编码器按平均幅值对每组 256 个值分类，并把类别存入流中。
- **每种类型一个结果。** 两种块编解码器都适用时，扫描器会验证两者，只计入较小的一个。GPU 解码为每种类型选定的编解码器。
- **全部计入。** JSON 指标 `huffmanBytes` 和 `ransBytes` 包含表、偏移、对齐和填充。流长度对 Q2_K 和 Q3_K 为 16 个块，对 Q4_K 至 Q6_K 为 32，对其他支持的量化为 128，对标量为 2048 个值。块最大 32 MiB。所有块类型共用一个最大 8 MiB 的解码窗口，已计入 `summary.vramNetBytes` 和 `summary.vramNetPct`。GPU 样本把存储缓冲区与窗口分开测量。
- **不重复计算。** 只包含 BF16 或 FP16 值的 F32 张量不计入 `shared_dict`：AmaFloat 已把它们存为 16 位权重。相同的张量由 `compress` 只存一次。其他 dtype 会被跳过。

</details>

---

# 🛠️ 第 4 部分 · 构建与排错

<a id="source-builds"></a>

## 🔨 源码构建

### 🌋 Vulkan

安装 Rust 和 `glslc`，然后在仓库根目录运行以下命令。

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ CUDA 巨型内核

安装 CUDA 工具包以及支持其版本的驱动。见 [CUDA 构建说明](serving.md#2-build)，其中包括 Windows 设置和面向 [GTX 10xx / P100](older-gpus.md) 的单独构建。用默认 feature 构建 CLI 和引擎。

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

单独的 [mistral.rs 集成](README.md#mistralrs)使用自己的可执行文件。在集成工作区 `mistral.rs-amafloat` 中，启用 CUDA、不启用 Flash Attention 进行构建。

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 故障排除

| 现象 | 解决办法 |
| :--- | :--- |
| **No matching distribution** | 检查操作系统和 CPU 架构。在 Linux 上，`ldd --version` 会显示 glibc 版本。其他环境请[从源码构建](#source-builds) |
| **GPU check failed** | 运行 `amafloat doctor` 并检查 Vulkan 驱动。即使在 NVIDIA GPU 上，PyPI wheel 也使用 Vulkan。`--backend` 只能选择已编译进所安装引擎的后端 |
| **内存不足** | 试试 `amafloat run owner/model --ctx 1024`，或换更小的模型。如果是 CUDA 构建，见[第 2 部分](#fit-a-bigger-model) |
| **上下文已满** | 使用 `/clear`，或在内存允许时增大 `--ctx`。该参数同样适用于 `serve` 和 `benchmark` |
| **缺少可执行文件** | 把三个可执行文件放在一起。如果用 pip 安装，请激活安装该包的环境 |

其他问题？请[提交 issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) 并附上完整输出。

---

⬅️ [概览](README.md) · [🌐 所有语言](../README.md) · [服务器](serving.md) ➡️
