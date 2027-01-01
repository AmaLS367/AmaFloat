🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · **简体中文** · [日本語](../ja/serving.md) · [한국어](../ko/serving.md) · [Español](../es/serving.md) · [Português (Brasil)](../pt-BR/serving.md) · [Français](../fr/serving.md) · [Deutsch](../de/serving.md) · [Italiano](../it/serving.md) · [Türkçe](../tr/serving.md)

[概览](README.md) · [命令行](cli.md) · **服务器** · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../serving.md)不一致，以原文为准。

---

# 🛰️ 通过 OpenAI、Ollama 和 Anthropic API 提供 AmaFloat 模型

`amafloat-serve` 在 AmaFloat 引擎（CUDA 巨型内核、Vulkan 或 Metal）上运行模型，并同时以三种 API 通过 HTTP 提供服务：OpenAI（`/v1/chat/completions`）、Ollama（`/api/chat`）和 Anthropic（`/v1/messages`）。会说其中任一种 API 的客户端都能使用：Unsloth Studio、Open WebUI、Python 包 `openai`、`ollama` 和 `anthropic`、`curl` 等。

> [!NOTE]
> 权重在显存中保持无损压缩（`--hz`）。输出与 BF16 逐位相同，而内存只占约 2/3。

- 📋 [1. 要求](#1-requirements)
- 🔨 [2. 构建](#2-build)
- 📥 [3. 获取模型](#3-get-a-model)
- 🚀 [4. 启动服务器](#4-start-the-server)
- ✅ [5. 检查是否正常工作](#5-check-that-it-works)
- 🦥 [6. 连接 Unsloth Studio](#6-connect-unsloth-studio)
- 🔌 [7. 其他客户端](#7-other-clients)
- 🌐 [8. 从另一台机器访问](#8-access-from-another-machine)
- 📖 [9. API 参考](#9-api-reference)
- ⚠️ [10. 限制](#10-limitations)
- 🛠️ [11. 故障排除](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. 要求

**最快的方式（不需要 CUDA 工具包或 Rust）：** 安装 PyPI 包（`pip install amafloat`）或从 [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) 下载 ZIP（Windows x64 和 Linux x86-64 glibc 2.39+，AMD / Intel / NVIDIA 上的 Vulkan 1.2 驱动，以及 `curl`），然后运行 `amafloat serve owner/model` — 见 [CLI 指南](cli.md)。

**从源码构建**（CUDA 巨型内核、`--mtp` 或 macOS 上的 Metal 需要）：

- **CUDA (NVIDIA)：** Turing 或更新（`sm_75+`：T4、RTX 20xx–50xx、A10、A100、L4、H100 等），CUDA 工具包（12.x 或 13.x）及匹配的驱动（`nvidia-smi`），Linux 或 Windows。GTX 10xx 和 P100 见[旧款 NVIDIA GPU](older-gpus.md)。
- **Vulkan (AMD / Intel / NVIDIA)：** Vulkan 1.2 驱动和 `glslc`（shaderc / Vulkan SDK）。
- **Metal (Apple Silicon)：** 支持 Metal 3 的 macOS、`glslc` 和 `spirv-cross`（`brew install shaderc spirv-cross`；尚未在 Apple 硬件上运行过）。
- **仅 CPU / Mock：** 不需要 GPU 工具包（`--no-default-features`）。
- **Rust：** 用 [rustup](https://rustup.rs) 安装。

<a id="2-build"></a>

## 🔨 2. 构建

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

这会在 `target/release/` 中生成三个可执行文件：

| 可执行文件 | 用途 |
| :--- | :--- |
| `amafloat` | 聊天、下载模型、启动服务器、把 `.safetensors` 压缩为 `.amaf`（[指南](cli.md)） |
| `amafloat-run` | 从命令行运行单条提示（速度、显存、困惑度） |
| `amafloat-serve` | 服务器（OpenAI、Ollama 和 Anthropic API） |

CUDA 工具包会从 `CUDA_ROOT`、`CUDA_PATH`、`CUDA_HOME`、`PATH` 或标准路径自动检测（`.cargo/config.toml` 只设置 `CUDA_COMPUTE_CAP` 和 `CUDARC_CUDA_VERSION`）。在使用 CUDA 13+ 的 Windows 上，请在 Visual Studio x64 Native Tools 命令行（`vcvars64.bat`）中构建，并设置 `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"`（`candle-kernels` 需要）；如果不通过 `cargo run` 而直接运行编译出的 `.exe`，还要把 `<CUDA>\bin\x64` 加入 `PATH`。

**GTX 10xx 或 P100？** 它们需要用 CUDA 12 单独构建：见[旧款 NVIDIA GPU](older-gpus.md)。

首次构建需要一些时间，主要是编译 candle 的 CUDA 内核。在 2 核机器上约需 25 分钟。

<a id="3-get-a-model"></a>

## 📥 3. 获取模型

**方案 A：现成的模型。** Hugging Face 上的 [AmaFloat 合集](https://hf.co/collections/AmaLS367/amafloat)提供已压缩为 `.amaf` 的模型，并附带配置和分词器：

```bash
pip install -U "huggingface_hub[hf_xet]"
hf download AmaLS367/Qwen3.5-0.8B-AmaFloat --local-dir models/Qwen3.5-0.8B-AmaFloat
```

- `AmaLS367/SmolLM2-360M-Instruct-AmaFloat`
- `AmaLS367/Qwen2.5-0.5B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-0.6B-AmaFloat`
- `AmaLS367/Qwen3.5-0.8B-AmaFloat`
- `AmaLS367/LFM3-1.7B-AmaFloat`
- `AmaLS367/gemma-4-E2B-it-AmaFloat`
- `AmaLS367/Nanbeige4.3-3B-AmaFloat`
- `AmaLS367/Phi-4-mini-instruct-AmaFloat`
- `AmaLS367/Phi-3.5-mini-instruct-AmaFloat`
- `AmaLS367/Qwen2.5-7B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-8B-AmaFloat`
- `AmaLS367/Qwen3.5-9B-AmaFloat`
- `AmaLS367/SenseNova-Loop-9B-AmaFloat`（需要 AmaFloat 0.3.0）
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat`（需要从源码以 CUDA 构建的 AmaFloat 0.3.0）
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat`（约 38 GB 显存）
- `AmaLS367/Qwen4-35B-A3B-AmaFloat`（MoE，76 GB：显存放不下的专家在主机内存中运行）

使用 `--hz` 时，权重约占其 BF16 大小的 2/3，大致每十亿参数 1.35 GB 显存。请再为 KV 缓存和缓冲区留出约 1 GB。Qwen4-35B-A3B 是例外：所有专家都在主机内存时，它占用 4129 MiB 显存加上 CUDA 上下文，放不下的专家保存在主机内存中（最多 44920 MiB，见 [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)）。

**方案 B：自己压缩模型。** 下载原始 BF16 模型，然后压缩权重：

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

目录会压缩成由 `.amaf` 分片组成的目录，每个 `.safetensors` 文件对应一个。请保留原目录：服务器从中读取 `config.json`、`tokenizer.json` 和聊天模板。

**支持的架构：** Qwen3.5、SenseNova-Loop、Qwen4 MoE、Dory 2.0（仅 CUDA）、Muse Glimmer 1.5，以及类 Llama 模型（Llama、Mistral、Qwen2/2.5、Qwen3、K2 Horizon、Phi-3 / Phi-3.5 / Phi-4-mini、LFM3、Gemma 4、Nanbeige 4.3）。权重必须是 BF16。

<a id="4-start-the-server"></a>

## 🚀 4. 启动服务器

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

就绪后它会打印：

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

服务器现在位于 `http://127.0.0.1:8080/v1`。每个请求打印一行，包含预填充和解码速度。

<a id="options"></a>

### 选项

| 选项 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `--model <dir>` | 必填 | 包含 `config.json`、`tokenizer.json` 和分词器配置的目录 |
| `--weights <path>...` | 模型的 `*.safetensors` | `.amaf` 文件，或 `.amaf` 分片目录 |
| `--hz` | 关闭 | 让权重在显存中保持压缩（推荐）。不启用时，权重以 BF16 存放在显存中 |
| `--kvz` | 关闭 | 无损压缩的 KV 缓存（KV 显存 `~0.77–0.81×`），适用于类 Llama、LFM3、Qwen3.5、SenseNova-Loop、Gemma 4、Muse Glimmer 和 Qwen4；不支持 Dory 2.0 |
| `--spec` | 关闭 | 用提示词查找草稿做推测解码，适用于贪心和采样请求、结构化输出和 logprobs（CUDA 巨型内核；Vulkan 支持纯 attention 的类 Llama 模型和不带 `--kvz` 的 Qwen4；相同 seed 下输出与不开启时一致） |
| `--mtp` | 关闭 | 仅 Qwen3.5 和 SenseNova-Loop（CUDA 巨型内核，隐含 `--spec`，不能与 `--kvz` 同用）：用 `mtp.*` 头起草 |
| `--dflash <dir>` | 关闭 | DFlash 2 草稿模型（`config.json` + `.amaf` 或 `.safetensors`），用于 Nanbeige 4.3 等类 Llama 目标模型，以及单 GPU 上的 Muse Glimmer / Qwen4（CUDA 巨型内核或 Vulkan，隐含 `--spec`，不能与 `--kvz` / `--mtp` 同用） |
| `--assistant <dir>` | 关闭 | 用 Google 的 Gemma 4 助手模型（`google/gemma-4-E2B-it-assistant` / `-E4B-`）作为对应 Gemma 4 的草稿模型（单 GPU 上的 CUDA 巨型内核，隐含 `--spec`，不可与 `--kvz` / `--bit-split` / `--parallel` 同用） |
| `--backend <api>` | `cuda`（若已构建），否则 `metal` / `vulkan` | GPU 后端：`cuda`、`vulkan`、`metal` 或 [`opengl`](older-gpus.md#opengl)（Linux，非常老的 GPU） |
| `--device <n>` | 第一个独立 GPU | Vulkan 设备索引（按 `gpu-bench list` 的顺序，或用 `AMAF_VK_DEVICE`） |
| `--engine <name>` | `fast` | `fast`、`candle`（配合 `--cpu` 的 CPU 参考实现）或 `mock`（[无 GPU 的客户端测试](#mock-engine)） |
| `--ctx <n>` | 4096 | 类 Llama 和 Qwen4 模型的上下文长度（KV 缓存）。Qwen3.5 始终为 8192 |
| `--host <addr>` | `127.0.0.1` | 监听地址；`0.0.0.0` 表示所有接口 |
| `--port <n>` | `8080` | 端口 |
| `--alias <name>` | 目录名 | `/v1/models` 报告的模型 ID |
| `--api-key <key>` | 无 | 要求 `Authorization: Bearer <key>`（或 `x-api-key: <key>`）。重复该选项或用逗号分隔可接受多个密钥；也可使用 `AMAFLOAT_API_KEY` |
| `--cors-origin <url>` | 任意来源 | CORS 允许的浏览器来源，例如 `http://localhost:3000`；多个来源请重复该选项 |
| `--parallel <n>` | 1 | 同时生成的请求数（1–4），见[请求如何处理](#conversation-cache)。每个请求在显存中都有自己的 `--ctx` 个 token 的 KV 缓存 |
| `--max-queue <n>` | 64 | 等待模型的请求超过此数时返回 `503` 和 `Retry-After`（0：不限制） |
| `--rate-limit <n>` | 关闭 | 每个客户端 IP 每分钟的请求数；超出则返回 `429` 和 `Retry-After`。`/health` 和 `/metrics` 不受限制 |
| `--no-access-log` | 关闭 | 不再为每个 HTTP 请求打印一行（客户端、方法、路径、状态、时间） |
| `--config <file>` | 无 | 从 TOML 或 JSON 文件读取选项（[见下文](#config-file)） |
| `--chat-template-kwargs <json>` | `{}` | 聊天模板的默认变量，例如 `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`：思考内容放入 `reasoning_content`；`none`：留在 `content` 中 |
| `--cache-slots <n>` | 8 | 保存在主机内存中的早期对话（[对话缓存](#conversation-cache)）；0 表示关闭 |
| `--cache-ram <MiB>` | 4096 | 供这些对话使用的主机内存 |
| `--cachez` | 关闭 | 把它们无损压缩到约 ⅔ 的内存（[对话缓存](#conversation-cache)） |
| `--gpus <ids>` | 单个 GPU | CUDA：把各层拆分到多个 GPU，例如 `0,1`；`--gpu-layers 10,18` 设置每个 GPU 的层数（[详情](cli.md#several-gpus)） |
| `--variant <name=path>` | 无 | LFM3，CUDA：与模型一起提供其修改副本（[模型变体](#model-variants)） |
| `--offload [N]` | 关闭 | 稠密模型，CUDA：最后 N 层放在主机内存；不带数字时，卸载显存放不下的层（[详情](cli.md#models-larger-than-vram)） |
| `--offload-mode <mode>` | `pcie` | `pcie`：GPU 经由 PCIe 读取；`cpu` / `cpu-hz`：CPU 使用 BF16 / 压缩权重计算 |
| `--bit-split [MODE]` | 关闭 | 稠密模型（不含 Qwen4 MoE），CUDA：约 44 % 的 BF16 权重在显存中（`grid` 为 34 %），其余位在主机内存，回答与 BF16 相同。不能与 `--hz` 或 `--spec` 同用（[详情](cli.md#half-the-vram-for-the-weights---bit-split)） |
| `--expert-vram <MiB>` | 空闲显存 | 仅 Qwen4：供路由专家使用的显存；其余专家留在主机内存 |
| `--expert-cache` | 关闭 | 仅 Qwen4：最常用的专家移入专家显存（24 GB 预算下解码 ×2.6）。在 CUDA 上每个专家只保存一份，位于显存或主机内存；在 Vulkan / Metal 上主机内存保留全部专家 |
| `--reserve <MiB>` | 1024 | 仅 Qwen4：放置专家时要留空的显存 |
| `--kv-host` | 关闭 | 仅 Qwen4：KV 缓存放在主机内存（长上下文） |

<a id="model-variants"></a>

### 模型变体

`--variant NAME=PATH`（可重复）与模型一起提供其修改副本。`PATH` 可以是增量 `.amaf`（`amafloat compress --base`）、普通权重（`.amaf` / `.safetensors`）或存放它们的目录。与基础模型相同的张量在显存中共享。

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

`model` 为 `heretic` 的请求使用那份权重；其他任何名称都使用基础模型。`/v1/models` 和 `/api/tags` 会列出两者。切换需要几十毫秒，每个模型在对话缓存中保留自己的条目。仅支持 CUDA 巨型内核上的 LFM3；不能与 `--parallel`、`--spec`、`--kvz`、`--mtp`、`--dflash` 或 `--gpus` 同用。

<a id="config-file"></a>

### 配置文件

每个选项也可以来自 TOML（或 `.json`）文件：键为选项的长名称，列表表示重复该选项。命令行上的选项优先于文件。

```toml
# serve.toml
model = "models/qwen3.5-0.8B"
weights = ["qwen.amaf"]
hz = true
host = "0.0.0.0"
port = 8080
api_key = ["key-for-studio", "key-for-webui"]
rate_limit = 120
chat_template_kwargs = { enable_thinking = true }
```

```bash
./target/release/amafloat-serve --config serve.toml
./target/release/amafloat-serve --config serve.toml --port 8081   # same, another port
```

### 停止

`Ctrl-C` 或 `SIGTERM`（`systemctl stop`、`docker stop`）会停止接受连接，并让进行中的请求（包括流式请求）完成；再按一次 `Ctrl-C` 立即退出。

### 示例

```bash
# Qwen3 8B with a 16k context
./target/release/amafloat-serve --model models/Qwen3-8B-AmaFloat --weights models/Qwen3-8B-AmaFloat \
    --hz --ctx 16384

# Thinking on by default (Qwen3, Qwen3.5)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat --weights models/Qwen3.5-0.8B-AmaFloat \
    --hz --chat-template-kwargs '{"enable_thinking": true}'

# Qwen4 MoE larger than VRAM: the experts that do not fit stay in host RAM
./target/release/amafloat-serve --model models/Qwen4-35B-A3B-AmaFloat --weights models/Qwen4-35B-A3B-AmaFloat \
    --hz --ctx 32768
```

<a id="5-check-that-it-works"></a>

## ✅ 5. 检查是否正常工作

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

加上 `"stream": true` 可逐 token 接收回答（Server-Sent Events）。

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. 连接 Unsloth Studio

已在 Linux 上用 Unsloth Studio 2026.12.5 测试。

**1. 安装并启动 Studio。** 详情见 [Unsloth 文档](https://unsloth.ai/docs/get-started/install/linux)。

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

如果只用 Studio 与 AmaFloat 聊天，可以跳过好几 GB 的 PyTorch：`curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`。这样 Studio 中就无法训练。

打开 `http://127.0.0.1:8888`，首次启动时创建密码。

**2. 启动 `amafloat-serve`**，步骤见[第 4 节](#4-start-the-server)，端口用 8080（或 Studio 端口以外的任何端口）。

**3. 添加连接。**

1. 在 Studio 中打开 **Settings**（左下角齿轮图标）→ **Connections**。
2. 在 **Add a connection** 下选择 **Custom**。
3. 填写：
   - **Connection name**：`AmaFloat`（任意名称）。
   - **API type**：`OpenAI Chat Completions`（默认）。
   - **Base URL**：`http://127.0.0.1:8080/v1`。
   - **API key**：留空，除非启动服务器时使用了 `--api-key`。
4. 点击 **Load available models**。Studio 会读取 `/v1/models` 并勾选该模型。
5. 点击 **Add connection**。连接显示为 **Connected**。

**4. 聊天。** 关闭 Settings，点击消息框中的模型选择器（**Select model**），打开 **AmaFloat** 标签页并选择模型。Studio 的采样设置（temperature、top-p、top-k、min-p、惩罚项、最大 token 数）会传给服务器。

Studio 的 **Search** 和 **Tools** 按钮使用工具调用，服务器对 Qwen、Gemma 4 和 Muse Glimmer 模型支持该功能（见[工具调用](#tool-calls)）。

<a id="7-other-clients"></a>

## 🔌 7. 其他客户端

任何兼容 OpenAI 的客户端都使用这些设置：

| 设置 | 值 |
| :--- | :--- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | `--api-key` 中的密钥；未使用 `--api-key` 时可填任意文本（会被忽略） |
| 模型 | `/v1/models` 中的 ID（目录名，或 `--alias`） |

**已测试的客户端。** 我们于 2026-12-09 用 Qwen3.5-0.8B 按此处步骤，在 `amafloat-serve` 上检查了下列每个客户端：

| 客户端 | 版本 | 检查内容 |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | 连接测试、模型列表、带历史的聊天、流式输出 |
| Open WebUI | 0.14.0 (Docker) | 带 API key 的连接检查、聊天、流式输出、聊天标题和后续问题 |
| SillyTavern | 1.19.1 | 连接、模型列表、聊天、流式输出 |
| LibreChat | 0.8.9 (Docker) | 自定义端点、模型列表、聊天、聊天标题 |
| Continue | CLI 1.5.47 | 无界面模式下的回答（`cn -p`） |
| `openai` (Python) | 3.66.0 | `models.list`、聊天、流式输出 |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

其他兼容 OpenAI 的客户端用同样的设置应该也能工作，但我们没有测试过。

### Python（`openai` 包）

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Write a haiku about rivers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none", model="qwen3.5-0.8B")
print(llm.invoke("What is the capital of Italy?").content)
for chunk in llm.stream("Count from 1 to 5."):
    print(chunk.content, end="", flush=True)
```

<a id="open-webui"></a>

### Open WebUI

Open WebUI 通常在 Docker 中运行。在容器内，`127.0.0.1` 指容器自身，因此容器需要有办法访问宿主机上的服务器。

**Linux（已测试）：** 让容器使用宿主机网络。这样 `127.0.0.1` 就是宿主机，服务器可以继续只监听 `127.0.0.1`。Open WebUI 自己的端口改为 3000，因为 8080 已被 `amafloat-serve` 占用：

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

打开 `http://127.0.0.1:3000`，然后：

1. 打开 **Settings** → **Connections**（在管理员部分）。
2. 点击 **+**（**Add Connection**）→ **OpenAI-Compatible (Chat Completions)**。
3. 把 **URL** 设为 `http://127.0.0.1:8080/v1`。**Auth** 保持 **Bearer**，并输入 API key（服务器未使用 `--api-key` 时可填任意文本）。
4. 点击 **Verify Connection**。Open WebUI 显示 "Server connection verified"。
5. 点击 **Save**。模型会出现在新聊天的模型选择器中。

**macOS 和 Windows（Docker Desktop）：** 保留 Open WebUI 惯用的 `-p 3000:8080`，URL 使用 `http://host.docker.internal:8080/v1`。在 Linux 上，配合 `--add-host=host.docker.internal:host-gateway` 并让服务器使用 `--host 0.0.0.0` 也可行，除非防火墙拦截了 Docker 网桥。`ufw` 默认就会拦截。此时连接检查会超时，请像上面那样使用 `--network host`。

### SillyTavern

1. 点击插头图标（**API Connections**）。
2. **API**：**Chat Completion**。
3. **Chat Completion Source**：**Custom (OpenAI-compatible)**。
4. **Custom Endpoint (Base URL)**：`http://127.0.0.1:8080/v1`。如果服务器使用 API key，请填入 **Custom API Key**。
5. 点击 **Connect**。状态变为 **Valid**，模型显示在 **Available Models** 下。

SillyTavern 会在对话中间发送系统消息。有些聊天模板（包括 Qwen3.5 的）只接受开头的系统消息。当模板拒绝这些消息时，服务器会把它们移到模板接受的位置并重新渲染提示（见[第 9 节](#9-api-reference)）。

### LibreChat

在 `librechat.yaml` 中添加自定义端点：

```yaml
endpoints:
  custom:
    - name: 'AmaFloat'
      apiKey: 'none'          # or the key from --api-key
      baseURL: 'http://127.0.0.1:8080/v1'
      models:
        default: ['qwen3.5-0.8B']
        fetch: true           # read the model list from /v1/models
      titleConvo: true
      titleModel: 'current_model'
```

重启 LibreChat，然后在模型菜单中选择 **AmaFloat** → 该模型。

LibreChat 的 Docker 方案在容器中运行 API，因此 `127.0.0.1` 有与 Open WebUI 相同的问题。我们在 Linux 上测试时让 `api` 服务使用宿主机网络，并采用以下 `docker-compose.override.yml`：

```yaml
services:
  api:
    network_mode: host
    ports: !reset []
    extra_hosts: !reset []
    environment:
      - MONGO_URI=mongodb://127.0.0.1:27017/LibreChat
      - MEILI_HOST=http://127.0.0.1:7700
    volumes:
      - type: bind
        source: ./librechat.yaml
        target: /app/librechat.yaml
  mongodb:
    ports: ["127.0.0.1:27017:27017"]
  meilisearch:
    ports: ["127.0.0.1:7700:7700"]
```

在 Docker Desktop 上，请改用 `baseURL: 'http://host.docker.internal:8080/v1'`。

### Continue

把模型写入 Continue 的 `config.yaml`（`~/.continue/config.yaml`）：

```yaml
name: amafloat
version: 0.0.1
schema: v1
models:
  - name: AmaFloat
    provider: openai
    model: qwen3.5-0.8B
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    roles: [chat, edit, apply]
```

已用 Continue CLI 测试（`cn -p "..." --config config.yaml`）。VS Code 和 JetBrains 扩展读取同一个 `config.yaml`，但我们没有测试过。在 agent 模式下，如果模型属于[工具调用](#tool-calls)中列出的模型，就可以调用工具。

<a id="8-access-from-another-machine"></a>

## 🌐 8. 从另一台机器访问

默认情况下，服务器只接受来自本机的连接。你有两种选择：

- **SSH 隧道**（推荐）：在客户端机器上运行 `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host`，然后在那里使用 `http://127.0.0.1:8080/v1`。
- **监听网络：** `--host 0.0.0.0 --api-key <secret>`，然后用该密钥访问 `http://<gpu-host>:8080/v1`。服务器使用明文 HTTP。请只在可信网络中使用，或在前面放置 TLS 反向代理。

<a id="9-api-reference"></a>

## 📖 9. API 参考

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/health` | 模型加载完成后返回 `{"status":"ok"}` |
| `GET` | `/v1/models` | 模型及其 `--variant` 副本；`meta.n_ctx` 为上下文长度 |
| `POST` | `/v1/chat/completions` | 聊天；`stream` 启用 SSE |
| `POST` | `/v1/completions` | 原始文本补全；`stream` 启用 SSE |
| `POST` | `/v1/audio/speech` | 文本转语音（当模型是语音模型时，[文档](speech.md)） |
| `POST` | `/apply-template` | 返回 `{"prompt": ...}`：模型将看到的聊天提示 |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Prometheus 计数器：请求、token、时间、队列、缓存 |
| `POST` | `/v1/messages` | Anthropic Messages API（[见下文](#anthropic-api)） |
| `POST` | `/v1/messages/count_tokens` | Anthropic：提示长度 |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | Ollama API（[见下文](#ollama-api)） |

**支持的请求字段（OpenAI）：** `messages`、`prompt`、`max_tokens` / `max_completion_tokens`、`temperature`、`top_p`、`top_k`、`min_p`、`repetition_penalty`、`presence_penalty`、`frequency_penalty`、`seed`、`stop`（字符串或列表）、`stream`、`stream_options.include_usage`、`chat_template_kwargs`、`tools`、`tool_choice`、`response_format`、`n`（最多 16）、`logprobs`、`top_logprobs`（最多 20）、`logit_bias`、`echo`（`/v1/completions`），以及两个非 OpenAI 字段：`json_schema`（schema，与 llama.cpp 相同）和 `grammar`（llguidance 方言的 [Lark 语法](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md)）。其他字段会被忽略。

- **`n`：** 各个候选依次生成，种子为 `seed`、`seed + 1`、……。提示只处理一次。
- **`logprobs`：** 模型自身分布的对数概率（在采样设置、`logit_bias` 和约束之前）。`/v1/completions` 接受旧版 API 的 `logprobs: <k>`。
- **`echo`**（`/v1/completions`）：文本以提示开头。配合 `logprobs` 时，提示的 token 也会得到对数概率（第一个为 `null`），`max_tokens: 0` 则只返回这些：相当于困惑度评分器。此时提示从空缓存开始逐 token 输入，与 `amafloat-run --ppl` 相同，因此两者给出相同的困惑度（Qwen3-0.6B `--hz`，WikiText-2 `wiki.test.raw`，1023 个 token：两种方式均为 `12.5496`）。
- **`logit_bias`：** `{"<token id>": bias}`，加到 logits 上；`-100` 禁用某个 token。`/tokenize` 可给出 ID。

- **采样默认值**来自模型的 `generation_config.json`。`temperature: 0` 为贪心解码。
- **`max_tokens`** 在聊天中默认为剩余的上下文，在 `/v1/completions` 中默认为 16（与 OpenAI API 相同）。
- **聊天模板：** 模型自带的 Jinja 模板（`chat_template.jinja`，或 `tokenizer_config.json` 中的 `chat_template`），渲染方式与 `transformers` 相同。没有模板的模型根据其特殊 token 使用 ChatML 或 Llama 3。
- **思考模型**（Qwen3、Qwen3.5、Qwen4）遵循其模板的默认设置：Qwen3.5 关闭思考，Qwen3 开启。可用 `"chat_template_kwargs": {"enable_thinking": true}` 按请求开关。思考文本在 `reasoning_content` 中返回，与 `content` 分开，除非服务器以 `--reasoning-format none` 运行。
- **消息内容**可以是字符串，也可以是由 `{"type": "text"}` 部分组成的列表。`developer` 角色按 `system` 处理。
- **严格的模板：** 如果聊天模板拒绝这些消息，服务器会重新排列并再次渲染提示。开头的系统消息合并为一条，后面的系统消息变为用户消息，相同角色的连续消息会合并。如果没有剩下用户消息，系统消息就变为用户消息。只有这样仍然失败时，请求才会收到模板的错误（400）。
- **`finish_reason`** 为 `stop`（序列结束、停止字符串或语法结束）、`length`（达到 `max_tokens` 或上下文已满）或 `tool_calls`。
- **错误**采用 OpenAI 格式：`{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`。

<a id="tool-calls"></a>

### 🧰 工具调用

带 `tools` 的请求会由模型的聊天模板把工具写入提示。模型调用工具时，响应中包含 OpenAI 格式的 `tool_calls` 和 `finish_reason: "tool_calls"`。与 OpenAI API 一样，把结果作为 `tool` 消息发回即可。

| 调用格式 | 模型 |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **流式输出：** 调用之前的文本照常流式发送。调用本身在模型写完后以一个块到达，包含完整的 `arguments` 字符串。
- **`tool_choice`：** `"auto"`（默认）由模型决定；格式错误的调用会作为普通 `content` 返回。`"required"` 或 `{"type": "function", "function": {"name": ...}}` 通过语法强制回答为一次调用：在 JSON 格式中，参数遵循工具的 schema；在其他格式中，语法只固定函数名和调用结构，不约束参数类型。`"none"` 不把工具放入提示。
- 其他模型（SmolLM2、没有聊天模板的 LFM3 等）只有在模板支持时才会在提示中得到工具，它们的调用以文本形式返回。

> [!TIP]
> 已用 Qwen3-0.6B、Qwen3.5-0.8B 和 Gemma 4 E2B 测试：一次调用、工具结果，然后是最终回答，流式和非流式均可。

<a id="structured-output"></a>

### 🧩 结构化输出

`response_format` 让回答成为有效的 JSON：

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

服务器会屏蔽 schema 不允许的每个 token（[llguidance](https://github.com/guidance-ai/llguidance)）。思考模型会先思考；约束从 `</think>` 之后开始。`/v1/completions`、Ollama 的 `format` 和 `grammar` 字段同样适用。

> [!TIP]
> 也请在提示中告诉模型有哪些字段。屏蔽只会移除 token：想添加 schema 禁止的字段的模型，只能不断在剩余选项中选择（例如给数字添加更多位数）。

<a id="ollama-api"></a>

### 🦙 Ollama API

只会说 Ollama 协议的客户端请连接 `http://127.0.0.1:8080`（不带 `/v1`）。`/api/chat` 和 `/api/generate` 与 Ollama 一样默认以 NDJSON 流式输出；`"stream": false` 返回单个对象。支持：`messages`（含 `tool_calls`、`tool_name`、`thinking`）、`tools`、`format`（`"json"` 或 schema）、`think`、`system`、`raw`，以及 `options` 中的 `temperature`、`top_p`、`top_k`、`min_p`、`num_predict`、`stop`、`seed`、`repeat_penalty`、`presence_penalty`、`frequency_penalty`。`/api/tags`、`/api/ps` 和 `/api/show` 描述已加载的模型。请求的 `model` 字段只在使用 [`--variant`](#model-variants) 时有意义；其他任何名称都运行已加载的模型。

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ Anthropic API

`POST /v1/messages` 接受 Anthropic Messages 请求：`system`、`messages`（含文本、`tool_use`、`tool_result` 和 `thinking` 块）、`tools`（`input_schema`）、`tool_choice`（`auto`、`any`、`tool`、`none`）、`thinking`（`enabled` / `disabled`：对应模板的 `enable_thinking`）、`max_tokens`、`stop_sequences`、`temperature`、`top_p`、`top_k`、`stream`。流式输出发送常规事件（`message_start`、`content_block_*`、`message_delta`、`message_stop`）。API key 放在 `x-api-key` 中。思考块带有空的 `signature`。

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### 请求如何处理

- **一次一个，或最多四个（`--parallel <n>`）。** 默认情况下，一个模型实例依次处理请求，其余请求排队等待。使用 `--parallel 4` 时，最多四个请求一起生成：一步只读取（使用 `--hz` 时还要解码）一次权重，就为每个请求给出下一个 token。一步得到的 logits 与该请求单独运行时逐位一致，因此贪心回答不受相邻请求影响。（提示自身的结果可能在最后几位上不同，见下文*提示速度*。）提示在各步之间分块处理：长提示会拖慢其他请求，但不会让它们停下。单独的请求以全速运行，配合 `--spec` 时也是如此。代价是显存：`n` 个 KV 缓存，每个 `--ctx` 个 token（另加 Qwen3.5、Qwen4、Dory 2.0 和 LFM3 的 DeltaNet 与卷积状态）。单 GPU 上的 CUDA 巨型内核：支持所有模型；或 `--backend vulkan`：支持该引擎能运行的所有模型。不可与 `--mtp`、`--dflash`、`--assistant` 或 `--gpus` 同用。Metal 上也能工作，但目前没有提速：其内核对每个请求各读一次权重。Metal 上 Qwen4 以及 `--kvz` 配合 `--parallel` 尚未验证。
  - 🗜️ **`--kvz`：** 所有请求的缓存共享一个溢出池；已结束请求留在其中的内容会在其槽位被复用时丢弃。
  - 🪓 **`--bit-split`**（CUDA）：各请求的草稿一起检查，因此精确权重只需为所有请求跨 PCIe 传输一次。贪心回答与单独使用 `--bit-split` 相同。单个请求的多个草稿本就共用一次检查，所以收益很小：Qwen3-0.6B 配 `grid` 处理六个短请求用时 6.4 s，而非 6.7 s（RTX 3050）。
  - 🧩 **Qwen4 MoE：** 稠密矩阵每步读一次，路由专家每个请求读一次。`--expert-cache` 服务所有请求；使用 `--kv-host` 时所有请求的 KV 缓存都放在主机内存。专家的自动放置会为额外的缓存留出空间。

  RTX 3050 Laptop，单请求一步与两个、四个请求一步的对比（中位数 ms；CUDA 上提示为 600 个 token，Vulkan 上为 200 个），以及总加速比：

  | CUDA | 1 个请求 | 2 个请求 | 4 个请求 | 总 tok/s，2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 个请求 | 2 个请求 | 4 个请求 | 总 tok/s，2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **数据解读。** 一个或两个请求使用两 token 的步，三个或四个使用四 token 的步，因此第三个请求会使步变长，而第四个几乎免费。`--hz` 的收益小于 BF16：它的单步本来就更快，而把解码后的权重与每个请求的输入相乘，是随请求数增长的工作。
- **前缀复用。** 服务器保留已处理过的 token。新提示只处理与之不同的部分。对于纯注意力模型（类 Llama、Qwen2/3、Gemma 4），任何共享前缀都有效，因此重新生成的回答或 `n` 中的另一个候选只需预填充一个 token。
- **对话缓存。** 服务器切换到另一个对话时，会把模型状态（正在使用的 KV 行，加上 DeltaNet 和卷积状态）复制到主机内存，最多保存 `--cache-slots` 个对话和 `--cache-ram` MiB，最久未使用的最先丢弃。回到某个对话时，会把状态复制回来，而不是重新处理。Qwen3.5、Qwen4、LFM3 和 Dory 2.0 的状态无法回退；在 CUDA 上，使用滑动窗口注意力的模型（Gemma 4、Muse Glimmer）大约只能回退一个提示块（[KV 环](cli.md#kv-rings)）。对这些模型，服务器还会在每个对话末尾、助手轮次之前保存状态：下一轮、重新生成的回答和 `n` 都从那里开始，尽管 Qwen3.5 的模板会改写之前的助手轮次。可与 `--kvz` 同用，Qwen4 还可与 `--expert-cache`、`--kv-host` 和 `--gpus` 同用。
- **压缩的对话缓存（`--cachez`）。** 保存的状态约占 ⅔ 的内存，因此同样的 `--cache-ram` 能容纳 1.5 倍的对话，恢复后的对话逐位继续。压缩由后台线程完成，因此与不用 `--cachez` 相比，保存不会给请求增加开销；在 6 核笔记本上，对于 1k–3k token 的聊天，解压使切换延长 0.02–0.12 s。压缩期间解码最多慢 3 %。最多有两个尚未压缩的状态占用 `--cache-ram` 之外的空间。`/metrics` 以 `amafloat_cache_bytes` 显示正在使用的内存，以 `amafloat_cache_raw_bytes` 显示不用 `--cachez` 时的占用。数据见 [README](README.md#cachez)。
- **提示速度。** 提示以最多 512 个 token（使用 `--hz` 时为 1024）的批次作为 GEMM 处理，比解码快很多倍。提示结果的最后几位取决于如何切分批次：取决于空闲显存（它决定批次大小），以及提示有多少已在缓存中。因此，在不同的请求历史之后，较长的贪心回答可能走向不同，无论是否使用 `--parallel`。
- **取消。** 客户端断开连接后，生成即停止。

<a id="mock-engine"></a>

### 🧪 在没有 GPU 的情况下测试客户端（`--engine mock`）

`--engine mock` 不加载权重，也不需要 GPU：只需要模型目录中的 `config.json` 和 `tokenizer.json`。“模型”会逐 token 回答对话中最后一个 `<<reply>>...<</reply>>` 里的文本（或 `Hello from the mock model.`），因此可以用已知输出测试客户端、agent 循环或工具调用往返。其余一切都是真实的服务器：聊天模板、流式输出、思考分离、工具调用解析、语法、对话缓存。`AMAF_MOCK_TOKEN_MS=50` 会放慢每个 token。

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py) 以这种方式运行服务器，并用官方 Python 客户端 `openai`、`anthropic` 和 `ollama` 进行测试（聊天、流式输出、思考、工具、强制工具选择、JSON schema、logprobs、logit bias、`n`、停止、错误、缓存、速率限制、队列限制、优雅关闭、配置文件、CORS），约需 10 秒：

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> 机器上没有 CUDA 工具包？服务器不需要它也能构建，只是仅有 mock 引擎（以及配合 `--cpu` 的 candle）。CI 在每次推送时都以这种方式运行测试：
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` 让 `test_serve.py` 使用另一个构建。

<a id="10-limitations"></a>

## ⚠️ 10. 限制

- 工具调用仅支持[工具调用](#tool-calls)中列出的格式。
- 结构化输出需要字节级或带字节回退的 BPE 分词器（所有支持的模型都具备）。
- 仅支持文本：不支持图像或音频。
- 同时最多生成四个请求（`--parallel`），在 `--mtp`、`--dflash`、`--assistant`、`--gpus` 或 Qwen4 专家从 SSD 流式读取（`AMAF_Q4_SSD`）时不可用：此时请求逐个执行。一个请求的 `n` 个结果依次生成。
- 提示评分（`echo` 配合 `logprobs`）会让其他请求等到评分完成。
- 推测解码适用于贪心和采样请求（temperature、惩罚项、语法、logit bias、logprobs），前提是同一时刻只生成一个请求。每个 token 都从精确的 logits 中采样，草稿只有正是采到的 token 时才算数，因此同一 seed 开与不开得到相同回答。temperature 越高，草稿命中越少。CUDA 巨型内核支持 `--spec` / `--mtp` / `--dflash`；Vulkan 支持 `--spec` / `--dflash`（纯 attention 的类 Llama 模型、`--dflash` 的 Muse Glimmer 和 Qwen4；不带 `--kvz`；在 RTX 3050 上 4 token 验证约耗 1.4–1.5 步）。使用 `--dflash` 时，从内存缓存恢复的对话（无法回退的引擎）在下一个新对话之前不使用草稿解码。
- Metal（`--backend metal`）已通过 CPU 模拟和 `aarch64-apple-darwin` 构建验证，尚未在 Apple Silicon 硬件上调优。`--engine candle --cpu` 在 CPU 上运行，但它是缓慢的参考实现。

<a id="11-troubleshooting"></a>

## 🛠️ 11. 故障排除

| 现象 | 原因与解决办法 |
| :--- | :--- |
| `bind 127.0.0.1:8080` 错误 | 端口已被占用（另一个 llama-server、Jupyter 等）。请使用 `--port 8081` |
| 加载时出现 `out of memory` | 权重放不进显存。请使用 `--hz`、更小的 `--ctx` 或更小的模型。对于 Qwen4，请降低 `--expert-vram` |
| `prompt has N tokens; the context is M` | 对话比上下文长。请增大 `--ctx`（类 Llama 和 Qwen4），或开始新聊天 |
| Studio："No /models endpoint at this URL" | base URL 必须以 `/v1` 结尾，例如 `http://127.0.0.1:8080/v1` |
| Docker 中的客户端无法连接，或连接检查超时 | 在容器内 `127.0.0.1` 指容器自身。在 Linux 上用 `--network host` 运行；在 Docker Desktop 上使用 `host.docker.internal`。见 [Open WebUI](#open-webui) |
| `401 invalid API key` | 服务器启动时使用了 `--api-key`。请在客户端填写相同的密钥 |
| `429 rate limit ... exceeded` | 该 IP 每分钟的请求数超过了 `--rate-limit` 的允许值。请等待 `Retry-After` 秒，或提高限制 |
| `503 server busy` | 已有 `--max-queue` 个请求在等待（默认一次运行一个请求）。请稍后重试，或提高 `--parallel` 或 `--max-queue` |
| 回答全是思考内容，`content` 为空 | 模型在思考时用完了 `max_tokens`。请增大 `max_tokens`，或用 `chat_template_kwargs` 关闭思考 |
| `no chat template ... /v1/chat/completions disabled` | 模型没有聊天模板，也没有已知的特殊 token（基础模型）。请使用 `/v1/completions` |
| 首次构建在 candle 的内核处失败 | 检查 `nvcc --version` 能否运行、是否按需设置了 `CUDA_PATH` / `CUDA_ROOT`；在 Windows/CUDA 13+ 上，还要确认 `vcvars64.bat` 和 `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` 已生效 |

---

⬅️ [命令行](cli.md) · [🌐 所有语言](../README.md) · [扩散模型](diffusion.md) ➡️
