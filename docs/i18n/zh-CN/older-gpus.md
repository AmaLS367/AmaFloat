🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · **简体中文** · [日本語](../ja/older-gpus.md) · [한국어](../ko/older-gpus.md) · [Español](../es/older-gpus.md) · [Português (Brasil)](../pt-BR/older-gpus.md) · [Français](../fr/older-gpus.md) · [Deutsch](../de/older-gpus.md) · [Italiano](../it/older-gpus.md) · [Türkçe](../tr/older-gpus.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · **旧款 GPU** · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../older-gpus.md)不一致，以原文为准。

---

# 🕰️ 旧 GPU，全精度权重：GTX 10xx、P100 及同代显卡

**你的 GTX 1060 还没到退休的时候。** 在 3、6 或 8 GB 的显卡上，少用三分之一显存就是 *out of memory* 与模型能跑起来之间的差别。AmaFloat 把这三分之一还给你，而且**不做任何量化**：权重在 GPU 上保持无损压缩，回答与 BF16 逐位相同。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="BF16 与 AmaFloat --hz 的总显存对比显卡容量：LFM3-1.7B 只有用 --hz 才能放进 3 GB 显卡，Phi-3.5-mini 只有用 --hz 才能放进 8 GB 显卡" width="900">
</picture>

**开始：** [找到你的显卡](#find-your-card) · [放得下什么](#what-fits) · [两分钟上手](#vulkan) · [Pascal 上的 CUDA](#cuda) · [用 OpenGL 跑 Fermi](#opengl)

**然后：** [报告你的显卡](#report) · [故障排除](#troubleshooting) · [ComfyUI](#comfyui) · [技术细节](#under-the-hood)

> [!IMPORTANT]
> ✅ **已在真正的 GTX 1080 上运行。** 一份来自社区的 Linux 报告（[#52](https://github.com/AmaLS367/AmaFloat/issues/52)）显示，BF16、`--hz` 和 `--spec` 的文本完全相同，快速提示词处理也能工作。Windows、P100 以及这些显卡上的 ComfyUI 尚未测试。你有这样的显卡吗？[四条命令](#report)就能帮到下一位用户。

---

<a id="find-your-card"></a>

## 🔍 找到你的显卡

| 你的 GPU | 系列 | ⚡ CUDA 巨型内核 | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx、RTX 20xx 及更新**，T4 | Turing+ · `sm_75+` | ✅ [普通构建](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V、V100** | Volta · `sm_70` | 🧪 使用 CUDA 12 的普通构建 | 🧪 试一试 |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**Pascal 构建**](#cuda) | 🧪 试一试 |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 试一试 |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [看驱动是否支持](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — 没有 Vulkan 驱动，但 ✅ 可用 [**OpenGL**](#opengl) |

✅ 已测量 · 🧪 应该可行，但还没有人报告过 · 🎲 希望渺茫

没错，GT 730 出现了两次：两种不同的芯片用了同一个名字出售。查看你的显卡属于哪一代：

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 放得下什么

| 你的显卡 | 模型 | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | 还能容纳更长的聊天 |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | 还能容纳更长的聊天 |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **只有用 AmaFloat 才行** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 仅权重就需 4384 MiB | **3144 MiB** ✅ | 4 GB 上**只有用 AmaFloat 才行** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB，几乎占满 | **5938 MiB** ✅ | 还剩 2 GB |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **只有用 AmaFloat 才行** |
| **16 GB** · P100 | **Qwen2.5-7B** | 内存不足 | **10344 MiB** ✅ | **只有用 AmaFloat 才行** |

**数据解读**

- 💾 **节省的量处处相同。** 权重在任何 GPU 上的大小都完全一样，因此这些在 RTX 3050 和 T4 上测得的总量对你的显卡也有参考价值。如果同一 GPU 还要运行桌面，请留出一些空间。
- 🏎️ **在这里，旧卡不等于慢卡。** 解码主要取决于内存速度，GTX 1060 6 GB 的标称值为 **192 GB/s**，与我们用于基准测试的 RTX 3050 Laptop（实测 ~172 GB/s）相当。
- ⚖️ ***实话实说：*** 解包权重也需要算力，而 Pascal 的算力较少。在某些 GPU 上，两者都放得下时 `--hz` 比 BF16 慢。限制在 130 W 的 GTX 1080 上，LFM3-1.7B 使用 `--hz` 为 **69.7 tok/s**（BF16 为 62.5），Qwen3-0.6B 为 139.9（BF16 为 143.2），使用 `--hz --spec` 为 **273**（[#52](https://github.com/AmaLS367/AmaFloat/issues/52)）。

<a id="vulkan"></a>

## 🌋 两分钟上手：Vulkan

不需要 Rust，不需要 CUDA 工具包，不需要编译。**先试这个：**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>显卡比 Pascal 更老？先检查驱动</b></summary>

AmaFloat 需要 Vulkan 1.2，且以下特性为 `true`，子组大小为 32：

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

在 Linux 上，`vulkaninfo` 包含在 `vulkan-tools` 包中。

</details>

<a id="cuda"></a>

## ⚡ 全部性能：Pascal 上的 CUDA 巨型内核

想用 `--mtp` 和巨型内核？NVIDIA 在 CUDA 13 中放弃了 Pascal，但 **CUDA 12 仍能为它构建**，我们也是。

**你需要：** [Rust](https://rustup.rs)、CUDA **12.4–12.9** 工具包，以及支持它的 NVIDIA 驱动（580 系列是支持 Pascal 的最后一个系列）。

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

以上针对 CUDA 12.6。12.4 请写 `12040`，12.8 写 `12080`。工具包在非常规位置？加上 `CUDA_ROOT=/path/to/cuda`。

<a id="windows"></a>

### 🪟 Windows

**先安装：**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe)，包含 **Desktop development with C++**
- 🦀 [Rust](https://rustup.rs)、[Git](https://git-scm.com) 和 Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive)，**不是 13**。选择 *Custom*，如果你的驱动更新，请取消勾选驱动

然后从开始菜单打开 **x64 Native Tools Command Prompt for VS 2022**（不是 PowerShell）：

```bat
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "AMAF_PTX_ARCH=60"
set "CUDA_COMPUTE_CAP=70"
set "CUDARC_CUDA_VERSION=12060"

nvcc --version
cargo build --release -p amafloat-cli -p amafloat-engine
```

`nvcc --version` 应显示 12.6。首次构建需要一段时间，先去烧壶水吧。☕

> [!NOTE]
> 🧪 **双重未知领域。** 这个构建以及 Windows + Pascal 上的巨型内核都还没有人试过。巨型内核需要 *cooperative launch*，我们不知道 Windows 驱动在这些显卡上是否允许。如果被拒绝，请[告诉我们](#report)。[Vulkan 引擎](#vulkan)不需要它。

> [!TIP]
> **请只在 Pascal 上使用此构建。** 它也能在更新的显卡上运行，只是更慢：RTX 3050 上约慢 5 %（Qwen3-0.6B `--hz`），使用 `--spec` 时慢 16–18 %。它们更适合[普通构建](serving.md#2-build)。

<details>
<summary><b>旧电脑上没有 Rust？用 Docker 在另一台机器上构建</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

把归档复制过去并解包。旧电脑只需要驱动和 CUDA 12 库，不需要编译器。

</details>

<a id="opengl"></a>

## 🧟 没有 Vulkan，也没有 CUDA？用 OpenGL

我们曾经在这里给 Fermi 写的是“该退休了”。后来一张 **GT 730 2 GB**（GF108，2010 年的芯片）用 Linux 自带的
开源驱动，以完整的 BF16 精度运行 SmolLM2-135M，速度 **18 tok/s**。

OpenGL 引擎只需要 **Linux 和 OpenGL 4.3**。不需要工具包、专有驱动或着色器编译器：

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | 提示词 | 生成 |
| :--- | ---: | ---: |
| 短对话（输入 16 个 token） | 46 tok/s | **17.8 tok/s** |
| 长提示词（输入 713 个 token） | 45 tok/s | **13.4 tok/s** |

**如何看这些数字**

- 🐌 **这张卡甚至没有跑满。** nouveau 让它停在 405 MHz（标称 700），我们没有改动。
- 🧩 **能运行什么：** BF16 权重的类 Llama 模型（Llama、SmolLM2、Mistral、Qwen2、Qwen3），从 `.safetensors` 或
  `.amaf` 加载，用 `amafloat-run` 和 `amafloat-serve`。
- ⚖️ ***如实说明的限制：*** 权重在显存中是**未压缩**的。这里没有 `--hz`、`--kvz`，也没有推测解码：
  `.amaf` 只节省磁盘空间。只要有 Vulkan，就请用 [Vulkan](#vulkan)。
- 🎯 **与 CPU 核对过：** 在真实模型上跑 32 步，logits 最多相差 0.38，只有当两个 token 几乎打平时，
  最可能的 token 才会改变。同样的测试在 RTX 3050 和 Intel UHD 上也通过。

有多张 GPU？用 `--device N` 选择。`AMAF_GL_PROFILE=1` 可以看时间花在哪里。

<a id="report"></a>

## 🏁 报告你的显卡：四条命令

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
run() { target/release/amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" "$@"; }

nvidia-smi
run                        # 1️⃣ plain BF16
run --hz                   # 2️⃣ compressed weights
run --hz --spec            # 3️⃣ compressed + speculative decoding
AMAF_PREFILL=0 run --hz    # 4️⃣ the prompt token by token
```

<details>
<summary><b>🪟 在 Windows 上做同样的事</b></summary>

在你用来构建的命令提示符窗口中：

```bat
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

set "P=The history of computing began long before electronics. People used tables, gears and looms to calculate. Then came relays, vacuum tubes and transistors, and every step made machines smaller and faster."
set "R=target\release\amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos"

nvidia-smi
%R% --prompt "%P%"
%R% --prompt "%P%" --hz
%R% --prompt "%P%" --hz --spec
set "AMAF_PREFILL=0"
%R% --prompt "%P%" --hz
```

</details>

- 🎯 **1、2 和 3 打印相同的文本？** 这就是无损在起作用，你的 GTX 从 🧪 变为 ✅。
- 🔁 **4 有一两个词不同？** 没关系：它以另一种顺序把相同的数字相加。
- 🚨 **输出胡言乱语，或两次相同的运行结果不同？** 你发现了一个真正的 Pascal 错误。这正是我们最想要的报告。

**[📬 提交 issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** 并附上完整输出，无论是成功还是崩溃。两者都有帮助。

<a id="troubleshooting"></a>

## 🛠️ 故障排除

<details>
<summary><b>如果出了问题</b></summary>

| 消息 | 解决办法 |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | 这是普通构建。请用 `AMAF_PTX_ARCH=60` 和 CUDA 12 重新构建。 |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc` 来自 CUDA 13。请把 `CUDA_ROOT` 指向 CUDA 12 工具包。 |
| `the NVIDIA driver is older than the CUDA toolkit` | 更新驱动（最高 580 系列），或使用更旧的 CUDA 12。 |
| `batched prefill off (...)` | 回答仍然正确，只是长提示较慢。请告诉我们：我们想知道 Pascal 是否会出现这种情况。 |
| `--dflash` 因 cuBLAS 错误停止 | 原因相同。`--spec` 不需要它。 |
| `need ... shared bytes per block, device limit ...` | 该模型的 MLP 在 BF16 下对这块显卡来说太宽。试试 `--hz`：它把该输入压缩到一半空间。 |
| 在 Windows 上首次运行出现 `NOT_SUPPORTED` | 驱动可能不允许在这块显卡上进行 cooperative launch。请使用 [Vulkan](#vulkan) 并向我们报告。 |
| `--engine candle` 失败 | 这在意料之中，它需要 `sm_70`。默认引擎本来就是快速的那个。 |

</details>

<a id="comfyui"></a>

## 🎨 GTX 10xx 上的 ComfyUI

图像也可以：`amafloat-torch` 的 wheel **从 0.2.1 起**为 `sm_60` 编译，因此一个 wheel 就涵盖 Pascal 及以后的所有显卡。PyTorch 本身也必须仍支持你的显卡，所以请选择其 CUDA 12.6 版本。目前还没有人报告过 Pascal 上的 ComfyUI。

👉 [安装节点](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 技术细节：Pascal 需要什么

- 🚦 **新的红绿灯。** 巨型内核是一个很长的 GPU 程序，其中的块在每一步之后相互等待。较新的 GPU 有专用指令；在 Pascal 上则由内存栅栏和原子计数器完成。
- 🧠 **互不通气的缓存。** 在 Pascal 上，一个核心的 L1 缓存不会注意到另一个核心刚写入的内容，因此某个块可能悄悄读到旧值并给出胡言乱语。Pascal 构建从共享的 L2 读取这类数据。权重从不改变，所以仍走快速路径。
- 🧮 **信任，但要验证。** 快速处理提示依赖 cuBLAS 的 BF16 矩阵乘法。在 Pascal 上，引擎先试一个很小的乘法并检查结果；如果结果错误或缺失，就逐 token 处理提示。
- 🤖 **它会一直可用。** CI 为 `sm_60` 编译并汇编每个内核，因此面向新 GPU 的改动不会悄悄破坏旧 GPU 的构建。

---

⬅️ [ComfyUI](comfyui.md) · [🌐 所有语言](../README.md) · [隐藏的量化](hidden-quantization.md) ➡️
