🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · **简体中文** · [日本語](../ja/comfyui.md) · [한국어](../ko/comfyui.md) · [Español](../es/comfyui.md) · [Português (Brasil)](../pt-BR/comfyui.md) · [Français](../fr/comfyui.md) · [Deutsch](../de/comfyui.md) · [Italiano](../it/comfyui.md) · [Türkçe](../tr/comfyui.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · **ComfyUI** · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../../comfyui/README.md)不一致，以原文为准。

---

# 🧩 用于 ComfyUI 的 AmaFloat 节点

**同样的图像，更少的显存。** AmaFloat 让扩散模型的大型层在 GPU 上保持压缩，并在每层运行前将其解码。压缩是无损的：没有任何量化，结果与原模型**逐像素一致**。

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="ComfyUI 工作流，AmaFloat Compress Model 节点位于 Load Checkpoint 与 KSampler 之间，以及生成的狐狸图像" width="900">

**开始：** [安装](#-install) · [第一个工作流](#-first-workflow) · [保存与重新加载](#-save-once-load-compressed)

**调整：** [能省多少](#-what-you-save) · [设置](#-settings) · [LoRA](#-lora) · [限制](#-limitations) · [故障排除](#-troubleshooting)

> [!TIP]
> **一句话概括：** 把 **AmaFloat Compress Model** 放在模型加载器和采样器之间。**BF16** 模型收益最大，约为权重的三分之一。

<a id="-install"></a>

## 📦 安装

**在 ComfyUI 文件夹中**运行一条命令。不需要 Rust，不需要 CUDA 工具包，不需要编译。

**Linux**（以及手动安装的 Windows，在其已激活的环境中：用 `python -` 代替 `python3 -`）

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows 便携版**，在包含 `run_nvidia_gpu.bat` 的文件夹中：

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

重启 ComfyUI：节点位于 **AmaFloat** 类别。要更新，再次运行同一命令即可。

安装程序会找到 ComfyUI 及其 Python（`.venv`、`venv`、`python_embeded` 或当前激活的环境），添加预编译的 `amafloat-torch` wheel，把节点复制到 `custom_nodes/ComfyUI-AmaFloat`，并在你的 GPU 上检查输出是否逐位一致。它不会改动 ComfyUI 的 PyTorch。

> [!IMPORTANT]
> 需要 NVIDIA GPU 和 550 或更新的驱动，Windows 或 Linux x86-64（glibc 2.28+）。GTX 10xx：需使用仍支持 Pascal 的 PyTorch 版本（CUDA 12.6）；尚未在这类显卡上测试。
> AMD GPU：实验性支持，需要 ROCm 版 PyTorch 和 `amafloat-torch` 0.4.0 或更新版本。解码器在首次使用时为你的显卡编译。已在 RX 7900 XTX 上测试（逐位一致），并[由一位用户](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results)在 RX 9070 XT 上测试（图像完全相同）；其他显卡请在 [#45](https://github.com/AmaLS367/AmaFloat/issues/45) 反馈。
>

<details>
<summary><b>如果出了问题</b></summary>

| 消息 | 解决办法 |
| :--- | :--- |
| *ComfyUI not found* | 在末尾的 `-` 之后加上 `--comfyui /path/to/ComfyUI`。 |
| *no Python with PyTorch found* | 先激活 ComfyUI 的环境，或加上 `--python /path/to/python`。 |
| Windows 上的 *the package install failed* | 关闭 ComfyUI 后再次运行该命令。 |
| *the GPU check failed* | 更新 NVIDIA 驱动。 |
| ComfyUI 日志中的 `IMPORT FAILED` | 它上面的日志行给出了需要运行的确切命令。 |

</details>

<details>
<summary><b>从源码构建</b></summary>

需要 Rust 和 `nvcc`（CUDA 12 或 13）：

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

为了可复现的安装或基准测试，请使用所选标签或提交的完整检出，以及明确选定、经过验证、来自同一源码（或对应发布）的 wheel。请分别记录检出的提交以及 wheel 的版本和 SHA-256。用明确的路径运行检出中的安装程序，例如：

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

这样安装程序会复制其旁边的节点文件，而不是从 GitHub 获取。只固定通过管道运行的安装程序的 URL 并不能固定节点：使用 `--wheel` 时网络回退从 master 下载节点，否则下载为已发布 wheel 制作的节点。不带 `--wheel` 时，依赖只指定包的最低版本，而不是确切的 wheel。比较基准测试结果前，请检查已安装的包版本和节点文件。

<a id="-first-workflow"></a>

## 🚀 第一个工作流

**1. 找到节点。** 双击画布空白处并输入 `AmaFloat`。

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="ComfyUI 节点搜索，显示三个 AmaFloat 节点" width="800">

**2. 连接它。** 取 *Load Checkpoint* 或 *Load Diffusion Model*（`weight_dtype` 为 `default`）的 `MODEL` 输出，经过 **AmaFloat Compress Model** 再接到采样器。CLIP 和 VAE 的连接保持不变，如顶部图片所示。

**3. 点击 Run。** 首次运行会在 CPU 上编码权重，每 GB 需要几秒。随后 ComfyUI 的控制台会显示节省了多少：

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**真的是同一张图像吗？** 相同的 seed 和设置，Stable Diffusion 1.5，使用与不使用 AmaFloat：

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="原始图像、AmaFloat 图像及其差值；差值为黑色：每个像素都为零" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 保存一次，加载压缩版

下次可跳过编码，磁盘上的文件也更小。运行一次：

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint、AmaFloat Compress Model 和 AmaFloat Save Compressed Model 依次相连" width="900">

它会写出 `models/diffusion_models/<filename>.amaf.safetensors`。之后用 **AmaFloat Load Compressed Model** 代替原来的加载器。全尺寸权重从不会整体解包，内存和显存中都不会。

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="AmaFloat Load Compressed Model 连接到 KSampler 的工作流，CLIP 和 VAE 来自 Load Checkpoint" width="900">

> [!NOTE]
> 该文件只包含扩散模型。CLIP 和 VAE 仍来自各自的加载器，或如上图来自原始检查点。如果列表中没有新文件，按 `R` 刷新节点。

<details>
<summary><b>不用 ComfyUI 或 GPU 进行压缩</b></summary>

[`amafloat` 命令行](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md)可生成同一加载器能读取的 `.amaf` 文件：

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

加载器会为 GPU 重新编码这类文件，因此加载时间比 `.amaf.safetensors` 长。检查点必须使用 ComfyUI 的键布局，而不是 diffusers 的。

</details>

**文本编码器**也有加载器：**AmaFloat Load Compressed CLIP**（需要 `amafloat-torch` 0.4.1）从 `models/text_encoders` 读取 `.amaf.safetensors` 文件。目前用 MiniMax H3 的编码器测试过。

> [!TIP]
> **4 GB 笔记本生成带声音的视频：** MiniMax H3 及其 32B 文本编码器，[现成的工作流](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3)。

> [!TIP]
> **试试现成的文件：** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat)，1.95 GB 而不是 2.84 GB。把它放进 `models/diffusion_models/`。

<a id="-what-you-save"></a>

## 📊 能省多少

这取决于检查点的格式，而不是模型的种类：

| 文件中的权重 | 典型节省 | |
| :--- | ---: | :--- |
| **BF16** | **约 31 %** | ✅ 最佳情况：Wan2.1、MOSS Image 以及大多数以 BF16 发布的新模型 |
| **FP16** | 约 12 % | 🟡 收益较小：Stable Diffusion 1.5 和其他较旧的检查点 |
| 内含 BF16 或 FP16 值的 **F32** | 约 45 % 起 | ✅ 自动检测 |
| ComfyUI `int8_tensorwise` 格式的 **int8** | 约 11 % | 🟡 在量化之上再压缩（`amafloat-torch` 0.3.0） |
| FP8, GGUF, NF4 | 无 | ❌ 已量化，不支持 |

在 4 GB 的 RTX 3050 Laptop GPU 上测量：

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5，**FP16** |
| :--- | ---: | ---: |
| 显存中的模型权重 | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| 峰值显存 | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| 时间 | 每步 +2.4 % | 每张图像 6.0 → 6.9 s |
| 输出 | ✅ 潜变量一致 | ✅ 像素一致，6 个 seed 中 6 个 |

<sub>¹ 不含解码缓冲区，而 Wan2.1 的数字包含它。Wan2.1：480×320，17 帧。SD 1.5：512×512，20 步，模型已加载后的后续运行。</sub>

**数据解读**

- 💾 **BF16 最划算：** 4 GB 显卡上少用将近 900 MiB，可用于更长的视频或更高的分辨率。
- 🟡 **FP16 可压缩的空间较小。** 它的值用到了更多的位，因此无损编码器能去除的更少。使用 SD 1.5 时，你能腾出约 220 MiB，每张图像多等约一秒。如果模型本来就放得下，就不需要 AmaFloat。
- ⏱️ **小而快的步骤比大步骤更能显出解码开销**：每步的工作量相同，但可用来隐藏它的计算更少。

更多基准测试和工作原理：[扩散模型指南](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md)。

<a id="-settings"></a>

## 🎛️ 设置

| 设置 | 默认值 | 作用 |
| :--- | :--- | :--- |
| `budget_mb` | `0` | 供保持解码状态的层使用的额外显存，单位 MiB。它们没有解码耗时。 |
| `reserve_mb` | `1024` | `budget_mb = -1` 时：为 VAE 和其他工作留出的显存。 |
| `host_streaming` | `auto` | 把压缩权重保存在内存中，并流式传输到 GPU。`auto` 只看权重大小：生成大视频时，如果控制台警告模型很可能放不下，请设为 `on`。 |
| `min_numel` | `65536` | 值数量更少的权重保持原样。无需更改。 |

**选哪个 `budget_mb`？**

| 你想要 | 设置 |
| :--- | :--- |
| 💾 最少的显存 | `0` |
| ⚖️ 稍快一些 | 例如 `768`：Wan2.1 的每步开销从 +2.4 % 降到 +1.0 % |
| 🏎️ 用上所有空闲显存 | `-1`：在第一步之后测量，减去 `reserve_mb` |

只有在模型已经放得下时才提高预算：峰值显存会随之增长。无论取何值，图像都保持一致。

**模型大于显存？** 让 `host_streaming` 保持 `auto`。压缩模型放不下时，其各层在每一步都从内存流式传输。由于一切都要经过 PCIe 总线，速度较慢，但能运行。`on` 强制使用此模式，`off` 让权重留在显存中。在 Linux 上，如果空闲内存也放不下，则每一步都从 SSD 读取（`amafloat-torch` 0.4.1）。此模式会把压缩权重锁定在内存中，除非 ComfyUI 以 `--disable-pinned-memory` 运行（占用内存更少，流式传输更慢）。

内存仍由 ComfyUI 管理：需要为文本编码器或 VAE 腾出空间时，压缩权重会离开 GPU。未在使用的模型会为它们腾出空间。合并了 LoRA 的权重在空闲内存足够时留在内存中等待下次运行。

<a id="-lora"></a>

## 🎨 LoRA

请在 AmaFloat 节点**之后**加载 LoRA。串联多个即可组合：

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA**（需要 `amafloat-torch` 0.3.0）让 LoRA 也保持压缩：

| 设置 | 默认值 | 作用 |
| :--- | :--- | :--- |
| `strength` | `1.0` | 与 *Load LoRA* 相同。 |
| `keep` | `ram` | LoRA 未使用时的存放位置。`vram`：切换回来时无需上传。 |
| `precision` | `exact` | `bf16` 对 FP16 和 F32 的 LoRA 进行舍入以减少内存占用。 |

- 未使用的 LoRA 不占显存。最近用过的以压缩形式保存在内存中，每个模型最多 2 GiB。
- 普通 LoRA 在其层旁边运行，而不是在每一步合并进去。在 Wan2.1 1.3B 上使用秩 128 的 LoRA 时，一个小测试用时 1.05 s，而不是 1.29 s。此时 LoRA 位于显存中：313 MB，使用 `bf16` 时为 251 MB。
- 图像可能与 *Load LoRA* 略有不同，因为后者会对合并后的权重进行舍入。DoRA、LoHa 和 LoKr 给出完全相同的图像。
- 它不会改变文本编码器。如果 LoRA 含有文本编码器部分，请用 *Load LoRA* 处理那一部分。

ComfyUI 自带的 **Load LoRA (Model Only)** 也可以使用，两者可以混用：

- 它在每层解码时合并进去。最初几步中，合并后的权重在后台压缩，随后替换显存中的原权重：这些步较慢，之后只需解码。原权重留在内存中，因此可以随意切换 LoRA。空闲内存不足时，每一步都重新合并。
- 请在添加 LoRA **之前**保存压缩模型：*AmaFloat Save Compressed Model* 只存储基础权重，并拒绝带有 LoRA 的模型。
- 实验性的 *Load LoRA (Bypass, Model Only)* 适用于针对完整权重矩阵的适配器。针对合并 QKV 权重切片的适配器请使用标准加载器。

> [!TIP]
> **哪个更快？** 只做一两个视频用 **AmaFloat LoRA** 节点，长时间使用同一个 LoRA 用 *Load LoRA*。MiniMax H3 int8 配 8 步 LoRA，RX 7900 XTX（864x480，124 帧），数据来自 [#45](https://github.com/AmaLS367/AmaFloat/issues/45)：用 AmaFloat LoRA 每次运行都是每步 12.1 s；用 *Load LoRA* 首次 13.1 s，第二次 11.5 s（不用 AmaFloat 为 11.3 s）。

<a id="-limitations"></a>

## ⚠️ 限制

- 支持 Windows 和 Linux 上的 NVIDIA GPU。通过 ROCm 支持 AMD GPU 属实验性功能。
- 检查点须为 BF16、FP16、内含此类值的 F32，或 ComfyUI `int8_tensorwise` 格式的 int8。不支持其他量化文件。
- 使用 `--disable-dynamic-vram` 时，ComfyUI 在某些 GPU 上会于加载时把 BF16 检查点转换为 FP16，大部分节省随之丧失。此时请用 `--bf16-unet` 启动。
- 不支持改变权重形状或单独修改共享权重的 LoRA 或补丁。
- 压缩层上不支持 `torch.compile`。

<a id="-troubleshooting"></a>

## 🩹 故障排除

| 你看到的 | 怎么办 |
| :--- | :--- |
| 搜索中没有 AmaFloat 节点 | 重启 ComfyUI。如果仍然没有，在控制台中查找 `AmaFloat`：消息中有需要运行的命令。 |
| *the model has no compressible weights* | 检查点已量化（FP8、GGUF 等），或 `weight_dtype` 不是 `default`。 |
| 保存时出现 *the model is not compressed* | 把 **AmaFloat Compress Model** 放在保存节点之前。 |
| 几乎没有节省显存 | 检查检查点是否为 BF16，且 `budget_mb` 为 `0`。 |
| 仍然内存不足 | 把 `host_streaming` 设为 `on`，然后降低分辨率或帧数。 |

其他问题？请[提交 issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) 并附上 ComfyUI 的控制台输出。

---

⬅️ [扩散模型](diffusion.md) · [🌐 所有语言](../README.md) · [旧款 GPU](older-gpus.md) ➡️
