🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · **简体中文** · [日本語](../ja/diffusion.md) · [한국어](../ko/diffusion.md) · [Español](../es/diffusion.md) · [Português (Brasil)](../pt-BR/diffusion.md) · [Français](../fr/diffusion.md) · [Deutsch](../de/diffusion.md) · [Italiano](../it/diffusion.md) · [Türkçe](../tr/diffusion.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · **扩散模型** · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页为译文。如与[英文原文](../../diffusion.md)不一致，以原文为准。

---

# 🎨 扩散模型：diffusers 与 ComfyUI

AmaFloat 让图像或视频扩散模型的权重**以霍夫曼编码留在显存中，约为 BF16 大小的 2/3**，并在每组层运行之前将其解码。解码是精确的，因此生成的潜变量和图像**与 BF16 逐位一致**。它适用于任何 PyTorch 模型：DiT、UNet 和视频模型都不需要针对架构编写代码。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB：去噪器权重显存与生成时的峰值显存，BF16 对比 AmaFloat，包括 diffusers 中的 SANA 600M 和 ComfyUI 中的 Wan2.1 1.3B" width="900">
</picture>

**第 1 部分 · 使用：** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [显存预算](#vram-budget) · [LoRA](#lora)

**第 2 部分 · 结果：** [SANA 600M](#sana-600m) · [ComfyUI 中的 Wan2.1 1.3B](#wan21-13b-in-comfyui) · [速度与显存预算](#speed-vs-vram-budget)

**第 3 部分 · 技术细节：** [工作原理](#how-it-works) · [ComfyUI 集成](#comfyui-integration) · [时间花在哪里](#where-the-time-goes) · [限制](#limitations) · [复现](#reproduce)

> [!TIP]
> **一句话概括：** 在 diffusers 中调用 `amafloat.compress(pipe.transformer)`，或在 ComfyUI 中于 *Load Diffusion Model* 之后加一个 **AmaFloat Compress Model** 节点。图像相同，4 GB 显卡上**显存减少 −280 至 −896 MiB**，还有显存预算，可在内存空闲时换回 BF16 的速度。

---

# 🚀 第 1 部分 · 使用

<a id="diffusers"></a>

## 🧨 diffusers

为 Windows 和 Linux x86-64（glibc 2.28+）提供预编译 wheel，需要 NVIDIA 驱动 550 或更新，无需编译。PyTorch 必须是 CUDA 版本，AMD GPU 则用 ROCm 版本（实验性，已在 RX 7900 XTX 上测试，并[由一位用户](community-benchmarks.md#comfyui-results)在 RX 9070 XT 上测试，见 [#45](https://github.com/AmaLS367/AmaFloat/issues/45)）：

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>从源码构建</b></summary>

该包位于 [`crates/amafloat-torch`](../../../crates/amafloat-torch)，用 maturin 构建（需要 Rust 和 `nvcc`，CUDA 12 或 13）：

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin torch diffusers transformers accelerate
cd crates/amafloat-torch && maturin develop --release
```

</details>

```python
import torch, amafloat
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers",
                                    variant="fp16", torch_dtype=torch.bfloat16)
amafloat.compress(pipe.transformer)   # encodes on the CPU, compressed weights go to the GPU
pipe.to("cuda")                       # the rest of the model (norms, biases, VAE, ...)
image = pipe("a cat").images[0]       # bit-identical to the BF16 pipeline
```

保存一次，之后加载时完全不必生成 BF16 权重：

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| 调用 | 作用 |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | 压缩每个至少有 `min_numel` 个值的子模块的 `weight`（`Linear`、`Conv1d/2d/3d`、`Embedding` 等）：BF16、FP16，以及内含 BF16/FP16 值的 F32 权重（≤1% 例外，直接解码为 F32）。共享权重共用一个条目，`grid` 打包预量化权重（`int`/`FP8`/`FP4` 码 + 比例，见 [hidden-quantization.md](hidden-quantization.md)），`pin_large` 在流式解码最大权重所需显存超过所省显存时让它们保持解码状态。 |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | 在显存预算内让层保持解码状态，见[下文](#vram-budget)。 |
| `save(module, path)` / `load(module, path)` | 一个 `.safetensors` 文件，包含压缩权重和其他所有内容。 |
| `cm.offload()` / `cm.onload()` | 把压缩权重移到主机内存再移回；`offload()` 释放它们占用的全部显存。以 `offloaded=True` 从文件加载的权重会回到该文件的映射，操作系统可以回收。 |
| `cm.set_dtype(torch.float16)` | 直接解码为 FP16，舍入方式与 `weight.to(torch.float16)` 完全相同，适用于以 FP16 计算的流水线。也接受以模块为参数的函数，从而为每层指定 dtype。 |

`cm` 是 `compress` / `load` 返回的 `CompressedModel`（也可通过 `module._amafloat` 访问）。仅用于推理：请在 `torch.no_grad()` 下运行。

<a id="comfyui"></a>

## 🧩 ComfyUI

节点位于 [`comfyui/`](../../../comfyui)，类别为 **AmaFloat**。**[图文指南](comfyui.md)**涵盖安装、工作流、设置和 LoRA。

<img src="../../assets/comfyui/compress.webp" alt="ComfyUI 工作流，AmaFloat Compress Model 节点位于 Load Checkpoint 与 KSampler 之间" width="900">

| 节点 | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`。紧接在 *Load Diffusion Model* 之后（BF16 检查点，`weight_dtype` 为 default）。在 CPU 上几秒内完成编码。 |
| 💾 **AmaFloat Save Compressed Model** | 写出 `models/diffusion_models/<name>.amaf.safetensors`。 |
| 📂 **AmaFloat Load Compressed Model** | 加载该文件：BF16 权重从不出现，内存和显存中都没有。 |
| 🎨 **AmaFloat LoRA** | 应用同样保持压缩的 LoRA。串联多个即可组合，见 [LoRA](#lora)。 |

在 ComfyUI 文件夹中用一条命令安装（NVIDIA 驱动 550+，无需编译）：

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows 便携版、更新和故障排除：[comfyui/README.md](comfyui.md#-install)。

压缩权重遵循 ComfyUI 的模型管理：ComfyUI 加载模型时它们进入 GPU，卸载时回到主机内存，例如为文本编码器或 VAE 腾出空间。

<a id="vram-budget"></a>

## 🎚️ 显存预算

压缩让模型放得下；空闲显存则换回速度。预算内的层只解码一次并保持解码状态（*resident*），因此完全没有解码开销：

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

在 ComfyUI 中，对应的是节点的 `budget_mb` 输入：`0` = 完全压缩，`-1` = 第一个采样步之后的空闲显存减去 `reserve_mb`。

- 🎯 每字节权重计算量最少的层优先（在首次前向传播时测量，例如对提示的交叉注意力 K/V）：它们的解码最难隐藏。
- 🔁 预算可随时更改，输出保持逐位一致。
- ⚡ 使用全部预算时，模型以 BF16 的速度和 BF16 的内存运行。在 4 GB 显卡上，SANA 的完整流水线使用 `set_budget()` 可让全部 285 层常驻：每张图像 7.28 s，BF16 为 7.24 s，在运行间的波动范围内。

<a id="lora"></a>

## 🎨 LoRA

在一个压缩模型上加载任意数量的 LoRA，并为每张图像选择启用哪些：

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **LoRA 也会被压缩**，且无损。未启用的在内存中等待，不占显存。启用的位于显存中，仍然是压缩状态，与其所在的层一起解码。`keep="vram"` 让未启用的留在 GPU 上。
- ➕ **普通 LoRA 在其层旁边运行**（`Wx + s·B(Ax)`）：不触碰基础权重。
- 🔀 **DoRA、LoHa、LoKr 和权重差值**会在每个权重解码后合并进去。
- 🔑 `pipeline=` 让 diffusers 转换其他训练器的键名。不需要 PEFT。无法匹配的键会被报告，而不是静默跳过。
- ✂️ `dtype=torch.bfloat16` 会先对 FP16 或 F32 的 LoRA 进行舍入。这是有损的，但占用更少内存。

| 六个公开的 LoRA | 格式 | 压缩后大小 |
| :--- | :--- | ---: |
| Z-Image（两种风格）、FLUX.1 realism | BF16 | 71 % |
| Wan2.1 14B 蒸馏，秩 4 | BF16 | 78 % |
| LCM SD 1.5、SDXL cereal box | FP16 | 86-87 % |

在每个文件的前 40 MB 上测量（FLUX.1：整个文件）。

SANA 600M，1024 px，RTX 3050，对全部 224 个注意力投影应用秩 32 的 LoRA（文件中 31.5 MiB，内存中 22.8 MiB）：

| 启用的 LoRA | 每步 | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- 第一个 LoRA 代价最高：所有启用的 LoRA 在对层输出的一次遍历中加入。
- 更改启用集合约需 20 ms，只更改强度则不需要重建任何东西。
- 一组 LoRA 作用于整个批次。

要把 LoRA、DoRA 或其他修改永久写入 `.amaf` 文件，见[模型修改](../../modifications.md)。

---

# 📊 第 2 部分 · 结果

全部在 **RTX 3050 Laptop GPU**（4 GB，sm_86，40 W）上测量，PyTorch 2.14.1 + CUDA 13.0。

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers)，diffusers 0.43.0，1024×1024，20 步，CFG，seed 42。

📦 **可直接下载：** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat)，0.81 GB。

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| 最终潜变量 | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **一致**（最大绝对差 0.0） |
| 解码后的 PNG | | | ✅ **逐字节一致** |
| 显存中的 transformer 权重（285 层） | 1124 MiB | **835 MiB** | 压缩后 68.6 % + 63 MiB 临时缓冲区 |
| 加载后已分配（transformer + VAE） | 1735 MiB | **1453 MiB** | −282 MiB |
| 去噪时的峰值 | 1815 MiB | **1535 MiB** | −280 MiB |
| 包含 VAE 解码的峰值，未分块 | 3416 MiB | **3136 MiB** | −280 MiB |
| 每张图像的去噪时间 | 7.19 s | 7.50 s | +4.3 % |
| 加载（`from_pretrained` + compress + `.to`） | 0.75 s | 1.41 s | +0.66 s，CPU 编码 |

仅 transformer 步骤（CFG，批大小 2），ms，3 轮交错的平均值：

| 分辨率 | BF16 | AmaFloat | 对比 BF16 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**数据解读**

- ✅ **图像相同。** 解码器精确还原每个权重，因此整个流水线就是 BF16 流水线：相同的潜变量，相同的 PNG 字节。
- 💾 **1.1 GB 的去噪器减少 −280 MiB。** 压缩后的层占 BF16 大小的 68.6 %。
- 📈 **图像越大，解码越便宜。** 无论分辨率如何，解码整个 transformer 每步约需 13 ms，而计算量随像素数增长：512² 时 +11.6 %，2048² 时 +0.7 %。视频模型每步有数千个 token，处于便宜的一端。

<a id="wan21-13b-in-comfyui"></a>

## 🎬 ComfyUI 中的 Wan2.1 1.3B

ComfyUI 0.48.0，使用默认的动态显存，[`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged)，文生视频，480×320，17 帧，10 步，CFG 5，euler。

📦 **可直接下载：** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat)，1.95 GB。

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| 潜变量 | `361fad6c…` | `361fad6c…` | ✅ **一致** |
| 显存中的去噪器权重（307 层） | 2704 MiB | **1922 MiB** | 压缩后 68.8 % + 临时缓冲区 |
| **采样时的峰值显存**（`nvidia-smi`） | 3370 MiB | **2474 MiB** | **−896 MiB** |
| transformer 步骤，ms（12 步平均） | 1829.6 | 1873.2 | +2.4 % |
| …使用 `budget_mb = 768` | | 1847.6 | +1.0 % |

以下情况同样逐位一致：*Save* → *Load Compressed Model*、`budget_mb = -1`，以及旧版模型 patcher（`--disable-dynamic-vram --bf16-unet`，两者的潜变量均为 `4755b2fb…`）。

**数据解读**

- 💾 **4 GB 显卡上腾出将近 900 MiB**，占四分之一：可用于更长的视频、更高的分辨率，或让 VAE 与模型同时驻留。
- ⚖️ 完全压缩时**每步 +2.4 %**，使用 768 MiB 预算时 +1.0 %。
- 🏎️ **BF16 放不下时比 BF16 更快。** 使用旧版 patcher 时，BF16 模型无法与其激活同时放下，因此 ComfyUI 把一部分留在主机内存：此时 AmaFloat **每步 1.77 s，对比 1.91 s**，峰值低 508 MiB（2474 对 2982 MiB）。
- 🧠 在这类 GPU 上，**ComfyUI 以 FP16 计算该模型**。AmaFloat 直接解码为 FP16，舍入方式与 ComfyUI 自己的转换完全一致，因此每步没有额外转换，结果仍然逐位一致。

<a id="speed-vs-vram-budget"></a>

## 🎚️ 速度与显存预算

SANA 600M，transformer 步骤，ms，3 轮交错的平均值。*权重* = 压缩层的显存：压缩 + 常驻 + 临时缓冲区。此处 BF16 参考关闭了 `requires_grad`（与 AmaFloat 使用相同的 matmul 路径），因此差值比上表略大。

| 预算 | 常驻层（512² / 1024²） | 权重 | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0（完全压缩） | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| 全部 | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

步骤时间大致随常驻字节数线性下降：在受内存限制的 GPU 上，解码以内存流量的形式付出代价，无论安排在何处。请在这条线上选择适合你显卡的点。

---

# 🔧 第 3 部分 · 技术细节

<a id="how-it-works"></a>

## ⚙️ 工作原理

1. **在 CPU 上编码一次。** 每个大型 BF16 权重填充为每行 256 个值，并以与 AmaFloat GEMV 路径相同的布局存储：高字节（符号和指数的高 7 位）按张量进行霍夫曼编码，低字节保持原样。小权重（< 65536 个值）保持 BF16。
2. **按层组解码。** 连续的层被组合成最多 16 M 个值的*单元*。前向预钩子通过一次内核启动把一个单元解码到两个临时槽位之一（[`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)）：每条霍夫曼流一个线程，一个 warp 为每个行组写入 512 个连续字节。它在 RTX 3050 上以 **~93 GB/s** 写出 BF16，比对同一张量做普通 `copy_` 还快。
3. **在旁路流上预取。** 单元 *i* 从一个槽位计算时，单元 *i + 1* 被解码到另一个槽位。单元的顺序在首次前向传播时学习。64 线程的解码块能与 cuBLAS GEMM 块同处一个 SM。
4. **与原始布局相同。** 解码后的视图保持原始步长（cuBLAS 和 cuDNN 按步长选择内核），因此每个 GEMM 和卷积的运行方式都与 BF16 模型完全相同。

<a id="comfyui-integration"></a>

## 🧩 ComfyUI 集成

- 🔌 **脱离 ComfyUI 的权重加载器。** 压缩层变为普通的 `torch.nn` 模块，其前向传播像 `comfy.ops` 那样把权重和偏置转换为输入的 dtype。这样 ComfyUI 的动态显存加载器既不暂存也不转换它们的权重；偏置和所有其他参数仍由它管理。
- 🎯 **解码为 ComfyUI 的 dtype。** 每层直接解码为 ComfyUI 会转换到的 dtype（`weight_comfy_model_dtype`）：ComfyUI 以 FP16 计算时大多数层为 FP16，其余为 BF16。内核的 FP16 输出按最近偶数舍入，已在全部 65 280 个非 NaN 的 BF16 值上与 `weight.to(torch.float16)` 对照。
- 🔄 **随模型加载和卸载。** `ModelPatcher` 的 `ON_LOAD` / `ON_DETACH` 回调把压缩权重移到 GPU 再移回。卸载会释放它们的全部显存（Wan2.1 1.3B 上 2.2 GB → 17 MB）。
- 📏 **实测的自动预算。** `budget_mb = -1` 在第一个采样步之后确定：空闲显存，减去该步测得的工作内存，再减去 `reserve_mb`。

<a id="where-the-time-goes"></a>

## ⏱️ 时间花在哪里

去噪器受限于计算（每个权重对应数千个 token），因此压缩权重无法加快其 GEMM。BF16 每步读取每个权重一次；AmaFloat 还要读取压缩副本并写出解码副本，约为权重字节的 1.7×。旁路流能隐藏其中一部分，但不是全部：

- 在 Wan2.1 1.3B 上，解码内核在 1.9 s 的步骤中占 31 ms；GEMM 与解码器共享内存带宽时约慢 ~3 %，计算流每步等待解码约 ~30 ms。
- 在 SANA 上，解码整个 transformer 每步需 13.2 ms，因此其占比随分辨率升高而下降。

在 3050 上尝试过的方案：

| 方式 | 1024² 步骤对比 BF16 |
| :--- | ---: |
| 在计算流上解码，256 线程块 | +2.6 % |
| 旁路流预取，256 线程块 | +1.9 至 +2.3 % |
| **旁路流预取，64 线程块（默认）** | **+1.6 至 +2.5 %** |
| 旁路流解码，限制为每个 SM 1 / 2 / 4 个块 | +8.4 / +5.1 / +3.4 % |

- 把后台解码限制为每个 SM 几个块会使其完成得太晚：计算流要等待它。
- 提高旁路流的优先级没有带来差别。
- diffusers 的参数带有 `requires_grad=True`，因此使用 BF16 时 `torch.matmul` 会通过一次额外拷贝折叠三维（3-D）输入；AmaFloat 的解码视图不需要梯度，从而省去这一步（SANA 上每步约 ~4 ms）。上面的 diffusers 表格包含这一影响。

<a id="limitations"></a>

## ⚠️ 限制

- 🔤 **权重格式。** 原生 `BF16` 和 `FP16` 权重始终会被压缩；内含 `BF16` 或 `FP16` 值（≤1% 例外）的 `F32` 权重直接解码回 `F32`，真正的 `F32` 权重则保持不变。在 ComfyUI 中，`int8_tensorwise` 层也会被压缩；其他量化文件不会。预量化网格要求行优先的连续张量。
- 🧩 **ComfyUI 的旧版 patcher**（`--disable-dynamic-vram`）在以 FP16 计算的 GPU 上会于加载时把 BF16 检查点转换为 FP16：此时请用 `--bf16-unet` 启动。默认的动态显存模式无需任何设置。
- 🩹 **ComfyUI 自带的 LoRA 加载器：** 请在压缩节点或压缩模型加载节点之后应用。ComfyUI 的补丁计算器作用于单个解码后的权重，包括合并的 QKV 切片。实验性的 bypass 加载器支持针对完整权重矩阵的适配器。改变形状的补丁和共享权重的补丁需要额外支持；保存压缩检查点时存储的是基础权重。
- 🐍 **不支持 `torch.compile` / CUDA graph**：解码调度在 Python 前向钩子中运行。
- 🧪 **仅用于推理**（`torch.no_grad()`）。

接下来：在更大的 GPU 上测试 FLUX.1、Wan2.1 14B 和 SD3.5，以及使用真实文本编码器的 Wan2.1 1.3B。

### 加载器与适配器 API

自定义集成应使用 `amafloat.integration`，而不是导入 `_model` 或检查点的编码常量。`cm.weights()` 返回不可变的 `WeightInfo` 描述：名称、模块、形状、原始/输出 dtype 和绑定权重。`CompressedCheckpoint(path).empty_state()` 提供用于模型识别的 meta 张量；`.state()` 读取普通张量，压缩权重由 `amafloat.load` 持有。

用 `weight_transform` 包装解码权重回调，即可收到 `WeightInfo` 而非调度器条目。`LoraFactor`、`LoraBranch` 和 `add_lora_branches` 支持通过 `cm.set_factors` 随层一起解码的因子。`cm.profile_budget(callback)` 测量一遍并应用其内存预算，`cm.baking` 查看重压缩进度，`cm.reset_weight(name)` 在模型加载器之后恢复卸载占位符。与具体集成相关的钩子和克隆状态应保留在集成内。ComfyUI 节点及其 AmaFloat wheel 都必须包含此 API；只安装节点不会更新旧的 wheel。

如果内存测量器需要在运行前记录基线，使用 `cm.profile_budget(budget_factory=make_meter)`：AmaFloat 在调用 `make_meter` 之前释放常驻权重，并在运行后执行它返回的预算回调。

<a id="reproduce"></a>

## 🔁 复现

SANA，完整流水线（[`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)）：

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

测试方法：

- 提示嵌入只计算一次，因此 GPU 上只有去噪器和 VAE：SANA 的 2.6B Gemma 2 文本编码器无法与它们同时放进 4 GB。Wan 的运行使用随机条件（11 GB 的 UMT5-XXL 编码器在测试机磁盘上放不下），这不影响去噪步骤的开销。
- 每次运行前 GPU 冷却到 ≤ 55 °C，BF16 与 AmaFloat 交错运行。笔记本 GPU 升温时在 12 步内会损失约 ~5 % 的速度，因此 Wan 的步骤时间取自冷却后的 GPU 上连续 12 步，两者顺序相同。
- SANA 的检查点是以 BF16 加载的 fp16 变体：以 BF16 流水线为参考。

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [服务器](serving.md) · [🌐 所有语言](../README.md) · [ComfyUI](comfyui.md) ➡️
