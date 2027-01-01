🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · **简体中文** · [日本語](../ja/vllm.md) · [한국어](../ko/vllm.md) · [Español](../es/vllm.md) · [Português (Brasil)](../pt-BR/vllm.md) · [Français](../fr/vllm.md) · [Deutsch](../de/vllm.md) · [Italiano](../it/vllm.md) · [Türkçe](../tr/vllm.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页是译文。若与[英文原文](../../vllm.md)不一致,以原文为准。

---

# ⚡ 在 vLLM 中使用 AmaFloat 模型

`amafloat-torch` 是一个 [vLLM](https://github.com/vllm-project/vllm) 插件：vLLM 直接读取 `.amaf` 模型。输出与
BF16 模型逐位一致。

- 🚀 [开始](#start)
- 🎛️ [两种模式](#modes)
- 📊 [如何读这些数字](#numbers)
- ⚙️ [工作原理](#how)
- ⚠️ [限制](#limitations)

<a id="start"></a>

## 🚀 开始

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM 会自己找到插件，不需要任何参数。在 Python 中：

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ 两种模式

| | 默认 | `--quantization amafloat` |
|---|---|---|
| 显存中的权重 | BF16，加载时解码一次 | 压缩状态，每次使用前解码 |
| 输出 | 与 BF16 相同 | 与 BF16 相同 |
| 速度 | 与 BF16 相同 | 较低；低多少取决于 GPU、模型和批大小 |
| 显存 | 与 BF16 相同 | 线性层约占 70% |
| 适用场景 | 模型放得下时 | BF16 放不下时 |

`--quantization amafloat` 也适用于普通的 BF16 / FP16 模型。`--load-format amafloat` 即使模型旁边还有
`.safetensors`、`.bin` 或 `.pt` 文件，也读取 `.amaf` 文件；不加该参数时使用那些文件。

<a id="numbers"></a>

## 📊 如何读这些数字

RTX 3050 Laptop 4 GB，vLLM 0.36.0，启用 `torch.compile` 和 CUDA graphs，贪心解码，每个请求生成 128 个 token，
总 tok/s，每种模式运行一次。Qwen3-0.6B：

| | BF16 | `.amaf`，默认 | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| 模型占用显存，GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 个请求 | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 个请求 | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 个请求 | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 个请求 | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| 首个 token，851 token 的提示，ms | 96.7 | 97.6 | | 112.2 | |

- **输出相同：** 两种模式下，6 个提示 × 64 个 token 的 token 和对数概率都与 BF16 完全一致。
- **速度：** 默认模式下，加载完成后它就是 BF16 模型；1% 在单次运行的波动范围内。压缩模式每一步把每个权重解码一次。
  代价取决于 GPU；这些比值来自一张小显卡。
- **内存：** 压缩层占 BF16 的 70%。嵌入层仍是 BF16，而在这么小的模型里它占整体很大一部分，所以总量缩小得较少。

**当 BF16 放不下时：** LFM3-1.7B 的 BF16 版本在同一张 4 GB 显卡上启动时就显存不足。压缩后占 2.58 GiB，
1 / 2 / 4 个请求时为 18.5 / 35.0 / 69.2 tok/s。vLLM 0.36.0 在确定 KV 缓存大小时会保留 1 GiB 空闲显存，在这里太多了；
本次运行的设置如下：

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ 工作原理

插件只使用 vLLM 的注册函数；vLLM 本身没有任何补丁。

- **默认：** 模型加载器解码 `.amaf` 文件，把原始张量交给 vLLM，因此 vLLM 照常进行融合和分片。此后它就是普通模型。
- **`--quantization amafloat`：** 一个层一旦完整，就为 GPU 压缩，解码一次并与原始数据比对。同一时刻只有一个层是未压缩的，
  所以整个 BF16 模型不需要放得下。每次使用前，该层被解码到所有层共享的一个缓冲区中，再由 vLLM 自己的矩阵乘法在其上运行。

<a id="limitations"></a>

## ⚠️ 限制

- 已在 vLLM 0.36.0、单张 NVIDIA GPU 上测试。张量并行、LoRA、sleep mode 和权重重载未测试。
- 使用 `--quantization amafloat` 时，嵌入层、与之绑定的输出头以及 MoE 模型的专家保持 BF16。因此 Qwen4-35B-A3B 这类
  MoE 模型几乎省不下什么；对它们请使用 [`amafloat-serve`](serving.md)。
- 已量化模型（FP8、GPTQ、AWQ）的 `.amaf` 文件应当用 vLLM 针对它们的方法加载；这一点未测试。
