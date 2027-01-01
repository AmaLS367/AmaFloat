🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · **简体中文** · [日本語](../ja/modifications.md) · [한국어](../ko/modifications.md) · [Español](../es/modifications.md) · [Português (Brasil)](../pt-BR/modifications.md) · [Français](../fr/modifications.md) · [Deutsch](../de/modifications.md) · [Italiano](../it/modifications.md) · [Türkçe](../tr/modifications.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页是译文。若与[英文原文](../../modifications.md)不一致,以原文为准。

---

# 🧩 压缩模型的 LoRA 及其他修改

[快速开始](#quick-start) · [支持的内容](#what-is-supported) · [合并还是叠加层？](#merge-or-overlay) · [组合](#combining) · [结果](#results) · [Python 与 Rust](#python-and-rust) · [会被拒绝的情况](#what-is-refused) · [内部机制](#under-the-hood)

把 LoRA、DoRA 或 Heretic 编辑**直接应用到 `.amaf` 模型**上。AmaFloat 一次解码一个张量，在 GPU 上以 float32 修改它，
舍入回它自己的 dtype 并重新编码。模型从不解包，原始文件只被读取，修改没有触及的每个权重都保持原来的位。

> [!TIP]
> **一句话：** `amafloat mod merge model/ new-model/ -m my-lora` 写出一个新模型；
> `amafloat mod overlay model/ my-overlay/ -m my-lora` 把改动放在模型旁边，大小等于 LoRA 本身。

<a id="quick-start"></a>

## 🚀 快速开始

```bash
# What would change, does it fit, how much disk does a merge need? Writes nothing.
amafloat mod info ./qwen3-amaf -m ./my-lora

# A new .amaf model
amafloat mod merge ./qwen3-amaf ./qwen3-styled -m ./my-lora@0.8

# Or an overlay: the model stays as it is
amafloat mod overlay ./qwen3-amaf ./styled -m ./my-lora@0.8
amafloat run ./qwen3-amaf --overlay ./styled      # serve and benchmark take it too

# Change an overlay later
amafloat mod list ./styled
amafloat mod set ./styled my-lora --scale 0.5     # or --off, --on
```

修改写作 `[类型:]路径[@比例]`。路径是一个文件，或 PEFT 保存的那种目录。比例默认为 1：即按发布时的原样应用。

<a id="what-is-supported"></a>

## 📋 支持的内容

| 修改类型 | 自动识别 | 文件 | 对照验证 |
| :--- | :---: | :--- | :--- |
| **LoRA** | 是 | PEFT、diffusers、kohya / ComfyUI 的键名 | PEFT 0.22：位完全相同 |
| **rsLoRA** | 是（`use_rslora`） | PEFT | PEFT 0.22：位完全相同 |
| **DoRA** | 是 | PEFT（`lora_magnitude_vector`）、`dora_scale` | PEFT 0.22：BF16 位完全相同，FP16 末位最多差 1 |
| **IA³** | 是 | PEFT | PEFT 0.22：位完全相同 |
| **Heretic** | 是 | `edit_basis.safetensors` | 发布者的 `apply_edit_basis.py`，在 Qwen4-35B-A3B 上（[结果](#results)） |
| **Delta** | 否：`delta:路径` | 要相加的张量，使用模型中的名称（也支持 `.diff`、`.diff_b`） | 直接算术 |
| **Replacement** | 否：`replace:路径` | 新值，使用模型中的名称；只要是模型的 dtype 即可 | 逐字节 |

它们都可以读取 `.safetensors`，也可以读取 `.amaf` 文件。

- 🧱 **层：** 线性层、嵌入层和卷积层，GPT-2 的 `Conv1D`（`fan_in_fan_out`），训练过的 bias、`modules_to_save`、
  `rank_pattern` 和 `alpha_pattern`。
- 🧠 **MoE：** 针对整叠专家的适配器（PEFT `target_parameters`），以及针对单个专家的适配器
  （`experts.17.down_proj`），即使模型把所有专家存在一个张量里，或把 gate 与 up 投影融合在一起。
- 🖼️ **任意模型：** 由张量名称和形状决定，而不是架构。文本模型可匹配其多模态版本
  （`model.layers…` 和 `model.language_model.layers…`），扩散模型的前缀也能识别。
- 🔢 **Dtype：** BF16、FP16 和 F32 权重。量化权重只能整体替换。

<a id="merge-or-overlay"></a>

## ⚖️ 合并还是叠加层？

| | 合并（merge） | 叠加层（overlay） |
| :--- | :--- | :--- |
| 产物 | 一个新的 `.amaf` 模型 | 一个包含修改文件的小目录 |
| 磁盘 | 含有改动张量的每个分片整体重写；其余为硬链接 | 修改文件的大小 |
| 推理 | 与任何模型相同 | 速度和位都与合并后的模型相同 |
| 加载 | 与任何模型相同 | 每次加载时计算这些编辑 |
| 可用于 | 一切能读取 `.amaf` 的地方 | `run`、`serve`、`benchmark` 和 `amafloat.AmafFile` |

> [!NOTE]
> **硬链接：** 未改动的分片是磁盘上同一个文件的两个名字。任一模型都可以放心删除；不要原地编辑这些文件。
> `--copy` 会生成独立副本。

> [!NOTE]
> **来自 SSD 的专家**（[笔记本上的 Qwen4](big-models-laptop.md#qwen4)）：带叠加层的首次运行会把改动过的专家写入
> `<专家文件>.overlay`，每个叠加层和比例写一次。下一个叠加层会替换该文件。

叠加层记得自己是为哪个模型制作的，会拒绝其他模型，即使形状相同。合并叠加层用
`amafloat mod merge model/ out/ --overlay ./styled`。

<a id="combining"></a>

## 🔗 组合

重复使用 `-m`。修改**按给出的顺序**应用，每个都作用于前面修改的结果，最后只舍入一次。

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**比例的含义：** LoRA、delta 以及 Heretic 编辑的强度都乘以它。IA³ 因子从 1 过渡到它自身的值。对 DoRA 和
replacement，它是从旧权重到新权重所走的比例。为 0 时什么都不变。

<a id="results"></a>

## 📊 结果

**Qwen4-35B-A3B Heretic**，在配备 RTX 3050 4 GB、16 GB 内存和 NVMe SSD 的笔记本上：1466 个张量中有 52 个改变，
涉及 33 个分片中 17 个分片的 14.4 GB BF16 权重。

| | 合并 | 叠加层 |
| :--- | ---: | ---: |
| 制作时间 | 68.9 s（其中 19.9 s 用于回读结果） | 不到 0.1 s |
| 磁盘新增数据 | 37 GB：17 个分片整体写出，其中改动 9.7 GB；16 个为硬链接 | 0.7 MB，专家从 SSD 流式读取时另加 9.8 GB 改动专家 |
| 内存峰值（匿名） | 1.1 GB | – |
| 编辑所用显存 | 384 MiB | 384 MiB |
| 专家在 SSD 上时的加载 | – | 46 s，首次 89 s；基础模型 34 s |
| 专家在 SSD 上时的解码 | – | 6.97 和 6.99 tok/s；基础模型 6.88 和 6.94 |

**与发布者脚本对比**，在三个分片上（12.3 亿个改动权重）：99.967 % 的 BF16 值相同。其余是舍入差异：

| 与精确（float64）算术对比，抽样某一层的专家 | 舍入到另一侧的值 |
| :--- | ---: |
| **AmaFloat，CPU 和 CUDA** | **0.0013 %** |
| CUDA 上的 `apply_edit_basis.py` | 0.0051 % |
| CPU 上的 `apply_edit_basis.py` | 0.0338 % |

**如何读这些数字**

- 🎯 **脚本连自己的位都无法复现：** 它在 CPU 和 CUDA 上的结果有 0.035 % 的值不同。
- 🔒 **其他内容完全不动。** 另外 1414 个张量保持原有的编码字节，源文件在前后做过比对。
- ⚡ **编辑本身在 RTX 3050 上达到 1.4 GB/s。** 合并的一半时间花在编码新权重和写盘上。
- 🚀 **推理零代价：** 叠加层在权重加载时修改它们，内核照常运行。在六个架构族的合成模型上，叠加层的 logits
  与合并模型逐位一致。

<a id="python-and-rust"></a>

## 🐍 Python 与 Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

对大模型的单个分片，请传入 `model=<目录>`：修改会对照它的全部张量进行检查。
要在运行中的扩散流水线里切换 LoRA，请使用 [`amafloat.load_lora`](diffusion.md)。

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**自定义格式**实现 `Format`：读取自己的文件，用少数几种操作描述改动（加低秩乘积、投影、保持或设定范数、缩放行、
相加、替换、混合），或者自带一种操作。通过 `Registry::default().with(MyFormat)` 传入。编解码器和 GPU 代码无需改动。

<a id="what-is-refused"></a>

## 🚫 会被拒绝的情况

没有任何东西会被静默跳过。出现以下情况时，AmaFloat 停止、列出张量名，且不留下半成品：

- 文件中的某个键在模型里没有位置，或可能对应多个张量；
- 形状、秩或配置字段不匹配；
- 某个权重会变成无穷大或 NaN；
- 磁盘没有足够空间存放结果。

不支持：LoHa、LoKr、OFT、VeRA、trainable tokens、带中间张量的 LoCon、用 PiSSA、OLoRA、CorDA、LoftQ 或 LoRA-GA
初始化的适配器（它们还会改动基础权重）、层复制，以及 pickle 文件（`adapter_model.bin`）。叠加层无法改动
Gemma 4 的逐层嵌入表，因为它是从文件中逐行读取的：请改用合并。

> [!IMPORTANT]
> 适配器并不记录它是在哪些权重上训练的。名称、形状和配置会被检查，基础模型名会显示出来，但为同一架构的另一个
> 微调版本训练的 LoRA 同样能套上。

<a id="under-the-hood"></a>

## 🔍 内部机制

- **合并**把未改动张量的编码字节原样复制到一个完成后才命名的文件中，然后回读结果：改动过的张量必须解码出计算值，
  其余必须是相同的字节。`--no-verify` 跳过这一步。
- **内存：** 张量按可放入空闲显存的块进行编辑（`--vram` 设定上限）。没有 CUDA 构建、没有 GPU 或显存不足时，
  由 CPU 完成同样的工作（`--device cpu`）。
- **CPU 和 CUDA 给出相同的位。** 每个求和的顺序和精度都是固定的，所以一台机器上的合并等于另一台上的叠加层。
- **CUDA** 需要从源码构建：`cargo build --release -p amafloat-cli --features cuda`。`amafloat` wheel 在 CPU 上编辑，`amafloat-torch` 两者皆可。
- `python scripts/verify_mods.py` 可复现与 PEFT 的对比。
