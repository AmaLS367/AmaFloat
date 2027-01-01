🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · **简体中文** · [日本語](../ja/qwen4-laptop.md) · [한국어](../ko/qwen4-laptop.md) · [Español](../es/qwen4-laptop.md) · [Português (Brasil)](../pt-BR/qwen4-laptop.md) · [Français](../fr/qwen4-laptop.md) · [Deutsch](../de/qwen4-laptop.md) · [Italiano](../it/qwen4-laptop.md) · [Türkçe](../tr/qwen4-laptop.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页是译文。若与[英文原文](../../big-models-laptop.md#qwen4)不一致,以原文为准。

---

# 💻 在 4 GB 笔记本上运行 Qwen4-35B-A3B

[结果](#results) · [运行](#run-it) · [工作原理](#under-the-hood) · [提速靠什么](#what-made-it-faster) · [限制](#limitations)

一个 35B 的混合专家模型(**BF16 下 114 GB**),在配备 **RTX 3050 4 GB** 和 **16 GB 内存**的笔记本上解码速度**约 7 token/s**。不做量化:每个权重都保持其 BF16 值。显存和内存放不下的部分,在模型运行时从 SSD 读取。

> [!NOTE]
> 此模式从 NVMe SSD 流式读取路由专家。需要从源码进行 CUDA 构建和一块 NVIDIA GPU。如果主机内存足以容纳全部专家,请改用 [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram):速度快得多。

<a id="results"></a>

## 📊 结果

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="RTX 3050 4 GB 笔记本上 Qwen4-35B-A3B 在每项优化后的解码速度:从 3.85 到 7.07 token/s" width="900">
</picture>

RTX 3050 Laptop 4 GB(PCIe 4.0 x8)、Intel Core i5-11400H、16 GB 内存、Kingston NV3 1 TB NVMe、Linux。`.amaf` 权重加 `--hz`,上下文 1024,专家占用 8000 MiB 内存和 400 MiB 显存。

| 阶段 | 解码,tok/s |
| :--- | ---: |
| 专家从 SSD 读入内存,GPU 经 PCIe 读取 | 3.85 |
| + 猜测下一层的专家并提前读取 | 4.32 |
| + 热门专家经 DMA 复制到显存 | 6.1–6.3 |
| + 队列中一次只放一个猜测的复制 | 6.6 |
| + 每层猜测 6 个专家而不是 8 个 | **7.07** |

**如何解读数字**

- 🎯 **各阶段输出文本完全相同。** 放置、猜测和复制顺序只改变字节*何时*到达。
- 🏆 **7.07 是最好的一次**(27 token 提示之后生成 127 token)。启用让笔记本更凉快的等待休眠后,预期约 6.7。
- ⏳ **启动:**加载 34 s。第一版中 27 token 的提示需 6.1 s。
- 📚 **长提示:**读取 3878 token 需 17.6 s(220 tok/s),10477 token 需 55 s(190 tok/s,上下文 10752,专家使用 6000 MiB 内存和 104 MiB 显存)。
- 📦 **磁盘:**72 GiB 的 `.amaf` 检查点,外加 44.8 GB 的专家文件,只写一次,约 100 s。

<a id="run-it"></a>

## 🚀 运行

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # 显示所选设置和命令
python3 scripts/run_qwen4.py               # 交互式聊天
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) 会查看空闲显存和内存,在专家放不下时选择 SSD 模式,确定两级缓存的大小,并在缺少二进制文件时进行构建。在这台笔记本上,它选择 4096 token 上下文加 `--kvz`,专家占用 8448 MiB 内存和 320 MiB 显存。上面的速度是用下面的手动设置测得的,而不是启动脚本的设置:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> 请先关闭浏览器和其他使用 GPU 的程序。引擎在专家缓存之外需要约 3.3 GB 显存,每腾出 1 GB 内存可多容纳约 230 个专家。

<a id="under-the-hood"></a>

## ⚙️ 工作原理

### 为什么能放得下

模型有 40 层:30 层使用 Gated DeltaNet(固定大小的循环状态),10 层使用 QSA 稀疏注意力。每层有 256 个专家,而一个 token **每层只用其中 8 个**:10240 个中的 320 个,约 1.4 GB。因此每个 token 都需要的部分留在 GPU 附近,专家则按需搬运。

| 数据 | 大小 | 存放位置 |
| :--- | ---: | :--- |
| 共享权重、循环状态、缓冲区、CUDA 上下文 | ~2.6 GB | VRAM |
| 输出头(`lm_head`) | ~0.7 GB | VRAM |
| 10 个注意力层的 KV 缓存 | < 0.1 GB | VRAM |
| 最热的约 90 个专家 | 400 MiB | VRAM |
| 次热的约 1800 个专家(18 %) | 8000 MiB | 页锁定内存 |
| 全部 10240 个专家 | 44.8 GB | SSD(专家文件) |
| 词嵌入、n-gram 表(约 40 GB) | 仅需要的行 | 从检查点读取 |

### 更小的专家:`--hz`

每个专家矩阵被拆成两部分:每个 BF16 权重的高位(符号、指数、尾数高位)用 Huffman 编码,低位原样存储。GPU 在矩阵向量乘法内部完成解码。这是无损的,专家缩小到 BF16 大小的 **73 %**:从 SSD 读得更少,经 PCIe 传得更少。

### 专家文件

首次使用时,专家会一次性写入单独的文件,布局与 GPU 读取的一致,每个专家位于 4096 字节对齐的偏移处。加载一个专家只需一次 `O_DIRECT` 读取,直接进入页锁定槽位,绕过操作系统的页缓存。该文件与其检查点和布局绑定,每个专家在首次读取时用 CRC-32 校验。

### 一个会停下来提问的内核

整个 token 在一个持久化 CUDA 内核中完成。在某层的路由器运行之前,内核无法知道该层需要哪些专家,因此它通过映射的主机内存中的邮箱与 CPU 通信:

```mermaid
sequenceDiagram
    participant G as GPU 内核
    participant C as CPU
    participant S as SSD
    G->>G: 运行本层路由器,选出 8 个专家
    G->>C: 邮箱:这 8 个,以及对下一层的猜测
    C->>S: 读取内存中缺少的专家
    C->>G: DMA 到显存,然后回复 8 个地址
    C-->>S: 同时读取猜测的专家
    G->>G: 计算专家,进入下一层
```

由于槽位可能在内核仍在运行时被重新填充,内核绕过 L1 缓存读取专家权重,并且读取某槽位的那一步内绝不重用该槽位。

### 两级缓存,一条规则

内存槽位和显存槽位都保留**使用最多、且近期使用权重更高**的专家(每个 token 衰减 0.98)。一段对话会反复选择相同的专家,因此缓存很快就热起来。

### 猜测下一层

某层选出专家后,内核立即在当前的隐藏状态上(尚未加上本层专家的结果)运行**下一层的路由器**(思路来自 MIT 许可的项目 moepath)。GPU 还在计算时,CPU 就开始读取这些专家。

猜测只影响时间。计算什么由真正的路由器决定;猜错只是多读了一次。需要的读取总是排在猜测之前,尚未开始的猜测读取会被取消。这也是为什么 8 个里只猜 6 个:可能性最低的那些经常猜错,还会占用本该给正确专家的 SSD 和 PCIe 时间。

### n-gram 嵌入与词嵌入

Qwen4 在第 2 层加入哈希 2-gram 和 3-gram 查表:每个 token 从约 40 GB 的表中取 16 行。这些表从不整体加载。CPU 从映射的检查点读取这 16 行,只解码包含它们的 `.amaf` 块。词嵌入也一样,每个 token 读一行(`AMAF_Q4_EMBED_HOST=1`),可省出近 1 GB 显存。

### 长提示

64 token 及以上的提示逐层处理:数千个 token(一遍)全部通过一层后才开始下一层,因此每个专家每遍读取一次,而不是每个 token 读取一次。在此期间,专家缓存的显存(更长的提示还包括 `lm_head` 的显存)借给缓冲区,之后收回。

### 让笔记本保持凉爽

等待时两边都不会满功率空转:内核每 10 µs 轮询邮箱,CPU 线程每 20 µs 轮询一次(`AMAF_Q4_SSD_NAP`)。在一次对比中,CPU 功耗从 19 W 降到 16–17.5 W、温度从 72 降到 63–68 °C,GPU 从 36 W 降到 33–35 W,代价是 0–3 % 的速度。

<a id="what-made-it-faster"></a>

## 🔬 提速靠什么

在 4.3 tok/s 时,瓶颈不是 SSD,而是 GPU 经 PCIe 从内存读取专家,约 8 GB/s。DMA 复制可达 12.4 GB/s,而且可以赶在需要它的层之前进行,所以小小的显存缓存帮助很大。在 7 tok/s 时一个 token 约 141 ms:**67 ms 等 SSD,36 ms 等复制**,其余是计算。

| 尝试过的做法 | 结果 |
| :--- | :--- |
| 每层猜测 4 / 6 / 8 / 12 / 16 个专家 | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| 在内核的每个屏障处休眠而非忙等 | 速度相同,功耗低 1.3 W |
| 其他缓存淘汰规则(LRU、其他衰减) | SSD 读取量相差约 10 % 以内 |
| 进一步压缩专家 | 除 `--hz` 已利用的部分外,未发现其他结构 |

<a id="limitations"></a>

## ⚠️ 限制

- 🔒 **仅限 CUDA、单 GPU。** 不支持 Vulkan、Metal、`--gpus` 和 `--expert-cache`。
- 🚫 **无推测解码:**专家在 SSD 上时 `--spec` 和 `--dflash` 不可用。
- 🔍 **精确性:**流式读取已在 `qwen4-tiny` 和一个合成模型上与内存内运行逐位比对。35B 本身的 logits 尚未与参考结果比较。
- 📝 **批量提示**得到的 logits 与逐 token 处理略有差异,无论是否流式读取。要比较两次运行,请设置相同的 `AMAF_PREFILL_T`,或 `AMAF_PREFILL=0`。
- 🌡️ **SSD 速度很重要。** 过热降速的硬盘会拖慢解码。

## 🎛️ 设置

| 变量 | 默认值 | 含义 |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | 关 | 专家文件;首次使用时写入 |
| `AMAF_Q4_SSD_RAM` | 6144 | 专家用的页锁定内存(MiB) |
| `AMAF_Q4_SSD_VRAM` | 0 | 专家用的显存(MiB) |
| `AMAF_Q4_EMBED_HOST` | 0 | 词嵌入留在检查点中 |
| `AMAF_Q4_HEAD_HOST` | 0 | 将 `lm_head` 放在内存:省约 0.7 GB 显存,但更慢 |
| `AMAF_Q4_SSD_GUESS` | 1 | 提前读取下一层的专家 |
| `AMAF_Q4_SSD_GUESS_K` | 6 | 猜测多少个 |
| `AMAF_Q4_SSD_THREADS` | 4 | 读取线程数 |
| `AMAF_Q4_SSD_NAP` | 20 | CPU 轮询间隔(µs);0 为忙等 |
| `AMAF_Q4_PROFILE` | 关 | 打印各操作耗时 |

## 📐 测试方法

- ⏱️ **解码速度**为提示之后的贪心解码,在同一台机器上,`--hz`,上下文 1024。前两个阶段使用的构建比后三个更早。
- 🔁 **多次运行间的波动**为几个百分点;这个量级的差异不算结果。
- 🌡️ 运行前让笔记本冷却。

## 🔁 复现

```bash
AMAF_Q4_SSD_GUESS=0 ...            # 不猜测(第一阶段,同时设 AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # 专家经 PCIe 读取
AMAF_Q4_SSD_GUESS_K=8 ...          # 8 个全猜
```

把它们加在[运行](#run-it)中命令的前面,并加上 `--max-tokens 128`。图表由 `python3 scripts/render_benchmarks.py` 从 [`assets/benchmarks.json`](../../assets/benchmarks.json) 生成。
