🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · **简体中文** · [日本語](../ja/speech.md) · [한국어](../ko/speech.md) · [Español](../es/speech.md) · [Português (Brasil)](../pt-BR/speech.md) · [Français](../fr/speech.md) · [Deutsch](../de/speech.md) · [Italiano](../it/speech.md) · [Türkçe](../tr/speech.md)

[概览](README.md) · [命令行](cli.md) · [服务器](serving.md) · [扩散模型](diffusion.md) · [ComfyUI](comfyui.md) · [旧款 GPU](older-gpus.md) · [隐藏的量化](hidden-quantization.md) · [任意位宽与 8 位](varbit-and-8bit.md) · [模型基准测试](model-benchmarks.md) · [社区基准测试](community-benchmarks.md)

> 本页是译文。若与[英文原文](../../speech.md)不一致,以原文为准。

---

# 🗣️ 文本转语音

AmaFloat 使用 [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) 说话：支持 10 种语言，在笔记本 GPU 上快于实时。使用 `--hz` 时，权重在显存中保持无损压缩，生成的音频文件逐字节相同。

- 🚀 [开始](#start)
- 🛰️ [服务器](#server)
- 📊 [解读数据](#numbers)
- 🎯 [与原版一致吗？](#exact)
- ⚠️ [限制](#limitations)

<a id="start"></a>

## 🚀 开始

`pip install -U amafloat`（0.4.0 或更高版本）会在 Windows 和 Linux 上安装 Vulkan 版 `amafloat-tts`。在 Linux 的 NVIDIA 显卡上，[`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz) 中的 CUDA 程序更快，需要 CUDA 13 库。

可在 CUDA（NVIDIA，最快）或 Vulkan（用 `--no-default-features --features vulkan` 代替 `--features cuda`）上运行：

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` 列出模型的声音和语言。不带 `-t` 时从标准输入读取文本。`--seed` 会得到同一文本的另一种读法；`--temperature 0` 每次结果都相同。

**用描述生成声音。** 1.7B VoiceDesign 模型没有现成的声音：用 `--instruct` 描述声音（服务器中为 `instructions`）。

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**克隆声音。** Base 模型（0.6B 和 1.7B）用录音中的声音说话：录音为 .wav 文件，最好长 3 到 15 秒。

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text` 必须与录音中所说的内容完全一致：文本有误时，模型可能一直说个不停（原版也是如此）。不加 `--ref-text` 时只取声音的特征，相似度较低。**请只克隆你已获授权使用的声音。**

**更小的文件（可选）。** 模型占用 1.73 GB 而不是 2.49 GB，`amafloat decompress` 可还原原始文件：

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ 服务器

`amafloat-serve` 通过 `config.json` 识别语音模型，并提供 OpenAI 语音 API：

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| 字段 | 含义 |
| :--- | :--- |
| `input` | 文本 |
| `voice` | 模型的声音（`GET /v1/audio/voices` 可列出） |
| `language` | 默认 auto。OpenAI 没有此字段 |
| `instructions` | 说话方式，仅在模型支持时有效 |
| `ref_audio` | 用于 Base 模型：录音，base64 编码的 .wav 文件或 `data:` URL。最近一次的录音会被保留，下次使用同一录音时开始得更快 |
| `ref_text` | 录音中所说的内容，一字不差 |
| `response_format` | `wav`（默认）或 `pcm`（16 位单声道，24 kHz） |
| `stream` | 边生成边发送音频；`pcm` 默认开启 |
| `temperature`, `seed` | 采样；不设 `seed` 时每次请求听起来略有不同 |

请求逐个处理，其余在队列中等待。`--api-key`、`--rate-limit`、`--cors-origin` 和 `--max-queue` 的用法与[文本模型](serving.md)相同。

<a id="numbers"></a>

## 📊 解读数据

Qwen3-TTS 0.6B CustomVoice，RTX 3050 Laptop 4 GB，通过服务器测得：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| 显存中的权重，MiB | 1056 | **725** | −31% |
| 每秒帧数（实时：12.5） | 39.5 | **45.4** | ×1.15 |
| 整个请求的速度，× 实时 | 2.5 | **2.8** |  |
| 流式传输时的首段音频，ms | 279 | **261** |  |

- **4 GB 上的 1.7B：** Qwen3-TTS 1.7B VoiceDesign 以 BF16 运行时放不进这张显卡。使用 `--hz` 时权重占 1982 MiB，速度为实时的 1.8 倍。生成 31 秒语音时显存峰值为 3.6 GB，因此其他程序不能占用太多显存。
- **T4（16 GB）上的 1.7B：** 使用 `--hz` 时权重占 1996 MiB 而不是 2910 MiB，速度为实时的 1.6–2.1 倍，与 BF16 相同或最多慢 16%。
- **同一块 RTX 3050 上的 Vulkan：** 使用 `--hz` 时 0.6B 模型的语速为实时的 2.2 倍，1.7B 为 1.5 倍；0.6B 的首个声音在 0.33 秒后出现。`--hz` 与 BF16 的音频在这里同样完全一致。已在 NVIDIA 上测试；Intel UHD 核显可以运行，但比实时慢约 14 倍；尚未在 AMD 上测试。
- **权重**只计两个解码器。音频解码器另有自己的权重（float32），文本嵌入留在内存中（659 MiB）。
- **长文本放得下：** 使用 `--hz` 生成 51 秒语音，显存峰值为 2.6 GB。

<a id="exact"></a>

## 🎯 与原版一致吗？

对本页的所有模型，`--hz` 与 BF16 生成的音频完全相同（1.7B 模型在 T4 上比较）。为了与原始 PyTorch 代码比较，我们向两者输入相同的编码（英语和俄语各一句，每句 60 帧），并测量与 float32 原版的距离：

| 与 float32 原版的距离 | BF16 原版 | AmaFloat |
|---|---:|---:|
| 主解码器，KL 散度（en / ru） | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| 编码预测器，KL 散度（en / ru） | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| 相同编码生成的音频，SNR（en / ru） | 36 / 35 dB | **67 / 66 dB** |

因此 AmaFloat 比 BF16 原版更接近 float32；音频方面是因为这里的音频解码器保持 float32。自由生成时，两者读同一句话仍会不同，就像同一个声音录了两遍：舍入改变了一个编码，后面的也随之改变。

**声音克隆。** 对同一段录音，AmaFloat 得到的编码与 float32 的原版相同（100% / 99.95%）。BF16 的原版只能得到其中一半，因为舍入会改变较细的编码。同一句话读 10 遍，语音长度与原版相当：79 到 88 帧，原版为 75 到 94 帧。

<a id="limitations"></a>

## ⚠️ 限制

- 支持 CUDA 或 Vulkan（暂不支持 Metal），单个 GPU；不能与 `--kvz`、`--spec`、`--offload`、`--bit-split` 或 `--parallel` 同用。
- 声音克隆只接受不超过 60 秒的 .wav 文件；其他格式可用 `ffmpeg -i IN OUT.wav` 转换。
- 不支持 mp3 或 opus 输出，也不支持 `speed`。
