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

需要 NVIDIA GPU 和 CUDA 构建：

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
- **权重**只计两个解码器。音频解码器另有自己的权重（float32），文本嵌入留在内存中（659 MiB）。
- **长文本放得下：** 使用 `--hz` 生成 51 秒语音，显存峰值为 2.6 GB。

<a id="exact"></a>

## 🎯 与原版一致吗？

`--hz` 与 BF16 的音频完全相同。为了与原始 PyTorch 代码比较，我们向两者输入相同的编码（英语和俄语各一句，每句 60 帧），并测量与 float32 原版的距离：

| 与 float32 原版的距离 | BF16 原版 | AmaFloat |
|---|---:|---:|
| 主解码器，KL 散度（en / ru） | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| 编码预测器，KL 散度（en / ru） | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| 相同编码生成的音频，SNR（en / ru） | 36 / 35 dB | **67 / 66 dB** |

因此 AmaFloat 比 BF16 原版更接近 float32；音频方面是因为这里的音频解码器保持 float32。自由生成时，两者读同一句话仍会不同，就像同一个声音录了两遍：舍入改变了一个编码，后面的也随之改变。

<a id="limitations"></a>

## ⚠️ 限制

- 仅支持 CUDA 和单个 GPU；不能与 `--kvz`、`--spec`、`--offload`、`--bit-split` 或 `--parallel` 同用。
- 暂不支持 Base 模型（声音克隆）。
- 不支持 mp3 或 opus 输出，也不支持 `speed`。
