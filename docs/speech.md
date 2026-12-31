# 🗣️ Text to speech

🌐 **English** · [Русский](i18n/ru/speech.md) · [简体中文](i18n/zh-CN/speech.md) · [日本語](i18n/ja/speech.md) · [한국어](i18n/ko/speech.md) · [Español](i18n/es/speech.md) · [Português (Brasil)](i18n/pt-BR/speech.md) · [Français](i18n/fr/speech.md) · [Deutsch](i18n/de/speech.md) · [Italiano](i18n/it/speech.md) · [Türkçe](i18n/tr/speech.md)

AmaFloat speaks with [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts): 10 languages, on a laptop GPU, faster than
real time. With `--hz` the weights stay losslessly compressed in VRAM, and the audio is the same file, byte for byte.

- 🚀 [Start](#start)
- 🛰️ [Server](#server)
- 📊 [Reading the numbers](#numbers)
- 🎯 [Is it the same as the original?](#exact)
- ⚠️ [Limitations](#limitations)

<a id="start"></a>

## 🚀 Start

`pip install -U amafloat` (0.4.0 or newer) installs `amafloat-tts` for Vulkan on Windows and Linux. Faster on NVIDIA under Linux: the CUDA programs in [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz), which need the CUDA 13 libraries.

Runs on CUDA (NVIDIA, fastest) or Vulkan (`--no-default-features --features vulkan` instead of `--features cuda`):

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` lists the voices and languages of a model. Without `-t` the text comes from standard input. `--seed` picks another
reading of the same text; `--temperature 0` always gives the same one.

**A voice from a description.** The 1.7B VoiceDesign model has no ready voices: `--instruct` describes one (`instructions` in the server).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**A copy of a voice.** The Base models (0.6B and 1.7B) speak with the voice of a recording: a .wav file, best 3 to 15 s long.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text` must be exactly what is said in the recording: with a wrong text the model may keep talking without an end (the original does too). Without `--ref-text` only the character of the voice is taken, which is less alike. **Clone only voices you have permission to use.**

**Smaller files (optional).** The model takes 1.73 GB instead of 2.49, and `amafloat decompress` gives the original files back:

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ Server

`amafloat-serve` recognizes a speech model by its `config.json` and serves the OpenAI speech API:

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| Field | Meaning |
| :--- | :--- |
| `input` | The text |
| `voice` | A voice of the model (`GET /v1/audio/voices` lists them) |
| `language` | Default: auto. Not an OpenAI field |
| `instructions` | How to say it, if the model supports it |
| `ref_audio` | For Base models: the recording, a .wav file in base64 or as a `data:` URL. The last one is kept, so the next request with it starts sooner |
| `ref_text` | What is said in the recording, word for word |
| `response_format` | `wav` (default) or `pcm` (16-bit mono, 24 kHz) |
| `stream` | Send the audio while it is being made; on by default for `pcm` |
| `temperature`, `seed` | Sampling; without `seed` every request sounds a little different |

Requests are spoken one at a time; the others wait in the queue. `--api-key`, `--rate-limit`, `--cors-origin` and
`--max-queue` work as for [text models](serving.md).

<a id="numbers"></a>

## 📊 Reading the numbers

Qwen3-TTS 0.6B CustomVoice on an RTX 3050 Laptop 4 GB, through the server:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speech-benchmarks-dark.svg">
  <img src="assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| Weights in VRAM, MiB | 1056 | **725** | −31% |
| Frames per second (real time: 12.5) | 39.5 | **45.4** | ×1.15 |
| Speed of the whole request, × real time | 2.5 | **2.8** | |
| First audio when streaming, ms | 279 | **261** | |

- **1.7B on 4 GB:** Qwen3-TTS 1.7B VoiceDesign does not fit on this card as BF16. With `--hz` its weights take 1982 MiB and it speaks at 1.8× real time. 31 s of speech peaked at 3.6 GB, so nothing else can use much VRAM.
- **1.7B on a T4 (16 GB):** `--hz` takes 1996 MiB for the weights instead of 2910 and speaks at 1.6–2.1× real time, as fast as BF16 or up to 16% slower.
- **Vulkan on the same RTX 3050:** the 0.6B model speaks at 2.2× real time with `--hz` and the 1.7B at 1.5×; the first sound of the 0.6B comes after 0.33 s. `--hz` and BF16 give identical audio there too. Tested on NVIDIA; an Intel UHD iGPU works but is about 14× slower than real time; not tested on AMD yet.
- **Weights** are those of the two decoders. The audio decoder adds its own (float32), and the text embeddings stay in host
  RAM (659 MiB).
- **Long texts fit:** 51 s of speech peaked at 2.6 GB of VRAM with `--hz`.

<a id="exact"></a>

## 🎯 Is it the same as the original?

`--hz` and BF16 give identical audio, for every model here (the 1.7B ones were compared on a T4). Against the original PyTorch code we fed the same codes to both (an English and a Russian
sentence, 60 frames each) and measured the distance to the original in float32:

| Distance to the original in float32 | Original in BF16 | AmaFloat |
|---|---:|---:|
| Main decoder, KL divergence (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Code predictor, KL divergence (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Audio from the same codes, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

So AmaFloat is closer to float32 than the original in BF16; for the audio that is because the audio decoder stays in float32 here.
Generated freely, the two still read a sentence differently, as two takes of the same voice do: rounding changes one code, and
the rest follows from it.

**Voice cloning.** From the same recording AmaFloat gets the same codes as the original in float32 (100% / 99.95%). The original in BF16 gets only half of them, because rounding changes the finer ones. Over 10 readings of one sentence the speech is as long as the original's: 79 to 88 frames against 75 to 94.

<a id="limitations"></a>

## ⚠️ Limitations

- CUDA or Vulkan (no Metal yet), one GPU; not with `--kvz`, `--spec`, `--offload`, `--bit-split` or `--parallel`.
- Voice cloning takes .wav files up to 60 s; convert others with `ffmpeg -i IN OUT.wav`.
- No mp3 or opus output, and no `speed`.
