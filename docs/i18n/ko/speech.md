🌐 [English](../../../docs/speech.md) · [Русский](../ru/speech.md) · [简体中文](../zh-CN/speech.md) · [日本語](../ja/speech.md) · **한국어** · [Español](../es/speech.md) · [Português (Brasil)](../pt-BR/speech.md) · [Français](../fr/speech.md) · [Deutsch](../de/speech.md) · [Italiano](../it/speech.md) · [Türkçe](../tr/speech.md)

[개요](README.md) · [명령줄](cli.md) · [서버](serving.md) · [디퓨전](diffusion.md) · [ComfyUI](comfyui.md) · [구형 GPU](older-gpus.md) · [숨은 양자화](hidden-quantization.md) · [임의 비트 폭과 8비트](varbit-and-8bit.md) · [모델 벤치마크](model-benchmarks.md) · [커뮤니티 벤치마크](community-benchmarks.md)

> 이 문서는 번역본입니다. [영어 원문](../../speech.md)과 다르면 원문이 맞습니다.

---

# 🗣️ 음성 합성

AmaFloat는 [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts)로 말합니다. 10개 언어를 지원하고, 노트북 GPU에서 실시간보다 빠릅니다. `--hz`를 쓰면 가중치가 VRAM에서 무손실 압축 상태로 유지되며, 오디오 파일은 바이트 단위로 같습니다.

- 🚀 [시작하기](#start)
- 🛰️ [서버](#server)
- 📊 [수치 읽는 법](#numbers)
- 🎯 [원본과 같은가?](#exact)
- ⚠️ [제한 사항](#limitations)

<a id="start"></a>

## 🚀 시작하기

`pip install -U amafloat`(0.4.0 이상)로 Windows와 Linux에 Vulkan용 `amafloat-tts`가 설치됩니다. Linux의 NVIDIA에서는 [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz)의 CUDA 프로그램이 더 빠르며 CUDA 13 라이브러리가 필요합니다.

CUDA(NVIDIA, 가장 빠름) 또는 Vulkan(`--features cuda` 대신 `--no-default-features --features vulkan`)에서 실행됩니다:

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices`는 모델의 목소리와 언어를 보여 줍니다. `-t`가 없으면 표준 입력에서 텍스트를 읽습니다. `--seed`를 바꾸면 같은 텍스트를 다르게 읽고, `--temperature 0`은 항상 같은 결과를 냅니다.

**설명으로 만드는 목소리.** 1.7B VoiceDesign 모델에는 준비된 목소리가 없으며, `--instruct`로 목소리를 설명합니다(서버에서는 `instructions`).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**목소리 복제.** Base 모델(0.6B와 1.7B)은 녹음 속 목소리로 말합니다. 녹음은 .wav 파일이며 3~15초가 가장 좋습니다.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

`--ref-text`는 녹음에서 말한 내용과 정확히 같아야 합니다. 텍스트가 틀리면 모델이 멈추지 않고 계속 말할 수 있습니다(원본도 마찬가지입니다). `--ref-text`가 없으면 목소리의 특징만 사용하므로 덜 비슷합니다. **사용 허락을 받은 목소리만 복제하세요.**

**더 작은 파일(선택).** 모델이 2.49 GB 대신 1.73 GB를 차지하며, `amafloat decompress`로 원본 파일을 되돌릴 수 있습니다:

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ 서버

`amafloat-serve`는 `config.json`으로 음성 모델을 알아보고 OpenAI 음성 API를 제공합니다:

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| 필드 | 의미 |
| :--- | :--- |
| `input` | 텍스트 |
| `voice` | 모델의 목소리(`GET /v1/audio/voices`로 목록 확인) |
| `language` | 기본값은 auto. OpenAI에는 없는 필드 |
| `instructions` | 말하는 방식(모델이 지원하는 경우) |
| `ref_audio` | Base 모델용: 녹음. base64로 된 .wav 파일 또는 `data:` URL. 마지막 녹음은 보관되므로 같은 녹음을 쓰는 다음 요청은 더 빨리 시작됨 |
| `ref_text` | 녹음에서 말한 내용을 그대로 |
| `response_format` | `wav`(기본값) 또는 `pcm`(16비트 모노, 24 kHz) |
| `stream` | 만들어지는 대로 오디오를 전송. `pcm`에서는 기본으로 켜짐 |
| `temperature`, `seed` | 샘플링. `seed`가 없으면 요청마다 조금씩 다르게 들림 |

요청은 한 번에 하나씩 처리되고 나머지는 대기열에서 기다립니다. `--api-key`, `--rate-limit`, `--cors-origin`, `--max-queue`는 [텍스트 모델](serving.md)과 똑같이 작동합니다.

<a id="numbers"></a>

## 📊 수치 읽는 법

Qwen3-TTS 0.6B CustomVoice, RTX 3050 Laptop 4 GB, 서버를 통해 측정:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| VRAM의 가중치, MiB | 1056 | **725** | −31% |
| 초당 프레임 수(실시간: 12.5) | 39.5 | **45.4** | ×1.15 |
| 전체 요청 속도, 실시간 대비 배수 | 2.5 | **2.8** |  |
| 스트리밍 시 첫 오디오, ms | 279 | **261** |  |

- **4 GB에서 1.7B:** Qwen3-TTS 1.7B VoiceDesign은 BF16으로는 이 GPU에 들어가지 않습니다. `--hz`를 쓰면 가중치가 1982 MiB를 차지하고 실시간의 1.8배 속도로 말합니다. 31초 분량의 음성에서 최고치가 3.6 GB였으므로 다른 프로그램이 쓸 VRAM은 거의 없습니다.
- **T4(16 GB)에서 1.7B:** `--hz`를 쓰면 가중치가 2910 MiB 대신 1996 MiB를 차지합니다. 속도는 실시간의 1.6–2.1배로, BF16과 같거나 최대 16% 느립니다.
- **같은 RTX 3050에서 Vulkan:** `--hz`로 0.6B 모델은 실시간의 2.2배, 1.7B는 1.5배 속도로 말하고, 0.6B의 첫 소리는 0.33초 후에 나옵니다. 여기서도 `--hz`와 BF16의 오디오는 동일합니다. NVIDIA에서 테스트했습니다. Intel UHD 내장 GPU에서도 동작하지만 실시간보다 약 14배 느립니다. AMD에서는 아직 테스트하지 않았습니다.
- **가중치**는 두 디코더의 것입니다. 오디오 디코더는 자체 가중치(float32)를 더 쓰고, 텍스트 임베딩은 호스트 RAM에 남습니다(659 MiB).
- **긴 텍스트도 들어갑니다:** 51초 분량의 음성에서 `--hz` 사용 시 VRAM 최고치는 2.6 GB였습니다.

<a id="exact"></a>

## 🎯 원본과 같은가?

이 페이지의 모든 모델에서 `--hz`와 BF16의 오디오는 동일합니다(1.7B 모델은 T4에서 비교). 원본 PyTorch 코드와 비교하기 위해 양쪽에 같은 코드를 넣고(영어와 러시아어 문장, 각 60프레임) float32 원본과의 거리를 측정했습니다:

| float32 원본과의 거리 | BF16 원본 | AmaFloat |
|---|---:|---:|
| 주 디코더, KL 발산(en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| 코드 예측기, KL 발산(en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| 같은 코드로 만든 오디오, SNR(en / ru) | 36 / 35 dB | **67 / 66 dB** |

즉 AmaFloat는 BF16 원본보다 float32에 더 가깝습니다. 오디오의 경우 여기서는 오디오 디코더가 float32로 유지되기 때문입니다. 자유롭게 생성하면 같은 목소리로 두 번 녹음한 것처럼 문장을 다르게 읽습니다. 반올림으로 코드 하나가 바뀌면 뒤도 따라 바뀌기 때문입니다.

**목소리 복제.** 같은 녹음에서 AmaFloat는 float32 원본과 같은 코드(100% / 99.95%)를 얻습니다. BF16 원본은 반올림 때문에 세밀한 코드가 바뀌어 절반만 일치합니다. 한 문장을 10번 읽었을 때 길이는 원본과 비슷합니다: 79~88프레임, 원본은 75~94프레임.

<a id="limitations"></a>

## ⚠️ 제한 사항

- CUDA 또는 Vulkan(Metal은 아직 미지원), GPU 하나만 지원하며 `--kvz`, `--spec`, `--offload`, `--bit-split`, `--parallel`과 함께 쓸 수 없습니다.
- 목소리 복제에는 60초 이하의 .wav 파일만 쓸 수 있습니다. 다른 형식은 `ffmpeg -i IN OUT.wav`로 변환하세요.
- mp3와 opus 출력, `speed`는 지원하지 않습니다.
