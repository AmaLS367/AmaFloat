🌐 [English](../../../docs/speech.md) · **Русский** · [简体中文](../zh-CN/speech.md) · [日本語](../ja/speech.md) · [한국어](../ko/speech.md) · [Español](../es/speech.md) · [Português (Brasil)](../pt-BR/speech.md) · [Français](../fr/speech.md) · [Deutsch](../de/speech.md) · [Italiano](../it/speech.md) · [Türkçe](../tr/speech.md)

[Обзор](README.md) · [Командная строка](cli.md) · [Сервер](serving.md) · [Диффузия](diffusion.md) · [ComfyUI](comfyui.md) · [Старые GPU](older-gpus.md) · [Скрытое квантование](hidden-quantization.md) · [Любая битность и 8 бит](varbit-and-8bit.md) · [Бенчмарки моделей](model-benchmarks.md) · [Бенчмарки сообщества](community-benchmarks.md)

> Это перевод. Если он расходится с [английским оригиналом](../../speech.md), верен оригинал.

---

# 🗣️ Синтез речи

AmaFloat говорит голосом [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts): 10 языков, на видеокарте ноутбука, быстрее реального времени. С `--hz` веса лежат в VRAM сжатыми без потерь, а звук получается тем же файлом, байт в байт.

- 🚀 [Запуск](#start)
- 🛰️ [Сервер](#server)
- 📊 [Как читать цифры](#numbers)
- 🎯 [Совпадает ли с оригиналом?](#exact)
- ⚠️ [Ограничения](#limitations)

<a id="start"></a>

## 🚀 Запуск

Нужны видеокарта NVIDIA и сборка с CUDA:

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --bin amafloat-serve --features cuda
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/qwen3-tts

./target/release/amafloat-tts --model models/qwen3-tts --hz --voice ryan --language english \
  -t "Hello! This is a test." -o hello.wav
```

`--voices` показывает голоса и языки модели. Без `-t` текст читается из стандартного ввода. `--seed` даёт другое прочтение того же текста, `--temperature 0` всегда даёт одно и то же.

**Голос по описанию.** У модели 1.7B VoiceDesign нет готовых голосов: голос описывают в `--instruct` (в сервере это `instructions`).

```bash
./target/release/amafloat-tts --model models/qwen3-tts-design --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

**Файлы поменьше (по желанию).** Модель занимает 1.73 GB вместо 2.49, а `amafloat decompress` возвращает исходные файлы:

```bash
mkdir -p models/qwen3-tts-amaf/speech_tokenizer
cp models/qwen3-tts/*.json models/qwen3-tts/merges.txt models/qwen3-tts-amaf/
cp models/qwen3-tts/speech_tokenizer/*.json models/qwen3-tts-amaf/speech_tokenizer/
amafloat compress models/qwen3-tts/model.safetensors models/qwen3-tts-amaf/model.amaf
amafloat compress models/qwen3-tts/speech_tokenizer/model.safetensors models/qwen3-tts-amaf/speech_tokenizer/model.amaf
```

<a id="server"></a>

## 🛰️ Сервер

`amafloat-serve` узнаёт речевую модель по её `config.json` и отдаёт речевой API OpenAI:

```bash
./target/release/amafloat-serve --model models/qwen3-tts --hz

curl http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "Hello! This is a test.", "voice": "ryan", "language": "english"}' -o hello.wav
```

| Поле | Значение |
| :--- | :--- |
| `input` | Текст |
| `voice` | Голос модели (список: `GET /v1/audio/voices`) |
| `language` | По умолчанию auto. Этого поля нет в OpenAI |
| `instructions` | Как произнести, если модель это умеет |
| `response_format` | `wav` (по умолчанию) или `pcm` (16 бит, моно, 24 кГц) |
| `stream` | Отправлять звук по мере готовности; для `pcm` включено по умолчанию |
| `temperature`, `seed` | Сэмплирование; без `seed` каждый запрос звучит немного по-разному |

Запросы озвучиваются по одному, остальные ждут в очереди. `--api-key`, `--rate-limit`, `--cors-origin` и `--max-queue` работают как для [текстовых моделей](serving.md).

<a id="numbers"></a>

## 📊 Как читать цифры

Qwen3-TTS 0.6B CustomVoice на RTX 3050 Laptop 4 GB, через сервер:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="Qwen3-TTS, RTX 3050 4 GB: BF16 vs --hz" width="900">
</picture>

| | BF16 | `--hz` | |
|---|---:|---:|---:|
| Веса в VRAM, MiB | 1056 | **725** | −31% |
| Кадров в секунду (реальное время: 12.5) | 39.5 | **45.4** | ×1.15 |
| Скорость всего запроса, × реального времени | 2.5 | **2.8** |  |
| Первый звук при потоковой передаче, мс | 279 | **261** |  |

- **1.7B на 4 GB:** Qwen3-TTS 1.7B VoiceDesign в BF16 на эту видеокарту не помещается. С `--hz` её веса занимают 1982 MiB, и она говорит в 1.8 раза быстрее реального времени. На 31 с речи пик составил 3.6 GB, так что другим программам много VRAM не остаётся.
- **Веса** здесь только у двух декодеров. Аудиодекодер добавляет свои (float32), а текстовые эмбеддинги остаются в RAM (659 MiB).
- **Длинные тексты помещаются:** 51 с речи с `--hz` заняла в пике 2.6 GB VRAM.

<a id="exact"></a>

## 🎯 Совпадает ли с оригиналом?

`--hz` и BF16 дают одинаковый звук. Для сравнения с исходным кодом на PyTorch мы подали в обе реализации одни и те же коды (английская и русская фразы, по 60 кадров) и измерили расстояние до оригинала в float32:

| Расстояние до оригинала в float32 | Оригинал в BF16 | AmaFloat |
|---|---:|---:|
| Основной декодер, KL-дивергенция (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Предсказатель кодов, KL-дивергенция (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Звук из одних и тех же кодов, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

То есть AmaFloat ближе к float32, чем оригинал в BF16; для звука причина в том, что аудиодекодер здесь остаётся в float32. При свободной генерации они всё же читают фразу по-разному, как два дубля одного голоса: округление меняет один код, а за ним и всё остальное.

<a id="limitations"></a>

## ⚠️ Ограничения

- Только CUDA и одна видеокарта; не вместе с `--kvz`, `--spec`, `--offload`, `--bit-split` и `--parallel`.
- Модели Base (клонирование голоса) пока не поддерживаются.
- Нет вывода в mp3 и opus и нет `speed`.
