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

`pip install -U amafloat` (0.4.0 или новее) ставит `amafloat-tts` для Vulkan на Windows и Linux. На NVIDIA под Linux быстрее программы для CUDA из [`amafloat-colab.tar.gz`](https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz), им нужны библиотеки CUDA 13.

Работает на CUDA (NVIDIA, быстрее всего) или Vulkan (`--no-default-features --features vulkan` вместо `--features cuda`):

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

**Копия голоса.** Модели Base (0.6B и 1.7B) говорят голосом с записи: это файл .wav, лучше всего длиной от 3 до 15 с.

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-base
./target/release/amafloat-tts --model models/qwen3-tts-base --hz --language english \
  --ref-audio voice.wav --ref-text "What is said in the recording." -t "Hello! This is a test." -o hello.wav
```

В `--ref-text` должно быть ровно то, что сказано на записи: с неверным текстом модель может говорить без остановки (оригинал ведёт себя так же). Без `--ref-text` берётся только характер голоса, сходство тогда меньше. **Копируйте только голоса, на которые у вас есть разрешение.**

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
| `ref_audio` | Для моделей Base: запись, файл .wav в base64 или в виде `data:` URL. Последняя запись запоминается, и следующий запрос с ней начинается быстрее |
| `ref_text` | Что сказано на записи, слово в слово |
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
- **1.7B на T4 (16 GB):** с `--hz` веса занимают 1996 MiB вместо 2910, а скорость 1.6–2.1× реального времени: как у BF16 или до 16% ниже.
- **Vulkan на той же RTX 3050:** с `--hz` модель 0.6B говорит со скоростью 2.2× реального времени, 1.7B — 1.5×; первый звук у 0.6B через 0.33 с. Звук с `--hz` и BF16 и здесь одинаков. Проверено на NVIDIA; встроенная Intel UHD работает, но примерно в 14 раз медленнее реального времени; на AMD пока не проверено.
- **Веса** здесь только у двух декодеров. Аудиодекодер добавляет свои (float32), а текстовые эмбеддинги остаются в RAM (659 MiB).
- **Длинные тексты помещаются:** 51 с речи с `--hz` заняла в пике 2.6 GB VRAM.

<a id="exact"></a>

## 🎯 Совпадает ли с оригиналом?

`--hz` и BF16 дают одинаковый звук у всех моделей на этой странице (модели 1.7B сравнивали на T4). Для сравнения с исходным кодом на PyTorch мы подали в обе реализации одни и те же коды (английская и русская фразы, по 60 кадров) и измерили расстояние до оригинала в float32:

| Расстояние до оригинала в float32 | Оригинал в BF16 | AmaFloat |
|---|---:|---:|
| Основной декодер, KL-дивергенция (en / ru) | 0.00055 / 0.00109 | **0.00049 / 0.00096** |
| Предсказатель кодов, KL-дивергенция (en / ru) | 0.0133 / 0.0107 | **0.0023 / 0.0015** |
| Звук из одних и тех же кодов, SNR (en / ru) | 36 / 35 dB | **67 / 66 dB** |

То есть AmaFloat ближе к float32, чем оригинал в BF16; для звука причина в том, что аудиодекодер здесь остаётся в float32. При свободной генерации они всё же читают фразу по-разному, как два дубля одного голоса: округление меняет один код, а за ним и всё остальное.

**Клонирование голоса.** Из одной и той же записи AmaFloat получает те же коды, что и оригинал в float32 (100% / 99.95%). Оригинал в BF16 получает только половину из них: округление меняет самые мелкие. На 10 прочтениях одного предложения речь такой же длины, как у оригинала: от 79 до 88 кадров против 75–94.

<a id="limitations"></a>

## ⚠️ Ограничения

- CUDA или Vulkan (Metal пока нет), одна видеокарта; не вместе с `--kvz`, `--spec`, `--offload`, `--bit-split` и `--parallel`.
- Для клонирования нужен файл .wav не длиннее 60 с; другие форматы преобразует `ffmpeg -i IN OUT.wav`.
- Нет вывода в mp3 и opus и нет `speed`.
