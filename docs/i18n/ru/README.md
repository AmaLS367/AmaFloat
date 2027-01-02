🌐 [English](../../../README.md) · **Русский** · [简体中文](../zh-CN/README.md) · [日本語](../ja/README.md) · [한국어](../ko/README.md) · [Español](../es/README.md) · [Português (Brasil)](../pt-BR/README.md) · [Français](../fr/README.md) · [Deutsch](../de/README.md) · [Italiano](../it/README.md) · [Türkçe](../tr/README.md)

**Обзор** · [Командная строка](cli.md) · [Сервер](serving.md) · [Диффузия](diffusion.md) · [ComfyUI](comfyui.md) · [Старые GPU](older-gpus.md) · [Скрытое квантование](hidden-quantization.md) · [Любая битность и 8 бит](varbit-and-8bit.md) · [Бенчмарки моделей](model-benchmarks.md) · [Бенчмарки сообщества](community-benchmarks.md)

> Это перевод. Если он расходится с [английским оригиналом](../../../README.md), верен оригинал.

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="Эмблема проекта AmaFloat">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Сжатие весов BF16 без потерь и движок инференса: веса бит в бит, на ~33% меньше VRAM, быстрее декодирование</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/amafloat/"><img src="https://img.shields.io/badge/PyPI-pip%20install%20amafloat-3775A9?style=flat-square&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#vulkan-engine"><img src="https://img.shields.io/badge/Vulkan-1.2-AC162C?style=flat-square&logo=vulkan&logoColor=white" alt="Vulkan 1.2"></a>
  <a href="#metal-engine"><img src="https://img.shields.io/badge/Metal-3%20(Apple%20Silicon)-000000?style=flat-square&logo=apple&logoColor=white" alt="Metal 3"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5 — от ноутбуков с 4 GB до Qwen3.5-9B на T4 с 16 GB, Qwen4-35B-A3B и Muse Glimmer 1.5 30B</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Попробуйте в браузере: готовый архив с CUDA в Colab, сравнение BF16 и <code>--hz</code> на бесплатной T4</sub>
</p>

<p align="center">
  <a href="#quick-start">Быстрый старт</a> ·
  <a href="#benchmarks">Бенчмарки</a> ·
  <a href="#speculative-decoding">Спекулятивное декодирование и MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">Варианты модели</a> ·
  <a href="#diffusion">Диффузия и ComfyUI</a> ·
  <a href="#speech">Речь</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">Сервер</a> ·
  <a href="older-gpus.md">Старые GPU</a> ·
  <a href="#how-it-works">Как это работает</a> ·
  <a href="#roadmap">Планы</a>
</p>

**AmaFloat** — это кодек для сжатия без потерь и движок инференса с несколькими бэкендами для LLM и диффузионных моделей в BF16, написанный на чистом Rust, CUDA, Vulkan и Metal: **результат бит в бит, на ~33% меньше VRAM, быстрее декодирование**.

Каждый вес BF16 получает ровно столько бит, сколько нужно его экспоненте, а не фиксированные 16 бит. Веса лежат в VRAM в кодах Хаффмана и декодируются на лету в регистрах прямо внутри ядра GEMV: без калибровочных данных, без потери перплексии и без ошибки квантования.

- 🎯 **BF16 бит в бит без потерь (~67% размера).** Сжимает веса до **66.9–67.7%** от размера BF16 в `.amaf` (CRC-32 на каждый тензор; файлы имеют версию v3, а v4–v6 только если это нужно для [скрытого квантования](hidden-quantization.md), дельты к базовой модели или упакованных квантованных весов). После распаковки **SHA-256 совпадает**, перплексия не меняется, калибровочный датасет не нужен.
- 🚀 **Быстрее декодирование, а модели, которые раньше не помещались, работают на полной скорости.**
  - **RTX 5080 16 GB:** на **+16.8% – +27.2%** быстрее на моделях 4B–7B в VRAM (`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, экономия **2.0–3.7 GiB**) и в **×15.0–×27.1** раза быстрее на моделях 8B–9B: все веса остаются в VRAM и не вытесняются в RAM (`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB:** **Gemma 4 E2B** работает без потерь на **42.5 tok/s** в `3144 MiB` (BF16 требует `4384 MiB` только на веса и не помещается); **LFM3-1.7B** быстрее на **+23.3%** в мегаядре (`47.2 → 58.2 tok/s`) и в **×16.7** раза в `mistral.rs`, потому что все 24 слоя остаются на GPU.
  - *Честная граница:* крошечные модели 0.6B могут упираться в ALU на очень быстрых GPU или на GPU со слабыми ALU (`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4). Самый большой прирост дают модели от 1.7B и случаи, когда VRAM впритык.
- ⚡ **Полный набор ускорений без потерь.** **Спекулятивное декодирование (`--spec` / `--mtp`)** даёт **×2.5–×2.7** (`102 → 277 tok/s` на правках кода с Qwen3.5-0.8B, вывод совпадает байт в байт), **KV-кэш без потерь (`--kvz`)** сокращает VRAM под KV до **0.77–0.81×**, а **кэш экспертов MoE (`--expert-cache`)** запускает **Qwen4-35B-A3B** на 114 GB со скоростью **57.1 tok/s** (**×2.6**) при бюджете GPU 32 GB.
- 🎨 **Диффузия бит в бит в `diffusers` и ComfyUI.** Подключаемый `amafloat-torch` экономит **−280 MiB** на SANA 600M (`+0.7%` к шагу при 2048²) и **−896 MiB** пиковой VRAM на Wan2.1 1.3B на карте с 4 GB, с настраиваемым бюджетом VRAM (`set_budget`).
- 🗣️ **Речь на ноутбуке с 4 GB.** Qwen3-TTS говорит на 10 языках через `amafloat-tts` или речевой API OpenAI; модель 1.7B работает в **1.8 раза быстрее реального времени** там, где BF16 не помещается ([подробнее](#speech)).
- 🌐 **Установка одной строкой и широкая экосистема.** `pip install amafloat` (Vulkan на Windows и Linux), переносимое мегаядро CUDA (`sm_75+`), Metal 3 для Apple Silicon, сервер с API OpenAI / Ollama / Anthropic (`amafloat serve`), `mistral.rs --isq amaf` и кодек `.amaf` на чистом Rust (`amafloat-core`, без зависимостей от ML и GPU).

---

<a id="quick-start"></a>

## 🚀 Быстрый старт

Установите [AmaFloat из PyPI](https://pypi.org/project/amafloat/) и начните чат в терминале. Пакеты PyPI содержат движок **Vulkan** для **Windows x64** и **Linux x86-64 (glibc 2.39+)**: компилятор Rust и CUDA toolkit не нужны, достаточно драйвера GPU с Vulkan и `curl`.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Вместо примера подставьте **любой совместимый ID модели с Hugging Face, короткое имя (`amafloat models`) или локальную папку**. При первом запуске с Hub AmaFloat скачивает готовые веса `.amaf`, если они есть, или скачивает `.safetensors` в BF16 и сжимает их без потерь, шард за шардом, в локальный кэш (`~/.amafloat/models`).

Введите сообщение и нажмите Enter. `/clear` начинает новый разговор, `/exit` завершает работу.

### Запустить сервер с API OpenAI / Ollama / Anthropic

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Направьте любой клиент OpenAI на `http://127.0.0.1:8080/v1` (тот же сервер обслуживает Ollama `/api/chat` и Anthropic `/v1/messages`).

> [!TIP]
> **Нужно мегаядро CUDA (`--mtp`, `--offload`, `--bit-split`, несколько GPU, максимальная скорость на NVIDIA)?** Соберите из исходников: `cargo build --release -p amafloat-cli -p amafloat-engine`, см. [Сборка из исходников](cli.md#source-builds).
>
> 🕰️ **GTX 1060 или другая старая карта?** Что поместится и как запустить: [Старый GPU, веса полной точности](older-gpus.md).
>
> 🧟 **Даже Fermi работает.** GT 730 из 2010 года, без Vulkan и CUDA, отвечает на 18 tok/s с весами BF16 полной точности: [бэкенд OpenGL](older-gpus.md#opengl).
>
> **[Руководство по CLI](cli.md)** · [Готовые ZIP-архивы](https://github.com/AmaLS367/AmaFloat/releases/latest) · [Сервер и клиенты](serving.md) · [vLLM](vllm.md) · [Синтез речи](speech.md) · [Диффузия и ComfyUI](diffusion.md) · [Скрытое квантование](hidden-quantization.md)

---

### Поддержка бэкендов

| Бэкенд | Статус | Примечания |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Поддерживается | Постоянное мегаядро (`amafloat-run` / `amafloat-serve`), спекулятивное декодирование (`--spec` / `--mtp` / `--dflash`; `--spec` / `--dflash` также на Vulkan) и `mistral.rs --isq amaf`. Одна сборка работает на любом GPU NVIDIA начиная с Turing (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx) через PTX `sm_75` (V100 с `sm_70` не проверена с CUDA 12). Для **Pascal** (GTX 10xx, P100) есть отдельная сборка: [`sm_60` с CUDA 12](older-gpus.md), 🧪 на таком GPU ещё не запускалась. |
| **Vulkan** (`1.2`) | ✅ Поддерживается | Основа `pip install amafloat` и готовых ZIP (`--backend vulkan` на AMD, Intel, NVIDIA): Llama-подобные модели, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, Qwen4 MoE с экспертами в памяти хоста; BF16, `--hz`, `--kvz`, пакетный prefill, снимки состояния ([подробнее](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ Поддерживается | Apple Silicon (`--backend metal`): тот же движок и сгенерированные ядра MSL (`ops.comp` → SPIR-V → MSL), все модели и опции Vulkan ([подробнее](#metal-engine)). На M3 Max BF16 и `--hz` дают одинаковые логиты ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). По скорости ещё не настроен. |
| **OpenGL** (`4.3`) | ✅ Поддерживается | Linux, `--backend opengl`, сборка из исходников: GPU без Vulkan и без актуальной CUDA. Llama-подобные модели в BF16 (без `--hz`). GT 730 из семейства Fermi запускает SmolLM2-135M на 18 tok/s ([гайд](older-gpus.md#opengl)). Новый, рассчитан на очень старые GPU. |
| **CPU** | ✅ Поддерживается | `mistral.rs --cpu --dtype bf16 --isq amaf` (RAM меньше на ~46% благодаря общему `HgemvLayout`), `amafloat-run --engine candle --cpu` и `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ Поддерживается | `amafloat-torch` (`crates/amafloat-torch`, `import amafloat`) и ноды [`comfyui/`](../../../comfyui) для `diffusers` / Wan2.1 / SANA ([подробнее](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 Бенчмарки

Если не указано иное, замеры на GPU сделаны автором проекта на **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, измеренный пик ~172 GB/s, лимит мощности 40 W)**.

> [!TIP]
> **Измерьте на своей машине:** запустите `python3 scripts/benchmark.py` (GPU или только CPU, одна команда) и поделитесь результатом. Все результаты сообщества: [docs/community-benchmarks.md](community-benchmarks.md).
>
> **Нужна другая модель?** [Запросите её сжатие или бенчмарк](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml): достаточно написать название модели.

### RTX 5080 16 GB (4B–9B): быстрее в VRAM и ×15–×27, когда BF16 не помещается

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Бенчмарки сообщества на RTX 5080 16 GB: общая VRAM и скорость декодирования, BF16 против AmaFloat --hz, для Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B и Qwen3.5-9B" width="900">
</picture>

Жадное декодирование, batch 1, 400 токенов, Windows 11 ([прогоны сообщества #4–#9](community-benchmarks.md#rtx-5080-4b-9b)):

| Модель | Декодирование BF16 | Декодирование `--hz` | Ускорение | VRAM Δ | Логиты против BF16 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | совпадают |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | совпадают |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(вытеснение в RAM)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(вытеснение в RAM)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(вытеснение в RAM)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### Сжатие весов без потерь (`.safetensors` → `.amaf`)

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="Веса BF16 .safetensors, сжатые в .amaf: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, после распаковки SHA-256 совпадает">
</p>

| Модель | Размер BF16 | Размер `.amaf` | Доля | Проверка распаковки |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Бит в бит (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Бит в бит |

Полная таблица сжатия на диске (вплоть до **Qwen4-35B-A3B**: `113.647 → 76.309 GB`, **67.1%**; **Muse Glimmer 1.5 30B**: `59.553 → 40.126 GB`, **67.4%**): [docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk).

> [!TIP]
> **8 бит (`FP8` / `INT8`), произвольная битность (`1..=64`) и скрытое квантование**: `.amaf` поддерживает все dtype `.safetensors` (`~82.6%` на `FP8 E4M3`, `~88.3–89.0%` на `INT8`, CRC-32 на каждый тензор; см. [docs/varbit-and-8bit.md](varbit-and-8bit.md)) и автоматически находит деквантованные сетки (`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`) и веса BF16, записанные как F32 (экономия `57–71%` на полностью квантованных чекпоинтах; см. [docs/hidden-quantization.md](hidden-quantization.md)). Файлы, которым не нужна новая кодировка, остаются v3.

<a id="mistralrs"></a>

### Полный цикл в `mistral.rs` (`--features cuda`, без `flash-attn`)

Встроено как `IsqType::AmaFloat` (`--isq amaf`): сжимает линейные проекции и связанные эмбеддинги, а для неподходящих форм и dtype автоматически возвращается к `UnquantLinear`.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 пропущено, CUDA Graphs включены)

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="Qwen3.5-0.8B в mistral.rs: на 512 MiB меньше VRAM, на 420 MiB больше свободно, контекст KV-кэша больше в 2.2–2.6 раза, декодирование быстрее на 6.8%">
</p>

| Показатель | Чистый BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Разница |
| :--- | :--- | :--- | :--- |
| **Занято VRAM (при запуске)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **Свободно VRAM после запуска (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Автоматический бюджет KV-кэша** | `48 MiB` (`4,096` ток.) | `107–127 MiB` (`9,056–10,784` ток.) | **контекст ×2.2–2.6** |
| **Декодирование (`bench`, 128 ток. @ d4, 3 повтора)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **быстрее на +6.8 %** |
| **Prefill / TTFT (`bench`, 64 ток.)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (временная распаковка) |
| **Prefill / TTFT (`bench`, 256 ток.)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (временная распаковка) |

#### LFM3-1.7B (`3.3 GB` в BF16: как уместить в 4 GB VRAM)

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="LFM3-1.7B на GPU с 4 GB: BF16 выгружает 6 из 24 слоёв на CPU, AmaFloat держит все 24 на GPU, декодирование быстрее в 16.7 раза">
</p>

| Показатель | Чистый BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Разница |
| :--- | :--- | :--- | :--- |
| **Помещается на 100% в GPU с 4 GB (24/24 слоёв)** | **Нет** (`3439 MiB`, на KV остаётся `0 MiB`) | **Да** (`ISQ AmaFloat x154`, все 24 на GPU) | **Помещается в 4 GB** |
| **Занято VRAM (24 слоя на GPU)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **Свободно VRAM после запуска** | `0 MiB` (целиком на GPU не запускается) | `1345 MiB` (с KV `16 MiB` / контекст `512`) | **+1345 MiB** |
| **Рабочее размещение слоёв** | `18 GPU + 6 CPU` (автовыгрузка) | `24 GPU + 0 CPU` | **Ничего не выгружено на CPU** |
| **Декодирование (`bench`, 64 ток. @ d4, 2 повтора)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **быстрее в ×16.7** |
| **Prefill / TTFT (`bench`, 64 ток.)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **быстрее в ×6.2** |
| **Prefill / TTFT (`bench`, 256 ток.)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **быстрее в ×7.5** |

> [!NOTE]
> **Точность в `mistral.rs`**: тесты CUDA в `mistralrs-quant` подтверждают, что `dequantize_w()`, matmul в cuBLAS при `M > 1` и `embedding_forward` **бит в бит совпадают** с BF16. Жадные ответы на фактические вопросы совпадают слово в слово; длинные жадные продолжения могут разойтись только при почти равных логитах, потому что `hgemv` и `gemv`/cuBLAS из `UnquantLinear` складывают FMA в BF16 в разном порядке.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Qwen3.5-0.8B на Intel Core i5-11400H, 6C/12T)

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="Qwen3.5-0.8B на CPU: на 46% меньше RAM при той же скорости декодирования">
</p>

Измерено командой `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` (`ISQ AmaFloat x187`); память снята через `/proc/<pid>/status` (`--prompt-len 16 --gen-len 16`). В полном цикле `mistral.rs --cpu` снижает RAM в установившемся режиме на **~46%** при той же скорости декодирования. В изолированном `amafloat bench` декодирование на лету обменивает скорость (`−79%` – `−84%` против векторизованного GEMV BF16 на AVX2+FMA, упирающегося в память) на веса меньше на `~31%`; см. [результаты сообщества на CPU](community-benchmarks.md#cpu-results).

| Показатель | Чистый BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Разница |
| :--- | :--- | :--- | :--- |
| **RSS в установившемся режиме (загружено / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **Пик RSS при загрузке (`VmHWM`, временный)** | `~3.88 GiB` | `~3.92 GiB` | Временно, при кодировании ISQ |
| **TTFT / Prefill (`bench`, 64 ток.)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | медленнее на ~25 % (временная распаковка) |
| **Декодирование (`bench`, 32 ток. @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Та же скорость декодирования |

<a id="megakernel"></a>

### Отдельное постоянное мегаядро (`amafloat-run --hz`)

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="Ранний бенчмарк отдельного мегаядра с весами в кодах Хаффмана"><br>
  <em>Ранний прогон. Таблица ниже использует <a href="model-benchmarks.md#rtx-3050">набор бенчмарков RTX 3050</a>.</em>
</p>

Декодирование Qwen3.5-0.8B, batch 1, BF16, RTX 3050 Laptop 4 GB (измеренный пик ~172 GB/s):

| Движок | tok/s | ms/token | Доля от предела памяти для BF16 |
| :--- | :--- | :--- | :--- |
| эталон на candle | `58.1` | `17.2` | 51 % |
| отдельные ядра CUDA на операцию + граф CUDA | `93.6` | `10.7` | 82 % |
| постоянное мегаядро (`amafloat-run` по умолчанию) | `101.9` | `9.81` | 89 % |
| **мегаядро, веса в VRAM в кодах Хаффмана (`--hz`)** | **`121.2`** | **`8.25`** | **Выше предела BF16** |

- **Предел (roofline)**: 1.505 GB весов читается на токен / 172 GB/s = 8.75 ms; состояния DeltaNet добавляют ~36 MB чтений и записей `f32` на токен (8.96 ms, мегаядро достигает 91% от этого). Среднее 3 чередующихся раундов × 400 токенов, 2026-12-18.
- **Точность бит в бит и VRAM (`--hz`)**: логиты и жадный текст на 400 токенов бит в бит совпадают с BF16; VRAM `1640 → 1192 MiB` (матрицы `1434 → 989 MiB` с раскладкой HZ2 по умолчанию), **скорость декодирования +19.0%** (`101.9 vs 121.3 tok/s` в [наборе бенчмарков](model-benchmarks.md#rtx-3050)).
- **Перплексия на WikiText-2** (`wiki.test.raw`, 2047 токенов): `12.6243` мегаядро, `12.6243` `--hz`, `12.6377` отдельные ядра, `12.6363` candle (`10.8164` в [model-benchmarks.md](model-benchmarks.md#rtx-3050) считается по первым 1023 токенам).

---

### Поддерживаемые модели (CUDA, Vulkan и Metal)

Один движок запускает все основные открытые архитектуры: BF16, `--hz` (сжатие в VRAM), `--kvz` (сжатый KV-кэш) и пакетный prefill, с логитами бит в бит как у BF16 (Dory 2.0: `--hz` и пакетный prefill на CUDA, `--kvz` пока нет):

| Семейство | `model_type` | Особенности архитектуры | Измеренные результаты |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm (включая групповой RMSNorm), GQA, RoPE (`default` / `linear` / `llama3`), необязательные bias для q/k/v и нормы q/k, скользящее окно, SwiGLU, нативный `K % 256 ≠ 0` | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B (`10344 MiB`) и Qwen3-8B (`11528 MiB`) помещаются без потерь |
| **Qwen3.5** | `qwen3_5*` | Гибрид: Gated DeltaNet + attention с гейтом, необязательная голова MTP (`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Слои Qwen3.5, часть которых выполняется дважды на токен (общие веса, свои кэши на каждый проход), два остаточных потока, смешанных гиперсвязями, YaRN RoPE, необязательная голова MTP (`--mtp`) | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `8.3 tok/s` в `12754 MiB` (BF16 не помещается); тот же жадный токен, что и у кода авторов модели, на 64 шагах из 64 |
| **Dory 2.0** | `dory2` | Гибрид с циклами: 24 из 52 одноблочных слоёв выполняются до 4 раз на токен (общие веса, свои состояния на проход), блоки Gated DeltaProduct, attention и ReLU² MLP, модуляция на каждый проход. CUDA, один GPU; `--kvz` и спекулятивного декодирования пока нет | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, логиты бит в бит (`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | Короткие свёртки с гейтом (ширина ≤ 8), сигмоидный гейт attention на каждую голову, слои с частичным RoPE и скользящим окном, sandwich-нормы | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4 (плотная)** | `gemma4` | GeGLU, sandwich-нормы, RMSNorm для q/k/v, скользящие (`head_dim 256`) + глобальные (`head_dim 512`, пропорциональный RoPE) слои, общий KV, входы на каждый слой в закреплённой RAM хоста, softcap логитов | **RTX 3050 4 GB:** **Gemma-4-E2B-it** `42.5 tok/s` в `3144 MiB` (BF16 требует `4384 MiB` на веса и не помещается)<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | Объединённые `qkv_proj` / `gate_up_proj`, частичный RoPE, LongRoPE (короткие и длинные множители), `head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, логиты бит в бит |
| **Nanbeige 4.3** | `nanbeige` | Слои Llama в цикле (`num_loops` проходов на токен, общие веса, KV-кэш на каждый проход) | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB` (`−2.2 GB`), логиты бит в бит |
| **Qwen4 MoE** | `qwen4_moe*` | 40 слоёв (DeltaNet + разреженный attention QSA), 4 потока гиперсвязей, 256 маршрутизируемых экспертов (top 8), n-граммные эмбеддинги | **L40S (бюджет 32 GB):** **Qwen4-35B-A3B** `57.1 tok/s` с `--expert-cache` (**×2.6** против статического размещения) |
| **Muse Glimmer 1.5** | `muse_glimmer` | Плотная, 52 слоя (RoPE со скользящим окном + глобальный NoPE, 3:1), поканальный сигмоидный гейт attention, нормы q/k без весов, sandwich-нормы `(1 + w)`, нормированные эмбеддинги, hidden 6656, множитель логитов + softcap | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** `17.6 tok/s` в `38551 MiB` (BF16 требует `54747 MiB` и не помещается)<br>**A100 80 GB:** BF16 `25.8` против `--hz` `24.7 tok/s`, `−16064 MiB` |

Все числа для RTX 3050, T4 и L40S рядом: [docs/model-benchmarks.md](model-benchmarks.md).

<details>
<summary><strong>Подробности реализации мегаядра и текущие ограничения</strong></summary>

- **Раскладка потоков v2 (HZ2, по умолчанию) + предвыборка `L2::128B`**: мегаядро CUDA декодирует строки парами (прямой и обратный потоки из одной области, у каждой пары своя высота) и использует подсказки предвыборки `L2::128B` на `sm_75+` (`HZ_L2B=0` отключает). По сравнению с v1 (`AMAF_HZ2=0`) веса меньше на ~2% (Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) и загружаются на ~9% быстрее, логиты бит в бит те же; на T4 с Qwen3-4B `--hz` подсказка `L2::128B` сократила чтения DRAM `7.87 → 7.49 GB/tok` (`26.3 → 26.8 tok/s`). См. [research/hz2/README.md](../../../research/hz2/README.md).
- **Нативный `K % 256 ≠ 0`** (SmolLM2 hidden 960, Qwen2.5 hidden 896): `HgemvLayout` нумерует блоки по 8 значений подряд и сдвигает дорожки, поэтому нули для выравнивания не хранятся (`mega_hz_anyk`). Движок оценивает окна декодирования и выбирает нативный K или K с дополнением нулями (`AMAF_HZ_KPAD=0/1` задаёт вручную): Qwen2.5-0.5B работает нативно (ранняя проверка с дополнением и без: `147.7 → 158.2 tok/s`, `870 → 806 MiB`; текущий набор: `174.3 tok/s`, `776 MiB`), SmolLM2 остаётся с дополнением.
- **Attention при декодировании на простаивающих блоках**: когда голов меньше, чем блоков мегаядра, ключи каждой головы делятся между несколькими блоками, причём на одинаковое число частей с `--kvz` и без него (от этого зависит округление сумм). Qwen3-0.6B при контексте ~3.6k: `13.5 → 11.0 ms/token`.
- **Пока не поддерживается**: варианты Gemma 4 MoE / `attention_k_eq_v`, `head_dim` кроме 64 / 96 / 128 / 256 (плюс 512 для глобального attention в Gemma 4), RoPE `yarn` для Llama-подобных моделей, `hidden_size > 4096`, 8-битные веса и `--no-mega` для Llama-подобных моделей.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ Спекулятивное декодирование (`--spec`) и MTP (`--mtp`)

В мегаядре CUDA есть **проверка T токенов за проход (`SPEC_T = 4`)** для Llama-подобных моделей, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer и Qwen4 MoE (BF16, `--hz`, `--kvz` и split-K). Каждый GEMV читает или декодирует веса один раз для всех токенов-кандидатов и сохраняет точный порядок суммирования, поэтому **жадный вывод совпадает байт в байт** с обычным декодированием. `amafloat-serve` спекулирует и на **запросах с сэмплированием**: каждый токен берётся из точных логитов, а черновик засчитывается, только если это выбранный токен, поэтому тот же seed даёт тот же текст.

- **`--spec` (поиск по промпту)**: черновики из n-грамм текущего контекста без накладных расходов, с автоматическим снижением по EMA, когда черновики редко принимаются. Работает на всех поддерживаемых моделях, кроме Dory 2.0.
- **`--mtp` (предсказание нескольких токенов, Qwen3.5 и SenseNova-Loop)**: загружает встроенную голову модели `mtp.*` (включает `--spec`; BF16 и `--hz`, но не `--kvz`) и пишет черновики на несколько токенов для свободного текста, пересказов и кода.
- **`--dflash <dir>` (черновая модель DFlash 2)**: запускает на CUDA или `--backend vulkan` блочно-диффузионную черновую модель [DFlash 2](https://github.com/z-lab/dflash) (например, [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), в `.amaf` или `.safetensors`) рядом с Llama-подобной целевой моделью, Muse Glimmer или Qwen4 (например, [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant); эти две на одном GPU; черновая модель использует эмбеддинг и `lm_head` самой целевой модели, а с `--hz` большинство её матриц на CUDA остаются сжатыми). Она читает скрытые состояния целевой модели из мегаядра и пишет черновик блоком из 7 токенов, из которых проверка на 4 токена проверяет 3 (включает `--spec`; BF16 и `--hz`, но не `--kvz`).
- **`--assistant <dir>` (ассистент Gemma 4)**: маленькая черновая модель Google ([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)) рядом с Gemma 4 на одном GPU с CUDA. Она смотрит в KV-кэш самой целевой модели, тратит около 0.4 мс на черновик, а по её уверенности решается, проверять за шаг 0, 1 или 3 черновика (включает `--spec`; BF16 и `--hz`, но не `--kvz` и не `--bit-split`).

Измерено на **RTX 3050 Laptop (4 GB)**, жадное декодирование, **вывод совпадает байт в байт**:

| Модель и режим | Задача | Обычное | Спекулятивное | Ускорение |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Правка кода | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | Повторяющийся список | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | Правка кода / Повторяющийся список | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Правка кода | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | Правка кода | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 ток.) | Рассказ / Пересказ / Код / Правка кода | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 ток.) | Рассказ / Пересказ / Код / Правка кода | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **до ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | Рассказ / Объяснение / Код | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

**Запросы с сэмплированием** через `amafloat-serve` на том же GPU (`top_p 0.95`, до 300 токенов, по одному прогону, **текст тот же, что без спекуляции**):

| Модель и режим | Задача | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | Рассказ | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | Код | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | Правка кода | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | Рассказ | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | Код | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | Правка кода | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | Рассказ | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | Код | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | Правка кода | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**Nanbeige4.3-3B на T4** (`.amaf`, 400 токенов), поиск по промпту и DFlash 2 измерены отдельно, каждый против обычного декодирования:

| Целевая модель | Задача | Обычное | `--spec` (поиск по промпту) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | Чат / Код / Математика | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | Чат / Код / Математика | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

Подробности, цена каждого цикла и опыт с проверкой 8 токенов: [Nanbeige4.3-3B с DFlash 2](model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # жадные и сэмплированные запросы API
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ Меньше половины VRAM на веса, тот же вывод (`--bit-split`)

`--bit-split` держит в VRAM только старшие биты каждого веса, **43–44 % от размера BF16**, а остальные биты переносит в RAM хоста. Урезанная модель в VRAM пишет черновик следующих токенов, затем точная модель проверяет их все за один проход. Каждый токен получен из точных весов, поэтому жадный вывод **бит в бит совпадает** с обычным запуском.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | Режим | Веса в VRAM | Пик VRAM | Декодирование | Бит в бит |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | не помещается | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | не помещается | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **Как читать числа:** при том же пике VRAM Qwen3-0.6B декодируется **в ×2.2 раза быстрее**, чем с `--offload` по PCIe, потому что за одну поездку по шине проверяется до 12 токенов. На этих промптах 77–97 % черновиков оказались верными; неверный стоит времени, но не точности.
- **Когда включать:** когда модель не помещается с `--hz`. Если помещается, `--hz` быстрее.
- **Ещё меньше VRAM:** `--bit-split grid` держит в VRAM грубую сетку весов, **34 % от размера BF16** (`grid-small`: 30–31 %), с тем же точным выводом. Пик Qwen3-0.6B — `1126 MiB` при 65 tok/s, Gemma 4 E2B — `1930 MiB` при 21 tok/s: на 15–18 % медленнее `--bit-split` в тех же прогонах и на 40 % больше RAM хоста ([числа](cli.md#smaller-still---bit-split-grid)).
- **💎 Gemma 4 E4B на ноутбуке с 4 GB:** 8.7 GiB весов BF16 работают с `--bit-split grid` на 10.4 tok/s, используя 3.0 GiB закреплённой RAM хоста ([числа](cli.md#smaller-still---bit-split-grid)).
- **Чем это оплачено:** режим переносит биты, а не сжимает лучше. В RAM хоста лежит полбайта на вес, в закреплённых страницах: `284 MiB` для Qwen3-0.6B, `1.1 GiB` для Gemma 4 E2B. Промпты обрабатываются примерно в 1.4× раза дольше, чем в BF16.
- **В API-сервере:** сэмплирование, структурированный вывод, вызовы инструментов и logprobs работают, а ответы те же, что у сервера BF16 с тем же seed. Черновик угадывает с копией сэмплера запроса: Qwen3-0.6B даёт 80 tok/s жадно, 59–69 при температуре 0.6 и 45 при 1.0.
- **Где работает:** один GPU с CUDA, один запрос за раз, все плотные модели: чисто attention-модели, LFM3, Qwen3.5 и модели с циклами Nanbeige, SenseNova-Loop и Dory 2.0. Для Qwen4 MoE вместо этого есть `--expert-cache`. На T4 веса Dory 2.0 4B занимают с `grid` 2665 MiB вместо 7666 ([числа](cli.md#bit-split-recurrent)). Неподдерживаемые сочетания завершаются ошибкой. Подробнее: [docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong>Как работает <code>--bit-split</code></strong></summary>

- **В VRAM:** знак, экспонента и старшие 3 из 7 бит мантиссы. Знак и старшие биты экспоненты закодированы Хаффманом, как в `--hz`. Черновик подставляет вместо недостающих бит середину их диапазона.
- **В RAM хоста:** младшие 4 бита мантиссы. Для проверки они порциями идут на GPU, соединяются с битами из VRAM в исходные веса BF16, используются и отбрасываются.
- **Точность по построению:** проверка использует ядра BF16 с тем же порядком суммирования, что и обычный запуск, поэтому бит в бит совпадают и логиты, а не только токены.
- **Проверено:** каждая битовая комбинация BF16 переживает разделение; токены и все логиты сверены на пяти реальных моделях и на синтетических, где много отклонённых черновиков. Gemma 4 E2B сверялась с `--hz`, так как её веса BF16 не помещаются. Gemma 4 E4B с эталонным прогоном не сверялась; она использует тот же код.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 Большая MoE на домашнем железе: Qwen4-35B-A3B

**Qwen4-35B-A3B** (40 слоёв, 256 маршрутизируемых экспертов, top-8, n-граммные эмбеддинги) занимает **114 GB в BF16** (`76.3 GB` в `.amaf` на диске). AmaFloat держит общие слои в VRAM, читает из RAM хоста по PCIe только 8 активных экспертов на слой, а с **`--hz`** сжимает экспертов до **73%** (`61440 → 44920 MiB`): это на **17 GiB** меньше RAM хоста и **+45%** к скорости декодирования (`15.3 → 22.3 tok/s`) при бюджете GPU 32 GB (`--expert-vram 24000`).

Опция **`--expert-cache`** превращает бюджет VRAM для экспертов в динамический кэш самых востребованных, обновляемый по DMA: **89.8%** обращений попадают в VRAM, и декодирование ускоряется до **`57.1 tok/s` (×2.6)** при том же выводе. На CUDA каждый эксперт хранится один раз, в VRAM или в RAM хоста: при этом бюджете **`22217 MiB`** RAM хоста вместо `44920 MiB` ценой примерно 2% скорости. Если все эксперты лежат в RAM хоста, модели хватает **`4129 MiB` VRAM** (`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B на L40S: RAM хоста под маршрутизируемых экспертов и скорость декодирования при размещении экспертов в BF16 и --hz" width="900">
</picture>

Все бенчмарки размещения и prefill: [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 Та же модель на ноутбуке с 4 GB

На **RTX 3050 4 GB с 16 GB RAM** эксперты читаются с NVMe SSD, самые горячие кэшируются в RAM и VRAM, а эксперты следующего слоя читаются заранее: **около 7 tok/s** без квантования (сборка с CUDA из исходников).

```bash
python3 scripts/run_qwen4.py   # подбирает настройки под ваш GPU и RAM
```

Устройство, замеры и ограничения: [docs/i18n/ru/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 Видео со звуком на том же ноутбуке

**MiniMax H3 pruned** вместе с текстовым энкодером на 32B, **91.7 GB в BF16**, делает 5-секундный ролик со звуком (960×544) **примерно за 11 минут** в ComfyUI: без квантования, с turbo LoRA на 4 шага, веса читаются с SSD. Воркфлоу и замеры (на английском): [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ KV-кэш без потерь (`--kvz`)

`--kvz` сжимает строки K и V в кэше **бит в бит** на лету (`1.5 × head_dim + 8` байт на строку вместо `2 × head_dim` → **0.77–0.81×** VRAM под KV; 0.84× на Muse Glimmer), а для редких выбросов есть пул переполнения, растущий по необходимости. Работает на **CUDA, Vulkan и Metal** для Llama-подобных моделей, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer и Qwen4 (кроме Dory 2.0).

| Модель | Контекст | KV-кэш (BF16 → `--kvz`) | Доля | Влияние на декодирование | Пул переполнения |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok` (контекст ~3.9k) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%` (`27.18 → 27.19 ms/tok`, контекст ~3.9k) | `0.05 MiB` |

<details>
<summary><strong>Как работает <code>--kvz</code> и подробности по моделям</strong></summary>

- В каждой строке хранится один байт знака и мантиссы и 4-битный код экспоненты относительно наибольшей экспоненты строки, плюс заголовок в 8 байт, где помещается до 3 вынесенных экспонент; строки, где их больше, целиком уходят в пул переполнения, который растёт по необходимости (порция prefill, которой не хватило места, пересчитывается после расширения).
- Пакетный prefill записывает кэш, бит в бит совпадающий с BF16. Attention при декодировании читает и декодирует каждую строку K/V один раз на пару голов запроса GQA и делит ключи между блоками. Начиная с 0.3.0 деление одинаково с `--kvz` и без него, поэтому логиты бит в бит совпадают; раньше порядок суммирования мог отличаться (`|ΔPPL| ≤ 0.2%`).
- При контексте `8192` на RTX 3050 кэш Qwen3.5-0.8B (`head_dim 256`, `0.77×`) уменьшается `96 → 74 MiB`, а декодирование ускоряется `12.66 → 11.15 ms/tok` на ~6.7k токенов (KVZ делит ключи между простаивающими блоками). На Qwen4 (в том числе с `--kv-host`) QSA записывает и декодирует только выбранные строки KVZ.

</details>

---

<a id="cachez"></a>

## 💬 Сжатый кэш разговоров (`--cachez`)

`amafloat-serve` хранит прежние чаты в RAM хоста, поэтому возврат к чату не требует нового prefill. `--cachez` хранит их **бит в бит примерно в ⅔ объёма**: в `--cache-ram` помещается в 1.5× раза больше чатов, а восстановленный чат продолжается с теми же токенами и логитами. Сжимаются строки KV и рекуррентные состояния (Gated DeltaNet, короткие свёртки) на всех движках с кэшем разговоров: CUDA, Vulkan и Metal.

| RTX 3050 Laptop, i5-11400H | Чат в кэше | RAM на чат (обычный → `--cachez`) | Доля | Декодирование | Лишнее время на переключение чатов |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (DeltaNet + attention) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B** (только attention) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **Что сжимается:** строки KV до **0.65×**, состояния Gated DeltaNet (18 MiB на чат Qwen3.5-0.8B, даже самый короткий) до **0.73–0.74×**.
- **Чем это оплачено:** сохранённый чат сжимается в фоне, в потоках с низким приоритетом, и его можно восстановить раньше, чем сжатие закончится. При возврате к чату ждать приходится только распаковку. Первые полсекунды ответа после переключения, пока сжимается предыдущий чат, могут декодироваться до 3 % медленнее (таблица показывает ровно этот участок: 48 токенов). Пока сохранённые чаты не сжаты, до двух из них занимают полный размер сверх `--cache-ram`.
- **Вместе с `--kvz`:** обе опции сочетаются: живой чат занимает меньше VRAM, а сохранённые меньше RAM. Строки `--kvz` сохраняются как обычные и при восстановлении кодируются снова. На Qwen3.5-0.8B возврат к чату на 1.0k–2.7k токенов с обеими опциями занимает 0.10–0.13 s.
- **Проверено:** SHA-256 каждого состояния после цикла «сохранить → сжать → восстановить» и все логиты жадного прогона на 200 токенов с Qwen3.5-0.8B и десятью вытеснениями посередине, в BF16 и `--hz`, с `--kvz` и без него.

<details>
<summary><strong>Как работает <code>--cachez</code></strong></summary>

- **Строки KV:** экспонента относительно средней по каналу, знак относительно обычного для канала и старший бит мантиссы кодируются rANS; контекстом служит форма распределения канала. Остальные шесть бит мантиссы выглядят случайными и хранятся как есть.
- **Состояния DeltaNet:** состояние представляет собой затухающую сумму внешних произведений и в некоторых слоях близко к матрице низкого ранга. Каждая матрица 128 × 128 хранится либо как квантованные множители низкого ранга и точное целочисленное расстояние до каждого значения, либо как экспоненты, предсказанные по масштабам строк и столбцов: выбирается меньший вариант.
- **Надёжность:** у каждого фрагмента есть CRC-32. Если он не совпал, сервер выбрасывает запись и обрабатывает промпт заново.
- **Не в VRAM:** живые состояния остаются несжатыми. Формат фиксированного размера сэкономил бы около 2 MiB на модели в 1.5 GB, а ядро обновляет состояние на месте, так что непоместившееся значение было бы не восстановить.

</details>

---

<a id="variants"></a>

## 🧬 Варианты модели (`--base`, `--variant`)

Изменённая копия модели (аблитерация и другие правки низкого ранга) почти ничего не стоит на диске и занимает малую часть модели в VRAM. Обе опции работают **бит в бит**: дельта восстанавливает производный `.safetensors` байт в байт.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | Без вариантов | С вариантами |
| :--- | ---: | ---: |
| Вторая модель на диске | `3.458 GB` | **`17.2 MB`** |
| Веса обеих в VRAM (`--hz`) | `4500 MiB` (не помещается в 4 GB) | **`2805 MiB`** |
| Декодирование, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **Диск:** тензоры, равные базовым, хранятся как ссылки; изменённая матрица хранится как пара множителей ранга 1 и точная поправка на каждый вес. Здесь 242 тензора из 286 идентичны, 44 записаны как дельты; кодирование занимает 13 s.
- **VRAM:** одинаковые тензоры загружаются один раз; своя сжатая копия есть только у изменённых матриц. Ядра те же, а вывод варианта равен собственному запуску производной модели.

> [!NOTE]
> Дельта выгодна, когда правка низкого ранга. Обычное дообучение меняет каждый вес независимо, и тогда `compress --base` хранит такие тензоры обычным способом. `--variant` работает для LFM3 на мегаядре CUDA, без `--kvz`, `--spec`, `--parallel` и `--gpus`.

---

## 🧩 LoRA, DoRA и Heretic на сжатых моделях (`amafloat mod`)

Применяйте LoRA, rsLoRA, DoRA, IA³, Heretic, дельта-веса или замену весов к модели `.amaf`, не распаковывая её: слиянием в новую
модель или накладкой рядом с ней.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

Веса, которые модификация не трогает, сохраняют свои биты точно, а накладка даёт те же биты, что и слияние.
Руководство и замеры: [docs/modifications.md](modifications.md).

---

<a id="diffusion"></a>

## 🎨 Диффузионные модели: `diffusers` и ComfyUI

**`amafloat-torch`** держит веса BF16 любых слоёв PyTorch `Linear`, `Conv` и `Embedding` в VRAM в кодах Хаффмана (~69% от BF16) и заранее декодирует каждую группу в отдельном потоке CUDA прямо перед выполнением: **латенты совпадают бит в бит, PNG байт в байт**. С **`set_budget()`** самые нагруженные слои остаются декодированными в BF16, если свободная VRAM это позволяет.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: веса денойзера в VRAM и пик VRAM при генерации, BF16 против AmaFloat, для SANA 600M в diffusers и Wan2.1 1.3B в ComfyUI" width="900">
</picture>

| Задача (RTX 3050 4 GB) | VRAM денойзера | Пик VRAM | Прибавка к шагу | Вывод против BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%` (`+0.7%` при 2048²) | **PNG байт в байт** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%` (`+1.0%` с бюджетом 768 MiB) | **Латенты бит в бит** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

Весь API для `diffusers`, `save`/`load`, ноды ComfyUI и кривые скорости от бюджета: [docs/diffusion.md](diffusion.md) и [comfyui/README.md](comfyui.md).

<sub>🎨 Несколько LoRA сразу, сжатые без потерь, а неактивные не занимают VRAM: <a href="diffusion.md#lora">Multi-LoRA</a> (начиная с <code>amafloat-torch</code> 0.3.0).</sub>

### Установить ноды ComfyUI

Одна команда в папке ComfyUI, ничего компилировать не нужно ([портативная версия для Windows](comfyui.md#-install), [руководство с картинками](comfyui.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### Чекпоинты сообщества для ComfyUI

[GavChap](https://github.com/GavChap) сконвертировал [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) и [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) от OpenMOSS-Team в AmaFloat. Каждый чекпоинт занимает 7.00 GB вместо 10.16 GB (на 31.18% меньше).

В тестах GavChap модель SFT выдала изображения, попиксельно равные эталону BF16, с LoRA и без них. Инструкции по настройке и подробности проверки есть в [карточке модели](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat).

---

<a id="speech"></a>

## 🗣️ Синтез речи: Qwen3-TTS

**`amafloat-tts`** и **`/v1/audio/speech`** в `amafloat-serve` говорят на 10 языках с помощью [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts), быстрее реального времени на ноутбуке с 4 GB. Веса лежат в VRAM в кодах Хаффмана. **Модель 1.7B в BF16 в 4 GB не помещается, а сжатая говорит там в 1.8 раза быстрее реального времени.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: веса в VRAM и скорость Qwen3-TTS, BF16 против AmaFloat" width="900">
</picture>

| Модель (RTX 3050 4 GB) | Веса в VRAM | Скорость, × реального времени | Первый звук | Вывод против BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 готовых голосов | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **Звук байт в байт** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, голос по вашему описанию | BF16 не помещается → `1982 MiB` | `1.8` | `414 ms` | **Звук байт в байт** (T4) |

Ещё готовы: [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat) с теми же 9 голосами и указаниями по стилю, а также [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) и [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat), которые **копируют голос с короткой записи** (`--ref-audio`).

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 Послушать на страницах моделей](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · Голоса, параметры сервера и сравнение с оригиналом: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code> (0.4.0 или новее) ставит <code>amafloat-tts</code> для Vulkan на Windows и Linux. На NVIDIA под Linux быстрее программы для CUDA из <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a>, им нужны библиотеки CUDA 13.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 Кроссплатформенные бэкенды: Vulkan и Metal

### Движок Vulkan (`amafloat-run --backend vulkan` / `pip install amafloat`)

Выполняет список операций быстрого движка на GPU **AMD, Intel и NVIDIA** с одним и тем же порядком суммирования GEMV для BF16 и `--hz`, поэтому их логиты бит в бит совпадают. Поддерживает Llama-подобные модели, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4 (плотную), Muse Glimmer 1.5 и Qwen4 MoE (`--expert-vram`, `--expert-cache`, `--kv-host`), а также `--kvz`, пакетный prefill и снимки разговоров.

| Модель (RTX 3050 Laptop, Vulkan) | Декодирование BF16 | Декодирование `--hz` | Пакетный prefill (`~2.3k` ток.) | против эталона на CPU (200 шагов) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B** (только `--hz`) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | max \|Δlogit\| 0.94 (против CUDA) |
| **Qwen4 MoE** (тест на 6 слоях) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Технические подробности движка Vulkan и требования к устройству</strong></summary>

- **Модель выполнения**: каждая операция токена выполняется одним compute dispatch (`shaders/ops.comp`, таблица операций читается по адресам буферов), записанным один раз в командный буфер с барьерами между ними. На RTX 3050 мегаядро CUDA остаётся быстрее (`127/147` против `112/116` на Qwen3-0.6B, BF16/`--hz`), потому что на барьерах между операциями GPU простаивает.
- **Пакетный prefill**: промпты обрабатываются порциями до 256 токенов (`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, ленивый рост буферов с 16 токенов и автоматический откат, LRU-кэш графов на 16 записей, `AMAF_VK_PREFILL=0` отключает). На Intel UHD (TGL) prefill ускоряется `10 → 28 tok/s` (534 токена). Промпт пакетом округляется иначе, чем по токену: когда у BF16 не осталось VRAM на пакетную обработку, а у `--hz` осталось, их логиты могут расходиться; с `AMAF_VK_PREFILL=0` в обоих случаях они совпадают бит в бит.
- **`--kvz` и снимки**: KVZ бит в бит (`Gemma 4 E2B` при `--ctx 2048`: KV `36 → 27.6 MiB`; `Qwen3-0.6B` на 300 токенах: переполнение 109 KB). Снимки работают на всех моделях, в том числе с `--kvz`.
- **Требования**: Vulkan 1.2 с адресами буферов, скалярной раскладкой блоков, 16-битным хранением, `shaderInt64` и размером подгруппы 32 (wave64 работает как два кластера по 32 дорожки). Для сборки нужен `glslc` (`GLSLC=path`). `lavapipe` не поддерживается. На AMD работает, но ещё не настроено: отчёты со Strix Halo в [#25](https://github.com/AmaLS367/AmaFloat/issues/25) и с Radeon RX 9070 в [#48](https://github.com/AmaLS367/AmaFloat/issues/48). Intel UHD (TGL) работает корректно (`0.2 tok/s` на Gemma 4 E2B).
- **Проверка**: `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan` (то же в `.github/workflows/vulkan-hw.yml`).

</details>

<a id="metal-engine"></a>

### Движок Metal (`amafloat-run --backend metal`)

> [!NOTE]
> Собран без Mac: сгенерированный MSL 3.0 проверяется в эмуляторе на CPU, а код хоста для Metal компилируется под `aarch64-apple-darwin`. Первые запуски на настоящем железе (M3 Max, Qwen3-0.6B и Qwen3-8B) дают одинаковые логиты для BF16 и `--hz`; `--hz` экономит 28–30% памяти под веса, но декодирует со скоростью 35–42% от BF16 ([результаты](../../community-benchmarks.md#12-apple-m3-max)). Бенчмарки и настройка приветствуются!

Использует тот же движок на Rust (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) поверх API `device.rs` из `amafloat-gpu`, а `ops.comp` компилируется при сборке (`glslc` → `spirv-cross --force-temporary` → MSL 3.0). На Apple Silicon с общей памятью все буферы лежат в общем хранилище (эксперты Qwen4, `--kv-host` и рабочие буферы prefill без копирования). Поддерживает все модели и флаги Vulkan (`--hz`, `--kvz`, пакетный prefill, снимки, `amafloat-serve`).

| Проверка пути Metal (эмулятор MSL на CPU) | против эталона (teacher forcing) | BF16 против `--hz` | KVZ против обычного KV |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | max \|Δlogit\| 0.28 (эталон на CPU), жадный вывод совпадает | бит в бит | бит в бит |
| **Qwen3.5-0.8B** | max \|Δlogit\| 0.47, жадный вывод совпадает | бит в бит | бит в бит |
| **Gemma 4 E2B** `--hz` | max \|Δlogit\| 0.63 против мегаядра CUDA | — | — |
| **Qwen4 MoE** (тест на 6 слоях) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | бит в бит | — |
| **Синтетический набор на 2 слоях** (Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | Полный набор `cargo test` (`KVZ`, `--kv-host`, `--expert-cache`, откат prefill, снимки) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Эмулятор Metal и заметки о сборке на macOS</strong></summary>

- Память threadgroup на GPU Apple равна 32 KB (вход матрицы, подготовленный в bf16, помещается до `K` = 15360; более широкие, например MLP в Muse Glimmer 30B, готовятся в памяти устройства). `AMAF_MTL_CORES` задаёт число ядер GPU вместо предполагаемого; `AMAF_MTL_U64=1` включает сборку с 64-битными потоками.
- Проверка в эмуляторе на CPU под Linux: `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### Отдельные ядра GPU (`amafloat-gpu`)

Набор ядер для `mistral.rs` (`hgemv` + bias, `dequant_bf16`, `gather_rows`) и 8-битный `hgemv8` (`LB = 8 / 10 / 12`), реализованные на Vulkan compute (GLSL → SPIR-V) и Metal (MSL) и совпадающие бит в бит с `reference.rs`.

`gpu-bench` (Vulkan, RTX 3050 Laptop, матрицы слоя 0 модели Qwen3.5-0.8B, Хаффман против обычного BF16):

| Матрица | BF16 | Хаффман (Vulkan) | Ускорение на Vulkan | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us` (`71.5 us` при `--gps 32`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong>Команды <code>amafloat-gpu</code> и заметки о железе</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- Проверено бит в бит на RTX 3050 (реплика FTZ) и встроенном GPU Intel UHD (TGL) (`DenormPreserve`). Intel UHD работает в ~10× раз медленнее BF16 из-за вытеснения регистров при SIMD32 (333 вытеснения).
- 8 бит (`LB = 10`, по умолчанию для FP8 / INT8): x0.58–0.62 против обычных 8 бит на Vulkan (x0.45 при `LB = 12`); CUDA x0.67–0.79. `AMAF_VK_STATS=1` печатает статистику конвейеров.

</details>

---

<a id="how-it-works"></a>

## ⚙️ Как это работает

Каждое значение BF16 состоит из **старшего байта (8 бит)** (знак + старшие 7 из 8 бит экспоненты: в обученных нейросетях распределён очень неравномерно) и **младшего байта (8 бит)** (последний бит экспоненты + 7 бит мантиссы: энтропия почти максимальная).

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

В `mistral.rs` (`AmaFloatLayer`) веса остаются сжатыми в VRAM, а каждая операция идёт своим путём:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Технические подробности: раскладка на GPU, декодирование в регистрах, пакетный prefill и спекулятивная проверка</strong></summary>

- **Раскладка (`crates/amafloat-core/src/hgemv.rs` &amp; `hgemv2.rs`)**: канонический код Хаффмана для старшего байта (`≤ 8` бит → таблица на 256 записей в разделяемой памяти), младший байт хранится как есть. Строки сгруппированы по `R = 4`, группы собраны в срезы, на дорожку приходится 4 независимых битовых потока, уложенных колонками слов ради слитных чтений. HZ2 (по умолчанию в мегаядре CUDA) соединяет прямой и обратный потоки в пары со своей высотой и использует подсказки предвыборки `L2::128B`.
- **Цикл декодирования и планирование**: 64-битный регистровый буфер с выравниванием влево пополняется на слово вперёд; FMA сохраняют порядок вычислений `dot8`. Варпы мегаядра берут срезы из атомарной очереди и заранее загружают первый срез в L2 до барьера сетки.
- **Доступ к произвольной строке (эмбеддинги)**: в мегаядре хранятся битовые смещения каждой 4-й группы (~3.8 MB), в `mistral.rs` (`amafloat_gather_rows`) срез находится за O(1), а строку декодирует один варп, без дополнительной VRAM.
- **Регистры и мощность**: `128` регистров, `2` блока на SM, `0` вытеснений. На RTX 3050 Laptop с 40 W декодер упирается в ALU (`~1360 MHz` против `~1560 MHz` для BF16).
- **Пакетный prefill**: таблицы операций на каждый токен порциями по `AMAF_PREFILL_T` (512; с `--hz` одна распаковка матрицы служит 2 порциям, с `--offload` одно копирование – 4); GEMV превращаются в `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish`; на `sm_80+` используется attention на тензорных ядрах в стиле FlashAttention-2 (`fattn.cu`).
- **Спекулятивная проверка (`SPEC_T = 4`)**: каждый вес декодируется один раз для 4 токенов-кандидатов с точным порядком суммирования обычного декодирования; состояния DeltaNet и кольца свёрток сохраняются и восстанавливаются до принятых токенов, поэтому жадный вывод совпадает байт в байт.
- **Микробенчмарки**: `gemv-bench hg` отдельно сравнивает Хаффман и BF16 (`x1.17–1.31` на RTX 3050); `--profile` с `-DHZ_TRACE` даёт временную шкалу по блокам.

</details>

---

<a id="architecture"></a>

## 🏗️ Архитектура и структура репозитория

| Компонент | Роль |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | Кодек Хаффмана на чистом Rust (без зависимостей от ML/GPU), varbit (`1..=64` бит) и сетки скрытого квантования (`rowint.rs`), контейнер `.amaf` (v3–v6, читает v1 и v2; CRC-32 на каждый тензор), чтение safetensors, статистика энтропии, раскладки для GPU (`hgemv.rs`, `hgemv2.rs`) и GEMV / деквантование / выборка строк на CPU через rayon (`cpu.rs`) |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | CLI `amafloat`: `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`, `mod` ([руководство](cli.md)) |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | Модификации весов (LoRA, DoRA, IA³, Heretic, дельта, замена) для моделей `.amaf`: слияние и накладка, на CPU и CUDA ([docs](modifications.md)) |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | Сканер закономерностей для `amafloat scan`: находит сжимаемую структуру в моделях `.gguf`, `.safetensors` и `.amaf` и оценивает её в байтах ([документация](cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | Постоянное мегаядро CUDA (`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, пакетный prefill), движки Vulkan и Metal (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), эталоны на candle (`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, `amafloat-serve` с API OpenAI/Ollama/Anthropic, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Ядра Vulkan (`amafloat.comp`, `vulkan.rs`) и Metal (`amafloat.metal`, `metal.rs`) (GEMV BF16 / 8 бит, деквантование, выборка строк); общие ядра движка (`ops.comp` → SPIR-V / MSL) за `device.rs`; реплика на CPU (`reference.rs`), `gpu-bench`, эмуляторы MSL на CPU (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | Общие для CLI и адаптера PyTorch декодеры блоков и словарей на CUDA, замеры VRAM и поиск формул; собирается без Python и PyTorch |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | Пакет PyTorch / `diffusers` **`amafloat-torch`** (`import amafloat`, отдельный от пакета CLI `amafloat` на PyPI): веса BF16/FP16/F32 в кодах Хаффмана и упакованные веса на сетке в VRAM, декодирование по группам (`kernels/flat.cu`) с предвыборкой в отдельном потоке, общие связанные веса, `pin_large`, `save` / `load`, `set_budget` и ноды ComfyUI в [`comfyui/`](../../../comfyui) ([docs/diffusion.md](diffusion.md), [docs/hidden-quantization.md](hidden-quantization.md)) |
| Интеграция `mistralrs-quant` | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), ядра CUDA (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), путь на CPU через `amafloat_core::cpu` и запасной `UnquantLinear` |

---

<a id="roadmap"></a>

## 🗺️ Планы

### ⚡ Скорость

Там, где декодирование BF16 уже упирается в пропускную способность памяти, `--hz` должен быть заметно быстрее BF16. Вне CUDA это пока не так: ограничивает декодер Хаффмана. Вывод при всём этом остаётся бит в бит.

- [ ] Бенчмарк декодера: несколько вариантов ядра GEMV, замеряемых одной короткой командой, для тестеров с GPU AMD и Apple
- [ ] Декодирование `--hz` на Metal: 32–42% от скорости BF16 на M3 Max ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Сначала 64-битные потоки (`AMAF_MTL_U64=1`), затем профиль по ядрам
- [ ] Декодирование BF16 на Metal для Muse Glimmer 30B: 2.0 tok/s на 128 токенах на M3 Max, у llama.cpp ~7.1 ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Сначала измерить, во что обходится чтение широких входов GEMV из памяти устройства: модель поменьше с этим и без (`AMAF_VK_XCAP`)
- [ ] Metal, долгие запуски больших моделей: одна и та же модель даёт 4.1 tok/s на 16 токенах и 2.0 на 128. Выяснить почему (нехватка памяти, нагрев или наш код)
- [ ] Декодирование `--hz` на Vulkan на AMD: всего +4.8% / +6.0% к BF16 для Qwen3-4B / 8B на RX 9070 ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), 13.9 tok/s у Qwen4-35B-A3B на Strix Halo ([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). Проливы SGPR в `op_gemv_hz` убраны (64-битные деления); нужен новый замер на настоящей карте
- [ ] Крошечные модели с `--hz`: −13.5% у Qwen3.5-0.8B на RX 9070, −57.9% у Qwen3-0.6B на M3 Max
- [ ] Prefill на Metal: матричные инструкции SIMD-group для GEMM (Qwen3-8B BF16 читает 241 tok/s на M3 Max, llama.cpp 827 на более длинном промпте; Muse Glimmer 30B 5–24 tok/s на 177 токенах, с разбросом между запусками)
- [ ] Prefill на Vulkan: GEMM на cooperative matrix и ядро attention для prefill
- [ ] Prefill с `--hz`: сейчас каждый блок сначала декодирует каждую матрицу в BF16 (от −8% до −30% у Qwen3-4B на RX 9070)
- [ ] Время загрузки с `--hz`: хранить раскладку для GPU в `.amaf`, а не сжимать веса заново при каждом старте (Qwen3-8B на RX 9070: 12.4 с, BF16 5.1 с)

### Ближайшее

- [ ] Поддержка движков basalt / strata
- [ ] Vulkan: `--offload` для плотных моделей
- [ ] Windows: проверить TUI и установщик для ComfyUI на реальном ПК

### Позже

- [ ] Диффузия: бенчмарки FLUX.1 / Wan 14B / SD3.5, включая скорость LoRA на широких моделях
- [ ] Сжатые таблицы n-грамм помимо поблочного чтения `.amaf` для Qwen4: быстрый поиск записи за O(1) для общих задач

### `--bit-split` дальше

- [ ] MoE больше объёма RAM: точные биты редко используемых экспертов на SSD
- [ ] Вместе с `--offload`: часть слоёв сетки тоже в RAM хоста, для плотных моделей 7–8B на 4 GB
- [ ] Вместе с `--kvz`, для более длинного контекста в той же VRAM
- [ ] Gemma 4 из `.amaf`: чтение отдельных строк послойного эмбеддинга
- [ ] `--gpus`
- [ ] Vulkan и Metal

### Ждёт железа

- [ ] Metal: GEMV на несколько токенов для `--parallel`

### Исследования

- [ ] Предсказание весов по другим строкам, за пределами энтропии отдельных весов

### Эксперименты

Идеи, которые стоит собрать и измерить, а не обещания. Останутся, только если окажутся быстрее при том же выводе.

- 🧪 `--bit-split`: черновик из обычных 5–6-битных весов без кодов Хаффмана. Черновик занимает больше половины времени и упирается в декодирование, а не в пропускную способность памяти
- 🧪 `--bit-split`: проверка 8 токенов за проход по весам вместо 4, чтобы длинные черновики окупались

<details>
<summary><strong>Готовые этапы (19 выполнено)</strong></summary>

- [x] Кодек и контейнер: `.safetensors` ↔ `.amaf` (CRC-32 на каждый тензор, произвольная битность `1..=64`, 8-битный GEMV `FP8`/`INT8`, скрытое квантование `rowint` / `f32_wide`), эталон на CPU (`amafloat-core`)
- [x] CLI `amafloat` на PyPI (`pip install amafloat`) и отдельные ZIP в GitHub Release с `run`, `serve`, `benchmark`, `pull`, `doctor` и инструментами кодека
- [x] Быстрое постоянное мегаядро CUDA для BF16 (~90% от предела) и декодирование Хаффмана в VRAM `--hz` (парные потоки HZ2 + предвыборка `L2::128B`)
- [x] Нативный `K % 256 ≠ 0` в `HgemvLayout` (без дополнения нулями)
- [x] Архитектуры: Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5 (DeltaNet + attention с гейтом), LFM3, Gemma 4 (плотная), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3 (слои в цикле), Dory 2.0 (слои в цикле, CUDA), Qwen4-35B-A3B MoE (`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] Спекулятивное декодирование (`--spec`, поиск по промпту на всех моделях мегаядра, кроме Dory 2.0), головы MTP моделей Qwen3.5 и SenseNova-Loop (`--mtp`) и черновые модели DFlash 2 (`--dflash`, ×1.24–×1.90 на Nanbeige4.3-3B), вывод совпадает байт в байт
- [x] Одновременная обработка запросов в `amafloat-serve` (`--parallel`, до 4 запросов за шаг, логиты бит в бит; все модели на CUDA и Vulkan, включая Qwen4 MoE; также с `--kvz`, а на CUDA и с `--bit-split`)
- [x] Разделение слоёв между GPU (`--gpus 0,1`, неравные доли через `--gpu-layers`) в мегаядре CUDA, `serve` и `benchmark`
- [x] Выгрузка слоёв плотных моделей на CPU/RAM (`--offload`): по PCIe, бит в бит, или на CPU; мегаядро CUDA
- [x] Веса с разделением битов ([`--bit-split`](#bit-split)): 43–44 % размера весов BF16 в VRAM (34 % с `grid`), остальные биты в RAM хоста, жадный вывод бит в бит, все плотные модели; мегаядро CUDA
- [x] Пакетный prefill (cuBLAS GEMM + ядро на тензорных ядрах `sm_80+` в стиле FlashAttention-2)
- [x] KV-кэш со сжатием без потерь (`--kvz`) на CUDA, Vulkan и Metal
- [x] Сервер OpenAI / Ollama / Anthropic (`amafloat-serve`): потоковая выдача, вызовы инструментов, структурированный вывод (`llguidance`), logprobs, `n`, кэш разговоров (`--cachez`: сжатый без потерь)
- [x] Интеграция с `mistral.rs` (`--isq amaf` на CUDA и CPU)
- [x] Бэкенд Vulkan (`amafloat-run` / `amafloat-serve --backend vulkan` + ядра `amafloat-gpu`): пакетный prefill (×4.7–×8.9), `--kvz`, снимки, Qwen4 MoE
- [x] Бэкенд Metal (`--backend metal`): ядра MSL 3.0 и движок проверены эмуляцией на CPU и сборкой под `aarch64-apple-darwin`
- [x] Бэкенд OpenGL (`--backend opengl`, Linux): Llama-подобные модели в BF16 на GPU без Vulkan, проверен на Fermi GT 730
- [x] Диффузия (`amafloat-torch` + ноды ComfyUI): SANA 600M (`−280 MiB`), Wan2.1 1.3B (`−896 MiB`), гибридный бюджет VRAM `set_budget`
- [x] CI без GPU: rustfmt, clippy `-D warnings`, тесты, проверка SDK с `--engine mock`, сборка PTX для CUDA в контейнере

</details>

---

<a id="contributing"></a>

## 🤝 Участие в проекте

Сообщения об ошибках, бенчмарки на вашем железе (особенно Apple Silicon и GPU AMD) и новые архитектуры приветствуются: см. [CONTRIBUTING.md](../../../CONTRIBUTING.md). `scripts/check.sh` запускает те же проверки, что и CI, без GPU. Что и когда изменилось: [CHANGELOG.md](../../../CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Предшественники и лицензия

| Проект | Связь |
| :--- | :--- |
| **DFloat11** | Сжатие весов LLM без потерь энтропийным кодированием |
| **[NWC](https://github.com/parda21/NWC)** | Нейросетевое сжатие весов |
| **[nf12](https://github.com/dphnAI/nf12)** | Сжатие весов с плавающей точкой без потерь или почти без потерь |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Быстрая распаковка на GPU для обслуживания LLM |
| **[q12h](https://github.com/wcarsond/q12h)** | bf16 без потерь с фиксированным шагом для весов и KV-кэша FlashAttention (Q12KV); вдохновил сжатие KV-кэша без потерь в AmaFloat |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | Быстрый движок инференса LLM на Rust, в который встроена интеграция `--isq amaf` |

Лицензия [Apache-2.0](../../../LICENSE).

---

[🌐 Все языки](../README.md) · [Командная строка](cli.md) ➡️
