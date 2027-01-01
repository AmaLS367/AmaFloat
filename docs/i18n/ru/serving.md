🌐 [English](../../../docs/serving.md) · **Русский** · [简体中文](../zh-CN/serving.md) · [日本語](../ja/serving.md) · [한국어](../ko/serving.md) · [Español](../es/serving.md) · [Português (Brasil)](../pt-BR/serving.md) · [Français](../fr/serving.md) · [Deutsch](../de/serving.md) · [Italiano](../it/serving.md) · [Türkçe](../tr/serving.md)

[Обзор](README.md) · [Командная строка](cli.md) · **Сервер** · [Диффузия](diffusion.md) · [ComfyUI](comfyui.md) · [Старые GPU](older-gpus.md) · [Скрытое квантование](hidden-quantization.md) · [Любая битность и 8 бит](varbit-and-8bit.md) · [Бенчмарки моделей](model-benchmarks.md) · [Бенчмарки сообщества](community-benchmarks.md)

> Это перевод. Если он расходится с [английским оригиналом](../../serving.md), верен оригинал.

---

# 🛰️ Модели AmaFloat через API OpenAI, Ollama и Anthropic

`amafloat-serve` запускает модель на движке AmaFloat (мегаядро CUDA, Vulkan или Metal) и отдаёт её по HTTP сразу через три API: OpenAI (`/v1/chat/completions`), Ollama (`/api/chat`) и Anthropic (`/v1/messages`). Подойдёт любой клиент, который понимает один из них: Unsloth Studio, Open WebUI, пакеты Python `openai`, `ollama` и `anthropic`, `curl` и другие.

> [!NOTE]
> Веса лежат в VRAM сжатыми без потерь (`--hz`). Вывод бит в бит тот же, что у BF16, а памяти нужно около 2/3.

- 📋 [1. Требования](#1-requirements)
- 🔨 [2. Сборка](#2-build)
- 📥 [3. Где взять модель](#3-get-a-model)
- 🚀 [4. Запуск сервера](#4-start-the-server)
- ✅ [5. Проверка работы](#5-check-that-it-works)
- 🦥 [6. Подключение Unsloth Studio](#6-connect-unsloth-studio)
- 🔌 [7. Другие клиенты](#7-other-clients)
- 🌐 [8. Доступ с другой машины](#8-access-from-another-machine)
- 📖 [9. Справочник API](#9-api-reference)
- ⚠️ [10. Ограничения](#10-limitations)
- 🛠️ [11. Решение проблем](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. Требования

**Самый быстрый путь (без CUDA toolkit и Rust):** установите пакет PyPI (`pip install amafloat`) или скачайте ZIP из [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) (Windows x64 и Linux x86-64 с glibc 2.39+, драйвер Vulkan 1.2 на AMD / Intel / NVIDIA и `curl`) и запустите `amafloat serve owner/model`, см. [руководство по CLI](cli.md).

**Для сборки из исходников** (нужна для мегаядра CUDA, `--mtp` и Metal на macOS):

- **CUDA (NVIDIA):** Turing или новее (`sm_75+`: T4, RTX 20xx–50xx, A10, A100, L4, H100, ...), CUDA toolkit (12.x или 13.x) с подходящим драйвером (`nvidia-smi`), Linux или Windows. GTX 10xx и P100: см. [Старые GPU NVIDIA](older-gpus.md).
- **Vulkan (AMD / Intel / NVIDIA):** драйвер Vulkan 1.2 и `glslc` (shaderc / Vulkan SDK).
- **Metal (Apple Silicon):** macOS с Metal 3, `glslc` и `spirv-cross` (`brew install shaderc spirv-cross`; на железе Apple ещё не запускалось).
- **Только CPU / Mock:** инструменты для GPU не нужны (`--no-default-features`).
- **Rust:** установите через [rustup](https://rustup.rs).

<a id="2-build"></a>

## 🔨 2. Сборка

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

В `target/release/` появятся три исполняемых файла:

| Исполняемый файл | Назначение |
| :--- | :--- |
| `amafloat` | Чат, загрузка моделей, запуск сервера, сжатие `.safetensors` в `.amaf` ([руководство](cli.md)) |
| `amafloat-run` | Один промпт из командной строки (скорость, VRAM, перплексия) |
| `amafloat-serve` | Сервер (API OpenAI, Ollama и Anthropic) |

CUDA toolkit находится автоматически через `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH` или стандартные пути (`.cargo/config.toml` задаёт только `CUDA_COMPUTE_CAP` и `CUDARC_CUDA_VERSION`). В Windows с CUDA 13+ собирайте из командной строки Visual Studio x64 Native Tools (`vcvars64.bat`) с `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` (это нужно `candle-kernels`) и добавьте `<CUDA>\bin\x64` в `PATH`, если запускаете собранный `.exe` напрямую, без `cargo run`.

**GTX 10xx или P100?** Им нужна отдельная сборка с CUDA 12: см. [Старые GPU NVIDIA](older-gpus.md).

Первая сборка идёт долго, в основном из-за ядер CUDA в candle. На машине с 2 ядрами она занимает около 25 минут.

<a id="3-get-a-model"></a>

## 📥 3. Где взять модель

**Вариант A: готовая модель.** В [коллекции AmaFloat](https://hf.co/collections/AmaLS367/amafloat) на Hugging Face лежат модели, уже сжатые в `.amaf`, вместе с конфигурацией и токенизатором:

```bash
pip install -U "huggingface_hub[hf_xet]"
hf download AmaLS367/Qwen3.5-0.8B-AmaFloat --local-dir models/Qwen3.5-0.8B-AmaFloat
```

- `AmaLS367/SmolLM2-360M-Instruct-AmaFloat`
- `AmaLS367/Qwen2.5-0.5B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-0.6B-AmaFloat`
- `AmaLS367/Qwen3.5-0.8B-AmaFloat`
- `AmaLS367/LFM3-1.7B-AmaFloat`
- `AmaLS367/gemma-4-E2B-it-AmaFloat`
- `AmaLS367/Nanbeige4.3-3B-AmaFloat`
- `AmaLS367/Phi-4-mini-instruct-AmaFloat`
- `AmaLS367/Phi-3.5-mini-instruct-AmaFloat`
- `AmaLS367/Qwen2.5-7B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-8B-AmaFloat`
- `AmaLS367/Qwen3.5-9B-AmaFloat`
- `AmaLS367/SenseNova-Loop-9B-AmaFloat` (нужен AmaFloat 0.3.0)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat` (нужен AmaFloat 0.3.0, собранный из исходников с CUDA)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat` (около 38 GB VRAM)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat` (MoE, 76 GB: эксперты, которые не помещаются в VRAM, работают из RAM хоста)

С `--hz` веса занимают около 2/3 размера BF16, примерно 1.35 GB VRAM на миллиард параметров. Оставьте ещё около 1 GB под KV-кэш и буферы. Исключение — Qwen4-35B-A3B: если все эксперты в RAM хоста, модели нужно 4129 MiB VRAM плюс контекст CUDA, а не поместившиеся эксперты лежат в RAM хоста (до 44920 MiB, см. [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)).

**Вариант B: сжать модель самому.** Скачайте исходную модель BF16, затем сожмите её веса:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

Папка сжимается в папку шардов `.amaf`, по одному на каждый файл `.safetensors`. Исходную папку сохраните: сервер читает из неё `config.json`, `tokenizer.json` и шаблон чата.

**Поддерживаемые архитектуры:** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0 (только CUDA), Muse Glimmer 1.5 и Llama-подобные модели (Llama, Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). Веса должны быть в BF16.

<a id="4-start-the-server"></a>

## 🚀 4. Запуск сервера

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

Когда сервер готов, он печатает:

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

Теперь он доступен на `http://127.0.0.1:8080/v1`. На каждый запрос печатается одна строка со скоростью prefill и декодирования.

<a id="options"></a>

### Опции

| Опция | По умолчанию | Значение |
| :--- | :--- | :--- |
| `--model <dir>` | обязательно | Папка с `config.json`, `tokenizer.json` и конфигурацией токенизатора |
| `--weights <path>...` | `*.safetensors` модели | Файлы `.amaf` или папка с шардами `.amaf` |
| `--hz` | выключено | Держать веса в VRAM сжатыми (рекомендуется). Без опции веса лежат в VRAM в BF16 |
| `--kvz` | выключено | KV-кэш со сжатием без потерь (`~0.77–0.81×` VRAM под KV) для Llama-подобных моделей, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer и Qwen4; не для Dory 2.0 |
| `--spec` | выключено | Спекулятивное декодирование с черновиками из промпта для жадных и сэмплированных запросов, структурированного вывода и logprobs (мегаядро CUDA; Vulkan для чисто attention Llama-подобных моделей и Qwen4 без `--kvz`; вывод тот же, что и без него, при том же seed) |
| `--mtp` | выключено | Только Qwen3.5 и SenseNova-Loop (мегаядро CUDA, включает `--spec`, несовместимо с `--kvz`): черновики от головы `mtp.*` |
| `--dflash <dir>` | выключено | Черновая модель DFlash 2 (`config.json` + `.amaf` или `.safetensors`) для Llama-подобных целевых моделей, таких как Nanbeige 4.3, а также Muse Glimmer / Qwen4 на одном GPU (мегаядро CUDA или Vulkan, включает `--spec`, несовместимо с `--kvz` / `--mtp`) |
| `--assistant <dir>` | выключено | Ассистент Gemma 4 от Google (`google/gemma-4-E2B-it-assistant` / `-E4B-`) как черновая модель для своей Gemma 4 (мегаядро CUDA на одном GPU, включает `--spec`, несовместимо с `--kvz` / `--bit-split` / `--parallel`) |
| `--backend <api>` | `cuda` (если собран), иначе `metal` / `vulkan` | Бэкенд GPU: `cuda`, `vulkan`, `metal` или [`opengl`](older-gpus.md#opengl) (Linux, очень старые GPU) |
| `--device <n>` | первый дискретный GPU | Номер устройства Vulkan (в порядке `gpu-bench list`, или `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle` (эталон на CPU с `--cpu`) или `mock` ([проверка клиентов без GPU](#mock-engine)) |
| `--ctx <n>` | 4096 | Длина контекста (KV-кэш) для Llama-подобных моделей и Qwen4. У Qwen3.5 всегда 8192 |
| `--host <addr>` | `127.0.0.1` | Адрес для подключений; `0.0.0.0` — все интерфейсы |
| `--port <n>` | `8080` | Порт |
| `--alias <name>` | имя папки | ID модели, который сообщает `/v1/models` |
| `--api-key <key>` | нет | Требовать `Authorization: Bearer <key>` (или `x-api-key: <key>`). Повторите опцию или перечислите ключи через запятую, чтобы принимать несколько; работает и `AMAFLOAT_API_KEY` |
| `--cors-origin <url>` | любой источник | Источники браузера, разрешённые CORS, например `http://localhost:3000`; для нескольких повторите опцию |
| `--parallel <n>` | 1 | Сколько запросов генерируется одновременно (1–4), см. [Как обрабатываются запросы](#conversation-cache). У каждого свой KV-кэш на `--ctx` токенов в VRAM |
| `--max-queue <n>` | 64 | Запросы, ожидающие модель сверх этого числа, получают `503` с `Retry-After` (0: без ограничения) |
| `--rate-limit <n>` | выключено | Запросов в минуту с одного IP; сверх этого — `429` с `Retry-After`. `/health` и `/metrics` не ограничиваются |
| `--no-access-log` | выключено | Не печатать строку на каждый HTTP-запрос (клиент, метод, путь, статус, время) |
| `--config <file>` | нет | Читать опции из файла TOML или JSON ([ниже](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | Переменные шаблона чата по умолчанию, например `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`: размышления идут в `reasoning_content`; `none`: остаются в `content` |
| `--cache-slots <n>` | 8 | Сколько прежних разговоров хранить в RAM хоста ([Кэш разговоров](#conversation-cache)); 0 отключает кэш |
| `--cache-ram <MiB>` | 4096 | RAM хоста под эти разговоры |
| `--cachez` | выключено | Сжимать их без потерь примерно до ⅔ RAM ([Кэш разговоров](#conversation-cache)) |
| `--gpus <ids>` | один GPU | CUDA: разделить слои между несколькими GPU, например `0,1`; `--gpu-layers 10,18` задаёт число слоёв на каждый GPU ([подробнее](cli.md#several-gpus)) |
| `--variant <name=path>` | нет | LFM3, CUDA: отдавать изменённые копии модели рядом с ней ([Варианты модели](#model-variants)) |
| `--offload [N]` | выключено | Плотные модели, CUDA: последние N слоёв в RAM хоста; без числа — столько, сколько не помещается в VRAM ([подробнее](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie`: GPU читает их по PCIe; `cpu` / `cpu-hz`: CPU считает на весах BF16 / сжатых весах |
| `--bit-split [MODE]` | выключено | Плотные модели (не Qwen4 MoE), CUDA: около 44 % весов BF16 в VRAM (34 % с `grid`), остальные биты в RAM хоста, ответы те же, что у BF16. Несовместимо с `--hz` и `--spec` ([подробнее](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | свободная VRAM | Только Qwen4: VRAM под маршрутизируемых экспертов; остальные остаются в RAM хоста |
| `--expert-cache` | выключено | Только Qwen4: самые используемые эксперты переезжают в отведённую VRAM (декодирование ×2.6 при бюджете 24 GB). На CUDA каждый эксперт хранится один раз, в VRAM или RAM хоста; на Vulkan / Metal в RAM хоста остаются все |
| `--reserve <MiB>` | 1024 | Только Qwen4: сколько VRAM оставить свободной при размещении экспертов |
| `--kv-host` | выключено | Только Qwen4: KV-кэш в RAM хоста (длинный контекст) |

<a id="model-variants"></a>

### Варианты модели

`--variant NAME=PATH` (можно повторять) отдаёт изменённые копии модели рядом с ней. `PATH` — это дельта `.amaf` (`amafloat compress --base`), обычные веса (`.amaf` / `.safetensors`) или папка с ними. Тензоры, равные базовым, в VRAM общие.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

Запрос, где `model` равно `heretic`, использует эти веса; любое другое имя — базовую модель. `/v1/models` и `/api/tags` показывают обе. Переключение занимает десятки миллисекунд, а в кэше разговоров у каждой модели свои записи. Только LFM3 на мегаядре CUDA; несовместимо с `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash` и `--gpus`.

<a id="config-file"></a>

### Файл конфигурации

Любую опцию можно задать и в файле TOML (или `.json`): ключами служат длинные имена опций, список повторяет опцию. Опции командной строки важнее файла.

```toml
# serve.toml
model = "models/qwen3.5-0.8B"
weights = ["qwen.amaf"]
hz = true
host = "0.0.0.0"
port = 8080
api_key = ["key-for-studio", "key-for-webui"]
rate_limit = 120
chat_template_kwargs = { enable_thinking = true }
```

```bash
./target/release/amafloat-serve --config serve.toml
./target/release/amafloat-serve --config serve.toml --port 8081   # same, another port
```

### Остановка

`Ctrl-C` или `SIGTERM` (`systemctl stop`, `docker stop`) прекращает приём подключений и даёт текущим запросам завершиться, включая потоковые; второй `Ctrl-C` завершает работу сразу.

### Примеры

```bash
# Qwen3 8B with a 16k context
./target/release/amafloat-serve --model models/Qwen3-8B-AmaFloat --weights models/Qwen3-8B-AmaFloat \
    --hz --ctx 16384

# Thinking on by default (Qwen3, Qwen3.5)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat --weights models/Qwen3.5-0.8B-AmaFloat \
    --hz --chat-template-kwargs '{"enable_thinking": true}'

# Qwen4 MoE larger than VRAM: the experts that do not fit stay in host RAM
./target/release/amafloat-serve --model models/Qwen4-35B-A3B-AmaFloat --weights models/Qwen4-35B-A3B-AmaFloat \
    --hz --ctx 32768
```

<a id="5-check-that-it-works"></a>

## ✅ 5. Проверка работы

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

Добавьте `"stream": true`, чтобы получать ответ токен за токеном (Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Подключение Unsloth Studio

Проверено с Unsloth Studio 2026.12.5 в Linux.

**1. Установите и запустите Studio.** Подробности в [документации Unsloth](https://unsloth.ai/docs/get-started/install/linux).

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Если Studio нужна только для чата с AmaFloat, можно не ставить PyTorch, который занимает несколько GB: `curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. Обучение в Studio тогда недоступно.

Откройте `http://127.0.0.1:8888` и при первом запуске задайте пароль.

**2. Запустите `amafloat-serve`**, как в [разделе 4](#4-start-the-server), на порту 8080 (или любом другом, кроме порта Studio).

**3. Добавьте подключение.**

1. В Studio откройте **Settings** (шестерёнка слева внизу) → **Connections**.
2. В разделе **Add a connection** выберите **Custom**.
3. Заполните поля:
   - **Connection name**: `AmaFloat` (любое имя).
   - **API type**: `OpenAI Chat Completions` (по умолчанию).
   - **Base URL**: `http://127.0.0.1:8080/v1`.
   - **API key**: оставьте пустым, если сервер запущен без `--api-key`.
4. Нажмите **Load available models**. Studio прочитает `/v1/models` и отметит модель.
5. Нажмите **Add connection**. Подключение получит статус **Connected**.

**4. Чат.** Закройте Settings, нажмите на выбор модели в поле сообщения (**Select model**), откройте вкладку **AmaFloat** и выберите модель. Настройки сэмплирования Studio (temperature, top-p, top-k, min-p, штрафы, max tokens) передаются серверу.

Кнопки **Search** и **Tools** в Studio используют вызовы инструментов; сервер поддерживает их для моделей Qwen, Gemma 4 и Muse Glimmer (см. [Вызовы инструментов](#tool-calls)).

<a id="7-other-clients"></a>

## 🔌 7. Другие клиенты

Для любого клиента, совместимого с OpenAI, подойдут такие настройки:

| Настройка | Значение |
| :--- | :--- |
| Базовый URL | `http://127.0.0.1:8080/v1` |
| Ключ API | ключ из `--api-key`; без `--api-key` — любой текст (он игнорируется) |
| Модель | ID из `/v1/models` (имя папки или `--alias`) |

**Проверенные клиенты.** Каждый клиент ниже мы проверили с `amafloat-serve` 2026-12-09 на Qwen3.5-0.8B по описанным здесь шагам:

| Клиент | Версия | Что проверено |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | Проверка подключения, список моделей, чат с историей, потоковая выдача |
| Open WebUI | 0.14.0 (Docker) | Проверка подключения с ключом API, чат, потоковая выдача, заголовки чатов и уточняющие вопросы |
| SillyTavern | 1.19.1 | Подключение, список моделей, чат, потоковая выдача |
| LibreChat | 0.8.9 (Docker) | Своя точка подключения, список моделей, чат, заголовки чатов |
| Continue | CLI 1.5.47 | Ответ в режиме без интерфейса (`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, чат, потоковая выдача |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

Другие клиенты, совместимые с OpenAI, должны работать с теми же настройками, но мы их не проверяли.

### Python (пакет `openai`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Write a haiku about rivers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none", model="qwen3.5-0.8B")
print(llm.invoke("What is the capital of Italy?").content)
for chunk in llm.stream("Count from 1 to 5."):
    print(chunk.content, end="", flush=True)
```

<a id="open-webui"></a>

### Open WebUI

Open WebUI обычно работает в Docker. Внутри контейнера `127.0.0.1` — это сам контейнер, поэтому ему нужен способ достучаться до сервера на хосте.

**Linux (проверено):** запустите контейнер в сети хоста. Тогда `127.0.0.1` — это хост, и сервер может по-прежнему слушать только `127.0.0.1`. Собственный порт Open WebUI меняется на 3000, потому что 8080 занят `amafloat-serve`:

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Откройте `http://127.0.0.1:3000`, затем:

1. Откройте **Settings** → **Connections** (в разделе администратора).
2. Нажмите **+** (**Add Connection**) → **OpenAI-Compatible (Chat Completions)**.
3. В поле **URL** введите `http://127.0.0.1:8080/v1`. Оставьте **Auth** на **Bearer** и введите ключ API (любой текст, если сервер запущен без `--api-key`).
4. Нажмите **Verify Connection**. Open WebUI покажет "Server connection verified".
5. Нажмите **Save**. Модель появится в списке моделей нового чата.

**macOS и Windows (Docker Desktop):** оставьте обычный для Open WebUI `-p 3000:8080` и укажите URL `http://host.docker.internal:8080/v1`. В Linux это тоже работает с `--add-host=host.docker.internal:host-gateway` и сервером на `--host 0.0.0.0`, если файрвол не блокирует мост Docker. `ufw` по умолчанию блокирует. Тогда проверка подключения завершается по таймауту, и нужен `--network host`, как выше.

### SillyTavern

1. Нажмите на значок вилки (**API Connections**).
2. **API**: **Chat Completion**.
3. **Chat Completion Source**: **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)**: `http://127.0.0.1:8080/v1`. Если сервер требует ключ API, введите его в **Custom API Key**.
5. Нажмите **Connect**. Статус сменится на **Valid**, а модель появится в **Available Models**.

SillyTavern отправляет системные сообщения посреди разговора. Некоторые шаблоны чата, в том числе Qwen3.5, принимают системные сообщения только в начале. Если шаблон отклоняет сообщения, сервер переставляет их туда, где шаблон их примет, и собирает промпт заново (см. [раздел 9](#9-api-reference)).

### LibreChat

Добавьте свою точку подключения в `librechat.yaml`:

```yaml
endpoints:
  custom:
    - name: 'AmaFloat'
      apiKey: 'none'          # or the key from --api-key
      baseURL: 'http://127.0.0.1:8080/v1'
      models:
        default: ['qwen3.5-0.8B']
        fetch: true           # read the model list from /v1/models
      titleConvo: true
      titleModel: 'current_model'
```

Перезапустите LibreChat, затем выберите **AmaFloat** → модель в меню моделей.

В установке LibreChat через Docker API работает в контейнере, поэтому с `127.0.0.1` та же сложность, что и в Open WebUI. Мы проверили это в Linux с сервисом `api` в сети хоста и таким `docker-compose.override.yml`:

```yaml
services:
  api:
    network_mode: host
    ports: !reset []
    extra_hosts: !reset []
    environment:
      - MONGO_URI=mongodb://127.0.0.1:27017/LibreChat
      - MEILI_HOST=http://127.0.0.1:7700
    volumes:
      - type: bind
        source: ./librechat.yaml
        target: /app/librechat.yaml
  mongodb:
    ports: ["127.0.0.1:27017:27017"]
  meilisearch:
    ports: ["127.0.0.1:7700:7700"]
```

В Docker Desktop используйте `baseURL: 'http://host.docker.internal:8080/v1'`.

### Continue

Добавьте модель в `config.yaml` Continue (`~/.continue/config.yaml`):

```yaml
name: amafloat
version: 0.0.1
schema: v1
models:
  - name: AmaFloat
    provider: openai
    model: qwen3.5-0.8B
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    roles: [chat, edit, apply]
```

Проверено с CLI Continue (`cn -p "..." --config config.yaml`). Расширения для VS Code и JetBrains читают тот же `config.yaml`, но их мы не проверяли. В режиме агента модель может вызывать инструменты, если она есть в списке раздела [Вызовы инструментов](#tool-calls).

<a id="8-access-from-another-machine"></a>

## 🌐 8. Доступ с другой машины

По умолчанию сервер принимает подключения только с той же машины. Есть два варианта:

- **Туннель SSH** (рекомендуется): на клиентской машине выполните `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` и используйте там `http://127.0.0.1:8080/v1`.
- **Слушать сеть:** `--host 0.0.0.0 --api-key <secret>`, затем `http://<gpu-host>:8080/v1` с этим ключом. Сервер говорит по обычному HTTP. Используйте его только в доверенной сети или поставьте перед ним обратный прокси с TLS.

<a id="9-api-reference"></a>

## 📖 9. Справочник API

| Метод | Путь | Описание |
| :--- | :--- | :--- |
| `GET` | `/health` | `{"status":"ok"}`, когда модель загружена |
| `GET` | `/v1/models` | Модель и её копии `--variant`; `meta.n_ctx` — длина контекста |
| `POST` | `/v1/chat/completions` | Чат; `stream` для SSE |
| `POST` | `/v1/completions` | Дополнение обычного текста; `stream` для SSE |
| `POST` | `/v1/audio/speech` | Синтез речи, если модель речевая ([документация](speech.md)) |
| `POST` | `/apply-template` | Возвращает `{"prompt": ...}`: промпт чата, который увидела бы модель |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Счётчики Prometheus: запросы, токены, время, очередь, кэш |
| `POST` | `/v1/messages` | Anthropic Messages API ([ниже](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic: длина промпта |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | API Ollama ([ниже](#ollama-api)) |

**Поддерживаемые поля запроса (OpenAI):** `messages`, `prompt`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (строка или список), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`, `n` (до 16), `logprobs`, `top_logprobs` (до 20), `logit_bias`, `echo` (`/v1/completions`) и два поля вне OpenAI: `json_schema` (схема, как в llama.cpp) и `grammar` ([грамматика Lark](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md) в диалекте llguidance). Остальные поля игнорируются.

- **`n`:** варианты генерируются один за другим с seed, равными `seed`, `seed + 1`, ... Промпт обрабатывается один раз.
- **`logprobs`:** логарифмы вероятностей собственного распределения модели (до настроек сэмплирования, `logit_bias` и ограничений). `/v1/completions` принимает `logprobs: <k>`, как в старом API.
- **`echo`** (`/v1/completions`): текст начинается с промпта. С `logprobs` логарифмы вероятностей получают и токены промпта (первый — `null`), а `max_tokens: 0` возвращает только их: так можно считать перплексию. Промпт тогда подаётся по одному токену с пустого кэша, как в `amafloat-run --ppl`, поэтому перплексия одинакова (Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023 токена: `12.5496` в обоих случаях).
- **`logit_bias`:** `{"<token id>": bias}` прибавляется к логитам; `-100` запрещает токен. ID выдаёт `/tokenize`.

- **Настройки сэмплирования по умолчанию** берутся из `generation_config.json` модели. `temperature: 0` включает жадное декодирование.
- **`max_tokens`** по умолчанию равен остатку контекста для чата и 16 для `/v1/completions` (как в API OpenAI).
- **Шаблон чата:** собственный шаблон Jinja модели (`chat_template.jinja` или `chat_template` в `tokenizer_config.json`), собранный так же, как в `transformers`. Модели без шаблона получают ChatML или Llama 3, в зависимости от их специальных токенов.
- **Модели с размышлениями** (Qwen3, Qwen3.5, Qwen4) следуют настройке своего шаблона: у Qwen3.5 размышления выключены, у Qwen3 включены. Для отдельного запроса их переключает `"chat_template_kwargs": {"enable_thinking": true}`. Текст размышлений возвращается в `reasoning_content`, отдельно от `content`, если сервер не запущен с `--reasoning-format none`.
- **Содержимое сообщения** может быть строкой или списком частей `{"type": "text"}`. Роль `developer` считается ролью `system`.
- **Строгие шаблоны:** если шаблон чата отклоняет сообщения, сервер переставляет их и собирает промпт заново. Начальные системные сообщения объединяются в одно, более поздние превращаются в сообщения пользователя, а идущие подряд сообщения одной роли склеиваются. Если сообщений пользователя не осталось, им становится системное. Ошибку шаблона (400) запрос получает, только если и это не помогло.
- **`finish_reason`** равен `stop` (конец последовательности, стоп-строка или конец грамматики), `length` (достигнут `max_tokens` или заполнен контекст) или `tool_calls`.
- **Ошибки** приходят в формате OpenAI: `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 Вызовы инструментов

Инструменты из поля `tools` попадают в промпт в том виде, который задаёт шаблон чата модели. Когда модель вызывает инструмент, в ответе есть `tool_calls` в формате OpenAI и `finish_reason: "tool_calls"`. Результат отправьте обратно сообщением `tool`, как в API OpenAI.

| Формат вызова | Модели |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **Потоковая выдача:** текст до вызова идёт потоком как обычно. Сам вызов приходит одним фрагментом, когда модель его закончила, с целой строкой `arguments`.
- **`tool_choice`:** при `"auto"` (по умолчанию) решает модель; неверно составленный вызов тогда возвращается обычным `content`. `"required"` или `{"type": "function", "function": {"name": ...}}` с помощью грамматики превращают ответ в вызов: в формате JSON аргументы следуют схеме инструмента; в остальных форматах грамматика задаёт имя функции и структуру вызова, но не типы аргументов. `"none"` не добавляет инструменты в промпт.
- Другие модели (SmolLM2, LFM3 без шаблона чата, ...) получают инструменты в промпте, только если их шаблон это поддерживает, а их вызовы возвращаются текстом.

> [!TIP]
> Проверено на Qwen3-0.6B, Qwen3.5-0.8B и Gemma 4 E2B: вызов, результат инструмента, затем итоговый ответ, с потоковой выдачей и без неё.

<a id="structured-output"></a>

### 🧩 Структурированный вывод

С `response_format` ответ всегда будет корректным JSON:

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

Сервер маскирует каждый токен, который не разрешён схемой ([llguidance](https://github.com/guidance-ai/llguidance)). Модель с размышлениями сначала размышляет; ограничение начинает действовать после `</think>`. То же работает с `/v1/completions`, с `format` в Ollama и с полем `grammar`.

> [!TIP]
> Опишите поля модели и в промпте. Маска только убирает токены: если модель хочет добавить поле, запрещённое схемой, она продолжает выбирать из оставшегося (например, дописывает цифры к числу).

<a id="ollama-api"></a>

### 🦙 API Ollama

Клиенты, которые знают только Ollama, подключаются к `http://127.0.0.1:8080` (без `/v1`). `/api/chat` и `/api/generate` по умолчанию отдают поток NDJSON, как Ollama; `"stream": false` возвращает один объект. Поддерживаются `messages` (с `tool_calls`, `tool_name`, `thinking`), `tools`, `format` (`"json"` или схема), `think`, `system`, `raw`, а в `options`: `temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps` и `/api/show` описывают загруженную модель. Поле `model` в запросе важно только с [`--variant`](#model-variants); любое другое имя запускает загруженную модель.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ API Anthropic

`POST /v1/messages` принимает запросы Anthropic Messages: `system`, `messages` с блоками текста, `tool_use`, `tool_result` и `thinking`, `tools` (`input_schema`), `tool_choice` (`auto`, `any`, `tool`, `none`), `thinking` (`enabled` / `disabled`: это `enable_thinking` шаблона), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`. Потоковая выдача отправляет обычные события (`message_start`, `content_block_*`, `message_delta`, `message_stop`). Ключ API передаётся в `x-api-key`. У блоков размышлений пустая `signature`.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### Как обрабатываются запросы

- **По одному или до четырёх сразу (`--parallel <n>`).** По умолчанию один экземпляр модели обслуживает запросы по порядку, остальные ждут в очереди. С `--parallel 4` вместе генерируются до четырёх: шаг один раз читает (а с `--hz` и декодирует) веса и даёт каждому запросу следующий токен. Логиты шага бит в бит те же, что запрос получил бы в одиночку, поэтому жадные ответы не зависят от соседей. (Результаты самого промпта могут отличаться в последних битах, см. *Скорость промпта* ниже.) Промпты обрабатываются порциями между шагами: длинный промпт замедляет остальные запросы, но не останавливает их. Одиночный запрос идёт на полной скорости, в том числе с `--spec`. Цена — VRAM: `n` KV-кэшей по `--ctx` токенов (плюс состояния DeltaNet и свёрток у Qwen3.5, Qwen4, Dory 2.0 и LFM3). Мегаядро CUDA на одном GPU: все модели; или `--backend vulkan`: все модели этого движка. Несовместимо с `--mtp`, `--dflash`, `--assistant` и `--gpus`. На Metal тоже работает, но пока без выигрыша: его ядра читают веса отдельно для каждого запроса. Qwen4 и `--kvz` с `--parallel` на Metal не проверены.
  - 🗜️ **`--kvz`:** кэши всех запросов делят один пул переполнения; то, что оставил там завершённый запрос, сбрасывается при повторном использовании его слота.
  - 🪓 **`--bit-split`** (CUDA): черновики запросов проверяются вместе, поэтому точные веса идут по PCIe один раз на всех. Жадные ответы те же, что у одного `--bit-split`. Черновики одного запроса и так делят проверку, поэтому выигрыш мал: шесть коротких запросов на Qwen3-0.6B с `grid` заняли 6.4 с вместо 6.7 (RTX 3050).
  - 🧩 **Qwen4 MoE:** плотные матрицы читаются один раз за шаг, маршрутизируемые эксперты — один раз на запрос. `--expert-cache` обслуживает все запросы; с `--kv-host` KV-кэши всех запросов лежат в RAM хоста. Автоматическое размещение экспертов оставляет место под дополнительные кэши.

  RTX 3050 Laptop, шаг для одного запроса против шага для двух и четырёх (медиана, ms; промпты по 600 токенов на CUDA, 200 на Vulkan) и общее ускорение:

  | CUDA | 1 запрос | 2 запроса | 4 запроса | Всего tok/s, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 запрос | 2 запроса | 4 запроса | Всего tok/s, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **Как читать числа.** Один или два запроса занимают шаг на два токена, три или четыре — на четыре, поэтому третий запрос удлиняет шаг, а четвёртый почти бесплатен. `--hz` выигрывает меньше, чем BF16: его одиночный шаг и так быстрее, а умножение декодированных весов на вход каждого запроса — работа, которая растёт с числом запросов.
- **Повторное использование префикса.** Сервер помнит уже обработанные токены. В новом промпте обрабатывается только то, что с ними не совпадает. У чисто attention-моделей (Llama-подобные, Qwen2/3, Gemma 4) годится любой общий префикс, поэтому перегенерация ответа или ещё один вариант из `n` стоит одного токена prefill.
- **Кэш разговоров.** Переключаясь на другой разговор, сервер копирует состояние модели (используемые строки KV, а также состояния DeltaNet и свёрток) в RAM хоста: до `--cache-slots` разговоров и `--cache-ram` MiB, первыми удаляются давно не использованные. При возврате к разговору состояние копируется обратно, а не вычисляется заново. У Qwen3.5, Qwen4, LFM3 и Dory 2.0 состояние нельзя отмотать назад, а на CUDA модели с attention в скользящем окне (Gemma 4, Muse Glimmer) отматываются примерно на одну порцию промпта ([кольца KV](cli.md#kv-rings)). Для них сервер сохраняет состояние и в конце каждого разговора перед репликой ассистента: следующая реплика, перегенерация и `n` начинаются оттуда, хотя шаблон Qwen3.5 переписывает прежние реплики ассистента. Работает с `--kvz`, а для Qwen4 — с `--expert-cache`, `--kv-host` и `--gpus`.
- **Сжатый кэш разговоров (`--cachez`).** Сохранённые состояния занимают около ⅔ RAM, поэтому в тот же `--cache-ram` входит в 1.5 раза больше разговоров, а восстановленный продолжается бит в бит. Сжимает их фоновый поток, так что сохранение обходится запросу не дороже, чем без `--cachez`; распаковка удлиняет переключение на 0.02–0.12 s для чатов на 1k–3k токенов на 6-ядерном ноутбуке. Во время сжатия декодирование медленнее не более чем на 3 %. До двух ещё не сжатых состояний занимают место сверх `--cache-ram`. `/metrics` показывает занятую RAM как `amafloat_cache_bytes`, а сколько было бы без `--cachez` — как `amafloat_cache_raw_bytes`. Числа: [README](README.md#cachez).
- **Скорость промпта.** Промпт обрабатывается пакетами до 512 токенов (1024 с `--hz`) через GEMM, во много раз быстрее декодирования. Последние биты результатов зависят от того, как промпт разрезан на пакеты: от свободной VRAM (она задаёт их размер) и от того, какая часть промпта уже была в кэше. Поэтому длинный жадный ответ может пойти иначе после другой истории запросов, с `--parallel` или без него.
- **Отмена.** Если клиент отключился, генерация прекращается.

<a id="mock-engine"></a>

### 🧪 Проверка клиентов без GPU (`--engine mock`)

`--engine mock` не загружает веса и не требует GPU: из папки модели нужны только `config.json` и `tokenizer.json`. «Модель» отвечает текстом последнего `<<reply>>...<</reply>>` в разговоре (или `Hello from the mock model.`) токен за токеном, поэтому клиента, цикл агента или полный вызов инструмента можно проверить на известных ответах. Всё остальное — настоящий сервер: шаблон чата, потоковая выдача, отделение размышлений, разбор вызовов, грамматики, кэш разговоров. `AMAF_MOCK_TOKEN_MS=50` замедляет каждый токен.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py) так проверяет сервер официальными клиентами Python `openai`, `anthropic` и `ollama` (чат, потоковая выдача, размышления, инструменты, обязательный выбор инструмента, схема JSON, logprobs, logit bias, `n`, stop, ошибки, кэш, ограничение частоты, ограничение очереди, корректное завершение, файл конфигурации, CORS) примерно за 10 секунд:

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> На машине нет CUDA toolkit? Сервер собирается и без него, только с движком mock (и candle с `--cpu`). Так CI запускает тесты при каждом push:
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` направляет `test_serve.py` на другую сборку.

<a id="10-limitations"></a>

## ⚠️ 10. Ограничения

- Вызовы инструментов только в форматах из раздела [Вызовы инструментов](#tool-calls).
- Для структурированного вывода нужен токенизатор BPE на уровне байтов или с откатом к байтам (он есть у всех поддерживаемых моделей).
- Только текст: без изображений и звука.
- Одновременно генерируется не более четырёх запросов (`--parallel`), а с `--mtp`, `--dflash`, `--assistant`, `--gpus` и при потоковом чтении экспертов Qwen4 с SSD (`AMAF_Q4_SSD`) это недоступно: там запросы идут по одному. Варианты `n` одного запроса выполняются друг за другом.
- Пока оценивается промпт (`echo` с `logprobs`), остальные запросы ждут.
- Спекулятивное декодирование работает для жадных и сэмплированных запросов (temperature, штрафы, грамматики, logit bias, logprobs), пока одновременно генерируется один запрос. Каждый токен берётся из точных логитов, а черновик засчитывается, только если это выбранный токен, поэтому seed даёт один и тот же ответ с ним и без него. Чем выше temperature, тем реже черновики угадывают. `--spec` / `--mtp` / `--dflash` на мегаядре CUDA; `--spec` / `--dflash` также на Vulkan (чисто attention Llama-подобные модели, Muse Glimmer для `--dflash` и Qwen4; без `--kvz`; проверка 4 токенов стоит около 1.4–1.5 шага на RTX 3050). С `--dflash` разговор, восстановленный из кэша в RAM (на движках, которые не умеют отматывать назад), декодируется без черновиков до следующего нового разговора.
- Metal (`--backend metal`) проверен эмуляцией на CPU и сборками под `aarch64-apple-darwin`, но на Apple Silicon ещё не настроен. `--engine candle --cpu` работает на CPU, но это медленная эталонная реализация.

<a id="11-troubleshooting"></a>

## 🛠️ 11. Решение проблем

| Симптом | Причина и решение |
| :--- | :--- |
| Ошибка `bind 127.0.0.1:8080` | Порт занят (другой llama-server, Jupyter, ...). Используйте `--port 8081` |
| `out of memory` при загрузке | Веса не помещаются в VRAM. Используйте `--hz`, меньший `--ctx` или модель поменьше. Для Qwen4 уменьшите `--expert-vram` |
| `prompt has N tokens; the context is M` | Разговор длиннее контекста. Увеличьте `--ctx` (Llama-подобные и Qwen4) или начните новый чат |
| Studio: "No /models endpoint at this URL" | Базовый URL должен заканчиваться на `/v1`, например `http://127.0.0.1:8080/v1` |
| Клиент в Docker не подключается, или проверка подключения завершается по таймауту | Внутри контейнера `127.0.0.1` — это сам контейнер. В Linux запускайте его с `--network host`; в Docker Desktop используйте `host.docker.internal`. См. [Open WebUI](#open-webui) |
| `401 invalid API key` | Сервер запущен с `--api-key`. Укажите тот же ключ в клиенте |
| `429 rate limit ... exceeded` | С этого IP приходит больше запросов в минуту, чем разрешает `--rate-limit`. Подождите `Retry-After` секунд или увеличьте лимит |
| `503 server busy` | Уже ждут `--max-queue` запросов (по умолчанию они выполняются по одному). Повторите позже или увеличьте `--parallel` или `--max-queue` |
| Весь ответ — размышления, а `content` пуст | Модель исчерпала `max_tokens` во время размышлений. Увеличьте `max_tokens` или отключите размышления через `chat_template_kwargs` |
| `no chat template ... /v1/chat/completions disabled` | У модели нет ни шаблона чата, ни известных специальных токенов (базовая модель). Используйте `/v1/completions` |
| Первая сборка падает на ядрах candle | Проверьте, что `nvcc --version` работает, что при необходимости заданы `CUDA_PATH` / `CUDA_ROOT`, а в Windows с CUDA 13+ активны `vcvars64.bat` и `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` |

---

⬅️ [Командная строка](cli.md) · [🌐 Все языки](../README.md) · [Диффузия](diffusion.md) ➡️
