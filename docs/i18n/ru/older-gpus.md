🌐 [English](../../../docs/older-gpus.md) · **Русский** · [简体中文](../zh-CN/older-gpus.md) · [日本語](../ja/older-gpus.md) · [한국어](../ko/older-gpus.md) · [Español](../es/older-gpus.md) · [Português (Brasil)](../pt-BR/older-gpus.md) · [Français](../fr/older-gpus.md) · [Deutsch](../de/older-gpus.md) · [Italiano](../it/older-gpus.md) · [Türkçe](../tr/older-gpus.md)

[Обзор](README.md) · [Командная строка](cli.md) · [Сервер](serving.md) · [Диффузия](diffusion.md) · [ComfyUI](comfyui.md) · **Старые GPU** · [Скрытое квантование](hidden-quantization.md) · [Любая битность и 8 бит](varbit-and-8bit.md) · [Бенчмарки моделей](model-benchmarks.md) · [Бенчмарки сообщества](community-benchmarks.md)

> Это перевод. Если он расходится с [английским оригиналом](../../older-gpus.md), верен оригинал.

---

# 🕰️ Старый GPU, веса полной точности: GTX 10xx, P100 и их ровесники

**Вашей GTX 1060 рано на покой.** На карте с 3, 6 или 8 GB треть VRAM — это разница между *out of memory* и работающей моделью. AmaFloat возвращает вам эту треть, **ничего не квантуя**: веса лежат на GPU сжатыми без потерь, а ответы бит в бит те же, что у BF16.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="Общая VRAM для BF16 и AmaFloat --hz по сравнению с объёмом карты: LFM3-1.7B помещается на карту с 3 GB, а Phi-3.5-mini на карту с 8 GB только с --hz" width="900">
</picture>

**Начните здесь:** [Найдите свою карту](#find-your-card) · [Что поместится](#what-fits) · [Запуск за две минуты](#vulkan) · [CUDA на Pascal](#cuda) · [Fermi через OpenGL](#opengl)

**Дальше:** [Расскажите о своей карте](#report) · [Решение проблем](#troubleshooting) · [ComfyUI](#comfyui) · [Под капотом](#under-the-hood)

> [!IMPORTANT]
> ✅ **Работает на настоящей GTX 1080.** Участник сообщества проверил на Linux ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)): текст с BF16, `--hz` и `--spec` одинаков, быстрая обработка промпта тоже работает. Ещё не проверены Windows, P100 и ComfyUI на этих картах. Есть такая? [Четыре команды](#report) помогут следующему владельцу.

---

<a id="find-your-card"></a>

## 🔍 Найдите свою карту

| Ваш GPU | Семейство | ⚡ Мегаядро CUDA | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx и новее**, T4 | Turing+ · `sm_75+` | ✅ [обычная сборка](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 обычная сборка с CUDA 12 | 🧪 попробуйте |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**сборка для Pascal**](#cuda) | 🧪 попробуйте |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 попробуйте |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [если позволит драйвер](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — драйвера Vulkan нет, но есть ✅ [**OpenGL**](#opengl) |

✅ измерено · 🧪 должно работать, но отчётов ещё не было · 🎲 как повезёт

Да, GT 730 здесь дважды: под одним именем продавали два разных чипа. Узнать своё семейство можно так:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 Что поместится

| Ваша карта | Модель | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | остаётся место для более длинного чата |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | остаётся место для более длинного чата |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **только с AmaFloat** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 4384 MiB на одни веса | **3144 MiB** ✅ | на 4 GB **только с AmaFloat** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, впритык | **5938 MiB** ✅ | 2 GB в запасе |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **только с AmaFloat** |
| **16 GB** · P100 | **Qwen2.5-7B** | не хватает памяти | **10344 MiB** ✅ | **только с AmaFloat** |

**Как читать числа**

- 💾 **Экономия не зависит от карты.** Веса занимают одинаково на любом GPU, поэтому эти объёмы, измеренные на RTX 3050 и T4, годятся как ориентир и для вашей карты. Если на том же GPU работает рабочий стол, оставьте немного места.
- 🏎️ **Старая карта здесь не значит медленная.** Декодирование зависит в основном от скорости памяти, а у GTX 1060 6 GB по паспорту **192 GB/s**, наравне с RTX 3050 Laptop (измерено ~172 GB/s), на которой сделаны наши бенчмарки.
- ⚖️ ***Честная граница:*** распаковка весов тоже требует вычислений, а у Pascal их меньше. На некоторых GPU `--hz` медленнее BF16, если помещаются оба. GTX 1080 с лимитом 130 Вт выдаёт на LFM3-1.7B **69.7 tok/s** с `--hz` против 62.5 у BF16, на Qwen3-0.6B — 139.9 против 143.2, а с `--hz --spec` — **273** ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 Запуск за две минуты: Vulkan

Без Rust, без CUDA toolkit, без компиляции. **Начните с этого:**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>Карта старше Pascal? Сначала проверьте драйвер</b></summary>

AmaFloat нужен Vulkan 1.2, где эти возможности равны `true`, и подгруппы размером 32:

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

`vulkaninfo` в Linux входит в пакет `vulkan-tools`.

</details>

<a id="cuda"></a>

## ⚡ Полная мощность: мегаядро CUDA на Pascal

Нужны `--mtp` и мегаядро? NVIDIA убрала Pascal из CUDA 13, но **CUDA 12 всё ещё собирает под него**, и мы тоже.

**Понадобятся:** [Rust](https://rustup.rs), CUDA toolkit **12.4–12.9** и драйвер NVIDIA, который его поддерживает (серия 580 — последняя для Pascal).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

Это для CUDA 12.6. Для 12.4 пишите `12040`, для 12.8 — `12080`. Toolkit лежит в необычном месте? Добавьте `CUDA_ROOT=/path/to/cuda`.

<a id="windows"></a>

### 🪟 Windows

**Сначала установите:**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) с компонентом **Desktop development with C++**
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com) и Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **не 13**. Выберите *Custom* и снимите галочку с драйвера, если ваш новее

Затем откройте **x64 Native Tools Command Prompt for VS 2022** из меню «Пуск» (не PowerShell):

```bat
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "AMAF_PTX_ARCH=60"
set "CUDA_COMPUTE_CAP=70"
set "CUDARC_CUDA_VERSION=12060"

nvcc --version
cargo build --release -p amafloat-cli -p amafloat-engine
```

`nvcc --version` должен показать 12.6. Первая сборка идёт долго, самое время поставить чайник. ☕

> [!NOTE]
> 🧪 **Дважды неизведанная территория.** Ни эту сборку, ни мегаядро на Windows + Pascal ещё никто не пробовал. Мегаядру нужен *cooperative launch*, и мы не знаем, разрешает ли его драйвер Windows на этих картах. Если откажет, [напишите нам](#report). [Движку Vulkan](#vulkan) он не нужен.

> [!TIP]
> **Оставьте эту сборку для Pascal.** На новых картах она тоже работает, но медленнее: примерно на 5 % на RTX 3050 (Qwen3-0.6B `--hz`) и на 16–18 % с `--spec`. Они заслуживают [обычной сборки](serving.md#2-build).

<details>
<summary><b>На старом ПК нет Rust? Соберите на другом через Docker</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

Скопируйте архив и распакуйте. Старому ПК нужны только драйвер и библиотеки CUDA 12, без компилятора.

</details>

<a id="opengl"></a>

## 🧟 Нет ни Vulkan, ни CUDA? OpenGL

Раньше здесь про Fermi было написано «пора на покой». А потом **GT 730 2 ГБ** (GF108, чип 2010 года) запустила
SmolLM2-135M в полной точности BF16 на **18 tok/s** с открытым драйвером, который идёт вместе с Linux.

Движку OpenGL нужны **Linux и OpenGL 4.3**. Ни тулкита, ни проприетарного драйвера, ни компилятора шейдеров:

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | Промпт | Генерация |
| :--- | ---: | ---: |
| Короткий чат (16 токенов на входе) | 46 tok/s | **17.8 tok/s** |
| Длинный промпт (713 токенов на входе) | 45 tok/s | **13.4 tok/s** |

**Как читать цифры**

- 🐌 **Карта работала даже не на полной скорости.** nouveau оставляет её на 405 МГц из 700, и мы это не меняли.
- 🧩 **Что запускается:** Llama-подобные модели с весами BF16 (Llama, SmolLM2, Mistral, Qwen2, Qwen3), из `.safetensors` или
  `.amaf`, в `amafloat-run` и `amafloat-serve`.
- ⚖️ ***Честная граница:*** веса лежат в VRAM **несжатыми**. Здесь нет `--hz`, `--kvz` и спекулятивного декодирования:
  `.amaf` экономит только место на диске. Там, где есть Vulkan, берите [Vulkan](#vulkan).
- 🎯 **Сверено с CPU:** за 32 шага на настоящей модели логиты расходятся не больше чем на 0.38, а самый вероятный токен меняется
  только там, где два были почти равны. Те же тесты проходят на RTX 3050 и Intel UHD.

Несколько GPU? Выберите нужный через `--device N`. `AMAF_GL_PROFILE=1` покажет, куда уходит время.

<a id="report"></a>

## 🏁 Расскажите о своей карте: четыре команды

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
run() { target/release/amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" "$@"; }

nvidia-smi
run                        # 1️⃣ plain BF16
run --hz                   # 2️⃣ compressed weights
run --hz --spec            # 3️⃣ compressed + speculative decoding
AMAF_PREFILL=0 run --hz    # 4️⃣ the prompt token by token
```

<details>
<summary><b>🪟 То же самое в Windows</b></summary>

В том же окне командной строки, где вы собирали:

```bat
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

set "P=The history of computing began long before electronics. People used tables, gears and looms to calculate. Then came relays, vacuum tubes and transistors, and every step made machines smaller and faster."
set "R=target\release\amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos"

nvidia-smi
%R% --prompt "%P%"
%R% --prompt "%P%" --hz
%R% --prompt "%P%" --hz --spec
set "AMAF_PREFILL=0"
%R% --prompt "%P%" --hz
```

</details>

- 🎯 **1, 2 и 3 печатают один и тот же текст?** Так и работает сжатие без потерь, и ваша GTX переходит из 🧪 в ✅.
- 🔁 **4 отличается на слово-другое?** Всё в порядке: там те же числа складываются в другом порядке.
- 🚨 **Бессмыслица или два одинаковых запуска с разным результатом?** Вы нашли настоящую ошибку Pascal. Такой отчёт нам нужен больше всего.

**[📬 Откройте issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** с полным выводом, взлетело оно или упало. Полезно и то и другое.

<a id="troubleshooting"></a>

## 🛠️ Решение проблем

<details>
<summary><b>Если что-то пошло не так</b></summary>

| Сообщение | Решение |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | Это обычная сборка. Пересоберите с `AMAF_PTX_ARCH=60` и CUDA 12. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc` взят из CUDA 13. Укажите в `CUDA_ROOT` toolkit CUDA 12. |
| `the NVIDIA driver is older than the CUDA toolkit` | Обновите драйвер (до серии 580) или возьмите более старую CUDA 12. |
| `batched prefill off (...)` | Ответы остаются верными, просто длинные промпты медленнее. Напишите нам, пожалуйста: мы хотим знать, бывает ли это на Pascal. |
| `--dflash` останавливается с ошибкой cuBLAS | Та же причина. `--spec` это не нужно. |
| `need ... shared bytes per block, device limit ...` | MLP этой модели слишком широк для карты в BF16. Попробуйте `--hz`: он упаковывает этот вход вдвое плотнее. |
| `NOT_SUPPORTED` при первом запуске в Windows | Возможно, драйвер не разрешает cooperative launch на этой карте. Используйте [Vulkan](#vulkan) и сообщите нам, пожалуйста. |
| `--engine candle` не работает | Так и должно быть, ему нужен `sm_70`. Быстрый движок и так включён по умолчанию. |

</details>

<a id="comfyui"></a>

## 🎨 ComfyUI на GTX 10xx

Картинки тоже: пакеты `amafloat-torch` **начиная с 0.2.1** собраны под `sm_60`, поэтому один пакет подходит всем картам от Pascal и новее. Сам PyTorch тоже должен поддерживать вашу карту, поэтому берите его сборку с CUDA 12.6. О ComfyUI на Pascal пока никто не сообщал.

👉 [Установить ноды](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 Под капотом: что понадобилось Pascal

- 🚦 **Новый светофор.** Мегаядро — это одна длинная программа для GPU, блоки которой ждут друг друга после каждого шага. У новых GPU для этого есть особые инструкции, а на Pascal справляются барьеры памяти и атомарный счётчик.
- 🧠 **Кэши, которые не разговаривают друг с другом.** На Pascal L1-кэш одного ядра не замечает того, что только что записало другое, поэтому блок мог незаметно прочитать старое значение и ответить бессмыслицей. Сборка для Pascal читает такие данные из общего L2. Веса никогда не меняются, поэтому у них остаётся быстрый путь.
- 🧮 **Доверяй, но проверяй.** Быстрая обработка промпта опирается на матричное умножение BF16 из cuBLAS. На Pascal движок сначала пробует крошечное умножение и проверяет ответ; если он неверен или его нет, промпт идёт токен за токеном.
- 🤖 **Это не сломается.** CI компилирует и собирает каждое ядро под `sm_60`, поэтому изменение ради новых GPU не сможет незаметно испортить сборку для старых.

---

⬅️ [ComfyUI](comfyui.md) · [🌐 Все языки](../README.md) · [Скрытое квантование](hidden-quantization.md) ➡️
