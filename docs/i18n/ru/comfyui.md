🌐 [English](../../../comfyui/README.md) · **Русский** · [简体中文](../zh-CN/comfyui.md) · [日本語](../ja/comfyui.md) · [한국어](../ko/comfyui.md) · [Español](../es/comfyui.md) · [Português (Brasil)](../pt-BR/comfyui.md) · [Français](../fr/comfyui.md) · [Deutsch](../de/comfyui.md) · [Italiano](../it/comfyui.md) · [Türkçe](../tr/comfyui.md)

[Обзор](README.md) · [Командная строка](cli.md) · [Сервер](serving.md) · [Диффузия](diffusion.md) · **ComfyUI** · [Старые GPU](older-gpus.md) · [Скрытое квантование](hidden-quantization.md) · [Любая битность и 8 бит](varbit-and-8bit.md) · [Бенчмарки моделей](model-benchmarks.md) · [Бенчмарки сообщества](community-benchmarks.md)

> Это перевод. Если он расходится с [английским оригиналом](../../../comfyui/README.md), верен оригинал.

---

# 🧩 Ноды AmaFloat для ComfyUI

**Те же изображения, но меньше VRAM.** AmaFloat держит большие слои диффузионной модели сжатыми на GPU и декодирует каждый прямо перед выполнением. Сжатие без потерь: ничего не квантуется, и результат совпадает с исходной моделью **пиксель в пиксель**.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Рабочий процесс ComfyUI с нодой AmaFloat Compress Model между Load Checkpoint и KSampler и сгенерированная картинка лисы" width="900">

**Начало:** [Установка](#-install) · [Первый рабочий процесс](#-first-workflow) · [Сохранение и загрузка](#-save-once-load-compressed)

**Настройка:** [Сколько вы экономите](#-what-you-save) · [Настройки](#-settings) · [LoRA](#-lora) · [Ограничения](#-limitations) · [Решение проблем](#-troubleshooting)

> [!TIP]
> **Одной строкой:** поставьте **AmaFloat Compress Model** между загрузчиком модели и сэмплером. Больше всего выигрывают модели в **BF16**: около трети размера весов.

<a id="-install"></a>

## 📦 Установка

Одна команда **в папке ComfyUI**. Без Rust, без CUDA toolkit, без компиляции.

**Linux** (и Windows при ручной установке, внутри активированного окружения: `python -` вместо `python3 -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Портативная версия для Windows**, в папке с `run_nvidia_gpu.bat`:

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

Перезапустите ComfyUI: ноды находятся в категории **AmaFloat**. Чтобы обновить, выполните ту же команду ещё раз.

Установщик находит ComfyUI и его Python (`.venv`, `venv`, `python_embeded` или активное окружение), ставит готовый пакет `amafloat-torch`, копирует ноды в `custom_nodes/ComfyUI-AmaFloat` и проверяет на вашем GPU, что вывод бит в бит совпадает. PyTorch из ComfyUI он не трогает.

> [!IMPORTANT]
> Нужен GPU NVIDIA с драйвером 550 или новее, Windows или Linux x86-64 (glibc 2.28+). GTX 10xx: со сборкой PyTorch, которая ещё поддерживает Pascal (CUDA 12.6); на такой карте пока не проверено.
> GPU AMD: экспериментально, с PyTorch для ROCm и `amafloat-torch` 0.4.0 или новее. Декодер компилируется под вашу карту при первом запуске. Проверено на RX 7900 XTX (бит в бит) и, [пользователем](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results), на RX 9070 XT (картинка совпадает); о других картах сообщайте в [#45](https://github.com/AmaLS367/AmaFloat/issues/45).
>

<details>
<summary><b>Если что-то пошло не так</b></summary>

| Сообщение | Решение |
| :--- | :--- |
| *ComfyUI not found* | Добавьте `--comfyui /path/to/ComfyUI` после последнего `-`. |
| *no Python with PyTorch found* | Сначала активируйте окружение ComfyUI или добавьте `--python /path/to/python`. |
| *the package install failed* в Windows | Закройте ComfyUI и выполните команду ещё раз. |
| *the GPU check failed* | Обновите драйвер NVIDIA. |
| `IMPORT FAILED` в журнале ComfyUI | Точная команда указана в строке журнала над этой. |

</details>

<details>
<summary><b>Сборка из исходников</b></summary>

Нужны Rust и `nvcc` (CUDA 12 или 13):

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

Для воспроизводимых установок и бенчмарков берите полную копию репозитория на выбранном теге или коммите и явно указанный проверенный wheel из того же исходного кода (или соответствующего релиза). Отдельно запишите коммит, а также версию и SHA-256 пакета wheel. Запустите установщик из этой копии с явными путями, например:

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

Тогда установщик копирует файлы нод, лежащие рядом с ним, а не скачивает их с GitHub. Если зафиксировать только URL установщика, запускаемого через конвейер, ноды зафиксированы не будут: с `--wheel` запасной путь по сети скачивает их из master, иначе — сделанные для выпущенного пакета. Без `--wheel` требования задают минимальную версию пакета, а не конкретный wheel. Перед сравнением бенчмарков проверьте установленную версию пакета и файлы нод.

<a id="-first-workflow"></a>

## 🚀 Первый рабочий процесс

**1. Найдите ноду.** Дважды щёлкните по пустому месту холста и введите `AmaFloat`.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="Поиск нод в ComfyUI с тремя нодами AmaFloat" width="800">

**2. Подключите её.** Возьмите выход `MODEL` у *Load Checkpoint* или *Load Diffusion Model* (`weight_dtype` в значении `default`), проведите его через **AmaFloat Compress Model** и дальше к сэмплеру. CLIP и VAE остаются подключёнными как были, как на картинке вверху.

**3. Нажмите Run.** При первом запуске веса кодируются на CPU, несколько секунд на GB. Затем консоль ComfyUI показывает, сколько сэкономлено:

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**Это правда то же изображение?** Те же seed и настройки, Stable Diffusion 1.5, с AmaFloat и без него:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="Исходная картинка, картинка с AmaFloat и их разность: она чёрная, ноль в каждом пикселе" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 Сохранить один раз, загружать сжатой

В следующий раз кодирование можно пропустить, а файл на диске будет меньше. Выполните это один раз:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint, AmaFloat Compress Model и AmaFloat Save Compressed Model подряд" width="900">

Нода записывает `models/diffusion_models/<filename>.amaf.safetensors`. Дальше используйте **AmaFloat Load Compressed Model** вместо исходного загрузчика. Веса полного размера никогда не распаковываются целиком ни в RAM, ни в VRAM.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="Рабочий процесс, где AmaFloat Load Compressed Model подключена к KSampler, а CLIP и VAE приходят из Load Checkpoint" width="900">

> [!NOTE]
> В файле только диффузионная модель. CLIP и VAE по-прежнему берутся из своих загрузчиков или, как выше, из исходного чекпоинта. Если нового файла нет в списке, нажмите `R`, чтобы обновить ноды.

<details>
<summary><b>Сжать без ComfyUI и без GPU</b></summary>

[Командная строка `amafloat`](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md) создаёт файлы `.amaf`, которые читает тот же загрузчик:

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

Загрузчик перекодирует такой файл для GPU, поэтому он загружается дольше, чем `.amaf.safetensors`. Ключи чекпоинта должны быть в формате ComfyUI, а не diffusers.

</details>

**Для текстовых энкодеров** тоже есть загрузчик: **AmaFloat Load Compressed CLIP** (нужен `amafloat-torch` 0.4.1) читает файл `.amaf.safetensors` из `models/text_encoders`. Пока проверен с энкодером MiniMax H3.

> [!TIP]
> **Видео со звуком на ноутбуке с 4 GB:** MiniMax H3 с текстовым энкодером на 32B — [готовый workflow](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3).

> [!TIP]
> **Попробуйте готовый файл:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB вместо 2.84 GB. Положите его в `models/diffusion_models/`.

<a id="-what-you-save"></a>

## 📊 Сколько вы экономите

Это зависит от формата чекпоинта, а не от вида модели:

| Веса в файле | Обычная экономия | |
| :--- | ---: | :--- |
| **BF16** | **около 31 %** | ✅ Лучший случай: Wan2.1, MOSS Image и большинство новых моделей, выпущенных в BF16 |
| **FP16** | около 12 % | 🟡 Небольшой выигрыш: Stable Diffusion 1.5 и другие старые чекпоинты |
| **F32**, содержащий значения BF16 или FP16 | от примерно 45 % | ✅ Определяется автоматически |
| **int8** в формате ComfyUI `int8_tensorwise` | около 11 % | 🟡 Сжимается поверх квантования (`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | нет | ❌ Уже квантовано, не поддерживается |

Измерено на RTX 3050 Laptop GPU с 4 GB:

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| Веса модели в VRAM | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| Пик VRAM | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| Время | +2.4 % к шагу | 6.0 → 6.9 s на изображение |
| Вывод | ✅ латенты совпадают | ✅ пиксели совпадают, 6 из 6 seed |

<sub>¹ Без буферов декодирования, которые в числе для Wan2.1 учтены. Wan2.1: 480×320, 17 кадров. SD 1.5: 512×512, 20 шагов, повторные прогоны с уже загруженной моделью.</sub>

**Как читать числа**

- 💾 **Выгоднее всего BF16:** почти на 900 MiB меньше на карте с 4 GB, место для более длинного ролика или большего разрешения.
- 🟡 **Из FP16 выжать можно меньше.** Его значения используют больше своих бит, и кодеку без потерь почти нечего убирать. С SD 1.5 вы освобождаете около 220 MiB и ждёте каждое изображение примерно на секунду дольше. Если модель и так помещается, AmaFloat для неё не нужен.
- ⏱️ **На коротких и быстрых шагах декодирование заметнее**, чем на длинных: работы на шаг столько же, а вычислений, за которыми её можно спрятать, меньше.

Другие бенчмарки и принцип работы: [руководство по диффузии](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

<a id="-settings"></a>

## 🎛️ Настройки

| Настройка | По умолчанию | Что делает |
| :--- | :--- | :--- |
| `budget_mb` | `0` | Дополнительная VRAM в MiB для слоёв, которые остаются декодированными. Времени на декодирование они не тратят. |
| `reserve_mb` | `1024` | При `budget_mb = -1`: сколько VRAM оставить свободной для VAE и другой работы. |
| `host_streaming` | `auto` | Держать сжатые веса в RAM и передавать их на GPU потоком. `auto` смотрит только на размер весов: для больших видео поставьте `on`, если консоль предупреждает, что модель, вероятно, не поместится. |
| `min_numel` | `65536` | Веса, где значений меньше, остаются как есть. Менять не нужно. |

**Какой `budget_mb` выбрать?**

| Вам нужно | Значение |
| :--- | :--- |
| 💾 Меньше всего VRAM | `0` |
| ⚖️ Немного больше скорости | например, `768`: у Wan2.1 прибавка к шагу падает с +2.4 % до +1.0 % |
| 🏎️ Занять всё, что свободно | `-1`: измеряется после первого шага, минус `reserve_mb` |

Увеличивайте бюджет, только если модель уже помещается: вместе с ним растёт пик VRAM. Изображения одинаковы при любом значении.

**Модель больше вашей VRAM?** Оставьте `host_streaming` на `auto`. Когда сжатая модель не помещается, её слои на каждом шаге передаются из RAM. Это медленнее, ведь всё идёт по шине PCIe, но работает. `on` включает этот режим принудительно, `off` держит веса в VRAM. В Linux, если они не помещаются и в свободную RAM, они читаются с SSD на каждом шаге (`amafloat-torch` 0.4.1). В этом режиме сжатые веса закреплены в RAM, если ComfyUI не запущен с `--disable-pinned-memory` (меньше RAM, но медленнее передача).

Памятью по-прежнему управляет ComfyUI: сжатые веса уходят с GPU, когда нужно место для текстового энкодера или VAE. Неиспользуемые модели освобождают для них место. Веса с вмерженной LoRA ждут следующего запуска в RAM, если её хватает.

<a id="-lora"></a>

## 🎨 LoRA

Загружайте LoRA **после** ноды AmaFloat. Чтобы сочетать несколько, соедините их цепочкой:

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA** (нужен `amafloat-torch` 0.3.0) держит сжатой и саму LoRA:

| Настройка | По умолчанию | Что делает |
| :--- | :--- | :--- |
| `strength` | `1.0` | Как в *Load LoRA*. |
| `keep` | `ram` | Где LoRA ждёт, пока не используется. `vram`: при возврате её не нужно загружать на GPU. |
| `precision` | `exact` | `bf16` округляет LoRA в FP16 и F32, чтобы они занимали меньше памяти. |

- Неиспользуемая LoRA не занимает VRAM. Недавно использованные остаются сжатыми в RAM, до 2 GiB на модель.
- Обычная LoRA выполняется рядом со слоем, а не вливается в него на каждом шаге. С LoRA ранга 128 на Wan2.1 1.3B небольшой тест занял 1.05 s вместо 1.29 s. При этом LoRA лежит в VRAM: 313 MB или 251 MB с `bf16`.
- Картинка может немного отличаться от *Load LoRA*, которая округляет объединённые веса. DoRA, LoHa и LoKr дают в точности ту же картинку.
- Текстовый энкодер нода не меняет. Если в LoRA есть часть для него, используйте для этого *Load LoRA*.

Собственная нода ComfyUI **Load LoRA (Model Only)** тоже работает, и их можно сочетать:

- Она вмерживается в каждый слой при его декодировании. На первых шагах объединённые веса сжимаются в фоне и затем заменяют исходные в VRAM: эти шаги медленнее, дальше идёт только декодирование. Исходные веса ждут в RAM, поэтому LoRA можно свободно менять. Если свободной RAM мало, слои вмерживаются на каждом шаге.
- Сохраняйте сжатую модель **до** добавления LoRA: *AmaFloat Save Compressed Model* записывает только базовые веса и не принимает модель с наложенной LoRA.
- Экспериментальная *Load LoRA (Bypass, Model Only)* работает с адаптерами для целых матриц весов. Для тех, что нацелены на части объединённых весов QKV, используйте обычный загрузчик.

> [!TIP]
> **Что быстрее?** Для одного-двух видео — нода **AmaFloat LoRA**, для долгой сессии с одной и той же LoRA — *Load LoRA*. MiniMax H3 int8 с 8-шаговой LoRA на RX 7900 XTX (864x480, 124 кадра), замеры из [#45](https://github.com/AmaLS367/AmaFloat/issues/45): 12.1 с на шаг в каждом запуске с AmaFloat LoRA; с *Load LoRA* 13.1 с в первом запуске и 11.5 с во втором (11.3 с без AmaFloat).

<a id="-limitations"></a>

## ⚠️ Ограничения

- GPU NVIDIA в Windows и Linux. GPU AMD через ROCm — экспериментально.
- Чекпоинты в BF16, FP16, F32 с такими значениями или int8 в формате ComfyUI `int8_tensorwise`. Другие квантованные файлы не поддерживаются.
- С `--disable-dynamic-vram` ComfyUI на некоторых GPU при загрузке переводит чекпоинты BF16 в FP16, и большая часть экономии теряется. В этом случае запускайте его с `--bf16-unet`.
- Нельзя применять LoRA и патчи, которые меняют форму веса или правят связанные веса по отдельности.
- Нельзя использовать `torch.compile` на сжатых слоях.

<a id="-troubleshooting"></a>

## 🩹 Решение проблем

| Что вы видите | Что делать |
| :--- | :--- |
| В поиске нет нод AmaFloat | Перезапустите ComfyUI. Если их всё ещё нет, найдите `AmaFloat` в консоли: в сообщении есть нужная команда. |
| *the model has no compressible weights* | Чекпоинт квантован (FP8, GGUF, …), или `weight_dtype` не равен `default`. |
| *the model is not compressed* при сохранении | Поставьте **AmaFloat Compress Model** перед нодой сохранения. |
| VRAM почти не сэкономлена | Проверьте, что чекпоинт в BF16, а `budget_mb` равен `0`. |
| Памяти всё равно не хватает | Поставьте `host_streaming` на `on`, затем уменьшите разрешение или число кадров. |

Что-то другое? [Откройте issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) и приложите вывод консоли ComfyUI.

---

⬅️ [Диффузия](diffusion.md) · [🌐 Все языки](../README.md) · [Старые GPU](older-gpus.md) ➡️
