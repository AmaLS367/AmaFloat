🌐 [English](../../../docs/community-benchmarks.md) · **Русский** · [简体中文](../zh-CN/community-benchmarks.md) · [日本語](../ja/community-benchmarks.md) · [한국어](../ko/community-benchmarks.md) · [Español](../es/community-benchmarks.md) · [Português (Brasil)](../pt-BR/community-benchmarks.md) · [Français](../fr/community-benchmarks.md) · [Deutsch](../de/community-benchmarks.md) · [Italiano](../it/community-benchmarks.md) · [Türkçe](../tr/community-benchmarks.md)

[Обзор](README.md) · [Командная строка](cli.md) · [Сервер](serving.md) · [Диффузия](diffusion.md) · [ComfyUI](comfyui.md) · [Старые GPU](older-gpus.md) · [Скрытое квантование](hidden-quantization.md) · [Любая битность и 8 бит](varbit-and-8bit.md) · [Бенчмарки моделей](model-benchmarks.md) · **Бенчмарки сообщества**

> Это перевод. Если он расходится с [английским оригиналом](../../community-benchmarks.md), верен оригинал.

---

# 🌍 Бенчмарки сообщества

Измерения сообщества и эталонные прогоны автора проекта. Кроме [отчётов о ComfyUI](#comfyui-results), Каждый независимый результат получен скриптом [`scripts/benchmark.py`](../../../scripts/benchmark.py) и оформлен как [issue с бенчмарком](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) с приложенным полным JSON. Прогоны автора: [model-benchmarks.md](model-benchmarks.md).

[Результаты](#results) · [График RTX 5080](#rtx-5080-4b-9b) · [Таблица GPU](#gpu-results) · [CPU и кодек](#cpu-results) · [ComfyUI](#comfyui-results) · [Присланные результаты](#submissions) · [Запуск](#run-it) · [Опции](#options) · [Методика](#what-is-measured)

> [!TIP]
> **Измерьте свою машину:** запустите `python3 scripts/benchmark.py` (одна команда, GPU или только CPU) и отправьте результат по ссылке, которую он напечатает, см. [Запуск](#run-it).

---

<a id="results"></a>

# 📊 Результаты

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Бенчмарки сообщества на RTX 5080 16 GB: общая VRAM и скорость декодирования, BF16 против AmaFloat --hz, для Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B и Qwen3.5-9B" width="900">
</picture>

- **Модели 4B–7B в VRAM (RTX 5080 16 GB):** `--hz` ускоряет декодирование на **+16.8% – +27.2%** (`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) и экономит **2.0–3.7 GiB** VRAM.
- **Модели 8B–9B на картах с 16 GB:** веса BF16 и KV-кэш вытесняются в RAM хоста под Windows WDDM (`2.6–5.3 tok/s`); `--hz` держит всё в VRAM и даёт **70.6–79.4 tok/s** (быстрее в **×15.0–×27.1**).
- **Модель 19 GB на 16 GB:** `SenseNova-Loop-9B` в BF16 не загружается (нехватка памяти); с `--hz` она работает на **41.4 tok/s** ([#11](#11-nvidia-geforce-rtx-5080)).
- **Крошечные модели 0.6B и CPU:** на `Qwen3-0.6B` на быстрых GPU и GPU со слабыми ALU преобладают постоянные затраты ядер и Хаффмана (`+15.9%` на эталонной RTX 3050, `+2.0%` на RTX 4080 Laptop, `−8.3%` на RTX 5080, `−34.8%` на RTX 2050). В GEMV на CPU AmaFloat обменивает скорость (`−69% to −84%`) на `~31%` экономии RAM. В каждом прогоне проверено сжатие `.amaf` бит в бит (`66.9–67.7%` размера BF16; `53.6%` там, где дубликат `lm_head` хранится один раз).
- **Vulkan на RX 9070 16 GB:** `--hz` чуть быстрее BF16 на `Qwen3-4B` (+4.8%) и `Qwen3-8B` (+6.0%) при экономии 2.1–4.4 GiB VRAM и на 13.5% медленнее на крошечной `Qwen3.5-0.8B`.
- **Apple M3 Max, первый запуск движка Metal на настоящем железе:** BF16 и `--hz` дают одинаковые логиты. `--hz` сокращает память под веса на 28–30%, но декодирует со скоростью 35–42% от BF16: ядра Metal ещё не настроены.

<a id="gpu-results"></a>

## 💻 Декодирование на GPU (BF16 против `--hz`)

Сравнивайте строки только с одинаковыми моделью и GPU. `×N` отмечает прогоны, где BF16 вытесняется в RAM хоста под Windows WDDM, а `--hz` остаётся в VRAM; `OOM` — прогоны, где BF16 вообще не загружается.

| GPU | Модель | BF16 tok/s | `--hz` tok/s | Ускорение | VRAM Δ | Логиты | Прогон |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | совпадают | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | совпадают | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | совпадают | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(вытеснение в RAM)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(вытеснение в RAM)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(вытеснение в RAM)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | совпадают | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | совпадают | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | совпадают | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | совпадают | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(веса)* | совпадают | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(веса)* | совпадают | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | совпадают | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 GEMV на CPU и 🗜️ кодек

Все 14 результатов прошли проверку `.amaf` бит в бит (`66.85–67.68%` размера BF16, `53.57%` у Qwen3-0.6B, так как дубликат `lm_head` хранится один раз; скорости кодека по моделям смотрите в самих результатах). Учтите: `amafloat bench` сравнивает с векторизованным ядром GEMV BF16 на AVX2+FMA / NEON (упирается в память), а в полном цикле `mistral.rs --cpu` не уступает BF16 по скорости декодирования и сокращает RAM в установившемся режиме на ~46% ([README](README.md#cpu-benchmarks)).

| CPU | Модель | BF16 | AmaFloat | Δ | Кодек (сжатие / проверка) | Прогон |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770 (8T, без AVX2) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 Изображения в ComfyUI

Присланы пользователями в их собственных постах, а не измерены через `scripts/benchmark.py`.

| GPU | Модель | Файл | Оценка пика VRAM ¹ | Время на изображение | Изображение | Отчёт |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | совпадает до пикселя | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ Оценка автора по `/system_stats` ComfyUI с опросом каждые 0.2 с. 880×1184, 25 шагов, cfg 2.5, er_sde, один сид, по два запуска с выгруженной моделью.</sub>

- 🎯 **Без потерь поверх INT8:** все 756 тензоров проверены, SHA-256 распакованного файла совпадает с оригиналом. Второй человек
  подтвердил размер файла и совпадение пикселей.
- 💾 **Не вся разница в VRAM — заслуга сжатия.** Веса уменьшаются примерно на 730 MiB. Остальное, вероятно, из-за выгрузки простаивающих
  моделей, например текстового энкодера, на время сэмплера; отдельно это не измеряли.

---

<a id="submissions"></a>

## 📋 Результаты по машинам

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**Участник:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080 (`16303 MiB`, `sm_120`, драйвер `621.47`, CUDA `13.5`, `360.00 W`) · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor (`16` потоков) · **RAM / ОС:** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**Прислал(а):** @watchowski в [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Дата:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Модель:** Qwen3-0.6B

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (весь GPU) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (весь GPU) | 840.4 MiB | 2.24 s | совпадают |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

Суффикс `-dirty` — это исправление переносимости `loader.rs` для Windows, описанное в [#13](https://github.com/AmaLS367/AmaFloat/issues/13) и влитое в [#14](https://github.com/AmaLS367/AmaFloat/pull/14).

#### 🧮 CPU: проход GEMV

Qwen3-0.6B, 596 M параметров, веса 1137 → 785 MiB, 16 потоков, медиана 10 проходов.

| Вариант | Проход, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | да |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**Прислал(а):** @watchowski в [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Дата:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Модель:** Qwen3.5-9B

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (весь GPU) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (весь GPU) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, argmax тот же |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

То же исправление `loader.rs` с `-dirty`, что в [#12](https://github.com/AmaLS367/AmaFloat/issues/12) ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). Веса GEMV в BF16 (`17076.0 MiB`) превышают `16303 MiB` VRAM этого GPU и вытесняются в системную RAM под Windows WDDM, а `--hz` (`11750.0 MiB`) остаётся в VRAM.

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | да |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**Прислал(а):** @watchowski в [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Дата:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Модель:** gemma-4-E4B-it

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (весь GPU) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (весь GPU) | 6102.0 MiB | 20.18 s | совпадают |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` — коммит из PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (влит в `master` как `4c0726c`). В присланном JSON `tok_s` объединяет 2 завершённых раунда (`runs: 2`).

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | да |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**Прислал(а):** @watchowski в [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **Дата:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Модель:** Qwen3-4B-Instruct-2507

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Prefill | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (весь GPU) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (весь GPU) | 5404.8 MiB | 10.07 s | 175.8 tok/s | совпадают |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` — коммит из PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (влит в `master` как `4c0726c`). Оба варианта помещаются в 16 GB VRAM.

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | да |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**Прислал(а):** @watchowski в [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **Дата:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Модель:** Mistral-7B-Instruct-v0.2

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Prefill | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (весь GPU) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (весь GPU) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, argmax тот же |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` — коммит из PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (влит в `master` как `4c0726c`). Оба варианта помещаются в 16 GB VRAM (BF16 почти у предела: 16043 MiB из 16303 MiB).

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | да |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**Прислал(а):** @watchowski в [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **Дата:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Модель:** Qwen3-8B

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Prefill | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (весь GPU) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (весь GPU) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, argmax тот же |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` — коммит из PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (влит в `master` как `4c0726c`). Веса GEMV в BF16 (`15622.0 MiB`) вместе с KV-кэшем и буферами превышают `16303 MiB` VRAM и вытесняются в RAM хоста под Windows WDDM, а `--hz` (`10910.3 MiB` весов, `13625 MiB` всего) остаётся в VRAM.

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | да |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**Прислал(а):** @watchowski в [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **Дата:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Модель:** Llama-3.1-8B-Instruct

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Prefill | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (весь GPU) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (весь GPU) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, argmax тот же |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` — коммит из PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (влит в `master` как `4c0726c`). Веса GEMV в BF16 (`15316.0 MiB`) вместе с KV-кэшем и буферами вытесняются в RAM хоста под Windows WDDM, а `--hz` (`10569.0 MiB` весов, `13333 MiB` всего) остаётся в VRAM.

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | да |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 не хватает памяти, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**Прислал(а):** @watchowski в [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **Дата:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **Модель:** SenseNova-Loop-9B

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Prefill | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **ошибка**: не хватает памяти (не помещается) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (весь GPU) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | да |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**Участник:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU (`12282 MiB`, `sm_89`, драйвер `596.36`, CUDA: драйвер `13.2` / toolkit `12.6`, штатный лимит мощности ноутбука) · **CPU:** Intel Core Ultra 9 185H (`22` логических CPU) · **RAM / ОС:** `31.4 GiB`, Windows 11 (нативно)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**Прислал(а):** @compwiz21 в [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **Дата:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **Модель:** Qwen3-0.6B

#### 💻 GPU: декодирование, BF16 против `--hz`

400 токенов × 3 чередующихся раунда.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Prefill | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (весь GPU) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (весь GPU) | 831.4 MiB | 17.71 s | 61.8 tok/s | совпадают |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

Заметки из [присланного результата](https://github.com/AmaLS367/AmaFloat/issues/21): нативная сборка под Windows (MSVC + CUDA 12.6, `--no-build`); без `--cool-to`, поэтому в раундах `--hz` виден тепловой разброс ноутбука (`244.9–287.1 tok/s`); prefill с `--hz` был в ~3.5× раза медленнее (`61.8` против `214.0 tok/s`), а загрузка в ~1.8× раза дольше (`17.71` против `9.75 s`). Полный простой машины во время прогона не гарантирован (на GEMV на CPU ниже могло повлиять и планирование гибридного CPU на 22 потока).

#### 🧮 CPU: проход GEMV

Qwen3-0.6B, 596 M параметров, веса 1136.8 → 785.6 MiB, 22 потока, медиана 10 проходов, без потерь (макс. отн. разница `7.8e-4`).

| Вариант | Проход, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | да |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**Участник:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050 (`4096 MiB`, `sm_86`, драйвер `617.14`, CUDA `13.4`) · **CPU:** Intel Core i7-12650H (`16` потоков) · **RAM / ОС:** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), свободной VRAM больше на +320 MiB · <code>5114e0b010cf-dirty</code> · #4</summary>

**Прислал(а):** @wizardpro417-design в [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Дата:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Модель:** Qwen3-0.6B

#### 💻 GPU: декодирование, BF16 против `--hz`

Декодирование измерено в 3 чередующихся раундах по 400 токенов. Свободная VRAM и время загрузки взяты из отдельной проверки `amafloat-run.exe --ctx 4096`, которая также подтвердила вывод бит в бит.

| Вариант | Декодирование, tok/s | Свободная VRAM | Веса GEMV | Время загрузки | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | база |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | совпадают |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

Суффикс `-dirty` объяснён в [заметках к результату](https://github.com/AmaLS367/AmaFloat/issues/4): ради совместимости с Windows участник заменил в `loader.rs` функцию `read_exact_at`, доступную только в Unix, на переносимые операции seek и read.

#### 🧮 CPU: проход GEMV

Qwen3-0.6B, 596 M параметров, веса 1137 → 785 MiB, 16 потоков, медиана 10 проходов.

| Вариант | Проход, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | да |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**Автор замера:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**Прислал:** @juanda-097 в [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **Дата:** 2026-12-30 (`benchmark.py`), 2026-12-29 (4B и 8B)

#### 💻 GPU: Qwen3.5-0.8B через `benchmark.py --suite vulkan,codec`

400 токенов × 3 чередующихся прогона, AmaFloat `29681d087419`.

| Вариант | Декодирование, tok/s | VRAM | Веса GEMV | Загрузка | Prefill | Логиты против BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | совпадают |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU: Qwen3-4B-Instruct-2507 и Qwen3-8B через `amafloat-run`

PyPI 0.3.0, промпт в 400 токенов и 255 сгенерированных, `--ctx 4096`, среднее по 3 свежим запускам в чередующемся порядке.

| Модель | Вариант | Декодирование, tok/s | VRAM | Загрузка | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

BF16 Qwen3-8B не оставляет VRAM для пакетного prefill и читает промпт по токену, а это округляет иначе (макс. \|разница\| 0.4062). С `AMAF_VK_PREFILL=0` в обоих случаях логиты совпадают.

#### 💻 GPU: Повторный замер 2027-01-01

`benchmark.py --suite vulkan` (`--suite vulkan,codec` для Qwen3.5-0.8B) на `24e9e5f178fb` (v0.4.0), 400 токенов. Логиты Gemma и Llama совпадают с BF16. Decode Qwen3.5-0.8B с `--hz` вырос с 215.0 до 236.0 tok/s, BF16 не изменился.

| Модель | BF16 tok/s | `--hz` tok/s | Ускорение | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Степень | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | да |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**Автор замера:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores (встроенная, Metal 4) · **CPU:** Apple M3 Max (`16` потоков) · **RAM / OS:** `128 GiB` общей памяти, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB весов · <code>a9bfac396195</code> · #49</summary>

**Прислал:** @MarchLiu в [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **Дата:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Модель:** Qwen3-0.6B

#### 💻 GPU: декодирование, BF16 против `--hz` (`--backend metal`)

128 токенов, медиана 3 запусков после прогрева, `--ctx 8192`. Измерено `amafloat-run`: в `benchmark.py` пока нет набора для Metal.

| Вариант | Декодирование, tok/s | Веса GEMV | Пик памяти | Prefill (23 ток.) | Prefill (361 ток.) | Логиты против BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | совпадают |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

В отчёте есть и сравнение с llama.cpp на тех же весах в BF16: декодирование 179.4 tok/s, текст тот же.

#### 🧮 CPU: проход GEMV

Qwen3-0.6B, 596 M параметров, веса 1136.8 → 785.3 MiB, 16 потоков, медиана 10 проходов.

| Вариант | Проход, мс | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Степень | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | да |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB весов · <code>a9bfac396195</code> · #50</summary>

**Прислал:** @MarchLiu в [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **Дата:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Модель:** Qwen3-8B

#### 💻 GPU: декодирование, BF16 против `--hz` (`--backend metal`)

128 токенов, медиана 3 запусков после прогрева, `--ctx 8192`. Измерено `amafloat-run`: в `benchmark.py` пока нет набора для Metal.

| Вариант | Декодирование, tok/s | Веса GEMV | Пик памяти | Prefill (23 ток.) | Prefill (361 ток.) | Логиты против BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | совпадают |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

В отчёте есть и сравнение с llama.cpp на тех же весах в BF16: декодирование 21.3 tok/s, текст тот же.

#### 🧮 CPU: проход GEMV

Qwen3-8B, 7568 M параметров, веса 14435.0 → 9927.4 MiB, 16 потоков, медиана 10 проходов.

| Вариант | Проход, мс | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Степень | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | да |

</details>

---

### 🧮 Только CPU · Intel Core i7-3770 (*ref*)

**Участник:** автор проекта (*ref*, не машина для разработки) · **CPU:** Intel Core i7-3770 (`8` потоков, без AVX2) · **RAM / ОС:** `16 GB`, Linux · **GPU:** нет

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**Прислал(а):** автор проекта (*ref*, не машина для разработки) · **AmaFloat:** `878f45b` · **Модель:** Qwen3-0.6B

#### 🧮 CPU: проход GEMV

Qwen3-0.6B, 596 M параметров, веса 1137 → 785 MiB.

| Вариант | Проход, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ Кодек

| `.safetensors` → `.amaf` | Доля | Сжатие | Проверка (декодирование) | Бит в бит |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | да |

</details>

---

# 📖 Как это работает

<a id="run-it"></a>

## 🏃 Запуск

Требования: Python 3.8+ (только стандартная библиотека), Rust (stable, `rustup update stable`), git. Для набора GPU также CUDA toolkit (драйвер не старше toolkit; см. [Сборка из исходников](cli.md#source-builds) и [инструкции по сборке с CUDA](serving.md#2-build)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

Команда скачивает [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (1.75 GB) в `models/`, собирает исполняемые файлы, запускает все наборы, которые поддерживает машина (5–10 минут на ноутбуке, в основном сборка), и выдаёт:

- сводку и ссылку, которая открывает уже заполненную форму issue;
- `bench-results/<model>-<device>-<time>.json`: все измерения, а также CPU / GPU / ОС / драйвер / коммит. Без имён машин и пользователей и без путей.

<a id="options"></a>

## 🎛️ Опции

| Опция | Что делает |
| :--- | :--- |
| `--model DIR` | Использовать локальную папку модели или несколько через запятую (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Скачать другую модель с Hugging Face или несколько репозиториев через запятую (`HF_TOKEN` для репозиториев с доступом по запросу, `HF_ENDPOINT` для зеркала). |
| `--group NAME` | Запустить группу моделей: `auto` (подбирает по VRAM и RAM), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit` или ключи каталога и репозитории через запятую. |
| `--list-groups` | Показать найденное железо, выбранную группу, подобранные параметры и каталог моделей, ничего не запуская. |
| `--dry-run` | Показать запланированные модели и параметры без загрузки, сборки и запуска. |
| `--suite codec,cpu,gpu,vulkan` | Запустить только эти наборы (по умолчанию `codec` + `cpu`, а также `gpu`, если `nvidia-smi` видит GPU, иначе `vulkan`, если есть драйвер Vulkan). |
| `--vk-device N` | Vulkan: номер устройства (как в `gpu-bench list`; по умолчанию первый дискретный GPU). |
| `--kvz` | GPU / Vulkan: передать `--kvz` (KV-кэш со сжатием без потерь). |
| `--cool-to 55` | GPU: перед каждым прогоном ждать, пока GPU остынет до 55 °C. Рекомендуется для ноутбуков. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU: посчитать и перплексию для обоих вариантов: `wikitext2` скачивает тест WikiText-2 (`wiki.test.raw`, с проверкой SHA-256); можно указать свой текстовый файл. |
| `--tokens 400 --rounds 3` | GPU: число декодируемых токенов за прогон и чередующихся раундов на вариант (если не задано, на медленных встроенных GPU снижается до `128` × `2`). |
| `--ctx N` | GPU: длина KV-кэша (по умолчанию в движке 4096, автоматически снижается до 2048, если VRAM впритык). |
| `--threads N`, `--cpu-iters 10` | CPU: рабочие потоки (по умолчанию все), число замеряемых проходов. |
| `--no-build` | Использовать исполняемые файлы, уже лежащие в `target/release`. |

Сравнивать можно только результаты на одной модели, поэтому сначала запустите модель по умолчанию; другие модели приветствуются как дополнительные прогоны. Поддерживаемые архитектуры: Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3, Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini (набор GPU); наборы кодека и CPU принимают любой чекпоинт `.safetensors` в BF16.

<a id="what-is-measured"></a>

## 📏 Что измеряется

| Набор | Исполняемый файл | Измерение |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | Размер `.safetensors` → `.amaf`, скорость сжатия и побайтовая проверка, что `.amaf` декодируется обратно в исходный файл. |
| 🧮 **cpu** | `amafloat bench` | Один GEMV с каждым линейным весом модели (трафик весов на один декодированный токен): обычный BF16 против раскладки AmaFloat, которую использует `mistral.rs --cpu --isq amaf`. Медиана 10 проходов, варианты чередуются; сначала раскладка AmaFloat декодируется обратно и проверяется бит в бит. База BF16 — простое векторизованное ядро (AVX2+FMA / NEON), поэтому она работает почти на пределе памяти. |
| 💻 **gpu** | `amafloat-run` | Жадное декодирование с batch 1 на мегаядре CUDA: исходный `.safetensors` в BF16 против `.amaf` с `--hz` (веса остаются в VRAM в кодах Хаффмана). 400 токенов (`--ignore-eos`), 3 чередующихся раунда, среднее (минимум–максимум). VRAM процесса по данным `nvidia-smi`. Логиты последней позиции с `--hz` сравниваются с запуском BF16: `identical` означает бит в бит. |

<a id="how-results-are-added"></a>

## 📜 Как добавляются результаты

- Один результат = один issue = одна запись в разделе [Присланные результаты](#submissions) и одна строка в таблице [GPU](#gpu-results) или [CPU](#cpu-results). Запись ссылается на issue.
- И то и другое строится из JSON, приложенного к issue, поэтому числа вручную не правятся:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  Скрипт печатает строку для сводной таблицы и раздел; вставьте их в таблицу и в группу нужной машины.
- Прогоны из изменённых исходников (коммит `-dirty`) добавляются, только если изменение объяснено в issue.
- Результат, который расходится с остальными, не выбрасывается: мы просим повторить прогон и добавляем примечание.
- Результаты с пометкой *ref* получены автором проекта на машине, которая не используется для разработки.

---

⬅️ [Бенчмарки моделей](model-benchmarks.md) · [🌐 Все языки](../README.md)
