🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · [简体中文](../zh-CN/community-benchmarks.md) · [日本語](../ja/community-benchmarks.md) · [한국어](../ko/community-benchmarks.md) · [Español](../es/community-benchmarks.md) · [Português (Brasil)](../pt-BR/community-benchmarks.md) · [Français](../fr/community-benchmarks.md) · **Deutsch** · [Italiano](../it/community-benchmarks.md) · [Türkçe](../tr/community-benchmarks.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · **Community-Benchmarks**

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../community-benchmarks.md).

---

# 🌍 Community-Benchmarks

Messungen der Community und Referenzläufe des Maintainers. Außer den [ComfyUI-Berichten](#comfyui-results) gilt: Jedes unabhängige Ergebnis stammt von [`scripts/benchmark.py`](../../../scripts/benchmark.py) und einem [Benchmark-Issue](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) mit angehängtem vollständigem JSON. Ausgewählte Läufe des Maintainers: [model-benchmarks.md](model-benchmarks.md).

[Ergebnisse](#results) · [RTX-5080-Diagramm](#rtx-5080-4b-9b) · [GPU-Tabelle](#gpu-results) · [CPU und Codec](#cpu-results) · [ComfyUI](#comfyui-results) · [Einsendungen](#submissions) · [Ausführen](#run-it) · [Optionen](#options) · [Methodik](#what-is-measured)

> [!TIP]
> **Miss deinen Rechner:** Starte `python3 scripts/benchmark.py` (ein Befehl, GPU oder nur CPU) und sende das Ergebnis über den ausgegebenen Link ein; siehe [Ausführen](#run-it).

---

<a id="results"></a>

# 📊 Ergebnisse

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Community-Benchmarks auf RTX 5080 16 GB: gesamter VRAM und Decoding-Geschwindigkeit, BF16 gegen AmaFloat --hz, für Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B und Qwen3.5-9B" width="900">
</picture>

- **4B–7B-Modelle im VRAM (RTX 5080 16 GB):** `--hz` beschleunigt das Decoding um **+16.8% bis +27.2%** (`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) und spart **2.0–3.7 GiB** VRAM.
- **8B–9B-Modelle auf 16-GB-Karten:** BF16-Gewichte + KV-Cache laufen unter Windows WDDM in den Host-RAM über (`2.6–5.3 tok/s`); `--hz` hält alles im VRAM und erreicht **70.6–79.4 tok/s** (**×15.0 bis ×27.1** schneller).
- **19-GB-Modell auf 16 GB:** `SenseNova-Loop-9B` lädt in BF16 nicht (Speicher reicht nicht); mit `--hz` läuft es bei **41.4 tok/s** ([#11](#11-nvidia-geforce-rtx-5080)).
- **Winzige 0.6B-Modelle und CPUs:** Bei `Qwen3-0.6B` überwiegt der feste Kernel- und Huffman-Aufwand auf schnellen oder ALU-schwachen GPUs (`+15.9%` auf der Referenz RTX 3050, `+2.0%` auf RTX 4080 Laptop, `−8.3%` auf RTX 5080, `−34.8%` auf RTX 2050). Beim CPU-GEMV tauscht AmaFloat Geschwindigkeit (`−69% to −84%`) gegen `~31%` RAM-Ersparnis. Jeder Lauf bestätigte bitidentische `.amaf`-Kompression (`66.9–67.7%` der BF16-Größe; `53.6%`, wo ein doppelter `lm_head` nur einmal gespeichert wird).
- **Vulkan auf einer RX 9070 16 GB:** `--hz` ist auf `Qwen3-4B` (+4.8%) und `Qwen3-8B` (+6.0%) etwas schneller als BF16 bei 2.1–4.4 GiB weniger VRAM und auf dem winzigen `Qwen3.5-0.8B` 13.5% langsamer.
- **Apple M3 Max, der erste Lauf der Metal-Engine auf echter Hardware:** BF16 und `--hz` liefern identische Logits. `--hz` spart 28–30% Gewichtsspeicher, dekodiert aber mit 35–42% der BF16-Geschwindigkeit: Die Metal-Kernel sind noch nicht optimiert.

<a id="gpu-results"></a>

## 💻 GPU-Decoding (BF16 gegen `--hz`)

Vergleiche Zeilen nur innerhalb desselben Modells und derselben GPU. `×N` markiert Läufe, in denen BF16 unter Windows WDDM in den Host-RAM überläuft, während `--hz` im VRAM bleibt; `OOM` markiert Läufe, in denen BF16 gar nicht lädt.

| GPU | Modell | BF16 tok/s | `--hz` tok/s | Beschleunigung | VRAM Δ | Logits | Lauf |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | identisch | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | identisch | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | identisch | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(läuft über)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(läuft über)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(läuft über)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | identisch | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | identisch | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | identisch | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | identisch | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(Gewichte)* | identisch | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(Gewichte)* | identisch | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | identisch | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 CPU-GEMV und 🗜️ Codec

Alle 14 Einsendungen bestanden die bitidentische `.amaf`-Prüfung (`66.85–67.68%` der BF16-Größe, `53.57%` bei Qwen3-0.6B, weil der doppelte `lm_head` nur einmal gespeichert wird; Codec-Geschwindigkeiten pro Modell stehen in den einzelnen Einsendungen). Beachte: `amafloat bench` vergleicht mit einem per AVX2+FMA / NEON vektorisierten BF16-GEMV-Kernel (durch den Speicher begrenzt), während `mistral.rs --cpu` Ende-zu-Ende die BF16-Decoding-Geschwindigkeit erreicht und dabei den RAM im Dauerbetrieb um ~46% senkt ([README](README.md#cpu-benchmarks)).

| CPU | Modell | BF16 | AmaFloat | Δ | Codec (Kompr. / Prüfung) | Lauf |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770 (8T, ohne AVX2) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 Bilder in ComfyUI

Von Nutzern in eigenen Beiträgen gemeldet, nicht mit `scripts/benchmark.py` gemessen.

| GPU | Modell | Datei | Geschätzte VRAM-Spitze ¹ | Zeit pro Bild | Bild | Bericht |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | identisch, jedes Pixel | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ Schätzung des Autors aus `/system_stats` von ComfyUI, alle 0.2 s gelesen. 880×1184, 25 Schritte, cfg 2.5, er_sde, gleicher Seed, je zwei Läufe mit entladenem Modell als Start.</sub>

- 🎯 **Verlustfrei zusätzlich zu INT8:** Alle 756 Tensoren wurden geprüft, und die entpackte Datei hat den SHA-256 des Originals. Eine
  zweite Person bestätigte Dateigröße und identische Pixel.
- 💾 **Nicht der ganze VRAM-Unterschied ist Kompression.** Die Gewichte schrumpfen um etwa 730 MiB. Der Rest kommt vermutlich daher, dass
  ruhende Modelle wie der Text-Encoder für den Sampler entladen werden; das wurde nicht separat gemessen.

---

<a id="submissions"></a>

## 📋 Einsendungen nach Rechner

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**Beitragende Person:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080 (`16303 MiB`, `sm_120`, Treiber `621.47`, CUDA `13.5`, `360.00 W`) · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor (`16` Threads) · **RAM / OS:** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**Eingereicht von:** @watchowski in [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Datum:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modell:** Qwen3-0.6B

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (gesamte GPU) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (gesamte GPU) | 840.4 MiB | 2.24 s | identisch |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

Das Suffix `-dirty` ist die Portabilitätskorrektur für Windows in `loader.rs`, dokumentiert in [#13](https://github.com/AmaLS367/AmaFloat/issues/13) und übernommen in [#14](https://github.com/AmaLS367/AmaFloat/pull/14).

#### 🧮 CPU: GEMV-Durchgang

Qwen3-0.6B, 596 M Parameter, Gewichte 1137 → 785 MiB, 16 Threads, Median aus 10 Durchgängen.

| Variante | Durchgang, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | ja |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**Eingereicht von:** @watchowski in [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Datum:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modell:** Qwen3.5-9B

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (gesamte GPU) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (gesamte GPU) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, argmax gleich |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

Dieselbe `-dirty`-Korrektur in `loader.rs` wie bei [#12](https://github.com/AmaLS367/AmaFloat/issues/12) ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). Die BF16-GEMV-Gewichte (`17076.0 MiB`) übersteigen die `16303 MiB` VRAM der GPU und laufen unter Windows WDDM in den Systemspeicher über, während `--hz` (`11750.0 MiB`) im VRAM bleibt.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | ja |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**Eingereicht von:** @watchowski in [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Datum:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modell:** gemma-4-E4B-it

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (gesamte GPU) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (gesamte GPU) | 6102.0 MiB | 20.18 s | identisch |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` ist der Commit des PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (als `4c0726c` in `master` übernommen). Im eingesendeten JSON fasst `tok_s` 2 abgeschlossene Runden zusammen (`runs: 2`).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | ja |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**Eingereicht von:** @watchowski in [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **Datum:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modell:** Qwen3-4B-Instruct-2507

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Prefill | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (gesamte GPU) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (gesamte GPU) | 5404.8 MiB | 10.07 s | 175.8 tok/s | identisch |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` ist der Commit des PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (als `4c0726c` in `master` übernommen). Beide Varianten passen in 16 GB VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | ja |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**Eingereicht von:** @watchowski in [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **Datum:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modell:** Mistral-7B-Instruct-v0.2

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Prefill | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (gesamte GPU) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (gesamte GPU) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, argmax gleich |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` ist der Commit des PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (als `4c0726c` in `master` übernommen). Beide Varianten passen in 16 GB VRAM (BF16 liegt mit 16043 MiB nahe an der Obergrenze von 16303 MiB).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | ja |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**Eingereicht von:** @watchowski in [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **Datum:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modell:** Qwen3-8B

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Prefill | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (gesamte GPU) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (gesamte GPU) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, argmax gleich |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` ist der Commit des PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (als `4c0726c` in `master` übernommen). Die BF16-GEMV-Gewichte (`15622.0 MiB`) plus KV-Cache und Laufzeitpuffer übersteigen `16303 MiB` VRAM und laufen unter Windows WDDM in den Host-RAM über, während `--hz` (`10910.3 MiB` Gewichte, `13625 MiB` gesamt) im VRAM bleibt.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | ja |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**Eingereicht von:** @watchowski in [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **Datum:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modell:** Llama-3.1-8B-Instruct

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Prefill | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (gesamte GPU) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (gesamte GPU) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, argmax gleich |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` ist der Commit des PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (als `4c0726c` in `master` übernommen). Die BF16-GEMV-Gewichte (`15316.0 MiB`) plus KV-Cache und Laufzeitpuffer laufen unter Windows WDDM in den Host-RAM über, während `--hz` (`10569.0 MiB` Gewichte, `13333 MiB` gesamt) im VRAM bleibt.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | ja |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 ohne genug Speicher, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**Eingereicht von:** @watchowski in [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **Datum:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **Modell:** SenseNova-Loop-9B

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Prefill | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **fehlgeschlagen**: Speicher reicht nicht (passt nicht) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (gesamte GPU) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | ja |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**Beitragende Person:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU (`12282 MiB`, `sm_89`, Treiber `596.36`, CUDA `13.2` Treiber / `12.6` Toolkit, serienmäßiges Leistungslimit des Laptops) · **CPU:** Intel Core Ultra 9 185H (`22` logische CPUs) · **RAM / OS:** `31.4 GiB`, Windows 11 (nativ)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**Eingereicht von:** @compwiz21 in [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **Datum:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **Modell:** Qwen3-0.6B

#### 💻 GPU: Decoding, BF16 gegen `--hz`

400 Tokens × 3 verschränkte Runden.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Prefill | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (gesamte GPU) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (gesamte GPU) | 831.4 MiB | 17.71 s | 61.8 tok/s | identisch |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

Hinweise aus der [Einsendung](https://github.com/AmaLS367/AmaFloat/issues/21): nativer Windows-Build (MSVC + CUDA 12.6, `--no-build`); kein `--cool-to`, daher zeigt sich die thermische Schwankung des Laptops zwischen den `--hz`-Runden (`244.9–287.1 tok/s`); der `--hz`-Prefill war ~3.5× langsamer (`61.8` gegen `214.0 tok/s`) und das Laden dauerte ~1.8× länger (`17.71` gegen `9.75 s`). Der Rechner war während des Laufs nicht garantiert im Leerlauf (die Planung einer Hybrid-CPU mit 22 Threads kann auch den CPU-GEMV-Durchsatz unten beeinflussen).

#### 🧮 CPU: GEMV-Durchgang

Qwen3-0.6B, 596 M Parameter, Gewichte 1136.8 → 785.6 MiB, 22 Threads, Median aus 10 Durchgängen, verlustfrei (max. rel. Abweichung `7.8e-4`).

| Variante | Durchgang, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | ja |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**Beitragende Person:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050 (`4096 MiB`, `sm_86`, Treiber `617.14`, CUDA `13.4`) · **CPU:** Intel Core i7-12650H (`16` Threads) · **RAM / OS:** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), +320 MiB freier VRAM · <code>5114e0b010cf-dirty</code> · #4</summary>

**Eingereicht von:** @wizardpro417-design in [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Datum:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Modell:** Qwen3-0.6B

#### 💻 GPU: Decoding, BF16 gegen `--hz`

Das Decoding wurde über 3 verschränkte Runden mit 400 Tokens gemessen. Freier VRAM und Ladezeit stammen aus einer separaten Prüfung mit `amafloat-run.exe --ctx 4096`, die auch die bitidentische Ausgabe bestätigte.

| Variante | Decoding, tok/s | Freier VRAM | GEMV-Gewichte | Ladezeit | Logits gegenüber BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | Basis |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | identisch |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

Die [Hinweise zur Einsendung](https://github.com/AmaLS367/AmaFloat/issues/4) erklären das Suffix `-dirty`: Für die Windows-Kompatibilität wurde in `loader.rs` das nur unter Unix verfügbare `read_exact_at` durch portable Positionier- und Leseoperationen ersetzt.

#### 🧮 CPU: GEMV-Durchgang

Qwen3-0.6B, 596 M Parameter, Gewichte 1137 → 785 MiB, 16 Threads, Median aus 10 Durchgängen.

| Variante | Durchgang, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | ja |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**Beitrag von:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**Eingereicht von:** @juanda-097 in [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **Datum:** 2026-12-30 (`benchmark.py`), 2026-12-29 (4B und 8B)

#### 💻 GPU: Qwen3.5-0.8B mit `benchmark.py --suite vulkan,codec`

400 Tokens × 3 verschachtelte Runden, AmaFloat `29681d087419`.

| Variante | Decoding, tok/s | VRAM | GEMV-Gewichte | Laden | Prefill | Logits gegen BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | identisch |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU: Qwen3-4B-Instruct-2507 und Qwen3-8B mit `amafloat-run`

PyPI 0.3.0, ein Prompt mit 400 Tokens und 255 dekodierte Tokens, `--ctx 4096`, Mittelwert aus 3 frischen Läufen in wechselnder Reihenfolge.

| Modell | Variante | Decoding, tok/s | VRAM | Laden | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

Qwen3-8B in BF16 lässt keinen VRAM für gebündelten Prefill und liest den Prompt Token für Token, was anders rundet (max. \|diff\| 0.4062). Mit `AMAF_VK_PREFILL=0` auf beiden Seiten sind die Logits identisch.

#### 💻 GPU: Neu gemessen am 2027-01-01

`benchmark.py --suite vulkan` (`--suite vulkan,codec` für Qwen3.5-0.8B) bei `24e9e5f178fb` (v0.4.0), 400 Tokens. Die Logits von Gemma und Llama sind identisch mit BF16. Das Decoding von Qwen3.5-0.8B mit `--hz` stieg von 215.0 auf 236.0 tok/s, BF16 blieb gleich.

| Modell | BF16 tok/s | `--hz` tok/s | Beschleunigung | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (Dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | ja |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**Beitrag von:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores (integriert, Metal 4) · **CPU:** Apple M3 Max (`16` Threads) · **RAM / OS:** `128 GiB` Unified Memory, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB Gewichte · <code>a9bfac396195</code> · #49</summary>

**Eingereicht von:** @MarchLiu in [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **Datum:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Modell:** Qwen3-0.6B

#### 💻 GPU: Decoding, BF16 gegen `--hz` (`--backend metal`)

128 Tokens, Median aus 3 Läufen nach einem Warmlauf, `--ctx 8192`. Mit `amafloat-run` gemessen: `benchmark.py` hat noch keine Metal-Suite.

| Variante | Decoding, tok/s | GEMV-Gewichte | Speicherspitze | Prefill (23 tok) | Prefill (361 tok) | Logits gegen BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | identisch |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

Die Einsendung vergleicht auch mit llama.cpp auf denselben Gewichten als BF16: 179.4 tok/s Decoding und derselbe Text.

#### 🧮 CPU: GEMV-Durchlauf

Qwen3-0.6B, 596 M Parameter, Gewichte 1136.8 → 785.3 MiB, 16 Threads, Median aus 10 Durchläufen.

| Variante | Durchlauf, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (Dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | ja |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB Gewichte · <code>a9bfac396195</code> · #50</summary>

**Eingereicht von:** @MarchLiu in [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **Datum:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Modell:** Qwen3-8B

#### 💻 GPU: Decoding, BF16 gegen `--hz` (`--backend metal`)

128 Tokens, Median aus 3 Läufen nach einem Warmlauf, `--ctx 8192`. Mit `amafloat-run` gemessen: `benchmark.py` hat noch keine Metal-Suite.

| Variante | Decoding, tok/s | GEMV-Gewichte | Speicherspitze | Prefill (23 tok) | Prefill (361 tok) | Logits gegen BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | identisch |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

Die Einsendung vergleicht auch mit llama.cpp auf denselben Gewichten als BF16: 21.3 tok/s Decoding und derselbe Text.

#### 🧮 CPU: GEMV-Durchlauf

Qwen3-8B, 7568 M Parameter, Gewichte 14435.0 → 9927.4 MiB, 16 Threads, Median aus 10 Durchläufen.

| Variante | Durchlauf, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (Dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | ja |

</details>

---

### 🧮 Nur CPU · Intel Core i7-3770 (*ref*)

**Beitragende Person:** Maintainer (*ref*, kein Entwicklungsrechner) · **CPU:** Intel Core i7-3770 (`8` Threads, ohne AVX2) · **RAM / OS:** `16 GB`, Linux · **GPU:** keine

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**Eingereicht von:** Maintainer (*ref*, kein Entwicklungsrechner) · **AmaFloat:** `878f45b` · **Modell:** Qwen3-0.6B

#### 🧮 CPU: GEMV-Durchgang

Qwen3-0.6B, 596 M Parameter, Gewichte 1137 → 785 MiB.

| Variante | Durchgang, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Verhältnis | Komprimieren | Prüfen (dekodieren) | Bitidentisch |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | ja |

</details>

---

# 📖 Funktionsweise

<a id="run-it"></a>

## 🏃 Ausführen

Voraussetzungen: Python 3.8+ (nur Standardbibliothek), Rust (stable, `rustup update stable`), git. Für die GPU-Suite auch das CUDA-Toolkit (Treiber mindestens so neu wie das Toolkit; siehe [Aus den Quellen bauen](cli.md#source-builds) und [CUDA-Bauanleitung](serving.md#2-build)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

Das lädt [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (1.75 GB) nach `models/`, baut die Programme, führt jede Suite aus, die der Rechner unterstützt (5–10 min auf einem Laptop, das meiste davon der Build), und gibt aus:

- einen Zusammenfassungsblock und einen Link, der das bereits ausgefüllte Issue-Formular öffnet;
- `bench-results/<model>-<device>-<time>.json`: alles Gemessene plus CPU / GPU / OS / Treiber / Commit. Keine Rechnernamen, Benutzernamen oder Pfade.

<a id="options"></a>

## 🎛️ Optionen

| Option | Was er tut |
| :--- | :--- |
| `--model DIR` | Ein lokales Modellverzeichnis oder mehrere, durch Kommas getrennt, verwenden (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Ein anderes Hugging-Face-Modell oder mehrere Repos, durch Kommas getrennt, herunterladen (`HF_TOKEN` für zugangsbeschränkte Repos, `HF_ENDPOINT` für einen Spiegel). |
| `--group NAME` | Eine Modellgruppe ausführen: `auto` (wählt eine Stufe passend zu GPU-VRAM und RAM), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit` oder durch Kommas getrennte Katalogschlüssel/Repos. |
| `--list-groups` | Erkannte Hardware, automatisch gewählte Gruppe, angepasste Parameter und Katalogmodelle ausgeben, ohne etwas auszuführen. |
| `--dry-run` | Geplante Modelle und Parameter ausgeben, ohne herunterzuladen, zu bauen oder auszuführen. |
| `--suite codec,cpu,gpu,vulkan` | Nur diese Suiten ausführen (Standard: `codec` + `cpu`, dazu `gpu`, wenn `nvidia-smi` eine GPU sieht, sonst `vulkan`, wenn ein Vulkan-Treiber vorhanden ist). |
| `--vk-device N` | Vulkan: Geräteindex (wie `gpu-bench list`; Standard: erste dedizierte GPU). |
| `--kvz` | GPU / Vulkan: `--kvz` übergeben (verlustfrei komprimierter KV-Cache). |
| `--cool-to 55` | GPU: vor jedem Lauf warten, bis die GPU auf 55 °C abgekühlt ist. Auf Laptops empfohlen. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU: auch die Perplexität mit beiden Varianten berechnen: `wikitext2` lädt den WikiText-2-Test herunter (`wiki.test.raw`, SHA-256 geprüft); oder gib eine Textdatei an. |
| `--tokens 400 --rounds 3` | GPU: dekodierte Tokens pro Lauf, verschränkte Runden pro Variante (auf langsamen iGPUs automatisch auf `128` × `2` gesenkt, wenn nicht gesetzt). |
| `--ctx N` | GPU: Länge des KV-Caches (Engine-Standard 4096, automatisch auf 2048 reduziert, wenn die VRAM-Reserve knapp ist). |
| `--threads N`, `--cpu-iters 10` | CPU: Arbeitsthreads (standardmäßig alle), gemessene Durchgänge. |
| `--no-build` | Die bereits in `target/release` vorhandenen Programme wiederverwenden. |

Ergebnisse sind nur beim selben Modell vergleichbar, führe also bitte zuerst das Standardmodell aus; andere Modelle sind als zusätzliche Läufe willkommen. Unterstützte Architekturen: Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3, Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini (GPU-Suite); die Codec- und CPU-Suiten akzeptieren jeden BF16-`.safetensors`-Checkpoint.

<a id="what-is-measured"></a>

## 📏 Was gemessen wird

| Suite | Programm | Messung |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | Größe `.safetensors` → `.amaf`, Kompressionsgeschwindigkeit und eine Byte-für-Byte-Prüfung, dass die `.amaf` zur Originaldatei zurückdekodiert wird. |
| 🧮 **cpu** | `amafloat bench` | Ein GEMV mit jedem linearen Gewicht des Modells (der Gewichtsverkehr eines dekodierten Tokens), normales BF16 gegen das AmaFloat-Layout, das `mistral.rs --cpu --isq amaf` nutzt. Median aus 10 Durchgängen, beide Varianten verschränkt; das AmaFloat-Layout wird zuerst zurückdekodiert und Bit für Bit geprüft. Die BF16-Basis ist ein einfacher vektorisierter Kernel (AVX2+FMA / NEON) und läuft daher nahe an der Speicherbandbreite. |
| 💻 **gpu** | `amafloat-run` | Greedy-Decoding mit Batch 1 im CUDA-Megakernel: originale `.safetensors` in BF16 gegen die `.amaf` mit `--hz` (Gewichte bleiben Huffman-kodiert im VRAM). 400 Tokens (`--ignore-eos`), 3 verschränkte Runden, Mittelwert (min–max). VRAM laut `nvidia-smi` für den Prozess. Die Logits der letzten Position des `--hz`-Laufs werden mit dem BF16-Lauf verglichen: `identical` heißt Bit für Bit. |

<a id="how-results-are-added"></a>

## 📜 Wie Ergebnisse aufgenommen werden

- Eine Einsendung = ein Issue = ein Eintrag unter [Einsendungen](#submissions), dazu eine Zeile in der [GPU](#gpu-results)- oder [CPU](#cpu-results)-Tabelle. Der Eintrag verlinkt das Issue.
- Beides wird aus dem ans Issue angehängten JSON erzeugt, die Zahlen werden also nicht von Hand bearbeitet:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  Es gibt die Übersichtszeile und den Abschnitt aus; füge sie in die Tabelle und die Rechnergruppe ein.
- Läufe aus einem veränderten Checkout (`-dirty`-Commit) werden nur aufgenommen, wenn die Änderung im Issue erklärt ist.
- Ein Ergebnis, das von den anderen abweicht, fällt nicht weg: Wir bitten um einen neuen Lauf und ergänzen einen Hinweis.
- Mit *ref* markierte Einsendungen hat der Maintainer auf einem Rechner ausgeführt, der nicht für die Entwicklung genutzt wird.

---

⬅️ [Modell-Benchmarks](model-benchmarks.md) · [🌐 Alle Sprachen](../README.md)
