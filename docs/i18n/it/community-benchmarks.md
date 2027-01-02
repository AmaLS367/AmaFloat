🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · [简体中文](../zh-CN/community-benchmarks.md) · [日本語](../ja/community-benchmarks.md) · [한국어](../ko/community-benchmarks.md) · [Español](../es/community-benchmarks.md) · [Português (Brasil)](../pt-BR/community-benchmarks.md) · [Français](../fr/community-benchmarks.md) · [Deutsch](../de/community-benchmarks.md) · **Italiano** · [Türkçe](../tr/community-benchmarks.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · **Benchmark della comunità**

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../community-benchmarks.md), fa fede l'originale.

---

# 🌍 Benchmark della comunità

Misure della comunità ed esecuzioni di riferimento dei manutentori. A parte i [resoconti ComfyUI](#comfyui-results), Ogni risultato indipendente viene da [`scripts/benchmark.py`](../../../scripts/benchmark.py) e da una [issue di benchmark](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) con il JSON completo allegato. Esecuzioni curate dei manutentori: [model-benchmarks.md](model-benchmarks.md).

[Risultati](#results) · [Grafico RTX 5080](#rtx-5080-4b-9b) · [Tabella GPU](#gpu-results) · [CPU e codec](#cpu-results) · [ComfyUI](#comfyui-results) · [Invii](#submissions) · [Eseguirlo](#run-it) · [Opzioni](#options) · [Metodologia](#what-is-measured)

> [!TIP]
> **Misura la tua macchina:** esegui `python3 scripts/benchmark.py` (un comando, GPU o solo CPU) e invia il risultato con il link che stampa — vedi [Eseguirlo](#run-it).

---

<a id="results"></a>

# 📊 Risultati

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Benchmark della comunità su RTX 5080 16 GB: VRAM totale e velocità di decodifica, BF16 contro AmaFloat --hz, per Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B e Qwen3.5-9B" width="900">
</picture>

- **Modelli 4B–7B in VRAM (RTX 5080 16 GB):** `--hz` accelera la decodifica da **+16.8% a +27.2%** (`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) risparmiando **2.0–3.7 GiB** di VRAM.
- **Modelli 8B–9B su schede da 16 GB:** i pesi BF16 + la cache KV traboccano nella RAM host con Windows WDDM (`2.6–5.3 tok/s`); `--hz` tiene tutto in VRAM, a **70.6–79.4 tok/s** (da **×15.0 a ×27.1** più veloce).
- **Modello da 19 GB su 16 GB:** `SenseNova-Loop-9B` in BF16 non si carica (memoria esaurita); `--hz` lo esegue a **41.4 tok/s** ([#11](#11-nvidia-geforce-rtx-5080)).
- **Piccoli modelli da 0.6B e CPU:** su `Qwen3-0.6B` il costo fisso dei kernel / di Huffman domina sulle GPU veloci o con poca ALU (`+15.9%` sulla RTX 3050 di rif., `+2.0%` su RTX 4080 Laptop, `−8.3%` su RTX 5080, `−34.8%` su RTX 2050). Nella GEMV su CPU, AmaFloat scambia velocità (`−69% to −84%`) con `~31%` di RAM in meno. Ogni esecuzione ha verificato una compressione `.amaf` identica al bit (`66.9–67.7%` della dimensione BF16; `53.6%` dove un `lm_head` duplicato è salvato una sola volta).
- **Vulkan su una RX 9070 da 16 GB:** `--hz` è leggermente più veloce di BF16 su `Qwen3-4B` (+4.8%) e `Qwen3-8B` (+6.0%) con 2.1–4.4 GiB di VRAM in meno, e il 13.5% più lento sul minuscolo `Qwen3.5-0.8B`.
- **Apple M3 Max, la prima esecuzione del motore Metal su hardware reale:** BF16 e `--hz` danno logit identici. `--hz` riduce la memoria dei pesi del 28–30% ma decodifica al 35–42% della velocità BF16: i kernel Metal non sono ancora ottimizzati.

<a id="gpu-results"></a>

## 💻 Decodifica su GPU (BF16 contro `--hz`)

Confronta le righe solo a parità di modello e GPU. `×N` segna le esecuzioni in cui BF16 trabocca nella RAM host con Windows WDDM mentre `--hz` resta nella VRAM; `OOM` segna quelle in cui BF16 non si carica affatto.

| GPU | Modello | BF16 tok/s | `--hz` tok/s | Accelerazione | VRAM Δ | Logit | Esecuzione |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | identici | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | identici | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | identici | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(non ci sta tutto)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(non ci sta tutto)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(non ci sta tutto)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | identici | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | identici | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | identici | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | identici | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(pesi)* | identici | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(pesi)* | identici | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | identici | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 GEMV su CPU e 🗜️ codec

Tutti gli 14 invii hanno superato la verifica `.amaf` identica al bit (`66.85–67.68%` della dimensione BF16, `53.57%` per Qwen3-0.6B perché il suo `lm_head` duplicato è salvato una sola volta; vedi i singoli invii per le velocità del codec per modello). Nota che `amafloat bench` confronta con un kernel GEMV BF16 vettorizzato AVX2+FMA / NEON (limitato dalla memoria), mentre `mistral.rs --cpu`, da un capo all'altro, eguaglia la velocità di decodifica di BF16 riducendo la RAM a regime di ~46% ([README](README.md#cpu-benchmarks)).

| CPU | Modello | BF16 | AmaFloat | Δ | Codec (compr. / verifica) | Esecuzione |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770 (8T, senza AVX2) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 Immagini in ComfyUI

Segnalati dagli utenti nei propri post, non misurati con `scripts/benchmark.py`.

| GPU | Modello | File | Picco di VRAM stimato ¹ | Tempo per immagine | Immagine | Resoconto |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | identica, pixel per pixel | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ Stima dell'autore da `/system_stats` di ComfyUI, letto ogni 0.2 s. 880×1184, 25 passi, cfg 2.5, er_sde, stesso seed, due esecuzioni ciascuna partendo dal modello scaricato.</sub>

- 🎯 **Senza perdite sopra INT8:** tutti i 756 tensori verificati, e il file decompresso ha lo SHA-256 dell'originale. Una seconda
  persona ha confermato la dimensione del file e i pixel identici.
- 💾 **Non tutta la differenza di VRAM è compressione.** I pesi si riducono di circa 730 MiB. Il resto viene probabilmente dallo scaricamento
  dei modelli inattivi, come l'encoder di testo, per il sampler; non è stato misurato separatamente.

---

<a id="submissions"></a>

## 📋 Invii per macchina

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**Contributore:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080 (`16303 MiB`, `sm_120`, driver `621.47`, CUDA `13.5`, `360.00 W`) · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor (`16` thread) · **RAM / SO:** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**Inviato da:** @watchowski in [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Data:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modello:** Qwen3-0.6B

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (intera GPU) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (intera GPU) | 840.4 MiB | 2.24 s | identici |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

Il suffisso `-dirty` è la correzione di portabilità di `loader.rs` per Windows, documentata in [#13](https://github.com/AmaLS367/AmaFloat/issues/13) e integrata in [#14](https://github.com/AmaLS367/AmaFloat/pull/14).

#### 🧮 CPU: passata GEMV

Qwen3-0.6B, 596 M di parametri, pesi 1137 → 785 MiB, 16 thread, mediana di 10 passate.

| Variante | Passata, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | sì |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**Inviato da:** @watchowski in [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Data:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modello:** Qwen3.5-9B

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (intera GPU) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (intera GPU) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, stesso argmax |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

La stessa correzione `-dirty` di `loader.rs` di [#12](https://github.com/AmaLS367/AmaFloat/issues/12) ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). I pesi GEMV BF16 (`17076.0 MiB`) superano i `16303 MiB` di VRAM della GPU e traboccano nella RAM di sistema con Windows WDDM, mentre `--hz` (`11750.0 MiB`) resta nella VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | sì |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB di VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**Inviato da:** @watchowski in [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modello:** gemma-4-E4B-it

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (intera GPU) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (intera GPU) | 6102.0 MiB | 20.18 s | identici |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` è il commit della PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrato in `master` come `4c0726c`). Nel JSON inviato, `tok_s` aggrega 2 giri completati (`runs: 2`).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | sì |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**Inviato da:** @watchowski in [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modello:** Qwen3-4B-Instruct-2507

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Prefill | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (intera GPU) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (intera GPU) | 5404.8 MiB | 10.07 s | 175.8 tok/s | identici |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` è il commit della PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrato in `master` come `4c0726c`). Entrambe le varianti stanno in 16 GB di VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | sì |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**Inviato da:** @watchowski in [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modello:** Mistral-7B-Instruct-v0.2

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Prefill | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (intera GPU) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (intera GPU) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, stesso argmax |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` è il commit della PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrato in `master` come `4c0726c`). Entrambe le varianti stanno in 16 GB di VRAM (BF16 sfiora il tetto di 16303 MiB con 16043 MiB).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | sì |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**Inviato da:** @watchowski in [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modello:** Qwen3-8B

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Prefill | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (intera GPU) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (intera GPU) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, stesso argmax |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` è il commit della PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrato in `master` come `4c0726c`). I pesi GEMV BF16 (`15622.0 MiB`) più la cache KV e i buffer di esecuzione superano i `16303 MiB` di VRAM e traboccano nella RAM host con Windows WDDM, mentre `--hz` (`10910.3 MiB` di pesi, `13625 MiB` in totale) resta nella VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | sì |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**Inviato da:** @watchowski in [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modello:** Llama-3.1-8B-Instruct

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Prefill | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (intera GPU) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (intera GPU) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, stesso argmax |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` è il commit della PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrato in `master` come `4c0726c`). I pesi GEMV BF16 (`15316.0 MiB`) più la cache KV e i buffer di esecuzione traboccano nella RAM host con Windows WDDM, mentre `--hz` (`10569.0 MiB` di pesi, `13333 MiB` in totale) resta nella VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | sì |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 esaurisce la memoria, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**Inviato da:** @watchowski in [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **Data:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **Modello:** SenseNova-Loop-9B

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Prefill | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **fallito**: memoria esaurita (non ci sta) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (intera GPU) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | sì |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**Contributore:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU (`12282 MiB`, `sm_89`, driver `596.36`, CUDA `13.2` del driver / `12.6` del toolkit, limite di potenza di serie del portatile) · **CPU:** Intel Core Ultra 9 185H (`22` CPU logiche) · **RAM / SO:** `31.4 GiB`, Windows 11 (nativo)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**Inviato da:** @compwiz21 in [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **Data:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **Modello:** Qwen3-0.6B

#### 💻 GPU: decodifica, BF16 contro `--hz`

400 token × 3 giri alternati.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Prefill | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (intera GPU) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (intera GPU) | 831.4 MiB | 17.71 s | 61.8 tok/s | identici |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

Note dall'[invio](https://github.com/AmaLS367/AmaFloat/issues/21): build nativa per Windows (MSVC + CUDA 12.6, `--no-build`); senza `--cool-to`, quindi tra i giri `--hz` si vede la variazione termica del portatile (`244.9–287.1 tok/s`); il prefill con `--hz` è stato ~3.5× più lento (`61.8` contro `214.0 tok/s`) e il caricamento ~1.8× più lungo (`17.71` contro `9.75 s`). Non era garantito che la macchina fosse inattiva durante l'esecuzione (anche la schedulazione di una CPU ibrida da 22 thread può influire sulla velocità della GEMV su CPU qui sotto).

#### 🧮 CPU: passata GEMV

Qwen3-0.6B, 596 M di parametri, pesi 1136.8 → 785.6 MiB, 22 thread, mediana di 10 passate, senza perdita (diff. rel. max `7.8e-4`).

| Variante | Passata, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | sì |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**Contributore:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050 (`4096 MiB`, `sm_86`, driver `617.14`, CUDA `13.4`) · **CPU:** Intel Core i7-12650H (`16` thread) · **RAM / SO:** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), +320 MiB di VRAM libera · <code>5114e0b010cf-dirty</code> · #4</summary>

**Inviato da:** @wizardpro417-design in [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Data:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Modello:** Qwen3-0.6B

#### 💻 GPU: decodifica, BF16 contro `--hz`

La decodifica è stata misurata su 3 giri alternati da 400 token. VRAM libera e tempo di caricamento vengono da una verifica separata con `amafloat-run.exe --ctx 4096`, che ha anche confermato un output identico al bit.

| Variante | Decodifica, tok/s | VRAM libera | Pesi GEMV | Tempo di caricamento | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | base |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | identici |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

Le [note dell'invio](https://github.com/AmaLS367/AmaFloat/issues/4) spiegano il suffisso `-dirty`: per la compatibilità con Windows, chi ha inviato il risultato ha sostituito in `loader.rs` `read_exact_at`, solo per Unix, con operazioni portabili di seek e lettura.

#### 🧮 CPU: passata GEMV

Qwen3-0.6B, 596 M di parametri, pesi 1137 → 785 MiB, 16 thread, mediana di 10 passate.

| Variante | Passata, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | sì |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**Contributore:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**Inviato da:** @juanda-097 in [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **Data:** 2026-12-30 (`benchmark.py`), 2026-12-29 (4B e 8B)

#### 💻 GPU: Qwen3.5-0.8B con `benchmark.py --suite vulkan,codec`

400 token × 3 giri alternati, AmaFloat `29681d087419`.

| Variante | Decodifica, tok/s | VRAM | Pesi GEMV | Caricamento | Prefill | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | identici |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU: Qwen3-4B-Instruct-2507 e Qwen3-8B con `amafloat-run`

PyPI 0.3.0, un prompt di 400 token e 255 token decodificati, `--ctx 4096`, media di 3 esecuzioni nuove in ordine alternato.

| Modello | Variante | Decodifica, tok/s | VRAM | Caricamento | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

Qwen3-8B in BF16 non lascia VRAM per il prefill a blocchi e legge il prompt token per token, il che arrotonda diversamente (max \|diff\| 0.4062). Con `AMAF_VK_PREFILL=0` su entrambi, i logit sono identici.

#### 💻 GPU: Nuova misura del 2027-01-01

`benchmark.py --suite vulkan` (`--suite vulkan,codec` per Qwen3.5-0.8B) su `24e9e5f178fb` (v0.4.0), 400 token. I logit di Gemma e Llama sono identici a BF16. La decodifica di Qwen3.5-0.8B con `--hz` è passata da 215.0 a 236.0 tok/s, BF16 è invariato.

| Modello | BF16 tok/s | `--hz` tok/s | Accelerazione | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico bit per bit |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | sì |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**Contributore:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores (integrata, Metal 4) · **CPU:** Apple M3 Max (`16` thread) · **RAM / OS:** `128 GiB` unificata, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB di pesi · <code>a9bfac396195</code> · #49</summary>

**Inviato da:** @MarchLiu in [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **Data:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Modello:** Qwen3-0.6B

#### 💻 GPU: decodifica, BF16 contro `--hz` (`--backend metal`)

128 token, mediana di 3 esecuzioni dopo un riscaldamento, `--ctx 8192`. Misurato con `amafloat-run`: `benchmark.py` non ha ancora una suite per Metal.

| Variante | Decodifica, tok/s | Pesi GEMV | Picco di memoria | Prefill (23 tok) | Prefill (361 tok) | Logit rispetto a BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | identici |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

L'invio confronta anche con llama.cpp sugli stessi pesi in BF16: decodifica a 179.4 tok/s e lo stesso testo.

#### 🧮 CPU: passata GEMV

Qwen3-0.6B, 596 M parametri, pesi 1136.8 → 785.3 MiB, 16 thread, mediana di 10 passate.

| Variante | Passata, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico bit per bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | sì |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB di pesi · <code>a9bfac396195</code> · #50</summary>

**Inviato da:** @MarchLiu in [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **Data:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Modello:** Qwen3-8B

#### 💻 GPU: decodifica, BF16 contro `--hz` (`--backend metal`)

128 token, mediana di 3 esecuzioni dopo un riscaldamento, `--ctx 8192`. Misurato con `amafloat-run`: `benchmark.py` non ha ancora una suite per Metal.

| Variante | Decodifica, tok/s | Pesi GEMV | Picco di memoria | Prefill (23 tok) | Prefill (361 tok) | Logit rispetto a BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | identici |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

L'invio confronta anche con llama.cpp sugli stessi pesi in BF16: decodifica a 21.3 tok/s e lo stesso testo.

#### 🧮 CPU: passata GEMV

Qwen3-8B, 7568 M parametri, pesi 14435.0 → 9927.4 MiB, 16 thread, mediana di 10 passate.

| Variante | Passata, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico bit per bit |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | sì |

</details>

---

### 🧮 Solo CPU · Intel Core i7-3770 (*rif.*)

**Contributore:** manutentore (*rif.*, non una macchina di sviluppo) · **CPU:** Intel Core i7-3770 (`8` thread, senza AVX2) · **RAM / SO:** `16 GB`, Linux · **GPU:** nessuna

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**Inviato da:** manutentore (*rif.*, non una macchina di sviluppo) · **AmaFloat:** `878f45b` · **Modello:** Qwen3-0.6B

#### 🧮 CPU: passata GEMV

Qwen3-0.6B, 596 M di parametri, pesi 1137 → 785 MiB.

| Variante | Passata, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapporto | Compressione | Verifica (decodifica) | Identico al bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | sì |

</details>

---

# 📖 Come funziona

<a id="run-it"></a>

## 🏃 Eseguirlo

Requisiti: Python 3.8+ (solo libreria standard), Rust (stable, `rustup update stable`), git. Per la suite GPU anche il toolkit CUDA (driver almeno recente quanto il toolkit; vedi [Compilazione dai sorgenti](cli.md#source-builds) e [istruzioni di compilazione CUDA](serving.md#2-build)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

Questo scarica [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (1.75 GB) in `models/`, compila gli eseguibili, esegue tutte le suite che la macchina supporta (5–10 min su un portatile, per lo più di compilazione) e stampa:

- un blocco di riepilogo e un link che apre il modulo della issue già compilato;
- `bench-results/<model>-<device>-<time>.json`: tutto ciò che è stato misurato, più CPU / GPU / SO / driver / commit. Nessun nome host, nome utente o percorso.

<a id="options"></a>

## 🎛️ Opzioni

| Opzione | Che cosa fa |
| :--- | :--- |
| `--model DIR` | Usa una cartella di modello locale o più cartelle separate da virgole (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Scarica un altro modello Hugging Face o più repository separati da virgole (`HF_TOKEN` per i repository ad accesso limitato, `HF_ENDPOINT` per un mirror). |
| `--group NAME` | Esegue un gruppo di modelli: `auto` (sceglie un livello in base a VRAM e RAM), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit`, o chiavi del catalogo/repository separati da virgole. |
| `--list-groups` | Stampa l'hardware rilevato, il gruppo scelto automaticamente, i parametri regolati e i modelli del catalogo senza eseguire nulla. |
| `--dry-run` | Stampa i modelli e i parametri previsti senza scaricare, compilare o eseguire. |
| `--suite codec,cpu,gpu,vulkan` | Esegue solo queste suite (predefinito: `codec` + `cpu`, più `gpu` quando `nvidia-smi` vede una GPU, altrimenti `vulkan` quando è presente un driver Vulkan). |
| `--vk-device N` | Vulkan: indice del dispositivo (come in `gpu-bench list`; predefinito: prima GPU dedicata). |
| `--kvz` | GPU / Vulkan: passa `--kvz` (cache KV compressa senza perdita). |
| `--cool-to 55` | GPU: aspetta che la GPU si raffreddi a 55 °C prima di ogni esecuzione. Consigliato sui portatili. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU: calcola anche la perplexity con entrambe le varianti: `wikitext2` scarica il test di WikiText-2 (`wiki.test.raw`, SHA-256 controllato); oppure indica un file di testo. |
| `--tokens 400 --rounds 3` | GPU: token decodificati per esecuzione, giri alternati per variante (ridotti automaticamente a `128` × `2` sulle iGPU lente se non impostati). |
| `--ctx N` | GPU: lunghezza della cache KV (predefinito del motore 4096, ridotto automaticamente a 2048 quando la VRAM è al limite). |
| `--threads N`, `--cpu-iters 10` | CPU: thread di lavoro (predefinito: tutti), passate cronometrate. |
| `--no-build` | Riusa gli eseguibili già presenti in `target/release`. |

I risultati sono confrontabili solo sullo stesso modello, quindi esegui prima il modello predefinito; altri modelli sono benvenuti come esecuzioni aggiuntive. Architetture supportate: Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3, Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini (suite GPU); le suite codec e CPU accettano qualsiasi checkpoint `.safetensors` BF16.

<a id="what-is-measured"></a>

## 📏 Che cosa si misura

| Suite | Eseguibile | Misura |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | Dimensione `.safetensors` → `.amaf`, velocità di compressione e un controllo byte per byte che il `.amaf` si decodifichi nel file originale. |
| 🧮 **cpu** | `amafloat bench` | Una GEMV con ogni peso lineare del modello (il traffico di pesi di un token decodificato), BF16 normale contro il layout AmaFloat usato da `mistral.rs --cpu --isq amaf`. Mediana di 10 passate, con le due varianti alternate; il layout AmaFloat viene prima decodificato e controllato bit per bit. La base BF16 è un semplice kernel vettorizzato (AVX2+FMA / NEON), quindi lavora vicino alla banda di memoria. |
| 💻 **gpu** | `amafloat-run` | Decodifica greedy con batch 1 e il megakernel CUDA: i `.safetensors` originali in BF16 contro il `.amaf` con `--hz` (i pesi restano codificati con Huffman in VRAM). 400 token (`--ignore-eos`), 3 giri alternati, media (min–max). VRAM riportata da `nvidia-smi` per il processo. I logit dell'ultima posizione dell'esecuzione `--hz` sono confrontati con l'esecuzione BF16: `identical` significa bit per bit. |

<a id="how-results-are-added"></a>

## 📜 Come si aggiungono i risultati

- Un invio = una issue = una voce in [Invii](#submissions), più una riga nella tabella [GPU](#gpu-results) o [CPU](#cpu-results). La voce rimanda alla issue.
- Entrambe sono generate dal JSON allegato alla issue, quindi i numeri non vengono modificati a mano:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  Stampa la riga di riepilogo e la sezione; incollale nella tabella e nel gruppo della macchina.
- Le esecuzioni da un checkout modificato (commit `-dirty`) entrano solo se la modifica è spiegata nella issue.
- Un risultato in disaccordo con gli altri non viene scartato: chiediamo una nuova esecuzione e aggiungiamo una nota.
- Gli invii segnati *ref* sono stati eseguiti dal manutentore su una macchina non usata per lo sviluppo.

---

⬅️ [Benchmark dei modelli](model-benchmarks.md) · [🌐 Tutte le lingue](../README.md)
