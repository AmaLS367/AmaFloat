🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · [简体中文](../zh-CN/community-benchmarks.md) · [日本語](../ja/community-benchmarks.md) · [한국어](../ko/community-benchmarks.md) · [Español](../es/community-benchmarks.md) · [Português (Brasil)](../pt-BR/community-benchmarks.md) · **Français** · [Deutsch](../de/community-benchmarks.md) · [Italiano](../it/community-benchmarks.md) · [Türkçe](../tr/community-benchmarks.md)

[Présentation](README.md) · [Ligne de commande](cli.md) · [Serveur](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Anciens GPU](older-gpus.md) · [Quantification cachée](hidden-quantization.md) · [Toute largeur de bits et 8 bits](varbit-and-8bit.md) · [Benchmarks des modèles](model-benchmarks.md) · **Benchmarks de la communauté**

> Cette page est une traduction. En cas de différence avec l'[original anglais](../../community-benchmarks.md), c'est l'original qui fait foi.

---

# 🌍 Benchmarks de la communauté

Mesures de la communauté et exécutions de référence du mainteneur. Chaque résultat indépendant vient de [`scripts/benchmark.py`](../../../scripts/benchmark.py) et d'une [issue de benchmark](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) avec le JSON complet en pièce jointe. Exécutions choisies du mainteneur : [model-benchmarks.md](model-benchmarks.md).

[Résultats](#results) · [Graphique RTX 5080](#rtx-5080-4b-9b) · [Tableau GPU](#gpu-results) · [CPU et codec](#cpu-results) · [Envois](#submissions) · [Lancer](#run-it) · [Options](#options) · [Méthodologie](#what-is-measured)

> [!TIP]
> **Mesurez votre machine :** lancez `python3 scripts/benchmark.py` (une commande, GPU ou CPU seul) et envoyez le résultat par le lien qu'il affiche ; voir [Lancer](#run-it).

---

<a id="results"></a>

# 📊 Résultats

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Benchmarks de la communauté sur RTX 5080 16 GB : VRAM totale et vitesse de décodage, BF16 contre AmaFloat --hz, pour Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B et Qwen3.5-9B" width="900">
</picture>

- **Modèles 4B–7B en VRAM (RTX 5080 16 GB) :** `--hz` accélère le décodage de **+16.8% à +27.2%** (`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) tout en économisant **2.0–3.7 GiB** de VRAM.
- **Modèles 8B–9B sur cartes de 16 GB :** les poids BF16 + le cache KV débordent dans la RAM de l'hôte sous Windows WDDM (`2.6–5.3 tok/s`) ; `--hz` garde tout en VRAM et donne **70.6–79.4 tok/s** (de **×15.0 à ×27.1** plus rapide).
- **Modèle de 19 GB dans 16 GB :** `SenseNova-Loop-9B` en BF16 ne se charge pas (mémoire insuffisante) ; `--hz` le fait tourner à **41.4 tok/s** ([#11](#11-nvidia-geforce-rtx-5080)).
- **Tout petits modèles 0.6B et CPU :** sur `Qwen3-0.6B`, le coût fixe du noyau et de Huffman domine sur les GPU rapides ou pauvres en ALU (`+15.9%` sur la RTX 3050 de référence, `+2.0%` sur RTX 4080 Laptop, `−8.3%` sur RTX 5080, `−34.8%` sur RTX 2050). En GEMV sur CPU, AmaFloat échange de la vitesse (`−79% to −84%`) contre `~31%` d'économie de RAM. Chaque exécution a vérifié une compression `.amaf` identique au bit près (`66.9–67.7%` de la taille BF16).

<a id="gpu-results"></a>

## 💻 Décodage sur GPU (BF16 contre `--hz`)

Ne comparez les lignes qu'au sein d'un même modèle et d'un même GPU. `×N` marque les exécutions où BF16 déborde dans la RAM de l'hôte sous Windows WDDM alors que `--hz` reste en VRAM ; `OOM` marque celles où BF16 ne se charge pas du tout.

| GPU | Modèle | BF16 tok/s | `--hz` tok/s | Gain | VRAM Δ | Logits | Exécution |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | identiques | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | identiques | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | identiques | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(déborde)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(déborde)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(déborde)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | identiques | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | identiques | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 GEMV sur CPU et 🗜️ codec

Les 11 envois ont tous passé la vérification `.amaf` identique au bit près (`66.85–67.68%` de la taille BF16 ; voir chaque envoi pour les vitesses du codec par modèle). Notez qu'`amafloat bench` compare à un noyau GEMV BF16 vectorisé AVX2+FMA / NEON (limité par la mémoire), tandis que `mistral.rs --cpu` de bout en bout égale la vitesse de décodage BF16 tout en réduisant la RAM en régime établi de ~46% ([README](README.md#cpu-benchmarks)).

| CPU | Modèle | BF16 | AmaFloat | Δ | Codec (compr. / vérif.) | Exécution |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770 (8T, sans AVX2) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |

---

<a id="submissions"></a>

## 📋 Envois par machine

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**Contributeur :** @watchowski · **GPU :** NVIDIA GeForce RTX 5080 (`16303 MiB`, `sm_120`, pilote `621.47`, CUDA `13.5`, `360.00 W`) · **CPU :** AMD Ryzen 7 5700X3D 8-Core Processor (`16` threads) · **RAM / OS :** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**Envoyé par :** @watchowski dans [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Date :** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modèle :** Qwen3-0.6B

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (GPU entier) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (GPU entier) | 840.4 MiB | 2.24 s | identiques |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

Le suffixe `-dirty` est la correction de portabilité Windows de `loader.rs` documentée dans [#13](https://github.com/AmaLS367/AmaFloat/issues/13) et fusionnée dans [#14](https://github.com/AmaLS367/AmaFloat/pull/14).

#### 🧮 CPU : passe GEMV

Qwen3-0.6B, 596 M de paramètres, poids 1137 → 785 MiB, 16 threads, médiane de 10 passes.

| Variante | Passe, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | oui |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**Envoyé par :** @watchowski dans [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Date :** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modèle :** Qwen3.5-9B

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (GPU entier) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (GPU entier) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, même argmax |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

La même correction `-dirty` de `loader.rs` que [#12](https://github.com/AmaLS367/AmaFloat/issues/12) ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). Les poids GEMV BF16 (`17076.0 MiB`) dépassent les `16303 MiB` de VRAM du GPU et débordent dans la RAM système sous Windows WDDM, tandis que `--hz` (`11750.0 MiB`) reste en VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | oui |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**Envoyé par :** @watchowski dans [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Date :** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modèle :** gemma-4-E4B-it

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (GPU entier) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (GPU entier) | 6102.0 MiB | 20.18 s | identiques |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` est le commit de la PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (fusionnée dans `master` sous `4c0726c`). Dans le JSON envoyé, `tok_s` agrège 2 tours terminés (`runs: 2`).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | oui |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**Envoyé par :** @watchowski dans [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **Date :** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modèle :** Qwen3-4B-Instruct-2507

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Prefill | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (GPU entier) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (GPU entier) | 5404.8 MiB | 10.07 s | 175.8 tok/s | identiques |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` est le commit de la PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (fusionnée dans `master` sous `4c0726c`). Les deux variantes tiennent dans 16 GB de VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | oui |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**Envoyé par :** @watchowski dans [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **Date :** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modèle :** Mistral-7B-Instruct-v0.2

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Prefill | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (GPU entier) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (GPU entier) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, même argmax |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` est le commit de la PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (fusionnée dans `master` sous `4c0726c`). Les deux variantes tiennent dans 16 GB de VRAM (BF16 frôle le plafond de 16303 MiB avec 16043 MiB).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | oui |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**Envoyé par :** @watchowski dans [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **Date :** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modèle :** Qwen3-8B

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Prefill | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (GPU entier) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (GPU entier) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, même argmax |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` est le commit de la PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (fusionnée dans `master` sous `4c0726c`). Les poids GEMV BF16 (`15622.0 MiB`) plus le cache KV et les tampons d'exécution dépassent les `16303 MiB` de VRAM et débordent dans la RAM de l'hôte sous Windows WDDM, tandis que `--hz` (`10910.3 MiB` de poids, `13625 MiB` au total) reste en VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | oui |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**Envoyé par :** @watchowski dans [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **Date :** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modèle :** Llama-3.1-8B-Instruct

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Prefill | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (GPU entier) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (GPU entier) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, même argmax |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` est le commit de la PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (fusionnée dans `master` sous `4c0726c`). Les poids GEMV BF16 (`15316.0 MiB`) plus le cache KV et les tampons d'exécution débordent dans la RAM de l'hôte sous Windows WDDM, tandis que `--hz` (`10569.0 MiB` de poids, `13333 MiB` au total) reste en VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | oui |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 à court de mémoire, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**Envoyé par :** @watchowski dans [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **Date :** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **Modèle :** SenseNova-Loop-9B

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Prefill | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **échec** : mémoire insuffisante (ne tient pas) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (GPU entier) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | oui |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**Contributeur :** @compwiz21 · **GPU :** NVIDIA GeForce RTX 4080 Laptop GPU (`12282 MiB`, `sm_89`, pilote `596.36`, CUDA `13.2` du pilote / `12.6` du toolkit, limite de puissance d'origine du portable) · **CPU :** Intel Core Ultra 9 185H (`22` CPU logiques) · **RAM / OS :** `31.4 GiB`, Windows 11 (natif)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**Envoyé par :** @compwiz21 dans [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **Date :** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **Modèle :** Qwen3-0.6B

#### 💻 GPU : décodage, BF16 contre `--hz`

400 tokens × 3 tours entrelacés.

| Variante | Décodage, tok/s | VRAM | Poids GEMV | Chargement | Prefill | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (GPU entier) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (GPU entier) | 831.4 MiB | 17.71 s | 61.8 tok/s | identiques |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

Notes de l'[envoi](https://github.com/AmaLS367/AmaFloat/issues/21) : compilation native Windows (MSVC + CUDA 12.6, `--no-build`) ; pas de `--cool-to`, donc la variation thermique du portable se voit entre les tours `--hz` (`244.9–287.1 tok/s`) ; le prefill `--hz` a été ~3.5× plus lent (`61.8` contre `214.0 tok/s`) et le chargement ~1.8× plus long (`17.71` contre `9.75 s`). La machine n'était pas forcément au repos pendant l'exécution (l'ordonnancement d'un CPU hybride à 22 threads peut aussi toucher le débit GEMV sur CPU ci-dessous).

#### 🧮 CPU : passe GEMV

Qwen3-0.6B, 596 M de paramètres, poids 1136.8 → 785.6 MiB, 22 threads, médiane de 10 passes, sans perte (écart rel. max `7.8e-4`).

| Variante | Passe, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | oui |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**Contributeur :** @wizardpro417-design · **GPU :** NVIDIA GeForce RTX 2050 (`4096 MiB`, `sm_86`, pilote `617.14`, CUDA `13.4`) · **CPU :** Intel Core i7-12650H (`16` threads) · **RAM / OS :** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), +320 MiB de VRAM libre · <code>5114e0b010cf-dirty</code> · #4</summary>

**Envoyé par :** @wizardpro417-design dans [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Date :** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Modèle :** Qwen3-0.6B

#### 💻 GPU : décodage, BF16 contre `--hz`

Le décodage a été mesuré sur 3 tours entrelacés de 400 tokens. La VRAM libre et le temps de chargement viennent d'un contrôle séparé avec `amafloat-run.exe --ctx 4096`, qui a aussi confirmé une sortie identique au bit près.

| Variante | Décodage, tok/s | VRAM libre | Poids GEMV | Temps de chargement | Logits par rapport à BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | référence |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | identiques |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

Les [notes de l'envoi](https://github.com/AmaLS367/AmaFloat/issues/4) expliquent le suffixe `-dirty` : pour la compatibilité Windows, le contributeur a remplacé dans `loader.rs` le `read_exact_at`, propre à Unix, par des opérations portables de positionnement et de lecture.

#### 🧮 CPU : passe GEMV

Qwen3-0.6B, 596 M de paramètres, poids 1137 → 785 MiB, 16 threads, médiane de 10 passes.

| Variante | Passe, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | oui |

</details>

---

### 🧮 CPU seul · Intel Core i7-3770 (*ref*)

**Contributeur :** mainteneur (*ref*, pas une machine de développement) · **CPU :** Intel Core i7-3770 (`8` threads, sans AVX2) · **RAM / OS :** `16 GB`, Linux · **GPU :** aucun

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**Envoyé par :** mainteneur (*ref*, pas une machine de développement) · **AmaFloat :** `878f45b` · **Modèle :** Qwen3-0.6B

#### 🧮 CPU : passe GEMV

Qwen3-0.6B, 596 M de paramètres, poids 1137 → 785 MiB.

| Variante | Passe, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Rapport | Compression | Vérification (décodage) | Identique au bit près |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | oui |

</details>

---

# 📖 Fonctionnement

<a id="run-it"></a>

## 🏃 Lancer

Prérequis : Python 3.8+ (bibliothèque standard seulement), Rust (stable, `rustup update stable`), git. Pour la suite GPU, aussi le toolkit CUDA (pilote au moins aussi récent que le toolkit ; voir [Compiler depuis les sources](cli.md#source-builds) et les [instructions de compilation CUDA](serving.md#2-build)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

Cela télécharge [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (1.75 GB) dans `models/`, compile les exécutables, lance chaque suite que la machine prend en charge (5–10 min sur un portable, surtout de la compilation) et affiche :

- un bloc de résumé et un lien qui ouvre le formulaire d'issue déjà rempli ;
- `bench-results/<model>-<device>-<time>.json` : tout ce qui est mesuré, plus CPU / GPU / OS / pilote / commit. Ni noms de machine, ni noms d'utilisateur, ni chemins.

<a id="options"></a>

## 🎛️ Options

| Option | Ce qu'il fait |
| :--- | :--- |
| `--model DIR` | Utiliser un dossier de modèle local ou plusieurs séparés par des virgules (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Télécharger un autre modèle Hugging Face ou plusieurs dépôts séparés par des virgules (`HF_TOKEN` pour les dépôts restreints, `HF_ENDPOINT` pour un miroir). |
| `--group NAME` | Lancer un groupe de modèles : `auto` (choisit un niveau selon la VRAM du GPU et la RAM), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit`, ou des clés/dépôts du catalogue séparés par des virgules. |
| `--list-groups` | Afficher le matériel détecté, le groupe choisi automatiquement, les paramètres ajustés et les modèles du catalogue, sans rien lancer. |
| `--dry-run` | Afficher les modèles et paramètres prévus sans télécharger, compiler ni lancer. |
| `--suite codec,cpu,gpu,vulkan` | Ne lancer que ces suites (par défaut : `codec` + `cpu`, plus `gpu` quand `nvidia-smi` voit un GPU, sinon `vulkan` quand un pilote Vulkan est présent). |
| `--vk-device N` | Vulkan : index du périphérique (comme `gpu-bench list` ; par défaut : premier GPU dédié). |
| `--kvz` | GPU / Vulkan : passer `--kvz` (cache KV compressé sans perte). |
| `--cool-to 55` | GPU : attendre que le GPU refroidisse à 55 °C avant chaque exécution. Recommandé sur portable. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU : calculer aussi la perplexité avec les deux variantes : `wikitext2` télécharge le test WikiText-2 (`wiki.test.raw`, SHA-256 contrôlé) ; ou donnez un fichier texte. |
| `--tokens 400 --rounds 3` | GPU : tokens décodés par exécution, tours entrelacés par variante (réduits automatiquement à `128` × `2` sur les iGPU lents si non définis). |
| `--ctx N` | GPU : longueur du cache KV (4096 par défaut dans le moteur, réduite automatiquement à 2048 quand la marge de VRAM est mince). |
| `--threads N`, `--cpu-iters 10` | CPU : threads de travail (tous par défaut), passes chronométrées. |
| `--no-build` | Réutiliser les exécutables déjà présents dans `target/release`. |

Les résultats ne sont comparables que sur le même modèle ; lancez donc d'abord le modèle par défaut. D'autres modèles sont bienvenus en plus. Architectures prises en charge : Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3, Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini (suite GPU) ; les suites codec et CPU acceptent tout checkpoint `.safetensors` BF16.

<a id="what-is-measured"></a>

## 📏 Ce qui est mesuré

| Suite | Exécutable | Mesure |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | Taille `.safetensors` → `.amaf`, vitesse de compression, et contrôle octet pour octet que le `.amaf` se décode en fichier d'origine. |
| 🧮 **cpu** | `amafloat bench` | Un GEMV avec tous les poids linéaires du modèle (le trafic de poids d'un token décodé), BF16 ordinaire contre la disposition AmaFloat qu'utilise `mistral.rs --cpu --isq amaf`. Médiane de 10 passes, les deux variantes entrelacées ; la disposition AmaFloat est d'abord redécodée et contrôlée au bit près. La référence BF16 est un noyau vectorisé simple (AVX2+FMA / NEON), donc elle tourne près de la bande passante mémoire. |
| 💻 **gpu** | `amafloat-run` | Décodage glouton en lot de 1 avec le mégakernel CUDA : `.safetensors` d'origine en BF16 contre le `.amaf` avec `--hz` (les poids restent codés en Huffman en VRAM). 400 tokens (`--ignore-eos`), 3 tours entrelacés, moyenne (min–max). VRAM telle que `nvidia-smi` la rapporte pour le processus. Les logits de dernière position de l'exécution `--hz` sont comparés à ceux de l'exécution BF16 : `identical` veut dire au bit près. |

<a id="how-results-are-added"></a>

## 📜 Comment les résultats sont ajoutés

- Un envoi = une issue = une entrée sous [Envois](#submissions), plus une ligne dans le tableau [GPU](#gpu-results) ou [CPU](#cpu-results). L'entrée renvoie à l'issue.
- Les deux sont générées à partir du JSON joint à l'issue, donc les chiffres ne sont pas modifiés à la main :

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  Il affiche la ligne de synthèse et la section ; collez-les dans le tableau et le groupe de la machine.
- Les exécutions depuis un checkout modifié (commit `-dirty`) ne sont ajoutées que si la modification est expliquée dans l'issue.
- Un résultat en désaccord avec les autres n'est pas écarté : nous demandons une nouvelle exécution et ajoutons une note.
- Les envois marqués *ref* ont été lancés par le mainteneur sur une machine qui ne sert pas au développement.

---

⬅️ [Benchmarks des modèles](model-benchmarks.md) · [🌐 Toutes les langues](../README.md)
