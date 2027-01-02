🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · [简体中文](../zh-CN/community-benchmarks.md) · [日本語](../ja/community-benchmarks.md) · [한국어](../ko/community-benchmarks.md) · [Español](../es/community-benchmarks.md) · **Português (Brasil)** · [Français](../fr/community-benchmarks.md) · [Deutsch](../de/community-benchmarks.md) · [Italiano](../it/community-benchmarks.md) · [Türkçe](../tr/community-benchmarks.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · **Benchmarks da comunidade**

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../community-benchmarks.md), vale o original.

---

# 🌍 Benchmarks da comunidade

Medições da comunidade e execuções de referência do mantenedor. Exceto os [relatos do ComfyUI](#comfyui-results), Cada resultado independente vem do [`scripts/benchmark.py`](../../../scripts/benchmark.py) e de uma [issue de benchmark](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) com o JSON completo anexado. Execuções selecionadas do mantenedor: [model-benchmarks.md](model-benchmarks.md).

[Resultados](#results) · [Gráfico da RTX 5080](#rtx-5080-4b-9b) · [Tabela de GPUs](#gpu-results) · [CPU e codec](#cpu-results) · [ComfyUI](#comfyui-results) · [Envios](#submissions) · [Rodar](#run-it) · [Opções](#options) · [Metodologia](#what-is-measured)

> [!TIP]
> **Meça sua máquina:** rode `python3 scripts/benchmark.py` (um comando, GPU ou só CPU) e envie pelo link que ele imprime; veja [Rodar](#run-it).

---

<a id="results"></a>

# 📊 Resultados

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Benchmarks da comunidade na RTX 5080 16 GB: VRAM total e velocidade de decodificação, BF16 vs AmaFloat --hz, para Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B e Qwen3.5-9B" width="900">
</picture>

- **Modelos de 4B–7B na VRAM (RTX 5080 16 GB):** o `--hz` acelera a decodificação de **+16.8% a +27.2%** (`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) e economiza **2.0–3.7 GiB** de VRAM.
- **Modelos de 8B–9B em placas de 16 GB:** os pesos BF16 + o cache KV transbordam para a RAM do host no Windows WDDM (`2.6–5.3 tok/s`); o `--hz` mantém tudo na VRAM e dá **70.6–79.4 tok/s** (de **×15.0 a ×27.1** mais rápido).
- **Modelo de 19 GB em 16 GB:** o `SenseNova-Loop-9B` em BF16 não carrega (memória insuficiente); o `--hz` o roda a **41.4 tok/s** ([#11](#11-nvidia-geforce-rtx-5080)).
- **Modelos minúsculos de 0.6B e CPUs:** no `Qwen3-0.6B`, o custo fixo do kernel e do Huffman domina em GPUs rápidas ou com pouca ALU (`+15.9%` na RTX 3050 de referência, `+2.0%` na RTX 4080 Laptop, `−8.3%` na RTX 5080, `−34.8%` na RTX 2050). Em GEMV na CPU, o AmaFloat troca velocidade (`−69% to −84%`) por `~31%` de economia de RAM. Todas as execuções verificaram a compressão `.amaf` idêntica bit a bit (`66.9–67.7%` do tamanho BF16; `53.6%` onde um `lm_head` duplicado é guardado uma só vez).
- **Vulkan numa RX 9070 de 16 GB:** `--hz` é um pouco mais rápido que BF16 no `Qwen3-4B` (+4.8%) e no `Qwen3-8B` (+6.0%) com 2.1–4.4 GiB a menos de VRAM, e 13.5% mais lento no minúsculo `Qwen3.5-0.8B`.
- **Apple M3 Max, a primeira execução do motor Metal em hardware real:** BF16 e `--hz` dão logits idênticos. `--hz` reduz a memória dos pesos em 28–30%, mas decodifica a 35–42% da velocidade do BF16: os kernels Metal ainda não foram ajustados.

<a id="gpu-results"></a>

## 💻 Decodificação na GPU (BF16 vs `--hz`)

Compare linhas só dentro do mesmo modelo e da mesma GPU. `×N` marca execuções em que o BF16 transborda para a RAM do host no Windows WDDM enquanto o `--hz` fica dentro da VRAM; `OOM` marca execuções em que o BF16 nem carrega.

| GPU | Modelo | BF16 tok/s | `--hz` tok/s | Ganho | VRAM Δ | Logits | Execução |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | idênticos | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | idênticos | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | idênticos | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(transborda)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(transborda)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(transborda)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | idênticos | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | idênticos | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | idênticos | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | idênticos | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(pesos)* | idênticos | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(pesos)* | idênticos | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | idênticos | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 GEMV na CPU e 🗜️ codec

Todos os 14 envios passaram na verificação `.amaf` idêntica bit a bit (`66.85–67.68%` do tamanho BF16, `53.57%` no Qwen3-0.6B, pois seu `lm_head` duplicado é guardado uma só vez; veja em cada envio as velocidades do codec por modelo). Note que o `amafloat bench` compara com um kernel GEMV BF16 vetorizado AVX2+FMA / NEON (limitado pela memória), enquanto o `mistral.rs --cpu` de ponta a ponta iguala a velocidade de decodificação do BF16 e corta a RAM em regime estável em ~46% ([README](README.md#cpu-benchmarks)).

| CPU | Modelo | BF16 | AmaFloat | Δ | Codec (compr. / verif.) | Execução |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770 (8T, sem AVX2) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 Imagens no ComfyUI

Relatados por usuários em suas próprias publicações, não medidos com `scripts/benchmark.py`.

| GPU | Modelo | Arquivo | Pico de VRAM estimado ¹ | Tempo por imagem | Imagem | Relato |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | idêntica, pixel a pixel | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ Estimativa do autor a partir do `/system_stats` do ComfyUI, lido a cada 0.2 s. 880×1184, 25 passos, cfg 2.5, er_sde, mesma semente, duas execuções cada com o modelo descarregado.</sub>

- 🎯 **Sem perdas sobre INT8:** os 756 tensores foram verificados e o arquivo descompactado tem o SHA-256 do original. Uma segunda
  pessoa confirmou o tamanho do arquivo e os pixels idênticos.
- 💾 **Nem toda a diferença de VRAM é compressão.** Os pesos encolhem cerca de 730 MiB. O resto provavelmente vem do descarregamento de
  modelos ociosos, como o codificador de texto, para o sampler; isso não foi medido separadamente.

---

<a id="submissions"></a>

## 📋 Envios por máquina

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**Colaborador:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080 (`16303 MiB`, `sm_120`, driver `621.47`, CUDA `13.5`, `360.00 W`) · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor (`16` threads) · **RAM / SO:** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**Enviado por:** @watchowski em [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Data:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modelo:** Qwen3-0.6B

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (GPU inteira) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (GPU inteira) | 840.4 MiB | 2.24 s | idênticos |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

O sufixo `-dirty` é a correção de portabilidade do `loader.rs` para Windows documentada em [#13](https://github.com/AmaLS367/AmaFloat/issues/13) e integrada em [#14](https://github.com/AmaLS367/AmaFloat/pull/14).

#### 🧮 CPU: passagem GEMV

Qwen3-0.6B, 596 M de parâmetros, pesos 1137 → 785 MiB, 16 threads, mediana de 10 passagens.

| Variante | Passagem, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | sim |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**Enviado por:** @watchowski em [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Data:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modelo:** Qwen3.5-9B

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (GPU inteira) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (GPU inteira) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, mesmo argmax |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

A mesma correção `-dirty` do `loader.rs` de [#12](https://github.com/AmaLS367/AmaFloat/issues/12) ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). Os pesos GEMV BF16 (`17076.0 MiB`) passam dos `16303 MiB` de VRAM da GPU e transbordam para a RAM do sistema no Windows WDDM, enquanto o `--hz` (`11750.0 MiB`) fica dentro da VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | sim |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**Enviado por:** @watchowski em [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** gemma-4-E4B-it

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (GPU inteira) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (GPU inteira) | 6102.0 MiB | 20.18 s | idênticos |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` é o commit do PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado ao `master` como `4c0726c`). No JSON enviado, `tok_s` agrega 2 rodadas concluídas (`runs: 2`).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | sim |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**Enviado por:** @watchowski em [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** Qwen3-4B-Instruct-2507

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (GPU inteira) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (GPU inteira) | 5404.8 MiB | 10.07 s | 175.8 tok/s | idênticos |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` é o commit do PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado ao `master` como `4c0726c`). As duas variantes cabem em 16 GB de VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | sim |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**Enviado por:** @watchowski em [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** Mistral-7B-Instruct-v0.2

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (GPU inteira) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (GPU inteira) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, mesmo argmax |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` é o commit do PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado ao `master` como `4c0726c`). As duas variantes cabem em 16 GB de VRAM (o BF16 fica perto do teto de 16303 MiB, com 16043 MiB).

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | sim |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**Enviado por:** @watchowski em [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** Qwen3-8B

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (GPU inteira) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (GPU inteira) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, mesmo argmax |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` é o commit do PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado ao `master` como `4c0726c`). Os pesos GEMV BF16 (`15622.0 MiB`) mais o cache KV e os buffers de execução passam dos `16303 MiB` de VRAM e transbordam para a RAM do host no Windows WDDM, enquanto o `--hz` (`10910.3 MiB` de pesos, `13625 MiB` no total) fica dentro da VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | sim |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**Enviado por:** @watchowski em [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **Data:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** Llama-3.1-8B-Instruct

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (GPU inteira) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (GPU inteira) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, mesmo argmax |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` é o commit do PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado ao `master` como `4c0726c`). Os pesos GEMV BF16 (`15316.0 MiB`) mais o cache KV e os buffers de execução transbordam para a RAM do host no Windows WDDM, enquanto o `--hz` (`10569.0 MiB` de pesos, `13333 MiB` no total) fica dentro da VRAM.

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | sim |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 sem memória suficiente, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**Enviado por:** @watchowski em [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **Data:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **Modelo:** SenseNova-Loop-9B

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **falhou**: memória insuficiente (não cabe) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (GPU inteira) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | sim |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**Colaborador:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU (`12282 MiB`, `sm_89`, driver `596.36`, CUDA `13.2` do driver / `12.6` do toolkit, limite de potência de fábrica do notebook) · **CPU:** Intel Core Ultra 9 185H (`22` CPUs lógicas) · **RAM / SO:** `31.4 GiB`, Windows 11 (nativo)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**Enviado por:** @compwiz21 em [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **Data:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **Modelo:** Qwen3-0.6B

#### 💻 GPU: decodificação, BF16 vs `--hz`

400 tokens × 3 rodadas intercaladas.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carregamento | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (GPU inteira) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (GPU inteira) | 831.4 MiB | 17.71 s | 61.8 tok/s | idênticos |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

Notas do [envio](https://github.com/AmaLS367/AmaFloat/issues/21): build nativo no Windows (MSVC + CUDA 12.6, `--no-build`); sem `--cool-to`, então a variação térmica do notebook aparece entre as rodadas `--hz` (`244.9–287.1 tok/s`); o prefill com `--hz` foi ~3.5× mais lento (`61.8` vs `214.0 tok/s`) e o carregamento ~1.8× mais longo (`17.71` vs `9.75 s`). Não havia garantia de que a máquina estivesse ociosa durante a execução (o escalonamento de uma CPU híbrida de 22 threads também pode afetar o desempenho GEMV na CPU abaixo).

#### 🧮 CPU: passagem GEMV

Qwen3-0.6B, 596 M de parâmetros, pesos 1136.8 → 785.6 MiB, 22 threads, mediana de 10 passagens, sem perdas (dif. rel. máx. `7.8e-4`).

| Variante | Passagem, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | sim |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**Colaborador:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050 (`4096 MiB`, `sm_86`, driver `617.14`, CUDA `13.4`) · **CPU:** Intel Core i7-12650H (`16` threads) · **RAM / SO:** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), +320 MiB de VRAM livre · <code>5114e0b010cf-dirty</code> · #4</summary>

**Enviado por:** @wizardpro417-design em [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Data:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Modelo:** Qwen3-0.6B

#### 💻 GPU: decodificação, BF16 vs `--hz`

A decodificação foi medida em 3 rodadas intercaladas de 400 tokens. A VRAM livre e o tempo de carregamento vêm de uma verificação separada com `amafloat-run.exe --ctx 4096`, que também confirmou saída idêntica bit a bit.

| Variante | Decodificação, tok/s | VRAM livre | Pesos GEMV | Tempo de carregamento | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | base |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | idênticos |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

As [notas do envio](https://github.com/AmaLS367/AmaFloat/issues/4) explicam o sufixo `-dirty`: por compatibilidade com o Windows, o colaborador trocou no `loader.rs` o `read_exact_at`, exclusivo do Unix, por operações portáveis de posicionamento e leitura.

#### 🧮 CPU: passagem GEMV

Qwen3-0.6B, 596 M de parâmetros, pesos 1137 → 785 MiB, 16 threads, mediana de 10 passagens.

| Variante | Passagem, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | sim |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**Colaborador:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**Enviado por:** @juanda-097 em [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **Data:** 2026-12-30 (`benchmark.py`), 2026-12-29 (4B e 8B)

#### 💻 GPU: Qwen3.5-0.8B com `benchmark.py --suite vulkan,codec`

400 tokens × 3 rodadas intercaladas, AmaFloat `29681d087419`.

| Variante | Decodificação, tok/s | VRAM | Pesos GEMV | Carga | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | idênticos |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU: Qwen3-4B-Instruct-2507 e Qwen3-8B com `amafloat-run`

PyPI 0.3.0, um prompt de 400 tokens e 255 tokens decodificados, `--ctx 4096`, média de 3 execuções novas em ordem alternada.

| Modelo | Variante | Decodificação, tok/s | VRAM | Carga | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

O Qwen3-8B em BF16 não deixa VRAM para o prefill em lote e lê o prompt token por token, o que arredonda de outra forma (máx. \|diff\| 0.4062). Com `AMAF_VK_PREFILL=0` nos dois, os logits são idênticos.

#### 💻 GPU: Nova medição de 2027-01-01

`benchmark.py --suite vulkan` (`--suite vulkan,codec` para o Qwen3.5-0.8B) em `24e9e5f178fb` (v0.4.0), 400 tokens. Os logits do Gemma e do Llama são idênticos aos do BF16. A decodificação do Qwen3.5-0.8B com `--hz` foi de 215.0 para 236.0 tok/s; o BF16 não mudou.

| Modelo | BF16 tok/s | `--hz` tok/s | Aceleração | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Razão | Comprimir | Verificar (decodificar) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | sim |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**Colaborador:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores (integrada, Metal 4) · **CPU:** Apple M3 Max (`16` threads) · **RAM / OS:** `128 GiB` unificada, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB de pesos · <code>a9bfac396195</code> · #49</summary>

**Enviado por:** @MarchLiu em [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **Data:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Modelo:** Qwen3-0.6B

#### 💻 GPU: decodificação, BF16 vs `--hz` (`--backend metal`)

128 tokens, mediana de 3 execuções após um aquecimento, `--ctx 8192`. Medido com `amafloat-run`: o `benchmark.py` ainda não tem suíte para Metal.

| Variante | Decodificação, tok/s | Pesos GEMV | Pico de memória | Prefill (23 tok) | Prefill (361 tok) | Logits vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | idênticos |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

O envio também compara com o llama.cpp nos mesmos pesos em BF16: decodificação a 179.4 tok/s e o mesmo texto.

#### 🧮 CPU: passada GEMV

Qwen3-0.6B, 596 M parâmetros, pesos 1136.8 → 785.3 MiB, 16 threads, mediana de 10 passadas.

| Variante | Passada, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Razão | Comprimir | Verificar (decodificar) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | sim |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB de pesos · <code>a9bfac396195</code> · #50</summary>

**Enviado por:** @MarchLiu em [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **Data:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Modelo:** Qwen3-8B

#### 💻 GPU: decodificação, BF16 vs `--hz` (`--backend metal`)

128 tokens, mediana de 3 execuções após um aquecimento, `--ctx 8192`. Medido com `amafloat-run`: o `benchmark.py` ainda não tem suíte para Metal.

| Variante | Decodificação, tok/s | Pesos GEMV | Pico de memória | Prefill (23 tok) | Prefill (361 tok) | Logits vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | idênticos |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

O envio também compara com o llama.cpp nos mesmos pesos em BF16: decodificação a 21.3 tok/s e o mesmo texto.

#### 🧮 CPU: passada GEMV

Qwen3-8B, 7568 M parâmetros, pesos 14435.0 → 9927.4 MiB, 16 threads, mediana de 10 passadas.

| Variante | Passada, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Razão | Comprimir | Verificar (decodificar) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | sim |

</details>

---

### 🧮 Só CPU · Intel Core i7-3770 (*ref*)

**Colaborador:** mantenedor (*ref*, não é uma máquina de desenvolvimento) · **CPU:** Intel Core i7-3770 (`8` threads, sem AVX2) · **RAM / SO:** `16 GB`, Linux · **GPU:** nenhuma

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**Enviado por:** mantenedor (*ref*, não é uma máquina de desenvolvimento) · **AmaFloat:** `878f45b` · **Modelo:** Qwen3-0.6B

#### 🧮 CPU: passagem GEMV

Qwen3-0.6B, 596 M de parâmetros, pesos 1137 → 785 MiB.

| Variante | Passagem, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ Codec

| `.safetensors` → `.amaf` | Proporção | Compressão | Verificação (decodificação) | Idêntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | sim |

</details>

---

# 📖 Como funciona

<a id="run-it"></a>

## 🏃 Rodar

Requisitos: Python 3.8+ (só biblioteca padrão), Rust (estável, `rustup update stable`), git. Para a suíte de GPU, também o toolkit CUDA (com driver pelo menos tão novo quanto o toolkit; veja [Compilar a partir do código](cli.md#source-builds) e as [instruções de build com CUDA](serving.md#2-build)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

Isso baixa o [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (1.75 GB) em `models/`, compila os executáveis, roda todas as suítes que a máquina suporta (5–10 min em um notebook, a maior parte compilando) e imprime:

- um bloco de resumo e um link que abre o formulário da issue já preenchido;
- `bench-results/<model>-<device>-<time>.json`: tudo o que foi medido, mais CPU / GPU / SO / driver / commit. Sem nomes de máquina, nomes de usuário ou caminhos.

<a id="options"></a>

## 🎛️ Opções

| Opção | O que faz |
| :--- | :--- |
| `--model DIR` | Usar um diretório de modelo local ou vários separados por vírgulas (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Baixar outro modelo do Hugging Face ou vários repositórios separados por vírgulas (`HF_TOKEN` para repositórios restritos, `HF_ENDPOINT` para um espelho). |
| `--group NAME` | Rodar um grupo de modelos: `auto` (escolhe um nível conforme a VRAM da GPU e a RAM), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit`, ou chaves/repositórios do catálogo separados por vírgulas. |
| `--list-groups` | Imprimir o hardware detectado, o grupo escolhido automaticamente, os parâmetros ajustados e os modelos do catálogo, sem rodar. |
| `--dry-run` | Imprimir os modelos e parâmetros planejados sem baixar, compilar ou rodar. |
| `--suite codec,cpu,gpu,vulkan` | Rodar só estas suítes (padrão: `codec` + `cpu`, mais `gpu` quando o `nvidia-smi` vê uma GPU, senão `vulkan` quando há um driver Vulkan). |
| `--vk-device N` | Vulkan: índice do dispositivo (como no `gpu-bench list`; padrão: a primeira GPU dedicada). |
| `--kvz` | GPU / Vulkan: passar `--kvz` (cache KV comprimido sem perdas). |
| `--cool-to 55` | GPU: esperar a GPU esfriar até 55 °C antes de cada execução. Recomendado em notebooks. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU: calcular também a perplexidade com as duas variantes: `wikitext2` baixa o teste do WikiText-2 (`wiki.test.raw`, com SHA-256 conferido); ou informe um arquivo de texto. |
| `--tokens 400 --rounds 3` | GPU: tokens decodificados por execução, rodadas intercaladas por variante (se não definidos, reduzidos automaticamente para `128` × `2` em iGPUs lentas). |
| `--ctx N` | GPU: tamanho do cache KV (4096 por padrão no motor, reduzido automaticamente para 2048 quando a folga de VRAM é pequena). |
| `--threads N`, `--cpu-iters 10` | CPU: threads de trabalho (padrão: todas), passagens cronometradas. |
| `--no-build` | Reutilizar os executáveis que já estão em `target/release`. |

Os resultados só são comparáveis no mesmo modelo, então rode primeiro o modelo padrão; outros modelos são bem-vindos como execuções extras. Arquiteturas compatíveis: Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3, Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini (suíte de GPU); as suítes de codec e CPU aceitam qualquer checkpoint `.safetensors` BF16.

<a id="what-is-measured"></a>

## 📏 O que é medido

| Suíte | Executável | Medição |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | Tamanho `.safetensors` → `.amaf`, velocidade de compressão e uma conferência byte a byte de que o `.amaf` é decodificado de volta ao arquivo original. |
| 🧮 **cpu** | `amafloat bench` | Um GEMV com todos os pesos lineares do modelo (o tráfego de pesos de um token decodificado), BF16 comum vs o layout do AmaFloat usado por `mistral.rs --cpu --isq amaf`. Mediana de 10 passagens, com as duas variantes intercaladas; o layout do AmaFloat é antes decodificado de volta e conferido bit a bit. A base BF16 é um kernel vetorizado simples (AVX2+FMA / NEON), então roda perto da banda de memória. |
| 💻 **gpu** | `amafloat-run` | Decodificação gulosa com lote 1 no megakernel CUDA: `.safetensors` original em BF16 vs o `.amaf` com `--hz` (os pesos continuam codificados com Huffman na VRAM). 400 tokens (`--ignore-eos`), 3 rodadas intercaladas, média (mín.–máx.). VRAM conforme o `nvidia-smi` informa para o processo. Os logits da última posição da execução `--hz` são comparados com os da execução BF16: `identical` significa bit a bit. |

<a id="how-results-are-added"></a>

## 📜 Como os resultados são adicionados

- Um envio = uma issue = uma entrada em [Envios](#submissions), mais uma linha na tabela de [GPU](#gpu-results) ou de [CPU](#cpu-results). A entrada traz o link da issue.
- As duas são geradas a partir do JSON anexado à issue, então os números não são editados à mão:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  Ele imprime a linha de resumo e a seção; cole-as na tabela e no grupo da máquina.
- Execuções a partir de um checkout modificado (commit `-dirty`) só entram quando a mudança é explicada na issue.
- Um resultado que discorda dos outros não é descartado: pedimos uma nova execução e adicionamos uma nota.
- Os envios marcados com *ref* foram executados pelo mantenedor em uma máquina que não é usada para desenvolvimento.

---

⬅️ [Benchmarks de modelos](model-benchmarks.md) · [🌐 Todos os idiomas](../README.md)
