🌐 [English](../../../docs/community-benchmarks.md) · [Русский](../ru/community-benchmarks.md) · [简体中文](../zh-CN/community-benchmarks.md) · [日本語](../ja/community-benchmarks.md) · [한국어](../ko/community-benchmarks.md) · **Español** · [Português (Brasil)](../pt-BR/community-benchmarks.md) · [Français](../fr/community-benchmarks.md) · [Deutsch](../de/community-benchmarks.md) · [Italiano](../it/community-benchmarks.md) · [Türkçe](../tr/community-benchmarks.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · **Pruebas de la comunidad**

> Esta página es una traducción. Si difiere del [original en inglés](../../community-benchmarks.md), prevalece el original.

---

# 🌍 Pruebas de la comunidad

Mediciones de la comunidad y ejecuciones de referencia del mantenedor. Salvo los [informes de ComfyUI](#comfyui-results), Cada resultado independiente procede de [`scripts/benchmark.py`](../../../scripts/benchmark.py) y de una [incidencia de prueba](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) con el JSON completo adjunto. Ejecuciones seleccionadas del mantenedor: [model-benchmarks.md](model-benchmarks.md).

[Resultados](#results) · [Gráfico de RTX 5080](#rtx-5080-4b-9b) · [Tabla de GPU](#gpu-results) · [CPU y códec](#cpu-results) · [ComfyUI](#comfyui-results) · [Envíos](#submissions) · [Ejecutar](#run-it) · [Opciones](#options) · [Metodología](#what-is-measured)

> [!TIP]
> **Mide tu equipo:** ejecuta `python3 scripts/benchmark.py` (un comando, GPU o solo CPU) y envía el resultado con el enlace que imprime; consulta [Ejecutar](#run-it).

---

<a id="results"></a>

# 📊 Resultados

<a id="rtx-5080-4b-9b"></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Pruebas de la comunidad en RTX 5080 16 GB: VRAM total y velocidad de decodificación, BF16 frente a AmaFloat --hz, para Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B y Qwen3.5-9B" width="900">
</picture>

- **Modelos de 4B–7B en VRAM (RTX 5080 16 GB):** `--hz` acelera la decodificación entre **+16.8% y +27.2%** (`Qwen3-4B` +21.0%, `Gemma 4 E4B` +16.8%, `Mistral-7B-v0.2` +27.2%) y ahorra **2.0–3.7 GiB** de VRAM.
- **Modelos de 8B–9B en tarjetas de 16 GB:** los pesos BF16 + la caché KV se desbordan a la RAM del host en Windows WDDM (`2.6–5.3 tok/s`); `--hz` lo mantiene todo en VRAM y da **70.6–79.4 tok/s** (entre **×15.0 y ×27.1** más rápido).
- **Modelo de 19 GB en 16 GB:** `SenseNova-Loop-9B` en BF16 no carga (memoria insuficiente); `--hz` lo ejecuta a **41.4 tok/s** ([#11](#11-nvidia-geforce-rtx-5080)).
- **Modelos diminutos de 0.6B y CPU:** en `Qwen3-0.6B`, el coste fijo del kernel y de Huffman domina en GPU rápidas o con poca ALU (`+15.9%` en la RTX 3050 de referencia, `+2.0%` en RTX 4080 Laptop, `−8.3%` en RTX 5080, `−34.8%` en RTX 2050). En GEMV de CPU, AmaFloat cambia velocidad (`−69% to −84%`) por un ahorro de RAM del `~31%`. Todas las ejecuciones verificaron una compresión `.amaf` idéntica bit a bit (`66.9–67.7%` del tamaño BF16; `53.6%` donde un `lm_head` duplicado se guarda una sola vez).
- **Vulkan en una RX 9070 de 16 GB:** `--hz` es algo más rápido que BF16 en `Qwen3-4B` (+4.8%) y `Qwen3-8B` (+6.0%) con 2.1–4.4 GiB menos de VRAM, y un 13.5% más lento en el diminuto `Qwen3.5-0.8B`.
- **Apple M3 Max, la primera ejecución del motor Metal en hardware real:** BF16 y `--hz` dan logits idénticos. `--hz` reduce la memoria de pesos un 28–30% pero decodifica al 35–42% de la velocidad de BF16: los kernels de Metal aún no están ajustados.

<a id="gpu-results"></a>

## 💻 Decodificación en GPU (BF16 frente a `--hz`)

Compara filas solo dentro del mismo modelo y la misma GPU. `×N` marca ejecuciones en las que BF16 se desborda a la RAM del host en Windows WDDM mientras `--hz` se queda dentro de la VRAM; `OOM` marca ejecuciones en las que BF16 no llega a cargar.

| GPU | Modelo | BF16 tok/s | `--hz` tok/s | Aceleración | VRAM Δ | Logits | Ejecución |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| RTX 5080 16G | Qwen3-0.6B | 520.6 | 477.6 | −8.3% | −149 MiB | idénticos | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| RTX 5080 16G | Qwen3-4B-Instruct-2507 | 108.5 | **131.2** | **+21.0%** | −2080 MiB | idénticos | [#6](#6-nvidia-geforce-rtx-5080) · [#17](https://github.com/AmaLS367/AmaFloat/issues/17) |
| RTX 5080 16G | gemma-4-E4B-it | 83.7 | **97.8** | **+16.8%** | −2142 MiB | idénticos | [#5](#5-nvidia-geforce-rtx-5080) · [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |
| RTX 5080 16G | Mistral-7B-Instruct-v0.2 | 65.7 | **83.6** | **+27.2%** | −3808 MiB | `\|diff\|` ≤ 0.094 | [#7](#7-nvidia-geforce-rtx-5080) · [#18](https://github.com/AmaLS367/AmaFloat/issues/18) |
| RTX 5080 16G | Llama-3.1-8B-Instruct | 5.3 *(se desborda)* | **79.4** | **×15.0** | −2838 MiB | `\|diff\|` ≤ 0.109 | [#9](#9-nvidia-geforce-rtx-5080) · [#20](https://github.com/AmaLS367/AmaFloat/issues/20) |
| RTX 5080 16G | Qwen3-8B | 2.6 *(se desborda)* | **70.6** | **×27.1** | −2541 MiB | `\|diff\|` ≤ 0.188 | [#8](#8-nvidia-geforce-rtx-5080) · [#19](https://github.com/AmaLS367/AmaFloat/issues/19) |
| RTX 5080 16G | Qwen3.5-9B | 3.0 *(se desborda)* | **71.1** | **×23.4** | −2160 MiB | `\|diff\|` ≤ 0.125 | [#4](#4-nvidia-geforce-rtx-5080) · [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| RTX 5080 16G | SenseNova-Loop-9B | OOM | **41.4** | — | — | — | [#11](#11-nvidia-geforce-rtx-5080) · [#36](https://github.com/AmaLS367/AmaFloat/issues/36) |
| RTX 4080M 12G | Qwen3-0.6B | 267.1 | **272.4** | +2.0% | −256 MiB | idénticos | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| RX 9070 16G (Vulkan) | Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | −384 MiB | idénticos | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-4B-Instruct-2507 | 69.6 | **72.9** | **+4.8%** | −2190 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | gemma-4-E4B-it | 57.7 | **58.3** | **+1.1%** | −2564 MiB | idénticos | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Llama-3.1-8B-Instruct | 39.2 | **41.4** | **+5.7%** | −4525 MiB | idénticos | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| RX 9070 16G (Vulkan) | Qwen3-8B | 38.3 | **40.6** | **+6.0%** | −4517 MiB | — | [#14](#14-amd-radeon-rx-9070) · [#48](https://github.com/AmaLS367/AmaFloat/issues/48) |
| M3 Max 40-core (Metal) | Qwen3-0.6B | 209.1 | 88.1 | −57.9% | −313 MiB *(pesos)* | idénticos | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| M3 Max 40-core (Metal) | Qwen3-8B | 22.8 | 8.1 | −64.7% | −4731 MiB *(pesos)* | idénticos | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |
| RTX 2050 4G | Qwen3-0.6B | 43.9 | 28.6 | −34.8% | −320 MiB | idénticos | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |

<a id="cpu-results"></a>

## 🧮 GEMV en CPU y 🗜️ códec

Los 14 envíos pasaron la verificación `.amaf` idéntica bit a bit (`66.85–67.68%` del tamaño BF16, `53.57%` en Qwen3-0.6B porque su `lm_head` duplicado se guarda una sola vez; las velocidades del códec por modelo están en cada envío). Ten en cuenta que `amafloat bench` compara con un kernel GEMV BF16 vectorizado AVX2+FMA / NEON (limitado por la memoria), mientras que `mistral.rs --cpu` de extremo a extremo iguala la velocidad de decodificación de BF16 y reduce la RAM en régimen estable un ~46% ([README](README.md#cpu-benchmarks)).

| CPU | Modelo | BF16 | AmaFloat | Δ | Códec (compr. / verif.) | Ejecución |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Intel Core i7-3770 (8T, sin AVX2) | Qwen3-0.6B | 79.2 ms (15.1 GB/s) | 448.7 ms (1.8 GB/s) | −82% | 1.11 / 2.15 GB/s | [#1](#1-intel-core-i7-3770) · *ref* |
| Intel Core i7-12650H (16T) | Qwen3-0.6B | 24.2 ms (49.2 GB/s) | 151.4 ms (5.4 GB/s) | −84% | 0.426 / 1.854 GB/s | [#2](#2-nvidia-geforce-rtx-2050) · [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| AMD Ryzen 7 5700X3D (16T) | Qwen3-0.6B | 33.0 ms (36.1 GB/s) | 172.9 ms (4.8 GB/s) | −80.9% | 1.052 / 1.82 GB/s | [#3](#3-nvidia-geforce-rtx-5080) · [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| Intel Core Ultra 9 185H (22T) | Qwen3-0.6B | 96.9 ms (12.3 GB/s) | 466.7 ms (1.76 GB/s) | −79.2% | 0.475 / 0.81 GB/s | [#10](#10-nvidia-geforce-rtx-4080-laptop-gpu) · [#21](https://github.com/AmaLS367/AmaFloat/issues/21) |
| Apple M3 Max (16T) | Qwen3-0.6B | 34.7 ms (34.4 GB/s) | 113.3 ms (7.27 GB/s) | −69.4% | 1.152 / 5.836 GB/s | [#12](#12-apple-m3-max) · [#49](https://github.com/AmaLS367/AmaFloat/issues/49) |
| Apple M3 Max (16T) | Qwen3-8B | 174.2 ms (86.9 GB/s) | 891.2 ms (11.68 GB/s) | −80.5% | 1.61 / 6.516 GB/s | [#13](#13-apple-m3-max) · [#50](https://github.com/AmaLS367/AmaFloat/issues/50) |

---

<a id="comfyui-results"></a>

## 🎨 Imágenes en ComfyUI

Comunicados por usuarios en sus propias publicaciones, no medidos con `scripts/benchmark.py`.

| GPU | Modelo | Archivo | Pico de VRAM estimado ¹ | Tiempo por imagen | Imagen | Informe |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| RX 9070 XT 16G | MOSS-Image INT8 (OneObsession, `int8_tensorwise`) | 5414 → **4651 MB** (−14.1%) | 12,123 → **7772 MiB** | 32.6 → 31.4 s | idéntica, píxel a píxel | [@LOREbeginning](https://x.com/LOREbeginning/status/2138923196875239474), 2027-01-01 |

<sub>¹ Estimación del autor a partir de `/system_stats` de ComfyUI, leído cada 0.2 s. 880×1184, 25 pasos, cfg 2.5, er_sde, misma semilla, dos ejecuciones cada una con el modelo descargado.</sub>

- 🎯 **Sin pérdidas sobre INT8:** los 756 tensores se verificaron y el archivo desempaquetado tiene el SHA-256 del original. Una segunda
  persona confirmó el tamaño del archivo y los píxeles idénticos.
- 💾 **No toda la diferencia de VRAM es compresión.** Los pesos se reducen unos 730 MiB. El resto probablemente se deba a que se descargan
  modelos inactivos, como el codificador de texto, para el sampler; no se midió por separado.

---

<a id="submissions"></a>

## 📋 Envíos por equipo

### 🖥️ NVIDIA GeForce RTX 5080 (16 GB) · AMD Ryzen 7 5700X3D

**Colaborador:** @watchowski · **GPU:** NVIDIA GeForce RTX 5080 (`16303 MiB`, `sm_120`, controlador `621.47`, CUDA `13.5`, `360.00 W`) · **CPU:** AMD Ryzen 7 5700X3D 8-Core Processor (`16` hilos) · **RAM / SO:** `31.9 GiB`, Windows 11

<a id="3-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#3 · Qwen3-0.6B</b> — 520.6 → 477.6 tok/s (−8.3%), −149 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #12</summary>

**Enviado por:** @watchowski en [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Fecha:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modelo:** Qwen3-0.6B

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (toda la GPU) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (toda la GPU) | 840.4 MiB | 2.24 s | idénticos |
| **Δ** | **−8.3%** | **−149 MiB** | | | |

El sufijo `-dirty` es el arreglo de portabilidad de `loader.rs` para Windows documentado en [#13](https://github.com/AmaLS367/AmaFloat/issues/13) e integrado en [#14](https://github.com/AmaLS367/AmaFloat/pull/14).

#### 🧮 CPU: pasada GEMV

Qwen3-0.6B, 596 M de parámetros, pesos 1137 → 785 MiB, 16 hilos, mediana de 10 pasadas.

| Variante | Pasada, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9%** | |

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | sí |

</details>

<a id="4-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#4 · Qwen3.5-9B</b> — 3.0 → <b>71.1 tok/s</b> (+2238.8% / ×23.4), −2160 MiB VRAM · <code>b4ebbfd719ee-dirty</code> · #15</summary>

**Enviado por:** @watchowski en [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Fecha:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Modelo:** Qwen3.5-9B

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (toda la GPU) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (toda la GPU) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, mismo argmax |
| **Δ** | **+2238.8%** | **−2160 MiB** | | | |

El mismo arreglo `-dirty` de `loader.rs` que en [#12](https://github.com/AmaLS367/AmaFloat/issues/12) ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). Los pesos GEMV BF16 (`17076.0 MiB`) superan los `16303 MiB` de VRAM de la GPU y se desbordan a la RAM del sistema en Windows WDDM, mientras que `--hz` (`11750.0 MiB`) se queda dentro de la VRAM.

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | sí |

</details>

<a id="5-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#5 · gemma-4-E4B-it</b> — 83.7 → <b>97.8 tok/s</b> (+16.8%), −2142 MiB VRAM · <code>77b2beaf2bb8</code> · #16</summary>

**Enviado por:** @watchowski en [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Fecha:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** gemma-4-E4B-it

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (toda la GPU) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (toda la GPU) | 6102.0 MiB | 20.18 s | idénticos |
| **Δ** | **+16.8%** | **−2142 MiB** | | | |

`77b2beaf2bb8` es el commit del PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado en `master` como `4c0726c`). En el JSON enviado, `tok_s` agrega 2 rondas completadas (`runs: 2`).

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | sí |

</details>

<a id="6-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#6 · Qwen3-4B-Instruct-2507</b> — 108.5 → <b>131.2 tok/s</b> (+21.0%), −2080 MiB VRAM · <code>77b2beaf2bb8</code> · #17</summary>

**Enviado por:** @watchowski en [#17](https://github.com/AmaLS367/AmaFloat/issues/17) · **Fecha:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** Qwen3-4B-Instruct-2507

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Prefill | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 108.5 (108.3–108.5) | 10041 MiB (toda la GPU) | 7671.9 MiB | 8.42 s | 255.8 tok/s | — |
| `.amaf` → `--hz` | 131.2 (130.9–131.4) | 7961 MiB (toda la GPU) | 5404.8 MiB | 10.07 s | 175.8 tok/s | idénticos |
| **Δ** | **+21.0%** | **−2080 MiB** | | | | |

`77b2beaf2bb8` es el commit del PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado en `master` como `4c0726c`). Ambas variantes caben en 16 GB de VRAM.

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 8045.0 → 5434.7 MB | 67.55 % | 1.302 GB/s | 2.036 GB/s | sí |

</details>

<a id="7-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#7 · Mistral-7B-Instruct-v0.2</b> — 65.7 → <b>83.6 tok/s</b> (+27.2%), −3808 MiB VRAM · <code>77b2beaf2bb8</code> · #18</summary>

**Enviado por:** @watchowski en [#18](https://github.com/AmaLS367/AmaFloat/issues/18) · **Fecha:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** Mistral-7B-Instruct-v0.2

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Prefill | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 65.7 (65.7–65.8) | 16043 MiB (toda la GPU) | 13812.0 MiB | 15.76 s | 190.9 tok/s | — |
| `.amaf` → `--hz` | 83.6 (83.5–83.6) | 12235 MiB (toda la GPU) | 9521.0 MiB | 18.13 s | 109.3 tok/s | max \|diff\| 0.0938, mismo argmax |
| **Δ** | **+27.2%** | **−3808 MiB** | | | | |

`77b2beaf2bb8` es el commit del PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado en `master` como `4c0726c`). Ambas variantes caben en 16 GB de VRAM (BF16 roza el límite de 16303 MiB con 16043 MiB).

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 14483.5 → 9700.8 MB | 66.98 % | 1.043 GB/s | 0.9 GB/s | sí |

</details>

<a id="8-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#8 · Qwen3-8B</b> — 2.6 → <b>70.6 tok/s</b> (+2610.6% / ×27.1), −2541 MiB VRAM · <code>77b2beaf2bb8</code> · #19</summary>

**Enviado por:** @watchowski en [#19](https://github.com/AmaLS367/AmaFloat/issues/19) · **Fecha:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** Qwen3-8B

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Prefill | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 2.6 (2.6–2.7) | 16166 MiB (toda la GPU) | 15622.0 MiB | 22.0 s | 3.1 tok/s | — |
| `.amaf` → `--hz` | 70.6 (70.2–70.9) | 13625 MiB (toda la GPU) | 10910.3 MiB | 25.57 s | 87.5 tok/s | max \|diff\| 0.1875, mismo argmax |
| **Δ** | **+2610.6%** | **−2541 MiB** | | | | |

`77b2beaf2bb8` es el commit del PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado en `master` como `4c0726c`). Los pesos GEMV BF16 (`15622.0 MiB`) más la caché KV y los búferes de ejecución superan los `16303 MiB` de VRAM y se desbordan a la RAM del host en Windows WDDM, mientras que `--hz` (`10910.3 MiB` de pesos, `13625 MiB` en total) se queda dentro de la VRAM.

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 0.643 GB/s | 0.913 GB/s | sí |

</details>

<a id="9-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#9 · Llama-3.1-8B-Instruct</b> — 5.3 → <b>79.4 tok/s</b> (+1398.1% / ×15.0), −2838 MiB VRAM · <code>77b2beaf2bb8</code> · #20</summary>

**Enviado por:** @watchowski en [#20](https://github.com/AmaLS367/AmaFloat/issues/20) · **Fecha:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Modelo:** Llama-3.1-8B-Instruct

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Prefill | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 5.3 (5.2–5.4) | 16171 MiB (toda la GPU) | 15316.0 MiB | 23.7 s | 6.7 tok/s | — |
| `.amaf` → `--hz` | 79.4 (79.2–79.5) | 13333 MiB (toda la GPU) | 10569.0 MiB | 26.51 s | 108.4 tok/s | max \|diff\| 0.1094, mismo argmax |
| **Δ** | **+1398.1%** | **−2838 MiB** | | | | |

`77b2beaf2bb8` es el commit del PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) (integrado en `master` como `4c0726c`). Los pesos GEMV BF16 (`15316.0 MiB`) más la caché KV y los búferes de ejecución se desbordan a la RAM del host en Windows WDDM, mientras que `--hz` (`10569.0 MiB` de pesos, `13333 MiB` en total) se queda dentro de la VRAM.

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 16060.6 → 10762.1 MB | 67.01 % | 0.83 GB/s | 0.866 GB/s | sí |

</details>

<a id="11-nvidia-geforce-rtx-5080"></a>
<details>
<summary><b>#11 · SenseNova-Loop-9B</b> — BF16 sin memoria suficiente, <code>--hz</code> <b>41.4 tok/s</b> · <code>44d8fd8399bc</code> · #36</summary>

**Enviado por:** @watchowski en [#36](https://github.com/AmaLS367/AmaFloat/issues/36) · **Fecha:** 2026-12-25 · **AmaFloat:** `44d8fd8399bc` · **Modelo:** SenseNova-Loop-9B

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Prefill | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | **falló**: memoria insuficiente (no cabe) | | | | | |
| `.amaf` → `--hz` | 41.4 (41.2–41.4) | 14332 MiB (toda la GPU) | 11577.5 MiB | 24.67 s | 49.3 tok/s | — |

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 19318.9 → 12915.1 MB | 66.85 % | 0.486 GB/s | 0.698 GB/s | sí |

</details>

---

### 💻 NVIDIA GeForce RTX 4080 Laptop (12 GB) · Intel Core Ultra 9 185H

**Colaborador:** @compwiz21 · **GPU:** NVIDIA GeForce RTX 4080 Laptop GPU (`12282 MiB`, `sm_89`, controlador `596.36`, CUDA `13.2` del controlador / `12.6` del toolkit, límite de potencia de serie del portátil) · **CPU:** Intel Core Ultra 9 185H (`22` CPU lógicas) · **RAM / SO:** `31.4 GiB`, Windows 11 (nativo)

<a id="10-nvidia-geforce-rtx-4080-laptop-gpu"></a>
<details>
<summary><b>#10 · Qwen3-0.6B</b> — 267.1 → <b>272.4 tok/s</b> (+2.0%), −256 MiB VRAM · <code>9ca72d910d05</code> · #21</summary>

**Enviado por:** @compwiz21 en [#21](https://github.com/AmaLS367/AmaFloat/issues/21) · **Fecha:** 2026-12-13 · **AmaFloat:** `9ca72d910d05` · **Modelo:** Qwen3-0.6B

#### 💻 GPU: decodificación, BF16 frente a `--hz`

400 tokens × 3 rondas intercaladas.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Prefill | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 267.1 (262.2–271.1) | 3816 MiB (toda la GPU) | 1136.8 MiB | 9.75 s | 214.0 tok/s | — |
| `.amaf` → `--hz` | 272.4 (244.9–287.1) | 3560 MiB (toda la GPU) | 831.4 MiB | 17.71 s | 61.8 tok/s | idénticos |
| **Δ** | **+2.0%** | **−256 MiB** | | | | |

Notas del [envío](https://github.com/AmaLS367/AmaFloat/issues/21): compilación nativa en Windows (MSVC + CUDA 12.6, `--no-build`); sin `--cool-to`, así que se aprecia la variación térmica del portátil entre las rondas `--hz` (`244.9–287.1 tok/s`); el prefill con `--hz` fue ~3.5× más lento (`61.8` frente a `214.0 tok/s`) y la carga ~1.8× más larga (`17.71` frente a `9.75 s`). No se garantizó que el equipo estuviera inactivo durante la ejecución (el reparto de una CPU híbrida de 22 hilos también puede afectar al rendimiento GEMV en CPU de abajo).

#### 🧮 CPU: pasada GEMV

Qwen3-0.6B, 596 M de parámetros, pesos 1136.8 → 785.6 MiB, 22 hilos, mediana de 10 pasadas, sin pérdidas (dif. rel. máx. `7.8e-4`).

| Variante | Pasada, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 96.928 | 12.3 |
| AmaFloat | 466.722 | 1.76 |
| **Δ** | **−79.2%** | |

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.475 GB/s | 0.81 GB/s | sí |

</details>

---

### 💻 NVIDIA GeForce RTX 2050 (4 GB) · Intel Core i7-12650H

**Colaborador:** @wizardpro417-design · **GPU:** NVIDIA GeForce RTX 2050 (`4096 MiB`, `sm_86`, controlador `617.14`, CUDA `13.4`) · **CPU:** Intel Core i7-12650H (`16` hilos) · **RAM / SO:** `31.7 GiB`, Windows 11

<a id="2-nvidia-geforce-rtx-2050"></a>
<details>
<summary><b>#2 · Qwen3-0.6B</b> — 43.9 → 28.6 tok/s (−34.8%), +320 MiB de VRAM libre · <code>5114e0b010cf-dirty</code> · #4</summary>

**Enviado por:** @wizardpro417-design en [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Fecha:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Modelo:** Qwen3-0.6B

#### 💻 GPU: decodificación, BF16 frente a `--hz`

La decodificación se midió en 3 rondas intercaladas de 400 tokens. La VRAM libre y el tiempo de carga proceden de una comprobación aparte con `amafloat-run.exe --ctx 4096`, que también confirmó una salida idéntica bit a bit.

| Variante | Decodificación, tok/s | VRAM libre | Pesos GEMV | Tiempo de carga | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | base |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | idénticos |
| **Δ** | **−34.8%** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

Las [notas del envío](https://github.com/AmaLS367/AmaFloat/issues/4) explican el sufijo `-dirty`: por compatibilidad con Windows, el colaborador sustituyó en `loader.rs` el `read_exact_at` exclusivo de Unix por operaciones portables de posicionamiento y lectura.

#### 🧮 CPU: pasada GEMV

Qwen3-0.6B, 596 M de parámetros, pesos 1137 → 785 MiB, 16 hilos, mediana de 10 pasadas.

| Variante | Pasada, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84%** | |

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | sí |

</details>

---

### 🔴 AMD Radeon RX 9070 (16 GB) · AMD Ryzen 5 9600X

**Colaborador:** @juanda-097 · **GPU:** AMD Radeon RX 9070 (`16304 MiB`, `gfx1201`, Mesa 26.3.3 RADV) · **CPU:** AMD Ryzen 5 9600X · **RAM / OS:** `45.9 GiB`, PikaOS 4, Linux 7.4.0

<a id="14-amd-radeon-rx-9070"></a>
<details>
<summary><b>#14 · Qwen3.5-0.8B, Qwen3-4B, Qwen3-8B, Gemma-4-E4B, Llama-3.1-8B</b> — Vulkan, −13.5% / <b>+4.8%</b> / <b>+6.0%</b> · <code>24e9e5f178fb</code> · #48</summary>

**Enviado por:** @juanda-097 en [#48](https://github.com/AmaLS367/AmaFloat/issues/48) · **Fecha:** 2026-12-30 (`benchmark.py`), 2026-12-29 (4B y 8B)

#### 💻 GPU: Qwen3.5-0.8B con `benchmark.py --suite vulkan,codec`

400 tokens × 3 rondas intercaladas, AmaFloat `29681d087419`.

| Variante | Decodificación, tok/s | VRAM | Pesos GEMV | Carga | Prefill | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 271.7 (270.9–272.3) | 1518 MiB | 1434.1 MiB | 0.57 s | 357.2 tok/s | — |
| `.amaf` → `--hz` | 215.0 (214.7–215.3) | 1134 MiB | 1032.6 MiB | 1.55 s | 342.6 tok/s | idénticos |
| **Δ** | **−20.9%** | **−384 MiB** | | | | |

#### 💻 GPU: Qwen3-4B-Instruct-2507 y Qwen3-8B con `amafloat-run`

PyPI 0.3.0, un prompt de 400 tokens y 255 tokens decodificados, `--ctx 4096`, media de 3 ejecuciones nuevas en orden alterno.

| Modelo | Variante | Decodificación, tok/s | VRAM | Carga | Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | BF16 | 67.87 | 8310 MiB | 2.97 s | 985.7 tok/s |
| Qwen3-4B-Instruct-2507 | `--hz` | 70.21 | 6120 MiB | 6.93 s | 799.9 tok/s |
| Qwen3-8B | BF16 | 37.41 | 16212 MiB | 5.54 s | 41.8 tok/s |
| Qwen3-8B | `--hz` | 38.93 | 11751 MiB | 12.88 s | 430.7 tok/s |

Qwen3-8B en BF16 no deja VRAM para el prefill por lotes y lee el prompt token a token, lo que redondea de otra forma (máx. \|diff\| 0.4062). Con `AMAF_VK_PREFILL=0` en ambos, los logits son idénticos.

#### 💻 GPU: Nueva medición del 2027-01-01

`benchmark.py --suite vulkan` (`--suite vulkan,codec` para Qwen3.5-0.8B) en `24e9e5f178fb` (v0.4.0), 400 tokens. Los logits de Gemma y Llama son idénticos a los de BF16. La decodificación de Qwen3.5-0.8B con `--hz` pasó de 215.0 a 236.0 tok/s; BF16 no cambió.

| Modelo | BF16 tok/s | `--hz` tok/s | Aceleración | VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 272.8 | 236.0 | −13.5% | 1518 → 1134 MiB |
| Qwen3-4B-Instruct-2507 | 69.6 | 72.9 | +4.8% | 8265 → 6075 MiB |
| gemma-4-E4B-it | 57.7 | 58.3 | +1.1% | 9107 → 6543 MiB |
| Llama-3.1-8B-Instruct | 39.2 | 41.4 | +5.7% | 15846 → 11321 MiB |
| Qwen3-8B | 38.3 | 40.6 | +6.0% | 16212 → 11695 MiB |

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Ratio | Comprimir | Verificar (decodificar) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1746.9 → 1177.3 MB | 67.39 % | 1.925 GB/s | 4.653 GB/s | sí |

</details>

---

### 🍎 Apple M3 Max (40-core GPU, 128 GB)

**Colaborador:** @MarchLiu · **GPU:** Apple M3 Max, 40 cores (integrada, Metal 4) · **CPU:** Apple M3 Max (`16` hilos) · **RAM / OS:** `128 GiB` unificada, macOS 26.6.2

<a id="12-apple-m3-max"></a>
<details>
<summary><b>#12 · Qwen3-0.6B</b> — 209.1 → 88.1 tok/s (−57.9%), −313 MiB de pesos · <code>a9bfac396195</code> · #49</summary>

**Enviado por:** @MarchLiu en [#49](https://github.com/AmaLS367/AmaFloat/issues/49) · **Fecha:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Modelo:** Qwen3-0.6B

#### 💻 GPU: decodificación, BF16 vs `--hz` (`--backend metal`)

128 tokens, mediana de 3 ejecuciones tras un calentamiento, `--ctx 8192`. Medido con `amafloat-run`: `benchmark.py` aún no tiene suite para Metal.

| Variante | Decodificación, tok/s | Pesos GEMV | Pico de memoria | Prefill (23 tok) | Prefill (361 tok) | Logits vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 209.1 | 1136.8 MiB | 3.07 GB | 804.9 tok/s | 2531.8 tok/s | — |
| `.amaf` → `--hz` | 88.1 | 823.5 MiB | 3.23 GB | 516.5 tok/s | 2069.3 tok/s | idénticos |
| **Δ** | **−57.9%** | **−313 MiB** | | | | |

El envío compara también con llama.cpp sobre los mismos pesos en BF16: decodificación a 179.4 tok/s y el mismo texto.

#### 🧮 CPU: pasada GEMV

Qwen3-0.6B, 596 M parámetros, pesos 1136.8 → 785.3 MiB, 16 hilos, mediana de 10 pasadas.

| Variante | Pasada, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 34.693 | 34.36 |
| AmaFloat | 113.341 | 7.27 |
| **Δ** | **−69.4%** | |

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Ratio | Comprimir | Verificar (decodificar) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 805.3 MB | 53.57 % | 1.152 GB/s | 5.836 GB/s | sí |

</details>

<a id="13-apple-m3-max"></a>
<details>
<summary><b>#13 · Qwen3-8B</b> — 22.8 → 8.1 tok/s (−64.7%), −4731 MiB de pesos · <code>a9bfac396195</code> · #50</summary>

**Enviado por:** @MarchLiu en [#50](https://github.com/AmaLS367/AmaFloat/issues/50) · **Fecha:** 2026-12-30 · **AmaFloat:** `a9bfac396195` · **Modelo:** Qwen3-8B

#### 💻 GPU: decodificación, BF16 vs `--hz` (`--backend metal`)

128 tokens, mediana de 3 ejecuciones tras un calentamiento, `--ctx 8192`. Medido con `amafloat-run`: `benchmark.py` aún no tiene suite para Metal.

| Variante | Decodificación, tok/s | Pesos GEMV | Pico de memoria | Prefill (23 tok) | Prefill (361 tok) | Logits vs BF16 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 22.8 | 15622.0 MiB | 21.91 GB | 119.1 tok/s | 241.4 tok/s | — |
| `.amaf` → `--hz` | 8.1 | 10891.2 MiB | 16.92 GB | 35.6 tok/s | 148.1 tok/s | idénticos |
| **Δ** | **−64.7%** | **−4731 MiB** | | | | |

El envío compara también con llama.cpp sobre los mismos pesos en BF16: decodificación a 21.3 tok/s y el mismo texto.

#### 🧮 CPU: pasada GEMV

Qwen3-8B, 7568 M parámetros, pesos 14435.0 → 9927.4 MiB, 16 hilos, mediana de 10 pasadas.

| Variante | Pasada, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 174.209 | 86.89 |
| AmaFloat | 891.209 | 11.68 |
| **Δ** | **−80.5%** | |

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Ratio | Comprimir | Verificar (decodificar) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 16381.5 → 11087.0 MB | 67.68 % | 1.61 GB/s | 6.516 GB/s | sí |

</details>

---

### 🧮 Solo CPU · Intel Core i7-3770 (*ref*)

**Colaborador:** mantenedor (*ref*, no es un equipo de desarrollo) · **CPU:** Intel Core i7-3770 (`8` hilos, sin AVX2) · **RAM / SO:** `16 GB`, Linux · **GPU:** ninguna

<a id="1-intel-core-i7-3770"></a>
<details>
<summary><b>#1 · Qwen3-0.6B</b> — CPU GEMV −82%, Codec 1.11 / 2.15 GB/s · <code>878f45b</code> · <em>ref</em></summary>

**Enviado por:** mantenedor (*ref*, no es un equipo de desarrollo) · **AmaFloat:** `878f45b` · **Modelo:** Qwen3-0.6B

#### 🧮 CPU: pasada GEMV

Qwen3-0.6B, 596 M de parámetros, pesos 1137 → 785 MiB.

| Variante | Pasada, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82%** | |

#### 🗜️ Códec

| `.safetensors` → `.amaf` | Proporción | Compresión | Verificación (decodificación) | Idéntico bit a bit |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | sí |

</details>

---

# 📖 Cómo funciona

<a id="run-it"></a>

## 🏃 Ejecutar

Requisitos: Python 3.8+ (solo biblioteca estándar), Rust (estable, `rustup update stable`), git. Para la batería de GPU, también el toolkit de CUDA (con un controlador al menos tan nuevo como el toolkit; consulta [Compilar desde el código](cli.md#source-builds) y las [instrucciones de compilación con CUDA](serving.md#2-build)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

Esto descarga [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (1.75 GB) en `models/`, compila los ejecutables, ejecuta todas las baterías que admite el equipo (5–10 min en un portátil, la mayor parte compilando) e imprime:

- un bloque de resumen y un enlace que abre el formulario de la incidencia ya relleno;
- `bench-results/<model>-<device>-<time>.json`: todo lo medido, más CPU / GPU / SO / controlador / commit. Sin nombres de equipo, nombres de usuario ni rutas.

<a id="options"></a>

## 🎛️ Opciones

| Opción | Qué hace |
| :--- | :--- |
| `--model DIR` | Usar un directorio de modelo local o varios separados por comas (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Descargar otro modelo de Hugging Face o varios repositorios separados por comas (`HF_TOKEN` para repositorios restringidos, `HF_ENDPOINT` para un espejo). |
| `--group NAME` | Ejecutar un grupo de modelos: `auto` (elige un nivel según la VRAM de la GPU y la RAM), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit`, o claves/repositorios del catálogo separados por comas. |
| `--list-groups` | Imprimir el hardware detectado, el grupo elegido automáticamente, los parámetros ajustados y los modelos del catálogo sin ejecutar nada. |
| `--dry-run` | Imprimir los modelos y parámetros previstos sin descargar, compilar ni ejecutar. |
| `--suite codec,cpu,gpu,vulkan` | Ejecutar solo estas baterías (por defecto: `codec` + `cpu`, más `gpu` cuando `nvidia-smi` ve una GPU, o si no `vulkan` cuando hay un controlador Vulkan). |
| `--vk-device N` | Vulkan: índice del dispositivo (como en `gpu-bench list`; por defecto: la primera GPU dedicada). |
| `--kvz` | GPU / Vulkan: pasar `--kvz` (caché KV comprimida sin pérdidas). |
| `--cool-to 55` | GPU: esperar a que la GPU se enfríe hasta 55 °C antes de cada ejecución. Recomendado en portátiles. |
| `--ppl wikitext2 --ppl-tokens 1024` | GPU: calcular también la perplejidad con ambas variantes: `wikitext2` descarga la prueba de WikiText-2 (`wiki.test.raw`, con SHA-256 comprobado); o indica un archivo de texto. |
| `--tokens 400 --rounds 3` | GPU: tokens decodificados por ejecución, rondas intercaladas por variante (si no se indican, se reducen automáticamente a `128` × `2` en iGPU lentas). |
| `--ctx N` | GPU: longitud de la caché KV (4096 por defecto en el motor, reducida automáticamente a 2048 cuando la VRAM va justa). |
| `--threads N`, `--cpu-iters 10` | CPU: hilos de trabajo (por defecto todos), pasadas cronometradas. |
| `--no-build` | Reutilizar los ejecutables que ya están en `target/release`. |

Los resultados solo son comparables con el mismo modelo, así que ejecuta primero el modelo por defecto; otros modelos son bienvenidos como ejecuciones adicionales. Arquitecturas compatibles: Qwen3.5, SenseNova-Loop, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3, Gemma 4, Nanbeige 4.3, Phi-3 / Phi-3.5 / Phi-4-mini (batería de GPU); las baterías de códec y CPU aceptan cualquier checkpoint `.safetensors` BF16.

<a id="what-is-measured"></a>

## 📏 Qué se mide

| Batería | Ejecutable | Medición |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | Tamaño `.safetensors` → `.amaf`, velocidad de compresión y una comprobación byte a byte de que el `.amaf` se decodifica al archivo original. |
| 🧮 **cpu** | `amafloat bench` | Un GEMV con todos los pesos lineales del modelo (el tráfico de pesos de un token decodificado), BF16 normal frente a la disposición de AmaFloat que usa `mistral.rs --cpu --isq amaf`. Mediana de 10 pasadas, con las dos variantes intercaladas; la disposición de AmaFloat se decodifica antes de vuelta y se comprueba bit a bit. La base BF16 es un kernel vectorizado sencillo (AVX2+FMA / NEON), así que funciona cerca del ancho de banda de la memoria. |
| 💻 **gpu** | `amafloat-run` | Decodificación voraz con lote 1 en el megakernel CUDA: `.safetensors` original en BF16 frente al `.amaf` con `--hz` (los pesos siguen codificados con Huffman en VRAM). 400 tokens (`--ignore-eos`), 3 rondas intercaladas, media (mín.–máx.). VRAM según informa `nvidia-smi` para el proceso. Los logits de la última posición de la ejecución `--hz` se comparan con los de la ejecución BF16: `identical` significa bit a bit. |

<a id="how-results-are-added"></a>

## 📜 Cómo se añaden los resultados

- Un envío = una incidencia = una entrada en [Envíos](#submissions), más una fila en la tabla de [GPU](#gpu-results) o de [CPU](#cpu-results). La entrada enlaza la incidencia.
- Ambas se generan a partir del JSON adjunto a la incidencia, así que las cifras no se editan a mano:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  Imprime la fila resumen y la sección; pégalas en la tabla y en el grupo del equipo.
- Las ejecuciones desde una copia modificada (commit `-dirty`) solo se incluyen si el cambio se explica en la incidencia.
- Un resultado que no concuerda con los demás no se descarta: pedimos repetirlo y añadimos una nota.
- Los envíos marcados con *ref* los ejecutó el mantenedor en un equipo que no se usa para el desarrollo.

---

⬅️ [Pruebas de modelos](model-benchmarks.md) · [🌐 Todos los idiomas](../README.md)
