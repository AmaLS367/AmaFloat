🌐 [English](../../../docs/model-benchmarks.md) · [Русский](../ru/model-benchmarks.md) · [简体中文](../zh-CN/model-benchmarks.md) · [日本語](../ja/model-benchmarks.md) · [한국어](../ko/model-benchmarks.md) · **Español** · [Português (Brasil)](../pt-BR/model-benchmarks.md) · [Français](../fr/model-benchmarks.md) · [Deutsch](../de/model-benchmarks.md) · [Italiano](../it/model-benchmarks.md) · [Türkçe](../tr/model-benchmarks.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · **Pruebas de modelos** · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../model-benchmarks.md), prevalece el original.

---

# 📊 Pruebas de rendimiento de modelos

El megakernel independiente (`amafloat-run`) ejecuta todos los modelos siguientes de tres maneras, a partir de los mismos pesos. Son resultados medidos para estos modelos y GPU, no una promesa general de aceleración.

[RTX 3050](#rtx-3050) · [Especulativa y MTP](#speculative-decoding) · [Gemma 4 en 4 GB](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [Tamaño en disco](#size-on-disk) · [Calidad](#quality) · [Metodología](#methodology) · [Reproducir](#reproduce)

## ⚙️ Tres maneras de ejecutar los mismos pesos

| Variante | Comando | En disco | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | checkpoint original | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16, decodificado al cargar |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | Codificado con Huffman, decodificado dentro de los GEMV |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-3050-benchmarks-dark.svg">
  <img src="../../assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050: VRAM total y velocidad de decodificación, BF16 frente a AmaFloat --hz, para SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B y Gemma-4-E2B-it" width="900">
</picture>

| Modelo | Variante | Carga | VRAM (total) | Pesos GEMV | Decodificación, tok/s | frente a BF16 | PPL | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | idénticos |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | idénticos |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | idénticos |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | idénticos |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | idénticos |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | idénticos |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | idénticos |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | idénticos |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | idénticos |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | idénticos |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | no cabe | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | no cabe | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [ver Calidad](#quality) |

Los *pesos GEMV* son las matrices que el megakernel lee por cada token (capas, más el embedding / `lm_head`). La *VRAM (total)* añade la caché KV (4096 tokens en modelos tipo Llama), las activaciones y el contexto CUDA. La decodificación es la media de 3 rondas, con mín.–máx. entre paréntesis.

**Cómo leer las cifras**

- 💾 **`.amaf` → BF16 solo ahorra disco**, cerca de un 33 %. Tras la carga, la ejecución es igual que desde safetensors: misma VRAM, misma velocidad. La carga es 0.2–0.7 s más lenta que desde un archivo safetensors en caché: los pesos se decodifican a 1–4 GB/s en la CPU.
- ⚡ **`.amaf` → `--hz` ahorra también VRAM**: 192–1056 MiB, los pesos GEMV se reducen un 26–32 %. La decodificación se acelera porque cada token lee menos bytes, y la ganancia crece con el tamaño del modelo: +3 % en SmolLM2-360M, +14 % en Qwen2.5-0.5B, +16 % en Qwen3-0.6B, +19 % en Qwen3.5-0.8B, **+23 % en LFM3-1.7B**. La carga es 0.5–1.5 s más lenta: las matrices se recodifican a la disposición GEMV.
- 🐢 **SmolLM2-360M es el que menos gana**: sus GEMV son cortos, así que los costes fijos (barreras, atención, normas) dominan el paso.
- 🆕 **Medido en el motor actual** (2026-12-18, `fad432e`): disposición HZ2 por defecto (flujos emparejados hacia delante y hacia atrás, alturas por par, indicaciones de prefetch `L2::128B`) y las mejoras del kernel desde la primera batería. Frente a aquella ejecución (HZ v1), `--hz` es un 3–7 % más rápido en todos los modelos (Qwen3.5-0.8B `117.7 → 121.3`, LFM3-1.7B `56.4 → 58.2`, Qwen2.5-0.5B `163.2 → 174.3 tok/s`), BF16 cambió un 0–2 %, los pesos GEMV de `--hz` son ~2 % más pequeños y Gemma-4-E2B-it carga en 7.5 s en vez de 11 s.

<a id="speculative-decoding"></a>

### ⚡ Decodificación especulativa (`--spec` / `--mtp`) en RTX 3050

El megakernel CUDA admite la verificación de T tokens (`SPEC_T = 4`, BF16, `--hz`, `--kvz` y split-K) con **salida voraz idéntica byte a byte** a la decodificación normal: `--spec` genera borradores buscando en el contexto del prompt en todos los modelos compatibles menos Dory 2.0, y `--mtp` (Qwen3.5 y SenseNova-Loop, implica `--spec`, no con `--kvz`) los genera con el cabezal `mtp.*` integrado en el modelo.

| Modelo y modo | Carga de trabajo | Normal | Especulativa | Aceleración |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Edición de código | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | Lista repetida | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | Edición de código / Lista repetida | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Edición de código | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | Edición de código | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Relato / Resumen / Código / Edición de código | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Relato / Resumen / Código / Edición de código | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | hasta ×1.90 |

Voraz, `--chat`, hasta 400 tokens, media de 3 rondas normales / especulativas intercaladas; la salida es idéntica byte a byte en todas las rondas. Con `--hz` el paso de verificación está limitado por la ALU, así que los borradores compensan menos en prosa. El modelo de borrador DFlash 2 (`--dflash`) está medido en la T4: [Nanbeige4.3-3B con DFlash 2](#nanbeige-dflash2).

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 Gemma 4 E2B en 4 GB

"E2B" cuenta los parámetros *efectivos*, unos 2 B por token. El decodificador de texto contiene unos 4.7 B:

| Parte | Parámetros | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 capas del decodificador | ~1.9 B | 3590 MiB | |
| Embedding (262144 × 1536, `lm_head` compartido) | ~0.4 B | 768 MiB | |
| Proyección de entrada por capa | ~14 M | 26 MiB | |
| **Pesos GEMV leídos en cada token (VRAM)** | | **4384 MiB** | **2925 MiB** |
| Tabla de embedding por capa (una fila por token) | ~2.35 B | 4.7 GB, RAM fijada del host | igual |
| **VRAM total** | | **no cabe en 4 GB** | **3144 MiB** (≈ 600 MiB libres) |

La tabla de embedding por capa se lee por PCIe a razón de una fila de 17.5 KB por token, así que se queda en la RAM del host en ambos casos. Incluso sin ella, BF16 supera la tarjeta de 4 GB antes de contar caché KV o activaciones. Con `--hz` los mismos pesos caben con holgura y decodifican a **42.5 tok/s**.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB: modelos de 7–9B que solo caben con AmaFloat

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/t4-benchmarks-dark.svg">
  <img src="../../assets/t4-benchmarks-light.svg" alt="Tesla T4: VRAM total y velocidad de decodificación con AmaFloat --hz para Qwen2.5-7B, Qwen3-8B y Qwen3.5-9B; BF16 se queda sin memoria" width="900">
</picture>

| Modelo | Pesos GEMV BF16 | BF16 | Pesos GEMV `--hz` | VRAM `--hz` (total) | Decodificación `--hz`, tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **no cabe** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **no cabe** (memoria insuficiente) | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **no cabe** (memoria insuficiente) | 11681 MiB | **12104 MiB** | **15.2** (una ejecución) | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **no cabe** | 11549 MiB | **12754 MiB** | **8.3** (una ejecución) | — |

Los tamaños GEMV BF16 marcados con ~ se calculan a partir de las formas: la ejecución BF16 se detiene antes de imprimirlos.

³ [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) ejecuta dos veces 24 de sus 32 capas, así que un token requiere 56 pasadas de capa, y su VRAM incluye una caché KV por pasada (448 MiB). 250 tokens; medido en la compilación justo anterior al cambio de reparto de `--kvz` del [registro de cambios](../../../CHANGELOG.md). Con `--mtp` (13556 MiB) el texto es el mismo. Frente al código `transformers` propio del modelo (BF16), el motor elige el mismo token voraz en 64 de 64 pasos. `--kvz` ocupa 347 MiB en vez de 448 MiB, con logits idénticos bit a bit en 100 tokens.

- ⏱️ **La carga tarda 130–150 s** en la máquina virtual de la T4: los pesos se recodifican a la disposición GEMV con 2 núcleos de CPU. La RAM del host alcanza 7–8 GB: los tensores se leen directamente del `.safetensors` mapeado, o se decodifican uno a uno desde el `.amaf`, así que un modelo mayor que la RAM también se carga.
- 🐢 **Cuando BF16 cabe, `--hz` es cerca de un 10 % más lento en una T4** (Qwen3-0.6B: 171 → 153 tok/s; Qwen3.5-0.8B: 144 → 132). La T4 tiene poco cómputo por byte de ancho de banda, así que el límite pasa a ser decodificar el flujo Huffman, no leer la memoria. En la RTX 3050 los mismos kernels son un 3–23 % más rápidos que BF16. En una T4 la ganancia es la memoria: modelos de 7–9B que de otro modo no caben.

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B: capas en bucle

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) ejecuta sus 22 capas Llama **dos veces por token** (`num_loops: 2`): los mismos pesos, una caché KV por pasada y la norma final aplicada al residuo entre pasadas. Cada token recorre las capas dos veces, así que lee por token más o menos lo mismo que un modelo de 6–7B.

| Variante | Carga | VRAM (total) | Pesos GEMV | Decodificación, tok/s | frente a BF16 | PPL | Logits frente a BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | idénticos |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | idénticos |

- 💾 **`--hz` ahorra 2.2 GB de VRAM** (pesos GEMV −31 %). La decodificación es un 20 % más lenta en la T4: cada peso se decodifica dos veces por token, y la T4 está limitada por el cómputo en el flujo Huffman (ver arriba). En GPU con más cómputo por byte los mismos kernels superan a BF16 en otros modelos (RTX 3050: +3–23 %); este modelo de 3B no cabe en 4 GB ni con `--hz` (6.7 GB), así que solo se midió en la T4.
- 🧾 **`transformers` en la misma T4** (BF16, atención eager): los mismos 5 tokens siguientes más probables para el prompt por defecto (el 4.º y el 5.º intercambiados), logits a menos de 0.83 (media 0.19) con un logit máximo de 26.9, perplejidad 21.5536 frente a 21.5205 en los mismos 1023 tokens (NLL −0.05 %), tras 44 pasadas de capa con distinto orden de suma. En un Nanbeige aleatorio pequeño (3 capas × 2 bucles) el megakernel está tan cerca del modelo `fp32` como el propio BF16 de `transformers` (NLL 12.8998 frente a fp32 12.8995, BF16 12.9024), en decodificación, prefill por lotes, `--hz` y `--kvz`.
- 🧩 Las variantes FP8 / INT8 / INT4 / GGUF ya están cuantizadas: AmaFloat solo comprime BF16.

<a id="nanbeige-dflash2"></a>

#### ⚡ Decodificación especulativa con el modelo de borrador DFlash 2 (T4)

[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) es un generador de borradores por difusión de bloques de 5 capas (1.745 GB → **1.173 GB** como `.amaf`, 67.2 %). Con `--dflash` lee los estados ocultos del modelo objetivo desde el megakernel y propone un bloque de 7 tokens; la verificación de 4 tokens comprueba los 3 primeros. `--spec` (búsqueda en el prompt) y `--dflash` son modos separados, cada uno comparado con la decodificación normal del mismo objetivo:

| Objetivo | Carga de trabajo | Normal | `--spec` (búsqueda en el prompt) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | Chat (colores del cielo) | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | Código (analizador ISO 8601) | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | Matemáticas (dos trenes) | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | Chat | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | Código | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | Matemáticas | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **Cómo leer las cifras.** "tok/verify" son los tokens que produce un paso de verificación (los borradores aceptados más el siguiente token propio del objetivo, 4 como máximo). Un ciclo DFlash en la T4 cuesta unos **18 ms de borrador + 68 ms de verificación** (BF16; 82–87 ms con `--hz`) frente a un paso normal de 53 ms, así que compensa a partir de unos 1.6 tokens por verificación. La búsqueda en el prompt propone gratis y se equilibra en torno a 1.3, valor que solo supera en código y matemáticas. La salida es **idéntica byte a byte** a la decodificación normal en las 6 ejecuciones (y en otras 6 de una compilación anterior), y los borradores coinciden con el generador de referencia en PyTorch de z-lab en el 95 % de las posiciones.

- 📏 Voraz, `--chat`, 400 tokens, `--ctx 2048`, reloj gráfico fijado a 1590 MHz, una ejecución por celda (normal y `--spec` coinciden con una serie anterior de 2 rondas dentro del 1 %). VRAM: 8.4 GB normal, 12.1 GB con el modelo de borrador (BF16). Desde entonces el borrador ya no copia el embedding ni `lm_head`: 10.6 GB con BF16, 7.9 GB con `--hz`.
- 🔩 **Dos arreglos para la T4 lo hicieron posible:** la verificación de 4 tokens de la proyección down del MLP (4 × 10752 entradas BF16, 86 KB) superaba los 64 KB de memoria compartida de la T4, así que los tokens que no caben se preparan en memoria global (las compilaciones de verificación `_xg`, con el mismo orden de suma); y los GEMM BF16 de cuBLAS en `sm_75` (sin tensor cores BF16) iban a 30–55 GB/s, así que los GEMM de 8 filas del modelo de borrador usan un kernel GEMV propio (un borrador 78 ms → 18 ms).
- 🧪 **Una verificación de 8 tokens** (los 7 borradores) produce más tokens por verificación (2.44 / 3.84 / 4.16) pero tarda 108–111 ms en la T4, así que es más lenta en los tres prompts (18.8 / 29.7 / 32.4 tok/s): se mantiene la verificación de 4 tokens.

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini y Phi-3.5-mini

Ambos son decodificadores Phi-3 de 3.8 B (`model_type` `phi3`, `qkv_proj` / `gate_up_proj` fusionadas, `longrope`). [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) tiene atención de consultas agrupadas, RoPE en 96 de sus 128 dimensiones por cabezal y un vocabulario de 200k con embedding compartido. [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) tiene 32 cabezales KV de 96 dimensiones, así que su caché KV ocupa 1.5 GB con contexto 4096.

| Modelo | Variante | Carga | VRAM (total) | Pesos GEMV | Decodificación, tok/s | frente a BF16 | PPL | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | idénticos |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | idénticos |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3 (una ejecución) | | | mismo argmax ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | idénticos |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | idénticos |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0 (una ejecución) | | | idénticos |

¹ Medido antes de 0.3.0, cuando `--kvz` repartía las claves de atención de otra forma (logits a menos de 0.25). Desde 0.3.0 ambos usan el mismo reparto y los logits son idénticos bit a bit ([registro de cambios](../../../CHANGELOG.md)).

- 💾 **`--hz` ahorra 2.1 GB de VRAM** en ambos (pesos GEMV −31 %); `--kvz` reduce la caché KV con contexto 4096 `512 → 406 MiB` (Phi-4-mini) y `1536 → 1222 MiB` (Phi-3.5-mini). La decodificación es un 13–14 % más lenta en la T4, como en los demás modelos: el límite es el flujo Huffman, no la memoria. Ninguno cabe en 4 GB ni con `--hz`, así que ambos se midieron solo en la T4.
- 🧾 **`transformers` 5.27.1 en la misma T4** (BF16, atención eager): el mismo token siguiente (` Paris`) para el prompt por defecto, logits a menos de 0.375 / 0.25 (media 0.045 / 0.058), perplejidad `6.5616` frente a `6.5479` (Phi-4-mini, NLL −0.11 %) y `4.4608` frente a `4.4566` (Phi-3.5-mini, NLL −0.06 %) en los mismos 1023 tokens. El motor usa los factores longrope cortos hasta `--ctx 4096` (por defecto), igual que `transformers` con secuencias así; un `--ctx` mayor usa los factores largos para todo el contexto.
- 📥 Listos para descargar: [AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat), [AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat).

<a id="kvz-t4"></a>

### 🗜️ Caché KV sin pérdidas (`--kvz`) en la T4

Caché BF16 frente a `--kvz`, `--ctx 8192`, un prompt de WikiText-2 de 3255 tokens (prefill por lotes) y después 256 tokens de decodificación. Reloj de SM fijado a 1590 MHz (`nvidia-smi -lgc 1590`); sin fijarlo, la misma ejecución variaba hasta un 35 % entre rondas. Decodificación: ejecutable `95f6fc7`; perplejidad medida de nuevo en `wiki.test.raw` con `cf90abe`.

| Modelo | Caché KV con `--ctx 8192` | Decodificación con ~3.3k de contexto, ms/token | PPL caché BF16 → `--kvz` | Reserva de desbordamiento |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **Cuanto mayor es el modelo, menos cuesta `--kvz`**: la atención es una parte menor del paso, así que decodificar las filas de la caché se pierde entre las lecturas de pesos (+0.4–1.6 % en 7–9B, +15.6 % en Qwen3-0.6B).
- 📦 **La reserva de desbordamiento queda casi vacía** en los cinco modelos (0.67 MiB como máximo, < 0.1 % de la caché): sus filas K/V encajan en el formato de paso fijo. Llama 3.2 y Qwen2.5-7B (7 cabezales q por cabezal KV, así que un cabezal de cada grupo va sin pareja) son familias nuevas para KVZ.
- 🎯 **Perplejidad dentro del 0.2 %**: la caché en sí es exacta bit a bit; la diferencia era el orden de suma de la atención de decodificación repartida. Desde 0.3.0 `--kvz` usa el mismo reparto que la caché normal, así que los logits son idénticos bit a bit (consulta [README](README.md#kvz)).

Decodificación: mediana de 4 rondas, BF16 y `--kvz` intercalados. Perplejidad: prueba de WikiText-2, primeros 1024 tokens en prefill y los 1024 siguientes puntuados (`--ppl-tokens 2048 --ppl-prefill 1024`), así que no es comparable con la columna PPL de arriba.

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B: expertos enrutados en la RAM del host

Qwen4 MoE: 40 capas (Gated DeltaNet + atención dispersa QSA), 4 flujos de hiperconexión, 256 expertos (top 8) + un experto compartido, embeddings de n-gramas. 114 GB en BF16, de los que 64 GB son expertos enrutados. El megakernel mantiene en VRAM todo menos los expertos, y coloca estos capa a capa: en VRAM mientras dure `--expert-vram` (MiB), y el resto en RAM del host fijada en páginas que la GPU lee por PCIe, solo los 8 expertos elegidos por capa y token. Las tablas de n-gramas (~40 GB) no se cargan: las 16 filas que necesita un token se leen del checkpoint mapeado; desde un `.amaf` solo se decodifican los bloques codificados que contienen esas filas.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B en una L40S: RAM del host usada por los expertos enrutados y velocidad de decodificación para las colocaciones de expertos en BF16 y --hz" width="900">
</picture>

**"Presupuesto de RTX 5090"** emula la tarjeta de 32 GB: `--expert-vram 24000` da a los expertos 24000 MiB, y el resto del modelo, la caché y el contexto CUDA llevan el total a ~28 GB.

| Variante | Expertos: VRAM + RAM del host | VRAM (nuestro proceso) | RAM del host (nuestro proceso) | Carga | Decodificación, tok/s | frente a BF16 | PPL | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, presupuesto 5090 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16, presupuesto 5090 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | idénticos |
| safetensors → `--hz`, presupuesto 5090 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | idénticos |
| `.amaf` → `--hz`, presupuesto 5090 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | idénticos |
| `.amaf` → `--hz`, VRAM llena (85 % de los expertos) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | idénticos |
| `.amaf` → `--hz`, todos los expertos en la RAM del host | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | idénticos |

- 🗜️ **Los expertos se comprimen al 73 %**: 44920 MiB en lugar de 61440 MiB. Con el mismo presupuesto de VRAM son 17 GB menos de RAM del host (en un equipo de 64 GB: caché KV para ~800k tokens más a ~20 KB por token, ya que QSA lee solo los ~2k tokens elegidos en cada paso) y una decodificación un 45 % más rápida, porque cruzan menos bytes por PCIe.
- 🔌 **El límite son las lecturas por PCIe.** Los GEMV de expertos en la RAM del host ocupan la mayor parte del paso; las lecturas sin copia alcanzan unos 10 GB/s de los 25 de PCIe 4.0 (`AMAF_Q4_PROFILE=1` imprime el tiempo por operación). Con el 85 % de los expertos en VRAM, el mismo modelo decodifica a 42.6 tok/s.
- 📄 **`.amaf` → `--hz` va tan rápido como safetensors → `--hz`**: leer las filas de n-gramas del archivo codificado no tiene un coste medible. `.amaf` → BF16 carga 13 s más lento (decodifica al cargar).
- 💬 **El chat** (`--chat`, sin razonamiento) responde con coherencia; p. ej. "Explain in two sentences why the sky is blue." da la explicación de la dispersión de Rayleigh en dos frases.

### ⚡ Caché de expertos: `--expert-cache`

Con `--expert-cache` la VRAM de expertos se convierte en una caché de los usados más recientemente. Tras cada token el host lee con qué frecuencia se eligió cada experto (recuentos con decaimiento) y copia a VRAM por DMA (~2.5x más rápido que las lecturas sin copia) hasta 32 expertos calientes en un flujo secundario, en lugar de los más fríos. Las copias se hacen durante el token siguiente y se usan a partir del posterior. Una conversación sigue eligiendo los mismos pocos expertos, así que la caché pronto contiene la mayoría.

**En CUDA cada experto se guarda una sola vez**, en VRAM o en la RAM del host: el que entra en VRAM cambia de sitio con el que sale. Antes la RAM del host tenía una copia de todos (sigue siendo así en Vulkan y Metal, y en CUDA con `AMAF_EC_COPIES=1`).

L40S, `.amaf` → `--hz`, un mismo ejecutable y un mismo contenedor, el prompt de chat de abajo, 400 tokens:

| VRAM de expertos | RAM del host, una sola copia | RAM del host, copias de todos | Decodificación, una sola copia | Decodificación, copias de todos |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB, prompt de 2337 tokens | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 **La mitad de RAM del host con un presupuesto de 24 GB**, a cambio de un 0–3 % de la velocidad de decodificación. Con 10500 MiB los logits de los 400 tokens son idénticos bit a bit. El prompt de 2337 tokens tarda 3.0 s en vez de 2.8 s. Una primera ejecución, con la caché de disco fría para las filas de n-gramas, decodificó a 48.1 tok/s y no se incluye.
- ↔️ Los expertos expulsados cruzan PCIe en sentido contrario mientras entran los nuevos. 64 huecos libres a cada lado (~1 % de los expertos) contienen las copias en tránsito.

Las mediciones de abajo son de la versión que guardaba copias de todos los expertos.

L40S, presupuesto 5090 (`--expert-vram 24000`), `.amaf` → `--hz`, `--chat` con *"Write a detailed technical explanation of how a CPU cache hierarchy works, with code examples in C."*, 400 tokens, 2 rondas, variantes intercaladas:

| Colocación | Expertos: VRAM + RAM del host | RAM del host (nuestro proceso) | Selecciones servidas desde VRAM | Decodificación, tok/s | frente a la estática | Texto |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| Estática: capas enteras en VRAM | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998 (caché) + 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | idénticos |

La caché también aprende del prompt: cada 16 tokens de prompt (`AMAF_EC_PREFILL`) lee los recuentos y copia expertos, así que la respuesta empieza con la caché caliente y el propio prompt va más rápido (Qwen4 procesa el prompt token a token). Misma configuración, un prompt de 2146 tokens (los primeros 6000 caracteres del README de este proyecto y después *"Summarize the document above in detail, section by section."*), 400 tokens, 2 rondas:

| Colocación | Prompt, s | Prompt, tok/s | Decodificación, tok/s | Selecciones servidas desde VRAM | Texto |
| :--- | ---: | ---: | :--- | ---: | :--- |
| Estática: capas enteras en VRAM | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`, sin aprender del prompt | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | idénticos |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | idénticos |

- 🎯 **La caché se calienta en ~100 tokens.** Al reproducir la traza de enrutamiento: ~80 % de aciertos en los primeros 100 tokens, ~95 % después. 5701 expertos copiados durante los 400 tokens (~14 por token, ~60 MiB).
- 💾 **El precio era la RAM del host**: 44920 MiB, 23.6 GB más que con la colocación estática. En CUDA ahora son 22217 MiB, más o menos lo mismo que la colocación estática (tabla de arriba).
- ✅ **Misma salida**: la colocación solo cambia de dónde se leen los bytes. El texto de 400 tokens es idéntico al de la ejecución estática.
- 🎛️ Ajustes (variables de entorno): `AMAF_EC_SWAPS`, copias por token (32); `AMAF_EC_DECAY`, decaimiento de los recuentos por token (0.95); `AMAF_EC_MARGIN`, cuánto más caliente debe estar un experto nuevo que el expulsado (0.5). `AMAF_EC_COPIES=1` guarda una copia de cada experto en la RAM del host. `AMAF_Q4_ROUTES=file` escribe el enrutamiento de cada paso.


📥 Listo para descargar: [AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B: precisión completa en 48 GB

Muse Glimmer 1.5 (`muse_glimmer`, decodificador de texto): denso, 52 capas con hidden 6656, 39 capas RoPE de ventana deslizante (2048) y 13 capas NoPE globales, GQA 32 / 2 con una compuerta sigmoide por canal en la salida de atención, normas q / k sin pesos (q multiplicada por 3.87), normas sándwich `(1 + w)`, una norma sin pesos en los embeddings, logits multiplicados por 0.196 bajo un softcap de 20. 59.6 GB en BF16, de los que 53126 MiB están en las matrices del decodificador de texto: con la caché KV y el contexto CUDA, BF16 necesita una tarjeta de 80 GB. Con `--hz` las matrices ocupan 36343 MiB y el modelo funciona en una de 48 GB. Las cifras de abajo son de CUDA; `--backend vulkan` / `metal` ejecutan el mismo modelo (comprobado en modelos Muse Glimmer aleatorios pequeños frente a CUDA y `transformers`; el propio 30B aún no se ha ejecutado en una GPU Vulkan ni en un Mac).

NVIDIA A100-SXM4 80 GB y L40S 48 GB (Modal), controlador 620.70, CUDA 12.8; decodificación: lote 1, voraz, prompt por defecto, 400 tokens, 3 rondas, variantes intercaladas.

| GPU | Variante | VRAM (en uso) | Carga | Decodificación, tok/s | frente a BF16 | PPL | Logits frente a BF16 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | idénticos |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | idénticos |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | idénticos |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53 (1 ronda) | −12.7 % | — | idénticos |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16 no cabe | 4.8882 | |

- 💾 **16064 MiB menos de VRAM** con los mismos logits: el paso de una GPU de 80 GB a una de 48 GB (L40S, RTX 6000 Ada, A6000) para el modelo sin cuantizar.
- 🧮 **En la A100 `--hz` es un 4 % más lento.** Su HBM de 2 TB/s lee los 53 GB de pesos BF16 tan rápido que la decodificación Huffman cuesta más que los bytes que ahorra (25.8 tok/s es el 70 % del límite de la A100 para 53 GB por token). Con memoria más lenta la balanza se inclina al otro lado, como en los modelos más pequeños de arriba.
- 🔁 **PPL 4.8861 en la A100, 4.8882 en la L40S**: en una misma GPU BF16 y `--hz` suman en el mismo orden; entre GPU distintas cambia el reparto del trabajo entre los SM.
- 🗜️ `--kvz`: caché KV 208.0 → 175.5 MiB con el contexto por defecto de 4096 (0.84×), logits idénticos, ninguna fila desbordada.
- ✅ Comprobado frente a `transformers` 5.28.0.dev0 (BF16, A100) con el checkpoint real: perplejidad 4.8935 frente a 4.8861 en los mismos 1023 tokens (0.1 % de NLL), los mismos 4 tokens siguientes más probables del prompt por defecto, logits de la última posición a menos de 0.020 de media (máx. 0.19). En modelos Muse Glimmer aleatorios pequeños (`scripts/make_tiny_muse.py`, hidden 512 y 6656) el megakernel está tan cerca del modelo `f32` de `transformers` como el propio BF16 de `transformers`.
- 💬 `--chat` genera la plantilla propia del modelo (el mismo texto que `apply_chat_template` de `transformers`); con el esfuerzo de razonamiento por defecto (`xhigh`) el modelo razona en privado antes de responder.
- Los fragmentos `.amaf` contienen el checkpoint completo, incluido el codificador de percepción; el megakernel carga solo el decodificador de texto.

📥 Listo para descargar: [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B: cuatro bucles en una T4

NVIDIA Nemotron-Labs-Dory2.0-4B (`dory2`): 52 capas de un solo bloque con hidden 3072, de las que las 24 centrales se ejecutan hasta cuatro veces por token con pesos compartidos. Con 4 bucles son 124 pasadas de bloque: 56 de Gated DeltaProduct, 53 de MLP ReLU² y 15 de atención. Cada pasada tiene su propio estado recurrente o caché KV y su propia modulación.

Tesla T4 16 GB (Colab gratuito), controlador 580.82, relojes fijados a 1590 MHz; lote 1, voraz, un prompt de chat, 177 tokens (el modelo se detiene solo), 5 ejecuciones por variante, intercaladas, desde el `.safetensors` original.

| Variante | VRAM (en uso) | Matrices | Carga | Decodificación, tok/s (mediana, rango) | frente a BF16 | Logits frente a BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | idénticos |

| Bucles (`AMAF_LOOPS`, `--hz`, una ejecución) | 1 | 2 | 3 | 4 (por defecto) |
| :--- | ---: | ---: | ---: | ---: |
| Decodificación, tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 Cómo leer las cifras

- 💾 **`--hz` ahorra 2176 MiB, no tiempo.** En la T4 es un 23 % más lento que BF16, así que úsalo cuando falte memoria: una tarjeta más pequeña, u otro modelo en la misma GPU. BF16 cabe tal cual en una tarjeta de 16 GB.
- 🔁 **Con menos bucles va más rápido.** El modelo está entrenado para entre 1 y 4 bucles, y NVIDIA recomienda dos como punto de partida: `AMAF_LOOPS=2`. Su [ficha](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) compara la calidad; nosotros solo medimos la velocidad.
- 📥 **Prefill por lotes:** un prompt de 1956 tokens tarda 16.1 s con `--hz` (15.8 s en BF16) en lugar de 172 s token a token, ×10.7.
- ✅ **Comprobado frente a llama.cpp** (el pull request abierto de Dory, GGUF BF16, CPU) con el 4B a 4 bucles: el mismo token siguiente en 39 de 41 posiciones, KL media 8.8e-4. El motor mantiene las activaciones en BF16 y llama.cpp redondea otros valores, así que difieren las últimas cifras.
- 🧱 Solo CUDA en una GPU. Todavía no: `--kvz`, decodificación especulativa, `--offload`, Vulkan, Metal.

📥 Listo para descargar: [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).

<a id="size-on-disk"></a>

## 📦 Tamaño en disco

`amafloat compress` y después `amafloat verify`: todos los archivos se decodifican al `.safetensors` original, byte a byte.

| Modelo | `.safetensors` | `.amaf` | Proporción | Decodificación de `verify` |
| :--- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 723.7 MB | 486.9 MB | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 988.1 MB | 664.6 MB | 67.3 % | 0.76 s |
| Qwen3-0.6B | 1503.3 MB | 1015.0 MB | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 1746.9 MB | 1177.3 MB | 67.4 % | 0.81 s |
| LFM3-1.7B | 3457.6 MB | 2324.7 MB | 67.2 % | 1.70 s |
| Gemma-4-E2B-it ³ | 10246.6 MB | 6869.1 MB | 67.0 % | 12.19 s |
| Qwen2.5-7B-Instruct | 15.231 GB | 10.257 GB | 67.3 % | |
| Qwen3-8B | 16.382 GB | 11.088 GB | 67.7 % | |
| Qwen3.5-9B | 19.306 GB | 12.938 GB | 67.0 % | |
| SenseNova-Loop-9B (12 archivos) | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B (2 fragmentos) | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B (2 fragmentos) | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct (2 fragmentos) | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct (2 fragmentos) | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B (33 fragmentos) | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B (12 fragmentos) | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ En la máquina virtual T4 de Colab (2 núcleos de CPU); ² en Modal (16 vCPU); los demás tiempos son del portátil.

³ Antes de que se detectara la [cuantización oculta](hidden-quantization.md): sus torres de audio y visión están cuantizadas, y `compress` escribe ahora 6.494 GB (63.4 %).

El archivo de Gemma 4 incluye las torres de visión y audio, y los fragmentos de Muse Glimmer el codificador de percepción; el megakernel solo carga de ellos el decodificador de texto.

<a id="quality"></a>

## 🔍 Calidad

- ✅ **RTX 3050, todos los modelos que caben en BF16** (SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B): con `--hz` y con `.amaf` → BF16 los logits de la última posición coinciden bit a bit con los de la ejecución BF16, y la perplejidad de `--hz` es igual a la de BF16.
- ✅ **Qwen4-35B-A3B**: todas las variantes dan los logits de BF16 bit a bit y la misma perplejidad. La implementación de referencia en CPU (`qwen4.rs`, comprobada frente a `transformers` en un Qwen4 aleatorio pequeño: media de
  |diff| de los logits 0.005 frente a fp32, igual que el propio BF16 de `transformers`) difiere del megakernel
  en 0.11 de media (máx. 0.73) tras 40 capas con distinto orden de suma, con el mismo argmax.
- 🔬 **Gemma-4-E2B-it** no tiene una ejecución BF16 en una tarjeta de 4 GB con la que comparar. El megakernel se comprobó frente a una implementación independiente en NumPy `f32` del modelo de `transformers`: los mismos 5 tokens siguientes más probables en prompts de prueba, logaritmos de probabilidad dentro del redondeo BF16 de los logits, y perplejidad 93.6 frente a 93.2 en los mismos 64 tokens (del archivo WikiText-2 anterior, consulta [Metodología](#methodology)). La alta perplejidad en WikiText (62.23) se debe a que un checkpoint ajustado con instrucciones puntúa texto sin formato, no al kernel.
- 🔬 **T4, modelos de 7–9B**: cada fragmento `.amaf` se verificó byte a byte, y `--hz` desde el `.amaf` da los mismos logits que `--hz` desde el `.safetensors` original. Qwen3.5-9B usa cabezales DeltaNet agrupados (32 cabezales de valor sobre 16 de clave); la misma ruta del kernel se comprobó en Qwen3.5-4B, que tiene la misma agrupación y cabe en BF16, frente a `transformers` en la T4: los mismos 5 tokens siguientes más probables, logits a menos de 0.16 (redondeo BF16 con logits ~18), perplejidad 6.4536 frente a 6.4487 (`transformers` 5.27.1) en los mismos 1023 tokens.

<a id="methodology"></a>

## 🧪 Metodología

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **Dónde** | portátil local | Colab gratuito | Modal | Modal |
| **Controlador, CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU, RAM del host** | | 2 núcleos, 12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **Rondas** | 3, variantes intercaladas | 3 (Qwen3.5-9B: 1), dispersión < 2.5 % | 3, variantes intercaladas | 3, variantes intercaladas |

- **Decodificación**: lote 1, voraz, prompt por defecto, 400 tokens (`--ignore-eos`). Media, con mín.–máx. entre paréntesis. En la RTX 3050 la GPU se enfría hasta 55 °C antes de cada ejecución (90 s como máximo, su mínimo en reposo es ~56 °C): la GPU del portátil pierde ~10 % de velocidad en caliente. La batería de la RTX 3050 se ejecutó por última vez el 2026-12-18 (`fad432e`).
- **Perplejidad**: prueba de WikiText-2 tal como se publicó (`wiki.test.raw` de wikitext-2-raw-v1, SHA-256 `173c87a5…7dd08`, el archivo que puntúa llama.cpp), primeros 1024 tokens, 1023 puntuados (`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024`; `scripts/benchmark.py --ppl wikitext2` lo descarga y lo comprueba). Hasta el 2026-12-19 la batería usaba una copia de la misma partición de prueba con los artículos en otro orden (el mismo texto, otros primeros 1024 tokens); todas las perplejidades de esta página se midieron de nuevo en `wiki.test.raw` (T4: Colab, `cf90abe`; L40S: Modal), y las cifras de decodificación y VRAM no cambian.
- **Logits**: logits de la última posición del prompt por defecto, comparados con la ejecución BF16 desde safetensors (`--dump-logits` / `--ref-logits`). En Qwen4 la ejecución BF16 usa la misma colocación de expertos.

<a id="reproduce"></a>

## 🔁 Reproducir

```bash
cargo build --release
amafloat compress models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat verify   models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat-run --model models/qwen3-0.6b --max-tokens 400 --ignore-eos                                            # safetensors -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --max-tokens 400 --ignore-eos       # .amaf -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --max-tokens 400 --ignore-eos  # .amaf -> --hz
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
```

Qwen4-35B-A3B:

```bash
amafloat compress Qwen4-35B-A3B/model-00001-of-00033.safetensors amaf/model-00001-of-00033.amaf     # each shard
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --max-tokens 400 --ignore-eos  # experts beyond 24000 MiB in host RAM
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --expert-cache --chat --prompt "..." --max-tokens 400 --ignore-eos  # expert cache
```

Para medir tu propia GPU o CPU con un comando, consulta [las pruebas de la comunidad](community-benchmarks.md).

Los gráficos se dibujan a partir de [`assets/benchmarks.json`](../../assets/benchmarks.json) con `python3 scripts/render_benchmarks.py` (solo biblioteca estándar). Cambia a la vez las cifras de ese archivo y las de las tablas de arriba: la CI ejecuta el script con `--check`, que falla cuando un gráfico o una tabla ya no coincide con el JSON.

---

⬅️ [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [🌐 Todos los idiomas](../README.md) · [Pruebas de la comunidad](community-benchmarks.md) ➡️
