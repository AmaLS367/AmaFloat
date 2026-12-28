🌐 [English](../../../docs/varbit-and-8bit.md) · [Русский](../ru/varbit-and-8bit.md) · [简体中文](../zh-CN/varbit-and-8bit.md) · [日本語](../ja/varbit-and-8bit.md) · [한국어](../ko/varbit-and-8bit.md) · **Español** · [Português (Brasil)](../pt-BR/varbit-and-8bit.md) · [Français](../fr/varbit-and-8bit.md) · [Deutsch](../de/varbit-and-8bit.md) · [Italiano](../it/varbit-and-8bit.md) · [Türkçe](../tr/varbit-and-8bit.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · **Cualquier ancho de bits y 8 bits** · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../varbit-and-8bit.md), prevalece el original.

---

# 🔢 Cualquier ancho de bits e inferencia de 8 bits

La codificación de entropía sin pérdidas de AmaFloat no se limita a `BF16` de 16 bits: maneja **cualquier ancho de bits de 1 a 64** (`4`, `8`, `12`, `16`, `24`, `32`, `64`, ...). El contenedor `.amaf` los comprime todos, y los GEMV de CPU y CUDA decodifican al vuelo pesos de 8 bits (`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), 16 bits (`BF16`, `F16`) y 32 bits (`F32`).

[Cómo funciona](#how-it-works) · [Compresión](#compression) · [Inferencia en GPU](#gpu-inference) · [Microprueba de kernels](#kernel-microbenchmark) · [Análisis](#analysis)

<a id="how-it-works"></a>

## ⚙️ Cómo funciona

### 1. Códec universal de ancho de bits (`amafloat-core::varbit`, `.amaf` v2 y posteriores)

- **Planos con el MSB primero.** Cada valor de `W` bits (`1..=64`) se divide de MSB a LSB en planos de 8 bits como máximo: `8 → [8]`, `12 → [8, 4]`, `16 → [8, 8]`, `32 → [8, 8, 8, 8]`, `64 → 8 × [8]`.
- **Un modo por plano.** Para cada plano el codificador cuenta las frecuencias de los símbolos y elige la representación sin pérdidas más pequeña:

  | Modo | Cuándo | Contenido |
  | :--- | :--- | :--- |
  | `Constant` | todos los valores idénticos | 0 bytes; elimina los bytes bajos a cero de `F32` / `I32` / `I64` ampliados |
  | `Huffman` | distribución sesgada | Huffman canónico de longitud limitada (`MAX_LEN = 12`), cortado en bloques `block_size` independientes en límites de palabra `u32` para decodificar en paralelo |
  | `Raw` | entropía demasiado alta para ganar | valores exactos empaquetados por bits |

- **Contenedor.** `amafloat analyze`, `compress`, `decompress` y `verify` manejan todos los dtype estándar de `.safetensors` (`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`) y siguen leyendo los archivos `.amaf` v1.

### 2. `LB = 8 / 10 / 12`, elegido por matriz para el GEMV

En la disposición `HgemvLayout` / `Hgemv8Layout`, entrelazada por warps, `hgemv::choose_lb(&hist)` elige **por matriz** el límite de longitud de código Huffman `LB`:

| Pesos | `LB` | LUT | Símbolos por comprobación de recarga | Por qué |
| :--- | ---: | ---: | ---: | :--- |
| `BF16` de 16 bits | 8 | 256 entradas | 4 | el más rápido |
| `FP8` / `INT8` de 8 bits | 10 | 1024 entradas | 3 | un alfabeto denso de 256 símbolos choca con el límite de Kraft en `LB = 8` ($2^8 = 256$) y se queda en 8 bits/símbolo (100 % del tamaño); `LB = 10` conserva casi toda la reducción (+0.6–1.3 pp de tamaño frente a `LB = 12`) y decodifica ~15 % más rápido |
| 8 bits, muy sesgado | 12 | 4096 entradas | 2 | solo cuando `LB = 12` ahorra otro > 2 % sobre `LB = 10` |

`hgemv8_lb8`, `hgemv8_lb10` y `hgemv8_lb12` se compilan en el mismo PTX (`kernels/hgemv.cu`) y se eligen en ejecución según el `lb` de cada matriz, así que los pesos de 16 y 8 bits conviven sin recompilar. Con `LB = 10` los 8 pesos de un bloque se decodifican en grupos de 3, 3, 2; el flujo de bits en sí no depende de la agrupación. Los decodificadores de Vulkan, Metal y CPU admiten los tres.

## 📊 Pruebas de rendimiento

Todas las mediciones: **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB, `sm_86`, límite de 40 W). Los modelos de 8 bits se crearon a partir de los pesos BF16 originales con cuantización absmax simétrica por fila (`I8` y OCP `F8_E4M3`) y escalas `F32` por fila (`*_scale`); los tensores 1D de normas / sesgos se dejan como están.

<a id="compression"></a>

### 🗜️ 1. `.safetensors` → `.amaf` sin pérdidas (modelos de 8 bits)

| Modelo | Formato de 8 bits | Origen | `.amaf` | Proporción | Bits / peso | Ida y vuelta |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | idéntico bit a bit (734/734 tensores, 2.39 GB/s) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | idéntico bit a bit (734/734 tensores, 2.45 GB/s) |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | idéntico bit a bit (440/440 tensores, 1.41 GB/s) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | idéntico bit a bit (440/440 tensores, 1.59 GB/s) |

- **`FP8 (F8_E4M3)`** se reduce otro **17.2–17.4 %** además de la cuantización de 8 bits (6.61–6.63 bits/peso): su exponente de 4 bits está muy sesgado.
- **`INT8 (I8)`** se reduce otro **11.0–11.7 %** (7.07–7.13 bits/peso).
- Los tensores de escala `F32` de los mismos checkpoints se comprimen al **43–71 %**.

<a id="gpu-inference"></a>

### ⚡ 2. Inferencia en GPU de extremo a extremo (`amafloat-run`, Qwen3.5-0.8B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/8bit-benchmarks-dark.svg">
  <img src="../../assets/8bit-benchmarks-light.svg" alt="Qwen3.5-0.8B en una RTX 3050: VRAM de pesos GEMV y velocidad de decodificación para BF16, FP8 E4M3 e INT8, normal y con AmaFloat --hz" width="900">
</picture>

Prompt `"The capital of France is"`, voraz, 64 tokens, media de 3 rondas intercaladas (2026-12-18). Los pesos de 8 bits usan la ruta por operación con CUDA Graphs (`--no-mega`); BF16 `--hz` solo funciona en el megakernel persistente, así que las filas BF16 muestran ambas rutas.

| Modo | Pesos GEMV | VRAM del proceso | VRAM libre | Decodificación | Salida |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** (por operación) | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.` (idéntico) |
| **BF16** (megakernel) | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.` (idéntico) |
| **BF16 + `--hz`** (megakernel, `lb=8`) | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.` (idéntico) |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.` (idéntico) |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.` (idéntico) |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.` (idéntico) |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.` (idéntico) |

<a id="kernel-microbenchmark"></a>

### 🔬 3. Microprueba de kernels CUDA por matriz

`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=10` (por defecto):

| Matriz | Forma | Comprimido | `pgemv8` (normal) | `hgemv8_lb10` (Huffman) | Discrepancias |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 Análisis y siguiente paso

- ✅ **Exacto.** Las 7 ejecuciones de extremo a extremo dan la misma salida voraz, y `hgemv8_lb10` coincide con `pgemv8` con **0 discrepancias** en todas las matrices.
- 💾 **VRAM.** En `FP8 E4M3` AmaFloat ahorra **96 MiB** de VRAM activa en un modelo de 0.8B (~0.5–0.9 GiB en modelos FP8 de 4B–7B), sin más pérdida que la del propio FP8.
- 🐢 **Por qué 8 bits con Huffman es más lento que 8 bits normal:**
  1. 8 bits normal (`pgemv8`) ya reduce a la mitad el tráfico de memoria de BF16 (~167 tok/s).
  2. Los códigos más largos exigen más recargas: `LB = 12` comprueba cada 2 símbolos, `LB = 10` cada 3, `LB = 8` cada 4.
  3. La decodificación está limitada por la ALU / memoria compartida: incluso `LB = 8` (4 símbolos por recarga, sin ganancia de tamaño) alcanza solo x0.77–0.87 de `pgemv8`.
- ⚡ **LUT fusionada (hecho).** Cada entrada `u32` de la LUT contiene ahora el valor decodificado y la longitud del código (`bf16_bits << 16 | len`, exacto para todos los formatos de 8 bits), así que un peso cuesta una lectura de memoria compartida en lugar de dos dependientes (`lut` → `val_lut`). La velocidad del kernel frente a `pgemv8` pasó de x0.50–0.60 a **x0.59–0.67** (0 discrepancias); Qwen3.5-0.8B FP8 `--hz` decodifica a 111 tok/s frente a 163 tok/s normal.
- 🚀 **`LB = 10` (hecho).** 3 símbolos por comprobación de recarga en lugar de 2: velocidad del kernel x0.67–0.79 de `pgemv8` (CUDA, LUT fusionada incluida), x0.58–0.62 en Vulkan (antes x0.45 con `LB = 12`); Qwen3.5-0.8B `--hz` decodifica a **125 tok/s** (FP8 e INT8), frente a 167 / 165 tok/s normal, con la misma salida. `LB = 10` cede un poco de tamaño (FP8 `627.0 → 634.9 MiB` de pesos GEMV frente a `LB = 12`). Las tablas de arriba incluyen ambos cambios.

Los gráficos se dibujan a partir de [`assets/benchmarks.json`](../../assets/benchmarks.json) con `python3 scripts/render_benchmarks.py`; la CI lo ejecuta con `--check`, que falla cuando un gráfico o una tabla de arriba ya no coincide con el JSON.

---

⬅️ [Cuantización oculta](hidden-quantization.md) · [🌐 Todos los idiomas](../README.md) · [Pruebas de modelos](model-benchmarks.md) ➡️
