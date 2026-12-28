🌐 [English](../../../docs/hidden-quantization.md) · [Русский](../ru/hidden-quantization.md) · [简体中文](../zh-CN/hidden-quantization.md) · [日本語](../ja/hidden-quantization.md) · [한국어](../ko/hidden-quantization.md) · **Español** · [Português (Brasil)](../pt-BR/hidden-quantization.md) · [Français](../fr/hidden-quantization.md) · [Deutsch](../de/hidden-quantization.md) · [Italiano](../it/hidden-quantization.md) · [Türkçe](../tr/hidden-quantization.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · **Cuantización oculta** · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../hidden-quantization.md), prevalece el original.

---

# 🕵️ Cuantización oculta: pesos cuantizados distribuidos como BF16 / F32

Muchos checkpoints del Hub parecen `BF16` o `F32` normales, pero no lo son: se cuantizaron (GPTQ, QAT, FP8, MXFP4) y después se **descuantizaron** a un dtype ancho antes de subirlos, o un modelo `BF16` se guardó como `F32`. Cada valor sigue siendo exactamente `bf16(code × scale)` o un valor `BF16` rellenado hasta 32 bits, así que la mayoría de los bits almacenados no aportan información.

AmaFloat encuentra estos pesos **automáticamente, sin metadatos**, y los guarda como lo que son en realidad: códigos pequeños más escalas compartidas. La decodificación reconstruye cada valor bit a bit, tanto en disco (`.amaf` v4) como en VRAM (`amafloat-torch`).

> [!NOTE]
> Las pruebas en GPU de modelos completos para checkpoints de más de 4 GB están pendientes; las cifras de aquí son de archivos enteros en disco, tensores sueltos extraídos de checkpoints grandes y modelos pequeños ejecutados en una RTX 3050 Laptop GPU (4 GB).

[Qué encuentra](#what-it-finds) · [Resultados en disco](#results-on-disk) · [Resultados en VRAM](#results-in-vram) · [Por dentro](#under-the-hood) · [Limitaciones](#limitations) · [Reproducir](#reproduce)

<a id="what-it-finds"></a>

## 🔎 Qué encuentra

| Caso | Visto en | Cómo se guarda |
| :--- | :--- | :--- |
| **Códigos enteros × escala** por fila, columna o grupo de 32 / 64 / 128 (simétricos o con punto cero, int2 … int8) | Torres de audio / visión de Gemma 4 E2B, UNet de difusión GPTQ, checkpoints QAT int4 | `row_int`, `col_int`, `group_int` |
| **FP8 E4M3 × escala** por bloque de 128 × 128 o por fila | Checkpoints FP8 descuantizados a BF16 (estilo FP8 de DeepSeek / Qwen) | `tile_e4m3`, `row_e4m3` |
| **FP4 E2M1 × 2^e** por cada 32 pesos a lo largo de una fila o hacia abajo en una columna | Checkpoints MXFP4 / NVFP4 descuantizados a BF16 (gpt-oss) | `group_e2m1`, `tile_e2m1` |
| **Valores BF16 guardados como F32** (los 16 bits bajos son cero) | Transformer de Z-Image-Turbo | `f32_wide+…` (las mitades altas pasan por todos los códecs BF16) |
| **Valores FP16 guardados como F32** | Whisper, CLIP (en VRAM) | decodificados directamente a F32 en `amafloat-torch` |

Los pesos `BF16` normales se dejan al códec Huffman habitual (`bf16_hi_huff`). El detector solo cambia cuando la rejilla es más pequeña y se decodifica con exactitud. Con pesos entrenados reales nunca se activa: LFM3-1.7B y Qwen3.5-0.8B no cambian, y el decodificador `F32` de taesd se deja como está.

<a id="results-on-disk"></a>

## 🗜️ Resultados en disco (`.safetensors` → `.amaf`)

**Ahorro** es la parte del archivo original que desaparece (más alto es mejor).

### Archivos enteros

| Modelo | Qué se esconde dentro | Original | Antes (Huffman) | **Con detección** | **Ahorro** | Ida y vuelta |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | torre de audio int2 / int4 por fila, torre de visión int8 por fila (232 tensores) | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | idéntico bit a bit |
| **EdgeDiffusion UNet** (SD-Turbo, GPTQ) | 107 capas int8 + 45 int4, grupos de 128 con puntos cero: encontradas las 152 | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | idéntico bit a bit |
| Transformer de **Z-Image-Turbo**, fragmento 3/3 | `BF16` guardado como `F32` (98 tensores, mitades bajas 100% a cero) | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | idéntico bit a bit, 98/98 |
| LFM3-1.7B | nada (control) | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | nada (control) | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### Tensores sueltos de checkpoints totalmente cuantizados

| Checkpoint | Tensor | Encontrado | BF16 | Huffman | **Rejilla** | **Ahorro** | Excepciones |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj` (la atención no está cuantizada) | — | 2.9 MB | Huffman | — | — | — |

Dentro de las torres de Gemma 4 E2B: las filas int2 cuestan **1.9–2.0 b/w** (Huffman: ~10.5), las int4 **~3.6**, las int8 **~6.35** (Huffman: 10.8); 0–0.08% de excepciones.

**Cómo leer las cifras**

- 🧩 **Los modelos cuantizados en parte ganan unos puntos.** Gemma 4 E2B solo cuantizó sus codificadores de audio y visión (~1 GB de 10); el modelo de lenguaje es `BF16` normal con el ~33% habitual. En EdgeDiffusion la mayoría de las capas son int8, que necesita unos 8 bits.
- 🚀 **Los modelos totalmente cuantizados son los que más ganan.** Cuando todas las matrices proceden de un checkpoint int4 / FP4 / FP8 descuantizado, el ahorro salta del ~33% al **57–71%**: el archivo se reduce más o menos al tamaño del modelo cuantizado original y aun así restaura los bytes `BF16` exactos.
- 📦 **`BF16` guardado como `F32`** ya ocupaba ~66% menos con el códec por planos (las mitades bajas a cero no cuestan nada). `f32_wide` solo se activa cuando supera estrictamente a `var_bit` (por ejemplo, con excepciones en la mitad baja o una rejilla en las mitades altas), mientras que el BF16-en-F32 simple con 0 excepciones sigue siendo `.amaf` v3. Su ganancia en VRAM se muestra más abajo.
- ✅ **Todos los archivos se verifican.** Cada rejilla se decodifica de vuelta y se compara antes de escribirla; en cada lectura se comprueba un CRC-32 por tensor.

<a id="results-in-vram"></a>

## 🎮 Resultados en VRAM (`amafloat-torch`)

`amafloat.compress(module)` acepta ahora también pesos `F32` y `FP16` y encuentra las rejillas por sí solo. Los pesos `F32` que contienen valores `BF16` / `FP16` se decodifican **directamente a `F32`**, así que el modelo sigue calculando en su propia precisión y sus salidas son **idénticas bit a bit**. Los pesos de rejilla viven en VRAM como códigos empaquetados de 2 / 4 / 8 bits más escalas, y un kernel de descuantización reconstruye el peso exacto justo antes de cada capa.

### Modelos completos (RTX 3050 Laptop GPU, 4 GB)

| Modelo | Pesos | Pesos de base → AmaFloat | VRAM máxima | Tiempo de la pasada forward | Salida |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | Valores `FP16` en `F32` (219 capas) | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **idéntico bit a bit** |
| **whisper-tiny** | Valores `FP16` en `F32` (69 capas, embedding compartido) | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **idéntico bit a bit** |
| **Qwen3-0.6B** | `BF16` (197 capas, embedding compartido) | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **idéntico bit a bit** |
| taesd (control) | `F32` auténtico | sin tocar | 273 = 273 MiB | 47.6 ≈ 47.3 ms | idénticos |

### Una capa, tensores reales: decodificación + GEMM frente a un GEMM `BF16` normal

| Tensor | Guardado como | VRAM (BF16 → Huffman → **rejilla**) | Decodificación | 4096 tokens (GEMM) | 1 token (GEMV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| `down_proj` de un experto de gpt-oss-20b | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

Las salidas son idénticas bit a bit a las de la capa `BF16` en todas las filas de ambas tablas.

**Cómo leer las cifras**

- 🎯 **La difusión ejecuta GEMM, y ahí la decodificación se esconde.** Con 4096 tokens una decodificación cuesta 0.12–0.19 ms frente a un GEMM de 4–5 ms: **1.01–1.03×** la capa normal (Huffman: 0.98–1.04×), mientras que el peso de rejilla ocupa **3× menos VRAM que `BF16`** y hasta 2.3× menos que Huffman.
- 🧮 **Los modelos `F32` tienen el mayor recorte de VRAM.** CLIP-L sigue calculando en `F32` con un 46% menos de memoria para pesos. En Z-Image-Turbo (24.6 GB de pesos `F32`) esto supone más o menos 8.4 GB en VRAM (aún sin ejecutar de extremo a extremo).
- 🐢 **Procesar un token cada vez todavía no es el objetivo.** Decodificar un peso entero antes de un GEMV de un solo token cuesta 2.4–2.6×. La decodificación de LLM necesita leer los códigos dentro del propio GEMV (el megakernel del motor lo hace con los pesos Huffman); un GEMV de rejilla fusionado es el siguiente paso.

<a id="under-the-hood"></a>

## 🔧 Por dentro

### El códec de rejilla (`amafloat-core::rowint`)

Cada valor se reconstruye como

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

con una multiplicación IEEE `f32` y redondeo al par más cercano, la misma regla en la CPU y en el kernel CUDA. `value(code)` es el entero `code + base` (base = `code_min`, o un desplazamiento `i16` por unidad para grupos GPTQ asimétricos), o una entrada de un libro de códigos en coma flotante (FP8 E4M3: 256 patrones; FP4 E2M1: 16).

- **Las unidades son teselas de la matriz.** Fila (`1 × cols`), columna (`rows × 1`), grupo (`1 × g`, g = 32 / 64 / 128, con un último grupo más corto cuando g no divide la fila) y tesela (`h × w`: bloques FP8 de 128 × 128, grupos MXFP4 de 32 × 1). Los tensores 3D se prueban como `[d0, d1·d2]` (convolución) y como `[d0·d1, d2]` (expertos apilados).
- **Ajuste de la escala.** Cada valor con su código admite un intervalo de escalas (su intervalo de redondeo BF16 dividido por el código); la escala se sitúa donde se solapan más intervalos. Así, los valores sueltos se convierten en excepciones en lugar de arrastrar el ajuste. Los ajustes se ordenan por su coste en bits (una rejilla más fina nunca falla más, así que ordenar por fallos elegiría `s/2` y duplicaría los códigos).
- **Descarte barato.** Cada disposición / libro de códigos se prueba antes en 16 unidades de muestra (con un recuento rápido de valores distintos). Los pesos normales fallan ahí, así que un modelo entero sin nada que encontrar cuesta segundos (LFM3-1.7B: 2 s).
- **`-0.0`.** Tiene su propio símbolo en los códigos enteros (los tensores con cuantización simulada están llenos de ellos); los libros de códigos en coma flotante lo incluyen de forma nativa.
- **Excepciones.** Como máximo el 1% de un tensor (índice `u32` + bits originales); 0–0.24% en los checkpoints de arriba.
- **Dos métricas.** En disco los códigos llevan codificación de entropía (`Metric::Coded`); en VRAM se empaquetan a 2 / 4 / 8 bits fijos (`Metric::Packed`), lo que puede elegir otra disposición (expertos de gpt-oss: `col_int` en disco costaría códigos de 8 bits en VRAM, `tile_e2m1` cuesta 4).

### `.amaf` v4

Nuevos formatos de datos `row_int` / `col_int` / `group_int` / `tile_int`, `row_e4m3` / `tile_e4m3`, `group_e2m1` / `tile_e2m1` y `f32_wide` (un tensor `F32` cuyas mitades altas son un contenido `BF16` interno, más excepciones de la mitad baja). Un archivo se escribe como v4 solo cuando usa alguno de ellos; si no, sigue siendo v3, legible por compilaciones anteriores. (v5 y v6 añaden deltas respecto a un modelo base y tablas por grupo para pesos cuantizados empaquetados.)

### `amafloat-torch`

| Peso de origen | In VRAM | Se decodifica a |
| :--- | :--- | :--- |
| `BF16` | Datos Huffman, o códigos de rejilla cuando el peso es una rejilla | `BF16` (o `FP16` con `set_dtype`) |
| `FP16` | Datos Huffman de los valores de 16 bits | `FP16` |
| `F32` con valores `BF16` (≤ 1% de excepciones) | Datos Huffman de las mitades altas + excepciones | `F32` (exacto) |
| `F32` con valores `FP16` (≤ 1% de excepciones) | Datos Huffman de los valores `FP16` + excepciones | `F32` (exacto) |
| `F32` auténtico | sin tocar | — |

Los pesos compartidos (embedding + cabezal LM) son una sola entrada para todos sus módulos. Las ranuras de trabajo se dimensionan según el modelo, y los pesos más grandes permanecen decodificados cuando transmitirlos costaría más VRAM de la que ahorran (`pin_large=True`).

<a id="limitations"></a>

## ⚠️ Limitaciones

- **Los checkpoints totalmente cuantizados se midieron en tensores sueltos**, no en archivos enteros (gpt-oss-20b, Gemma 4 12B QAT, Qwen3-32B FP8). Z-Image-Turbo se comprobó en el fragmento 3 de 3.
- **Aún no hay prueba en GPU de modelos completos** para los casos grandes (Z-Image-Turbo `F32`, gpt-oss-20b): las versiones de base no caben en una GPU de 4 GB.
- **El motor de LLM todavía no usa rejillas en VRAM.** `amafloat-run` decodifica con exactitud los archivos `.amaf` v4, pero los tensores de rejilla se expanden a `BF16` / Huffman al cargar; está previsto un GEMV de rejilla fusionado.
- **Las rejillas de `amafloat-torch` necesitan pesos contiguos ordenados por filas**; las demás disposiciones recurren a Huffman.
- Los pesos FP8 descuantizados con una regla de escala que no sea `f32`, o FP4 con escalas de grupo `E4M3` (NVFP4) que no son exactas en `f32`, pueden mostrar más excepciones o no detectarse.

<a id="reproduce"></a>

## 🔁 Reproducir

```bash
# On disk: compress, verify bit for bit, inspect the encodings
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf

# What the detector finds in a file (no file written)
cargo run --release -p amafloat-core --example rowint_scan -- model.safetensors

# In VRAM: baseline vs amafloat (bit-identical outputs, peak VRAM, time)
python scripts/bench_torch_wide.py clip models/clip-vit-large-patch14
python scripts/bench_torch_wide.py whisper models/whisper-tiny
python scripts/bench_torch_wide.py taesd models/taesd
python scripts/bench_torch_wide.py lm models/qwen3-0.6b

# One layer: decode + GEMM / GEMV vs BF16, grid vs Huffman (one tensor per file)
python scripts/bench_grid_layers.py tensor.safetensors --tokens 4096,1
```

Medido en una NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`), CUDA 13, PyTorch 2.14. Los tiempos por capa son medias de 50 ejecuciones tras el calentamiento; la primera configuración medida en un proceso puede salir un pequeño porcentaje más lenta (relojes fríos), así que las ejecuciones se repitieron en ambos órdenes.

---

⬅️ [GPU antiguas](older-gpus.md) · [🌐 Todos los idiomas](../README.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) ➡️
