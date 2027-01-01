🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · [简体中文](../zh-CN/qwen4-laptop.md) · [日本語](../ja/qwen4-laptop.md) · [한국어](../ko/qwen4-laptop.md) · **Español** · [Português (Brasil)](../pt-BR/qwen4-laptop.md) · [Français](../fr/qwen4-laptop.md) · [Deutsch](../de/qwen4-laptop.md) · [Italiano](../it/qwen4-laptop.md) · [Türkçe](../tr/qwen4-laptop.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esto es una traducción. Si difiere del [original en inglés](../../big-models-laptop.md#qwen4), vale el original.

---

# 💻 Qwen4-35B-A3B en un portátil de 4 GB

[Resultados](#results) · [Cómo ejecutarlo](#run-it) · [Cómo funciona por dentro](#under-the-hood) · [Qué lo hizo más rápido](#what-made-it-faster) · [Limitaciones](#limitations)

Un modelo mixture-of-experts de 35B, **114 GB en BF16**, decodifica a **unos 7 tokens por segundo** en un portátil con una **RTX 3050 de 4 GB** y **16 GB de RAM**. Sin cuantización: cada peso conserva su valor BF16. Lo que no cabe en VRAM y RAM se lee del SSD mientras el modelo funciona.

> [!NOTE]
> Este modo transmite los expertos enrutados desde un SSD NVMe. Requiere compilar con CUDA desde el código fuente y una GPU NVIDIA. Con RAM suficiente para todos los expertos, usa [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram): es mucho más rápido.

<a id="results"></a>

## 📊 Resultados

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Velocidad de decodificación de Qwen4-35B-A3B en un portátil con RTX 3050 de 4 GB tras cada optimización: de 3.85 a 7.07 tokens por segundo" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB de RAM, Kingston NV3 1 TB NVMe, Linux. Pesos `.amaf` con `--hz`, contexto 1024, 8000 MiB de RAM y 400 MiB de VRAM para expertos.

| Etapa | Decodificación, tok/s |
| :--- | ---: |
| Expertos del SSD a la RAM, la GPU los lee por PCIe | 3.85 |
| + se adivinan y leen por adelantado los expertos de la capa siguiente | 4.32 |
| + los expertos calientes se copian a VRAM por DMA | 6.1–6.3 |
| + una sola copia adivinada en cola | 6.6 |
| + 6 expertos adivinados por capa en vez de 8 | **7.07** |

**Cómo leer los números**

- 🎯 **El mismo texto en todas las etapas.** La ubicación, las predicciones y el orden de copia solo cambian *cuándo* llegan los bytes.
- 🏆 **7.07 es la mejor ejecución** (127 tokens tras un prompt de 27). Con las pausas en reposo que mantienen más fresco el portátil, espera unos 6.7.
- ⏳ **Arranque:** 34 s de carga. Un prompt de 27 tokens tardaba 6.1 s en la primera versión.
- 📚 **Prompts largos:** 3878 tokens se leen en 17.6 s (220 tok/s) y 10477 tokens en 55 s (190 tok/s, contexto 10752, 6000 MiB de RAM y 104 MiB de VRAM para expertos).
- 📦 **Disco:** 72 GiB de checkpoint `.amaf` más un archivo de expertos de 44.8 GB, escrito una sola vez en unos 100 s.

<a id="run-it"></a>

## 🚀 Cómo ejecutarlo

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # muestra los ajustes elegidos y el comando
python3 scripts/run_qwen4.py               # chat interactivo
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) mira la VRAM y la RAM libres, elige el modo SSD cuando los expertos no caben, dimensiona ambas cachés y compila el binario si falta. En este portátil elige un contexto de 4096 tokens con `--kvz`, 8448 MiB de RAM y 320 MiB de VRAM para expertos. Las velocidades de arriba se midieron con los ajustes manuales de abajo, no con los del lanzador:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Cierra antes los navegadores y otros programas que usen la GPU. El motor necesita unos 3.3 GB de VRAM sin contar la caché de expertos, y cada gigabyte de RAM que liberes admite unos 230 expertos más.

<a id="under-the-hood"></a>

## ⚙️ Cómo funciona por dentro

### Por qué puede caber

El modelo tiene 40 capas: 30 usan Gated DeltaNet (un estado recurrente de tamaño fijo) y 10 usan atención dispersa QSA. Cada capa tiene 256 expertos y un token usa solo **8 por capa**: 320 expertos, unos 1.4 GB, de 10240. Así, lo necesario para cada token permanece cerca de la GPU y los expertos se mueven bajo demanda.

| Datos | Tamaño | Dónde están |
| :--- | ---: | :--- |
| Pesos compartidos, estado recurrente, búferes, contexto CUDA | ~2.6 GB | VRAM |
| Cabeza de salida (`lm_head`) | ~0.7 GB | VRAM |
| Caché KV de las 10 capas de atención | < 0.1 GB | VRAM |
| Los ~90 expertos más usados | 400 MiB | VRAM |
| Los ~1800 siguientes (18 %) | 8000 MiB | RAM bloqueada |
| Los 10240 expertos | 44.8 GB | SSD (archivo de expertos) |
| Embedding de tokens, tablas de n-gramas (~40 GB) | solo filas | leídas del checkpoint |

### Expertos más pequeños: `--hz`

Cada matriz de experto se divide en la parte alta de cada peso BF16 (signo, exponente, bits altos de la mantisa), codificada con Huffman, y los bits bajos guardados tal cual. La GPU lo decodifica dentro de la multiplicación matriz-vector. Es sin pérdidas y deja los expertos en el **73 %** de su tamaño BF16: menos que leer del SSD y menos que enviar por PCIe.

### El archivo de expertos

En el primer uso los expertos se escriben una vez en un archivo aparte, ya en el formato que lee la GPU, cada uno en un desplazamiento de 4096 bytes. Cargar uno es una sola lectura con `O_DIRECT`, directa a una ranura bloqueada en memoria, sin la caché de páginas del sistema. El archivo está ligado a su checkpoint y formato, y cada experto se comprueba con CRC-32 en su primera lectura.

### Un kernel que se detiene y pregunta

Todo el token se ejecuta en un único kernel CUDA persistente. No puede saber qué expertos necesita una capa hasta que su router ha corrido, así que habla con la CPU mediante un buzón en memoria del host mapeada:

```mermaid
sequenceDiagram
    participant G as Kernel GPU
    participant C as CPU
    participant S as SSD
    G->>G: ejecuta el router de la capa, elige 8 expertos
    G->>C: buzón: estos 8 y mi predicción para la capa siguiente
    C->>S: lee los que faltan en RAM
    C->>G: DMA a VRAM y responde con 8 direcciones
    C-->>S: mientras tanto lee los adivinados
    G->>G: calcula los expertos y pasa a la capa siguiente
```

Como una ranura puede rellenarse mientras el kernel sigue en marcha, el kernel lee los pesos de los expertos sin pasar por su caché L1, y una ranura nunca se reutiliza dentro del paso que la lee.

### Dos cachés, una regla

Las ranuras de RAM y las de VRAM conservan los expertos **más usados, dando más peso a los usos recientes** (decaimiento de 0.98 por token). Una conversación elige una y otra vez los mismos expertos, así que las cachés se calientan pronto.

### Adivinar la capa siguiente

Justo después de que una capa elija sus expertos, el kernel ejecuta el **router de la capa siguiente** sobre el estado oculto tal como está, antes de sumar los expertos de esta capa (idea tomada del proyecto moepath, con licencia MIT). La CPU empieza a leer esos expertos mientras la GPU aún calcula.

Una predicción solo afecta al tiempo. El router real decide qué se calcula; una predicción errónea es una lectura desperdiciada. Las lecturas necesarias van siempre antes que las adivinadas, y una adivinada que no ha empezado se cancela. Por eso también solo se adivinan 6 de 8: los menos probables fallan a menudo y quitan tiempo de SSD y PCIe a los correctos.

### Embeddings de n-gramas y de tokens

Qwen4 añade en la capa 2 una consulta de 2-gramas y 3-gramas con hash: 16 filas por token de tablas de unos 40 GB. Las tablas nunca se cargan. La CPU lee esas 16 filas del checkpoint mapeado y decodifica solo los bloques `.amaf` que las contienen. El embedding de tokens funciona igual, una fila por token (`AMAF_Q4_EMBED_HOST=1`), lo que libera casi 1 GB de VRAM.

### Prompts largos

Un prompt de 64 tokens o más se procesa capa a capa: miles de tokens (una pasada) atraviesan una capa antes de que empiece la siguiente, de modo que cada experto se lee una vez por pasada y no una vez por token. Durante ese tiempo la VRAM de la caché de expertos, y en prompts más largos también la de `lm_head`, se presta a los búferes y después se recupera.

### Mantener fresco el portátil

Mientras espera, ninguno de los lados gira a plena potencia: el kernel consulta el buzón cada 10 µs y el hilo de CPU cada 20 µs (`AMAF_Q4_SSD_NAP`). En una comparación esto bajó la CPU de 19 a 16–17.5 W y de 72 a 63–68 °C, y la GPU de 36 a 33–35 W, a cambio del 0–3 % de la velocidad.

<a id="what-made-it-faster"></a>

## 🔬 Qué lo hizo más rápido

A 4.3 tok/s el límite no era el SSD sino la GPU leyendo expertos de la RAM por PCIe, unos 8 GB/s. Las copias DMA llegan a 12.4 GB/s y pueden adelantarse a la capa que las necesita, por eso la pequeña caché en VRAM ayuda tanto. A 7 tok/s un token tarda unos 141 ms: **67 ms esperando al SSD, 36 ms esperando copias**, el resto es cálculo.

| Probado | Resultado |
| :--- | :--- |
| Adivinar 4 / 6 / 8 / 12 / 16 expertos por capa | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Dormir en vez de girar en cada barrera del kernel | misma velocidad, 1.3 W menos |
| Otras reglas de desalojo (LRU, otros decaimientos) | dentro de un 10 % de las mismas lecturas de SSD |
| Comprimir más los expertos | no se halló estructura más allá de la que `--hz` ya aprovecha |

<a id="limitations"></a>

## ⚠️ Limitaciones

- 🔒 **CUDA, una GPU.** No disponible con Vulkan, Metal, `--gpus` ni `--expert-cache`.
- 🚫 **Sin decodificación especulativa:** `--spec` y `--dflash` no funcionan con los expertos en el SSD.
- 🔍 **Exactitud:** la transmisión se comparó bit a bit con ejecuciones en memoria en `qwen4-tiny` y un modelo sintético. Los logits de la ejecución de 35B no se han comparado con una referencia.
- 📝 **Los prompts por lotes** dan logits ligeramente distintos a los del procesamiento token a token, con o sin transmisión. Para comparar dos ejecuciones, fija el mismo `AMAF_PREFILL_T` o `AMAF_PREFILL=0`.
- 🌡️ **La velocidad del SSD importa.** Una unidad que se limita al calentarse ralentizará la decodificación.

## 🎛️ Ajustes

| Variable | Por defecto | Significado |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | no | Archivo de expertos; se escribe en el primer uso |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB de RAM bloqueada para expertos |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB de VRAM para expertos |
| `AMAF_Q4_EMBED_HOST` | 0 | Dejar el embedding de tokens en el checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Mantener `lm_head` en RAM: libera ~0.7 GB de VRAM, más lento |
| `AMAF_Q4_SSD_GUESS` | 1 | Leer por adelantado los expertos de la capa siguiente |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Cuántos adivinar |
| `AMAF_Q4_SSD_THREADS` | 4 | Hilos de lectura |
| `AMAF_Q4_SSD_NAP` | 20 | µs entre consultas de la CPU; 0 gira |
| `AMAF_Q4_PROFILE` | no | Imprimir el tiempo por operación |

## 📐 Metodología

- ⏱️ **Velocidad de decodificación** con decodificación voraz tras el prompt, en una sola máquina, `--hz`, contexto 1024. Las dos primeras etapas se midieron con una compilación anterior a la de las tres últimas.
- 🔁 **La variación entre ejecuciones** es de unos pocos puntos porcentuales; diferencias de ese tamaño no son un resultado.
- 🌡️ Se dejó enfriar el portátil antes de las ejecuciones.

## 🔁 Reproducir

```bash
AMAF_Q4_SSD_GUESS=0 ...            # sin predicción (primera etapa, con AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # expertos leídos por PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # adivinar los 8
```

Antepónlas al comando de [Cómo ejecutarlo](#run-it) y añade `--max-tokens 128`. La gráfica se dibuja desde [`assets/benchmarks.json`](../../assets/benchmarks.json) con `python3 scripts/render_benchmarks.py`.
