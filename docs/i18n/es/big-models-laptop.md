🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · [简体中文](../zh-CN/big-models-laptop.md) · [日本語](../ja/big-models-laptop.md) · [한국어](../ko/big-models-laptop.md) · **Español** · [Português (Brasil)](../pt-BR/big-models-laptop.md) · [Français](../fr/big-models-laptop.md) · [Deutsch](../de/big-models-laptop.md) · [Italiano](../it/big-models-laptop.md) · [Türkçe](../tr/big-models-laptop.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esto es una traducción. Si difiere del [original en inglés](../../big-models-laptop.md), vale el original.

---

# 💻 Modelos grandes en un portátil de 4 GB

Modelos muchas veces más grandes que la tarjeta gráfica, **sin cuantizar**, en un portátil corriente:
**RTX 3050 con 4 GB de VRAM, 16 GB de RAM y un SSD NVMe**. AmaFloat mantiene los pesos comprimidos sin pérdida
y lee del SSD lo que no cabe mientras el modelo funciona.

| Modelo | Pesos BF16 originales | En disco con AmaFloat | Resultado en el portátil |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3): vídeo con sonido | 91.7 GB ¹ | 63.5 GB | **un clip de 5 segundos en unos 11 minutos** |
| 💬 [**Qwen4-35B-A3B**](#qwen4): texto | 114 GB | 76.3 GB ² | **unos 7 tokens por segundo** |

<sub>¹ Modelo de vídeo 40.2 GB y codificador de texto 51.5 GB. ² Más un archivo de expertos de 44.8 GB, escrito en la primera ejecución.</sub>

> [!TIP]
> Ambos necesitan Linux y un SSD NVMe, y el portátil lo lleva mejor apoyado en algo duro y enchufado.

<a id="minimax-h3"></a>

## 🎬 MiniMax H3: vídeo con sonido

[Resultados](#h3-results) · [Ejecutarlo](#h3-run) · [Cómo cabe](#h3-how) · [Limitaciones](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) genera el vídeo y su banda sonora a la vez. Esta es la versión
**podada** de [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) con un **LoRA turbo** de 4 pasos, en ComfyUI.
El prompt, el modelo de vídeo y el VAE corren en el portátil, con un clic.

<img src="../../assets/h3-laptop-fox.webp" alt="Seis fotogramas del clip: un zorro rojo en un bosque nevado de noche mira los fuegos artificiales de Año Nuevo" width="900">

<a id="h3-results"></a>

### 📊 Resultados

960×544, 124 fotogramas a 24 fps, con sonido, desde pulsar *Run* hasta el MP4 terminado:

| Etapa | Tiempo |
| :--- | ---: |
| Cargar los modelos, leer el prompt (codificador de texto de 32B) | 21 s |
| Generar, 4 pasos de unos 130 s | 8 min 38 s |
| Decodificar vídeo y sonido, escribir el MP4 | 2 min 3 s |
| **Clip completo** | **11 min 2 s** |

Pico de VRAM: **3554 MiB**, incluido todo lo que hay en la tarjeta. RAM: hasta 8.4 GiB, sin contar la caché de archivos del sistema.

**Cómo leer las cifras**

- 🎯 **Nada está cuantizado.** Cada capa del modelo de vídeo y del codificador de texto recupera sus valores BF16 exactos antes de ejecutarse.
- ⚡ **El LoRA turbo lo hace usable.** Sin él, solo los 20 pasos tardaban 50 minutos. Con 8 pasos el clip tardó 21 minutos,
  y no vimos diferencia con 4 en el mismo prompt y semilla.
- 🔁 **Se repite.** Una segunda escena tardó 10 min 51 s.

<a id="h3-run"></a>

### 🚀 Ejecutarlo

Necesitas unos 75 GB de disco libre, un ComfyUI actualizado y los [nodos de AmaFloat](comfyui.md#-install)
con `amafloat-torch` **0.4.1 o más reciente**.

**1. Descarga los archivos** en la carpeta `models` de ComfyUI:

| Archivo | Carpeta | Tamaño |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

El LoRA lleva *8step* en el nombre, pero sus autores lo recomiendan también para 4 pasos.

**2. Abre el flujo de trabajo.** Arrastra [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json) al
lienzo de ComfyUI. Los resultados de arriba se hicieron con este archivo.

**3. Escribe tu prompt** en el nodo *Prompt, size and length* y pulsa **Run**. Describe también el sonido.

> [!IMPORTANT]
> **Comprueba antes la licencia.** La licencia de MiniMax H3 no cubre el uso en la Unión Europea, el Reino Unido,
> Corea del Sur ni Estados Unidos, ni de los pesos ni de los vídeos hechos con ellos.

<a id="h3-how"></a>

### ⚙️ Cómo cabe

- 💾 **Los pesos se quedan en el SSD.** En cada paso las capas se leen sin pasar por la caché de archivos del sistema, varias
  por adelantado, se envían comprimidas a la GPU y se decodifican allí justo antes de ejecutarse.
- 🧠 **La RAM libre se usa como caché.** Tantas capas como quepan permanecen en RAM entre pasos. La caché se devuelve antes de
  que empiece el VAE.
- 📖 **El codificador de texto se lee una vez por prompt.** Su tabla de tokens se queda en RAM, donde solo se consultan las filas
  de tu prompt.
- 🎨 **El LoRA corre al lado de las capas** desde la RAM, así que los pesos del SSD nunca se cambian.

Todo esto es automático: cuando los pesos no caben en la RAM libre, los nodos pasan al SSD.

<a id="h3-limitations"></a>

### ⚠️ Limitaciones

- 🐧 **Solo Linux.** En otros sistemas los pesos tienen que caber en RAM.
- 🏃 **El movimiento rápido a 4 pasos** puede mostrar grano, por ejemplo en las patas de un zorro que camina.
- 🔈 **El sonido puede ser bajo.** Es la banda sonora del propio modelo, sin amplificar.
- 🔍 **Exactitud:** los pesos son exactos bit a bit. El vídeo terminado no se ha comparado con una ejecución BF16, que aquí no cabe.
- 🌡️ **La GPU llega a 87 °C** y la frena su límite de potencia de 35 W. En estas ejecuciones la CPU se limitó a medio núcleo
  durante los pasos, lo que la mantuvo unos 15 °C más fría con el mismo reloj de GPU.

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B: texto

[Resultados](#results) · [Ejecutarlo](#run-it) · [Por dentro](#under-the-hood) · [Qué lo aceleró](#what-made-it-faster) · [Limitaciones](#limitations)

Un modelo mixture-of-experts de 35B, **114 GB en BF16**, decodifica a **unos 7 tokens por segundo** en un portátil
con una **RTX 3050 4 GB** y **16 GB de RAM**. Sin cuantización: cada peso conserva su valor BF16. Lo que no cabe en
VRAM y RAM se lee del SSD mientras el modelo funciona.

> [!NOTE]
> Este modo lee en streaming desde un SSD NVMe los expertos enrutados. Necesita compilar CUDA desde el código y una GPU
> NVIDIA. Con RAM suficiente para todos los expertos, usa [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram): es mucho más rápido.

<a id="results"></a>

### 📊 Resultados

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Velocidad de decodificación de Qwen4-35B-A3B en un portátil RTX 3050 4 GB tras cada optimización, de 3.85 a 7.07 tokens por segundo" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB de RAM, Kingston NV3 1 TB NVMe, Linux.
Pesos `.amaf` con `--hz`, contexto 1024, 8000 MiB de RAM y 400 MiB de VRAM para expertos.

| Etapa | Decodificación, tok/s |
| :--- | ---: |
| Expertos leídos del SSD a la RAM, la GPU los lee por PCIe | 3.85 |
| + los expertos de la capa siguiente se adivinan y se leen antes | 4.32 |
| + los expertos calientes se copian a VRAM por DMA | 6.1–6.3 |
| + una sola copia adivinada en cola cada vez | 6.6 |
| + 6 expertos adivinados por capa en vez de 8 | **7.07** |

**Cómo leer las cifras**

- 🎯 **El mismo texto en todas las etapas.** La colocación, la adivinación y el orden de copia solo cambian *cuándo* llegan los bytes.
- 🏆 **7.07 es la mejor ejecución** (127 tokens tras un prompt de 27). Con las pausas en reposo que enfrían el portátil,
  espera unos 6.7.
- ⏳ **Arranque:** 34 s para cargar. Un prompt de 27 tokens tardaba 6.1 s en la primera versión.
- 📚 **Prompts largos:** 3730 tokens se leen en 12.6 s (296 tok/s), 10,480 tokens en 28.6 s (366 tok/s, contexto
  11264, 6000 MiB de RAM y 104 MiB de VRAM para expertos).
- 🧠 **Contexto de 32K:** con `--ctx 32768` el lanzador mantiene la caché KV en la RAM (`--kv-host`): 13,207 tokens se
  leen en 43 s, 31,677 tokens en 112 s, y la generación va a unos 6.6 tok/s (una ejecución cada uno, `--kvz`, 8500 MiB
  de RAM y 320 MiB de VRAM para expertos).
- 📦 **Disco:** 72 GiB de checkpoint `.amaf` más un archivo de expertos de 44.8 GB, escrito una vez en unos 100 s.

<a id="run-it"></a>

### 🚀 Ejecutarlo

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) mira la VRAM y la RAM libres, elige el modo SSD cuando los expertos no
caben, dimensiona ambas cachés y compila el binario si falta. En este portátil elige un contexto de 4096 tokens con `--kvz`,
8448 MiB de RAM y 320 MiB de VRAM para expertos. Las velocidades de arriba se midieron con los ajustes manuales de abajo, no
con los del lanzador:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Cierra antes los navegadores y otros programas de GPU. El motor necesita unos 3.3 GB de VRAM antes de la caché de expertos,
> y cada gigabyte de RAM que liberes guarda unos 230 expertos más.

<a id="under-the-hood"></a>

### ⚙️ Por dentro

#### Por qué puede caber

El modelo tiene 40 capas: 30 usan Gated DeltaNet (un estado recurrente de tamaño fijo), 10 usan atención dispersa QSA.
Cada capa tiene 256 expertos, y un token usa solo **8 por capa**: 320 expertos, unos 1.4 GB, de 10240. Así, lo que necesita
cada token se queda cerca de la GPU, y los expertos se mueven a demanda.

| Datos | Tamaño | Dónde viven |
| :--- | ---: | :--- |
| Pesos compartidos, estado recurrente, búferes, contexto CUDA | ~2.6 GB | VRAM |
| Cabeza de salida (`lm_head`) | ~0.7 GB | VRAM |
| Caché KV de las 10 capas de atención | < 0.1 GB | VRAM |
| Los ~90 expertos más calientes | 400 MiB | VRAM |
| Los ~1800 siguientes (18 %) | 8000 MiB | RAM bloqueada |
| Los 10240 expertos | 44.8 GB | SSD (archivo de expertos) |
| Embedding de tokens, tablas de n-gramas (~40 GB) | solo filas | se leen del checkpoint |

#### Expertos más pequeños: `--hz`

Cada matriz de experto se divide en la parte alta de cada peso BF16 (signo, exponente, bits altos de la mantisa),
codificada con Huffman, y los bits bajos guardados tal cual. La GPU la decodifica dentro de la multiplicación
matriz-vector. Es sin pérdida y deja los expertos en el **73 %** de su tamaño BF16: menos que leer del SSD y menos que
enviar por PCIe.

#### El archivo de expertos

En el primer uso los expertos se escriben una vez en un archivo aparte, ya con la disposición que lee la GPU, cada uno en un
desplazamiento de 4096 bytes. Cargar uno es una sola lectura con `O_DIRECT`, directa a una ranura bloqueada en memoria, sin la
caché de páginas del sistema. El archivo está ligado a su checkpoint y disposición, y cada experto se comprueba con CRC-32 en
su primera lectura.

#### Un kernel que se para y pregunta

El token entero corre en un kernel CUDA persistente. No puede saber qué expertos necesita una capa hasta que corre su router,
así que habla con la CPU a través de un buzón en memoria del host mapeada:

```mermaid
sequenceDiagram
    participant G as GPU kernel
    participant C as CPU
    participant S as SSD
    G->>G: run the layer's router, pick 8 experts
    G->>C: mailbox: these 8, and my guess for the next layer
    C->>S: read the ones missing from RAM
    C->>G: DMA into VRAM, then answer with 8 addresses
    C-->>S: meanwhile read the guessed ones
    G->>G: compute the experts, go to the next layer
```

Como una ranura puede rellenarse mientras el kernel sigue en marcha, el kernel lee los pesos de los expertos sin pasar por su
caché L1, y una ranura nunca se reutiliza dentro del paso que la lee.

#### Dos cachés, una regla

Tanto las ranuras de RAM como las de VRAM guardan los expertos **más usados, con más peso para los usos recientes** (un
decaimiento de 0.98 por token). Una conversación sigue eligiendo los mismos expertos, así que las cachés se calientan pronto.

#### Adivinar la capa siguiente

Justo después de que una capa elija sus expertos, el kernel ejecuta el **router de la capa siguiente** sobre el estado oculto
tal como está, antes de sumar los expertos de esta capa (una idea tomada del proyecto moepath, con licencia MIT). La CPU
empieza a leer esos expertos mientras la GPU aún calcula.

Una conjetura solo afecta al tiempo. El router real decide qué se calcula; una conjetura errónea es una lectura perdida. Las
lecturas necesarias van siempre antes que las adivinadas, y una conjetura aún no empezada se cancela. Por eso también se adivinan
solo 6 de 8: los menos probables suelen fallar y quitan tiempo de SSD y PCIe a los acertados.

#### Embeddings de n-gramas y embedding de tokens

Qwen4 añade a la capa 2 una consulta de 2- y 3-gramas con hash: 16 filas por token de tablas de unos 40 GB. Las tablas nunca se
cargan. La CPU lee esas 16 filas del checkpoint mapeado, decodificando solo los bloques `.amaf` que las contienen. El embedding
de tokens funciona igual, una fila por token (`AMAF_Q4_EMBED_HOST=1`), lo que libera casi 1 GB de VRAM.

#### Prompts largos

Un prompt de 64 tokens o más corre capa por capa: miles de tokens (una pasada) atraviesan una capa antes de que empiece la
siguiente, así que cada experto se lee una vez por pasada y no una vez por token. Durante ese tiempo la VRAM de la caché de
expertos, y para prompts más largos la de `lm_head`, se presta a los búferes y se recupera después.

#### Mantener el portátil fresco

Mientras espera, ningún lado gira a plena potencia: el kernel consulta el buzón cada 10 µs y el hilo de CPU cada 20 µs
(`AMAF_Q4_SSD_NAP`). En una comparación esto bajó la CPU de 19 a 16–17.5 W y de 72 a 63–68 °C, y la GPU de 36 a 33–35 W, a
cambio de un 0–3 % de velocidad.

<a id="what-made-it-faster"></a>

### 🔬 Qué lo aceleró

A 4.3 tok/s el límite no era el SSD sino la GPU leyendo expertos de la RAM por PCIe, unos 8 GB/s. Las copias DMA alcanzan
12.4 GB/s y pueden adelantarse a la capa que las necesita, por eso la pequeña caché de VRAM ayuda tanto. A 7 tok/s un token
tarda unos 141 ms: **67 ms esperando al SSD, 36 ms esperando copias**, el resto es cálculo.

| Probado | Resultado |
| :--- | :--- |
| Adivinar 4 / 6 / 8 / 12 / 16 expertos por capa | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Dormir en vez de girar en cada barrera del kernel | misma velocidad, 1.3 W menos |
| Otras reglas de expulsión de caché (LRU, otros decaimientos) | dentro de un 10 % de las mismas lecturas de SSD |
| Comprimir más los expertos | no se halló estructura más allá de la que ya aprovecha `--hz` |

<a id="limitations"></a>

### ⚠️ Limitaciones

- 🔒 **CUDA, una GPU.** No disponible con Vulkan, Metal, `--gpus` ni `--expert-cache`.
- 🚫 **Sin decodificación especulativa:** `--spec` y `--dflash` no funcionan con expertos en el SSD.
- 🔍 **Exactitud:** el streaming se comparó bit a bit con ejecuciones en memoria en `qwen4-tiny` y un modelo sintético. Los
  logits de la propia ejecución de 35B no se han comparado con una referencia.
- 📝 **Los prompts por lotes** dan logits algo distintos que el procesado token a token, con o sin streaming. Para comparar dos
  ejecuciones, fija el mismo `AMAF_PREFILL_T`, o `AMAF_PREFILL=0`.
- 🌡️ **La velocidad del SSD importa.** Una unidad que baja el ritmo al calentarse frenará la decodificación.

### 🎛️ Ajustes

| Variable | Por defecto | Significado |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | off | Archivo de expertos; se escribe en el primer uso |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB de RAM bloqueada para expertos |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB de VRAM para expertos |
| `AMAF_Q4_CPU` | 0 | Hilos de CPU que calculan expertos junto a la GPU, por ejemplo 6. Requiere `--hz` y `AMAF_Q4_SSD_VRAM`; x86-64 con AVX2, mucho más rápido con AVX-512 VBMI |
| `AMAF_Q4_EMBED_HOST` | 0 | Dejar el embedding de tokens en el checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Dejar `lm_head` en RAM: libera ~0.7 GB de VRAM, más lento |
| `AMAF_Q4_SSD_GUESS` | 1 | Leer antes los expertos de la capa siguiente |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Cuántos adivinar |
| `AMAF_Q4_SSD_THREADS` | 8 | Hilos de lectura; cada uno lee un trozo de un experto a la vez |
| `AMAF_Q4_SSD_PIECE` | 256 | KiB de un experto por lectura |
| `AMAF_Q4_SSD_PEEK` | 1 | 1: con `AMAF_Q4_CPU`, vuelve a predecir los expertos de la capa siguiente mientras el SSD aún lee, a partir del estado sin los que faltan (acierta más). No con `--kvz`. 0: desactivado |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | Reutilizar los ID y pesos de expertos de la petición al SSD. Con 0 se recalculan en MoE up |
| `AMAF_Q4_SSD_NAP` | 20 | µs entre consultas de la CPU; 0 gira |
| `AMAF_Q4_PROFILE` | off | Imprimir el tiempo por operación |

Para comparar ambas rutas de enrutado en una GPU CUDA, ejecuta
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture`.
La prueba compara los logits bit a bit con el modelo en memoria. Compara las ejecuciones con `guess 1` y los mismos tamaños de
caché en `reuse 0` y `reuse 1`. Para medir la decodificación con el modelo del portátil, alterna los dos ajustes en el comando
de arriba con `--ignore-eos --max-tokens 128`. Usa `AMAF_Q4_PROFILE=1` en otra ejecución para ver `moe.ssd` y `moe.up` juntos.

### 📐 Metodología

- ⏱️ **Velocidad de decodificación** greedy tras el prompt, en una máquina, `--hz`, contexto 1024. Las dos primeras etapas se
  midieron con una compilación anterior a la de las tres últimas.
- 🔁 **El ruido entre ejecuciones** es de unos pocos por ciento; diferencias de ese tamaño no son un resultado.
- 🌡️ Se dejó enfriar el portátil antes de cada ejecución.

### 🔁 Reproducir

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

Antepón esto al comando de [Ejecutarlo](#run-it) y añade `--max-tokens 128`. El gráfico se dibuja a partir de
[`assets/benchmarks.json`](../../assets/benchmarks.json) con `python3 scripts/render_benchmarks.py`.
