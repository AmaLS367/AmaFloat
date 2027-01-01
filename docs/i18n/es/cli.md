🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · [简体中文](../zh-CN/cli.md) · [日本語](../ja/cli.md) · [한국어](../ko/cli.md) · **Español** · [Português (Brasil)](../pt-BR/cli.md) · [Français](../fr/cli.md) · [Deutsch](../de/cli.md) · [Italiano](../it/cli.md) · [Türkçe](../tr/cli.md)

[Resumen](README.md) · **Línea de comandos** · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../cli.md), prevalece el original.

---

# 💻 La línea de comandos de AmaFloat: chatear, servir y comprimir

**Un `pip install`, un comando, y un modelo de precisión completa responde en tu terminal.** `amafloat` descarga modelos, chatea, sirve una API y comprime pesos. No se cuantiza nada: los pesos permanecen comprimidos sin pérdidas en la GPU y se decodifican a los bits BF16 originales.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**Parte 1 · Úsalo:** [Instalar y chatear](#install-and-chat) · [Elegir un modelo](#choose-a-model) · [Descargas](#downloads-and-offline-use) · [Servidor de API](#start-a-local-api-server) · [Todos los comandos](#commands)

**Parte 2 · Haz que quepa un modelo mayor:** [¿Qué opción?](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [Varias GPU](#several-gpus)

**Parte 3 · Trabaja con archivos:** [Códec](#codec-commands) · [Búsqueda de patrones](#pattern-scan)

**Parte 4 · Compila y arregla:** [Compilar desde el código](#source-builds) · [Solución de problemas](#troubleshooting)

> [!TIP]
> **En una línea:** `amafloat run owner/model` chatea con cualquier modelo compatible de Hugging Face, `amafloat serve owner/model` pone el mismo modelo detrás de las API de OpenAI, Ollama y Anthropic.

---

# 🚀 Parte 1 · Úsalo

<a id="install-and-chat"></a>

## 📦 Instalar y chatear

Los wheels son compatibles con **Windows x64** y **Linux x86-64 con glibc 2.39 o posterior**, y funcionan sobre **Vulkan**. Necesitas un controlador de GPU con Vulkan 1.2 y `curl` en el PATH para las descargas. Sin compilador de Rust ni toolkit de CUDA.

Escribe un mensaje y pulsa Enter. La respuesta llega en streaming con sus títulos, listas, tablas y código formateados, seguida del número de tokens y la velocidad. El modelo sigue cargado entre turnos y el historial del chat dura toda la sesión.

| Tecla o comando | Acción |
| :--- | :--- |
| `Alt+Enter`, `Ctrl+J`, o `\` y luego `Enter` | Nueva línea |
| `Up` / `Down` | Mensajes anteriores |
| `Esc` | Detener la respuesta y conservar lo escrito |
| `Ctrl+C` | Detener la respuesta o borrar la entrada; dos veces para salir |
| `/clear` | Empezar una conversación nueva |
| `/help`, `/exit` | Mostrar todas las teclas, descargar el modelo de memoria y salir |

Con la entrada o la salida redirigida, `run` imprime texto plano sin la interfaz. Define `NO_COLOR=1` para desactivar los colores.

<details>
<summary><b>Sin Python: el ZIP independiente</b></summary>

Descarga el ZIP de tu plataforma desde [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) y extrae los tres ejecutables en la misma carpeta. Desde esa carpeta, usa `./amafloat` en Linux o `.\amafloat.exe` en Windows PowerShell en lugar de `amafloat` en los ejemplos siguientes.

</details>

| Ejecutable | Propósito |
| :--- | :--- |
| `amafloat` | Chat, descargas, servidor y compresión |
| `amafloat-run` | Un prompt o una prueba de rendimiento, con todos los ajustes de inferencia |
| `amafloat-serve` | El servidor de API, con todos los ajustes del servidor ([guía](serving.md)) |

> [!NOTE]
> La extensión para PyTorch / diffusers / ComfyUI es un paquete aparte, `amafloat-torch`: consulta la [guía de difusión](diffusion.md).

<a id="choose-a-model"></a>

## 🤗 Elegir un modelo

Los atajos que imprime `amafloat models` son opcionales. Puedes usar un repositorio compatible fuera de la [colección de AmaFloat](https://hf.co/collections/AmaLS367/amafloat) sin registrarlo antes.

| Entrada | Ejemplo |
| :--- | :--- |
| Repositorio de Hugging Face | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| URL de Hugging Face | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| Atajo | `amafloat run lfm3:1.7b` |
| Directorio local | `amafloat run ./models/my-model` |
| Un solo archivo de pesos | `amafloat run ./models/my-model/model.amaf` |

Usa un directorio para los checkpoints divididos en fragmentos. Un directorio local necesita `config.json`, `tokenizer.json` y los pesos. Un único archivo `.amaf` o `.safetensors` necesita la misma configuración y el mismo tokenizador a su lado. Conserva `tokenizer_config.json`, `chat_template.jinja` y `generation_config.json` si el modelo los incluye.

El motor admite configuraciones de las familias Llama, Mistral, Qwen2/2.5, Qwen3, Qwen3.5, SenseNova-Loop, Dory 2.0 (solo CUDA), Qwen4 MoE, LFM3, Gemma 4, Muse Glimmer 1.5, Nanbeige, Phi-3 y K2 Horizon. Consulta la [selección de arquitectura](../../../crates/amafloat-engine/src/lib.rs) y los [tipos de modelo](../../../crates/amafloat-engine/src/llama.rs). Para chatear, elige un modelo ajustado con instrucciones.

> [!IMPORTANT]
> El chat y el servidor necesitan pesos BF16 completos o pesos AmaFloat. Los archivos GGUF, los checkpoints ya cuantizados y los repositorios que solo contienen adaptadores no se pueden usar directamente.

<a id="downloads-and-offline-use"></a>

## 📥 Descargas y uso sin conexión

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull` prepara un modelo sin iniciar la inferencia e imprime su directorio en la última línea. Usa el mismo ID de modelo con `run`, `serve` o `benchmark` para reutilizarlo sin conexión.

1. AmaFloat fija la revisión del Hub y comprueba la configuración del modelo antes de descargar los pesos. La configuración, el tokenizador y los pesos deben estar en la raíz del repositorio.
2. Si el repositorio contiene archivos `.amaf`, AmaFloat los descarga directamente. Si no, descarga cada fragmento `.safetensors` BF16, escribe un archivo `.amaf` comprimido sin pérdidas y elimina el fragmento temporal de origen cuando la compresión termina bien.
3. AmaFloat comprueba los tamaños de las descargas y verifica el SHA-256 cuando el Hub proporciona un resumen. Si una transferencia se corta, repite el comando para reanudar los archivos grandes.

💾 **Espacio en disco:** reserva sitio para el modelo comprimido más el mayor fragmento original durante la conversión. La primera descarga de un checkpoint BF16 sigue transfiriendo los pesos originales. Un repositorio `.amaf` ya preparado también ahorra ancho de banda.

📁 **Caché:** `~/.amafloat/models` en tu directorio personal. Define `AMAFLOAT_MODELS` antes de ejecutar la CLI para elegir otro directorio.

🔑 **Repositorios privados o restringidos:** obtén acceso en Hugging Face y define `HF_TOKEN` en tu entorno.

> [!NOTE]
> **Los archivos locales no cambian.** Al ejecutar un checkpoint BF16 local, los pesos comprimidos quedan en la memoria de la GPU sin escribir un nuevo archivo `.amaf` junto al original. Para guardar una copia comprimida, usa [los comandos del códec](#codec-commands).

<a id="start-a-local-api-server"></a>

## 🛰️ Iniciar un servidor de API local

Sal primero del chat de la terminal para liberar memoria de la GPU. Inicia el servidor y deja la terminal abierta.

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Usa `http://127.0.0.1:8080/v1` como URL base de OpenAI. Para un modelo del Hub, el servidor usa el argumento de modelo que indicaste, incluido un atajo si lo usaste. Comprueba el ID exacto en `http://127.0.0.1:8080/v1/models`.

Desde una segunda terminal, prueba esta petición en Bash o PowerShell 7.3+.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

El mismo proceso atiende Ollama en `/api/chat` y Anthropic en `/v1/messages`. Pulsa Ctrl+C para detenerlo. Para un puerto distinto, usa directamente el servidor incluido con el directorio que imprime `amafloat pull`. Sustituye las dos rutas de abajo por ese directorio.

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

Si el directorio local contiene solo los safetensors originales, omite `--weights`. Consulta [la guía del servidor](serving.md) para configurar clientes, autenticación, streaming y opciones avanzadas. El ejecutable del servidor ya viene en el wheel y en el ZIP.

<a id="commands"></a>

## 📋 Todos los comandos

| Comando | Propósito |
| :--- | :--- |
| `amafloat run owner/model` | Iniciar una conversación en la terminal |
| `amafloat serve owner/model` | Servir el modelo en la API local |
| `amafloat benchmark owner/model` | Medir la velocidad de generación comprimida en GPU con 128 tokens de salida |
| `amafloat pull owner/model` | Descargar y preparar un modelo sin iniciar el chat |
| `amafloat list` | Listar los modelos completos de la caché actual |
| `amafloat models` | Listar los atajos y sus repositorios del Hub |
| `amafloat doctor` | Comprobar las rutas de los ejecutables, curl y la GPU; mostrar la ubicación de la caché y, si el controlador lo informa, la memoria de GPU disponible |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | Trabajar con archivos de pesos ([comandos del códec](#codec-commands)) |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | Aplicar LoRA, DoRA, IA³, Heretic y otras modificaciones a modelos `.amaf` ([guía](../../modifications.md)) |
| `amafloat scan` | Encontrar patrones comprimibles en un modelo ([búsqueda de patrones](#pattern-scan)) |

`run`, `serve` y `benchmark` usan `qwen3:0.6b` si omites el modelo, y comparten estas opciones:

| Opción | Significado |
| :--- | :--- |
| `--ctx N` | Longitud del contexto; por defecto se estima a partir de la memoria disponible |
| `--backend NAME` | `cuda`, `vulkan`, `metal` o `opengl`, si está compilado en el motor instalado |
| `--offload [N]`, `--offload-mode MODE` | Últimas capas en la RAM del host ([detalles](#models-larger-than-vram)), compilaciones CUDA |
| `--bit-split [MODE]` | Parte de cada peso en la RAM del host ([detalles](#half-the-vram-for-the-weights---bit-split)), compilaciones CUDA |
| `--gpus 0,1`, `--gpu-layers 10,18` | Capas repartidas entre varias GPU ([detalles](#several-gpus)), compilaciones CUDA |
| `--overlay DIR` | LoRA y otras modificaciones, aplicadas al cargar el modelo ([guía](../../modifications.md)) |

Ejecuta `amafloat help` o `amafloat run --help` para ver el uso.

---

# 🎒 Parte 2 · Haz que quepa un modelo mayor

<a id="fit-a-bigger-model"></a>

## 🧭 ¿Qué opción?

`amafloat run`, `serve` y `benchmark` ya mantienen los pesos comprimidos en VRAM (`--hz` en los ejecutables del motor). Cuando eso no basta:

| Tu situación | Usa | Salida |
| :--- | :--- | :--- |
| Unas pocas capas no caben | [`--offload`](#models-larger-than-vram) | Idéntica bit a bit por PCIe |
| Falta mucho más, modelo denso | [`--bit-split`](#half-the-vram-for-the-weights---bit-split), después [`grid`](#smaller-still---bit-split-grid) | Misma salida voraz que BF16 |
| Tienes una segunda GPU NVIDIA | [`--gpus`](#several-gpus) | Mismos pesos, capas repartidas |
| Qwen4 MoE | `--expert-vram`, `--expert-cache` de `amafloat-run` y `amafloat-serve` ([opciones](serving.md#options)); también en Vulkan | Idéntica |

> [!IMPORTANT]
> `--offload`, `--bit-split` y `--gpus` necesitan una **compilación CUDA** desde el código: consulta [Compilar desde el código](#source-builds). Los wheels de PyPI y los ZIP publicados usan Vulkan y no las incluyen.

<a id="models-larger-than-vram"></a>

## 🧳 Modelos mayores que la VRAM: `--offload`

`--offload` mantiene las últimas capas de un modelo denso en la RAM del host.

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

Sin número, el motor mide la VRAM libre mientras carga y descarga las capas que no caben. Con un número, descarga esa cantidad. Las cachés KV, las normas, el embedding y el cabezal de salida se quedan en VRAM. Las opciones también funcionan con `serve`, `benchmark`, `amafloat-run` y `amafloat-serve`.

| `--offload-mode` | Quién calcula con las capas descargadas | RAM del host | Salida |
| :--- | :--- | :--- | :--- |
| `pcie` (por defecto) | La GPU, leyendo los pesos por PCIe | Comprimidos con `--hz` | Idéntica bit a bit al modelo en VRAM |
| `cpu` | La CPU, con pesos BF16 | Tamaño BF16 completo | Mismos pesos, sumas en otro orden |
| `cpu-hz` | La CPU, con pesos codificados con Huffman | Cerca del 70 % de BF16 | Mismos pesos, sumas en otro orden |

Medido en una RTX 3050 Laptop (PCIe 4.0 x8) con un i5-11400H y DDR4-3200 de doble canal:

| Modelo | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`, las 28 capas descargadas | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16, `--ctx 4096`, capas elegidas por `--offload` | sin medir | 20.0 tok/s | 32.6 tok/s | sin medir |

**Cómo leer las cifras**

- 🔌 **La velocidad depende de los bytes leídos por token.** `pcie` está limitado por el enlace PCIe, `cpu` por el ancho de banda de la RAM.
- 🐢 **`cpu-hz` es un nicho.** Ocupa tanta RAM como `pcie --hz` y aquí fue más lento, así que solo merece la pena probarlo con un enlace PCIe lento y una CPU rápida.
- 🧹 Cierra otros programas que usen mucha CPU para `cpu` y `cpu-hz`.

**Conviene saber**

- 📥 Los prompts por lotes siempre se procesan en la GPU. Cada matriz descargada se copia a VRAM una vez por bloque.
- 🎯 La longitud del bloque de prompt depende del formato de los pesos y de la VRAM libre, y puede cambiar los últimos bits de los logits. Define `AMAF_PREFILL_T` con el mismo valor en ambas ejecuciones para una comparación bit a bit.
- ⚡ `--spec`, `--mtp`, `--dflash` y `--parallel` necesitan `pcie`. Leen los pesos descargados una vez para varios tokens.
- 💾 La carga se detiene con un error si las capas descargadas dejarían menos de 1 GiB de RAM del host libre (Linux).
- 🧱 No disponible con `--gpus`, `--variant`, pesos de 8 bits, SenseNova-Loop ni Dory 2.0. Qwen4 MoE descarga en su lugar sus expertos (`--expert-vram`, `--expert-cache`).

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ La mitad de VRAM para los pesos: `--bit-split`

`--bit-split` corta cada peso BF16 en dos. El signo, el exponente y los 3 bits superiores de la mantisa se quedan en VRAM, con codificación de entropía como en `--hz`. Los otros 4 bits pasan a RAM del host fijada en páginas.

> [!IMPORTANT]
> Es un modo para ahorrar VRAM, no una mejor tasa de compresión. Los bits salen de la GPU, no desaparecen: la VRAM y la RAM del host juntas guardan más o menos lo mismo que `--hz` mantiene solo en VRAM. Si el modelo cabe con `--hz`, usa `--hz`: es más rápido.

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**Cómo funciona**

1. Los pesos en VRAM forman por sí solos un modelo truncado. Este propone los siguientes tokens (11 por defecto).
2. Después la GPU ejecuta el modelo exacto sobre todos a la vez. Copia los bits bajos desde la RAM del host en bloques de hasta 64 MiB de BF16 (más si una matriz es mayor), los une con los bits de la VRAM y descarta cada bloque tras usarlo.
3. Se conservan los tokens hasta el primero en el que el modelo exacto discrepa, y ese se sustituye por la elección del modelo exacto.

Cada token sale de los pesos exactos, así que la salida voraz es la de una ejecución BF16 normal. Un borrador equivocado solo cuesta tiempo.

| Opción | Por defecto | Significado |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | desactivado, `3` si no se da un valor | Qué se queda en VRAM: los `3` o `4` bits superiores de la mantisa (`4` ocupa más de la mitad del tamaño BF16 y aquí fue más lento), o una [rejilla](#smaller-still---bit-split-grid): `grid`, `grid-small` |
| `--split-draft N` | `11` | Tokens propuestos por comprobación: 3, 7, 11, … 31 (solo `amafloat-run`) |

Medido en una RTX 3050 Laptop 4 GB (PCIe 4.0 x8) con un i5-11400H. Media de 3 prompts, ejecuciones intercaladas. La VRAM máxima es la de toda la GPU: pesos, caché KV, búferes y contexto CUDA.

**Qwen3-0.6B**, 160 tokens, pesos de 1136.8 MiB en BF16:

| Modo | Pesos en VRAM | VRAM máxima | Decodificación | Pesos y sumas exactos |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | sí |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | sí |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **sí** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | sí |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | sí |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | no, sumas en otro orden |

**Gemma 4 E2B**, 96 tokens, `--ctx 1024`, pesos de 4384 MiB en BF16 (no caben en 4 GB):

| Modo | Pesos en VRAM | VRAM máxima | Decodificación | Pesos y sumas exactos |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | sí |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **sí** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | sí |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | no, sumas en otro orden |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | sí |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | no, sumas en otro orden |

**Cómo leer las cifras**

- 🚀 **×2.2 frente a `--offload`.** Con la misma VRAM máxima, `--bit-split` decodifica Qwen3-0.6B a 2.2 veces la velocidad de `--offload` por PCIe, porque un viaje por el bus sirve hasta 12 tokens.
- 🎯 **La velocidad sigue a la proporción de borradores aceptados**, así que depende del texto: 77–89 % y 74–89 tok/s en los tres prompts de Qwen3, 80–97 % y 23–25 tok/s en Gemma 4.
- ⚖️ ***Límite honesto:*** mover solo dos o tres capas con `--offload-mode cpu` puede ser más rápido cuando eso basta para que quepa.
- 💾 **RAM del host:** medio byte por peso, fijado en páginas durante toda la ejecución: 284 MiB para Qwen3-0.6B, 1.1 GiB para Gemma 4 E2B. El proceso completo ocupó unos 0.6–0.9 GiB y 1.5–1.6 GiB de RAM al decodificar, y hasta 1.2 GiB y 3.1 GiB al cargar. Se detiene con un error si quedaría menos de 1 GiB libre (Linux).
- 🧮 **Búferes de comprobación:** 103 MiB de VRAM para Qwen3-0.6B, 122 MiB para Gemma 4 E2B, además de los pesos e incluidos en el máximo. Crecen con la matriz más grande: 397 MiB con las matrices de Qwen2.5-7B.
- 📄 **Gemma 4:** el embedding por capa (4.4 GiB en E2B) se queda en el archivo `.safetensors` y se lee una fila por token, así que se rechazan los pesos `.amaf` y un disco lento ralentiza la decodificación.
- 🎲 **Servidor de API:** `amafloat serve ./models/my-model --bit-split` funciona con muestreo, penalizaciones, salida estructurada, llamadas a herramientas, logprobs y la caché de conversaciones. Las respuestas son las del servidor BF16 para la misma semilla. El borrador elige sus tokens con una copia del muestreador y de los números aleatorios de la petición, así que la mayoría de las apuestas aciertan: Qwen3-0.6B dio 80 tok/s en modo voraz, 59–69 tok/s a temperatura 0.6 y 45 tok/s a 1.0 (BF16: 116–123).
- ⏱️ Los tokens llegan en ráfagas de hasta 12, y los prompts tardan alrededor de 1.4 veces lo que en BF16.
- 🧱 **Alcance:** una GPU con el megakernel CUDA, modelos densos, en el servidor también con `--parallel`. Todo lo demás se detiene con un error: `--hz`, `--kvz`, `--offload`, `--gpus`, `--variant`, `--spec`, `--mtp`, `--dflash`, `--profile` y Qwen4 MoE (ahí `--expert-cache` lee menos por PCIe).

<a id="smaller-still---bit-split-grid"></a>

### 🔬 Aún más pequeño: `--bit-split grid`

`--bit-split grid` mantiene en VRAM **cerca del 34 % del tamaño BF16** en lugar del 44 %, y `grid-small` el 30–31 %. Ambos decodifican más despacio que `--bit-split 3` y ocupan más RAM del host, así que úsalos cuando el modo por defecto no quepa.

- **En VRAM:** cada peso redondeado hacia abajo a una rejilla con un paso por fila, una potencia de dos cercana a 0.12 (`grid`) o 0.18 (`grid-small`) del RMS de la fila. Los bits altos de la posición en la rejilla se codifican con Huffman; los 2 más bajos se guardan tal cual.
- **En la RAM del host:** lo que la rejilla deja fuera. Pocos bits para los pesos grandes, hasta 10 para los cercanos a cero, 5.7 (`grid`) o 6.1 (`grid-small`) bits por peso de media. Juntos devuelven cualquier patrón BF16, incluidos ceros, subnormales, Inf y NaN.
- **La comprobación es la misma:** la GPU restaura los pesos BF16 exactos bloque a bloque, y ellos deciden cada token.

> [!IMPORTANT]
> Esto no comprime mejor, mueve más bits a la RAM del host. La VRAM y la RAM juntas guardan cerca del 70 % del tamaño BF16, algo más de lo que `--hz` mantiene solo en VRAM.

Medido en el mismo portátil, todos los modos intercalados, media de 3 prompts. La RAM del host está fijada en páginas durante toda la ejecución.

**Qwen3-0.6B**, 160 tokens:

| Modo | Pesos en VRAM | VRAM máxima | RAM del host | Decodificación | Borradores aceptados | Carga |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**, 96 tokens, `--ctx 1024`:

| Modo | Pesos en VRAM | VRAM máxima | RAM del host | Decodificación | Borradores aceptados | Carga |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**, 96 tokens, `--ctx 1024`, pesos de 8859 MiB en BF16, más del doble de la memoria de la tarjeta:

| Modo | Pesos en VRAM | VRAM máxima | RAM del host | Decodificación | Borradores aceptados | Carga |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | no cabe | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**Cómo leer las cifras**

- 💾 Frente a `--bit-split 3`, `grid` ahorra 96 MiB de VRAM máxima en Qwen3-0.6B y 416 MiB en Gemma 4 E2B, a cambio de un 15–18 % de la velocidad.
- 💎 **8.7 GiB de pesos BF16 en una tarjeta de 4 GB.** Gemma 4 E4B decodifica a 10.0–11.1 tok/s con `grid`. `grid-small` ahorra 224 MiB de VRAM máxima, pero falla en más borradores: 8.4–11.3 tok/s. Ambos dieron el mismo texto en los tres prompts; no hubo ejecución BF16 con la que comparar, ya que no cabe.
- 🚀 Frente a `--offload` por PCIe es más del doble de rápido con menos VRAM.
- 📏 Los tamaños de pesos de Gemma 4 incluyen sus pequeñas matrices por capa, que las filas `--hz` y `--offload` de la tabla anterior dejan fuera (58 MiB con `--hz`).
- ⏱️ **En qué se va el tiempo:** una comprobación de Qwen3-0.6B copia un 40 % más de datos por PCIe que con `--bit-split 3` y tarda el doble en restaurar los pesos: 29 en vez de 14 ms, unos 40 GB de BF16 por segundo. En Gemma 4 E2B son 99 en vez de 58 ms.
- 📈 **RAM durante la carga:** el proceso alcanzó un máximo de 1.2 GiB para Qwen3-0.6B, 3.2 GiB para Gemma 4 E2B y 5.6 GiB para Gemma 4 E4B (`grid`), sin contar el archivo del modelo mapeado.
- 🧮 **Búferes de comprobación:** 117 MiB de VRAM para Qwen3-0.6B, 136 MiB para Gemma 4 E2B, 187 MiB para Gemma 4 E4B, incluidos en el máximo.

<a id="kv-rings"></a>

### 🛟 Contextos más largos: anillos KV

Las capas con atención de ventana deslizante solo leen los últimos tokens (512 en Gemma 4 E4B). En CUDA su caché KV es un anillo: contiene la ventana y un bloque de prompt, sea cual sea `--ctx`. Está activo por defecto, con cualquier formato de pesos, para los modelos Gemma 4, Muse Glimmer, LFM3 y Mistral con ventana.

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | Caché KV, completa | Caché KV, anillos | VRAM máxima con anillos |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB, no cabe | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB, no cabe | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB, no cabe | **618.5 MiB** | 3631 MiB (`grid-small`) |

**Cómo leer las cifras**

- 🎯 **Misma salida.** Los tokens y logits son idénticos bit a bit a los de la caché completa con la misma longitud de bloque de prompt (`AMAF_PREFILL_T`), comprobado en E4B más allá del final del anillo y en modelos sintéticos de las cuatro familias.
- 🚀 **Misma velocidad:** Gemma 4 E2B `--hz` decodifica a 37.1 tok/s con anillos y a 37.0 sin ellos.
- 🐢 **Los prompts largos son lentos cuando la VRAM está casi llena.** El bloque de prompt se reduce con la VRAM libre, y `--bit-split` copia los pesos una vez por bloque: E4B con `grid` lee un prompt a 124 tok/s con `--ctx 4096` y bloques de 64 como máximo, y a 33 tok/s con bloques de 16. Las filas de 20480 y 36864 se ejecutaron con un prompt corto: muestran que el contexto cabe, no la velocidad al llenarlo.
- 🗜️ **`--kvz` desactiva los anillos.** Mantiene comprimido todo el contexto, lo que en estos modelos ocupa más VRAM que los anillos en cuanto el contexto es mucho más largo que la ventana.
- 🔧 `AMAF_KV_RING=0` recupera las cachés completas. Los anillos no se usan con `--gpus`, Vulkan ni Metal.

<a id="bit-split-recurrent"></a>

### 🔁 Modelos recurrentes y en bucle

`--bit-split` también ejecuta LFM3, Qwen3.5, Nanbeige, SenseNova-Loop y Dory 2.0. Un borrador cambia los estados recurrentes de LFM3, Qwen3.5, SenseNova-Loop y Dory 2.0, así que AmaFloat conserva una copia anterior al borrador y, cuando la comprobación ha decidido, repite solo los tokens aceptados. Los modelos en bucle leen la misma matriz en cada pasada, y una comprobación copia cada vez sus bits bajos por PCIe.

Media de 3 prompts, 160 tokens, `--ctx 1024`. **RTX 3050 Laptop 4 GB:**

| Modelo | Modo | Pesos en VRAM | VRAM máxima | RAM del host | Decodificación | Borradores aceptados |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LFM3-1.7B** | BF16 | 3296.7 MiB | 3527 MiB | – | 46.9 tok/s | – |
| | `--hz` | 2250.0 MiB | 2631 MiB | – | 57.6 tok/s | – |
| | **`--bit-split 3`** | **1425.8 MiB (43 %)** | **1769 MiB** | **824 MiB** | **31.9 tok/s** | 81 % |
| | `--bit-split grid` | 1163.7 MiB (35 %) | 1515 MiB | 1097 MiB | 28.3 tok/s | 86 % |
| **Qwen3.5-0.8B** | BF16 | 1434.1 MiB | 1735 MiB | – | 99.8 tok/s | – |
| | `--hz` | 988.6 MiB | 1351 MiB | – | 117.4 tok/s | – |
| | **`--bit-split 3`** | **630.0 MiB (44 %)** | **1063 MiB** | **359 MiB** | **68.2 tok/s** | 82 % |
| | `--bit-split grid` | 499.5 MiB (35 %) | 935 MiB | 492 MiB | 52.8 tok/s | 73 % |

**Tesla T4 16 GB** (Colab):

| Modelo | Modo | Pesos en VRAM | VRAM máxima | RAM del host | Decodificación | Borradores aceptados |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Dory 2.0 4B** | BF16 | 7665.8 MiB | 8053 MiB | – | 14.1 tok/s | – |
| | `--hz` | 5267.4 MiB | 5909 MiB | – | 10.7 tok/s | – |
| | **`--bit-split 3`** | **3350.9 MiB (44 %)** | **3993 MiB** | **1916 MiB** | **6.9 tok/s** | 80 % |
| | `--bit-split grid` | 2665.1 MiB (35 %) | 3321 MiB | 2631 MiB | 6.2 tok/s | 77 % |
| **Nanbeige4.3-3B** | BF16 | 7953.0 MiB | 8405 MiB | – | 18.6 tok/s | – |
| | `--hz` | 5435.6 MiB | 6133 MiB | – | 13.6 tok/s | – |
| | **`--bit-split 3`** | **3447.4 MiB (43 %)** | **4091 MiB** | **1988 MiB** | **7.1 tok/s** | 65 % |
| | `--bit-split grid` | 2619.5 MiB (33 %) | 3293 MiB | 2828 MiB | 6.9 tok/s | 60 % |
| **SenseNova-Loop 9B** | `--hz` | 11549.3 MiB | 12757 MiB | – | 9.1 tok/s | – |
| | **`--bit-split 3`** | **7280.3 MiB (43 %)** | **8575 MiB** | **4269 MiB** | **5.5 tok/s** | 88 % |
| | `--bit-split grid` | 5763.1 MiB (34 %) | 7107 MiB | 5942 MiB | 4.2 tok/s | 86 % |

**Cómo leer las cifras**

- 🎯 **Idéntico bit a bit:** 96 tokens voraces del primer prompt y todos sus logits coinciden con la ejecución BF16 en todos los modelos y en ambos modos. SenseNova-Loop se comparó con `--hz`, ya que sus pesos BF16 no caben en una T4.
- 💾 **Compras VRAM y pagas con velocidad.** La decodificación va al 37–68 % de la velocidad de BF16. La mayor parte del tiempo se va en los borradores, no en PCIe: el 57 % de una ronda para LFM3-1.7B en la RTX 3050, cerca del 65 % para Dory 2.0 y Nanbeige en la T4.
- 🧮 **Los búferes de comprobación**, con las copias de los estados, ocupan 106–151 MiB en los modelos de la 3050, 198–225 MiB en Dory 2.0 y Nanbeige y 424–466 MiB en SenseNova-Loop. Están incluidos en el máximo.

<a id="several-gpus"></a>

## 🔗 Repartir un modelo entre varias GPU CUDA: `--gpus`

`--gpus` ejecuta un modelo en varias tarjetas NVIDIA, para modelos mayores que cualquiera de ellas.

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

Las mismas opciones funcionan con `serve`, `amafloat-run` y `amafloat-serve`. Indica al menos dos números CUDA distintos en orden de ejecución, relativos a `CUDA_VISIBLE_DEVICES`. Por defecto el motor reparte por igual las capas consecutivas. Para tarjetas desiguales, da un número positivo de capas por GPU que sume el total de capas del modelo. La primera GPU guarda el embedding y los pesos de salida compartidos. Un cabezal de salida no compartido vive en la última GPU, salvo que MTP lo necesite en la primera. Cada tarjeta necesita también sitio para su propia caché y su espacio de trabajo.

Las etapas se ejecutan en orden para cada token. Esto aumenta la capacidad y puede añadir latencia de transferencia. Usa `AMAF_GPU_HOST_COPY=1` para pasar las transferencias por la RAM del host. Para una comparación bit a bit con una sola GPU, define `AMAF_PREFILL=0` en ambas ejecuciones y usa GPU iguales. Consulta el [cuaderno de Kaggle](../../../notebooks/amafloat_kaggle.ipynb) para ver una comparación de trazas.

El pipeline CUDA admite pesos BF16 y `--hz` con `--kvz` opcional para modelos tipo Llama, Qwen3.5, SenseNova-Loop, LFM3, Muse Glimmer, Gemma 4 y Qwen4 MoE.

- 💎 **Gemma 4:** las filas KV compartidas cruzan entre GPU cuando hace falta. Con `--kvz`, el reparto automático mantiene las capas compartidas y sus fuentes KV en la última GPU. Un reparto manual debe hacer lo mismo.
- 🔁 **Modelos en bucle** como Nanbeige y SenseNova-Loop: cuenta cada capa física una sola vez en `--gpu-layers`. Cada pasada reutiliza los pesos y tiene su propio estado KV. Dory 2.0 funciona solo en una GPU.
- 🧩 **Qwen4 MoE:** `--expert-vram` y `--reserve` se aplican por GPU. Cada etapa gestiona sus propios expertos y su caché.

**Decodificación especulativa.** Usa `--spec` con los ejecutables del motor para la decodificación especulativa con búsqueda en el prompt. Por ejemplo:

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

Los modelos Qwen3.5 y SenseNova-Loop con pesos MTP pueden usar `--mtp`. Los modelos pre-norm tipo Llama compatibles, además de Muse Glimmer y Qwen4 (una GPU), pueden usar `--dflash /path/to/draft` (CUDA o `--backend vulkan`; no Metal). Ambos métodos de borrador usan la primera GPU y requieren que `--kvz` esté desactivado. Gemma 4 tiene su propio modelo borrador: `--assistant /path/to/gemma-4-E2B-it-assistant` (CUDA, una GPU; BF16 o `--hz`). Con varias GPU, los modelos en bucle y MTP procesan los prompts token a token.

La ejecución en varias GPU excluye los pesos de 8 bits, el perfilado por operación y `--no-mega`.

<details>
<summary><b>Pruebas para colaboradores</b></summary>

Para comprobar la verificación especulativa y la reversión desde una copia con CUDA, ejecuta las pruebas sintéticas de Gemma 4 y de modelos en bucle. Usan los dispositivos CUDA 0 y 1 cuando están disponibles. Con una sola GPU ejercitan ambas etapas en el mismo dispositivo, así que revisa los números impresos.

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

Para Qwen4 MoE, define `AMAF_TEST_MODEL` con la ruta absoluta de un checkpoint BF16 pequeño y ejecuta `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture` con `AMAF_PREFILL=0`. El modelo de referencia debe caber en una GPU con descarga de expertos.

</details>

---

# 🗜️ Parte 3 · Trabaja con archivos

<a id="codec-commands"></a>

## 📦 Comandos del códec

Estos comandos trabajan directamente con archivos locales y no necesitan GPU. `compress`, `decompress`, `check` e `info` también aceptan un directorio de fragmentos.

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> Conserva el original hasta que `verify` haya terminado bien.

`verify` compara con el original. `check` decodifica el archivo y comprueba las sumas de verificación de los tensores si las hay. Usa `amafloat bench model.safetensors` para la comparación de GEMV en CPU.

Para un modelo que es una pequeña edición de otro, `--base` guarda solo la diferencia (archivos sueltos; se necesita la base para decodificar):

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 Búsqueda de patrones

`amafloat scan` busca estructura aprovechable por la codificación sin pérdidas en modelos `.gguf`, `.safetensors` y `.amaf`, y cuenta en bytes el ahorro neto de VRAM. Nunca modifica el modelo.

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only` codifica los pesos, los decodifica y cuenta el ahorro, sin la búsqueda estadística. Un `scan` normal hace lo mismo y además busca patrones que podrían servir para futuros códecs.

La referencia de VRAM sigue el valor efectivo de `tie_word_embeddings` del `config.json` adyacente, con los mismos valores por defecto que el motor. Sin esos metadatos, cada tensor almacenado cuenta por separado. Que los bytes del embedding y de la cabeza de salida sean iguales es otra oportunidad de deduplicación en disco; la igualdad por sí sola no implica VRAM compartida. El informe JSON registra esta suposición en `detectorConfig.allocationPolicy`.

| Estado | Qué significa |
| :--- | :--- |
| `encoded` | Cada tensor se codificó y decodificó bit a bit en la CPU |
| `measured` | Con `--gpu`: también se decodificó y comparó en la GPU, y el contador de memoria libre del controlador muestra al menos el 90 % del ahorro calculado en una muestra de hasta 1 GiB |
| `potential` | Estructura con un ahorro estimado y todavía sin códec: se lista aparte y nunca se suma al total de VRAM |
| `disk` | Solo ahorra tamaño de archivo, por ejemplo guardando una vez los bytes iguales del embedding y `lm_head`; si se comparten en ejecución se determina aparte |

> [!NOTE]
> Es una herramienta de investigación: ningún motor usa todavía estos códecs para inferencia, y una representación más pequeña puede tardar más en decodificarse.

### 🧩 Códecs que cuentan para el total de VRAM

| Códec | Qué hace |
| :--- | :--- |
| `shared_dict` | Un diccionario común para tensores F32 con el mismo papel en distintas capas |
| `block_huffman` | Tablas Huffman compartidas entre tensores del mismo tipo |
| `block_rans` | Sistemas numéricos asimétricos por rangos (rANS) con un contexto por grupo de pesos |
| `lo_given_hi` | Los cinco bits superiores de cada byte bajo sin comprimir de un tensor BF16 `.amaf`, con una tabla elegida por el byte alto |

### 🔭 Patrones señalados como potenciales

| Patrón | Qué busca |
| :--- | :--- |
| `row_formula` | Filas o columnas que son una suma ponderada corta de otras, como la misma dimensión en los dos cabezales de consulta de un grupo GQA. Se mide en posiciones no usadas para ajustar la fórmula, descontando sus coeficientes. Por ello, analizar un modelo de 0.6B tarda unos tres minutos |
| `head_pair` | La misma estructura comprobada directamente: en la atención de consultas agrupadas, los cabezales `2i` y `2i+1` tienen filas de `q_proj` y columnas de `o_proj` parecidas, así que solo se guarda una escala por fila y ningún índice |
| `prev_layer` | Cada tensor a partir del mismo tensor una capa más abajo (`a · previous + b`), contando solo lo que ahorra más allá de predecir con la media: los pesos de LayerNorm se siguen unos a otros |
| `neuron_link` | Matrices MLP emparejadas neurona a neurona (fila `i` de `gate_proj` y `up_proj`, columna `i` de `down_proj`), con cada vector predicho a partir de los decodificados antes |

En tensores de coma flotante (safetensors y GGUF), tensores GGUF cuantizados y las secciones almacenadas de los tensores `.amaf`, el análisis ejecuta también los detectores de AmaBits y compara los tensores entre sí (duplicados, pares correlacionados, bandas de filas parecidas). Los ID y los recuentos de bytes coinciden con el análisis profundo de AmaBits. `row_formula` no procede de AmaBits.

<details>
<summary><b>Por dentro: detalles de los códecs y qué incluyen las cifras</b></summary>

- **`block_huffman`** compara tablas Huffman de longitud limitada de distintos tamaños con almacenamiento de ancho fijo para cada campo. Q2_K codifica el mínimo del superbloque por separado de su escala. Q4_K y Q5_K codifican pares adyacentes usando el punto cero derivado de las escalas y los mínimos de cada grupo. Las subescalas de Q3_K y los pesos de Q6_K se recomponen a partir de planos de bits divididos y se codifican por pares. En BF16 y F16 sin empaquetar, cuatro bits del byte alto eligen una tabla para el byte bajo.
- **`block_huffman` en TQ1_0:** para bloques canónicos con un número fijo de ceros, ordena las posiciones de los ceros sobre los 256 trits a la vez. Con 84 ceros, dos bloques usan 803 bits incluidos los signos, más las escalas. Cada flujo empieza con una escala FP16 codificada de forma independiente y guarda las siguientes como diferencias de sus patrones de bits.
- **`block_rans`:** para Q4_0, Q5_0, Q8_0, Q4_K y Q5_K registra la posición del primer código extremo en cada grupo de 32 pesos, con un caso explícito para los grupos que no tienen ninguno. Las posiciones anteriores y posteriores usan distribuciones distintas. Q6_K usa la escala de su subbloque. Para BF16, F16, I8 y FP8, el codificador clasifica grupos de 256 valores por magnitud media y guarda la clase en el flujo.
- **Un resultado por tipo.** Cuando se ejecutan ambos códecs de bloques, el analizador verifica los dos y cuenta solo el más pequeño. La GPU decodifica el códec elegido para cada tipo.
- **Se cuenta todo.** Las métricas JSON `huffmanBytes` y `ransBytes` incluyen tablas, desplazamientos, alineación y relleno. La longitud del flujo es de 16 bloques para Q2_K y Q3_K, 32 de Q4_K a Q6_K, 128 para las demás cuantizaciones compatibles y 2048 valores para los escalares. Los bloques de datos son de 32 MiB como máximo. Todos los tipos comparten una ventana de decodificación de hasta 8 MiB, incluida en `summary.vramNetBytes` y `summary.vramNetPct`. La muestra en GPU mide los búferes almacenados por separado de la ventana.
- **Nada se cuenta dos veces.** Los tensores F32 que solo contienen valores BF16 o FP16 quedan fuera de `shared_dict`: AmaFloat ya los guarda como pesos de 16 bits. `compress` guarda una sola vez los tensores idénticos. Los demás dtype se omiten.

</details>

---

# 🛠️ Parte 4 · Compila y arregla

<a id="source-builds"></a>

## 🔨 Compilar desde el código

### 🌋 Vulkan

Instala Rust y `glslc`, y ejecuta estos comandos desde la raíz del repositorio.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ Megakernel CUDA

Instala el toolkit de CUDA y un controlador compatible con su versión. Consulta las [instrucciones de compilación con CUDA](serving.md#2-build), que incluyen la configuración de Windows y la compilación aparte para [GTX 10xx / P100](older-gpus.md). Compila la CLI y el motor con sus features por defecto.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

La [integración con mistral.rs](README.md#mistralrs), que va aparte, usa su propio ejecutable. En el espacio de trabajo de integración `mistral.rs-amafloat`, compila con CUDA y sin Flash Attention.

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 Solución de problemas

| Síntoma | Solución |
| :--- | :--- |
| **No matching distribution** | Comprueba tu sistema operativo y la arquitectura de la CPU. En Linux, `ldd --version` muestra la versión de glibc. Para otros entornos, [compila desde el código](#source-builds) |
| **GPU check failed** | Ejecuta `amafloat doctor` y revisa el controlador de Vulkan. Los wheels de PyPI usan Vulkan incluso en GPU NVIDIA. `--backend` solo puede elegir un backend compilado en el motor instalado |
| **Memoria insuficiente** | Prueba `amafloat run owner/model --ctx 1024` o un modelo más pequeño. Con una compilación CUDA, consulta la [Parte 2](#fit-a-bigger-model) |
| **Contexto lleno** | Usa `/clear`, o aumenta `--ctx` si la memoria lo permite. La misma opción funciona con `serve` y `benchmark` |
| **Falta un ejecutable** | Mantén juntos los tres ejecutables. Si instalaste con pip, activa el entorno donde instalaste el paquete |

¿Otro problema? [Abre una incidencia](https://github.com/AmaLS367/AmaFloat/issues/new/choose) con la salida completa.

---

⬅️ [Resumen](README.md) · [🌐 Todos los idiomas](../README.md) · [Servidor](serving.md) ➡️
