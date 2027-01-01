🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · [简体中文](../zh-CN/serving.md) · [日本語](../ja/serving.md) · [한국어](../ko/serving.md) · **Español** · [Português (Brasil)](../pt-BR/serving.md) · [Français](../fr/serving.md) · [Deutsch](../de/serving.md) · [Italiano](../it/serving.md) · [Türkçe](../tr/serving.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · **Servidor** · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../serving.md), prevalece el original.

---

# 🛰️ Servir modelos AmaFloat con las API de OpenAI, Ollama y Anthropic

`amafloat-serve` ejecuta un modelo en el motor de AmaFloat (megakernel CUDA, Vulkan o Metal) y lo sirve por HTTP con tres API a la vez: OpenAI (`/v1/chat/completions`), Ollama (`/api/chat`) y Anthropic (`/v1/messages`). Lo puede usar cualquier cliente que hable una de ellas: Unsloth Studio, Open WebUI, los paquetes de Python `openai`, `ollama` y `anthropic`, `curl` y otros.

> [!NOTE]
> Los pesos permanecen comprimidos sin pérdidas en VRAM (`--hz`). Las salidas son iguales a las de BF16 bit a bit, con cerca de 2/3 de la memoria.

- 📋 [1. Requisitos](#1-requirements)
- 🔨 [2. Compilar](#2-build)
- 📥 [3. Conseguir un modelo](#3-get-a-model)
- 🚀 [4. Iniciar el servidor](#4-start-the-server)
- ✅ [5. Comprobar que funciona](#5-check-that-it-works)
- 🦥 [6. Conectar Unsloth Studio](#6-connect-unsloth-studio)
- 🔌 [7. Otros clientes](#7-other-clients)
- 🌐 [8. Acceso desde otro equipo](#8-access-from-another-machine)
- 📖 [9. Referencia de la API](#9-api-reference)
- ⚠️ [10. Limitaciones](#10-limitations)
- 🛠️ [11. Solución de problemas](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. Requisitos

**El camino más rápido (sin toolkit de CUDA ni Rust):** instala el paquete de PyPI (`pip install amafloat`) o descarga un ZIP de [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) (Windows x64 y Linux x86-64 glibc 2.39+, controlador Vulkan 1.2 en AMD / Intel / NVIDIA, más `curl`) y ejecuta `amafloat serve owner/model`; consulta [la guía de la CLI](cli.md).

**Para compilar desde el código** (necesario para el megakernel CUDA, `--mtp` o Metal en macOS):

- **CUDA (NVIDIA):** Turing o posterior (`sm_75+`: T4, RTX 20xx–50xx, A10, A100, L4, H100, ...), toolkit de CUDA (12.x o 13.x) con un controlador acorde (`nvidia-smi`), Linux o Windows. GTX 10xx y P100: consulta [GPU NVIDIA antiguas](older-gpus.md).
- **Vulkan (AMD / Intel / NVIDIA):** controlador Vulkan 1.2 y `glslc` (shaderc / Vulkan SDK).
- **Metal (Apple Silicon):** macOS con Metal 3, `glslc` y `spirv-cross` (`brew install shaderc spirv-cross`; aún sin ejecutar en hardware de Apple).
- **Solo CPU / Mock:** no hace falta toolkit de GPU (`--no-default-features`).
- **Rust:** instálalo con [rustup](https://rustup.rs).

<a id="2-build"></a>

## 🔨 2. Compilar

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

Esto genera tres ejecutables en `target/release/`:

| Ejecutable | Propósito |
| :--- | :--- |
| `amafloat` | Chatear, descargar modelos, iniciar el servidor, comprimir `.safetensors` a `.amaf` ([guía](cli.md)) |
| `amafloat-run` | Ejecutar un prompt desde la línea de comandos (velocidad, VRAM, perplejidad) |
| `amafloat-serve` | El servidor (API de OpenAI, Ollama y Anthropic) |

El toolkit de CUDA se detecta automáticamente a partir de `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH` o rutas estándar (`.cargo/config.toml` solo define `CUDA_COMPUTE_CAP` y `CUDARC_CUDA_VERSION`). En Windows con CUDA 13+, compila desde un símbolo del sistema x64 Native Tools de Visual Studio (`vcvars64.bat`) con `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` (lo necesita `candle-kernels`), y añade `<CUDA>\bin\x64` a `PATH` si ejecutas el `.exe` compilado directamente, sin `cargo run`.

**¿GTX 10xx o P100?** Necesitan su propia compilación con CUDA 12: consulta [GPU NVIDIA antiguas](older-gpus.md).

La primera compilación tarda un rato, sobre todo por los kernels CUDA de candle. En un equipo de 2 núcleos tarda unos 25 minutos.

<a id="3-get-a-model"></a>

## 📥 3. Conseguir un modelo

**Opción A: un modelo ya preparado.** La [colección de AmaFloat](https://hf.co/collections/AmaLS367/amafloat) en Hugging Face tiene modelos ya comprimidos a `.amaf`, con su configuración y su tokenizador:

```bash
pip install -U "huggingface_hub[hf_xet]"
hf download AmaLS367/Qwen3.5-0.8B-AmaFloat --local-dir models/Qwen3.5-0.8B-AmaFloat
```

- `AmaLS367/SmolLM2-360M-Instruct-AmaFloat`
- `AmaLS367/Qwen2.5-0.5B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-0.6B-AmaFloat`
- `AmaLS367/Qwen3.5-0.8B-AmaFloat`
- `AmaLS367/LFM3-1.7B-AmaFloat`
- `AmaLS367/gemma-4-E2B-it-AmaFloat`
- `AmaLS367/Nanbeige4.3-3B-AmaFloat`
- `AmaLS367/Phi-4-mini-instruct-AmaFloat`
- `AmaLS367/Phi-3.5-mini-instruct-AmaFloat`
- `AmaLS367/Qwen2.5-7B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-8B-AmaFloat`
- `AmaLS367/Qwen3.5-9B-AmaFloat`
- `AmaLS367/SenseNova-Loop-9B-AmaFloat` (necesita AmaFloat 0.3.0)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat` (necesita AmaFloat 0.3.0 compilado desde el código con CUDA)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat` (unos 38 GB de VRAM)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat` (MoE, 76 GB: los expertos que no caben en VRAM se ejecutan desde la RAM del host)

Con `--hz` los pesos ocupan cerca de 2/3 de su tamaño BF16, más o menos 1.35 GB de VRAM por cada mil millones de parámetros. Deja alrededor de 1 GB más para la caché KV y los búferes. Qwen4-35B-A3B es la excepción: con todos los expertos en la RAM del host ocupa 4129 MiB de VRAM más el contexto CUDA, y la RAM del host guarda los expertos que no caben (hasta 44920 MiB, consulta [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)).

**Opción B: comprimir un modelo tú mismo.** Descarga el modelo BF16 original y luego comprime sus pesos:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

Un directorio se comprime en un directorio de fragmentos `.amaf`, uno por cada archivo `.safetensors`. Conserva el directorio original: el servidor lee de él `config.json`, `tokenizer.json` y la plantilla de chat.

**Arquitecturas compatibles:** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0 (solo CUDA), Muse Glimmer 1.5 y modelos tipo Llama (Llama, Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). Los pesos deben ser BF16.

<a id="4-start-the-server"></a>

## 🚀 4. Iniciar el servidor

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

Cuando está listo imprime:

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

El servidor está ahora en `http://127.0.0.1:8080/v1`. Imprime una línea por petición con la velocidad de prefill y de decodificación.

<a id="options"></a>

### Opciones

| Opción | Por defecto | Significado |
| :--- | :--- | :--- |
| `--model <dir>` | obligatorio | Directorio con `config.json`, `tokenizer.json` y la configuración del tokenizador |
| `--weights <path>...` | los `*.safetensors` del modelo | Archivos `.amaf`, o un directorio de fragmentos `.amaf` |
| `--hz` | desactivado | Mantener los pesos comprimidos en VRAM (recomendado). Sin ella los pesos están en BF16 en la VRAM |
| `--kvz` | desactivado | Caché KV comprimida sin pérdidas (`~0.77–0.81×` de VRAM de KV) en modelos tipo Llama, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer y Qwen4; no en Dory 2.0 |
| `--spec` | desactivado | Decodificación especulativa con borradores por búsqueda en el prompt, para peticiones voraces y con muestreo, salida estructurada y logprobs (megakernel CUDA; Vulkan para modelos tipo Llama solo de atención y Qwen4 sin `--kvz`; la misma salida que sin ella, con la misma semilla) |
| `--mtp` | desactivado | Solo Qwen3.5 y SenseNova-Loop (megakernel CUDA, implica `--spec`, no con `--kvz`): borradores con el cabezal `mtp.*` |
| `--dflash <dir>` | desactivado | Modelo de borrador DFlash 2 (`config.json` + `.amaf` o `.safetensors`) para objetivos tipo Llama como Nanbeige 4.3, y Muse Glimmer / Qwen4 en una GPU (megakernel CUDA o Vulkan, implica `--spec`, no con `--kvz` / `--mtp`) |
| `--assistant <dir>` | desactivado | El asistente Gemma 4 de Google (`google/gemma-4-E2B-it-assistant` / `-E4B-`) como borrador para su Gemma 4 (megakernel CUDA en una GPU, implica `--spec`, no con `--kvz` / `--bit-split` / `--parallel`) |
| `--backend <api>` | `cuda` (si está compilado), si no `metal` / `vulkan` | Backend de GPU: `cuda`, `vulkan`, `metal` o [`opengl`](older-gpus.md#opengl) (Linux, GPU muy antiguas) |
| `--device <n>` | primera GPU dedicada | Índice del dispositivo Vulkan (en el orden de `gpu-bench list`, o `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle` (referencia en CPU con `--cpu`) o `mock` ([pruebas de clientes sin GPU](#mock-engine)) |
| `--ctx <n>` | 4096 | Longitud del contexto (caché KV) para modelos tipo Llama y Qwen4. Qwen3.5 siempre tiene 8192 |
| `--host <addr>` | `127.0.0.1` | Dirección en la que escuchar; `0.0.0.0` para todas las interfaces |
| `--port <n>` | `8080` | Puerto |
| `--alias <name>` | nombre del directorio | ID del modelo que informa `/v1/models` |
| `--api-key <key>` | ninguno | Exigir `Authorization: Bearer <key>` (o `x-api-key: <key>`). Repítela, o separa las claves con comas, para aceptar varias; `AMAFLOAT_API_KEY` también sirve |
| `--cors-origin <url>` | cualquier origen | Orígenes de navegador permitidos por CORS, p. ej. `http://localhost:3000`; repítela para varios |
| `--parallel <n>` | 1 | Peticiones generadas al mismo tiempo (1–4), consulta [Cómo se procesan las peticiones](#conversation-cache). Cada una tiene su propia caché KV de `--ctx` tokens en VRAM |
| `--max-queue <n>` | 64 | Las peticiones en espera del modelo que superen este número reciben `503` con `Retry-After` (0: sin límite) |
| `--rate-limit <n>` | desactivado | Peticiones por minuto por IP de cliente; las que lo superen reciben `429` con `Retry-After`. `/health` y `/metrics` están exentos |
| `--no-access-log` | desactivado | Dejar de imprimir una línea por petición HTTP (cliente, método, ruta, estado, tiempo) |
| `--config <file>` | ninguno | Leer las opciones de un archivo TOML o JSON ([abajo](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | Variables por defecto de la plantilla de chat, p. ej. `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`: el razonamiento va a `reasoning_content`; `none`: se queda en `content` |
| `--cache-slots <n>` | 8 | Conversaciones anteriores guardadas en la RAM del host ([Caché de conversaciones](#conversation-cache)); 0 la desactiva |
| `--cache-ram <MiB>` | 4096 | RAM del host para esas conversaciones |
| `--cachez` | desactivado | Comprimirlas sin pérdidas a cerca de ⅔ de la RAM ([Caché de conversaciones](#conversation-cache)) |
| `--gpus <ids>` | una GPU | CUDA: repartir las capas entre varias GPU, p. ej. `0,1`; `--gpu-layers 10,18` fija las capas por GPU ([detalles](cli.md#several-gpus)) |
| `--variant <name=path>` | ninguno | LFM3, CUDA: servir copias editadas del modelo junto a él ([Variantes de modelo](#model-variants)) |
| `--offload [N]` | desactivado | Modelos densos, CUDA: las últimas N capas en la RAM del host; sin número, tantas como no quepan en VRAM ([detalles](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie`: la GPU las lee por PCIe; `cpu` / `cpu-hz`: la CPU calcula con pesos BF16 / comprimidos |
| `--bit-split [MODE]` | desactivado | Modelos densos (no Qwen4 MoE), CUDA: cerca del 44 % de los pesos BF16 en VRAM (34 % con `grid`), los demás bits en la RAM del host, las mismas respuestas que BF16. No con `--hz` ni `--spec` ([detalles](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | VRAM libre | Solo Qwen4: VRAM para los expertos enrutados; el resto se queda en la RAM del host |
| `--expert-cache` | desactivado | Solo Qwen4: los expertos más usados pasan a la VRAM de expertos (×2.6 en decodificación con un presupuesto de 24 GB). En CUDA cada experto se guarda una sola vez, en VRAM o en la RAM del host; en Vulkan / Metal la RAM del host los guarda todos |
| `--reserve <MiB>` | 1024 | Solo Qwen4: VRAM que dejar libre al colocar los expertos |
| `--kv-host` | desactivado | Solo Qwen4: caché KV en la RAM del host (contextos largos) |

<a id="model-variants"></a>

### Variantes de modelo

`--variant NAME=PATH` (repetible) sirve copias editadas del modelo junto a él. `PATH` es un delta `.amaf` (`amafloat compress --base`), pesos normales (`.amaf` / `.safetensors`) o un directorio con ellos. Los tensores iguales a los de la base se comparten en VRAM.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

Una petición cuyo `model` sea `heretic` usa esos pesos; cualquier otro nombre usa la base. `/v1/models` y `/api/tags` muestran ambos. El cambio tarda decenas de milisegundos, y cada modelo conserva sus propias entradas en la caché de conversaciones. Solo LFM3 en el megakernel CUDA; no con `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash` ni `--gpus`.

<a id="config-file"></a>

### Archivo de configuración

Todas las opciones pueden venir también de un archivo TOML (o `.json`): las claves son los nombres largos de las opciones y las listas repiten la opción. Las opciones de la línea de comandos tienen prioridad sobre el archivo.

```toml
# serve.toml
model = "models/qwen3.5-0.8B"
weights = ["qwen.amaf"]
hz = true
host = "0.0.0.0"
port = 8080
api_key = ["key-for-studio", "key-for-webui"]
rate_limit = 120
chat_template_kwargs = { enable_thinking = true }
```

```bash
./target/release/amafloat-serve --config serve.toml
./target/release/amafloat-serve --config serve.toml --port 8081   # same, another port
```

### Detener el servidor

`Ctrl-C` o `SIGTERM` (`systemctl stop`, `docker stop`) deja de aceptar conexiones y permite que terminen las peticiones en curso, incluidos los streams; un segundo `Ctrl-C` sale al instante.

### Ejemplos

```bash
# Qwen3 8B with a 16k context
./target/release/amafloat-serve --model models/Qwen3-8B-AmaFloat --weights models/Qwen3-8B-AmaFloat \
    --hz --ctx 16384

# Thinking on by default (Qwen3, Qwen3.5)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat --weights models/Qwen3.5-0.8B-AmaFloat \
    --hz --chat-template-kwargs '{"enable_thinking": true}'

# Qwen4 MoE larger than VRAM: the experts that do not fit stay in host RAM
./target/release/amafloat-serve --model models/Qwen4-35B-A3B-AmaFloat --weights models/Qwen4-35B-A3B-AmaFloat \
    --hz --ctx 32768
```

<a id="5-check-that-it-works"></a>

## ✅ 5. Comprobar que funciona

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

Añade `"stream": true` para recibir la respuesta token a token (Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Conectar Unsloth Studio

Probado con Unsloth Studio 2026.12.5 en Linux.

**1. Instala e inicia Studio.** Consulta la [documentación de Unsloth](https://unsloth.ai/docs/get-started/install/linux) para más detalles.

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Para usar Studio solo para chatear con AmaFloat, puedes omitir PyTorch, que ocupa varios GB: `curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. En ese caso no se puede entrenar en Studio.

Abre `http://127.0.0.1:8888` y crea una contraseña en el primer arranque.

**2. Inicia `amafloat-serve`** como en la [sección 4](#4-start-the-server), en el puerto 8080 (o cualquier otro que no sea el de Studio).

**3. Añade la conexión.**

1. En Studio, abre **Settings** (icono de engranaje, abajo a la izquierda) → **Connections**.
2. En **Add a connection**, elige **Custom**.
3. Rellena:
   - **Connection name**: `AmaFloat` (cualquier nombre).
   - **API type**: `OpenAI Chat Completions` (el valor por defecto).
   - **Base URL**: `http://127.0.0.1:8080/v1`.
   - **API key**: déjalo vacío, salvo que hayas iniciado el servidor con `--api-key`.
4. Haz clic en **Load available models**. Studio lee `/v1/models` y marca el modelo.
5. Haz clic en **Add connection**. La conexión aparece como **Connected**.

**4. Chatea.** Cierra Settings, haz clic en el selector de modelo del cuadro de mensaje (**Select model**), abre la pestaña **AmaFloat** y elige el modelo. Los ajustes de muestreo de Studio (temperature, top-p, top-k, min-p, penalizaciones, máximo de tokens) se pasan al servidor.

Los botones **Search** y **Tools** de Studio usan llamadas a herramientas, que el servidor admite para los modelos Qwen, Gemma 4 y Muse Glimmer (consulta [Llamadas a herramientas](#tool-calls)).

<a id="7-other-clients"></a>

## 🔌 7. Otros clientes

Usa estos ajustes con cualquier cliente compatible con OpenAI:

| Ajuste | Valor |
| :--- | :--- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | la clave de `--api-key`; sin `--api-key`, cualquier texto (se ignora) |
| Modelo | el ID de `/v1/models` (el nombre del directorio, o `--alias`) |

**Clientes probados.** Comprobamos todos los clientes siguientes con `amafloat-serve` el 2026-12-09, con Qwen3.5-0.8B y los pasos que se indican aquí:

| Cliente | Versión | Qué se comprobó |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | Prueba de conexión, lista de modelos, chat con historial, streaming |
| Open WebUI | 0.14.0 (Docker) | Comprobación de conexión con clave de API, chat, streaming, títulos de chat y preguntas de seguimiento |
| SillyTavern | 1.19.1 | Conexión, lista de modelos, chat, streaming |
| LibreChat | 0.8.9 (Docker) | Endpoint personalizado, lista de modelos, chat, títulos de chat |
| Continue | CLI 1.5.47 | Respuesta en modo sin interfaz (`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, chat, streaming |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

Otros clientes compatibles con OpenAI deberían funcionar con los mismos ajustes, pero no los hemos probado.

### Python (paquete `openai`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Write a haiku about rivers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none", model="qwen3.5-0.8B")
print(llm.invoke("What is the capital of Italy?").content)
for chunk in llm.stream("Count from 1 to 5."):
    print(chunk.content, end="", flush=True)
```

<a id="open-webui"></a>

### Open WebUI

Open WebUI suele ejecutarse en Docker. Dentro de un contenedor, `127.0.0.1` es el propio contenedor, así que este necesita una forma de llegar al servidor del host.

**Linux (probado):** ejecuta el contenedor en la red del host. Entonces `127.0.0.1` es el host, y el servidor puede seguir escuchando solo en `127.0.0.1`. El puerto propio de Open WebUI pasa al 3000, porque el 8080 lo ocupa `amafloat-serve`:

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Abre `http://127.0.0.1:3000` y después:

1. Abre **Settings** → **Connections** (en la sección de administración).
2. Haz clic en **+** (**Add Connection**) → **OpenAI-Compatible (Chat Completions)**.
3. Pon `http://127.0.0.1:8080/v1` en **URL**. Deja **Auth** en **Bearer** e introduce la clave de API (cualquier texto si el servidor funciona sin `--api-key`).
4. Haz clic en **Verify Connection**. Open WebUI muestra "Server connection verified".
5. Haz clic en **Save**. El modelo aparece en el selector de modelos de un chat nuevo.

**macOS y Windows (Docker Desktop):** conserva el `-p 3000:8080` habitual de Open WebUI y usa `http://host.docker.internal:8080/v1` como URL. En Linux esto también funciona con `--add-host=host.docker.internal:host-gateway` y el servidor en `--host 0.0.0.0`, salvo que un cortafuegos bloquee el puente de Docker. `ufw` lo hace por defecto. En ese caso la comprobación de conexión agota el tiempo de espera, así que usa `--network host` como arriba.

### SillyTavern

1. Haz clic en el icono del enchufe (**API Connections**).
2. **API**: **Chat Completion**.
3. **Chat Completion Source**: **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)**: `http://127.0.0.1:8080/v1`. Añade la clave de API en **Custom API Key** si el servidor usa una.
5. Haz clic en **Connect**. El estado cambia a **Valid** y el modelo aparece en **Available Models**.

SillyTavern envía mensajes de sistema en mitad de la conversación. Algunas plantillas de chat, entre ellas la de Qwen3.5, solo aceptan mensajes de sistema al principio. Cuando una plantilla rechaza los mensajes, el servidor los mueve a posiciones que la plantilla acepta y vuelve a generar el prompt (consulta la [sección 9](#9-api-reference)).

### LibreChat

Añade un endpoint personalizado a `librechat.yaml`:

```yaml
endpoints:
  custom:
    - name: 'AmaFloat'
      apiKey: 'none'          # or the key from --api-key
      baseURL: 'http://127.0.0.1:8080/v1'
      models:
        default: ['qwen3.5-0.8B']
        fetch: true           # read the model list from /v1/models
      titleConvo: true
      titleModel: 'current_model'
```

Reinicia LibreChat y elige **AmaFloat** → el modelo en el menú de modelos.

La configuración Docker de LibreChat ejecuta la API en un contenedor, así que `127.0.0.1` tiene el mismo problema que con Open WebUI. Lo probamos en Linux con el servicio `api` en la red del host, usando este `docker-compose.override.yml`:

```yaml
services:
  api:
    network_mode: host
    ports: !reset []
    extra_hosts: !reset []
    environment:
      - MONGO_URI=mongodb://127.0.0.1:27017/LibreChat
      - MEILI_HOST=http://127.0.0.1:7700
    volumes:
      - type: bind
        source: ./librechat.yaml
        target: /app/librechat.yaml
  mongodb:
    ports: ["127.0.0.1:27017:27017"]
  meilisearch:
    ports: ["127.0.0.1:7700:7700"]
```

En Docker Desktop, usa `baseURL: 'http://host.docker.internal:8080/v1'` en su lugar.

### Continue

Pon el modelo en el `config.yaml` de Continue (`~/.continue/config.yaml`):

```yaml
name: amafloat
version: 0.0.1
schema: v1
models:
  - name: AmaFloat
    provider: openai
    model: qwen3.5-0.8B
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    roles: [chat, edit, apply]
```

Probado con la CLI de Continue (`cn -p "..." --config config.yaml`). Las extensiones de VS Code y JetBrains leen el mismo `config.yaml`, pero no las hemos probado. En modo agente el modelo puede llamar a herramientas si es uno de los que aparecen en [Llamadas a herramientas](#tool-calls).

<a id="8-access-from-another-machine"></a>

## 🌐 8. Acceso desde otro equipo

Por defecto el servidor solo acepta conexiones del mismo equipo. Tienes dos opciones:

- **Túnel SSH** (recomendado): en el equipo cliente, ejecuta `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` y usa allí `http://127.0.0.1:8080/v1`.
- **Escuchar en la red:** `--host 0.0.0.0 --api-key <secret>`, y después `http://<gpu-host>:8080/v1` con esa clave. El servidor habla HTTP sin cifrar. Úsalo solo en una red de confianza, o pon delante un proxy inverso con TLS.

<a id="9-api-reference"></a>

## 📖 9. Referencia de la API

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/health` | `{"status":"ok"}` cuando el modelo está cargado |
| `GET` | `/v1/models` | El modelo y sus copias `--variant`; `meta.n_ctx` es la longitud del contexto |
| `POST` | `/v1/chat/completions` | Chat; `stream` para SSE |
| `POST` | `/v1/completions` | Completado de texto sin plantilla; `stream` para SSE |
| `POST` | `/v1/audio/speech` | Texto a voz, cuando el modelo es de voz ([docs](speech.md)) |
| `POST` | `/apply-template` | Devuelve `{"prompt": ...}`: el prompt de chat que vería el modelo |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Contadores Prometheus: peticiones, tokens, tiempo, cola, caché |
| `POST` | `/v1/messages` | API Messages de Anthropic ([abajo](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic: longitud del prompt |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | API de Ollama ([abajo](#ollama-api)) |

**Campos de petición admitidos (OpenAI):** `messages`, `prompt`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (una cadena o una lista), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`, `n` (hasta 16), `logprobs`, `top_logprobs` (hasta 20), `logit_bias`, `echo` (`/v1/completions`), y dos campos ajenos a OpenAI: `json_schema` (un esquema, como en llama.cpp) y `grammar` (una [gramática Lark](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md) en el dialecto de llguidance). Los demás campos se ignoran.

- **`n`:** las opciones se generan una tras otra, con las semillas `seed`, `seed + 1`, ... El prompt se procesa una sola vez.
- **`logprobs`:** logaritmos de las probabilidades de la distribución propia del modelo (antes de los ajustes de muestreo, `logit_bias` y las restricciones). `/v1/completions` acepta `logprobs: <k>` como en la API antigua.
- **`echo`** (`/v1/completions`): el texto empieza con el prompt. Con `logprobs`, los tokens del prompt también reciben logaritmos de probabilidad (el primero, `null`), y `max_tokens: 0` devuelve solo eso: un medidor de perplejidad. En ese caso el prompt se introduce token a token desde una caché vacía, como `amafloat-run --ppl`, así que ambos dan la misma perplejidad (Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023 tokens: `12.5496` en los dos casos).
- **`logit_bias`:** `{"<token id>": bias}`, sumado a los logits; `-100` prohíbe un token. `/tokenize` da los ID.

- **Los valores de muestreo por defecto** vienen del `generation_config.json` del modelo. `temperature: 0` es decodificación voraz.
- **`max_tokens`** es por defecto el resto del contexto en el chat, y 16 en `/v1/completions` (como en la API de OpenAI).
- **Plantilla de chat:** la plantilla Jinja propia del modelo (`chat_template.jinja`, o `chat_template` en `tokenizer_config.json`), generada igual que lo hace `transformers`. Los modelos sin plantilla reciben ChatML o Llama 3, según sus tokens especiales.
- **Los modelos con razonamiento** (Qwen3, Qwen3.5, Qwen4) siguen el valor por defecto de su plantilla: desactivado en Qwen3.5 y activado en Qwen3. Actívalo o desactívalo por petición con `"chat_template_kwargs": {"enable_thinking": true}`. El texto del razonamiento se devuelve en `reasoning_content`, separado de `content`, salvo que el servidor funcione con `--reasoning-format none`.
- **El contenido de un mensaje** puede ser una cadena o una lista de partes `{"type": "text"}`. El rol `developer` se trata como `system`.
- **Plantillas estrictas:** si la plantilla de chat rechaza los mensajes, el servidor los reordena y vuelve a generar el prompt. Los mensajes de sistema iniciales se unen en uno, los posteriores pasan a ser mensajes de usuario, y los mensajes consecutivos del mismo rol se juntan. Si no queda ningún mensaje de usuario, el de sistema pasa a serlo. Solo si eso también falla la petición recibe el error de la plantilla (400).
- **`finish_reason`** es `stop` (fin de secuencia, una cadena de parada o el final de una gramática), `length` (se alcanzó `max_tokens` o el contexto está lleno) o `tool_calls`.
- **Los errores** usan el formato de OpenAI: `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 Llamadas a herramientas

Una petición con `tools` las recibe en su prompt, escritas por la plantilla de chat del modelo. Cuando el modelo llama a una herramienta, la respuesta contiene `tool_calls` en el formato de OpenAI y `finish_reason: "tool_calls"`. Devuelve el resultado como un mensaje `tool`, igual que con la API de OpenAI.

| Formato de llamada | Modelos |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **Streaming:** el texto anterior a una llamada se transmite como siempre. La llamada en sí llega en un único fragmento cuando el modelo la ha terminado, con la cadena `arguments` completa.
- **`tool_choice`:** `"auto"` (por defecto) deja decidir al modelo; una llamada mal formada se devuelve entonces como `content` normal. `"required"` o `{"type": "function", "function": {"name": ...}}` obliga a que la respuesta sea una llamada, mediante una gramática: en el formato JSON los argumentos siguen el esquema de la herramienta; en los demás formatos la gramática fija el nombre de la función y la estructura de la llamada, no los tipos de los argumentos. `"none"` deja las herramientas fuera del prompt.
- Otros modelos (SmolLM2, LFM3 sin plantilla de chat, ...) reciben las herramientas en el prompt solo si su plantilla las admite, y sus llamadas vuelven como texto.

> [!TIP]
> Probado con Qwen3-0.6B, Qwen3.5-0.8B y Gemma 4 E2B: una llamada, el resultado de la herramienta y la respuesta final, con y sin streaming.

<a id="structured-output"></a>

### 🧩 Salida estructurada

`response_format` hace que la respuesta sea JSON válido:

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

El servidor enmascara todos los tokens que el esquema no permite ([llguidance](https://github.com/guidance-ai/llguidance)). Un modelo con razonamiento piensa primero; la restricción empieza después de `</think>`. Lo mismo funciona con `/v1/completions`, con `format` de Ollama y con el campo `grammar`.

> [!TIP]
> Indica también los campos al modelo en el prompt. La máscara solo quita tokens: un modelo que quiere añadir un campo prohibido por el esquema sigue eligiendo entre lo que queda (por ejemplo, más dígitos de un número).

<a id="ollama-api"></a>

### 🦙 API de Ollama

Los clientes que solo hablan Ollama se conectan a `http://127.0.0.1:8080` (sin `/v1`). `/api/chat` y `/api/generate` transmiten NDJSON por defecto, igual que Ollama; `"stream": false` devuelve un solo objeto. Se admite: `messages` (con `tool_calls`, `tool_name`, `thinking`), `tools`, `format` (`"json"` o un esquema), `think`, `system`, `raw`, y en `options`: `temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps` y `/api/show` describen el modelo cargado. El campo `model` de una petición solo importa con [`--variant`](#model-variants); cualquier otro nombre usa el modelo cargado.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ API de Anthropic

`POST /v1/messages` acepta peticiones Messages de Anthropic: `system`, `messages` con bloques de texto, `tool_use`, `tool_result` y `thinking`, `tools` (`input_schema`), `tool_choice` (`auto`, `any`, `tool`, `none`), `thinking` (`enabled` / `disabled`: el `enable_thinking` de la plantilla), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`. El streaming envía los eventos habituales (`message_start`, `content_block_*`, `message_delta`, `message_stop`). La clave de API va en `x-api-key`. Los bloques de razonamiento llevan una `signature` vacía.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### Cómo se procesan las peticiones

- **De una en una, o hasta cuatro (`--parallel <n>`).** Por defecto una instancia del modelo atiende las peticiones en orden y las demás esperan en una cola. Con `--parallel 4` se generan juntas hasta cuatro: un paso lee (y con `--hz` decodifica) los pesos una vez y da a cada petición su siguiente token. Los logits de un paso son idénticos bit a bit a los que la petición obtiene sola, así que las respuestas voraces no dependen de las vecinas. (Los resultados del propio prompt pueden diferir en los últimos bits, consulta *Velocidad del prompt* más abajo.) Los prompts se procesan en bloques entre los pasos: un prompt largo ralentiza las demás peticiones, pero no las detiene. Una petición que está sola va a toda velocidad, también con `--spec`. El precio es VRAM: `n` cachés KV de `--ctx` tokens cada una (más los estados DeltaNet y de convolución de Qwen3.5, Qwen4, Dory 2.0 y LFM3). Megakernel CUDA en una GPU: todos los modelos; o `--backend vulkan`: todos los modelos que ejecuta ese motor. No con `--mtp`, `--dflash`, `--assistant` ni `--gpus`. También funciona en Metal, pero aún sin ganancia: sus kernels leen los pesos una vez por petición. Qwen4 y `--kvz` con `--parallel` no están verificados en Metal.
  - 🗜️ **`--kvz`:** las cachés de todas las peticiones comparten una reserva de desbordamiento; lo que dejó allí una petición terminada se descarta cuando su ranura se reutiliza.
  - 🪓 **`--bit-split`** (CUDA): los borradores de las peticiones se comprueban juntos, así que los pesos exactos cruzan el PCIe una vez para todas. Las respuestas voraces son las de `--bit-split` solo. Los borradores de una petición ya comparten una comprobación, así que la ganancia es pequeña: seis peticiones cortas en Qwen3-0.6B con `grid` tardaron 6.4 s en vez de 6.7 (RTX 3050).
  - 🧩 **Qwen4 MoE:** las matrices densas se leen una vez por paso, los expertos enrutados una vez por petición. `--expert-cache` sirve a todas las peticiones; con `--kv-host` las cachés KV de todas están en la RAM del host. La colocación automática de expertos deja sitio para las cachés adicionales.

  RTX 3050 Laptop, un paso para una petición frente a un paso para dos y para cuatro (mediana en ms; prompts de 600 tokens en CUDA, 200 en Vulkan), y la aceleración total:

  | CUDA | 1 petición | 2 peticiones | 4 peticiones | Tok/s totales, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 petición | 2 peticiones | 4 peticiones | Tok/s totales, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **Cómo leer las cifras.** Una o dos peticiones usan un paso de dos tokens; tres o cuatro, uno de cuatro tokens, así que una tercera petición alarga el paso y una cuarta sale casi gratis. `--hz` gana menos que BF16: su paso individual ya es más rápido, y multiplicar los pesos decodificados por la entrada de cada petición es trabajo que crece con las peticiones.
- **Reutilización del prefijo.** El servidor conserva los tokens que ya ha procesado. Un prompt nuevo solo procesa lo que no comparte con ellos. En los modelos de solo atención (tipo Llama, Qwen2/3, Gemma 4) cuenta cualquier prefijo compartido, así que regenerar una respuesta u obtener otra opción de `n` cuesta un token de prefill.
- **Caché de conversaciones.** Cuando el servidor cambia a otra conversación, copia el estado del modelo (las filas KV en uso, más los estados DeltaNet y de convolución) a la RAM del host, hasta `--cache-slots` conversaciones y `--cache-ram` MiB, descartando primero la menos usada recientemente. Al volver a una conversación se copia su estado en lugar de procesarla otra vez. Para Qwen3.5, Qwen4, LFM3 y Dory 2.0, cuyo estado no puede retroceder, y en CUDA para los modelos con atención de ventana deslizante (Gemma 4, Muse Glimmer), que pueden retroceder más o menos un bloque de prompt ([anillos KV](cli.md#kv-rings)), el servidor guarda también el estado al final de cada conversación antes del turno del asistente: el turno siguiente, una respuesta regenerada y `n` parten todos de ahí, aunque la plantilla de Qwen3.5 reescriba los turnos anteriores del asistente. Funciona con `--kvz` y, en Qwen4, con `--expert-cache`, `--kv-host` y `--gpus`.
- **Caché de conversaciones comprimida (`--cachez`).** Los estados guardados ocupan cerca de ⅔ de la RAM, así que el mismo `--cache-ram` admite 1.5 veces más conversaciones, y una restaurada continúa exactamente bit a bit. Un hilo en segundo plano las comprime, de modo que guardar no le cuesta a una petición más que sin `--cachez`; la descompresión alarga un cambio 0.02–0.12 s en chats de 1k–3k tokens en un portátil de 6 núcleos. La decodificación es hasta un 3 % más lenta mientras comprime. Hasta dos estados aún sin comprimir se suman a `--cache-ram`. `/metrics` muestra la RAM en uso como `amafloat_cache_bytes` y la que sería sin `--cachez` como `amafloat_cache_raw_bytes`. Cifras: [README](README.md#cachez).
- **Velocidad del prompt.** El prompt se procesa en lotes de hasta 512 tokens (1024 con `--hz`) como GEMM, muchas veces más rápido que la decodificación. Los últimos bits de los resultados de un prompt dependen de cómo se corta en lotes: de la VRAM libre (que fija su tamaño) y de cuánto del prompt estaba ya en la caché. Por eso una respuesta voraz larga puede tomar otro rumbo tras un historial de peticiones distinto, con o sin `--parallel`.
- **Cancelación.** Si el cliente se desconecta, la generación se detiene.

<a id="mock-engine"></a>

### 🧪 Probar clientes sin GPU (`--engine mock`)

`--engine mock` no carga pesos ni necesita GPU: solo `config.json` y `tokenizer.json` del directorio del modelo. El "modelo" responde con el texto del último `<<reply>>...<</reply>>` de la conversación (o `Hello from the mock model.`), token a token, así que se puede probar un cliente, un bucle de agente o una ida y vuelta de llamada a herramienta con salidas conocidas. Todo lo demás es el servidor real: plantilla de chat, streaming, separación del razonamiento, análisis de llamadas a herramientas, gramáticas, caché de conversaciones. `AMAF_MOCK_TOKEN_MS=50` ralentiza cada token.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py) ejecuta así el servidor contra los clientes oficiales de Python `openai`, `anthropic` y `ollama` (chat, streaming, razonamiento, herramientas, elección forzada de herramienta, esquema JSON, logprobs, sesgo de logits, `n`, parada, errores, caché, límite de tasa, límite de cola, apagado ordenado, archivo de configuración, CORS), en unos 10 segundos:

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> ¿No hay toolkit de CUDA en el equipo? El servidor se compila sin él, solo con el motor mock (y candle con `--cpu`). La CI ejecuta así las pruebas en cada push:
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` hace que `test_serve.py` use otra compilación.

<a id="10-limitations"></a>

## ⚠️ 10. Limitaciones

- Llamadas a herramientas solo en los formatos indicados en [Llamadas a herramientas](#tool-calls).
- La salida estructurada necesita un tokenizador BPE a nivel de byte o con respaldo de bytes (todos los modelos compatibles lo tienen).
- Solo texto: sin imágenes ni audio.
- Se generan como máximo cuatro peticiones a la vez (`--parallel`), y no con `--mtp`, `--dflash`, `--assistant`, `--gpus` ni con los expertos de Qwen4 leídos desde el SSD (`AMAF_Q4_SSD`): ahí las peticiones se ejecutan una a una. Las `n` opciones de una petición se generan una tras otra.
- La puntuación del prompt (`echo` con `logprobs`) hace esperar a las demás peticiones hasta que termina.
- La decodificación especulativa cubre peticiones voraces y con muestreo (temperature, penalizaciones, gramáticas, logit bias, logprobs), siempre que se genere una petición a la vez. Cada token se extrae de los logits exactos y un borrador solo cuenta si es el token extraído, así que una semilla da la misma respuesta con ella y sin ella. Cuanto mayor la temperature, menos borradores aciertan. `--spec` / `--mtp` / `--dflash` en el megakernel CUDA; `--spec` / `--dflash` también en Vulkan (modelos tipo Llama solo de atención, Muse Glimmer para `--dflash` y Qwen4; sin `--kvz`; una verificación de 4 tokens cuesta unos 1.4–1.5 pasos en una RTX 3050). Con `--dflash`, una conversación restaurada de la caché en RAM (motores que no pueden retroceder) se decodifica sin borradores hasta la siguiente conversación nueva.
- Metal (`--backend metal`) está verificado en emulación de CPU y compilaciones para `aarch64-apple-darwin`, aún sin ajustar en hardware Apple Silicon. `--engine candle --cpu` funciona en la CPU, pero es una implementación de referencia lenta.

<a id="11-troubleshooting"></a>

## 🛠️ 11. Solución de problemas

| Síntoma | Causa y solución |
| :--- | :--- |
| Error `bind 127.0.0.1:8080` | El puerto está en uso (otro llama-server, Jupyter, ...). Usa `--port 8081` |
| `out of memory` durante la carga | Los pesos no caben en VRAM. Usa `--hz`, un `--ctx` menor o un modelo más pequeño. Con Qwen4, baja `--expert-vram` |
| `prompt has N tokens; the context is M` | La conversación es más larga que el contexto. Sube `--ctx` (tipo Llama y Qwen4) o empieza un chat nuevo |
| Studio: "No /models endpoint at this URL" | La URL base debe terminar en `/v1`, p. ej. `http://127.0.0.1:8080/v1` |
| Un cliente en Docker no puede conectarse, o su comprobación de conexión agota el tiempo | Dentro de un contenedor, `127.0.0.1` es el contenedor. En Linux, ejecútalo con `--network host`; en Docker Desktop, usa `host.docker.internal`. Consulta [Open WebUI](#open-webui) |
| `401 invalid API key` | El servidor se inició con `--api-key`. Pon la misma clave en el cliente |
| `429 rate limit ... exceeded` | Más peticiones por minuto de las que `--rate-limit` permite desde esta IP. Espera `Retry-After` segundos o sube el límite |
| `503 server busy` | Ya hay `--max-queue` peticiones en espera (por defecto se atienden de una en una). Reinténtalo más tarde, o sube `--parallel` o `--max-queue` |
| La respuesta es todo razonamiento, con `content` vacío | El modelo agotó `max_tokens` mientras razonaba. Sube `max_tokens`, o desactiva el razonamiento con `chat_template_kwargs` |
| `no chat template ... /v1/chat/completions disabled` | El modelo no tiene plantilla de chat ni tokens especiales conocidos (un modelo base). Usa `/v1/completions` |
| La primera compilación falla en los kernels de candle | Comprueba que `nvcc --version` funciona, que `CUDA_PATH` / `CUDA_ROOT` está definido si hace falta y, en Windows/CUDA 13+, que `vcvars64.bat` y `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` están activos |

---

⬅️ [Línea de comandos](cli.md) · [🌐 Todos los idiomas](../README.md) · [Difusión](diffusion.md) ➡️
