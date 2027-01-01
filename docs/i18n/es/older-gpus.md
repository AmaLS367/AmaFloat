🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · [简体中文](../zh-CN/older-gpus.md) · [日本語](../ja/older-gpus.md) · [한국어](../ko/older-gpus.md) · **Español** · [Português (Brasil)](../pt-BR/older-gpus.md) · [Français](../fr/older-gpus.md) · [Deutsch](../de/older-gpus.md) · [Italiano](../it/older-gpus.md) · [Türkçe](../tr/older-gpus.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · **GPU antiguas** · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../older-gpus.md), prevalece el original.

---

# 🕰️ GPU antigua, pesos de precisión completa: GTX 10xx, P100 y compañía

**Tu GTX 1060 aún no está acabada.** En una tarjeta de 3, 6 u 8 GB, un tercio menos de VRAM es la diferencia entre *out of memory* y un modelo que funciona. AmaFloat te devuelve ese tercio **sin cuantizar nada**: los pesos permanecen comprimidos sin pérdidas en la GPU, y las respuestas son las mismas que en BF16, bit a bit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="VRAM total de BF16 y AmaFloat --hz frente al tamaño de la tarjeta: LFM3-1.7B cabe en una tarjeta de 3 GB y Phi-3.5-mini en una de 8 GB solo con --hz" width="900">
</picture>

**Empieza:** [Encuentra tu tarjeta](#find-your-card) · [Qué cabe](#what-fits) · [Arranque en dos minutos](#vulkan) · [CUDA en Pascal](#cuda) · [Fermi, con OpenGL](#opengl)

**Después:** [Informa sobre tu tarjeta](#report) · [Solución de problemas](#troubleshooting) · [ComfyUI](#comfyui) · [Por dentro](#under-the-hood)

> [!IMPORTANT]
> ✅ **Funciona en una GTX 1080 real.** Un informe de la comunidad en Linux ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)) obtuvo el mismo texto con BF16, `--hz` y `--spec`, y el procesamiento rápido del prompt también funciona. Falta probar Windows, la P100 y ComfyUI en estas tarjetas. ¿Tienes una? [Cuatro comandos](#report) ayudan a quien venga después.

---

<a id="find-your-card"></a>

## 🔍 Encuentra tu tarjeta

| Tu GPU | Familia | ⚡ Megakernel CUDA | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx y posteriores**, T4 | Turing+ · `sm_75+` | ✅ [compilación normal](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 compilación normal con CUDA 12 | 🧪 pruébalo |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**compilación para Pascal**](#cuda) | 🧪 pruébalo |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 pruébalo |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [si el controlador lo permite](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — sin controlador Vulkan, pero ✅ [**OpenGL**](#opengl) |

✅ medido · 🧪 debería funcionar, nadie ha informado aún · 🎲 muy improbable

Sí, la GT 730 aparece dos veces: se vendieron dos chips distintos con un mismo nombre. Para ver qué familia tienes:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 Qué cabe

| Tu tarjeta | Modelo | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | sitio para un chat más largo |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | sitio para un chat más largo |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **solo con AmaFloat** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 4384 MiB solo para los pesos | **3144 MiB** ✅ | en 4 GB **solo con AmaFloat** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, hasta el borde | **5938 MiB** ✅ | sobran 2 GB |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **solo con AmaFloat** |
| **16 GB** · P100 | **Qwen2.5-7B** | memoria insuficiente | **10344 MiB** ✅ | **solo con AmaFloat** |

**Cómo leer las cifras**

- 💾 **El ahorro viaja contigo.** Los pesos ocupan exactamente lo mismo en cualquier GPU, así que estos totales, medidos en una RTX 3050 y una T4, son una buena guía para tu tarjeta. Deja algo de sitio si la misma GPU mueve el escritorio.
- 🏎️ **Aquí una tarjeta antigua no es una tarjeta lenta.** Decodificar depende sobre todo de la velocidad de la memoria, y una GTX 1060 6 GB tiene **192 GB/s** sobre el papel, a la par de la RTX 3050 Laptop (~172 GB/s medidos) con la que hacemos las pruebas.
- ⚖️ ***Límite honesto:*** desempaquetar los pesos también requiere cómputo, y Pascal tiene menos. En algunas GPU `--hz` es más lento que BF16 cuando ambos caben. Una GTX 1080 limitada a 130 W ejecuta LFM3-1.7B a **69.7 tok/s** con `--hz` frente a 62.5 en BF16, y Qwen3-0.6B a 139.9 frente a 143.2, o **273 con `--hz --spec`** ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 Arranque en dos minutos: Vulkan

Sin Rust, sin toolkit de CUDA, nada que compilar. **Prueba esto primero:**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>¿Tienes algo más antiguo que Pascal? Comprueba antes el controlador</b></summary>

AmaFloat necesita Vulkan 1.2 con estas características en `true` y subgrupos de 32:

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

En Linux, `vulkaninfo` viene en el paquete `vulkan-tools`.

</details>

<a id="cuda"></a>

## ⚡ A plena potencia: el megakernel CUDA en Pascal

¿Quieres `--mtp` y el megakernel? NVIDIA retiró Pascal de CUDA 13, pero **CUDA 12 todavía compila para él**, y nosotros también.

**Necesitas:** [Rust](https://rustup.rs), un toolkit de CUDA **12.4–12.9** y un controlador NVIDIA compatible (la serie 580 es la última para Pascal).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

Esto es para CUDA 12.6. Con 12.4 escribe `12040`; con 12.8, `12080`. ¿El toolkit está en un sitio inusual? Añade `CUDA_ROOT=/path/to/cuda`.

<a id="windows"></a>

### 🪟 Windows

**Instala primero:**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) con **Desktop development with C++**
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com) y Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **no 13**. Elige *Custom* y desmarca el controlador si el tuyo es más nuevo

Después abre **x64 Native Tools Command Prompt for VS 2022** desde el menú Inicio (no PowerShell):

```bat
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "AMAF_PTX_ARCH=60"
set "CUDA_COMPUTE_CAP=70"
set "CUDARC_CUDA_VERSION=12060"

nvcc --version
cargo build --release -p amafloat-cli -p amafloat-engine
```

`nvcc --version` debería decir 12.6. La primera compilación tarda un rato, así que ve preparando el café. ☕

> [!NOTE]
> 🧪 **Territorio doblemente pionero.** Ni esta compilación ni el megakernel en Windows + Pascal se han probado todavía. El megakernel necesita un *cooperative launch*, y no sabemos si el controlador de Windows lo permite en estas tarjetas. Si se niega, [cuéntanoslo](#report). El [motor Vulkan](#vulkan) no lo necesita.

> [!TIP]
> **Reserva esta compilación para Pascal.** También funciona en tarjetas más nuevas, pero más despacio: cerca de un 5 % en una RTX 3050 (Qwen3-0.6B `--hz`) y un 16–18 % con `--spec`. Ellas merecen la [compilación normal](serving.md#2-build).

<details>
<summary><b>¿Sin Rust en ese PC antiguo? Compila en otro con Docker</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

Copia el archivo y descomprímelo. El PC antiguo solo necesita su controlador y las bibliotecas de CUDA 12, sin compilador.

</details>

<a id="opengl"></a>

## 🧟 ¿Ni Vulkan ni CUDA? OpenGL

Antes aquí decíamos de Fermi «hora de descansar». Luego una **GT 730 de 2 GB** (GF108, un chip de 2010) ejecutó
SmolLM2-135M en precisión BF16 completa a **18 tok/s**, con el controlador libre que trae Linux.

El motor OpenGL necesita **Linux y OpenGL 4.3**. Sin toolkit, sin controlador propietario, sin compilador de shaders:

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | Prompt | Generación |
| :--- | ---: | ---: |
| Chat corto (16 tokens de entrada) | 46 tok/s | **17.8 tok/s** |
| Prompt largo (713 tokens de entrada) | 45 tok/s | **13.4 tok/s** |

**Cómo leer las cifras**

- 🐌 **La tarjeta ni siquiera iba a toda velocidad.** nouveau la deja a 405 MHz de sus 700, y no lo cambiamos.
- 🧩 **Qué ejecuta:** modelos tipo Llama con pesos BF16 (Llama, SmolLM2, Mistral, Qwen2, Qwen3), desde `.safetensors` o
  `.amaf`, en `amafloat-run` y `amafloat-serve`.
- ⚖️ ***Límite honesto:*** los pesos están **sin comprimir** en la VRAM. Aquí no hay `--hz`, `--kvz` ni decodificación especulativa:
  `.amaf` solo ahorra disco. En todo lo que tenga Vulkan, usa [Vulkan](#vulkan).
- 🎯 **Comprobado contra la CPU:** en 32 pasos con el modelo real los logits difieren como mucho en 0.38, y el token más probable cambia
  solo donde dos estaban casi empatados. Las mismas pruebas pasan en una RTX 3050 y una Intel UHD.

¿Varias GPU? Elige una con `--device N`. `AMAF_GL_PROFILE=1` muestra en qué se va el tiempo.

<a id="report"></a>

## 🏁 Informa sobre tu tarjeta: cuatro comandos

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
run() { target/release/amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" "$@"; }

nvidia-smi
run                        # 1️⃣ plain BF16
run --hz                   # 2️⃣ compressed weights
run --hz --spec            # 3️⃣ compressed + speculative decoding
AMAF_PREFILL=0 run --hz    # 4️⃣ the prompt token by token
```

<details>
<summary><b>🪟 Lo mismo en Windows</b></summary>

En la ventana del símbolo del sistema donde compilaste:

```bat
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

set "P=The history of computing began long before electronics. People used tables, gears and looms to calculate. Then came relays, vacuum tubes and transistors, and every step made machines smaller and faster."
set "R=target\release\amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos"

nvidia-smi
%R% --prompt "%P%"
%R% --prompt "%P%" --hz
%R% --prompt "%P%" --hz --spec
set "AMAF_PREFILL=0"
%R% --prompt "%P%" --hz
```

</details>

- 🎯 **¿1, 2 y 3 imprimen el mismo texto?** Eso es compresión sin pérdidas en acción, y tu GTX pasa de 🧪 a ✅.
- 🔁 **¿4 difiere en una palabra o dos?** No pasa nada: suma los mismos números en otro orden.
- 🚨 **¿Texto sin sentido, o dos ejecuciones idénticas que no coinciden?** Has encontrado un error real de Pascal. Ese es el que más nos interesa.

**[📬 Abre una incidencia](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** con toda la salida, tanto si voló como si se estrelló. Ambas cosas hacen avanzar esta página.

<a id="troubleshooting"></a>

## 🛠️ Solución de problemas

<details>
<summary><b>Si algo sale mal</b></summary>

| Mensaje | Solución |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | Es la compilación normal. Vuelve a compilar con `AMAF_PTX_ARCH=60` y CUDA 12. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc` viene de CUDA 13. Apunta `CUDA_ROOT` a un toolkit de CUDA 12. |
| `the NVIDIA driver is older than the CUDA toolkit` | Actualiza el controlador (hasta la serie 580) o usa un CUDA 12 más antiguo. |
| `batched prefill off (...)` | Las respuestas siguen siendo correctas; los prompts largos solo van más lentos. Avísanos, por favor: queremos saber si Pascal hace esto. |
| `--dflash` se detiene con un error de cuBLAS | La misma causa. `--spec` no lo necesita. |
| `need ... shared bytes per block, device limit ...` | El MLP de este modelo es demasiado ancho para la tarjeta en BF16. Prueba `--hz`: empaqueta esa entrada en la mitad del espacio. |
| `NOT_SUPPORTED` en la primera ejecución en Windows | Puede que el controlador no permita lanzamientos cooperativos en esta tarjeta. Usa [Vulkan](#vulkan) y, por favor, infórmanos. |
| `--engine candle` falla | Es lo esperado, necesita `sm_70`. De todos modos el motor rápido es el que viene por defecto. |

</details>

<a id="comfyui"></a>

## 🎨 ComfyUI en una GTX 10xx

También imágenes: los wheels de `amafloat-torch` **desde 0.2.1** están compilados para `sm_60`, así que un solo wheel cubre todo desde Pascal. El propio PyTorch debe seguir siendo compatible con tu tarjeta, así que elige su compilación para CUDA 12.6. Nadie ha informado aún sobre ComfyUI en Pascal.

👉 [Instalar los nodos](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 Por dentro: lo que necesitaba Pascal

- 🚦 **Un semáforo nuevo.** El megakernel es un único programa largo de GPU cuyos bloques se esperan entre sí tras cada paso. Las GPU más nuevas tienen instrucciones especiales para eso; en Pascal lo hacen vallas de memoria y un contador atómico.
- 🧠 **Cachés que no se hablan entre sí.** En Pascal, la caché L1 de un núcleo no se entera de lo que otro núcleo acaba de escribir, así que un bloque podía leer en silencio un valor antiguo y responder tonterías. La compilación para Pascal lee esos datos de la L2 compartida. Los pesos nunca cambian, así que conservan la ruta rápida.
- 🧮 **Confía, pero comprueba.** El procesamiento rápido de prompts se apoya en un producto de matrices BF16 de cuBLAS. En Pascal el motor prueba antes uno diminuto y comprueba la respuesta; si es incorrecta o falta, los prompts van token a token.
- 🤖 **Sigue funcionando.** La CI compila y ensambla todos los kernels para `sm_60`, así que un cambio para GPU nuevas no puede romper en silencio la compilación para las antiguas.

---

⬅️ [ComfyUI](comfyui.md) · [🌐 Todos los idiomas](../README.md) · [Cuantización oculta](hidden-quantization.md) ➡️
