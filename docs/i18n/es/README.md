🌐 [English](../../../README.md) · [Русский](../ru/README.md) · [简体中文](../zh-CN/README.md) · [日本語](../ja/README.md) · [한국어](../ko/README.md) · **Español** · [Português (Brasil)](../pt-BR/README.md) · [Français](../fr/README.md) · [Deutsch](../de/README.md) · [Italiano](../it/README.md) · [Türkçe](../tr/README.md)

**Resumen** · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../../README.md), prevalece el original.

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="Emblema del proyecto AmaFloat">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Compresión sin pérdidas de pesos BF16 y motor de inferencia: pesos exactos bit a bit, ~33% menos de VRAM, decodificación más rápida</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/amafloat/"><img src="https://img.shields.io/badge/PyPI-pip%20install%20amafloat-3775A9?style=flat-square&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#vulkan-engine"><img src="https://img.shields.io/badge/Vulkan-1.2-AC162C?style=flat-square&logo=vulkan&logoColor=white" alt="Vulkan 1.2"></a>
  <a href="#metal-engine"><img src="https://img.shields.io/badge/Metal-3%20(Apple%20Silicon)-000000?style=flat-square&logo=apple&logoColor=white" alt="Metal 3"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5: desde portátiles de 4 GB hasta Qwen3.5-9B en una T4 de 16 GB, Qwen4-35B-A3B y Muse Glimmer 1.5 30B</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Pruébalo en el navegador: archivo CUDA precompilado en Colab, compara BF16 y <code>--hz</code> en una T4 gratuita</sub>
</p>

<p align="center">
  <a href="#quick-start">Inicio rápido</a> ·
  <a href="#benchmarks">Pruebas de rendimiento</a> ·
  <a href="#speculative-decoding">Especulativa y MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">Variantes de modelo</a> ·
  <a href="#diffusion">Difusión y ComfyUI</a> ·
  <a href="#speech">Voz</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">Servidor</a> ·
  <a href="older-gpus.md">GPU antiguas</a> ·
  <a href="#how-it-works">Cómo funciona</a> ·
  <a href="#roadmap">Hoja de ruta</a>
</p>

**AmaFloat** es un códec de compresión sin pérdidas y un motor de inferencia con varios backends para LLM y modelos de difusión en BF16, escrito en Rust puro, CUDA, Vulkan y Metal: **salidas idénticas bit a bit, ~33% menos de VRAM, decodificación más rápida**.

Cada peso BF16 recibe solo los bits que su exponente necesita de verdad, en lugar de 16 bits fijos. Los pesos permanecen codificados con Huffman en la VRAM y se decodifican al vuelo en registros dentro del kernel GEMV, sin datos de calibración, sin pérdida de perplejidad y sin error de cuantización.

- 🎯 **BF16 sin pérdidas, exacto bit a bit (~67% del tamaño).** Comprime los pesos al **66.9–67.7%** de su tamaño BF16 en `.amaf` (CRC-32 por tensor; los archivos son v3, y v4–v6 solo cuando lo requieren la [cuantización oculta](hidden-quantization.md), un delta respecto a un modelo base o pesos cuantizados empaquetados) con ida y vuelta **idéntica bit a bit según SHA-256**, sin pérdida de perplejidad y sin conjunto de calibración.
- 🚀 **Decodificación más rápida, y los modelos que no cabían ahora van a toda velocidad.**
  - **RTX 5080 16 GB:** entre **+16.8% y +27.2%** más rápido con modelos 4B–7B en VRAM (`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, con un ahorro de **2.0–3.7 GiB**), y entre **×15.0 y ×27.1** con modelos 8B–9B al mantener todos los pesos en VRAM en vez de desbordarse (`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB:** **Gemma 4 E2B** funciona sin pérdidas a **42.5 tok/s** en `3144 MiB` (BF16 necesita `4384 MiB` solo para los pesos y no cabe); **LFM3-1.7B** va un **+23.3%** más rápido en el megakernel (`47.2 → 58.2 tok/s`) y **×16.7** más rápido en `mistral.rs` al mantener las 24 capas en la GPU.
  - *Límite honesto:* los modelos diminutos de 0.6B pueden quedar limitados por la ALU en GPU muy rápidas o con poca ALU (`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4); las mayores aceleraciones llegan con modelos de 1.7B+ o cuando la VRAM va justa.
- ⚡ **Pila completa de aceleración sin pérdidas.** La **decodificación especulativa (`--spec` / `--mtp`)** alcanza **×2.5–×2.7** (`102 → 277 tok/s` en ediciones de código con Qwen3.5-0.8B, salida idéntica byte a byte), la **caché KV sin pérdidas (`--kvz`)** reduce la VRAM de KV a **0.77–0.81×**, y la **caché de expertos MoE (`--expert-cache`)** ejecuta los 114 GB de **Qwen4-35B-A3B** a **57.1 tok/s** (**×2.6**) con un presupuesto de GPU de 32 GB.
- 🎨 **Difusión idéntica bit a bit en `diffusers` y ComfyUI.** `amafloat-torch` se integra sin cambios y ahorra **−280 MiB** en SANA 600M (`+0.7%` por paso a 2048²) y **−896 MiB** de VRAM máxima en Wan2.1 1.3B en una tarjeta de 4 GB, con presupuesto de VRAM adaptativo (`set_budget`).
- 🗣️ **Voz en un portátil de 4 GB.** Qwen3-TTS habla 10 idiomas con `amafloat-tts` o la API de voz de OpenAI; el modelo 1.7B funciona a **1.8× tiempo real** donde BF16 no cabe ([más](#speech)).
- 🌐 **Instalación en una línea y ecosistema amplio.** `pip install amafloat` (Vulkan en Windows y Linux), megakernel CUDA portable (`sm_75+`), Metal 3 para Apple Silicon, servidor de API OpenAI / Ollama / Anthropic (`amafloat serve`), `mistral.rs --isq amaf` y el códec `.amaf` en Rust puro (`amafloat-core`, sin dependencias de ML ni de GPU).

---

<a id="quick-start"></a>

## 🚀 Inicio rápido

Instala [AmaFloat desde PyPI](https://pypi.org/project/amafloat/) y abre un chat en la terminal. Los wheels de PyPI incluyen el motor **Vulkan** para **Windows x64** y **Linux x86-64 (glibc 2.39+)**: no hace falta compilador de Rust ni toolkit de CUDA (solo un controlador de GPU con Vulkan y `curl`).

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Sustituye el ejemplo por **cualquier ID de modelo compatible de Hugging Face, un atajo (`amafloat models`) o un directorio local**. En la primera ejecución desde el Hub, AmaFloat descarga pesos `.amaf` ya preparados si existen, o descarga `.safetensors` BF16 y los comprime sin pérdidas fragmento a fragmento en la caché local (`~/.amafloat/models`).

Escribe un mensaje y pulsa Enter. Usa `/clear` para empezar una conversación nueva o `/exit` para salir.

### Iniciar un servidor de API OpenAI / Ollama / Anthropic

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Apunta cualquier cliente de OpenAI a `http://127.0.0.1:8080/v1` (el mismo servidor atiende también `/api/chat` de Ollama y `/v1/messages` de Anthropic).

> [!TIP]
> **¿Quieres el megakernel CUDA (`--mtp`, `--offload`, `--bit-split`, varias GPU, máximo rendimiento en NVIDIA)?** Compila desde el código con `cargo build --release -p amafloat-cli -p amafloat-engine`; consulta [Compilar desde el código](cli.md#source-builds).
>
> 🕰️ **¿Una GTX 1060 u otra tarjeta antigua?** Mira qué cabe y cómo ejecutarlo: [GPU antigua, pesos de precisión completa](older-gpus.md).
>
> 🧟 **Hasta Fermi funciona.** Una GT 730 de 2010, sin Vulkan ni CUDA, conversa a 18 tok/s con pesos BF16 de precisión completa: [backend OpenGL](older-gpus.md#opengl).
>
> **[Guía del paquete CLI](cli.md)** · [Descargas ZIP independientes](https://github.com/AmaLS367/AmaFloat/releases/latest) · [Guía de servidor y clientes](serving.md) · [vLLM](vllm.md) · [Texto a voz](speech.md) · [Difusión y ComfyUI](diffusion.md) · [Cuantización oculta](hidden-quantization.md)

---

### Compatibilidad de backends

| Backend | Estado | Notas |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Compatible | Megakernel persistente (`amafloat-run` / `amafloat-serve`), decodificación especulativa (`--spec` / `--mtp` / `--dflash`; `--spec` / `--dflash` también en Vulkan) y `mistral.rs --isq amaf`. Una sola compilación funciona en cualquier GPU NVIDIA desde Turing (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx) mediante PTX `sm_75` (`sm_70` V100 sin probar con CUDA 12). **Pascal** (GTX 10xx, P100) tiene su propia compilación: [`sm_60` con CUDA 12](older-gpus.md), 🧪 aún sin ejecutar en una GPU así. |
| **Vulkan** (`1.2`) | ✅ Compatible | Es la base de `pip install amafloat` y de los ZIP independientes (`--backend vulkan` en AMD, Intel, NVIDIA): modelos tipo Llama, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, Qwen4 MoE con expertos en memoria visible por el host; BF16, `--hz`, `--kvz`, prefill por lotes, instantáneas ([detalles](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ Compatible | Apple Silicon (`--backend metal`): el mismo motor y kernels MSL generados (`ops.comp` → SPIR-V → MSL), todos los modelos y opciones de Vulkan ([detalles](#metal-engine)). En un M3 Max, BF16 y `--hz` dan logits idénticos ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). Aún sin optimizar en velocidad. |
| **OpenGL** (`4.3`) | ✅ Compatible | Linux, `--backend opengl`, compilando desde el código: GPU sin Vulkan y sin CUDA actual. Modelos tipo Llama en BF16 (sin `--hz`). Una GT 730 de la familia Fermi ejecuta SmolLM2-135M a 18 tok/s ([guía](older-gpus.md#opengl)). Nuevo, pensado para GPU muy antiguas. |
| **CPU** | ✅ Compatible | `mistral.rs --cpu --dtype bf16 --isq amaf` (~46% menos de RAM gracias al `HgemvLayout` compartido), `amafloat-run --engine candle --cpu` y `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ Compatible | `amafloat-torch` (`crates/amafloat-torch`, `import amafloat`) + nodos de [`comfyui/`](../../../comfyui) para `diffusers` / Wan2.1 / SANA ([detalles](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 Pruebas de rendimiento

Salvo que se indique lo contrario, las mediciones de GPU del mantenedor se hicieron en una **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, ~172 GB/s de pico medido, límite de 40 W)**.

> [!TIP]
> **Mídelo en tu equipo:** ejecuta `python3 scripts/benchmark.py` (GPU o solo CPU, un comando) y comparte el resultado. Todos los envíos de la comunidad: [docs/community-benchmarks.md](community-benchmarks.md).
>
> **¿Quieres otro modelo?** [Pide su compresión o sus pruebas](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml): basta con escribir el nombre del modelo.

### RTX 5080 16 GB (4B–9B): más rápido en VRAM, ×15–×27 cuando BF16 se desborda

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Pruebas de la comunidad en RTX 5080 16 GB: VRAM total y velocidad de decodificación, BF16 frente a AmaFloat --hz, para Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B y Qwen3.5-9B" width="900">
</picture>

Decodificación voraz con lote 1, 400 tokens, Windows 11 ([ejecuciones de la comunidad #4–#9](community-benchmarks.md#rtx-5080-4b-9b)):

| Modelo | Decodificación BF16 | Decodificación `--hz` | Aceleración | VRAM Δ | Logits frente a BF16 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | idénticos |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | idénticos |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(se desborda)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(se desborda)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(se desborda)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### Compresión de pesos sin pérdidas (`.safetensors` → `.amaf`)

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="Pesos .safetensors BF16 comprimidos a .amaf: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, ida y vuelta idéntica bit a bit según SHA-256">
</p>

| Modelo | Tamaño BF16 | Tamaño `.amaf` | Proporción | Verificación de ida y vuelta |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Idéntico bit a bit (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Idéntico bit a bit |

Tabla completa de compresión en disco (hasta **Qwen4-35B-A3B**: `113.647 → 76.309 GB`, **67.1%**; **Muse Glimmer 1.5 30B**: `59.553 → 40.126 GB`, **67.4%**): [docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk).

> [!TIP]
> **8 bits (`FP8` / `INT8`), anchos de bits arbitrarios (`1..=64`) y cuantización oculta**: `.amaf` admite todos los dtype de `.safetensors` (`~82.6%` en `FP8 E4M3`, `~88.3–89.0%` en `INT8`, CRC-32 por tensor; consulta [docs/varbit-and-8bit.md](varbit-and-8bit.md)) y detecta automáticamente rejillas descuantizadas (`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`) y pesos BF16 guardados en F32 (ahorro del `57–71%` en checkpoints totalmente cuantizados; consulta [docs/hidden-quantization.md](hidden-quantization.md)). Los archivos que no necesitan una codificación más nueva siguen siendo v3.

<a id="mistralrs"></a>

### De extremo a extremo en `mistral.rs` (`--features cuda`, sin `flash-attn`)

Integrado como `IsqType::AmaFloat` (`--isq amaf`): comprime las proyecciones lineales y los embeddings compartidos, y recurre automáticamente a `UnquantLinear` cuando la forma o el dtype no son compatibles.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 omitidas, CUDA Graphs activo)

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="Qwen3.5-0.8B en mistral.rs: 512 MiB menos de VRAM, 420 MiB más libres, contexto de caché KV 2.2–2.6x mayor, decodificación un 6.8% más rápida">
</p>

| Métrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Diferencia |
| :--- | :--- | :--- | :--- |
| **Ocupación de VRAM (arranque)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **VRAM libre tras el arranque (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Presupuesto automático de caché KV** | `48 MiB` (`4,096` tok) | `107–127 MiB` (`9,056–10,784` tok) | **×2.2–2.6 de contexto** |
| **Decodificación (`bench`, 128 tok @ d4, 3 iteraciones)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % más rápido** |
| **Prefill / TTFT (`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (desempaquetado temporal) |
| **Prefill / TTFT (`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (desempaquetado temporal) |

#### LFM3-1.7B (`3.3 GB` en BF16: demostración de encaje en 4 GB de VRAM)

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="LFM3-1.7B en una GPU de 4 GB: BF16 descarga 6 de 24 capas a la CPU, AmaFloat mantiene las 24 en la GPU, decodificación 16.7x más rápida">
</p>

| Métrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Diferencia |
| :--- | :--- | :--- | :--- |
| **Cabe al 100% en una GPU de 4 GB (24/24 capas)** | **No** (`3439 MiB`, quedan `0 MiB` para KV) | **Sí** (`ISQ AmaFloat x154`, las 24 en la GPU) | **Cabe en 4 GB** |
| **Ocupación de VRAM (24 capas en la GPU)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **VRAM libre tras el arranque** | `0 MiB` (no arranca con todo en la GPU) | `1345 MiB` (con `16 MiB` de KV / contexto `512`) | **+1345 MiB** |
| **Reparto de capas que funciona** | `18 GPU + 6 CPU` (descarga automática) | `24 GPU + 0 CPU` | **Nada descargado a la CPU** |
| **Decodificación (`bench`, 64 tok @ d4, 2 iteraciones)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 más rápido** |
| **Prefill / TTFT (`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 más rápido** |
| **Prefill / TTFT (`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 más rápido** |

> [!NOTE]
> **Exactitud en `mistral.rs`**: las pruebas CUDA de `mistralrs-quant` verifican que `dequantize_w()`, el matmul de cuBLAS con `M > 1` y `embedding_forward` son **idénticos bit a bit** a BF16. La decodificación voraz de hechos coincide palabra por palabra; las continuaciones voraces largas solo pueden divergir en logits casi empatados, por diferencias en el orden de suma FMA en BF16 entre `hgemv` y el `gemv`/cuBLAS de `UnquantLinear`.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Qwen3.5-0.8B en Intel Core i5-11400H, 6C/12T)

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="Qwen3.5-0.8B en CPU: 46% menos de RAM, misma velocidad de decodificación">
</p>

Medido con `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` (`ISQ AmaFloat x187`); memoria muestreada con `/proc/<pid>/status` (`--prompt-len 16 --gen-len 16`). De extremo a extremo, `mistral.rs --cpu` reduce la RAM en régimen estable un **~46%** a la misma velocidad de decodificación (mientras que en `amafloat bench` aislado, decodificar al vuelo cambia velocidad, de `−79%` a `−84%` frente a un GEMV BF16 vectorizado AVX2+FMA limitado por el ancho de banda de memoria, por pesos un `~31%` más pequeños; consulta [los resultados de CPU de la comunidad](community-benchmarks.md#cpu-results)).

| Métrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Diferencia |
| :--- | :--- | :--- | :--- |
| **RSS en régimen estable (cargado / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **RSS máximo de carga (`VmHWM`, transitorio)** | `~3.88 GiB` | `~3.92 GiB` | Transitorio durante la codificación ISQ |
| **TTFT / Prefill (`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % más lento (desempaquetado temporal) |
| **Decodificación (`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Misma velocidad de decodificación |

<a id="megakernel"></a>

### Megakernel persistente independiente (`amafloat-run --hz`)

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="Prueba anterior del megakernel independiente con pesos codificados con Huffman"><br>
  <em>Ejecución anterior. La tabla de abajo usa la <a href="model-benchmarks.md#rtx-3050">batería de pruebas de la RTX 3050</a>.</em>
</p>

Decodificación de Qwen3.5-0.8B, lote 1, BF16, RTX 3050 Laptop 4 GB (~172 GB/s de pico medido):

| Motor | tok/s | ms/token | Del límite de memoria BF16 |
| :--- | :--- | :--- | :--- |
| referencia candle | `58.1` | `17.2` | 51 % |
| kernels CUDA por operación + CUDA graph | `93.6` | `10.7` | 82 % |
| megakernel persistente (`amafloat-run` por defecto) | `101.9` | `9.81` | 89 % |
| **megakernel, pesos codificados con Huffman en VRAM (`--hz`)** | **`121.2`** | **`8.25`** | **Por encima del límite de BF16** |

- **Límite (roofline)**: 1.505 GB de pesos leídos por token / 172 GB/s = 8.75 ms; los estados DeltaNet añaden ~36 MB de lecturas y escrituras `f32` por token (8.96 ms, de los que el megakernel alcanza el 91%). Media de 3 rondas intercaladas × 400 tokens, 2026-12-18.
- **Exactitud bit a bit y VRAM (`--hz`)**: los logits y el texto voraz de 400 tokens son idénticos bit a bit a BF16; VRAM `1640 → 1192 MiB` (matrices `1434 → 989 MiB` con la disposición HZ2 por defecto), **+19.0% de velocidad de decodificación** (`101.9 vs 121.3 tok/s` en la [batería de pruebas](model-benchmarks.md#rtx-3050)).
- **Perplejidad en WikiText-2** (`wiki.test.raw`, 2047 tokens): `12.6243` megakernel, `12.6243` `--hz`, `12.6377` por operación, `12.6363` candle (`10.8164` en [model-benchmarks.md](model-benchmarks.md#rtx-3050) puntúa los primeros 1023 tokens).

---

### Modelos compatibles (CUDA, Vulkan y Metal)

Un solo motor ejecuta todas las arquitecturas importantes de pesos abiertos (BF16, `--hz` (comprimido en VRAM), `--kvz` (caché KV comprimida) y prefill por lotes) con logits idénticos bit a bit a BF16 (Dory 2.0: `--hz` y prefill por lotes en CUDA, todavía sin `--kvz`):

| Familia | `model_type` | Características clave de la arquitectura | Resultados medidos destacados |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm (incl. RMSNorm agrupada), GQA, RoPE (`default` / `linear` / `llama3`), sesgo q/k/v y norma q/k opcionales, ventana deslizante, SwiGLU, `K % 256 ≠ 0` nativo | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B (`10344 MiB`) y Qwen3-8B (`11528 MiB`) caben sin pérdidas |
| **Qwen3.5** | `qwen3_5*` | Híbrido de Gated DeltaNet + atención con compuerta, cabezal MTP opcional (`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Capas Qwen3.5 con un tramo que se ejecuta dos veces por token (pesos compartidos, cachés propias por pasada), dos flujos residuales mezclados por hiperconexiones, RoPE YaRN, cabezal MTP opcional (`--mtp`) | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `8.3 tok/s` en `12754 MiB` (BF16 no cabe); mismo token voraz que el código propio del modelo en 64 de 64 pasos |
| **Dory 2.0** | `dory2` | Híbrido en bucle: 24 de 52 capas de un solo bloque se ejecutan hasta 4 veces por token (pesos compartidos, estados propios por pasada), bloques Gated DeltaProduct, de atención y MLP ReLU², modulación por pasada. CUDA, una GPU; todavía sin `--kvz` ni decodificación especulativa | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, logits idénticos bit a bit (`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | Convolución corta con compuerta (ancho ≤ 8), compuerta sigmoide de atención por cabezal, capas con rotación parcial y ventana deslizante, normas sándwich | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4 (denso)** | `gemma4` | GeGLU, normas sándwich, RMSNorm q/k/v, atención deslizante (`head_dim 256`) + global (`head_dim 512`, RoPE proporcional), KV compartida, entradas por capa en RAM fijada del host, softcap de logits | **RTX 3050 4 GB:** **Gemma-4-E2B-it** `42.5 tok/s` en `3144 MiB` (BF16 necesita `4384 MiB` de pesos y no cabe)<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | `qkv_proj` / `gate_up_proj` fusionadas, rotación parcial, LongRoPE (factores cortos/largos), `head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, logits idénticos bit a bit |
| **Nanbeige 4.3** | `nanbeige` | Capas Llama en bucle (`num_loops` pasadas/token, pesos compartidos, caché KV por pasada) | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB` (`−2.2 GB`), logits idénticos bit a bit |
| **Qwen4 MoE** | `qwen4_moe*` | 40 capas (DeltaNet + atención dispersa QSA), 4 flujos de hiperconexión, 256 expertos enrutados (top 8), embeddings de n-gramas | **L40S (presupuesto de 32 GB):** **Qwen4-35B-A3B** `57.1 tok/s` con `--expert-cache` (**×2.6** frente a la colocación estática) |
| **Muse Glimmer 1.5** | `muse_glimmer` | 52 capas densas (RoPE con ventana deslizante + NoPE global, 3:1), compuerta sigmoide de atención por canal, normas q/k sin pesos, normas sándwich `(1 + w)`, embeddings normalizados, hidden 6656, multiplicador de logits + softcap | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** `17.6 tok/s` en `38551 MiB` (BF16 necesita `54747 MiB` y no cabe)<br>**A100 80 GB:** BF16 `25.8` frente a `--hz` `24.7 tok/s`, `−16064 MiB` |

Todas las cifras de RTX 3050, T4 y L40S juntas: [docs/model-benchmarks.md](model-benchmarks.md).

<details>
<summary><strong>Detalles de implementación del megakernel y límites actuales</strong></summary>

- **Disposición de flujos v2 (HZ2, por defecto) + prefetch `L2::128B`**: el megakernel CUDA decodifica las filas por pares (hacia delante + hacia atrás desde la misma región, cada par con su propia altura) y usa indicaciones de prefetch `L2::128B` en `sm_75+` (`HZ_L2B=0` lo desactiva). Frente a v1 (`AMAF_HZ2=0`), los pesos se reducen ~2% (Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) y cargan ~9% más rápido con logits idénticos bit a bit; en T4, Qwen3-4B `--hz`, `L2::128B` redujo las lecturas de DRAM `7.87 → 7.49 GB/tok` (`26.3 → 26.8 tok/s`). Consulta [research/hz2/README.md](../../../research/hz2/README.md).
- **`K % 256 ≠ 0` nativo** (SmolLM2 hidden 960, Qwen2.5 hidden 896): `HgemvLayout` numera de forma consecutiva los bloques de 8 valores y rota los carriles para no guardar relleno de ceros (`mega_hz_anyk`). El motor estima las ventanas de decodificación y elige K nativo o rellenado con ceros (`AMAF_HZ_KPAD=0/1` lo fuerza): Qwen2.5-0.5B usa el nativo (comprobación anterior, relleno frente a nativo: `147.7 → 158.2 tok/s`, `870 → 806 MiB`; batería actual: `174.3 tok/s`, `776 MiB`); SmolLM2 sigue con relleno.
- **Atención de decodificación en bloques ociosos**: cuando hay menos cabezales que bloques del megakernel, las claves de cada cabezal se reparten entre varios bloques, en el mismo número de partes con y sin `--kvz` (el redondeo de las sumas depende de ello). Qwen3-0.6B con ~3.6k de contexto: `13.5 → 11.0 ms/token`.
- **Todavía no compatible**: variantes de Gemma 4 MoE / `attention_k_eq_v`, `head_dim` distinto de 64 / 96 / 128 / 256 (más 512 para la atención global de Gemma 4), RoPE `yarn` en modelos tipo Llama, `hidden_size > 4096`, pesos de 8 bits y `--no-mega` en modelos tipo Llama.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ Decodificación especulativa (`--spec`) y MTP (`--mtp`)

El megakernel CUDA incluye una **ruta de verificación de T tokens (`SPEC_T = 4`)** para modelos tipo Llama, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer y Qwen4 MoE (BF16, `--hz`, `--kvz` y split-K). Cada GEMV lee o decodifica sus pesos una sola vez para todos los tokens candidatos y conserva el orden de suma exacto de la decodificación, de modo que **la salida voraz sigue siendo idéntica byte a byte** a la decodificación normal. `amafloat-serve` especula también en **peticiones con muestreo**: cada token se extrae de los logits exactos y un borrador solo cuenta si es el token extraído, así que la misma semilla da el mismo texto.

- **`--spec` (búsqueda en el prompt)**: borradores de n-gramas sin coste a partir del contexto actual, con retroceso EMA automático cuando la aceptación es baja. Funciona en todos los modelos compatibles menos Dory 2.0.
- **`--mtp` (predicción de varios tokens, Qwen3.5 y SenseNova-Loop)**: carga el cabezal `mtp.*` integrado en el modelo (implica `--spec`; BF16 y `--hz`, no `--kvz`) para proponer continuaciones de varios tokens en texto libre, resúmenes y código.
- **`--dflash <dir>` (modelo de borrador DFlash 2)**: ejecuta, en CUDA o con `--backend vulkan`, un generador de borradores por difusión de bloques [DFlash 2](https://github.com/z-lab/dflash) (p. ej. [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), como `.amaf` o `.safetensors`) junto a un modelo objetivo tipo Llama, Muse Glimmer o Qwen4 (p. ej. [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant); estos dos en una sola GPU; el borrador usa el embedding y el `lm_head` del propio modelo objetivo, y con `--hz` la mayoría de sus matrices siguen comprimidas en CUDA); lee los estados ocultos del objetivo desde el megakernel y propone un bloque de 7 tokens, de los que la verificación de 4 tokens comprueba 3 (implica `--spec`; BF16 y `--hz`, no `--kvz`).
- **`--assistant <dir>` (asistente de Gemma 4)**: el pequeño modelo borrador de Google ([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)) junto a Gemma 4 en una GPU CUDA. Atiende a la propia caché KV del modelo objetivo, tarda unos 0.4 ms por borrador, y su confianza decide si un paso verifica 0, 1 o 3 borradores (implica `--spec`; BF16 y `--hz`, no `--kvz` ni `--bit-split`).

Medido en **RTX 3050 Laptop (4 GB)**, decodificación voraz, **salida idéntica byte a byte**:

| Modelo y modo | Carga de trabajo | Base | Especulativa | Aceleración |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Edición de código | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | Lista repetida | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | Edición de código / Lista repetida | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Edición de código | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | Edición de código | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Relato / Resumen / Código / Edición de código | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Relato / Resumen / Código / Edición de código | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **hasta ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | Historia / Explicación / Código | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

**Peticiones con muestreo** a través de `amafloat-serve` en la misma GPU (`top_p 0.95`, hasta 300 tokens, una ejecución cada una, **el mismo texto que sin especulación**):

| Modelo y modo | Tarea | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | Historia | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | Código | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | Edición de código | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | Historia | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | Código | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | Edición de código | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | Historia | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | Código | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | Edición de código | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**Nanbeige4.3-3B en una T4** (`.amaf`, 400 tokens), búsqueda en el prompt y DFlash 2 medidos por separado frente a la decodificación normal:

| Objetivo | Carga de trabajo | Normal | `--spec` (búsqueda en el prompt) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | Chat / Código / Matemáticas | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | Chat / Código / Matemáticas | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

Detalles, costes por ciclo y el experimento de verificación de 8 tokens: [Nanbeige4.3-3B con DFlash 2](model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # peticiones de API voraces y con muestreo
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ Menos de la mitad de VRAM para los pesos, misma salida (`--bit-split`)

`--bit-split` mantiene en VRAM solo los bits superiores de cada peso, el **43–44 % del tamaño BF16**, y mueve los demás bits a la RAM del host. El modelo truncado en VRAM propone los siguientes tokens y luego el modelo exacto los comprueba todos en una pasada. Cada token sale de los pesos exactos, así que la salida voraz es **idéntica bit a bit** a la de una ejecución normal.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | Modo | Pesos en VRAM | VRAM máxima | Decodificación | Idéntico bit a bit |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | no cabe | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | no cabe | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **Cómo leer las cifras:** con la misma VRAM máxima, Qwen3-0.6B decodifica **×2.2 más rápido** que con `--offload` por PCIe, porque un viaje por el bus comprueba hasta 12 tokens. Con estos prompts, el 77–97 % de los borradores acertó; uno equivocado cuesta tiempo, nunca exactitud.
- **Cuándo usarlo:** cuando el modelo no cabe con `--hz`. Si cabe, `--hz` es más rápido.
- **Aún menos VRAM:** `--bit-split grid` mantiene en VRAM una rejilla gruesa de los pesos, el **34 % del tamaño BF16** (`grid-small`: 30–31 %), con la misma salida exacta. Qwen3-0.6B llega a un máximo de `1126 MiB` y decodifica a 65 tok/s, Gemma 4 E2B a `1930 MiB` y 21 tok/s: un 15–18 % más lento que `--bit-split` en las mismas ejecuciones, con un 40 % más de RAM del host ([cifras](cli.md#smaller-still---bit-split-grid)).
- **💎 Gemma 4 E4B en un portátil de 4 GB:** 8.7 GiB de pesos BF16 funcionan con `--bit-split grid` a 10.4 tok/s, con 3.0 GiB de RAM del host fijada en páginas ([cifras](cli.md#smaller-still---bit-split-grid)).
- **Lo que cuesta:** esto mueve bits, no comprime mejor. La RAM del host guarda medio byte por peso, fijado en páginas: `284 MiB` para Qwen3-0.6B, `1.1 GiB` para Gemma 4 E2B. Los prompts tardan alrededor de 1.4× lo que en BF16.
- **En el servidor de API:** funcionan el muestreo, la salida estructurada, las llamadas a herramientas y los logprobs, con las respuestas del servidor BF16 para la misma semilla. El borrador adivina con una copia del muestreador de la petición: Qwen3-0.6B da 80 tok/s en modo voraz, 59–69 a temperatura 0.6 y 45 a 1.0.
- **Alcance:** una GPU CUDA, una petición a la vez, todos los modelos densos: los de solo atención, LFM3, Qwen3.5 y los de capas en bucle Nanbeige, SenseNova-Loop y Dory 2.0. Qwen4 MoE tiene `--expert-cache` en su lugar. En una T4, Dory 2.0 4B ocupa 2665 MiB de pesos con `grid` en vez de 7666 ([cifras](cli.md#bit-split-recurrent)). Las combinaciones no compatibles se detienen con un error. Detalles: [docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong>Cómo funciona <code>--bit-split</code></strong></summary>

- **En VRAM:** el signo, el exponente y los 3 bits superiores de los 7 de la mantisa. El signo y los bits altos del exponente se codifican con Huffman como en `--hz`. El borrador rellena los bits que faltan con el punto medio de su rango.
- **En la RAM del host:** los 4 bits bajos de la mantisa. Para una comprobación van a la GPU por bloques, se unen con los bits de la VRAM para formar los pesos BF16 originales, se usan y se descartan.
- **Exacto por construcción:** la comprobación ejecuta los kernels BF16 con el mismo orden de suma que una ejecución normal, así que coinciden bit a bit los logits y no solo los tokens.
- **Comprobado:** todos los patrones de bits BF16 sobreviven a la división; tokens y todos los logits comparados en cinco modelos reales y en modelos sintéticos con muchos borradores rechazados. Gemma 4 E2B se comparó con `--hz`, ya que sus pesos BF16 no caben. Gemma 4 E4B no se comparó con una ejecución de referencia; usa el mismo código.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 MoE grandes en hardware de consumo: Qwen4-35B-A3B

**Qwen4-35B-A3B** (40 capas, 256 expertos enrutados top-8, embeddings de n-gramas) ocupa **114 GB en BF16** (`76.3 GB` como `.amaf` en disco). AmaFloat mantiene las capas compartidas en VRAM, transmite por PCIe desde la RAM del host solo los 8 expertos activos por capa y, con **`--hz`**, comprime los expertos enrutados al **73%** (`61440 → 44920 MiB`), lo que reduce la RAM del host en **17 GiB** y acelera la decodificación un **+45%** (`15.3 → 22.3 tok/s`) con un presupuesto de GPU de 32 GB (`--expert-vram 24000`).

Añadir **`--expert-cache`** convierte el presupuesto de VRAM para expertos en una caché dinámica de expertos calientes por DMA: el **89.8%** de las selecciones de expertos aciertan en VRAM y la decodificación sube a **`57.1 tok/s` (×2.6)** con salida idéntica. En CUDA cada experto se guarda una sola vez, en VRAM o en la RAM del host: **`22217 MiB`** de RAM del host con ese presupuesto en lugar de `44920 MiB`, a cambio de cerca de un 2% de la velocidad. Con todos los expertos en la RAM del host, el modelo funciona con solo **`4129 MiB` de VRAM** (`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B en una L40S: RAM del host usada por los expertos enrutados y velocidad de decodificación para las colocaciones de expertos en BF16 y --hz" width="900">
</picture>

Pruebas completas de colocación y prefill: [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 El mismo modelo en un portátil de 4 GB

En una **RTX 3050 de 4 GB con 16 GB de RAM** los expertos se transmiten desde el SSD NVMe, los más usados se guardan en RAM y VRAM y los de la capa siguiente se leen por adelantado: **unos 7 tok/s**, sin cuantización (compilación CUDA desde el código fuente).

```bash
python3 scripts/run_qwen4.py   # elige los ajustes para tu GPU y RAM
```

Funcionamiento, mediciones y límites: [docs/i18n/es/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 Vídeo con sonido en el mismo portátil

**MiniMax H3 pruned** y su codificador de texto de 32B, **91.7 GB en BF16**, crean un clip de 5 segundos con sonido (960×544) en **unos 11 minutos** en ComfyUI: sin cuantización, con una turbo LoRA de 4 pasos y los pesos leídos del SSD. Flujo de trabajo y mediciones (en inglés): [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ Caché KV sin pérdidas (`--kvz`)

`--kvz` comprime las filas K y V de la caché **de forma exacta bit a bit** y al vuelo (`1.5 × head_dim + 8` bytes por fila en lugar de `2 × head_dim` → **0.77–0.81×** de VRAM de KV; 0.84× en Muse Glimmer), con una reserva de desbordamiento bajo demanda para los raros valores atípicos. Compatible con **CUDA, Vulkan y Metal** en modelos tipo Llama, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer y Qwen4 (no Dory 2.0).

| Modelo | Contexto | Caché KV (BF16 → `--kvz`) | Proporción | Efecto en la decodificación | Reserva de desbordamiento |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok` (~3.9k de contexto) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%` (`27.18 → 27.19 ms/tok`, ~3.9k de contexto) | `0.05 MiB` |

<details>
<summary><strong>Cómo funciona <code>--kvz</code> y detalles por modelo</strong></summary>

- Cada fila guarda un byte de signo + mantisa y un código de exponente de 4 bits relativo al mayor exponente de la fila, más una cabecera de 8 bytes con hasta 3 exponentes de escape; las filas con más escapes van sin comprimir a una reserva de desbordamiento que crece bajo demanda (un bloque de prefill que se queda sin espacio se repite tras el crecimiento).
- El prefill por lotes escribe una caché idéntica bit a bit a la de BF16. La atención de decodificación lee y decodifica cada fila K/V una vez por cada par de cabezales de consulta GQA y reparte las claves entre bloques. Desde 0.3.0 el reparto es el mismo con y sin `--kvz`, así que los logits son idénticos bit a bit; antes el orden de suma podía diferir (`|ΔPPL| ≤ 0.2%`).
- Con `8192` de contexto en RTX 3050, Qwen3.5-0.8B (`head_dim 256`, `0.77×`) baja `96 → 74 MiB` y decodifica `12.66 → 11.15 ms/tok` con ~6.7k tokens (KVZ reparte las claves entre bloques ociosos). En Qwen4 (también con `--kv-host`), QSA escribe y decodifica solo las filas KVZ seleccionadas.

</details>

---

<a id="cachez"></a>

## 💬 Caché de conversaciones comprimida (`--cachez`)

`amafloat-serve` guarda los chats anteriores en la RAM del host, así que volver a uno evita su prefill. `--cachez` los almacena **de forma exacta bit a bit en cerca de ⅔ del espacio**: `--cache-ram` admite 1.5× más chats, y un chat restaurado continúa con los mismos tokens y logits. Comprime las filas KV y los estados recurrentes (Gated DeltaNet, convoluciones cortas) en todos los motores con caché de conversaciones: CUDA, Vulkan y Metal.

| RTX 3050 Laptop, i5-11400H | Chat en caché | RAM por chat (normal → `--cachez`) | Proporción | Decodificación | Tiempo extra al cambiar de chat |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (DeltaNet + atención) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B** (solo atención) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **Qué se comprime:** las filas KV a **0.65×**, los estados Gated DeltaNet (18 MiB por chat de Qwen3.5-0.8B, por corto que sea) a **0.73–0.74×**.
- **Lo que cuesta:** un chat guardado se comprime en segundo plano, en hilos de baja prioridad, y puede restaurarse antes de que termine. Al volver a un chat solo hay que esperar a la descompresión. El primer medio segundo de una respuesta tras un cambio, mientras se comprime el chat anterior, puede decodificar hasta un 3 % más lento (la tabla muestra justo esa parte: 48 tokens). Hasta que se comprimen, un máximo de dos chats guardados ocupan su tamaño completo aparte de `--cache-ram`.
- **Con `--kvz`:** ambos funcionan juntos, así que el chat activo ocupa menos VRAM y los guardados menos RAM. Las filas `--kvz` se guardan como filas normales y se vuelven a codificar al restaurar. En Qwen3.5-0.8B, volver a un chat de 1.0k–2.7k tokens tarda 0.10–0.13 s con ambos.
- **Comprobado:** SHA-256 de cada estado tras guardar → comprimir → restaurar, y todos los logits de una ejecución voraz de 200 tokens en Qwen3.5-0.8B con diez expulsiones a mitad, en BF16 y `--hz`, con y sin `--kvz`.

<details>
<summary><strong>Cómo funciona <code>--cachez</code></strong></summary>

- **Filas KV:** el exponente relativo a la media de su canal, el signo relativo al habitual del canal y el bit superior de la mantisa se codifican con rANS; el contexto es la forma de la distribución del canal. Los otros seis bits de la mantisa parecen aleatorios y se guardan tal cual.
- **Estados DeltaNet:** un estado es una suma decreciente de productos externos, y en algunas capas está cerca del rango bajo. Cada matriz de 128 × 128 se guarda como factores de rango bajo cuantizados más la distancia entera exacta a cada valor, o como exponentes predichos a partir de escalas de fila y columna, lo que ocupe menos.
- **Seguridad:** cada pieza lleva un CRC-32. Si alguno no coincide, el servidor descarta esa entrada y vuelve a procesar el prompt.
- **No en VRAM:** los estados activos permanecen sin comprimir. Un formato de tamaño fijo ahorraría unos 2 MiB de un modelo de 1.5 GB, y el kernel actualiza el estado en el sitio, así que un valor que no cupiera no podría recuperarse.

</details>

---

<a id="variants"></a>

## 🧬 Variantes de modelo (`--base`, `--variant`)

Una copia editada de un modelo (abliteración y otras ediciones de rango bajo) no cuesta casi nada en disco y ocupa una fracción del modelo en VRAM. Ambas son **exactas bit a bit**: el delta restaura el `.safetensors` derivado byte a byte.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | Sin variantes | Con variantes |
| :--- | ---: | ---: |
| Segundo modelo en disco | `3.458 GB` | **`17.2 MB`** |
| Pesos de ambos en VRAM (`--hz`) | `4500 MiB` (no cabe en 4 GB) | **`2805 MiB`** |
| Decodificación, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **Disco:** los tensores iguales a los de la base son referencias; una matriz editada se guarda como un par de factores de rango 1 más la corrección exacta por peso. Aquí 242 de los 286 tensores son idénticos y 44 son deltas; la codificación tarda 13 s.
- **VRAM:** los tensores idénticos se cargan una sola vez; solo las matrices editadas tienen su propia copia comprimida. Los kernels no cambian, y la salida de la variante es igual a la de ejecutar el modelo derivado por sí solo.

> [!NOTE]
> Un delta compensa cuando la edición es de rango bajo. Un ajuste fino normal cambia cada peso de forma independiente, así que `compress --base` guarda entonces esos tensores como siempre. `--variant` es para LFM3 en el megakernel CUDA, sin `--kvz`, `--spec`, `--parallel` ni `--gpus`.

---

## 🧩 LoRA, DoRA y Heretic en modelos comprimidos (`amafloat mod`)

Aplica pesos LoRA, rsLoRA, DoRA, IA³, Heretic, delta o de reemplazo a un modelo `.amaf` sin desempaquetarlo: fusionados en un
modelo nuevo, o como una capa superpuesta a su lado.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

Los pesos que la modificación no toca conservan sus bits exactos, y una capa superpuesta da los mismos bits que una fusión.
Guía y mediciones: [docs/modifications.md](modifications.md).

---

<a id="diffusion"></a>

## 🎨 Modelos de difusión: `diffusers` y ComfyUI

**`amafloat-torch`** mantiene codificados con Huffman en VRAM los pesos BF16 de cualquier capa `Linear`, `Conv` o `Embedding` de PyTorch (~69% de BF16) y precarga y decodifica cada grupo en un flujo CUDA secundario justo antes de ejecutarlo, con **latentes idénticos bit a bit y PNG idénticos byte a byte**. Usa **`set_budget()`** para mantener decodificadas en BF16 las capas más usadas siempre que la VRAM libre lo permita.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: pesos del modelo de eliminación de ruido en VRAM y VRAM máxima al generar, BF16 frente a AmaFloat, para SANA 600M en diffusers y Wan2.1 1.3B en ComfyUI" width="900">
</picture>

| Carga de trabajo (RTX 3050 4 GB) | VRAM del denoiser | VRAM máxima | Sobrecoste por paso | Salida frente a BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%` (`+0.7%` a 2048²) | **PNG idéntico byte a byte** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%` (`+1.0%` con un presupuesto de 768 MiB) | **Latentes idénticos bit a bit** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

API completa de `diffusers`, `save`/`load`, nodos de ComfyUI y curvas de velocidad según presupuesto: [docs/diffusion.md](diffusion.md) y [comfyui/README.md](comfyui.md).

<sub>🎨 Varios LoRA a la vez, guardados con compresión sin pérdidas y sin gastar VRAM en los inactivos: <a href="diffusion.md#lora">Multi-LoRA</a> (desde <code>amafloat-torch</code> 0.3.0).</sub>

### Instalar los nodos de ComfyUI

Un comando en la carpeta de ComfyUI, nada que compilar ([Windows portable](comfyui.md#-install), [guía ilustrada](comfyui.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### Checkpoints de la comunidad para ComfyUI

[GavChap](https://github.com/GavChap) convirtió a AmaFloat [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) y [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) del OpenMOSS-Team. Cada checkpoint ocupa 7.00 GB en lugar de 10.16 GB (un 31.18% menos).

En las pruebas de GavChap, SFT produjo imágenes idénticas píxel a píxel a la referencia BF16, con y sin LoRA. Consulta la [ficha del modelo](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat) para las instrucciones de instalación y los detalles de verificación.

---

<a id="speech"></a>

## 🗣️ Texto a voz: Qwen3-TTS

**`amafloat-tts`** y **`/v1/audio/speech`** en `amafloat-serve` hablan 10 idiomas con [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts), más rápido que en tiempo real en un portátil de 4 GB. Los pesos siguen codificados con Huffman en la VRAM. **El modelo 1.7B no cabe en 4 GB en BF16; comprimido, funciona ahí a 1.8× tiempo real.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: pesos en VRAM y velocidad de Qwen3-TTS, BF16 frente a AmaFloat" width="900">
</picture>

| Modelo (RTX 3050 4 GB) | Pesos en VRAM | Velocidad, × tiempo real | Primer audio | Salida frente a BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 voces preparadas | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **Audio idéntico byte a byte** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, una voz según tu descripción | BF16 no cabe → `1982 MiB` | `1.8` | `414 ms` | **Audio idéntico byte a byte** (T4) |

También disponibles: [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat), con las 9 voces e instrucciones de estilo, y [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) y [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat), que **copian una voz de una grabación corta** (`--ref-audio`).

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 Escuchar en las páginas de los modelos](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · Voces, opciones del servidor y comparación con el original: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code> (0.4.0 o posterior) instala <code>amafloat-tts</code> para Vulkan en Windows y Linux. Más rápido con NVIDIA en Linux: los programas CUDA de <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a>, que necesitan las bibliotecas de CUDA 13.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 Backends multiplataforma: Vulkan y Metal

### Motor Vulkan (`amafloat-run --backend vulkan` / `pip install amafloat`)

Ejecuta la lista de operaciones del motor rápido en GPU **AMD, Intel y NVIDIA** con el mismo orden de suma GEMV para BF16 y `--hz`, así que sus logits son idénticos bit a bit. Admite modelos tipo Llama, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4 (denso), Muse Glimmer 1.5 y Qwen4 MoE (`--expert-vram`, `--expert-cache`, `--kv-host`), además de `--kvz`, prefill por lotes e instantáneas de conversación.

| Modelo (RTX 3050 Laptop, Vulkan) | Decodificación BF16 | Decodificación `--hz` | Prefill por lotes (`~2.3k` tok) | frente a referencia CPU (200 pasos) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B** (solo `--hz`) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | máx. \|Δlogit\| 0.94 (frente a CUDA) |
| **Qwen4 MoE** (prueba de 6 capas) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Detalles técnicos del motor Vulkan y requisitos del dispositivo</strong></summary>

- **Modelo de ejecución**: cada operación de un token es un dispatch de cómputo (`shaders/ops.comp`, que lee una tabla de operaciones mediante direcciones de búfer de dispositivo), grabado una sola vez en un búfer de comandos con barreras entre dispatches. En la RTX 3050 el megakernel CUDA sigue siendo más rápido (`127/147` frente a `112/116` en Qwen3-0.6B, BF16/`--hz`) porque las barreras entre dispatches dejan la GPU ociosa entre operaciones.
- **Prefill por lotes**: los prompts se procesan en bloques de hasta 256 tokens (`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, crecimiento diferido de búferes desde 16 tokens con retroceso automático, caché LRU de grafos de 16 entradas, `AMAF_VK_PREFILL=0` lo desactiva). En Intel UHD (TGL) el prefill se acelera `10 → 28 tok/s` (534 tokens). Un prompt procesado por lotes redondea distinto que uno token a token: cuando a BF16 no le queda VRAM para los lotes y a `--hz` sí, sus logits pueden diferir; con `AMAF_VK_PREFILL=0` en ambos son idénticos bit a bit.
- **`--kvz` e instantáneas**: KVZ idéntico bit a bit (`Gemma 4 E2B` con `--ctx 2048`: KV `36 → 27.6 MiB`; `Qwen3-0.6B` con 300 tokens: 109 KB de desbordamiento). Las instantáneas funcionan en todos los modelos, también con `--kvz`.
- **Requisitos**: Vulkan 1.2 con buffer device address, scalar block layout, almacenamiento de 16 bits, `shaderInt64` y tamaño de subgrupo 32 (wave64 funciona como dos grupos de 32 carriles). Para compilar hace falta `glslc` (`GLSLC=path`). `lavapipe` no es compatible. En AMD funciona, pero aún no está ajustado: informes de un Strix Halo en [#25](https://github.com/AmaLS367/AmaFloat/issues/25) y de una Radeon RX 9070 en [#48](https://github.com/AmaLS367/AmaFloat/issues/48). Intel UHD (TGL) funciona correctamente (`0.2 tok/s` en Gemma 4 E2B).
- **Validación**: `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan` (reproducido en `.github/workflows/vulkan-hw.yml`).

</details>

<a id="metal-engine"></a>

### Motor Metal (`amafloat-run --backend metal`)

> [!NOTE]
> Desarrollado sin Mac: el MSL 3.0 generado se prueba en un emulador en CPU y el código host de Metal se compila para `aarch64-apple-darwin`. Las primeras ejecuciones en hardware real (M3 Max, Qwen3-0.6B y Qwen3-8B) dan logits idénticos para BF16 y `--hz`; `--hz` ahorra un 28–30% de la memoria de pesos, pero decodifica al 35–42% de la velocidad de BF16 ([resultados](../../community-benchmarks.md#12-apple-m3-max)). ¡Se agradecen benchmarks y ajustes!

Comparte exactamente el mismo motor en Rust (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) sobre la API `device.rs` de `amafloat-gpu`, con `ops.comp` compilado durante la compilación (`glslc` → `spirv-cross --force-temporary` → MSL 3.0). En Apple Silicon con memoria unificada, todos los búferes usan almacenamiento compartido (expertos de Qwen4 sin copia, `--kv-host` y espacio temporal de prefill). Admite todos los modelos y opciones de Vulkan (`--hz`, `--kvz`, prefill por lotes, instantáneas, `amafloat-serve`).

| Verificación de la ruta Metal (emulador MSL en CPU) | frente a la referencia (teacher forcing) | BF16 vs `--hz` | KVZ frente a KV normal |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | máx. \|Δlogit\| 0.28 (ref. CPU), salida voraz idéntica | idéntico bit a bit | idéntico bit a bit |
| **Qwen3.5-0.8B** | máx. \|Δlogit\| 0.47, salida voraz idéntica | idéntico bit a bit | idéntico bit a bit |
| **Gemma 4 E2B** `--hz` | máx. \|Δlogit\| 0.63 frente al megakernel CUDA | — | — |
| **Qwen4 MoE** (prueba de 6 capas) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | idéntico bit a bit | — |
| **Batería sintética de 2 capas** (Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | Batería completa de `cargo test` (`KVZ`, `--kv-host`, `--expert-cache`, retroceso de prefill, instantáneas) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Notas sobre el emulador de Metal y la compilación en macOS</strong></summary>

- La memoria threadgroup es de 32 KB en las GPU de Apple (una entrada de matriz preparada como bf16 cabe hasta `K` = 15360; las más anchas, como la MLP de Muse Glimmer 30B, se preparan en la memoria del dispositivo). `AMAF_MTL_CORES` sustituye el número estimado de núcleos de GPU; `AMAF_MTL_U64=1` selecciona compilaciones con flujo de 64 bits.
- Comprobación con el emulador de CPU en Linux: `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### Kernels de GPU independientes (`amafloat-gpu`)

El conjunto de kernels de `mistral.rs` (`hgemv` + sesgo, `dequant_bf16`, `gather_rows`) y el `hgemv8` de 8 bits (`LB = 8 / 10 / 12`), implementados en cómputo Vulkan (GLSL → SPIR-V) y Metal (MSL) con paridad exacta bit a bit frente a `reference.rs`.

`gpu-bench` (Vulkan, RTX 3050 Laptop, matrices de la capa 0 de Qwen3.5-0.8B: Huffman frente a BF16 normal):

| Matriz | BF16 | Huffman (Vulkan) | Aceleración en Vulkan | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us` (`71.5 us` con `--gps 32`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong>Comandos de <code>amafloat-gpu</code> y notas de hardware</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- Verificado exacto bit a bit en RTX 3050 (réplica FTZ) y en la iGPU Intel UHD (TGL) (`DenormPreserve`). Intel UHD va ~10× más lento que BF16 por los volcados de registros en SIMD32 (333 volcados).
- 8 bits (`LB = 10`, por defecto para FP8 / INT8): x0.58–0.62 frente a 8 bits normal en Vulkan (x0.45 con `LB = 12`); CUDA x0.67–0.79. `AMAF_VK_STATS=1` imprime estadísticas del pipeline.

</details>

---

<a id="how-it-works"></a>

## ⚙️ Cómo funciona

Cada valor BF16 consta de un **byte alto de 8 bits** (signo + los 7 bits superiores de los 8 del exponente, muy sesgado en redes neuronales entrenadas) y un **byte bajo de 8 bits** (último bit del exponente + 7 bits de mantisa, con entropía casi uniforme).

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

En `mistral.rs` (`AmaFloatLayer`), los pesos permanecen comprimidos en VRAM y cada operación toma su propia ruta:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Análisis técnico: disposición en GPU, decodificación en registros, prefill por lotes y verificación especulativa</strong></summary>

- **Disposición (`crates/amafloat-core/src/hgemv.rs` y `hgemv2.rs`)**: Huffman canónico en el byte alto (`≤ 8` bits → LUT de 256 entradas en memoria compartida), byte bajo sin comprimir. Filas agrupadas en `R = 4`, grupos en porciones, 4 flujos de bits independientes por carril en columnas de palabras para cargas agrupadas. HZ2 (por defecto en el megakernel CUDA) empareja flujos hacia delante y hacia atrás con alturas por par e indicaciones de prefetch `L2::128B`.
- **Bucle de decodificación y planificación**: búfer de registro de 64 bits alineado a la izquierda que se rellena con una palabra de antelación; las FMA conservan el orden de evaluación de `dot8`. Los warps del megakernel toman porciones de una cola de trabajo atómica y precargan la primera porción en L2 antes de la barrera de la rejilla.
- **Acceso aleatorio a filas (embeddings)**: desplazamientos de bits cada 4 grupos (~3.8 MB) en el megakernel, o salto O(1) a la porción + decodificación con un warp por fila en `mistral.rs` (`amafloat_gather_rows`) sin VRAM adicional.
- **Perfil de registros / consumo**: `128` registros, `2` bloques/SM, `0` volcados. En la RTX 3050 Laptop de 40 W, el decodificador está limitado por la ALU (`~1360 MHz` frente a `~1560 MHz` en BF16).
- **Prefill por lotes**: tablas de operaciones por token en bloques de `AMAF_PREFILL_T` (512; una matriz decodificada sirve para 2 bloques con `--hz`, una copiada para 4 con `--offload`); los GEMV pasan a ser `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish`; `sm_80+` usa atención con tensor cores al estilo de FlashAttention-2 (`fattn.cu`).
- **Verificación especulativa (`SPEC_T = 4`)**: decodifica cada peso una vez para 4 tokens candidatos con el orden de suma exacto de la decodificación; los anillos de DeltaNet/convolución guardan y restauran los estados aceptados, así que la salida voraz sigue siendo idéntica byte a byte.
- **Micropruebas**: `gemv-bench hg` aísla Huffman frente a BF16 (`x1.17–1.31` en RTX 3050); `--profile` con `-DHZ_TRACE` da líneas de tiempo por bloque.

</details>

---

<a id="architecture"></a>

## 🏗️ Arquitectura y estructura del repositorio

| Componente | Función |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | Códec en Rust puro (sin dependencias de ML/GPU): Huffman, varbit (`1..=64` bits) y rejilla de cuantización oculta (`rowint.rs`), contenedor `.amaf` (v3–v6, lee v1 y v2; CRC-32 por tensor), lector de safetensors, estadísticas de entropía, disposiciones para GPU (`hgemv.rs`, `hgemv2.rs`) y GEMV / dequant / lectura de filas en CPU con rayon (`cpu.rs`) |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | CLI `amafloat`: `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`, `mod` ([guía](cli.md)) |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | Modificaciones de pesos (LoRA, DoRA, IA³, Heretic, delta, reemplazo) para modelos `.amaf`: fusión y superposición, en CPU y CUDA ([docs](modifications.md)) |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | Buscador de patrones detrás de `amafloat scan`: encuentra estructura comprimible en modelos `.gguf`, `.safetensors` y `.amaf` y la valora en bytes ([documentación](cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | Megakernel CUDA persistente (`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, prefill por lotes), motores Vulkan y Metal (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), referencias candle (`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, `amafloat-serve` para OpenAI/Ollama/Anthropic, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Kernels Vulkan (`amafloat.comp`, `vulkan.rs`) y Metal (`amafloat.metal`, `metal.rs`) (GEMV BF16 / 8 bits, dequant, gather); kernels unificados del motor (`ops.comp` → SPIR-V / MSL) tras `device.rs`; réplica en CPU (`reference.rs`), `gpu-bench`, emuladores de MSL en CPU (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | Decodificadores CUDA de bloques y diccionarios, mediciones de VRAM y búsqueda de fórmulas que comparten la CLI y el adaptador de PyTorch; se compila sin Python ni PyTorch |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | Paquete para PyTorch / `diffusers` **`amafloat-torch`** (`import amafloat`, distinto del paquete CLI `amafloat` de PyPI): pesos BF16/FP16/F32 codificados con Huffman y pesos de rejilla precuantizados y empaquetados en VRAM, decodificados por grupo (`kernels/flat.cu`) con precarga en un flujo secundario, pesos compartidos, `pin_large`, `save` / `load`, `set_budget` y nodos de ComfyUI en [`comfyui/`](../../../comfyui) ([docs/diffusion.md](diffusion.md), [docs/hidden-quantization.md](hidden-quantization.md)) |
| Integración con `mistralrs-quant` | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), kernels CUDA (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), ruta de CPU mediante `amafloat_core::cpu` y respaldo con `UnquantLinear` |

---

<a id="roadmap"></a>

## 🗺️ Hoja de ruta

### ⚡ Velocidad

Donde la decodificación BF16 ya choca con el ancho de banda de memoria, `--hz` debería ser claramente más rápido que BF16. Fuera de CUDA aún no lo es, porque el límite es el decodificador Huffman. En todo esto la salida sigue siendo idéntica bit a bit.

- [ ] Benchmark del decodificador: varias variantes del kernel GEMV cronometradas con un solo comando corto, para quienes prueben con GPU AMD y Apple
- [ ] Decodificación `--hz` en Metal: 32–42% de la velocidad de BF16 en un M3 Max ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Primero flujos de 64 bits (`AMAF_MTL_U64=1`), después un perfil por kernel
- [ ] Decodificación BF16 de Muse Glimmer 30B en Metal: 2.0 tok/s en 128 tokens en un M3 Max, llama.cpp ~7.1 ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Primero medir cuánto cuesta leer las entradas anchas de GEMV desde la memoria del dispositivo: un modelo más pequeño con y sin ello (`AMAF_VK_XCAP`)
- [ ] Metal, ejecuciones largas de modelos grandes: el mismo modelo da 4.1 tok/s en 16 tokens y 2.0 en 128. Averiguar por qué (presión de memoria, calor o nuestro código)
- [ ] Decodificación `--hz` de Vulkan en AMD: solo +4.8% / +6.0% sobre BF16 para Qwen3-4B / 8B en una RX 9070 ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), 13.9 tok/s para Qwen4-35B-A3B en Strix Halo ([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). Los spills de SGPR en `op_gemv_hz` ya no existen (divisiones de 64 bits); hay que volver a medir en una tarjeta real
- [ ] Modelos diminutos con `--hz`: −13.5% en Qwen3.5-0.8B en una RX 9070, −57.9% en Qwen3-0.6B en un M3 Max
- [ ] Prefill en Metal: instrucciones matriciales SIMD-group para el GEMM (Qwen3-8B BF16 lee 241 tok/s en un M3 Max, llama.cpp 827 con un prompt más largo; Muse Glimmer 30B 5–24 tok/s con 177 tokens, variable entre ejecuciones)
- [ ] Prefill en Vulkan: GEMM con cooperative matrix y un kernel de atención para prefill
- [ ] Prefill con `--hz`: cada bloque decodifica antes cada matriz a BF16 (de −8% a −30% en Qwen3-4B en una RX 9070)
- [ ] Tiempo de carga con `--hz`: guardar la disposición de GPU en `.amaf` en vez de volver a comprimir los pesos en cada arranque (Qwen3-8B en una RX 9070: 12.4 s, BF16 5.1 s)

### Lo siguiente

- [ ] Soporte para los motores basalt / strata
- [ ] Vulkan: `--offload` para modelos densos
- [ ] Windows: probar la TUI y el instalador de ComfyUI en un PC real

### Más adelante

- [ ] Difusión: benchmarks de FLUX.1 / Wan 14B / SD3.5, con la velocidad de LoRA en modelos anchos
- [ ] Tablas de n-gramas comprimidas más allá de las lecturas `.amaf` por bloques de Qwen4: búsqueda O(1) rápida para cargas generales

### `--bit-split` en más frentes

- [ ] MoE mayor que la RAM: los bits exactos de los expertos poco usados en el SSD
- [ ] Con `--offload`: algunas capas del grid también en la RAM del host, para modelos densos de 7–8B en 4 GB
- [ ] Con `--kvz`, para contextos más largos en la misma VRAM
- [ ] Gemma 4 desde `.amaf`: leer filas sueltas del embedding por capa
- [ ] `--gpus`
- [ ] Vulkan y Metal

### A la espera de hardware

- [ ] Metal: GEMV de varios tokens para `--parallel`

### Investigación

- [ ] Predecir pesos a partir de otras filas, más allá de la entropía por peso

### Experimentos

Ideas para construir y medir, no compromisos. Solo se quedan si resultan más rápidas con la misma salida.

- 🧪 `--bit-split`: un borrador con pesos simples de 5–6 bits sin códigos Huffman. El borrador se lleva más de la mitad del tiempo y lo limita la decodificación, no el ancho de banda de memoria
- 🧪 `--bit-split`: verificar 8 tokens por pasada sobre los pesos en vez de 4, lo que podría rentabilizar borradores más largos

<details>
<summary><strong>Hitos entregados (19 completados)</strong></summary>

- [x] Códec y contenedor: `.safetensors` ↔ `.amaf` (CRC-32 por tensor, anchos de bits arbitrarios `1..=64`, GEMV de 8 bits `FP8`/`INT8`, cuantización oculta `rowint` / `f32_wide`), referencia en CPU (`amafloat-core`)
- [x] CLI `amafloat` en PyPI (`pip install amafloat`) + ZIP independientes en GitHub Release con `run`, `serve`, `benchmark`, `pull`, `doctor` y herramientas del códec
- [x] Megakernel CUDA persistente y rápido en BF16 (~90% del límite) y decodificación Huffman en VRAM con `--hz` (flujos emparejados HZ2 + prefetch `L2::128B`)
- [x] `K % 256 ≠ 0` nativo en `HgemvLayout` (sin relleno de ceros)
- [x] Arquitecturas: Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5 (DeltaNet + atención con compuerta), LFM3, Gemma 4 (denso), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3 (capas en bucle), Dory 2.0 (capas en bucle, CUDA), Qwen4-35B-A3B MoE (`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] Decodificación especulativa (`--spec` con búsqueda en el prompt en todos los modelos del megakernel menos Dory 2.0), cabezales MTP de Qwen3.5 y SenseNova-Loop (`--mtp`) y modelos de borrador DFlash 2 (`--dflash`, ×1.24–×1.90 en Nanbeige4.3-3B), salida idéntica byte a byte
- [x] Agrupación de peticiones concurrentes en `amafloat-serve` (`--parallel`, hasta 4 peticiones por paso, logits idénticos bit a bit; todos los modelos en CUDA y Vulkan, Qwen4 MoE incluido; también con `--kvz`, y en CUDA con `--bit-split`)
- [x] Reparto de capas entre varias GPU (`--gpus 0,1`, repartos desiguales con `--gpu-layers`) en el megakernel CUDA, `serve` y `benchmark`
- [x] Descarga de capas a CPU/RAM para modelos densos (`--offload`): por PCIe, idéntica bit a bit, o en la CPU; megakernel CUDA
- [x] Pesos divididos por bits ([`--bit-split`](#bit-split)): 43–44 % del tamaño BF16 de los pesos en VRAM (34 % con `grid`), los demás bits en la RAM del host, salida voraz idéntica bit a bit, todos los modelos densos; megakernel CUDA
- [x] Prefill por lotes (cuBLAS GEMM + kernel con tensor cores al estilo de FlashAttention-2 en `sm_80+`)
- [x] Caché KV comprimida sin pérdidas (`--kvz`) en CUDA, Vulkan y Metal
- [x] Servidor OpenAI / Ollama / Anthropic (`amafloat-serve`): streaming, llamadas a herramientas, salida estructurada (`llguidance`), logprobs, `n`, caché de conversaciones (`--cachez`: comprimida sin pérdidas)
- [x] Integración con `mistral.rs` (`--isq amaf` en CUDA y CPU)
- [x] Backend Vulkan (`amafloat-run` / `amafloat-serve --backend vulkan` + kernels de `amafloat-gpu`): prefill por lotes (×4.7–×8.9), `--kvz`, instantáneas, Qwen4 MoE
- [x] Backend Metal (`--backend metal`): kernels y motor MSL 3.0 verificados en emulación de CPU y compilación para `aarch64-apple-darwin`
- [x] Backend OpenGL (`--backend opengl`, Linux): modelos tipo Llama en BF16 en GPU sin Vulkan, probado en una GT 730 Fermi
- [x] Difusión (`amafloat-torch` + nodos de ComfyUI): SANA 600M (`−280 MiB`), Wan2.1 1.3B (`−896 MiB`), híbrido de VRAM con `set_budget`
- [x] CI sin GPU: rustfmt, clippy `-D warnings`, pruebas, verificación de SDK con `--engine mock`, compilaciones de PTX CUDA en contenedor

</details>

---

<a id="contributing"></a>

## 🤝 Cómo contribuir

Son bienvenidos los informes de errores, las pruebas en tu hardware (sobre todo Apple Silicon y GPU AMD) y nuevas arquitecturas: consulta [CONTRIBUTING.md](../../../CONTRIBUTING.md). `scripts/check.sh` ejecuta lo mismo que la CI, sin GPU. Qué cambió y cuándo: [CHANGELOG.md](../../../CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Trabajos previos y licencia

| Proyecto | Relación |
| :--- | :--- |
| **DFloat11** | Compresión de pesos sin pérdidas con codificación de entropía para LLM |
| **[NWC](https://github.com/parda21/NWC)** | Compresión de pesos neuronales |
| **[nf12](https://github.com/dphnAI/nf12)** | Compresión sin pérdidas o casi sin pérdidas de pesos en coma flotante |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Descompresión rápida en GPU para servir LLM |
| **[q12h](https://github.com/wcarsond/q12h)** | bf16 sin pérdidas de paso fijo para pesos y caché KV de FlashAttention (Q12KV); inspiró la compresión sin pérdidas de la caché KV de AmaFloat |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | Motor de inferencia de LLM de alto rendimiento en Rust que aloja la integración `--isq amaf` |

Con licencia [Apache-2.0](../../../LICENSE).

---

[🌐 Todos los idiomas](../README.md) · [Línea de comandos](cli.md) ➡️
