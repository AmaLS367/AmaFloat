🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · [简体中文](../zh-CN/diffusion.md) · [日本語](../ja/diffusion.md) · [한국어](../ko/diffusion.md) · **Español** · [Português (Brasil)](../pt-BR/diffusion.md) · [Français](../fr/diffusion.md) · [Deutsch](../de/diffusion.md) · [Italiano](../it/diffusion.md) · [Türkçe](../tr/diffusion.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · **Difusión** · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../diffusion.md), prevalece el original.

---

# 🎨 Modelos de difusión: diffusers y ComfyUI

AmaFloat mantiene los pesos de un modelo de difusión de imagen o vídeo **codificados con Huffman en VRAM, a cerca de 2/3 de su tamaño BF16**, y decodifica cada grupo de capas justo antes de ejecutarlo. La decodificación es exacta, así que los latentes y las imágenes generadas son **idénticos a BF16, bit a bit**. Funciona con cualquier modelo de PyTorch: los DiT, las UNet y los modelos de vídeo no necesitan código por arquitectura.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: pesos del modelo de eliminación de ruido en VRAM y VRAM máxima al generar, BF16 frente a AmaFloat, para SANA 600M en diffusers y Wan2.1 1.3B en ComfyUI" width="900">
</picture>

**Parte 1 · Úsalo:** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [Presupuesto de VRAM](#vram-budget) · [LoRA](#lora)

**Parte 2 · Resultados:** [SANA 600M](#sana-600m) · [Wan2.1 1.3B en ComfyUI](#wan21-13b-in-comfyui) · [Velocidad según presupuesto de VRAM](#speed-vs-vram-budget)

**Parte 3 · Por dentro:** [Cómo funciona](#how-it-works) · [Integración con ComfyUI](#comfyui-integration) · [En qué se va el tiempo](#where-the-time-goes) · [Limitaciones](#limitations) · [Reproducir](#reproduce)

> [!TIP]
> **En una línea:** `amafloat.compress(pipe.transformer)` en diffusers, o un nodo **AmaFloat Compress Model** después de *Load Diffusion Model* en ComfyUI. Las mismas imágenes, **entre −280 y −896 MiB de VRAM** en una tarjeta de 4 GB, y un presupuesto de VRAM que recupera la velocidad de BF16 cuando hay memoria libre.

---

# 🚀 Parte 1 · Úsalo

<a id="diffusers"></a>

## 🧨 diffusers

Wheels precompilados para Windows y Linux x86-64 (glibc 2.28+), controlador NVIDIA 550 o posterior, nada que compilar. PyTorch debe ser una compilación CUDA, o ROCm para GPU AMD (experimental, probado en una RX 7900 XTX y, [por un usuario](community-benchmarks.md#comfyui-results), en una RX 9070 XT, ver [#45](https://github.com/AmaLS367/AmaFloat/issues/45)):

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>Compilar desde el código</b></summary>

El paquete está en [`crates/amafloat-torch`](../../../crates/amafloat-torch) y se compila con maturin (necesita Rust y `nvcc`, CUDA 12 o 13):

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin torch diffusers transformers accelerate
cd crates/amafloat-torch && maturin develop --release
```

</details>

```python
import torch, amafloat
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers",
                                    variant="fp16", torch_dtype=torch.bfloat16)
amafloat.compress(pipe.transformer)   # encodes on the CPU, compressed weights go to the GPU
pipe.to("cuda")                       # the rest of the model (norms, biases, VAE, ...)
image = pipe("a cat").images[0]       # bit-identical to the BF16 pipeline
```

Guarda una vez y carga después sin crear nunca los pesos BF16:

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| Llamada | Qué hace |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | Comprime el `weight` de cada submódulo con al menos `min_numel` valores (`Linear`, `Conv1d/2d/3d`, `Embedding`, ...): BF16, FP16 y pesos F32 que contienen valores BF16/FP16 (≤1% de excepciones, decodificados directamente a F32). Los pesos compartidos usan una sola entrada, `grid` empaqueta pesos precuantizados (códigos `int`/`FP8`/`FP4` + escalas, consulta [hidden-quantization.md](hidden-quantization.md)), y `pin_large` mantiene decodificados los pesos más grandes cuando transmitirlos costaría más VRAM de la que ahorran. |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | Mantiene capas decodificadas dentro de un presupuesto de VRAM, consulta [abajo](#vram-budget). |
| `save(module, path)` / `load(module, path)` | Un archivo `.safetensors` con los pesos comprimidos y todo lo demás. |
| `cm.offload()` / `cm.onload()` | Mueve los pesos comprimidos a la RAM del host y de vuelta; `offload()` libera toda su VRAM. Los pesos cargados de un archivo con `offloaded=True` vuelven al mapeo del archivo, que el sistema operativo puede recuperar. |
| `cm.set_dtype(torch.float16)` | Decodifica directamente a FP16, con el mismo redondeo que `weight.to(torch.float16)`, para pipelines que calculan en FP16. También acepta una función del módulo, para un dtype por capa. |

`cm` es el `CompressedModel` que devuelven `compress` / `load` (también `module._amafloat`). Solo inferencia: ejecuta con `torch.no_grad()`.

<a id="comfyui"></a>

## 🧩 ComfyUI

Los nodos están en [`comfyui/`](../../../comfyui), categoría **AmaFloat**. La **[guía ilustrada](comfyui.md)** explica la instalación, los flujos de trabajo, los ajustes y LoRA.

<img src="../../assets/comfyui/compress.webp" alt="Un flujo de trabajo de ComfyUI con el nodo AmaFloat Compress Model entre Load Checkpoint y KSampler" width="900">

| Nodo | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. Ponlo justo después de *Load Diffusion Model* (checkpoint BF16, `weight_dtype` por defecto). Codifica en la CPU en unos segundos. |
| 💾 **AmaFloat Save Compressed Model** | Escribe `models/diffusion_models/<name>.amaf.safetensors`. |
| 📂 **AmaFloat Load Compressed Model** | Carga ese archivo: los pesos BF16 nunca llegan a existir, ni en RAM ni en VRAM. |
| 🎨 **AmaFloat LoRA** | Aplica un LoRA que también permanece comprimido. Encadena varios para combinarlos, consulta [LoRA](#lora). |

Instálalos con un comando en la carpeta de ComfyUI (controlador NVIDIA 550+, nada que compilar):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows portable, actualizaciones y solución de problemas: [comfyui/README.md](comfyui.md#-install).

Los pesos comprimidos siguen la gestión de modelos de ComfyUI: van a la GPU cuando ComfyUI carga el modelo y vuelven a la RAM del host cuando lo descarga, p. ej. para hacer sitio al codificador de texto o al VAE.

<a id="vram-budget"></a>

## 🎚️ Presupuesto de VRAM

La compresión hace que un modelo quepa; la VRAM libre recupera la velocidad. Las capas dentro del presupuesto se decodifican una vez y permanecen decodificadas (*resident*), así que no cuestan ningún trabajo de decodificación:

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

En ComfyUI el mismo control es la entrada `budget_mb` de los nodos: `0` = totalmente comprimido, `-1` = lo que quede libre tras el primer paso de muestreo, menos `reserve_mb`.

- 🎯 Las capas con menos cómputo por byte de peso van primero (medido en la primera pasada hacia delante, p. ej. K/V de atención cruzada sobre el prompt): su decodificación es la más difícil de ocultar.
- 🔁 El presupuesto se puede cambiar en cualquier momento; las salidas siguen siendo idénticas bit a bit.
- ⚡ Con todo el presupuesto el modelo funciona a la velocidad de BF16 con la memoria de BF16. En la tarjeta de 4 GB, el pipeline completo de SANA con `set_budget()` deja residentes las 285 capas: 7.28 s por imagen frente a 7.24 s en BF16, dentro de la variación entre ejecuciones.

<a id="lora"></a>

## 🎨 LoRA

Carga tantos LoRA como quieras en un modelo comprimido y elige los activos para cada imagen:

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **Los LoRA también se comprimen**, sin pérdidas. Uno inactivo espera en la RAM y no ocupa VRAM. Uno activo está en VRAM, todavía comprimido, y se decodifica junto con sus capas. `keep="vram"` mantiene en la GPU uno inactivo.
- ➕ **Un LoRA normal se ejecuta junto a su capa** (`Wx + s·B(Ax)`): los pesos base no se tocan.
- 🔀 **DoRA, LoHa, LoKr y las diferencias de pesos** se fusionan en cada peso después de decodificarlo.
- 🔑 `pipeline=` deja que diffusers traduzca los nombres de claves de otros entrenadores. No hace falta PEFT. Las claves que no coinciden con nada se notifican, no se omiten en silencio.
- ✂️ `dtype=torch.bfloat16` redondea antes un LoRA FP16 o F32. Tiene pérdidas, pero ocupa menos memoria.

| Seis LoRA públicos | Formato | Tamaño comprimido |
| :--- | :--- | ---: |
| Z-Image (dos estilos), FLUX.1 realism | BF16 | 71 % |
| Destilación de Wan2.1 14B, rango 4 | BF16 | 78 % |
| LCM SD 1.5, SDXL cereal box | FP16 | 86-87 % |

Medido en los primeros 40 MB de cada archivo (FLUX.1: entero).

SANA 600M, 1024 px, RTX 3050, un LoRA de rango 32 en las 224 proyecciones de atención (31.5 MiB en el archivo, 22.8 MiB en RAM):

| LoRA activos | Paso | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- El primer LoRA es el que más cuesta: todos los activos se suman en una única pasada sobre la salida de la capa.
- Cambiar el conjunto activo tarda unos 20 ms; cambiar solo las intensidades no reconstruye nada.
- Un conjunto de LoRA se aplica a todo el lote.

Para escribir una LoRA, una DoRA u otros cambios en un archivo `.amaf` de forma permanente, consulta las [modificaciones](../../modifications.md).

---

# 📊 Parte 2 · Resultados

Todo en una **RTX 3050 Laptop GPU** (4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0.

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers), diffusers 0.43.0, 1024×1024, 20 pasos, CFG, semilla 42.

📦 **Listo para descargar:** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat), 0.81 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latentes finales | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **idénticos** (dif. abs. máx. 0.0) |
| PNG decodificado | | | ✅ **idéntico byte a byte** |
| Pesos del transformer en VRAM (285 capas) | 1124 MiB | **835 MiB** | 68.6 % comprimido + 63 MiB de espacio de trabajo |
| Reservado tras la carga (transformer + VAE) | 1735 MiB | **1453 MiB** | −282 MiB |
| Máximo durante la eliminación de ruido | 1815 MiB | **1535 MiB** | −280 MiB |
| Máximo con la decodificación del VAE, sin mosaico | 3416 MiB | **3136 MiB** | −280 MiB |
| Tiempo de eliminación de ruido por imagen | 7.19 s | 7.50 s | +4.3 % |
| Carga (`from_pretrained` + compress + `.to`) | 0.75 s | 1.41 s | +0.66 s, codificación en CPU |

Solo el paso del transformer (lote CFG 2), ms, media de 3 rondas intercaladas:

| Resolución | BF16 | AmaFloat | frente a BF16 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**Cómo leer las cifras**

- ✅ **La misma imagen.** El decodificador reconstruye cada peso con exactitud, así que el pipeline completo es el pipeline BF16: mismos latentes, mismos bytes PNG.
- 💾 **−280 MiB en un denoiser de 1.1 GB.** Las capas comprimidas ocupan el 68.6 % de su tamaño BF16.
- 📈 **Cuanto mayor es la imagen, más barata la decodificación.** Decodificar todo el transformer cuesta unos 13 ms por paso a cualquier resolución, mientras que el cómputo crece con el número de píxeles: +11.6 % a 512², +0.7 % a 2048². Los modelos de vídeo, con miles de tokens por paso, están en el extremo barato.

<a id="wan21-13b-in-comfyui"></a>

## 🎬 Wan2.1 1.3B en ComfyUI

ComfyUI 0.48.0 con su VRAM dinámica por defecto, [`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), texto a vídeo, 480×320, 17 fotogramas, 10 pasos, CFG 5, euler.

📦 **Listo para descargar:** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latentes | `361fad6c…` | `361fad6c…` | ✅ **idénticos** |
| Pesos del denoiser en VRAM (307 capas) | 2704 MiB | **1922 MiB** | 68.8 % comprimido + espacio de trabajo |
| **VRAM máxima durante el muestreo** (`nvidia-smi`) | 3370 MiB | **2474 MiB** | **−896 MiB** |
| Paso del transformer, ms (media de 12) | 1829.6 | 1873.2 | +2.4 % |
| … con `budget_mb = 768` | | 1847.6 | +1.0 % |

También idénticos bit a bit: *Save* → *Load Compressed Model*, `budget_mb = -1` y el gestor de parches antiguo (`--disable-dynamic-vram --bf16-unet`, latentes `4755b2fb…` en ambos).

**Cómo leer las cifras**

- 💾 **Casi 900 MiB liberados en una tarjeta de 4 GB**, una cuarta parte: sitio para un clip más largo, una resolución mayor o el VAE junto al modelo.
- ⚖️ **+2.4 % por paso** totalmente comprimido, +1.0 % con 768 MiB de presupuesto.
- 🏎️ **Más rápido que BF16 cuando BF16 no cabe.** Con el gestor de parches antiguo el modelo BF16 no cabe junto a sus activaciones, así que ComfyUI deja una parte en la RAM del host: ahí AmaFloat va a **1.77 s por paso frente a 1.91 s** y su máximo es 508 MiB menor (2474 frente a 2982 MiB).
- 🧠 **ComfyUI calcula este modelo en FP16** en GPU como esta. AmaFloat decodifica directamente a FP16, con el mismo redondeo que la conversión propia de ComfyUI, así que no hay una conversión extra por paso y el resultado sigue siendo idéntico bit a bit.

<a id="speed-vs-vram-budget"></a>

## 🎚️ Velocidad según el presupuesto de VRAM

SANA 600M, paso del transformer, ms, media de 3 rondas intercaladas. *Pesos* = VRAM de las capas comprimidas: comprimido + residente + espacio de trabajo. Aquí la referencia BF16 tiene `requires_grad` desactivado (la misma ruta de matmul que AmaFloat), así que las diferencias son algo mayores que en la tabla de arriba.

| Presupuesto | Capas residentes (512² / 1024²) | Pesos | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0 (totalmente comprimido) | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| todo | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

El tiempo por paso baja de forma casi lineal con los bytes que se mantienen residentes: en una GPU limitada por la memoria la decodificación se paga como tráfico de memoria, se programe donde se programe. Elige el punto de la recta que convenga a tu tarjeta.

---

# 🔧 Parte 3 · Por dentro

<a id="how-it-works"></a>

## ⚙️ Cómo funciona

1. **Codificar una vez, en la CPU.** Cada peso BF16 grande se rellena hasta filas de 256 valores y se guarda con la misma disposición que la ruta GEMV de AmaFloat: el byte alto (el signo y los 7 bits superiores del exponente) se codifica con Huffman por tensor, el byte bajo queda sin comprimir. Los pesos pequeños (< 65536 valores) siguen en BF16.
2. **Decodificar por grupos de capas.** Las capas consecutivas se agrupan en *unidades* de hasta 16 M de valores. Un pre-hook del forward decodifica una unidad en una de las dos ranuras de trabajo con un solo lanzamiento de kernel ([`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)): un hilo por flujo Huffman, y un warp escribe 512 bytes contiguos por grupo de filas. Escribe BF16 a **~93 GB/s** en la RTX 3050, más rápido que un `copy_` normal del mismo tensor.
3. **Precargar en un flujo secundario.** Mientras la unidad *i* calcula desde una ranura, la unidad *i + 1* se decodifica en la otra. El orden de las unidades se aprende en la primera pasada hacia delante. Los bloques de decodificación de 64 hilos caben junto a los bloques GEMM de cuBLAS en el mismo SM.
4. **La misma disposición que el original.** Las vistas decodificadas conservan los strides originales (cuBLAS y cuDNN eligen los kernels según el stride), así que cada GEMM y cada convolución se ejecutan exactamente igual que en el modelo BF16.

<a id="comfyui-integration"></a>

## 🧩 Integración con ComfyUI

- 🔌 **Fuera del cargador de pesos de ComfyUI.** Las capas comprimidas pasan a ser módulos `torch.nn` normales cuyo forward convierte peso y sesgo al dtype de la entrada, como hace `comfy.ops`. Así, el cargador de VRAM dinámica de ComfyUI no prepara ni convierte sus pesos; los sesgos y todos los demás parámetros siguen bajo su control.
- 🎯 **Decodificado al dtype de ComfyUI.** Cada capa se decodifica directamente al dtype al que ComfyUI la convertiría (`weight_comfy_model_dtype`): FP16 para la mayoría de las capas cuando ComfyUI calcula en FP16, BF16 para el resto. La salida FP16 del kernel redondea al par más cercano, comprobado frente a `weight.to(torch.float16)` en los 65 280 valores BF16 que no son NaN.
- 🔄 **Se carga y se descarga con el modelo.** Los callbacks `ON_LOAD` / `ON_DETACH` de `ModelPatcher` mueven los pesos comprimidos a la GPU y de vuelta. Al descargar se libera toda su VRAM (2.2 GB → 17 MB en Wan2.1 1.3B).
- 📏 **Presupuesto automático medido.** `budget_mb = -1` se resuelve tras el primer paso de muestreo: la VRAM libre, menos la memoria de trabajo medida durante ese paso, menos `reserve_mb`.

<a id="where-the-time-goes"></a>

## ⏱️ En qué se va el tiempo

Un denoiser está limitado por el cómputo (miles de tokens por peso), así que los pesos comprimidos no pueden acelerar sus GEMM. BF16 lee cada peso una vez por paso; AmaFloat lee además la copia comprimida y escribe la decodificada, alrededor de 1.7× los bytes de los pesos. El flujo secundario oculta una parte, no todo:

- En Wan2.1 1.3B los kernels de decodificación ocupan 31 ms de un paso de 1.9 s; los GEMM tardan ~3 % más mientras comparten el ancho de banda de memoria con el decodificador, y el flujo de cómputo espera ~30 ms por paso a las decodificaciones.
- En SANA la decodificación de todo el transformer tarda 13.2 ms por paso, y por eso su proporción baja con la resolución.

Lo que se probó en la 3050:

| Variante | Paso a 1024² frente a BF16 |
| :--- | ---: |
| Decodificar en el flujo de cómputo, bloques de 256 hilos | +2.6 % |
| Precarga en flujo secundario, bloques de 256 hilos | de +1.9 a +2.3 % |
| **Precarga en flujo secundario, bloques de 64 hilos (por defecto)** | **de +1.6 a +2.5 %** |
| Decodificación en flujo secundario limitada a 1 / 2 / 4 bloques por SM | +8.4 / +5.1 / +3.4 % |

- Limitar la decodificación en segundo plano a unos pocos bloques por SM hace que termine demasiado tarde: el flujo de cómputo la espera.
- Dar más prioridad al flujo secundario no cambió nada.
- Los parámetros de diffusers tienen `requires_grad=True`, así que con BF16 `torch.matmul` pliega las entradas 3-D con una copia adicional; las vistas decodificadas de AmaFloat no requieren grad y se la saltan (~4 ms por paso en SANA). Las tablas de diffusers de arriba incluyen este efecto.

<a id="limitations"></a>

## ⚠️ Limitaciones

- 🔤 **Formatos de peso.** Los pesos nativos `BF16` y `FP16` siempre se comprimen; los pesos `F32` que contienen valores `BF16` o `FP16` (≤1% de excepciones) se decodifican directamente a `F32`, y los pesos `F32` auténticos no se tocan. En ComfyUI también se comprimen las capas `int8_tensorwise`; los demás archivos cuantizados, no. Las rejillas precuantizadas necesitan tensores contiguos ordenados por filas.
- 🧩 **El gestor de parches antiguo de ComfyUI** (`--disable-dynamic-vram`) convierte los checkpoints BF16 a FP16 al cargar en las GPU donde calcula en FP16: en ese caso inícialo con `--bf16-unet`. El modo de VRAM dinámica por defecto no necesita nada.
- 🩹 **Los cargadores de LoRA propios de ComfyUI:** aplícalos después del nodo de compresión o del cargador de modelos comprimidos. El calculador de parches de ComfyUI trabaja sobre pesos decodificados individuales, incluidas las porciones QKV fusionadas. El cargador bypass experimental admite adaptadores dirigidos a matrices de pesos completas. Los parches que cambian la forma y los de pesos compartidos necesitan soporte adicional; al guardar checkpoints comprimidos se almacenan los pesos base.
- 🐍 **Sin `torch.compile` ni CUDA graphs**: la planificación de la decodificación se ejecuta en hooks de forward de Python.
- 🧪 **Solo inferencia** (`torch.no_grad()`).

Lo siguiente: FLUX.1, Wan2.1 14B y SD3.5 en GPU mayores, y Wan2.1 1.3B con su codificador de texto real.

### API de cargadores y adaptadores

Las integraciones propias usan `amafloat.integration` en lugar de importar `_model` o las constantes de codificación del checkpoint. `cm.weights()` devuelve descripciones `WeightInfo` inmutables: nombres, módulos, formas, dtypes original y de salida y pesos compartidos. `CompressedCheckpoint(path).empty_state()` proporciona tensores meta para detectar el modelo; `.state()` lee los tensores normales mientras `amafloat.load` posee los pesos comprimidos.

Envuelve un callback de pesos decodificados con `weight_transform` para recibir `WeightInfo` en vez de entradas del planificador. `LoraFactor`, `LoraBranch` y `add_lora_branches` admiten factores decodificados junto a su capa mediante `cm.set_factors`. Usa `cm.profile_budget(callback)` para medir una pasada y aplicar después su presupuesto de memoria, `cm.baking` para inspeccionar la recompresión y `cm.reset_weight(name)` para restaurar un marcador descargado tras un cargador de modelos. Mantén en la integración los hooks y el estado de clones propios de ella. Tanto los nodos de ComfyUI como su wheel de AmaFloat deben incluir esta API; instalar solo los nodos no actualiza un wheel antiguo.

Para un medidor de memoria que toma una referencia antes de la pasada, usa `cm.profile_budget(budget_factory=make_meter)`: AmaFloat libera los pesos residentes antes de llamar a `make_meter` y evalúa el callback de presupuesto devuelto después de la pasada.

<a id="reproduce"></a>

## 🔁 Reproducir

SANA, pipeline completo ([`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)):

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

Metodología:

- Los embeddings del prompt se calculan una sola vez, así que en la GPU están solo el denoiser y el VAE: el codificador de texto Gemma 2 de 2.6B de SANA no cabe junto a ellos en 4 GB. En las ejecuciones de Wan el condicionamiento es aleatorio (el codificador UMT5-XXL de 11 GB no cabía en el disco del equipo de prueba), lo que no cambia el coste de un paso de eliminación de ruido.
- La GPU se enfría a ≤ 55 °C antes de cada ejecución, y las de BF16 y AmaFloat se intercalan. La GPU del portátil pierde ~5 % en 12 pasos al calentarse, así que los tiempos por paso de Wan proceden de 12 pasos consecutivos desde una GPU enfriada, en la misma secuencia para ambos.
- El checkpoint de SANA es la variante fp16 cargada como BF16: el pipeline BF16 es la referencia.

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [Servidor](serving.md) · [🌐 Todos los idiomas](../README.md) · [ComfyUI](comfyui.md) ➡️
