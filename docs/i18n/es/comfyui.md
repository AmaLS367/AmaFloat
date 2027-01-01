🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · [简体中文](../zh-CN/comfyui.md) · [日本語](../ja/comfyui.md) · [한국어](../ko/comfyui.md) · **Español** · [Português (Brasil)](../pt-BR/comfyui.md) · [Français](../fr/comfyui.md) · [Deutsch](../de/comfyui.md) · [Italiano](../it/comfyui.md) · [Türkçe](../tr/comfyui.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · **ComfyUI** · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esta página es una traducción. Si difiere del [original en inglés](../../../comfyui/README.md), prevalece el original.

---

# 🧩 Nodos de AmaFloat para ComfyUI

**Las mismas imágenes con menos VRAM.** AmaFloat mantiene comprimidas en la GPU las capas grandes de un modelo de difusión y decodifica cada una justo antes de ejecutarla. La compresión es sin pérdidas: no se cuantiza nada, y el resultado coincide con el modelo original **píxel a píxel**.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Un flujo de trabajo de ComfyUI con el nodo AmaFloat Compress Model entre Load Checkpoint y KSampler, y la imagen generada de un zorro" width="900">

**Empieza:** [Instalar](#-install) · [Primer flujo de trabajo](#-first-workflow) · [Guardar y volver a cargar](#-save-once-load-compressed)

**Ajusta:** [Cuánto ahorras](#-what-you-save) · [Ajustes](#-settings) · [LoRA](#-lora) · [Limitaciones](#-limitations) · [Solución de problemas](#-troubleshooting)

> [!TIP]
> **En una línea:** pon **AmaFloat Compress Model** entre tu cargador de modelos y el sampler. Los modelos en **BF16** son los que más ganan, cerca de un tercio de sus pesos.

<a id="-install"></a>

## 📦 Instalar

Un comando, ejecutado **en tu carpeta de ComfyUI**. Sin Rust, sin toolkit de CUDA, nada que compilar.

**Linux** (y Windows con instalación manual, dentro de su entorno activado: `python -` en lugar de `python3 -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows portable**, en la carpeta con `run_nvidia_gpu.bat`:

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

Reinicia ComfyUI: los nodos están en la categoría **AmaFloat**. Ejecuta de nuevo el mismo comando para actualizar.

El instalador encuentra ComfyUI y su Python (`.venv`, `venv`, `python_embeded` o el entorno activo), añade el wheel precompilado `amafloat-torch`, copia los nodos en `custom_nodes/ComfyUI-AmaFloat` y comprueba en tu GPU que las salidas son idénticas bit a bit. No toca el PyTorch de ComfyUI.

> [!IMPORTANT]
> Necesita una GPU NVIDIA con controlador 550 o posterior, en Windows o Linux x86-64 (glibc 2.28+). GTX 10xx: con una compilación de PyTorch que aún sea compatible con Pascal (CUDA 12.6); todavía sin probar en una.
> GPU AMD: experimental, con PyTorch para ROCm y `amafloat-torch` 0.4.0 o posterior. El decodificador se compila para tu tarjeta en el primer uso. Probado en una RX 7900 XTX (idéntico bit a bit) y, [por un usuario](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results), en una RX 9070 XT (imagen idéntica); informa de otras tarjetas en [#45](https://github.com/AmaLS367/AmaFloat/issues/45).
>

<details>
<summary><b>Si algo sale mal</b></summary>

| Mensaje | Solución |
| :--- | :--- |
| *ComfyUI not found* | Añade `--comfyui /path/to/ComfyUI` después del `-` final. |
| *no Python with PyTorch found* | Activa antes el entorno de ComfyUI, o añade `--python /path/to/python`. |
| *the package install failed* en Windows | Cierra ComfyUI y ejecuta el comando otra vez. |
| *the GPU check failed* | Actualiza el controlador NVIDIA. |
| `IMPORT FAILED` en el registro de ComfyUI | La línea anterior del registro contiene el comando exacto que hay que ejecutar. |

</details>

<details>
<summary><b>Compilar desde el código</b></summary>

Necesita Rust y `nvcc` (CUDA 12 o 13):

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

Para instalaciones o pruebas reproducibles, usa una copia completa del repositorio en la etiqueta o el commit elegido y un wheel seleccionado de forma explícita y verificado del mismo código (o una versión publicada que coincida). Anota por separado el commit de la copia y la versión y el SHA-256 del wheel. Ejecuta el instalador de la copia con rutas explícitas, por ejemplo:

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

El instalador copia entonces los archivos de los nodos que tiene al lado, en vez de descargarlos de GitHub. Fijar solo la URL del instalador canalizado no fija los nodos: con `--wheel` el respaldo por red los descarga de master; si no, los hechos para el wheel publicado. Sin `--wheel`, los requisitos indican una versión mínima del paquete y no un wheel exacto. Comprueba la versión del paquete instalado y los archivos de los nodos antes de comparar resultados.

<a id="-first-workflow"></a>

## 🚀 Primer flujo de trabajo

**1. Encuentra el nodo.** Haz doble clic en un hueco vacío del lienzo y escribe `AmaFloat`.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="La búsqueda de nodos de ComfyUI con los tres nodos de AmaFloat" width="800">

**2. Conéctalo.** Toma la salida `MODEL` de *Load Checkpoint* o *Load Diffusion Model* (con `weight_dtype` en `default`), pásala por **AmaFloat Compress Model** y de ahí al sampler. CLIP y VAE siguen conectados como estaban, igual que en la imagen de arriba.

**3. Pulsa Run.** La primera ejecución codifica los pesos en la CPU, unos segundos por GB. La consola de ComfyUI muestra después cuánto se ahorró:

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**¿De verdad es la misma imagen?** Misma semilla y mismos ajustes, Stable Diffusion 1.5, con y sin AmaFloat:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="La imagen original, la imagen de AmaFloat y su diferencia, que es negra: cero en todos los píxeles" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 Guarda una vez, carga comprimido

Sáltate la codificación la próxima vez y conserva un archivo más pequeño en disco. Ejecuta esto una vez:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint, AmaFloat Compress Model y AmaFloat Save Compressed Model en fila" width="900">

Escribe `models/diffusion_models/<filename>.amaf.safetensors`. A partir de ahí, usa **AmaFloat Load Compressed Model** en lugar del cargador original. Los pesos a tamaño completo nunca se desempaquetan enteros, ni en RAM ni en VRAM.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="Un flujo de trabajo con AmaFloat Load Compressed Model conectado al KSampler, mientras CLIP y VAE vienen de Load Checkpoint" width="900">

> [!NOTE]
> El archivo contiene solo el modelo de difusión. CLIP y VAE siguen viniendo de sus propios cargadores, o del checkpoint original como arriba. Si un archivo nuevo no aparece en la lista, pulsa `R` para refrescar los nodos.

<details>
<summary><b>Comprimir sin ComfyUI ni GPU</b></summary>

La [línea de comandos `amafloat`](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md) crea archivos `.amaf` que lee el mismo cargador:

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

El cargador recodifica un archivo así para la GPU, por lo que tarda más en cargar que un `.amaf.safetensors`. El checkpoint debe usar la estructura de claves de ComfyUI, no la de diffusers.

</details>

**Los codificadores de texto** también tienen cargador: **AmaFloat Load Compressed CLIP** (requiere `amafloat-torch` 0.4.1) lee un archivo `.amaf.safetensors` de `models/text_encoders`. Hasta ahora se ha probado con el codificador de MiniMax H3.

> [!TIP]
> **Vídeo con sonido en un portátil de 4 GB:** MiniMax H3 con su codificador de texto de 32B, como [flujo de trabajo listo](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3).

> [!TIP]
> **Prueba un archivo ya preparado:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB en vez de 2.84 GB. Ponlo en `models/diffusion_models/`.

<a id="-what-you-save"></a>

## 📊 Cuánto ahorras

Depende del formato del checkpoint, no del tipo de modelo:

| Pesos en el archivo | Ahorro típico | |
| :--- | ---: | :--- |
| **BF16** | **cerca del 31 %** | ✅ El mejor caso: Wan2.1, MOSS Image y la mayoría de los modelos recientes publicados en BF16 |
| **FP16** | cerca del 12 % | 🟡 Una ganancia pequeña: Stable Diffusion 1.5 y otros checkpoints antiguos |
| **F32** que contiene valores BF16 o FP16 | desde un 45 % aproximadamente | ✅ Se detecta automáticamente |
| **int8** en el formato `int8_tensorwise` de ComfyUI | cerca del 11 % | 🟡 Se comprime además de la cuantización (`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | ninguno | ❌ Ya cuantizado, no compatible |

Medido en una RTX 3050 Laptop GPU con 4 GB:

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| Pesos del modelo en VRAM | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| VRAM máxima | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| Tiempo | +2.4 % por paso | 6.0 → 6.9 s por imagen |
| Salida | ✅ latentes idénticos | ✅ píxeles idénticos, 6 de 6 semillas |

<sub>¹ Sin los búferes de decodificación, que la cifra de Wan2.1 sí incluye. Wan2.1: 480×320, 17 fotogramas. SD 1.5: 512×512, 20 pasos, ejecuciones posteriores con el modelo cargado.</sub>

**Cómo leer las cifras**

- 💾 **BF16 es donde compensa:** casi 900 MiB menos en una tarjeta de 4 GB, sitio para un clip más largo o una resolución mayor.
- 🟡 **En FP16 hay menos que exprimir.** Sus valores aprovechan más sus bits, así que un codificador sin pérdidas encuentra menos que quitar. Con SD 1.5 liberas unos 220 MiB y esperas cerca de un segundo más por imagen. Si el modelo ya cabe, no necesitas AmaFloat para él.
- ⏱️ **En los pasos pequeños y rápidos la decodificación se nota más** que en los grandes: el trabajo por paso es el mismo y hay menos cómputo tras el que ocultarlo.

Más pruebas y cómo funciona: [guía de difusión](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

<a id="-settings"></a>

## 🎛️ Ajustes

| Ajuste | Por defecto | Qué hace |
| :--- | :--- | :--- |
| `budget_mb` | `0` | VRAM adicional, en MiB, para capas que permanecen decodificadas. No cuestan tiempo de decodificación. |
| `reserve_mb` | `1024` | Con `budget_mb = -1`: cuánta VRAM dejar libre para el VAE y otros trabajos. |
| `host_streaming` | `auto` | Mantener los pesos comprimidos en RAM y transmitirlos a la GPU. `auto` solo mira el tamaño de los pesos: para vídeos grandes pon `on` si la consola avisa de que el modelo probablemente no cabrá. |
| `min_numel` | `65536` | Los pesos con menos valores se quedan como están. No hace falta cambiarlo. |

**¿Qué `budget_mb`?**

| Quieres | Pon |
| :--- | :--- |
| 💾 La menor VRAM posible | `0` |
| ⚖️ Un poco más de velocidad | por ejemplo `768`: Wan2.1 pasa de +2.4 % a +1.0 % por paso |
| 🏎️ Usar todo lo que esté libre | `-1`: medido tras el primer paso, menos `reserve_mb` |

Sube el presupuesto solo cuando el modelo ya quepa: la VRAM máxima crece con él. Las imágenes son idénticas con cualquier valor.

**¿El modelo es mayor que tu VRAM?** Deja `host_streaming` en `auto`. Cuando el modelo comprimido no cabe, sus capas se transmiten desde la RAM en cada paso. Es más lento, porque todo cruza el bus PCIe, pero funciona. `on` fuerza este modo y `off` mantiene los pesos en VRAM. En Linux, cuando tampoco caben en la RAM libre, se leen del SSD en cada paso (`amafloat-torch` 0.4.1). Este modo fija los pesos comprimidos en RAM, salvo que ComfyUI funcione con `--disable-pinned-memory` (menos RAM, transmisión más lenta).

ComfyUI sigue gestionando la memoria: los pesos comprimidos salen de la GPU cuando necesita sitio para el codificador de texto o el VAE. Los modelos que no están en uso les hacen sitio. Los pesos con una LoRA fusionada esperan en RAM la siguiente ejecución, si hay suficiente libre.

<a id="-lora"></a>

## 🎨 LoRA

Carga los LoRA **después** del nodo de AmaFloat. Encadena varios para combinarlos:

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA** (necesita `amafloat-torch` 0.3.0) mantiene comprimido también el LoRA:

| Ajuste | Por defecto | Qué hace |
| :--- | :--- | :--- |
| `strength` | `1.0` | Como en *Load LoRA*. |
| `keep` | `ram` | Dónde espera el LoRA mientras no se usa. `vram`: volver a él no requiere subirlo de nuevo. |
| `precision` | `exact` | `bf16` redondea los LoRA FP16 y F32 para ocupar menos memoria. |

- Un LoRA sin usar no ocupa VRAM. Los usados recientemente permanecen comprimidos en RAM, hasta 2 GiB por modelo.
- Un LoRA normal se ejecuta junto a su capa en lugar de fusionarse con ella en cada paso. Con un LoRA de rango 128 en Wan2.1 1.3B, una prueba pequeña tardó 1.05 s en lugar de 1.29 s. El LoRA está entonces en VRAM: 313 MB, o 251 MB con `bf16`.
- La imagen puede diferir ligeramente de *Load LoRA*, que redondea los pesos fusionados. DoRA, LoHa y LoKr dan exactamente la misma imagen.
- No cambia el codificador de texto. Si el LoRA tiene una parte para él, usa *Load LoRA* para eso.

El **Load LoRA (Model Only)** propio de ComfyUI también funciona, y ambos se pueden mezclar:

- Se fusiona en cada capa al decodificarla. Durante los primeros pasos los pesos fusionados se comprimen en segundo plano y luego sustituyen a los originales en VRAM: esos pasos son más lentos, los siguientes solo decodifican. Los pesos originales esperan en RAM, así que puedes cambiar de LoRA libremente. Sin suficiente RAM libre, las capas se fusionan en cada paso.
- Guarda el modelo comprimido **antes** de añadir un LoRA: *AmaFloat Save Compressed Model* guarda solo los pesos base y rechaza un modelo que lleve un LoRA.
- El experimental *Load LoRA (Bypass, Model Only)* funciona con adaptadores dirigidos a matrices de pesos completas. Usa el cargador estándar para los que se dirigen a porciones de pesos QKV fusionados.

> [!TIP]
> **¿Cuál es más rápido?** Para uno o dos vídeos el nodo **AmaFloat LoRA**, para una sesión larga con la misma LoRA *Load LoRA*. MiniMax H3 int8 con una LoRA de 8 pasos en una RX 7900 XTX (864x480, 124 fotogramas), medido en [#45](https://github.com/AmaLS367/AmaFloat/issues/45): 12.1 s por paso en cada ejecución con AmaFloat LoRA; con *Load LoRA* 13.1 s en la primera y 11.5 s en la segunda (11.3 s sin AmaFloat).

<a id="-limitations"></a>

## ⚠️ Limitaciones

- GPU NVIDIA en Windows y Linux. Las GPU AMD mediante ROCm son experimentales.
- Checkpoints en BF16, FP16, F32 que contenga esos valores, o int8 en el formato `int8_tensorwise` de ComfyUI. Los demás archivos cuantizados no son compatibles.
- Con `--disable-dynamic-vram`, ComfyUI convierte los checkpoints BF16 a FP16 al cargar en algunas GPU, y se pierde la mayor parte del ahorro. En ese caso inícialo con `--bf16-unet`.
- Ningún LoRA ni parche que cambie la forma de un peso o que modifique por separado pesos compartidos.
- Sin `torch.compile` en las capas comprimidas.

<a id="-troubleshooting"></a>

## 🩹 Solución de problemas

| Qué ves | Qué hacer |
| :--- | :--- |
| No aparecen nodos de AmaFloat en la búsqueda | Reinicia ComfyUI. Si siguen sin aparecer, busca `AmaFloat` en la consola: el mensaje contiene el comando que hay que ejecutar. |
| *the model has no compressible weights* | El checkpoint está cuantizado (FP8, GGUF, …), o `weight_dtype` no está en `default`. |
| *the model is not compressed* al guardar | Pon **AmaFloat Compress Model** antes del nodo de guardado. |
| Se ahorra poca VRAM o ninguna | Comprueba que el checkpoint sea BF16 y que `budget_mb` esté en `0`. |
| Aun así falta memoria | Pon `host_streaming` en `on` y después baja la resolución o el número de fotogramas. |

¿Otro problema? [Abre una incidencia](https://github.com/AmaLS367/AmaFloat/issues/new/choose) con la salida de la consola de ComfyUI.

---

⬅️ [Difusión](diffusion.md) · [🌐 Todos los idiomas](../README.md) · [GPU antiguas](older-gpus.md) ➡️
