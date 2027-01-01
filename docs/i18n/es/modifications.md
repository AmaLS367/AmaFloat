🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · [简体中文](../zh-CN/modifications.md) · [日本語](../ja/modifications.md) · [한국어](../ko/modifications.md) · **Español** · [Português (Brasil)](../pt-BR/modifications.md) · [Français](../fr/modifications.md) · [Deutsch](../de/modifications.md) · [Italiano](../it/modifications.md) · [Türkçe](../tr/modifications.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esto es una traducción. Si difiere del [original en inglés](../../modifications.md), vale el original.

---

# 🧩 LoRA y otras modificaciones de modelos comprimidos

[Inicio rápido](#quick-start) · [Qué se admite](#what-is-supported) · [¿Fusión o superposición?](#merge-or-overlay) · [Combinar](#combining) · [Resultados](#results) · [Python y Rust](#python-and-rust) · [Qué se rechaza](#what-is-refused) · [Por dentro](#under-the-hood)

Aplica un LoRA, un DoRA o una edición Heretic **directamente a un modelo `.amaf`**. AmaFloat decodifica un tensor cada vez, lo
modifica en float32 en la GPU, lo redondea a su propio dtype y lo vuelve a codificar. El modelo nunca se desempaqueta, los
archivos originales solo se leen, y cada peso que la modificación no toca conserva sus bits exactos.

> [!TIP]
> **En una línea:** `amafloat mod merge model/ new-model/ -m my-lora` escribe un modelo nuevo;
> `amafloat mod overlay model/ my-overlay/ -m my-lora` guarda el cambio al lado, con el tamaño del LoRA.

<a id="quick-start"></a>

## 🚀 Inicio rápido

```bash
# What would change, does it fit, how much disk does a merge need? Writes nothing.
amafloat mod info ./qwen3-amaf -m ./my-lora

# A new .amaf model
amafloat mod merge ./qwen3-amaf ./qwen3-styled -m ./my-lora@0.8

# Or an overlay: the model stays as it is
amafloat mod overlay ./qwen3-amaf ./styled -m ./my-lora@0.8
amafloat run ./qwen3-amaf --overlay ./styled      # serve and benchmark take it too

# Change an overlay later
amafloat mod list ./styled
amafloat mod set ./styled my-lora --scale 0.5     # or --off, --on
```

Una modificación se escribe `[TIPO:]RUTA[@ESCALA]`. La ruta es un archivo o un directorio como los que guarda PEFT. La escala es
1 por defecto: la modificación tal como se publicó.

<a id="what-is-supported"></a>

## 📋 Qué se admite

| Modificación | Se reconoce sola | Archivos | Contrastado con |
| :--- | :---: | :--- | :--- |
| **LoRA** | sí | Nombres de claves de PEFT, diffusers, kohya / ComfyUI | PEFT 0.22: mismos bits |
| **rsLoRA** | sí (`use_rslora`) | PEFT | PEFT 0.22: mismos bits |
| **DoRA** | sí | PEFT (`lora_magnitude_vector`), `dora_scale` | PEFT 0.22: BF16 mismos bits, FP16 como mucho 1 unidad en la última posición |
| **IA³** | sí | PEFT | PEFT 0.22: mismos bits |
| **Heretic** | sí | `edit_basis.safetensors` | El `apply_edit_basis.py` del autor en Qwen4-35B-A3B ([resultados](#results)) |
| **Delta** | no: `delta:RUTA` | Tensores a sumar, con los nombres del modelo (también `.diff`, `.diff_b`) | Aritmética directa |
| **Replacement** | no: `replace:RUTA` | Valores nuevos, con los nombres del modelo, cualquier dtype si es el del modelo | Byte a byte |

Todas leen `.safetensors`, y también archivos `.amaf`.

- 🧱 **Capas:** lineales, de embedding y de convolución, `Conv1D` de GPT-2 (`fan_in_fan_out`), sesgos entrenados,
  `modules_to_save`, `rank_pattern` y `alpha_pattern`.
- 🧠 **MoE:** un adaptador para toda la pila de expertos (PEFT `target_parameters`) y otro para un solo experto
  (`experts.17.down_proj`), incluso si el modelo guarda todos los expertos en un tensor o fusiona sus proyecciones gate y up.
- 🖼️ **Cualquier modelo:** deciden los nombres y formas de los tensores, no la arquitectura. Los modelos de texto encajan con sus
  versiones multimodales (`model.layers…` y `model.language_model.layers…`), y se conocen los prefijos de difusión.
- 🔢 **Dtypes:** pesos BF16, FP16 y F32. Los pesos cuantizados solo se pueden reemplazar.

<a id="merge-or-overlay"></a>

## ⚖️ ¿Fusión o superposición?

| | Fusión (merge) | Superposición (overlay) |
| :--- | :--- | :--- |
| Resultado | Un modelo `.amaf` nuevo | Un directorio pequeño con los archivos de la modificación |
| Disco | Cada shard con un tensor cambiado, entero; los demás son enlaces duros | El tamaño de las modificaciones |
| Inferencia | Como cualquier modelo | La misma velocidad y los mismos bits que el modelo fusionado |
| Carga | Como cualquier modelo | Las ediciones se calculan en cada carga |
| Funciona en | Todo lo que lee `.amaf` | `run`, `serve`, `benchmark` y `amafloat.AmafFile` |

> [!NOTE]
> **Enlaces duros:** los shards sin cambios son el mismo archivo en disco con dos nombres. Borra cualquiera de los modelos sin
> miedo; no edites los archivos en el sitio. `--copy` hace copias separadas.

> [!NOTE]
> **Expertos desde el SSD** ([Qwen4 en un portátil](big-models-laptop.md#qwen4)): la primera ejecución con una superposición
> escribe los expertos cambiados en `<archivo de expertos>.overlay`, una vez por superposición y escala. La siguiente
> superposición reemplaza ese archivo.

Una superposición recuerda para qué modelo se hizo y rechaza otro, aunque tenga la misma forma. Fusiona una superposición con
`amafloat mod merge model/ out/ --overlay ./styled`.

<a id="combining"></a>

## 🔗 Combinar

Repite `-m`. Las modificaciones se aplican **en el orden dado**, cada una sobre lo que dejaron las anteriores, y el resultado se
redondea una sola vez al final.

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**Qué significa la escala:** un LoRA, un delta y las intensidades de una edición Heretic se multiplican por ella. Los factores de
IA³ van de 1 a su valor. En DoRA y en replacement es la parte del camino del peso viejo al nuevo. Con 0 no cambia nada.

<a id="results"></a>

## 📊 Resultados

**Qwen4-35B-A3B Heretic**, en un portátil con RTX 3050 4 GB, 16 GB de RAM y un SSD NVMe: cambian 52 de 1466 tensores, 14.4 GB de
pesos BF16 en 17 de 33 shards.

| | Fusión | Superposición |
| :--- | ---: | ---: |
| Tiempo de creación | 68.9 s (19.9 s leyendo el resultado de vuelta) | menos de 0.1 s |
| Datos nuevos en disco | 37 GB: 17 shards se escriben enteros, 9.7 GB de ellos cambiados; 16 son enlaces duros | 0.7 MB, y 9.8 GB de expertos cambiados cuando se leen desde el SSD |
| Pico de RAM (anónima) | 1.1 GB | – |
| VRAM para la edición | 384 MiB | 384 MiB |
| Carga con expertos en SSD | – | 46 s, la primera vez 89 s; el modelo base 34 s |
| Decodificación con expertos en SSD | – | 6.97 y 6.99 tok/s; el modelo base 6.88 y 6.94 |

**Frente al script del autor** en tres shards (1.23 mil millones de pesos cambiados): el 99.967 % de los valores BF16 son
iguales. El resto es redondeo:

| Comparado con aritmética exacta (float64), una muestra de expertos de una capa | Valores redondeados al otro lado |
| :--- | ---: |
| **AmaFloat, CPU y CUDA** | **0.0013 %** |
| `apply_edit_basis.py` en CUDA | 0.0051 % |
| `apply_edit_basis.py` en CPU | 0.0338 % |

**Cómo leer las cifras**

- 🎯 **El script tampoco repite sus propios bits:** sus resultados en CPU y CUDA difieren en el 0.035 % de los valores.
- 🔒 **Nada más se mueve.** Los otros 1414 tensores conservan sus bytes codificados, y los archivos de origen se compararon antes y después.
- ⚡ **La edición en sí corre a 1.4 GB/s** en la RTX 3050. La mitad de una fusión es codificar y escribir los pesos nuevos.
- 🚀 **Sin coste en inferencia:** una superposición cambia los pesos al cargarlos, así que los kernels corren como antes. En modelos
  sintéticos de seis familias, los logits de una superposición igualan bit a bit los del modelo fusionado.

<a id="python-and-rust"></a>

## 🐍 Python y Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

Para un shard de un modelo grande pasa `model=<directorio>`: las modificaciones se comprueban contra todos sus tensores.
Para cambiar LoRAs en un pipeline de difusión en marcha, usa [`amafloat.load_lora`](diffusion.md).

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**Un formato propio** implementa `Format`: lee su archivo y describe el cambio en unas pocas operaciones (sumar un producto de
rango bajo, proyectar, mantener o fijar normas, escalar líneas, sumar, reemplazar, mezclar), o trae una operación propia. Pásalo
con `Registry::default().with(MyFormat)`. El códec y el código de GPU no cambian.

<a id="what-is-refused"></a>

## 🚫 Qué se rechaza

Nada se omite en silencio. AmaFloat se detiene, nombra los tensores y no deja salida parcial cuando:

- una clave del archivo no tiene sitio en el modelo, o puede significar varios tensores;
- una forma, un rango o un campo de configuración no encaja;
- un peso se volvería infinito o NaN;
- el disco no tiene sitio para el resultado.

No admitido: LoHa, LoKr, OFT, VeRA, trainable tokens, LoCon con tensor intermedio, adaptadores inicializados con PiSSA, OLoRA,
CorDA, LoftQ o LoRA-GA (también cambian los pesos base), replicación de capas y archivos pickle (`adapter_model.bin`). Una
superposición no puede cambiar la tabla de embeddings por capa de Gemma 4, que se lee de su archivo fila a fila: fusiona.

> [!IMPORTANT]
> Un adaptador no registra los pesos con los que se entrenó. Se comprueban nombres, formas y configuración, y se muestra el nombre
> del modelo base, pero un LoRA para otro fine-tune de la misma arquitectura también encaja.

<a id="under-the-hood"></a>

## 🔍 Por dentro

- **La fusión** copia tal cual los bytes codificados de los tensores sin cambios, en un archivo que solo recibe su nombre al
  completarse, y luego lee el resultado: los tensores cambiados deben decodificar a lo calculado, los demás deben ser los mismos
  bytes. `--no-verify` omite esto.
- **Memoria:** un tensor se edita en bloques que caben en la VRAM libre (`--vram` fija un límite). Sin compilación CUDA, sin GPU o
  sin VRAM suficiente, la CPU hace el mismo trabajo (`--device cpu`).
- **CPU y CUDA dan los mismos bits.** El orden y la precisión de cada suma son fijos, así que una fusión en una máquina equivale a
  una superposición en otra.
- **CUDA** requiere compilar desde el código: `cargo build --release -p amafloat-cli --features cuda`. Los wheels `amafloat` editan en CPU, `amafloat-torch` en cualquiera.
- `python scripts/verify_mods.py` repite la comparación con PEFT.
