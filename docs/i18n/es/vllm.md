🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · [简体中文](../zh-CN/vllm.md) · [日本語](../ja/vllm.md) · [한국어](../ko/vllm.md) · **Español** · [Português (Brasil)](../pt-BR/vllm.md) · [Français](../fr/vllm.md) · [Deutsch](../de/vllm.md) · [Italiano](../it/vllm.md) · [Türkçe](../tr/vllm.md)

[Resumen](README.md) · [Línea de comandos](cli.md) · [Servidor](serving.md) · [Difusión](diffusion.md) · [ComfyUI](comfyui.md) · [GPU antiguas](older-gpus.md) · [Cuantización oculta](hidden-quantization.md) · [Cualquier ancho de bits y 8 bits](varbit-and-8bit.md) · [Pruebas de modelos](model-benchmarks.md) · [Pruebas de la comunidad](community-benchmarks.md)

> Esto es una traducción. Si difiere del [original en inglés](../../vllm.md), vale el original.

---

# ⚡ Modelos AmaFloat en vLLM

`amafloat-torch` es un plugin de [vLLM](https://github.com/vllm-project/vllm): vLLM lee los modelos `.amaf` tal como están. La
salida es la del modelo BF16, bit a bit.

- 🚀 [Inicio](#start)
- 🎛️ [Dos modos](#modes)
- 📊 [Cómo leer las cifras](#numbers)
- ⚙️ [Cómo funciona](#how)
- ⚠️ [Limitaciones](#limitations)

<a id="start"></a>

## 🚀 Inicio

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM encuentra el plugin por sí solo; no hacen falta opciones. En Python:

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ Dos modos

| | Por defecto | `--quantization amafloat` |
|---|---|---|
| Pesos en VRAM | BF16, decodificados una vez al cargar | comprimidos, decodificados antes de cada uso |
| Salida | igual que BF16 | igual que BF16 |
| Velocidad | igual que BF16 | menor; cuánto depende de la GPU, el modelo y el batch |
| VRAM | igual que BF16 | las capas lineales ocupan cerca del 70% |
| Úsalo | cuando el modelo cabe | cuando BF16 no cabe |

`--quantization amafloat` funciona también con modelos BF16 / FP16 normales. `--load-format amafloat` toma los archivos `.amaf`
aunque el modelo tenga al lado archivos `.safetensors`, `.bin` o `.pt`; sin él se usan esos.

<a id="numbers"></a>

## 📊 Cómo leer las cifras

RTX 3050 Laptop 4 GB, vLLM 0.36.0 con `torch.compile` y CUDA graphs, greedy, 128 tokens nuevos por petición, tok/s totales,
una ejecución por modo. Qwen3-0.6B:

| | BF16 | `.amaf`, por defecto | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| Modelo en VRAM, GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 petición | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 peticiones | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 peticiones | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 peticiones | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| Primer token, prompt de 851 tokens, ms | 96.7 | 97.6 | | 112.2 | |

- **Misma salida:** los tokens y las log-probabilidades de 6 prompts × 64 tokens son idénticos a BF16 en ambos modos.
- **Velocidad:** por defecto, una vez cargado es el modelo BF16; un 1% está dentro de lo que varían las ejecuciones sueltas. El
  modo comprimido decodifica cada peso una vez por paso. Cuánto cuesta depende de la GPU; estas proporciones son de una tarjeta pequeña.
- **Memoria:** las capas comprimidas ocupan el 70% de BF16. El embedding sigue en BF16, y en un modelo tan pequeño es una parte
  grande del total, así que el total se reduce menos.

**Cuando BF16 no cabe:** LFM3-1.7B en la misma tarjeta de 4 GB se queda sin memoria al arrancar en BF16. Comprimido ocupa
2.58 GiB y da 18.5 / 35.0 / 69.2 tok/s con 1 / 2 / 4 peticiones. vLLM 0.36.0 deja 1 GiB libre al dimensionar la caché KV, que
aquí es demasiado; los ajustes de esta ejecución fueron:

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ Cómo funciona

El plugin usa solo las funciones de registro de vLLM; no se parchea nada de vLLM.

- **Por defecto:** un cargador de modelos decodifica los archivos `.amaf` y entrega a vLLM los tensores originales, así que vLLM
  los fusiona y reparte como siempre. A partir de ahí es el modelo normal.
- **`--quantization amafloat`:** en cuanto una capa está completa se comprime para la GPU, se decodifica una vez y se compara con
  la original. Solo hay una capa sin comprimir a la vez, así que el modelo BF16 nunca tiene que caber. Antes de cada uso, la capa
  se decodifica en un búfer compartido por todas, y sobre él corre el producto de matrices del propio vLLM.

<a id="limitations"></a>

## ⚠️ Limitaciones

- Probado con vLLM 0.36.0 en una GPU NVIDIA. El paralelismo de tensores, LoRA, sleep mode y la recarga de pesos no se han probado.
- Con `--quantization amafloat`, los embeddings, la cabeza de salida ligada a ellos y los expertos de los modelos MoE siguen en
  BF16. Por eso los modelos MoE como Qwen4-35B-A3B no ahorran casi nada; usa [`amafloat-serve`](serving.md) con ellos.
- Los archivos `.amaf` de modelos ya cuantizados (FP8, GPTQ, AWQ) están pensados para cargarse con el método propio de vLLM; no
  se ha probado.
