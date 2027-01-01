# ⚡ AmaFloat models in vLLM

🌐 **English** · [Русский](i18n/ru/vllm.md) · [简体中文](i18n/zh-CN/vllm.md) · [日本語](i18n/ja/vllm.md) · [한국어](i18n/ko/vllm.md) · [Español](i18n/es/vllm.md) · [Português (Brasil)](i18n/pt-BR/vllm.md) · [Français](i18n/fr/vllm.md) · [Deutsch](i18n/de/vllm.md) · [Italiano](i18n/it/vllm.md) · [Türkçe](i18n/tr/vllm.md)

`amafloat-torch` is a [vLLM](https://github.com/vllm-project/vllm) plugin: vLLM reads `.amaf` models as they are. The output
is that of the BF16 model, bit for bit.

- 🚀 [Start](#start)
- 🎛️ [Two modes](#modes)
- 📊 [Reading the numbers](#numbers)
- ⚙️ [How it works](#how)
- ⚠️ [Limitations](#limitations)

<a id="start"></a>

## 🚀 Start

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM finds the plugin by itself; no flags are needed. In Python:

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ Two modes

| | Default | `--quantization amafloat` |
|---|---|---|
| Weights in VRAM | BF16, decoded once while loading | compressed, decoded before each use |
| Output | same as BF16 | same as BF16 |
| Speed | same as BF16 | lower; how much depends on the GPU, the model and the batch |
| VRAM | same as BF16 | linear layers take about 70% |
| Use it | when the model fits | when BF16 does not fit |

`--quantization amafloat` also works for ordinary BF16 / FP16 models. `--load-format amafloat` takes the `.amaf` files even if
the model has `.safetensors`, `.bin` or `.pt` files beside them; without it those are used.

<a id="numbers"></a>

## 📊 Reading the numbers

RTX 3050 Laptop 4 GB, vLLM 0.36.0 with `torch.compile` and CUDA graphs, greedy, 128 new tokens per request, total tok/s,
one run per mode. Qwen3-0.6B:

| | BF16 | `.amaf`, default | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| Model in VRAM, GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 request | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 requests | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 requests | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 requests | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| First token, 851-token prompt, ms | 96.7 | 97.6 | | 112.2 | |

- **Same output:** tokens and log-probabilities of 6 prompts × 64 tokens are identical to BF16 in both modes.
- **Speed:** by default the model is BF16 once it is loaded; 1% is within what single runs differ by. The compressed mode
  decodes every weight once per step. How much that costs depends on the GPU; these ratios are for one small card.
- **Memory:** the compressed layers take 70% of BF16. The embedding stays BF16, and in a model this small it is a large part of
  the whole, so the total shrinks less.

**When BF16 does not fit:** LFM3-1.7B on the same 4 GB card runs out of memory at start in BF16. Compressed it takes 2.58 GiB and
gives 18.5 / 35.0 / 69.2 tok/s for 1 / 2 / 4 requests. vLLM 0.36.0 keeps 1 GiB free when it sizes the KV cache, which is too much
here; the settings of this run were:

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ How it works

The plugin uses vLLM's registration functions only; nothing in vLLM is patched.

- **Default:** a model loader decodes the `.amaf` files and gives vLLM the original tensors, so vLLM fuses and shards them as
  usual. From there on it is the ordinary model.
- **`--quantization amafloat`:** as soon as a layer is complete it is compressed for the GPU, decoded once and compared with the
  original. Only one layer at a time is uncompressed, so the BF16 model never has to fit. Before each use a layer is decoded
  into one buffer that all layers share, and vLLM's own matrix product runs on it.

<a id="limitations"></a>

## ⚠️ Limitations

- Tested with vLLM 0.36.0 on one NVIDIA GPU. Tensor parallelism, LoRA, sleep mode and weight reloading are untested.
- With `--quantization amafloat`, embeddings, an LM head tied to them, and the experts of MoE models stay BF16. MoE models such
  as Qwen4-35B-A3B therefore save almost nothing; use [`amafloat-serve`](serving.md) for them.
- `.amaf` files of models that are already quantized (FP8, GPTQ, AWQ) are meant to load with vLLM's own method for them; this is
  untested.
