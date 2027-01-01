🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · [简体中文](../zh-CN/vllm.md) · [日本語](../ja/vllm.md) · [한국어](../ko/vllm.md) · [Español](../es/vllm.md) · [Português (Brasil)](../pt-BR/vllm.md) · [Français](../fr/vllm.md) · [Deutsch](../de/vllm.md) · **Italiano** · [Türkçe](../tr/vllm.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa è una traduzione. Se differisce dall'[originale inglese](../../vllm.md), vale l'originale.

---

# ⚡ Modelli AmaFloat in vLLM

`amafloat-torch` è un plugin di [vLLM](https://github.com/vllm-project/vllm): vLLM legge i modelli `.amaf` così come sono.
L'output è quello del modello BF16, bit per bit.

- 🚀 [Avvio](#start)
- 🎛️ [Due modalità](#modes)
- 📊 [Leggere i numeri](#numbers)
- ⚙️ [Come funziona](#how)
- ⚠️ [Limiti](#limitations)

<a id="start"></a>

## 🚀 Avvio

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

vLLM trova il plugin da solo; non servono opzioni. In Python:

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ Due modalità

| | Predefinita | `--quantization amafloat` |
|---|---|---|
| Pesi in VRAM | BF16, decodificati una volta al caricamento | compressi, decodificati prima di ogni uso |
| Output | come BF16 | come BF16 |
| Velocità | come BF16 | inferiore; di quanto dipende da GPU, modello e batch |
| VRAM | come BF16 | i layer lineari occupano circa il 70% |
| Quando usarla | quando il modello ci sta | quando BF16 non ci sta |

`--quantization amafloat` funziona anche con i normali modelli BF16 / FP16. `--load-format amafloat` prende i file `.amaf` anche
se accanto ci sono file `.safetensors`, `.bin` o `.pt`; senza, si usano quelli.

<a id="numbers"></a>

## 📊 Leggere i numeri

RTX 3050 Laptop 4 GB, vLLM 0.36.0 con `torch.compile` e CUDA graphs, greedy, 128 nuovi token per richiesta, tok/s totali,
un'esecuzione per modalità. Qwen3-0.6B:

| | BF16 | `.amaf`, predefinita | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| Modello in VRAM, GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 richiesta | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 richieste | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 richieste | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 richieste | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| Primo token, prompt di 851 token, ms | 96.7 | 97.6 | | 112.2 | |

- **Stesso output:** token e log-probabilità di 6 prompt × 64 token sono identici a BF16 in entrambe le modalità.
- **Velocità:** di base, una volta caricato è il modello BF16; l'1% rientra nella variabilità delle singole esecuzioni. La
  modalità compressa decodifica ogni peso una volta per passo. Il costo dipende dalla GPU; questi rapporti valgono per una piccola scheda.
- **Memoria:** i layer compressi occupano il 70% di BF16. L'embedding resta BF16, e in un modello così piccolo è una parte grande
  del totale, quindi il totale si riduce meno.

**Quando BF16 non ci sta:** LFM3-1.7B sulla stessa scheda da 4 GB in BF16 esaurisce la memoria all'avvio. Compresso occupa
2.58 GiB e dà 18.5 / 35.0 / 69.2 tok/s con 1 / 2 / 4 richieste. vLLM 0.36.0 lascia libero 1 GiB quando dimensiona la cache KV,
che qui è troppo; le impostazioni di questa esecuzione erano:

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ Come funziona

Il plugin usa solo le funzioni di registrazione di vLLM; in vLLM non viene patchato nulla.

- **Predefinita:** un model loader decodifica i file `.amaf` e passa a vLLM i tensori originali, così vLLM li fonde e li
  distribuisce come sempre. Da lì in poi è il modello normale.
- **`--quantization amafloat`:** appena un layer è completo viene compresso per la GPU, decodificato una volta e confrontato con
  l'originale. È non compresso un solo layer alla volta, quindi il modello BF16 non deve mai starci. Prima di ogni uso un layer è
  decodificato in un buffer condiviso da tutti, e su di esso gira il prodotto di matrici di vLLM.

<a id="limitations"></a>

## ⚠️ Limiti

- Testato con vLLM 0.36.0 su una GPU NVIDIA. Parallelismo dei tensori, LoRA, sleep mode e ricarica dei pesi non sono testati.
- Con `--quantization amafloat`, gli embedding, la testa di output legata a essi e gli esperti dei modelli MoE restano in BF16.
  I modelli MoE come Qwen4-35B-A3B quindi non risparmiano quasi nulla; per loro usa [`amafloat-serve`](serving.md).
- I file `.amaf` di modelli già quantizzati (FP8, GPTQ, AWQ) dovrebbero caricarsi con il metodo proprio di vLLM; non è testato.
