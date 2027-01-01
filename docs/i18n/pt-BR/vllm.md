🌐 [English](../../../docs/vllm.md) · [Русский](../ru/vllm.md) · [简体中文](../zh-CN/vllm.md) · [日本語](../ja/vllm.md) · [한국어](../ko/vllm.md) · [Español](../es/vllm.md) · **Português (Brasil)** · [Français](../fr/vllm.md) · [Deutsch](../de/vllm.md) · [Italiano](../it/vllm.md) · [Türkçe](../tr/vllm.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta é uma tradução. Se divergir do [original em inglês](../../vllm.md), vale o original.

---

# ⚡ Modelos AmaFloat no vLLM

`amafloat-torch` é um plugin do [vLLM](https://github.com/vllm-project/vllm): o vLLM lê modelos `.amaf` como estão. A saída é a
do modelo BF16, bit a bit.

- 🚀 [Começar](#start)
- 🎛️ [Dois modos](#modes)
- 📊 [Como ler os números](#numbers)
- ⚙️ [Como funciona](#how)
- ⚠️ [Limitações](#limitations)

<a id="start"></a>

## 🚀 Começar

```bash
pip install vllm amafloat-torch
vllm serve AmaLS367/Qwen3-0.6B-AmaFloat
```

O vLLM encontra o plugin sozinho; não são necessárias opções. Em Python:

```python
from vllm import LLM

llm = LLM("AmaLS367/Qwen3-0.6B-AmaFloat")
print(llm.generate("The capital of France is")[0].outputs[0].text)
```

<a id="modes"></a>

## 🎛️ Dois modos

| | Padrão | `--quantization amafloat` |
|---|---|---|
| Pesos na VRAM | BF16, decodificados uma vez ao carregar | comprimidos, decodificados antes de cada uso |
| Saída | igual ao BF16 | igual ao BF16 |
| Velocidade | igual ao BF16 | menor; quanto depende da GPU, do modelo e do batch |
| VRAM | igual ao BF16 | as camadas lineares ocupam cerca de 70% |
| Quando usar | quando o modelo cabe | quando o BF16 não cabe |

`--quantization amafloat` também funciona com modelos BF16 / FP16 comuns. `--load-format amafloat` usa os arquivos `.amaf` mesmo
que o modelo tenha ao lado arquivos `.safetensors`, `.bin` ou `.pt`; sem ele, esses são usados.

<a id="numbers"></a>

## 📊 Como ler os números

RTX 3050 Laptop 4 GB, vLLM 0.36.0 com `torch.compile` e CUDA graphs, greedy, 128 tokens novos por requisição, tok/s totais,
uma execução por modo. Qwen3-0.6B:

| | BF16 | `.amaf`, padrão | | `--quantization amafloat` | |
|---|---:|---:|---:|---:|---:|
| Modelo na VRAM, GiB | 1.12 | 1.12 | | **0.90** | −20% |
| 1 requisição | 121.1 | 120.6 | ×1.00 | 50.1 | ×0.41 |
| 4 requisições | 434.1 | 429.5 | ×0.99 | 188.9 | ×0.44 |
| 16 requisições | 1510.2 | 1493.5 | ×0.99 | 706.8 | ×0.47 |
| 32 requisições | 2368.4 | 2342.4 | ×0.99 | 1249.2 | ×0.53 |
| Primeiro token, prompt de 851 tokens, ms | 96.7 | 97.6 | | 112.2 | |

- **Mesma saída:** os tokens e as log-probabilidades de 6 prompts × 64 tokens são idênticos ao BF16 nos dois modos.
- **Velocidade:** por padrão, depois de carregado é o modelo BF16; 1% está dentro da variação entre execuções isoladas. O modo
  comprimido decodifica cada peso uma vez por passo. O custo depende da GPU; essas razões são de uma placa pequena.
- **Memória:** as camadas comprimidas ocupam 70% do BF16. O embedding continua em BF16, e num modelo tão pequeno ele é uma parte
  grande do todo, então o total encolhe menos.

**Quando o BF16 não cabe:** o LFM3-1.7B na mesma placa de 4 GB fica sem memória ao iniciar em BF16. Comprimido ocupa 2.58 GiB e
dá 18.5 / 35.0 / 69.2 tok/s com 1 / 2 / 4 requisições. O vLLM 0.36.0 deixa 1 GiB livre ao dimensionar o cache KV, o que aqui é
demais; as configurações desta execução foram:

```bash
vllm serve ./lfm3-1.7b-amaf --quantization amafloat --enforce-eager --no-enable-extensible-kv-cache \
  --gpu-memory-utilization 0.95 --max-model-len 1024 --max-num-seqs 4 --max-num-batched-tokens 1024
```

<a id="how"></a>

## ⚙️ Como funciona

O plugin usa apenas as funções de registro do vLLM; nada no vLLM é modificado.

- **Padrão:** um carregador de modelos decodifica os arquivos `.amaf` e entrega ao vLLM os tensores originais, então o vLLM os
  funde e distribui como sempre. Daí em diante é o modelo comum.
- **`--quantization amafloat`:** assim que uma camada está completa, ela é comprimida para a GPU, decodificada uma vez e comparada
  com a original. Só uma camada fica sem compressão por vez, então o modelo BF16 nunca precisa caber. Antes de cada uso, a camada é
  decodificada num buffer compartilhado por todas, e o próprio produto de matrizes do vLLM roda sobre ele.

<a id="limitations"></a>

## ⚠️ Limitações

- Testado com vLLM 0.36.0 em uma GPU NVIDIA. Paralelismo de tensores, LoRA, sleep mode e recarga de pesos não foram testados.
- Com `--quantization amafloat`, os embeddings, a cabeça de saída ligada a eles e os especialistas de modelos MoE continuam em
  BF16. Por isso modelos MoE como o Qwen4-35B-A3B quase não economizam; use [`amafloat-serve`](serving.md) para eles.
- Arquivos `.amaf` de modelos já quantizados (FP8, GPTQ, AWQ) devem carregar com o método do próprio vLLM; isso não foi testado.
