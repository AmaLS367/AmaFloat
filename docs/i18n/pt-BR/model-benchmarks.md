🌐 [English](../../../docs/model-benchmarks.md) · [Русский](../ru/model-benchmarks.md) · [简体中文](../zh-CN/model-benchmarks.md) · [日本語](../ja/model-benchmarks.md) · [한국어](../ko/model-benchmarks.md) · [Español](../es/model-benchmarks.md) · **Português (Brasil)** · [Français](../fr/model-benchmarks.md) · [Deutsch](../de/model-benchmarks.md) · [Italiano](../it/model-benchmarks.md) · [Türkçe](../tr/model-benchmarks.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · **Benchmarks de modelos** · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../model-benchmarks.md), vale o original.

---

# 📊 Benchmarks de modelos

O megakernel independente (`amafloat-run`) roda todos os modelos abaixo de três maneiras, a partir dos mesmos pesos. São resultados medidos para estes modelos e GPUs, não uma promessa geral de aceleração.

[RTX 3050](#rtx-3050) · [Especulativa e MTP](#speculative-decoding) · [Gemma 4 em 4 GB](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [Tamanho em disco](#size-on-disk) · [Qualidade](#quality) · [Metodologia](#methodology) · [Reproduzir](#reproduce)

## ⚙️ Três maneiras de rodar os mesmos pesos

| Variante | Comando | Em disco | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | checkpoint original | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16, decodificado no carregamento |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | Codificado com Huffman, decodificado dentro dos GEMVs |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-3050-benchmarks-dark.svg">
  <img src="../../assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050: VRAM total e velocidade de decodificação, BF16 vs AmaFloat --hz, para SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B e Gemma-4-E2B-it" width="900">
</picture>

| Modelo | Variante | Carregamento | VRAM (total) | Pesos GEMV | Decodificação, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | idênticos |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | idênticos |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | idênticos |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | idênticos |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | idênticos |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | idênticos |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | idênticos |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | idênticos |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | idênticos |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | idênticos |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | não cabe | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | não cabe | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [veja Qualidade](#quality) |

Os *pesos GEMV* são as matrizes que o megakernel lê a cada token (camadas, mais o embedding / `lm_head`). A *VRAM (total)* soma o cache KV (4096 tokens em modelos tipo Llama), as ativações e o contexto CUDA. A decodificação é a média de 3 rodadas, com mín.–máx. entre parênteses.

**Como ler os números**

- 💾 **`.amaf` → BF16 economiza só disco**, cerca de 33 %. Depois de carregar, a execução é igual à dos safetensors: mesma VRAM, mesma velocidade. O carregamento é 0.2–0.7 s mais lento que o de um arquivo safetensors em cache: os pesos são decodificados a 1–4 GB/s na CPU.
- ⚡ **`.amaf` → `--hz` também economiza VRAM**: 192–1056 MiB, os pesos GEMV encolhem 26–32 %. A decodificação fica mais rápida porque cada token lê menos bytes, e o ganho cresce com o tamanho do modelo: +3 % no SmolLM2-360M, +14 % no Qwen2.5-0.5B, +16 % no Qwen3-0.6B, +19 % no Qwen3.5-0.8B, **+23 % no LFM3-1.7B**. O carregamento é 0.5–1.5 s mais lento: as matrizes são recodificadas para o layout GEMV.
- 🐢 **O SmolLM2-360M é o que menos ganha**: seus GEMVs são curtos, então os custos fixos (barreiras, atenção, normas) dominam o passo.
- 🆕 **Medido no motor atual** (2026-12-18, `fad432e`): layout HZ2 padrão (fluxos emparelhados para a frente e para trás, alturas por par, dicas de prefetch `L2::128B`) e as melhorias de kernel desde a primeira execução da suíte. Contra aquela execução (HZ v1), o `--hz` é 3–7 % mais rápido em todos os modelos (Qwen3.5-0.8B `117.7 → 121.3`, LFM3-1.7B `56.4 → 58.2`, Qwen2.5-0.5B `163.2 → 174.3 tok/s`), o BF16 mudou 0–2 %, os pesos GEMV do `--hz` são ~2 % menores e o Gemma-4-E2B-it carrega em 7.5 s em vez de 11 s.

<a id="speculative-decoding"></a>

### ⚡ Decodificação especulativa (`--spec` / `--mtp`) na RTX 3050

O megakernel CUDA aceita a verificação de T tokens (`SPEC_T = 4`, BF16, `--hz`, `--kvz` e split-K) com **saída gulosa idêntica byte a byte** à decodificação comum: o `--spec` rascunha por busca no prompt a partir do contexto em todos os modelos compatíveis, menos o Dory 2.0, e o `--mtp` (Qwen3.5 e SenseNova-Loop, implica `--spec`, não com `--kvz`) rascunha com a cabeça `mtp.*` embutida no modelo.

| Modelo e modo | Carga de trabalho | Comum | Especulativa | Ganho |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Edição de código | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | Lista repetida | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | Edição de código / Lista repetida | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Edição de código | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | Edição de código | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | História / Resumo / Código / Edição de código | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | História / Resumo / Código / Edição de código | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | até ×1.90 |

Gulosa, `--chat`, até 400 tokens, média de 3 rodadas comuns / especulativas intercaladas; a saída é idêntica byte a byte em todas as rodadas. Com `--hz` o passo de verificação é limitado pela ALU, então os rascunhos compensam menos em prosa. O modelo de rascunho DFlash 2 (`--dflash`) é medido na T4: [Nanbeige4.3-3B com DFlash 2](#nanbeige-dflash2).

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 Gemma 4 E2B em 4 GB

"E2B" conta os parâmetros *efetivos*, cerca de 2 B por token. O decodificador de texto contém cerca de 4.7 B:

| Parte | Parâmetros | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 camadas do decodificador | ~1.9 B | 3590 MiB | |
| Embedding (262144 × 1536, `lm_head` compartilhado) | ~0.4 B | 768 MiB | |
| Projeção de entrada por camada | ~14 M | 26 MiB | |
| **Pesos GEMV lidos a cada token (VRAM)** | | **4384 MiB** | **2925 MiB** |
| Tabela de embedding por camada (uma linha por token) | ~2.35 B | 4.7 GB, RAM fixada do host | igual |
| **VRAM total** | | **não cabe em 4 GB** | **3144 MiB** (≈ 600 MiB livres) |

A tabela de embedding por camada é lida via PCIe, uma linha de 17.5 KB por token, então fica na RAM do host nos dois casos. Mesmo sem ela, o BF16 passa da placa de 4 GB antes de qualquer cache KV ou ativação. Com `--hz` os mesmos pesos cabem com folga e decodificam a **42.5 tok/s**.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB: modelos de 7–9B que só cabem com o AmaFloat

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/t4-benchmarks-dark.svg">
  <img src="../../assets/t4-benchmarks-light.svg" alt="Tesla T4: VRAM total e velocidade de decodificação com AmaFloat --hz para Qwen2.5-7B, Qwen3-8B e Qwen3.5-9B; o BF16 fica sem memória" width="900">
</picture>

| Modelo | Pesos GEMV BF16 | BF16 | Pesos GEMV `--hz` | VRAM `--hz` (total) | Decodificação `--hz`, tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **não cabe** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **não cabe** (memória insuficiente) | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **não cabe** (memória insuficiente) | 11681 MiB | **12104 MiB** | **15.2** (uma execução) | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **não cabe** | 11549 MiB | **12754 MiB** | **8.3** (uma execução) | — |

Os tamanhos GEMV BF16 marcados com ~ são calculados a partir dos formatos: a execução BF16 para antes de imprimi-los.

³ O [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) roda duas vezes 24 de suas 32 camadas, então um token exige 56 passagens de camada, e sua VRAM inclui um cache KV por passagem (448 MiB). 250 tokens; medido no build imediatamente anterior à mudança na divisão do `--kvz` do [registro de mudanças](../../../CHANGELOG.md). Com `--mtp` (13556 MiB) o texto é o mesmo. Contra o código `transformers` do próprio modelo (BF16), o motor escolhe o mesmo token guloso em 64 de 64 passos. O `--kvz` ocupa 347 MiB em vez de 448 MiB, com logits idênticos bit a bit em 100 tokens.

- ⏱️ **O carregamento leva 130–150 s** na VM da T4: os pesos são recodificados para o layout GEMV em 2 núcleos de CPU. A RAM do host tem pico de 7–8 GB: os tensores são lidos direto do `.safetensors` mapeado, ou decodificados um a um do `.amaf`, então um modelo maior que a RAM ainda carrega.
- 🐢 **Onde o BF16 cabe, o `--hz` é cerca de 10 % mais lento em uma T4** (Qwen3-0.6B: 171 → 153 tok/s; Qwen3.5-0.8B: 144 → 132). A T4 tem pouca computação por byte de banda, então o limite passa a ser decodificar o fluxo Huffman, não ler a memória. Na RTX 3050 os mesmos kernels são 3–23 % mais rápidos que o BF16. Em uma T4 o ganho é de memória: modelos de 7–9B que de outra forma não cabem.

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B: camadas em loop

O [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) roda suas 22 camadas Llama **duas vezes por token** (`num_loops: 2`): os mesmos pesos, um cache KV por passagem e a norma final aplicada ao resíduo entre as passagens. Cada token percorre as camadas duas vezes, então lê por token mais ou menos o mesmo que um modelo de 6–7B.

| Variante | Carregamento | VRAM (total) | Pesos GEMV | Decodificação, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | idênticos |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | idênticos |

- 💾 **O `--hz` economiza 2.2 GB de VRAM** (pesos GEMV −31 %). A decodificação é 20 % mais lenta na T4: cada peso é decodificado duas vezes por token, e a T4 é limitada pela computação no fluxo Huffman (veja acima). Em GPUs com mais computação por byte, os mesmos kernels superam o BF16 em outros modelos (RTX 3050: +3–23 %); este modelo de 3B não cabe em 4 GB nem com `--hz` (6.7 GB), então foi medido só na T4.
- 🧾 **`transformers` na mesma T4** (BF16, atenção eager): os mesmos 5 próximos tokens mais prováveis para o prompt padrão (o 4º e o 5º trocados), logits a menos de 0.83 (média 0.19) com logit máximo de 26.9, perplexidade 21.5536 vs 21.5205 nos mesmos 1023 tokens (NLL −0.05 %), após 44 passagens de camada com outra ordem de soma. Em um Nanbeige aleatório pequeno (3 camadas × 2 loops), o megakernel fica tão perto do modelo `fp32` quanto o próprio BF16 do `transformers` (NLL 12.8998 vs fp32 12.8995, BF16 12.9024), na decodificação, no prefill em lote, com `--hz` e com `--kvz`.
- 🧩 As variantes FP8 / INT8 / INT4 / GGUF já estão quantizadas: o AmaFloat comprime só BF16.

<a id="nanbeige-dflash2"></a>

#### ⚡ Decodificação especulativa com o modelo de rascunho DFlash 2 (T4)

O [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) é um gerador de rascunhos por difusão em blocos de 5 camadas (1.745 GB → **1.173 GB** como `.amaf`, 67.2 %). Com `--dflash` ele lê os estados ocultos do alvo no megakernel e rascunha um bloco de 7 tokens; a verificação de 4 tokens confere os 3 primeiros. `--spec` (busca no prompt) e `--dflash` são modos separados, cada um comparado com a decodificação comum do mesmo alvo:

| Alvo | Carga de trabalho | Comum | `--spec` (busca no prompt) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | Chat (cores do céu) | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | Código (parser ISO 8601) | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | Matemática (dois trens) | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | Chat | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | Código | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | Matemática | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **Como ler os números.** "tok/verify" são os tokens que um passo de verificação produz (os rascunhos aceitos mais o próximo token do próprio alvo, no máximo 4). Um ciclo DFlash na T4 custa cerca de **18 ms de rascunho + 68 ms de verificação** (BF16; 82–87 ms com `--hz`) contra um passo comum de 53 ms, então compensa a partir de cerca de 1.6 token por verificação. A busca no prompt rascunha de graça e empata em cerca de 1.3, valor que só ultrapassa em código e matemática. A saída é **idêntica byte a byte** à decodificação comum nas 6 execuções (e em mais 6 de um build anterior), e os rascunhos coincidem com o gerador de referência em PyTorch da z-lab em 95 % das posições.

- 📏 Gulosa, `--chat`, 400 tokens, `--ctx 2048`, clock gráfico travado em 1590 MHz, uma execução por célula (comum e `--spec` coincidem com uma série anterior de 2 rodadas dentro de 1 %). VRAM: 8.4 GB comum, 12.1 GB com o modelo de rascunho (BF16). Desde então o modelo de rascunho não copia mais o embedding e o `lm_head`: 10.6 GB com BF16, 7.9 GB com `--hz`.
- 🔩 **Duas correções para a T4 tornaram isso possível:** a verificação de 4 tokens da projeção down do MLP (4 × 10752 entradas BF16, 86 KB) passava dos 64 KB de memória compartilhada da T4, então os tokens que não cabem são preparados na memória global (os builds de verificação `_xg`, mesma ordem de soma); e os GEMMs BF16 do cuBLAS em `sm_75` (sem tensor cores BF16) rodavam a 30–55 GB/s, então os GEMMs de 8 linhas do modelo de rascunho usam um kernel GEMV próprio (um rascunho 78 ms → 18 ms).
- 🧪 **Uma verificação de 8 tokens** (todos os 7 rascunhos) produz mais tokens por verificação (2.44 / 3.84 / 4.16), mas leva 108–111 ms na T4, então é mais lenta nos três prompts (18.8 / 29.7 / 32.4 tok/s): a verificação de 4 tokens fica.

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini e Phi-3.5-mini

Os dois são decodificadores Phi-3 de 3.8 B (`model_type` `phi3`, `qkv_proj` / `gate_up_proj` fundidas, `longrope`). O [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) tem atenção de consultas agrupadas, RoPE em 96 das 128 dimensões de cada cabeça e um vocabulário de 200k com embedding compartilhado. O [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) tem 32 cabeças KV de 96 dimensões, então seu cache KV ocupa 1.5 GB com contexto 4096.

| Modelo | Variante | Carregamento | VRAM (total) | Pesos GEMV | Decodificação, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | idênticos |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | idênticos |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3 (uma execução) | | | mesmo argmax ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | idênticos |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | idênticos |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0 (uma execução) | | | idênticos |

¹ Medido antes da 0.3.0, quando o `--kvz` dividia as chaves de atenção de outro jeito (logits a menos de 0.25). Desde a 0.3.0 os dois usam a mesma divisão e os logits são idênticos bit a bit ([registro de mudanças](../../../CHANGELOG.md)).

- 💾 **O `--hz` economiza 2.1 GB de VRAM** nos dois (pesos GEMV −31 %); o `--kvz` reduz o cache KV com contexto 4096 `512 → 406 MiB` (Phi-4-mini) e `1536 → 1222 MiB` (Phi-3.5-mini). A decodificação é 13–14 % mais lenta na T4, como nos outros modelos ali: o limite é o fluxo Huffman, não a memória. Nenhum cabe em 4 GB nem com `--hz`, então os dois foram medidos só na T4.
- 🧾 **`transformers` 5.27.1 na mesma T4** (BF16, atenção eager): o mesmo próximo token (` Paris`) para o prompt padrão, logits a menos de 0.375 / 0.25 (média 0.045 / 0.058), perplexidade `6.5616` vs `6.5479` (Phi-4-mini, NLL −0.11 %) e `4.4608` vs `4.4566` (Phi-3.5-mini, NLL −0.06 %) nos mesmos 1023 tokens. O motor usa os fatores longrope curtos até `--ctx 4096` (o padrão), como o `transformers` faz com sequências assim; um `--ctx` maior usa os fatores longos para todo o contexto.
- 📥 Prontos para baixar: [AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat), [AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat).

<a id="kvz-t4"></a>

### 🗜️ Cache KV sem perdas (`--kvz`) na T4

Cache BF16 vs `--kvz`, `--ctx 8192`, um prompt de WikiText-2 de 3255 tokens (prefill em lote) e depois 256 tokens de decodificação. Clock do SM travado em 1590 MHz (`nvidia-smi -lgc 1590`); sem a trava, a mesma execução variava até 35 % entre rodadas. Decodificação: executável `95f6fc7`; perplexidade medida de novo no `wiki.test.raw` com `cf90abe`.

| Modelo | Cache KV com `--ctx 8192` | Decodificação com ~3.3k de contexto, ms/token | PPL cache BF16 → `--kvz` | Reserva de transbordo |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **Quanto maior o modelo, menos o `--kvz` custa**: a atenção é uma parte menor do passo, então decodificar as linhas do cache some entre as leituras de pesos (+0.4–1.6 % em 7–9B, +15.6 % no Qwen3-0.6B).
- 📦 **A reserva de transbordo fica quase vazia** nos cinco modelos (no máximo 0.67 MiB, < 0.1 % do cache): suas linhas K/V cabem no formato de passo fixo. Llama 3.2 e Qwen2.5-7B (7 cabeças q por cabeça KV, então uma cabeça de cada grupo roda sem par) são famílias novas para o KVZ.
- 🎯 **Perplexidade dentro de 0.2 %**: o cache em si é exato bit a bit; a diferença era a ordem de soma da atenção de decodificação dividida. Desde a 0.3.0 o `--kvz` usa a mesma divisão do cache comum, então os logits são idênticos bit a bit (veja o [README](README.md#kvz)).

Decodificação: mediana de 4 rodadas, BF16 e `--kvz` intercalados. Perplexidade: teste do WikiText-2, os primeiros 1024 tokens em prefill e os 1024 seguintes pontuados (`--ppl-tokens 2048 --ppl-prefill 1024`), portanto não comparável com a coluna PPL acima.

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B: especialistas roteados na RAM do host

Qwen4 MoE: 40 camadas (Gated DeltaNet + atenção esparsa QSA), 4 fluxos de hiperconexão, 256 especialistas (top 8) + um especialista compartilhado, embeddings de n-gramas. 114 GB em BF16, dos quais 64 GB são especialistas roteados. O megakernel mantém na VRAM tudo menos os especialistas e aloca estes camada a camada: na VRAM enquanto durar o `--expert-vram` (MiB), o resto em RAM do host travada em páginas que a GPU lê via PCIe, só os 8 especialistas escolhidos por camada e token. As tabelas de n-gramas (~40 GB) não são carregadas: as 16 linhas de que um token precisa são lidas do checkpoint mapeado; de um `.amaf` só são decodificados os blocos codificados que contêm essas linhas.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B em uma L40S: RAM do host usada pelos especialistas roteados e velocidade de decodificação para as alocações de especialistas em BF16 e --hz" width="900">
</picture>

**"Orçamento de RTX 5090"** emula a placa de 32 GB: `--expert-vram 24000` dá 24000 MiB aos especialistas, e o resto do modelo, o cache e o contexto CUDA levam o total a ~28 GB.

| Variante | Especialistas: VRAM + RAM do host | VRAM (nosso processo) | RAM do host (nosso processo) | Carregamento | Decodificação, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, orçamento 5090 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16, orçamento 5090 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | idênticos |
| safetensors → `--hz`, orçamento 5090 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | idênticos |
| `.amaf` → `--hz`, orçamento 5090 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | idênticos |
| `.amaf` → `--hz`, VRAM cheia (85 % dos especialistas) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | idênticos |
| `.amaf` → `--hz`, todos os especialistas na RAM do host | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | idênticos |

- 🗜️ **Os especialistas comprimem para 73 %**: 44920 MiB em vez de 61440 MiB. Com o mesmo orçamento de VRAM, são 17 GB a menos de RAM do host (em uma máquina de 64 GB: cache KV para ~800k tokens a mais, a ~20 KB por token, já que a QSA lê só os ~2k tokens escolhidos por passo) e decodificação 45 % mais rápida, pois menos bytes atravessam o PCIe.
- 🔌 **O limite são as leituras via PCIe.** Os GEMVs de especialistas na RAM do host tomam a maior parte do passo; as leituras sem cópia chegam a cerca de 10 GB/s dos 25 do PCIe 4.0 (`AMAF_Q4_PROFILE=1` imprime o tempo por operação). Com 85 % dos especialistas na VRAM, o mesmo modelo decodifica a 42.6 tok/s.
- 📄 **`.amaf` → `--hz` roda tão rápido quanto safetensors → `--hz`**: ler as linhas de n-gramas do arquivo codificado não tem custo mensurável. `.amaf` → BF16 carrega 13 s mais devagar (decodifica no carregamento).
- 💬 **O chat** (`--chat`, raciocínio desligado) responde com coerência; p. ex., "Explain in two sentences why the sky is blue." recebe a explicação do espalhamento de Rayleigh em duas frases.

### ⚡ Cache de especialistas: `--expert-cache`

Com `--expert-cache`, a VRAM de especialistas vira um cache dos usados mais recentemente. Depois de cada token, o host lê com que frequência cada especialista foi escolhido (contagens com decaimento) e copia para a VRAM por DMA (~2.5x mais rápido que as leituras sem cópia) até 32 especialistas quentes em um fluxo paralelo, no lugar dos mais frios. As cópias acontecem durante o próximo token e são usadas a partir do seguinte. Uma conversa continua escolhendo os mesmos poucos especialistas, então o cache logo contém a maioria deles.

**No CUDA cada especialista é guardado uma única vez**, na VRAM ou na RAM do host: o que entra na VRAM troca de lugar com o que sai. Antes, a RAM do host tinha uma cópia de todos (ainda é assim no Vulkan e no Metal, e no CUDA com `AMAF_EC_COPIES=1`).

L40S, `.amaf` → `--hz`, um só executável e um só contêiner, o prompt de chat abaixo, 400 tokens:

| VRAM de especialistas | RAM do host, cópia única | RAM do host, cópias de todos | Decodificação, cópia única | Decodificação, cópias de todos |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB, prompt de 2337 tokens | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 **Metade da RAM do host com um orçamento de 24 GB**, por 0–3 % da velocidade de decodificação. Com 10500 MiB, os logits de todos os 400 tokens são idênticos bit a bit. O prompt de 2337 tokens leva 3.0 s em vez de 2.8 s. Uma primeira execução, com o cache de disco frio para as linhas de n-gramas, decodificou a 48.1 tok/s e ficou de fora.
- ↔️ Os especialistas removidos atravessam o PCIe no sentido contrário enquanto os novos entram. 64 posições livres de cada lado (~1 % dos especialistas) guardam as cópias em trânsito.

As medições abaixo são da versão que mantinha cópias de todos os especialistas.

L40S, orçamento 5090 (`--expert-vram 24000`), `.amaf` → `--hz`, `--chat` com *"Write a detailed technical explanation of how a CPU cache hierarchy works, with code examples in C."*, 400 tokens, 2 rodadas, variantes intercaladas:

| Alocação | Especialistas: VRAM + RAM do host | RAM do host (nosso processo) | Seleções atendidas pela VRAM | Decodificação, tok/s | vs estática | Texto |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| Estática: camadas inteiras na VRAM | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998 (cache) + 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | idênticos |

O cache também aprende com o prompt: a cada 16 tokens de prompt (`AMAF_EC_PREFILL`) ele lê as contagens e copia especialistas, então a resposta começa com o cache quente e o próprio prompt roda mais rápido (o Qwen4 processa o prompt token a token). Mesma configuração, um prompt de 2146 tokens (os primeiros 6000 caracteres do README deste projeto e depois *"Summarize the document above in detail, section by section."*), 400 tokens, 2 rodadas:

| Alocação | Prompt, s | Prompt, tok/s | Decodificação, tok/s | Seleções atendidas pela VRAM | Texto |
| :--- | ---: | ---: | :--- | ---: | :--- |
| Estática: camadas inteiras na VRAM | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`, sem aprender com o prompt | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | idênticos |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | idênticos |

- 🎯 **O cache aquece em ~100 tokens.** Reproduzindo o trace de roteamento: ~80 % de acertos nos primeiros 100 tokens, ~95 % depois disso. 5701 especialistas copiados ao longo dos 400 tokens (~14 por token, ~60 MiB).
- 💾 **O preço era a RAM do host**: 44920 MiB, 23.6 GB a mais que com a alocação estática. No CUDA agora são 22217 MiB, mais ou menos o mesmo que a alocação estática (tabela acima).
- ✅ **Mesma saída**: a alocação só muda de onde os bytes são lidos. O texto de 400 tokens é idêntico ao da execução estática.
- 🎛️ Ajustes (variáveis de ambiente): `AMAF_EC_SWAPS`, cópias por token (32); `AMAF_EC_DECAY`, decaimento das contagens por token (0.95); `AMAF_EC_MARGIN`, quanto mais quente um especialista novo precisa ser do que o removido (0.5). `AMAF_EC_COPIES=1` mantém uma cópia de cada especialista na RAM do host. `AMAF_Q4_ROUTES=file` grava o roteamento de cada passo.


📥 Pronto para baixar: [AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B: precisão total em 48 GB

Muse Glimmer 1.5 (`muse_glimmer`, decodificador de texto): denso, 52 camadas com hidden 6656, 39 camadas RoPE de janela deslizante (2048) e 13 camadas NoPE globais, GQA 32 / 2 com uma porta sigmoide por canal na saída da atenção, normas q / k sem pesos (q multiplicada por 3.87), normas sanduíche `(1 + w)`, uma norma sem pesos nos embeddings, logits multiplicados por 0.196 sob um softcap de 20. 59.6 GB em BF16, dos quais 53126 MiB estão nas matrizes do decodificador de texto: com o cache KV e o contexto CUDA, o BF16 precisa de uma placa de 80 GB. Com `--hz` as matrizes ocupam 36343 MiB e o modelo roda em uma de 48 GB. Os números abaixo são do CUDA; `--backend vulkan` / `metal` rodam o mesmo modelo (conferido em modelos Muse Glimmer aleatórios pequenos contra CUDA e `transformers`; o próprio 30B ainda não rodou em uma GPU Vulkan nem em um Mac).

NVIDIA A100-SXM4 80 GB e L40S 48 GB (Modal), driver 620.70, CUDA 12.8; decodificação: lote 1, gulosa, prompt padrão, 400 tokens, 3 rodadas, variantes intercaladas.

| GPU | Variante | VRAM (em uso) | Carregamento | Decodificação, tok/s | vs BF16 | PPL | Logits vs BF16 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | idênticos |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | idênticos |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | idênticos |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53 (1 rodada) | −12.7 % | — | idênticos |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16 não cabe | 4.8882 | |

- 💾 **16064 MiB a menos de VRAM** com os mesmos logits: o passo de uma GPU de 80 GB para uma de 48 GB (L40S, RTX 6000 Ada, A6000) para o modelo não quantizado.
- 🧮 **Na A100 o `--hz` é 4 % mais lento.** Sua HBM de 2 TB/s lê os 53 GB de pesos BF16 tão rápido que a decodificação Huffman custa mais que os bytes que economiza (25.8 tok/s são 70 % do teto da A100 para 53 GB por token). Em memória mais lenta a balança pende para o outro lado, como nos modelos menores acima.
- 🔁 **PPL 4.8861 na A100, 4.8882 na L40S**: em uma mesma GPU, BF16 e `--hz` somam na mesma ordem; entre GPUs diferentes muda a divisão do trabalho entre os SMs.
- 🗜️ `--kvz`: cache KV 208.0 → 175.5 MiB com o contexto padrão de 4096 (0.84×), logits idênticos, nenhuma linha transbordada.
- ✅ Conferido contra o `transformers` 5.28.0.dev0 (BF16, A100) no checkpoint real: perplexidade 4.8935 vs 4.8861 nos mesmos 1023 tokens (0.1 % de NLL), os mesmos 4 próximos tokens mais prováveis do prompt padrão, logits da última posição a menos de 0.020 em média (máx. 0.19). Em modelos Muse Glimmer aleatórios pequenos (`scripts/make_tiny_muse.py`, hidden 512 e 6656), o megakernel fica tão perto do modelo `f32` do `transformers` quanto o próprio BF16 do `transformers`.
- 💬 O `--chat` renderiza o template do próprio modelo (o mesmo texto do `apply_chat_template` do `transformers`); no esforço de raciocínio padrão (`xhigh`), o modelo raciocina em privado antes de responder.
- Os fragmentos `.amaf` contêm o checkpoint inteiro, inclusive o codificador de percepção; o megakernel carrega só o decodificador de texto.

📥 Pronto para baixar: [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B: quatro loops em uma T4

NVIDIA Nemotron-Labs-Dory2.0-4B (`dory2`): 52 camadas de bloco único com hidden 3072, das quais as 24 do meio rodam até quatro vezes por token com pesos compartilhados. Com 4 loops são 124 passagens de bloco: 56 de Gated DeltaProduct, 53 de MLP ReLU² e 15 de atenção. Cada passagem tem seu próprio estado recorrente ou cache KV e sua própria modulação.

Tesla T4 16 GB (Colab gratuito), driver 580.82, clocks fixados em 1590 MHz; lote 1, gulosa, um prompt de chat, 177 tokens (o modelo para sozinho), 5 execuções por variante, intercaladas, a partir do `.safetensors` original.

| Variante | VRAM (em uso) | Matrizes | Carregamento | Decodificação, tok/s (mediana, faixa) | vs BF16 | Logits vs BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | idênticos |

| Loops (`AMAF_LOOPS`, `--hz`, uma execução) | 1 | 2 | 3 | 4 (padrão) |
| :--- | ---: | ---: | ---: | ---: |
| Decodificação, tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 Como ler os números

- 💾 **O `--hz` economiza 2176 MiB, não tempo.** Na T4 ele é 23 % mais lento que o BF16, então use-o quando faltar memória: uma placa menor, ou outro modelo na mesma GPU. O BF16 cabe como está em uma placa de 16 GB.
- 🔁 **Menos loops são mais rápidos.** O modelo é treinado para 1 a 4 loops, e a NVIDIA recomenda dois como ponto de partida: `AMAF_LOOPS=2`. O [cartão do modelo](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) compara a qualidade; nós medimos só a velocidade.
- 📥 **Prefill em lote:** um prompt de 1956 tokens leva 16.1 s com `--hz` (15.8 s em BF16) em vez de 172 s token a token, ×10.7.
- ✅ **Conferido contra o llama.cpp** (o pull request aberto do Dory, GGUF BF16, CPU) no 4B com 4 loops: o mesmo próximo token em 39 de 41 posições, KL média 8.8e-4. O motor mantém as ativações em BF16 e o llama.cpp arredonda outros valores, então os últimos dígitos diferem.
- 🧱 Só CUDA em uma GPU. Ainda não: `--kvz`, decodificação especulativa, `--offload`, Vulkan, Metal.

📥 Pronto para baixar: [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).

<a id="size-on-disk"></a>

## 📦 Tamanho em disco

`amafloat compress` e depois `amafloat verify`: todo arquivo é decodificado de volta ao `.safetensors` original, byte a byte.

| Modelo | `.safetensors` | `.amaf` | Proporção | Decodificação do `verify` |
| :--- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 723.7 MB | 486.9 MB | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 988.1 MB | 664.6 MB | 67.3 % | 0.76 s |
| Qwen3-0.6B | 1503.3 MB | 1015.0 MB | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 1746.9 MB | 1177.3 MB | 67.4 % | 0.81 s |
| LFM3-1.7B | 3457.6 MB | 2324.7 MB | 67.2 % | 1.70 s |
| Gemma-4-E2B-it ³ | 10246.6 MB | 6869.1 MB | 67.0 % | 12.19 s |
| Qwen2.5-7B-Instruct | 15.231 GB | 10.257 GB | 67.3 % | |
| Qwen3-8B | 16.382 GB | 11.088 GB | 67.7 % | |
| Qwen3.5-9B | 19.306 GB | 12.938 GB | 67.0 % | |
| SenseNova-Loop-9B (12 arquivos) | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B (2 fragmentos) | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B (2 fragmentos) | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct (2 fragmentos) | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct (2 fragmentos) | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B (33 fragmentos) | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B (12 fragmentos) | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ Na VM T4 do Colab (2 núcleos de CPU); ² no Modal (16 vCPU); os outros tempos são do notebook.

³ Antes de a [quantização oculta](hidden-quantization.md) ser detectada: suas torres de áudio e visão são quantizadas, e o `compress` agora grava 6.494 GB (63.4 %).

O arquivo do Gemma 4 inclui as torres de visão e áudio, e os fragmentos do Muse Glimmer, o codificador de percepção; o megakernel carrega deles só o decodificador de texto.

<a id="quality"></a>

## 🔍 Qualidade

- ✅ **RTX 3050, todos os modelos que cabem em BF16** (SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B): com `--hz` e com `.amaf` → BF16, os logits da última posição coincidem bit a bit com os da execução BF16, e a perplexidade do `--hz` é igual à do BF16.
- ✅ **Qwen4-35B-A3B**: todas as variantes dão os logits do BF16 bit a bit e a mesma perplexidade. A implementação de referência na CPU (`qwen4.rs`, conferida contra o `transformers` em um Qwen4 aleatório pequeno: média de
  |diff| dos logits 0.005 vs fp32, igual à do próprio BF16 do `transformers`) difere do megakernel
  em 0.11 em média (máx. 0.73) após 40 camadas com outra ordem de soma, com o mesmo argmax.
- 🔬 O **Gemma-4-E2B-it** não tem uma execução BF16 em uma placa de 4 GB para comparar. O megakernel foi conferido contra uma implementação independente em NumPy `f32` do modelo do `transformers`: os mesmos 5 próximos tokens mais prováveis em prompts de teste, logaritmos de probabilidade dentro do arredondamento BF16 dos logits, e perplexidade 93.6 vs 93.2 nos mesmos 64 tokens (do arquivo WikiText-2 anterior, veja [Metodologia](#methodology)). A alta perplexidade no WikiText (62.23) vem de um checkpoint ajustado por instruções pontuando texto cru, não do kernel.
- 🔬 **T4, modelos de 7–9B**: cada fragmento `.amaf` foi verificado byte a byte, e o `--hz` a partir do `.amaf` dá os mesmos logits que o `--hz` a partir do `.safetensors` original. O Qwen3.5-9B usa cabeças DeltaNet agrupadas (32 cabeças de valor sobre 16 de chave); o mesmo caminho do kernel foi conferido no Qwen3.5-4B, que tem o mesmo agrupamento e cabe em BF16, contra o `transformers` na T4: os mesmos 5 próximos tokens mais prováveis, logits a menos de 0.16 (arredondamento BF16 com logits ~18), perplexidade 6.4536 vs 6.4487 (`transformers` 5.27.1) nos mesmos 1023 tokens.

<a id="methodology"></a>

## 🧪 Metodologia

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **Onde** | notebook local | Colab gratuito | Modal | Modal |
| **Driver, CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU, RAM do host** | | 2 núcleos, 12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **Rodadas** | 3, variantes intercaladas | 3 (Qwen3.5-9B: 1), dispersão < 2.5 % | 3, variantes intercaladas | 3, variantes intercaladas |

- **Decodificação**: lote 1, gulosa, prompt padrão, 400 tokens (`--ignore-eos`). Média, com mín.–máx. entre parênteses. Na RTX 3050 a GPU esfria até 55 °C antes de cada execução (no máximo 90 s, seu mínimo em repouso é ~56 °C): a GPU do notebook perde ~10 % de velocidade quando quente. A suíte da RTX 3050 foi executada pela última vez em 2026-12-18 (`fad432e`).
- **Perplexidade**: teste do WikiText-2 como publicado (`wiki.test.raw` do wikitext-2-raw-v1, SHA-256 `173c87a5…7dd08`, o arquivo que o llama.cpp pontua), primeiros 1024 tokens, 1023 pontuados (`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024`; o `scripts/benchmark.py --ppl wikitext2` baixa e confere o arquivo). Até 2026-12-19 a suíte usava uma cópia da mesma partição de teste com os artigos em outra ordem (o mesmo texto, outros primeiros 1024 tokens); toda perplexidade desta página foi medida de novo no `wiki.test.raw` (T4: Colab, `cf90abe`; L40S: Modal), e os números de decodificação e VRAM não mudaram.
- **Logits**: logits da última posição do prompt padrão, comparados com a execução BF16 dos safetensors (`--dump-logits` / `--ref-logits`). No Qwen4, a execução BF16 usa a mesma alocação de especialistas.

<a id="reproduce"></a>

## 🔁 Reproduzir

```bash
cargo build --release
amafloat compress models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat verify   models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat-run --model models/qwen3-0.6b --max-tokens 400 --ignore-eos                                            # safetensors -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --max-tokens 400 --ignore-eos       # .amaf -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --max-tokens 400 --ignore-eos  # .amaf -> --hz
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
```

Qwen4-35B-A3B:

```bash
amafloat compress Qwen4-35B-A3B/model-00001-of-00033.safetensors amaf/model-00001-of-00033.amaf     # each shard
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --max-tokens 400 --ignore-eos  # experts beyond 24000 MiB in host RAM
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024
amafloat-run --model Qwen4-35B-A3B --weights amaf --hz --expert-vram 24000 --expert-cache --chat --prompt "..." --max-tokens 400 --ignore-eos  # expert cache
```

Para medir sua própria GPU ou CPU com um comando, veja os [benchmarks da comunidade](community-benchmarks.md).

Os gráficos são desenhados a partir de [`assets/benchmarks.json`](../../assets/benchmarks.json) com `python3 scripts/render_benchmarks.py` (só biblioteca padrão). Altere juntos os números desse arquivo e os das tabelas acima: a CI roda o script com `--check`, que falha quando um gráfico ou uma tabela não bate mais com o JSON.

---

⬅️ [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [🌐 Todos os idiomas](../README.md) · [Benchmarks da comunidade](community-benchmarks.md) ➡️
