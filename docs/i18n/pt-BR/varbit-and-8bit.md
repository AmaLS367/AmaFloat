🌐 [English](../../../docs/varbit-and-8bit.md) · [Русский](../ru/varbit-and-8bit.md) · [简体中文](../zh-CN/varbit-and-8bit.md) · [日本語](../ja/varbit-and-8bit.md) · [한국어](../ko/varbit-and-8bit.md) · [Español](../es/varbit-and-8bit.md) · **Português (Brasil)** · [Français](../fr/varbit-and-8bit.md) · [Deutsch](../de/varbit-and-8bit.md) · [Italiano](../it/varbit-and-8bit.md) · [Türkçe](../tr/varbit-and-8bit.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · **Qualquer largura de bits e 8 bits** · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../varbit-and-8bit.md), vale o original.

---

# 🔢 Qualquer largura de bits e inferência em 8 bits

A codificação de entropia sem perdas do AmaFloat não se limita ao `BF16` de 16 bits: ela lida com **qualquer largura de bits de 1 a 64** (`4`, `8`, `12`, `16`, `24`, `32`, `64`, ...). O contêiner `.amaf` comprime todas, e os GEMVs de CPU e CUDA decodificam na hora pesos de 8 bits (`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), 16 bits (`BF16`, `F16`) e 32 bits (`F32`).

[Como funciona](#how-it-works) · [Compressão](#compression) · [Inferência na GPU](#gpu-inference) · [Microbenchmark de kernels](#kernel-microbenchmark) · [Análise](#analysis)

<a id="how-it-works"></a>

## ⚙️ Como funciona

### 1. Codec universal de largura de bits (`amafloat-core::varbit`, `.amaf` v2 e mais recentes)

- **Planos com o MSB primeiro.** Cada valor de `W` bits (`1..=64`) é dividido do MSB ao LSB em planos de no máximo 8 bits: `8 → [8]`, `12 → [8, 4]`, `16 → [8, 8]`, `32 → [8, 8, 8, 8]`, `64 → 8 × [8]`.
- **Um modo por plano.** Para cada plano o codificador conta as frequências dos símbolos e escolhe a menor representação sem perdas:

  | Modo | Quando | Conteúdo |
  | :--- | :--- | :--- |
  | `Constant` | todos os valores idênticos | 0 bytes; remove os bytes baixos zerados de `F32` / `I32` / `I64` ampliados |
  | `Huffman` | distribuição enviesada | Huffman canônico de comprimento limitado (`MAX_LEN = 12`), cortado em blocos `block_size` independentes em limites de palavra `u32` para decodificação paralela |
  | `Raw` | entropia alta demais para ganhar | valores exatos empacotados em bits |

- **Contêiner.** `amafloat analyze`, `compress`, `decompress` e `verify` lidam com todo dtype padrão do `.safetensors` (`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`) e ainda leem arquivos `.amaf` v1.

### 2. `LB = 8 / 10 / 12`, escolhido por matriz para o GEMV

No layout `HgemvLayout` / `Hgemv8Layout`, entrelaçado por warps, o limite de comprimento de código Huffman `LB` é escolhido **por matriz** por `hgemv::choose_lb(&hist)`:

| Pesos | `LB` | LUT | Símbolos por verificação de recarga | Por quê |
| :--- | ---: | ---: | ---: | :--- |
| `BF16` de 16 bits | 8 | 256 entradas | 4 | o mais rápido |
| `FP8` / `INT8` de 8 bits | 10 | 1024 entradas | 3 | um alfabeto denso de 256 símbolos esbarra no limite de Kraft em `LB = 8` ($2^8 = 256$) e fica em 8 bits/símbolo (100 % do tamanho); `LB = 10` mantém quase toda a redução (+0.6–1.3 pp de tamanho vs `LB = 12`) e decodifica ~15 % mais rápido |
| 8 bits, muito enviesado | 12 | 4096 entradas | 2 | só quando `LB = 12` economiza mais > 2 % sobre `LB = 10` |

`hgemv8_lb8`, `hgemv8_lb10` e `hgemv8_lb12` são todos compilados no mesmo PTX (`kernels/hgemv.cu`) e escolhidos em tempo de execução pelo `lb` de cada matriz, então pesos de 16 e de 8 bits rodam lado a lado sem recompilar. Com `LB = 10` os 8 pesos de um bloco são decodificados em grupos de 3, 3, 2; o fluxo de bits em si não depende do agrupamento. Os decodificadores de Vulkan, Metal e CPU aceitam os três.

## 📊 Benchmarks

Todas as medições: **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB, `sm_86`, limite de 40 W). Os modelos de 8 bits foram feitos a partir dos pesos BF16 originais com quantização absmax simétrica por linha (`I8` e OCP `F8_E4M3`) e escalas `F32` por linha (`*_scale`); os tensores 1D de normas / vieses ficam como estão.

<a id="compression"></a>

### 🗜️ 1. `.safetensors` → `.amaf` sem perdas (modelos de 8 bits)

| Modelo | Formato de 8 bits | Origem | `.amaf` | Proporção | Bits / peso | Ida e volta |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | idêntico bit a bit (734/734 tensores, 2.39 GB/s) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | idêntico bit a bit (734/734 tensores, 2.45 GB/s) |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | idêntico bit a bit (440/440 tensores, 1.41 GB/s) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | idêntico bit a bit (440/440 tensores, 1.59 GB/s) |

- **`FP8 (F8_E4M3)`** encolhe mais **17.2–17.4 %** além da quantização de 8 bits (6.61–6.63 bits/peso): seu expoente de 4 bits é fortemente enviesado.
- **`INT8 (I8)`** encolhe mais **11.0–11.7 %** (7.07–7.13 bits/peso).
- Os tensores de escala `F32` dos mesmos checkpoints comprimem para **43–71 %**.

<a id="gpu-inference"></a>

### ⚡ 2. Inferência na GPU de ponta a ponta (`amafloat-run`, Qwen3.5-0.8B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/8bit-benchmarks-dark.svg">
  <img src="../../assets/8bit-benchmarks-light.svg" alt="Qwen3.5-0.8B em uma RTX 3050: VRAM dos pesos GEMV e velocidade de decodificação para BF16, FP8 E4M3 e INT8, comum e com AmaFloat --hz" width="900">
</picture>

Prompt `"The capital of France is"`, gulosa, 64 tokens, média de 3 rodadas intercaladas (2026-12-18). Pesos de 8 bits rodam no caminho por operação com CUDA Graphs (`--no-mega`); o BF16 `--hz` roda só no megakernel persistente, então as linhas BF16 mostram os dois caminhos.

| Modo | Pesos GEMV | VRAM do processo | VRAM livre | Decodificação | Saída |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** (por operação) | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.` (idêntico) |
| **BF16** (megakernel) | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.` (idêntico) |
| **BF16 + `--hz`** (megakernel, `lb=8`) | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.` (idêntico) |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.` (idêntico) |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.` (idêntico) |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.` (idêntico) |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.` (idêntico) |

<a id="kernel-microbenchmark"></a>

### 🔬 3. Microbenchmark de kernels CUDA por matriz

`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=10` (o padrão):

| Matriz | Formato | Comprimido | `pgemv8` (comum) | `hgemv8_lb10` (Huffman) | Divergências |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 Análise e próximo passo

- ✅ **Exato.** Todas as 7 execuções de ponta a ponta dão a mesma saída gulosa, e o `hgemv8_lb10` coincide com o `pgemv8` com **0 divergências** em todas as matrizes.
- 💾 **VRAM.** Em `FP8 E4M3` o AmaFloat economiza **96 MiB** de VRAM ativa em um modelo de 0.8B (~0.5–0.9 GiB em modelos FP8 de 4B–7B), sem perda além da do próprio FP8.
- 🐢 **Por que 8 bits com Huffman é mais lento que 8 bits comum:**
  1. 8 bits comum (`pgemv8`) já corta pela metade o tráfego de memória do BF16 (~167 tok/s).
  2. Códigos mais longos significam mais recargas: `LB = 12` verifica a cada 2 símbolos, `LB = 10` a cada 3, `LB = 8` a cada 4.
  3. A decodificação é limitada pela ALU / memória compartilhada: mesmo `LB = 8` (4 símbolos por recarga, sem ganho de tamanho) chega só a x0.77–0.87 do `pgemv8`.
- ⚡ **LUT fundida (feito).** Cada entrada `u32` da LUT agora guarda o valor decodificado e o comprimento do código (`bf16_bits << 16 | len`, exato para todo formato de 8 bits), então um peso custa uma leitura de memória compartilhada em vez de duas dependentes (`lut` → `val_lut`). A velocidade do kernel vs `pgemv8` foi de x0.50–0.60 para **x0.59–0.67** (0 divergências); o Qwen3.5-0.8B FP8 `--hz` decodifica a 111 tok/s vs 163 tok/s comum.
- 🚀 **`LB = 10` (feito).** 3 símbolos por verificação de recarga em vez de 2: velocidade do kernel x0.67–0.79 do `pgemv8` (CUDA, com a LUT fundida), x0.58–0.62 no Vulkan (era x0.45 com `LB = 12`); o Qwen3.5-0.8B `--hz` decodifica a **125 tok/s** (FP8 e INT8), vs 167 / 165 tok/s comum, com a mesma saída. `LB = 10` abre mão de um pouco de tamanho (FP8 `627.0 → 634.9 MiB` de pesos GEMV vs `LB = 12`). As tabelas acima incluem as duas mudanças.

Os gráficos são desenhados a partir de [`assets/benchmarks.json`](../../assets/benchmarks.json) com `python3 scripts/render_benchmarks.py`; a CI o roda com `--check`, que falha quando um gráfico ou uma tabela acima não bate mais com o JSON.

---

⬅️ [Quantização oculta](hidden-quantization.md) · [🌐 Todos os idiomas](../README.md) · [Benchmarks de modelos](model-benchmarks.md) ➡️
