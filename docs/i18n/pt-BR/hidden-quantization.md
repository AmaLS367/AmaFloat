🌐 [English](../../../docs/hidden-quantization.md) · [Русский](../ru/hidden-quantization.md) · [简体中文](../zh-CN/hidden-quantization.md) · [日本語](../ja/hidden-quantization.md) · [한국어](../ko/hidden-quantization.md) · [Español](../es/hidden-quantization.md) · **Português (Brasil)** · [Français](../fr/hidden-quantization.md) · [Deutsch](../de/hidden-quantization.md) · [Italiano](../it/hidden-quantization.md) · [Türkçe](../tr/hidden-quantization.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · **Quantização oculta** · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../hidden-quantization.md), vale o original.

---

# 🕵️ Quantização oculta: pesos quantizados distribuídos como BF16 / F32

Muitos checkpoints no Hub parecem `BF16` ou `F32` comuns, mas não são: foram quantizados (GPTQ, QAT, FP8, MXFP4) e depois **desquantizados** para um dtype largo antes do upload, ou um modelo `BF16` foi salvo como `F32`. Cada valor ainda é exatamente `bf16(code × scale)` ou um valor `BF16` preenchido até 32 bits, então a maioria dos bits armazenados não carrega informação.

O AmaFloat encontra esses pesos **automaticamente, sem metadados**, e os guarda como o que realmente são: códigos pequenos mais escalas compartilhadas. A decodificação reconstrói cada valor bit a bit, tanto em disco (`.amaf` v4) quanto na VRAM (`amafloat-torch`).

> [!NOTE]
> Benchmarks em GPU de modelos completos para checkpoints maiores que 4 GB ainda virão; os números aqui são de arquivos inteiros em disco, tensores avulsos recortados de checkpoints grandes e modelos pequenos executados em uma RTX 3050 Laptop GPU (4 GB).

[O que encontra](#what-it-finds) · [Resultados em disco](#results-on-disk) · [Resultados na VRAM](#results-in-vram) · [Por dentro](#under-the-hood) · [Limitações](#limitations) · [Reproduzir](#reproduce)

<a id="what-it-finds"></a>

## 🔎 O que encontra

| Caso | Visto em | Como é guardado |
| :--- | :--- | :--- |
| **Códigos inteiros × escala** por linha, coluna ou grupo de 32 / 64 / 128 (simétricos ou com ponto zero, int2 … int8) | Torres de áudio / visão do Gemma 4 E2B, UNets de difusão GPTQ, checkpoints QAT int4 | `row_int`, `col_int`, `group_int` |
| **FP8 E4M3 × escala** por bloco de 128 × 128 ou por linha | Checkpoints FP8 desquantizados para BF16 (estilo FP8 do DeepSeek / Qwen) | `tile_e4m3`, `row_e4m3` |
| **FP4 E2M1 × 2^e** a cada 32 pesos ao longo de uma linha ou para baixo em uma coluna | Checkpoints MXFP4 / NVFP4 desquantizados para BF16 (gpt-oss) | `group_e2m1`, `tile_e2m1` |
| **Valores BF16 guardados como F32** (os 16 bits baixos são zero) | Transformer do Z-Image-Turbo | `f32_wide+…` (as metades altas passam por todos os codecs BF16) |
| **Valores FP16 guardados como F32** | Whisper, CLIP (na VRAM) | decodificados direto para F32 no `amafloat-torch` |

Pesos `BF16` comuns ficam com o codec Huffman habitual (`bf16_hi_huff`). O detector só troca quando a grade é menor e é decodificada com exatidão. Em pesos treinados reais ele nunca dispara: LFM3-1.7B e Qwen3.5-0.8B não mudam, e o decodificador `F32` do taesd é deixado como está.

<a id="results-on-disk"></a>

## 🗜️ Resultados em disco (`.safetensors` → `.amaf`)

**Economia** é a parte do arquivo original que desapareceu (quanto maior, melhor).

### Arquivos inteiros

| Modelo | O que está escondido dentro | Original | Antes (Huffman) | **Com detecção** | **Economia** | Ida e volta |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | torre de áudio int2 / int4 por linha, torre de visão int8 por linha (232 tensores) | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | idêntico bit a bit |
| **EdgeDiffusion UNet** (SD-Turbo, GPTQ) | 107 camadas int8 + 45 int4, grupos de 128 com pontos zero: todas as 152 encontradas | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | idêntico bit a bit |
| Transformer do **Z-Image-Turbo**, fragmento 3/3 | `BF16` guardado como `F32` (98 tensores, metades baixas 100% zero) | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | idêntico bit a bit, 98/98 |
| LFM3-1.7B | nada (controle) | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | nada (controle) | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### Tensores avulsos de checkpoints totalmente quantizados

| Checkpoint | Tensor | Encontrado | BF16 | Huffman | **Grade** | **Economia** | Exceções |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj` (a atenção não é quantizada) | — | 2.9 MB | Huffman | — | — | — |

Dentro das torres do Gemma 4 E2B: linhas int2 custam **1.9–2.0 b/w** (Huffman: ~10.5), linhas int4 **~3.6**, linhas int8 **~6.35** (Huffman: 10.8); 0–0.08% de exceções.

**Como ler os números**

- 🧩 **Modelos parcialmente quantizados ganham alguns pontos.** O Gemma 4 E2B quantizou só seus codificadores de áudio e visão (~1 GB de 10); o modelo de linguagem é `BF16` comum, com os ~33% de sempre. No EdgeDiffusion a maioria das camadas é int8, que precisa de cerca de 8 bits.
- 🚀 **Modelos totalmente quantizados são os que mais ganham.** Quando toda matriz vem de um checkpoint int4 / FP4 / FP8 desquantizado, a economia salta de ~33% para **57–71%**: o arquivo encolhe para mais ou menos o tamanho do modelo quantizado original e ainda assim restaura os bytes `BF16` exatos.
- 📦 **`BF16` guardado como `F32`** já era ~66% menor com o codec por planos (metades baixas zeradas não custam nada). O `f32_wide` só é ativado quando supera estritamente o `var_bit` (por exemplo, com exceções na metade baixa ou uma grade nas metades altas), enquanto o BF16-em-F32 simples com 0 exceções continua `.amaf` v3. Seu ganho de VRAM aparece mais abaixo.
- ✅ **Todo arquivo é verificado.** Cada grade é decodificada de volta e comparada antes de ser gravada; um CRC-32 por tensor é conferido em cada leitura.

<a id="results-in-vram"></a>

## 🎮 Resultados na VRAM (`amafloat-torch`)

O `amafloat.compress(module)` agora também aceita pesos `F32` e `FP16` e encontra grades sozinho. Pesos `F32` que contêm valores `BF16` / `FP16` são decodificados **direto para `F32`**, então o modelo continua calculando em sua própria precisão e suas saídas ficam **idênticas bit a bit**. Pesos de grade vivem na VRAM como códigos empacotados de 2 / 4 / 8 bits mais escalas, e um kernel de desquantização reconstrói o peso exato logo antes de cada camada.

### Modelos inteiros (RTX 3050 Laptop GPU, 4 GB)

| Modelo | Pesos | Pesos de base → AmaFloat | VRAM de pico | Tempo do forward | Saída |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | Valores `FP16` em `F32` (219 camadas) | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **idêntico bit a bit** |
| **whisper-tiny** | Valores `FP16` em `F32` (69 camadas, embedding compartilhado) | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **idêntico bit a bit** |
| **Qwen3-0.6B** | `BF16` (197 camadas, embedding compartilhado) | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **idêntico bit a bit** |
| taesd (controle) | `F32` genuíno | não tocado | 273 = 273 MiB | 47.6 ≈ 47.3 ms | idênticos |

### Uma camada, tensores reais: decodificação + GEMM vs um GEMM `BF16` comum

| Tensor | Guardado como | VRAM (BF16 → Huffman → **grade**) | Decodificação | 4096 tokens (GEMM) | 1 token (GEMV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| `down_proj` de um especialista do gpt-oss-20b | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

As saídas são idênticas bit a bit às da camada `BF16` em todas as linhas das duas tabelas.

**Como ler os números**

- 🎯 **A difusão roda GEMMs, e ali a decodificação se esconde.** Com 4096 tokens, uma decodificação custa 0.12–0.19 ms contra um GEMM de 4–5 ms: **1.01–1.03×** a camada comum (Huffman: 0.98–1.04×), enquanto o peso de grade ocupa **3× menos VRAM que o `BF16`** e até 2.3× menos que o Huffman.
- 🧮 **Modelos `F32` têm o maior corte de VRAM.** O CLIP-L continua calculando em `F32` com 46% menos memória de pesos. Para o Z-Image-Turbo (24.6 GB de pesos `F32`) isso significa mais ou menos 8.4 GB na VRAM (ainda não executado de ponta a ponta).
- 🐢 **Um token por vez ainda não é o alvo.** Decodificar um peso inteiro antes de um GEMV de um só token custa 2.4–2.6×. A decodificação de LLMs precisa ler os códigos dentro do próprio GEMV (o megakernel do motor faz isso com os pesos Huffman); um GEMV de grade fundido é o próximo passo.

<a id="under-the-hood"></a>

## 🔧 Por dentro

### O codec de grade (`amafloat-core::rowint`)

Cada valor é reconstruído como

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

com uma multiplicação IEEE `f32` e arredondamento para o par mais próximo, a mesma regra na CPU e no kernel CUDA. `value(code)` é o inteiro `code + base` (base = `code_min`, ou um deslocamento `i16` por unidade para grupos GPTQ assimétricos), ou uma entrada de um livro de códigos em ponto flutuante (FP8 E4M3: 256 padrões; FP4 E2M1: 16).

- **As unidades são ladrilhos da matriz.** Linha (`1 × cols`), coluna (`rows × 1`), grupo (`1 × g`, g = 32 / 64 / 128, com um último grupo mais curto quando g não divide a linha) e ladrilho (`h × w`: blocos FP8 de 128 × 128, grupos MXFP4 de 32 × 1). Tensores 3D são testados tanto como `[d0, d1·d2]` (convolução) quanto como `[d0·d1, d2]` (especialistas empilhados).
- **Ajuste da escala.** Cada valor com seu código permite um intervalo de escalas (seu intervalo de arredondamento BF16 dividido pelo código); a escala é posta onde mais intervalos se sobrepõem. Valores soltos viram então exceções em vez de arrastar o ajuste. Os ajustes são ordenados pelo custo em bits (uma grade mais fina nunca erra mais, então ordenar por erros escolheria `s/2` e dobraria os códigos).
- **Rejeição barata.** Cada layout / livro de códigos é testado primeiro em 16 unidades de amostra (com uma contagem rápida de valores distintos). Pesos comuns falham ali, então um modelo inteiro sem nada a encontrar custa segundos (LFM3-1.7B: 2 s).
- **`-0.0`.** Recebe um símbolo próprio nos códigos inteiros (tensores com quantização simulada estão cheios dele); os livros de códigos em ponto flutuante já o têm de forma nativa.
- **Exceções.** No máximo 1% de um tensor (índice `u32` + bits originais); 0–0.24% nos checkpoints acima.
- **Duas métricas.** Em disco os códigos têm codificação de entropia (`Metric::Coded`); na VRAM são empacotados em 2 / 4 / 8 bits fixos (`Metric::Packed`), o que pode escolher outro layout (especialistas do gpt-oss: o `col_int` do disco custaria códigos de 8 bits na VRAM, o `tile_e2m1` custa 4).

### `.amaf` v4

Novos formatos de dados `row_int` / `col_int` / `group_int` / `tile_int`, `row_e4m3` / `tile_e4m3`, `group_e2m1` / `tile_e2m1` e `f32_wide` (um tensor `F32` cujas metades altas são um conteúdo `BF16` interno, mais exceções da metade baixa). Um arquivo só é gravado como v4 quando usa um deles; caso contrário continua v3, legível por builds mais antigos. (v5 e v6 acrescentam deltas em relação a um modelo base e tabelas por grupo para pesos quantizados empacotados.)

### `amafloat-torch`

| Peso de origem | In VRAM | Decodificado para |
| :--- | :--- | :--- |
| `BF16` | Dados Huffman, ou códigos de grade quando o peso é uma grade | `BF16` (ou `FP16` com `set_dtype`) |
| `FP16` | Dados Huffman dos valores de 16 bits | `FP16` |
| `F32` com valores `BF16` (≤ 1% de exceções) | Dados Huffman das metades altas + exceções | `F32` (exato) |
| `F32` com valores `FP16` (≤ 1% de exceções) | Dados Huffman dos valores `FP16` + exceções | `F32` (exato) |
| `F32` genuíno | não tocado | — |

Pesos compartilhados (embedding + cabeça LM) são uma única entrada para todos os seus módulos. Os espaços temporários são dimensionados para o modelo, e os maiores pesos continuam decodificados quando transmiti-los custaria mais VRAM do que economizam (`pin_large=True`).

<a id="limitations"></a>

## ⚠️ Limitações

- **Os checkpoints totalmente quantizados foram medidos em tensores avulsos**, não em arquivos inteiros (gpt-oss-20b, Gemma 4 12B QAT, Qwen3-32B FP8). O Z-Image-Turbo foi conferido no fragmento 3 de 3.
- **Ainda não há benchmark em GPU de modelos completos** para os casos grandes (Z-Image-Turbo `F32`, gpt-oss-20b): as versões de base não cabem em uma GPU de 4 GB.
- **O motor de LLM ainda não usa grades na VRAM.** O `amafloat-run` decodifica arquivos `.amaf` v4 com exatidão, mas os tensores de grade são expandidos para `BF16` / Huffman no carregamento; um GEMV de grade fundido está planejado.
- **As grades do `amafloat-torch` precisam de pesos contíguos em ordem de linhas**; outros layouts recorrem ao Huffman.
- Pesos FP8 desquantizados com uma regra de escala que não seja `f32`, ou FP4 com escalas de grupo `E4M3` (NVFP4) que não são exatas em `f32`, podem mostrar mais exceções ou não ser detectados.

<a id="reproduce"></a>

## 🔁 Reproduzir

```bash
# On disk: compress, verify bit for bit, inspect the encodings
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf

# What the detector finds in a file (no file written)
cargo run --release -p amafloat-core --example rowint_scan -- model.safetensors

# In VRAM: baseline vs amafloat (bit-identical outputs, peak VRAM, time)
python scripts/bench_torch_wide.py clip models/clip-vit-large-patch14
python scripts/bench_torch_wide.py whisper models/whisper-tiny
python scripts/bench_torch_wide.py taesd models/taesd
python scripts/bench_torch_wide.py lm models/qwen3-0.6b

# One layer: decode + GEMM / GEMV vs BF16, grid vs Huffman (one tensor per file)
python scripts/bench_grid_layers.py tensor.safetensors --tokens 4096,1
```

Medido em uma NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`), CUDA 13, PyTorch 2.14. Os tempos por camada são médias de 50 execuções após o aquecimento; a primeira configuração medida em um processo pode sair alguns por cento mais lenta (clocks frios), então as execuções foram repetidas nas duas ordens.

---

⬅️ [GPUs antigas](older-gpus.md) · [🌐 Todos os idiomas](../README.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) ➡️
