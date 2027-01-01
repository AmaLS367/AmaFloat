🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · [简体中文](../zh-CN/diffusion.md) · [日本語](../ja/diffusion.md) · [한국어](../ko/diffusion.md) · [Español](../es/diffusion.md) · **Português (Brasil)** · [Français](../fr/diffusion.md) · [Deutsch](../de/diffusion.md) · [Italiano](../it/diffusion.md) · [Türkçe](../tr/diffusion.md)

[Visão geral](README.md) · [Linha de comando](cli.md) · [Servidor](serving.md) · **Difusão** · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../diffusion.md), vale o original.

---

# 🎨 Modelos de difusão: diffusers e ComfyUI

O AmaFloat mantém os pesos de um modelo de difusão de imagem ou vídeo **codificados com Huffman na VRAM, em cerca de 2/3 do tamanho BF16**, e decodifica cada grupo de camadas logo antes da execução. A decodificação é exata, então os latentes e as imagens geradas são **idênticos ao BF16, bit a bit**. Funciona com qualquer modelo PyTorch: DiTs, UNets e modelos de vídeo não precisam de código por arquitetura.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: pesos do denoiser na VRAM e VRAM de pico durante a geração, BF16 vs AmaFloat, para SANA 600M no diffusers e Wan2.1 1.3B no ComfyUI" width="900">
</picture>

**Parte 1 · Use:** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [Orçamento de VRAM](#vram-budget) · [LoRA](#lora)

**Parte 2 · Resultados:** [SANA 600M](#sana-600m) · [Wan2.1 1.3B no ComfyUI](#wan21-13b-in-comfyui) · [Velocidade por orçamento de VRAM](#speed-vs-vram-budget)

**Parte 3 · Por dentro:** [Como funciona](#how-it-works) · [Integração com o ComfyUI](#comfyui-integration) · [Para onde vai o tempo](#where-the-time-goes) · [Limitações](#limitations) · [Reproduzir](#reproduce)

> [!TIP]
> **Em uma linha:** `amafloat.compress(pipe.transformer)` no diffusers, ou um nó **AmaFloat Compress Model** depois de *Load Diffusion Model* no ComfyUI. Mesmas imagens, **de −280 a −896 MiB de VRAM** em uma placa de 4 GB, e um orçamento de VRAM que traz de volta a velocidade do BF16 quando há memória livre.

---

# 🚀 Parte 1 · Use

<a id="diffusers"></a>

## 🧨 diffusers

Wheels pré-compilados para Windows e Linux x86-64 (glibc 2.28+), driver NVIDIA 550 ou mais recente, nada para compilar. O O PyTorch precisa ser uma build CUDA, ou ROCm para GPUs AMD (experimental, testado numa RX 7900 XTX e, [por um usuário](community-benchmarks.md#comfyui-results), numa RX 9070 XT, veja [#45](https://github.com/AmaLS367/AmaFloat/issues/45)):

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>Compilar a partir do código</b></summary>

O pacote fica em [`crates/amafloat-torch`](../../../crates/amafloat-torch) e é compilado com maturin (precisa de Rust e `nvcc`, CUDA 12 ou 13):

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

Salve uma vez e depois carregue sem nunca montar os pesos BF16:

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| Chamada | O que faz |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | Comprime o `weight` de todo submódulo com pelo menos `min_numel` valores (`Linear`, `Conv1d/2d/3d`, `Embedding`, ...): BF16, FP16 e pesos F32 que contêm valores BF16/FP16 (≤1% de exceções, decodificados direto para F32). Pesos compartilhados usam uma única entrada, `grid` empacota pesos pré-quantizados (códigos `int`/`FP8`/`FP4` + escalas, veja [hidden-quantization.md](hidden-quantization.md)), e `pin_large` mantém decodificados os maiores pesos quando transmiti-los custaria mais VRAM do que economizam. |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | Mantém camadas decodificadas dentro de um orçamento de VRAM, veja [abaixo](#vram-budget). |
| `save(module, path)` / `load(module, path)` | Um arquivo `.safetensors` com os pesos comprimidos e todo o resto. |
| `cm.offload()` / `cm.onload()` | Move os pesos comprimidos para a RAM do host e de volta; `offload()` libera toda a VRAM deles. Pesos carregados de um arquivo com `offloaded=True` voltam ao mapeamento do arquivo, que o sistema operacional pode recuperar. |
| `cm.set_dtype(torch.float16)` | Decodifica direto para FP16, exatamente como `weight.to(torch.float16)` arredondaria, para pipelines que calculam em FP16. Também aceita uma função do módulo, para um dtype por camada. |

`cm` é o `CompressedModel` que `compress` / `load` retornam (também `module._amafloat`). Só inferência: rode sob `torch.no_grad()`.

<a id="comfyui"></a>

## 🧩 ComfyUI

Os nós ficam em [`comfyui/`](../../../comfyui), categoria **AmaFloat**. O **[guia ilustrado](comfyui.md)** cobre instalação, fluxos de trabalho, configurações e LoRA.

<img src="../../assets/comfyui/compress.webp" alt="Um fluxo de trabalho do ComfyUI com o nó AmaFloat Compress Model entre Load Checkpoint e KSampler" width="900">

| Nó | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. Coloque-o logo depois de *Load Diffusion Model* (checkpoint BF16, `weight_dtype` padrão). Codifica na CPU em poucos segundos. |
| 💾 **AmaFloat Save Compressed Model** | Grava `models/diffusion_models/<name>.amaf.safetensors`. |
| 📂 **AmaFloat Load Compressed Model** | Carrega esse arquivo: os pesos BF16 nunca chegam a existir, nem na RAM nem na VRAM. |
| 🎨 **AmaFloat LoRA** | Aplica um LoRA que também permanece comprimido. Encadeie vários para combiná-los, veja [LoRA](#lora). |

Instale com um comando na pasta do ComfyUI (driver NVIDIA 550+, nada para compilar):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows portátil, atualizações e solução de problemas: [comfyui/README.md](comfyui.md#-install).

Os pesos comprimidos seguem o gerenciamento de modelos do ComfyUI: vão para a GPU quando o ComfyUI carrega o modelo e voltam para a RAM do host quando ele o descarrega, p. ex. para abrir espaço ao codificador de texto ou ao VAE.

<a id="vram-budget"></a>

## 🎚️ Orçamento de VRAM

A compressão faz o modelo caber; a VRAM livre traz a velocidade de volta. As camadas dentro do orçamento são decodificadas uma vez e continuam decodificadas (*resident*), então não custam nenhum trabalho de decodificação:

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

No ComfyUI o mesmo controle é a entrada `budget_mb` dos nós: `0` = totalmente comprimido, `-1` = o que estiver livre após o primeiro passo de amostragem, menos `reserve_mb`.

- 🎯 As camadas com menos computação por byte de peso vão primeiro (medido na primeira passagem forward, p. ex. K/V da atenção cruzada sobre o prompt): a decodificação delas é a mais difícil de esconder.
- 🔁 O orçamento pode ser mudado a qualquer momento; as saídas continuam idênticas bit a bit.
- ⚡ Com o orçamento inteiro, o modelo roda na velocidade do BF16 com a memória do BF16. Na placa de 4 GB, o pipeline completo do SANA com `set_budget()` deixa residentes todas as 285 camadas: 7.28 s por imagem vs 7.24 s no BF16, dentro da variação entre execuções.

<a id="lora"></a>

## 🎨 LoRA

Carregue quantos LoRAs quiser em um modelo comprimido e escolha os ativos para cada imagem:

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **Os LoRAs também são comprimidos**, sem perdas. Um inativo espera na RAM e não ocupa VRAM. Um ativo fica na VRAM, ainda comprimido, e é decodificado junto com suas camadas. `keep="vram"` mantém um inativo na GPU.
- ➕ **Um LoRA comum roda ao lado da sua camada** (`Wx + s·B(Ax)`): os pesos base não são tocados.
- 🔀 **DoRA, LoHa, LoKr e diferenças de pesos** são fundidos em cada peso depois que ele é decodificado.
- 🔑 `pipeline=` deixa o diffusers traduzir os nomes de chaves de outros treinadores. PEFT não é necessário. Chaves que não correspondem a nada são informadas, não ignoradas em silêncio.
- ✂️ `dtype=torch.bfloat16` arredonda antes um LoRA FP16 ou F32. Isso tem perdas, mas ocupa menos memória.

| Seis LoRAs públicos | Formato | Tamanho comprimido |
| :--- | :--- | ---: |
| Z-Image (dois estilos), FLUX.1 realism | BF16 | 71 % |
| Destilação do Wan2.1 14B, posto 4 | BF16 | 78 % |
| LCM SD 1.5, SDXL cereal box | FP16 | 86-87 % |

Medido nos primeiros 40 MB de cada arquivo (FLUX.1: inteiro).

SANA 600M, 1024 px, RTX 3050, um LoRA de posto 32 em todas as 224 projeções de atenção (31.5 MiB no arquivo, 22.8 MiB na RAM):

| LoRAs ativos | Passo | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- O primeiro LoRA é o que mais custa: todos os ativos são somados em uma única passagem sobre a saída da camada.
- Trocar o conjunto ativo leva cerca de 20 ms; mudar só as intensidades não reconstrói nada.
- Um conjunto de LoRAs vale para o lote inteiro.

Para gravar uma LoRA, uma DoRA ou outras mudanças num arquivo `.amaf` em definitivo, veja as [modificações](../../modifications.md).

---

# 📊 Parte 2 · Resultados

Tudo em uma **RTX 3050 Laptop GPU** (4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0.

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers), diffusers 0.43.0, 1024×1024, 20 passos, CFG, semente 42.

📦 **Pronto para baixar:** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat), 0.81 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latentes finais | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **idênticos** (dif. abs. máx. 0.0) |
| PNG decodificado | | | ✅ **idêntico byte a byte** |
| Pesos do transformer na VRAM (285 camadas) | 1124 MiB | **835 MiB** | 68.6 % comprimido + 63 MiB de área temporária |
| Alocado após o carregamento (transformer + VAE) | 1735 MiB | **1453 MiB** | −282 MiB |
| Pico durante a remoção de ruído | 1815 MiB | **1535 MiB** | −280 MiB |
| Pico com a decodificação do VAE, sem ladrilhos | 3416 MiB | **3136 MiB** | −280 MiB |
| Tempo de remoção de ruído por imagem | 7.19 s | 7.50 s | +4.3 % |
| Carregamento (`from_pretrained` + compress + `.to`) | 0.75 s | 1.41 s | +0.66 s, codificação na CPU |

Só o passo do transformer (lote CFG 2), ms, média de 3 rodadas intercaladas:

| Resolução | BF16 | AmaFloat | vs BF16 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**Como ler os números**

- ✅ **A mesma imagem.** O decodificador reconstrói cada peso com exatidão, então o pipeline inteiro é o pipeline BF16: mesmos latentes, mesmos bytes PNG.
- 💾 **−280 MiB em um denoiser de 1.1 GB.** As camadas comprimidas ocupam 68.6 % do tamanho BF16.
- 📈 **Quanto maior a imagem, mais barata a decodificação.** Decodificar o transformer inteiro custa cerca de 13 ms por passo em qualquer resolução, enquanto a computação cresce com o número de pixels: +11.6 % em 512², +0.7 % em 2048². Modelos de vídeo, com milhares de tokens por passo, ficam na ponta barata.

<a id="wan21-13b-in-comfyui"></a>

## 🎬 Wan2.1 1.3B no ComfyUI

ComfyUI 0.48.0 com sua VRAM dinâmica padrão, [`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), texto para vídeo, 480×320, 17 quadros, 10 passos, CFG 5, euler.

📦 **Pronto para baixar:** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latentes | `361fad6c…` | `361fad6c…` | ✅ **idênticos** |
| Pesos do denoiser na VRAM (307 camadas) | 2704 MiB | **1922 MiB** | 68.8 % comprimido + área temporária |
| **VRAM de pico durante a amostragem** (`nvidia-smi`) | 3370 MiB | **2474 MiB** | **−896 MiB** |
| Passo do transformer, ms (média de 12) | 1829.6 | 1873.2 | +2.4 % |
| … com `budget_mb = 768` | | 1847.6 | +1.0 % |

Também idênticos bit a bit: *Save* → *Load Compressed Model*, `budget_mb = -1` e o gerenciador de patches antigo (`--disable-dynamic-vram --bf16-unet`, latentes `4755b2fb…` nos dois).

**Como ler os números**

- 💾 **Quase 900 MiB liberados em uma placa de 4 GB**, um quarto dela: espaço para um clipe mais longo, uma resolução maior ou o VAE ao lado do modelo.
- ⚖️ **+2.4 % por passo** totalmente comprimido, +1.0 % com 768 MiB de orçamento.
- 🏎️ **Mais rápido que o BF16 quando o BF16 não cabe.** Com o gerenciador de patches antigo, o modelo BF16 não cabe ao lado de suas ativações, então o ComfyUI deixa parte dele na RAM do host: ali o AmaFloat roda a **1.77 s por passo vs 1.91 s** e tem pico 508 MiB menor (2474 vs 2982 MiB).
- 🧠 **O ComfyUI calcula este modelo em FP16** em GPUs como esta. O AmaFloat decodifica direto para FP16, arredondado exatamente como a conversão do próprio ComfyUI, então não há conversão extra por passo e o resultado continua idêntico bit a bit.

<a id="speed-vs-vram-budget"></a>

## 🎚️ Velocidade por orçamento de VRAM

SANA 600M, passo do transformer, ms, média de 3 rodadas intercaladas. *Pesos* = VRAM das camadas comprimidas: comprimido + residente + área temporária. A referência BF16 aqui tem `requires_grad` desligado (o mesmo caminho de matmul do AmaFloat), então as diferenças são um pouco maiores que na tabela acima.

| Orçamento | Camadas residentes (512² / 1024²) | Pesos | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0 (totalmente comprimido) | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| tudo | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

O tempo por passo cai de forma quase linear com os bytes mantidos residentes: em uma GPU limitada pela memória, a decodificação é paga como tráfego de memória, seja qual for o ponto em que é agendada. Escolha o ponto da reta que serve para a sua placa.

---

# 🔧 Parte 3 · Por dentro

<a id="how-it-works"></a>

## ⚙️ Como funciona

1. **Codificar uma vez, na CPU.** Cada peso BF16 grande é preenchido até linhas de 256 valores e guardado no mesmo layout do caminho GEMV do AmaFloat: o byte alto (o sinal e os 7 bits superiores do expoente) é codificado com Huffman por tensor, o byte baixo fica sem compressão. Pesos pequenos (< 65536 valores) continuam em BF16.
2. **Decodificar por grupo de camadas.** Camadas consecutivas são agrupadas em *unidades* de até 16 M de valores. Um pre-hook do forward decodifica uma unidade em um de dois espaços temporários com um único lançamento de kernel ([`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)): uma thread por fluxo Huffman, e um warp grava 512 bytes contíguos por grupo de linhas. Ele grava BF16 a **~93 GB/s** na RTX 3050, mais rápido que um `copy_` comum do mesmo tensor.
3. **Prefetch em um fluxo paralelo.** Enquanto a unidade *i* calcula a partir de um espaço, a unidade *i + 1* é decodificada no outro. A ordem das unidades é aprendida na primeira passagem forward. Os blocos de decodificação de 64 threads cabem ao lado dos blocos GEMM do cuBLAS no mesmo SM.
4. **O mesmo layout do original.** As visões decodificadas mantêm os strides originais (cuBLAS e cuDNN escolhem os kernels pelo stride), então todo GEMM e toda convolução rodam exatamente como no modelo BF16.

<a id="comfyui-integration"></a>

## 🧩 Integração com o ComfyUI

- 🔌 **Fora do carregador de pesos do ComfyUI.** As camadas comprimidas viram módulos `torch.nn` comuns cujo forward converte peso e viés para o dtype da entrada, como faz o `comfy.ops`. Assim, o carregador de VRAM dinâmica do ComfyUI não prepara nem converte os pesos delas; os vieses e todos os outros parâmetros continuam sob seu controle.
- 🎯 **Decodificado para o dtype do ComfyUI.** Cada camada é decodificada direto para o dtype ao qual o ComfyUI a converteria (`weight_comfy_model_dtype`): FP16 para a maioria das camadas quando o ComfyUI calcula em FP16, BF16 para o resto. A saída FP16 do kernel arredonda para o par mais próximo, conferida contra `weight.to(torch.float16)` em todos os 65 280 valores BF16 que não são NaN.
- 🔄 **Carrega e descarrega com o modelo.** Os callbacks `ON_LOAD` / `ON_DETACH` do `ModelPatcher` movem os pesos comprimidos para a GPU e de volta. Descarregar libera toda a VRAM deles (2.2 GB → 17 MB no Wan2.1 1.3B).
- 📏 **Orçamento automático medido.** `budget_mb = -1` é resolvido após o primeiro passo de amostragem: a VRAM livre, menos a memória de trabalho medida durante esse passo, menos `reserve_mb`.

<a id="where-the-time-goes"></a>

## ⏱️ Para onde vai o tempo

Um denoiser é limitado pela computação (milhares de tokens por peso), então pesos comprimidos não podem acelerar seus GEMMs. O BF16 lê cada peso uma vez por passo; o AmaFloat também lê a cópia comprimida e grava a decodificada, cerca de 1.7× os bytes dos pesos. O fluxo paralelo esconde uma parte, não tudo:

- No Wan2.1 1.3B os kernels de decodificação tomam 31 ms de um passo de 1.9 s; os GEMMs levam ~3 % a mais enquanto dividem a banda de memória com o decodificador, e o fluxo de computação espera ~30 ms por passo pelas decodificações.
- No SANA a decodificação do transformer inteiro leva 13.2 ms por passo, e por isso sua parcela cai com a resolução.

O que foi testado na 3050:

| Variante | Passo em 1024² vs BF16 |
| :--- | ---: |
| Decodificar no fluxo de computação, blocos de 256 threads | +2.6 % |
| Prefetch em fluxo paralelo, blocos de 256 threads | de +1.9 a +2.3 % |
| **Prefetch em fluxo paralelo, blocos de 64 threads (padrão)** | **de +1.6 a +2.5 %** |
| Decodificação em fluxo paralelo limitada a 1 / 2 / 4 blocos por SM | +8.4 / +5.1 / +3.4 % |

- Limitar a decodificação em segundo plano a poucos blocos por SM faz com que ela termine tarde demais: o fluxo de computação espera por ela.
- Uma prioridade maior para o fluxo paralelo não fez diferença.
- Os parâmetros do diffusers têm `requires_grad=True`, então com BF16 o `torch.matmul` dobra entradas 3-D com uma cópia extra; as visões decodificadas do AmaFloat não exigem grad e pulam essa cópia (~4 ms por passo no SANA). As tabelas do diffusers acima incluem esse efeito.

<a id="limitations"></a>

## ⚠️ Limitações

- 🔤 **Formatos de peso.** Pesos nativos `BF16` e `FP16` são sempre comprimidos; pesos `F32` que contêm valores `BF16` ou `FP16` (≤1% de exceções) são decodificados direto de volta para `F32`, e pesos `F32` genuínos não são tocados. No ComfyUI, as camadas `int8_tensorwise` também são comprimidas; outros arquivos quantizados, não. As grades pré-quantizadas exigem tensores contíguos em ordem de linhas.
- 🧩 **O gerenciador de patches antigo do ComfyUI** (`--disable-dynamic-vram`) converte checkpoints BF16 para FP16 no carregamento em GPUs onde calcula em FP16: nesse caso, inicie-o com `--bf16-unet`. O modo de VRAM dinâmica padrão não precisa de nada.
- 🩹 **Os carregadores de LoRA do próprio ComfyUI:** aplique-os depois do nó de compressão ou do carregador de modelo comprimido. O calculador de patches do ComfyUI roda sobre pesos decodificados individuais, incluindo fatias QKV fundidas. O carregador bypass experimental aceita adaptadores que visam matrizes de pesos completas. Patches que mudam o formato e patches de pesos compartilhados precisam de suporte adicional; salvar checkpoints comprimidos armazena os pesos base.
- 🐍 **Sem `torch.compile` nem CUDA graphs**: o agendamento da decodificação roda em hooks de forward do Python.
- 🧪 **Só inferência** (`torch.no_grad()`).

A seguir: FLUX.1, Wan2.1 14B e SD3.5 em GPUs maiores, e Wan2.1 1.3B com seu codificador de texto real.

### API de carregadores e adaptadores

Integrações próprias usam `amafloat.integration` em vez de importar `_model` ou as constantes de codificação do checkpoint. `cm.weights()` retorna descrições `WeightInfo` imutáveis: nomes, módulos, formas, dtypes original e de saída e pesos compartilhados. `CompressedCheckpoint(path).empty_state()` fornece tensores meta para detecção do modelo; `.state()` lê os tensores comuns enquanto `amafloat.load` é dono dos pesos comprimidos.

Envolva um callback de pesos decodificados com `weight_transform` para receber `WeightInfo` em vez de entradas do escalonador. `LoraFactor`, `LoraBranch` e `add_lora_branches` aceitam fatores decodificados junto da camada por `cm.set_factors`. Use `cm.profile_budget(callback)` para medir uma passada e depois aplicar seu orçamento de memória, `cm.baking` para inspecionar a recompressão e `cm.reset_weight(name)` para restaurar um placeholder descarregado após um carregador de modelo. Mantenha na integração os hooks e o estado de clones específicos dela. Tanto os nós do ComfyUI quanto o wheel do AmaFloat precisam incluir essa API; instalar só os nós não atualiza um wheel antigo.

Para um medidor de memória que captura uma referência antes da passada, use `cm.profile_budget(budget_factory=make_meter)`: o AmaFloat libera os pesos residentes antes de chamar `make_meter` e avalia o callback de orçamento retornado depois da passada.

<a id="reproduce"></a>

## 🔁 Reproduzir

SANA, pipeline completo ([`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)):

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

Metodologia:

- Os embeddings do prompt são calculados uma única vez, então só o denoiser e o VAE ficam na GPU: o codificador de texto Gemma 2 de 2.6B do SANA não cabe ao lado deles em 4 GB. Nas execuções do Wan o condicionamento é aleatório (o codificador UMT5-XXL de 11 GB não cabia no disco da máquina de teste), o que não muda o custo de um passo de remoção de ruído.
- A GPU é resfriada a ≤ 55 °C antes de cada execução, e as execuções BF16 e AmaFloat são intercaladas. A GPU do notebook perde ~5 % ao longo de 12 passos conforme esquenta, então os tempos por passo do Wan vêm de 12 passos consecutivos a partir de uma GPU resfriada, na mesma sequência para os dois.
- O checkpoint do SANA é a variante fp16 carregada como BF16: o pipeline BF16 é a referência.

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [Servidor](serving.md) · [🌐 Todos os idiomas](../README.md) · [ComfyUI](comfyui.md) ➡️
