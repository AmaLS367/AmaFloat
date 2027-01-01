🌐 [English](../../../README.md) · [Русский](../ru/README.md) · [简体中文](../zh-CN/README.md) · [日本語](../ja/README.md) · [한국어](../ko/README.md) · [Español](../es/README.md) · **Português (Brasil)** · [Français](../fr/README.md) · [Deutsch](../de/README.md) · [Italiano](../it/README.md) · [Türkçe](../tr/README.md)

**Visão geral** · [Linha de comando](cli.md) · [Servidor](serving.md) · [Difusão](diffusion.md) · [ComfyUI](comfyui.md) · [GPUs antigas](older-gpus.md) · [Quantização oculta](hidden-quantization.md) · [Qualquer largura de bits e 8 bits](varbit-and-8bit.md) · [Benchmarks de modelos](model-benchmarks.md) · [Benchmarks da comunidade](community-benchmarks.md)

> Esta página é uma tradução. Se houver diferença em relação ao [original em inglês](../../../README.md), vale o original.

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="Emblema do projeto AmaFloat">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Compressão sem perdas de pesos BF16 e runtime de inferência: pesos exatos bit a bit, ~33% menos VRAM, decodificação mais rápida</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://pypi.org/project/amafloat/"><img src="https://img.shields.io/badge/PyPI-pip%20install%20amafloat-3775A9?style=flat-square&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#vulkan-engine"><img src="https://img.shields.io/badge/Vulkan-1.2-AC162C?style=flat-square&logo=vulkan&logoColor=white" alt="Vulkan 1.2"></a>
  <a href="#metal-engine"><img src="https://img.shields.io/badge/Metal-3%20(Apple%20Silicon)-000000?style=flat-square&logo=apple&logoColor=white" alt="Metal 3"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <a href="https://modelscope.ai/profile/AmaLs367"><img src="https://img.shields.io/badge/ModelScope-Ready--to--run%20.amaf%20models-624AFF?style=for-the-badge" alt="AmaFloat models on ModelScope"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5: de notebooks com 4 GB até o Qwen3.5-9B em uma T4 de 16 GB, Qwen4-35B-A3B e Muse Glimmer 1.5 30B</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Experimente no navegador: pacote CUDA pré-compilado no Colab, compare BF16 e <code>--hz</code> em uma T4 gratuita</sub>
</p>

<p align="center">
  <a href="#quick-start">Início rápido</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#speculative-decoding">Especulativa e MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">Variantes de modelo</a> ·
  <a href="#diffusion">Difusão e ComfyUI</a> ·
  <a href="#speech">Fala</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">Servidor</a> ·
  <a href="older-gpus.md">GPUs antigas</a> ·
  <a href="#how-it-works">Como funciona</a> ·
  <a href="#roadmap">Roteiro</a>
</p>

O **AmaFloat** é um codec de compressão sem perdas e um runtime de inferência com vários backends para LLMs e modelos de difusão em BF16, escrito em Rust puro, CUDA, Vulkan e Metal: **saídas idênticas bit a bit, ~33% menos VRAM, decodificação mais rápida**.

Cada peso BF16 recebe só os bits de que seu expoente realmente precisa, em vez de 16 bits fixos. Os pesos ficam codificados com Huffman na VRAM e são decodificados na hora, em registradores, dentro do kernel GEMV, sem dados de calibração, sem perda de perplexidade e sem erro de quantização.

- 🎯 **BF16 sem perdas, exato bit a bit (~67% do tamanho).** Comprime os pesos para **66.9–67.7%** do tamanho BF16 em `.amaf` (CRC-32 por tensor; os arquivos são v3, e v4–v6 apenas quando a [quantização oculta](hidden-quantization.md), um delta em relação a um modelo base ou pesos quantizados empacotados exigem) com ida e volta **idêntica bit a bit por SHA-256**, sem perda de perplexidade e sem conjunto de calibração.
- 🚀 **Decodificação mais rápida, e modelos que não cabiam agora rodam em velocidade máxima.**
  - **RTX 5080 16 GB:** de **+16.8% a +27.2%** mais rápido em modelos de 4B–7B na VRAM (`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, economizando **2.0–3.7 GiB**), e de **×15.0 a ×27.1** em modelos de 8B–9B ao manter todos os pesos na VRAM em vez de transbordar (`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB:** o **Gemma 4 E2B** roda sem perdas a **42.5 tok/s** em `3144 MiB` (o BF16 precisa de `4384 MiB` só para os pesos e não cabe); o **LFM3-1.7B** roda **+23.3%** mais rápido no megakernel (`47.2 → 58.2 tok/s`) e **×16.7** mais rápido no `mistral.rs` ao manter todas as 24 camadas na GPU.
  - *Limite honesto:* modelos minúsculos de 0.6B podem ficar limitados pela ALU em GPUs muito rápidas ou com pouca ALU (`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4); os maiores ganhos aparecem em modelos de 1.7B+ ou sempre que a VRAM está apertada.
- ⚡ **Pilha completa de aceleração sem perdas.** A **decodificação especulativa (`--spec` / `--mtp`)** chega a **×2.5–×2.7** (`102 → 277 tok/s` em edições de código com Qwen3.5-0.8B, saída idêntica byte a byte), o **cache KV sem perdas (`--kvz`)** reduz a VRAM de KV para **0.77–0.81×**, e o **cache de especialistas MoE (`--expert-cache`)** roda os 114 GB do **Qwen4-35B-A3B** a **57.1 tok/s** (**×2.6**) com um orçamento de GPU de 32 GB.
- 🎨 **Difusão idêntica bit a bit no `diffusers` e no ComfyUI.** O `amafloat-torch` se encaixa sem mudanças e economiza **−280 MiB** no SANA 600M (`+0.7%` por passo em 2048²) e **−896 MiB** de VRAM de pico no Wan2.1 1.3B em uma placa de 4 GB, com orçamento adaptativo de VRAM (`set_budget`).
- 🗣️ **Fala em um notebook de 4 GB.** O Qwen3-TTS fala 10 idiomas pelo `amafloat-tts` ou pela API de fala da OpenAI; o modelo 1.7B roda a **1.8× tempo real** onde o BF16 não cabe ([mais](#speech)).
- 🌐 **Instalação em uma linha e ecossistema amplo.** `pip install amafloat` (Vulkan no Windows e no Linux), megakernel CUDA portátil (`sm_75+`), Metal 3 para Apple Silicon, servidor de API OpenAI / Ollama / Anthropic (`amafloat serve`), `mistral.rs --isq amaf` e codec `.amaf` em Rust puro (`amafloat-core`, sem dependências de ML ou GPU).

---

<a id="quick-start"></a>

## 🚀 Início rápido

Instale o [AmaFloat pelo PyPI](https://pypi.org/project/amafloat/) e abra um chat no terminal. Os wheels do PyPI trazem o motor **Vulkan** para **Windows x64** e **Linux x86-64 (glibc 2.39+)**: não é preciso compilador Rust nem toolkit CUDA (só um driver de GPU com Vulkan e o `curl`).

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Troque o exemplo por **qualquer ID de modelo compatível do Hugging Face, um atalho (`amafloat models`) ou um diretório local**. Na primeira execução a partir do Hub, o AmaFloat baixa pesos `.amaf` prontos, se existirem, ou baixa `.safetensors` BF16 e os comprime sem perdas, fragmento por fragmento, no cache local (`~/.amafloat/models`).

Digite uma mensagem e pressione Enter. Use `/clear` para começar uma nova conversa ou `/exit` para sair.

### Iniciar um servidor de API OpenAI / Ollama / Anthropic

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Aponte qualquer cliente OpenAI para `http://127.0.0.1:8080/v1` (o mesmo servidor também atende `/api/chat` do Ollama e `/v1/messages` da Anthropic).

> [!TIP]
> **Quer o megakernel CUDA (`--mtp`, `--offload`, `--bit-split`, várias GPUs, desempenho máximo em NVIDIA)?** Compile a partir do código com `cargo build --release -p amafloat-cli -p amafloat-engine`; veja [Compilar a partir do código](cli.md#source-builds).
>
> 🕰️ **Uma GTX 1060 ou outra placa mais antiga?** Veja o que cabe e como rodar: [GPU antiga, pesos em precisão total](older-gpus.md).
>
> 🧟 **Até Fermi roda.** Uma GT 730 de 2010, sem Vulkan nem CUDA, conversa a 18 tok/s com pesos BF16 em precisão total: [backend OpenGL](older-gpus.md#opengl).
>
> **[Guia do pacote CLI](cli.md)** · [Downloads ZIP avulsos](https://github.com/AmaLS367/AmaFloat/releases/latest) · [Guia de servidor e clientes](serving.md) · [vLLM](vllm.md) · [Texto para fala](speech.md) · [Difusão e ComfyUI](diffusion.md) · [Quantização oculta](hidden-quantization.md)

---

### Suporte a backends

| Backend | Status | Observações |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Compatível | Megakernel persistente (`amafloat-run` / `amafloat-serve`), decodificação especulativa (`--spec` / `--mtp` / `--dflash`; `--spec` / `--dflash` também no Vulkan) e `mistral.rs --isq amaf`. Uma única compilação roda em qualquer GPU NVIDIA a partir de Turing (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx) por meio de PTX `sm_75` (`sm_70` V100 não testada com CUDA 12). **Pascal** (GTX 10xx, P100) tem compilação própria: [`sm_60` com CUDA 12](older-gpus.md), 🧪 ainda não executada em uma GPU dessas. |
| **Vulkan** (`1.2`) | ✅ Compatível | É a base do `pip install amafloat` e dos ZIPs avulsos (`--backend vulkan` em AMD, Intel, NVIDIA): modelos tipo Llama, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, Qwen4 MoE com especialistas em memória visível ao host; BF16, `--hz`, `--kvz`, prefill em lote, snapshots ([detalhes](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ Compatível | Apple Silicon (`--backend metal`): mesmo motor e kernels MSL gerados (`ops.comp` → SPIR-V → MSL), todos os modelos e opções do Vulkan ([detalhes](#metal-engine)). Em um M3 Max, BF16 e `--hz` dão logits idênticos ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). Ainda sem ajuste de velocidade. |
| **OpenGL** (`4.3`) | ✅ Compatível | Linux, `--backend opengl`, build a partir do código: GPUs sem Vulkan e sem CUDA atual. Modelos tipo Llama em BF16 (sem `--hz`). Uma GT 730 da família Fermi roda o SmolLM2-135M a 18 tok/s ([guia](older-gpus.md#opengl)). Novo, feito para GPUs muito antigas. |
| **CPU** | ✅ Compatível | `mistral.rs --cpu --dtype bf16 --isq amaf` (~46% menos RAM com o `HgemvLayout` compartilhado), `amafloat-run --engine candle --cpu` e `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ Compatível | `amafloat-torch` (`crates/amafloat-torch`, `import amafloat`) + nós em [`comfyui/`](../../../comfyui) para `diffusers` / Wan2.1 / SANA ([detalhes](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 Benchmarks

Salvo indicação em contrário, as medições de GPU do mantenedor foram feitas em uma **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, ~172 GB/s de pico medido, limite de 40 W)**.

> [!TIP]
> **Meça na sua máquina:** rode `python3 scripts/benchmark.py` (GPU ou só CPU, um comando) e compartilhe o resultado. Todos os envios da comunidade: [docs/community-benchmarks.md](community-benchmarks.md).
>
> **Quer outro modelo?** [Peça a compressão ou os benchmarks](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml): basta digitar o nome do modelo.

### RTX 5080 16 GB (4B–9B): mais rápido na VRAM, ×15–×27 quando o BF16 transborda

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Benchmarks da comunidade na RTX 5080 16 GB: VRAM total e velocidade de decodificação, BF16 vs AmaFloat --hz, para Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B e Qwen3.5-9B" width="900">
</picture>

Decodificação gulosa com lote 1, 400 tokens, Windows 11 ([execuções da comunidade #4–#9](community-benchmarks.md#rtx-5080-4b-9b)):

| Modelo | Decodificação BF16 | Decodificação `--hz` | Ganho | VRAM Δ | Logits vs BF16 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | idênticos |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | idênticos |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(transborda)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(transborda)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(transborda)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### Compressão de pesos sem perdas (`.safetensors` → `.amaf`)

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="Pesos .safetensors BF16 comprimidos para .amaf: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, ida e volta idêntica bit a bit por SHA-256">
</p>

| Modelo | Tamanho BF16 | Tamanho `.amaf` | Proporção | Verificação de ida e volta |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Idêntico bit a bit (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Idêntico bit a bit |

Tabela completa de compressão em disco (até o **Qwen4-35B-A3B**: `113.647 → 76.309 GB`, **67.1%**; **Muse Glimmer 1.5 30B**: `59.553 → 40.126 GB`, **67.4%**): [docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk).

> [!TIP]
> **8 bits (`FP8` / `INT8`), larguras de bits arbitrárias (`1..=64`) e quantização oculta**: o `.amaf` aceita todos os dtypes do `.safetensors` (`~82.6%` em `FP8 E4M3`, `~88.3–89.0%` em `INT8`, CRC-32 por tensor; veja [docs/varbit-and-8bit.md](varbit-and-8bit.md)) e detecta automaticamente grades desquantizadas (`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`) e pesos BF16 guardados em F32 (economia de `57–71%` em checkpoints totalmente quantizados; veja [docs/hidden-quantization.md](hidden-quantization.md)). Arquivos que não precisam de codificação mais nova continuam v3.

<a id="mistralrs"></a>

### De ponta a ponta no `mistral.rs` (`--features cuda`, sem `flash-attn`)

Integrado como `IsqType::AmaFloat` (`--isq amaf`): comprime as projeções lineares e os embeddings compartilhados e recorre automaticamente ao `UnquantLinear` quando o formato ou o dtype não é compatível.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 ignoradas, CUDA Graphs ativo)

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="Qwen3.5-0.8B no mistral.rs: 512 MiB a menos de VRAM, 420 MiB a mais livres, contexto do cache KV 2.2–2.6x maior, decodificação 6.8% mais rápida">
</p>

| Métrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Diferença |
| :--- | :--- | :--- | :--- |
| **Ocupação de VRAM (inicialização)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **VRAM livre após a inicialização (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Orçamento automático do cache KV** | `48 MiB` (`4,096` tok) | `107–127 MiB` (`9,056–10,784` tok) | **×2.2–2.6 de contexto** |
| **Decodificação (`bench`, 128 tok @ d4, 3 iterações)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % mais rápido** |
| **Prefill / TTFT (`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (descompactação temporária) |
| **Prefill / TTFT (`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (descompactação temporária) |

#### LFM3-1.7B (`3.3 GB` em BF16: demonstração de encaixe em 4 GB de VRAM)

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="LFM3-1.7B em uma GPU de 4 GB: o BF16 descarrega 6 de 24 camadas na CPU, o AmaFloat mantém todas as 24 na GPU, decodificação 16.7x mais rápida">
</p>

| Métrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Diferença |
| :--- | :--- | :--- | :--- |
| **Cabe 100% em uma GPU de 4 GB (24/24 camadas)** | **Não** (`3439 MiB`, sobram `0 MiB` para KV) | **Sim** (`ISQ AmaFloat x154`, todas as 24 na GPU) | **Cabe em 4 GB** |
| **Ocupação de VRAM (24 camadas na GPU)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **VRAM livre após a inicialização** | `0 MiB` (não inicia com tudo na GPU) | `1345 MiB` (com `16 MiB` de KV / contexto `512`) | **+1345 MiB** |
| **Distribuição de camadas que funciona** | `18 GPU + 6 CPU` (offload automático) | `24 GPU + 0 CPU` | **Nenhum offload para a CPU** |
| **Decodificação (`bench`, 64 tok @ d4, 2 iterações)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 mais rápido** |
| **Prefill / TTFT (`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 mais rápido** |
| **Prefill / TTFT (`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 mais rápido** |

> [!NOTE]
> **Exatidão no `mistral.rs`**: os testes CUDA do `mistralrs-quant` verificam que `dequantize_w()`, o matmul cuBLAS com `M > 1` e `embedding_forward` são **idênticos bit a bit** ao BF16. A decodificação gulosa de fatos coincide palavra por palavra; continuações gulosas longas só podem divergir em logits quase empatados, por diferenças na ordem das somas FMA em BF16 entre o `hgemv` e o `gemv`/cuBLAS do `UnquantLinear`.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Qwen3.5-0.8B em Intel Core i5-11400H, 6C/12T)

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="Qwen3.5-0.8B na CPU: 46% menos RAM, mesma velocidade de decodificação">
</p>

Medido com `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` (`ISQ AmaFloat x187`); memória amostrada por `/proc/<pid>/status` (`--prompt-len 16 --gen-len 16`). De ponta a ponta, o `mistral.rs --cpu` corta a RAM em regime estável em **~46%** na mesma velocidade de decodificação (já no `amafloat bench` isolado, decodificar na hora troca velocidade, de `−79%` a `−84%` frente a um GEMV BF16 vetorizado AVX2+FMA limitado pela banda de memória, por pesos `~31%` menores; veja [os resultados de CPU da comunidade](community-benchmarks.md#cpu-results)).

| Métrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Diferença |
| :--- | :--- | :--- | :--- |
| **RSS em regime estável (carregado / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **RSS de pico no carregamento (`VmHWM`, transitório)** | `~3.88 GiB` | `~3.92 GiB` | Transitório durante a codificação ISQ |
| **TTFT / Prefill (`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % mais lento (descompactação temporária) |
| **Decodificação (`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Mesma velocidade de decodificação |

<a id="megakernel"></a>

### Megakernel persistente independente (`amafloat-run --hz`)

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="Benchmark anterior do megakernel independente com pesos codificados com Huffman"><br>
  <em>Execução anterior. A tabela abaixo usa a <a href="model-benchmarks.md#rtx-3050">suíte de benchmarks da RTX 3050</a>.</em>
</p>

Decodificação do Qwen3.5-0.8B, lote 1, BF16, RTX 3050 Laptop 4 GB (~172 GB/s de pico medido):

| Motor | tok/s | ms/token | Do teto de memória BF16 |
| :--- | :--- | :--- | :--- |
| referência candle | `58.1` | `17.2` | 51 % |
| kernels CUDA por operação + CUDA graph | `93.6` | `10.7` | 82 % |
| megakernel persistente (padrão do `amafloat-run`) | `101.9` | `9.81` | 89 % |
| **megakernel, pesos codificados com Huffman na VRAM (`--hz`)** | **`121.2`** | **`8.25`** | **Acima do teto BF16** |

- **Teto (roofline)**: 1.505 GB de pesos lidos por token / 172 GB/s = 8.75 ms; os estados DeltaNet somam ~36 MB de leituras e gravações `f32` por token (8.96 ms, dos quais o megakernel atinge 91%). Média de 3 rodadas intercaladas × 400 tokens, 2026-12-18.
- **Exatidão bit a bit e VRAM (`--hz`)**: logits e texto guloso de 400 tokens são idênticos bit a bit ao BF16; VRAM `1640 → 1192 MiB` (matrizes `1434 → 989 MiB` com o layout HZ2 padrão), **+19.0% de velocidade de decodificação** (`101.9 vs 121.3 tok/s` na [suíte de benchmarks](model-benchmarks.md#rtx-3050)).
- **Perplexidade no WikiText-2** (`wiki.test.raw`, 2047 tokens): `12.6243` megakernel, `12.6243` `--hz`, `12.6377` por operação, `12.6363` candle (`10.8164` em [model-benchmarks.md](model-benchmarks.md#rtx-3050) pontua os primeiros 1023 tokens).

---

### Modelos compatíveis (CUDA, Vulkan e Metal)

Um único motor roda todas as principais arquiteturas de pesos abertos (BF16, `--hz` (comprimido na VRAM), `--kvz` (cache KV comprimido) e prefill em lote) com logits idênticos bit a bit ao BF16 (Dory 2.0: `--hz` e prefill em lote no CUDA, ainda sem `--kvz`):

| Família | `model_type` | Principais características da arquitetura | Destaques medidos |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm (incl. RMSNorm agrupada), GQA, RoPE (`default` / `linear` / `llama3`), viés q/k/v e norma q/k opcionais, janela deslizante, SwiGLU, `K % 256 ≠ 0` nativo | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B (`10344 MiB`) e Qwen3-8B (`11528 MiB`) cabem sem perdas |
| **Qwen3.5** | `qwen3_5*` | Híbrido de Gated DeltaNet + atenção com porta, cabeça MTP opcional (`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Camadas Qwen3.5 com um trecho executado duas vezes por token (pesos compartilhados, caches próprios por passagem), dois fluxos residuais misturados por hiperconexões, RoPE YaRN, cabeça MTP opcional (`--mtp`) | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `8.3 tok/s` em `12754 MiB` (o BF16 não cabe); mesmo token guloso do código do próprio modelo em 64 de 64 passos |
| **Dory 2.0** | `dory2` | Híbrido em loop: 24 de 52 camadas de bloco único rodam até 4 vezes por token (pesos compartilhados, estados próprios por passagem), blocos Gated DeltaProduct, de atenção e MLP ReLU², modulação por passagem. CUDA, uma GPU; ainda sem `--kvz` nem decodificação especulativa | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, logits idênticos bit a bit (`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | Convolução curta com porta (largura ≤ 8), porta sigmoide de atenção por cabeça, camadas com rotação parcial e janela deslizante, normas sanduíche | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4 (denso)** | `gemma4` | GeGLU, normas sanduíche, RMSNorm q/k/v, atenção deslizante (`head_dim 256`) + global (`head_dim 512`, RoPE proporcional), KV compartilhado, entradas por camada em RAM fixada do host, softcap de logits | **RTX 3050 4 GB:** **Gemma-4-E2B-it** `42.5 tok/s` em `3144 MiB` (o BF16 precisa de `4384 MiB` de pesos e não cabe)<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | `qkv_proj` / `gate_up_proj` fundidas, rotação parcial, LongRoPE (fatores curtos/longos), `head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, logits idênticos bit a bit |
| **Nanbeige 4.3** | `nanbeige` | Camadas Llama em loop (`num_loops` passagens/token, pesos compartilhados, cache KV por passagem) | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB` (`−2.2 GB`), logits idênticos bit a bit |
| **Qwen4 MoE** | `qwen4_moe*` | 40 camadas (DeltaNet + atenção esparsa QSA), 4 fluxos de hiperconexão, 256 especialistas roteados (top 8), embeddings de n-gramas | **L40S (orçamento de 32 GB):** **Qwen4-35B-A3B** `57.1 tok/s` com `--expert-cache` (**×2.6** vs alocação estática) |
| **Muse Glimmer 1.5** | `muse_glimmer` | 52 camadas densas (RoPE com janela deslizante + NoPE global, 3:1), porta sigmoide de atenção por canal, normas q/k sem pesos, normas sanduíche `(1 + w)`, embeddings normalizados, hidden 6656, multiplicador de logits + softcap | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** `17.6 tok/s` em `38551 MiB` (o BF16 precisa de `54747 MiB` e não cabe)<br>**A100 80 GB:** BF16 `25.8` vs `--hz` `24.7 tok/s`, `−16064 MiB` |

Todos os números de RTX 3050, T4 e L40S lado a lado: [docs/model-benchmarks.md](model-benchmarks.md).

<details>
<summary><strong>Detalhes de implementação do megakernel e limites atuais</strong></summary>

- **Layout de fluxos v2 (HZ2, padrão) + prefetch `L2::128B`**: o megakernel CUDA decodifica as linhas em pares (para a frente + para trás a partir da mesma região, cada par com sua própria altura) e usa dicas de prefetch `L2::128B` em `sm_75+` (`HZ_L2B=0` desativa). Em relação à v1 (`AMAF_HZ2=0`), os pesos encolhem ~2% (Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) e carregam ~9% mais rápido com logits idênticos bit a bit; na T4, com Qwen3-4B `--hz`, o `L2::128B` reduziu as leituras de DRAM `7.87 → 7.49 GB/tok` (`26.3 → 26.8 tok/s`). Veja [research/hz2/README.md](../../../research/hz2/README.md).
- **`K % 256 ≠ 0` nativo** (SmolLM2 hidden 960, Qwen2.5 hidden 896): o `HgemvLayout` numera em sequência os blocos de 8 valores e gira as faixas para não armazenar preenchimento de zeros (`mega_hz_anyk`). O motor estima as janelas de decodificação e escolhe K nativo ou preenchido com zeros (`AMAF_HZ_KPAD=0/1` força a escolha): o Qwen2.5-0.5B usa o nativo (verificação anterior, preenchido vs nativo: `147.7 → 158.2 tok/s`, `870 → 806 MiB`; suíte atual: `174.3 tok/s`, `776 MiB`); o SmolLM2 continua preenchido.
- **Atenção da decodificação em blocos ociosos**: quando há menos cabeças do que blocos do megakernel, as chaves de cada cabeça são divididas entre vários blocos, no mesmo número de partes com e sem `--kvz` (o arredondamento das somas depende disso). Qwen3-0.6B com ~3.6k de contexto: `13.5 → 11.0 ms/token`.
- **Ainda sem suporte**: variantes Gemma 4 MoE / `attention_k_eq_v`, `head_dim` diferente de 64 / 96 / 128 / 256 (mais 512 para a atenção global do Gemma 4), RoPE `yarn` em modelos tipo Llama, `hidden_size > 4096`, pesos de 8 bits e `--no-mega` em modelos tipo Llama.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ Decodificação especulativa (`--spec`) e MTP (`--mtp`)

O megakernel CUDA inclui um **caminho de verificação de T tokens (`SPEC_T = 4`)** para modelos tipo Llama, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer e Qwen4 MoE (BF16, `--hz`, `--kvz` e split-K). Cada GEMV lê ou decodifica seus pesos uma única vez para todos os tokens candidatos e mantém a ordem exata das somas da decodificação, de modo que **a saída gulosa continua idêntica byte a byte** à decodificação comum. O `amafloat-serve` especula também em **requisições com amostragem**: cada token é sorteado dos logits exatos e um rascunho só conta se for o token sorteado, então a mesma semente dá o mesmo texto.

- **`--spec` (busca no prompt)**: rascunhos de n-gramas sem custo a partir do contexto atual, com recuo EMA automático quando a aceitação é baixa. Funciona em todos os modelos compatíveis, menos o Dory 2.0.
- **`--mtp` (previsão de vários tokens, Qwen3.5 e SenseNova-Loop)**: carrega a cabeça `mtp.*` embutida no modelo (implica `--spec`; BF16 e `--hz`, não `--kvz`) para rascunhar continuações de vários tokens em texto livre, resumos e código.
- **`--dflash <dir>` (modelo de rascunho DFlash 2)**: roda, no CUDA ou com `--backend vulkan`, um gerador de rascunhos por difusão em blocos [DFlash 2](https://github.com/z-lab/dflash) (p. ex. [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), como `.amaf` ou `.safetensors`) ao lado de um modelo alvo tipo Llama, Muse Glimmer ou Qwen4 (p. ex. [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant); estes dois em uma só GPU; o modelo de rascunho usa o embedding e o `lm_head` do próprio alvo, e com `--hz` a maioria das matrizes dele continua comprimida no CUDA); ele lê os estados ocultos do alvo no megakernel e rascunha um bloco de 7 tokens, dos quais a verificação de 4 tokens confere 3 (implica `--spec`; BF16 e `--hz`, não `--kvz`).
- **`--assistant <dir>` (assistente do Gemma 4)**: o pequeno modelo de rascunho do Google ([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)) junto ao Gemma 4 em uma GPU CUDA. Ele atende ao próprio cache KV do alvo, leva cerca de 0.4 ms por rascunho, e sua confiança decide se um passo verifica 0, 1 ou 3 rascunhos (implica `--spec`; BF16 e `--hz`, não `--kvz` nem `--bit-split`).

Medido na **RTX 3050 Laptop (4 GB)**, decodificação gulosa, **saída idêntica byte a byte**:

| Modelo e modo | Carga de trabalho | Base | Especulativa | Ganho |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Edição de código | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | Lista repetida | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | Edição de código / Lista repetida | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Edição de código | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | Edição de código | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | História / Resumo / Código / Edição de código | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | História / Resumo / Código / Edição de código | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **até ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | História / Explicação / Código | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

**Requisições com amostragem** pelo `amafloat-serve` na mesma GPU (`top_p 0.95`, até 300 tokens, uma execução cada, **o mesmo texto que sem especulação**):

| Modelo e modo | Tarefa | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | História | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | Código | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | Edição de código | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | História | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | Código | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | Edição de código | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | História | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | Código | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | Edição de código | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**Nanbeige4.3-3B em uma T4** (`.amaf`, 400 tokens), busca no prompt e DFlash 2 medidos separadamente contra a decodificação comum:

| Alvo | Carga de trabalho | Comum | `--spec` (busca no prompt) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | Chat / Código / Matemática | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | Chat / Código / Matemática | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

Detalhes, custos por ciclo e o teste de verificação de 8 tokens: [Nanbeige4.3-3B com DFlash 2](model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # requisições de API gulosas e com amostragem
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ Menos da metade da VRAM para os pesos, mesma saída (`--bit-split`)

O `--bit-split` mantém na VRAM só os bits superiores de cada peso, **43–44 % do tamanho BF16**, e move os outros bits para a RAM do host. O modelo truncado na VRAM rascunha os próximos tokens, e depois o modelo exato confere todos em uma passagem. Cada token vem dos pesos exatos, então a saída gulosa é **idêntica bit a bit** à de uma execução normal.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | Modo | Pesos na VRAM | VRAM de pico | Decodificação | Idêntico bit a bit |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | não cabe | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | não cabe | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **Como ler os números:** com a mesma VRAM de pico, o Qwen3-0.6B decodifica **×2.2 mais rápido** do que com `--offload` via PCIe, porque uma viagem pelo barramento confere até 12 tokens. Nesses prompts, 77–97 % dos rascunhos estavam certos; um errado custa tempo, nunca exatidão.
- **Quando usar:** quando o modelo não cabe com `--hz`. Se couber, `--hz` é mais rápido.
- **Ainda menos VRAM:** o `--bit-split grid` mantém na VRAM uma grade grosseira dos pesos, **34 % do tamanho BF16** (`grid-small`: 30–31 %), com a mesma saída exata. O Qwen3-0.6B tem pico de `1126 MiB` e decodifica a 65 tok/s, o Gemma 4 E2B a `1930 MiB` e 21 tok/s: 15–18 % mais lento que o `--bit-split` nas mesmas execuções, com 40 % mais RAM do host ([números](cli.md#smaller-still---bit-split-grid)).
- **💎 Gemma 4 E4B em um notebook de 4 GB:** 8.7 GiB de pesos BF16 rodam com `--bit-split grid` a 10.4 tok/s, com 3.0 GiB de RAM do host travada em páginas ([números](cli.md#smaller-still---bit-split-grid)).
- **Quanto custa:** isso move bits, não comprime melhor. A RAM do host guarda meio byte por peso, travado em páginas: `284 MiB` para o Qwen3-0.6B, `1.1 GiB` para o Gemma 4 E2B. Os prompts levam cerca de 1.4× o tempo do BF16.
- **No servidor de API:** amostragem, saída estruturada, chamadas de ferramentas e logprobs funcionam, com as respostas do servidor BF16 para a mesma semente. O rascunho adivinha com uma cópia do amostrador da requisição: o Qwen3-0.6B dá 80 tok/s no modo guloso, 59–69 com temperatura 0.6 e 45 com 1.0.
- **Escopo:** uma GPU CUDA, uma requisição por vez, todos os modelos densos: os só de atenção, LFM3, Qwen3.5 e os em loop Nanbeige, SenseNova-Loop e Dory 2.0. O Qwen4 MoE tem `--expert-cache` no lugar. Em uma T4, o Dory 2.0 4B ocupa 2665 MiB de pesos com `grid` em vez de 7666 ([números](cli.md#bit-split-recurrent)). Combinações sem suporte param com um erro. Detalhes: [docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong>Como o <code>--bit-split</code> funciona</strong></summary>

- **Na VRAM:** o sinal, o expoente e os 3 bits superiores dos 7 da mantissa. O sinal e os bits altos do expoente são codificados com Huffman, como no `--hz`. O rascunho preenche os bits que faltam com o meio do intervalo deles.
- **Na RAM do host:** os 4 bits baixos da mantissa. Para uma verificação, eles vão à GPU em blocos, são unidos aos bits da VRAM formando os pesos BF16 originais, usados e descartados.
- **Exato por construção:** a verificação roda os kernels BF16 com a mesma ordem de soma de uma execução normal, então os logits coincidem bit a bit, e não só os tokens.
- **Conferido:** todo padrão de bits BF16 sobrevive à divisão; tokens e todos os logits comparados em cinco modelos reais e em modelos sintéticos com muitos rascunhos rejeitados. O Gemma 4 E2B foi comparado com `--hz`, já que seus pesos BF16 não cabem. O Gemma 4 E4B não foi comparado com uma execução de referência; ele usa o mesmo código.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 MoE grandes em hardware de consumo: Qwen4-35B-A3B

O **Qwen4-35B-A3B** (40 camadas, 256 especialistas roteados top-8, embeddings de n-gramas) ocupa **114 GB em BF16** (`76.3 GB` como `.amaf` em disco). O AmaFloat mantém as camadas compartilhadas na VRAM, transmite da RAM do host via PCIe só os 8 especialistas ativos por camada e, com **`--hz`**, comprime os especialistas roteados para **73%** (`61440 → 44920 MiB`), cortando **17 GiB** de RAM do host e acelerando a decodificação em **+45%** (`15.3 → 22.3 tok/s`) com um orçamento de GPU de 32 GB (`--expert-vram 24000`).

Adicionar **`--expert-cache`** transforma o orçamento de VRAM dos especialistas em um cache dinâmico de especialistas quentes via DMA: **89.8%** das seleções de especialistas são atendidas pela VRAM, levando a decodificação a **`57.1 tok/s` (×2.6)** com saída idêntica. No CUDA cada especialista é guardado uma única vez, na VRAM ou na RAM do host: **`22217 MiB`** de RAM do host com esse orçamento em vez de `44920 MiB`, por cerca de 2% da velocidade. Com todos os especialistas na RAM do host, o modelo roda em apenas **`4129 MiB` de VRAM** (`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B em uma L40S: RAM do host usada pelos especialistas roteados e velocidade de decodificação para as alocações de especialistas em BF16 e --hz" width="900">
</picture>

Benchmarks completos de alocação e prefill: [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 O mesmo modelo em um notebook de 4 GB

Em uma **RTX 3050 de 4 GB com 16 GB de RAM** os especialistas são transmitidos do SSD NVMe, os mais usados ficam em cache na RAM e na VRAM e os da próxima camada são lidos antes: **cerca de 7 tok/s**, sem quantização (compilação CUDA a partir do código-fonte).

```bash
python3 scripts/run_qwen4.py   # escolhe as configurações para sua GPU e RAM
```

Funcionamento, medições e limites: [docs/i18n/pt-BR/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 Vídeo com som no mesmo notebook

**MiniMax H3 pruned** e seu codificador de texto de 32B, **91.7 GB em BF16**, criam um clipe de 5 segundos com som (960×544) em **cerca de 11 minutos** no ComfyUI: sem quantização, com uma turbo LoRA de 4 passos e os pesos lidos do SSD. Fluxo de trabalho e medições (em inglês): [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ Cache KV sem perdas (`--kvz`)

O `--kvz` comprime as linhas K e V do cache **com exatidão bit a bit** na hora (`1.5 × head_dim + 8` bytes por linha em vez de `2 × head_dim` → **0.77–0.81×** da VRAM de KV; 0.84× no Muse Glimmer), com uma reserva de transbordo sob demanda para os raros valores atípicos. Compatível com **CUDA, Vulkan e Metal** em modelos tipo Llama, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer e Qwen4 (não no Dory 2.0).

| Modelo | Contexto | Cache KV (BF16 → `--kvz`) | Proporção | Impacto na decodificação | Reserva de transbordo |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok` (~3.9k de contexto) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%` (`27.18 → 27.19 ms/tok`, ~3.9k de contexto) | `0.05 MiB` |

<details>
<summary><strong>Como o <code>--kvz</code> funciona e detalhes por modelo</strong></summary>

- Cada linha guarda um byte de sinal + mantissa e um código de expoente de 4 bits relativo ao maior expoente da linha, mais um cabeçalho de 8 bytes com até 3 expoentes de escape; linhas com mais escapes vão sem compressão para uma reserva de transbordo que cresce sob demanda (um bloco de prefill que fica sem espaço é refeito após o crescimento).
- O prefill em lote grava um cache idêntico bit a bit ao BF16. A atenção da decodificação busca e decodifica cada linha K/V uma vez por par de cabeças de consulta GQA e divide as chaves entre blocos. Desde a 0.3.0 a divisão é a mesma com e sem `--kvz`, então os logits são idênticos bit a bit; antes disso a ordem das somas podia diferir (`|ΔPPL| ≤ 0.2%`).
- Com `8192` de contexto na RTX 3050, o Qwen3.5-0.8B (`head_dim 256`, `0.77×`) cai `96 → 74 MiB` e decodifica `12.66 → 11.15 ms/tok` com ~6.7k tokens (o KVZ divide as chaves entre blocos ociosos). No Qwen4 (também com `--kv-host`), a QSA grava e decodifica só as linhas KVZ selecionadas.

</details>

---

<a id="cachez"></a>

## 💬 Cache de conversas comprimido (`--cachez`)

O `amafloat-serve` guarda conversas anteriores na RAM do host, então voltar a uma delas dispensa o prefill. O `--cachez` as armazena **com exatidão bit a bit em cerca de ⅔ do espaço**: o `--cache-ram` comporta 1.5× mais conversas, e uma conversa restaurada continua com os mesmos tokens e logits. Ele comprime linhas KV e estados recorrentes (Gated DeltaNet, convoluções curtas) em todos os motores com cache de conversas: CUDA, Vulkan e Metal.

| RTX 3050 Laptop, i5-11400H | Conversa em cache | RAM por conversa (normal → `--cachez`) | Proporção | Decodificação | Tempo extra para trocar de conversa |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (DeltaNet + atenção) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B** (só atenção) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **O que comprime:** linhas KV para **0.65×**, estados Gated DeltaNet (18 MiB por conversa do Qwen3.5-0.8B, por mais curta que seja) para **0.73–0.74×**.
- **Quanto custa:** uma conversa salva é comprimida em segundo plano, em threads de baixa prioridade, e pode ser restaurada antes de terminar. Ao voltar a uma conversa, só resta esperar a descompressão. O primeiro meio segundo de uma resposta após a troca, enquanto a conversa anterior é comprimida, pode decodificar até 3 % mais devagar (a tabela mostra exatamente essa parte: 48 tokens). Até serem comprimidas, no máximo duas conversas salvas ocupam o tamanho total além do `--cache-ram`.
- **Com `--kvz`:** os dois funcionam juntos, então a conversa ativa ocupa menos VRAM e as salvas, menos RAM. As linhas `--kvz` são salvas como linhas comuns e codificadas de novo ao restaurar. No Qwen3.5-0.8B, voltar a uma conversa de 1.0k–2.7k tokens leva 0.10–0.13 s com os dois.
- **Conferido:** SHA-256 de cada estado após salvar → comprimir → restaurar, e todos os logits de uma execução gulosa de 200 tokens no Qwen3.5-0.8B com dez remoções no meio, em BF16 e `--hz`, com e sem `--kvz`.

<details>
<summary><strong>Como o <code>--cachez</code> funciona</strong></summary>

- **Linhas KV:** o expoente relativo à média do canal, o sinal relativo ao habitual do canal e o bit superior da mantissa são codificados com rANS; o contexto é a forma da distribuição do canal. Os outros seis bits da mantissa parecem aleatórios e são guardados como estão.
- **Estados DeltaNet:** um estado é uma soma decrescente de produtos externos e, em algumas camadas, fica perto de posto baixo. Cada matriz 128 × 128 é guardada como fatores de posto baixo quantizados mais a distância inteira exata até cada valor, ou como expoentes previstos a partir de escalas de linha e coluna, o que for menor.
- **Segurança:** cada parte leva um CRC-32. Se algum não bater, o servidor descarta essa entrada e processa o prompt de novo.
- **Não na VRAM:** os estados ativos ficam sem compressão. Um formato de tamanho fixo economizaria cerca de 2 MiB de um modelo de 1.5 GB, e o kernel atualiza o estado no lugar, então um valor que não coubesse não poderia ser recuperado.

</details>

---

<a id="variants"></a>

## 🧬 Variantes de modelo (`--base`, `--variant`)

Uma cópia editada de um modelo (abliteração e outras edições de posto baixo) não custa quase nada em disco e ocupa uma fração do modelo na VRAM. As duas são **exatas bit a bit**: o delta restaura o `.safetensors` derivado byte a byte.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | Sem variantes | Com variantes |
| :--- | ---: | ---: |
| Segundo modelo em disco | `3.458 GB` | **`17.2 MB`** |
| Pesos dos dois na VRAM (`--hz`) | `4500 MiB` (não cabe em 4 GB) | **`2805 MiB`** |
| Decodificação, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **Disco:** tensores iguais aos da base são referências; uma matriz editada é guardada como um par de fatores de posto 1 mais a correção exata por peso. Aqui 242 dos 286 tensores são idênticos e 44 são deltas; a codificação leva 13 s.
- **VRAM:** tensores idênticos são carregados uma única vez; só as matrizes editadas ganham sua própria cópia comprimida. Os kernels não mudam, e a saída da variante é igual à da execução do próprio modelo derivado.

> [!NOTE]
> Um delta compensa quando a edição é de posto baixo. Um fine-tuning comum muda cada peso de forma independente, então `compress --base` guarda esses tensores como de costume. O `--variant` é para o LFM3 no megakernel CUDA, sem `--kvz`, `--spec`, `--parallel` ou `--gpus`.

---

## 🧩 LoRA, DoRA e Heretic em modelos comprimidos (`amafloat mod`)

Aplique pesos LoRA, rsLoRA, DoRA, IA³, Heretic, delta ou de substituição a um modelo `.amaf` sem desempacotá-lo: mesclados em um
modelo novo, ou como uma sobreposição ao lado dele.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

Os pesos que a modificação não toca mantêm os bits exatos, e uma sobreposição dá os mesmos bits que uma mesclagem.
Guia e medições: [docs/modifications.md](modifications.md).

---

<a id="diffusion"></a>

## 🎨 Modelos de difusão: `diffusers` e ComfyUI

O **`amafloat-torch`** mantém codificados com Huffman na VRAM os pesos BF16 de qualquer camada `Linear`, `Conv` ou `Embedding` do PyTorch (~69% do BF16) e pré-carrega e decodifica cada grupo em um fluxo CUDA paralelo logo antes da execução, produzindo **latentes idênticos bit a bit e PNGs idênticos byte a byte**. Use **`set_budget()`** para manter as camadas mais usadas decodificadas em BF16 sempre que a VRAM livre permitir.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: pesos do denoiser na VRAM e VRAM de pico durante a geração, BF16 vs AmaFloat, para SANA 600M no diffusers e Wan2.1 1.3B no ComfyUI" width="900">
</picture>

| Carga de trabalho (RTX 3050 4 GB) | VRAM do denoiser | VRAM de pico | Custo extra por passo | Saída vs BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%` (`+0.7%` em 2048²) | **PNG idêntico byte a byte** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%` (`+1.0%` com orçamento de 768 MiB) | **Latentes idênticos bit a bit** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

API completa do `diffusers`, `save`/`load`, nós do ComfyUI e curvas de velocidade por orçamento: [docs/diffusion.md](diffusion.md) e [comfyui/README.md](comfyui.md).

<sub>🎨 Vários LoRAs ao mesmo tempo, guardados com compressão sem perdas e sem gastar VRAM com os inativos: <a href="diffusion.md#lora">Multi-LoRA</a> (a partir do <code>amafloat-torch</code> 0.3.0).</sub>

### Instalar os nós do ComfyUI

Um comando na pasta do ComfyUI, nada para compilar ([Windows portátil](comfyui.md#-install), [guia ilustrado](comfyui.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### Checkpoints da comunidade para o ComfyUI

[GavChap](https://github.com/GavChap) converteu para AmaFloat o [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) e o [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors), do OpenMOSS-Team. Cada checkpoint tem 7.00 GB em vez de 10.16 GB (31.18% menor).

Nos testes de GavChap, o SFT gerou imagens idênticas pixel a pixel à referência BF16, com e sem LoRAs. Veja o [cartão do modelo](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat) para instruções de instalação e detalhes da verificação.

---

<a id="speech"></a>

## 🗣️ Texto para fala: Qwen3-TTS

**`amafloat-tts`** e **`/v1/audio/speech`** no `amafloat-serve` falam 10 idiomas com o [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts), mais rápido que em tempo real em um notebook de 4 GB. Os pesos continuam codificados com Huffman na VRAM. **O modelo 1.7B não cabe em 4 GB em BF16; comprimido, roda ali a 1.8× tempo real.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: pesos na VRAM e velocidade do Qwen3-TTS, BF16 e AmaFloat" width="900">
</picture>

| Modelo (RTX 3050 4 GB) | Pesos na VRAM | Velocidade, × tempo real | Primeiro áudio | Saída em relação ao BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 vozes prontas | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **Áudio idêntico byte a byte** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, uma voz pela sua descrição | BF16 não cabe → `1982 MiB` | `1.8` | `414 ms` | **Áudio idêntico byte a byte** (T4) |

Também prontos: [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat), com as 9 vozes e instruções de estilo, e [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) e [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat), que **copiam uma voz de uma gravação curta** (`--ref-audio`).

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 Ouvir nas páginas dos modelos](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · Vozes, opções do servidor e comparação com o original: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code> (0.4.0 ou mais recente) instala o <code>amafloat-tts</code> para Vulkan no Windows e no Linux. Mais rápido em NVIDIA no Linux: os programas CUDA de <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a>, que precisam das bibliotecas do CUDA 13.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 Backends multiplataforma: Vulkan e Metal

### Motor Vulkan (`amafloat-run --backend vulkan` / `pip install amafloat`)

Roda a lista de operações do motor rápido em GPUs **AMD, Intel e NVIDIA** com a mesma ordem de soma GEMV para BF16 e `--hz`, então os logits são idênticos bit a bit. Suporta modelos tipo Llama, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4 (denso), Muse Glimmer 1.5 e Qwen4 MoE (`--expert-vram`, `--expert-cache`, `--kv-host`), além de `--kvz`, prefill em lote e snapshots de conversas.

| Modelo (RTX 3050 Laptop, Vulkan) | Decodificação BF16 | Decodificação `--hz` | Prefill em lote (`~2.3k` tok) | vs referência na CPU (200 passos) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B** (só `--hz`) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | máx. \|Δlogit\| 0.94 (vs CUDA) |
| **Qwen4 MoE** (teste de 6 camadas) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Detalhes técnicos do motor Vulkan e requisitos do dispositivo</strong></summary>

- **Modelo de execução**: cada operação de um token é um dispatch de computação (`shaders/ops.comp`, que lê uma tabela de operações por endereços de buffer do dispositivo), gravado uma vez em um buffer de comandos com barreiras entre os dispatches. Na RTX 3050 o megakernel CUDA continua mais rápido (`127/147` vs `112/116` no Qwen3-0.6B, BF16/`--hz`), porque as barreiras entre dispatches deixam a GPU ociosa entre as operações.
- **Prefill em lote**: os prompts rodam em blocos de até 256 tokens (`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, crescimento gradual dos buffers a partir de 16 tokens com recuo automático, cache LRU de grafos com 16 entradas, `AMAF_VK_PREFILL=0` desativa). Na Intel UHD (TGL) o prefill acelera `10 → 28 tok/s` (534 tokens). Um prompt processado em lote arredonda de forma diferente de um token a token: quando o BF16 não tem mais VRAM para lotes e o `--hz` tem, os logits podem diferir; com `AMAF_VK_PREFILL=0` nos dois eles são idênticos bit a bit.
- **`--kvz` e snapshots**: KVZ idêntico bit a bit (`Gemma 4 E2B` com `--ctx 2048`: KV `36 → 27.6 MiB`; `Qwen3-0.6B` com 300 tokens: 109 KB de transbordo). Os snapshots funcionam em todos os modelos, também com `--kvz`.
- **Requisitos**: Vulkan 1.2 com buffer device address, scalar block layout, armazenamento de 16 bits, `shaderInt64` e subgrupo de tamanho 32 (wave64 roda como dois grupos de 32 faixas). É preciso `glslc` para compilar (`GLSLC=path`). `lavapipe` não é compatível. Na AMD funciona, mas ainda sem ajuste fino: relatos de um Strix Halo na [#25](https://github.com/AmaLS367/AmaFloat/issues/25) e de uma Radeon RX 9070 na [#48](https://github.com/AmaLS367/AmaFloat/issues/48). A Intel UHD (TGL) roda corretamente (`0.2 tok/s` no Gemma 4 E2B).
- **Validação**: `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan` (espelhado em `.github/workflows/vulkan-hw.yml`).

</details>

<a id="metal-engine"></a>

### Motor Metal (`amafloat-run --backend metal`)

> [!NOTE]
> Desenvolvido sem Mac: o MSL 3.0 gerado é testado em um emulador na CPU e o código host do Metal é compilado para `aarch64-apple-darwin`. As primeiras execuções em hardware real (M3 Max, Qwen3-0.6B e Qwen3-8B) dão logits idênticos para BF16 e `--hz`; o `--hz` economiza 28–30% da memória dos pesos, mas decodifica a 35–42% da velocidade do BF16 ([resultados](../../community-benchmarks.md#12-apple-m3-max)). Benchmarks e ajustes são bem-vindos!

Compartilha exatamente o mesmo motor em Rust (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) sobre a API `device.rs` do `amafloat-gpu`, com `ops.comp` compilado em tempo de build (`glslc` → `spirv-cross --force-temporary` → MSL 3.0). Em Apple Silicon com memória unificada, todos os buffers usam armazenamento compartilhado (especialistas do Qwen4 sem cópia, `--kv-host` e área temporária do prefill). Suporta todos os modelos e opções do Vulkan (`--hz`, `--kvz`, prefill em lote, snapshots, `amafloat-serve`).

| Verificação do caminho Metal (emulador MSL na CPU) | vs referência (teacher forcing) | BF16 vs `--hz` | KVZ vs KV comum |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | máx. \|Δlogit\| 0.28 (ref. CPU), saída gulosa idêntica | idêntico bit a bit | idêntico bit a bit |
| **Qwen3.5-0.8B** | máx. \|Δlogit\| 0.47, saída gulosa idêntica | idêntico bit a bit | idêntico bit a bit |
| **Gemma 4 E2B** `--hz` | máx. \|Δlogit\| 0.63 vs megakernel CUDA | — | — |
| **Qwen4 MoE** (teste de 6 camadas) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | idêntico bit a bit | — |
| **Suíte sintética de 2 camadas** (Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | Suíte completa do `cargo test` (`KVZ`, `--kv-host`, `--expert-cache`, recuo do prefill, snapshots) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Notas sobre o emulador Metal e a compilação no macOS</strong></summary>

- A memória threadgroup é de 32 KB nas GPUs da Apple (uma entrada de matriz preparada como bf16 cabe até `K` = 15360; as mais largas, como a MLP do Muse Glimmer 30B, são preparadas na memória do dispositivo). `AMAF_MTL_CORES` substitui o número estimado de núcleos da GPU; `AMAF_MTL_U64=1` escolhe builds com fluxo de 64 bits.
- Verificação com o emulador de CPU no Linux: `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### Kernels de GPU independentes (`amafloat-gpu`)

O conjunto de kernels do `mistral.rs` (`hgemv` + viés, `dequant_bf16`, `gather_rows`) e o `hgemv8` de 8 bits (`LB = 8 / 10 / 12`), implementados em computação Vulkan (GLSL → SPIR-V) e Metal (MSL) com paridade exata bit a bit com o `reference.rs`.

`gpu-bench` (Vulkan, RTX 3050 Laptop, matrizes da camada 0 do Qwen3.5-0.8B: Huffman vs BF16 comum):

| Matriz | BF16 | Huffman (Vulkan) | Ganho no Vulkan | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us` (`71.5 us` com `--gps 32`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong>Comandos do <code>amafloat-gpu</code> e notas de hardware</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- Verificado exato bit a bit na RTX 3050 (réplica FTZ) e na iGPU Intel UHD (TGL) (`DenormPreserve`). A Intel UHD roda ~10× mais devagar que o BF16 por causa de spills de registradores em SIMD32 (333 spills).
- 8 bits (`LB = 10`, padrão para FP8 / INT8): x0.58–0.62 vs 8 bits comum no Vulkan (x0.45 com `LB = 12`); CUDA x0.67–0.79. `AMAF_VK_STATS=1` imprime estatísticas do pipeline.

</details>

---

<a id="how-it-works"></a>

## ⚙️ Como funciona

Cada valor BF16 é formado por um **byte alto de 8 bits** (sinal + os 7 bits superiores dos 8 do expoente, muito enviesado em redes neurais treinadas) e um **byte baixo de 8 bits** (último bit do expoente + 7 bits de mantissa, com entropia quase uniforme).

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

No `mistral.rs` (`AmaFloatLayer`), os pesos ficam comprimidos na VRAM e cada operação segue seu próprio caminho:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Mergulho técnico: layout na GPU, decodificação em registradores, prefill em lote e verificação especulativa</strong></summary>

- **Layout (`crates/amafloat-core/src/hgemv.rs` e `hgemv2.rs`)**: Huffman canônico no byte alto (`≤ 8` bits → LUT de 256 entradas em memória compartilhada), byte baixo sem compressão. Linhas agrupadas em `R = 4`, grupos em fatias, 4 fluxos de bits independentes por faixa em colunas de palavras para leituras agrupadas. O HZ2 (padrão no megakernel CUDA) emparelha fluxos para a frente e para trás com alturas por par e dicas de prefetch `L2::128B`.
- **Laço de decodificação e escalonamento**: buffer de registrador de 64 bits alinhado à esquerda, recarregado com uma palavra de antecedência; as FMAs preservam a ordem de avaliação de `dot8`. Os warps do megakernel pegam fatias de uma fila de trabalho atômica e aquecem a primeira fatia na L2 antes da barreira da grade.
- **Acesso aleatório a linhas (embeddings)**: deslocamentos de bits a cada 4 grupos (~3.8 MB) no megakernel, ou salto O(1) até a fatia + decodificação com um warp por linha no `mistral.rs` (`amafloat_gather_rows`) sem VRAM extra.
- **Perfil de registradores / energia**: `128` registradores, `2` blocos/SM, `0` spills. Na RTX 3050 Laptop de 40 W, o decodificador é limitado pela ALU (`~1360 MHz` vs `~1560 MHz` no BF16).
- **Prefill em lote**: tabelas de operações por token em blocos de `AMAF_PREFILL_T` (512; uma matriz decodificada atende 2 blocos com `--hz`, uma copiada atende 4 com `--offload`); os GEMVs viram `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish`; `sm_80+` usa atenção com tensor cores no estilo FlashAttention-2 (`fattn.cu`).
- **Verificação especulativa (`SPEC_T = 4`)**: decodifica cada peso uma vez para 4 tokens candidatos na ordem exata das somas da decodificação; os anéis de DeltaNet/convolução salvam e restauram os estados aceitos, então as saídas gulosas continuam idênticas byte a byte.
- **Microbenchmarks**: o `gemv-bench hg` isola Huffman vs BF16 (`x1.17–1.31` na RTX 3050); `--profile` com `-DHZ_TRACE` mostra linhas do tempo por bloco.

</details>

---

<a id="architecture"></a>

## 🏗️ Arquitetura e organização do repositório

| Componente | Função |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | Codec em Rust puro (sem dependências de ML/GPU): Huffman, varbit (`1..=64` bits) e grade de quantização oculta (`rowint.rs`), contêiner `.amaf` (v3–v6, lê v1 e v2; CRC-32 por tensor), leitor de safetensors, estatísticas de entropia, layouts de GPU (`hgemv.rs`, `hgemv2.rs`) e GEMV / dequant / leitura de linhas na CPU com rayon (`cpu.rs`) |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | CLI `amafloat`: `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`, `mod` ([guia](cli.md)) |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | Modificações de pesos (LoRA, DoRA, IA³, Heretic, delta, substituição) para modelos `.amaf`: mesclagem e sobreposição, na CPU e no CUDA ([docs](modifications.md)) |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | Buscador de padrões por trás do `amafloat scan`: encontra estrutura compressível em modelos `.gguf`, `.safetensors` e `.amaf` e calcula seu valor em bytes ([documentação](cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | Megakernel CUDA persistente (`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, prefill em lote), motores Vulkan e Metal (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), referências candle (`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, `amafloat-serve` para OpenAI/Ollama/Anthropic, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Kernels Vulkan (`amafloat.comp`, `vulkan.rs`) e Metal (`amafloat.metal`, `metal.rs`) (GEMV BF16 / 8 bits, dequant, gather); kernels unificados do motor (`ops.comp` → SPIR-V / MSL) por trás de `device.rs`; réplica na CPU (`reference.rs`), `gpu-bench`, emuladores MSL na CPU (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | Decodificadores CUDA de blocos e dicionários, medições de VRAM e busca de fórmulas compartilhados pela CLI e pelo adaptador PyTorch; compila sem Python e PyTorch |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | Pacote para PyTorch / `diffusers` **`amafloat-torch`** (`import amafloat`, separado do pacote CLI `amafloat` no PyPI): pesos BF16/FP16/F32 codificados com Huffman e pesos de grade pré-quantizados e empacotados na VRAM, decodificados por grupo (`kernels/flat.cu`) com prefetch em fluxo paralelo, pesos compartilhados, `pin_large`, `save` / `load`, `set_budget` e nós do ComfyUI em [`comfyui/`](../../../comfyui) ([docs/diffusion.md](diffusion.md), [docs/hidden-quantization.md](hidden-quantization.md)) |
| Integração com `mistralrs-quant` | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), kernels CUDA (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), caminho de CPU via `amafloat_core::cpu` e alternativa `UnquantLinear` |

---

<a id="roadmap"></a>

## 🗺️ Roteiro

### ⚡ Velocidade

Onde a decodificação BF16 já esbarra na largura de banda da memória, o `--hz` deveria ser claramente mais rápido que o BF16. Fora do CUDA ainda não é, porque o limite é o decodificador Huffman. Em tudo isso a saída continua idêntica bit a bit.

- [ ] Benchmark do decodificador: várias variantes do kernel GEMV cronometradas por um único comando curto, para quem testar com GPUs AMD e Apple
- [ ] Decodificação `--hz` no Metal: 32–42% da velocidade do BF16 em um M3 Max ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Primeiro fluxos de 64 bits (`AMAF_MTL_U64=1`), depois um perfil por kernel
- [ ] Decodificação BF16 do Muse Glimmer 30B no Metal: 2.0 tok/s em 128 tokens em um M3 Max, llama.cpp ~7.1 ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Primeiro medir quanto custa ler as entradas largas do GEMV da memória do dispositivo: um modelo menor com e sem isso (`AMAF_VK_XCAP`)
- [ ] Metal, execuções longas de modelos grandes: o mesmo modelo faz 4.1 tok/s em 16 tokens e 2.0 em 128. Descobrir por quê (pressão de memória, calor ou nosso código)
- [ ] Decodificação `--hz` do Vulkan em AMD: só +3.5% / +4.1% sobre BF16 para Qwen3-4B / 8B em uma RX 9070 ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), 13.9 tok/s para o Qwen4-35B-A3B em Strix Halo ([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). Os spills de SGPR no `op_gemv_hz` acabaram (divisões de 64 bits); é preciso medir de novo em uma placa real
- [ ] Modelos minúsculos com `--hz`: −20.9% no Qwen3.5-0.8B em uma RX 9070, −57.9% no Qwen3-0.6B em um M3 Max
- [ ] Prefill no Metal: instruções de matriz SIMD-group para o GEMM (Qwen3-8B BF16 lê 241 tok/s em um M3 Max, llama.cpp 827 com um prompt mais longo; Muse Glimmer 30B 5–24 tok/s em 177 tokens, variando entre execuções)
- [ ] Prefill no Vulkan: GEMM com cooperative matrix e um kernel de atenção para prefill
- [ ] Prefill com `--hz`: cada bloco primeiro decodifica cada matriz para BF16 (de −8% a −30% no Qwen3-4B em uma RX 9070)
- [ ] Tempo de carga com `--hz`: guardar o layout de GPU no `.amaf` em vez de recomprimir os pesos a cada início (Qwen3-8B em uma RX 9070: 12.4 s, BF16 5.1 s)

### A seguir

- [ ] Suporte aos motores basalt / strata
- [ ] Vulkan: `--offload` para modelos densos
- [ ] Windows: testar a TUI e o instalador do ComfyUI em um PC real

### Mais tarde

- [ ] Difusão: benchmarks de FLUX.1 / Wan 14B / SD3.5, com a velocidade de LoRA em modelos largos
- [ ] Tabelas de n-gramas comprimidas além das leituras `.amaf` por bloco do Qwen4: busca O(1) rápida para cargas gerais

### `--bit-split` em mais frentes

- [ ] MoE maior que a RAM: os bits exatos dos especialistas pouco usados no SSD
- [ ] Com `--offload`: algumas camadas do grid também na RAM do host, para modelos densos de 7–8B em 4 GB
- [ ] Com `--kvz`, para contextos mais longos na mesma VRAM
- [ ] Gemma 4 a partir de `.amaf`: ler linhas isoladas do embedding por camada
- [ ] `--gpus`
- [ ] Vulkan e Metal

### Aguardando hardware

- [ ] Metal: GEMV de vários tokens para `--parallel`

### Pesquisa

- [ ] Prever pesos a partir de outras linhas, além da entropia por peso

### Experimentos

Ideias para construir e medir, não compromissos. Só ficam se forem mais rápidas com a mesma saída.

- 🧪 `--bit-split`: um rascunho com pesos simples de 5–6 bits sem códigos Huffman. O rascunho leva mais da metade do tempo e é limitado pela decodificação, não pela largura de banda da memória
- 🧪 `--bit-split`: verificar 8 tokens por passada nos pesos em vez de 4, o que pode compensar rascunhos mais longos

<details>
<summary><strong>Marcos entregues (19 concluídos)</strong></summary>

- [x] Codec e contêiner: `.safetensors` ↔ `.amaf` (CRC-32 por tensor, larguras de bits arbitrárias `1..=64`, GEMV de 8 bits `FP8`/`INT8`, quantização oculta `rowint` / `f32_wide`), referência na CPU (`amafloat-core`)
- [x] CLI `amafloat` no PyPI (`pip install amafloat`) + ZIPs avulsos no GitHub Release com `run`, `serve`, `benchmark`, `pull`, `doctor` e ferramentas do codec
- [x] Megakernel CUDA persistente e rápido em BF16 (~90% do teto) e decodificação Huffman na VRAM com `--hz` (fluxos emparelhados HZ2 + prefetch `L2::128B`)
- [x] `K % 256 ≠ 0` nativo no `HgemvLayout` (sem preenchimento de zeros)
- [x] Arquiteturas: Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5 (DeltaNet + atenção com porta), LFM3, Gemma 4 (denso), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3 (camadas em loop), Dory 2.0 (camadas em loop, CUDA), Qwen4-35B-A3B MoE (`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] Decodificação especulativa (`--spec` com busca no prompt em todos os modelos do megakernel, menos o Dory 2.0), cabeças MTP do Qwen3.5 e do SenseNova-Loop (`--mtp`) e modelos de rascunho DFlash 2 (`--dflash`, ×1.24–×1.90 no Nanbeige4.3-3B), saída idêntica byte a byte
- [x] Processamento em lote de requisições simultâneas no `amafloat-serve` (`--parallel`, até 4 requisições por passo, logits idênticos bit a bit; todos os modelos em CUDA e Vulkan, Qwen4 MoE incluído; também com `--kvz`, e em CUDA com `--bit-split`)
- [x] Divisão de camadas entre várias GPUs (`--gpus 0,1`, divisões desiguais com `--gpu-layers`) no megakernel CUDA, `serve` e `benchmark`
- [x] Offload de camadas para CPU/RAM em modelos densos (`--offload`): via PCIe, idêntico bit a bit, ou na CPU; megakernel CUDA
- [x] Pesos divididos por bits ([`--bit-split`](#bit-split)): 43–44 % do tamanho BF16 dos pesos na VRAM (34 % com `grid`), os outros bits na RAM do host, saída gulosa idêntica bit a bit, todos os modelos densos; megakernel CUDA
- [x] Prefill em lote (cuBLAS GEMM + kernel com tensor cores no estilo FlashAttention-2 em `sm_80+`)
- [x] Cache KV comprimido sem perdas (`--kvz`) em CUDA, Vulkan e Metal
- [x] Servidor OpenAI / Ollama / Anthropic (`amafloat-serve`): streaming, chamadas de ferramentas, saída estruturada (`llguidance`), logprobs, `n`, cache de conversas (`--cachez`: comprimido sem perdas)
- [x] Integração com `mistral.rs` (`--isq amaf` em CUDA e CPU)
- [x] Backend Vulkan (`amafloat-run` / `amafloat-serve --backend vulkan` + kernels do `amafloat-gpu`): prefill em lote (×4.7–×8.9), `--kvz`, snapshots, Qwen4 MoE
- [x] Backend Metal (`--backend metal`): kernels e motor MSL 3.0 verificados em emulação na CPU e build para `aarch64-apple-darwin`
- [x] Backend OpenGL (`--backend opengl`, Linux): modelos tipo Llama em BF16 em GPUs sem Vulkan, testado em uma GT 730 Fermi
- [x] Difusão (`amafloat-torch` + nós do ComfyUI): SANA 600M (`−280 MiB`), Wan2.1 1.3B (`−896 MiB`), híbrido de VRAM com `set_budget`
- [x] CI sem GPU: rustfmt, clippy `-D warnings`, testes, verificação de SDKs com `--engine mock`, builds de PTX CUDA em contêiner

</details>

---

<a id="contributing"></a>

## 🤝 Como contribuir

Relatos de bugs, benchmarks no seu hardware (principalmente Apple Silicon e GPUs AMD) e novas arquiteturas são bem-vindos: veja [CONTRIBUTING.md](../../../CONTRIBUTING.md). O `scripts/check.sh` roda o mesmo que a CI, sem GPU. O que mudou e quando: [CHANGELOG.md](../../../CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Trabalhos anteriores e licença

| Projeto | Relação |
| :--- | :--- |
| **DFloat11** | Compressão de pesos sem perdas com codificação de entropia para LLMs |
| **[NWC](https://github.com/parda21/NWC)** | Compressão de pesos neurais |
| **[nf12](https://github.com/dphnAI/nf12)** | Compressão sem perdas ou quase sem perdas de pesos em ponto flutuante |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Descompressão rápida na GPU para servir LLMs |
| **[q12h](https://github.com/wcarsond/q12h)** | bf16 sem perdas de passo fixo para pesos e cache KV do FlashAttention (Q12KV); inspirou a compressão sem perdas do cache KV do AmaFloat |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | Motor de inferência de LLMs de alto desempenho em Rust que hospeda a integração `--isq amaf` |

Licenciado sob [Apache-2.0](../../../LICENSE).

---

[🌐 Todos os idiomas](../README.md) · [Linha de comando](cli.md) ➡️
