🌐 [English](../../../README.md) · [Русский](../ru/README.md) · [简体中文](../zh-CN/README.md) · [日本語](../ja/README.md) · [한국어](../ko/README.md) · [Español](../es/README.md) · [Português (Brasil)](../pt-BR/README.md) · [Français](../fr/README.md) · [Deutsch](../de/README.md) · **Italiano** · [Türkçe](../tr/README.md)

**Panoramica** · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../../README.md), fa fede l'originale.

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="Emblema del progetto AmaFloat">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Compressione senza perdita dei pesi BF16 e runtime di inferenza — pesi esatti al bit, ~33% di VRAM in meno, decodifica più veloce</strong></p>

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
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5 — dai portatili con 4 GB a Qwen3.5-9B su una T4 da 16 GB, Qwen4-35B-A3B e Muse Glimmer 1.5 30B</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Provalo nel browser: archivio CUDA precompilato su Colab, confronta BF16 e <code>--hz</code> su una T4 gratuita</sub>
</p>

<p align="center">
  <a href="#quick-start">Avvio rapido</a> ·
  <a href="#benchmarks">Benchmark</a> ·
  <a href="#speculative-decoding">Speculativa e MTP</a> ·
  <a href="#bit-split">Bit-split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">Varianti di modelli</a> ·
  <a href="#diffusion">Diffusione e ComfyUI</a> ·
  <a href="#speech">Voce</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">Server</a> ·
  <a href="older-gpus.md">GPU più vecchie</a> ·
  <a href="#how-it-works">Come funziona</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

**AmaFloat** è un codec di compressione senza perdita e un runtime di inferenza multi-backend per LLM e modelli di diffusione in BF16, scritto in puro Rust, CUDA, Vulkan e Metal: **output identici al bit, ~33% di VRAM in meno, decodifica più veloce**.

Ogni peso BF16 riceve solo i bit di cui il suo esponente ha davvero bisogno, invece di 16 bit fissi. I pesi restano codificati con Huffman in VRAM e vengono decodificati al volo nei registri, dentro il kernel GEMV — senza dati di calibrazione, senza perdita di perplexity e senza errore di quantizzazione.

- 🎯 **BF16 senza perdita, esatto al bit (~67% della dimensione).** Comprime i pesi al **66.9–67.7%** della loro dimensione BF16 in `.amaf` (CRC-32 per tensore; i file sono v3, e v4–v6 solo quando lo richiedono la [quantizzazione nascosta](hidden-quantization.md), un delta rispetto a un modello base o pesi quantizzati impacchettati) con andata e ritorno **identici al bit secondo SHA-256**, senza perdita di perplexity e senza dataset di calibrazione.
- 🚀 **Decodifica più veloce — e i modelli che non ci stavano ora girano a piena velocità.**
  - **RTX 5080 16 GB:** da **+16.8% a +27.2%** più veloce sui modelli 4B–7B in VRAM (`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, con un risparmio di **2.0–3.7 GiB**), e da **×15.0 a ×27.1** sui modelli 8B–9B, perché tutti i pesi restano in VRAM invece di traboccare (`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB:** **Gemma 4 E2B** gira senza perdita a **42.5 tok/s** in `3144 MiB` (a BF16 servono `4384 MiB` per i soli pesi e non può starci); **LFM3-1.7B** va **+23.3%** più veloce nel megakernel (`47.2 → 58.2 tok/s`) e **×16.7** più veloce in `mistral.rs`, tenendo tutti i 24 strati sulla GPU.
  - *Limite onesto:* i piccoli modelli da 0.6B possono essere limitati dalla ALU su GPU molto veloci o con poca ALU (`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4) — i guadagni maggiori arrivano con modelli da 1.7B in su o ogni volta che la VRAM è scarsa.
- ⚡ **Stack completo di accelerazione senza perdita.** La **decodifica speculativa (`--spec` / `--mtp`)** arriva a **×2.5–×2.7** (`102 → 277 tok/s` su modifiche di codice con Qwen3.5-0.8B, output identico al byte), la **cache KV senza perdita (`--kvz`)** riduce la VRAM della KV a **0.77–0.81×**, e la **cache degli esperti MoE (`--expert-cache`)** fa girare **Qwen4-35B-A3B**, da 114 GB, a **57.1 tok/s** (**×2.6**) con un budget GPU di 32 GB.
- 🎨 **Diffusione identica al bit in `diffusers` e ComfyUI.** `amafloat-torch`, da inserire senza altre modifiche, risparmia **−280 MiB** su SANA 600M (`+0.7%` per passo a 2048²) e **−896 MiB** di picco di VRAM su Wan2.1 1.3B con una scheda da 4 GB, con un budget di VRAM adattivo (`set_budget`).
- 🗣️ **Voce su un portatile da 4 GB.** Qwen3-TTS parla 10 lingue con `amafloat-tts` o l'API vocale di OpenAI; il modello 1.7B gira a **1.8× il tempo reale** dove BF16 non entra ([di più](#speech)).
- 🌐 **Installazione in una riga e ampio ecosistema.** `pip install amafloat` (Vulkan su Windows e Linux), megakernel CUDA portabile (`sm_75+`), Metal 3 per Apple Silicon, server con API OpenAI / Ollama / Anthropic (`amafloat serve`), `mistral.rs --isq amaf` e codec `.amaf` in puro Rust (`amafloat-core`, zero dipendenze ML/GPU).

---

<a id="quick-start"></a>

## 🚀 Avvio rapido

Installa [AmaFloat da PyPI](https://pypi.org/project/amafloat/) e avvia una chat nel terminale. Le wheel di PyPI includono il motore **Vulkan** per **Windows x64** e **Linux x86-64 (glibc 2.39+)** — non servono né il compilatore Rust né il toolkit CUDA (bastano un driver GPU Vulkan e `curl`).

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Sostituisci l'esempio con **qualsiasi ID di modello Hugging Face compatibile, scorciatoia (`amafloat models`) o cartella locale**. Alla prima esecuzione dall'Hub, AmaFloat scarica i pesi `.amaf` già pronti, se ci sono, oppure scarica i `.safetensors` BF16 e li comprime senza perdita, uno shard alla volta, nella cache locale (`~/.amafloat/models`).

Scrivi un messaggio e premi Invio. Usa `/clear` per iniziare una nuova conversazione o `/exit` per uscire.

### Avviare un server con API OpenAI / Ollama / Anthropic

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Punta un qualsiasi client OpenAI a `http://127.0.0.1:8080/v1` (lo stesso server gestisce anche `/api/chat` di Ollama e `/v1/messages` di Anthropic).

> [!TIP]
> **Vuoi il megakernel CUDA (`--mtp`, `--offload`, `--bit-split`, più GPU, velocità massima su NVIDIA)?** Compila dai sorgenti con `cargo build --release -p amafloat-cli -p amafloat-engine` — vedi [Compilazione dai sorgenti](cli.md#source-builds).
>
> 🕰️ **Hai una GTX 1060 o un'altra scheda più vecchia?** Guarda che cosa ci sta e come eseguirlo: [GPU vecchia, pesi a piena precisione](older-gpus.md).
>
> 🧟 **Gira perfino Fermi.** Una GT 730 del 2010, senza Vulkan né CUDA, chatta a 18 tok/s con pesi BF16 a piena precisione: [backend OpenGL](older-gpus.md#opengl).
>
> **[Guida al pacchetto CLI](cli.md)** · [Download ZIP autonomi](https://github.com/AmaLS367/AmaFloat/releases/latest) · [Guida a server e client](serving.md) · [vLLM](vllm.md) · [Sintesi vocale](speech.md) · [Diffusione e ComfyUI](diffusion.md) · [Quantizzazione nascosta](hidden-quantization.md)

---

### Backend supportati

| Backend | Stato | Note |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Supportato | Megakernel persistente (`amafloat-run` / `amafloat-serve`), decodifica speculativa (`--spec` / `--mtp` / `--dflash`; `--spec` / `--dflash` anche su Vulkan) e `mistral.rs --isq amaf`. Una sola build gira su qualsiasi GPU NVIDIA da Turing in poi (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx) tramite PTX `sm_75` (`sm_70` V100 non provata con CUDA 12). **Pascal** (GTX 10xx, P100) ha una build propria: [`sm_60` con CUDA 12](older-gpus.md), 🧪 non ancora eseguita su una GPU di questo tipo. |
| **Vulkan** (`1.2`) | ✅ Supportato | È il motore di `pip install amafloat` e degli ZIP autonomi (`--backend vulkan` su AMD, Intel, NVIDIA): modelli tipo Llama, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, Qwen4 MoE con esperti visibili dall'host; BF16, `--hz`, `--kvz`, prefill a blocchi, snapshot ([dettagli](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ Supportato | Apple Silicon (`--backend metal`): stesso motore e kernel MSL generati (`ops.comp` → SPIR-V → MSL), tutti i modelli e le opzioni di Vulkan ([dettagli](#metal-engine)). Su un M3 Max BF16 e `--hz` danno logit identici ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). Non ancora ottimizzato per la velocità. |
| **OpenGL** (`4.3`) | ✅ Supportato | Linux, `--backend opengl`, build dai sorgenti: GPU senza Vulkan e senza CUDA attuale. Modelli tipo Llama in BF16 (senza `--hz`). Una GT 730 della famiglia Fermi esegue SmolLM2-135M a 18 tok/s ([guida](older-gpus.md#opengl)). Nuovo, pensato per GPU molto vecchie. |
| **CPU** | ✅ Supportato | `mistral.rs --cpu --dtype bf16 --isq amaf` (~46% di RAM in meno grazie a `HgemvLayout` condiviso), `amafloat-run --engine candle --cpu` e `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ Supportato | `amafloat-torch` (`crates/amafloat-torch`, `import amafloat`) + nodi [`comfyui/`](../../../comfyui) per `diffusers` / Wan2.1 / SANA ([dettagli](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 Benchmark

Salvo diversa indicazione, le misure su GPU dei manutentori sono state fatte su una **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, picco misurato ~172 GB/s, limite di potenza 40 W)**.

> [!TIP]
> **Misuralo sulla tua macchina:** esegui `python3 scripts/benchmark.py` (GPU o solo CPU, un comando) e condividi il risultato. Tutti gli invii della comunità: [docs/community-benchmarks.md](community-benchmarks.md).
>
> **Vuoi un altro modello?** [Chiedine la compressione / i benchmark](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml): basta scrivere il nome del modello.

### RTX 5080 16 GB (4B–9B): più veloce in VRAM, ×15–×27 quando BF16 trabocca

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Benchmark della comunità su RTX 5080 16 GB: VRAM totale e velocità di decodifica, BF16 contro AmaFloat --hz, per Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B e Qwen3.5-9B" width="900">
</picture>

Decodifica greedy con batch 1, 400 token, Windows 11 ([esecuzioni della comunità #4–#9](community-benchmarks.md#rtx-5080-4b-9b)):

| Modello | Decodifica BF16 | Decodifica `--hz` | Accelerazione | VRAM Δ | Logit rispetto a BF16 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | identici |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | identici |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(non ci sta tutto)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(non ci sta tutto)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(non ci sta tutto)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### Compressione dei pesi senza perdita (`.safetensors` → `.amaf`)

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="Pesi BF16 .safetensors compressi in .amaf: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, andata e ritorno identici al bit secondo SHA-256">
</p>

| Modello | Dimensione BF16 | Dimensione `.amaf` | Rapporto | Verifica di andata e ritorno |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Identico al bit (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Identico al bit |

Tabella completa della compressione su disco (fino a **Qwen4-35B-A3B**: `113.647 → 76.309 GB`, **67.1%**; **Muse Glimmer 1.5 30B**: `59.553 → 40.126 GB`, **67.4%**): [docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk).

> [!TIP]
> **8 bit (`FP8` / `INT8`), larghezze di bit arbitrarie (`1..=64`) e quantizzazione nascosta**: `.amaf` gestisce ogni dtype di `.safetensors` (`~82.6%` su `FP8 E4M3`, `~88.3–89.0%` su `INT8`, CRC-32 per tensore; vedi [docs/varbit-and-8bit.md](varbit-and-8bit.md)) e riconosce automaticamente le griglie dequantizzate (`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`) e i pesi BF16 dentro F32 (`57–71%` risparmiati sui checkpoint interamente quantizzati; vedi [docs/hidden-quantization.md](hidden-quantization.md)). I file che non hanno bisogno di una codifica più recente restano v3.

<a id="mistralrs"></a>

### Da un capo all'altro in `mistral.rs` (`--features cuda`, senza `flash-attn`)

Integrato come `IsqType::AmaFloat` (`--isq amaf`): comprime le proiezioni lineari e gli embedding condivisi, e ripiega automaticamente su `UnquantLinear` per forme/dtype incompatibili.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 saltati, CUDA Graphs attivi)

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="Qwen3.5-0.8B in mistral.rs: 512 MiB di VRAM in meno, 420 MiB liberi in più, contesto della cache KV 2.2–2.6x, decodifica più veloce del 6.8%">
</p>

| Metrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Differenza |
| :--- | :--- | :--- | :--- |
| **Occupazione di VRAM (all'avvio)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **VRAM libera dopo l'avvio (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Budget automatico della cache KV** | `48 MiB` (`4,096` tok) | `107–127 MiB` (`9,056–10,784` tok) | **contesto ×2.2–2.6** |
| **Decodifica (`bench`, 128 tok @ d4, 3 iterazioni)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % più veloce** |
| **Prefill / TTFT (`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (decompressione temporanea) |
| **Prefill / TTFT (`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (decompressione temporanea) |

#### LFM3-1.7B (`3.3 GB` BF16 — dimostrazione con 4 GB di VRAM)

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="LFM3-1.7B su una GPU da 4 GB: BF16 sposta 6 strati su 24 sulla CPU, AmaFloat li tiene tutti e 24 sulla GPU, decodifica 16.7x più veloce">
</p>

| Metrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Differenza |
| :--- | :--- | :--- | :--- |
| **Ci sta al 100% su una GPU da 4 GB (24/24 strati)** | **No** (`3439 MiB`, `0 MiB` rimasti per la KV) | **Sì** (`ISQ AmaFloat x154`, tutti i 24 sulla GPU) | **Ci sta in 4 GB** |
| **Occupazione di VRAM (24 strati sulla GPU)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **VRAM libera dopo l'avvio** | `0 MiB` (non si avvia tutto su GPU) | `1345 MiB` (con KV da `16 MiB` / `512` ctx) | **+1345 MiB** |
| **Disposizione degli strati funzionante** | `18 GPU + 6 CPU` (spostamento automatico) | `24 GPU + 0 CPU` | **Nulla spostato sulla CPU** |
| **Decodifica (`bench`, 64 tok @ d4, 2 iterazioni)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 più veloce** |
| **Prefill / TTFT (`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 più veloce** |
| **Prefill / TTFT (`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 più veloce** |

> [!NOTE]
> **Precisione in `mistral.rs`**: `dequantize_w()`, la matmul cuBLAS con `M > 1` ed `embedding_forward` sono verificati **identici bit per bit** a BF16 nei test CUDA di `mistralrs-quant`. La decodifica greedy di fatti coincide parola per parola; le continuazioni greedy lunghe possono divergere solo su logit quasi pari, per le differenze nell'ordine di somma FMA in BF16 tra `hgemv` e la `gemv`/cuBLAS di `UnquantLinear`.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Qwen3.5-0.8B su Intel Core i5-11400H, 6C/12T)

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="Qwen3.5-0.8B su CPU: 46% di RAM in meno, stessa velocità di decodifica">
</p>

Misurato con `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` (`ISQ AmaFloat x187`); memoria campionata da `/proc/<pid>/status` (`--prompt-len 16 --gen-len 16`). Nel percorso completo, `mistral.rs --cpu` riduce la RAM a regime di **~46%** alla stessa velocità di decodifica (mentre in `amafloat bench`, isolato, la decodifica al volo costa velocità — da `−79%` a `−84%` rispetto a una GEMV BF16 vettorizzata AVX2+FMA limitata dalla banda di memoria — in cambio di pesi più piccoli di `~31%`; vedi i [risultati CPU della comunità](community-benchmarks.md#cpu-results)).

| Metrica | BF16 puro (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Differenza |
| :--- | :--- | :--- | :--- |
| **RSS a regime (caricato / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **Picco di RSS al caricamento (`VmHWM`, transitorio)** | `~3.88 GiB` | `~3.92 GiB` | Transitorio durante la codifica ISQ |
| **TTFT / Prefill (`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % più lento (decompressione temporanea) |
| **Decodifica (`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Stessa velocità di decodifica |

<a id="megakernel"></a>

### Megakernel persistente autonomo (`amafloat-run --hz`)

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="Benchmark precedente del megakernel autonomo con pesi codificati con Huffman"><br>
  <em>Esecuzione precedente. La tabella qui sotto usa la <a href="model-benchmarks.md#rtx-3050">suite di benchmark RTX 3050</a>.</em>
</p>

Decodifica di Qwen3.5-0.8B, batch 1, BF16, RTX 3050 Laptop 4 GB (picco misurato ~172 GB/s):

| Motore | tok/s | ms/token | Rispetto al limite di memoria (roofline) di BF16 |
| :--- | :--- | :--- | :--- |
| riferimento candle | `58.1` | `17.2` | 51 % |
| kernel CUDA per operazione + grafo CUDA | `93.6` | `10.7` | 82 % |
| megakernel persistente (predefinito di `amafloat-run`) | `101.9` | `9.81` | 89 % |
| **megakernel, pesi codificati con Huffman in VRAM (`--hz`)** | **`121.2`** | **`8.25`** | **Sopra la roofline di BF16** |

- **Roofline**: 1.505 GB di pesi letti per token / 172 GB/s = 8.75 ms; gli stati DeltaNet aggiungono ~36 MB di letture e scritture `f32` per token (8.96 ms, di cui il megakernel raggiunge il 91%). Media di 3 giri alternati × 400 token, 2026-12-18.
- **Esattezza al bit e VRAM (`--hz`)**: i logit e il testo greedy di 400 token sono identici al bit a BF16; VRAM `1640 → 1192 MiB` (matrici `1434 → 989 MiB` con il layout HZ2 predefinito), **+19.0% di velocità di decodifica** (`101.9 vs 121.3 tok/s` nella [suite di benchmark](model-benchmarks.md#rtx-3050)).
- **Perplexity su WikiText-2** (`wiki.test.raw`, 2047 token): `12.6243` megakernel, `12.6243` `--hz`, `12.6377` per operazione, `12.6363` candle (il `10.8164` di [model-benchmarks.md](model-benchmarks.md#rtx-3050) valuta i primi 1023 token).

---

### Modelli supportati (CUDA, Vulkan e Metal)

Un unico stack fa girare tutte le principali architetture a pesi aperti — BF16, `--hz` (compressi in VRAM), `--kvz` (cache KV compressa) e prefill a blocchi — con logit identici al bit a BF16 (Dory 2.0: `--hz` e prefill a blocchi su CUDA, per ora senza `--kvz`):

| Famiglia | `model_type` | Caratteristiche principali dell'architettura | Risultati misurati |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm (anche RMSNorm a gruppi), GQA, RoPE (`default` / `linear` / `llama3`), bias q/k/v e norme q/k opzionali, finestra scorrevole, SwiGLU, `K % 256 ≠ 0` nativo | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B (`10344 MiB`) e Qwen3-8B (`11528 MiB`) ci stanno senza perdita |
| **Qwen3.5** | `qwen3_5*` | Ibrido Gated DeltaNet + attenzione con gate, testa MTP opzionale (`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Strati di Qwen3.5 con un intervallo eseguito due volte per token (pesi condivisi, cache proprie per ogni passaggio), due flussi residui mescolati da hyper-connection, RoPE YaRN, testa MTP opzionale (`--mtp`) | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `8.3 tok/s` in `12754 MiB` (BF16 non ci sta); stesso token greedy del codice originale del modello in 64 passi su 64 |
| **Dory 2.0** | `dory2` | Ibrido ciclico: 24 dei 52 strati a blocco singolo girano fino a 4 volte per token (pesi condivisi, stati propri per ogni passaggio), Gated DeltaProduct, blocchi di attenzione e MLP ReLU², modulazione per passaggio. CUDA, una GPU; per ora senza `--kvz` né decodifica speculativa | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, logit identici al bit (`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | Convoluzione corta con gate (larghezza ≤ 8), gate di attenzione sigmoide per testa, strati con RoPE parziale/finestra scorrevole, norme sandwich | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4 (denso)** | `gemma4` | GeGLU, norme sandwich, RMSNorm su q/k/v, attenzione scorrevole (`head_dim 256`) + globale (`head_dim 512`, RoPE proporzionale), KV condivisa, input per strato nella RAM host bloccata, softcap dei logit | **RTX 3050 4 GB:** **Gemma-4-E2B-it** `42.5 tok/s` in `3144 MiB` (a BF16 servono `4384 MiB` di pesi e non ci sta)<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | `qkv_proj` / `gate_up_proj` fusi, RoPE parziale, LongRoPE (fattori corti/lunghi), `head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, logit identici al bit |
| **Nanbeige 4.3** | `nanbeige` | Strati Llama ciclici (`num_loops` passaggi/token, pesi condivisi, cache KV per passaggio) | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB` (`−2.2 GB`), logit identici al bit |
| **Qwen4 MoE** | `qwen4_moe*` | 40 strati (DeltaNet + attenzione sparsa QSA), 4 flussi hyper-connection, 256 esperti instradati (i migliori 8), embedding di n-grammi | **L40S (budget 32 GB):** **Qwen4-35B-A3B** `57.1 tok/s` con `--expert-cache` (**×2.6** rispetto allo statico) |
| **Muse Glimmer 1.5** | `muse_glimmer` | Denso, 52 strati (RoPE a finestra scorrevole + NoPE globale, 3:1), gate di attenzione sigmoide per canale, norme q/k senza pesi, norme sandwich `(1 + w)`, embedding normalizzati, dimensione nascosta 6656, moltiplicatore dei logit + softcap | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** `17.6 tok/s` in `38551 MiB` (a BF16 servono `54747 MiB` e non ci sta)<br>**A100 80 GB:** BF16 `25.8` contro `--hz` `24.7 tok/s`, `−16064 MiB` |

Tutti i numeri di RTX 3050, T4 e L40S fianco a fianco: [docs/model-benchmarks.md](model-benchmarks.md).

<details>
<summary><strong>Dettagli implementativi del megakernel e limiti attuali</strong></summary>

- **Layout dei flussi v2 (HZ2, predefinito) + prefetch `L2::128B`**: il megakernel CUDA decodifica le righe a coppie (in avanti + all'indietro dalla stessa regione, ogni coppia con la propria altezza) e usa i suggerimenti di prefetch `L2::128B` su `sm_75+` (`HZ_L2B=0` li disattiva). Rispetto a v1 (`AMAF_HZ2=0`), i pesi calano di ~2% (Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) e si caricano ~9% più in fretta con logit identici al bit; su T4, con Qwen3-4B `--hz`, `L2::128B` ha ridotto le letture dalla DRAM `7.87 → 7.49 GB/tok` (`26.3 → 26.8 tok/s`). Vedi [research/hz2/README.md](../../../research/hz2/README.md).
- **`K % 256 ≠ 0` nativo** (SmolLM2, dimensione nascosta 960; Qwen2.5, dimensione nascosta 896): `HgemvLayout` numera di seguito i blocchi da 8 valori e ruota le corsie, così non si memorizza alcun riempimento di zeri (`mega_hz_anyk`). Il motore stima le finestre di decodifica e sceglie K nativo o riempito di zeri (`AMAF_HZ_KPAD=0/1` lo impone): Qwen2.5-0.5B usa il nativo (confronto precedente riempito contro nativo: `147.7 → 158.2 tok/s`, `870 → 806 MiB`; suite attuale: `174.3 tok/s`, `776 MiB`); SmolLM2 resta riempito.
- **Attenzione in decodifica sui blocchi inattivi**: quando le teste sono meno dei blocchi del megakernel, le chiavi di ogni testa vengono divise su più blocchi, nello stesso numero di parti con e senza `--kvz` (l'arrotondamento delle somme ne dipende). Qwen3-0.6B a ~3.6k di contesto: `13.5 → 11.0 ms/token`.
- **Non ancora supportati**: varianti Gemma 4 MoE / `attention_k_eq_v`, `head_dim` diverso da 64 / 96 / 128 / 256 (più 512 per l'attenzione globale di Gemma 4), RoPE `yarn` per i modelli tipo Llama, `hidden_size > 4096`, pesi a 8 bit e `--no-mega` per i modelli tipo Llama.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ Decodifica speculativa (`--spec`) e MTP (`--mtp`)

Il megakernel CUDA include un **percorso di verifica a T token (`SPEC_T = 4`)** per modelli tipo Llama, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer e Qwen4 MoE (BF16, `--hz`, `--kvz` e K diviso). Ogni GEMV legge o decodifica i propri pesi una sola volta per tutti i token candidati, mantenendo l'esatto ordine di somma della decodifica — perciò **l'output greedy resta identico al byte** alla decodifica normale. `amafloat-serve` specula anche sulle **richieste con campionamento**: ogni token è estratto dai logit esatti e una bozza conta solo se è il token estratto, quindi lo stesso seed dà lo stesso testo.

- **`--spec` (prompt lookup)**: bozze di n-grammi a costo zero prese dal contesto corrente, con riduzione automatica (EMA) quando l'accettazione è bassa. Funziona su tutti i modelli supportati tranne Dory 2.0.
- **`--mtp` (Multi-Token Prediction, Qwen3.5 e SenseNova-Loop)**: carica la testa `mtp.*` integrata nel modello (implica `--spec`; BF16 e `--hz`, non `--kvz`) per abbozzare continuazioni di più token in testo libero, riassunti e codice.
- **`--dflash <dir>` (modello di bozza DFlash 2)**: esegue, su CUDA o `--backend vulkan`, un modello di bozza a diffusione a blocchi [DFlash 2](https://github.com/z-lab/dflash) (ad es. [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), come `.amaf` o `.safetensors`) accanto a un modello obiettivo tipo Llama, Muse Glimmer o Qwen4 (ad es. [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant); questi due su una sola GPU; il modello di bozza usa l'embedding e il `lm_head` del modello di destinazione, e con `--hz` la maggior parte delle sue matrici resta compressa su CUDA); legge gli stati nascosti dell'obiettivo dal megakernel e abbozza un blocco di 7 token, di cui la verifica a 4 token ne controlla 3 (implica `--spec`; BF16 e `--hz`, non `--kvz`).
- **`--assistant <dir>` (assistente Gemma 4)**: il piccolo modello di bozza di Google ([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)) accanto a Gemma 4 su una GPU CUDA. Legge la cache KV del modello di destinazione, impiega circa 0.4 ms per bozza, e la sua confidenza decide se un passo verifica 0, 1 o 3 bozze (implica `--spec`; BF16 e `--hz`, non `--kvz` né `--bit-split`).

Misurato su **RTX 3050 Laptop (4 GB)**, decodifica greedy, **output identico al byte**:

| Modello e modalità | Carico | Base | Speculativa | Accelerazione |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Modifica di codice | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | Lista ripetuta | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | Modifica di codice / Lista ripetuta | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Modifica di codice | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | Modifica di codice | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Racconto / Riassunto / Codice / Modifica di codice | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Racconto / Riassunto / Codice / Modifica di codice | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **fino a ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | Storia / Spiegazione / Codice | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

**Richieste con campionamento** tramite `amafloat-serve` sulla stessa GPU (`top_p 0.95`, fino a 300 token, un'esecuzione ciascuna, **stesso testo che senza speculazione**):

| Modello e modalità | Compito | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | Storia | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | Codice | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | Modifica di codice | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | Storia | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | Codice | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | Modifica di codice | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | Storia | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | Codice | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | Modifica di codice | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**Nanbeige4.3-3B su una T4** (`.amaf`, 400 token), prompt lookup e DFlash 2 misurati separatamente rispetto alla decodifica normale:

| Obiettivo | Carico | Normale | `--spec` (prompt lookup) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | Chat / Codice / Matematica | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | Chat / Codice / Matematica | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

Dettagli, costi per ciclo e la prova della verifica a 8 token: [Nanbeige4.3-3B con DFlash 2](model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # richieste API greedy e con campionamento
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ Meno di metà della VRAM per i pesi, stesso output (`--bit-split`)

`--bit-split` tiene in VRAM solo i bit alti di ogni peso, **il 43–44 % della dimensione BF16**, e sposta gli altri bit nella RAM host. Il modello troncato in VRAM abbozza i token successivi, poi il modello esatto li controlla tutti in un solo passaggio. Ogni token viene dai pesi esatti, quindi l'output greedy è **identico al bit** a quello di un'esecuzione normale.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | Modalità | Pesi in VRAM | Picco di VRAM | Decodifica | Identico al bit |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | non ci sta | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | non ci sta | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **Leggere i numeri:** a parità di picco di VRAM, Qwen3-0.6B decodifica **×2.2 più in fretta** che con `--offload` su PCIe, perché un solo viaggio sul bus controlla fino a 12 token. Su questi prompt il 77–97 % delle bozze era giusto; una sbagliata costa tempo, mai precisione.
- **Quando usarlo:** quando il modello non ci sta con `--hz`. Se ci sta, `--hz` è più veloce.
- **Ancora meno VRAM:** `--bit-split grid` tiene in VRAM una griglia grossolana dei pesi, **il 34 % della dimensione BF16** (`grid-small`: 30–31 %), con lo stesso output esatto. Qwen3-0.6B ha un picco di `1126 MiB` e decodifica a 65 tok/s, Gemma 4 E2B di `1930 MiB` e a 21 tok/s: 15–18 % più lento di `--bit-split` nelle stesse esecuzioni, con il 40 % di RAM host in più ([numeri](cli.md#smaller-still---bit-split-grid)).
- **💎 Gemma 4 E4B su un portatile da 4 GB:** 8.7 GiB di pesi BF16 girano con `--bit-split grid` a 10.4 tok/s, con 3.0 GiB di RAM host bloccata ([numeri](cli.md#smaller-still---bit-split-grid)).
- **Quanto costa:** questo sposta i bit, non comprime meglio. La RAM host contiene mezzo byte per peso, in memoria bloccata: `284 MiB` per Qwen3-0.6B, `1.1 GiB` per Gemma 4 E2B. I prompt richiedono circa 1.4× il tempo di BF16.
- **Nel server API:** campionamento, output strutturato, chiamate a strumenti e logprob funzionano, con le risposte del server BF16 per lo stesso seed. La bozza prova a indovinare con una copia del campionatore della richiesta: Qwen3-0.6B dà 80 tok/s in greedy, 59–69 a temperatura 0.6 e 45 a 1.0.
- **Ambito:** una GPU CUDA, una richiesta alla volta, ogni modello denso: quelli di sola attenzione, LFM3, Qwen3.5 e i ciclici Nanbeige, SenseNova-Loop e Dory 2.0. Qwen4 MoE ha invece `--expert-cache`. Su una T4, Dory 2.0 4B occupa 2665 MiB di pesi con `grid` invece di 7666 ([numeri](cli.md#bit-split-recurrent)). Le combinazioni non supportate si fermano con un errore. Dettagli: [docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong>Come funziona <code>--bit-split</code></strong></summary>

- **In VRAM:** segno, esponente e i 3 bit alti dei 7 di mantissa. Il segno e i bit alti dell'esponente sono codificati con Huffman come in `--hz`. La bozza riempie i bit mancanti con il centro del loro intervallo.
- **Nella RAM host:** i 4 bit bassi di mantissa. Per un controllo vanno alla GPU a pezzi, si uniscono ai bit in VRAM per ridare i pesi BF16 originali, vengono usati e scartati.
- **Esatto per costruzione:** il controllo esegue i kernel BF16 con lo stesso ordine di somma di un'esecuzione normale, quindi coincidono bit per bit i logit e non solo i token.
- **Verificato:** ogni combinazione di bit BF16 sopravvive alla divisione; token e tutti i logit confrontati su cinque modelli reali e su modelli sintetici con molte bozze rifiutate. Gemma 4 E2B è stato confrontato con `--hz`, perché i suoi pesi BF16 non ci stanno. Gemma 4 E4B non è stato confrontato con un'esecuzione di riferimento; usa lo stesso codice.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 Grandi MoE su hardware consumer: Qwen4-35B-A3B

**Qwen4-35B-A3B** (40 strati, 256 esperti instradati, i migliori 8, embedding di n-grammi) occupa **114 GB in BF16** (`76.3 GB` come `.amaf` su disco). AmaFloat tiene in VRAM gli strati condivisi, trasferisce dalla RAM host via PCIe solo gli 8 esperti attivi per strato e con **`--hz`** comprime gli esperti instradati al **73%** (`61440 → 44920 MiB`) — **17 GiB** di RAM host in meno e decodifica più veloce di **+45%** (`15.3 → 22.3 tok/s`) con un budget GPU di 32 GB (`--expert-vram 24000`).

Aggiungendo **`--expert-cache`**, il budget di VRAM per gli esperti diventa una cache dinamica via DMA degli esperti più usati: **l'89.8%** delle selezioni trova l'esperto in VRAM, e la decodifica sale a **`57.1 tok/s` (×2.6)** con output identico. Su CUDA ogni esperto è conservato una sola volta, in VRAM o nella RAM host: **`22217 MiB`** di RAM host con quel budget invece di `44920 MiB`, per circa il 2% della velocità. Con tutti gli esperti nella RAM host, il modello gira in appena **`4129 MiB` di VRAM** (`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B su una L40S: RAM host usata dagli esperti instradati e velocità di decodifica per le disposizioni degli esperti in BF16 e --hz" width="900">
</picture>

Benchmark completi di disposizione e prefill: [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 Lo stesso modello su un portatile da 4 GB

Su una **RTX 3050 4 GB con 16 GB di RAM** gli esperti sono trasmessi dall'SSD NVMe, i più usati restano in cache in RAM e VRAM e quelli del layer successivo sono letti in anticipo: **circa 7 tok/s** senza quantizzazione (build CUDA dai sorgenti).

```bash
python3 scripts/run_qwen4.py   # sceglie le impostazioni per la tua GPU e RAM
```

Funzionamento, misure e limiti: [docs/i18n/it/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 Video con audio sullo stesso portatile

**MiniMax H3 pruned** e il suo encoder di testo da 32B, **91.7 GB in BF16**, creano in ComfyUI una clip di 5 secondi con audio (960×544) in **circa 11 minuti**: senza quantizzazione, con una turbo LoRA a 4 passi e i pesi letti dall'SSD. Workflow e misure (in inglese): [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ Cache KV senza perdita (`--kvz`)

`--kvz` comprime al volo le righe delle cache K e V, **in modo esatto al bit** (`1.5 × head_dim + 8` byte per riga invece di `2 × head_dim` → VRAM della KV **0.77–0.81×**; 0.84× su Muse Glimmer), con un'area di overflow a richiesta per i rari valori anomali. Supportato su **CUDA, Vulkan e Metal** con i modelli tipo Llama, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer e Qwen4 (non Dory 2.0).

| Modello | Contesto | Cache KV (BF16 → `--kvz`) | Rapporto | Effetto sulla decodifica | Area di overflow |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok` (~3.9k ctx) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%` (`27.18 → 27.19 ms/tok`, ~3.9k ctx) | `0.05 MiB` |

<details>
<summary><strong>Come funziona <code>--kvz</code> e dettagli per modello</strong></summary>

- Ogni riga memorizza un byte di segno + mantissa e un codice di esponente a 4 bit relativo all'esponente più grande della riga, più un'intestazione di 8 byte con un massimo di 3 esponenti fuori intervallo; le righe che ne hanno di più vanno non compresse in un'area di overflow che cresce a richiesta (un blocco di prefill che la esaurisce viene rieseguito dopo la crescita).
- Il prefill a blocchi scrive una cache identica al bit a BF16. L'attenzione in decodifica legge e decodifica ogni riga K/V una volta per coppia di teste di query GQA e divide le chiavi tra i blocchi. Dalla 0.3.0 la divisione è la stessa con e senza `--kvz`, quindi i logit sono identici al bit; prima l'ordine di somma poteva differire (`|ΔPPL| ≤ 0.2%`).
- Con un contesto di `8192` su RTX 3050, Qwen3.5-0.8B (`head_dim 256`, `0.77×`) scende da `96 → 74 MiB` e decodifica a `12.66 → 11.15 ms/tok` a ~6.7k token (KVZ divide le chiavi sui blocchi inattivi). Su Qwen4 (anche con `--kv-host`), QSA scrive e decodifica solo le righe KVZ selezionate.

</details>

---

<a id="cachez"></a>

## 💬 Cache compressa delle conversazioni (`--cachez`)

`amafloat-serve` tiene le chat precedenti nella RAM host, così tornare a una di esse evita il prefill. `--cachez` le conserva **in modo esatto al bit in circa ⅔ dello spazio**: `--cache-ram` contiene 1.5× più chat, e una chat ripristinata continua con gli stessi token e logit. Comprime le righe KV e gli stati ricorrenti (Gated DeltaNet, convoluzioni corte) su ogni motore con una cache delle conversazioni: CUDA, Vulkan e Metal.

| RTX 3050 Laptop, i5-11400H | Chat in cache | RAM per chat (normale → `--cachez`) | Rapporto | Decodifica | Tempo in più per cambiare chat |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (DeltaNet + attenzione) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B** (solo attenzione) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **Che cosa si comprime:** le righe KV a **0.65×**, gli stati Gated DeltaNet (18 MiB per chat con Qwen3.5-0.8B, per quanto breve) a **0.73–0.74×**.
- **Quanto costa:** una chat salvata viene compressa in background, su thread a bassa priorità, e può essere ripristinata prima della fine. Tornando a una chat resta da aspettare solo la decompressione. Il primo mezzo secondo di una risposta dopo un cambio, mentre si comprime la chat precedente, può essere decodificato fino al 3 % più lentamente (la tabella mostra proprio quella parte: 48 token). Finché non sono compresse, fino a due chat salvate occupano la loro dimensione piena oltre a `--cache-ram`.
- **Con `--kvz`:** i due funzionano insieme, quindi la chat attiva occupa meno VRAM e quelle salvate meno RAM. Le righe `--kvz` vengono salvate come righe normali e ricodificate al ripristino. Su Qwen3.5-0.8B, tornare a una chat di 1.0k–2.7k token richiede 0.10–0.13 s con entrambi.
- **Verificato:** SHA-256 di ogni stato dopo salvataggio → compressione → ripristino, e tutti i logit di un'esecuzione greedy di 200 token su Qwen3.5-0.8B con dieci espulsioni nel mezzo, in BF16 e `--hz`, con e senza `--kvz`.

<details>
<summary><strong>Come funziona <code>--cachez</code></strong></summary>

- **Righe KV:** l'esponente relativo alla media del suo canale, il segno relativo a quello abituale del canale e il bit alto di mantissa sono codificati con rANS; il contesto è la forma della distribuzione del canale. Gli altri sei bit di mantissa sembrano casuali e vengono memorizzati così come sono.
- **Stati DeltaNet:** uno stato è una somma decrescente di prodotti esterni, e in alcuni strati è vicino a un rango basso. Ogni matrice 128 × 128 viene memorizzata come fattori quantizzati di rango basso più l'esatta distanza intera da ogni valore, oppure come esponenti previsti dalle scale di righe e colonne: si sceglie la forma più piccola.
- **Sicurezza:** ogni pezzo porta un CRC-32. Se uno non corrisponde, il server scarta quella voce ed esegue di nuovo il prompt.
- **Non in VRAM:** gli stati attivi restano non compressi. Un formato a dimensione fissa farebbe risparmiare circa 2 MiB su un modello da 1.5 GB, e il kernel aggiorna lo stato sul posto, quindi un valore che non ci stesse non sarebbe recuperabile.

</details>

---

<a id="variants"></a>

## 🧬 Varianti di modelli (`--base`, `--variant`)

Una copia modificata di un modello (abliteration e altre modifiche di rango basso) non costa quasi nulla su disco e solo una frazione del modello in VRAM. Entrambe sono **esatte al bit**: il delta ripristina il `.safetensors` derivato byte per byte.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | Senza varianti | Con le varianti |
| :--- | ---: | ---: |
| Secondo modello su disco | `3.458 GB` | **`17.2 MB`** |
| Pesi di entrambi in VRAM (`--hz`) | `4500 MiB` (non ci sta in 4 GB) | **`2805 MiB`** |
| Decodifica, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **Disco:** i tensori uguali a quelli della base sono riferimenti; una matrice modificata è memorizzata come coppia di fattori di rango 1 più la correzione esatta per ogni peso. Qui 242 dei 286 tensori sono identici, 44 sono delta; la codifica richiede 13 s.
- **VRAM:** i tensori identici si caricano una sola volta; solo le matrici modificate hanno una propria copia compressa. I kernel non cambiano, e l'output della variante è uguale a quello del modello derivato eseguito da solo.

> [!NOTE]
> Un delta conviene quando la modifica è di rango basso. Un normale fine-tuning cambia ogni peso in modo indipendente, quindi `compress --base` memorizza quei tensori come al solito. `--variant` è per LFM3 sul megakernel CUDA, senza `--kvz`, `--spec`, `--parallel` o `--gpus`.

---

## 🧩 LoRA, DoRA e Heretic su modelli compressi (`amafloat mod`)

Applica pesi LoRA, rsLoRA, DoRA, IA³, Heretic, delta o sostitutivi a un modello `.amaf` senza scompattarlo: fusi in un
nuovo modello, o come overlay accanto.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

I pesi che la modifica non tocca mantengono i bit esatti, e un overlay dà gli stessi bit di una fusione.
Guida e misure: [docs/modifications.md](modifications.md).

---

<a id="diffusion"></a>

## 🎨 Modelli di diffusione: `diffusers` e ComfyUI

**`amafloat-torch`** tiene in VRAM, codificati con Huffman, i pesi BF16 di qualsiasi strato PyTorch `Linear`, `Conv` o `Embedding` (~69% di BF16), e precarica/decodifica ogni gruppo su un flusso CUDA laterale subito prima dell'esecuzione — producendo **latenti identici al bit e PNG identici al byte**. Usa **`set_budget()`** per tenere gli strati più usati decodificati in BF16 ogni volta che la VRAM libera lo permette.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: pesi del denoiser in VRAM e picco di VRAM durante la generazione, BF16 contro AmaFloat, per SANA 600M in diffusers e Wan2.1 1.3B in ComfyUI" width="900">
</picture>

| Carico (RTX 3050 4 GB) | VRAM del denoiser | Picco di VRAM | Costo per passo | Output rispetto a BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%` (`+0.7%` a 2048²) | **PNG identico al byte** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%` (`+1.0%` con budget di 768 MiB) | **Latenti identici al bit** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

API `diffusers` completa, `save`/`load`, nodi ComfyUI e curve velocità/budget: [docs/diffusion.md](diffusion.md) e [comfyui/README.md](comfyui.md).

<sub>🎨 Più LoRA insieme, memorizzate con compressione senza perdita, senza VRAM per quelle inattive: <a href="diffusion.md#lora">Multi-LoRA</a> (da <code>amafloat-torch</code> 0.3.0).</sub>

### Installare i nodi ComfyUI

Un comando nella cartella di ComfyUI, niente da compilare ([Windows portable](comfyui.md#-install), [guida illustrata](comfyui.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### Checkpoint della comunità per ComfyUI

[GavChap](https://github.com/GavChap) ha convertito in AmaFloat [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) e [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) dell'OpenMOSS-Team. Ogni checkpoint è di 7.00 GB, contro i 10.16 GB di prima (31.18% in meno).

Nelle prove di GavChap, SFT ha prodotto immagini identiche al pixel al riferimento BF16, con e senza LoRA. Vedi la [scheda del modello](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat) per le istruzioni di configurazione e i dettagli della verifica.

---

<a id="speech"></a>

## 🗣️ Sintesi vocale: Qwen3-TTS

**`amafloat-tts`** e **`/v1/audio/speech`** in `amafloat-serve` parlano 10 lingue con [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts), più veloci del tempo reale su un portatile da 4 GB. I pesi restano codificati con Huffman nella VRAM. **Il modello 1.7B in BF16 non entra in 4 GB; compresso, vi gira a 1.8× il tempo reale.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: pesi nella VRAM e velocità di Qwen3-TTS, BF16 e AmaFloat" width="900">
</picture>

| Modello (RTX 3050 4 GB) | Pesi nella VRAM | Velocità, × tempo reale | Primo audio | Output rispetto a BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 voci pronte | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **Audio identico byte per byte** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, una voce dalla tua descrizione | BF16 non entra → `1982 MiB` | `1.8` | `414 ms` | **Audio identico byte per byte** (T4) |

Pronti anche: [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat), con le 9 voci e istruzioni di stile, e [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) e [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat), che **copiano una voce da una breve registrazione** (`--ref-audio`).

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 Ascolta nelle pagine dei modelli](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · Voci, opzioni del server e confronto con l'originale: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code> (0.4.0 o successiva) installa <code>amafloat-tts</code> per Vulkan su Windows e Linux. Più veloce su NVIDIA con Linux: i programmi CUDA in <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a>, che richiedono le librerie CUDA 13.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 Backend multipiattaforma: Vulkan e Metal

### Motore Vulkan (`amafloat-run --backend vulkan` / `pip install amafloat`)

Esegue la lista di operazioni del motore veloce su GPU **AMD, Intel e NVIDIA** con lo stesso ordine di somma GEMV per BF16 e `--hz`, quindi i loro logit sono identici al bit. Supporta modelli tipo Llama, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4 (denso), Muse Glimmer 1.5 e Qwen4 MoE (`--expert-vram`, `--expert-cache`, `--kv-host`), oltre a `--kvz`, prefill a blocchi e snapshot delle conversazioni.

| Modello (RTX 3050 Laptop, Vulkan) | Decodifica BF16 | Decodifica `--hz` | Prefill a blocchi (`~2.3k` tok) | rispetto al rif. CPU (200 passi) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B** (solo `--hz`) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | max \|Δlogit\| 0.94 (rispetto a CUDA) |
| **Qwen4 MoE** (prova a 6 strati) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Dettagli tecnici del motore Vulkan e requisiti del dispositivo</strong></summary>

- **Modello di esecuzione**: ogni operazione di un token è un dispatch di calcolo (`shaders/ops.comp`, che legge una tabella di operazioni tramite buffer device address), registrato una volta in un command buffer con barriere tra i dispatch. Sulla RTX 3050 il megakernel CUDA resta più veloce (`127/147` contro `112/116` su Qwen3-0.6B, BF16/`--hz`), perché le barriere lasciano la GPU inattiva tra le operazioni.
- **Prefill a blocchi**: i prompt vengono eseguiti in blocchi fino a 256 token (`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, crescita pigra dei buffer a partire da 16 token con ripiego automatico, cache LRU dei grafi a 16 voci, `AMAF_VK_PREFILL=0` lo disattiva). Su Intel UHD (TGL) il prefill accelera da `10 → 28 tok/s` (534 token). Un prompt a blocchi arrotonda in modo diverso da uno token per token: se a BF16 non resta VRAM per i blocchi e a `--hz` sì, i logit possono differire; con `AMAF_VK_PREFILL=0` su entrambi sono identici al bit. Un prompt elaborato a blocchi arrotonda in modo diverso da uno token per token: quando a BF16 non resta VRAM per i blocchi e a `--hz` sì, i logit possono differire; con `AMAF_VK_PREFILL=0` su entrambi sono identici bit per bit.
- **`--kvz` e snapshot**: KVZ identico al bit (`Gemma 4 E2B` con `--ctx 2048`: KV `36 → 27.6 MiB`; `Qwen3-0.6B` a 300 token: 109 KB di overflow). Gli snapshot funzionano con tutti i modelli, anche con `--kvz`.
- **Requisiti**: Vulkan 1.2 con buffer device address, scalar block layout, memoria a 16 bit, `shaderInt64` e dimensione dei subgroup 32 (wave64 gira come due cluster da 32 corsie). Per compilare serve `glslc` (`GLSLC=path`). `lavapipe` non è supportato. Su AMD funziona ma non è ancora ottimizzato: resoconti da uno Strix Halo in [#25](https://github.com/AmaLS367/AmaFloat/issues/25) e da una Radeon RX 9070 in [#48](https://github.com/AmaLS367/AmaFloat/issues/48). Intel UHD (TGL) funziona correttamente (`0.2 tok/s` su Gemma 4 E2B).
- **Validazione**: `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan` (replicato in `.github/workflows/vulkan-hw.yml`).

</details>

<a id="metal-engine"></a>

### Motore Metal (`amafloat-run --backend metal`)

> [!NOTE]
> Sviluppato senza un Mac: l'MSL 3.0 generato è testato in un emulatore su CPU e il codice host di Metal è compilato per `aarch64-apple-darwin`. Le prime esecuzioni su hardware reale (M3 Max, Qwen3-0.6B e Qwen3-8B) danno logit identici per BF16 e `--hz`; `--hz` risparmia il 28–30% della memoria dei pesi ma decodifica al 35–42% della velocità BF16 ([risultati](../../community-benchmarks.md#12-apple-m3-max)). Benchmark e ottimizzazioni sono benvenuti!

Condivide esattamente lo stesso motore Rust (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) sopra l'API `device.rs` di `amafloat-gpu`, con `ops.comp` compilato in fase di build (`glslc` → `spirv-cross --force-temporary` → MSL 3.0). Sugli Apple Silicon a memoria unificata tutti i buffer usano memoria condivisa (esperti di Qwen4 senza copia, `--kv-host` e aree temporanee del prefill). Supporta tutti i modelli e i flag di Vulkan (`--hz`, `--kvz`, prefill a blocchi, snapshot, `amafloat-serve`).

| Verifica del percorso Metal (emulatore MSL su CPU) | rispetto al riferimento (teacher-forced) | BF16 vs `--hz` | KVZ rispetto a KV normale |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | max \|Δlogit\| 0.28 (rif. CPU), greedy identico | identico al bit | identico al bit |
| **Qwen3.5-0.8B** | max \|Δlogit\| 0.47, greedy identico | identico al bit | identico al bit |
| **Gemma 4 E2B** `--hz` | max \|Δlogit\| 0.63 rispetto al megakernel CUDA | — | — |
| **Qwen4 MoE** (prova a 6 strati) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | identico al bit | — |
| **Suite sintetica a 2 strati** (Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | Suite `cargo test` completa (`KVZ`, `--kv-host`, `--expert-cache`, ripiego del prefill, snapshot) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Note sull'emulatore Metal e sulla compilazione per macOS</strong></summary>

- La memoria threadgroup è di 32 KB sulle GPU Apple (un ingresso di matrice preparato come bf16 ci sta fino a `K` = 15360; quelli più larghi, come l'MLP di Muse Glimmer 30B, sono preparati nella memoria del dispositivo). `AMAF_MTL_CORES` sostituisce il numero stimato di core GPU; `AMAF_MTL_U64=1` seleziona le build con flussi a 64 bit.
- Verifica con l'emulatore CPU su Linux: `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### Kernel GPU autonomi (`amafloat-gpu`)

Il set di kernel di `mistral.rs` (`hgemv` + bias, `dequant_bf16`, `gather_rows`) e l'`hgemv8` a 8 bit (`LB = 8 / 10 / 12`), implementati in Vulkan compute (GLSL → SPIR-V) e Metal (MSL) con parità esatta al bit rispetto a `reference.rs`.

`gpu-bench` (Vulkan, RTX 3050 Laptop, matrici dello strato 0 di Qwen3.5-0.8B — Huffman contro BF16 normale):

| Matrice | BF16 | Huffman (Vulkan) | Accelerazione su Vulkan | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us` (`71.5 us` con `--gps 32`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong>Comandi di <code>amafloat-gpu</code> e note sull'hardware</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- Verificato esatto al bit su RTX 3050 (replica FTZ) e sulla iGPU Intel UHD (TGL) (`DenormPreserve`). Intel UHD è ~10× più lenta di BF16 a causa dei registri riversati in memoria in SIMD32 (333 spill).
- 8 bit (`LB = 10`, il predefinito per FP8 / INT8): x0.58–0.62 rispetto agli 8 bit normali su Vulkan (x0.45 con `LB = 12`); CUDA x0.67–0.79. `AMAF_VK_STATS=1` stampa le statistiche della pipeline.

</details>

---

<a id="how-it-works"></a>

## ⚙️ Come funziona

Ogni valore BF16 è composto da un **byte alto di 8 bit** (segno + i 7 bit alti degli 8 di esponente — molto sbilanciato nelle reti neurali addestrate) e da un **byte basso di 8 bit** (ultimo bit di esponente + 7 bit di mantissa — entropia quasi uniforme).

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

In `mistral.rs` (`AmaFloatLayer`), i pesi restano compressi in VRAM e ogni operazione segue il proprio percorso:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Approfondimento tecnico: layout GPU, decodifica nei registri, prefill a blocchi e verifica speculativa</strong></summary>

- **Layout (`crates/amafloat-core/src/hgemv.rs` &amp; `hgemv2.rs`)**: Huffman canonico sul byte alto (`≤ 8` bit → LUT da 256 voci in memoria condivisa), byte basso non compresso. Righe raggruppate con `R = 4`, gruppi in slice, 4 flussi di bit indipendenti per corsia in colonne di parole per letture coalescenti. HZ2 (predefinito nel megakernel CUDA) accoppia flussi in avanti e all'indietro con altezze per coppia e suggerimenti di prefetch `L2::128B`.
- **Ciclo di decodifica e schedulazione**: buffer di registro da 64 bit allineato a sinistra, riempito con una parola di anticipo; le FMA mantengono l'ordine di valutazione di `dot8`. I warp del megakernel prendono le slice da una coda di lavoro atomica, portando la prima slice in L2 prima della barriera della griglia.
- **Accesso casuale alle righe (embedding)**: offset di bit ogni 4 gruppi (~3.8 MB) nel megakernel, oppure ricerca della slice in O(1) + decodifica di una riga per warp in `mistral.rs` (`amafloat_gather_rows`) senza VRAM aggiuntiva.
- **Profilo di registri / potenza**: `128` registri, `2` blocchi/SM, `0` spill. Sulla RTX 3050 Laptop da 40 W il decodificatore è limitato dalla ALU (`~1360 MHz` contro `~1560 MHz` per BF16).
- **Prefill a blocchi**: tabelle di operazioni per token in blocchi di `AMAF_PREFILL_T` (512; una matrice decodificata serve 2 blocchi con `--hz`, una copiata 4 con `--offload`); le GEMV diventano `pf_stage` → `pf_dequant` → GEMM cuBLAS → `pf_finish`; `sm_80+` usa un'attenzione su tensor core in stile FlashAttention-2 (`fattn.cu`).
- **Verifica speculativa (`SPEC_T = 4`)**: decodifica ogni peso una volta per 4 token candidati nell'esatto ordine di somma della decodifica; gli anelli DeltaNet/conv salvano e ripristinano gli stati accettati, così gli output greedy restano identici al byte.
- **Microbenchmark**: `gemv-bench hg` isola Huffman contro BF16 (`x1.17–1.31` su RTX 3050); `--profile` con `-DHZ_TRACE` dà le linee temporali per blocco.

</details>

---

<a id="architecture"></a>

## 🏗️ Architettura e struttura del repository

| Componente | Ruolo |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | Codec in puro Rust (zero dipendenze ML/GPU) Huffman, varbit (`1..=64` bit) e griglie di quantizzazione nascosta (`rowint.rs`), contenitore `.amaf` (v3–v6, legge v1 e v2; CRC-32 per tensore), lettore safetensors, statistiche di entropia, layout GPU (`hgemv.rs`, `hgemv2.rs`) e GEMV / dequantizzazione / raccolta di righe su CPU con rayon (`cpu.rs`) |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | CLI `amafloat`: `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`, `mod` ([guida](cli.md)) |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | Modifiche dei pesi (LoRA, DoRA, IA³, Heretic, delta, sostituzione) per modelli `.amaf`: fusione e overlay, su CPU e CUDA ([docs](modifications.md)) |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | Lo scanner di pattern dietro `amafloat scan`: trova struttura comprimibile nei modelli `.gguf`, `.safetensors` e `.amaf` e ne calcola il valore in byte ([documentazione](cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | Megakernel CUDA persistente (`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, prefill a blocchi), motori Vulkan e Metal (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), riferimenti candle (`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, `amafloat-serve` OpenAI/Ollama/Anthropic, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Kernel Vulkan (`amafloat.comp`, `vulkan.rs`) e Metal (`amafloat.metal`, `metal.rs`) (GEMV BF16 / 8 bit, dequantizzazione, raccolta); kernel unificati del motore (`ops.comp` → SPIR-V / MSL) dietro `device.rs`; replica CPU (`reference.rs`), `gpu-bench`, emulatori MSL su CPU (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | Decodificatori CUDA di blocchi e dizionari, misure di VRAM e ricerca di formule condivisi da CLI e adattatore PyTorch; si compila senza Python e PyTorch |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | Pacchetto PyTorch / `diffusers` **`amafloat-torch`** (`import amafloat`, distinto dal pacchetto CLI `amafloat` su PyPI): pesi BF16/FP16/F32 codificati con Huffman e pesi impacchettati su griglie prequantizzate in VRAM, decodificati per gruppo (`kernels/flat.cu`) con prefetch su flusso laterale, condivisione dei pesi legati, `pin_large`, `save` / `load`, `set_budget` e nodi ComfyUI in [`comfyui/`](../../../comfyui) ([docs/diffusion.md](diffusion.md), [docs/hidden-quantization.md](hidden-quantization.md)) |
| Integrazione in `mistralrs-quant` | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), kernel CUDA (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), percorso CPU tramite `amafloat_core::cpu` e ripiego su `UnquantLinear` |

---

<a id="roadmap"></a>

## 🗺️ Roadmap

### ⚡ Velocità

Dove la decodifica BF16 è già limitata dalla banda di memoria, `--hz` dovrebbe essere nettamente più veloce di BF16. Fuori da CUDA non lo è ancora, perché il limite è il decodificatore Huffman. In tutto questo l'output resta identico bit per bit.

- [ ] Benchmark del decodificatore: diverse varianti del kernel GEMV cronometrate con un solo breve comando, per chi prova con GPU AMD e Apple
- [ ] Decodifica `--hz` su Metal: 32–42% della velocità BF16 su un M3 Max ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Prima flussi a 64 bit (`AMAF_MTL_U64=1`), poi un profilo per kernel
- [ ] Decodifica BF16 di Muse Glimmer 30B su Metal: 2.0 tok/s su 128 token su un M3 Max, llama.cpp ~7.1 ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Prima misurare quanto costa leggere gli input larghi del GEMV dalla memoria del dispositivo: un modello più piccolo con e senza (`AMAF_VK_XCAP`)
- [ ] Metal, esecuzioni lunghe di modelli grandi: lo stesso modello fa 4.1 tok/s su 16 token e 2.0 su 128. Capire perché (pressione sulla memoria, calore o il nostro codice)
- [ ] Decodifica `--hz` di Vulkan su AMD: solo +3.5% / +4.1% rispetto a BF16 per Qwen3-4B / 8B su una RX 9070 ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), 13.9 tok/s per Qwen4-35B-A3B su Strix Halo ([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). Gli spill SGPR in `op_gemv_hz` sono spariti (divisioni a 64 bit); da rimisurare su una scheda reale
- [ ] Modelli minuscoli con `--hz`: −20.9% per Qwen3.5-0.8B su una RX 9070, −57.9% per Qwen3-0.6B su un M3 Max
- [ ] Prefill su Metal: istruzioni matriciali SIMD-group per il GEMM (Qwen3-8B BF16 legge 241 tok/s su un M3 Max, llama.cpp 827 su un prompt più lungo; Muse Glimmer 30B 5–24 tok/s su 177 token, variabile tra le esecuzioni)
- [ ] Prefill su Vulkan: GEMM con cooperative matrix e un kernel di attention per il prefill
- [ ] Prefill con `--hz`: ogni blocco decodifica prima ogni matrice in BF16 (da −8% a −30% per Qwen3-4B su una RX 9070)
- [ ] Tempo di caricamento con `--hz`: salvare il layout GPU in `.amaf` invece di ricomprimere i pesi a ogni avvio (Qwen3-8B su una RX 9070: 12.4 s, BF16 5.1 s)

### Prossimi passi

- [ ] Supporto per i motori basalt / strata
- [ ] Vulkan: `--offload` per i modelli densi
- [ ] Windows: provare la TUI e l'installer di ComfyUI su un PC reale

### Più avanti

- [ ] Diffusione: benchmark di FLUX.1 / Wan 14B / SD3.5, con la velocità LoRA sui modelli larghi
- [ ] Tabelle di n-grammi compresse oltre le letture `.amaf` a blocchi di Qwen4: ricerca O(1) veloce per carichi generici

### `--bit-split` su altri fronti

- [ ] MoE più grande della RAM: i bit esatti degli esperti usati di rado sull'SSD
- [ ] Con `--offload`: alcuni strati della griglia anche nella RAM dell'host, per modelli densi 7–8B su 4 GB
- [ ] Con `--kvz`, per contesti più lunghi nella stessa VRAM
- [ ] Gemma 4 da `.amaf`: leggere singole righe dell'embedding per strato
- [ ] `--gpus`
- [ ] Vulkan e Metal

### In attesa di hardware

- [ ] Metal: GEMV multi-token per `--parallel`

### Ricerca

- [ ] Prevedere i pesi da altre righe, oltre l'entropia per singolo peso

### Esperimenti

Idee da costruire e misurare, non impegni. Restano solo se risultano più veloci a parità di output.

- 🧪 `--bit-split`: una bozza con semplici pesi a 5–6 bit senza codici Huffman. La bozza richiede più della metà del tempo ed è limitata dalla decodifica, non dalla banda di memoria
- 🧪 `--bit-split`: controllare 8 token per passata sui pesi invece di 4, il che potrebbe rendere convenienti bozze più lunghe

<details>
<summary><strong>Traguardi raggiunti (19 completati)</strong></summary>

- [x] Codec e contenitore: `.safetensors` ↔ `.amaf` (CRC-32 per tensore, larghezze di bit arbitrarie `1..=64`, GEMV a 8 bit `FP8`/`INT8`, quantizzazione nascosta `rowint` / `f32_wide`), riferimento CPU (`amafloat-core`)
- [x] CLI `amafloat` su PyPI (`pip install amafloat`) + ZIP autonomi nelle GitHub Release con `run`, `serve`, `benchmark`, `pull`, `doctor` e gli strumenti del codec
- [x] Megakernel CUDA persistente veloce in BF16 (~90% della roofline) e decodifica Huffman in VRAM con `--hz` (flussi accoppiati HZ2 + prefetch `L2::128B`)
- [x] `K % 256 ≠ 0` nativo in `HgemvLayout` (senza riempimento di zeri)
- [x] Architetture: Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5 (DeltaNet + attenzione con gate), LFM3, Gemma 4 (denso), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3 (strati ciclici), Dory 2.0 (strati ciclici, CUDA), Qwen4-35B-A3B MoE (`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] Decodifica speculativa (prompt lookup con `--spec` su tutti i modelli del megakernel tranne Dory 2.0), teste MTP di Qwen3.5 e SenseNova-Loop (`--mtp`) e modelli di bozza DFlash 2 (`--dflash`, ×1.24–×1.90 su Nanbeige4.3-3B), output identico al byte
- [x] Elaborazione in batch delle richieste concorrenti in `amafloat-serve` (`--parallel`, fino a 4 richieste per passo, logit identici bit per bit; tutti i modelli su CUDA e Vulkan, Qwen4 MoE compreso; anche con `--kvz`, e su CUDA con `--bit-split`)
- [x] Divisione degli strati su più GPU (`--gpus 0,1`, divisioni disuguali con `--gpu-layers`) nel megakernel CUDA, in `serve` e `benchmark`
- [x] Spostamento degli strati su CPU/RAM per i modelli densi (`--offload`): via PCIe, identico al bit, oppure sulla CPU; megakernel CUDA
- [x] Pesi divisi per bit ([`--bit-split`](#bit-split)): 43–44 % della dimensione dei pesi BF16 in VRAM (34 % con `grid`), gli altri bit nella RAM host, output greedy identico al bit, ogni modello denso; megakernel CUDA
- [x] Prefill a blocchi (GEMM cuBLAS + kernel su tensor core `sm_80+` in stile FlashAttention-2)
- [x] Cache KV compressa senza perdita (`--kvz`) su CUDA, Vulkan e Metal
- [x] Server OpenAI / Ollama / Anthropic (`amafloat-serve`): streaming, chiamate a strumenti, output strutturato (`llguidance`), logprob, `n`, cache delle conversazioni (`--cachez`: compressa senza perdita)
- [x] Integrazione in `mistral.rs` (`--isq amaf` su CUDA e CPU)
- [x] Backend Vulkan (`amafloat-run` / `amafloat-serve --backend vulkan` + kernel `amafloat-gpu`): prefill a blocchi (×4.7–×8.9), `--kvz`, snapshot, Qwen4 MoE
- [x] Backend Metal (`--backend metal`): kernel MSL 3.0 e motore verificati in emulazione su CPU e con la build `aarch64-apple-darwin`
- [x] Backend OpenGL (`--backend opengl`, Linux): modelli tipo Llama in BF16 su GPU senza Vulkan, provato su una GT 730 Fermi
- [x] Diffusione (`amafloat-torch` + nodi ComfyUI): SANA 600M (`−280 MiB`), Wan2.1 1.3B (`−896 MiB`), ibrido di VRAM con `set_budget`
- [x] CI senza GPU: rustfmt, clippy `-D warnings`, test, verifica degli SDK con `--engine mock`, build in container del PTX CUDA

</details>

---

<a id="contributing"></a>

## 🤝 Contribuire

Segnalazioni di bug, benchmark sul tuo hardware (soprattutto Apple Silicon e GPU AMD) e nuove architetture sono benvenuti: vedi [CONTRIBUTING.md](../../../CONTRIBUTING.md). `scripts/check.sh` esegue ciò che esegue la CI, senza GPU. Che cosa è cambiato e quando: [CHANGELOG.md](../../../CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Lavori precedenti e licenza

| Progetto | Relazione |
| :--- | :--- |
| **DFloat11** | Compressione dei pesi senza perdita con codifica entropica per gli LLM |
| **[NWC](https://github.com/parda21/NWC)** | Compressione neurale dei pesi |
| **[nf12](https://github.com/dphnAI/nf12)** | Compressione senza perdita o quasi dei pesi in virgola mobile |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Decompressione veloce su GPU per servire gli LLM |
| **[q12h](https://github.com/wcarsond/q12h)** | bf16 senza perdita a passo fisso per i pesi e la cache KV di FlashAttention (Q12KV); ha ispirato la compressione senza perdita della cache KV di AmaFloat |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | Motore di inferenza LLM ad alte prestazioni in Rust che ospita l'integrazione `--isq amaf` |

Distribuito con licenza [Apache-2.0](../../../LICENSE).

---

[🌐 Tutte le lingue](../README.md) · [Riga di comando](cli.md) ➡️
