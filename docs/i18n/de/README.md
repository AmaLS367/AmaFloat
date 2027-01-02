🌐 [English](../../../README.md) · [Русский](../ru/README.md) · [简体中文](../zh-CN/README.md) · [日本語](../ja/README.md) · [한국어](../ko/README.md) · [Español](../es/README.md) · [Português (Brasil)](../pt-BR/README.md) · [Français](../fr/README.md) · **Deutsch** · [Italiano](../it/README.md) · [Türkçe](../tr/README.md)

**Überblick** · [Kommandozeile](cli.md) · [Server](serving.md) · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../../README.md).

---

<p align="center">
  <img src="../../readme/amafloat-avatar.webp" width="260" height="260" alt="Emblem des AmaFloat-Projekts">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Verlustfreie Kompression von BF16-Gewichten und Inferenz-Laufzeit: bitgenaue Gewichte, ~33% weniger VRAM, schnelleres Decoding</strong></p>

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
  <sub>SmolLM2 · Qwen2.5 / 3 / 3.5 / 4 · LFM3 · Gemma 4 · Phi-3.5 / 4-mini · Nanbeige 4.3 · SenseNova-Loop · Dory 2.0 · Muse Glimmer 1.5: von Laptops mit 4 GB bis zu Qwen3.5-9B auf einer T4 mit 16 GB, Qwen4-35B-A3B und Muse Glimmer 1.5 30B</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Im Browser ausprobieren: fertiges CUDA-Archiv auf Colab, BF16 und <code>--hz</code> auf einer kostenlosen T4 vergleichen</sub>
</p>

<p align="center">
  <a href="#quick-start">Schnellstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#speculative-decoding">Spekulativ und MTP</a> ·
  <a href="#bit-split">Bit-Split</a> ·
  <a href="#qwen4-moe">Qwen4 MoE</a> ·
  <a href="#variants">Modellvarianten</a> ·
  <a href="#diffusion">Diffusion und ComfyUI</a> ·
  <a href="#speech">Sprache</a> ·
  <a href="#vulkan-engine">Vulkan &amp; Metal</a> ·
  <a href="#mistralrs">mistral.rs</a> ·
  <a href="serving.md">Server</a> ·
  <a href="older-gpus.md">Ältere GPUs</a> ·
  <a href="#how-it-works">Funktionsweise</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

**AmaFloat** ist ein verlustfreier Kompressions-Codec und eine Inferenz-Laufzeit mit mehreren Backends für LLMs und Diffusionsmodelle in BF16, geschrieben in reinem Rust, CUDA, Vulkan und Metal: **bitidentische Ausgaben, ~33% weniger VRAM, schnelleres Decoding**.

Jedes BF16-Gewicht bekommt nur so viele Bits, wie sein Exponent wirklich braucht, statt pauschal 16 Bits. Die Gewichte bleiben Huffman-kodiert im VRAM und werden innerhalb des GEMV-Kernels direkt in Registern dekodiert, ohne Kalibrierungsdaten, ohne Perplexitätsverlust und ohne Quantisierungsfehler.

- 🎯 **Bitgenaues, verlustfreies BF16 (~67% der Größe).** Komprimiert Gewichte auf **66.9–67.7%** ihrer BF16-Größe in `.amaf` (CRC-32 pro Tensor; Dateien sind v3, und v4–v6 nur, wenn [versteckte Quantisierung](hidden-quantization.md), ein Delta gegen ein Basismodell oder gepackte quantisierte Gewichte es erfordern) mit einem **laut SHA-256 bitidentischen** Roundtrip, ohne Perplexitätsverlust und ohne Kalibrierungsdatensatz.
- 🚀 **Schnelleres Decoding, und Modelle, die nicht passten, laufen jetzt mit voller Geschwindigkeit.**
  - **RTX 5080 16 GB:** **+16.8% bis +27.2%** schneller bei 4B–7B-Modellen im VRAM (`Qwen3-4B` `108.5 → 131.2`, `Gemma 4 E4B` `83.7 → 97.8`, `Mistral-7B-v0.2` `65.7 → 83.6 tok/s`, bei **2.0–3.7 GiB** Ersparnis) und **×15.0 bis ×27.1** bei 8B–9B-Modellen, weil alle Gewichte im VRAM bleiben, statt überzulaufen (`Llama-3.1-8B` `5.3 → 79.4`, `Qwen3-8B` `2.6 → 70.6`, `Qwen3.5-9B` `3.0 → 71.1 tok/s`).
  - **RTX 3050 4 GB:** **Gemma 4 E2B** läuft verlustfrei mit **42.5 tok/s** in `3144 MiB` (BF16 braucht allein für die Gewichte `4384 MiB` und passt nicht); **LFM3-1.7B** läuft im Megakernel **+23.3%** schneller (`47.2 → 58.2 tok/s`) und in `mistral.rs` **×16.7** schneller, weil alle 24 Schichten auf der GPU bleiben.
  - *Ehrliche Grenze:* Winzige 0.6B-Modelle können auf sehr schnellen oder ALU-schwachen GPUs durch die ALU begrenzt sein (`+15.9%` RTX 3050, `+2.0%` RTX 4080M, `−8.3%` RTX 5080, `−34.8%` RTX 2050, `~−10%` T4); die größten Zugewinne gibt es bei Modellen ab 1.7B+ oder immer dann, wenn der VRAM knapp ist.
- ⚡ **Kompletter verlustfreier Beschleunigungs-Stack.** **Spekulatives Decoding (`--spec` / `--mtp`)** erreicht **×2.5–×2.7** (`102 → 277 tok/s` bei Code-Änderungen mit Qwen3.5-0.8B, byteidentische Ausgabe), der **verlustfreie KV-Cache (`--kvz`)** drückt den KV-VRAM auf **0.77–0.81×**, und der **MoE-Experten-Cache (`--expert-cache`)** lässt die 114 GB von **Qwen4-35B-A3B** mit **57.1 tok/s** (**×2.6**) in einem GPU-Budget von 32 GB laufen.
- 🎨 **Bitidentische Diffusion in `diffusers` und ComfyUI.** `amafloat-torch` lässt sich direkt einsetzen und spart **−280 MiB** bei SANA 600M (`+0.7%` pro Schritt bei 2048²) und **−896 MiB** Spitzen-VRAM bei Wan2.1 1.3B auf einer 4-GB-Karte, mit anpassbarem VRAM-Budget (`set_budget`).
- 🗣️ **Sprachausgabe auf einem Laptop mit 4 GB.** Qwen3-TTS spricht 10 Sprachen über `amafloat-tts` oder die Speech-API von OpenAI; das 1.7B-Modell läuft mit **1.8× Echtzeit**, wo BF16 nicht passt ([mehr](#speech)).
- 🌐 **Installation in einer Zeile und breites Ökosystem.** `pip install amafloat` (Vulkan unter Windows und Linux), portabler CUDA-Megakernel (`sm_75+`), Metal 3 für Apple Silicon, API-Server für OpenAI / Ollama / Anthropic (`amafloat serve`), `mistral.rs --isq amaf` und der `.amaf`-Codec in reinem Rust (`amafloat-core`, ohne ML- oder GPU-Abhängigkeiten).

---

<a id="quick-start"></a>

## 🚀 Schnellstart

Installiere [AmaFloat von PyPI](https://pypi.org/project/amafloat/) und starte einen Chat im Terminal. Die PyPI-Wheels enthalten die **Vulkan**-Engine für **Windows x64** und **Linux x86-64 (glibc 2.39+)**: Rust-Compiler und CUDA-Toolkit sind nicht nötig (nur ein Vulkan-GPU-Treiber und `curl`).

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Ersetze das Beispiel durch **eine beliebige kompatible Modell-ID von Hugging Face, ein Kürzel (`amafloat models`) oder ein lokales Verzeichnis**. Beim ersten Start vom Hub lädt AmaFloat fertige `.amaf`-Gewichte herunter, falls vorhanden; sonst lädt es BF16-`.safetensors` und komprimiert sie Shard für Shard verlustfrei in den lokalen Cache (`~/.amafloat/models`).

Tippe eine Nachricht und drücke Enter. Mit `/clear` beginnst du ein neues Gespräch, mit `/exit` beendest du.

### Einen API-Server für OpenAI / Ollama / Anthropic starten

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Richte einen beliebigen OpenAI-Client auf `http://127.0.0.1:8080/v1` (derselbe Server bedient auch Ollamas `/api/chat` und Anthropics `/v1/messages`).

> [!TIP]
> **Du willst den CUDA-Megakernel (`--mtp`, `--offload`, `--bit-split`, mehrere GPUs, maximaler NVIDIA-Durchsatz)?** Baue aus den Quellen mit `cargo build --release -p amafloat-cli -p amafloat-engine`; siehe [Aus den Quellen bauen](cli.md#source-builds).
>
> 🕰️ **Eine GTX 1060 oder eine andere ältere Karte?** Sieh nach, was passt und wie es läuft: [Alte GPU, Gewichte in voller Präzision](older-gpus.md).
>
> 🧟 **Sogar Fermi läuft.** Eine GT 730 von 2010, ohne Vulkan und CUDA, chattet mit 18 tok/s und BF16-Gewichten in voller Präzision: [OpenGL-Backend](older-gpus.md#opengl).
>
> **[Anleitung zum CLI-Paket](cli.md)** · [Eigenständige ZIP-Downloads](https://github.com/AmaLS367/AmaFloat/releases/latest) · [Anleitung zu Server und Clients](serving.md) · [vLLM](vllm.md) · [Sprachausgabe](speech.md) · [Diffusion und ComfyUI](diffusion.md) · [Versteckte Quantisierung](hidden-quantization.md)

---

### Unterstützte Backends

| Backend | Status | Hinweise |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Unterstützt | Persistenter Megakernel (`amafloat-run` / `amafloat-serve`), spekulatives Decoding (`--spec` / `--mtp` / `--dflash`; `--spec` / `--dflash` auch auf Vulkan) und `mistral.rs --isq amaf`. Ein einziger Build läuft dank `sm_75`-PTX auf jeder NVIDIA-GPU ab Turing (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx) (`sm_70` V100 mit CUDA 12 ungetestet). **Pascal** (GTX 10xx, P100) hat einen eigenen Build: [`sm_60` mit CUDA 12](older-gpus.md), 🧪 noch nicht auf so einer GPU gelaufen. |
| **Vulkan** (`1.2`) | ✅ Unterstützt | Grundlage von `pip install amafloat` und den eigenständigen ZIPs (`--backend vulkan` auf AMD, Intel, NVIDIA): Llama-artige Modelle, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer 1.5, Qwen4 MoE mit Experten in host-sichtbarem Speicher; BF16, `--hz`, `--kvz`, gebündelter Prefill, Snapshots ([Details](#vulkan-engine)). |
| **Metal** (`Metal 3`) | ✅ Unterstützt | Apple Silicon (`--backend metal`): dieselbe Engine und generierte MSL-Kernel (`ops.comp` → SPIR-V → MSL), alle Modelle und Optionen von Vulkan ([Details](#metal-engine)). Auf einem M3 Max liefern BF16 und `--hz` identische Logits ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50)). Noch nicht auf Geschwindigkeit optimiert. |
| **OpenGL** (`4.3`) | ✅ Unterstützt | Linux, `--backend opengl`, Build aus dem Quellcode: GPUs ohne Vulkan und ohne aktuelles CUDA. Llama-artige Modelle in BF16 (ohne `--hz`). Eine GT 730 der Fermi-Familie führt SmolLM2-135M mit 18 tok/s aus ([Anleitung](older-gpus.md#opengl)). Neu, für sehr alte GPUs gedacht. |
| **CPU** | ✅ Unterstützt | `mistral.rs --cpu --dtype bf16 --isq amaf` (~46% weniger RAM dank gemeinsamem `HgemvLayout`), `amafloat-run --engine candle --cpu` und `amafloat bench`. |
| **PyTorch / ComfyUI** | ✅ Unterstützt | `amafloat-torch` (`crates/amafloat-torch`, `import amafloat`) + [`comfyui/`](../../../comfyui)-Nodes für `diffusers` / Wan2.1 / SANA ([Details](#diffusion)). |

---

<a id="benchmarks"></a>

## 📊 Benchmarks

Wenn nicht anders angegeben, stammen die GPU-Messungen des Maintainers von einer **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`, ~172 GB/s gemessene Spitze, 40 W Leistungslimit)**.

> [!TIP]
> **Miss auf deinem Rechner:** Starte `python3 scripts/benchmark.py` (GPU oder nur CPU, ein Befehl) und teile das Ergebnis. Alle Einsendungen der Community: [docs/community-benchmarks.md](community-benchmarks.md).
>
> **Du willst ein anderes Modell?** [Wünsch dir Kompression oder Benchmarks](https://github.com/AmaLS367/AmaFloat/issues/new?template=model_request.yml): Der Modellname genügt.

### RTX 5080 16 GB (4B–9B): schneller im VRAM, ×15–×27, wenn BF16 überläuft

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-5080-benchmarks-dark.svg">
  <img src="../../assets/rtx-5080-benchmarks-light.svg" alt="Community-Benchmarks auf RTX 5080 16 GB: gesamter VRAM und Decoding-Geschwindigkeit, BF16 gegen AmaFloat --hz, für Qwen3-4B, Gemma-4-E4B-it, Mistral-7B-v0.2, Llama-3.1-8B, Qwen3-8B und Qwen3.5-9B" width="900">
</picture>

Greedy-Decoding mit Batch 1, 400 Tokens, Windows 11 ([Community-Läufe #4–#9](community-benchmarks.md#rtx-5080-4b-9b)):

| Modell | BF16-Decoding | `--hz`-Decoding | Beschleunigung | VRAM Δ | Logits gegenüber BF16 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3-4B-Instruct-2507** | `108.5 tok/s` | **`131.2 tok/s`** | **+21.0%** | `−2080 MiB` | identisch |
| **Gemma-4-E4B-it** | `83.7 tok/s` | **`97.8 tok/s`** | **+16.8%** | `−2142 MiB` | identisch |
| **Mistral-7B-Instruct-v0.2** | `65.7 tok/s` | **`83.6 tok/s`** | **+27.2%** | `−3808 MiB` | `\|diff\|` ≤ 0.094 |
| **Llama-3.1-8B-Instruct** | `5.3 tok/s` *(läuft über)* | **`79.4 tok/s`** | **×15.0** | `−2838 MiB` | `\|diff\|` ≤ 0.109 |
| **Qwen3-8B** | `2.6 tok/s` *(läuft über)* | **`70.6 tok/s`** | **×27.1** | `−2541 MiB` | `\|diff\|` ≤ 0.188 |
| **Qwen3.5-9B** | `3.0 tok/s` *(läuft über)* | **`71.1 tok/s`** | **×23.4** | `−2160 MiB` | `\|diff\|` ≤ 0.125 |

### Verlustfreie Gewichtskompression (`.safetensors` → `.amaf`)

<p align="center">
  <img src="../../readme/compression.webp" width="960" alt="BF16-Gewichte aus .safetensors, komprimiert zu .amaf: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, laut SHA-256 bitidentischer Roundtrip">
</p>

| Modell | BF16-Größe | `.amaf`-Größe | Verhältnis | Roundtrip-Prüfung |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Bitidentisch (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Bitidentisch |

Vollständige Tabelle der Größen auf der Platte (bis zu **Qwen4-35B-A3B**: `113.647 → 76.309 GB`, **67.1%**; **Muse Glimmer 1.5 30B**: `59.553 → 40.126 GB`, **67.4%**): [docs/model-benchmarks.md#size-on-disk](model-benchmarks.md#size-on-disk).

> [!TIP]
> **8 Bit (`FP8` / `INT8`), beliebige Bitbreiten (`1..=64`) und versteckte Quantisierung**: `.amaf` verarbeitet jeden `.safetensors`-Dtype (`~82.6%` bei `FP8 E4M3`, `~88.3–89.0%` bei `INT8`, CRC-32 pro Tensor; siehe [docs/varbit-and-8bit.md](varbit-and-8bit.md)) und erkennt automatisch dequantisierte Raster (`int2`–`int8`, `FP8 E4M3`, `FP4 E2M1`) und BF16-Gewichte in F32 (`57–71%` Ersparnis bei vollständig quantisierten Checkpoints; siehe [docs/hidden-quantization.md](hidden-quantization.md)). Dateien, die keine neuere Kodierung brauchen, bleiben v3.

<a id="mistralrs"></a>

### Ende-zu-Ende in `mistral.rs` (`--features cuda`, ohne `flash-attn`)

Integriert als `IsqType::AmaFloat` (`--isq amaf`): komprimiert lineare Projektionen und gebundene Embeddings und fällt bei unpassenden Formen oder Dtypes automatisch auf `UnquantLinear` zurück.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 übersprungen, CUDA Graphs aktiv)

<p align="center">
  <img src="../../readme/mistral-qwen.webp" width="960" alt="Qwen3.5-0.8B in mistral.rs: 512 MiB weniger VRAM, 420 MiB mehr frei, 2.2–2.6x KV-Cache-Kontext, Decoding 6.8% schneller">
</p>

| Messgröße | Reines BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Differenz |
| :--- | :--- | :--- | :--- |
| **VRAM-Belegung (Start)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **Freier VRAM nach dem Start (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Automatisches KV-Cache-Budget** | `48 MiB` (`4,096` tok) | `107–127 MiB` (`9,056–10,784` tok) | **×2.2–2.6 Kontext** |
| **Decoding (`bench`, 128 tok @ d4, 3 Durchgänge)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % schneller** |
| **Prefill / TTFT (`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (temporäres Entpacken) |
| **Prefill / TTFT (`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (temporäres Entpacken) |

#### LFM3-1.7B (`3.3 GB` in BF16: Vorführung für 4 GB VRAM)

<p align="center">
  <img src="../../readme/mistral-lfm3.webp" width="960" alt="LFM3-1.7B auf einer GPU mit 4 GB: BF16 lagert 6 von 24 Schichten auf die CPU aus, AmaFloat behält alle 24 auf der GPU, Decoding 16.7x schneller">
</p>

| Messgröße | Reines BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Differenz |
| :--- | :--- | :--- | :--- |
| **Passt zu 100% auf eine 4-GB-GPU (24/24 Schichten)** | **Nein** (`3439 MiB`, `0 MiB` bleiben für KV) | **Ja** (`ISQ AmaFloat x154`, alle 24 auf der GPU) | **Passt in 4 GB** |
| **VRAM-Belegung (24 Schichten auf der GPU)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **Freier VRAM nach dem Start** | `0 MiB` (Start komplett auf der GPU unmöglich) | `1345 MiB` (mit `16 MiB` KV / `512` Kontext) | **+1345 MiB** |
| **Funktionierende Schichtverteilung** | `18 GPU + 6 CPU` (automatische Auslagerung) | `24 GPU + 0 CPU` | **Keine Auslagerung auf die CPU** |
| **Decoding (`bench`, 64 tok @ d4, 2 Durchgänge)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 schneller** |
| **Prefill / TTFT (`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 schneller** |
| **Prefill / TTFT (`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 schneller** |

> [!NOTE]
> **Genauigkeit in `mistral.rs`**: Die CUDA-Tests von `mistralrs-quant` prüfen, dass `dequantize_w()`, das cuBLAS-Matmul mit `M > 1` und `embedding_forward` **Bit für Bit identisch** zu BF16 sind. Greedy-Decoding von Fakten stimmt Wort für Wort überein; lange Greedy-Fortsetzungen können nur bei fast gleichen Logits auseinanderlaufen, weil `hgemv` und das `gemv`/cuBLAS von `UnquantLinear` BF16-FMAs in anderer Reihenfolge summieren.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Qwen3.5-0.8B auf Intel Core i5-11400H, 6C/12T)

<p align="center">
  <img src="../../readme/cpu.webp" width="960" alt="Qwen3.5-0.8B auf der CPU: 46% weniger RAM, gleiche Decoding-Geschwindigkeit">
</p>

Gemessen mit `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` (`ISQ AmaFloat x187`); Speicher abgetastet über `/proc/<pid>/status` (`--prompt-len 16 --gen-len 16`). Ende-zu-Ende senkt `mistral.rs --cpu` den RAM im Dauerbetrieb um **~46%** bei gleicher Decoding-Geschwindigkeit (im isolierten `amafloat bench` kostet das Dekodieren im laufenden Betrieb dagegen Geschwindigkeit, `−79%` bis `−84%` gegenüber einem mit AVX2+FMA vektorisierten BF16-GEMV an der Grenze der Speicherbandbreite, für `~31%` kleinere Gewichte; siehe [CPU-Ergebnisse der Community](community-benchmarks.md#cpu-results)).

| Messgröße | Reines BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Differenz |
| :--- | :--- | :--- | :--- |
| **RSS im Dauerbetrieb (geladen / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **RSS-Spitze beim Laden (`VmHWM`, vorübergehend)** | `~3.88 GiB` | `~3.92 GiB` | Vorübergehend während der ISQ-Kodierung |
| **TTFT / Prefill (`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % langsamer (temporäres Entpacken) |
| **Decoding (`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Gleiche Decoding-Geschwindigkeit |

<a id="megakernel"></a>

### Eigenständiger persistenter Megakernel (`amafloat-run --hz`)

<p align="center">
  <img src="../../readme/megakernel.webp" width="960" alt="Früherer Benchmark des eigenständigen Megakernels mit Huffman-kodierten Gewichten"><br>
  <em>Früherer Lauf. Die Tabelle unten nutzt die <a href="model-benchmarks.md#rtx-3050">Benchmark-Suite für die RTX 3050</a>.</em>
</p>

Decoding von Qwen3.5-0.8B, Batch 1, BF16, RTX 3050 Laptop 4 GB (~172 GB/s gemessene Spitze):

| Engine | tok/s | ms/token | Anteil an der BF16-Speicher-Roofline |
| :--- | :--- | :--- | :--- |
| candle-Referenz | `58.1` | `17.2` | 51 % |
| CUDA-Kernel pro Operation + CUDA graph | `93.6` | `10.7` | 82 % |
| persistenter Megakernel (Standard in `amafloat-run`) | `101.9` | `9.81` | 89 % |
| **Megakernel, Huffman-kodierte Gewichte im VRAM (`--hz`)** | **`121.2`** | **`8.25`** | **Über der BF16-Roofline** |

- **Roofline**: 1.505 GB gelesene Gewichte pro Token / 172 GB/s = 8.75 ms; die DeltaNet-Zustände bringen ~36 MB `f32`-Lese- und Schreibzugriffe pro Token dazu (8.96 ms, davon erreicht der Megakernel 91%). Mittel aus 3 verschränkten Runden × 400 Tokens, 2026-12-18.
- **Bitgenauigkeit und VRAM (`--hz`)**: Logits und Greedy-Text über 400 Tokens sind bitidentisch zu BF16; VRAM `1640 → 1192 MiB` (Matrizen `1434 → 989 MiB` mit dem Standard-Layout HZ2), **+19.0% Decoding-Geschwindigkeit** (`101.9 vs 121.3 tok/s` in der [Benchmark-Suite](model-benchmarks.md#rtx-3050)).
- **Perplexität auf WikiText-2** (`wiki.test.raw`, 2047 Tokens): `12.6243` Megakernel, `12.6243` `--hz`, `12.6377` pro Operation, `12.6363` candle (die `10.8164` in [model-benchmarks.md](model-benchmarks.md#rtx-3050) bewerten die ersten 1023 Tokens).

---

### Unterstützte Modelle (CUDA, Vulkan und Metal)

Eine einzige Engine führt alle wichtigen Architekturen mit offenen Gewichten aus (BF16, `--hz` (im VRAM komprimiert), `--kvz` (komprimierter KV-Cache) und gebündelter Prefill), mit Logits, die bitidentisch zu BF16 sind (Dory 2.0: `--hz` und gebündelter Prefill auf CUDA, noch kein `--kvz`):

| Familie | `model_type` | Wichtige Merkmale der Architektur | Gemessene Höhepunkte |
| :--- | :--- | :--- | :--- |
| **Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon** | `llama`, `mistral`, `qwen2`, `qwen3`, `k2_horizon` | RMSNorm (auch gruppierte RMSNorm), GQA, RoPE (`default` / `linear` / `llama3`), optionaler q/k/v-Bias und q/k-Norm, gleitendes Fenster, SwiGLU, natives `K % 256 ≠ 0` | **RTX 3050:** Qwen3-0.6B `126.9 → 147.1 tok/s (+15.9%, −352 MiB)`, Qwen2.5-0.5B `153.0 → 174.3 (+13.9%, −288 MiB)`, SmolLM2-360M `195.5 → 201.9 (+3.3%, −192 MiB)`<br>**T4 16 GB:** Qwen2.5-7B (`10344 MiB`) und Qwen3-8B (`11528 MiB`) passen verlustfrei |
| **Qwen3.5** | `qwen3_5*` | Hybrid aus Gated DeltaNet + Attention mit Gate, optionaler MTP-Kopf (`--mtp`) | **RTX 3050:** `101.9 → 121.3 tok/s (+19.0%, −448 MiB)`<br>**RTX 5080:** Qwen3.5-9B `3.0 → 71.1 tok/s (×23.4)` |
| **SenseNova-Loop** | `sensenova_loop` | Qwen3.5-Schichten, von denen ein Bereich zweimal pro Token läuft (gemeinsame Gewichte, eigene Caches pro Durchlauf), zwei durch Hyper-Connections gemischte Residualströme, YaRN-RoPE, optionaler MTP-Kopf (`--mtp`) | **T4 16 GB:** [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) `8.3 tok/s` in `12754 MiB` (BF16 passt nicht); dasselbe Greedy-Token wie der eigene Code des Modells in 64 von 64 Schritten |
| **Dory 2.0** | `dory2` | Hybrid mit Schleifen: 24 von 52 Einzelblock-Schichten laufen bis zu 4 Mal pro Token (gemeinsame Gewichte, eigene Zustände pro Durchlauf), Blöcke mit Gated DeltaProduct, Attention und ReLU²-MLP, Modulation pro Durchlauf. CUDA, eine GPU; noch kein `--kvz` und kein spekulatives Decoding | **T4 16 GB:** [Dory2.0-4B](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat) `8242 → 6066 MiB`, bitidentische Logits (`13.9 → 10.7 tok/s`) |
| **LFM3** | `lfm3` | Kurze Faltung mit Gate (Breite ≤ 8), Sigmoid-Gate pro Attention-Kopf, Schichten mit partieller Rotation und gleitendem Fenster, Sandwich-Normen | **RTX 3050:** LFM3-1.7B `47.2 → 58.2 tok/s (+23.3%)`, VRAM `3496 → 2440 MiB` |
| **Gemma 4 (dicht)** | `gemma4` | GeGLU, Sandwich-Normen, q/k/v-RMSNorm, gleitende (`head_dim 256`) + globale Attention (`head_dim 512`, proportionales RoPE), geteilter KV, Eingaben pro Schicht im gepinnten Host-RAM, Softcap der Logits | **RTX 3050 4 GB:** **Gemma-4-E2B-it** `42.5 tok/s` in `3144 MiB` (BF16 braucht `4384 MiB` für die Gewichte und passt nicht)<br>**RTX 5080:** **Gemma-4-E4B-it** `83.7 → 97.8 tok/s (+16.8%)` |
| **Phi-3 / Phi-3.5 / Phi-4-mini** | `phi3` | Verschmolzene `qkv_proj` / `gate_up_proj`, partielle Rotation, LongRoPE (kurze/lange Faktoren), `head_dim 96` | **T4:** Phi-4-mini `8050 → 5938 MiB`, Phi-3.5-mini `9042 → 6930 MiB`, bitidentische Logits |
| **Nanbeige 4.3** | `nanbeige` | Llama-Schichten in Schleife (`num_loops` Durchläufe/Token, gemeinsame Gewichte, KV-Cache pro Durchlauf) | **T4:** Nanbeige4.3-3B `8914 → 6706 MiB` (`−2.2 GB`), bitidentische Logits |
| **Qwen4 MoE** | `qwen4_moe*` | 40 Schichten (DeltaNet + dünn besetzte QSA-Attention), 4 Hyper-Connection-Ströme, 256 geroutete Experten (Top 8), N-Gramm-Embeddings | **L40S (32-GB-Budget):** **Qwen4-35B-A3B** `57.1 tok/s` mit `--expert-cache` (**×2.6** gegenüber statisch) |
| **Muse Glimmer 1.5** | `muse_glimmer` | 52 dichte Schichten (RoPE mit gleitendem Fenster + globales NoPE, 3:1), Sigmoid-Gate der Attention pro Kanal, gewichtslose q/k-Normen, Sandwich-Normen `(1 + w)`, normierte Embeddings, hidden 6656, Logit-Multiplikator + Softcap | **L40S 48 GB:** **Muse-Glimmer-1.5-30B** `17.6 tok/s` in `38551 MiB` (BF16 braucht `54747 MiB` und passt nicht)<br>**A100 80 GB:** BF16 `25.8` gegen `--hz` `24.7 tok/s`, `−16064 MiB` |

Alle Zahlen für RTX 3050, T4 und L40S nebeneinander: [docs/model-benchmarks.md](model-benchmarks.md).

<details>
<summary><strong>Details zur Implementierung des Megakernels und aktuelle Grenzen</strong></summary>

- **Stream-Layout v2 (HZ2, Standard) + `L2::128B`-Prefetch**: Der CUDA-Megakernel dekodiert Zeilen paarweise (vorwärts + rückwärts aus demselben Bereich, jedes Paar mit eigener Höhe) und nutzt auf `sm_75+` `L2::128B`-Prefetch-Hinweise (`HZ_L2B=0` schaltet sie ab). Gegenüber v1 (`AMAF_HZ2=0`) schrumpfen die Gewichte um ~2% (Qwen3-0.6B `802.5 → 785.8 MiB`, Qwen3.5-0.8B `1006.4 → 988.6 MiB`, Gemma 4 E2B `2959.3 → 2924.7 MiB`) und laden ~9% schneller, bei bitidentischen Logits; auf der T4 senkte `L2::128B` bei Qwen3-4B `--hz` die DRAM-Lesezugriffe `7.87 → 7.49 GB/tok` (`26.3 → 26.8 tok/s`). Siehe [research/hz2/README.md](../../../research/hz2/README.md).
- **Natives `K % 256 ≠ 0`** (SmolLM2 hidden 960, Qwen2.5 hidden 896): `HgemvLayout` nummeriert Blöcke aus 8 Werten fortlaufend und rotiert die Lanes, sodass keine Null-Auffüllung gespeichert wird (`mega_hz_anyk`). Die Engine schätzt die Dekodierfenster und wählt natives oder mit Nullen aufgefülltes K (`AMAF_HZ_KPAD=0/1` erzwingt es): Qwen2.5-0.5B läuft nativ (frühere Prüfung, aufgefüllt gegen nativ: `147.7 → 158.2 tok/s`, `870 → 806 MiB`; aktuelle Suite: `174.3 tok/s`, `776 MiB`); SmolLM2 bleibt aufgefüllt.
- **Decoding-Attention über untätige Blöcke**: Gibt es weniger Köpfe als Megakernel-Blöcke, werden die Schlüssel jedes Kopfes auf mehrere Blöcke verteilt, mit und ohne `--kvz` in gleich viele Teile (die Rundung der Summen hängt davon ab). Qwen3-0.6B bei ~3.6k Kontext: `13.5 → 11.0 ms/token`.
- **Noch nicht unterstützt**: Gemma-4-Varianten mit MoE / `attention_k_eq_v`, andere `head_dim` als 64 / 96 / 128 / 256 (plus 512 für die globale Attention von Gemma 4), `yarn`-RoPE für Llama-artige Modelle, `hidden_size > 4096`, 8-Bit-Gewichte und `--no-mega` für Llama-artige Modelle.

</details>

---

<a id="speculative-decoding"></a>

## ⚡ Spekulatives Decoding (`--spec`) und MTP (`--mtp`)

Der CUDA-Megakernel enthält einen **Prüfpfad für T Tokens (`SPEC_T = 4`)** für Llama-artige Modelle, Qwen3.5, SenseNova-Loop, LFM3, Gemma 4, Phi-3/4, Nanbeige, Muse Glimmer und Qwen4 MoE (BF16, `--hz`, `--kvz` und Split-K). Jedes GEMV liest oder dekodiert seine Gewichte einmal für alle Kandidaten-Tokens und behält dabei die exakte Summationsreihenfolge des Decodings bei, sodass **die Greedy-Ausgabe byteidentisch** zum normalen Decoding bleibt. `amafloat-serve` spekuliert auch bei **Anfragen mit Sampling**: Jedes Token wird aus den exakten Logits gezogen, und ein Entwurf zählt nur, wenn er das gezogene Token ist, daher ergibt derselbe Seed denselben Text.

- **`--spec` (Suche im Prompt)**: N-Gramm-Entwürfe ohne Zusatzaufwand aus dem aktuellen Kontext, mit automatischem EMA-Rückzug bei geringer Annahme. Funktioniert mit jedem unterstützten Modell außer Dory 2.0.
- **`--mtp` (Vorhersage mehrerer Tokens, Qwen3.5 und SenseNova-Loop)**: lädt den eingebauten `mtp.*`-Kopf des Modells (schließt `--spec` ein; BF16 und `--hz`, nicht `--kvz`) und entwirft Fortsetzungen aus mehreren Tokens für freien Text, Zusammenfassungen und Code.
- **`--dflash <dir>` (DFlash-2-Entwurfsmodell)**: führt auf CUDA oder `--backend vulkan` einen Block-Diffusions-Entwerfer [DFlash 2](https://github.com/z-lab/dflash) (z. B. [Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2), als `.amaf` oder `.safetensors`) neben einem Llama-artigen, Muse-Glimmer- oder Qwen4-Zielmodell aus (z. B. [Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant); diese beiden auf einer GPU; der Drafter nutzt das Embedding und den `lm_head` des Zielmodells selbst, und mit `--hz` bleiben die meisten seiner Matrizen auf CUDA komprimiert); er liest die verborgenen Zustände des Zielmodells aus dem Megakernel und entwirft einen Block aus 7 Tokens, von denen die 4-Token-Prüfung 3 kontrolliert (schließt `--spec` ein; BF16 und `--hz`, nicht `--kvz`).
- **`--assistant <dir>` (Gemma-4-Assistent)**: Googles kleines Entwurfsmodell ([E2B](https://huggingface.co/google/gemma-4-E2B-it-assistant), [E4B](https://huggingface.co/google/gemma-4-E4B-it-assistant)) neben Gemma 4 auf einer CUDA-GPU. Es greift auf den KV-Cache des Zielmodells zu, braucht etwa 0.4 ms pro Entwurf, und seine Konfidenz entscheidet, ob ein Schritt 0, 1 oder 3 Entwürfe prüft (schließt `--spec` ein; BF16 und `--hz`, nicht `--kvz` oder `--bit-split`).

Gemessen auf **RTX 3050 Laptop (4 GB)**, Greedy-Decoding, **byteidentische Ausgabe**:

| Modell und Modus | Aufgabe | Basis | Spekulativ | Beschleunigung |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Code-Änderung | `127 tok/s` | **`226 tok/s`** | **×1.78** |
| **Qwen3-0.6B** (`BF16 --spec`) | Wiederholte Liste | `127 tok/s` | **`345 tok/s`** | **×2.71** |
| **Qwen3-0.6B** (`--hz --spec`) | Code-Änderung / Wiederholte Liste | `147 / 149 tok/s` | **`194 / 304 tok/s`** | **×1.33 / ×2.03** |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Code-Änderung | `102 tok/s` | **`277 tok/s`** | **×2.72** |
| **Qwen3.5-0.8B** (`--hz --spec`) | Code-Änderung | `121 tok/s` | **`246 tok/s`** | **×2.04** |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Geschichte / Zusammenfassung / Code / Code-Änderung | `102 tok/s` | **`129 / 133 / 189 / 253 tok/s`** | **×1.27 – ×2.49** |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Geschichte / Zusammenfassung / Code / Code-Änderung | `121 tok/s` | `116 / 121 /` **`171 / 229 tok/s`** | **bis zu ×1.90** |
| **Gemma-4-E2B-it** (`--hz --assistant`, 256 tok) | Geschichte / Erklärung / Code | `42 / 42 / 43 tok/s` | **`44 / 55 / 59 tok/s`** | **×1.05 – ×1.37** |

**Anfragen mit Sampling** über `amafloat-serve` auf derselben GPU (`top_p 0.95`, bis zu 300 Tokens, je ein Lauf, **derselbe Text wie ohne Spekulation**):

| Modell und Modus | Aufgabe | `T = 0` | `T = 0.7` | `T = 1.0` |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (`BF16 --mtp`) | Geschichte | `101 → 139 tok/s` (×1.37) | `95 → 106` (×1.12) | `83 → 87` (×1.05) |
| | Code | `101 → 202` (×2.00) | `96 → 161` (**×1.68**) | `93 → 136` (**×1.47**) |
| | Code-Änderung | `100 → 241` (×2.41) | `96 → 212` (**×2.21**) | `94 → 177` (**×1.88**) |
| **Qwen3.5-0.8B** (`--hz --mtp`) | Geschichte | `122 → 118` (×0.97) | `114 → 103` (×0.90) | `98 → 89` (×0.91) |
| | Code | `121 → 180` (×1.48) | `115 → 149` (×1.30) | `111 → 129` (×1.16) |
| | Code-Änderung | `119 → 214` (×1.79) | `115 → 194` (**×1.69**) | `112 → 163` (**×1.45**) |
| **Qwen3-0.6B** (`BF16 --spec`) | Geschichte | `122 → 118` (×0.97) | `118 → 111` (×0.95) | `114 → 110` (×0.96) |
| | Code | `122 → 144` (×1.18) | `118 → 133` (×1.13) | `117 → 143` (×1.23) |
| | Code-Änderung | `121 → 279` (×2.30) | `117 → 244` (**×2.09**) | `117 → 259` (**×2.21**) |

**Nanbeige4.3-3B auf einer T4** (`.amaf`, 400 Tokens), Suche im Prompt und DFlash 2 getrennt gegen normales Decoding gemessen:

| Zielmodell | Aufgabe | Normal | `--spec` (Suche im Prompt) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| **BF16** | Chat / Code / Mathe | `18.7 / 18.7 / 18.6 tok/s` | `19.0 / 24.3 / 23.4 tok/s` (×1.01 – ×1.30) | **`24.7 / 33.4 / 35.3 tok/s`** (**×1.32 – ×1.90**) |
| **`--hz`** | Chat / Code / Mathe | `16.2 / 16.1 / 16.1 tok/s` | `15.5 / 20.3 / 19.2 tok/s` (×0.96 – ×1.26) | **`20.1 / 28.5 / 28.8 tok/s`** (**×1.24 – ×1.79**) |

Details, Kosten pro Zyklus und der Versuch mit der 8-Token-Prüfung: [Nanbeige4.3-3B mit DFlash 2](model-benchmarks.md#nanbeige-dflash2).

```bash
amafloat-run --model models/qwen3.5-0.8B --hz --mtp --chat --prompt "Refactor this function..."
amafloat-serve --model models/qwen3.5-0.8B --hz --mtp   # Greedy- und Sampling-API-Anfragen
amafloat-run --model models/nanbeige4.3-3b --dflash models/nanbeige4.3-3b-dflash2 --chat --prompt "Write a parser..."
```

---

<a id="bit-split"></a>

## ✂️ Weniger als die Hälfte des Gewichts-VRAM, gleiche Ausgabe (`--bit-split`)

`--bit-split` behält nur die oberen Bits jedes Gewichts im VRAM, **43–44 % der BF16-Größe**, und verschiebt die übrigen Bits in den Host-RAM. Das gekürzte Modell im VRAM entwirft die nächsten Tokens, dann prüft das exakte Modell alle in einem Durchgang. Jedes Token stammt aus den exakten Gewichten, daher ist die Greedy-Ausgabe **bitidentisch** zu einem normalen Lauf.

```bash
amafloat run ./models/my-model --bit-split     # CUDA build
amafloat serve ./models/my-model --bit-split   # API server
amafloat run ./models/my-model --bit-split grid   # 34 % of the BF16 size, slower
```

| RTX 3050 Laptop 4 GB | Modus | Gewichte im VRAM | Spitzen-VRAM | Decoding | Bitidentisch |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Qwen3-0.6B** | BF16 | `1137 MiB` | `1750 MiB` | `122.1 tok/s` | ✅ |
| | `--hz` | `786 MiB` | `1430 MiB` | `142.4 tok/s` | ✅ |
| | **`--bit-split`** | **`502 MiB`** | **`1206 MiB`** | **`80.7 tok/s`** | ✅ |
| | `--hz --offload 11` (PCIe) | `558 MiB` | `1206 MiB` | `36.3 tok/s` | ✅ |
| | `--hz --offload 11` (CPU) | `558 MiB` | `1206 MiB` | `53.4 tok/s` | ❌ |
| **Gemma 4 E2B** | BF16 | `4384 MiB` | passt nicht | — | — |
| | `--hz` | `2925 MiB` | `3350 MiB` | `42.4 tok/s` | ✅ |
| | **`--bit-split`** | **`1895 MiB`** | **`2328 MiB`** | **`24.5 tok/s`** | ✅ |
| | `--hz --offload 6` (PCIe) | `2416 MiB` | `2998 MiB` | `13.7 tok/s` | ✅ |
| | `--hz --offload 6` (CPU) | `2416 MiB` | `2998 MiB` | `21.6 tok/s` | ❌ |
| **Gemma 4 E4B** | BF16 | `8859 MiB` | passt nicht | — | — |
| | **`--bit-split grid`** | **`3002 MiB`** | **`3439 MiB`** | **`10.4 tok/s`** | ✅ |

- **So liest man die Zahlen:** Bei gleichem Spitzen-VRAM dekodiert Qwen3-0.6B **×2.2 schneller** als mit `--offload` über PCIe, weil ein Weg über den Bus bis zu 12 Tokens prüft. Bei diesen Prompts waren 77–97 % der Entwürfe richtig; ein falscher kostet Zeit, nie Genauigkeit.
- **Wann es sich lohnt:** wenn das Modell mit `--hz` nicht passt. Passt es, ist `--hz` schneller.
- **Noch weniger VRAM:** `--bit-split grid` behält ein grobes Raster der Gewichte im VRAM, **34 % der BF16-Größe** (`grid-small`: 30–31 %), bei derselben exakten Ausgabe. Qwen3-0.6B erreicht in der Spitze `1126 MiB` und dekodiert mit 65 tok/s, Gemma 4 E2B `1930 MiB` und 21 tok/s: 15–18 % langsamer als `--bit-split` in denselben Läufen, mit 40 % mehr Host-RAM ([Zahlen](cli.md#smaller-still---bit-split-grid)).
- **💎 Gemma 4 E4B auf einem 4-GB-Laptop:** 8.7 GiB BF16-Gewichte laufen mit `--bit-split grid` bei 10.4 tok/s, mit 3.0 GiB seitenfixiertem Host-RAM ([Zahlen](cli.md#smaller-still---bit-split-grid)).
- **Was es kostet:** Hier werden Bits verschoben, nicht besser komprimiert. Der Host-RAM hält ein halbes Byte pro Gewicht, seitenfixiert: `284 MiB` für Qwen3-0.6B, `1.1 GiB` für Gemma 4 E2B. Prompts dauern etwa 1.4× so lange wie in BF16.
- **Im API-Server:** Sampling, strukturierte Ausgabe, Tool-Aufrufe und Logprobs funktionieren, mit den Antworten des BF16-Servers bei gleichem Seed. Der Entwurf rät mit einer Kopie des Samplers der Anfrage: Qwen3-0.6B schafft 80 tok/s greedy, 59–69 bei Temperatur 0.6 und 45 bei 1.0.
- **Umfang:** eine CUDA-GPU, eine Anfrage zur Zeit, jedes dichte Modell: reine Attention-Modelle, LFM3, Qwen3.5 und die Schleifenmodelle Nanbeige, SenseNova-Loop und Dory 2.0. Qwen4 MoE hat stattdessen `--expert-cache`. Auf einer T4 belegt Dory 2.0 4B mit `grid` 2665 MiB an Gewichten statt 7666 ([Zahlen](cli.md#bit-split-recurrent)). Nicht unterstützte Kombinationen brechen mit einem Fehler ab. Details: [docs/cli.md](cli.md#half-the-vram-for-the-weights---bit-split).

<details>
<summary><strong>Wie <code>--bit-split</code> funktioniert</strong></summary>

- **Im VRAM:** Vorzeichen, Exponent und die oberen 3 von 7 Mantissenbits. Vorzeichen und hohe Exponentenbits sind Huffman-kodiert wie bei `--hz`. Der Entwurf füllt die fehlenden Bits mit der Mitte ihres Bereichs.
- **Im Host-RAM:** die unteren 4 Mantissenbits. Für eine Prüfung gehen sie blockweise auf die GPU, werden mit den Bits im VRAM zu den ursprünglichen BF16-Gewichten zusammengesetzt, benutzt und verworfen.
- **Exakt per Konstruktion:** Die Prüfung führt die BF16-Kernel mit derselben Summationsreihenfolge wie ein normaler Lauf aus, daher stimmen die Logits Bit für Bit überein und nicht nur die Tokens.
- **Geprüft:** Jedes BF16-Bitmuster übersteht die Teilung; Tokens und alle Logits wurden an fünf echten Modellen und an synthetischen mit vielen abgelehnten Entwürfen verglichen. Gemma 4 E2B wurde mit `--hz` verglichen, da seine BF16-Gewichte nicht passen. Gemma 4 E4B wurde nicht mit einem Referenzlauf verglichen; es nutzt denselben Code.

</details>

---

<a id="qwen4-moe"></a>

## 🧩 Große MoE auf Consumer-Hardware: Qwen4-35B-A3B

**Qwen4-35B-A3B** (40 Schichten, 256 geroutete Experten Top-8, N-Gramm-Embeddings) belegt **114 GB in BF16** (`76.3 GB` als `.amaf` auf der Platte). AmaFloat behält die gemeinsamen Schichten im VRAM, streamt nur die 8 aktiven Experten pro Schicht über PCIe aus dem Host-RAM und komprimiert mit **`--hz`** die gerouteten Experten auf **73%** (`61440 → 44920 MiB`), was **17 GiB** Host-RAM spart und das Decoding in einem GPU-Budget von 32 GB (`--expert-vram 24000`) um **+45%** beschleunigt (`15.3 → 22.3 tok/s`).

Mit **`--expert-cache`** wird das VRAM-Budget der Experten zu einem dynamischen Cache heißer Experten per DMA: **89.8%** der Expertenauswahlen treffen den VRAM, was das Decoding bei identischer Ausgabe auf **`57.1 tok/s` (×2.6)** bringt. Auf CUDA liegt jeder Experte nur einmal vor, im VRAM oder im Host-RAM: **`22217 MiB`** Host-RAM bei diesem Budget statt `44920 MiB`, für etwa 2% der Geschwindigkeit. Mit allen Experten im Host-RAM läuft das Modell in nur **`4129 MiB` VRAM** (`12.6 tok/s`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B auf einer L40S: von den gerouteten Experten belegter Host-RAM und Decoding-Geschwindigkeit für die Expertenplatzierungen in BF16 und --hz" width="900">
</picture>

Vollständige Benchmarks zu Platzierung und Prefill: [docs/model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram).

### 💻 Dasselbe Modell auf einem 4-GB-Laptop

Auf einer **RTX 3050 4 GB mit 16 GB RAM** werden die Experten von der NVMe-SSD gestreamt, die meistgenutzten in RAM und VRAM gehalten und die der nächsten Schicht vorab gelesen: **etwa 7 tok/s** ohne Quantisierung (CUDA-Build aus den Quellen).

```bash
python3 scripts/run_qwen4.py   # wählt die Einstellungen für Ihre GPU und Ihren RAM
```

Funktionsweise, Messungen und Grenzen: [docs/i18n/de/qwen4-laptop.md](qwen4-laptop.md).

### 🎬 Video mit Ton auf demselben Laptop

**MiniMax H3 pruned** und sein 32B-Textencoder, **91.7 GB in BF16**, erzeugen in ComfyUI einen 5-Sekunden-Clip mit Ton (960×544) in **etwa 11 Minuten**: ohne Quantisierung, mit einer Turbo-LoRA für 4 Schritte, die Gewichte werden von der SSD gelesen. Workflow und Messungen (auf Englisch): [docs/big-models-laptop.md](big-models-laptop.md#minimax-h3).

---

<a id="kvz"></a>

## 🗜️ Verlustfreier KV-Cache (`--kvz`)

`--kvz` komprimiert die K- und V-Zeilen des Caches im laufenden Betrieb **bitgenau** (`1.5 × head_dim + 8` Bytes pro Zeile statt `2 × head_dim` → **0.77–0.81×** KV-VRAM; 0.84× bei Muse Glimmer), mit einem bei Bedarf wachsenden Überlaufpool für seltene Ausreißer. Unterstützt auf **CUDA, Vulkan und Metal** für Llama-artige Modelle, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer und Qwen4 (nicht Dory 2.0).

| Modell | Kontext | KV-Cache (BF16 → `--kvz`) | Verhältnis | Auswirkung auf das Decoding | Überlaufpool |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-8B** (`--hz`, T4) | `8192` | `1152 → 909 MiB` | **0.79×** | `+0.9%` (`76.79 → 77.51 ms/tok`) | `0.67 MiB` |
| **Qwen2.5-7B** (`--hz`, T4) | `8192` | `448 → 356 MiB` | **0.80×** | `+0.4%` (`70.91 → 71.17 ms/tok`) | `0.03 MiB` |
| **Qwen3.5-9B** (`--hz`, T4) | `8192` | `256 → 198 MiB` | **0.77×** | `+1.6%` (`75.25 → 76.42 ms/tok`) | `0.01 MiB` |
| **SenseNova-Loop-9B** (`--hz`, T4) | `8192` | `448 → 347 MiB` | **0.77×** | — | `0 MiB` |
| **Llama-3.2-3B** (T4) | `8192` | `896 → 705 MiB` | **0.79×** | `+2.9%` (`30.93 → 31.81 ms/tok`) | `0 MiB` |
| **Qwen3-0.6B** (RTX 3050) | `4096` | `448 → 354 MiB` | **0.79×** | `10.66 → 12.15 ms/tok` (~3.9k Kontext) | `0.28 MiB` |
| **Gemma 4 E2B** (`--hz`, RTX 3050) | `4096` | `72 → 57 MiB` | **0.80×** | `+0.0%` (`27.18 → 27.19 ms/tok`, ~3.9k Kontext) | `0.05 MiB` |

<details>
<summary><strong>Wie <code>--kvz</code> funktioniert und Details pro Modell</strong></summary>

- Jede Zeile speichert ein Byte aus Vorzeichen + Mantisse und einen 4-Bit-Exponentencode relativ zum größten Exponenten der Zeile, dazu einen 8-Byte-Header mit bis zu 3 ausgelagerten Exponenten; Zeilen mit mehr Ausreißern wandern roh in einen Überlaufpool, der bei Bedarf wächst (ein Prefill-Block, dem der Platz ausgeht, wird nach dem Wachsen wiederholt).
- Der gebündelte Prefill schreibt einen zu BF16 bitidentischen Cache. Die Decoding-Attention holt und dekodiert jede K/V-Zeile einmal pro Paar von GQA-Abfrageköpfen und teilt die Schlüssel auf Blöcke auf. Seit 0.3.0 ist die Aufteilung mit und ohne `--kvz` gleich, daher sind die Logits bitidentisch; davor konnte die Summationsreihenfolge abweichen (`|ΔPPL| ≤ 0.2%`).
- Bei `8192` Kontext auf der RTX 3050 sinkt Qwen3.5-0.8B (`head_dim 256`, `0.77×`) von `96 → 74 MiB` und dekodiert bei ~6.7k Tokens in `12.66 → 11.15 ms/tok` (KVZ verteilt die Schlüssel auf untätige Blöcke). Bei Qwen4 (auch mit `--kv-host`) schreibt und dekodiert QSA nur die ausgewählten KVZ-Zeilen.

</details>

---

<a id="cachez"></a>

## 💬 Komprimierter Gesprächs-Cache (`--cachez`)

`amafloat-serve` behält frühere Chats im Host-RAM, sodass die Rückkehr zu einem davon den Prefill spart. `--cachez` speichert sie **bitgenau auf etwa ⅔ des Platzes**: `--cache-ram` fasst 1.5× so viele Chats, und ein wiederhergestellter Chat geht mit denselben Tokens und Logits weiter. Es komprimiert KV-Zeilen und rekurrente Zustände (Gated DeltaNet, kurze Faltungen) auf jeder Engine mit Gesprächs-Cache: CUDA, Vulkan und Metal.

| RTX 3050 Laptop, i5-11400H | Chat im Cache | RAM pro Chat (normal → `--cachez`) | Verhältnis | Decoding | Zusätzliche Zeit beim Chatwechsel |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-0.8B** (DeltaNet + Attention) | `1.0k tokens` | `32.2 → 22.4 MiB` | **0.70×** | `100.1 → 100.1 tok/s` | `+0.02 s` |
| | `2.7k tokens` | `52.5 → 35.0 MiB` | **0.67×** | `97.9 → 97.9 tok/s` | `+0.03 s` |
| **Qwen3-0.6B** (nur Attention) | `1.0k tokens` | `115 → 75 MiB` | **0.65×** | `112.9 → 112.8 tok/s` | `+0.06 s` |
| | `2.7k tokens` | `305 → 197 MiB` | **0.64×** | `98.0 → 95.0 tok/s` | `+0.12 s` |

- **Was sich komprimieren lässt:** KV-Zeilen auf **0.65×**, Gated-DeltaNet-Zustände (18 MiB pro Chat mit Qwen3.5-0.8B, egal wie kurz) auf **0.73–0.74×**.
- **Was es kostet:** Ein gespeicherter Chat wird im Hintergrund auf Threads mit niedriger Priorität komprimiert und lässt sich schon vorher wiederherstellen. Beim Zurückkehren zu einem Chat wartet man nur noch auf die Dekompression. Die erste halbe Sekunde einer Antwort nach einem Wechsel, während der vorherige Chat komprimiert wird, kann bis zu 3 % langsamer dekodieren (die Tabelle zeigt genau diesen Teil: 48 Tokens). Bis zur Kompression belegen höchstens zwei gespeicherte Chats ihre volle Größe zusätzlich zu `--cache-ram`.
- **Mit `--kvz`:** Beides arbeitet zusammen, der aktive Chat braucht also weniger VRAM und die gespeicherten weniger RAM. `--kvz`-Zeilen werden als normale Zeilen gespeichert und beim Wiederherstellen neu kodiert. Bei Qwen3.5-0.8B dauert die Rückkehr zu einem Chat mit 1.0k–2.7k Tokens mit beidem 0.10–0.13 s.
- **Geprüft:** SHA-256 jedes Zustands nach Speichern → Komprimieren → Wiederherstellen sowie alle Logits eines Greedy-Laufs über 200 Tokens mit Qwen3.5-0.8B und zehn Verdrängungen mittendrin, in BF16 und `--hz`, mit und ohne `--kvz`.

<details>
<summary><strong>Wie <code>--cachez</code> funktioniert</strong></summary>

- **KV-Zeilen:** Der Exponent relativ zum Mittel seines Kanals, das Vorzeichen relativ zum üblichen des Kanals und das oberste Mantissenbit werden rANS-kodiert; der Kontext ist die Form der Verteilung des Kanals. Die übrigen sechs Mantissenbits wirken zufällig und werden unverändert gespeichert.
- **DeltaNet-Zustände:** Ein Zustand ist eine abklingende Summe äußerer Produkte und hat in manchen Schichten nahezu niedrigen Rang. Jede 128 × 128-Matrix wird entweder als quantisierte Niedrigrang-Faktoren plus exaktem ganzzahligem Abstand zu jedem Wert gespeichert oder als Exponenten, die aus Zeilen- und Spaltenskalen vorhergesagt werden, je nachdem, was kleiner ist.
- **Sicherheit:** Jedes Stück trägt eine CRC-32. Stimmt eine nicht, verwirft der Server diesen Eintrag und verarbeitet den Prompt erneut.
- **Nicht im VRAM:** Die aktiven Zustände bleiben roh. Ein Format fester Größe würde bei einem 1.5-GB-Modell etwa 2 MiB sparen, und der Kernel aktualisiert den Zustand an Ort und Stelle, ein nicht passender Wert ließe sich also nicht wiederherstellen.

</details>

---

<a id="variants"></a>

## 🧬 Modellvarianten (`--base`, `--variant`)

Eine bearbeitete Kopie eines Modells (Abliteration und andere Änderungen mit niedrigem Rang) kostet auf der Platte fast nichts und im VRAM einen Bruchteil des Modells. Beides ist **bitgenau**: Das Delta stellt die abgeleitete `.safetensors` Byte für Byte wieder her.

```bash
# On disk: only the difference from the base model
amafloat compress --base base/model.safetensors derived/model.safetensors derived.amaf
amafloat decompress derived.amaf restored.safetensors --base base/model.safetensors

# In VRAM: serve both, the request's "model" picks one
amafloat-serve --model base --hz --variant heretic=derived.amaf
```

| LFM3-1.7B + LFM3-1.7B-heretic | Ohne Varianten | Mit Varianten |
| :--- | ---: | ---: |
| Zweites Modell auf der Platte | `3.458 GB` | **`17.2 MB`** |
| Gewichte beider im VRAM (`--hz`) | `4500 MiB` (passt nicht in 4 GB) | **`2805 MiB`** |
| Decoding, RTX 3050 | `58.5 tok/s` | `58.2 tok/s` |

- **Platte:** Tensoren, die denen der Basis gleichen, sind Verweise; eine bearbeitete Matrix wird als Faktorpaar vom Rang 1 plus exakter Korrektur pro Gewicht gespeichert. Hier sind 242 der 286 Tensoren identisch, 44 sind Deltas; das Kodieren dauert 13 s.
- **VRAM:** Identische Tensoren werden einmal geladen; nur die bearbeiteten Matrizen bekommen eine eigene komprimierte Kopie. Die Kernel sind unverändert, und die Ausgabe der Variante gleicht der des abgeleiteten Modells im eigenen Lauf.

> [!NOTE]
> Ein Delta lohnt sich, wenn die Änderung niedrigen Rang hat. Ein gewöhnliches Fine-Tuning ändert jedes Gewicht unabhängig, daher speichert `compress --base` diese Tensoren dann wie üblich. `--variant` ist für LFM3 auf dem CUDA-Megakernel, ohne `--kvz`, `--spec`, `--parallel` oder `--gpus`.

---

## 🧩 LoRA, DoRA und Heretic auf komprimierten Modellen (`amafloat mod`)

Wende LoRA-, rsLoRA-, DoRA-, IA³-, Heretic-, Delta- oder Ersatzgewichte auf ein `.amaf`-Modell an, ohne es zu entpacken: in ein neues
Modell gemergt oder als Overlay daneben.

```bash
amafloat mod merge ./model ./model-styled -m ./my-lora@0.8
amafloat mod overlay ./model ./styled -m ./my-lora@0.8 && amafloat run ./model --overlay ./styled
```

Gewichte, die die Änderung nicht berührt, behalten ihre exakten Bits, und ein Overlay ergibt dieselben Bits wie ein Merge.
Anleitung und Messungen: [docs/modifications.md](modifications.md).

---

<a id="diffusion"></a>

## 🎨 Diffusionsmodelle: `diffusers` und ComfyUI

**`amafloat-torch`** hält die BF16-Gewichte beliebiger PyTorch-Schichten vom Typ `Linear`, `Conv` oder `Embedding` Huffman-kodiert im VRAM (~69% von BF16) und lädt und dekodiert jede Gruppe direkt vor der Ausführung auf einem CUDA-Nebenstream voraus, mit **bitidentischen Latents und byteidentischen PNGs**. Mit **`set_budget()`** bleiben die am stärksten beanspruchten Schichten in BF16 dekodiert, sobald freier VRAM es zulässt.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: Gewichte des Denoisers im VRAM und Spitzen-VRAM während der Generierung, BF16 gegen AmaFloat, für SANA 600M in diffusers und Wan2.1 1.3B in ComfyUI" width="900">
</picture>

| Aufgabe (RTX 3050 4 GB) | VRAM des Denoisers | Spitzen-VRAM | Mehraufwand pro Schritt | Ausgabe gegenüber BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **SANA 600M** (`diffusers`, 1024²) | `1124 → 835 MiB` | `1815 → 1535 MiB` (**−280 MiB**) | `+2.2%` (`+0.7%` bei 2048²) | **Byteidentisches PNG** |
| **Wan2.1 1.3B** (`ComfyUI`, 480×320×17f) | `2704 → 1922 MiB` | `3370 → 2474 MiB` (**−896 MiB**) | `+2.4%` (`+1.0%` mit 768 MiB Budget) | **Bitidentische Latents** |

```python
import amafloat
amafloat.compress(pipe.transformer)   # one line: Huffman-coded weights in VRAM, bit-identical output
amafloat.set_budget(pipe.transformer) # optional: fill free VRAM with resident BF16 layers for full speed
```

Vollständige `diffusers`-API, `save`/`load`, ComfyUI-Nodes und Kurven zu Geschwindigkeit und Budget: [docs/diffusion.md](diffusion.md) und [comfyui/README.md](comfyui.md).

<sub>🎨 Mehrere LoRAs gleichzeitig, verlustfrei komprimiert gespeichert, ohne VRAM für die inaktiven: <a href="diffusion.md#lora">Multi-LoRA</a> (ab <code>amafloat-torch</code> 0.3.0).</sub>

### Die ComfyUI-Nodes installieren

Ein Befehl im ComfyUI-Ordner, nichts zu kompilieren ([Windows portable](comfyui.md#-install), [bebilderte Anleitung](comfyui.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

### Community-Checkpoints für ComfyUI

[GavChap](https://github.com/GavChap) hat [MOSS Image Base](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_base_bf16.amaf.safetensors) und [MOSS Image SFT](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat/blob/main/moss_image_sft_bf16.amaf.safetensors) des OpenMOSS-Team nach AmaFloat konvertiert. Jeder Checkpoint hat 7.00 GB statt 10.16 GB (31.18% kleiner).

In den Tests von GavChap erzeugte SFT mit und ohne LoRAs pixelidentische Bilder zur BF16-Referenz. Einrichtung und Details der Prüfung stehen in der [Modellkarte](https://huggingface.co/anyMODE/MOSS-Image-AmaFloat).

---

<a id="speech"></a>

## 🗣️ Sprachausgabe: Qwen3-TTS

**`amafloat-tts`** und **`/v1/audio/speech`** in `amafloat-serve` sprechen 10 Sprachen mit [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts), auf einem Laptop mit 4 GB schneller als Echtzeit. Die Gewichte bleiben im VRAM Huffman-codiert. **Das 1.7B-Modell passt in BF16 nicht in 4 GB; komprimiert läuft es dort mit 1.8× Echtzeit.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/speech-benchmarks-dark.svg">
  <img src="../../assets/speech-benchmarks-light.svg" alt="RTX 3050 4 GB: Gewichte im VRAM und Tempo von Qwen3-TTS, BF16 und AmaFloat" width="900">
</picture>

| Modell (RTX 3050 4 GB) | Gewichte im VRAM | Tempo, × Echtzeit | Erster Ton | Ausgabe gegenüber BF16 |
| :--- | ---: | ---: | ---: | :--- |
| **[0.6B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-CustomVoice-AmaFloat)**, 9 fertige Stimmen | `1056 → 725 MiB` (**−31%**) | `2.5 → 2.8` | `279 → 261 ms` | **Audio Byte für Byte identisch** |
| **[1.7B VoiceDesign](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat)**, eine Stimme nach Ihrer Beschreibung | BF16 passt nicht → `1982 MiB` | `1.8` | `414 ms` | **Audio Byte für Byte identisch** (T4) |

Ebenfalls fertig: [1.7B CustomVoice](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-CustomVoice-AmaFloat) mit den 9 Stimmen und Stilanweisungen sowie [0.6B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-0.6B-Base-AmaFloat) und [1.7B Base](https://huggingface.co/AmaLS367/Qwen3-TTS-12Hz-1.7B-Base-AmaFloat), die **eine Stimme aus einer kurzen Aufnahme kopieren** (`--ref-audio`).

```bash
cargo build --release -p amafloat-engine --bin amafloat-tts --features cuda
hf download AmaLS367/Qwen3-TTS-12Hz-1.7B-VoiceDesign-AmaFloat --local-dir models/tts
./target/release/amafloat-tts --model models/tts --hz --language english \
  --instruct "A calm, deep male voice, speaking slowly and warmly." -t "Hello! This is a test." -o hello.wav
```

[🔊 Auf den Modellseiten anhören](https://huggingface.co/collections/AmaLS367/amafloat-voice-6b3627ab8edf9a7e5fc6233a) · Stimmen, Serveroptionen und der Vergleich mit dem Original: [docs/speech.md](speech.md)

<sub><code>pip install -U amafloat</code> (ab 0.4.0) installiert <code>amafloat-tts</code> für Vulkan unter Windows und Linux. Schneller auf NVIDIA unter Linux: die CUDA-Programme in <a href="https://github.com/AmaLS367/AmaFloat/releases/latest/download/amafloat-colab.tar.gz"><code>amafloat-colab.tar.gz</code></a>, sie benötigen die CUDA-13-Bibliotheken.</sub>

---

<a id="vulkan-engine"></a>

## 🌐 Plattformübergreifende Backends: Vulkan und Metal

### Vulkan-Engine (`amafloat-run --backend vulkan` / `pip install amafloat`)

Führt die Operationsliste der schnellen Engine auf GPUs von **AMD, Intel und NVIDIA** aus, mit derselben GEMV-Summationsreihenfolge für BF16 und `--hz`, sodass deren Logits bitidentisch sind. Unterstützt Llama-artige Modelle, LFM3, Nanbeige, Phi-3/3.5/4-mini, Qwen3.5, SenseNova-Loop, Gemma 4 (dicht), Muse Glimmer 1.5 und Qwen4 MoE (`--expert-vram`, `--expert-cache`, `--kv-host`), dazu `--kvz`, gebündelten Prefill und Gesprächs-Snapshots.

| Modell (RTX 3050 Laptop, Vulkan) | BF16-Decoding | `--hz`-Decoding | Gebündelter Prefill (`~2.3k` tok) | gegen CPU-Ref. (200 Schritte) |
| :--- | ---: | ---: | ---: | :--- |
| **Qwen3-0.6B** | `112 tok/s` | **`116 tok/s`** | `806 / 770 tok/s` (**×6.1 / ×5.9**) | max \|Δlogit\| 0.56 |
| **Qwen3.5-0.8B** | `93 tok/s` | **`97 tok/s`** | `1220 / 1134 tok/s` (**×8.9 / ×8.2**) | max \|Δlogit\| 0.38 |
| **Gemma 4 E2B** (nur `--hz`) | — | **`35 tok/s`** | `353 tok/s` (**×8.8**) | max \|Δlogit\| 0.94 (gegen CUDA) |
| **Qwen4 MoE** (Test mit 6 Schichten) | — | — | `3611 tok/s` (**×4.7**) | max \|Δlogit\| 0.60 |

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/vk-check --model models/qwen3-0.6b --chat --both   # compare against CPU reference
```

<details>
<summary><strong>Technische Details der Vulkan-Engine und Anforderungen an das Gerät</strong></summary>

- **Ausführungsmodell**: Jede Operation eines Tokens ist ein Compute-Dispatch (`shaders/ops.comp`, liest eine Operationstabelle über Buffer-Device-Adressen), einmal in einen Command Buffer aufgezeichnet, mit Barrieren zwischen den Dispatches. Auf der RTX 3050 bleibt der CUDA-Megakernel schneller (`127/147` gegen `112/116` bei Qwen3-0.6B, BF16/`--hz`), weil die GPU an den Dispatch-Barrieren zwischen den Operationen leerläuft.
- **Gebündelter Prefill**: Prompts laufen in Blöcken von bis zu 256 Tokens (`AMAF_VK_PF_SECS`, `AMAF_VK_PF_MB`, verzögertes Wachsen der Puffer ab 16 Tokens mit automatischem Rückfall, LRU-Graph-Cache mit 16 Einträgen, `AMAF_VK_PREFILL=0` schaltet ihn ab). Auf Intel UHD (TGL) steigt der Prefill von `10 → 28 tok/s` (534 Tokens). Ein gebündelt verarbeiteter Prompt rundet anders als ein Token für Token verarbeiteter: Wenn BF16 keinen VRAM fürs Bündeln mehr hat und `--hz` schon, können ihre Logits abweichen; mit `AMAF_VK_PREFILL=0` auf beiden Seiten sind sie bitidentisch.
- **`--kvz` und Snapshots**: bitidentisches KVZ (`Gemma 4 E2B` bei `--ctx 2048`: KV `36 → 27.6 MiB`; `Qwen3-0.6B` bei 300 Tokens: 109 KB Überlauf). Snapshots funktionieren mit allen Modellen, auch mit `--kvz`.
- **Anforderungen**: Vulkan 1.2 mit Buffer Device Address, Scalar Block Layout, 16-Bit-Storage, `shaderInt64` und Subgroup-Größe 32 (wave64 läuft als zwei Cluster mit 32 Lanes). Zum Bauen wird `glslc` benötigt (`GLSLC=path`). `lavapipe` wird nicht unterstützt. Auf AMD läuft es, ist aber noch nicht abgestimmt: Berichte von einem Strix Halo in [#25](https://github.com/AmaLS367/AmaFloat/issues/25) und einer Radeon RX 9070 in [#48](https://github.com/AmaLS367/AmaFloat/issues/48). Intel UHD (TGL) läuft korrekt (`0.2 tok/s` bei Gemma 4 E2B).
- **Validierung**: `AMAF_REQUIRE_VULKAN=1` / `scripts/check.sh --vulkan` (gespiegelt in `.github/workflows/vulkan-hw.yml`).

</details>

<a id="metal-engine"></a>

### Metal-Engine (`amafloat-run --backend metal`)

> [!NOTE]
> Ohne Mac entwickelt: Das erzeugte MSL 3.0 wird in einem CPU-Emulator getestet, und der Metal-Hostcode wird für `aarch64-apple-darwin` kompiliert. Die ersten Läufe auf echter Hardware (M3 Max, Qwen3-0.6B und Qwen3-8B) liefern identische Logits für BF16 und `--hz`; `--hz` spart 28–30 % des Gewichtsspeichers, dekodiert aber mit 35–42 % der BF16-Geschwindigkeit ([Ergebnisse](../../community-benchmarks.md#12-apple-m3-max)). Benchmarks und Tuning sind willkommen!

Nutzt genau dieselbe Rust-Engine (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) über die `device.rs`-API von `amafloat-gpu`, wobei `ops.comp` beim Bauen kompiliert wird (`glslc` → `spirv-cross --force-temporary` → MSL 3.0). Auf Apple Silicon mit gemeinsamem Speicher nutzen alle Puffer Shared Storage (Qwen4-Experten ohne Kopie, `--kv-host` und Prefill-Arbeitsspeicher). Unterstützt alle Modelle und Optionen von Vulkan (`--hz`, `--kvz`, gebündelter Prefill, Snapshots, `amafloat-serve`).

| Prüfung des Metal-Pfads (MSL-Emulator auf der CPU) | gegen Referenz (Teacher Forcing) | BF16 vs `--hz` | KVZ gegen normalen KV |
| :--- | :--- | :---: | :---: |
| **Qwen3-0.6B** | max \|Δlogit\| 0.28 (CPU-Ref.), greedy identisch | bitidentisch | bitidentisch |
| **Qwen3.5-0.8B** | max \|Δlogit\| 0.47, greedy identisch | bitidentisch | bitidentisch |
| **Gemma 4 E2B** `--hz` | max \|Δlogit\| 0.63 gegen CUDA-Megakernel | — | — |
| **Qwen4 MoE** (Test mit 6 Schichten) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | bitidentisch | — |
| **Synthetische Suite mit 2 Schichten** (Qwen3, LFM3, Nanbeige, Phi-3, Qwen4) | Komplette `cargo test`-Suite (`KVZ`, `--kv-host`, `--expert-cache`, Prefill-Rückfall, Snapshots) | ✅ | ✅ |

```bash
# On macOS (needs `brew install shaderc spirv-cross`):
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"   # metal is default on macOS without CUDA
```

<details>
<summary><strong>Hinweise zum Metal-Emulator und zum Bauen unter macOS</strong></summary>

- Der Threadgroup-Speicher auf Apple-GPUs beträgt 32 KB (ein als bf16 vorbereiteter Matrixeingang passt bis `K` = 15360; breitere, etwa das MLP von Muse Glimmer 30B, werden im Gerätespeicher vorbereitet). `AMAF_MTL_CORES` überschreibt die geschätzte Zahl der GPU-Kerne; `AMAF_MTL_U64=1` wählt Builds mit 64-Bit-Streams.
- Prüfung mit dem CPU-Emulator unter Linux: `AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic`.

</details>

<a id="vulkan-metal"></a>

### Eigenständige GPU-Kernel (`amafloat-gpu`)

Der Kernelsatz von `mistral.rs` (`hgemv` + Bias, `dequant_bf16`, `gather_rows`) und das 8-Bit-`hgemv8` (`LB = 8 / 10 / 12`), umgesetzt in Vulkan Compute (GLSL → SPIR-V) und Metal (MSL), mit bitgenauer Übereinstimmung zu `reference.rs`.

`gpu-bench` (Vulkan, RTX 3050 Laptop, Matrizen der Schicht 0 von Qwen3.5-0.8B: Huffman gegen normales BF16):

| Matrix | BF16 | Huffman (Vulkan) | Beschleunigung unter Vulkan | CUDA (`gemv-bench hg`) |
| :--- | ---: | ---: | ---: | ---: |
| `mlp.gate_up` 7168×1024 | `92.0 us` | `98.1 us` (`71.5 us` mit `--gps 32`) | x0.94–1.26 | x1.29 |
| `mlp.down` 1024×3584 | `46.3 us` | `37.2 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.5 us` | `81.2 us` | x1.26 | x1.28 |
| `delta.out_proj` 1024×2048 | `27.6 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3027 us` | `2165–2266 us` | **x1.34–1.40** | x1.31 |

<details>
<summary><strong>Befehle von <code>amafloat-gpu</code> und Hardware-Hinweise</strong></summary>

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

- Bitgenau geprüft auf RTX 3050 (FTZ-Nachbildung) und der iGPU Intel UHD (TGL) (`DenormPreserve`). Intel UHD läuft wegen ausgelagerter SIMD32-Register (333 Spills) ~10× langsamer als BF16.
- 8 Bit (`LB = 10`, Standard für FP8 / INT8): x0.58–0.62 gegenüber normalem 8 Bit unter Vulkan (x0.45 bei `LB = 12`); CUDA x0.67–0.79. `AMAF_VK_STATS=1` gibt Pipeline-Statistiken aus.

</details>

---

<a id="how-it-works"></a>

## ⚙️ Funktionsweise

Jeder BF16-Wert besteht aus einem **oberen 8-Bit-Byte** (Vorzeichen + die oberen 7 von 8 Exponentenbits, in trainierten neuronalen Netzen stark ungleich verteilt) und einem **unteren 8-Bit-Byte** (letztes Exponentenbit + 7 Mantissenbits, nahezu gleichverteilte Entropie).

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp[7:1])   ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (exp[0] + mantissa) ──► Stored raw (natural row-major order)
```

In `mistral.rs` (`AmaFloatLayer`) bleiben die Gewichte im VRAM komprimiert, und jede Operation nimmt ihren eigenen Weg:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Technische Vertiefung: GPU-Layout, Dekodieren in Registern, gebündelter Prefill und spekulative Prüfung</strong></summary>

- **Layout (`crates/amafloat-core/src/hgemv.rs` und `hgemv2.rs`)**: kanonisches Huffman auf dem oberen Byte (`≤ 8` Bits → LUT mit 256 Einträgen im Shared Memory), unteres Byte roh. Zeilen in Gruppen zu `R = 4`, Gruppen in Slices, 4 unabhängige Bitströme pro Lane in Wortspalten für zusammengefasste Ladezugriffe. HZ2 (Standard im CUDA-Megakernel) paart Vorwärts- und Rückwärtsströme mit Höhen pro Paar und `L2::128B`-Prefetch-Hinweisen.
- **Dekodierschleife und Planung**: linksbündiger 64-Bit-Registerpuffer, der ein Wort im Voraus nachgefüllt wird; die FMAs behalten die Auswertungsreihenfolge von `dot8` bei. Die Warps des Megakernels holen Slices aus einer atomaren Arbeitswarteschlange und wärmen den ersten Slice vor der Grid-Barriere im L2 vor.
- **Wahlfreier Zeilenzugriff (Embeddings)**: Bit-Offsets für jede 4. Gruppe (~3.8 MB) im Megakernel oder O(1)-Sprung zum Slice + Dekodieren mit einem Warp pro Zeile in `mistral.rs` (`amafloat_gather_rows`), ohne zusätzlichen VRAM.
- **Register- und Leistungsprofil**: `128` Register, `2` Blöcke/SM, `0` Spills. Auf der RTX 3050 Laptop mit 40 W ist der Decoder durch die ALU begrenzt (`~1360 MHz` gegen `~1560 MHz` bei BF16).
- **Gebündelter Prefill**: Operationstabellen pro Token in Blöcken von `AMAF_PREFILL_T` (512; eine dekodierte Matrix bedient mit `--hz` 2 Blöcke, eine kopierte mit `--offload` 4); GEMVs werden zu `pf_stage` → `pf_dequant` → cuBLAS GEMM → `pf_finish`; `sm_80+` nutzt Attention auf Tensor-Cores im Stil von FlashAttention-2 (`fattn.cu`).
- **Spekulative Prüfung (`SPEC_T = 4`)**: dekodiert jedes Gewicht einmal für 4 Kandidaten-Tokens in der exakten Summationsreihenfolge des Decodings; die DeltaNet-/Faltungsringe sichern angenommene Zustände und stellen sie wieder her, sodass Greedy-Ausgaben byteidentisch bleiben.
- **Mikrobenchmarks**: `gemv-bench hg` isoliert Huffman gegen BF16 (`x1.17–1.31` auf RTX 3050); `--profile` mit `-DHZ_TRACE` liefert Zeitleisten pro Block.

</details>

---

<a id="architecture"></a>

## 🏗️ Architektur und Aufbau des Repositorys

| Komponente | Rolle |
| :--- | :--- |
| [`crates/amafloat-core`](../../../crates/amafloat-core) | Codec in reinem Rust (ohne ML-/GPU-Abhängigkeiten): Huffman, varbit (`1..=64` Bits) und Raster für versteckte Quantisierung (`rowint.rs`), `.amaf`-Container (v3–v6, liest v1 und v2; CRC-32 pro Tensor), safetensors-Leser, Entropiestatistik, GPU-Layouts (`hgemv.rs`, `hgemv2.rs`) sowie GEMV / Dequantisierung / Zeilenzugriff auf der CPU mit rayon (`cpu.rs`) |
| [`crates/amafloat-cli`](../../../crates/amafloat-cli) | `amafloat`-CLI: `run`, `serve`, `benchmark`, `pull`, `models`, `list`, `doctor`, `analyze`, `compress`, `decompress`, `verify`, `check`, `info`, `bench`, `scan`, `mod` ([Anleitung](cli.md)) |
| [`crates/amafloat-mods`](../../../crates/amafloat-mods) | Gewichtsänderungen (LoRA, DoRA, IA³, Heretic, Delta, Ersatz) für `.amaf`-Modelle: Merge und Overlay, auf CPU und CUDA ([Doku](modifications.md)) |
| [`crates/amafloat-scan`](../../../crates/amafloat-scan) | Mustersuche hinter `amafloat scan`: findet komprimierbare Struktur in `.gguf`-, `.safetensors`- und `.amaf`-Modellen und beziffert ihren Wert in Bytes ([Dokumentation](cli.md#pattern-scan)) |
| [`crates/amafloat-engine`](../../../crates/amafloat-engine) | Persistenter CUDA-Megakernel (`fast.rs`, `fast_q4.rs`, `mega.cu`, `--spec`/`--mtp`, `--kvz`, gebündelter Prefill), Vulkan- und Metal-Engines (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`), candle-Referenzen (`qwen35.rs`, `llama.rs`, `qwen4.rs`), `amafloat-run`, `amafloat-serve` für OpenAI/Ollama/Anthropic, `gemv-bench`, `vk-check` |
| [`crates/amafloat-gpu`](../../../crates/amafloat-gpu) | Kernel für Vulkan (`amafloat.comp`, `vulkan.rs`) und Metal (`amafloat.metal`, `metal.rs`) (BF16-/8-Bit-GEMV, dequant, gather); einheitliche Engine-Kernel (`ops.comp` → SPIR-V / MSL) hinter `device.rs`; CPU-Nachbildung (`reference.rs`), `gpu-bench`, MSL-Emulatoren auf der CPU (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-cuda`](../../../crates/amafloat-cuda) | CUDA-Block- und -Wörterbuch-Decoder, VRAM-Messungen und Formelsuche, gemeinsam für CLI und PyTorch-Adapter; baut ohne Python und PyTorch |
| [`crates/amafloat-torch`](../../../crates/amafloat-torch) | PyTorch-/`diffusers`-Paket **`amafloat-torch`** (`import amafloat`, getrennt vom CLI-Paket `amafloat` auf PyPI): Huffman-kodierte BF16/FP16/F32-Gewichte und gepackte vorquantisierte Rastergewichte im VRAM, pro Gruppe dekodiert (`kernels/flat.cu`), mit Prefetch auf einem Nebenstream, geteilten gebundenen Gewichten, `pin_large`, `save` / `load`, `set_budget` und ComfyUI-Nodes in [`comfyui/`](../../../comfyui) ([docs/diffusion.md](diffusion.md), [docs/hidden-quantization.md](hidden-quantization.md)) |
| `mistralrs-quant`-Integration | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), CUDA-Kernel (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), CPU-Pfad über `amafloat_core::cpu` und Rückfall auf `UnquantLinear` |

---

<a id="roadmap"></a>

## 🗺️ Roadmap

### ⚡ Geschwindigkeit

Wo das BF16-Decoding schon an die Speicherbandbreite stößt, sollte `--hz` deutlich schneller als BF16 sein. Außerhalb von CUDA ist es das noch nicht, weil der Huffman-Decoder die Grenze ist. Bei alldem bleibt die Ausgabe bitidentisch.

- [ ] Decoder-Benchmark: mehrere GEMV-Kernel-Varianten, gemessen mit einem kurzen Befehl, für Tester mit AMD- und Apple-GPUs
- [ ] `--hz`-Decoding auf Metal: 32–42 % der BF16-Geschwindigkeit auf einem M3 Max ([#49](https://github.com/AmaLS367/AmaFloat/issues/49), [#50](https://github.com/AmaLS367/AmaFloat/issues/50), [#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Zuerst 64-Bit-Streams (`AMAF_MTL_U64=1`), dann ein Profil pro Kernel
- [ ] BF16-Decoding von Muse Glimmer 30B auf Metal: 2.0 tok/s über 128 Tokens auf einem M3 Max, llama.cpp ~7.1 ([#51](https://github.com/AmaLS367/AmaFloat/issues/51)). Zuerst messen, was das Lesen breiter GEMV-Eingaben aus dem Gerätespeicher kostet: ein kleineres Modell mit und ohne (`AMAF_VK_XCAP`)
- [ ] Metal, lange Läufe großer Modelle: Dasselbe Modell schafft 4.1 tok/s über 16 Tokens und 2.0 über 128. Herausfinden warum (Speicherdruck, Hitze oder unser Code)
- [ ] Vulkan-`--hz`-Decoding auf AMD: nur +4.8 % / +6.0 % gegenüber BF16 für Qwen3-4B / 8B auf einer RX 9070 ([#48](https://github.com/AmaLS367/AmaFloat/issues/48)), 13.9 tok/s für Qwen4-35B-A3B auf Strix Halo ([#25](https://github.com/AmaLS367/AmaFloat/issues/25)). Die SGPR-Spills in `op_gemv_hz` sind weg (64-Bit-Divisionen); auf einer echten Karte neu messen
- [ ] Winzige Modelle mit `--hz`: −13.5 % bei Qwen3.5-0.8B auf einer RX 9070, −57.9 % bei Qwen3-0.6B auf einem M3 Max
- [ ] Prefill auf Metal: SIMD-group-Matrixbefehle für das GEMM (Qwen3-8B BF16 liest 241 tok/s auf einem M3 Max, llama.cpp 827 bei einem längeren Prompt; Muse Glimmer 30B 5–24 tok/s bei 177 Tokens, von Lauf zu Lauf verschieden)
- [ ] Prefill auf Vulkan: GEMM mit Cooperative Matrix und ein Attention-Kernel für Prefill
- [ ] Prefill mit `--hz`: Jeder Block dekodiert zuerst jede Matrix nach BF16 (−8 % bis −30 % bei Qwen3-4B auf einer RX 9070)
- [ ] Ladezeit mit `--hz`: das GPU-Layout in `.amaf` speichern, statt die Gewichte bei jedem Start neu zu komprimieren (Qwen3-8B auf einer RX 9070: 12.4 s, BF16 5.1 s)

### Als Nächstes

- [ ] Unterstützung für die Engines basalt / strata
- [ ] Vulkan: `--offload` für dichte Modelle
- [ ] Windows: TUI und ComfyUI-Installer auf einem echten PC testen

### Später

- [ ] Diffusion: Benchmarks für FLUX.1 / Wan 14B / SD3.5, mit LoRA-Geschwindigkeit auf breiten Modellen
- [ ] Komprimierte N-Gramm-Tabellen über Qwen4s blockweise `.amaf`-Lesezugriffe hinaus: schnelle O(1)-Suche für allgemeine Lasten

### `--bit-split` an weiteren Stellen

- [ ] MoE größer als der RAM: die exakten Bits selten genutzter Experten auf der SSD
- [ ] Mit `--offload`: einige Schichten des Grids auch im Host-RAM, für dichte 7–8B-Modelle auf 4 GB
- [ ] Mit `--kvz`, für längere Kontexte im selben VRAM
- [ ] Gemma 4 aus `.amaf`: einzelne Zeilen des Per-Layer-Embeddings lesen
- [ ] `--gpus`
- [ ] Vulkan und Metal

### Wartet auf Hardware

- [ ] Metal: Multi-Token-GEMVs für `--parallel`

### Forschung

- [ ] Gewichte aus anderen Zeilen vorhersagen, über die Entropie pro Gewicht hinaus

### Experimente

Ideen zum Bauen und Messen, keine Zusagen. Sie bleiben nur, wenn sie bei gleicher Ausgabe schneller sind.

- 🧪 `--bit-split`: ein Entwurf aus einfachen 5–6-Bit-Gewichten ohne Huffman-Codes. Das Entwerfen kostet mehr als die halbe Zeit und ist durch das Dekodieren begrenzt, nicht durch die Speicherbandbreite
- 🧪 `--bit-split`: 8 statt 4 Tokens pro Durchlauf über die Gewichte prüfen, womit sich längere Entwürfe lohnen könnten

<details>
<summary><strong>Ausgelieferte Meilensteine (19 abgeschlossen)</strong></summary>

- [x] Codec und Container: `.safetensors` ↔ `.amaf` (CRC-32 pro Tensor, beliebige Bitbreiten `1..=64`, 8-Bit-GEMV für `FP8`/`INT8`, versteckte Quantisierung `rowint` / `f32_wide`), CPU-Referenz (`amafloat-core`)
- [x] `amafloat`-CLI auf PyPI (`pip install amafloat`) + eigenständige ZIPs als GitHub Release mit `run`, `serve`, `benchmark`, `pull`, `doctor` und den Codec-Werkzeugen
- [x] Schneller persistenter CUDA-Megakernel für BF16 (~90% der Roofline) und Huffman-Dekodierung im VRAM mit `--hz` (gepaarte HZ2-Ströme + `L2::128B`-Prefetch)
- [x] Natives `K % 256 ≠ 0` in `HgemvLayout` (ohne Null-Auffüllung)
- [x] Architekturen: Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3 / SmolLM2 / K2 Horizon, Qwen3.5 (DeltaNet + Attention mit Gate), LFM3, Gemma 4 (dicht), Phi-3 / Phi-3.5 / Phi-4-mini, Nanbeige 4.3 (Schichten in Schleife), Dory 2.0 (Schichten in Schleife, CUDA), Qwen4-35B-A3B MoE (`--expert-cache`, `--kv-host`), Muse Glimmer 1.5 30B
- [x] Spekulatives Decoding (`--spec`, Suche im Prompt bei allen Megakernel-Modellen außer Dory 2.0), MTP-Köpfe von Qwen3.5 und SenseNova-Loop (`--mtp`) und DFlash-2-Entwurfsmodelle (`--dflash`, ×1.24–×1.90 bei Nanbeige4.3-3B), byteidentische Ausgabe
- [x] Gleichzeitige Anfragen gebündelt in `amafloat-serve` (`--parallel`, bis zu 4 Anfragen pro Schritt, bitidentische Logits; alle Modelle auf CUDA und Vulkan, einschließlich Qwen4 MoE; auch mit `--kvz`, auf CUDA auch mit `--bit-split`)
- [x] Aufteilung der Schichten auf mehrere GPUs (`--gpus 0,1`, ungleiche Aufteilung mit `--gpu-layers`) im CUDA-Megakernel, in `serve` und `benchmark`
- [x] Auslagerung von Schichten auf CPU/RAM für dichte Modelle (`--offload`): über PCIe, bitidentisch, oder auf der CPU; CUDA-Megakernel
- [x] Nach Bits geteilte Gewichte ([`--bit-split`](#bit-split)): 43–44 % der BF16-Gewichtsgröße im VRAM (34 % mit `grid`), die übrigen Bits im Host-RAM, bitidentische Greedy-Ausgabe, jedes dichte Modell; CUDA-Megakernel
- [x] Gebündelter Prefill (cuBLAS GEMM + Tensor-Core-Kernel im Stil von FlashAttention-2 auf `sm_80+`)
- [x] Verlustfrei komprimierter KV-Cache (`--kvz`) auf CUDA, Vulkan und Metal
- [x] Server für OpenAI / Ollama / Anthropic (`amafloat-serve`): Streaming, Tool-Aufrufe, strukturierte Ausgabe (`llguidance`), Logprobs, `n`, Gesprächs-Cache (`--cachez`: verlustfrei komprimiert)
- [x] `mistral.rs`-Integration (`--isq amaf` auf CUDA und CPU)
- [x] Vulkan-Backend (`amafloat-run` / `amafloat-serve --backend vulkan` + Kernel aus `amafloat-gpu`): gebündelter Prefill (×4.7–×8.9), `--kvz`, Snapshots, Qwen4 MoE
- [x] Metal-Backend (`--backend metal`): Kernel und Engine in MSL 3.0, geprüft in CPU-Emulation und im `aarch64-apple-darwin`-Build
- [x] OpenGL-Backend (`--backend opengl`, Linux): Llama-artige Modelle in BF16 auf GPUs ohne Vulkan, getestet auf einer Fermi-GT 730
- [x] Diffusion (`amafloat-torch` + ComfyUI-Nodes): SANA 600M (`−280 MiB`), Wan2.1 1.3B (`−896 MiB`), VRAM-Hybrid mit `set_budget`
- [x] CI ohne GPU: rustfmt, clippy `-D warnings`, Tests, SDK-Prüfung mit `--engine mock`, CUDA-PTX-Builds im Container

</details>

---

<a id="contributing"></a>

## 🤝 Mitmachen

Fehlerberichte, Benchmarks auf deiner Hardware (besonders Apple Silicon und AMD-GPUs) und neue Architekturen sind willkommen: siehe [CONTRIBUTING.md](../../../CONTRIBUTING.md). `scripts/check.sh` führt dasselbe aus wie die CI, ohne GPU. Was sich wann geändert hat: [CHANGELOG.md](../../../CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Verwandte Arbeiten und Lizenz

| Projekt | Bezug |
| :--- | :--- |
| **DFloat11** | Verlustfreie Gewichtskompression per Entropiekodierung für LLMs |
| **[NWC](https://github.com/parda21/NWC)** | Neuronale Gewichtskompression |
| **[nf12](https://github.com/dphnAI/nf12)** | Verlustfreie und nahezu verlustfreie Kompression von Gleitkomma-Gewichten |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Schnelle GPU-Dekompression für den LLM-Betrieb |
| **[q12h](https://github.com/wcarsond/q12h)** | Verlustfreies bf16 mit fester Schrittweite für Gewichte und den KV-Cache von FlashAttention (Q12KV); Vorbild für AmaFloats verlustfreie KV-Cache-Kompression |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | Leistungsstarke LLM-Inferenz-Engine in Rust, in der die Integration `--isq amaf` läuft |

Lizenziert unter [Apache-2.0](../../../LICENSE).

---

[🌐 Alle Sprachen](../README.md) · [Kommandozeile](cli.md) ➡️
