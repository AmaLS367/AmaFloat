🌐 [English](../../../docs/varbit-and-8bit.md) · [Русский](../ru/varbit-and-8bit.md) · [简体中文](../zh-CN/varbit-and-8bit.md) · [日本語](../ja/varbit-and-8bit.md) · [한국어](../ko/varbit-and-8bit.md) · [Español](../es/varbit-and-8bit.md) · [Português (Brasil)](../pt-BR/varbit-and-8bit.md) · [Français](../fr/varbit-and-8bit.md) · [Deutsch](../de/varbit-and-8bit.md) · **Italiano** · [Türkçe](../tr/varbit-and-8bit.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · **Qualsiasi larghezza di bit e 8 bit** · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../varbit-and-8bit.md), fa fede l'originale.

---

# 🔢 Qualsiasi larghezza di bit, e inferenza a 8 bit

La codifica entropica senza perdita di AmaFloat non si limita al `BF16` a 16 bit: gestisce **qualsiasi larghezza di bit da 1 a 64** (`4`, `8`, `12`, `16`, `24`, `32`, `64`, ...). Il contenitore `.amaf` le comprime tutte, e le GEMV su CPU e CUDA decodificano al volo pesi a 8 bit (`FP8 E4M3`, `FP8 E5M2`, `INT8`, `UINT8`), a 16 bit (`BF16`, `F16`) e a 32 bit (`F32`).

[Come funziona](#how-it-works) · [Compressione](#compression) · [Inferenza su GPU](#gpu-inference) · [Microbenchmark dei kernel](#kernel-microbenchmark) · [Analisi](#analysis)

<a id="how-it-works"></a>

## ⚙️ Come funziona

### 1. Codec universale per larghezza di bit (`amafloat-core::varbit`, `.amaf` v2 e successivi)

- **Piani a partire dal MSB.** Ogni valore da `W` bit (`1..=64`) viene diviso dal MSB al LSB in piani di al massimo 8 bit: `8 → [8]`, `12 → [8, 4]`, `16 → [8, 8]`, `32 → [8, 8, 8, 8]`, `64 → 8 × [8]`.
- **Una modalità per piano.** Per ogni piano il codificatore conta le frequenze dei simboli e sceglie la rappresentazione senza perdita più piccola:

  | Modalità | Quando | Payload |
  | :--- | :--- | :--- |
  | `Constant` | tutti i valori identici | 0 byte; elimina i byte bassi a zero di `F32` / `I32` / `I64` promossi |
  | `Huffman` | distribuzione sbilanciata | Huffman canonico a lunghezza limitata (`MAX_LEN = 12`), tagliato in blocchi `block_size` indipendenti sui confini di parola `u32` per la decodifica parallela |
  | `Raw` | entropia troppo alta per guadagnare | valori esatti impacchettati per bit |

- **Contenitore.** `amafloat analyze`, `compress`, `decompress` e `verify` gestiscono ogni dtype standard di `.safetensors` (`BF16`, `F16`, `F32`, `F64`, `F8_E4M3`, `F8_E5M2`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `BOOL`) e leggono ancora i file `.amaf` v1.

### 2. `LB = 8 / 10 / 12`, scelto per matrice per la GEMV

Nei layout `HgemvLayout` / `Hgemv8Layout`, intrecciati per warp, il limite di lunghezza `LB` dei codici Huffman viene scelto **per matrice** da `hgemv::choose_lb(&hist)`:

| Pesi | `LB` | LUT | Simboli per controllo di ricarica | Perché |
| :--- | ---: | ---: | ---: | :--- |
| `BF16` a 16 bit | 8 | 256 voci | 4 | il più veloce |
| `FP8` / `INT8` a 8 bit | 10 | 1024 voci | 3 | un alfabeto denso di 256 simboli raggiunge il limite di Kraft con `LB = 8` ($2^8 = 256$) e resta a 8 bit/simbolo (dimensione del 100 %); `LB = 10` conserva quasi tutta la riduzione (+0.6–1.3 pp di dimensione rispetto a `LB = 12`) e decodifica ~15 % più in fretta |
| 8 bit, molto sbilanciato | 12 | 4096 voci | 2 | solo quando `LB = 12` risparmia un altro > 2 % rispetto a `LB = 10` |

`hgemv8_lb8`, `hgemv8_lb10` e `hgemv8_lb12` sono tutti compilati nello stesso PTX (`kernels/hgemv.cu`) e scelti in esecuzione dall'`lb` di ogni matrice, quindi pesi a 16 bit e a 8 bit girano fianco a fianco senza ricompilare. Con `LB = 10` gli 8 pesi di un blocco vengono decodificati in gruppi di 3, 3, 2; il flusso di bit in sé non dipende dal raggruppamento. Vulkan, Metal e i decodificatori CPU supportano tutti e tre.

## 📊 Benchmark

Tutte le misure: **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB, `sm_86`, limite di potenza 40 W). I modelli a 8 bit sono stati ricavati dai pesi BF16 originali con quantizzazione absmax simmetrica per riga (`I8` e OCP `F8_E4M3`) e scale `F32` per riga (`*_scale`); i tensori 1D di norme / bias restano come sono.

<a id="compression"></a>

### 🗜️ 1. `.safetensors` → `.amaf` senza perdita (modelli a 8 bit)

| Modello | Formato a 8 bit | Origine | `.amaf` | Rapporto | Bit / peso | Andata e ritorno |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Qwen3.5-0.8B** | `INT8 (I8)` | 0.878 GB | 0.782 GB | **89.04 %** | 7.127 | identico al bit (734/734 tensori, 2.39 GB/s) |
| **Qwen3.5-0.8B** | `FP8 (F8_E4M3)` | 0.878 GB | 0.725 GB | **82.56 %** | 6.610 | identico al bit (734/734 tensori, 2.45 GB/s) |
| **LFM3-1.7B** | `INT8 (I8)` | 1.732 GB | 1.530 GB | **88.33 %** | 7.067 | identico al bit (440/440 tensori, 1.41 GB/s) |
| **LFM3-1.7B** | `FP8 (F8_E4M3)` | 1.732 GB | 1.434 GB | **82.82 %** | 6.628 | identico al bit (440/440 tensori, 1.59 GB/s) |

- **`FP8 (F8_E4M3)`** si riduce di un altro **17.2–17.4 %** oltre alla quantizzazione a 8 bit (6.61–6.63 bit/peso): il suo esponente a 4 bit è fortemente sbilanciato.
- **`INT8 (I8)`** si riduce di un altro **11.0–11.7 %** (7.07–7.13 bit/peso).
- I tensori di scala `F32` negli stessi checkpoint si comprimono al **43–71 %**.

<a id="gpu-inference"></a>

### ⚡ 2. Inferenza GPU da un capo all'altro (`amafloat-run`, Qwen3.5-0.8B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/8bit-benchmarks-dark.svg">
  <img src="../../assets/8bit-benchmarks-light.svg" alt="Qwen3.5-0.8B su una RTX 3050: VRAM dei pesi GEMV e velocità di decodifica per BF16, FP8 E4M3 e INT8, normali e con AmaFloat --hz" width="900">
</picture>

Prompt `"The capital of France is"`, greedy, 64 token, media di 3 giri alternati (2026-12-18). I pesi a 8 bit girano sul percorso CUDA Graphs per operazione (`--no-mega`); BF16 `--hz` gira solo nel megakernel persistente, quindi le righe BF16 mostrano entrambi i percorsi.

| Modalità | Pesi GEMV | VRAM del processo | VRAM libera | Decodifica | Output |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **BF16** (per operazione) | 1434.1 MiB | 1638 MiB | 2139 / 4096 MiB | 94.47 tok/s (10.59 ms/tok) | `Paris.` (identico) |
| **BF16** (megakernel) | 1434.1 MiB | 1640 MiB | 2137 / 4096 MiB | 103.02 tok/s (9.71 ms/tok) | `Paris.` (identico) |
| **BF16 + `--hz`** (megakernel, `lb=8`) | 988.6 MiB (**−446 MiB**) | 1192 MiB (**−448 MiB**) | 2585 / 4096 MiB | **126.30 tok/s** (**+22.6 %**) | `Paris.` (identico) |
| **FP8 E4M3** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 167.15 tok/s (5.98 ms/tok) | `Paris.` (identico) |
| **FP8 E4M3 + `--hz`** (`lb=10`) | 634.9 MiB (**−84.7 MiB / −11.8 %**) | 838 MiB (**−96 MiB**) | 2939 / 4096 MiB | 125.21 tok/s (7.99 ms/tok) | `Paris.` (identico) |
| **INT8** | 719.6 MiB | 934 MiB | 2843 / 4096 MiB | 165.40 tok/s (6.05 ms/tok) | `Paris.` (identico) |
| **INT8 + `--hz`** (`lb=10`) | 683.0 MiB (**−36.6 MiB / −5.1 %**) | 902 MiB (**−32 MiB**) | 2875 / 4096 MiB | 124.66 tok/s (8.02 ms/tok) | `Paris.` (identico) |

<a id="kernel-microbenchmark"></a>

### 🔬 3. Microbenchmark dei kernel CUDA per matrice

`gemv-bench hg8`, Qwen3.5-0.8B `F8_E4M3`, `lb=10` (il predefinito):

| Matrice | Forma | Compresso | `pgemv8` (normale) | `hgemv8_lb10` (Huffman) | Discrepanze |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `embed_tokens.weight` | 248320 × 1024 | 85.7 % | 1580.3 µs (160.9 GB/s) | 2362.1 µs (92.3 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_qkv` | 6144 × 1024 | 88.9 % | 43.2 µs (145.7 GB/s) | 56.6 µs (98.9 GB/s eff.) | 0 |
| `layers.0.linear_attn.in_proj_z` | 2048 × 1024 | 96.3 % | 17.6 µs (119.5 GB/s) | 25.0 µs (80.8 GB/s eff.) | 0 |
| `layers.0.linear_attn.out_proj` | 1024 × 2048 | 95.9 % | 16.6 µs (126.7 GB/s) | 20.9 µs (96.1 GB/s eff.) | 0 |
| `layers.0.mlp.down_proj` | 1024 × 3584 | 89.8 % | 26.5 µs (138.8 GB/s) | 32.7 µs (100.7 GB/s eff.) | 0 |

<a id="analysis"></a>

## 🧠 Analisi e prossimo passo

- ✅ **Esatto.** Tutte le 7 esecuzioni complete danno lo stesso output greedy, e `hgemv8_lb10` coincide con `pgemv8` con **0 discrepanze** su ogni matrice.
- 💾 **VRAM.** Con `FP8 E4M3` AmaFloat risparmia **96 MiB** di VRAM attiva su un modello da 0.8B (~0.5–0.9 GiB sui modelli FP8 da 4B–7B), senza perdite oltre a quelle dell'FP8 stesso.
- 🐢 **Perché Huffman a 8 bit è più lento degli 8 bit normali:**
  1. Gli 8 bit normali (`pgemv8`) dimezzano già il traffico di memoria di BF16 (~167 tok/s).
  2. Codici più lunghi significano più ricariche: `LB = 12` controlla ogni 2 simboli, `LB = 10` ogni 3, `LB = 8` ogni 4.
  3. La decodifica è limitata da ALU / memoria condivisa: anche `LB = 8` (4 simboli per ricarica, nessun guadagno di dimensione) arriva solo a x0.77–0.87 di `pgemv8`.
- ⚡ **LUT fusa (fatto).** Ogni voce `u32` della LUT contiene ora il valore decodificato e la lunghezza del codice (`bf16_bits << 16 | len`, esatto per ogni formato a 8 bit), quindi un peso costa una sola lettura di memoria condivisa invece di due dipendenti (`lut` → `val_lut`). La velocità dei kernel rispetto a `pgemv8` è passata da x0.50–0.60 a **x0.59–0.67** (0 discrepanze); Qwen3.5-0.8B FP8 `--hz` decodifica a 111 tok/s contro i 163 tok/s normali.
- 🚀 **`LB = 10` (fatto).** 3 simboli per controllo di ricarica invece di 2: velocità dei kernel x0.67–0.79 di `pgemv8` (CUDA, LUT fusa inclusa), x0.58–0.62 su Vulkan (era x0.45 con `LB = 12`); Qwen3.5-0.8B `--hz` decodifica a **125 tok/s** (FP8 e INT8), contro 167 / 165 tok/s normali, con lo stesso output. `LB = 10` cede un po' di dimensione (FP8 `627.0 → 634.9 MiB` di pesi GEMV rispetto a `LB = 12`). Le tabelle qui sopra includono entrambe le modifiche.

I grafici sono disegnati da [`assets/benchmarks.json`](../../assets/benchmarks.json) con `python3 scripts/render_benchmarks.py`; la CI lo esegue con `--check`, che fallisce quando un grafico o una tabella qui sopra non corrisponde più al JSON.

---

⬅️ [Quantizzazione nascosta](hidden-quantization.md) · [🌐 Tutte le lingue](../README.md) · [Benchmark dei modelli](model-benchmarks.md) ➡️
