🌐 [English](../../../docs/model-benchmarks.md) · [Русский](../ru/model-benchmarks.md) · [简体中文](../zh-CN/model-benchmarks.md) · [日本語](../ja/model-benchmarks.md) · [한국어](../ko/model-benchmarks.md) · [Español](../es/model-benchmarks.md) · [Português (Brasil)](../pt-BR/model-benchmarks.md) · [Français](../fr/model-benchmarks.md) · [Deutsch](../de/model-benchmarks.md) · **Italiano** · [Türkçe](../tr/model-benchmarks.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · **Benchmark dei modelli** · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../model-benchmarks.md), fa fede l'originale.

---

# 📊 Benchmark dei modelli

Il megakernel autonomo (`amafloat-run`) esegue ogni modello qui sotto in tre modi, dagli stessi pesi. Sono risultati misurati per questi modelli e queste GPU, non una promessa generale di accelerazione.

[RTX 3050](#rtx-3050) · [Speculativa e MTP](#speculative-decoding) · [Gemma 4 in 4 GB](#gemma-4-e2b-in-4-gb) · [T4](#t4) · [Nanbeige4.3-3B](#nanbeige43-3b-looped-layers) · [Phi-4-mini / Phi-3.5-mini](#phi-4-mini-and-phi-35-mini) · [Qwen4-35B-A3B](#qwen4-35b-a3b-routed-experts-in-host-ram) · [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-full-precision-in-48-gb) · [Dory 2.0 4B](#dory-20-4b-four-loops-on-a-t4) · [Dimensione su disco](#size-on-disk) · [Qualità](#quality) · [Metodologia](#methodology) · [Riprodurre](#reproduce)

## ⚙️ Tre modi di eseguire gli stessi pesi

| Variante | Comando | Su disco | In VRAM |
| :--- | :--- | :--- | :--- |
| **safetensors → BF16** | `amafloat-run --model DIR` | checkpoint originale | BF16 |
| **`.amaf` → BF16** | `--weights model.amaf` | ~67 % | BF16, decodificati al caricamento |
| **`.amaf` → `--hz`** | `--weights model.amaf --hz` | ~67 % | Codificati con Huffman, decodificati dentro le GEMV |

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/rtx-3050-benchmarks-dark.svg">
  <img src="../../assets/rtx-3050-benchmarks-light.svg" alt="RTX 3050: VRAM totale e velocità di decodifica, BF16 contro AmaFloat --hz, per SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B e Gemma-4-E2B-it" width="900">
</picture>

| Modello | Variante | Caricamento | VRAM (totale) | Pesi GEMV | Decodifica, tok/s | rispetto a BF16 | PPL | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **SmolLM2-360M** | safetensors → BF16 | 0.54 s | 936 MiB | 690 MiB | 195.5 (195.2–195.6) | — | 9.1807 | — |
| | `.amaf` → BF16 | 0.73 s | 936 MiB | 690 MiB | 195.1 (194.7–195.6) | −0.2 % | — | identici |
| | `.amaf` → `--hz` | 1.03 s | **744 MiB** | 510 MiB | **201.9** (201.2–202.6) | +3.3 % | 9.1807 | identici |
| **Qwen2.5-0.5B** | safetensors → BF16 | 0.65 s | 1064 MiB | 942 MiB | 153.0 (152.9–153.0) | — | 8.6705 | — |
| | `.amaf` → BF16 | 0.92 s | 1064 MiB | 942 MiB | 152.9 (152.8–153.0) | −0.1 % | — | identici |
| | `.amaf` → `--hz` | 1.26 s | **776 MiB** | 649 MiB | **174.3** (173.8–174.6) | +13.9 % | 8.6705 | identici |
| **Qwen3-0.6B** | safetensors → BF16 | 0.86 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | — | 12.5496 | — |
| | `.amaf` → BF16 | 1.10 s | 1672 MiB | 1137 MiB | 126.9 (126.8–127.0) | 0.0 % | — | identici |
| | `.amaf` → `--hz` | 1.51 s | **1320 MiB** | 786 MiB | **147.1** (146.8–147.4) | +15.9 % | 12.5496 | identici |
| **Qwen3.5-0.8B** | safetensors → BF16 | 1.00 s | 1640 MiB | 1434 MiB | 101.9 (101.8–101.9) | — | 10.8164 | — |
| | `.amaf` → BF16 | 1.38 s | 1640 MiB | 1434 MiB | 101.9 (101.9–102.0) | 0.0 % | — | identici |
| | `.amaf` → `--hz` | 1.85 s | **1192 MiB** | 989 MiB | **121.3** (120.9–121.7) | +19.0 % | 10.8164 | identici |
| **LFM3-1.7B** | safetensors → BF16 | 2.39 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | — | 9.6590 | — |
| | `.amaf` → BF16 | 3.12 s | 3496 MiB | 3297 MiB | 47.2 (47.2–47.2) | 0.0 % | — | identici |
| | `.amaf` → `--hz` | 3.89 s | **2440 MiB** | 2250 MiB | **58.2** (57.8–58.6) | +23.3 % | 9.6590 | identici |
| **Gemma-4-E2B-it** | safetensors → BF16 | — | non ci sta | 4384 MiB | — | — | — | — |
| | `.amaf` → BF16 | — | non ci sta | 4384 MiB | — | — | — | — |
| | `.amaf` → `--hz` | 7.47 s | **3144 MiB** | 2925 MiB | **42.5** (42.4–42.6) | — | 62.23 | [vedi Qualità](#quality) |

I *pesi GEMV* sono le matrici che il megakernel legge per ogni token (gli strati, più l'embedding / `lm_head`). *VRAM (totale)* aggiunge la cache KV (4096 token per i modelli tipo Llama), le attivazioni e il contesto CUDA. La decodifica è la media di 3 giri, con min–max tra parentesi.

**Leggere i numeri**

- 💾 **`.amaf` → BF16 fa risparmiare solo disco**, circa il 33 %. Dopo il caricamento l'esecuzione è uguale a quella dai safetensors: stessa VRAM, stessa velocità. Il caricamento è di 0.2–0.7 s più lento che da un file safetensors in cache: i pesi vengono decodificati a 1–4 GB/s sulla CPU.
- ⚡ **`.amaf` → `--hz` fa risparmiare anche VRAM**: 192–1056 MiB, i pesi GEMV si riducono del 26–32 %. La decodifica diventa più veloce perché ogni token legge meno byte, e il guadagno cresce con la dimensione del modello: +3 % su SmolLM2-360M, +14 % su Qwen2.5-0.5B, +16 % su Qwen3-0.6B, +19 % su Qwen3.5-0.8B, **+23 % su LFM3-1.7B**. Il caricamento è di 0.5–1.5 s più lento: le matrici vengono ricodificate nel layout GEMV.
- 🐢 **SmolLM2-360M guadagna meno di tutti**: le sue GEMV sono corte, quindi nel passo dominano i costi fissi (barriere, attenzione, norme).
- 🆕 **Misurato sul motore attuale** (2026-12-18, `fad432e`): layout HZ2 predefinito (flussi accoppiati in avanti/all'indietro, altezze per coppia, suggerimenti di prefetch `L2::128B`) e il lavoro sui kernel dalla prima esecuzione della suite. Rispetto a quella (HZ v1), `--hz` è più veloce del 3–7 % su ogni modello (Qwen3.5-0.8B `117.7 → 121.3`, LFM3-1.7B `56.4 → 58.2`, Qwen2.5-0.5B `163.2 → 174.3 tok/s`), BF16 è cambiato dello 0–2 %, i pesi GEMV di `--hz` sono più piccoli di ~2 %, e Gemma-4-E2B-it si carica in 7.5 s invece di 11 s.

<a id="speculative-decoding"></a>

### ⚡ Decodifica speculativa (`--spec` / `--mtp`) su RTX 3050

Il megakernel CUDA supporta la verifica a T token (`SPEC_T = 4`, BF16, `--hz`, `--kvz` e K diviso) con **output greedy identico al byte** alla decodifica normale: `--spec` abbozza con il prompt lookup dal contesto su ogni modello supportato tranne Dory 2.0, e `--mtp` (Qwen3.5 e SenseNova-Loop, implica `--spec`, non con `--kvz`) abbozza con la testa `mtp.*` integrata nel modello.

| Modello e modalità | Carico | Normale | Speculativa | Accelerazione |
| :--- | :--- | ---: | ---: | ---: |
| **Qwen3-0.6B** (`BF16 --spec`) | Modifica di codice | 127 tok/s | **226 tok/s** | ×1.78 |
| **Qwen3-0.6B** (`BF16 --spec`) | Lista ripetuta | 127 tok/s | **345 tok/s** | ×2.71 |
| **Qwen3-0.6B** (`--hz --spec`) | Modifica di codice / Lista ripetuta | 147 / 149 tok/s | **194 / 304 tok/s** | ×1.33 / ×2.03 |
| **Qwen3.5-0.8B** (`BF16 --spec`) | Modifica di codice | 102 tok/s | **277 tok/s** | ×2.72 |
| **Qwen3.5-0.8B** (`--hz --spec`) | Modifica di codice | 121 tok/s | **246 tok/s** | ×2.04 |
| **Qwen3.5-0.8B** (`BF16 --mtp`, 400 tok) | Racconto / Riassunto / Codice / Modifica di codice | 102 tok/s | **129 / 133 / 189 / 253 tok/s** | ×1.27 – ×2.49 |
| **Qwen3.5-0.8B** (`--hz --mtp`, 400 tok) | Racconto / Riassunto / Codice / Modifica di codice | 121 tok/s | 116 / 121 / **171 / 229 tok/s** | fino a ×1.90 |

Greedy, `--chat`, fino a 400 token, media di 3 giri alternati normale / speculativa; l'output è identico al byte in ogni giro. Con `--hz` il passo di verifica è limitato dalla ALU, quindi sulla prosa le bozze rendono meno. Il modello di bozza DFlash 2 (`--dflash`) è misurato sulla T4: [Nanbeige4.3-3B con DFlash 2](#nanbeige-dflash2).

<a id="gemma-4-e2b-in-4-gb"></a>

### 💎 Gemma 4 E2B in 4 GB

"E2B" conta i parametri *effettivi*, circa 2 B per token. Il decoder di testo ne contiene circa 4.7 B:

| Parte | Parametri | BF16 | AmaFloat `--hz` |
| :--- | ---: | ---: | ---: |
| 35 strati del decoder | ~1.9 B | 3590 MiB | |
| Embedding (262144 × 1536, `lm_head` legato) | ~0.4 B | 768 MiB | |
| Proiezione dell'input per strato | ~14 M | 26 MiB | |
| **Pesi GEMV letti a ogni token (VRAM)** | | **4384 MiB** | **2925 MiB** |
| Tabella di embedding per strato (una riga per token) | ~2.35 B | 4.7 GB, RAM host bloccata | uguale |
| **VRAM totale** | | **non ci sta in 4 GB** | **3144 MiB** (≈ 600 MiB liberi) |

La tabella di embedding per strato viene letta via PCIe, una riga da 17.5 KB per token, quindi in entrambi i casi resta nella RAM host. Anche senza di essa, BF16 supera la scheda da 4 GB prima ancora di cache KV e attivazioni. Con `--hz` gli stessi pesi ci stanno con margine e la decodifica va a **42.5 tok/s**.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB: modelli da 7–9B che ci stanno solo con AmaFloat

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/t4-benchmarks-dark.svg">
  <img src="../../assets/t4-benchmarks-light.svg" alt="Tesla T4: VRAM totale e velocità di decodifica con AmaFloat --hz per Qwen2.5-7B, Qwen3-8B e Qwen3.5-9B; BF16 esaurisce la memoria" width="900">
</picture>

| Modello | Pesi GEMV BF16 | BF16 | Pesi GEMV `--hz` | VRAM `--hz` (totale) | Decodifica `--hz`, tok/s | PPL (`--hz`) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **Qwen2.5-7B-Instruct** | 14525 MiB | **non ci sta** | 9990 MiB | **10344 MiB** | **16.7** (16.5–16.9) | 5.6715 |
| **Qwen3-8B** | ~15620 MiB | **non ci sta** (memoria esaurita) | 10834 MiB | **11528 MiB** | **15.4** (15.35–15.36) | 6.9200 |
| **Qwen3.5-9B** | ~17076 MiB | **non ci sta** (memoria esaurita) | 11681 MiB | **12104 MiB** | **15.2** (una esecuzione) | 5.5244 |
| **SenseNova-Loop-9B** ³ | ~17076 MiB | **non ci sta** | 11549 MiB | **12754 MiB** | **8.3** (una esecuzione) | — |

Le dimensioni GEMV BF16 segnate con ~ sono calcolate dalle forme: l'esecuzione BF16 si ferma prima di stamparle.

³ [SenseNova-Loop-9B](https://huggingface.co/AmaLS367/SenseNova-Loop-9B-AmaFloat) esegue due volte 24 dei suoi 32 strati, quindi un token richiede 56 passaggi di strato, e la sua VRAM include una cache KV per passaggio (448 MiB). 250 token; misurato sulla build immediatamente precedente alla modifica della divisione `--kvz` nel [changelog](../../../CHANGELOG.md). Con `--mtp` (13556 MiB) il testo è lo stesso. Rispetto al codice `transformers` del modello stesso (BF16), il motore sceglie lo stesso token greedy in 64 passi su 64. `--kvz` occupa 347 MiB invece di 448 MiB, con logit identici al bit su 100 token.

- ⏱️ **Il caricamento richiede 130–150 s** sulla VM con T4: i pesi vengono ricodificati nel layout GEMV su 2 core di CPU. La RAM host tocca un picco di 7–8 GB: i tensori vengono letti direttamente dai `.safetensors` mappati, o decodificati uno per uno dal `.amaf`, perciò si carica anche un modello più grande della RAM.
- 🐢 **Dove BF16 ci sta, `--hz` è circa il 10 % più lento su una T4** (Qwen3-0.6B: 171 → 153 tok/s; Qwen3.5-0.8B: 144 → 132). La T4 ha poca potenza di calcolo per byte di banda, quindi il limite diventa decodificare il flusso Huffman, non leggere la memoria. Sulla RTX 3050 gli stessi kernel sono del 3–23 % più veloci di BF16. Su una T4 il guadagno è la memoria: modelli da 7–9B che altrimenti non ci stanno.

<a id="nanbeige43-3b-looped-layers"></a>

### 🔁 Nanbeige4.3-3B: strati ciclici

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) esegue i suoi 22 strati Llama **due volte per token** (`num_loops: 2`): gli stessi pesi, una cache KV per passaggio, la norma finale applicata al residuo tra i passaggi. Ogni token legge gli strati due volte, quindi per token legge circa quanto un modello da 6–7B.

| Variante | Caricamento | VRAM (totale) | Pesi GEMV | Decodifica, tok/s | rispetto a BF16 | PPL | Logit rispetto a BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16 | 43.1 s | 8914 MiB | 7953 MiB | 18.7 (18.70–18.73) | — | 21.5205 | — |
| `.amaf` → BF16 | 41.3 s | 8914 MiB | 7953 MiB | 18.7 (18.69–18.70) | −0.1 % | — | identici |
| `.amaf` → `--hz` | 76.9 s | **6706 MiB** | 5487 MiB | 15.0 (15.00–15.04) | −19.8 % | 21.5205 | identici |

- 💾 **`--hz` risparmia 2.2 GB di VRAM** (pesi GEMV −31 %). La decodifica è del 20 % più lenta sulla T4: ogni peso viene decodificato due volte per token, e la T4 è limitata dal calcolo sul flusso Huffman (vedi sopra). Sulle GPU con più calcolo per byte gli stessi kernel battono BF16 con altri modelli (RTX 3050: +3–23 %); questo modello da 3B non sta in 4 GB nemmeno con `--hz` (6.7 GB), quindi è stato misurato solo sulla T4.
- 🧾 **`transformers` sulla stessa T4** (BF16, attenzione eager): gli stessi 5 token successivi più probabili per il prompt predefinito (con il 4º e il 5º scambiati), logit entro 0.83 (media 0.19) con un logit massimo di 26.9, perplexity 21.5536 contro 21.5205 sugli stessi 1023 token (NLL −0.05 %), dopo 44 passaggi di strato con un diverso ordine di somma. Su un piccolo Nanbeige casuale (3 strati × 2 cicli) il megakernel è vicino al modello `fp32` quanto lo stesso BF16 di `transformers` (NLL 12.8998 contro fp32 12.8995, BF16 12.9024), per decodifica, prefill a blocchi, `--hz` e `--kvz`.
- 🧩 Le varianti FP8 / INT8 / INT4 / GGUF sono già quantizzate: AmaFloat comprime solo BF16.

<a id="nanbeige-dflash2"></a>

#### ⚡ Decodifica speculativa con il modello di bozza DFlash 2 (T4)

[Nanbeige4.3-3B-Dflash2](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2) è un modello di bozza a diffusione a blocchi con 5 strati (1.745 GB → **1.173 GB** come `.amaf`, 67.2 %). Con `--dflash` legge dal megakernel gli stati nascosti dell'obiettivo e abbozza un blocco di 7 token; la verifica a 4 token controlla i primi 3. `--spec` (prompt lookup) e `--dflash` sono modalità separate, ciascuna confrontata con la decodifica normale dello stesso obiettivo:

| Obiettivo | Carico | Normale | `--spec` (prompt lookup) | `--dflash` (DFlash 2) |
| :--- | :--- | ---: | ---: | ---: |
| `.amaf` → BF16 | Chat (colori del cielo) | 18.7 tok/s | 19.0 tok/s · ×1.01 · 1.30 tok/verify | **24.7 tok/s · ×1.32** · 2.19 tok/verify |
| `.amaf` → BF16 | Codice (parser ISO 8601) | 18.7 tok/s | 24.3 tok/s · ×1.30 · 1.92 tok/verify | **33.4 tok/s · ×1.79** · 2.85 tok/verify |
| `.amaf` → BF16 | Matematica (due treni) | 18.6 tok/s | 23.4 tok/s · ×1.26 · 1.79 tok/verify | **35.3 tok/s · ×1.90** · 3.05 tok/verify |
| `.amaf` → `--hz` | Chat | 16.2 tok/s | 15.5 tok/s · ×0.96 · 1.29 tok/verify | **20.1 tok/s · ×1.24** · 2.17 tok/verify |
| `.amaf` → `--hz` | Codice | 16.1 tok/s | 20.3 tok/s · ×1.26 · 1.93 tok/verify | **28.5 tok/s · ×1.77** · 2.85 tok/verify |
| `.amaf` → `--hz` | Matematica | 16.1 tok/s | 19.2 tok/s · ×1.19 · 1.80 tok/verify | **28.8 tok/s · ×1.79** · 3.05 tok/verify |

> [!NOTE]
> **Leggere i numeri.** "tok/verify" sono i token prodotti da un passo di verifica (le bozze accettate più il token successivo dell'obiettivo stesso, al massimo 4). Un ciclo DFlash sulla T4 costa circa **18 ms di bozza + 68 ms di verifica** (BF16; 82–87 ms con `--hz`) contro un passo normale di 53 ms, quindi conviene da circa 1.6 token per verifica. Il prompt lookup abbozza gratis e va in pari a circa 1.3, soglia che supera solo su codice e matematica. L'output è **identico al byte** alla decodifica normale in tutte e 6 le esecuzioni (e in altre 6 di una build precedente), e le bozze concordano con il modello di bozza di riferimento PyTorch di z-lab sul 95 % delle posizioni.

- 📏 Greedy, `--chat`, 400 token, `--ctx 2048`, clock grafico bloccato a 1590 MHz, una esecuzione per cella (la normale e `--spec` coincidono entro l'1 % con una precedente esecuzione da 2 giri). VRAM: 8.4 GB normale, 12.1 GB con il modello di bozza (BF16). Da allora il modello di bozza non copia più l'embedding né `lm_head`: 10.6 GB con BF16, 7.9 GB con `--hz`.
- 🔩 **Due correzioni per la T4 lo hanno reso possibile:** la verifica a 4 token della proiezione down della MLP (4 × 10752 input BF16, 86 KB) superava i 64 KB di memoria condivisa della T4, perciò i token che non ci stanno passano per la memoria globale (le build di verifica `_xg`, stesso ordine di somma); e le GEMM BF16 di cuBLAS su `sm_75` (senza tensor core BF16) andavano a 30–55 GB/s, quindi le GEMM a 8 righe del modello di bozza usano un kernel GEMV proprio (una bozza 78 ms → 18 ms).
- 🧪 **Una verifica a 8 token** (tutte e 7 le bozze) produce più token per verifica (2.44 / 3.84 / 4.16) ma richiede 108–111 ms sulla T4, quindi è più lenta su tutti e tre i prompt (18.8 / 29.7 / 32.4 tok/s): resta la verifica a 4 token.

<a id="phi-4-mini-and-phi-35-mini"></a>

### 🔷 Phi-4-mini e Phi-3.5-mini

Entrambi sono decoder Phi-3 da 3.8 B (`model_type` `phi3`, `qkv_proj` / `gate_up_proj` fusi, `longrope`). [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) ha attenzione con query raggruppate, RoPE su 96 delle sue 128 dimensioni per testa e un vocabolario da 200k con embedding legato. [Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) ha 32 teste KV da 96 dimensioni, quindi la sua cache KV occupa 1.5 GB con contesto 4096.

| Modello | Variante | Caricamento | VRAM (totale) | Pesi GEMV | Decodifica, tok/s | rispetto a BF16 | PPL | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| **Phi-4-mini-instruct** | safetensors → BF16 | 24–36 s | 8050 MiB | 7316 MiB | 33.7 (33.61–33.70) | — | 6.5479 | — |
| | `.amaf` → BF16 | 31–36 s | 8050 MiB | 7316 MiB | 33.6 (33.59–33.69) | 0.0 % | — | identici |
| | `.amaf` → `--hz` | 50–62 s | **5938 MiB** | 5024 MiB | 29.1 (28.91–29.40) | −13.4 % | 6.5479 | identici |
| | `.amaf` → `--hz --kvz` | 59 s | **5874 MiB** | 5024 MiB | 28.3 (una esecuzione) | | | stesso argmax ¹ |
| **Phi-3.5-mini-instruct** | safetensors → BF16 | 27–35 s | 9042 MiB | 7288 MiB | 34.5 (34.51–34.54) | — | 4.4566 | — |
| | `.amaf` → BF16 | 32–35 s | 9042 MiB | 7288 MiB | 34.5 (34.50–34.51) | 0.0 % | — | identici |
| | `.amaf` → `--hz` | 48–53 s | **6930 MiB** | 4977 MiB | 29.8 (29.70–29.92) | −13.7 % | 4.4566 | identici |
| | `.amaf` → `--hz --kvz` | 48 s | **6642 MiB** | 4977 MiB | 29.0 (una esecuzione) | | | identici |

¹ Misurato prima della 0.3.0, quando `--kvz` divideva in modo diverso le chiavi dell'attenzione (logit entro 0.25). Dalla 0.3.0 entrambi usano la stessa divisione e i logit sono identici al bit ([changelog](../../../CHANGELOG.md)).

- 💾 **`--hz` risparmia 2.1 GB di VRAM** su entrambi (pesi GEMV −31 %); `--kvz` riduce la cache KV con contesto 4096 `512 → 406 MiB` (Phi-4-mini) e `1536 → 1222 MiB` (Phi-3.5-mini). La decodifica è del 13–14 % più lenta sulla T4, come per gli altri modelli: il limite è il flusso Huffman, non la memoria. Nessuno dei due sta in 4 GB nemmeno con `--hz`, quindi entrambi sono stati misurati solo sulla T4.
- 🧾 **`transformers` 5.27.1 sulla stessa T4** (BF16, attenzione eager): lo stesso token successivo (` Paris`) per il prompt predefinito, logit entro 0.375 / 0.25 (media 0.045 / 0.058), perplexity `6.5616` contro `6.5479` (Phi-4-mini, NLL −0.11 %) e `4.4608` contro `4.4566` (Phi-3.5-mini, NLL −0.06 %) sugli stessi 1023 token. Il motore usa i fattori longrope corti fino a `--ctx 4096` (il predefinito), come fa `transformers` per sequenze di questo tipo; un `--ctx` più grande usa i fattori lunghi per l'intero contesto.
- 📥 Pronti da scaricare: [AmaLS367/Phi-4-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-4-mini-instruct-AmaFloat), [AmaLS367/Phi-3.5-mini-instruct-AmaFloat](https://huggingface.co/AmaLS367/Phi-3.5-mini-instruct-AmaFloat).

<a id="kvz-t4"></a>

### 🗜️ Cache KV senza perdita (`--kvz`) sulla T4

Cache BF16 contro `--kvz`, `--ctx 8192`, un prompt WikiText-2 da 3255 token (prefill a blocchi), poi 256 token di decodifica. Clock SM bloccato a 1590 MHz (`nvidia-smi -lgc 1590`); senza il blocco la stessa esecuzione variava fino al 35 % tra un giro e l'altro. Decodifica: eseguibile `95f6fc7`; perplexity rimisurata su `wiki.test.raw` con `cf90abe`.

| Modello | Cache KV con `--ctx 8192` | Decodifica a ~3.3k di contesto, ms/token | PPL cache BF16 → `--kvz` | Area di overflow |
| :--- | ---: | :--- | :--- | ---: |
| Qwen3-0.6B | 896 → 704 MiB (0.79×) | 8.33 → 9.63 (+15.6 %) | 15.175 → 15.152 | 0.24 MiB |
| Llama-3.2-3B-Instruct | 896 → 705 MiB (0.79×) | 30.93 → 31.81 (+2.9 %) | 9.022 → 9.022 | 0 |
| Qwen2.5-7B-Instruct (`--hz`) | 448 → 356 MiB (0.80×) | 70.91 → 71.17 (+0.4 %) | 4.557 → 4.556 | 0.03 MiB |
| Qwen3-8B (`--hz`) | 1152 → 909 MiB (0.79×) | 76.79 → 77.51 (+0.9 %) | 7.271 → 7.271 | 0.67 MiB |
| Qwen3.5-9B (`--hz`) | 256 → 198 MiB (0.77×) | 75.25 → 76.42 (+1.6 %) | 6.640 → 6.631 | 0.01 MiB |

- 📉 **Più grande è il modello, meno costa `--kvz`**: l'attenzione è una parte minore del passo, quindi la decodifica delle righe di cache si perde tra le letture dei pesi (+0.4–1.6 % su 7–9B, +15.6 % su Qwen3-0.6B).
- 📦 **L'area di overflow resta quasi vuota** su tutti e cinque i modelli (al massimo 0.67 MiB, < 0.1 % della cache): le loro righe K/V stanno nel formato a passo fisso. Llama 3.2 e Qwen2.5-7B (7 teste q per testa KV, quindi una testa di ogni gruppo gira spaiata) sono famiglie nuove per KVZ.
- 🎯 **Perplexity entro lo 0.2 %**: la cache in sé è esatta al bit; la differenza era l'ordine di somma dell'attenzione divisa in decodifica. Dalla 0.3.0 `--kvz` usa la stessa divisione della cache normale, quindi i logit sono identici al bit (vedi [README](README.md#kvz)).

Decodifica: mediana di 4 giri, BF16 e `--kvz` alternati. Perplexity: test di WikiText-2, i primi 1024 token in prefill, i 1024 successivi valutati (`--ppl-tokens 2048 --ppl-prefill 1024`), quindi non confrontabile con la colonna PPL qui sopra.

<a id="qwen4-35b-a3b-routed-experts-in-host-ram"></a>

## 🧩 Qwen4-35B-A3B: esperti instradati nella RAM host

Qwen4 MoE: 40 strati (Gated DeltaNet + attenzione sparsa QSA), 4 flussi hyper-connection, 256 esperti (i migliori 8) + un esperto condiviso, embedding di n-grammi. 114 GB in BF16, di cui 64 GB sono esperti instradati. Il megakernel tiene in VRAM tutto tranne gli esperti e li colloca strato per strato: in VRAM finché basta `--expert-vram` (MiB), gli altri in RAM host bloccata che la GPU legge via PCIe, solo gli 8 esperti scelti per strato e token. Le tabelle di n-grammi (~40 GB) non vengono caricate: le 16 righe che servono a un token si leggono dal checkpoint mappato; da un `.amaf` si decodificano solo i blocchi codificati che contengono quelle righe.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-benchmarks-dark.svg">
  <img src="../../assets/qwen4-benchmarks-light.svg" alt="Qwen4-35B-A3B su una L40S: RAM host usata dagli esperti instradati e velocità di decodifica per le disposizioni degli esperti in BF16 e --hz" width="900">
</picture>

**"Budget RTX 5090"** emula la scheda da 32 GB: `--expert-vram 24000` dà agli esperti 24000 MiB, e il resto del modello, la cache e il contesto CUDA portano il totale a ~28 GB.

| Variante | Esperti: VRAM + RAM host | VRAM (nostra) | RAM host (nostra) | Caricamento | Decodifica, tok/s | rispetto a BF16 | PPL | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| safetensors → BF16, budget 5090 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 34 s | 15.3 (14.3–15.9) | — | 3.9453 | — |
| `.amaf` → BF16, budget 5090 | 23040 + 38400 MiB | 28583 MiB | 38400 MiB | 47 s | 15.4 (14.6–15.8) | +0.5 % | — | identici |
| safetensors → `--hz`, budget 5090 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 60 s | **22.3** (22.31–22.35) | +46 % | — | identici |
| `.amaf` → `--hz`, budget 5090 | 23583 + 21337 MiB | 27712 MiB | **21337 MiB** | 62 s | **22.3** (22.27–22.29) | +45 % | 3.9453 | identici |
| `.amaf` → `--hz`, VRAM piena (85 % degli esperti) | 38179 + 6741 MiB | 42308 MiB | 6741 MiB | 61 s | **42.6** (42.52–42.62) | | | identici |
| `.amaf` → `--hz`, tutti gli esperti nella RAM host | 0 + 44920 MiB | **4129 MiB** | 44920 MiB | 67 s | 12.6 (12.57–12.59) | | | identici |

- 🗜️ **Gli esperti si comprimono al 73 %**: 44920 MiB invece di 61440 MiB. A parità di budget di VRAM sono 17 GB di RAM host in meno (su una macchina da 64 GB: cache KV per ~800k token in più a ~20 KB per token, dato che QSA legge solo i ~2k token scelti per passo), e una decodifica più veloce del 45 %, perché meno byte attraversano il PCIe.
- 🔌 **Il limite sono le letture via PCIe.** Le GEMV degli esperti nella RAM host occupano la maggior parte del passo; le letture senza copia arrivano a circa 10 GB/s dei 25 del PCIe 4.0 (`AMAF_Q4_PROFILE=1` stampa il tempo per operazione). Con l'85 % degli esperti in VRAM lo stesso modello decodifica a 42.6 tok/s.
- 📄 **`.amaf` → `--hz` va veloce quanto safetensors → `--hz`**: leggere le righe di n-grammi dal file codificato non ha un costo misurabile. `.amaf` → BF16 si carica 13 s più lentamente (decodifica al caricamento).
- 💬 La **chat** (`--chat`, ragionamento disattivato) risponde in modo coerente: per esempio "Explain in two sentences why the sky is blue." dà la spiegazione della diffusione di Rayleigh in due frasi.

### ⚡ Cache degli esperti: `--expert-cache`

Con `--expert-cache` la VRAM degli esperti diventa una cache di quelli usati più di recente. Dopo ogni token l'host legge quante volte è stato scelto ogni esperto (conteggi con decadimento), poi copia in VRAM via DMA fino a 32 esperti molto usati (~2.5x più in fretta delle letture senza copia) su un flusso laterale, al posto di quelli meno usati. Le copie avvengono durante il token successivo e vengono usate da quello dopo ancora. Una conversazione continua a scegliere gli stessi pochi esperti, quindi la cache ne contiene presto la maggior parte.

**Su CUDA ogni esperto è conservato una sola volta**, in VRAM o nella RAM host: uno che entra in VRAM si scambia di posto con uno che ne esce. Prima la RAM host teneva una copia di tutti (è ancora così su Vulkan e Metal, e su CUDA con `AMAF_EC_COPIES=1`).

L40S, `.amaf` → `--hz`, un eseguibile e un container, il prompt di chat qui sotto, 400 token:

| VRAM degli esperti | RAM host, una sola copia | RAM host, copie di tutti | Decodifica, una sola copia | Decodifica, copie di tutti |
| ---: | ---: | ---: | ---: | ---: |
| 24000 MiB | **22217 MiB** | 44920 MiB | 57.6 tok/s | 58.8, 59.0 tok/s |
| 24000 MiB, prompt da 2337 token | **22217 MiB** | 44920 MiB | 49.1 tok/s | 48.8 tok/s |
| 10500 MiB | **35670 MiB** | 44920 MiB | 35.9 tok/s | 37.0 tok/s |

- 💾 **Metà della RAM host con un budget di 24 GB**, per lo 0–3 % della velocità di decodifica. A 10500 MiB i logit di tutti i 400 token sono identici al bit. Il prompt da 2337 token richiede 3.0 s invece di 2.8 s. Una prima esecuzione, con la cache del disco fredda per le righe di n-grammi, ha decodificato a 48.1 tok/s ed è esclusa.
- ↔️ Gli esperti espulsi attraversano il PCIe in senso opposto mentre entrano quelli nuovi. 64 posti di riserva per lato (~1 % degli esperti) contengono le copie in transito.

Le misure qui sotto vengono dalla versione che teneva copie di tutti gli esperti.

L40S, budget 5090 (`--expert-vram 24000`), `.amaf` → `--hz`, `--chat` con *"Write a detailed technical explanation of how a CPU cache hierarchy works, with code examples in C."*, 400 token, 2 giri, varianti alternate:

| Disposizione | Esperti: VRAM + RAM host | RAM host (nostra) | Selezioni dalla VRAM | Decodifica, tok/s | rispetto allo statico | Testo |
| :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| Statico: strati interi in VRAM | 23583 + 21337 MiB | 21337 MiB | 52.5 % | 21.8 (21.0–22.7) | — | — |
| `--expert-cache` | 23998 (cache) + 44920 MiB | 44920 MiB | **89.8 %** | **57.1** (57.11–57.13) | **×2.6** | identici |

La cache impara anche dal prompt: ogni 16 token del prompt (`AMAF_EC_PREFILL`) legge i conteggi e copia esperti, così la risposta parte con una cache calda e il prompt stesso va più veloce (Qwen4 elabora il prompt token per token). Stessa configurazione, un prompt da 2146 token (i primi 6000 caratteri del README di questo progetto, poi *"Summarize the document above in detail, section by section."*), 400 token, 2 giri:

| Disposizione | Prompt, s | Prompt, tok/s | Decodifica, tok/s | Selezioni dalla VRAM | Testo |
| :--- | ---: | ---: | :--- | ---: | :--- |
| Statico: strati interi in VRAM | 94.2 | 22.8 | 20.9 (20.4–21.4) | 52.5 % | — |
| `--expert-cache`, senza imparare dal prompt | 99.6 | 21.6 | 45.9 (45.7–46.1) | 57.5 % | identici |
| `--expert-cache` | **42.2** | **50.9** | **51.6** (51.4–51.7) | **90.6 %** | identici |

- 🎯 **La cache si scalda entro ~100 token.** Riproducendo la traccia dell'instradamento: ~80 % di successi nei primi 100 token, ~95 % dopo. 5701 esperti copiati nei 400 token (~14 per token, ~60 MiB).
- 💾 **Il prezzo era la RAM host**: 44920 MiB, 23.6 GB in più che con la disposizione statica. Su CUDA ora sono 22217 MiB, circa quanto la disposizione statica (tabella qui sopra).
- ✅ **Stesso output**: la disposizione cambia solo da dove si leggono i byte. Il testo di 400 token è identico a quello dell'esecuzione statica.
- 🎛️ Regolazione (variabili d'ambiente): `AMAF_EC_SWAPS` copie per token (32), `AMAF_EC_DECAY` decadimento dei conteggi per token (0.95), `AMAF_EC_MARGIN` di quanto un nuovo esperto deve essere più usato di quello espulso (0.5). `AMAF_EC_COPIES=1` tiene una copia di ogni esperto nella RAM host. `AMAF_Q4_ROUTES=file` scrive l'instradamento di ogni passo.


📥 Pronto da scaricare: [AmaLS367/Qwen4-35B-A3B-AmaFloat](https://huggingface.co/AmaLS367/Qwen4-35B-A3B-AmaFloat).

<a id="muse-glimmer-15-30b-full-precision-in-48-gb"></a>

## 🌟 Muse Glimmer 1.5 30B: piena precisione in 48 GB

Muse Glimmer 1.5 (`muse_glimmer`, decoder di testo): denso, 52 strati con dimensione nascosta 6656, 39 strati RoPE a finestra scorrevole (2048) e 13 strati NoPE globali, GQA 32 / 2 con un gate sigmoide per canale sull'output dell'attenzione, norme q / k senza pesi (q per 3.87), norme sandwich `(1 + w)`, una norma senza pesi sugli embedding, logit per 0.196 sotto una softcap di 20. 59.6 GB in BF16, di cui 53126 MiB nelle matrici del decoder di testo: con la cache KV e il contesto CUDA, a BF16 serve una scheda da 80 GB. Con `--hz` le matrici occupano 36343 MiB e il modello gira su una da 48 GB. I numeri qui sotto sono CUDA; `--backend vulkan` / `metal` eseguono lo stesso modello (verificato su piccoli modelli Muse Glimmer casuali rispetto a CUDA e `transformers`; il 30B vero non è ancora stato eseguito su una GPU Vulkan o un Mac).

NVIDIA A100-SXM4 80 GB e L40S 48 GB (Modal), driver 620.70, CUDA 12.8; decodifica: batch 1, greedy, prompt predefinito, 400 token, 3 giri, varianti alternate.

| GPU | Variante | VRAM (in uso) | Caricamento | Decodifica, tok/s | rispetto a BF16 | PPL | Logit rispetto a BF16 |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| A100 80 GB | safetensors → BF16 | 54747 MiB | 64–105 s | 25.82 (25.82–25.82) | — | 4.8861 | — |
| A100 80 GB | `.amaf` → BF16 | 54747 MiB | 73–94 s | 25.82 (25.81–25.82) | 0.0 % | — | identici |
| A100 80 GB | safetensors → `--hz` | **38683 MiB** | 69–83 s | 24.69 (24.68–24.71) | −4.4 % | — | identici |
| A100 80 GB | `.amaf` → `--hz` | **38683 MiB** | 80–98 s | 24.70 (24.70–24.71) | −4.3 % | 4.8861 | identici |
| A100 80 GB | `.amaf` → `--hz --kvz` | 38683 MiB | | 22.53 (1 giro) | −12.7 % | — | identici |
| **L40S 48 GB** | **`.amaf` → `--hz`** | **38551 MiB** | 46–79 s | **17.59** (17.59–17.59) | BF16 non ci sta | 4.8882 | |

- 💾 **16064 MiB di VRAM in meno** per gli stessi logit: il passaggio da una GPU da 80 GB a una da 48 GB (L40S, RTX 6000 Ada, A6000) per il modello non quantizzato.
- 🧮 **Sulla A100 `--hz` è del 4 % più lento.** La sua HBM da 2 TB/s legge i 53 GB di pesi BF16 così in fretta che la decodifica Huffman costa più dei byte che risparmia (25.8 tok/s è il 70 % della roofline della A100 per 53 GB per token). Con memorie più lente l'equilibrio si inverte, come per i modelli più piccoli qui sopra.
- 🔁 **PPL 4.8861 sulla A100, 4.8882 sulla L40S**: su una stessa GPU BF16 e `--hz` sommano nello stesso ordine; tra GPU diverse cambia la divisione del lavoro tra gli SM.
- 🗜️ `--kvz`: cache KV 208.0 → 175.5 MiB con il contesto predefinito di 4096 (0.84×), logit identici, nessuna riga in overflow.
- ✅ Confrontato con `transformers` 5.28.0.dev0 (BF16, A100) sul checkpoint reale: perplexity 4.8935 contro 4.8861 sugli stessi 1023 token (0.1 % di NLL), gli stessi 4 token successivi più probabili per il prompt predefinito, logit dell'ultima posizione entro 0.020 in media (max 0.19). Su piccoli modelli Muse Glimmer casuali (`scripts/make_tiny_muse.py`, dimensione nascosta 512 e 6656) il megakernel è vicino al modello `f32` di `transformers` quanto lo stesso BF16 di `transformers`.
- 💬 `--chat` usa il template del modello stesso (lo stesso testo di `apply_chat_template` di `transformers`); con lo sforzo di ragionamento predefinito (`xhigh`) il modello ragiona in privato prima di rispondere.
- Gli shard `.amaf` contengono l'intero checkpoint, compreso l'encoder di percezione; il megakernel carica solo il decoder di testo.

📥 Pronto da scaricare: [AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat](https://huggingface.co/AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat).

<a id="dory-20-4b-four-loops-on-a-t4"></a>

## 🐟 Dory 2.0 4B: quattro cicli su una T4

NVIDIA Nemotron-Labs-Dory2.0-4B (`dory2`): 52 strati a blocco singolo con dimensione nascosta 3072, di cui i 24 centrali girano fino a quattro volte per token con pesi condivisi. Con 4 cicli sono 124 passaggi di blocco: 56 Gated DeltaProduct, 53 MLP ReLU² e 15 di attenzione. Ogni passaggio ha il proprio stato ricorrente o la propria cache KV e la propria modulazione.

Tesla T4 16 GB (Colab gratuito), driver 580.82, clock impostati a 1590 MHz; batch 1, greedy, un prompt di chat, 177 token (il modello si ferma da solo), 5 esecuzioni per variante, alternate, dai `.safetensors` originali.

| Variante | VRAM (in uso) | Matrici | Caricamento | Decodifica, tok/s (mediana, intervallo) | rispetto a BF16 | Logit rispetto a BF16 |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| BF16 | 8242 MiB | 7666 MiB | 15–16 s | **13.9** (13.86–14.28) | — | — |
| `--hz` | **6066 MiB** | 5267 MiB | 35–37 s | 10.7 (10.57–11.85) | −23 % | identici |

| Cicli (`AMAF_LOOPS`, `--hz`, una esecuzione) | 1 | 2 | 3 | 4 (predefinito) |
| :--- | ---: | ---: | ---: | ---: |
| Decodifica, tok/s | 24.7 | 16.5 | 13.3 | 10.7 |

### 📖 Leggere i numeri

- 💾 **`--hz` risparmia 2176 MiB, non tempo.** Sulla T4 è del 23 % più lento di BF16, quindi usalo quando la memoria scarseggia: una scheda più piccola, o un altro modello sulla stessa GPU. BF16 sta così com'è in una scheda da 16 GB.
- 🔁 **Meno cicli sono più veloci.** Il modello è addestrato per 1–4 cicli, e NVIDIA ne consiglia due come punto di partenza: `AMAF_LOOPS=2`. La sua [scheda del modello](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) confronta la qualità; noi abbiamo misurato solo la velocità.
- 📥 **Prefill a blocchi:** un prompt da 1956 token richiede 16.1 s con `--hz` (15.8 s in BF16) invece di 172 s token per token, ×10.7.
- ✅ **Confrontato con llama.cpp** (la pull request aperta per Dory, GGUF BF16, CPU) sul 4B con 4 cicli: lo stesso token successivo in 39 posizioni su 41, KL media 8.8e-4. Il motore tiene le attivazioni in BF16 e llama.cpp arrotonda altri valori, quindi le ultime cifre differiscono.
- 🧱 Solo CUDA su una GPU. Non ancora: `--kvz`, decodifica speculativa, `--offload`, Vulkan, Metal.

📥 Pronto da scaricare: [AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat](https://huggingface.co/AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat).

<a id="size-on-disk"></a>

## 📦 Dimensione su disco

`amafloat compress`, poi `amafloat verify`: ogni file si decodifica nel `.safetensors` originale, byte per byte.

| Modello | `.safetensors` | `.amaf` | Rapporto | Decodifica di `verify` |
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
| SenseNova-Loop-9B (12 file) | 19.319 GB | 12.915 GB | 66.9 % | |
| Dory2.0-4B (2 shard) | 8.232 GB | 5.548 GB | 67.4 % | |
| Nanbeige4.3-3B (2 shard) | 8.340 GB | 5.616 GB | 67.3 % | 54.0 s ¹ |
| Nanbeige4.3-3B-Dflash2 | 1.745 GB | 1.173 GB | 67.2 % | 10.9 s ¹ |
| Phi-4-mini-instruct (2 shard) | 7.672 GB | 5.193 GB | 67.7 % | 31.7 s ¹ |
| Phi-3.5-mini-instruct (2 shard) | 7.642 GB | 5.142 GB | 67.3 % | 52.1 s ¹ |
| Qwen4-35B-A3B (33 shard) | 113.647 GB | 76.309 GB | 67.1 % | 20.8 s |
| Muse-Glimmer-1.5-30B (12 shard) | 59.553 GB | 40.126 GB | 67.4 % | 9.9 s ² |

¹ Sulla VM Colab con T4 (2 core di CPU); ² su Modal (16 vCPU); gli altri tempi vengono dal portatile.

³ Prima che venisse riconosciuta la [quantizzazione nascosta](hidden-quantization.md): le sue torri audio e visive sono quantizzate, e `compress` ora scrive 6.494 GB (63.4 %).

Il file di Gemma 4 include le torri visive e audio, gli shard di Muse Glimmer l'encoder di percezione; il megakernel ne carica solo il decoder di testo.

<a id="quality"></a>

## 🔍 Qualità

- ✅ **RTX 3050, ogni modello che ci sta in BF16** (SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B, LFM3-1.7B): con `--hz` e con `.amaf` → BF16 i logit dell'ultima posizione coincidono bit per bit con l'esecuzione BF16, e la perplexity di `--hz` è uguale a quella di BF16.
- ✅ **Qwen4-35B-A3B**: ogni variante dà i logit di BF16 bit per bit e la stessa perplexity. L'implementazione di riferimento su CPU (`qwen4.rs`, confrontata con `transformers` su un piccolo Qwen4 casuale: media di
  |diff| dei logit 0.005 rispetto a fp32, come lo stesso BF16 di `transformers`) differisce dal megakernel
  di 0.11 in media (max 0.73) dopo 40 strati con un diverso ordine di somma, con lo stesso argmax.
- 🔬 **Gemma-4-E2B-it** non ha un'esecuzione BF16 su una scheda da 4 GB con cui confrontarsi. Il megakernel è stato confrontato con un'implementazione NumPy `f32` indipendente del modello `transformers`: gli stessi 5 token successivi più probabili sui prompt di prova, probabilità logaritmiche entro l'arrotondamento BF16 dei logit, e perplexity 93.6 contro 93.2 sugli stessi 64 token (dal file WikiText-2 precedente, vedi [Metodologia](#methodology)). L'alta perplexity su WikiText (62.23) dipende dal checkpoint addestrato a seguire istruzioni che valuta testo grezzo, non dal kernel.
- 🔬 **T4, modelli da 7–9B**: ogni shard `.amaf` è stato verificato byte per byte, e `--hz` dal `.amaf` dà gli stessi logit di `--hz` dai `.safetensors` originali. Qwen3.5-9B usa teste DeltaNet raggruppate (32 teste di valore su 16 teste di chiave); lo stesso percorso del kernel è stato confrontato con `transformers` sulla T4 con Qwen3.5-4B, che ha lo stesso raggruppamento e ci sta in BF16: gli stessi 5 token successivi più probabili, logit entro 0.16 (arrotondamento BF16 a un logit di ~18), perplexity 6.4536 contro 6.4487 (`transformers` 5.27.1) sugli stessi 1023 token.

<a id="methodology"></a>

## 🧪 Metodologia

| | RTX 3050 Laptop | Tesla T4 | NVIDIA L40S | NVIDIA A100 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU** | 4 GB, `sm_86` | 15360 MiB, `sm_75`, ~320 GB/s | 48 GB, `sm_89`, PCIe 4.0 x16 | SXM4 80 GB, `sm_80`, ~2 TB/s |
| **Dove** | portatile locale | Colab gratuito | Modal | Modal |
| **Driver, CUDA** | 620.85, 13.5 | 580.82, 13.0 | 620.70, 12.8 | 620.70, 12.8 |
| **CPU, RAM host** | | 2 core, 12 GB | 16 vCPU | 8 vCPU, 96 GB |
| **Giri** | 3, varianti alternate | 3 (Qwen3.5-9B: 1), scarto < 2.5 % | 3, varianti alternate | 3, varianti alternate |

- **Decodifica**: batch 1, greedy, prompt predefinito, 400 token (`--ignore-eos`). Media, con min–max tra parentesi. Sulla RTX 3050 la GPU si raffredda fino a 55 °C prima di ogni esecuzione (al massimo 90 s, il suo minimo a riposo è ~56 °C): la GPU del portatile rallenta di ~10 % quando è calda. La suite RTX 3050 è stata eseguita l'ultima volta il 2026-12-18 (`fad432e`).
- **Perplexity**: il test di WikiText-2 come pubblicato (`wiki.test.raw` da wikitext-2-raw-v1, SHA-256 `173c87a5…7dd08`, il file che valuta llama.cpp), primi 1024 token, 1023 valutati (`--ppl models/wikitext-2-raw/wiki.test.raw --ppl-tokens 1024`; `scripts/benchmark.py --ppl wikitext2` lo scarica e lo controlla). Fino al 2026-12-19 la suite usava una copia della stessa parte di test con gli articoli in un altro ordine (lo stesso testo, altri primi 1024 token); ogni perplexity in questa pagina è stata rimisurata su `wiki.test.raw` (T4: Colab, `cf90abe`; L40S: Modal), i numeri di decodifica e VRAM non cambiano.
- **Logit**: i logit dell'ultima posizione del prompt predefinito, confrontati con l'esecuzione BF16 dai safetensors (`--dump-logits` / `--ref-logits`). Per Qwen4 l'esecuzione BF16 usa la stessa disposizione degli esperti.

<a id="reproduce"></a>

## 🔁 Riprodurre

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

Per misurare la tua GPU o CPU con un solo comando, vedi i [benchmark della comunità](community-benchmarks.md).

I grafici sono disegnati da [`assets/benchmarks.json`](../../assets/benchmarks.json) con `python3 scripts/render_benchmarks.py` (solo libreria standard). Cambia insieme i numeri lì e nelle tabelle qui sopra: la CI esegue lo script con `--check`, che fallisce quando un grafico o una tabella non corrisponde più al JSON.

---

⬅️ [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [🌐 Tutte le lingue](../README.md) · [Benchmark della comunità](community-benchmarks.md) ➡️
