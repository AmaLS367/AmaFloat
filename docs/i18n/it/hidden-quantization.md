🌐 [English](../../../docs/hidden-quantization.md) · [Русский](../ru/hidden-quantization.md) · [简体中文](../zh-CN/hidden-quantization.md) · [日本語](../ja/hidden-quantization.md) · [한국어](../ko/hidden-quantization.md) · [Español](../es/hidden-quantization.md) · [Português (Brasil)](../pt-BR/hidden-quantization.md) · [Français](../fr/hidden-quantization.md) · [Deutsch](../de/hidden-quantization.md) · **Italiano** · [Türkçe](../tr/hidden-quantization.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · **Quantizzazione nascosta** · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../hidden-quantization.md), fa fede l'originale.

---

# 🕵️ Quantizzazione nascosta: pesi quantizzati distribuiti come BF16 / F32

Molti checkpoint sull'Hub sembrano semplici `BF16` o `F32` ma non lo sono: sono stati quantizzati (GPTQ, QAT, FP8, MXFP4) e poi **dequantizzati di nuovo** in un dtype largo prima del caricamento, oppure un modello `BF16` è stato salvato come `F32`. Ogni valore è ancora esattamente `bf16(code × scale)` o un valore `BF16` esteso a 32 bit, quindi la maggior parte dei bit memorizzati non porta informazione.

AmaFloat trova questi pesi **automaticamente, senza metadati**, e li memorizza per ciò che sono davvero: codici piccoli più scale condivise. La decodifica ricostruisce ogni valore bit per bit, sia su disco (`.amaf` v4) sia in VRAM (`amafloat-torch`).

> [!NOTE]
> I benchmark GPU di modelli interi per i checkpoint più grandi di 4 GB devono ancora arrivare; i numeri qui sono file interi su disco, singoli tensori estratti da grandi checkpoint e piccoli modelli eseguiti su una RTX 3050 Laptop GPU (4 GB).

[Che cosa trova](#what-it-finds) · [Risultati su disco](#results-on-disk) · [Risultati in VRAM](#results-in-vram) · [Sotto il cofano](#under-the-hood) · [Limitazioni](#limitations) · [Riprodurre](#reproduce)

<a id="what-it-finds"></a>

## 🔎 Che cosa trova

| Caso | Visto in | Come viene memorizzato |
| :--- | :--- | :--- |
| **Codici interi × scala** per riga, colonna o gruppo di 32 / 64 / 128 (simmetrici o con punto zero, int2 … int8) | Torri audio / visive di Gemma 4 E2B, UNet di diffusione GPTQ, checkpoint QAT int4 | `row_int`, `col_int`, `group_int` |
| **FP8 E4M3 × scala** per blocco di 128 × 128 o per riga | Checkpoint FP8 dequantizzati in BF16 (stile FP8 di DeepSeek / Qwen) | `tile_e4m3`, `row_e4m3` |
| **FP4 E2M1 × 2^e** ogni 32 pesi lungo una riga o giù per una colonna | Checkpoint MXFP4 / NVFP4 dequantizzati in BF16 (gpt-oss) | `group_e2m1`, `tile_e2m1` |
| **Valori BF16 memorizzati come F32** (i 16 bit bassi sono zero) | Transformer di Z-Image-Turbo | `f32_wide+…` (le metà alte passano per tutti i codec BF16) |
| **Valori FP16 memorizzati come F32** | Whisper, CLIP (in VRAM) | decodificati direttamente in F32 in `amafloat-torch` |

I pesi `BF16` ordinari restano al solito codec Huffman (`bf16_hi_huff`). Il rilevatore cambia solo quando la griglia è più piccola e si decodifica esattamente. Sui veri pesi addestrati non scatta mai: LFM3-1.7B e Qwen3.5-0.8B restano invariati, e il decoder `F32` di taesd non viene toccato.

<a id="results-on-disk"></a>

## 🗜️ Risultati su disco (`.safetensors` → `.amaf`)

**Risparmio** è la parte del file originale che sparisce (più alto è meglio).

### File interi

| Modello | Che cosa c'è nascosto dentro | Originale | Prima (Huffman) | **Con il rilevamento** | **Risparmio** | Andata e ritorno |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Gemma 4 E2B-it** | torre audio int2 / int4 per riga, torre visiva int8 per riga (232 tensori) | 10.246 GB | 6.868 GB (33.0%) | **6.494 GB** | **36.6%** | identico al bit |
| **UNet EdgeDiffusion** (SD-Turbo, GPTQ) | 107 strati int8 + 45 int4, gruppo 128 con punti zero: tutti i 152 trovati | 1.284 GB | 0.867 GB (32.5%) | **0.805 GB** | **37.3%** | identico al bit |
| Transformer **Z-Image-Turbo**, shard 3/3 | `BF16` memorizzato come `F32` (98 tensori, metà basse al 100% zero) | 4.672 GB | 1.585 GB (66.1%) | **1.585 GB** | **66.1%** | identico al bit, 98/98 |
| LFM3-1.7B | niente (controllo) | 3.458 GB | 2.325 GB | 2.325 GB | 32.8% | — |
| Qwen3.5-0.8B | niente (controllo) | 1.747 GB | 1.177 GB | 1.177 GB | 32.6% | — |

### Singoli tensori da checkpoint interamente quantizzati

| Checkpoint | Tensore | Trovato | BF16 | Huffman | **Griglia** | **Risparmio** | Eccezioni |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **gpt-oss-20b** (MXFP4 → BF16) | `layers.0.mlp.experts.down_proj` `[32, 2880, 2880]` | `tile_e2m1`, 32 × 1 | 530.8 MB | 367.1 MB · 11.07 b/w | **163.1 MB · 4.92 b/w** | **69.3%** | 0 |
| **Gemma 4 12B QAT** (int4 → BF16) | `layers.0.self_attn.k_proj` `[2048, 3840]` | `group_int`, 32 | 15.7 MB | 10.4 MB · 10.62 b/w | **4.6 MB · 4.69 b/w** | **71%** | 0.038% |
| **Qwen3-32B** (FP8 → BF16) | `layers.0.self_attn.k_proj` `[1024, 5120]` | `tile_e4m3`, 128 × 128 | 10.5 MB | 7.1 MB · 10.77 b/w | **4.5 MB · 6.79 b/w** | **57%** | 0.239% |
| gpt-oss-20b | `layers.0.self_attn.k_proj` (l'attenzione non è quantizzata) | — | 2.9 MB | Huffman | — | — | — |

Dentro le torri di Gemma 4 E2B: le righe int2 costano **1.9–2.0 b/w** (Huffman: ~10.5), le righe int4 **~3.6**, le righe int8 **~6.35** (Huffman: 10.8); 0–0.08% di eccezioni.

**Leggere i numeri**

- 🧩 **I modelli quantizzati in parte guadagnano qualche punto.** Gemma 4 E2B ha quantizzato solo gli encoder audio e visivo (~1 GB su 10); il modello linguistico è `BF16` ordinario con il solito ~33%. In EdgeDiffusion la maggior parte degli strati è int8, che richiede circa 8 bit.
- 🚀 **I modelli interamente quantizzati guadagnano di più.** Quando ogni matrice viene da un checkpoint int4 / FP4 / FP8 dequantizzato, il risparmio balza da ~33% a **57–71%**: il file si riduce più o meno alla dimensione del modello quantizzato originale, eppure ripristina ancora i byte `BF16` esatti.
- 📦 Il **`BF16` memorizzato come `F32`** era già ~66% più piccolo con il codec a piani (le metà basse a zero non costano nulla). `f32_wide` si attiva solo quando batte nettamente `var_bit` (per esempio, con eccezioni nelle metà basse o una griglia in quelle alte), mentre il semplice BF16 dentro F32 con 0 eccezioni resta `.amaf` v3. Il suo guadagno in VRAM è mostrato più sotto.
- ✅ **Ogni file viene verificato.** Ogni griglia viene decodificata e confrontata prima di essere scritta; un CRC-32 per tensore viene controllato a ogni lettura.

<a id="results-in-vram"></a>

## 🎮 Risultati in VRAM (`amafloat-torch`)

`amafloat.compress(module)` ora accetta anche pesi `F32` e `FP16` e trova da solo le griglie. I pesi `F32` che contengono valori `BF16` / `FP16` vengono decodificati **direttamente in `F32`**, quindi il modello continua a calcolare nella propria precisione e i suoi output restano **identici al bit**. I pesi a griglia stanno in VRAM come codici impacchettati da 2 / 4 / 8 bit più le scale, e un kernel di dequantizzazione ricostruisce il peso esatto subito prima di ogni strato.

### Modelli interi (RTX 3050 Laptop GPU, 4 GB)

| Modello | Pesi | Pesi di partenza → AmaFloat | Picco di VRAM | Tempo di forward | Output |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **CLIP ViT-L/14** | Valori `FP16` in `F32` (219 strati) | 1631 → **881 MiB** (−46%) | 1707 → **955 MiB** | 311.9 → 340.8 ms (+9%) | **identico al bit** |
| **whisper-tiny** | Valori `FP16` in `F32` (69 strati, embedding legato) | 144 → **123 MiB** | 214 → **191 MiB** | 26.8 → 28.6 ms (+7%) | **identico al bit** |
| **Qwen3-0.6B** | `BF16` (197 strati, embedding legato) | 1137 → **957 MiB** | 1396 → **1216 MiB** | 48.9 → 58.5 ms | **identico al bit** |
| taesd (controllo) | vero `F32` | non toccato | 273 = 273 MiB | 47.6 ≈ 47.3 ms | identici |

### Uno strato, tensori reali: decodifica + GEMM contro una normale GEMM `BF16`

| Tensore | Memorizzato come | VRAM (BF16 → Huffman → **griglia**) | Decodifica | 4096 token (GEMM) | 1 token (GEMV) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen3-32B FP8 `k_proj` | `tile_e4m3` | 10.0 → 6.9 → **5.1 MiB** | 0.12 ms | **1.01×** | 2.6× |
| Gemma 12B QAT `k_proj` | `group_int` / 32 | 15.0 → 10.1 → **4.7 MiB** | 0.13 ms | **1.01×** | 2.4× |
| `down_proj` di un esperto di gpt-oss-20b | `tile_e2m1` 32 × 1 | 15.8 → 11.1 → **4.9 MiB** | 0.19 ms | **1.03×** | 2.5× |

Gli output sono identici al bit allo strato `BF16` in ogni riga di entrambe le tabelle.

**Leggere i numeri**

- 🎯 **La diffusione esegue GEMM, e lì la decodifica si nasconde.** Con 4096 token una decodifica costa 0.12–0.19 ms contro una GEMM da 4–5 ms: **1.01–1.03×** lo strato normale (Huffman: 0.98–1.04×), mentre il peso a griglia occupa **3× meno VRAM di `BF16`** e fino a 2.3× meno di Huffman.
- 🧮 **I modelli `F32` hanno il taglio di VRAM più grande.** CLIP-L continua a calcolare in `F32` con il 46% di memoria per i pesi in meno. Per Z-Image-Turbo (24.6 GB di pesi `F32`) significa circa 8.4 GB in VRAM (non ancora eseguito da un capo all'altro).
- 🐢 **Un token alla volta non è ancora l'obiettivo.** Decodificare un peso intero prima di una GEMV a un solo token costa 2.4–2.6×. Per la decodifica degli LLM i codici vanno letti dentro la GEMV stessa (il megakernel del motore lo fa per i pesi Huffman); una GEMV a griglia fusa è il prossimo passo.

<a id="under-the-hood"></a>

## 🔧 Sotto il cofano

### Il codec a griglia (`amafloat-core::rowint`)

Ogni valore viene ricostruito come

```
bf16_rne( value(code) × scale[unit] )         then the exceptions are written over it
```

con una moltiplicazione IEEE `f32` e arrotondamento al pari più vicino, la stessa regola sulla CPU e nel kernel CUDA. `value(code)` è l'intero `code + base` (base = `code_min`, o uno scostamento `i16` per unità nei gruppi GPTQ asimmetrici), oppure una voce di un dizionario in virgola mobile (FP8 E4M3: 256 combinazioni; FP4 E2M1: 16).

- **Le unità sono riquadri della matrice.** Riga (`1 × cols`), colonna (`rows × 1`), gruppo (`1 × g`, g = 32 / 64 / 128, con un ultimo gruppo più corto quando g non divide la riga) e riquadro (`h × w`: blocchi FP8 da 128 × 128, gruppi MXFP4 da 32 × 1). I tensori 3D vengono provati sia come `[d0, d1·d2]` (conv) sia come `[d0·d1, d2]` (esperti impilati).
- **Adattare la scala.** Ogni valore con il suo codice ammette un intervallo di scale (il suo intervallo di arrotondamento BF16 diviso per il codice); la scala viene posta dove si sovrappone la maggior parte degli intervalli. I valori isolati diventano così eccezioni invece di trascinare l'adattamento. Gli adattamenti sono ordinati in base al costo in bit (una griglia più fine non sbaglia mai di più, quindi ordinare per errori sceglierebbe `s/2` e raddoppierebbe i codici).
- **Rifiuto a basso costo.** Ogni layout / dizionario viene provato prima su 16 unità campionate (con un rapido conteggio dei valori distinti). I pesi ordinari falliscono lì, quindi un modello intero in cui non c'è nulla da trovare costa pochi secondi (LFM3-1.7B: 2 s).
- **`-0.0`.** Riceve un simbolo proprio per i codici interi (i tensori quantizzati in modo simulato ne sono pieni); i dizionari in virgola mobile lo contengono già.
- **Eccezioni.** Al massimo l'1% di un tensore (indice `u32` + bit originali); 0–0.24% nei checkpoint qui sopra.
- **Due metriche.** Su disco i codici hanno codifica entropica (`Metric::Coded`); in VRAM sono impacchettati a 2 / 4 / 8 bit fissi (`Metric::Packed`), il che può far scegliere un layout diverso (esperti di gpt-oss: `col_int` su disco costerebbe codici da 8 bit in VRAM, `tile_e2m1` ne costa 4).

### `.amaf` v4

Nuovi payload `row_int` / `col_int` / `group_int` / `tile_int`, `row_e4m3` / `tile_e4m3`, `group_e2m1` / `tile_e2m1` e `f32_wide` (un tensore `F32` le cui metà alte sono un payload `BF16` interno, più le eccezioni delle metà basse). Un file viene scritto come v4 solo quando ne usa uno; altrimenti resta v3, leggibile dalle build più vecchie. (v5 e v6 aggiungono i delta rispetto a un modello base e le tabelle per gruppo per i pesi quantizzati impacchettati.)

### `amafloat-torch`

| Peso di origine | In VRAM | Decodificato in |
| :--- | :--- | :--- |
| `BF16` | Blocco Huffman, o codici di griglia quando il peso è una griglia | `BF16` (o `FP16` con `set_dtype`) |
| `FP16` | Blocco Huffman dei valori a 16 bit | `FP16` |
| `F32` che contiene valori `BF16` (≤ 1% di eccezioni) | Blocco Huffman delle metà alte + eccezioni | `F32` (esatto) |
| `F32` che contiene valori `FP16` (≤ 1% di eccezioni) | Blocco Huffman dei valori `FP16` + eccezioni | `F32` (esatto) |
| vero `F32` | non toccato | — |

I pesi legati (embedding + testa LM) sono una sola voce per tutti i loro moduli. Le aree temporanee sono dimensionate sul modello, e i pesi più grandi restano decodificati quando trasmetterli costerebbe più VRAM di quanta ne risparmi (`pin_large=True`).

<a id="limitations"></a>

## ⚠️ Limitazioni

- **I checkpoint interamente quantizzati sono stati misurati su singoli tensori**, non su file interi (gpt-oss-20b, Gemma 4 12B QAT, Qwen3-32B FP8). Z-Image-Turbo è stato controllato sullo shard 3 di 3.
- **Ancora nessun benchmark GPU di modelli interi** per i casi grandi (Z-Image-Turbo `F32`, gpt-oss-20b): le versioni di partenza non stanno in una GPU da 4 GB.
- **Il motore LLM non usa ancora le griglie in VRAM.** `amafloat-run` decodifica esattamente i file `.amaf` v4, ma i tensori a griglia vengono espansi in `BF16` / Huffman al caricamento; è prevista una GEMV a griglia fusa.
- **Le griglie di `amafloat-torch` richiedono pesi contigui per righe**; gli altri layout ripiegano su Huffman.
- I pesi FP8 dequantizzati con una regola di scala non `f32`, o FP4 con scale di gruppo `E4M3` (NVFP4) non esatte in `f32`, possono mostrare più eccezioni o non essere rilevati.

<a id="reproduce"></a>

## 🔁 Riprodurre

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

Misurato su una NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, `sm_86`), CUDA 13, PyTorch 2.14. I tempi degli strati sono medie su 50 esecuzioni dopo il riscaldamento; la prima configurazione misurata in un processo può risultare lenta di qualche punto percentuale (clock freddi), perciò le esecuzioni sono state ripetute in entrambi gli ordini.

---

⬅️ [GPU più vecchie](older-gpus.md) · [🌐 Tutte le lingue](../README.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) ➡️
