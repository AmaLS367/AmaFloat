🌐 [English](../../../docs/diffusion.md) · [Русский](../ru/diffusion.md) · [简体中文](../zh-CN/diffusion.md) · [日本語](../ja/diffusion.md) · [한국어](../ko/diffusion.md) · [Español](../es/diffusion.md) · [Português (Brasil)](../pt-BR/diffusion.md) · [Français](../fr/diffusion.md) · [Deutsch](../de/diffusion.md) · **Italiano** · [Türkçe](../tr/diffusion.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · **Diffusione** · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../diffusion.md), fa fede l'originale.

---

# 🎨 Modelli di diffusione: diffusers e ComfyUI

AmaFloat tiene i pesi di un modello di diffusione per immagini o video **codificati con Huffman in VRAM, a circa 2/3 della loro dimensione BF16**, e decodifica ogni gruppo di strati subito prima che venga eseguito. La decodifica è esatta, quindi i latenti e le immagini generati sono **identici a BF16, bit per bit**. Funziona con qualsiasi modello PyTorch: DiT, UNet e modelli video non richiedono codice specifico per architettura.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/diffusion-benchmarks-dark.svg">
  <img src="../../assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: pesi del denoiser in VRAM e picco di VRAM durante la generazione, BF16 contro AmaFloat, per SANA 600M in diffusers e Wan2.1 1.3B in ComfyUI" width="900">
</picture>

**Parte 1 · Usarlo:** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [Budget di VRAM](#vram-budget) · [LoRA](#lora)

**Parte 2 · Risultati:** [SANA 600M](#sana-600m) · [Wan2.1 1.3B in ComfyUI](#wan21-13b-in-comfyui) · [Velocità e budget di VRAM](#speed-vs-vram-budget)

**Parte 3 · Sotto il cofano:** [Come funziona](#how-it-works) · [Integrazione in ComfyUI](#comfyui-integration) · [Dove va il tempo](#where-the-time-goes) · [Limitazioni](#limitations) · [Riprodurre](#reproduce)

> [!TIP]
> **In una riga:** `amafloat.compress(pipe.transformer)` in diffusers, o un nodo **AmaFloat Compress Model** dopo *Load Diffusion Model* in ComfyUI. Stesse immagini, **da −280 a −896 MiB di VRAM** su una scheda da 4 GB, e un budget di VRAM che ricompra la velocità di BF16 quando c'è memoria libera.

---

# 🚀 Parte 1 · Usarlo

<a id="diffusers"></a>

## 🧨 diffusers

Wheel precompilate per Windows e Linux x86-64 (glibc 2.28+), driver NVIDIA 550 o più recente, niente da compilare. PyTorch deve essere una build CUDA, o ROCm per le GPU AMD (sperimentale, provato su una RX 7900 XTX e, [da un utente](community-benchmarks.md#comfyui-results), su una RX 9070 XT, vedi [#45](https://github.com/AmaLS367/AmaFloat/issues/45)):

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>Compilare dai sorgenti</b></summary>

Il pacchetto si trova in [`crates/amafloat-torch`](../../../crates/amafloat-torch) e si compila con maturin (richiede Rust e `nvcc`, CUDA 12 o 13):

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

Salva una volta, poi carica senza mai costruire i pesi BF16:

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| Chiamata | Che cosa fa |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | Comprime il `weight` di ogni sottomodulo con almeno `min_numel` valori (`Linear`, `Conv1d/2d/3d`, `Embedding`, ...): pesi BF16, FP16 e F32 che contengono valori BF16/FP16 (≤1% di eccezioni, decodificati direttamente in F32). I pesi legati condividono una voce, `grid` impacchetta i pesi prequantizzati (codici `int`/`FP8`/`FP4` + scale, vedi [hidden-quantization.md](hidden-quantization.md)), e `pin_large` tiene decodificati i pesi più grandi quando trasmetterli costerebbe più VRAM di quanta ne risparmi. |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | Tiene decodificati alcuni strati entro un budget di VRAM, vedi [sotto](#vram-budget). |
| `save(module, path)` / `load(module, path)` | Un solo file `.safetensors` con i pesi compressi e tutto il resto. |
| `cm.offload()` / `cm.onload()` | Sposta i pesi compressi nella RAM host e viceversa; `offload()` libera tutta la loro VRAM. I pesi caricati da un file con `offloaded=True` tornano alla mappatura del file, che il sistema operativo può recuperare. |
| `cm.set_dtype(torch.float16)` | Decodifica direttamente in FP16, esattamente come arrotonderebbe `weight.to(torch.float16)`, per le pipeline che calcolano in FP16. Accetta anche una funzione del modulo, per un dtype per strato. |

`cm` è il `CompressedModel` restituito da `compress` / `load` (anche `module._amafloat`). Solo inferenza: esegui sotto `torch.no_grad()`.

<a id="comfyui"></a>

## 🧩 ComfyUI

Nodi in [`comfyui/`](../../../comfyui), categoria **AmaFloat**. La **[guida illustrata](comfyui.md)** copre installazione, workflow, impostazioni e LoRA.

<img src="../../assets/comfyui/compress.webp" alt="Un workflow ComfyUI con il nodo AmaFloat Compress Model tra Load Checkpoint e KSampler" width="900">

| Nodo | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. Mettilo subito dopo *Load Diffusion Model* (checkpoint BF16, `weight_dtype` su default). Codifica sulla CPU in pochi secondi. |
| 💾 **AmaFloat Save Compressed Model** | Scrive `models/diffusion_models/<name>.amaf.safetensors`. |
| 📂 **AmaFloat Load Compressed Model** | Carica quel file: i pesi BF16 non esistono mai, né in RAM né in VRAM. |
| 🎨 **AmaFloat LoRA** | Applica una LoRA che resta anch'essa compressa. Concatenane più di una per combinarle, vedi [LoRA](#lora). |

Installa con un comando nella cartella di ComfyUI (driver NVIDIA 550+, niente da compilare):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows portable, aggiornamenti e risoluzione dei problemi: [comfyui/README.md](comfyui.md#-install).

I pesi compressi seguono la gestione dei modelli di ComfyUI: vanno sulla GPU quando ComfyUI carica il modello e tornano nella RAM host quando lo scarica, ad es. per fare spazio al text encoder o al VAE.

<a id="vram-budget"></a>

## 🎚️ Budget di VRAM

La compressione fa entrare un modello; la VRAM libera ricompra la velocità. Gli strati entro il budget vengono decodificati una volta e restano decodificati (*residenti*), quindi non costano alcun lavoro di decodifica:

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

In ComfyUI la stessa manopola è l'input `budget_mb` dei nodi: `0` = interamente compresso, `-1` = ciò che è libero dopo il primo passo di campionamento, meno `reserve_mb`.

- 🎯 Prima passano gli strati con meno calcolo per byte di peso (misurato nella prima passata in avanti, ad es. le K/V della cross-attention sul prompt): la loro decodifica è la più difficile da nascondere.
- 🔁 Il budget si può cambiare in qualsiasi momento, gli output restano identici al bit.
- ⚡ Con l'intero budget il modello va alla velocità di BF16 con la memoria di BF16. Sulla scheda da 4 GB, la pipeline completa di SANA con `set_budget()` rende residenti tutti i 285 strati: 7.28 s per immagine contro 7.24 s di BF16, entro la variazione tra un'esecuzione e l'altra.

<a id="lora"></a>

## 🎨 LoRA

Carica quante LoRA vuoi su un solo modello compresso e scegli quelle attive per ogni immagine:

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **Anche le LoRA sono compresse**, senza perdita. Una inattiva aspetta in RAM e non occupa VRAM. Una attiva è in VRAM, ancora compressa, e viene decodificata insieme ai suoi strati. `keep="vram"` ne tiene una inattiva sulla GPU.
- ➕ **Una LoRA semplice gira accanto al suo strato** (`Wx + s·B(Ax)`): i pesi di base non vengono toccati.
- 🔀 **DoRA, LoHa, LoKr e differenze di pesi** vengono fuse in ogni peso dopo la sua decodifica.
- 🔑 `pipeline=` lascia che diffusers traduca i nomi delle chiavi di altri programmi di addestramento. PEFT non serve. Le chiavi che non corrispondono a nulla vengono segnalate, non saltate in silenzio.
- ✂️ `dtype=torch.bfloat16` arrotonda prima una LoRA FP16 o F32. Comporta una perdita, ma occupa meno memoria.

| Sei LoRA pubbliche | Formato | Dimensione compressa |
| :--- | :--- | ---: |
| Z-Image (due stili), FLUX.1 realism | BF16 | 71 % |
| Distillazione Wan2.1 14B, rango 4 | BF16 | 78 % |
| LCM SD 1.5, SDXL cereal box | FP16 | 86-87 % |

Misurato sui primi 40 MB di ogni file (FLUX.1: tutto il file).

SANA 600M, 1024 px, RTX 3050, una LoRA di rango 32 su tutte le 224 proiezioni di attenzione (31.5 MiB nel file, 22.8 MiB in RAM):

| LoRA attive | Passo | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- La prima LoRA costa più di tutte: quelle attive vengono sommate in una sola passata sull'output dello strato.
- Cambiare l'insieme attivo richiede circa 20 ms, cambiare solo le intensità non ricostruisce nulla.
- Un solo insieme di LoRA vale per tutto il batch.

Per scrivere in modo definitivo una LoRA, una DoRA o altre modifiche in un file `.amaf`, vedi le [modifiche](../../modifications.md).

---

# 📊 Parte 2 · Risultati

Tutto su una **RTX 3050 Laptop GPU** (4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0.

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers), diffusers 0.43.0, 1024×1024, 20 passi, CFG, seed 42.

📦 **Pronto da scaricare:** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat), 0.81 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latenti finali | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **identici** (differenza assoluta max 0.0) |
| PNG decodificato | | | ✅ **identico al byte** |
| Pesi del transformer in VRAM (285 strati) | 1124 MiB | **835 MiB** | 68.6 % compressi + 63 MiB di area temporanea |
| Allocato dopo il caricamento (transformer + VAE) | 1735 MiB | **1453 MiB** | −282 MiB |
| Picco durante la rimozione del rumore | 1815 MiB | **1535 MiB** | −280 MiB |
| Picco con la decodifica del VAE, senza riquadri | 3416 MiB | **3136 MiB** | −280 MiB |
| Tempo di rimozione del rumore per immagine | 7.19 s | 7.50 s | +4.3 % |
| Caricamento (`from_pretrained` + compressione + `.to`) | 0.75 s | 1.41 s | +0.66 s, codifica su CPU |

Solo il passo del transformer (batch CFG 2), ms, media di 3 giri alternati:

| Risoluzione | BF16 | AmaFloat | rispetto a BF16 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**Leggere i numeri**

- ✅ **Stessa immagine.** Il decodificatore ricostruisce esattamente ogni peso, quindi l'intera pipeline è la pipeline BF16: stessi latenti, stessi byte del PNG.
- 💾 **−280 MiB su un denoiser da 1.1 GB.** Gli strati compressi occupano il 68.6 % della loro dimensione BF16.
- 📈 **Più grande è l'immagine, meno costa la decodifica.** Decodificare tutto il transformer costa circa 13 ms per passo a qualsiasi risoluzione, mentre il calcolo cresce con il numero di pixel: +11.6 % a 512², +0.7 % a 2048². I modelli video, con migliaia di token per passo, stanno dalla parte economica.

<a id="wan21-13b-in-comfyui"></a>

## 🎬 Wan2.1 1.3B in ComfyUI

ComfyUI 0.48.0 con la sua VRAM dinamica predefinita, [`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), da testo a video, 480×320, 17 fotogrammi, 10 passi, CFG 5, euler.

📦 **Pronto da scaricare:** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latenti | `361fad6c…` | `361fad6c…` | ✅ **identici** |
| Pesi del denoiser in VRAM (307 strati) | 2704 MiB | **1922 MiB** | 68.8 % compressi + area temporanea |
| **Picco di VRAM durante il campionamento** (`nvidia-smi`) | 3370 MiB | **2474 MiB** | **−896 MiB** |
| Passo del transformer, ms (media di 12) | 1829.6 | 1873.2 | +2.4 % |
| … con `budget_mb = 768` | | 1847.6 | +1.0 % |

Identici al bit anche: *Save* → *Load Compressed Model*, `budget_mb = -1` e il model patcher storico (`--disable-dynamic-vram --bf16-unet`, latenti `4755b2fb…` in entrambi).

**Leggere i numeri**

- 💾 **Quasi 900 MiB liberati su una scheda da 4 GB**, un quarto del totale: spazio per una clip più lunga, una risoluzione più alta o il VAE accanto al modello.
- ⚖️ **+2.4 % per passo** quando è interamente compresso, +1.0 % con 768 MiB di budget.
- 🏎️ **Più veloce di BF16 quando BF16 non ci sta.** Con il patcher storico il modello BF16 non sta accanto alle sue attivazioni, quindi ComfyUI ne tiene una parte nella RAM host: lì AmaFloat va a **1.77 s per passo contro 1.91 s** e ha un picco più basso di 508 MiB (2474 contro 2982 MiB).
- 🧠 **ComfyUI calcola questo modello in FP16** su GPU come questa. AmaFloat decodifica direttamente in FP16, arrotondando esattamente come la conversione propria di ComfyUI, quindi non c'è una conversione in più per passo e il risultato resta identico al bit.

<a id="speed-vs-vram-budget"></a>

## 🎚️ Velocità e budget di VRAM

SANA 600M, passo del transformer, ms, media di 3 giri alternati. *Pesi* = VRAM degli strati compressi: compressi + residenti + area temporanea. Qui il riferimento BF16 ha `requires_grad` disattivato (stesso percorso di matmul di AmaFloat), quindi le differenze sono un po' più grandi che nella tabella qui sopra.

| Budget | Strati residenti (512² / 1024²) | Pesi | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0 (interamente compresso) | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| tutto | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

Il tempo per passo cala in modo quasi lineare con i byte tenuti residenti: su una GPU limitata dalla memoria la decodifica si paga come traffico di memoria, comunque la si pianifichi. Scegli il punto della linea adatto alla tua scheda.

---

# 🔧 Parte 3 · Sotto il cofano

<a id="how-it-works"></a>

## ⚙️ Come funziona

1. **Codificare una volta, sulla CPU.** Ogni grande peso BF16 viene riempito fino a righe di 256 valori e memorizzato nello stesso layout del percorso GEMV di AmaFloat: il byte alto (segno e i 7 bit alti dell'esponente) è codificato con Huffman per tensore, il byte basso resta non compresso. I pesi piccoli (< 65536 valori) restano BF16.
2. **Decodificare per gruppo di strati.** Gli strati consecutivi sono raggruppati in *unità* fino a 16 M di valori. Un forward pre-hook decodifica un'unità in una di due aree temporanee con un solo lancio di kernel ([`kernels/flat.cu`](../../../crates/amafloat-torch/kernels/flat.cu)): un thread per flusso Huffman, e un warp scrive 512 byte contigui per gruppo di righe. Scrive BF16 a **~93 GB/s** sulla RTX 3050, più in fretta di un semplice `copy_` dello stesso tensore.
3. **Prefetch su un flusso laterale.** Mentre l'unità *i* calcola da un'area, l'unità *i + 1* viene decodificata nell'altra. L'ordine delle unità si apprende nella prima passata in avanti. I blocchi di decodifica da 64 thread stanno accanto ai blocchi GEMM di cuBLAS sullo stesso SM.
4. **Stesso layout dell'originale.** Le viste decodificate mantengono gli stride originali (cuBLAS e cuDNN scelgono i kernel in base allo stride), quindi ogni GEMM e convoluzione gira esattamente come sul modello BF16.

<a id="comfyui-integration"></a>

## 🧩 Integrazione in ComfyUI

- 🔌 **Fuori dal caricatore di pesi di ComfyUI.** Gli strati compressi diventano semplici moduli `torch.nn` il cui forward converte peso e bias nel dtype dell'input, come fa `comfy.ops`. Il caricatore a VRAM dinamica di ComfyUI non ne prepara né converte quindi i pesi; i bias e tutti gli altri parametri restano sotto il suo controllo.
- 🎯 **Decodificati nel dtype di ComfyUI.** Ogni strato viene decodificato direttamente nel dtype in cui ComfyUI lo convertirebbe (`weight_comfy_model_dtype`): FP16 per la maggior parte degli strati quando ComfyUI calcola in FP16, BF16 per gli altri. L'output FP16 del kernel arrotonda al pari più vicino, confrontato con `weight.to(torch.float16)` su tutti i 65 280 valori BF16 diversi da NaN.
- 🔄 **Si carica e si scarica con il modello.** Le callback `ON_LOAD` / `ON_DETACH` del `ModelPatcher` spostano i pesi compressi sulla GPU e viceversa. Lo scaricamento libera tutta la loro VRAM (2.2 GB → 17 MB su Wan2.1 1.3B).
- 📏 **Budget automatico misurato.** `budget_mb = -1` viene calcolato dopo il primo passo di campionamento: VRAM libera, meno la memoria di lavoro misurata durante quel passo, meno `reserve_mb`.

<a id="where-the-time-goes"></a>

## ⏱️ Dove va il tempo

Un denoiser è limitato dal calcolo (migliaia di token per peso), quindi i pesi compressi non possono rendere più veloci le sue GEMM. BF16 legge ogni peso una volta per passo; AmaFloat legge anche la copia compressa e scrive quella decodificata, circa 1.7× i byte dei pesi. Il flusso laterale ne nasconde una parte, non tutto:

- Su Wan2.1 1.3B i kernel di decodifica prendono 31 ms di un passo da 1.9 s; le GEMM durano ~3 % in più mentre condividono la banda di memoria con il decodificatore, e il flusso di calcolo aspetta le decodifiche ~30 ms per passo.
- Su SANA la decodifica dell'intero transformer richiede 13.2 ms per passo, ed è per questo che la sua quota cala con la risoluzione.

Che cosa è stato provato sulla 3050:

| Variante | Passo a 1024² rispetto a BF16 |
| :--- | ---: |
| Decodifica sul flusso di calcolo, blocchi da 256 thread | +2.6 % |
| Prefetch su flusso laterale, blocchi da 256 thread | da +1.9 a +2.3 % |
| **Prefetch su flusso laterale, blocchi da 64 thread (predefinito)** | **da +1.6 a +2.5 %** |
| Decodifica su flusso laterale limitata a 1 / 2 / 4 blocchi per SM | +8.4 / +5.1 / +3.4 % |

- Limitare la decodifica in background a pochi blocchi per SM la fa finire troppo tardi: il flusso di calcolo la aspetta.
- Una priorità più alta del flusso laterale non ha fatto differenza.
- I parametri di diffusers hanno `requires_grad=True`, quindi con BF16 `torch.matmul` riduce gli input 3-D con una copia in più; le viste decodificate di AmaFloat non richiedono grad e la evitano (~4 ms per passo su SANA). Le tabelle di diffusers qui sopra includono questo effetto.

<a id="limitations"></a>

## ⚠️ Limitazioni

- 🔤 **Formati dei pesi.** I pesi `BF16` e `FP16` nativi vengono sempre compressi; i pesi `F32` che contengono valori `BF16` o `FP16` (≤1% di eccezioni) vengono decodificati direttamente in `F32`, mentre i veri pesi `F32` non vengono toccati. In ComfyUI vengono compressi anche gli strati `int8_tensorwise`; gli altri file quantizzati no. Le griglie prequantizzate richiedono tensori contigui per righe.
- 🧩 **Il patcher storico di ComfyUI** (`--disable-dynamic-vram`) converte i checkpoint BF16 in FP16 al caricamento sulle GPU in cui calcola in FP16: in quel caso avvialo con `--bf16-unet`. La modalità predefinita a VRAM dinamica non richiede nulla.
- 🩹 **I caricatori LoRA propri di ComfyUI:** applicali dopo il nodo di compressione o quello che carica il modello compresso. Il calcolatore di patch di ComfyUI lavora sui singoli pesi decodificati, comprese le porzioni di QKV fuse. Il caricatore bypass sperimentale supporta gli adattatori che agiscono su matrici di pesi intere. Le patch che cambiano la forma e quelle sui pesi legati richiedono supporto aggiuntivo; salvando un checkpoint compresso si memorizzano i pesi di base.
- 🐍 **Niente `torch.compile` / grafi CUDA**: la pianificazione della decodifica gira negli hook forward di Python.
- 🧪 **Solo inferenza** (`torch.no_grad()`).

Prossimamente: FLUX.1, Wan2.1 14B e SD3.5 su GPU più grandi, Wan2.1 1.3B con il suo vero text encoder.

### API di caricamento e adattamento

Le integrazioni personalizzate usano `amafloat.integration` invece di importare `_model` o le costanti di codifica del checkpoint. `cm.weights()` restituisce descrizioni `WeightInfo` immutabili: nomi, moduli, forme, dtype originale e di uscita e pesi condivisi. `CompressedCheckpoint(path).empty_state()` fornisce tensori meta per il riconoscimento del modello; `.state()` legge i tensori ordinari mentre `amafloat.load` possiede i pesi compressi.

Avvolgi un callback dei pesi decodificati con `weight_transform` per ricevere `WeightInfo` invece delle voci dello scheduler. `LoraFactor`, `LoraBranch` e `add_lora_branches` supportano fattori decodificati insieme al loro strato tramite `cm.set_factors`. Usa `cm.profile_budget(callback)` per misurare una passata e poi applicare il suo budget di memoria, `cm.baking` per ispezionare la ricompressione e `cm.reset_weight(name)` per ripristinare un segnaposto scaricato dopo un loader di modelli. Tieni nell'integrazione gli hook e lo stato dei cloni specifici. Sia i nodi ComfyUI sia il loro wheel AmaFloat devono includere questa API; installare solo i nodi non aggiorna un wheel vecchio.

Per un misuratore di memoria che acquisisce un riferimento prima della passata, usa `cm.profile_budget(budget_factory=make_meter)`: AmaFloat libera i pesi residenti prima di chiamare `make_meter`, poi valuta il callback di budget restituito dopo la passata.

<a id="reproduce"></a>

## 🔁 Riprodurre

SANA, pipeline completa ([`scripts/diffusion_bench.py`](../../../scripts/diffusion_bench.py)):

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

Metodologia:

- Gli embedding del prompt vengono calcolati una sola volta, quindi sulla GPU ci sono solo il denoiser e il VAE: il text encoder di SANA, Gemma 2 da 2.6B, non sta accanto a loro in 4 GB. Nelle esecuzioni di Wan il condizionamento è casuale (l'encoder UMT5-XXL da 11 GB non stava sul disco della macchina di prova), il che non cambia il costo di un passo di rimozione del rumore.
- La GPU viene raffreddata a ≤ 55 °C prima di ogni esecuzione, e le esecuzioni BF16 e AmaFloat sono alternate. La GPU del portatile perde ~5 % in 12 passi man mano che si scalda, quindi i tempi per passo di Wan vengono da 12 passi consecutivi a partire da una GPU raffreddata, nella stessa sequenza per entrambi.
- Il checkpoint di SANA è la variante fp16 caricata come BF16: il riferimento è la pipeline BF16.

LoRAs ([`scripts/bench_lora.py`](../../../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```

---

⬅️ [Server](serving.md) · [🌐 Tutte le lingue](../README.md) · [ComfyUI](comfyui.md) ➡️
