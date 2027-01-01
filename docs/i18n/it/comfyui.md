🌐 [English](../../../comfyui/README.md) · [Русский](../ru/comfyui.md) · [简体中文](../zh-CN/comfyui.md) · [日本語](../ja/comfyui.md) · [한국어](../ko/comfyui.md) · [Español](../es/comfyui.md) · [Português (Brasil)](../pt-BR/comfyui.md) · [Français](../fr/comfyui.md) · [Deutsch](../de/comfyui.md) · **Italiano** · [Türkçe](../tr/comfyui.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · **ComfyUI** · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../../comfyui/README.md), fa fede l'originale.

---

# 🧩 Nodi AmaFloat per ComfyUI

**Le stesse immagini con meno VRAM.** AmaFloat tiene compressi sulla GPU i grandi strati di un modello di diffusione e decodifica ciascuno subito prima che venga eseguito. La compressione è senza perdita: nulla viene quantizzato, e il risultato coincide con il modello originale **pixel per pixel**.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="Un workflow ComfyUI con il nodo AmaFloat Compress Model tra Load Checkpoint e KSampler, e l'immagine generata di una volpe" width="900">

**Inizio:** [Installare](#-install) · [Primo workflow](#-first-workflow) · [Salvare e ricaricare](#-save-once-load-compressed)

**Regolare:** [Quanto risparmi](#-what-you-save) · [Impostazioni](#-settings) · [LoRA](#-lora) · [Limitazioni](#-limitations) · [Risoluzione dei problemi](#-troubleshooting)

> [!TIP]
> **In una riga:** metti **AmaFloat Compress Model** tra il caricatore del modello e il campionatore. I modelli in **BF16** guadagnano di più, circa un terzo dei loro pesi.

<a id="-install"></a>

## 📦 Installare

Un comando, eseguito **nella cartella di ComfyUI**. Niente Rust, niente toolkit CUDA, niente da compilare.

**Linux** (e Windows con un'installazione manuale, dentro il suo ambiente attivato: `python -` invece di `python3 -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows portable**, nella cartella con `run_nvidia_gpu.bat`:

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

Riavvia ComfyUI: i nodi sono nella categoria **AmaFloat**. Esegui di nuovo lo stesso comando per aggiornare.

L'installer trova ComfyUI e il suo Python (`.venv`, `venv`, `python_embeded` o l'ambiente attivo), aggiunge la wheel precompilata `amafloat-torch`, copia i nodi in `custom_nodes/ComfyUI-AmaFloat` e controlla sulla tua GPU che gli output siano identici al bit. Non tocca il PyTorch di ComfyUI.

> [!IMPORTANT]
> Richiede una GPU NVIDIA con driver 550 o più recente, su Windows o Linux x86-64 (glibc 2.28+). GTX 10xx: con una build di PyTorch che supporta ancora Pascal (CUDA 12.6); non ancora provato su una di esse.
> GPU AMD: sperimentale, con PyTorch per ROCm e `amafloat-torch` 0.4.0 o successivo. Il decodificatore viene compilato per la tua scheda al primo uso. Provato su una RX 7900 XTX (identico bit per bit) e, [da un utente](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results), su una RX 9070 XT (immagine identica); segnala altre schede in [#45](https://github.com/AmaLS367/AmaFloat/issues/45).
>

<details>
<summary><b>Se qualcosa va storto</b></summary>

| Messaggio | Soluzione |
| :--- | :--- |
| *ComfyUI not found* | Aggiungi `--comfyui /path/to/ComfyUI` dopo il `-` finale. |
| *no Python with PyTorch found* | Attiva prima l'ambiente di ComfyUI, o aggiungi `--python /path/to/python`. |
| *the package install failed* su Windows | Chiudi ComfyUI ed esegui di nuovo il comando. |
| *the GPU check failed* | Aggiorna il driver NVIDIA. |
| `IMPORT FAILED` nel log di ComfyUI | La riga di log subito sopra contiene il comando esatto da eseguire. |

</details>

<details>
<summary><b>Compilare dai sorgenti</b></summary>

Richiede Rust e `nvcc` (CUDA 12 o 13):

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

Per installazioni o benchmark riproducibili, usa un checkout completo al tag o commit scelto e una wheel verificata e scelta esplicitamente dagli stessi sorgenti (o da una release corrispondente). Annota separatamente il commit del checkout e la versione e lo SHA-256 della wheel. Esegui l'installer del checkout con percorsi espliciti, per esempio:

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

L'installer copia allora i file dei nodi che ha accanto, invece di scaricarli da GitHub. Fissare solo l'URL dell'installer in pipe non fissa i nodi: con `--wheel` il ripiego di rete li scarica da master, altrimenti quelli fatti per il wheel rilasciato. Senza `--wheel`, i requisiti indicano una versione minima del pacchetto e non una wheel esatta. Controlla la versione del pacchetto installato e i file dei nodi prima di confrontare i risultati dei benchmark.

<a id="-first-workflow"></a>

## 🚀 Primo workflow

**1. Trova il nodo.** Fai doppio clic su un punto vuoto dell'area di lavoro e scrivi `AmaFloat`.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="La ricerca dei nodi di ComfyUI con i tre nodi AmaFloat" width="800">

**2. Collegalo.** Prendi l'uscita `MODEL` di *Load Checkpoint* o *Load Diffusion Model* (con `weight_dtype` su `default`), falla passare per **AmaFloat Compress Model** e poi al campionatore. CLIP e VAE restano collegati com'erano, come nell'immagine in alto.

**3. Premi Run.** La prima esecuzione codifica i pesi sulla CPU, pochi secondi per GB. La console di ComfyUI mostra poi quanto ha risparmiato:

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**È davvero la stessa immagine?** Stesso seed e stesse impostazioni, Stable Diffusion 1.5, con e senza AmaFloat:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="L'immagine originale, l'immagine AmaFloat e la loro differenza, che è nera: zero in ogni pixel" width="900">

<a id="-save-once-load-compressed"></a>

## 💾 Salva una volta, carica compresso

Salta la codifica la volta dopo e tieni un file più piccolo su disco. Esegui questo una sola volta:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint, AmaFloat Compress Model e AmaFloat Save Compressed Model in fila" width="900">

Scrive `models/diffusion_models/<filename>.amaf.safetensors`. Da lì in poi usa **AmaFloat Load Compressed Model** al posto del caricatore originale. I pesi a dimensione piena non vengono mai spacchettati per intero, né in RAM né in VRAM.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="Un workflow con AmaFloat Load Compressed Model che alimenta il KSampler, mentre CLIP e VAE vengono da Load Checkpoint" width="900">

> [!NOTE]
> Il file contiene solo il modello di diffusione. CLIP e VAE vengono ancora dai loro caricatori, o dal checkpoint originale come sopra. Se un nuovo file non compare nell'elenco, premi `R` per aggiornare i nodi.

<details>
<summary><b>Comprimere senza ComfyUI o una GPU</b></summary>

La [riga di comando `amafloat`](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md) crea file `.amaf` che lo stesso caricatore legge:

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

Il caricatore ricodifica un file del genere per la GPU, quindi il caricamento è più lungo che con un `.amaf.safetensors`. Il checkpoint deve usare la disposizione delle chiavi di ComfyUI, non quella di diffusers.

</details>

**Anche gli encoder di testo** hanno un loader: **AmaFloat Load Compressed CLIP** (richiede `amafloat-torch` 0.4.1) legge un file `.amaf.safetensors` da `models/text_encoders`. Finora è stato provato con l'encoder di MiniMax H3.

> [!TIP]
> **Video con audio su un portatile da 4 GB:** MiniMax H3 con il suo encoder di testo da 32B, come [workflow pronto](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3).

> [!TIP]
> **Prova un file già pronto:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB invece di 2.84 GB. Mettilo in `models/diffusion_models/`.

<a id="-what-you-save"></a>

## 📊 Quanto risparmi

Dipende dal formato del checkpoint, non dal tipo di modello:

| Pesi nel file | Risparmio tipico | |
| :--- | ---: | :--- |
| **BF16** | **circa il 31 %** | ✅ Il caso migliore: Wan2.1, MOSS Image e la maggior parte dei modelli recenti pubblicati in BF16 |
| **FP16** | circa il 12 % | 🟡 Un piccolo guadagno: Stable Diffusion 1.5 e altri checkpoint più vecchi |
| **F32** che contiene valori BF16 o FP16 | da circa il 45 % | ✅ Rilevato automaticamente |
| **int8** nel formato `int8_tensorwise` di ComfyUI | circa l'11 % | 🟡 Compresso oltre alla quantizzazione (`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | nessuno | ❌ Già quantizzato, non supportato |

Misurato su una RTX 3050 Laptop GPU con 4 GB:

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| Pesi del modello in VRAM | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| Picco di VRAM | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| Tempo | +2.4 % per passo | 6.0 → 6.9 s per image |
| Output | ✅ latenti identici | ✅ pixel identici, 6 seed su 6 |

<sub>¹ Senza i buffer di decodifica, che il valore di Wan2.1 include. Wan2.1: 480×320, 17 fotogrammi. SD 1.5: 512×512, 20 passi, esecuzioni successive con il modello già caricato.</sub>

**Leggere i numeri**

- 💾 **È con BF16 che conviene:** quasi 900 MiB in meno su una scheda da 4 GB, spazio per una clip più lunga o una risoluzione più alta.
- 🟡 **In FP16 c'è meno da spremere.** I suoi valori usano più dei loro bit, quindi un codificatore senza perdita trova meno da togliere. Con SD 1.5 liberi circa 220 MiB e aspetti circa un secondo in più per immagine. Se il modello ci sta già, non ti serve AmaFloat.
- ⏱️ **I passi piccoli e veloci mostrano la decodifica più** di quelli grandi: il lavoro per passo è lo stesso, e c'è meno calcolo dietro cui nasconderlo.

Altri benchmark e come funziona: [guida alla diffusione](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

<a id="-settings"></a>

## 🎛️ Impostazioni

| Impostazione | Predefinito | Che cosa fa |
| :--- | :--- | :--- |
| `budget_mb` | `0` | VRAM aggiuntiva, in MiB, per gli strati che restano decodificati. Non costano tempo di decodifica. |
| `reserve_mb` | `1024` | Con `budget_mb = -1`: quanta VRAM lasciare libera per il VAE e altro lavoro. |
| `host_streaming` | `auto` | Tiene i pesi compressi in RAM e li trasmette alla GPU. `auto` guarda solo la dimensione dei pesi: per video grandi imposta `on` se la console avvisa che il modello probabilmente non ci starà. |
| `min_numel` | `65536` | I pesi con meno valori restano come sono. Non serve cambiarlo. |

**Quale `budget_mb`?**

| Vuoi | Imposta |
| :--- | :--- |
| 💾 Meno VRAM possibile | `0` |
| ⚖️ Un po' più di velocità | per esempio `768`: Wan2.1 passa da +2.4 % a +1.0 % per passo |
| 🏎️ Usare tutto ciò che è libero | `-1`: misurato dopo il primo passo, meno `reserve_mb` |

Alza il budget solo quando il modello ci sta già: il picco di VRAM cresce con esso. Le immagini restano identiche con ogni valore.

**Il modello è più grande della tua VRAM?** Lascia `host_streaming` su `auto`. Quando il modello compresso non ci sta, i suoi strati vengono trasmessi dalla RAM a ogni passo. È più lento, perché tutto attraversa il bus PCIe, ma funziona. `on` forza questa modalità e `off` tiene i pesi in VRAM. Su Linux, quando non stanno nemmeno nella RAM libera, vengono letti dall'SSD a ogni passo (`amafloat-torch` 0.4.1). Questa modalità blocca i pesi compressi nella RAM, a meno che ComfyUI non giri con `--disable-pinned-memory` (meno RAM, trasmissione più lenta).

È sempre ComfyUI a gestire la memoria: i pesi compressi lasciano la GPU quando le serve spazio per il text encoder o il VAE. I modelli non in uso fanno loro spazio. I pesi con una LoRA fusa attendono in RAM l'esecuzione successiva, se ce n'è abbastanza libera.

<a id="-lora"></a>

## 🎨 LoRA

Carica le LoRA **dopo** il nodo AmaFloat. Concatenane più di una per combinarle:

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA** (richiede `amafloat-torch` 0.3.0) tiene compressa anche la LoRA:

| Impostazione | Predefinito | Che cosa fa |
| :--- | :--- | :--- |
| `strength` | `1.0` | Come in *Load LoRA*. |
| `keep` | `ram` | Dove aspetta la LoRA quando non è in uso. `vram`: tornare a usarla non richiede un trasferimento. |
| `precision` | `exact` | `bf16` arrotonda le LoRA FP16 e F32 perché occupino meno memoria. |

- Una LoRA non usata non occupa VRAM. Quelle usate di recente restano compresse in RAM, fino a 2 GiB per modello.
- Una LoRA semplice gira accanto al suo strato invece di essere fusa in esso a ogni passo. Con una LoRA di rango 128 su Wan2.1 1.3B, una piccola prova è durata 1.05 s invece di 1.29 s. La LoRA è allora in VRAM: 313 MB, o 251 MB con `bf16`.
- L'immagine può differire leggermente da *Load LoRA*, che arrotonda i pesi fusi. DoRA, LoHa e LoKr danno esattamente la stessa immagine.
- Non modifica il text encoder. Se la LoRA ha una parte per esso, usa *Load LoRA* per quella.

Funziona anche **Load LoRA (Model Only)** di ComfyUI, e i due si possono combinare:

- Viene fusa in ogni strato quando è decodificato. Nei primi passi i pesi fusi vengono compressi in background e poi sostituiscono gli originali in VRAM: quei passi sono più lenti, i successivi decodificano soltanto. I pesi originali attendono in RAM, quindi puoi cambiare LoRA liberamente. Senza abbastanza RAM libera, gli strati vengono fusi a ogni passo.
- Salva il modello compresso **prima** di aggiungere una LoRA: *AmaFloat Save Compressed Model* memorizza solo i pesi di base e rifiuta un modello con una LoRA applicata.
- Lo sperimentale *Load LoRA (Bypass, Model Only)* funziona con gli adattatori che agiscono su matrici di pesi intere. Usa il caricatore standard per quelli che agiscono su porzioni di pesi QKV fusi.

> [!TIP]
> **Quale è più veloce?** Per uno o due video il nodo **AmaFloat LoRA**, per una sessione lunga con la stessa LoRA *Load LoRA*. MiniMax H3 int8 con una LoRA a 8 passi su una RX 7900 XTX (864x480, 124 fotogrammi), misurato in [#45](https://github.com/AmaLS367/AmaFloat/issues/45): 12.1 s per passo a ogni esecuzione con AmaFloat LoRA; con *Load LoRA* 13.1 s nella prima e 11.5 s nella seconda (11.3 s senza AmaFloat).

<a id="-limitations"></a>

## ⚠️ Limitazioni

- GPU NVIDIA su Windows e Linux. Le GPU AMD tramite ROCm sono sperimentali.
- Checkpoint in BF16, FP16, F32 che contiene tali valori, o int8 nel formato `int8_tensorwise` di ComfyUI. Gli altri file quantizzati non sono supportati.
- Con `--disable-dynamic-vram`, ComfyUI converte i checkpoint BF16 in FP16 al caricamento su alcune GPU, e la maggior parte del risparmio va persa. In quel caso avvialo con `--bf16-unet`.
- Nessuna LoRA o patch che cambi la forma di un peso, o che modifichi separatamente pesi legati.
- Niente `torch.compile` sugli strati compressi.

<a id="-troubleshooting"></a>

## 🩹 Risoluzione dei problemi

| Che cosa vedi | Che cosa fare |
| :--- | :--- |
| Nessun nodo AmaFloat nella ricerca | Riavvia ComfyUI. Se mancano ancora, cerca `AmaFloat` nella console: il messaggio contiene il comando da eseguire. |
| *the model has no compressible weights* | Il checkpoint è quantizzato (FP8, GGUF, …), o `weight_dtype` non è `default`. |
| *the model is not compressed* al salvataggio | Metti **AmaFloat Compress Model** prima del nodo di salvataggio. |
| Poca o nessuna VRAM risparmiata | Controlla che il checkpoint sia BF16 e che `budget_mb` sia `0`. |
| Memoria esaurita comunque | Imposta `host_streaming` su `on`, poi abbassa la risoluzione o il numero di fotogrammi. |

Qualcos'altro? [Apri una issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) con l'output della console di ComfyUI.

---

⬅️ [Diffusione](diffusion.md) · [🌐 Tutte le lingue](../README.md) · [GPU più vecchie](older-gpus.md) ➡️
