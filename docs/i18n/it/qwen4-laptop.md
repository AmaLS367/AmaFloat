🌐 [English](../../../docs/big-models-laptop.md#qwen4) · [Русский](../ru/qwen4-laptop.md) · [简体中文](../zh-CN/qwen4-laptop.md) · [日本語](../ja/qwen4-laptop.md) · [한국어](../ko/qwen4-laptop.md) · [Español](../es/qwen4-laptop.md) · [Português (Brasil)](../pt-BR/qwen4-laptop.md) · [Français](../fr/qwen4-laptop.md) · [Deutsch](../de/qwen4-laptop.md) · **Italiano** · [Türkçe](../tr/qwen4-laptop.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa è una traduzione. Se differisce dall'[originale inglese](../../big-models-laptop.md#qwen4), vale l'originale.

---

# 💻 Qwen4-35B-A3B su un portatile da 4 GB

[Risultati](#results) · [Come eseguirlo](#run-it) · [Sotto il cofano](#under-the-hood) · [Cosa lo ha reso più veloce](#what-made-it-faster) · [Limitazioni](#limitations)

Un modello mixture-of-experts da 35B, **114 GB in BF16**, decodifica a **circa 7 token al secondo** su un portatile con **RTX 3050 4 GB** e **16 GB di RAM**. Senza quantizzazione: ogni peso mantiene il suo valore BF16. Ciò che non entra in VRAM e RAM viene letto dall'SSD mentre il modello gira.

> [!NOTE]
> Questa modalità trasmette gli esperti instradati da un SSD NVMe. Richiede una build CUDA dai sorgenti e una GPU NVIDIA. Con RAM sufficiente per tutti gli esperti usa invece [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram): è molto più veloce.

<a id="results"></a>

## 📊 Risultati

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Velocità di decodifica di Qwen4-35B-A3B su un portatile con RTX 3050 4 GB dopo ogni ottimizzazione: da 3.85 a 7.07 token al secondo" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB di RAM, Kingston NV3 1 TB NVMe, Linux. Pesi `.amaf` con `--hz`, contesto 1024, 8000 MiB di RAM e 400 MiB di VRAM per gli esperti.

| Fase | Decodifica, tok/s |
| :--- | ---: |
| Esperti letti dall'SSD in RAM, la GPU li legge via PCIe | 3.85 |
| + esperti del layer successivo indovinati e letti in anticipo | 4.32 |
| + esperti più usati copiati in VRAM via DMA | 6.1–6.3 |
| + una sola copia indovinata in coda | 6.6 |
| + 6 esperti indovinati per layer invece di 8 | **7.07** |

**Come leggere i numeri**

- 🎯 **Lo stesso testo in ogni fase.** Posizionamento, previsioni e ordine delle copie cambiano solo *quando* arrivano i byte.
- 🏆 **7.07 è l'esecuzione migliore** (127 token dopo un prompt di 27). Con le pause in attesa che tengono più fresco il portatile, aspettati circa 6.7.
- ⏳ **Avvio:** 34 s di caricamento. Un prompt di 27 token richiedeva 6.1 s nella prima versione.
- 📚 **Prompt lunghi:** 3878 token vengono letti in 17.6 s (220 tok/s), 10477 token in 55 s (190 tok/s, contesto 10752, 6000 MiB di RAM e 104 MiB di VRAM per gli esperti).
- 📦 **Disco:** 72 GiB di checkpoint `.amaf` più un file degli esperti da 44.8 GB, scritto una volta in circa 100 s.

<a id="run-it"></a>

## 🚀 Come eseguirlo

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # mostra le impostazioni scelte e il comando
python3 scripts/run_qwen4.py               # chat interattiva
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) controlla VRAM e RAM libere, sceglie la modalità SSD quando gli esperti non entrano, dimensiona le due cache e compila il binario se manca. Su questo portatile sceglie un contesto di 4096 token con `--kvz`, 8448 MiB di RAM e 320 MiB di VRAM per gli esperti. Le velocità sopra sono state misurate con le impostazioni manuali qui sotto, non con quelle del launcher:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Chiudi prima browser e altri programmi che usano la GPU. Il motore richiede circa 3.3 GB di VRAM oltre alla cache degli esperti, e ogni gigabyte di RAM liberato ospita circa 230 esperti in più.

<a id="under-the-hood"></a>

## ⚙️ Sotto il cofano

### Perché riesce a starci

Il modello ha 40 layer: 30 usano Gated DeltaNet (uno stato ricorrente di dimensione fissa), 10 usano l'attenzione sparsa QSA. Ogni layer ha 256 esperti e un token ne usa solo **8 per layer**: 320 esperti, circa 1.4 GB, su 10240. Così ciò che serve a ogni token resta vicino alla GPU e gli esperti arrivano su richiesta.

| Dati | Dimensione | Dove stanno |
| :--- | ---: | :--- |
| Pesi condivisi, stato ricorrente, buffer, contesto CUDA | ~2.6 GB | VRAM |
| Testa di uscita (`lm_head`) | ~0.7 GB | VRAM |
| Cache KV dei 10 layer di attenzione | < 0.1 GB | VRAM |
| I ~90 esperti più usati | 400 MiB | VRAM |
| I ~1800 successivi (18 %) | 8000 MiB | RAM bloccata |
| Tutti i 10240 esperti | 44.8 GB | SSD (file degli esperti) |
| Embedding dei token, tabelle di n-grammi (~40 GB) | solo righe | lette dal checkpoint |

### Esperti più piccoli: `--hz`

Ogni matrice di un esperto è divisa nella parte alta di ciascun peso BF16 (segno, esponente, bit alti della mantissa), codificata con Huffman, e nei bit bassi salvati così come sono. La GPU la decodifica dentro il prodotto matrice-vettore. È senza perdite e porta gli esperti al **73 %** della dimensione BF16: meno da leggere dall'SSD, meno da inviare via PCIe.

### Il file degli esperti

Al primo uso gli esperti vengono scritti una volta in un file separato, già nel layout che la GPU legge, ciascuno a un offset multiplo di 4096 byte. Caricarne uno è una sola lettura `O_DIRECT`, diretta in uno slot bloccato in memoria, senza la page cache del sistema. Il file è legato al suo checkpoint e layout, e ogni esperto è verificato con CRC-32 alla prima lettura.

### Un kernel che si ferma e chiede

L'intero token gira in un unico kernel CUDA persistente. Non può sapere di quali esperti ha bisogno un layer finché il suo router non è stato eseguito, quindi parla con la CPU tramite una casella in memoria host mappata:

```mermaid
sequenceDiagram
    participant G as Kernel GPU
    participant C as CPU
    participant S as SSD
    G->>G: esegue il router del layer, sceglie 8 esperti
    G->>C: casella: questi 8 e la previsione per il layer successivo
    C->>S: legge quelli che mancano in RAM
    C->>G: DMA in VRAM, poi risponde con 8 indirizzi
    C-->>S: intanto legge quelli indovinati
    G->>G: calcola gli esperti e passa al layer successivo
```

Poiché uno slot può essere riempito di nuovo mentre il kernel è ancora in esecuzione, il kernel legge i pesi degli esperti senza passare dalla cache L1, e uno slot non viene mai riusato nello stesso passo che lo legge.

### Due cache, una regola

Sia gli slot in RAM sia quelli in VRAM tengono gli esperti **più usati, con gli usi recenti che pesano di più** (decadimento di 0.98 per token). Una conversazione sceglie sempre gli stessi esperti, quindi le cache si scaldano in fretta.

### Indovinare il layer successivo

Subito dopo che un layer ha scelto i suoi esperti, il kernel esegue il **router del layer successivo** sullo stato nascosto così com'è, prima di sommare gli esperti di questo layer (idea presa dal progetto moepath, con licenza MIT). La CPU inizia a leggere quegli esperti mentre la GPU sta ancora calcolando.

Una previsione incide solo sui tempi. Il router vero decide cosa si calcola; una previsione sbagliata è una lettura sprecata. Le letture necessarie precedono sempre quelle indovinate, e una lettura indovinata non ancora iniziata viene annullata. Per questo se ne indovinano solo 6 su 8: i meno probabili sbagliano spesso e tolgono tempo di SSD e PCIe a quelli giusti.

### Embedding di n-grammi e dei token

Qwen4 aggiunge al layer 2 una ricerca di 2-grammi e 3-grammi con hash: 16 righe per token da tabelle di circa 40 GB. Le tabelle non vengono mai caricate. La CPU legge quelle 16 righe dal checkpoint mappato, decodificando solo i blocchi `.amaf` che le contengono. L'embedding dei token funziona allo stesso modo, una riga per token (`AMAF_Q4_EMBED_HOST=1`), liberando quasi 1 GB di VRAM.

### Prompt lunghi

Un prompt di 64 token o più viene elaborato layer per layer: migliaia di token (una passata) attraversano un layer prima che inizi il successivo, così ogni esperto è letto una volta per passata e non una volta per token. Nel frattempo la VRAM della cache degli esperti, e per i prompt più lunghi anche quella di `lm_head`, è prestata ai buffer e poi ripresa.

### Tenere fresco il portatile

Durante l'attesa nessuno dei due lati gira a piena potenza: il kernel controlla la casella ogni 10 µs e il thread CPU ogni 20 µs (`AMAF_Q4_SSD_NAP`). In un confronto la CPU è passata da 19 a 16–17.5 W e da 72 a 63–68 °C, e la GPU da 36 a 33–35 W, al costo dello 0–3 % di velocità.

<a id="what-made-it-faster"></a>

## 🔬 Cosa lo ha reso più veloce

A 4.3 tok/s il limite non era l'SSD ma la GPU che leggeva gli esperti dalla RAM via PCIe, circa 8 GB/s. Le copie DMA arrivano a 12.4 GB/s e possono precedere il layer che ne ha bisogno, per questo la piccola cache in VRAM aiuta tanto. A 7 tok/s un token richiede circa 141 ms: **67 ms in attesa dell'SSD, 36 ms in attesa delle copie**, il resto è calcolo.

| Provato | Risultato |
| :--- | :--- |
| Indovinare 4 / 6 / 8 / 12 / 16 esperti per layer | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Dormire invece di girare a vuoto a ogni barriera del kernel | stessa velocità, 1.3 W in meno |
| Altre regole di sfratto (LRU, altri decadimenti) | entro circa il 10 % delle stesse letture da SSD |
| Comprimere di più gli esperti | nessuna struttura oltre quella che `--hz` già sfrutta |

<a id="limitations"></a>

## ⚠️ Limitazioni

- 🔒 **CUDA, una GPU.** Non disponibile con Vulkan, Metal, `--gpus` o `--expert-cache`.
- 🚫 **Niente decodifica speculativa:** `--spec` e `--dflash` non funzionano con gli esperti sull'SSD.
- 🔍 **Esattezza:** lo streaming è stato confrontato bit per bit con esecuzioni in memoria su `qwen4-tiny` e un modello sintetico. I logit dell'esecuzione del 35B non sono stati confrontati con un riferimento.
- 📝 **I prompt a batch** danno logit leggermente diversi dall'elaborazione token per token, con o senza streaming. Per confrontare due esecuzioni imposta lo stesso `AMAF_PREFILL_T` o `AMAF_PREFILL=0`.
- 🌡️ **La velocità dell'SSD conta.** Un disco che rallenta quando si scalda frenerà la decodifica.

## 🎛️ Impostazioni

| Variabile | Predefinito | Significato |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | no | File degli esperti; scritto al primo uso |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB di RAM bloccata per gli esperti |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB di VRAM per gli esperti |
| `AMAF_Q4_EMBED_HOST` | 0 | Lasciare l'embedding dei token nel checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Tenere `lm_head` in RAM: libera ~0.7 GB di VRAM, più lento |
| `AMAF_Q4_SSD_GUESS` | 1 | Leggere in anticipo gli esperti del layer successivo |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Quanti indovinarne |
| `AMAF_Q4_SSD_THREADS` | 4 | Thread di lettura |
| `AMAF_Q4_SSD_NAP` | 20 | µs tra i controlli della CPU; 0 gira a vuoto |
| `AMAF_Q4_PROFILE` | no | Stampare il tempo per operazione |

## 📐 Metodologia

- ⏱️ **Velocità di decodifica** con decodifica greedy dopo il prompt, su una sola macchina, `--hz`, contesto 1024. Le prime due fasi sono state misurate con una build precedente a quella delle ultime tre.
- 🔁 **La variazione tra esecuzioni** è di qualche punto percentuale; differenze di quella entità non sono un risultato.
- 🌡️ Il portatile è stato lasciato raffreddare prima delle esecuzioni.

## 🔁 Riprodurre

```bash
AMAF_Q4_SSD_GUESS=0 ...            # nessuna previsione (prima fase, con AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # esperti letti via PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # indovinare tutti gli 8
```

Mettile davanti al comando di [Come eseguirlo](#run-it) e aggiungi `--max-tokens 128`. Il grafico è generato da [`assets/benchmarks.json`](../../assets/benchmarks.json) con `python3 scripts/render_benchmarks.py`.
