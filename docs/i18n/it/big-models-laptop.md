🌐 [English](../../../docs/big-models-laptop.md) · [Русский](../ru/big-models-laptop.md) · [简体中文](../zh-CN/big-models-laptop.md) · [日本語](../ja/big-models-laptop.md) · [한국어](../ko/big-models-laptop.md) · [Español](../es/big-models-laptop.md) · [Português (Brasil)](../pt-BR/big-models-laptop.md) · [Français](../fr/big-models-laptop.md) · [Deutsch](../de/big-models-laptop.md) · **Italiano** · [Türkçe](../tr/big-models-laptop.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa è una traduzione. Se differisce dall'[originale inglese](../../big-models-laptop.md), vale l'originale.

---

# 💻 Modelli grandi su un portatile da 4 GB

Modelli molte volte più grandi della scheda grafica, **non quantizzati**, su un portatile comune:
**RTX 3050 con 4 GB di VRAM, 16 GB di RAM, un SSD NVMe**. AmaFloat tiene i pesi compressi senza perdite
e legge dall'SSD ciò che non ci sta mentre il modello gira.

| Modello | Pesi BF16 originali | Su disco con AmaFloat | Risultato sul portatile |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3): video con audio | 91.7 GB ¹ | 63.5 GB | **una clip di 5 secondi in circa 11 minuti** |
| 💬 [**Qwen4-35B-A3B**](#qwen4): testo | 114 GB | 76.3 GB ² | **circa 7 token al secondo** |

<sub>¹ Modello video 40.2 GB e codificatore di testo 51.5 GB. ² Più un file di esperti da 44.8 GB, scritto alla prima esecuzione.</sub>

> [!TIP]
> Entrambi richiedono Linux e un SSD NVMe, e il portatile soffre meno se sta su un piano rigido ed è collegato alla corrente.

<a id="minimax-h3"></a>

## 🎬 MiniMax H3: video con audio

[Risultati](#h3-results) · [Eseguirlo](#h3-run) · [Come ci sta](#h3-how) · [Limiti](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) genera insieme il video e la colonna sonora. Questa è la versione
**potata** di [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) con un **LoRA turbo** a 4 passi, in ComfyUI.
Il prompt, il modello video e il VAE girano tutti sul portatile, con un clic.

<img src="../../assets/h3-laptop-fox.webp" alt="Sei fotogrammi della clip: una volpe rossa in una foresta innevata di notte guarda i fuochi di Capodanno" width="900">

<a id="h3-results"></a>

### 📊 Risultati

960×544, 124 fotogrammi a 24 fps, con audio, dal clic su *Run* all'MP4 finito:

| Fase | Tempo |
| :--- | ---: |
| Caricare i modelli, leggere il prompt (codificatore di testo da 32B) | 21 s |
| Generare, 4 passi da circa 130 s | 8 min 38 s |
| Decodificare video e audio, scrivere l'MP4 | 2 min 3 s |
| **Clip intera** | **11 min 2 s** |

Picco di VRAM: **3554 MiB**, compreso tutto ciò che è sulla scheda. RAM: fino a 8.4 GiB, senza contare la cache dei file di sistema.

**Leggere i numeri**

- 🎯 **Nulla è quantizzato.** Ogni layer del modello video e del codificatore di testo torna ai suoi valori BF16 esatti prima di girare.
- ⚡ **Il LoRA turbo lo rende utilizzabile.** Senza, i soli 20 passi richiedevano 50 minuti. Con 8 passi la clip ha richiesto 21 minuti,
  e non abbiamo visto differenze rispetto a 4 con stesso prompt e seed.
- 🔁 **Si ripete.** Una seconda scena ha richiesto 10 min 51 s.

<a id="h3-run"></a>

### 🚀 Eseguirlo

Servono circa 75 GB di spazio libero su disco, un ComfyUI aggiornato e i [nodi AmaFloat](comfyui.md#-install)
con `amafloat-torch` **0.4.1 o più recente**.

**1. Scarica i file** nella cartella `models` di ComfyUI:

| File | Cartella | Dimensione |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

Il LoRA ha *8step* nel nome, ma gli autori lo consigliano anche per 4 passi.

**2. Apri il workflow.** Trascina [`minimax-h3-4gb-laptop.json`](../../../comfyui/workflows/minimax-h3-4gb-laptop.json) sulla tela di
ComfyUI. I risultati qui sopra sono stati ottenuti con questo file.

**3. Scrivi il prompt** nel nodo *Prompt, size and length* e premi **Run**. Descrivi anche l'audio.

> [!IMPORTANT]
> **Controlla prima la licenza.** La licenza di MiniMax H3 non copre l'uso nell'Unione Europea, nel Regno Unito,
> in Corea del Sud o negli Stati Uniti, né per i pesi né per i video realizzati con essi.

<a id="h3-how"></a>

### ⚙️ Come ci sta

- 💾 **I pesi restano sull'SSD.** A ogni passo i layer vengono letti aggirando la cache dei file di sistema, diversi in anticipo,
  inviati compressi alla GPU e decodificati lì subito prima di girare.
- 🧠 **La RAM libera fa da cache.** Tanti layer quanti ci stanno restano in RAM tra i passi. La cache viene restituita prima del VAE.
- 📖 **Il codificatore di testo si legge una volta per prompt.** La sua tabella dei token resta in RAM, dove si consultano solo le righe del tuo prompt.
- 🎨 **Il LoRA gira accanto ai layer** dalla RAM, quindi i pesi sull'SSD non vengono mai cambiati.

Tutto è automatico: quando i pesi non stanno nella RAM libera, i nodi passano all'SSD.

<a id="h3-limitations"></a>

### ⚠️ Limiti

- 🐧 **Solo Linux.** Su altri sistemi i pesi devono stare in RAM.
- 🏃 **I movimenti rapidi a 4 passi** possono mostrare grana, per esempio sulle zampe di una volpe che cammina.
- 🔈 **L'audio può essere basso.** È la colonna sonora del modello, non amplificata.
- 🔍 **Esattezza:** i pesi sono esatti al bit. Il video finito non è stato confrontato con un'esecuzione BF16, che qui non ci sta.
- 🌡️ **La GPU arriva a 87 °C** ed è frenata dal limite di 35 W. In queste esecuzioni la CPU era limitata a mezzo core durante i
  passi, il che l'ha tenuta circa 15 °C più fredda a parità di clock della GPU.

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B: testo

[Risultati](#results) · [Eseguirlo](#run-it) · [Dietro le quinte](#under-the-hood) · [Cosa l'ha reso più veloce](#what-made-it-faster) · [Limiti](#limitations)

Un modello mixture-of-experts da 35B, **114 GB in BF16**, decodifica a **circa 7 token al secondo** su un portatile con una
**RTX 3050 4 GB** e **16 GB di RAM**. Nessuna quantizzazione: ogni peso mantiene il suo valore BF16. Ciò che non sta in VRAM e
RAM viene letto dall'SSD mentre il modello gira.

> [!NOTE]
> Questa modalità legge in streaming da un SSD NVMe gli esperti instradati. Richiede una build CUDA dai sorgenti e una GPU
> NVIDIA. Con abbastanza RAM per tutti gli esperti usa invece [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram): è molto più veloce.

<a id="results"></a>

### 📊 Risultati

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="../../assets/qwen4-laptop-benchmarks-light.svg" alt="Velocità di decodifica di Qwen4-35B-A3B su un portatile RTX 3050 4 GB dopo ogni ottimizzazione, da 3.85 a 7.07 token al secondo" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB di RAM, Kingston NV3 1 TB NVMe, Linux.
Pesi `.amaf` con `--hz`, contesto 1024, 8000 MiB di RAM e 400 MiB di VRAM per gli esperti.

| Fase | Decodifica, tok/s |
| :--- | ---: |
| Esperti letti dall'SSD in RAM, la GPU li legge via PCIe | 3.85 |
| + esperti del layer successivo indovinati e letti in anticipo | 4.32 |
| + esperti caldi copiati in VRAM via DMA | 6.1–6.3 |
| + una sola copia indovinata in coda alla volta | 6.6 |
| + 6 esperti indovinati per layer invece di 8 | **7.07** |

**Leggere i numeri**

- 🎯 **Stesso testo in ogni fase.** Collocazione, previsione e ordine delle copie cambiano solo *quando* arrivano i byte.
- 🏆 **7.07 è l'esecuzione migliore** (127 token dopo un prompt di 27). Con i pisolini a riposo che raffreddano il portatile,
  aspettati circa 6.7.
- ⏳ **Avvio:** 34 s per caricare. Un prompt di 27 token richiedeva 6.1 s nella prima versione.
- 📚 **Prompt lunghi:** 3730 token si leggono in 12.6 s (296 tok/s), 10,480 token in 28.6 s (366 tok/s, contesto
  11264, 6000 MiB di RAM e 104 MiB di VRAM per gli esperti).
- 🧠 **Contesto di 32K:** con `--ctx 32768` il launcher tiene la cache KV nella RAM (`--kv-host`): 13,207 token sono
  letti in 43 s, 31,677 token in 112 s, e la generazione va a circa 6.6 tok/s (una esecuzione ciascuno, `--kvz`,
  8500 MiB di RAM e 320 MiB di VRAM per gli esperti).
- 📦 **Disco:** 72 GiB di checkpoint `.amaf` più un file di esperti da 44.8 GB, scritto una volta in circa 100 s.

<a id="run-it"></a>

### 🚀 Eseguirlo

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../../../scripts/run_qwen4.py) guarda VRAM e RAM libere, sceglie la modalità SSD quando gli esperti non ci
stanno, dimensiona le due cache e compila il binario se manca. Su questo portatile sceglie un contesto di 4096 token con `--kvz`,
8448 MiB di RAM e 320 MiB di VRAM per gli esperti. Le velocità qui sopra sono state misurate con le impostazioni manuali qui
sotto, non con quelle del launcher:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Chiudi prima browser e altri programmi che usano la GPU. Il motore ha bisogno di circa 3.3 GB di VRAM prima della cache degli
> esperti, e ogni gigabyte di RAM liberato tiene circa 230 esperti in più.

<a id="under-the-hood"></a>

### ⚙️ Dietro le quinte

#### Perché può starci

Il modello ha 40 layer: 30 usano Gated DeltaNet (uno stato ricorrente di dimensione fissa), 10 l'attenzione sparsa QSA. Ogni
layer ha 256 esperti, e un token ne usa solo **8 per layer**: 320 esperti, circa 1.4 GB, su 10240. Ciò che serve a ogni token
resta quindi vicino alla GPU, e gli esperti si spostano su richiesta.

| Dati | Dimensione | Dove stanno |
| :--- | ---: | :--- |
| Pesi condivisi, stato ricorrente, buffer, contesto CUDA | ~2.6 GB | VRAM |
| Testa di output (`lm_head`) | ~0.7 GB | VRAM |
| Cache KV dei 10 layer di attenzione | < 0.1 GB | VRAM |
| I ~90 esperti più caldi | 400 MiB | VRAM |
| I successivi ~1800 (18 %) | 8000 MiB | RAM bloccata |
| Tutti i 10240 esperti | 44.8 GB | SSD (file degli esperti) |
| Embedding dei token, tabelle di n-grammi (~40 GB) | solo righe | lette dal checkpoint |

#### Esperti più piccoli: `--hz`

Ogni matrice di esperto è divisa nella parte alta di ogni peso BF16 (segno, esponente, bit alti della mantissa), codificata con
Huffman, e nei bit bassi salvati così come sono. La GPU la decodifica dentro la moltiplicazione matrice-vettore. È senza perdite
e porta gli esperti al **73 %** della dimensione BF16: meno da leggere dall'SSD, meno da inviare via PCIe.

#### Il file degli esperti

Al primo uso gli esperti vengono scritti una volta in un file separato, già nella disposizione che legge la GPU, ciascuno a un
offset di 4096 byte. Caricarne uno è una sola lettura con `O_DIRECT`, direttamente in uno slot bloccato in memoria, senza la
page cache del sistema operativo. Il file è legato al suo checkpoint e alla disposizione, e ogni esperto è controllato con CRC-32
alla prima lettura.

#### Un kernel che si ferma e chiede

L'intero token gira in un kernel CUDA persistente. Non può sapere quali esperti servono a un layer finché il suo router non è
girato, quindi parla con la CPU attraverso una cassetta postale in memoria host mappata:

```mermaid
sequenceDiagram
    participant G as GPU kernel
    participant C as CPU
    participant S as SSD
    G->>G: run the layer's router, pick 8 experts
    G->>C: mailbox: these 8, and my guess for the next layer
    C->>S: read the ones missing from RAM
    C->>G: DMA into VRAM, then answer with 8 addresses
    C-->>S: meanwhile read the guessed ones
    G->>G: compute the experts, go to the next layer
```

Poiché uno slot può essere riempito di nuovo mentre il kernel è ancora in esecuzione, il kernel legge i pesi degli esperti senza
passare dalla cache L1, e uno slot non viene mai riusato nel passo che lo legge.

#### Due cache, una regola

Sia gli slot in RAM sia quelli in VRAM tengono gli esperti **più usati, con gli usi recenti che pesano di più** (un decadimento di
0.98 per token). Una conversazione continua a scegliere gli stessi esperti, quindi le cache si scaldano in fretta.

#### Indovinare il layer successivo

Subito dopo che un layer ha scelto i suoi esperti, il kernel esegue il **router del layer successivo** sullo stato nascosto così
com'è, prima che gli esperti di questo layer siano sommati (un'idea presa dal progetto moepath, con licenza MIT). La CPU inizia a
leggere quegli esperti mentre la GPU sta ancora calcolando.

Una previsione influisce solo sui tempi. È il router vero a decidere cosa calcolare; una previsione sbagliata è una lettura
sprecata. Le letture necessarie passano sempre davanti a quelle previste, e una previsione non ancora avviata viene annullata.
Per questo se ne indovinano solo 6 su 8: i meno probabili sono spesso sbagliati e tolgono tempo di SSD e PCIe a quelli giusti.

#### Embedding di n-grammi ed embedding dei token

Qwen4 aggiunge al layer 2 una ricerca di 2- e 3-grammi con hash: 16 righe per token da tabelle di circa 40 GB. Le tabelle non
vengono mai caricate. La CPU legge quelle 16 righe dal checkpoint mappato, decodificando solo i blocchi `.amaf` che le
contengono. L'embedding dei token funziona allo stesso modo, una riga per token (`AMAF_Q4_EMBED_HOST=1`), liberando quasi 1 GB di VRAM.

#### Prompt lunghi

Un prompt di 64 token o più va layer per layer: migliaia di token (un passaggio) attraversano un layer prima che inizi il
successivo, quindi ogni esperto si legge una volta per passaggio e non una volta per token. In quel tempo la VRAM della cache
degli esperti, e per prompt più lunghi quella di `lm_head`, è prestata ai buffer e poi ripresa.

#### Tenere fresco il portatile

Durante l'attesa nessuno dei due lati gira a piena potenza: il kernel controlla la cassetta ogni 10 µs e il thread della CPU ogni
20 µs (`AMAF_Q4_SSD_NAP`). In un confronto la CPU è scesa da 19 a 16–17.5 W e da 72 a 63–68 °C, e la GPU da 36 a 33–35 W, al
costo dello 0–3 % di velocità.

<a id="what-made-it-faster"></a>

### 🔬 Cosa l'ha reso più veloce

A 4.3 tok/s il limite non era l'SSD ma la GPU che leggeva gli esperti dalla RAM via PCIe, circa 8 GB/s. Le copie DMA raggiungono
12.4 GB/s e possono anticipare il layer che ne ha bisogno, per questo la piccola cache in VRAM aiuta tanto. A 7 tok/s un token
richiede circa 141 ms: **67 ms ad aspettare l'SSD, 36 ms ad aspettare le copie**, il resto è calcolo.

| Provato | Risultato |
| :--- | :--- |
| Indovinare 4 / 6 / 8 / 12 / 16 esperti per layer | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Dormire invece di girare a vuoto a ogni barriera del kernel | stessa velocità, 1.3 W in meno |
| Altre regole di rimozione dalla cache (LRU, altri decadimenti) | entro circa il 10 % delle stesse letture SSD |
| Comprimere ancora gli esperti | nessuna struttura oltre a quella che `--hz` già sfrutta |

<a id="limitations"></a>

### ⚠️ Limiti

- 🔒 **CUDA, una GPU.** Non disponibile con Vulkan, Metal, `--gpus` o `--expert-cache`.
- 🚫 **Niente decodifica speculativa:** `--spec` e `--dflash` non funzionano con gli esperti sull'SSD.
- 🔍 **Esattezza:** lo streaming è stato confrontato bit per bit con le esecuzioni in memoria su `qwen4-tiny` e un modello
  sintetico. I logits dell'esecuzione 35B non sono stati confrontati con un riferimento.
- 📝 **I prompt a lotti** danno logits leggermente diversi dall'elaborazione token per token, con o senza streaming. Per
  confrontare due esecuzioni, imposta lo stesso `AMAF_PREFILL_T`, o `AMAF_PREFILL=0`.
- 🌡️ **La velocità dell'SSD conta.** Un disco che rallenta quando è caldo frenerà la decodifica.

### 🎛️ Impostazioni

| Variabile | Predefinito | Significato |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | off | File degli esperti; scritto al primo uso |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB di RAM bloccata per gli esperti |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB di VRAM per gli esperti |
| `AMAF_Q4_CPU` | 0 | Thread della CPU che calcolano esperti accanto alla GPU, per esempio 6. Richiede `--hz` e `AMAF_Q4_SSD_VRAM`; x86-64 con AVX2, molto più veloce con AVX-512 VBMI |
| `AMAF_Q4_EMBED_HOST` | 0 | Lasciare l'embedding dei token nel checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Tenere `lm_head` in RAM: libera ~0.7 GB di VRAM, più lento |
| `AMAF_Q4_SSD_GUESS` | 1 | Leggere in anticipo gli esperti del layer successivo |
| `AMAF_Q4_SSD_GUESS_K` | 6 | Quanti indovinarne |
| `AMAF_Q4_SSD_THREADS` | 8 | Thread di lettura; ognuno legge un pezzo di esperto alla volta |
| `AMAF_Q4_SSD_PIECE` | 256 | KiB di un esperto per lettura |
| `AMAF_Q4_SSD_PEEK` | 1 | 1: con `AMAF_Q4_CPU`, prevede di nuovo gli esperti del layer successivo mentre l’SSD sta ancora leggendo, dallo stato senza quelli mancanti (più spesso corretto). Non con `--kvz`. 0: disattivato |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | Riusare ID e pesi degli esperti della richiesta all'SSD. Con 0 vengono ricalcolati in MoE up |
| `AMAF_Q4_SSD_NAP` | 20 | µs tra i controlli della CPU; 0 gira a vuoto |
| `AMAF_Q4_PROFILE` | off | Stampare il tempo per operazione |

Per confrontare i due percorsi di instradamento su una GPU CUDA, esegui
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture`.
Il test controlla i logits bit per bit contro il modello in memoria. Confronta le esecuzioni con `guess 1` e le stesse
dimensioni di cache a `reuse 0` e `reuse 1`. Per misurare la decodifica sul modello del portatile, alterna le due impostazioni
nel comando qui sopra con `--ignore-eos --max-tokens 128`. Usa `AMAF_Q4_PROFILE=1` in un'esecuzione separata per vedere insieme
`moe.ssd` e `moe.up`.

### 📐 Metodologia

- ⏱️ **Velocità di decodifica** greedy dopo il prompt, su una macchina, `--hz`, contesto 1024. Le prime due fasi sono state
  misurate con una build precedente rispetto alle ultime tre.
- 🔁 **Il rumore tra esecuzioni** è di qualche punto percentuale; differenze di quell'ordine non sono un risultato.
- 🌡️ Il portatile veniva lasciato raffreddare prima delle esecuzioni.

### 🔁 Riprodurre

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

Anteponi questo al comando di [Eseguirlo](#run-it) e aggiungi `--max-tokens 128`. Il grafico è disegnato da
[`assets/benchmarks.json`](../../assets/benchmarks.json) con `python3 scripts/render_benchmarks.py`.
