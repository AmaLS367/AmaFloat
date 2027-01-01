🌐 [English](../../../docs/cli.md) · [Русский](../ru/cli.md) · [简体中文](../zh-CN/cli.md) · [日本語](../ja/cli.md) · [한국어](../ko/cli.md) · [Español](../es/cli.md) · [Português (Brasil)](../pt-BR/cli.md) · [Français](../fr/cli.md) · [Deutsch](../de/cli.md) · **Italiano** · [Türkçe](../tr/cli.md)

[Panoramica](README.md) · **Riga di comando** · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../cli.md), fa fede l'originale.

---

# 💻 La riga di comando di AmaFloat: chat, server e compressione

**Un `pip install`, un comando, e un modello a piena precisione risponde nel tuo terminale.** `amafloat` scarica modelli, chatta, espone un'API e comprime i pesi. Nulla viene quantizzato: i pesi restano compressi senza perdita sulla GPU e si decodificano nei bit BF16 originali.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**Parte 1 · Usarlo:** [Installare e chattare](#install-and-chat) · [Scegliere un modello](#choose-a-model) · [Download](#downloads-and-offline-use) · [Server API](#start-a-local-api-server) · [Tutti i comandi](#commands)

**Parte 2 · Far entrare un modello più grande:** [Quale opzione?](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [Più GPU](#several-gpus)

**Parte 3 · Lavorare con i file:** [Codec](#codec-commands) · [Ricerca di pattern](#pattern-scan)

**Parte 4 · Compilare e riparare:** [Compilazione dai sorgenti](#source-builds) · [Risoluzione dei problemi](#troubleshooting)

> [!TIP]
> **In una riga:** `amafloat run owner/model` chatta con qualsiasi modello Hugging Face compatibile, `amafloat serve owner/model` mette lo stesso modello dietro le API OpenAI, Ollama e Anthropic.

---

# 🚀 Parte 1 · Usarlo

<a id="install-and-chat"></a>

## 📦 Installare e chattare

Le wheel supportano **Windows x64** e **Linux x86-64 con glibc 2.39 o più recente**, e girano su **Vulkan**. Servono un driver GPU con Vulkan 1.2 e `curl` nel PATH per i download. Niente compilatore Rust, niente toolkit CUDA.

Scrivi un messaggio e premi Invio. La risposta arriva man mano con titoli, elenchi, tabelle e codice formattati, seguita dal numero di token e dalla velocità. Il modello resta caricato tra un turno e l'altro, e la cronologia della chat dura per tutta la sessione.

| Tasto o comando | Azione |
| :--- | :--- |
| `Alt+Enter`, `Ctrl+J`, oppure `\` e poi `Enter` | Nuova riga |
| `Up` / `Down` | Messaggi precedenti |
| `Esc` | Ferma la risposta e conserva ciò che è stato scritto |
| `Ctrl+C` | Ferma la risposta o svuota l'input; due volte per uscire |
| `/clear` | Inizia una nuova conversazione |
| `/help`, `/exit` | Mostra tutti i tasti, scarica il modello dalla memoria ed esci |

Con input o output in pipe, `run` stampa testo semplice senza l'interfaccia. Imposta `NO_COLOR=1` per disattivare i colori.

<details>
<summary><b>Senza Python: lo ZIP autonomo</b></summary>

Scarica lo ZIP per la tua piattaforma da [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) ed estrai tutti e tre gli eseguibili nella stessa cartella. Da quella cartella usa `./amafloat` su Linux o `.\amafloat.exe` in Windows PowerShell al posto di `amafloat` negli esempi qui sotto.

</details>

| Eseguibile | Scopo |
| :--- | :--- |
| `amafloat` | Chat, download, server e compressione |
| `amafloat-run` | Un singolo prompt o un benchmark, con tutte le impostazioni di inferenza |
| `amafloat-serve` | Il server API, con tutte le impostazioni del server ([guida](serving.md)) |

> [!NOTE]
> L'estensione PyTorch / diffusers / ComfyUI è un pacchetto separato, `amafloat-torch`: vedi la [guida alla diffusione](diffusion.md).

<a id="choose-a-model"></a>

## 🤗 Scegliere un modello

Le scorciatoie stampate da `amafloat models` sono facoltative. Puoi usare un repository compatibile fuori dalla [raccolta AmaFloat](https://hf.co/collections/AmaLS367/amafloat) senza registrarlo prima.

| Input | Esempio |
| :--- | :--- |
| Repository Hugging Face | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| URL Hugging Face | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| Scorciatoia | `amafloat run lfm3:1.7b` |
| Cartella locale | `amafloat run ./models/my-model` |
| File di pesi singolo | `amafloat run ./models/my-model/model.amaf` |

Usa una cartella per i checkpoint divisi in shard. A una cartella locale servono `config.json`, `tokenizer.json` e i pesi. Un singolo file `.amaf` o `.safetensors` ha bisogno della stessa configurazione e dello stesso tokenizer accanto. Conserva `tokenizer_config.json`, `chat_template.jinja` e `generation_config.json` quando il modello li fornisce.

Il motore supporta configurazioni delle famiglie Llama, Mistral, Qwen2/2.5, Qwen3, Qwen3.5, SenseNova-Loop, Dory 2.0 (solo CUDA), Qwen4 MoE, LFM3, Gemma 4, Muse Glimmer 1.5, Nanbeige, Phi-3 e K2 Horizon. Vedi la [selezione dell'architettura](../../../crates/amafloat-engine/src/lib.rs) e i [tipi di modello](../../../crates/amafloat-engine/src/llama.rs). Per la chat scegli un modello addestrato a seguire istruzioni.

> [!IMPORTANT]
> Chat e server richiedono pesi BF16 completi o AmaFloat. I file GGUF, i checkpoint prequantizzati e i repository con soli adattatori non si possono usare direttamente.

<a id="downloads-and-offline-use"></a>

## 📥 Download e uso offline

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull` prepara un modello senza avviare l'inferenza e ne stampa la cartella nell'ultima riga. Usa lo stesso ID di modello con `run`, `serve` o `benchmark` per riutilizzarlo offline.

1. AmaFloat fissa la revisione dell'Hub e controlla la configurazione del modello prima di scaricare i pesi. Configurazione, tokenizer e pesi devono trovarsi nella radice del repository.
2. Se il repository contiene file `.amaf`, AmaFloat li scarica direttamente. Altrimenti scarica ogni shard `.safetensors` BF16, scrive un file `.amaf` compresso senza perdita e rimuove lo shard sorgente temporaneo dopo che la compressione è riuscita.
3. AmaFloat controlla le dimensioni dei download e verifica lo SHA-256 quando l'Hub fornisce un digest. Se un trasferimento si interrompe, ripeti il comando per riprendere i file grandi.

💾 **Spazio su disco:** durante la conversione prevedi il modello compresso più lo shard originale più grande. Il primo download di un checkpoint BF16 trasferisce comunque i pesi originali. Un repository `.amaf` già pronto fa risparmiare anche banda di download.

📁 **Cache:** `~/.amafloat/models` nella tua home. Imposta `AMAFLOAT_MODELS` prima di avviare la CLI per scegliere un'altra cartella.

🔑 **Repository privati o ad accesso limitato:** ottieni l'accesso su Hugging Face e imposta `HF_TOKEN` nel tuo ambiente.

> [!NOTE]
> **Gli input locali restano invariati.** Eseguire un checkpoint BF16 locale tiene i pesi compressi nella memoria della GPU senza scrivere un nuovo file `.amaf` accanto all'originale. Per salvare una copia compressa usa [i comandi del codec](#codec-commands).

<a id="start-a-local-api-server"></a>

## 🛰️ Avviare un server API locale

Esci prima dalla chat nel terminale per liberare la memoria della GPU. Avvia il server e lascia aperto il terminale.

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Usa `http://127.0.0.1:8080/v1` come URL di base OpenAI. Per un modello dell'Hub, il server usa l'argomento del modello che hai indicato, compresa una scorciatoia se ne hai usata una. Controlla l'ID esatto su `http://127.0.0.1:8080/v1/models`.

Da un secondo terminale, prova questa richiesta in Bash o PowerShell 7.3+.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

Lo stesso processo serve Ollama su `/api/chat` e Anthropic su `/v1/messages`. Premi Ctrl+C per fermarlo. Per una porta diversa, usa direttamente il server incluso con la cartella stampata da `amafloat pull`. Sostituisci entrambi i percorsi qui sotto con quella cartella.

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

Per una cartella locale che contiene solo i safetensors originali, ometti `--weights`. Vedi [la guida al server](serving.md) per la configurazione dei client, l'autenticazione, lo streaming e le opzioni avanzate. L'eseguibile del server è già incluso nella wheel e nello ZIP.

<a id="commands"></a>

## 📋 Tutti i comandi

| Comando | Scopo |
| :--- | :--- |
| `amafloat run owner/model` | Inizia una conversazione nel terminale |
| `amafloat serve owner/model` | Espone il modello sull'API locale |
| `amafloat benchmark owner/model` | Misura la velocità di generazione su GPU con pesi compressi, su 128 token di output |
| `amafloat pull owner/model` | Scarica e prepara un modello senza avviare la chat |
| `amafloat list` | Elenca i modelli completi nella cache attuale |
| `amafloat models` | Elenca le scorciatoie e i loro repository sull'Hub |
| `amafloat doctor` | Controlla i percorsi degli eseguibili, curl e la GPU; mostra la posizione della cache e, quando il driver la riporta, la memoria GPU disponibile |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | Lavora con i file di pesi ([comandi del codec](#codec-commands)) |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | Applicare LoRA, DoRA, IA³, Heretic e altre modifiche ai modelli `.amaf` ([guida](../../modifications.md)) |
| `amafloat scan` | Trova pattern comprimibili in un modello ([ricerca di pattern](#pattern-scan)) |

`run`, `serve` e `benchmark` usano `qwen3:0.6b` quando ometti il modello, e condividono queste opzioni:

| Opzione | Significato |
| :--- | :--- |
| `--ctx N` | Lunghezza del contesto; di norma stimata dalla memoria disponibile |
| `--backend NAME` | `cuda`, `vulkan`, `metal` o `opengl`, se compilato nel motore installato |
| `--offload [N]`, `--offload-mode MODE` | Ultimi strati nella RAM host ([dettagli](#models-larger-than-vram)), build CUDA |
| `--bit-split [MODE]` | Parte di ogni peso nella RAM host ([dettagli](#half-the-vram-for-the-weights---bit-split)), build CUDA |
| `--gpus 0,1`, `--gpu-layers 10,18` | Strati divisi tra le GPU ([dettagli](#several-gpus)), build CUDA |
| `--overlay DIR` | LoRA e altre modifiche, applicate al caricamento del modello ([guida](../../modifications.md)) |

Esegui `amafloat help` o `amafloat run --help` per l'uso.

---

# 🎒 Parte 2 · Far entrare un modello più grande

<a id="fit-a-bigger-model"></a>

## 🧭 Quale opzione?

`amafloat run`, `serve` e `benchmark` tengono già i pesi compressi in VRAM (`--hz` negli eseguibili del motore). Quando non basta:

| La tua situazione | Usa | Output |
| :--- | :--- | :--- |
| Alcuni strati non ci stanno | [`--offload`](#models-larger-than-vram) | Identico al bit via PCIe |
| Manca molto di più, modello denso | [`--bit-split`](#half-the-vram-for-the-weights---bit-split), poi [`grid`](#smaller-still---bit-split-grid) | Stesso output greedy di BF16 |
| Hai una seconda GPU NVIDIA | [`--gpus`](#several-gpus) | Stessi pesi, strati divisi |
| Qwen4 MoE | `--expert-vram`, `--expert-cache` di `amafloat-run` e `amafloat-serve` ([opzioni](serving.md#options)); anche su Vulkan | Identico |

> [!IMPORTANT]
> `--offload`, `--bit-split` e `--gpus` richiedono una **build CUDA** dai sorgenti: vedi [Compilazione dai sorgenti](#source-builds). Le wheel di PyPI e gli ZIP delle release usano Vulkan e non le includono.

<a id="models-larger-than-vram"></a>

## 🧳 Modelli più grandi della VRAM: `--offload`

`--offload` tiene gli ultimi strati di un modello denso nella RAM host.

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

Senza un numero, il motore misura la VRAM libera durante il caricamento e sposta gli strati che non ci stanno. Con un numero, ne sposta altrettanti. Le cache KV, le norme, l'embedding e la testa di output restano in VRAM. I flag funzionano anche con `serve`, `benchmark`, `amafloat-run` e `amafloat-serve`.

| `--offload-mode` | Chi calcola con gli strati spostati | RAM host | Output |
| :--- | :--- | :--- | :--- |
| `pcie` (predefinito) | La GPU, leggendo i pesi via PCIe | Compressi con `--hz` | Identico al bit al modello in VRAM |
| `cpu` | La CPU, sui pesi BF16 | Dimensione BF16 piena | Stessi pesi, somme in un altro ordine |
| `cpu-hz` | La CPU, sui pesi codificati con Huffman | Circa il 70 % di BF16 | Stessi pesi, somme in un altro ordine |

Misurato su una RTX 3050 Laptop (PCIe 4.0 x8) con un i5-11400H e DDR4-3200 a doppio canale:

| Modello | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`, tutti i 28 strati spostati | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16, `--ctx 4096`, strati scelti da `--offload` | non misurato | 20.0 tok/s | 32.6 tok/s | non misurato |

**Leggere i numeri**

- 🔌 **La velocità dipende dai byte letti per token.** `pcie` è limitato dal collegamento PCIe, `cpu` dalla banda della RAM.
- 🐢 **`cpu-hz` è una nicchia.** Occupa tanta RAM quanto `pcie --hz` e qui è stato più lento, quindi vale la pena provarlo solo con un collegamento PCIe lento e una CPU veloce.
- 🧹 Chiudi gli altri programmi che caricano la CPU quando usi `cpu` e `cpu-hz`.

**Buono a sapersi**

- 📥 I prompt a blocchi girano sempre sulla GPU. Ogni matrice spostata viene copiata in VRAM una volta per blocco.
- 🎯 La lunghezza dei blocchi del prompt segue il formato dei pesi e la VRAM libera, e può cambiare gli ultimi bit dei logit. Imposta `AMAF_PREFILL_T` allo stesso valore in entrambe le esecuzioni per un confronto bit per bit.
- ⚡ `--spec`, `--mtp`, `--dflash` e `--parallel` richiedono `pcie`. Leggono i pesi spostati una volta sola per più token.
- 💾 Il caricamento si ferma con un errore se gli strati spostati lascerebbero meno di 1 GiB di RAM host libera (Linux).
- 🧱 Non disponibile con `--gpus`, `--variant`, pesi a 8 bit, SenseNova-Loop o Dory 2.0. Qwen4 MoE sposta invece i suoi esperti (`--expert-vram`, `--expert-cache`).

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ Metà della VRAM per i pesi: `--bit-split`

`--bit-split` taglia in due ogni peso BF16. Il segno, l'esponente e i 3 bit alti di mantissa restano in VRAM, con codifica entropica come in `--hz`. Gli altri 4 bit vanno nella RAM host bloccata.

> [!IMPORTANT]
> Questa è una modalità per la VRAM, non un rapporto di compressione migliore. I bit lasciano la GPU, non spariscono: VRAM e RAM host insieme contengono circa quanto `--hz` tiene nella sola VRAM. Se il modello ci sta con `--hz`, usa `--hz`: è più veloce.

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**Come funziona**

1. I pesi in VRAM, da soli, formano un modello troncato. Abbozza i token successivi (di norma 11).
2. Poi la GPU esegue il modello esatto su tutti insieme. Copia i bit bassi dalla RAM host in pezzi fino a 64 MiB di BF16 (di più se una matrice è più grande), li unisce ai bit in VRAM e scarta ogni pezzo dopo l'uso.
3. I token vengono tenuti fino al primo su cui il modello esatto non è d'accordo, e quello viene sostituito dalla scelta del modello esatto.

Ogni token viene dai pesi esatti, quindi l'output greedy è quello di una normale esecuzione BF16. Una bozza sbagliata costa solo tempo.

| Opzione | Predefinito | Significato |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | disattivato, `3` se senza valore | Che cosa resta in VRAM: i `3` o `4` bit alti di mantissa (`4` occupa più della metà della dimensione BF16 e qui è stato più lento), oppure una [griglia](#smaller-still---bit-split-grid): `grid`, `grid-small` |
| `--split-draft N` | `11` | Token abbozzati per controllo: 3, 7, 11, … 31 (solo `amafloat-run`) |

Misurato su una RTX 3050 Laptop 4 GB (PCIe 4.0 x8) con un i5-11400H. Media di 3 prompt, esecuzioni alternate. Il picco di VRAM riguarda l'intera GPU: pesi, cache KV, buffer e contesto CUDA.

**Qwen3-0.6B**, 160 token, pesi da 1136.8 MiB in BF16:

| Modalità | Pesi in VRAM | Picco di VRAM | Decodifica | Pesi e somme esatti |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | sì |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | sì |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **sì** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | sì |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | sì |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | no, somme in un altro ordine |

**Gemma 4 E2B**, 96 token, `--ctx 1024`, pesi da 4384 MiB in BF16 (non ci stanno in 4 GB):

| Modalità | Pesi in VRAM | Picco di VRAM | Decodifica | Pesi e somme esatti |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | sì |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **sì** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | sì |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | no, somme in un altro ordine |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | sì |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | no, somme in un altro ordine |

**Leggere i numeri**

- 🚀 **×2.2 rispetto a `--offload`.** A parità di picco di VRAM, `--bit-split` decodifica Qwen3-0.6B a 2.2 volte la velocità di `--offload` via PCIe, perché un solo viaggio sul bus serve fino a 12 token.
- 🎯 **La velocità segue la quota di bozze accettate**, quindi dipende dal testo: 77–89 % e 74–89 tok/s sui tre prompt di Qwen3, 80–97 % e 23–25 tok/s su Gemma 4.
- ⚖️ ***Limite onesto:*** spostare solo due o tre strati con `--offload-mode cpu` può essere più veloce, quando basta a far entrare il modello.
- 💾 **RAM host:** mezzo byte per peso, bloccato per tutta l'esecuzione: 284 MiB per Qwen3-0.6B, 1.1 GiB per Gemma 4 E2B. L'intero processo ha occupato circa 0.6–0.9 GiB e 1.5–1.6 GiB di RAM durante la decodifica, e fino a 1.2 GiB e 3.1 GiB durante il caricamento. Si ferma con un errore se resterebbe libero meno di 1 GiB (Linux).
- 🧮 **Buffer di controllo:** 103 MiB di VRAM per Qwen3-0.6B, 122 MiB per Gemma 4 E2B, in aggiunta ai pesi e inclusi nel picco. Crescono con la matrice più grande: 397 MiB con le matrici di Qwen2.5-7B.
- 📄 **Gemma 4:** l'embedding per strato (4.4 GiB in E2B) resta nel file `.safetensors` e viene letto una riga per token, perciò i pesi `.amaf` vengono rifiutati e un disco lento rallenta la decodifica.
- 🎲 **Server API:** `amafloat serve ./models/my-model --bit-split` funziona con campionamento, penalità, output strutturato, chiamate a strumenti, logprob e la cache delle conversazioni. Le risposte sono quelle del server BF16 per lo stesso seed. La bozza sceglie i token con una copia del campionatore e dei numeri casuali della richiesta, così la maggior parte dei tentativi va comunque a segno: Qwen3-0.6B ha dato 80 tok/s in greedy, 59–69 tok/s a temperatura 0.6 e 45 tok/s a 1.0 (BF16: 116–123).
- ⏱️ I token arrivano a raffiche fino a 12, e i prompt richiedono circa 1.4 volte il tempo di BF16.
- 🧱 **Ambito:** una GPU con il megakernel CUDA, modelli densi, nel server anche con `--parallel`. Tutto il resto si ferma con un errore: `--hz`, `--kvz`, `--offload`, `--gpus`, `--variant`, `--spec`, `--mtp`, `--dflash`, `--profile` e Qwen4 MoE (lì `--expert-cache` legge meno via PCIe).

<a id="smaller-still---bit-split-grid"></a>

### 🔬 Ancora più piccolo: `--bit-split grid`

`--bit-split grid` tiene in VRAM **circa il 34 % della dimensione BF16** invece del 44 %, e `grid-small` il 30–31 %. Entrambi decodificano più lentamente di `--bit-split 3` e occupano più RAM host, quindi usali quando il predefinito non ci sta.

- **In VRAM:** ogni peso arrotondato per difetto su una griglia con un solo passo per riga, una potenza di due vicina a 0.12 (`grid`) o 0.18 (`grid-small`) dell'RMS della riga. I bit alti della posizione sulla griglia sono codificati con Huffman, i 2 più bassi sono memorizzati così come sono.
- **Nella RAM host:** ciò che la griglia lascia fuori. Pochi bit per i pesi grandi, fino a 10 per quelli vicini a zero, in media 5.7 (`grid`) o 6.1 (`grid-small`) bit per peso. Insieme ridanno ogni combinazione BF16, compresi zeri, subnormali, Inf e NaN.
- **Il controllo è lo stesso:** la GPU ricostruisce i pesi BF16 esatti pezzo per pezzo, e sono loro a decidere ogni token.

> [!IMPORTANT]
> Questo non comprime meglio, sposta più bit nella RAM host. VRAM e RAM insieme contengono circa il 70 % della dimensione BF16, un po' più di quanto `--hz` tiene nella sola VRAM.

Misurato sullo stesso portatile, tutte le modalità alternate, media di 3 prompt. La RAM host è bloccata per tutta l'esecuzione.

**Qwen3-0.6B**, 160 token:

| Modalità | Pesi in VRAM | Picco di VRAM | RAM host | Decodifica | Bozze accettate | Caricamento |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**, 96 token, `--ctx 1024`:

| Modalità | Pesi in VRAM | Picco di VRAM | RAM host | Decodifica | Bozze accettate | Caricamento |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**, 96 token, `--ctx 1024`, pesi da 8859 MiB in BF16, più del doppio della memoria della scheda:

| Modalità | Pesi in VRAM | Picco di VRAM | RAM host | Decodifica | Bozze accettate | Caricamento |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | non ci sta | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**Leggere i numeri**

- 💾 Rispetto a `--bit-split 3`, `grid` risparmia 96 MiB di picco di VRAM su Qwen3-0.6B e 416 MiB su Gemma 4 E2B, al costo del 15–18 % della velocità.
- 💎 **8.7 GiB di pesi BF16 su una scheda da 4 GB.** Gemma 4 E4B decodifica a 10.0–11.1 tok/s con `grid`. `grid-small` risparmia 224 MiB di picco di VRAM, ma più bozze sono sbagliate: 8.4–11.3 tok/s. Entrambi hanno dato lo stesso testo su tutti e tre i prompt; non c'era un'esecuzione BF16 con cui confrontare, perché non ci sta.
- 🚀 Rispetto a `--offload` via PCIe è più di due volte più veloce con meno VRAM.
- 📏 Le dimensioni dei pesi di Gemma 4 includono le sue piccole matrici per strato, che le righe `--hz` e `--offload` della tabella precedente qui sopra non contano (58 MiB con `--hz`).
- ⏱️ **Dove va il tempo:** un controllo di Qwen3-0.6B copia via PCIe il 40 % di dati in più rispetto a `--bit-split 3` e impiega il doppio per ricostruire i pesi: 29 ms invece di 14, circa 40 GB di BF16 al secondo. Su Gemma 4 E2B sono 99 ms invece di 58.
- 📈 **RAM durante il caricamento:** il processo ha toccato un picco di 1.2 GiB per Qwen3-0.6B, 3.2 GiB per Gemma 4 E2B e 5.6 GiB per Gemma 4 E4B (`grid`), senza contare il file del modello mappato.
- 🧮 **Buffer di controllo:** 117 MiB di VRAM per Qwen3-0.6B, 136 MiB per Gemma 4 E2B, 187 MiB per Gemma 4 E4B, inclusi nel picco.

<a id="kv-rings"></a>

### 🛟 Contesti più lunghi: anelli KV

Gli strati con attenzione a finestra scorrevole leggono solo gli ultimi token (512 in Gemma 4 E4B). Su CUDA la loro cache KV è un anello: contiene la finestra e un blocco del prompt, qualunque sia `--ctx`. È attivo di norma, con qualsiasi formato dei pesi, per Gemma 4, Muse Glimmer, LFM3 e i modelli Mistral con una finestra.

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | Cache KV, intera | Cache KV, anelli | Picco di VRAM con gli anelli |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB, non ci sta | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB, non ci sta | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB, non ci sta | **618.5 MiB** | 3631 MiB (`grid-small`) |

**Leggere i numeri**

- 🎯 **Stesso output.** Token e logit sono identici al bit a quelli della cache intera a parità di lunghezza dei blocchi del prompt (`AMAF_PREFILL_T`), verificato su E4B oltre la fine dell'anello e su modelli sintetici di tutte e quattro le famiglie.
- 🚀 **Stessa velocità:** Gemma 4 E2B `--hz` decodifica a 37.1 tok/s con gli anelli e a 37.0 senza.
- 🐢 **I prompt lunghi sono lenti quando la VRAM è quasi piena.** Il blocco del prompt si riduce con la VRAM libera, e `--bit-split` copia i pesi una volta per blocco: E4B con `grid` legge un prompt a 124 tok/s con `--ctx 4096` e blocchi di al massimo 64, e a 33 tok/s con blocchi di 16. Le righe 20480 e 36864 sono state eseguite con un prompt corto: mostrano che il contesto ci sta, non la velocità con cui si riempie.
- 🗜️ **`--kvz` disattiva gli anelli.** Tiene compresso l'intero contesto, il che su questi modelli occupa più VRAM degli anelli quando il contesto è molto più lungo della finestra.
- 🔧 `AMAF_KV_RING=0` ripristina le cache intere. Gli anelli non si usano con `--gpus`, Vulkan o Metal.

<a id="bit-split-recurrent"></a>

### 🔁 Modelli ricorrenti e ciclici

`--bit-split` esegue anche LFM3, Qwen3.5, Nanbeige, SenseNova-Loop e Dory 2.0. Una bozza cambia gli stati ricorrenti di LFM3, Qwen3.5, SenseNova-Loop e Dory 2.0, perciò AmaFloat ne tiene una copia precedente alla bozza e, quando il controllo ha deciso, riesegue solo i token accettati. I modelli ciclici leggono la stessa matrice in ogni passaggio, e un controllo ne copia ogni volta i bit bassi via PCIe.

Media di 3 prompt, 160 token, `--ctx 1024`. **RTX 3050 Laptop 4 GB:**

| Modello | Modalità | Pesi in VRAM | Picco di VRAM | RAM host | Decodifica | Bozze accettate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LFM3-1.7B** | BF16 | 3296.7 MiB | 3527 MiB | – | 46.9 tok/s | – |
| | `--hz` | 2250.0 MiB | 2631 MiB | – | 57.6 tok/s | – |
| | **`--bit-split 3`** | **1425.8 MiB (43 %)** | **1769 MiB** | **824 MiB** | **31.9 tok/s** | 81 % |
| | `--bit-split grid` | 1163.7 MiB (35 %) | 1515 MiB | 1097 MiB | 28.3 tok/s | 86 % |
| **Qwen3.5-0.8B** | BF16 | 1434.1 MiB | 1735 MiB | – | 99.8 tok/s | – |
| | `--hz` | 988.6 MiB | 1351 MiB | – | 117.4 tok/s | – |
| | **`--bit-split 3`** | **630.0 MiB (44 %)** | **1063 MiB** | **359 MiB** | **68.2 tok/s** | 82 % |
| | `--bit-split grid` | 499.5 MiB (35 %) | 935 MiB | 492 MiB | 52.8 tok/s | 73 % |

**Tesla T4 16 GB** (Colab):

| Modello | Modalità | Pesi in VRAM | Picco di VRAM | RAM host | Decodifica | Bozze accettate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Dory 2.0 4B** | BF16 | 7665.8 MiB | 8053 MiB | – | 14.1 tok/s | – |
| | `--hz` | 5267.4 MiB | 5909 MiB | – | 10.7 tok/s | – |
| | **`--bit-split 3`** | **3350.9 MiB (44 %)** | **3993 MiB** | **1916 MiB** | **6.9 tok/s** | 80 % |
| | `--bit-split grid` | 2665.1 MiB (35 %) | 3321 MiB | 2631 MiB | 6.2 tok/s | 77 % |
| **Nanbeige4.3-3B** | BF16 | 7953.0 MiB | 8405 MiB | – | 18.6 tok/s | – |
| | `--hz` | 5435.6 MiB | 6133 MiB | – | 13.6 tok/s | – |
| | **`--bit-split 3`** | **3447.4 MiB (43 %)** | **4091 MiB** | **1988 MiB** | **7.1 tok/s** | 65 % |
| | `--bit-split grid` | 2619.5 MiB (33 %) | 3293 MiB | 2828 MiB | 6.9 tok/s | 60 % |
| **SenseNova-Loop 9B** | `--hz` | 11549.3 MiB | 12757 MiB | – | 9.1 tok/s | – |
| | **`--bit-split 3`** | **7280.3 MiB (43 %)** | **8575 MiB** | **4269 MiB** | **5.5 tok/s** | 88 % |
| | `--bit-split grid` | 5763.1 MiB (34 %) | 7107 MiB | 5942 MiB | 4.2 tok/s | 86 % |

**Leggere i numeri**

- 🎯 **Identico al bit:** 96 token greedy del primo prompt e tutti i loro logit coincidono con l'esecuzione BF16 su ogni modello e in entrambe le modalità. SenseNova-Loop è stato confrontato con `--hz`, perché i suoi pesi BF16 non ci stanno su una T4.
- 💾 **La VRAM è ciò che compri, la velocità è il prezzo.** La decodifica va al 37–68 % della velocità di BF16. La maggior parte del tempo va nelle bozze, non nel PCIe: 57 % di un giro per LFM3-1.7B sulla RTX 3050, circa 65 % per Dory 2.0 e Nanbeige sulla T4.
- 🧮 I **buffer di controllo** con le copie degli stati occupano 106–151 MiB sui modelli della 3050, 198–225 MiB su Dory 2.0 e Nanbeige e 424–466 MiB su SenseNova-Loop. Sono inclusi nel picco.

<a id="several-gpus"></a>

## 🔗 Dividere un modello tra GPU CUDA: `--gpus`

`--gpus` esegue un modello su più schede NVIDIA, per modelli più grandi di ciascuna di esse.

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

Gli stessi flag funzionano con `serve`, `amafloat-run` e `amafloat-serve`. Indica almeno due ordinali CUDA distinti in ordine di esecuzione, relativi a `CUDA_VISIBLE_DEVICES`. Di norma il motore divide in parti uguali gli strati consecutivi. Per schede diverse, indica un numero positivo di strati per GPU, con somma pari agli strati del modello. La prima GPU contiene l'embedding e gli eventuali pesi di output legati. Una testa di output non legata sta sull'ultima GPU, a meno che MTP non la richieda sulla prima. Ogni scheda ha bisogno anche di spazio per la propria cache e le proprie aree temporanee.

Per ogni token gli stadi vengono eseguiti in ordine. Questo aumenta la capacità e può aggiungere latenza di trasferimento. Usa `AMAF_GPU_HOST_COPY=1` per far passare i trasferimenti dalla RAM host. Per un confronto bit per bit con una sola GPU, imposta `AMAF_PREFILL=0` in entrambe le esecuzioni e usa GPU uguali. Vedi il [notebook Kaggle](../../../notebooks/amafloat_kaggle.ipynb) per un confronto delle tracce.

La pipeline CUDA supporta pesi BF16 e `--hz` con `--kvz` opzionale per modelli tipo Llama, Qwen3.5, SenseNova-Loop, LFM3, Muse Glimmer, Gemma 4 e Qwen4 MoE.

- 💎 **Gemma 4:** le righe KV condivise attraversano i confini tra GPU quando serve. Con `--kvz`, la divisione automatica tiene gli strati condivisi e le loro sorgenti KV sull'ultima GPU. Una divisione manuale deve fare lo stesso.
- 🔁 **Modelli ciclici** come Nanbeige e SenseNova-Loop: conta ogni strato fisico una sola volta in `--gpu-layers`. Ogni passaggio riusa i pesi e ha il proprio stato KV. Dory 2.0 gira su una sola GPU.
- 🧩 **Qwen4 MoE:** `--expert-vram` e `--reserve` valgono per GPU. Ogni stadio gestisce i propri esperti e la propria cache.

**Decodifica speculativa.** Usa `--spec` con gli eseguibili del motore per la decodifica speculativa con prompt lookup. Per esempio:

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

I modelli Qwen3.5 e SenseNova-Loop con pesi MTP possono usare `--mtp`. I modelli compatibili tipo Llama con pre-norm, più Muse Glimmer e Qwen4 (una GPU), possono usare `--dflash /path/to/draft` (CUDA o `--backend vulkan`; non Metal). Entrambi i metodi di bozza usano la prima GPU e richiedono `--kvz` disattivato. Gemma 4 ha un proprio modello di bozza: `--assistant /path/to/gemma-4-E2B-it-assistant` (CUDA, una GPU; BF16 o `--hz`). Su più GPU, i modelli ciclici e MTP elaborano i prompt un token alla volta.

L'esecuzione su più GPU esclude i pesi a 8 bit, la profilazione per operazione e `--no-mega`.

<details>
<summary><b>Test per chi contribuisce</b></summary>

Per controllare la verifica speculativa e il ripristino da un checkout CUDA, esegui i test sintetici di Gemma 4 e dei modelli ciclici. Usano i dispositivi CUDA 0 e 1 quando sono disponibili. Con una sola GPU provano entrambi gli stadi sullo stesso dispositivo, quindi controlla gli ordinali stampati.

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

Per Qwen4 MoE, imposta `AMAF_TEST_MODEL` sul percorso assoluto di un piccolo checkpoint BF16 ed esegui `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture` con `AMAF_PREFILL=0`. Il modello di riferimento deve stare su una sola GPU con gli esperti spostati nella RAM host.

</details>

---

# 🗜️ Parte 3 · Lavorare con i file

<a id="codec-commands"></a>

## 📦 Comandi del codec

Questi comandi lavorano direttamente sui file locali e non richiedono una GPU. `compress`, `decompress`, `check` e `info` accettano anche una cartella di shard.

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> Conserva l'originale finché `verify` non è andato a buon fine.

`verify` confronta con l'originale. `check` decodifica il file e controlla i checksum dei tensori, se presenti. Usa `amafloat bench model.safetensors` per il confronto delle GEMV su CPU.

Per un modello che è una piccola modifica di un altro, `--base` memorizza solo la differenza (file singoli; la base serve per decodificare):

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 Ricerca di pattern

`amafloat scan` cerca struttura che la codifica senza perdita possa sfruttare, nei modelli `.gguf`, `.safetensors` e `.amaf`, e conta il risparmio netto di VRAM in byte. Non modifica mai il modello.

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only` codifica i pesi, li decodifica e conta il risparmio, senza la ricerca statistica. Un semplice `scan` fa lo stesso e cerca anche pattern che potrebbero servire a codec futuri.

Il riferimento di VRAM segue l'impostazione effettiva `tie_word_embeddings` del `config.json` adiacente, con gli stessi valori predefiniti del motore. Senza questi metadati ogni tensore salvato conta separatamente. Byte uguali di embedding e testa di uscita sono un'ulteriore possibilità di deduplicazione su disco; l'uguaglianza da sola non implica VRAM condivisa. Il report JSON registra questa ipotesi in `detectorConfig.allocationPolicy`.

| Stato | Che cosa significa |
| :--- | :--- |
| `encoded` | Ogni tensore è stato codificato e decodificato bit per bit sulla CPU |
| `measured` | Con `--gpu`: anche decodificato e confrontato sulla GPU, e il contatore di memoria libera del driver mostra almeno il 90 % del risparmio calcolato su un campione fino a 1 GiB |
| `potential` | Struttura con un risparmio stimato e ancora senza codec: elencata a parte, mai sommata al totale della VRAM |
| `disk` | Risparmia solo dimensione del file, per esempio salvando una sola volta i byte uguali di embedding e `lm_head`; la condivisione a runtime è determinata a parte |

> [!NOTE]
> È uno strumento di ricerca: nessun runtime usa ancora questi codec per l'inferenza, e una rappresentazione più piccola può richiedere più tempo per la decodifica.

### 🧩 Codec che contano nel totale della VRAM

| Codec | Che cosa fa |
| :--- | :--- |
| `shared_dict` | Un dizionario comune per i tensori F32 con lo stesso ruolo nei vari strati |
| `block_huffman` | Tabelle di Huffman condivise tra tensori dello stesso tipo |
| `block_rans` | Sistemi numerici asimmetrici a intervalli (rANS) con un contesto per gruppo di pesi |
| `lo_given_hi` | I cinque bit alti di ogni byte basso non compresso di un tensore BF16 `.amaf`, con una tabella scelta dal byte alto |

### 🔭 Pattern segnalati come potenziali

| Pattern | Che cosa cerca |
| :--- | :--- |
| `row_formula` | Righe o colonne che sono una breve somma pesata di altre, come la stessa dimensione nelle due teste di query di un gruppo GQA. Misurato su posizioni su cui la formula non è stata adattata, meno i suoi coefficienti. Per questo la scansione di un modello da 0.6B richiede circa tre minuti |
| `head_pair` | La stessa struttura controllata direttamente: nell'attenzione con query raggruppate, le teste `2i` e `2i+1` hanno righe simili di `q_proj` e colonne simili di `o_proj`, quindi si memorizza solo una scala per riga e nessun indice |
| `prev_layer` | Ogni tensore dallo stesso tensore dello strato inferiore (`a · previous + b`), contando solo ciò che si risparmia oltre alla previsione con la media: i pesi delle LayerNorm si seguono l'un l'altro |
| `neuron_link` | Matrici MLP abbinate neurone per neurone (riga `i` di `gate_proj` e `up_proj`, colonna `i` di `down_proj`), con ogni vettore previsto da quelli decodificati prima |

Sui tensori in virgola mobile (safetensors e GGUF), sui tensori GGUF quantizzati e sulle sezioni memorizzate dei tensori `.amaf`, la scansione esegue anche i rilevatori di AmaBits e confronta i tensori tra loro (duplicati, coppie correlate, fasce di righe simili). ID e conteggi di byte coincidono con la scansione profonda di AmaBits. `row_formula` non viene da AmaBits.

<details>
<summary><b>Sotto il cofano: dettagli dei codec e che cosa includono i numeri</b></summary>

- **`block_huffman`** confronta tabelle di Huffman di varie dimensioni a lunghezza limitata con la memorizzazione a larghezza fissa per ogni campo. Q2_K codifica il minimo del super-blocco separatamente dalla sua scala. Q4_K e Q5_K codificano coppie adiacenti usando il punto zero ricavato dalle scale e dai minimi di ogni gruppo. Le sotto-scale di Q3_K e i pesi di Q6_K vengono ricomposti dai piani di bit separati e codificati a coppie. Per BF16 e F16 non impacchettati, quattro bit del byte alto scelgono una tabella per il byte basso.
- **`block_huffman` su TQ1_0:** per i blocchi canonici con un numero fisso di zeri, ordina le posizioni degli zeri su tutti i 256 trit insieme. Con 84 zeri, due blocchi usano 803 bit compresi i segni, più le scale. Ogni flusso riparte con una scala FP16 codificata in modo indipendente e memorizza le scale successive come differenze delle loro combinazioni di bit.
- **`block_rans`:** per Q4_0, Q5_0, Q8_0, Q4_K e Q5_K registra la posizione del primo codice estremo in ogni gruppo di 32 pesi, con un caso esplicito per i gruppi che non ne hanno. Le posizioni prima e dopo usano distribuzioni diverse. Q6_K usa la scala del suo sotto-blocco. Per BF16, F16, I8 e FP8, il codificatore classifica gruppi di 256 valori per grandezza media e memorizza la classe nel flusso.
- **Un risultato per tipo.** Dove girano entrambi i codec a blocchi, lo scanner li verifica entrambi e conta solo il più piccolo. La GPU decodifica il codec scelto per ogni tipo.
- **Tutto viene contato.** Le metriche JSON `huffmanBytes` e `ransBytes` includono tabelle, offset, allineamento e riempimento. La lunghezza del flusso è di 16 blocchi per Q2_K e Q3_K, 32 da Q4_K a Q6_K, 128 per le altre quantizzazioni supportate e 2048 valori per gli scalari. I pezzi sono al massimo di 32 MiB. Tutti i tipi di blocco condividono una finestra di decodifica fino a 8 MiB, inclusa in `summary.vramNetBytes` e `summary.vramNetPct`. Il campione su GPU misura i buffer memorizzati separatamente dalla finestra.
- **Non contato due volte.** I tensori F32 che contengono solo valori BF16 o FP16 sono esclusi da `shared_dict`: AmaFloat li memorizza già come pesi a 16 bit. I tensori identici vengono memorizzati una sola volta da `compress`. Gli altri dtype vengono saltati.

</details>

---

# 🛠️ Parte 4 · Compilare e riparare

<a id="source-builds"></a>

## 🔨 Compilazione dai sorgenti

### 🌋 Vulkan

Installa Rust e `glslc`, poi esegui questi comandi dalla radice del repository.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ Megakernel CUDA

Installa il toolkit CUDA e un driver che ne supporti la versione. Vedi le [istruzioni di compilazione CUDA](serving.md#2-build), con la configurazione per Windows e la build separata per [GTX 10xx / P100](older-gpus.md). Compila la CLI e il motore con le loro feature predefinite.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

L'[integrazione in mistral.rs](README.md#mistralrs), separata, usa un proprio eseguibile. Nel workspace di integrazione `mistral.rs-amafloat`, compila con CUDA e senza Flash Attention.

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 Risoluzione dei problemi

| Sintomo | Soluzione |
| :--- | :--- |
| **No matching distribution** | Controlla il sistema operativo e l'architettura della CPU. Su Linux, `ldd --version` mostra la versione di glibc. Per altri ambienti, [compila dai sorgenti](#source-builds) |
| **GPU check failed** | Esegui `amafloat doctor` e controlla il driver Vulkan. Le wheel di PyPI usano Vulkan anche sulle GPU NVIDIA. `--backend` può scegliere solo un backend compilato nel motore installato |
| **Memoria esaurita** | Prova `amafloat run owner/model --ctx 1024`, o un modello più piccolo. Con una build CUDA, vedi la [Parte 2](#fit-a-bigger-model) |
| **Contesto pieno** | Usa `/clear`, o aumenta `--ctx` se la memoria lo permette. Lo stesso flag funziona con `serve` e `benchmark` |
| **Eseguibile mancante** | Tieni insieme i tre eseguibili. Per un'installazione con pip, attiva l'ambiente in cui hai installato il pacchetto |

Qualcos'altro? [Apri una issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) con l'output completo.

---

⬅️ [Panoramica](README.md) · [🌐 Tutte le lingue](../README.md) · [Server](serving.md) ➡️
