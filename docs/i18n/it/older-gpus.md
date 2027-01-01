🌐 [English](../../../docs/older-gpus.md) · [Русский](../ru/older-gpus.md) · [简体中文](../zh-CN/older-gpus.md) · [日本語](../ja/older-gpus.md) · [한국어](../ko/older-gpus.md) · [Español](../es/older-gpus.md) · [Português (Brasil)](../pt-BR/older-gpus.md) · [Français](../fr/older-gpus.md) · [Deutsch](../de/older-gpus.md) · **Italiano** · [Türkçe](../tr/older-gpus.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · [Server](serving.md) · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · **GPU più vecchie** · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../older-gpus.md), fa fede l'originale.

---

# 🕰️ GPU vecchia, pesi a piena precisione: GTX 10xx, P100 e compagnia

**La tua GTX 1060 non ha ancora finito.** Su una scheda da 3, 6 o 8 GB, un terzo di VRAM in meno è la differenza tra *memoria esaurita* e un modello che gira. AmaFloat ti restituisce quel terzo **senza quantizzare nulla**: i pesi restano compressi senza perdita sulla GPU, e le risposte sono uguali a BF16, bit per bit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/older-gpus-vram-dark.svg">
  <img src="../../assets/older-gpus-vram-light.svg" alt="VRAM totale di BF16 e AmaFloat --hz rispetto alla dimensione della scheda: LFM3-1.7B sta in una scheda da 3 GB e Phi-3.5-mini in una da 8 GB solo con --hz" width="900">
</picture>

**Inizio:** [Trova la tua scheda](#find-your-card) · [Che cosa ci sta](#what-fits) · [Avvio in due minuti](#vulkan) · [CUDA su Pascal](#cuda) · [Fermi, con OpenGL](#opengl)

**Poi:** [Segnala la tua scheda](#report) · [Risoluzione dei problemi](#troubleshooting) · [ComfyUI](#comfyui) · [Sotto il cofano](#under-the-hood)

> [!IMPORTANT]
> ✅ **Gira su una vera GTX 1080.** Una segnalazione della community su Linux ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)) ha ottenuto lo stesso testo con BF16, `--hz` e `--spec`, e funziona anche l'elaborazione rapida del prompt. Restano da provare Windows, la P100 e ComfyUI su queste schede. Ne hai una? [Quattro comandi](#report) aiutano chi viene dopo.

---

<a id="find-your-card"></a>

## 🔍 Trova la tua scheda

| La tua GPU | Famiglia | ⚡ Megakernel CUDA | 🌋 Vulkan |
| :--- | :--- | :--- | :--- |
| **GTX 16xx, RTX 20xx e successive**, T4 | Turing+ · `sm_75+` | ✅ [build normale](serving.md#2-build) | ✅ `pip install amafloat` |
| **Titan V, V100** | Volta · `sm_70` | 🧪 build normale con CUDA 12 | 🧪 provalo |
| **GTX 1050 – 1080 Ti**, Titan Xp, P4, P40, P100 | Pascal · `sm_60` / `sm_61` | ✅ [**build Pascal**](#cuda) | 🧪 provalo |
| **GTX 750 Ti, 9xx** | Maxwell · `sm_5x` | — | 🧪 provalo |
| **GTX 6xx / 7xx**, GT 730 (GK208) | Kepler · `sm_3x` | — | 🎲 [se il driver lo permette](#vulkan) |
| **GTX 4xx / 5xx**, GT 730 (GF108) | Fermi · `sm_2x` | — | — nessun driver Vulkan, ma ✅ [**OpenGL**](#opengl) |

✅ misurato · 🧪 dovrebbe funzionare, nessuno ha ancora segnalato un'esecuzione · 🎲 un azzardo

Sì, la GT 730 compare due volte: due chip diversi sono stati venduti con lo stesso nome. Per vedere quale famiglia hai:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv     # 6.1 means sm_61, Pascal
```

<a id="what-fits"></a>

## 🎒 Che cosa ci sta

| La tua scheda | Modello | BF16 | AmaFloat `--hz` | |
| :--- | :--- | ---: | ---: | :--- |
| **2–3 GB** · GTX 1050, 1060 3 GB | Qwen3-0.6B | 1672 MiB | **1320 MiB** | spazio per una chat più lunga |
| | Qwen3.5-0.8B | 1640 MiB | **1192 MiB** | spazio per una chat più lunga |
| **3 GB** · GTX 1060 3 GB | **LFM3-1.7B** | 3496 MiB ❌ | **2440 MiB** ✅ | **solo con AmaFloat** |
| **4–6 GB** · GTX 1050 Ti, 1060 6 GB | **Gemma 4 E2B** | 4384 MiB solo per i pesi | **3144 MiB** ✅ | su 4 GB **solo con AmaFloat** |
| **8 GB** · GTX 1070, 1080 | Phi-4-mini | 8050 MiB, fino all'orlo | **5938 MiB** ✅ | 2 GB d'avanzo |
| | **Phi-3.5-mini** | 9042 MiB ❌ | **6930 MiB** ✅ | **solo con AmaFloat** |
| **16 GB** · P100 | **Qwen2.5-7B** | memoria esaurita | **10344 MiB** ✅ | **solo con AmaFloat** |

**Leggere i numeri**

- 💾 **Il risparmio viaggia con te.** I pesi hanno esattamente la stessa dimensione su qualsiasi GPU, quindi questi totali, misurati su una RTX 3050 e una T4, sono una buona guida per la tua scheda. Lascia un po' di spazio per il desktop se usa la stessa GPU.
- 🏎️ **Qui una scheda vecchia non è una scheda lenta.** Nella decodifica conta soprattutto la velocità della memoria, e una GTX 1060 6 GB ha sulla carta **192 GB/s**, alla pari con la RTX 3050 Laptop (~172 GB/s misurati) su cui facciamo i benchmark.
- ⚖️ ***Limite onesto:*** anche spacchettare i pesi richiede calcolo, e Pascal ne ha meno. Su alcune GPU `--hz` è più lento di BF16 quando ci stanno entrambi. Una GTX 1080 limitata a 130 W esegue LFM3-1.7B a **69.7 tok/s** con `--hz` contro 62.5 in BF16, e Qwen3-0.6B a 139.9 contro 143.2, oppure **273 con `--hz --spec`** ([#52](https://github.com/AmaLS367/AmaFloat/issues/52)).

<a id="vulkan"></a>

## 🌋 Avvio in due minuti: Vulkan

Niente Rust, niente toolkit CUDA, niente da compilare. **Prova prima questo:**

```bash
pip install amafloat
amafloat doctor                  # does it see your card?
amafloat run Qwen/Qwen3-0.6B     # chat
```

<details>
<summary><b>Hai qualcosa di più vecchio di Pascal? Controlla prima il driver</b></summary>

AmaFloat richiede Vulkan 1.2 con queste funzionalità impostate su `true`, e subgroup da 32:

```bash
vulkaninfo | grep -E 'deviceName|apiVersion|shaderInt64|bufferDeviceAddress |scalarBlockLayout|storageBuffer16BitAccess|subgroupSize '
```

Su Linux `vulkaninfo` si trova nel pacchetto `vulkan-tools`.

</details>

<a id="cuda"></a>

## ⚡ Piena potenza: il megakernel CUDA su Pascal

Vuoi `--mtp` e il megakernel? NVIDIA ha tolto Pascal da CUDA 13, ma **CUDA 12 compila ancora per Pascal**, e noi pure.

**Ti servono:** [Rust](https://rustup.rs), un toolkit CUDA **12.4–12.9** e un driver NVIDIA che lo supporti (la serie 580 è l'ultima per Pascal).

### 🐧 Linux

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
AMAF_PTX_ARCH=60 CUDA_COMPUTE_CAP=70 CUDARC_CUDA_VERSION=12060 \
  cargo build --release -p amafloat-cli -p amafloat-engine
```

Questo vale per CUDA 12.6. Con 12.4 scrivi `12040`, con 12.8 `12080`. Il toolkit è in un posto insolito? Aggiungi `CUDA_ROOT=/path/to/cuda`.

<a id="windows"></a>

### 🪟 Windows

**Installa prima:**

- 🧰 [Visual Studio 2022 Build Tools](https://aka.ms/vs/17/release/vs_BuildTools.exe) con **Desktop development with C++**
- 🦀 [Rust](https://rustup.rs), [Git](https://git-scm.com) e Python
- 🟩 [CUDA Toolkit 12.6](https://developer.nvidia.com/cuda-toolkit-archive), **non 13**. Scegli *Custom* e deseleziona il driver se il tuo è più recente

Poi apri **x64 Native Tools Command Prompt for VS 2022** dal menu Start (non PowerShell):

```bat
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat

set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
set "CUDA_ROOT=%CUDA_PATH%"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "NVCC_APPEND_FLAGS=-allow-unsupported-compiler"
set "AMAF_PTX_ARCH=60"
set "CUDA_COMPUTE_CAP=70"
set "CUDARC_CUDA_VERSION=12060"

nvcc --version
cargo build --release -p amafloat-cli -p amafloat-engine
```

`nvcc --version` dovrebbe dire 12.6. La prima compilazione richiede un po', quindi metti su il caffè. ☕

> [!NOTE]
> 🧪 **Territorio da doppi pionieri.** Né questa build né il megakernel su Windows + Pascal sono ancora stati provati. Il megakernel richiede un *cooperative launch*, e non sappiamo se il driver Windows lo permetta su queste schede. Se rifiuta, [diccelo](#report). Il [motore Vulkan](#vulkan) non ne ha bisogno.

> [!TIP]
> **Tieni questa build per Pascal.** Gira anche sulle schede più recenti, solo più lentamente: di circa il 5 % su una RTX 3050 (Qwen3-0.6B `--hz`) e del 16–18 % con `--spec`. Loro meritano la [build normale](serving.md#2-build).

<details>
<summary><b>Niente Rust su quel vecchio PC? Compila su un altro con Docker</b></summary>

```bash
scripts/build_colab.sh --pascal      # → target/colab-pascal/amafloat-<commit>-pascal.tar.gz
```

Copia l'archivio ed estrailo. Al vecchio PC servono solo il suo driver e le librerie CUDA 12, nessun compilatore.

</details>

<a id="opengl"></a>

## 🧟 Né Vulkan né CUDA? OpenGL

Qui, per Fermi, scrivevamo «è ora di riposare». Poi una **GT 730 da 2 GB** (GF108, un chip del 2010) ha eseguito
SmolLM2-135M in piena precisione BF16 a **18 tok/s**, con il driver open source incluso in Linux.

Il motore OpenGL richiede **Linux e OpenGL 4.3**. Niente toolkit, niente driver proprietario, niente compilatore di shader:

```bash
cargo build --release -p amafloat-engine --no-default-features --features opengl --bin amafloat-run --bin amafloat-serve

hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir models/smollm2-135m
target/release/amafloat-run --backend opengl --model models/smollm2-135m --chat --prompt "Why is the sky blue?"
```

| GT 730 (GF108, 2 GB DDR3, nouveau), SmolLM2-135M-Instruct | Prompt | Generazione |
| :--- | ---: | ---: |
| Chat breve (16 token in ingresso) | 46 tok/s | **17.8 tok/s** |
| Prompt lungo (713 token in ingresso) | 45 tok/s | **13.4 tok/s** |

**Come leggere i numeri**

- 🐌 **La scheda non andava nemmeno a piena velocità.** nouveau la lascia a 405 MHz dei suoi 700, e non l'abbiamo cambiato.
- 🧩 **Che cosa esegue:** modelli tipo Llama con pesi BF16 (Llama, SmolLM2, Mistral, Qwen2, Qwen3), da `.safetensors` o
  `.amaf`, in `amafloat-run` e `amafloat-serve`.
- ⚖️ ***Limite dichiarato:*** i pesi stanno **non compressi** in VRAM. Qui non ci sono `--hz`, `--kvz` né decodifica speculativa:
  `.amaf` fa risparmiare solo disco. Su tutto ciò che ha Vulkan, usa [Vulkan](#vulkan).
- 🎯 **Verificato contro la CPU:** in 32 passi sul modello reale i logit differiscono al massimo di 0.38, e il token più probabile cambia
  solo dove due erano quasi pari. Gli stessi test passano su una RTX 3050 e una Intel UHD.

Più GPU? Scegline una con `--device N`. `AMAF_GL_PROFILE=1` mostra dove va il tempo.

<a id="report"></a>

## 🏁 Segnala la tua scheda: quattro comandi

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

P="$(printf 'The history of computing began long before electronics. %.0s' {1..30})"
run() { target/release/amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos --prompt "$P" "$@"; }

nvidia-smi
run                        # 1️⃣ plain BF16
run --hz                   # 2️⃣ compressed weights
run --hz --spec            # 3️⃣ compressed + speculative decoding
AMAF_PREFILL=0 run --hz    # 4️⃣ the prompt token by token
```

<details>
<summary><b>🪟 Lo stesso su Windows</b></summary>

Nella finestra del prompt dei comandi in cui hai compilato:

```bat
pip install -U huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3-0.6b

set "P=The history of computing began long before electronics. People used tables, gears and looms to calculate. Then came relays, vacuum tubes and transistors, and every step made machines smaller and faster."
set "R=target\release\amafloat-run --model models/qwen3-0.6b --ctx 1024 --max-tokens 100 --ignore-eos"

nvidia-smi
%R% --prompt "%P%"
%R% --prompt "%P%" --hz
%R% --prompt "%P%" --hz --spec
set "AMAF_PREFILL=0"
%R% --prompt "%P%" --hz
```

</details>

- 🎯 **1, 2 e 3 stampano lo stesso testo?** È l'assenza di perdita all'opera, e la tua GTX passa da 🧪 a ✅.
- 🔁 **4 differisce di una parola o due?** Va bene: somma gli stessi numeri in un altro ordine.
- 🚨 **Frasi senza senso, o due esecuzioni identiche che non concordano?** Hai trovato un vero bug di Pascal. È quello che ci interessa di più.

**[📬 Apri una issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose)** con l'intero output, sia che abbia volato sia che si sia schiantato. Entrambi fanno avanzare questa pagina.

<a id="troubleshooting"></a>

## 🛠️ Risoluzione dei problemi

<details>
<summary><b>Se qualcosa va storto</b></summary>

| Messaggio | Soluzione |
| :--- | :--- |
| `... is sm_61, this build needs sm_75+` | È la build normale. Ricompila con `AMAF_PTX_ARCH=60` e CUDA 12. |
| `nvcc cannot target sm_60, use a CUDA 12 toolkit` | `nvcc` viene da CUDA 13. Fai puntare `CUDA_ROOT` a un toolkit CUDA 12. |
| `the NVIDIA driver is older than the CUDA toolkit` | Aggiorna il driver (fino alla serie 580) o prendi una CUDA 12 più vecchia. |
| `batched prefill off (...)` | Le risposte restano corrette, i prompt lunghi sono solo più lenti. Faccelo sapere: vogliamo capire se Pascal si comporta così. |
| `--dflash` si ferma con un errore cuBLAS | Stessa causa. `--spec` non ne ha bisogno. |
| `need ... shared bytes per block, device limit ...` | La MLP di questo modello è troppo larga per la scheda in BF16. Prova `--hz`: impacchetta quell'input in metà dello spazio. |
| `NOT_SUPPORTED` alla prima esecuzione su Windows | Il driver potrebbe non permettere i cooperative launch su questa scheda. Usa [Vulkan](#vulkan) e segnalacelo, per favore. |
| `--engine candle` fallisce | È previsto, richiede `sm_70`. Il motore predefinito è comunque quello veloce. |

</details>

<a id="comfyui"></a>

## 🎨 ComfyUI su una GTX 10xx

Anche immagini: le wheel di `amafloat-torch` **dalla 0.2.1** sono compilate per `sm_60`, quindi una sola wheel copre tutto da Pascal in su. PyTorch stesso deve ancora supportare la tua scheda, perciò scegli la sua build CUDA 12.6. Nessuno ha ancora segnalato una prova di ComfyUI su Pascal.

👉 [Installa i nodi](comfyui.md#-install)

<a id="under-the-hood"></a>

## 🔬 Sotto il cofano: che cosa serviva a Pascal

- 🚦 **Un nuovo semaforo.** Il megakernel è un unico lungo programma GPU i cui blocchi si aspettano a vicenda dopo ogni passo. Le GPU più recenti hanno istruzioni speciali per questo; su Pascal ci pensano barriere di memoria e un contatore atomico.
- 🧠 **Cache che non si parlano.** Su Pascal la cache L1 di un core non si accorge di ciò che un altro core ha appena scritto, quindi un blocco potrebbe leggere in silenzio un valore vecchio e rispondere cose senza senso. La build Pascal legge questi dati dalla L2 condivisa. I pesi non cambiano mai, quindi mantengono la via veloce.
- 🧮 **Fidarsi, ma verificare.** L'elaborazione veloce dei prompt si appoggia a un prodotto di matrici BF16 di cuBLAS. Su Pascal il motore ne prova prima uno minuscolo e controlla la risposta; se è sbagliata o manca, i prompt vanno token per token.
- 🤖 **Continua a funzionare.** La CI compila e assembla ogni kernel per `sm_60`, così una modifica per le GPU nuove non può rompere in silenzio la build per quelle vecchie.

---

⬅️ [ComfyUI](comfyui.md) · [🌐 Tutte le lingue](../README.md) · [Quantizzazione nascosta](hidden-quantization.md) ➡️
