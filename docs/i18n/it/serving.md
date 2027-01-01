🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · [简体中文](../zh-CN/serving.md) · [日本語](../ja/serving.md) · [한국어](../ko/serving.md) · [Español](../es/serving.md) · [Português (Brasil)](../pt-BR/serving.md) · [Français](../fr/serving.md) · [Deutsch](../de/serving.md) · **Italiano** · [Türkçe](../tr/serving.md)

[Panoramica](README.md) · [Riga di comando](cli.md) · **Server** · [Diffusione](diffusion.md) · [ComfyUI](comfyui.md) · [GPU più vecchie](older-gpus.md) · [Quantizzazione nascosta](hidden-quantization.md) · [Qualsiasi larghezza di bit e 8 bit](varbit-and-8bit.md) · [Benchmark dei modelli](model-benchmarks.md) · [Benchmark della comunità](community-benchmarks.md)

> Questa pagina è una traduzione. Se differisce dall'[originale in inglese](../../serving.md), fa fede l'originale.

---

# 🛰️ Servire i modelli AmaFloat con le API OpenAI, Ollama e Anthropic

`amafloat-serve` esegue un modello sul motore AmaFloat (megakernel CUDA, Vulkan o Metal) e lo espone via HTTP con tre API contemporaneamente: OpenAI (`/v1/chat/completions`), Ollama (`/api/chat`) e Anthropic (`/v1/messages`). Lo può usare qualsiasi client che ne parli una: Unsloth Studio, Open WebUI, i pacchetti Python `openai`, `ollama` e `anthropic`, `curl` e altri.

> [!NOTE]
> I pesi restano compressi senza perdita in VRAM (`--hz`). Gli output sono uguali a BF16 bit per bit, in circa 2/3 della memoria.

- 📋 [1. Requisiti](#1-requirements)
- 🔨 [2. Compilazione](#2-build)
- 📥 [3. Procurarsi un modello](#3-get-a-model)
- 🚀 [4. Avviare il server](#4-start-the-server)
- ✅ [5. Controllare che funzioni](#5-check-that-it-works)
- 🦥 [6. Collegare Unsloth Studio](#6-connect-unsloth-studio)
- 🔌 [7. Altri client](#7-other-clients)
- 🌐 [8. Accesso da un'altra macchina](#8-access-from-another-machine)
- 📖 [9. Riferimento API](#9-api-reference)
- ⚠️ [10. Limitazioni](#10-limitations)
- 🛠️ [11. Risoluzione dei problemi](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. Requisiti

**La via più rapida (senza toolkit CUDA né Rust):** installa il pacchetto PyPI (`pip install amafloat`) o scarica uno ZIP da [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) (Windows x64 e Linux x86-64 glibc 2.39+, driver Vulkan 1.2 su AMD / Intel / NVIDIA, più `curl`) ed esegui `amafloat serve owner/model` — vedi [la guida alla CLI](cli.md).

**Per compilare dai sorgenti** (necessario per il megakernel CUDA, `--mtp` o Metal su macOS):

- **CUDA (NVIDIA):** Turing o più recente (`sm_75+`: T4, RTX 20xx–50xx, A10, A100, L4, H100, ...), toolkit CUDA (12.x o 13.x) con un driver adatto (`nvidia-smi`), Linux o Windows. GTX 10xx e P100: vedi [GPU NVIDIA più vecchie](older-gpus.md).
- **Vulkan (AMD / Intel / NVIDIA):** driver Vulkan 1.2 e `glslc` (shaderc / Vulkan SDK).
- **Metal (Apple Silicon):** macOS con Metal 3, `glslc` e `spirv-cross` (`brew install shaderc spirv-cross`; non ancora eseguito su hardware Apple).
- **Solo CPU / mock:** nessun toolkit GPU necessario (`--no-default-features`).
- **Rust:** installalo con [rustup](https://rustup.rs).

<a id="2-build"></a>

## 🔨 2. Compilazione

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

Questo crea tre eseguibili in `target/release/`:

| Eseguibile | Scopo |
| :--- | :--- |
| `amafloat` | Chattare, scaricare modelli, avviare il server, comprimere `.safetensors` in `.amaf` ([guida](cli.md)) |
| `amafloat-run` | Eseguire un singolo prompt dalla riga di comando (velocità, VRAM, perplexity) |
| `amafloat-serve` | Il server (API OpenAI, Ollama e Anthropic) |

Il toolkit CUDA viene rilevato automaticamente da `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH` o dai percorsi standard (`.cargo/config.toml` imposta solo `CUDA_COMPUTE_CAP` e `CUDARC_CUDA_VERSION`). Su Windows con CUDA 13+, compila da un prompt Visual Studio x64 Native Tools (`vcvars64.bat`) con `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` (richiesto da `candle-kernels`), e aggiungi `<CUDA>\bin\x64` a `PATH` se esegui il `.exe` compilato direttamente, fuori da `cargo run`.

**GTX 10xx o P100?** Richiedono una build propria con CUDA 12: vedi [GPU NVIDIA più vecchie](older-gpus.md).

La prima compilazione richiede un po' di tempo, soprattutto per i kernel CUDA di candle. Su una macchina con 2 core ci vogliono circa 25 minuti.

<a id="3-get-a-model"></a>

## 📥 3. Procurarsi un modello

**Opzione A: un modello già pronto.** La [raccolta AmaFloat](https://hf.co/collections/AmaLS367/amafloat) su Hugging Face contiene modelli già compressi in `.amaf`, con configurazione e tokenizer:

```bash
pip install -U "huggingface_hub[hf_xet]"
hf download AmaLS367/Qwen3.5-0.8B-AmaFloat --local-dir models/Qwen3.5-0.8B-AmaFloat
```

- `AmaLS367/SmolLM2-360M-Instruct-AmaFloat`
- `AmaLS367/Qwen2.5-0.5B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-0.6B-AmaFloat`
- `AmaLS367/Qwen3.5-0.8B-AmaFloat`
- `AmaLS367/LFM3-1.7B-AmaFloat`
- `AmaLS367/gemma-4-E2B-it-AmaFloat`
- `AmaLS367/Nanbeige4.3-3B-AmaFloat`
- `AmaLS367/Phi-4-mini-instruct-AmaFloat`
- `AmaLS367/Phi-3.5-mini-instruct-AmaFloat`
- `AmaLS367/Qwen2.5-7B-Instruct-AmaFloat`
- `AmaLS367/Qwen3-8B-AmaFloat`
- `AmaLS367/Qwen3.5-9B-AmaFloat`
- `AmaLS367/SenseNova-Loop-9B-AmaFloat` (richiede AmaFloat 0.3.0)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat` (richiede AmaFloat 0.3.0 compilato dai sorgenti con CUDA)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat` (circa 38 GB di VRAM)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat` (MoE, 76 GB: gli esperti che non stanno in VRAM girano dalla RAM host)

Con `--hz` i pesi occupano circa 2/3 della loro dimensione BF16, più o meno 1.35 GB di VRAM per miliardo di parametri. Lascia circa 1 GB in più per la cache KV e i buffer. Qwen4-35B-A3B fa eccezione: con tutti gli esperti nella RAM host occupa 4129 MiB di VRAM più il contesto CUDA, e la RAM host contiene gli esperti che non ci stanno (fino a 44920 MiB, vedi [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)).

**Opzione B: comprimere un modello da soli.** Scarica il modello BF16 originale, poi comprimine i pesi:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

Una cartella si comprime in una cartella di shard `.amaf`, uno per ogni file `.safetensors`. Conserva la cartella originale: il server ne legge `config.json`, `tokenizer.json` e il template di chat.

**Architetture supportate:** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0 (solo CUDA), Muse Glimmer 1.5 e modelli tipo Llama (Llama, Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). I pesi devono essere BF16.

<a id="4-start-the-server"></a>

## 🚀 4. Avviare il server

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

Quando è pronto stampa:

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

Ora il server è su `http://127.0.0.1:8080/v1`. Stampa una riga per richiesta con la velocità di prefill e di decodifica.

<a id="options"></a>

### Opzioni

| Opzione | Predefinito | Significato |
| :--- | :--- | :--- |
| `--model <dir>` | obbligatorio | Cartella con `config.json`, `tokenizer.json` e la configurazione del tokenizer |
| `--weights <path>...` | i `*.safetensors` del modello | File `.amaf`, o una cartella di shard `.amaf` |
| `--hz` | disattivato | Tiene i pesi compressi in VRAM (consigliato). Senza, i pesi in VRAM sono BF16 |
| `--kvz` | disattivato | Cache KV compressa senza perdita (`~0.77–0.81×` di VRAM della KV) su modelli tipo Llama, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer e Qwen4; non Dory 2.0 |
| `--spec` | spento | Decodifica speculativa con bozze da ricerca nel prompt, per richieste greedy e con campionamento, output strutturato e logprobs (megakernel CUDA; Vulkan per modelli tipo Llama solo attention e Qwen4 senza `--kvz`; lo stesso output che senza, a parità di seed) |
| `--mtp` | disattivato | Solo Qwen3.5 e SenseNova-Loop (megakernel CUDA, implica `--spec`, non con `--kvz`): bozze con la testa `mtp.*` |
| `--dflash <dir>` | disattivato | Modello di bozza DFlash 2 (`config.json` + `.amaf` o `.safetensors`) per obiettivi tipo Llama come Nanbeige 4.3, e Muse Glimmer / Qwen4 su una GPU (megakernel CUDA o Vulkan, implica `--spec`, non con `--kvz` / `--mtp`) |
| `--assistant <dir>` | spento | L'assistente Gemma 4 di Google (`google/gemma-4-E2B-it-assistant` / `-E4B-`) come modello di bozza per la Gemma 4 corrispondente (megakernel CUDA su una GPU, implica `--spec`, non con `--kvz` / `--bit-split` / `--parallel`) |
| `--backend <api>` | `cuda` (se compilato), altrimenti `metal` / `vulkan` | Backend GPU: `cuda`, `vulkan`, `metal` o [`opengl`](older-gpus.md#opengl) (Linux, GPU molto vecchie) |
| `--device <n>` | prima GPU dedicata | Indice del dispositivo Vulkan (nell'ordine di `gpu-bench list`, o `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle` (riferimento CPU con `--cpu`) o `mock` ([prove dei client senza GPU](#mock-engine)) |
| `--ctx <n>` | 4096 | Lunghezza del contesto (cache KV) per i modelli tipo Llama e Qwen4. Qwen3.5 ha sempre 8192 |
| `--host <addr>` | `127.0.0.1` | Indirizzo su cui ascoltare; `0.0.0.0` per tutte le interfacce |
| `--port <n>` | `8080` | Porta |
| `--alias <name>` | nome della cartella | ID del modello riportato da `/v1/models` |
| `--api-key <key>` | nessuno | Richiede `Authorization: Bearer <key>` (o `x-api-key: <key>`). Ripetilo, o separa le chiavi con virgole, per accettarne più di una; funziona anche `AMAFLOAT_API_KEY` |
| `--cors-origin <url>` | qualsiasi origine | Origini del browser consentite da CORS, ad es. `http://localhost:3000`; ripetilo per più origini |
| `--parallel <n>` | 1 | Richieste generate contemporaneamente (1–4), vedi [Come vengono elaborate le richieste](#conversation-cache). Ognuna ha in VRAM la propria cache KV di `--ctx` token |
| `--max-queue <n>` | 64 | Le richieste in attesa del modello oltre questo numero ricevono `503` con `Retry-After` (0: nessun limite) |
| `--rate-limit <n>` | disattivato | Richieste al minuto per IP del client; quelle in più ricevono `429` con `Retry-After`. `/health` e `/metrics` sono esclusi |
| `--no-access-log` | disattivato | Smette di stampare una riga per richiesta HTTP (client, metodo, percorso, stato, tempo) |
| `--config <file>` | nessuno | Legge le opzioni da un file TOML o JSON ([sotto](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | Variabili predefinite del template di chat, ad es. `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`: il ragionamento va in `reasoning_content`; `none`: resta in `content` |
| `--cache-slots <n>` | 8 | Conversazioni precedenti tenute nella RAM host ([Cache delle conversazioni](#conversation-cache)); 0 la disattiva |
| `--cache-ram <MiB>` | 4096 | RAM host per quelle conversazioni |
| `--cachez` | disattivato | Le comprime senza perdita a circa ⅔ della RAM ([Cache delle conversazioni](#conversation-cache)) |
| `--gpus <ids>` | una GPU | CUDA: divide gli strati su più GPU, ad es. `0,1`; `--gpu-layers 10,18` imposta gli strati per GPU ([dettagli](cli.md#several-gpus)) |
| `--variant <name=path>` | nessuno | LFM3, CUDA: serve copie modificate del modello accanto ad esso ([Varianti di modelli](#model-variants)) |
| `--offload [N]` | disattivato | Modelli densi, CUDA: gli ultimi N strati nella RAM host; senza un numero, quanti non ne stanno in VRAM ([dettagli](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie`: la GPU li legge via PCIe; `cpu` / `cpu-hz`: la CPU calcola sui pesi BF16 / compressi |
| `--bit-split [MODE]` | disattivato | Modelli densi (non Qwen4 MoE), CUDA: circa il 44 % dei pesi BF16 in VRAM (34 % con `grid`), gli altri bit nella RAM host, le stesse risposte di BF16. Non con `--hz` o `--spec` ([dettagli](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | VRAM libera | Solo Qwen4: VRAM per gli esperti instradati; gli altri restano nella RAM host |
| `--expert-cache` | disattivato | Solo Qwen4: gli esperti più usati passano nella VRAM degli esperti (decodifica ×2.6 con un budget di 24 GB). Su CUDA ogni esperto è conservato una sola volta, in VRAM o nella RAM host; su Vulkan / Metal la RAM host li tiene tutti |
| `--reserve <MiB>` | 1024 | Solo Qwen4: VRAM da lasciare libera quando si collocano gli esperti |
| `--kv-host` | disattivato | Solo Qwen4: cache KV nella RAM host (contesti lunghi) |

<a id="model-variants"></a>

### Varianti di modelli

`--variant NAME=PATH` (ripetibile) serve copie modificate del modello accanto ad esso. `PATH` è un `.amaf` delta (`amafloat compress --base`), pesi ordinari (`.amaf` / `.safetensors`) o una cartella che li contiene. I tensori uguali a quelli della base sono condivisi in VRAM.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

Una richiesta il cui `model` è `heretic` usa quei pesi; qualsiasi altro nome usa la base. `/v1/models` e `/api/tags` li elencano entrambi. Il cambio richiede decine di millisecondi, e ogni modello mantiene le proprie voci nella cache delle conversazioni. Solo LFM3 sul megakernel CUDA; non con `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash` o `--gpus`.

<a id="config-file"></a>

### File di configurazione

Ogni opzione può venire anche da un file TOML (o `.json`): le chiavi sono i nomi lunghi delle opzioni, le liste ripetono l'opzione. Le opzioni sulla riga di comando prevalgono sul file.

```toml
# serve.toml
model = "models/qwen3.5-0.8B"
weights = ["qwen.amaf"]
hz = true
host = "0.0.0.0"
port = 8080
api_key = ["key-for-studio", "key-for-webui"]
rate_limit = 120
chat_template_kwargs = { enable_thinking = true }
```

```bash
./target/release/amafloat-serve --config serve.toml
./target/release/amafloat-serve --config serve.toml --port 8081   # same, another port
```

### Arresto

`Ctrl-C` o `SIGTERM` (`systemctl stop`, `docker stop`) smette di accettare connessioni e lascia terminare le richieste in corso, stream compresi; un secondo `Ctrl-C` esce subito.

### Esempi

```bash
# Qwen3 8B with a 16k context
./target/release/amafloat-serve --model models/Qwen3-8B-AmaFloat --weights models/Qwen3-8B-AmaFloat \
    --hz --ctx 16384

# Thinking on by default (Qwen3, Qwen3.5)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat --weights models/Qwen3.5-0.8B-AmaFloat \
    --hz --chat-template-kwargs '{"enable_thinking": true}'

# Qwen4 MoE larger than VRAM: the experts that do not fit stay in host RAM
./target/release/amafloat-serve --model models/Qwen4-35B-A3B-AmaFloat --weights models/Qwen4-35B-A3B-AmaFloat \
    --hz --ctx 32768
```

<a id="5-check-that-it-works"></a>

## ✅ 5. Controllare che funzioni

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

Aggiungi `"stream": true` per ricevere la risposta token per token (Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Collegare Unsloth Studio

Provato con Unsloth Studio 2026.12.5 su Linux.

**1. Installa e avvia Studio.** Vedi la [documentazione di Unsloth](https://unsloth.ai/docs/get-started/install/linux) per i dettagli.

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Per usare Studio solo per chattare con AmaFloat, puoi saltare PyTorch, che pesa diversi GB: `curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. In quel caso l'addestramento in Studio non è disponibile.

Apri `http://127.0.0.1:8888` e crea una password al primo avvio.

**2. Avvia `amafloat-serve`** come nella [sezione 4](#4-start-the-server), sulla porta 8080 (o su qualsiasi porta diversa da quella di Studio).

**3. Aggiungi la connessione.**

1. In Studio, apri **Settings** (icona dell'ingranaggio, in basso a sinistra) → **Connections**.
2. Sotto **Add a connection**, scegli **Custom**.
3. Compila:
   - **Connection name**: `AmaFloat` (un nome qualsiasi).
   - **API type**: `OpenAI Chat Completions` (il predefinito).
   - **Base URL**: `http://127.0.0.1:8080/v1`.
   - **API key**: lascia vuoto, a meno che tu non abbia avviato il server con `--api-key`.
4. Fai clic su **Load available models**. Studio legge `/v1/models` e seleziona il modello.
5. Fai clic su **Add connection**. La connessione risulta **Connected**.

**4. Chatta.** Chiudi Settings, fai clic sul selettore del modello nella casella del messaggio (**Select model**), apri la scheda **AmaFloat** e scegli il modello. Le impostazioni di campionamento di Studio (temperature, top-p, top-k, min-p, penalità, token massimi) vengono passate al server.

I pulsanti **Search** e **Tools** di Studio usano le chiamate a strumenti, che il server supporta per i modelli Qwen, Gemma 4 e Muse Glimmer (vedi [Chiamate a strumenti](#tool-calls)).

<a id="7-other-clients"></a>

## 🔌 7. Altri client

Usa queste impostazioni per qualsiasi client compatibile con OpenAI:

| Impostazione | Valore |
| :--- | :--- |
| URL di base | `http://127.0.0.1:8080/v1` |
| Chiave API | la chiave di `--api-key`; senza `--api-key`, un testo qualsiasi (viene ignorato) |
| Modello | l'ID da `/v1/models` (il nome della cartella, o `--alias`) |

**Client provati.** Abbiamo controllato ogni client qui sotto con `amafloat-serve` il 2026-12-09, con Qwen3.5-0.8B e i passaggi indicati qui:

| Client | Versione | Che cosa è stato controllato |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | Prova di connessione, elenco dei modelli, chat con cronologia, streaming |
| Open WebUI | 0.14.0 (Docker) | Controllo della connessione con una chiave API, chat, streaming, titoli delle chat e domande di seguito |
| SillyTavern | 1.19.1 | Connessione, elenco dei modelli, chat, streaming |
| LibreChat | 0.8.9 (Docker) | Endpoint personalizzato, elenco dei modelli, chat, titoli delle chat |
| Continue | CLI 1.5.47 | Risposta in modalità headless (`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, chat, streaming |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

Altri client compatibili con OpenAI dovrebbero funzionare con le stesse impostazioni, ma non li abbiamo provati.

### Python (pacchetto `openai`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
model = client.models.list().data[0].id

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Write a haiku about rivers."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none", model="qwen3.5-0.8B")
print(llm.invoke("What is the capital of Italy?").content)
for chunk in llm.stream("Count from 1 to 5."):
    print(chunk.content, end="", flush=True)
```

<a id="open-webui"></a>

### Open WebUI

Open WebUI di solito gira in Docker. Dentro un container, `127.0.0.1` è il container stesso, perciò al container serve un modo per raggiungere il server sull'host.

**Linux (provato):** esegui il container sulla rete dell'host. Allora `127.0.0.1` è l'host, e il server può continuare ad ascoltare solo su `127.0.0.1`. La porta di Open WebUI passa a 3000, perché la 8080 è occupata da `amafloat-serve`:

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Apri `http://127.0.0.1:3000`, poi:

1. Apri **Settings** → **Connections** (nella sezione di amministrazione).
2. Fai clic su **+** (**Add Connection**) → **OpenAI-Compatible (Chat Completions)**.
3. Imposta **URL** su `http://127.0.0.1:8080/v1`. Lascia **Auth** su **Bearer** e inserisci la chiave API (un testo qualsiasi se il server gira senza `--api-key`).
4. Fai clic su **Verify Connection**. Open WebUI mostra "Server connection verified".
5. Fai clic su **Save**. Il modello compare nel selettore dei modelli di una nuova chat.

**macOS e Windows (Docker Desktop):** mantieni il solito `-p 3000:8080` di Open WebUI e usa `http://host.docker.internal:8080/v1` come URL. Su Linux funziona anche con `--add-host=host.docker.internal:host-gateway` e il server su `--host 0.0.0.0`, a meno che un firewall non blocchi il bridge di Docker. `ufw` lo fa di norma. In quel caso il controllo della connessione va in timeout, quindi usa `--network host` come sopra.

### SillyTavern

1. Fai clic sull'icona della spina (**API Connections**).
2. **API**: **Chat Completion**.
3. **Chat Completion Source**: **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)**: `http://127.0.0.1:8080/v1`. Aggiungi la chiave API sotto **Custom API Key** se il server ne usa una.
5. Fai clic su **Connect**. Lo stato diventa **Valid**, e il modello compare sotto **Available Models**.

SillyTavern invia messaggi di sistema nel mezzo della conversazione. Alcuni template di chat, tra cui quello di Qwen3.5, accettano messaggi di sistema solo all'inizio. Quando un template rifiuta i messaggi, il server li sposta in posizioni che il template accetta e genera di nuovo il prompt (vedi [sezione 9](#9-api-reference)).

### LibreChat

Aggiungi un endpoint personalizzato a `librechat.yaml`:

```yaml
endpoints:
  custom:
    - name: 'AmaFloat'
      apiKey: 'none'          # or the key from --api-key
      baseURL: 'http://127.0.0.1:8080/v1'
      models:
        default: ['qwen3.5-0.8B']
        fetch: true           # read the model list from /v1/models
      titleConvo: true
      titleModel: 'current_model'
```

Riavvia LibreChat, poi scegli **AmaFloat** → il modello nel menu dei modelli.

La configurazione Docker di LibreChat esegue l'API in un container, quindi `127.0.0.1` ha lo stesso problema di Open WebUI. L'abbiamo provata su Linux con il servizio `api` sulla rete dell'host, usando questo `docker-compose.override.yml`:

```yaml
services:
  api:
    network_mode: host
    ports: !reset []
    extra_hosts: !reset []
    environment:
      - MONGO_URI=mongodb://127.0.0.1:27017/LibreChat
      - MEILI_HOST=http://127.0.0.1:7700
    volumes:
      - type: bind
        source: ./librechat.yaml
        target: /app/librechat.yaml
  mongodb:
    ports: ["127.0.0.1:27017:27017"]
  meilisearch:
    ports: ["127.0.0.1:7700:7700"]
```

Su Docker Desktop usa invece `baseURL: 'http://host.docker.internal:8080/v1'`.

### Continue

Metti il modello nel `config.yaml` di Continue (`~/.continue/config.yaml`):

```yaml
name: amafloat
version: 0.0.1
schema: v1
models:
  - name: AmaFloat
    provider: openai
    model: qwen3.5-0.8B
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    roles: [chat, edit, apply]
```

Provato con la CLI di Continue (`cn -p "..." --config config.yaml`). Le estensioni per VS Code e JetBrains leggono lo stesso `config.yaml`, ma non le abbiamo provate. In modalità agente il modello può chiamare strumenti se è uno di quelli elencati in [Chiamate a strumenti](#tool-calls).

<a id="8-access-from-another-machine"></a>

## 🌐 8. Accesso da un'altra macchina

Di norma il server accetta connessioni solo dalla stessa macchina. Hai due possibilità:

- **Tunnel SSH** (consigliato): sulla macchina client, esegui `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` e lì usa `http://127.0.0.1:8080/v1`.
- **Ascoltare sulla rete:** `--host 0.0.0.0 --api-key <secret>`, poi `http://<gpu-host>:8080/v1` con quella chiave. Il server parla HTTP semplice. Usalo solo su una rete fidata, o mettigli davanti un reverse proxy TLS.

<a id="9-api-reference"></a>

## 📖 9. Riferimento API

| Metodo | Percorso | Descrizione |
| :--- | :--- | :--- |
| `GET` | `/health` | `{"status":"ok"}` una volta caricato il modello |
| `GET` | `/v1/models` | Il modello e le sue copie `--variant`; `meta.n_ctx` è la lunghezza del contesto |
| `POST` | `/v1/chat/completions` | Chat; `stream` per SSE |
| `POST` | `/v1/completions` | Completamento di testo grezzo; `stream` per SSE |
| `POST` | `/v1/audio/speech` | Sintesi vocale, quando il modello è vocale ([docs](speech.md)) |
| `POST` | `/apply-template` | Restituisce `{"prompt": ...}`: il prompt di chat che il modello vedrebbe |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Contatori Prometheus: richieste, token, tempo, coda, cache |
| `POST` | `/v1/messages` | API Messages di Anthropic ([sotto](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic: lunghezza del prompt |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | API Ollama ([sotto](#ollama-api)) |

**Campi della richiesta supportati (OpenAI):** `messages`, `prompt`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (una stringa o una lista), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`, `n` (fino a 16), `logprobs`, `top_logprobs` (fino a 20), `logit_bias`, `echo` (`/v1/completions`), e due campi estranei a OpenAI: `json_schema` (uno schema, come in llama.cpp) e `grammar` (una [grammatica Lark](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md) nel dialetto di llguidance). Gli altri campi vengono ignorati.

- **`n`:** le alternative vengono generate una dopo l'altra, con i seed `seed`, `seed + 1`, ... Il prompt viene elaborato una sola volta.
- **`logprobs`:** probabilità logaritmiche della distribuzione propria del modello (prima delle impostazioni di campionamento, di `logit_bias` e dei vincoli). `/v1/completions` accetta `logprobs: <k>` come nell'API storica.
- **`echo`** (`/v1/completions`): il testo inizia con il prompt. Con `logprobs`, anche i token del prompt ricevono probabilità logaritmiche (il primo `null`), e `max_tokens: 0` restituisce solo quelle: un misuratore di perplexity. In tal caso il prompt viene fornito un token alla volta da una cache vuota, come `amafloat-run --ppl`, quindi entrambi danno la stessa perplexity (Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023 token: `12.5496` in entrambi i modi).
- **`logit_bias`:** `{"<token id>": bias}`, sommato ai logit; `-100` vieta un token. `/tokenize` fornisce gli ID.

- I **valori predefiniti di campionamento** vengono da `generation_config.json` del modello. `temperature: 0` è la decodifica greedy.
- **`max_tokens`** vale di norma il resto del contesto per la chat, e 16 per `/v1/completions` (come nell'API OpenAI).
- **Template di chat:** il template Jinja del modello stesso (`chat_template.jinja`, o `chat_template` in `tokenizer_config.json`), elaborato come lo elabora `transformers`. I modelli senza template ricevono ChatML o Llama 3, a seconda dei loro token speciali.
- **I modelli con ragionamento** (Qwen3, Qwen3.5, Qwen4) seguono il predefinito del loro template: il ragionamento è disattivato per Qwen3.5 e attivo per Qwen3. Attivalo o disattivalo per singola richiesta con `"chat_template_kwargs": {"enable_thinking": true}`. Il testo del ragionamento viene restituito in `reasoning_content`, separato da `content`, a meno che il server non giri con `--reasoning-format none`.
- Il **contenuto dei messaggi** può essere una stringa o una lista di parti `{"type": "text"}`. Un ruolo `developer` viene trattato come `system`.
- **Template rigidi:** se il template di chat rifiuta i messaggi, il server li riordina e genera di nuovo il prompt. I messaggi di sistema iniziali diventano uno solo, quelli successivi diventano messaggi dell'utente, e i messaggi consecutivi dello stesso ruolo vengono uniti. Se non resta alcun messaggio dell'utente, il messaggio di sistema diventa il messaggio dell'utente. Solo se anche questo fallisce la richiesta riceve l'errore del template (400).
- **`finish_reason`** è `stop` (fine della sequenza, una stringa di stop o la fine di una grammatica), `length` (`max_tokens` o contesto pieno) o `tool_calls`.
- Gli **errori** usano il formato OpenAI: `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 Chiamate a strumenti

Una richiesta con `tools` li riceve nel prompt, scritti dal template di chat del modello. Quando il modello chiama uno strumento, la risposta contiene `tool_calls` nel formato OpenAI e `finish_reason: "tool_calls"`. Rimanda il risultato come messaggio `tool`, come con l'API OpenAI.

| Formato della chiamata | Modelli |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **Streaming:** il testo prima di una chiamata arriva in streaming come al solito. La chiamata arriva in un unico blocco quando il modello l'ha terminata, con l'intera stringa `arguments`.
- **`tool_choice`:** `"auto"` (il predefinito) lascia decidere il modello; una chiamata malformata viene allora restituita come semplice `content`. `"required"` o `{"type": "function", "function": {"name": ...}}` fa sì che la risposta sia una chiamata, tramite una grammatica: nel formato JSON gli argomenti seguono lo schema dello strumento; negli altri formati la grammatica fissa il nome della funzione e la struttura della chiamata, non i tipi degli argomenti. `"none"` lascia gli strumenti fuori dal prompt.
- Gli altri modelli (SmolLM2, LFM3 senza template di chat, ...) ricevono gli strumenti nel prompt solo se il loro template li supporta, e le loro chiamate tornano come testo.

> [!TIP]
> Provato con Qwen3-0.6B, Qwen3.5-0.8B e Gemma 4 E2B: una chiamata, il risultato dello strumento, poi la risposta finale, con e senza streaming.

<a id="structured-output"></a>

### 🧩 Output strutturato

`response_format` rende la risposta JSON valido:

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

Il server maschera ogni token che lo schema non ammette ([llguidance](https://github.com/guidance-ai/llguidance)). Un modello con ragionamento prima ragiona; il vincolo inizia dopo `</think>`. Lo stesso funziona con `/v1/completions`, con `format` di Ollama e con il campo `grammar`.

> [!TIP]
> Indica i campi al modello anche nel prompt. La maschera si limita a togliere token: un modello che vuole aggiungere un campo vietato dallo schema continua a scegliere tra ciò che resta (per esempio, altre cifre di un numero).

<a id="ollama-api"></a>

### 🦙 API Ollama

I client che parlano solo Ollama si collegano a `http://127.0.0.1:8080` (senza `/v1`). `/api/chat` e `/api/generate` trasmettono NDJSON di norma, come fa Ollama; `"stream": false` restituisce un solo oggetto. Supportati: `messages` (con `tool_calls`, `tool_name`, `thinking`), `tools`, `format` (`"json"` o uno schema), `think`, `system`, `raw`, e in `options`: `temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps` e `/api/show` descrivono il modello caricato. Il campo `model` di una richiesta conta solo con [`--variant`](#model-variants); qualsiasi altro nome usa il modello caricato.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ API Anthropic

`POST /v1/messages` accetta richieste Messages di Anthropic: `system`, `messages` con blocchi di testo, `tool_use`, `tool_result` e `thinking`, `tools` (`input_schema`), `tool_choice` (`auto`, `any`, `tool`, `none`), `thinking` (`enabled` / `disabled`: l'`enable_thinking` del template), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`. Lo streaming invia i soliti eventi (`message_start`, `content_block_*`, `message_delta`, `message_stop`). La chiave API va in `x-api-key`. I blocchi di ragionamento portano una `signature` vuota.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### Come vengono elaborate le richieste

- **Una alla volta, o fino a quattro (`--parallel <n>`).** Di norma una sola istanza del modello serve le richieste in ordine e le altre aspettano in coda. Con `--parallel 4` se ne generano fino a quattro insieme: un passo legge (e con `--hz` decodifica) i pesi una sola volta e dà a ogni richiesta il suo token successivo. I logit di un passo sono identici al bit a quelli che la richiesta otterrebbe da sola, quindi le risposte greedy non dipendono dalle vicine. (I risultati del prompt stesso possono differire negli ultimi bit, vedi *Velocità del prompt* più sotto.) I prompt vengono elaborati a blocchi tra un passo e l'altro: un prompt lungo rallenta le altre richieste ma non le ferma. Una richiesta da sola va a piena velocità, anche con `--spec`. Il prezzo è la VRAM: `n` cache KV da `--ctx` token ciascuna (più gli stati DeltaNet e di convoluzione di Qwen3.5, Qwen4, Dory 2.0 e LFM3). Megakernel CUDA su una GPU: tutti i modelli; oppure `--backend vulkan`: tutti i modelli che quel motore esegue. Non con `--mtp`, `--dflash`, `--assistant` o `--gpus`. Funziona anche su Metal, ma per ora senza guadagno: i suoi kernel leggono i pesi una volta per richiesta. Qwen4 e `--kvz` con `--parallel` non sono verificati su Metal.
  - 🗜️ **`--kvz`:** le cache di tutte le richieste condividono un pool di overflow; ciò che una richiesta terminata vi ha lasciato viene scartato quando il suo slot è riusato.
  - 🪓 **`--bit-split`** (CUDA): le bozze delle richieste vengono verificate insieme, quindi i pesi esatti attraversano il PCIe una volta per tutte. Le risposte greedy sono quelle di `--bit-split` da solo. Le bozze di una richiesta condividono già una verifica, quindi il guadagno è piccolo: sei richieste brevi su Qwen3-0.6B con `grid` hanno impiegato 6.4 s invece di 6.7 (RTX 3050).
  - 🧩 **Qwen4 MoE:** le matrici dense sono lette una volta per passo, gli esperti instradati una volta per richiesta. `--expert-cache` serve tutte le richieste; con `--kv-host` le cache KV di tutte sono nella RAM dell'host. Il posizionamento automatico degli esperti lascia spazio per le cache in più.

  RTX 3050 Laptop, un passo per una richiesta contro un passo per due e per quattro (ms mediani; prompt da 600 token su CUDA, 200 su Vulkan), e l'accelerazione complessiva:

  | CUDA | 1 richiesta | 2 richieste | 4 richieste | Tok/s totali, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 richiesta | 2 richieste | 4 richieste | Tok/s totali, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **Leggere i numeri.** Una o due richieste usano un passo a due token, tre o quattro uno a quattro token: una terza richiesta allunga quindi il passo e una quarta è quasi gratis. `--hz` guadagna meno di BF16: il suo passo singolo è già più veloce, e moltiplicare i pesi decodificati per l'input di ogni richiesta è lavoro che cresce con le richieste.
- **Riuso del prefisso.** Il server tiene i token che ha già elaborato. Un nuovo prompt elabora solo ciò che non ha in comune con essi. Con i modelli di sola attenzione (tipo Llama, Qwen2/3, Gemma 4) conta qualsiasi prefisso comune, quindi una risposta rigenerata o un'altra alternativa di `n` costa un token di prefill.
- **Cache delle conversazioni.** Quando il server passa a un'altra conversazione, copia lo stato del modello (le righe KV in uso, più gli stati DeltaNet e di convoluzione) nella RAM host, fino a `--cache-slots` conversazioni e `--cache-ram` MiB, scartando prima quelle usate meno di recente. Tornando a una conversazione, il suo stato viene ricopiato invece di essere elaborato di nuovo. Per Qwen3.5, Qwen4, LFM3 e Dory 2.0, il cui stato non può tornare indietro, e su CUDA per i modelli con attenzione a finestra scorrevole (Gemma 4, Muse Glimmer), che possono tornare indietro di circa un blocco del prompt ([anelli KV](cli.md#kv-rings)), il server salva anche lo stato alla fine di ogni conversazione, prima del turno dell'assistente: il turno successivo, una risposta rigenerata e `n` partono tutti da lì, anche se il template di Qwen3.5 riscrive i turni precedenti dell'assistente. Funziona con `--kvz` e, per Qwen4, con `--expert-cache`, `--kv-host` e `--gpus`.
- **Cache compressa delle conversazioni (`--cachez`).** Gli stati salvati occupano circa ⅔ della RAM, quindi lo stesso `--cache-ram` contiene 1.5 volte le conversazioni, e una ripristinata continua bit per bit. Un thread in background li comprime, perciò il salvataggio non costa a una richiesta più che senza `--cachez`; la decompressione allunga un cambio di 0.02–0.12 s per chat da 1k–3k token su un portatile a 6 core. La decodifica è fino al 3 % più lenta durante la compressione. Fino a due stati non ancora compressi si aggiungono a `--cache-ram`. `/metrics` mostra la RAM in uso come `amafloat_cache_bytes` e quella che servirebbe senza `--cachez` come `amafloat_cache_raw_bytes`. Numeri: [README](README.md#cachez).
- **Velocità del prompt.** Il prompt viene elaborato in blocchi fino a 512 token (1024 con `--hz`) come GEMM, molte volte più in fretta della decodifica. Gli ultimi bit dei risultati di un prompt dipendono da come è diviso in blocchi: dalla VRAM libera (che ne fissa la dimensione) e da quanta parte del prompt era già nella cache. Una lunga risposta greedy può quindi prendere un'altra strada dopo una diversa storia di richieste, con o senza `--parallel`.
- **Annullamento.** Se il client si disconnette, la generazione si ferma.

<a id="mock-engine"></a>

### 🧪 Provare i client senza GPU (`--engine mock`)

`--engine mock` non carica pesi e non richiede una GPU: bastano `config.json` e `tokenizer.json` della cartella del modello. Il "modello" risponde con il testo dell'ultimo `<<reply>>...<</reply>>` nella conversazione (o `Hello from the mock model.`), token per token, così si possono provare con output noti un client, un ciclo di agente o l'andata e ritorno di una chiamata a strumenti. Tutto il resto è il server vero: template di chat, streaming, separazione del ragionamento, analisi delle chiamate a strumenti, grammatiche, cache delle conversazioni. `AMAF_MOCK_TOKEN_MS=50` rallenta ogni token.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py) esegue così il server contro i client Python ufficiali `openai`, `anthropic` e `ollama` (chat, streaming, ragionamento, strumenti, scelta forzata dello strumento, schema JSON, logprob, logit bias, `n`, stop, errori, cache, limite di frequenza, limite della coda, arresto ordinato, file di configurazione, CORS), in circa 10 secondi:

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> Nessun toolkit CUDA sulla macchina? Il server si compila anche senza, con il solo motore mock (e candle con `--cpu`). La CI esegue i test in questo modo a ogni push:
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` fa usare a `test_serve.py` un'altra build.

<a id="10-limitations"></a>

## ⚠️ 10. Limitazioni

- Chiamate a strumenti solo nei formati elencati in [Chiamate a strumenti](#tool-calls).
- L'output strutturato richiede un tokenizer BPE a livello di byte o con ripiego sui byte (tutti i modelli supportati ne hanno uno).
- Solo testo: niente immagini o audio.
- Si generano al massimo quattro richieste insieme (`--parallel`), e non con `--mtp`, `--dflash`, `--assistant`, `--gpus` o con gli esperti di Qwen4 letti dall'SSD (`AMAF_Q4_SSD`): in quei casi le richieste vanno una alla volta. Le `n` scelte di una richiesta sono eseguite una dopo l'altra.
- La valutazione del prompt (`echo` con `logprobs`) fa aspettare le altre richieste finché il prompt non è stato valutato.
- La decodifica speculativa copre richieste greedy e con campionamento (temperature, penalità, grammatiche, logit bias, logprobs), purché si generi una richiesta alla volta. Ogni token è estratto dai logit esatti e una bozza conta solo se è il token estratto, quindi un seed dà la stessa risposta con e senza. Più alta è la temperature, meno bozze sono giuste. `--spec` / `--mtp` / `--dflash` sul megakernel CUDA; `--spec` / `--dflash` anche su Vulkan (modelli tipo Llama solo attention, Muse Glimmer per `--dflash`, e Qwen4; senza `--kvz`; una verifica di 4 token costa circa 1.4–1.5 passi su una RTX 3050). Con `--dflash`, una conversazione ripristinata dalla cache in RAM (motori che non possono tornare indietro) viene decodificata senza bozze fino alla nuova conversazione successiva.
- Metal (`--backend metal`) è verificato in emulazione su CPU e nelle build `aarch64-apple-darwin`, non ancora ottimizzato su hardware Apple Silicon. `--engine candle --cpu` gira sulla CPU, ma è una lenta implementazione di riferimento.

<a id="11-troubleshooting"></a>

## 🛠️ 11. Risoluzione dei problemi

| Sintomo | Causa e soluzione |
| :--- | :--- |
| Errore `bind 127.0.0.1:8080` | La porta è in uso (un altro llama-server, Jupyter, ...). Usa `--port 8081` |
| `out of memory` durante il caricamento | I pesi non stanno in VRAM. Usa `--hz`, un `--ctx` più piccolo o un modello più piccolo. Per Qwen4, abbassa `--expert-vram` |
| `prompt has N tokens; the context is M` | La conversazione è più lunga del contesto. Aumenta `--ctx` (modelli tipo Llama e Qwen4), o inizia una nuova chat |
| Studio: "No /models endpoint at this URL" | L'URL di base deve finire con `/v1`, ad es. `http://127.0.0.1:8080/v1` |
| Un client in Docker non riesce a collegarsi, o il suo controllo della connessione va in timeout | Dentro un container `127.0.0.1` è il container. Su Linux, eseguilo con `--network host`; su Docker Desktop, usa `host.docker.internal`. Vedi [Open WebUI](#open-webui) |
| `401 invalid API key` | Il server è stato avviato con `--api-key`. Metti la stessa chiave nel client |
| `429 rate limit ... exceeded` | Più richieste al minuto da questo IP di quante ne consenta `--rate-limit`. Aspetta `Retry-After` secondi, o alza il limite |
| `503 server busy` | Ci sono già `--max-queue` richieste in attesa (di norma le richieste girano una alla volta). Riprova più tardi, o aumenta `--parallel` o `--max-queue` |
| La risposta è tutta ragionamento, con un `content` vuoto | Il modello ha esaurito `max_tokens` mentre ragionava. Aumenta `max_tokens`, o disattiva il ragionamento con `chat_template_kwargs` |
| `no chat template ... /v1/chat/completions disabled` | Il modello non ha un template di chat né token speciali noti (un modello base). Usa `/v1/completions` |
| La prima compilazione fallisce nei kernel di candle | Controlla che `nvcc --version` funzioni, che `CUDA_PATH` / `CUDA_ROOT` sia impostato se serve, e su Windows/CUDA 13+ che `vcvars64.bat` e `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` siano attivi |

---

⬅️ [Riga di comando](cli.md) · [🌐 Tutte le lingue](../README.md) · [Diffusione](diffusion.md) ➡️
