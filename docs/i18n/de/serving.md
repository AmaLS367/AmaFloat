🌐 [English](../../../docs/serving.md) · [Русский](../ru/serving.md) · [简体中文](../zh-CN/serving.md) · [日本語](../ja/serving.md) · [한국어](../ko/serving.md) · [Español](../es/serving.md) · [Português (Brasil)](../pt-BR/serving.md) · [Français](../fr/serving.md) · **Deutsch** · [Italiano](../it/serving.md) · [Türkçe](../tr/serving.md)

[Überblick](README.md) · [Kommandozeile](cli.md) · **Server** · [Diffusion](diffusion.md) · [ComfyUI](comfyui.md) · [Ältere GPUs](older-gpus.md) · [Versteckte Quantisierung](hidden-quantization.md) · [Beliebige Bitbreite und 8 Bit](varbit-and-8bit.md) · [Modell-Benchmarks](model-benchmarks.md) · [Community-Benchmarks](community-benchmarks.md)

> Diese Seite ist eine Übersetzung. Bei Abweichungen gilt das [englische Original](../../serving.md).

---

# 🛰️ AmaFloat-Modelle über die APIs von OpenAI, Ollama und Anthropic bereitstellen

`amafloat-serve` führt ein Modell auf der AmaFloat-Engine aus (CUDA-Megakernel, Vulkan oder Metal) und stellt es per HTTP mit drei APIs zugleich bereit: OpenAI (`/v1/chat/completions`), Ollama (`/api/chat`) und Anthropic (`/v1/messages`). Jeder Client, der eine davon spricht, kann es nutzen: Unsloth Studio, Open WebUI, die Python-Pakete `openai`, `ollama` und `anthropic`, `curl` und andere.

> [!NOTE]
> Die Gewichte bleiben verlustfrei komprimiert im VRAM (`--hz`). Die Ausgaben sind Bit für Bit dieselben wie bei BF16, in etwa 2/3 des Speichers.

- 📋 [1. Voraussetzungen](#1-requirements)
- 🔨 [2. Bauen](#2-build)
- 📥 [3. Ein Modell besorgen](#3-get-a-model)
- 🚀 [4. Den Server starten](#4-start-the-server)
- ✅ [5. Prüfen, ob es läuft](#5-check-that-it-works)
- 🦥 [6. Unsloth Studio verbinden](#6-connect-unsloth-studio)
- 🔌 [7. Andere Clients](#7-other-clients)
- 🌐 [8. Zugriff von einem anderen Rechner](#8-access-from-another-machine)
- 📖 [9. API-Referenz](#9-api-reference)
- ⚠️ [10. Einschränkungen](#10-limitations)
- 🛠️ [11. Fehlerbehebung](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. Voraussetzungen

**Der kürzeste Weg (ohne CUDA-Toolkit und Rust):** Installiere das PyPI-Paket (`pip install amafloat`) oder lade ein ZIP von [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) herunter (Windows x64 und Linux x86-64 glibc 2.39+, Vulkan-1.2-Treiber auf AMD / Intel / NVIDIA, dazu `curl`) und starte `amafloat serve owner/model`; siehe [die CLI-Anleitung](cli.md).

**Für Builds aus den Quellen** (nötig für den CUDA-Megakernel, `--mtp` oder Metal unter macOS):

- **CUDA (NVIDIA):** Turing oder neuer (`sm_75+`: T4, RTX 20xx–50xx, A10, A100, L4, H100, ...), CUDA-Toolkit (12.x oder 13.x) mit passendem Treiber (`nvidia-smi`), Linux oder Windows. GTX 10xx und P100: siehe [Ältere NVIDIA-GPUs](older-gpus.md).
- **Vulkan (AMD / Intel / NVIDIA):** Vulkan-1.2-Treiber und `glslc` (shaderc / Vulkan SDK).
- **Metal (Apple Silicon):** macOS mit Metal 3, `glslc` und `spirv-cross` (`brew install shaderc spirv-cross`; noch nicht auf Apple-Hardware gelaufen).
- **Nur CPU / Mock:** kein GPU-Toolkit nötig (`--no-default-features`).
- **Rust:** Installation mit [rustup](https://rustup.rs).

<a id="2-build"></a>

## 🔨 2. Bauen

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

Das baut drei Programme in `target/release/`:

| Programm | Zweck |
| :--- | :--- |
| `amafloat` | Chatten, Modelle herunterladen, den Server starten, `.safetensors` zu `.amaf` komprimieren ([Anleitung](cli.md)) |
| `amafloat-run` | Einen Prompt auf der Kommandozeile ausführen (Geschwindigkeit, VRAM, Perplexität) |
| `amafloat-serve` | Der Server (APIs von OpenAI, Ollama und Anthropic) |

Das CUDA-Toolkit wird automatisch über `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH` oder Standardpfade gefunden (`.cargo/config.toml` setzt nur `CUDA_COMPUTE_CAP` und `CUDARC_CUDA_VERSION`). Unter Windows mit CUDA 13+ baue aus einer x64-Native-Tools-Eingabeaufforderung von Visual Studio (`vcvars64.bat`) mit `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` (von `candle-kernels` benötigt), und nimm `<CUDA>\bin\x64` in den `PATH` auf, wenn du die kompilierte `.exe` direkt außerhalb von `cargo run` startest.

**GTX 10xx oder P100?** Sie brauchen einen eigenen Build mit CUDA 12: siehe [Ältere NVIDIA-GPUs](older-gpus.md).

Der erste Build dauert eine Weile, vor allem wegen der CUDA-Kernel von candle. Auf einem Rechner mit 2 Kernen sind es etwa 25 Minuten.

<a id="3-get-a-model"></a>

## 📥 3. Ein Modell besorgen

**Option A: ein fertiges Modell.** Die [AmaFloat-Sammlung](https://hf.co/collections/AmaLS367/amafloat) auf Hugging Face enthält Modelle, die bereits zu `.amaf` komprimiert sind, samt Konfiguration und Tokenizer:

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
- `AmaLS367/SenseNova-Loop-9B-AmaFloat` (braucht AmaFloat 0.3.0)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat` (braucht AmaFloat 0.3.0, mit CUDA aus den Quellen gebaut)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat` (etwa 38 GB VRAM)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat` (MoE, 76 GB: Experten, die nicht in den VRAM passen, laufen aus dem Host-RAM)

Mit `--hz` belegen die Gewichte etwa 2/3 ihrer BF16-Größe, grob 1.35 GB VRAM pro Milliarde Parameter. Lass etwa 1 GB mehr für KV-Cache und Puffer. Qwen4-35B-A3B ist die Ausnahme: Mit allen Experten im Host-RAM belegt es 4129 MiB VRAM plus den CUDA-Kontext, und der Host-RAM hält die Experten, die nicht passen (bis zu 44920 MiB, siehe [model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)).

**Option B: ein Modell selbst komprimieren.** Lade das originale BF16-Modell herunter und komprimiere dann seine Gewichte:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

Ein Verzeichnis wird zu einem Verzeichnis mit `.amaf`-Shards komprimiert, einer pro `.safetensors`-Datei. Behalte das Originalverzeichnis: Der Server liest daraus `config.json`, `tokenizer.json` und die Chat-Vorlage.

**Unterstützte Architekturen:** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0 (nur CUDA), Muse Glimmer 1.5 und Llama-artige Modelle (Llama, Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). Die Gewichte müssen in BF16 vorliegen.

<a id="4-start-the-server"></a>

## 🚀 4. Den Server starten

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

Sobald er bereit ist, gibt er aus:

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

Der Server läuft jetzt unter `http://127.0.0.1:8080/v1`. Er gibt pro Anfrage eine Zeile mit Prefill- und Decoding-Geschwindigkeit aus.

<a id="options"></a>

### Optionen

| Option | Standard | Bedeutung |
| :--- | :--- | :--- |
| `--model <dir>` | erforderlich | Verzeichnis mit `config.json`, `tokenizer.json` und der Tokenizer-Konfiguration |
| `--weights <path>...` | die `*.safetensors` des Modells | `.amaf`-Dateien oder ein Verzeichnis mit `.amaf`-Shards |
| `--hz` | aus | Die Gewichte komprimiert im VRAM halten (empfohlen). Ohne diese Option liegen sie als BF16 im VRAM |
| `--kvz` | aus | Verlustfrei komprimierter KV-Cache (`~0.77–0.81×` KV-VRAM) bei Llama-artigen Modellen, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer und Qwen4; nicht Dory 2.0 |
| `--spec` | aus | Spekulatives Decoding mit Entwürfen aus dem Prompt, für Greedy- und Sampling-Anfragen, strukturierte Ausgabe und Logprobs (CUDA-Megakernel; Vulkan für reine Attention-Modelle der Llama-Art und Qwen4 ohne `--kvz`; bei gleichem Seed dieselbe Ausgabe wie ohne) |
| `--mtp` | aus | Nur Qwen3.5 und SenseNova-Loop (CUDA-Megakernel, schließt `--spec` ein, nicht mit `--kvz`): Entwurf mit dem `mtp.*`-Kopf |
| `--dflash <dir>` | aus | DFlash-2-Entwurfsmodell (`config.json` + `.amaf` oder `.safetensors`) für Llama-artige Ziele wie Nanbeige 4.3 sowie Muse Glimmer / Qwen4 auf einer GPU (CUDA-Megakernel oder Vulkan, schließt `--spec` ein, nicht mit `--kvz` / `--mtp`) |
| `--assistant <dir>` | aus | Googles Gemma-4-Assistent (`google/gemma-4-E2B-it-assistant` / `-E4B-`) als Entwurfsmodell für das zugehörige Gemma 4 (CUDA-Megakernel auf einer GPU, schließt `--spec` ein, nicht mit `--kvz` / `--bit-split` / `--parallel`) |
| `--backend <api>` | `cuda` (wenn gebaut), sonst `metal` / `vulkan` | GPU-Backend: `cuda`, `vulkan`, `metal` oder [`opengl`](older-gpus.md#opengl) (Linux, sehr alte GPUs) |
| `--device <n>` | erste dedizierte GPU | Index des Vulkan-Geräts (in der Reihenfolge von `gpu-bench list` oder `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle` (CPU-Referenz mit `--cpu`) oder `mock` ([Client-Tests ohne GPU](#mock-engine)) |
| `--ctx <n>` | 4096 | Kontextlänge (KV-Cache) für Llama-artige Modelle und Qwen4. Qwen3.5 hat immer 8192 |
| `--host <addr>` | `127.0.0.1` | Adresse, auf der gelauscht wird; `0.0.0.0` für alle Schnittstellen |
| `--port <n>` | `8080` | Port |
| `--alias <name>` | Verzeichnisname | Von `/v1/models` gemeldete Modell-ID |
| `--api-key <key>` | keine | `Authorization: Bearer <key>` (oder `x-api-key: <key>`) verlangen. Wiederhole die Option oder trenne Schlüssel mit Kommas, um mehrere zu akzeptieren; `AMAFLOAT_API_KEY` geht auch |
| `--cors-origin <url>` | jede Herkunft | Per CORS erlaubte Browser-Herkünfte, z. B. `http://localhost:3000`; für mehrere wiederholen |
| `--parallel <n>` | 1 | Gleichzeitig generierte Anfragen (1–4), siehe [Wie Anfragen verarbeitet werden](#conversation-cache). Jede hat im VRAM ihren eigenen KV-Cache mit `--ctx` Tokens |
| `--max-queue <n>` | 64 | Warten mehr Anfragen auf das Modell, gibt es `503` mit `Retry-After` (0: kein Limit) |
| `--rate-limit <n>` | aus | Anfragen pro Minute und Client-IP; darüber gibt es `429` mit `Retry-After`. `/health` und `/metrics` sind ausgenommen |
| `--no-access-log` | aus | Nicht mehr eine Zeile pro HTTP-Anfrage ausgeben (Client, Methode, Pfad, Status, Zeit) |
| `--config <file>` | keine | Optionen aus einer TOML- oder JSON-Datei lesen ([unten](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | Standardvariablen der Chat-Vorlage, z. B. `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`: Das Denken kommt in `reasoning_content`; `none`: Es bleibt in `content` |
| `--cache-slots <n>` | 8 | Im Host-RAM behaltene frühere Gespräche ([Gesprächs-Cache](#conversation-cache)); 0 schaltet ihn ab |
| `--cache-ram <MiB>` | 4096 | Host-RAM für diese Gespräche |
| `--cachez` | aus | Verlustfrei auf etwa ⅔ des RAM komprimieren ([Gesprächs-Cache](#conversation-cache)) |
| `--gpus <ids>` | eine GPU | CUDA: die Schichten auf mehrere GPUs aufteilen, z. B. `0,1`; `--gpu-layers 10,18` legt die Schichten pro GPU fest ([Details](cli.md#several-gpus)) |
| `--variant <name=path>` | keine | LFM3, CUDA: bearbeitete Kopien des Modells neben ihm bereitstellen ([Modellvarianten](#model-variants)) |
| `--offload [N]` | aus | Dichte Modelle, CUDA: die letzten N Schichten im Host-RAM; ohne Zahl so viele, wie nicht in den VRAM passen ([Details](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie`: Die GPU liest sie über PCIe; `cpu` / `cpu-hz`: Die CPU rechnet auf BF16- / komprimierten Gewichten |
| `--bit-split [MODE]` | aus | Dichte Modelle (nicht Qwen4 MoE), CUDA: etwa 44 % der BF16-Gewichte im VRAM (34 % mit `grid`), die übrigen Bits im Host-RAM, dieselben Antworten wie BF16. Nicht mit `--hz` oder `--spec` ([Details](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | freier VRAM | Nur Qwen4: VRAM für die gerouteten Experten; der Rest bleibt im Host-RAM |
| `--expert-cache` | aus | Nur Qwen4: Die meistgenutzten Experten wandern in den Experten-VRAM (×2.6 beim Decoding mit 24 GB Budget). Auf CUDA liegt jeder Experte nur einmal vor, im VRAM oder Host-RAM; auf Vulkan / Metal behält der Host-RAM alle |
| `--reserve <MiB>` | 1024 | Nur Qwen4: VRAM, der beim Platzieren der Experten frei bleibt |
| `--kv-host` | aus | Nur Qwen4: KV-Cache im Host-RAM (lange Kontexte) |

<a id="model-variants"></a>

### Modellvarianten

`--variant NAME=PATH` (wiederholbar) stellt bearbeitete Kopien des Modells neben ihm bereit. `PATH` ist ein `.amaf`-Delta (`amafloat compress --base`), gewöhnliche Gewichte (`.amaf` / `.safetensors`) oder ein Verzeichnis damit. Tensoren, die denen der Basis gleichen, werden im VRAM geteilt.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

Eine Anfrage mit `model` gleich `heretic` nutzt diese Gewichte; jeder andere Name nutzt die Basis. `/v1/models` und `/api/tags` führen beide auf. Der Wechsel dauert einige zehn Millisekunden, und jedes Modell hat eigene Einträge im Gesprächs-Cache. Nur LFM3 auf dem CUDA-Megakernel; nicht mit `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash` oder `--gpus`.

<a id="config-file"></a>

### Konfigurationsdatei

Jede Option kann auch aus einer TOML-Datei (oder `.json`) kommen: Schlüssel sind die langen Optionsnamen, Listen wiederholen die Option. Optionen auf der Kommandozeile haben Vorrang vor der Datei.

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

### Beenden

`Ctrl-C` oder `SIGTERM` (`systemctl stop`, `docker stop`) nimmt keine Verbindungen mehr an und lässt laufende Anfragen samt Streams zu Ende gehen; ein zweites `Ctrl-C` beendet sofort.

### Beispiele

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

## ✅ 5. Prüfen, ob es läuft

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

Mit `"stream": true` kommt die Antwort Token für Token (Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Unsloth Studio verbinden

Getestet mit Unsloth Studio 2026.12.5 unter Linux.

**1. Studio installieren und starten.** Einzelheiten stehen in der [Unsloth-Dokumentation](https://unsloth.ai/docs/get-started/install/linux).

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

Um Studio nur zum Chatten mit AmaFloat zu nutzen, kannst du PyTorch weglassen, das mehrere GB groß ist: `curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. Das Training in Studio ist dann nicht verfügbar.

Öffne `http://127.0.0.1:8888` und lege beim ersten Start ein Passwort an.

**2. Starte `amafloat-serve`** wie in [Abschnitt 4](#4-start-the-server), auf Port 8080 (oder jedem anderen Port als dem von Studio).

**3. Füge die Verbindung hinzu.**

1. Öffne in Studio **Settings** (Zahnradsymbol, unten links) → **Connections**.
2. Wähle unter **Add a connection** den Eintrag **Custom**.
3. Fülle aus:
   - **Connection name**: `AmaFloat` (beliebiger Name).
   - **API type**: `OpenAI Chat Completions` (Standard).
   - **Base URL**: `http://127.0.0.1:8080/v1`.
   - **API key**: leer lassen, außer du hast den Server mit `--api-key` gestartet.
4. Klicke auf **Load available models**. Studio liest `/v1/models` und hakt das Modell an.
5. Klicke auf **Add connection**. Die Verbindung erscheint als **Connected**.

**4. Chatte.** Schließe Settings, klicke im Nachrichtenfeld auf die Modellauswahl (**Select model**), öffne den Reiter **AmaFloat** und wähle das Modell. Die Sampling-Einstellungen von Studio (temperature, top-p, top-k, min-p, Penalties, maximale Tokens) werden an den Server übergeben.

Die Schaltflächen **Search** und **Tools** in Studio nutzen Tool-Aufrufe, die der Server für die Modelle Qwen, Gemma 4 und Muse Glimmer unterstützt (siehe [Tool-Aufrufe](#tool-calls)).

<a id="7-other-clients"></a>

## 🔌 7. Andere Clients

Verwende diese Einstellungen für jeden OpenAI-kompatiblen Client:

| Einstellung | Wert |
| :--- | :--- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | der Schlüssel aus `--api-key`; ohne `--api-key` beliebiger Text (er wird ignoriert) |
| Modell | die ID aus `/v1/models` (der Verzeichnisname oder `--alias`) |

**Getestete Clients.** Wir haben jeden Client unten am 2026-12-09 gegen `amafloat-serve` geprüft, mit Qwen3.5-0.8B und den hier beschriebenen Schritten:

| Client | Version | Was geprüft wurde |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | Verbindungstest, Modellliste, Chat mit Verlauf, Streaming |
| Open WebUI | 0.14.0 (Docker) | Verbindungsprüfung mit API-Schlüssel, Chat, Streaming, Chat-Titel und Anschlussfragen |
| SillyTavern | 1.19.1 | Verbindung, Modellliste, Chat, Streaming |
| LibreChat | 0.8.9 (Docker) | Eigener Endpunkt, Modellliste, Chat, Chat-Titel |
| Continue | CLI 1.5.47 | Antwort im Headless-Modus (`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, Chat, Streaming |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

Andere OpenAI-kompatible Clients sollten mit denselben Einstellungen funktionieren, wir haben sie aber nicht getestet.

### Python (Paket `openai`)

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

Open WebUI läuft meist in Docker. In einem Container ist `127.0.0.1` der Container selbst, er braucht also einen Weg zum Server auf dem Host.

**Linux (getestet):** Starte den Container im Netzwerk des Hosts. Dann ist `127.0.0.1` der Host, und der Server kann weiter nur auf `127.0.0.1` lauschen. Der Port von Open WebUI wechselt auf 3000, weil 8080 von `amafloat-serve` belegt ist:

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Öffne `http://127.0.0.1:3000`, dann:

1. Öffne **Settings** → **Connections** (im Admin-Bereich).
2. Klicke auf **+** (**Add Connection**) → **OpenAI-Compatible (Chat Completions)**.
3. Setze **URL** auf `http://127.0.0.1:8080/v1`. Lass **Auth** auf **Bearer** und gib den API-Schlüssel ein (beliebiger Text, wenn der Server ohne `--api-key` läuft).
4. Klicke auf **Verify Connection**. Open WebUI zeigt "Server connection verified".
5. Klicke auf **Save**. Das Modell erscheint in der Modellauswahl eines neuen Chats.

**macOS und Windows (Docker Desktop):** Behalte das übliche `-p 3000:8080` von Open WebUI bei und nimm `http://host.docker.internal:8080/v1` als URL. Unter Linux geht das auch mit `--add-host=host.docker.internal:host-gateway` und dem Server auf `--host 0.0.0.0`, außer eine Firewall blockiert die Docker-Bridge. `ufw` tut das standardmäßig. In dem Fall läuft die Verbindungsprüfung in eine Zeitüberschreitung; nutze dann `--network host` wie oben.

### SillyTavern

1. Klicke auf das Steckersymbol (**API Connections**).
2. **API**: **Chat Completion**.
3. **Chat Completion Source**: **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)**: `http://127.0.0.1:8080/v1`. Trage den API-Schlüssel unter **Custom API Key** ein, wenn der Server einen nutzt.
5. Klicke auf **Connect**. Der Status wechselt auf **Valid**, und das Modell erscheint unter **Available Models**.

SillyTavern sendet Systemnachrichten mitten im Gespräch. Manche Chat-Vorlagen, darunter die von Qwen3.5, akzeptieren Systemnachrichten nur am Anfang. Lehnt eine Vorlage die Nachrichten ab, verschiebt der Server sie an Stellen, die sie akzeptiert, und rendert den Prompt neu (siehe [Abschnitt 9](#9-api-reference)).

### LibreChat

Füge in `librechat.yaml` einen eigenen Endpunkt hinzu:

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

Starte LibreChat neu und wähle dann im Modellmenü **AmaFloat** → das Modell.

Das Docker-Setup von LibreChat führt die API in einem Container aus, daher besteht mit `127.0.0.1` dasselbe Problem wie bei Open WebUI. Wir haben es unter Linux mit dem Dienst `api` im Host-Netzwerk getestet, mit dieser `docker-compose.override.yml`:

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

Nimm unter Docker Desktop stattdessen `baseURL: 'http://host.docker.internal:8080/v1'`.

### Continue

Trage das Modell in die `config.yaml` von Continue ein (`~/.continue/config.yaml`):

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

Getestet mit der Continue-CLI (`cn -p "..." --config config.yaml`). Die Erweiterungen für VS Code und JetBrains lesen dieselbe `config.yaml`, wir haben sie aber nicht getestet. Im Agent-Modus kann das Modell Tools aufrufen, wenn es zu den unter [Tool-Aufrufe](#tool-calls) genannten gehört.

<a id="8-access-from-another-machine"></a>

## 🌐 8. Zugriff von einem anderen Rechner

Standardmäßig nimmt der Server nur Verbindungen vom selben Rechner an. Du hast zwei Möglichkeiten:

- **SSH-Tunnel** (empfohlen): Führe auf dem Client-Rechner `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` aus und nutze dort `http://127.0.0.1:8080/v1`.
- **Im Netzwerk lauschen:** `--host 0.0.0.0 --api-key <secret>`, dann `http://<gpu-host>:8080/v1` mit diesem Schlüssel. Der Server spricht einfaches HTTP. Nutze das nur in einem vertrauenswürdigen Netzwerk oder setze einen TLS-Reverse-Proxy davor.

<a id="9-api-reference"></a>

## 📖 9. API-Referenz

| Methode | Pfad | Beschreibung |
| :--- | :--- | :--- |
| `GET` | `/health` | `{"status":"ok"}`, sobald das Modell geladen ist |
| `GET` | `/v1/models` | Das Modell und seine `--variant`-Kopien; `meta.n_ctx` ist die Kontextlänge |
| `POST` | `/v1/chat/completions` | Chat; `stream` für SSE |
| `POST` | `/v1/completions` | Vervollständigung von Rohtext; `stream` für SSE |
| `POST` | `/v1/audio/speech` | Sprachsynthese, wenn das Modell ein Sprachmodell ist ([Doku](speech.md)) |
| `POST` | `/apply-template` | Gibt `{"prompt": ...}` zurück: den Chat-Prompt, den das Modell sähe |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Prometheus-Zähler: Anfragen, Tokens, Zeit, Warteschlange, Cache |
| `POST` | `/v1/messages` | Messages-API von Anthropic ([unten](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic: Länge des Prompts |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | Ollama-API ([unten](#ollama-api)) |

**Unterstützte Anfragefelder (OpenAI):** `messages`, `prompt`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (eine Zeichenkette oder eine Liste), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`, `tool_choice`, `response_format`, `n` (bis 16), `logprobs`, `top_logprobs` (bis 20), `logit_bias`, `echo` (`/v1/completions`) sowie zwei Felder, die nicht von OpenAI stammen: `json_schema` (ein Schema, wie in llama.cpp) und `grammar` (eine [Lark-Grammatik](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md) im Dialekt von llguidance). Andere Felder werden ignoriert.

- **`n`:** Die Antworten werden nacheinander generiert, mit den Seeds `seed`, `seed + 1`, ... Der Prompt wird einmal verarbeitet.
- **`logprobs`:** Log-Wahrscheinlichkeiten der eigenen Verteilung des Modells (vor Sampling-Einstellungen, `logit_bias` und Einschränkungen). `/v1/completions` nimmt `logprobs: <k>` wie in der alten API.
- **`echo`** (`/v1/completions`): Der Text beginnt mit dem Prompt. Mit `logprobs` bekommen auch die Tokens des Prompts Log-Wahrscheinlichkeiten (das erste `null`), und `max_tokens: 0` liefert nur diese: ein Perplexitäts-Bewerter. Der Prompt wird dann Token für Token aus einem leeren Cache eingespeist, wie bei `amafloat-run --ppl`, sodass beide dieselbe Perplexität ergeben (Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023 Tokens: beide Male `12.5496`).
- **`logit_bias`:** `{"<token id>": bias}`, wird zu den Logits addiert; `-100` verbietet ein Token. `/tokenize` liefert die IDs.

- **Sampling-Standardwerte** kommen aus der `generation_config.json` des Modells. `temperature: 0` ist Greedy-Decoding.
- **`max_tokens`** ist beim Chat standardmäßig der Rest des Kontexts und bei `/v1/completions` 16 (wie in der OpenAI-API).
- **Chat-Vorlage:** die eigene Jinja-Vorlage des Modells (`chat_template.jinja` oder `chat_template` in `tokenizer_config.json`), gerendert wie in `transformers`. Modelle ohne Vorlage bekommen ChatML oder Llama 3, je nach ihren Spezial-Tokens.
- **Denkende Modelle** (Qwen3, Qwen3.5, Qwen4) folgen dem Standard ihrer Vorlage: Bei Qwen3.5 ist das Denken aus, bei Qwen3 an. Schalte es pro Anfrage mit `"chat_template_kwargs": {"enable_thinking": true}` ein oder aus. Der Denktext kommt in `reasoning_content` zurück, getrennt von `content`, außer der Server läuft mit `--reasoning-format none`.
- **Der Inhalt einer Nachricht** kann eine Zeichenkette oder eine Liste von Teilen `{"type": "text"}` sein. Eine Rolle `developer` wird wie `system` behandelt.
- **Strenge Vorlagen:** Lehnt die Chat-Vorlage die Nachrichten ab, ordnet der Server sie um und rendert den Prompt neu. Die führenden Systemnachrichten werden zu einer, spätere Systemnachrichten werden zu Nutzernachrichten, und aufeinanderfolgende Nachrichten derselben Rolle werden verbunden. Bleibt keine Nutzernachricht übrig, wird die Systemnachricht zur Nutzernachricht. Erst wenn auch das scheitert, bekommt die Anfrage den Fehler der Vorlage (400).
- **`finish_reason`** ist `stop` (Ende der Sequenz, eine Stopp-Zeichenkette oder das Ende einer Grammatik), `length` (`max_tokens` erreicht oder Kontext voll) oder `tool_calls`.
- **Fehler** nutzen das OpenAI-Format: `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 Tool-Aufrufe

Eine Anfrage mit `tools` bekommt sie in ihren Prompt, geschrieben von der Chat-Vorlage des Modells. Ruft das Modell ein Tool auf, enthält die Antwort `tool_calls` im OpenAI-Format und `finish_reason: "tool_calls"`. Schicke das Ergebnis als `tool`-Nachricht zurück, wie bei der OpenAI-API.

| Aufrufformat | Modelle |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **Streaming:** Der Text vor einem Aufruf wird wie gewohnt gestreamt. Der Aufruf selbst kommt in einem Stück, sobald das Modell ihn beendet hat, mit der ganzen `arguments`-Zeichenkette.
- **`tool_choice`:** `"auto"` (Standard) lässt das Modell entscheiden; ein fehlerhafter Aufruf kommt dann als normales `content` zurück. `"required"` oder `{"type": "function", "function": {"name": ...}}` macht die Antwort per Grammatik zu einem Aufruf: Im JSON-Format folgen die Argumente dem Schema des Tools; in den anderen Formaten legt die Grammatik den Funktionsnamen und den Aufbau des Aufrufs fest, nicht die Typen der Argumente. `"none"` lässt die Tools aus dem Prompt weg.
- Andere Modelle (SmolLM2, LFM3 ohne Chat-Vorlage, ...) bekommen die Tools nur dann in den Prompt, wenn ihre Vorlage sie unterstützt, und ihre Aufrufe kommen als Text zurück.

> [!TIP]
> Getestet mit Qwen3-0.6B, Qwen3.5-0.8B und Gemma 4 E2B: ein Aufruf, das Ergebnis des Tools, dann die endgültige Antwort, mit und ohne Streaming.

<a id="structured-output"></a>

### 🧩 Strukturierte Ausgabe

`response_format` macht die Antwort zu gültigem JSON:

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

Der Server maskiert jedes Token, das das Schema nicht erlaubt ([llguidance](https://github.com/guidance-ai/llguidance)). Ein denkendes Modell denkt zuerst; die Einschränkung beginnt nach `</think>`. Dasselbe geht mit `/v1/completions`, mit `format` von Ollama und mit dem Feld `grammar`.

> [!TIP]
> Nenne dem Modell die Felder auch im Prompt. Die Maske entfernt nur Tokens: Ein Modell, das ein vom Schema verbotenes Feld hinzufügen will, wählt weiter aus dem, was übrig ist (zum Beispiel weitere Ziffern einer Zahl).

<a id="ollama-api"></a>

### 🦙 Ollama-API

Clients, die nur Ollama sprechen, verbinden sich mit `http://127.0.0.1:8080` (ohne `/v1`). `/api/chat` und `/api/generate` streamen standardmäßig NDJSON, wie Ollama; `"stream": false` gibt ein einzelnes Objekt zurück. Unterstützt: `messages` (mit `tool_calls`, `tool_name`, `thinking`), `tools`, `format` (`"json"` oder ein Schema), `think`, `system`, `raw` und in `options`: `temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps` und `/api/show` beschreiben das geladene Modell. Das Feld `model` einer Anfrage zählt nur mit [`--variant`](#model-variants); jeder andere Name nutzt das geladene Modell.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ Anthropic-API

`POST /v1/messages` nimmt Messages-Anfragen von Anthropic an: `system`, `messages` mit Blöcken aus Text, `tool_use`, `tool_result` und `thinking`, `tools` (`input_schema`), `tool_choice` (`auto`, `any`, `tool`, `none`), `thinking` (`enabled` / `disabled`: das `enable_thinking` der Vorlage), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`. Streaming sendet die üblichen Ereignisse (`message_start`, `content_block_*`, `message_delta`, `message_stop`). Der API-Schlüssel gehört in `x-api-key`. Denkblöcke tragen eine leere `signature`.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### Wie Anfragen verarbeitet werden

- **Eine nach der anderen oder bis zu vier (`--parallel <n>`).** Standardmäßig bedient eine Modellinstanz die Anfragen der Reihe nach, die übrigen warten in einer Warteschlange. Mit `--parallel 4` werden bis zu vier gemeinsam generiert: Ein Schritt liest (und dekodiert mit `--hz`) die Gewichte einmal und gibt jeder Anfrage ihr nächstes Token. Die Logits eines Schritts sind bitidentisch zu denen, die die Anfrage allein bekäme, Greedy-Antworten hängen also nicht von den Nachbarn ab. (Die Ergebnisse des Prompts selbst können in den letzten Bits abweichen, siehe *Prompt-Geschwindigkeit* unten.) Prompts werden blockweise zwischen den Schritten verarbeitet: Ein langer Prompt bremst die anderen Anfragen, hält sie aber nicht an. Eine einzelne Anfrage läuft mit voller Geschwindigkeit, auch mit `--spec`. Der Preis ist VRAM: `n` KV-Caches mit je `--ctx` Tokens (dazu die DeltaNet- und Faltungszustände von Qwen3.5, Qwen4, Dory 2.0 und LFM3). CUDA-Megakernel auf einer GPU: jedes Modell; oder `--backend vulkan`: jedes Modell, das diese Engine ausführt. Nicht mit `--mtp`, `--dflash`, `--assistant` oder `--gpus`. Es läuft auch auf Metal, dort aber noch ohne Gewinn: Die Kernel lesen die Gewichte einmal pro Anfrage. Qwen4 und `--kvz` mit `--parallel` sind auf Metal nicht geprüft.
  - 🗜️ **`--kvz`:** Die Caches aller Anfragen teilen sich einen Überlaufpool; was eine beendete Anfrage dort hinterlassen hat, wird verworfen, wenn ihr Slot wieder benutzt wird.
  - 🪓 **`--bit-split`** (CUDA): Die Entwürfe der Anfragen werden gemeinsam geprüft, sodass die exakten Gewichte nur einmal für alle über PCIe gehen. Greedy-Antworten sind die von `--bit-split` allein. Die Entwürfe einer Anfrage teilen sich ohnehin eine Prüfung, der Gewinn ist also klein: Sechs kurze Anfragen auf Qwen3-0.6B mit `grid` brauchten 6.4 s statt 6.7 (RTX 3050).
  - 🧩 **Qwen4 MoE:** Die dichten Matrizen werden einmal pro Schritt gelesen, die gerouteten Experten einmal pro Anfrage. `--expert-cache` bedient alle Anfragen; mit `--kv-host` liegen die KV-Caches aller im Host-RAM. Die automatische Expertenplatzierung lässt Platz für die zusätzlichen Caches.

  RTX 3050 Laptop, ein Schritt für eine Anfrage gegen einen Schritt für zwei und für vier (Median in ms; Prompts mit 600 Tokens auf CUDA, 200 auf Vulkan), und die gesamte Beschleunigung:

  | CUDA | 1 Anfrage | 2 Anfragen | 4 Anfragen | Tok/s gesamt, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 Anfrage | 2 Anfragen | 4 Anfragen | Tok/s gesamt, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **So liest man die Zahlen.** Eine oder zwei Anfragen brauchen einen Schritt für zwei Tokens, drei oder vier einen für vier Tokens; eine dritte Anfrage verlängert den Schritt also, und eine vierte ist fast umsonst. `--hz` gewinnt weniger als BF16: Sein Einzelschritt ist schon schneller, und das Multiplizieren der dekodierten Gewichte mit der Eingabe jeder Anfrage ist Arbeit, die mit den Anfragen wächst.
- **Wiederverwendung des Präfixes.** Der Server behält die bereits verarbeiteten Tokens. Ein neuer Prompt verarbeitet nur, was er nicht mit ihnen gemeinsam hat. Bei reinen Attention-Modellen (Llama-artig, Qwen2/3, Gemma 4) zählt jedes gemeinsame Präfix, daher kostet eine neu generierte Antwort oder eine weitere Auswahl von `n` ein Token Prefill.
- **Gesprächs-Cache.** Wechselt der Server zu einem anderen Gespräch, kopiert er den Modellzustand (die benutzten KV-Zeilen plus DeltaNet- und Faltungszustände) in den Host-RAM, bis zu `--cache-slots` Gespräche und `--cache-ram` MiB, wobei das am längsten nicht genutzte zuerst verworfen wird. Bei der Rückkehr zu einem Gespräch wird sein Zustand zurückkopiert, statt es neu zu verarbeiten. Bei Qwen3.5, Qwen4, LFM3 und Dory 2.0, deren Zustand nicht zurückgehen kann, und auf CUDA bei Modellen mit Attention über ein gleitendes Fenster (Gemma 4, Muse Glimmer), die etwa einen Prompt-Block zurückgehen können ([KV-Ringe](cli.md#kv-rings)), sichert der Server den Zustand außerdem am Ende jedes Gesprächs vor dem Zug des Assistenten: Die nächste Runde, eine neu generierte Antwort und `n` starten alle von dort, obwohl die Vorlage von Qwen3.5 frühere Assistentenbeiträge umschreibt. Funktioniert mit `--kvz` und bei Qwen4 mit `--expert-cache`, `--kv-host` und `--gpus`.
- **Komprimierter Gesprächs-Cache (`--cachez`).** Die gesicherten Zustände brauchen etwa ⅔ des RAM, dasselbe `--cache-ram` fasst also 1.5-mal so viele Gespräche, und ein wiederhergestelltes geht Bit für Bit weiter. Ein Hintergrund-Thread komprimiert sie, das Sichern kostet eine Anfrage daher nicht mehr als ohne `--cachez`; die Dekompression verlängert einen Wechsel bei Chats mit 1k–3k Tokens auf einem Laptop mit 6 Kernen um 0.02–0.12 s. Während der Kompression ist das Decoding bis zu 3 % langsamer. Bis zu zwei noch nicht komprimierte Zustände kommen zu `--cache-ram` hinzu. `/metrics` zeigt den genutzten RAM als `amafloat_cache_bytes` und den Wert ohne `--cachez` als `amafloat_cache_raw_bytes`. Zahlen: [README](README.md#cachez).
- **Prompt-Geschwindigkeit.** Der Prompt wird in Stapeln von bis zu 512 Tokens (1024 mit `--hz`) als GEMM verarbeitet, um ein Vielfaches schneller als das Decoding. Die letzten Bits der Ergebnisse eines Prompts hängen davon ab, wie er in Stapel zerlegt wird: vom freien VRAM (der ihre Größe bestimmt) und davon, wie viel des Prompts schon im Cache lag. Eine lange Greedy-Antwort kann daher nach einer anderen Folge von Anfragen eine andere Wendung nehmen, mit oder ohne `--parallel`.
- **Abbruch.** Trennt der Client die Verbindung, stoppt die Generierung.

<a id="mock-engine"></a>

### 🧪 Clients ohne GPU testen (`--engine mock`)

`--engine mock` lädt keine Gewichte und braucht keine GPU: nur `config.json` und `tokenizer.json` aus dem Modellverzeichnis. Das „Modell“ antwortet Token für Token mit dem Text des letzten `<<reply>>...<</reply>>` im Gespräch (oder `Hello from the mock model.`), sodass sich ein Client, eine Agentenschleife oder ein Hin und Her mit Tool-Aufruf mit bekannten Ausgaben testen lässt. Alles andere ist der echte Server: Chat-Vorlage, Streaming, Abtrennen des Denkens, Auswertung der Tool-Aufrufe, Grammatiken, Gesprächs-Cache. `AMAF_MOCK_TOKEN_MS=50` verlangsamt jedes Token.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../../../scripts/test_serve.py) lässt den Server so gegen die offiziellen Python-Clients von `openai`, `anthropic` und `ollama` laufen (Chat, Streaming, Denken, Tools, erzwungene Tool-Wahl, JSON-Schema, Logprobs, Logit-Bias, `n`, Stopp, Fehler, Cache, Ratenlimit, Warteschlangenlimit, sauberes Beenden, Konfigurationsdatei, CORS), in etwa 10 Sekunden:

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> Kein CUDA-Toolkit auf dem Rechner? Der Server lässt sich ohne bauen, dann nur mit der Mock-Engine (und candle mit `--cpu`). Die CI führt die Tests bei jedem Push so aus:
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` richtet `test_serve.py` auf einen anderen Build.

<a id="10-limitations"></a>

## ⚠️ 10. Einschränkungen

- Tool-Aufrufe nur in den unter [Tool-Aufrufe](#tool-calls) genannten Formaten.
- Strukturierte Ausgabe braucht einen BPE-Tokenizer auf Byte-Ebene oder mit Byte-Rückfall (jedes unterstützte Modell hat einen).
- Nur Text: keine Bilder und kein Audio.
- Höchstens vier Anfragen werden gleichzeitig erzeugt (`--parallel`), und nicht mit `--mtp`, `--dflash`, `--assistant`, `--gpus` oder wenn Qwen4s Experten von der SSD gestreamt werden (`AMAF_Q4_SSD`): Dann laufen die Anfragen einzeln. Die `n` Varianten einer Anfrage laufen nacheinander.
- Die Bewertung des Prompts (`echo` mit `logprobs`) lässt die anderen Anfragen warten, bis sie fertig ist.
- Spekulatives Decoding deckt Greedy- und Sampling-Anfragen ab (temperature, Strafen, Grammatiken, logit bias, logprobs), solange jeweils nur eine Anfrage erzeugt wird. Jedes Token wird aus den exakten Logits gezogen, und ein Entwurf zählt nur, wenn er das gezogene Token ist; ein Seed ergibt also mit und ohne dieselbe Antwort. Je höher die temperature, desto weniger Entwürfe treffen. `--spec` / `--mtp` / `--dflash` auf dem CUDA-Megakernel; `--spec` / `--dflash` auch auf Vulkan (reine Attention-Modelle der Llama-Art, Muse Glimmer für `--dflash` und Qwen4; ohne `--kvz`; eine 4-Token-Prüfung kostet etwa 1.4–1.5 Schritte auf einer RTX 3050). Mit `--dflash` wird eine aus dem RAM-Cache wiederhergestellte Unterhaltung (Engines, die nicht zurückspulen können) bis zur nächsten neuen Unterhaltung ohne Entwürfe dekodiert.
- Metal (`--backend metal`) ist in CPU-Emulation und mit `aarch64-apple-darwin`-Builds geprüft, aber noch nicht auf Apple-Silicon-Hardware abgestimmt. `--engine candle --cpu` läuft auf der CPU, ist aber eine langsame Referenzimplementierung.

<a id="11-troubleshooting"></a>

## 🛠️ 11. Fehlerbehebung

| Symptom | Ursache und Abhilfe |
| :--- | :--- |
| Fehler `bind 127.0.0.1:8080` | Der Port ist belegt (ein anderer llama-server, Jupyter, ...). Nimm `--port 8081` |
| `out of memory` beim Laden | Die Gewichte passen nicht in den VRAM. Nimm `--hz`, ein kleineres `--ctx` oder ein kleineres Modell. Bei Qwen4 senke `--expert-vram` |
| `prompt has N tokens; the context is M` | Das Gespräch ist länger als der Kontext. Erhöhe `--ctx` (Llama-artig und Qwen4) oder beginne einen neuen Chat |
| Studio: "No /models endpoint at this URL" | Die Basis-URL muss auf `/v1` enden, z. B. `http://127.0.0.1:8080/v1` |
| Ein Client in Docker kann sich nicht verbinden, oder seine Verbindungsprüfung läuft in eine Zeitüberschreitung | In einem Container ist `127.0.0.1` der Container. Starte ihn unter Linux mit `--network host`; nimm unter Docker Desktop `host.docker.internal`. Siehe [Open WebUI](#open-webui) |
| `401 invalid API key` | Der Server wurde mit `--api-key` gestartet. Trage denselben Schlüssel im Client ein |
| `429 rate limit ... exceeded` | Mehr Anfragen pro Minute, als `--rate-limit` von dieser IP erlaubt. Warte `Retry-After` Sekunden oder erhöhe das Limit |
| `503 server busy` | `--max-queue` Anfragen warten bereits (standardmäßig laufen sie einzeln). Versuche es später erneut oder erhöhe `--parallel` oder `--max-queue` |
| Die Antwort besteht nur aus Denken, mit leerem `content` | Dem Modell gingen beim Denken die `max_tokens` aus. Erhöhe `max_tokens` oder schalte das Denken mit `chat_template_kwargs` ab |
| `no chat template ... /v1/chat/completions disabled` | Das Modell hat weder eine Chat-Vorlage noch bekannte Spezial-Tokens (ein Basismodell). Nimm `/v1/completions` |
| Der erste Build scheitert in den Kerneln von candle | Prüfe, ob `nvcc --version` funktioniert, ob `CUDA_PATH` / `CUDA_ROOT` bei Bedarf gesetzt ist und ob unter Windows/CUDA 13+ `vcvars64.bat` und `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` aktiv sind |

---

⬅️ [Kommandozeile](cli.md) · [🌐 Alle Sprachen](../README.md) · [Diffusion](diffusion.md) ➡️
