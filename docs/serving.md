# 🛰️ Serving AmaFloat models over OpenAI, Ollama and Anthropic APIs

🌐 **English** · [Русский](i18n/ru/serving.md) · [简体中文](i18n/zh-CN/serving.md) · [日本語](i18n/ja/serving.md) · [한국어](i18n/ko/serving.md) · [Español](i18n/es/serving.md) · [Português (Brasil)](i18n/pt-BR/serving.md) · [Français](i18n/fr/serving.md) · [Deutsch](i18n/de/serving.md) · [Italiano](i18n/it/serving.md) · [Türkçe](i18n/tr/serving.md)

`amafloat-serve` runs a model on the AmaFloat engine (CUDA megakernel, Vulkan, or Metal) and serves it over HTTP with
three APIs at once: OpenAI (`/v1/chat/completions`), Ollama (`/api/chat`) and Anthropic
(`/v1/messages`). Any client that talks one of them can use it: Unsloth Studio, Open WebUI,
the `openai`, `ollama` and `anthropic` Python packages, `curl`, and others.

> [!NOTE]
> The weights stay losslessly compressed in VRAM (`--hz`). The outputs are the same as
> BF16 bit for bit, in about 2/3 of the memory.

- 📋 [1. Requirements](#1-requirements)
- 🔨 [2. Build](#2-build)
- 📥 [3. Get a model](#3-get-a-model)
- 🚀 [4. Start the server](#4-start-the-server)
- ✅ [5. Check that it works](#5-check-that-it-works)
- 🦥 [6. Connect Unsloth Studio](#6-connect-unsloth-studio)
- 🔌 [7. Other clients](#7-other-clients)
- 🌐 [8. Access from another machine](#8-access-from-another-machine)
- 📖 [9. API reference](#9-api-reference)
- ⚠️ [10. Limitations](#10-limitations)
- 🛠️ [11. Troubleshooting](#11-troubleshooting)

<a id="1-requirements"></a>

## 📋 1. Requirements

**Quickest path (no CUDA toolkit or Rust needed):** install the PyPI package (`pip install amafloat`) or download a ZIP from [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) (Windows x64 and Linux x86-64 glibc 2.39+, Vulkan 1.2 driver on AMD / Intel / NVIDIA, plus `curl`) and run `amafloat serve owner/model` — see [the CLI guide](cli.md).

**For source builds** (required for the CUDA megakernel, `--mtp`, or Metal on macOS):

- **CUDA (NVIDIA):** Turing or newer (`sm_75+`: T4, RTX 20xx–50xx, A10, A100, L4, H100, ...), CUDA toolkit (12.x or 13.x) with a matching driver (`nvidia-smi`), Linux or Windows. GTX 10xx and P100: see [Older NVIDIA GPUs](older-gpus.md).
- **Vulkan (AMD / Intel / NVIDIA):** Vulkan 1.2 driver and `glslc` (shaderc / Vulkan SDK).
- **Metal (Apple Silicon):** macOS with Metal 3, `glslc`, and `spirv-cross` (`brew install shaderc spirv-cross`; not yet run on Apple hardware).
- **CPU / Mock only:** no GPU toolkit required (`--no-default-features`).
- **Rust:** install with [rustup](https://rustup.rs).

<a id="2-build"></a>

## 🔨 2. Build

```bash
git clone https://github.com/AmaLS367/AmaFloat
cd AmaFloat
cargo build --release -p amafloat-cli -p amafloat-engine                                              # CUDA (default)
# Or without CUDA:
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan  # Vulkan
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/metal   # Metal (macOS)
```

This builds three binaries in `target/release/`:

| Binary | Purpose |
| :--- | :--- |
| `amafloat` | Chat, download models, start the server, compress `.safetensors` to `.amaf` ([guide](cli.md)) |
| `amafloat-run` | Run one prompt from the command line (speed, VRAM, perplexity) |
| `amafloat-serve` | The server (OpenAI, Ollama and Anthropic APIs) |

The CUDA toolkit is auto-detected from `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH`, or standard paths (`.cargo/config.toml` only sets `CUDA_COMPUTE_CAP` and `CUDARC_CUDA_VERSION`). On Windows with CUDA 13+, build from a Visual Studio x64 Native Tools prompt (`vcvars64.bat`) with `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` (needed by `candle-kernels`), and add `<CUDA>\bin\x64` to `PATH` if running the compiled `.exe` directly outside `cargo run`.

**GTX 10xx or P100?** They need their own build with CUDA 12: see [Older NVIDIA GPUs](older-gpus.md).

The first build takes a while, mostly to compile candle's CUDA kernels. On a 2-core
machine it takes about 25 minutes.

<a id="3-get-a-model"></a>

## 📥 3. Get a model

**Option A: a ready-made model.** The
[AmaFloat collection](https://hf.co/collections/AmaLS367/amafloat) on Hugging Face has
models already compressed to `.amaf`, with their config and tokenizer:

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
- `AmaLS367/SenseNova-Loop-9B-AmaFloat` (needs AmaFloat 0.3.0)
- `AmaLS367/NVIDIA-Nemotron-Labs-Dory2.0-4B-AmaFloat` (needs AmaFloat 0.3.0 built from source with CUDA)
- `AmaLS367/Muse-Glimmer-1.5-30B-AmaFloat` (about 38 GB of VRAM)
- `AmaLS367/Qwen4-35B-A3B-AmaFloat` (MoE, 76 GB: experts that do not fit in VRAM run from host RAM)

With `--hz` the weights take about 2/3 of their BF16 size, roughly 1.35 GB of VRAM per
billion parameters. Leave about 1 GB more for the KV cache and buffers. Qwen4-35B-A3B is
the exception: with all experts in host RAM it takes 4129 MiB of VRAM plus the CUDA
context, and host RAM holds the experts
that do not fit (up to 44920 MiB, see
[model-benchmarks.md](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram)).

**Option B: compress a model yourself.** Download the original BF16 model, then
compress its weights:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir models/qwen3.5-0.8B
./target/release/amafloat compress models/qwen3.5-0.8B models/qwen3.5-0.8B-amaf
# Optional bit-exact check, one shard at a time:
./target/release/amafloat verify models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors \
    models/qwen3.5-0.8B-amaf/model.safetensors-00001-of-00001.amaf
```

A directory compresses to a directory of `.amaf` shards, one per `.safetensors` file. Keep the original directory:
the server reads `config.json`, `tokenizer.json` and the chat template from it.

**Supported architectures:** Qwen3.5, SenseNova-Loop, Qwen4 MoE, Dory 2.0 (CUDA only), Muse Glimmer 1.5, and Llama-like models (Llama,
Mistral, Qwen2/2.5, Qwen3, K2 Horizon, Phi-3 / Phi-3.5 / Phi-4-mini, LFM3, Gemma 4, Nanbeige 4.3). The weights must be BF16.

<a id="4-start-the-server"></a>

## 🚀 4. Start the server

```bash
# Option A (the downloaded directory has both the .amaf files and the config)
./target/release/amafloat-serve --model models/Qwen3.5-0.8B-AmaFloat \
    --weights models/Qwen3.5-0.8B-AmaFloat --hz

# Option B (config from the original directory, weights from the compressed one)
./target/release/amafloat-serve --model models/qwen3.5-0.8B \
    --weights models/qwen3.5-0.8B-amaf --hz
```

When it is ready it prints:

```
megakernel: 32 blocks, 121 ops, context 8192
load: 4.73s
chat template: tokenizer_config.json
listening on http://127.0.0.1:8080/v1
```

The server is now at `http://127.0.0.1:8080/v1`. It prints one line per request with the
prefill and decode speed.

### Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--model <dir>` | required | Directory with `config.json`, `tokenizer.json` and the tokenizer config |
| `--weights <path>...` | the model's `*.safetensors` | `.amaf` files, or a directory of `.amaf` shards |
| `--hz` | off | Keep the weights compressed in VRAM (recommended). Without it the weights are BF16 in VRAM |
| `--kvz` | off | Lossless compressed KV cache (`~0.77–0.81×` KV VRAM) on Llama-like, LFM3, Qwen3.5, SenseNova-Loop, Gemma 4, Muse Glimmer, and Qwen4; not Dory 2.0 |
| `--spec` | off | Speculative decoding with prompt-lookup drafts, for greedy and sampled requests, structured output and logprobs (CUDA megakernel; Vulkan for attention-only Llama-like models and Qwen4 without `--kvz`; the same output as without it, for the same seed) |
| `--mtp` | off | Qwen3.5 and SenseNova-Loop only (CUDA megakernel, implies `--spec`, not with `--kvz`): draft with the `mtp.*` head |
| `--dflash <dir>` | off | DFlash 2 draft model (`config.json` + `.amaf` or `.safetensors`) for Llama-like targets such as Nanbeige 4.3, and Muse Glimmer / Qwen4 on one GPU (CUDA megakernel or Vulkan, implies `--spec`, not with `--kvz` / `--mtp`) |
| `--assistant <dir>` | off | Google's Gemma 4 assistant (`google/gemma-4-E2B-it-assistant` / `-E4B-`) as the draft model for the Gemma 4 it belongs to (CUDA megakernel on one GPU, implies `--spec`, not with `--kvz` / `--bit-split` / `--parallel`) |
| `--backend <api>` | `cuda` (if built), else `metal` / `vulkan` | GPU backend: `cuda`, `vulkan`, `metal`, or [`opengl`](older-gpus.md#opengl) (Linux, very old GPUs) |
| `--device <n>` | first discrete GPU | Vulkan device index (in `gpu-bench list` order, or `AMAF_VK_DEVICE`) |
| `--engine <name>` | `fast` | `fast`, `candle` (CPU reference with `--cpu`), or `mock` ([GPU-free client testing](#mock-engine)) |
| `--ctx <n>` | 4096 | Context length (KV cache) for Llama-like and Qwen4 models. Qwen3.5 always has 8192 |
| `--host <addr>` | `127.0.0.1` | Address to listen on; `0.0.0.0` for every interface |
| `--port <n>` | `8080` | Port |
| `--alias <name>` | directory name | Model id reported by `/v1/models` |
| `--api-key <key>` | none | Require `Authorization: Bearer <key>` (or `x-api-key: <key>`). Repeat it, or separate keys with commas, to accept several; `AMAFLOAT_API_KEY` works too |
| `--cors-origin <url>` | any origin | Browser origins allowed by CORS, e.g. `http://localhost:3000`; repeat for several |
| `--parallel <n>` | 1 | Requests generated at the same time (1–4), see [How requests are processed](#conversation-cache). Each has its own KV cache of `--ctx` tokens in VRAM |
| `--max-queue <n>` | 64 | Requests waiting for the model beyond this get `503` with `Retry-After` (0: no limit) |
| `--rate-limit <n>` | off | Requests per minute per client IP; more get `429` with `Retry-After`. `/health` and `/metrics` are exempt |
| `--no-access-log` | off | Stop printing one line per HTTP request (client, method, path, status, time) |
| `--config <file>` | none | Read options from a TOML or JSON file ([below](#config-file)) |
| `--chat-template-kwargs <json>` | `{}` | Default chat template variables, e.g. `'{"enable_thinking": true}'` |
| `--reasoning-format <fmt>` | `deepseek` | `deepseek`: thinking goes to `reasoning_content`; `none`: it stays in `content` |
| `--cache-slots <n>` | 8 | Earlier conversations kept in host RAM ([Conversation cache](#conversation-cache)); 0 turns it off |
| `--cache-ram <MiB>` | 4096 | Host RAM for those conversations |
| `--cachez` | off | Compress them without loss to about ⅔ of the RAM ([Conversation cache](#conversation-cache)) |
| `--gpus <ids>` | one GPU | CUDA: split the layers over several GPUs, e.g. `0,1`; `--gpu-layers 10,18` sets the layers per GPU ([details](cli.md#several-gpus)) |
| `--variant <name=path>` | none | LFM3, CUDA: serve edited copies of the model next to it ([Model variants](#model-variants)) |
| `--offload [N]` | off | Dense models, CUDA: the last N layers in host RAM; without a number, as many as do not fit in VRAM ([details](cli.md#models-larger-than-vram)) |
| `--offload-mode <mode>` | `pcie` | `pcie`: the GPU reads them over PCIe; `cpu` / `cpu-hz`: the CPU computes on BF16 / compressed weights |
| `--bit-split [MODE]` | off | Dense models (not Qwen4 MoE), CUDA: about 44 % of the BF16 weights in VRAM (34 % with `grid`), the other bits in host RAM, the same answers as BF16. Not with `--hz` or `--spec` ([details](cli.md#half-the-vram-for-the-weights---bit-split)) |
| `--expert-vram <MiB>` | free VRAM | Qwen4 only: VRAM for the routed experts; the rest stay in host RAM |
| `--expert-cache` | off | Qwen4 only: the most used experts move into the expert VRAM (×2.6 decode at a 24 GB budget). On CUDA each expert is kept once, in VRAM or host RAM; on Vulkan / Metal host RAM keeps all of them |
| `--reserve <MiB>` | 1024 | Qwen4 only: VRAM to leave free when placing the experts |
| `--kv-host` | off | Qwen4 only: KV cache in host RAM (long contexts) |

<a id="model-variants"></a>

### Model variants

`--variant NAME=PATH` (repeatable) serves edited copies of the model next to it. `PATH` is a delta `.amaf` (`amafloat compress --base`), ordinary weights (`.amaf` / `.safetensors`) or a directory of them. Tensors equal to the base's are shared in VRAM.

```bash
amafloat-serve --model models/lfm3-1.7b --hz --variant heretic=heretic.amaf
```

A request whose `model` is `heretic` runs those weights; any other name runs the base. `/v1/models` and `/api/tags` list both. Switching takes tens of milliseconds, and each model keeps its own entries in the conversation cache. LFM3 on the CUDA megakernel only; not with `--parallel`, `--spec`, `--kvz`, `--mtp`, `--dflash` or `--gpus`.

<a id="config-file"></a>

### Config file

Every option can also come from a TOML (or `.json`) file: keys are the long option names,
lists repeat the option. Options on the command line win over the file.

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

### Stopping

`Ctrl-C` or `SIGTERM` (`systemctl stop`, `docker stop`) stops accepting connections and
lets the requests in flight finish, streams included; a second `Ctrl-C` quits at once.

### Examples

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

## ✅ 5. Check that it works

```bash
curl http://127.0.0.1:8080/health
# {"status":"ok"}

curl http://127.0.0.1:8080/v1/models

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "temperature": 0
}'
```

Add `"stream": true` to receive the answer token by token (Server-Sent Events).

<a id="6-connect-unsloth-studio"></a>

## 🦥 6. Connect Unsloth Studio

Tested with Unsloth Studio 2026.12.5 on Linux.

**1. Install and start Studio.** See the
[Unsloth docs](https://unsloth.ai/docs/get-started/install/linux) for details.

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth studio -p 8888
```

To use Studio only for chat with AmaFloat, you can skip PyTorch, which is several GB:
`curl -fsSL https://unsloth.ai/install.sh | UNSLOTH_NO_TORCH=1 sh`. Training in Studio
then is not available.

Open `http://127.0.0.1:8888` and create a password on first launch.

**2. Start `amafloat-serve`** as in [section 4](#4-start-the-server), on port 8080 (or any
port other than Studio's).

**3. Add the connection.**

1. In Studio, open **Settings** (gear icon, bottom left) → **Connections**.
2. Under **Add a connection**, pick **Custom**.
3. Fill in:
   - **Connection name**: `AmaFloat` (any name).
   - **API type**: `OpenAI Chat Completions` (the default).
   - **Base URL**: `http://127.0.0.1:8080/v1`.
   - **API key**: leave empty, unless you started the server with `--api-key`.
4. Click **Load available models**. Studio reads `/v1/models` and ticks the model.
5. Click **Add connection**. The connection shows as **Connected**.

**4. Chat.** Close Settings, click the model picker in the message box (**Select model**),
open the **AmaFloat** tab and pick the model. Studio's sampling settings (temperature,
top-p, top-k, min-p, penalties, max tokens) are passed to the server.

Studio's **Search** and **Tools** buttons use tool calls, which the server supports for
the Qwen, Gemma 4 and Muse Glimmer models (see [Tool calls](#tool-calls)).

<a id="7-other-clients"></a>

## 🔌 7. Other clients

Use these settings for any OpenAI-compatible client:

| Setting | Value |
| :--- | :--- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | the key from `--api-key`; without `--api-key`, any text (it is ignored) |
| Model | the id from `/v1/models` (the directory name, or `--alias`) |

**Tested clients.** We checked every client below against `amafloat-serve` on
2026-12-09, with Qwen3.5-0.8B and the steps given here:

| Client | Version | What was checked |
| :--- | :--- | :--- |
| Unsloth Studio | 2026.12.5 | Connection test, model list, chat with history, streaming |
| Open WebUI | 0.14.0 (Docker) | Connection check with an API key, chat, streaming, chat titles and follow-up questions |
| SillyTavern | 1.19.1 | Connection, model list, chat, streaming |
| LibreChat | 0.8.9 (Docker) | Custom endpoint, model list, chat, chat titles |
| Continue | CLI 1.5.47 | Answer in headless mode (`cn -p`) |
| `openai` (Python) | 3.66.0 | `models.list`, chat, streaming |
| LangChain (`langchain-openai`) | 1.8.8 | `invoke`, `stream` |

Other OpenAI-compatible clients should work with the same settings, but we have not
tested them.

### Python (`openai` package)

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

### Open WebUI

Open WebUI usually runs in Docker. Inside a container, `127.0.0.1` is the container
itself, so the container needs a way to reach the server on the host.

**Linux (tested):** run the container on the host's network. Then `127.0.0.1` is the
host, and the server can keep listening on `127.0.0.1` only. Open WebUI's own port moves
to 3000, because 8080 is taken by `amafloat-serve`:

```bash
docker run -d --name open-webui --network host -e PORT=3000 \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Open `http://127.0.0.1:3000`, then:

1. Open **Settings** → **Connections** (in the admin section).
2. Click **+** (**Add Connection**) → **OpenAI-Compatible (Chat Completions)**.
3. Set **URL** to `http://127.0.0.1:8080/v1`. Leave **Auth** on **Bearer** and enter the
   API key (any text if the server runs without `--api-key`).
4. Click **Verify Connection**. Open WebUI shows "Server connection verified".
5. Click **Save**. The model appears in the model picker of a new chat.

**macOS and Windows (Docker Desktop):** keep Open WebUI's usual
`-p 3000:8080` and use `http://host.docker.internal:8080/v1` as the URL. On Linux this
also works with `--add-host=host.docker.internal:host-gateway` and the server on
`--host 0.0.0.0`, unless a firewall blocks the Docker bridge. `ufw` does that by default.
In that case the connection check times out, so use `--network host` as above.

### SillyTavern

1. Click the plug icon (**API Connections**).
2. **API**: **Chat Completion**.
3. **Chat Completion Source**: **Custom (OpenAI-compatible)**.
4. **Custom Endpoint (Base URL)**: `http://127.0.0.1:8080/v1`. Add the API key under
   **Custom API Key** if the server uses one.
5. Click **Connect**. The status turns to **Valid**, and the model shows under
   **Available Models**.

SillyTavern sends system messages in the middle of the conversation. Some chat templates,
Qwen3.5's among them, accept system messages only at the start. When a template rejects
the messages, the server moves them to positions the template accepts and renders the
prompt again (see [section 9](#9-api-reference)).

### LibreChat

Add a custom endpoint to `librechat.yaml`:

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

Restart LibreChat, then pick **AmaFloat** → the model in the model menu.

LibreChat's Docker setup runs the API in a container, so `127.0.0.1` has the same issue
as with Open WebUI. We tested it on Linux with the `api` service on the host network,
using this `docker-compose.override.yml`:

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

On Docker Desktop, use `baseURL: 'http://host.docker.internal:8080/v1'` instead.

### Continue

Put the model in Continue's `config.yaml` (`~/.continue/config.yaml`):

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

Tested with the Continue CLI (`cn -p "..." --config config.yaml`). The VS Code and
JetBrains extensions read the same `config.yaml`, but we have not tested them. In agent mode
the model can call tools if it is one of the models listed in [Tool calls](#tool-calls).

<a id="8-access-from-another-machine"></a>

## 🌐 8. Access from another machine

By default the server only accepts connections from the same machine. You have two
options:

- **SSH tunnel** (recommended): on the client machine, run
  `ssh -N -L 8080:127.0.0.1:8080 user@gpu-host` and use `http://127.0.0.1:8080/v1` there.
- **Listen on the network:** `--host 0.0.0.0 --api-key <secret>`, then
  `http://<gpu-host>:8080/v1` with that key. The server speaks plain HTTP. Use it only on
  a trusted network, or put a TLS reverse proxy in front of it.

<a id="9-api-reference"></a>

## 📖 9. API reference

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | `{"status":"ok"}` once the model is loaded |
| `GET` | `/v1/models` | The model and its `--variant` copies; `meta.n_ctx` is the context length |
| `POST` | `/v1/chat/completions` | Chat; `stream` for SSE |
| `POST` | `/v1/completions` | Raw text completion; `stream` for SSE |
| `POST` | `/v1/audio/speech` | Text to speech, when the model is a speech model ([docs](speech.md)) |
| `POST` | `/apply-template` | Returns `{"prompt": ...}`: the chat prompt the model would see |
| `POST` | `/tokenize` | `{"content": ..., "with_pieces": bool}` → `{"tokens": [...]}` |
| `POST` | `/detokenize` | `{"tokens": [...]}` → `{"content": ...}` |
| `GET` | `/metrics` | Prometheus counters: requests, tokens, time, queue, cache |
| `POST` | `/v1/messages` | Anthropic Messages API ([below](#anthropic-api)) |
| `POST` | `/v1/messages/count_tokens` | Anthropic: prompt length |
| `GET` / `POST` | `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/chat`, `/api/generate` | Ollama API ([below](#ollama-api)) |

**Supported request fields (OpenAI):** `messages`, `prompt`, `max_tokens` /
`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`,
`repetition_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop` (a string
or a list), `stream`, `stream_options.include_usage`, `chat_template_kwargs`, `tools`,
`tool_choice`, `response_format`, `n` (up to 16), `logprobs`, `top_logprobs` (up to 20),
`logit_bias`, `echo` (`/v1/completions`), and two non-OpenAI fields: `json_schema` (a schema, as in llama.cpp) and
`grammar` (a [Lark grammar](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md)
in llguidance's dialect). Other fields are ignored.

- **`n`:** the choices are generated one after another, with seeds `seed`, `seed + 1`, ...
  The prompt is processed once.
- **`logprobs`:** log probabilities of the model's own distribution (before sampling
  settings, `logit_bias` and constraints). `/v1/completions` takes `logprobs: <k>` as in
  the legacy API.
- **`echo`** (`/v1/completions`): the text starts with the prompt. With `logprobs`, the
  prompt's tokens get log probabilities too (the first one `null`), and `max_tokens: 0`
  returns only those: a perplexity scorer. The prompt is then fed one token at a time
  from an empty cache, like `amafloat-run --ppl`, so both give the same perplexity
  (Qwen3-0.6B `--hz`, WikiText-2 `wiki.test.raw`, 1023 tokens: `12.5496` either way).
- **`logit_bias`:** `{"<token id>": bias}`, added to the logits; `-100` bans a token.
  `/tokenize` gives the ids.

- **Sampling defaults** come from the model's `generation_config.json`. `temperature: 0`
  is greedy decoding.
- **`max_tokens`** defaults to the rest of the context for chat, and to 16 for
  `/v1/completions` (as in the OpenAI API).
- **Chat template:** the model's own Jinja template (`chat_template.jinja`, or
  `chat_template` in `tokenizer_config.json`), rendered as `transformers` renders it.
  Models without a template get ChatML or Llama 3, depending on their special tokens.
- **Thinking models** (Qwen3, Qwen3.5, Qwen4) follow their template's default: thinking is
  off for Qwen3.5 and on for Qwen3. Turn it on or off per request with
  `"chat_template_kwargs": {"enable_thinking": true}`. The thinking text is returned in
  `reasoning_content`, separate from `content`, unless the server runs with
  `--reasoning-format none`.
- **Message content** can be a string or a list of `{"type": "text"}` parts. A
  `developer` role is treated as `system`.
- **Strict templates:** if the chat template rejects the messages, the server rearranges
  them and renders the prompt again. The leading system messages become one, later
  system messages become user messages, and consecutive messages of the same role are
  joined. If no user message is left, the system message becomes the user message. Only
  if that also fails does the request get the template's error (400).
- **`finish_reason`** is `stop` (end of sequence, a stop string, or the end of a
  grammar), `length` (`max_tokens` or the context is full) or `tool_calls`.
- **Errors** use the OpenAI format:
  `{"error": {"message": ..., "type": "invalid_request_error", "code": 400}}`.

<a id="tool-calls"></a>

### 🧰 Tool calls

A request with `tools` gets them in its prompt, written by the model's chat template. When
the model calls a tool, the response has `tool_calls` in the OpenAI format and
`finish_reason: "tool_calls"`. Send the result back as a `tool` message, as with the
OpenAI API.

| Call format | Models |
| :--- | :--- |
| `<tool_call>{"name": ..., "arguments": ...}</tool_call>` | Qwen2.5, Qwen3 |
| `<tool_call><function=...><parameter=...>` | Qwen3.5, Qwen4 |
| `<\|tool_call>call:name{...}<tool_call\|>` | Gemma 4 |
| `<atem:function_calls><atem:invoke name="...">` | Muse Glimmer 1.5 |

- **Streaming:** the text before a call streams as usual. The call itself arrives in one
  chunk once the model has finished it, with the whole `arguments` string.
- **`tool_choice`:** `"auto"` (the default) lets the model decide; a malformed call is
  then returned as plain `content`. `"required"` or `{"type": "function", "function":
  {"name": ...}}` makes the answer a call, with a grammar: in the JSON format the arguments
  follow the tool's schema; in the other formats the grammar fixes the function name
  and the call's structure, not the argument types. `"none"` leaves the tools out of the
  prompt.
- Other models (SmolLM2, LFM3 without a chat template, ...) get the tools in the
  prompt only if their template supports them, and their calls come back as text.

> [!TIP]
> Tested with Qwen3-0.6B, Qwen3.5-0.8B and Gemma 4 E2B: a call, the tool result, then the
> final answer, streaming and not.

<a id="structured-output"></a>

### 🧩 Structured output

`response_format` makes the answer valid JSON:

```json
{"response_format": {"type": "json_object"}}
{"response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
  "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
  "required": ["name", "age"]}}}}
```

The server masks every token the schema does not allow
([llguidance](https://github.com/guidance-ai/llguidance)). A thinking model thinks first;
the constraint starts after `</think>`. The same works with `/v1/completions`, with
Ollama's `format` and with the `grammar` field.

> [!TIP]
> Tell the model the fields in the prompt too. The mask only removes tokens: a model that
> wants to add a field the schema forbids keeps choosing among what is left (for example,
> more digits of a number).

<a id="ollama-api"></a>

### 🦙 Ollama API

Clients that only speak Ollama connect to `http://127.0.0.1:8080` (no `/v1`).
`/api/chat` and `/api/generate` stream NDJSON by default, as Ollama does; `"stream": false`
returns one object. Supported: `messages` (with `tool_calls`, `tool_name`, `thinking`),
`tools`, `format` (`"json"` or a schema), `think`, `system`, `raw`, and in `options`:
`temperature`, `top_p`, `top_k`, `min_p`, `num_predict`, `stop`, `seed`,
`repeat_penalty`, `presence_penalty`, `frequency_penalty`. `/api/tags`, `/api/ps` and
`/api/show` describe the loaded model. The `model` field of a request only matters with
[`--variant`](#model-variants); any other name runs the loaded model.

```bash
curl http://127.0.0.1:8080/api/chat -d '{"model": "x", "stream": false,
  "messages": [{"role": "user", "content": "Hi!"}]}'
```

<a id="anthropic-api"></a>

### 🅰️ Anthropic API

`POST /v1/messages` takes Anthropic Messages requests: `system`, `messages` with text,
`tool_use`, `tool_result` and `thinking` blocks, `tools` (`input_schema`), `tool_choice`
(`auto`, `any`, `tool`, `none`), `thinking` (`enabled` / `disabled`: the template's
`enable_thinking`), `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`,
`stream`. Streaming sends the usual events (`message_start`, `content_block_*`,
`message_delta`, `message_stop`). The API key goes in `x-api-key`. Thinking blocks carry
an empty `signature`.

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
msg = client.messages.create(model="x", max_tokens=512,
                             messages=[{"role": "user", "content": "Hi!"}])
```

<a id="conversation-cache"></a>

### How requests are processed

- **One at a time, or up to four (`--parallel <n>`).** By default one model instance serves
  the requests in order and the others wait in a queue. With `--parallel 4`, up to four are
  generated together: a step reads (and with `--hz` decodes) the weights once and gives every
  request its next token. A step's logits are bit-identical to those the request gets alone, so
  greedy answers do not depend on the neighbours. (The prompt's
  own results can differ in the last bits, see *Prompt speed* below.) Prompts are processed in chunks between the
  steps: a long prompt slows the other requests down but does not stop them. A request that
  is alone runs at full speed, with `--spec` too. The price is VRAM: `n` KV caches of `--ctx`
  tokens each (plus the DeltaNet and convolution states of Qwen3.5, Qwen4, Dory 2.0 and LFM3). CUDA
  megakernel on one GPU: every model; or `--backend vulkan`: every model that engine runs. Not with
  `--mtp`, `--dflash`, `--assistant` or `--gpus`. It also works on Metal, but without a gain there
  yet: its kernels read the weights once per request. Qwen4 and `--kvz` with `--parallel` are not
  verified on Metal.
  - 🗜️ **`--kvz`:** the caches of all requests share one overflow pool; what a finished request
    left there is dropped when its slot is used again.
  - 🪓 **`--bit-split`** (CUDA): the requests' drafts are checked together, so the exact weights
    cross PCIe once for all of them. Greedy answers are those of `--bit-split` alone.
    One request's drafts already share a check, so the gain is small: six short requests on
    Qwen3-0.6B with `grid` took 6.4 s instead of 6.7 (RTX 3050).
  - 🧩 **Qwen4 MoE:** the dense matrices are read once per step, the routed experts once per
    request. `--expert-cache` serves all requests; with `--kv-host` the KV caches of all of them
    are in host RAM. The automatic expert placement leaves room for the extra caches.

  RTX 3050 Laptop, one step for one request against a step for two and for four (median ms;
  600-token prompts on CUDA, 200 on Vulkan), and the total speed-up:

  | CUDA | 1 request | 2 requests | 4 requests | Total tok/s, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 8.24 | 9.36 | 11.55 | ×1.8 / ×2.9 |
  | Qwen3-0.6B `--hz` | 7.05 | 8.80 | 13.64 | ×1.6 / ×2.1 |
  | Qwen3.5-0.8B BF16 | 10.05 | 11.00 | 13.76 | ×1.8 / ×2.9 |
  | Qwen3.5-0.8B `--hz` | 8.37 | 10.15 | 14.53 | ×1.6 / ×2.3 |
  | LFM3-1.7B BF16 | 21.31 | 22.00 | 24.88 | ×1.9 / ×3.4 |
  | LFM3-1.7B `--hz` | 17.19 | 20.45 | 27.43 | ×1.7 / ×2.5 |
  | SmolLM2-360M `--hz` | 5.15 | 6.52 | 9.64 | ×1.6 / ×2.1 |
  | Gemma 4 E2B `--hz` | 24.83 | 36.60 | 47.51 | ×1.4 / ×2.1 |

  | Vulkan | 1 request | 2 requests | 4 requests | Total tok/s, 2 / 4 |
  | :--- | ---: | ---: | ---: | ---: |
  | Qwen3-0.6B BF16 | 9.75 | 12.87 | 15.00 | ×1.5 / ×2.6 |
  | Qwen3-0.6B `--hz` | 9.00 | 12.40 | 14.92 | ×1.5 / ×2.4 |
  | Qwen3.5-0.8B BF16 | 11.63 | 14.71 | 16.84 | ×1.6 / ×2.8 |
  | Qwen3.5-0.8B `--hz` | 10.55 | 14.26 | 17.33 | ×1.5 / ×2.4 |
  | LFM3-1.7B `--hz` | 20.80 | 25.50 | 37.31 | ×1.6 / ×2.2 |
  | Gemma 4 E2B `--hz` | 29.01 | 37.87 | 53.89 | ×1.5 / ×2.2 |

  **Reading the numbers.** One or two requests take a two-token step, three or four a
  four-token one, so a third request makes the step longer and a fourth is almost free.
  `--hz` gains less than BF16: its single step is already faster, and multiplying the decoded
  weights by every request's input is work that grows with the requests.
- **Prefix reuse.** The server keeps the tokens it has already processed. A new prompt
  only processes what it does not share with them. With attention-only models (Llama-like,
  Qwen2/3, Gemma 4) any shared prefix counts, so a regenerated answer or another choice of
  `n` costs one token of prefill.
- **Conversation cache.** When the server switches to another conversation, it copies the
  model state (the KV rows in use, plus DeltaNet and convolution states) to host RAM, up to
  `--cache-slots` conversations and `--cache-ram` MiB, the least recently used dropped
  first. Coming back to a conversation copies its state back instead of processing it
  again. For Qwen3.5, Qwen4, LFM3 and Dory 2.0, whose state cannot go back, and on CUDA for models with
  sliding-window attention (Gemma 4, Muse Glimmer), which can go back about one prompt chunk
  ([KV rings](cli.md#kv-rings)), the server also saves the state
  at the end of each conversation before the assistant's turn: the next turn, a
  regenerated answer and `n` all start from there, although Qwen3.5's template rewrites
  earlier assistant turns. Works with `--kvz` and, for Qwen4, with `--expert-cache`,
  `--kv-host` and `--gpus`.
- **Compressed conversation cache (`--cachez`).** The saved states take about ⅔ of the RAM, so
  the same `--cache-ram` holds 1.5 times the conversations, and a restored one continues bit
  for bit. A background thread compresses them, so saving costs a request nothing more than
  without `--cachez`; decompression makes a switch 0.02–0.12 s longer for chats of 1k–3k tokens on a
  6-core laptop. Decoding is up to 3 % slower while it compresses. Up to two states that are not compressed yet
  come on top of `--cache-ram`. `/metrics` shows the RAM in use as `amafloat_cache_bytes` and what it would be
  without `--cachez` as `amafloat_cache_raw_bytes`. Numbers: [README](../README.md#cachez).
- **Prompt speed.** The prompt is processed in batches of up to 512 tokens (1024 with `--hz`)
  as GEMMs, many times faster than decode.
  The last bits of a prompt's results depend on how it is cut into batches: on the free VRAM
  (which sizes them) and on how much of the prompt was already in the cache. A long greedy
  answer can therefore take another turn after a different history of requests, with or without
  `--parallel`.
- **Cancellation.** If the client disconnects, generation stops.

<a id="mock-engine"></a>

### 🧪 Testing clients without a GPU (`--engine mock`)

`--engine mock` loads no weights and needs no GPU: only `config.json` and `tokenizer.json`
of the model directory. The "model" answers with the text of the last
`<<reply>>...<</reply>>` in the conversation (or `Hello from the mock model.`), token by
token, so a client, an agent loop or a tool-call round trip can be tested with known
outputs. Everything else is the real server: chat template, streaming, thinking split,
tool call parsing, grammars, conversation cache. `AMAF_MOCK_TOKEN_MS=50` slows each token
down.

```bash
./target/release/amafloat-serve --engine mock --model models/qwen3-0.6b --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"<<reply>><think>2+2</think>It is 4.<</reply>>"}]}'
# "content": "It is 4.", "reasoning_content": "2+2"
```

[`scripts/test_serve.py`](../scripts/test_serve.py) runs the server this way against the
official `openai`, `anthropic` and `ollama` Python clients (chat, streaming, thinking,
tools, forced tool choice, JSON schema, logprobs, logit bias, `n`, stop, errors, cache,
rate limit, queue limit, graceful shutdown, config file, CORS), in about 10 seconds:

```bash
cargo build --release -p amafloat-engine --bin amafloat-serve
uv run scripts/test_serve.py            # -k <name> for one test, --model <dir> for another tokenizer
```

> [!TIP]
> No CUDA toolkit on the machine? The server builds without it, with the mock engine (and
> candle on `--cpu`) only. CI runs the tests this way on every push:
>
> ```bash
> cargo build --release -p amafloat-engine --no-default-features --bin amafloat-serve
> ```
>
> `AMAFLOAT_SERVE_BIN=<path>` points `test_serve.py` at another build.

<a id="10-limitations"></a>

## ⚠️ 10. Limitations

- Tool calls only in the formats listed in [Tool calls](#tool-calls).
- Structured output needs a byte-level or byte-fallback BPE tokenizer (every supported
  model has one).
- Text only: no images or audio.
- At most four requests are generated at a time (`--parallel`), and not with `--mtp`, `--dflash`, `--assistant`, `--gpus` or Qwen4's experts streamed from the SSD (`AMAF_Q4_SSD`): there requests run one by one. The `n` choices of a request run one after the other.
- Prompt scoring (`echo` with `logprobs`) makes the other requests wait until the prompt is scored.
- Speculative decoding covers greedy and sampled requests (temperature, penalties, grammars, logit bias, logprobs), as long as one request is generated at a time. Every token is drawn from the exact logits and a draft counts only if it is the token drawn, so a seed gives the same answer with and without it. The higher the temperature, the fewer drafts are right. `--spec` / `--mtp` / `--dflash` on the CUDA megakernel; `--spec` / `--dflash` also on Vulkan (attention-only Llama-like models, Muse Glimmer for `--dflash`, and Qwen4; without `--kvz`; a 4-token verify costs about 1.4–1.5 steps on an RTX 3050). With `--dflash`, a conversation restored from the RAM cache (engines that cannot rewind) decodes without drafts until the next new conversation.
- Metal (`--backend metal`) is verified in CPU emulation and `aarch64-apple-darwin` builds, not yet tuned on Apple Silicon hardware. `--engine candle --cpu` runs on the CPU, but it is a slow reference implementation.

<a id="11-troubleshooting"></a>

## 🛠️ 11. Troubleshooting

| Symptom | Cause and fix |
| :--- | :--- |
| `bind 127.0.0.1:8080` error | The port is in use (another llama-server, Jupyter, ...). Use `--port 8081` |
| `out of memory` while loading | The weights do not fit in VRAM. Use `--hz`, a smaller `--ctx`, or a smaller model. For Qwen4, lower `--expert-vram` |
| `prompt has N tokens; the context is M` | The conversation is longer than the context. Raise `--ctx` (Llama-like and Qwen4), or start a new chat |
| Studio: "No /models endpoint at this URL" | The base URL must end in `/v1`, e.g. `http://127.0.0.1:8080/v1` |
| A client in Docker cannot connect, or its connection check times out | Inside a container `127.0.0.1` is the container. On Linux, run it with `--network host`; on Docker Desktop, use `host.docker.internal`. See [Open WebUI](#open-webui) |
| `401 invalid API key` | The server was started with `--api-key`. Put the same key in the client |
| `429 rate limit ... exceeded` | More requests per minute than `--rate-limit` allows from this IP. Wait `Retry-After` seconds, or raise the limit |
| `503 server busy` | `--max-queue` requests are already waiting (requests run one at a time by default). Retry later, or raise `--parallel` or `--max-queue` |
| The answer is all thinking, with an empty `content` | The model ran out of `max_tokens` while thinking. Raise `max_tokens`, or turn thinking off with `chat_template_kwargs` |
| `no chat template ... /v1/chat/completions disabled` | The model has no chat template and no known special tokens (a base model). Use `/v1/completions` |
| The first build fails in candle's kernels | Check that `nvcc --version` works, `CUDA_PATH` / `CUDA_ROOT` is set if needed, and on Windows/CUDA 13+ that `vcvars64.bat` and `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` are active |
