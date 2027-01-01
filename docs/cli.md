# 💻 The AmaFloat command line: chat, serve and compress

🌐 **English** · [Русский](i18n/ru/cli.md) · [简体中文](i18n/zh-CN/cli.md) · [日本語](i18n/ja/cli.md) · [한국어](i18n/ko/cli.md) · [Español](i18n/es/cli.md) · [Português (Brasil)](i18n/pt-BR/cli.md) · [Français](i18n/fr/cli.md) · [Deutsch](i18n/de/cli.md) · [Italiano](i18n/it/cli.md) · [Türkçe](i18n/tr/cli.md)

**One `pip install`, one command, and a full-precision model answers in your terminal.** `amafloat` downloads models,
chats, serves an API and compresses weights. Nothing is quantized: the weights stay losslessly compressed on the GPU and
decode to the original BF16 bits.

```bash
pip install amafloat
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

**Part 1 · Use it:** [Install and chat](#install-and-chat) · [Choose a model](#choose-a-model) · [Downloads](#downloads-and-offline-use) · [API server](#start-a-local-api-server) · [All commands](#commands)

**Part 2 · Fit a bigger model:** [Which option?](#fit-a-bigger-model) · [`--offload`](#models-larger-than-vram) · [`--bit-split`](#half-the-vram-for-the-weights---bit-split) · [`--bit-split grid`](#smaller-still---bit-split-grid) · [Several GPUs](#several-gpus)

**Part 3 · Work with files:** [Codec](#codec-commands) · [Pattern scan](#pattern-scan)

**Part 4 · Build and fix:** [Source builds](#source-builds) · [Troubleshooting](#troubleshooting)

> [!TIP]
> **In one line:** `amafloat run owner/model` chats with any compatible Hugging Face model, `amafloat serve owner/model`
> puts the same model behind OpenAI, Ollama and Anthropic APIs.

---

# 🚀 Part 1 · Use it

<a id="install-and-chat"></a>

## 📦 Install and chat

The wheels support **Windows x64** and **Linux x86-64 with glibc 2.39 or newer**, and run on **Vulkan**. You need a GPU
driver with Vulkan 1.2 and `curl` on your PATH for downloads. No Rust compiler, no CUDA toolkit.

Type a message and press Enter. The answer streams in with its headings, lists, tables and code formatted, followed by
its token count and speed. The model stays loaded between turns, and the chat history lasts for the session.

| Key or command | Action |
| :--- | :--- |
| `Alt+Enter`, `Ctrl+J`, or `\` then `Enter` | New line |
| `Up` / `Down` | Earlier messages |
| `Esc` | Stop the answer and keep what was written |
| `Ctrl+C` | Stop the answer or clear the input, twice to quit |
| `/clear` | Start a new conversation |
| `/help`, `/exit` | Show all keys, unload the model and quit |

With piped input or output, `run` prints plain text without the interface. Set `NO_COLOR=1` to turn colors off.

<details>
<summary><b>Without Python: the standalone ZIP</b></summary>

Download the ZIP for your platform from [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest) and
extract all three executables into the same folder. From that folder, use `./amafloat` on Linux or `.\amafloat.exe` in
Windows PowerShell in place of `amafloat` below.

</details>

| Executable | Purpose |
| :--- | :--- |
| `amafloat` | Chat, downloads, serving and compression |
| `amafloat-run` | One prompt or a benchmark, with every inference setting |
| `amafloat-serve` | The API server, with every server setting ([guide](serving.md)) |

> [!NOTE]
> The PyTorch / diffusers / ComfyUI extension is a separate package, `amafloat-torch`: see the
> [diffusion guide](diffusion.md).

<a id="choose-a-model"></a>

## 🤗 Choose a model

The shortcuts printed by `amafloat models` are optional. You can use a compatible repository outside the [AmaFloat collection](https://hf.co/collections/AmaLS367/amafloat) without registering it first.

| Input | Example |
| :--- | :--- |
| Hugging Face repository | `amafloat run HuggingFaceTB/SmolLM2-135M-Instruct` |
| Hugging Face URL | `amafloat run https://huggingface.co/AmaLS367/LFM3-1.7B-AmaFloat` |
| Shortcut | `amafloat run lfm3:1.7b` |
| Local directory | `amafloat run ./models/my-model` |
| Single weights file | `amafloat run ./models/my-model/model.amaf` |

Use a directory for sharded checkpoints. A local directory needs `config.json`, `tokenizer.json` and the weights. A single `.amaf` or `.safetensors` file needs the same configuration and tokenizer beside it. Keep `tokenizer_config.json`, `chat_template.jinja` and `generation_config.json` when the model provides them.

The engine supports configurations from the Llama, Mistral, Qwen2/2.5, Qwen3, Qwen3.5, SenseNova-Loop, Dory 2.0 (CUDA only), Qwen4 MoE, LFM3, Gemma 4, Muse Glimmer 1.5, Nanbeige, Phi-3 and K2 Horizon families. See the [architecture dispatch](../crates/amafloat-engine/src/lib.rs) and [model types](../crates/amafloat-engine/src/llama.rs). Choose an instruction-tuned model for chat.

> [!IMPORTANT]
> Chat and serving need full BF16 or AmaFloat weights. GGUF files, pre-quantized checkpoints and adapter-only
> repositories cannot be used directly.

<a id="downloads-and-offline-use"></a>

## 📥 Downloads and offline use

```bash
amafloat pull HuggingFaceTB/SmolLM2-135M-Instruct
amafloat list
```

`pull` prepares a model without starting inference and prints its directory on the last line. Use the same model ID with `run`, `serve` or `benchmark` to reuse it offline.

1. AmaFloat pins the Hub revision and checks the model configuration before downloading weights. The configuration, tokenizer and weights must be at the repository root.
2. If the repository contains `.amaf` files, AmaFloat downloads them directly. Otherwise it downloads each BF16 `.safetensors` shard, writes a losslessly compressed `.amaf` file and removes the temporary source shard after compression succeeds.
3. AmaFloat checks download sizes and verifies SHA-256 when the Hub provides a digest. If a transfer breaks, repeat the command to resume large files.

💾 **Disk space:** allow for the compressed model plus the largest original shard during conversion. The first download of a BF16 checkpoint still transfers the original weights. A ready-made `.amaf` repository saves download bandwidth too.

📁 **Cache:** `~/.amafloat/models` under your home directory. Set `AMAFLOAT_MODELS` before running the CLI to choose a different directory.

🔑 **Private or gated repositories:** obtain access on Hugging Face and set `HF_TOKEN` in your environment.

> [!NOTE]
> **Local inputs stay unchanged.** Running a local BF16 checkpoint keeps compressed weights in GPU memory without writing a new `.amaf` file beside the original. To save a compressed copy, use [the codec commands](#codec-commands).

<a id="start-a-local-api-server"></a>

## 🛰️ Start a local API server

Exit the terminal chat first to free GPU memory. Start the server and leave the terminal open.

```bash
amafloat serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Use `http://127.0.0.1:8080/v1` as the OpenAI base URL. For a Hub model, the server uses the model argument you supplied, including a shortcut if you used one. Check the exact ID at `http://127.0.0.1:8080/v1/models`.

From a second terminal, try this request in Bash or PowerShell 7.3+.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"HuggingFaceTB/SmolLM2-135M-Instruct","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

The same process serves Ollama at `/api/chat` and Anthropic at `/v1/messages`. Press Ctrl+C to stop it. For a custom port, use the bundled server directly with the directory printed by `amafloat pull`. Replace both paths below with that directory.

```bash
amafloat-serve --model ./models/my-model --weights ./models/my-model --hz --port 9000
```

For a local directory containing only original safetensors, omit `--weights`. See [the server guide](serving.md) for client setup, authentication, streaming and advanced options. The server executable is already included in the wheel and ZIP.

<a id="commands"></a>

## 📋 All commands

| Command | Purpose |
| :--- | :--- |
| `amafloat run owner/model` | Start a terminal conversation |
| `amafloat serve owner/model` | Serve the model on the local API |
| `amafloat benchmark owner/model` | Measure compressed GPU generation speed over 128 output tokens |
| `amafloat pull owner/model` | Download and prepare a model without starting chat |
| `amafloat list` | List complete models in the current cache |
| `amafloat models` | List shortcuts and their Hub repositories |
| `amafloat doctor` | Check the executable paths, curl and GPU; show the cache location and, when the driver reports it, the available GPU memory |
| `amafloat compress`, `decompress`, `verify`, `check`, `info`, `analyze`, `bench` | Work with weight files ([codec commands](#codec-commands)) |
| `amafloat mod info`, `merge`, `overlay`, `set`, `list` | Apply LoRA, DoRA, IA³, Heretic and other modifications to `.amaf` models ([guide](modifications.md)) |
| `amafloat scan` | Find compressible patterns in a model ([pattern scan](#pattern-scan)) |

`run`, `serve` and `benchmark` use `qwen3:0.6b` when you omit the model, and share these options:

| Option | Meaning |
| :--- | :--- |
| `--ctx N` | Context length; by default estimated from the available memory |
| `--backend NAME` | `cuda`, `vulkan`, `metal` or `opengl`, if compiled into the installed engine |
| `--offload [N]`, `--offload-mode MODE` | Last layers in host RAM ([details](#models-larger-than-vram)), CUDA builds |
| `--bit-split [MODE]` | Part of every weight in host RAM ([details](#half-the-vram-for-the-weights---bit-split)), CUDA builds |
| `--gpus 0,1`, `--gpu-layers 10,18` | Layers split across GPUs ([details](#several-gpus)), CUDA builds |
| `--overlay DIR` | LoRA and other modifications, applied as the model loads ([guide](modifications.md)) |

Run `amafloat help` or `amafloat run --help` for usage.

---

# 🎒 Part 2 · Fit a bigger model

<a id="fit-a-bigger-model"></a>

## 🧭 Which option?

`amafloat run`, `serve` and `benchmark` already keep the weights compressed in VRAM (`--hz` in the engine binaries). When
that is not enough:

| Your situation | Use | Output |
| :--- | :--- | :--- |
| A few layers do not fit | [`--offload`](#models-larger-than-vram) | Bit-identical over PCIe |
| Much more is missing, dense model | [`--bit-split`](#half-the-vram-for-the-weights---bit-split), then [`grid`](#smaller-still---bit-split-grid) | Same greedy output as BF16 |
| You have a second NVIDIA GPU | [`--gpus`](#several-gpus) | Same weights, layers split |
| Qwen4 MoE | `--expert-vram`, `--expert-cache` of `amafloat-run` and `amafloat-serve` ([options](serving.md#options)); on Vulkan too | Identical |

> [!IMPORTANT]
> `--offload`, `--bit-split` and `--gpus` need a **CUDA build** from source: see [Source builds](#source-builds). The PyPI wheels and
> release ZIPs use Vulkan and do not include them.

<a id="models-larger-than-vram"></a>

## 🧳 Models larger than VRAM: `--offload`

`--offload` keeps the last layers of a dense model in host RAM.

```bash
target/release/amafloat run ./models/my-model --offload
target/release/amafloat run ./models/my-model --offload 12 --offload-mode cpu
```

Without a number, the engine measures free VRAM while it loads and offloads the layers that do not fit. With a number, it offloads that many. KV caches, norms, the embedding and the output head stay in VRAM. The flags also work with `serve`, `benchmark`, `amafloat-run` and `amafloat-serve`.

| `--offload-mode` | Who computes with the offloaded layers | Host RAM | Output |
| :--- | :--- | :--- | :--- |
| `pcie` (default) | The GPU, reading the weights over PCIe | Compressed with `--hz` | Bit-identical to the model in VRAM |
| `cpu` | The CPU, on BF16 weights | Full BF16 size | Same weights, sums in another order |
| `cpu-hz` | The CPU, on Huffman-coded weights | About 70 % of BF16 | Same weights, sums in another order |

Measured on an RTX 3050 Laptop (PCIe 4.0 x8) with an i5-11400H and dual-channel DDR4-3200:

| Model | In VRAM | `pcie` | `cpu` | `cpu-hz` |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B `--hz`, all 28 layers offloaded | 142 tok/s | 17.2 tok/s | 29–32 tok/s | 9.0 tok/s |
| LFM3-1.7B BF16, `--ctx 4096`, layers chosen by `--offload` | not measured | 20.0 tok/s | 32.6 tok/s | not measured |

**Reading the numbers**

- 🔌 **Speed depends on the bytes read per token.** `pcie` is limited by the PCIe link, `cpu` by the RAM bandwidth.
- 🐢 **`cpu-hz` is a niche.** It takes as much RAM as `pcie --hz` and was slower here, so it is only worth trying on a slow PCIe link with a fast CPU.
- 🧹 Close other CPU-heavy programs for `cpu` and `cpu-hz`.

**Good to know**

- 📥 Batched prompts always run on the GPU. Each offloaded matrix is copied to VRAM once per chunk.
- 🎯 The prompt chunk is 512 tokens, shorter when VRAM is tight, and its length can change the last bits of the logits. Set `AMAF_PREFILL_T` to the same value in both runs for a bitwise comparison.
- ⚡ `--spec`, `--mtp`, `--dflash` and `--parallel` need `pcie`. They read the offloaded weights once for several tokens.
- 💾 Loading stops with an error if the offloaded layers would leave less than 1 GiB of host RAM free (Linux).
- 🧱 Not available with `--gpus`, `--variant`, 8-bit weights, SenseNova-Loop or Dory 2.0. Qwen4 MoE offloads its experts instead (`--expert-vram`, `--expert-cache`).

<a id="half-the-vram-for-the-weights---bit-split"></a>

## ✂️ Half the VRAM for the weights: `--bit-split`

`--bit-split` cuts every BF16 weight in two. The sign, the exponent and the top 3 mantissa bits stay in VRAM, entropy-coded as with `--hz`. The other 4 bits move to page-locked host RAM.

> [!IMPORTANT]
> This is a VRAM mode, not a better compression ratio. The bits leave the GPU, they do not disappear: VRAM and host RAM together hold about as much as `--hz` keeps in VRAM alone. If the model fits with `--hz`, use `--hz`: it is faster.

```bash
target/release/amafloat run ./models/my-model --bit-split
target/release/amafloat run ./models/my-model --bit-split grid   # a third of the BF16 size
target/release/amafloat-run --model ./models/my-model --bit-split 3 --split-draft 11 --prompt "Hello"
```

**How it works**

1. The weights in VRAM alone make a truncated model. It drafts the next tokens (11 by default).
2. The GPU then runs the exact model over all of them at once. It copies the low bits from host RAM in chunks of up to 64 MiB of BF16 (more if one matrix is larger), joins them with the bits in VRAM and drops each chunk after use.
3. Tokens are kept up to the first one where the exact model disagrees, and that one is replaced by the exact model's choice.

Every token comes from the exact weights, so the greedy output is the one of a normal BF16 run. A wrong draft costs time only.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--bit-split [MODE]` | off, `3` without a value | What stays in VRAM: the top `3` or `4` mantissa bits (`4` takes more than half of the BF16 size and was slower here), or a [grid](#smaller-still---bit-split-grid): `grid`, `grid-small` |
| `--split-draft N` | `11` | Tokens drafted per check: 3, 7, 11, … 31 (`amafloat-run` only) |

Measured on an RTX 3050 Laptop 4 GB (PCIe 4.0 x8) with an i5-11400H. Mean of 3 prompts, runs interleaved. Peak VRAM is the whole GPU: weights, KV cache, buffers and the CUDA context.

**Qwen3-0.6B**, 160 tokens, weights 1136.8 MiB in BF16:

| Mode | Weights in VRAM | Peak VRAM | Decode | Exact weights and sums |
| :--- | ---: | ---: | ---: | :--- |
| BF16 | 1136.8 MiB | 1750 MiB | 122.1 tok/s | yes |
| `--hz` | 785.8 MiB | 1430 MiB | 142.4 tok/s | yes |
| **`--bit-split`** | **501.6 MiB (44.1 %)** | **1206 MiB** | **80.7 tok/s** | **yes** |
| `--bit-split 4` | 572.7 MiB (50.4 %) | 1270 MiB | 74.8 tok/s | yes |
| `--hz --offload 11` | 557.6 MiB | 1206 MiB | 36.3 tok/s | yes |
| `--hz --offload 11 --offload-mode cpu` | 557.6 MiB | 1206 MiB | 53.4 tok/s | no, sums in another order |

**Gemma 4 E2B**, 96 tokens, `--ctx 1024`, weights 4384 MiB in BF16 (they do not fit in 4 GB):

| Mode | Weights in VRAM | Peak VRAM | Decode | Exact weights and sums |
| :--- | ---: | ---: | ---: | :--- |
| `--hz` | 2924.7 MiB | 3350 MiB | 42.4 tok/s | yes |
| **`--bit-split`** | **1895.4 MiB (43.2 %)** | **2328 MiB** | **24.5 tok/s** | **yes** |
| `--hz --offload 3` | 2670.1 MiB | 3094 MiB | 21.0 tok/s | yes |
| `--hz --offload 3 --offload-mode cpu` | 2670.1 MiB | 3094 MiB | 29.4 tok/s | no, sums in another order |
| `--hz --offload 6` | 2415.9 MiB | 2998 MiB | 13.7 tok/s | yes |
| `--hz --offload 6 --offload-mode cpu` | 2415.9 MiB | 2998 MiB | 21.6 tok/s | no, sums in another order |

**Reading the numbers**

- 🚀 **×2.2 against `--offload`.** At the same peak VRAM, `--bit-split` decodes Qwen3-0.6B at 2.2 times the speed of `--offload` over PCIe, because one trip over the bus serves up to 12 tokens.
- 🎯 **Speed follows the share of accepted drafts**, so it depends on the text: 77–89 % and 74–89 tok/s on the three Qwen3 prompts, 80–97 % and 23–25 tok/s on Gemma 4.
- ⚖️ ***Honest boundary:*** moving only two or three layers with `--offload-mode cpu` can be faster when that is enough to fit.
- 💾 **Host RAM:** half a byte per weight, page-locked for the whole run: 284 MiB for Qwen3-0.6B, 1.1 GiB for Gemma 4 E2B. The whole process took about 0.6–0.9 GiB and 1.5–1.6 GiB of RAM while decoding, and up to 1.2 GiB and 3.1 GiB while loading. It stops with an error if less than 1 GiB would stay free (Linux).
- 🧮 **Check buffers:** 103 MiB of VRAM for Qwen3-0.6B, 122 MiB for Gemma 4 E2B, on top of the weights and included in the peak. They grow with the largest matrix: 397 MiB with the matrices of Qwen2.5-7B.
- 📄 **Gemma 4:** the per-layer embedding (4.4 GiB in E2B) stays in the `.safetensors` file and is read one row per token, so `.amaf` weights are refused and a slow disk slows decoding.
- 🎲 **API server:** `amafloat serve ./models/my-model --bit-split` works with sampling, penalties, structured output, tool calls, logprobs and the conversation cache. The answers are those of the BF16 server for the same seed. The draft picks its tokens with a copy of the request's sampler and random numbers, so most guesses still hit: Qwen3-0.6B gave 80 tok/s greedy, 59–69 tok/s at temperature 0.6 and 45 tok/s at 1.0 (BF16: 116–123).
- ⏱️ Tokens arrive in bursts of up to 12, and prompts take about 1.4 times as long as in BF16.
- 🧱 **Scope:** one GPU with the CUDA megakernel, dense models; in the server also with `--parallel`. Everything else stops with an error: `--hz`, `--kvz`, `--offload`, `--gpus`, `--variant`, `--spec`, `--mtp`, `--dflash`, `--profile`, and Qwen4 MoE (`--expert-cache` reads less over PCIe there).

<a id="smaller-still---bit-split-grid"></a>

### 🔬 Smaller still: `--bit-split grid`

`--bit-split grid` keeps **about 34 % of the BF16 size** in VRAM instead of 44 %, and `grid-small` 30–31 %. Both decode more slowly than `--bit-split 3` and take more host RAM, so use them when the default does not fit.

- **In VRAM:** every weight rounded down to a grid with one step per row, a power of two near 0.12 (`grid`) or 0.18 (`grid-small`) of the row's RMS. The high bits of the grid position are Huffman-coded, the 2 lowest are stored as they are.
- **In host RAM:** what the grid leaves out. Few bits for large weights, up to 10 for those next to zero, 5.7 (`grid`) or 6.1 (`grid-small`) bits per weight on average. Together they give back every BF16 pattern, zeros, subnormals, Inf and NaN included.
- **The check is the same:** the GPU restores the exact BF16 weights chunk by chunk, and they decide every token.

> [!IMPORTANT]
> This does not compress better, it moves more bits to host RAM. VRAM and RAM together hold about 70 % of the BF16 size, slightly more than `--hz` keeps in VRAM alone.

Measured on the same laptop, all modes interleaved, mean of 3 prompts. Host RAM is page-locked for the whole run.

**Qwen3-0.6B**, 160 tokens:

| Mode | Weights in VRAM | Peak VRAM | Host RAM | Decode | Drafts accepted | Load |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1136.8 MiB | 1766 MiB | – | 121.0 tok/s | – | 1.2 s |
| `--bit-split 3` | 501.6 MiB (44.1 %) | 1222 MiB | 284 MiB | 76.2 tok/s | 79 % | 1.7 s |
| **`--bit-split grid`** | **386.5 MiB (34.0 %)** | **1126 MiB** | **403 MiB** | **64.8 tok/s** | 79 % | 3.0 s |
| `--bit-split grid-small` | 353.8 MiB (31.1 %) | 1094 MiB | 435 MiB | 58.1 tok/s | 68 % | 3.4 s |
| `--hz --offload 14` | 495.3 MiB | 1158 MiB | 291 MiB | 30.5 tok/s | – | 1.5 s |
| `--hz --offload 17` | 433.1 MiB | 1094 MiB | 353 MiB | 25.7 tok/s | – | 1.6 s |

**Gemma 4 E2B**, 96 tokens, `--ctx 1024`:

| Mode | Weights in VRAM | Peak VRAM | Host RAM | Decode | Drafts accepted | Load |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--hz` | 2982.4 MiB | 3374 MiB | – | 41.1 tok/s | – | 11.7 s |
| `--bit-split 3` | 1895.4 MiB (43.2 %) | 2346 MiB | 1087 MiB | 25.6 tok/s | 96 % | 8.3 s |
| **`--bit-split grid`** | **1471.0 MiB (33.6 %)** | **1930 MiB** | **1527 MiB** | **21.1 tok/s** | 92 % | 13.4 s |
| `--bit-split grid-small` | 1316.0 MiB (30.0 %) | 1770 MiB | 1690 MiB | 19.9 tok/s | 86 % | 13.8 s |
| `--hz --offload 10` | 2145.3 MiB | 2704 MiB | 837 MiB | 9.4 tok/s | – | 11.8 s |

**Gemma 4 E4B**, 96 tokens, `--ctx 1024`, weights 8859 MiB in BF16, more than twice the card's memory:

| Mode | Weights in VRAM | Peak VRAM | Host RAM | Decode | Drafts accepted | Load |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--bit-split 3` | does not fit | – | – | – | – | – |
| **`--bit-split grid`** | **3001.5 MiB (33.9 %)** | **3439 MiB** | **3100 MiB** | **10.4 tok/s** | 83 % | 23.9 s |
| `--bit-split grid-small` | 2671.3 MiB (30.2 %) | 3215 MiB | 3397 MiB | 9.4 tok/s | 72 % | 23.7 s |

**Reading the numbers**

- 💾 Against `--bit-split 3`, `grid` saves 96 MiB of peak VRAM on Qwen3-0.6B and 416 MiB on Gemma 4 E2B, for 15–18 % of the speed.
- 💎 **8.7 GiB of BF16 weights on a 4 GB card.** Gemma 4 E4B decodes at 10.0–11.1 tok/s with `grid`. `grid-small` saves 224 MiB of peak VRAM, but more of its drafts are wrong: 8.4–11.3 tok/s. Both gave the same text on all three prompts; there was no BF16 run to compare with, since it does not fit.
- 🚀 Against `--offload` over PCIe it is more than twice as fast with less VRAM.
- 📏 The weight sizes of Gemma 4 include its small per-layer matrices, which the `--hz` and `--offload` rows of the older table above leave out (58 MiB with `--hz`).
- ⏱️ **Where the time goes:** a check of Qwen3-0.6B copies 40 % more data over PCIe than with `--bit-split 3` and takes twice as long to restore the weights: 29 instead of 14 ms, about 40 GB of BF16 per second. On Gemma 4 E2B it is 99 instead of 58 ms.
- 📈 **RAM while loading:** the process peaked at 1.2 GiB for Qwen3-0.6B, 3.2 GiB for Gemma 4 E2B and 5.6 GiB for Gemma 4 E4B (`grid`), without the mapped model file.
- 🧮 **Check buffers:** 117 MiB of VRAM for Qwen3-0.6B, 136 MiB for Gemma 4 E2B, 187 MiB for Gemma 4 E4B, included in the peak.

<a id="kv-rings"></a>

### 🛟 Longer contexts: KV rings

Layers with sliding-window attention only read the last tokens (512 in Gemma 4 E4B). On CUDA their KV cache is a ring: it holds the window and one prompt chunk, whatever `--ctx` is. It is on by default, with any weight format, for Gemma 4, Muse Glimmer, LFM3 and Mistral models with a window.

**Gemma 4 E4B**, `--bit-split`, RTX 3050 4 GB:

| `--ctx` | KV cache, whole | KV cache, rings | Peak VRAM with rings |
| ---: | ---: | ---: | ---: |
| 4096 | 224 MiB | **96.5 MiB** | 3439 MiB (`grid`) |
| 8192 | 448 MiB, does not fit | **170.5 MiB** | 3503 MiB (`grid`) |
| 20480 | 1120 MiB, does not fit | **362.5 MiB** | 3681 MiB (`grid`) |
| 36864 | 2016 MiB, does not fit | **618.5 MiB** | 3631 MiB (`grid-small`) |

**Reading the numbers**

- 🎯 **Same output.** Tokens and logits are bit-identical to the whole cache at the same prompt chunk length (`AMAF_PREFILL_T`), checked on E4B past the ring's end and on synthetic models of all four families.
- 🚀 **Same speed:** Gemma 4 E2B `--hz` decodes at 37.1 tok/s with rings and 37.0 without.
- 🐢 **Long prompts are slow when VRAM is nearly full.** The prompt chunk shrinks with the free VRAM, and `--bit-split` copies the weights once per chunk: E4B with `grid` reads a prompt at 124 tok/s with `--ctx 4096` and chunks of at most 64, and at 33 tok/s with chunks of 16. The 20480 and 36864 rows were run with a short prompt: they show that the context fits, not the speed of filling it.
- 🗜️ **`--kvz` turns the rings off.** It keeps the whole context compressed, which takes more VRAM than rings on these models once the context is much longer than the window.
- 🔧 `AMAF_KV_RING=0` brings the whole caches back. Rings are not used with `--gpus`, Vulkan or Metal.

<a id="bit-split-recurrent"></a>

### 🔁 Recurrent and looped models

`--bit-split` also runs LFM3, Qwen3.5, Nanbeige, SenseNova-Loop and Dory 2.0. A draft changes the recurrent states of LFM3, Qwen3.5, SenseNova-Loop and Dory 2.0, so AmaFloat keeps a copy from before the draft and, once the check has decided, replays only the accepted tokens. Looped models read the same matrix in every pass, and a check copies its low bits over PCIe each time.

Mean of 3 prompts, 160 tokens, `--ctx 1024`. **RTX 3050 Laptop 4 GB:**

| Model | Mode | Weights in VRAM | Peak VRAM | Host RAM | Decode | Drafts accepted |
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

| Model | Mode | Weights in VRAM | Peak VRAM | Host RAM | Decode | Drafts accepted |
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

**Reading the numbers**

- 🎯 **Bit-identical:** 96 greedy tokens of the first prompt and all their logits match the BF16 run on every model and in both modes. SenseNova-Loop was compared with `--hz`, since its BF16 weights do not fit on a T4.
- 💾 **VRAM is what you buy, speed is the price.** Decoding runs at 37–68 % of the BF16 speed. Most of the time goes into the drafts, not into PCIe: 57 % of a round for LFM3-1.7B on the RTX 3050, about 65 % for Dory 2.0 and Nanbeige on the T4.
- 🧮 **Check buffers** with the copies of the states take 106–151 MiB on the 3050 models, 198–225 MiB on Dory 2.0 and Nanbeige and 424–466 MiB on SenseNova-Loop. They are included in the peak.

<a id="several-gpus"></a>

## 🔗 Split a model across CUDA GPUs: `--gpus`

`--gpus` runs one model on several NVIDIA cards, for models larger than any of them.

```bash
target/release/amafloat run Qwen/Qwen3-0.6B --gpus 0,1
target/release/amafloat benchmark Qwen/Qwen3-0.6B --gpus 0,1 --gpu-layers 10,18
```

The same flags work with `serve`, `amafloat-run` and `amafloat-serve`. List at least two distinct CUDA ordinals in execution order, relative to `CUDA_VISIBLE_DEVICES`. By default the engine divides consecutive layers evenly. For unequal cards, give one positive layer count per GPU, totaling the model's layer count. The first GPU holds the embedding and any tied output weights. An untied output head lives on the last GPU unless MTP needs it on the first GPU. Each card also needs room for its own cache and scratch space.

Stages execute in order for each token. This increases model capacity and can add transfer latency. Use `AMAF_GPU_HOST_COPY=1` to route transfers through host RAM. For a bitwise comparison with a single GPU, set `AMAF_PREFILL=0` on both runs and use matching GPUs. See the [Kaggle notebook](../notebooks/amafloat_kaggle.ipynb) for a trace comparison.

The CUDA pipeline supports BF16 and `--hz` weights with optional `--kvz` for Llama-like models, Qwen3.5,
SenseNova-Loop, LFM3, Muse Glimmer, Gemma 4 and Qwen4 MoE.

- 💎 **Gemma 4:** shared KV rows cross GPU boundaries as needed. With `--kvz`, the automatic split keeps the shared layers and their KV sources on the last GPU. A manual split must do the same.
- 🔁 **Looped models** such as Nanbeige and SenseNova-Loop: count each physical layer once in `--gpu-layers`. Each pass reuses the weights and has its own KV state. Dory 2.0 runs on one GPU only.
- 🧩 **Qwen4 MoE:** `--expert-vram` and `--reserve` apply per GPU. Each stage manages its own experts and cache.

**Speculative decoding.** Use `--spec` with the engine binaries for speculative decoding with prompt lookup. For example:

```bash
target/release/amafloat-run --model /path/to/model --gpus 0,1 --hz --spec
```

Qwen3.5 and SenseNova-Loop models with MTP weights can use `--mtp`. Compatible pre-norm Llama-like models, plus Muse Glimmer and Qwen4 (one GPU), can use `--dflash /path/to/draft` (CUDA or `--backend vulkan`; not Metal). Both draft methods use the first GPU and require `--kvz` to be off. Gemma 4 has a draft model of its own, `--assistant /path/to/gemma-4-E2B-it-assistant` (CUDA, one GPU; BF16 or `--hz`). Looped models and MTP process prompts token by token on multiple GPUs.

Multi-GPU execution excludes 8-bit weights, per-op profiling and `--no-mega`.

<details>
<summary><b>Tests for contributors</b></summary>

To check speculative verification and rollback from a CUDA checkout, run the synthetic Gemma 4 and looped-model tests. They use CUDA devices 0 and 1 when available. On a single GPU they exercise both stages on the same device, so check the printed ordinals.

```bash
AMAF_PREFILL=0 cargo test --release -p amafloat-engine --lib split_ -- \
  --ignored --nocapture --test-threads=1 --skip split_logits --skip split_qwen4
```

For Qwen4 MoE, set `AMAF_TEST_MODEL` to the absolute path of a small BF16 checkpoint and run `cargo test --release -p amafloat-engine --lib split_qwen4 -- --ignored --nocapture` with `AMAF_PREFILL=0`. The reference model must fit on one GPU with expert offload.

</details>

---

# 🗜️ Part 3 · Work with files

<a id="codec-commands"></a>

## 📦 Codec commands

These commands work directly on local files, and need no GPU. `compress`, `decompress`, `check` and
`info` also take a directory of shards.

```bash
amafloat analyze model.safetensors
amafloat compress model.safetensors model.amaf
amafloat verify model.safetensors model.amaf
amafloat info model.amaf
amafloat check model.amaf
amafloat decompress model.amaf restored.safetensors
```

> [!TIP]
> Keep the original until `verify` has passed.

`verify` compares against the original. `check` decodes the file and checks any available tensor checksums. Use `amafloat bench model.safetensors` for the CPU GEMV comparison.

For a model that is a small edit of another one, `--base` stores only the difference (single files; the base is needed to decode):

```bash
amafloat compress --base base.safetensors derived.safetensors derived.amaf
amafloat verify derived.safetensors derived.amaf --base base.safetensors
amafloat decompress derived.amaf restored.safetensors --base base.safetensors
```

<a id="pattern-scan"></a>

## 🔎 Pattern scan

`amafloat scan` looks for structure that lossless coding can use, in `.gguf`, `.safetensors` and `.amaf` models, and counts
the net VRAM saving in bytes. It never changes the model.

```bash
amafloat scan model.gguf                  # or .amaf, .safetensors, or a directory of shards
amafloat scan a.gguf b/ --json scan.json  # several models, JSON report
amafloat scan model.gguf --codecs-only    # just the implemented lossless codecs
cargo run --release -p amafloat-cli --features cuda -- scan model.gguf --gpu   # also check on the GPU
```

`--codecs-only` encodes the weights, decodes them and counts the saving, without the statistical search. A plain `scan`
does the same and also looks for patterns that might support future codecs.

The VRAM baseline follows the model's effective `tie_word_embeddings` setting from
the adjacent `config.json`, using the same defaults as the engine. Without that
metadata each stored tensor counts separately. Equal embedding and output-head bytes
are a separate disk deduplication opportunity; equality alone does not imply shared
VRAM. The JSON report records this assumption in `detectorConfig.allocationPolicy`.

| Status | What it means |
| :--- | :--- |
| `encoded` | Every tensor was coded and decoded bit for bit on the CPU |
| `measured` | With `--gpu`: also decoded and compared on the GPU, and the driver's free-memory counter shows at least 90 % of the computed saving on a sample of up to 1 GiB |
| `potential` | Structure with an estimated saving and no codec yet: listed apart, never added to the VRAM total |
| `disk` | Saves file size only, for example storing equal embedding and `lm_head` bytes once; runtime sharing is determined separately |

> [!NOTE]
> This is a research tool: no runtime uses these codecs for inference yet, and a smaller representation can take longer to
> decode.

### 🧩 Codecs that count towards the VRAM total

| Codec | What it does |
| :--- | :--- |
| `shared_dict` | A common dictionary for F32 tensors of the same role across layers |
| `block_huffman` | Huffman tables shared across tensors of the same type |
| `block_rans` | Range asymmetric numeral systems (rANS) with a context per group of weights |
| `lo_given_hi` | The top five bits of each raw low byte of an `.amaf` BF16 tensor, with a table selected by the high byte |

### 🔭 Patterns reported as potential

| Pattern | What it looks for |
| :--- | :--- |
| `row_formula` | Rows or columns that are a short weighted sum of others, such as the same dimension in the two query heads of a GQA group. Measured on positions the formula was not fitted on, minus its coefficients. A scan of a 0.6B model takes about three minutes because of it |
| `head_pair` | The same structure checked directly: in grouped-query attention, heads `2i` and `2i+1` keep like rows of `q_proj` and columns of `o_proj`, so only a scale per row is stored and no index |
| `prev_layer` | Each tensor from the same tensor one layer down (`a · previous + b`), counting only what that saves beyond predicting by the mean: LayerNorm weights follow each other |
| `neuron_link` | MLP matrices matched neuron by neuron (row `i` of `gate_proj` and `up_proj`, column `i` of `down_proj`), each vector predicted from the ones decoded before it |

On float tensors (safetensors and GGUF), quantized GGUF tensors and the stored sections of `.amaf` tensors the scan also
runs AmaBits' detectors, and compares tensors with each other (duplicates, correlated pairs, alike row bands). Ids and byte
counts match AmaBits' deep scan. `row_formula` is not from AmaBits.

<details>
<summary><b>Under the hood: codec details and what the numbers include</b></summary>

- **`block_huffman`** compares length-limited Huffman tables of different sizes with fixed-width storage for each field.
  Q2_K encodes the super-block minimum separately from its scale. Q4_K and Q5_K code adjacent pairs using the zero point
  derived from each group's scales and minima. Q3_K sub-scales and Q6_K weights are reassembled from split bit planes and
  coded in pairs. For unpacked BF16 and F16, four bits of the high byte select a table for the low byte.
- **`block_huffman` on TQ1_0:** for canonical blocks with a fixed number of zeros it ranks zero positions over all 256
  trits together. With 84 zeros, two blocks use 803 bits including signs, plus scales. Each stream restarts with an
  independently coded FP16 scale and stores the following scales as differences of their bit patterns.
- **`block_rans`:** for Q4_0, Q5_0, Q8_0, Q4_K and Q5_K it records the position of the first extreme code in each
  32-weight group, including an explicit case for groups without one. Positions before and after it use different
  distributions. Q6_K uses its sub-block scale. For BF16, F16, I8 and FP8, the encoder classifies groups of 256 values by
  average magnitude and stores the class in the stream.
- **One result per type.** Where both block codecs run, the scanner verifies both and counts only the smaller one. The GPU
  decodes the selected codec for each type.
- **Everything is counted.** The JSON metrics `huffmanBytes` and `ransBytes` include the tables, offsets, alignment and
  padding. The stream length is 16 blocks for Q2_K and Q3_K, 32 for Q4_K through Q6_K, 128 for the other supported quants
  and 2048 values for scalars. Chunks are at most 32 MiB. All block types share one decode window of up to 8 MiB, included
  in `summary.vramNetBytes` and `summary.vramNetPct`. The GPU sample measures the stored buffers separately from the window.
- **Not counted twice.** F32 tensors that only hold BF16 or FP16 values are left out of `shared_dict`: AmaFloat already
  stores them as 16-bit weights. Identical tensors are stored once by `compress`. Other dtypes are skipped.

</details>

---

# 🛠️ Part 4 · Build and fix

<a id="source-builds"></a>

## 🔨 Source builds

### 🌋 Vulkan

Install Rust and `glslc`, then run these commands from the repository root.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

### ⚡ CUDA megakernel

Install the CUDA toolkit and a driver that supports its version. See [CUDA build instructions](serving.md#2-build), including Windows setup and the separate build for [GTX 10xx / P100](older-gpus.md). Build the CLI and engine with their default features.

```bash
cargo build --release -p amafloat-cli -p amafloat-engine
target/release/amafloat run ./models/my-model
```

### 🦀 mistral.rs

The separate [mistral.rs integration](../README.md#mistralrs) uses its own executable. In the `mistral.rs-amafloat` integration workspace, build with CUDA and without Flash Attention.

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

<a id="troubleshooting"></a>

## 🩹 Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| **No matching distribution** | Check your OS and CPU architecture. On Linux, `ldd --version` shows the glibc version. For other environments, [build from source](#source-builds) |
| **GPU check failed** | Run `amafloat doctor` and check your Vulkan driver. The PyPI wheels use Vulkan even on NVIDIA GPUs. `--backend` can only select a backend compiled into the installed engine |
| **Out of memory** | Try `amafloat run owner/model --ctx 1024`, or a smaller model. With a CUDA build, see [Part 2](#fit-a-bigger-model) |
| **Context full** | Use `/clear`, or increase `--ctx` if memory allows. The same flag works with `serve` and `benchmark` |
| **Missing executable** | Keep the three executables together. For a pip installation, activate the environment where you installed the package |

Something else? [Open an issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) with the full output.
