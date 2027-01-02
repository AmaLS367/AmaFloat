# 💻 Big models on a 4 GB laptop

🌐 **English** · [Русский](i18n/ru/big-models-laptop.md) · [简体中文](i18n/zh-CN/big-models-laptop.md) · [日本語](i18n/ja/big-models-laptop.md) · [한국어](i18n/ko/big-models-laptop.md) · [Español](i18n/es/big-models-laptop.md) · [Português (Brasil)](i18n/pt-BR/big-models-laptop.md) · [Français](i18n/fr/big-models-laptop.md) · [Deutsch](i18n/de/big-models-laptop.md) · [Italiano](i18n/it/big-models-laptop.md) · [Türkçe](i18n/tr/big-models-laptop.md)

Models that are many times larger than the graphics card, **not quantized**, on one ordinary laptop:
**RTX 3050 with 4 GB of VRAM, 16 GB of RAM, an NVMe SSD**. AmaFloat keeps the weights losslessly compressed
and reads what does not fit from the SSD while the model runs.

| Model | Original BF16 weights | On disk with AmaFloat | Result on the laptop |
| :--- | ---: | ---: | :--- |
| 🎬 [**MiniMax H3 pruned**](#minimax-h3): video with sound | 91.7 GB ¹ | 63.5 GB | **a 5-second clip in about 11 minutes** |
| 💬 [**Qwen4-35B-A3B**](#qwen4): text | 114 GB | 76.3 GB ² | **about 7 tokens per second** |

<sub>¹ Video model 40.2 GB and text encoder 51.5 GB. ² Plus a 44.8 GB expert file, written on the first run.</sub>

> [!TIP]
> Both need Linux and an NVMe SSD, and are easier on the laptop when it stands on something hard and is plugged in.

<a id="minimax-h3"></a>

## 🎬 MiniMax H3: video with sound

[Results](#h3-results) · [Run it](#h3-run) · [How it fits](#h3-how) · [Limitations](#h3-limitations)

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) makes video and its soundtrack together. This is the
**pruned** version from [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) with a 4-step **turbo LoRA**, in ComfyUI.
The prompt, the video model and the VAE all run on the laptop, in one click.

<img src="assets/h3-laptop-fox.webp" alt="Six frames of the clip: a red fox in a snowy forest at night watches New Year fireworks" width="900">

<a id="h3-results"></a>

### 📊 Results

960×544, 124 frames at 24 fps, with sound, from pressing *Run* to the finished MP4:

| Stage | Time |
| :--- | ---: |
| Load the models, read the prompt (32B text encoder) | 21 s |
| Generate, 4 steps of about 130 s | 8 min 38 s |
| Decode video and sound, write the MP4 | 2 min 3 s |
| **Whole clip** | **11 min 2 s** |

Peak VRAM: **3554 MiB**, everything on the card included. RAM: up to 8.4 GiB, not counting the file cache of the system.

**Reading the numbers**

- 🎯 **Nothing is quantized.** Every layer of the video model and of the text encoder is restored to its exact BF16
  values before it runs.
- ⚡ **The turbo LoRA makes it usable.** Without it, the 20 steps alone took 50 minutes. With 8 steps the clip took 21 minutes,
  and we saw no difference from 4 on the same prompt and seed.
- 🔁 **It repeats.** A second scene took 10 min 51 s.

<a id="h3-run"></a>

### 🚀 Run it

You need about 75 GB of free disk space, an up-to-date ComfyUI and the [AmaFloat nodes](../comfyui/README.md#-install)
with `amafloat-torch` **0.4.1 or newer**.

**1. Download the files** into ComfyUI's `models` folder:

| File | Folder | Size |
| :--- | :--- | ---: |
| [minimax_h3_fl2va_pruned_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Pruned-AmaFloat) | `diffusion_models` | 27.9 GB |
| [qwen3vl_32b_minimax_h3_bf16.amaf.safetensors](https://huggingface.co/AmaLS367/MiniMax-H3-Text-Encoder-AmaFloat) | `text_encoders` | 35.6 GB |
| [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 5.2 GB |
| [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `vae` | 0.6 GB |
| [minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/loras) | `loras` | 2.0 GB |

The LoRA has *8step* in its name, but its authors recommend it for 4 steps as well.

**2. Open the workflow.** Drag [`minimax-h3-4gb-laptop.json`](../comfyui/workflows/minimax-h3-4gb-laptop.json) onto the ComfyUI
canvas. The results above were made with this file.

**3. Write your prompt** in the node *Prompt, size and length* and press **Run**. Describe the sound as well.

> [!IMPORTANT]
> **Check the license first.** The MiniMax H3 license does not cover use in the European Union, the United Kingdom,
> South Korea or the United States, for the weights and for the videos made with them.

<a id="h3-how"></a>

### ⚙️ How it fits

- 💾 **The weights stay on the SSD.** In every step the layers are read past the system's file cache, several of them
  ahead, sent to the GPU compressed and decoded there right before they run.
- 🧠 **Free RAM is used as a cache.** As many layers as fit stay in RAM between the steps. The cache is given back
  before the VAE starts.
- 📖 **The text encoder is read once per prompt.** Its token table stays in RAM, where only the rows of your prompt are
  looked up.
- 🎨 **The LoRA runs beside the layers** from RAM, so the weights on the SSD are never changed.

All of this is automatic: when the weights do not fit in the free RAM, the nodes switch to the SSD.

<a id="h3-limitations"></a>

### ⚠️ Limitations

- 🐧 **Linux only.** On other systems the weights have to fit in RAM.
- 🏃 **Fast motion at 4 steps** can show grain, for example on the paws of a walking fox.
- 🔈 **The sound can be quiet.** It is the model's own soundtrack, not amplified.
- 🔍 **Exactness:** the weights are bit-exact. The finished video has not been compared with a BF16 run, which does not fit here.
- 🌡️ **The GPU reaches 87 °C** and is held by its 35 W power limit. For these runs the CPU was limited to half a core during
  the steps, which kept it about 15 °C cooler at the same GPU clock.

<a id="qwen4"></a>

## 💬 Qwen4-35B-A3B: text

[Results](#results) · [Run it](#run-it) · [Under the hood](#under-the-hood) · [What made it faster](#what-made-it-faster) · [Limitations](#limitations)

A 35B mixture-of-experts model, **114 GB in BF16**, decodes at **about 7 tokens per second** on a laptop
with an **RTX 3050 4 GB** and **16 GB of RAM**. No quantization: every weight keeps its BF16 value. What
does not fit in VRAM and RAM is read from the SSD while the model runs.

> [!NOTE]
> This mode streams the routed experts from an NVMe SSD. It needs a CUDA build from source and one NVIDIA
> GPU. With enough host RAM for all experts, use [`--expert-cache`](model-benchmarks.md#qwen4-35b-a3b-routed-experts-in-host-ram) instead: it is much faster.

<a id="results"></a>

### 📊 Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/qwen4-laptop-benchmarks-dark.svg">
  <img src="assets/qwen4-laptop-benchmarks-light.svg" alt="Qwen4-35B-A3B decode speed on an RTX 3050 4 GB laptop after each optimization, from 3.85 to 7.07 tokens per second" width="900">
</picture>

RTX 3050 Laptop 4 GB (PCIe 4.0 x8), Intel Core i5-11400H, 16 GB RAM, Kingston NV3 1 TB NVMe, Linux.
`.amaf` weights with `--hz`, context 1024, 8000 MiB of RAM and 400 MiB of VRAM for experts.

| Stage | Decode, tok/s |
| :--- | ---: |
| Experts read from the SSD into RAM, the GPU reads them over PCIe | 3.85 |
| + the next layer's experts guessed and read ahead | 4.32 |
| + hot experts copied to VRAM by DMA | 6.1–6.3 |
| + one guessed copy queued at a time | 6.6 |
| + 6 experts guessed per layer instead of 8 | **7.07** |

**Reading the numbers**

- 🎯 **Same text at every stage.** Placement, guessing and copy order only change *when* the bytes arrive.
- 🏆 **7.07 is the best run** (127 tokens after a 27-token prompt). With the idle naps that keep the laptop
  cooler, expect about 6.7.
- ⏳ **Start-up:** 34 s to load. A 27-token prompt took 6.1 s in the first version.
- 📚 **Long prompts:** 3730 tokens are read in 12.6 s (296 tok/s), 10,480 tokens in 28.6 s (366 tok/s, context
  11264, 6000 MiB of RAM and 104 MiB of VRAM for experts).
- 🧠 **32K context:** with `--ctx 32768` the launcher keeps the KV cache in RAM (`--kv-host`): 13,207 tokens are
  read in 43 s, 31,677 tokens in 112 s, decoding runs at about 6.6 tok/s (one run each, `--kvz`, 8500 MiB of RAM and
  320 MiB of VRAM for experts).
- 📦 **Disk:** 72 GiB of `.amaf` checkpoint plus a 44.8 GB expert file, written once in about 100 s.

<a id="run-it"></a>

### 🚀 Run it

```bash
hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/qwen4-35b-a3b-amaf
python3 scripts/run_qwen4.py --dry-run     # shows the chosen settings and the command
python3 scripts/run_qwen4.py               # interactive chat
```

[`scripts/run_qwen4.py`](../scripts/run_qwen4.py) looks at free VRAM and RAM, picks the SSD mode when the
experts do not fit, sizes both caches and builds the binary if it is missing. On this laptop it chooses a
4096-token context with `--kvz`, 8448 MiB of RAM and 320 MiB of VRAM for experts. The speeds above were
measured with the manual settings below, not with the launcher's:

```bash
cargo build --release -p amafloat-engine --bin amafloat-run
M=models/qwen4-35b-a3b-amaf
AMAF_Q4_EMBED_HOST=1 AMAF_Q4_SSD=models/qwen4-35b-a3b.experts \
AMAF_Q4_SSD_RAM=8000 AMAF_Q4_SSD_VRAM=400 \
target/release/amafloat-run --model $M --weights $M --hz --ctx 1024 --chat --prompt "Why is the sky blue?"
```

> [!TIP]
> Close browsers and other GPU programs first. The engine needs about 3.3 GB of VRAM before the expert
> cache, and every gigabyte of RAM you free holds about 230 more experts.

<a id="under-the-hood"></a>

### ⚙️ Under the hood

#### Why it can fit at all

The model has 40 layers: 30 use Gated DeltaNet (a fixed-size recurrent state), 10 use QSA sparse attention.
Each layer has 256 experts, and a token uses only **8 of them per layer**: 320 experts, about 1.4 GB, out of
10240. So the parts needed for every token stay close to the GPU, and the experts move on demand.

| Data | Size | Where it lives |
| :--- | ---: | :--- |
| Shared weights, recurrent state, buffers, CUDA context | ~2.6 GB | VRAM |
| Output head (`lm_head`) | ~0.7 GB | VRAM |
| KV cache of the 10 attention layers | < 0.1 GB | VRAM |
| Hottest ~90 experts | 400 MiB | VRAM |
| Next hottest ~1800 experts (18 %) | 8000 MiB | page-locked RAM |
| All 10240 experts | 44.8 GB | SSD (expert file) |
| Token embedding, n-gram tables (~40 GB) | rows only | read from the checkpoint |

#### Smaller experts: `--hz`

Each expert matrix is split into the high part of every BF16 weight (sign, exponent, top mantissa bits),
Huffman-coded, and the low bits stored as they are. The GPU decodes this inside the matrix-vector
multiplication. It is lossless and takes experts to **73 %** of their BF16 size: less to read from the SSD,
less to send over PCIe.

#### The expert file

On first use the experts are written once to a separate file, already in the layout the GPU reads, each at a
4096-byte offset. Loading one is a single read with `O_DIRECT`, straight into a page-locked slot, without
the operating system's page cache. The file is tied to its checkpoint and layout, and every expert is
checked with CRC-32 on its first read.

#### One kernel, which stops and asks

The whole token runs in one persistent CUDA kernel. It cannot know which experts a layer needs until that
layer's router has run, so it talks to the CPU through a mailbox in mapped host memory:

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

Because a slot can be refilled while the kernel is still running, the kernel reads expert weights past its
L1 cache, and a slot is never reused within the step that reads it.

#### Two caches, one rule

Both the RAM slots and the VRAM slots keep the experts **used most, with recent uses weighing more** (a
decay of 0.98 per token). A conversation keeps choosing the same experts, so the caches warm up quickly.

#### Guessing the next layer

Right after a layer picks its experts, the kernel runs the **next layer's router** on the hidden state as it
is now, before this layer's experts have been added (an idea taken from the
MIT-licensed project moepath). The
CPU starts reading those experts while the GPU is still computing.

A guess only affects timing. The real router decides what is computed; a wrong guess is a wasted read.
Needed reads always go before guessed ones, and a guess not yet started is cancelled. That is also why only
6 of 8 are guessed: the least likely ones are often wrong and take SSD and PCIe time from the right ones.

#### N-gram embeddings and the token embedding

Qwen4 adds to layer 2 a lookup of hashed 2- and 3-grams: 16 rows per token out of tables of about 40 GB.
The tables are never loaded. The CPU reads those 16 rows from the mapped checkpoint, decoding only the
`.amaf` blocks that hold them. The token embedding works the same way, one row per token
(`AMAF_Q4_EMBED_HOST=1`), which frees almost 1 GB of VRAM.

#### Long prompts

A prompt of 64 tokens or more runs layer by layer: thousands of tokens (a pass) go through one layer before
the next one starts, so each expert is read once per pass and not once per token. During that time the VRAM
of the expert cache, and for longer prompts that of `lm_head`, is lent to the buffers and taken back afterwards.

#### Keeping the laptop cool

While it waits, neither side spins at full power: the kernel polls the mailbox every 10 µs and the CPU
thread every 20 µs (`AMAF_Q4_SSD_NAP`). In one comparison this took the CPU from 19 to 16–17.5 W and from
72 to 63–68 °C, and the GPU from 36 to 33–35 W, for 0–3 % of the speed.

<a id="what-made-it-faster"></a>

### 🔬 What made it faster

At 4.3 tok/s the limit was not the SSD but the GPU reading experts from RAM over PCIe, about 8 GB/s. DMA
copies reach 12.4 GB/s and can run ahead of the layer that needs them, which is why the small VRAM cache
helps so much. At 7 tok/s a token takes about 141 ms: **67 ms waiting for the SSD, 36 ms waiting for
copies**, the rest is computing.

| Tried | Result |
| :--- | :--- |
| Guessing 4 / 6 / 8 / 12 / 16 experts per layer | 7.05 / **7.07** / 6.61 / 5.58 / 5.50 tok/s |
| Sleeping instead of spinning in every kernel barrier | same speed, 1.3 W less |
| Other cache eviction rules (LRU, other decays) | within about 10 % of the same SSD reads |
| Compressing the experts further | no structure found beyond what `--hz` already takes |

<a id="limitations"></a>

### ⚠️ Limitations

- 🔒 **CUDA, one GPU.** Not available with Vulkan, Metal, `--gpus` or `--expert-cache`.
- 🚫 **No speculative decoding:** `--spec` and `--dflash` do not work with experts on the SSD.
- 🔍 **Exactness:** streaming was compared bit for bit with in-memory runs on `qwen4-tiny` and a synthetic
  model. The logits of the 35B run itself have not been compared with a reference.
- 📝 **Batched prompts** give slightly different logits than token-by-token processing, with or without
  streaming. To compare two runs, set the same `AMAF_PREFILL_T`, or `AMAF_PREFILL=0`.
- 🌡️ **SSD speed matters.** A drive that throttles when hot will slow decoding down.

### 🎛️ Settings

| Variable | Default | Meaning |
| :--- | ---: | :--- |
| `AMAF_Q4_SSD` | off | Expert file; written on first use |
| `AMAF_Q4_SSD_RAM` | 6144 | MiB of page-locked RAM for experts |
| `AMAF_Q4_SSD_VRAM` | 0 | MiB of VRAM for experts |
| `AMAF_Q4_CPU` | 0 | CPU threads that compute experts next to the GPU, for example 6. Needs `--hz` and `AMAF_Q4_SSD_VRAM`; x86-64 with AVX2, much faster with AVX-512 VBMI |
| `AMAF_Q4_EMBED_HOST` | 0 | Leave the token embedding in the checkpoint |
| `AMAF_Q4_HEAD_HOST` | 0 | Keep `lm_head` in RAM: frees ~0.7 GB of VRAM, slower |
| `AMAF_Q4_SSD_GUESS` | 1 | Read the next layer's experts ahead |
| `AMAF_Q4_SSD_GUESS_K` | 6 | How many to guess |
| `AMAF_Q4_SSD_THREADS` | 8 | Reader threads; each reads one piece of an expert at a time |
| `AMAF_Q4_SSD_PIECE` | 256 | KiB of an expert per read |
| `AMAF_Q4_SSD_PEEK` | 1 | 1: with `AMAF_Q4_CPU`, guess the next layer's experts again while the SSD is late, from the state without the late ones (more often right). Not with `--kvz`. 0: off |
| `AMAF_Q4_SSD_REUSE_ROUTE` | 1 | Reuse the expert IDs and weights from the SSD request. Set to 0 to recompute them in MoE up |
| `AMAF_Q4_SSD_NAP` | 20 | µs between CPU polls; 0 spins |
| `AMAF_Q4_PROFILE` | off | Print the time per operation |

To compare both routing paths on a CUDA GPU, run
`cargo test --release -p amafloat-engine --test ssd_experts_cuda -- --nocapture`.
The test checks logits bit for bit against the in-memory model. Compare the runs with
`guess 1` and the same cache sizes at `reuse 0` and `reuse 1`. For decode timing on the
laptop model, alternate the two settings in the command above with `--ignore-eos --max-tokens 128`.
Use `AMAF_Q4_PROFILE=1` in a separate run to inspect `moe.ssd` and `moe.up` together.

### 📐 Methodology

- ⏱️ **Decode speed** of greedy decoding after the prompt, on one machine, `--hz`, context 1024. The first
  two stages were measured with an earlier build than the last three.
- 🔁 **Run-to-run noise** is a few percent; differences of that size are not a result.
- 🌡️ The laptop was left to cool before runs.

### 🔁 Reproduce

```bash
AMAF_Q4_SSD_GUESS=0 ...            # no guessing (first stage, with AMAF_Q4_SSD_VRAM=0)
AMAF_Q4_SSD_VRAM=0 ...             # experts read over PCIe
AMAF_Q4_SSD_GUESS_K=8 ...          # guess all 8
```

Prefix these to the command in [Run it](#run-it) and add `--max-tokens 128`. The chart is drawn from
[`assets/benchmarks.json`](assets/benchmarks.json) by `python3 scripts/render_benchmarks.py`.
