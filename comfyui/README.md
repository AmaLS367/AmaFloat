# 🧩 AmaFloat nodes for ComfyUI

🌐 **English** · [Русский](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/ru/comfyui.md) · [简体中文](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/zh-CN/comfyui.md) · [日本語](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/ja/comfyui.md) · [한국어](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/ko/comfyui.md) · [Español](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/es/comfyui.md) · [Português (Brasil)](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/pt-BR/comfyui.md) · [Français](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/fr/comfyui.md) · [Deutsch](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/de/comfyui.md) · [Italiano](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/it/comfyui.md) · [Türkçe](https://github.com/AmaLS367/AmaFloat/blob/master/docs/i18n/tr/comfyui.md)

**The same images from less VRAM.** AmaFloat keeps the large layers of a diffusion model compressed on the
GPU and decodes each one right before it runs. The compression is lossless: nothing is quantized, and
the result matches the original model **pixel for pixel**.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/compress.webp" alt="A ComfyUI workflow with the AmaFloat Compress Model node between Load Checkpoint and KSampler, and the generated picture of a fox" width="900">

**Start:** [Install](#-install) · [First workflow](#-first-workflow) · [Save and reload](#-save-once-load-compressed)

**Tune:** [What you save](#-what-you-save) · [Settings](#%EF%B8%8F-settings) · [LoRA](#-lora) · [Limitations](#%EF%B8%8F-limitations) · [Troubleshooting](#-troubleshooting)

> [!TIP]
> **In one line:** put **AmaFloat Compress Model** between your model loader and the sampler. Models in
> **BF16** gain the most, about a third of their weights.

## 📦 Install

One command, run **in your ComfyUI folder**. No Rust, no CUDA toolkit, nothing to compile.

**Linux** (and Windows with a manual install, inside its activated environment: `python -` instead of `python3 -`)

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

**Windows portable**, in the folder with `run_nvidia_gpu.bat`:

```bat
curl.exe -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | .\python_embeded\python.exe -
```

Restart ComfyUI: the nodes are in the **AmaFloat** category. Run the same command again to update.

The installer finds ComfyUI and its Python (`.venv`, `venv`, `python_embeded` or the active
environment), adds the prebuilt `amafloat-torch` wheel, copies the nodes to
`custom_nodes/ComfyUI-AmaFloat` and checks on your GPU that the outputs are bit-identical. It does not
touch ComfyUI's PyTorch.

> [!IMPORTANT]
> Needs an NVIDIA GPU with driver 550 or newer, on Windows or Linux x86-64 (glibc 2.28+).
> AMD GPUs: experimental, with PyTorch for ROCm and `amafloat-torch` 0.4.0 or newer. The decoder is compiled for your card on first use. Tested on an RX 7900 XTX (bit-identical) and, [by a user](https://github.com/AmaLS367/AmaFloat/blob/master/docs/community-benchmarks.md#comfyui-results), on an RX 9070 XT (identical image); please report other cards in [#45](https://github.com/AmaLS367/AmaFloat/issues/45).
>
> GTX 10xx: with a PyTorch build that still supports Pascal (CUDA 12.6); not tested on one yet.

<details>
<summary><b>If something goes wrong</b></summary>

| Message | Fix |
| :--- | :--- |
| *ComfyUI not found* | Add `--comfyui /path/to/ComfyUI` after the final `-`. |
| *no Python with PyTorch found* | Activate ComfyUI's environment first, or add `--python /path/to/python`. |
| *the package install failed* on Windows | Close ComfyUI and run the command again. |
| *the GPU check failed* | Update the NVIDIA driver. |
| `IMPORT FAILED` in ComfyUI's log | The log line above it has the exact command to run. |

</details>

<details>
<summary><b>Build from source</b></summary>

Needs Rust and `nvcc` (CUDA 12 or 13):

```bash
cd AmaFloat/crates/amafloat-torch
uvx "maturin>=1.7,<2" build --release --out dist
python3 ../../comfyui/install.py --comfyui /path/to/ComfyUI --wheel dist/amafloat_torch-*.whl
```

</details>

For reproducible installs or benchmarks, use a full checkout at the chosen tag or commit
and an explicitly selected, verified wheel from the same source (or a matching release).
Record the checkout commit and the wheel's version and SHA-256 separately. Run the checkout's
installer with explicit paths, for example:

```bash
python3 /path/to/AmaFloat/comfyui/install.py --comfyui /path/to/ComfyUI --python /path/to/python --wheel /path/to/amafloat_torch-0.4.1-cp39-abi3-manylinux_2_28_x86_64.whl
```

The installer then copies the node files beside it, rather than fetching them from GitHub.
Pinning only the URL of the piped installer does not pin the nodes: with `--wheel` the network
fallback downloads them from master, otherwise the ones made for the released wheel. Without `--wheel`, the requirements specify a minimum package
version rather than an exact wheel. Check the installed package version and node files
before comparing benchmark results.

## 🚀 First workflow

**1. Find the node.** Double-click an empty spot of the canvas and type `AmaFloat`.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/search.webp" alt="The ComfyUI node search with the three AmaFloat nodes" width="800">

**2. Connect it.** Take the `MODEL` output of *Load Checkpoint* or *Load Diffusion Model* (with
`weight_dtype` on `default`), pass it through **AmaFloat Compress Model** and on to the sampler. CLIP and VAE
stay connected as they were, as in the picture at the top.

**3. Press Run.** The first run encodes the weights on the CPU, a few seconds per GB. ComfyUI's console then
shows what it saved:

```text
AmaFloat: 280 layers, 1639 -> 1435 MiB
```

**Is it really the same image?** Same seed and settings, Stable Diffusion 1.5, with and without AmaFloat:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/identical.webp" alt="The original picture, the AmaFloat picture and their difference, which is black: zero in every pixel" width="900">

## 💾 Save once, load compressed

Skip the encoding next time and keep a smaller file on disk. Run this once:

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/save.webp" alt="Load Checkpoint, AmaFloat Compress Model and AmaFloat Save Compressed Model in a row" width="900">

It writes `models/diffusion_models/<filename>.amaf.safetensors`. From then on, use **AmaFloat Load
Compressed Model** in place of the original loader. The full-size weights are never unpacked as a whole,
neither in RAM nor in VRAM.

<img src="https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/docs/assets/comfyui/load.webp" alt="A workflow with AmaFloat Load Compressed Model feeding the KSampler, while CLIP and VAE come from Load Checkpoint" width="900">

> [!NOTE]
> The file holds the diffusion model only. CLIP and VAE still come from their own loaders, or from the
> original checkpoint as above. If a new file is missing from the list, press `R` to refresh the nodes.

<details>
<summary><b>Compress without ComfyUI or a GPU</b></summary>

The [`amafloat` command line](https://github.com/AmaLS367/AmaFloat/blob/master/docs/cli.md) makes `.amaf`
files that the same loader reads:

```bash
pip install amafloat
amafloat compress model.safetensors models/diffusion_models/model.amaf
```

The loader re-encodes such a file for the GPU, so it takes longer to load than an `.amaf.safetensors`. The
checkpoint must use ComfyUI's key layout, not the diffusers one.

</details>

**Text encoders** have a loader too: **AmaFloat Load Compressed CLIP** (needs `amafloat-torch` 0.4.1) reads an
`.amaf.safetensors` file from `models/text_encoders`. So far it has been tested with the encoder of MiniMax H3.

> [!TIP]
> **Video with sound on a 4 GB laptop:** MiniMax H3 with its 32B text encoder, as a
> [ready workflow](https://github.com/AmaLS367/AmaFloat/blob/master/docs/big-models-laptop.md#minimax-h3).

> [!TIP]
> **Try a ready-made file:** [Wan2.1 T2V 1.3B](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB
> instead of 2.84 GB. Put it into `models/diffusion_models/`.

## 📊 What you save

It depends on the format of the checkpoint, not on the kind of model:

| Weights in the file | Typical saving | |
| :--- | ---: | :--- |
| **BF16** | **about 31 %** | ✅ The best case: Wan2.1, MOSS Image and most recent models released in BF16 |
| **FP16** | about 12 % | 🟡 A small gain: Stable Diffusion 1.5 and other older checkpoints |
| **F32** that holds BF16 or FP16 values | from about 45 % | ✅ Detected automatically |
| **int8** in ComfyUI's `int8_tensorwise` format | about 11 % | 🟡 Compressed on top of the quantization (`amafloat-torch` 0.3.0) |
| FP8, GGUF, NF4 | none | ❌ Already quantized, not supported |

Measured on an RTX 3050 Laptop GPU with 4 GB:

| | Wan2.1 1.3B, **BF16** | Stable Diffusion 1.5, **FP16** |
| :--- | ---: | ---: |
| Model weights in VRAM | 2704 → **1922 MiB** | 1639 → **1435 MiB** ¹ |
| Peak VRAM | 3370 → **2474 MiB** | 2934 → **2710 MiB** |
| Time | +2.4 % per step | 6.0 → 6.9 s per image |
| Output | ✅ identical latents | ✅ identical pixels, 6 of 6 seeds |

<sub>¹ Without the decode buffers, which the Wan2.1 figure includes. Wan2.1: 480×320, 17 frames. SD 1.5: 512×512, 20 steps, later runs with the model loaded.</sub>

**Reading the numbers**

- 💾 **BF16 is where it pays off:** almost 900 MiB less on a 4 GB card, room for a longer clip or a higher
  resolution.
- 🟡 **FP16 has less to squeeze.** Its values use more of their bits, so a lossless coder finds less to remove. With
  SD 1.5 you free about 220 MiB and wait about a second longer per image. If the model already fits, you
  do not need AmaFloat for it.
- ⏱️ **Small, fast steps show the decoding more** than large ones: the work per step is the same, and there is less
  computation to hide it behind.

More benchmarks and how it works: [diffusion guide](https://github.com/AmaLS367/AmaFloat/blob/master/docs/diffusion.md).

## 🎛️ Settings

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `budget_mb` | `0` | Extra VRAM, in MiB, for layers that stay decoded. They cost no decoding time. |
| `reserve_mb` | `1024` | With `budget_mb = -1`: how much VRAM to leave free for the VAE and other work. |
| `host_streaming` | `auto` | Keep the compressed weights in RAM and stream them to the GPU. `auto` looks only at the size of the weights: for large videos set `on` if the console warns that the model will probably not fit. |
| `min_numel` | `65536` | Weights with fewer values stay as they are. No need to change it. |

**Which `budget_mb`?**

| You want | Set |
| :--- | :--- |
| 💾 The least VRAM | `0` |
| ⚖️ A bit more speed | for example `768`: Wan2.1 goes from +2.4 % to +1.0 % per step |
| 🏎️ To use whatever is free | `-1`: measured after the first step, minus `reserve_mb` |

Raise the budget only when the model already fits: the peak VRAM grows with it. The images stay
identical with every value.

**Model larger than your VRAM?** Leave `host_streaming` on `auto`. When the compressed model does not fit, its
layers are streamed from RAM on every step. It is slower, as everything crosses the PCIe bus, but it runs.
`on` forces this mode and `off` keeps the weights in VRAM. On Linux, when they do not fit in the free RAM
either, they are read from the SSD on every step (`amafloat-torch` 0.4.1). This mode pins the compressed weights in RAM, unless
ComfyUI runs with `--disable-pinned-memory` (less RAM, slower streaming).

ComfyUI still manages the memory: the compressed weights leave the GPU when it needs room for the
text encoder or the VAE, and models that are not in use make room for them. Weights with a LoRA merged
in wait in RAM for the next run, if enough of it is free.

## 🎨 LoRA

Load LoRAs **after** the AmaFloat node. Chain several to combine them:

```text
AmaFloat Compress Model  →  AmaFloat LoRA  →  AmaFloat LoRA  →  KSampler
```

**AmaFloat LoRA** (needs `amafloat-torch` 0.3.0) keeps the LoRA compressed as well:

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `strength` | `1.0` | As in *Load LoRA*. |
| `keep` | `ram` | Where the LoRA waits while it is not in use. `vram`: switching back needs no upload. |
| `precision` | `exact` | `bf16` rounds FP16 and F32 LoRAs to take less memory. |

- An unused LoRA takes no VRAM. Those used recently stay compressed in RAM, up to 2 GiB per model.
- A plain LoRA runs beside its layer instead of being merged into it on every step. With a rank 128 LoRA on Wan2.1
  1.3B, a small test ran in 1.05 s instead of 1.29 s. The LoRA is then in VRAM: 313 MB, or 251 MB with `bf16`.
- The picture can differ slightly from *Load LoRA*, which rounds the merged weights. DoRA, LoHa and LoKr give exactly
  the same picture.
- It does not change the text encoder. If the LoRA has a part for it, use *Load LoRA* for that.

ComfyUI's own **Load LoRA (Model Only)** works too, and both can be mixed:

- It is merged into each layer as it is decoded. During the first steps the merged weights are compressed in the
  background, and then replace the original ones in VRAM: those steps are slower, later ones only decode. The original
  weights wait in RAM, so you can switch LoRAs freely. Without enough free RAM, layers are merged on every step.
- Save the compressed model **before** adding a LoRA: *AmaFloat Save Compressed Model* stores only the base
  weights and refuses a model with a LoRA on it.
- The experimental *Load LoRA (Bypass, Model Only)* works for adapters that target whole weight matrices. Use
  the standard loader for the ones that target slices of fused QKV weights.

> [!TIP]
> **Which one is faster?** For one or two videos the **AmaFloat LoRA** node, for a longer session with the same LoRA
> *Load LoRA*. MiniMax H3 int8 with an 8-step LoRA on an RX 7900 XTX (864x480, 124 frames), measured in
> [#45](https://github.com/AmaLS367/AmaFloat/issues/45): 12.1 s per step in every run with AmaFloat LoRA; with *Load LoRA*
> 13.1 s in the first run and 11.5 s in the second (11.3 s without AmaFloat).

## ⚠️ Limitations

- NVIDIA GPUs on Windows and Linux. AMD GPUs through ROCm are experimental.
- Checkpoints in BF16, FP16, F32 that holds such values, or int8 in ComfyUI's `int8_tensorwise` format. Other quantized
  files are not supported.
- With `--disable-dynamic-vram`, ComfyUI converts BF16 checkpoints to FP16 at load on some GPUs, and most of
  the saving is lost. Start it with `--bf16-unet` in that case.
- No LoRA or patch that changes the shape of a weight, or that patches tied weights separately.
- No `torch.compile` on the compressed layers.

## 🩹 Troubleshooting

| What you see | What to do |
| :--- | :--- |
| No AmaFloat nodes in the search | Restart ComfyUI. If they are still missing, look for `AmaFloat` in the console: the message has the command to run. |
| *the model has no compressible weights* | The checkpoint is quantized (FP8, GGUF, …), or `weight_dtype` is not `default`. |
| *the model is not compressed* when saving | Put **AmaFloat Compress Model** before the save node. |
| Little or no VRAM saved | Check that the checkpoint is BF16 and `budget_mb` is `0`. |
| Out of memory anyway | Set `host_streaming` to `on`, then lower the resolution or the number of frames. |

Something else? [Open an issue](https://github.com/AmaLS367/AmaFloat/issues/new/choose) with ComfyUI's console output.
