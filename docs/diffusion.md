# 🎨 Diffusion models: diffusers and ComfyUI

🌐 **English** · [Русский](i18n/ru/diffusion.md) · [简体中文](i18n/zh-CN/diffusion.md) · [日本語](i18n/ja/diffusion.md) · [한국어](i18n/ko/diffusion.md) · [Español](i18n/es/diffusion.md) · [Português (Brasil)](i18n/pt-BR/diffusion.md) · [Français](i18n/fr/diffusion.md) · [Deutsch](i18n/de/diffusion.md) · [Italiano](i18n/it/diffusion.md) · [Türkçe](i18n/tr/diffusion.md)

AmaFloat keeps the weights of an image or video diffusion model **Huffman-coded in VRAM, at about 2/3
of their BF16 size**, and decodes each group of layers right before it runs. The decode is exact, so the
generated latents and images are **identical to BF16, bit for bit**. It works with any PyTorch model:
DiTs, UNets and video models need no per-architecture code.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diffusion-benchmarks-dark.svg">
  <img src="assets/diffusion-benchmarks-light.svg" alt="RTX 3050 4 GB: denoiser weights in VRAM and peak VRAM while generating, BF16 vs AmaFloat, for SANA 600M in diffusers and Wan2.1 1.3B in ComfyUI" width="900">
</picture>

**Part 1 · Use it:** [diffusers](#diffusers) · [ComfyUI](#comfyui) · [VRAM budget](#vram-budget) · [LoRA](#lora)

**Part 2 · Results:** [SANA 600M](#sana-600m) · [Wan2.1 1.3B in ComfyUI](#wan21-13b-in-comfyui) · [Speed vs. VRAM budget](#speed-vs-vram-budget)

**Part 3 · Under the hood:** [How it works](#how-it-works) · [ComfyUI integration](#comfyui-integration) · [Where the time goes](#where-the-time-goes) · [Limitations](#limitations) · [Reproduce](#reproduce)

> [!TIP]
> **In one line:** `amafloat.compress(pipe.transformer)` in diffusers, or one **AmaFloat Compress
> Model** node after *Load Diffusion Model* in ComfyUI. Same images, **−280 to −896 MiB of VRAM** on a
> 4 GB card, and a VRAM budget that buys the BF16 speed back when memory is free.

---

# 🚀 Part 1 · Use it

<a id="diffusers"></a>

## 🧨 diffusers

Prebuilt wheels for Windows and Linux x86-64 (glibc 2.28+), NVIDIA driver 550 or newer, nothing to compile. PyTorch must be a CUDA build, or a ROCm build for AMD GPUs (experimental, tested on an RX 7900 XTX and, [by a user](community-benchmarks.md#comfyui-results), an RX 9070 XT, see [#45](https://github.com/AmaLS367/AmaFloat/issues/45)):

```bash
pip install amafloat-torch torch diffusers transformers accelerate
```

<details>
<summary><b>Build from source</b></summary>

The package lives in [`crates/amafloat-torch`](../crates/amafloat-torch) and is built with maturin
(needs Rust and `nvcc`, CUDA 12 or 13):

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin torch diffusers transformers accelerate
cd crates/amafloat-torch && maturin develop --release
```

</details>

```python
import torch, amafloat
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers",
                                    variant="fp16", torch_dtype=torch.bfloat16)
amafloat.compress(pipe.transformer)   # encodes on the CPU, compressed weights go to the GPU
pipe.to("cuda")                       # the rest of the model (norms, biases, VAE, ...)
image = pipe("a cat").images[0]       # bit-identical to the BF16 pipeline
```

Save once, then load without ever building the BF16 weights:

```python
amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + every other tensor
# later: build the model on the meta device, then
amafloat.load(model, "transformer.amaf.safetensors")
```

| Call | What it does |
| :--- | :--- |
| `compress(module, min_numel=65536, exclude=(), offloaded=False, dtypes=(bf16, f16, f32), grid=True, pin_large=True, budget=None)` | Compresses the `weight` of every submodule with at least `min_numel` values (`Linear`, `Conv1d/2d/3d`, `Embedding`, ...): BF16, FP16, and F32 weights holding BF16/FP16 values (≤1% exceptions, decoded straight to F32). Tied weights share one entry, `grid` packs pre-quantized weights (`int`/`FP8`/`FP4` codes + scales, see [hidden-quantization.md](hidden-quantization.md)), and `pin_large` keeps the largest weights decoded when streaming them would cost more VRAM than they save. |
| `set_budget(module, nbytes=None, reserve=1 << 30)` | Keeps layers decoded within a VRAM budget, see [below](#vram-budget). |
| `save(module, path)` / `load(module, path)` | One `.safetensors` file with the compressed weights and everything else. |
| `cm.offload()` / `cm.onload()` | Moves the compressed weights to host RAM and back; `offload()` frees all their VRAM. Weights loaded from a file with `offloaded=True` go back to the file's mapping, which the OS can reclaim. |
| `cm.set_dtype(torch.float16)` | Decodes straight into FP16, exactly as `weight.to(torch.float16)` would round it, for pipelines that compute in FP16. Also takes a function of the module, for a dtype per layer. |

`cm` is the `CompressedModel` that `compress` / `load` return (also `module._amafloat`). Inference only:
run under `torch.no_grad()`.

<a id="comfyui"></a>

## 🧩 ComfyUI

Nodes in [`comfyui/`](../comfyui), category **AmaFloat**. The
**[illustrated guide](../comfyui/README.md)** covers installation, workflows, settings and LoRA.

<img src="assets/comfyui/compress.webp" alt="A ComfyUI workflow with the AmaFloat Compress Model node between Load Checkpoint and KSampler" width="900">

| Node | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. Put it right after *Load Diffusion Model* (BF16 checkpoint, `weight_dtype` default). Encodes on the CPU in a few seconds. |
| 💾 **AmaFloat Save Compressed Model** | Writes `models/diffusion_models/<name>.amaf.safetensors`. |
| 📂 **AmaFloat Load Compressed Model** | Loads that file: the BF16 weights never exist, neither in RAM nor in VRAM. |
| 🎨 **AmaFloat LoRA** | Applies a LoRA that stays compressed too. Chain several to combine them, see [LoRA](#lora). |

Install with one command in the ComfyUI folder (NVIDIA driver 550+, nothing to compile):

```bash
curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -
```

Windows portable, updates and troubleshooting: [comfyui/README.md](../comfyui/README.md#-install).

The compressed weights follow ComfyUI's model management: they go to the GPU when ComfyUI loads the
model and back to host RAM when it unloads it, e.g. to make room for the text encoder or the VAE.

<a id="vram-budget"></a>

## 🎚️ VRAM budget

Compression makes a model fit; free VRAM buys the speed back. Layers within the budget are decoded
once and stay decoded (*resident*), so they cost no decode work at all:

```python
amafloat.set_budget(pipe.transformer)              # all free VRAM, minus 1 GiB for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # fully compressed again
```

In ComfyUI the same knob is the `budget_mb` input of the nodes: `0` = fully compressed, `-1` = what is
free after the first sampling step, minus `reserve_mb`.

- 🎯 Layers with the least compute per weight byte go first (measured on the first forward pass, e.g.
  cross-attention K/V over the prompt): their decode is the hardest to hide.
- 🔁 The budget can be changed at any time, outputs stay bit-identical.
- ⚡ With the whole budget the model runs at BF16 speed with BF16 memory. On the 4 GB card, SANA's full
  pipeline with `set_budget()` makes all 285 layers resident: 7.28 s per image vs 7.24 s for BF16, within
  run-to-run noise.

<a id="lora"></a>

## 🎨 LoRA

Load as many LoRAs as you like on one compressed model and choose the active ones for each image:

```python
amafloat.load_lora(pipe.transformer, "style.safetensors", "style", pipeline=pipe)
amafloat.load_lora(pipe.transformer, "lcm.safetensors", "lcm", pipeline=pipe)
amafloat.set_loras(pipe.transformer, {"style": 0.8, "lcm": 1.0})   # both at once
amafloat.set_loras(pipe.transformer, {"style": 0.5})               # one of them, weaker
amafloat.set_loras(pipe.transformer, {})                           # the base model, bit for bit
amafloat.loras(pipe.transformer)                                   # strength, layers, RAM and VRAM of each
amafloat.unload_lora(pipe.transformer, "lcm")
```

- 💾 **LoRAs are compressed too**, without loss. An inactive one waits in RAM and takes no VRAM. An active one is in VRAM,
  still compressed, and is decoded together with its layers. `keep="vram"` keeps an inactive one on the GPU.
- ➕ **A plain LoRA runs beside its layer** (`Wx + s·B(Ax)`): the base weights are not touched.
- 🔀 **DoRA, LoHa, LoKr and weight differences** are merged into each weight after it is decoded.
- 🔑 `pipeline=` lets diffusers translate the key names of other trainers. PEFT is not needed. Keys that match nothing
  are reported, not skipped silently.
- ✂️ `dtype=torch.bfloat16` rounds an FP16 or F32 LoRA first. That is lossy, but takes less memory.

| Six public LoRAs | Format | Compressed size |
| :--- | :--- | ---: |
| Z-Image (two styles), FLUX.1 realism | BF16 | 71 % |
| Wan2.1 14B distillation, rank 4 | BF16 | 78 % |
| LCM SD 1.5, SDXL cereal box | FP16 | 86-87 % |

Measured on the first 40 MB of each file (FLUX.1: all of it).

SANA 600M, 1024 px, RTX 3050, a rank 32 LoRA on all 224 attention projections (31.5 MiB in the file, 22.8 MiB in RAM):

| Active LoRAs | Step | VRAM |
| :--- | ---: | ---: |
| 0 | 365 ms | |
| 1 | 393 ms (+7 %) | +23 MiB |
| 3 | 407 ms (+10 %) | +69 MiB |

- The first LoRA costs the most: all active ones are added in a single pass over the layer's output.
- Changing the active set takes about 20 ms, changing only strengths does not rebuild anything.
- One set of LoRAs applies to the whole batch.

To write a LoRA, a DoRA or other changes into an `.amaf` file for good, see [modifications](modifications.md).

---

# 📊 Part 2 · Results

All on an **RTX 3050 Laptop GPU** (4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0.

<a id="sana-600m"></a>

## 🖼️ SANA 600M · diffusers

[SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers), diffusers 0.43.0,
1024×1024, 20 steps, CFG, seed 42.

📦 **Ready to download:** [Sana-600M-1024px-AmaFloat](https://huggingface.co/AmaLS367/Sana-600M-1024px-AmaFloat), 0.81 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Final latents | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` | ✅ **identical** (max abs diff 0.0) |
| Decoded PNG | | | ✅ **byte-identical** |
| Transformer weights in VRAM (285 layers) | 1124 MiB | **835 MiB** | 68.6 % compressed + 63 MiB scratch |
| Allocated after load (transformer + VAE) | 1735 MiB | **1453 MiB** | −282 MiB |
| Peak while denoising | 1815 MiB | **1535 MiB** | −280 MiB |
| Peak with the VAE decode, not tiled | 3416 MiB | **3136 MiB** | −280 MiB |
| Denoising time per image | 7.19 s | 7.50 s | +4.3 % |
| Load (`from_pretrained` + compress + `.to`) | 0.75 s | 1.41 s | +0.66 s, CPU encode |

Transformer step alone (CFG batch 2), ms, mean of 3 interleaved rounds:

| Resolution | BF16 | AmaFloat | vs BF16 |
| :--- | ---: | ---: | ---: |
| 512² | 101.2 | 112.9 | +11.6 % |
| 1024² | 348.8 | 356.4 | +2.2 % |
| 2048² | 1352.2 | 1361.5 | **+0.7 %** |

**Reading the numbers**

- ✅ **Same image.** The decoder rebuilds every weight exactly, so the whole pipeline is the BF16
  pipeline: same latents, same PNG bytes.
- 💾 **−280 MiB on a 1.1 GB denoiser.** The compressed layers take 68.6 % of their BF16 size.
- 📈 **The bigger the image, the cheaper the decode.** Decoding the whole transformer costs about
  13 ms per step at any resolution, while the compute grows with the number of pixels: +11.6 % at 512²,
  +0.7 % at 2048². Video models, with thousands of tokens per step, sit at the cheap end.

<a id="wan21-13b-in-comfyui"></a>

## 🎬 Wan2.1 1.3B in ComfyUI

ComfyUI 0.48.0 with its default dynamic VRAM,
[`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), text to
video, 480×320, 17 frames, 10 steps, CFG 5, euler.

📦 **Ready to download:** [Wan2.1-T2V-1.3B-AmaFloat](https://huggingface.co/AmaLS367/Wan2.1-T2V-1.3B-AmaFloat), 1.95 GB.

| | BF16 | AmaFloat | |
| :--- | ---: | ---: | :--- |
| Latents | `361fad6c…` | `361fad6c…` | ✅ **identical** |
| Denoiser weights in VRAM (307 layers) | 2704 MiB | **1922 MiB** | 68.8 % compressed + scratch |
| **Peak VRAM while sampling** (`nvidia-smi`) | 3370 MiB | **2474 MiB** | **−896 MiB** |
| Transformer step, ms (mean of 12) | 1829.6 | 1873.2 | +2.4 % |
| … with `budget_mb = 768` | | 1847.6 | +1.0 % |

Also bit-identical: *Save* → *Load Compressed Model*, `budget_mb = -1`, and the legacy model patcher
(`--disable-dynamic-vram --bf16-unet`, latents `4755b2fb…` in both).

**Reading the numbers**

- 💾 **Almost 900 MiB freed on a 4 GB card**, a quarter of it: room for a longer clip, a higher
  resolution, or the VAE next to the model.
- ⚖️ **+2.4 % per step** when fully compressed, +1.0 % with 768 MiB of budget.
- 🏎️ **Faster than BF16 when BF16 does not fit.** With the legacy patcher the BF16 model does not fit
  next to its activations, so ComfyUI keeps part of it in host RAM: there AmaFloat runs at **1.77 s
  per step vs 1.91 s** and peaks 508 MiB lower (2474 vs 2982 MiB).
- 🧠 **ComfyUI computes this model in FP16** on GPUs like this one. AmaFloat decodes straight into
  FP16, rounded exactly as ComfyUI's own cast, so there is no extra cast per step and the result is
  still bit-identical.

<a id="speed-vs-vram-budget"></a>

## 🎚️ Speed vs. VRAM budget

SANA 600M, transformer step, ms, mean of 3 interleaved rounds. *Weights* = VRAM of the compressed
layers: compressed + resident + scratch. The BF16 reference has `requires_grad` off here (same matmul
path as AmaFloat), so the deltas are a little larger than in the table above.

| Budget | Resident layers (512² / 1024²) | Weights | 512² | 1024² |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0 (fully compressed) | 0 / 0 | **835 MiB** | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| all | 285 / 285 | 1124 MiB | **102.2 (+0.0 %)** | **361.5 (+0.6 %)** |

The step time falls about linearly with the bytes kept resident: on a memory-bound GPU the decode is
paid as memory traffic, wherever it is scheduled. Pick the point on the line that fits your card.

---

# 🔧 Part 3 · Under the hood

<a id="how-it-works"></a>

## ⚙️ How it works

1. **Encode once, on the CPU.** Each large BF16 weight is padded to rows of 256 values and stored in the
   same layout as AmaFloat's GEMV path: the high byte (sign and the top 7 exponent bits) is Huffman-coded
   per tensor, the low byte stays raw. Small weights (< 65536 values) stay BF16.
2. **Decode per group of layers.** Consecutive layers are grouped into *units* of up to 16 M values. A
   forward pre-hook decodes a unit into one of two scratch slots in a single kernel launch
   ([`kernels/flat.cu`](../crates/amafloat-torch/kernels/flat.cu)): one thread per Huffman stream, a warp
   writes 512 contiguous bytes per row group. It writes BF16 at **~93 GB/s** on the RTX 3050, faster than
   a plain `copy_` of the same tensor.
3. **Prefetch on a side stream.** While unit *i* computes from one slot, unit *i + 1* is decoded into the
   other. The order of units is learned on the first forward pass. 64-thread decode blocks fit next to
   the cuBLAS GEMM blocks on the same SM.
4. **Same layout as the original.** Decoded views keep the original strides (cuBLAS and cuDNN choose
   kernels by stride), so every GEMM and convolution runs exactly as on the BF16 model.

<a id="comfyui-integration"></a>

## 🧩 ComfyUI integration

- 🔌 **Out of ComfyUI's weight loader.** The compressed layers become plain `torch.nn` modules whose
  forward casts weight and bias to the input's dtype, as `comfy.ops` does. ComfyUI's dynamic VRAM
  loader then neither stages nor casts their weights; biases and all other parameters stay under its
  control.
- 🎯 **Decoded into ComfyUI's dtype.** Each layer is decoded straight into the dtype ComfyUI would cast
  it to (`weight_comfy_model_dtype`): FP16 for most layers when ComfyUI computes in FP16, BF16 for the
  rest. The FP16 output of the kernel rounds to nearest even, checked against `weight.to(torch.float16)`
  on all 65 280 non-NaN BF16 values.
- 🔄 **Loads and unloads with the model.** `ON_LOAD` / `ON_DETACH` callbacks of the `ModelPatcher`
  move the compressed weights to the GPU and back. Unloading frees all of their VRAM (2.2 GB → 17 MB
  on Wan2.1 1.3B).
- 📏 **Measured auto budget.** `budget_mb = -1` is resolved after the first sampling step: free VRAM,
  minus the working memory measured during that step, minus `reserve_mb`.

<a id="where-the-time-goes"></a>

## ⏱️ Where the time goes

A denoiser is compute-bound (thousands of tokens per weight), so compressed weights cannot make its
GEMMs faster. BF16 reads each weight once per step; AmaFloat also reads the compressed copy and writes
the decoded one, about 1.7× the weight bytes. The side stream hides part of it, not all:

- On Wan2.1 1.3B the decode kernels take 31 ms of a 1.9 s step; the GEMMs run ~3 % longer while they
  share memory bandwidth with the decoder, and the compute stream waits ~30 ms per step for decodes.
- On SANA the decode of the whole transformer takes 13.2 ms per step, which is why its share falls with
  resolution.

What was tried on the 3050:

| Variant | 1024² step vs BF16 |
| :--- | ---: |
| Decode on the compute stream, 256-thread blocks | +2.6 % |
| Side-stream prefetch, 256-thread blocks | +1.9 to +2.3 % |
| **Side-stream prefetch, 64-thread blocks (default)** | **+1.6 to +2.5 %** |
| Side-stream decode capped at 1 / 2 / 4 blocks per SM | +8.4 / +5.1 / +3.4 % |

- Capping the background decode at a few blocks per SM makes it finish too late: the compute stream
  waits for it.
- A higher side-stream priority made no difference.
- diffusers parameters have `requires_grad=True`, so with BF16 `torch.matmul` folds 3-D inputs with an
  extra copy; AmaFloat's decoded views do not require grad and skip it (~4 ms per step on SANA). The
  diffusers tables above include this effect.

<a id="limitations"></a>

## ⚠️ Limitations

- 🔤 **Weight formats.** Native `BF16` and `FP16` weights are always compressed; `F32`
  weights holding `BF16` or `FP16` values (≤1% exceptions) are decoded straight back to `F32`, while
  genuine `F32` weights are left untouched. In ComfyUI, `int8_tensorwise` layers are compressed too;
  other quantized files are not. Pre-quantized grids require row-major contiguous tensors.
- 🧩 **ComfyUI's legacy patcher** (`--disable-dynamic-vram`) converts BF16 checkpoints to FP16 at load
  on GPUs where it computes in FP16: start it with `--bf16-unet` then. The default dynamic VRAM mode
  needs nothing.
- 🩹 **ComfyUI's own LoRA loaders:** apply them after the compression or compressed-model loader node.
  ComfyUI's patch calculator runs on individual decoded weights, including fused QKV slices. The
  experimental bypass loader supports adapters targeting complete weight matrices. Shape-changing
  and tied-weight patches need additional support; saving compressed checkpoints stores the base weights.
- 🐍 **No `torch.compile` / CUDA graphs**: the decode schedule runs in Python forward hooks.
- 🧪 **Inference only** (`torch.no_grad()`).

Next: FLUX.1, Wan2.1 14B and SD3.5 on bigger GPUs, Wan2.1 1.3B with its real text encoder.

### Loader and adapter API

Custom integrations use `amafloat.integration` rather than importing `_model` or
the checkpoint's encoding constants. `cm.weights()` returns immutable `WeightInfo`
descriptions: names, modules, shapes, original/output dtypes and tied weights.
`CompressedCheckpoint(path).empty_state()` supplies meta tensors for model detection;
`.state()` reads the ordinary tensors while `amafloat.load` owns compressed weights.

Wrap a decoded-weight callback with `weight_transform` to receive `WeightInfo` instead
of scheduler entries. `LoraFactor`, `LoraBranch` and `add_lora_branches` support factors
decoded alongside their layer through `cm.set_factors`. Use `cm.profile_budget(callback)`
to measure a pass and then apply its memory budget, `cm.baking` to inspect recompression,
and `cm.reset_weight(name)` to restore an offloaded placeholder after a model loader.
Keep integration-specific hooks and clone state in the integration. The ComfyUI nodes
and their AmaFloat wheel must both include this API; installing nodes alone does not
update an older wheel.

For a memory meter that captures a baseline before the pass, use
`cm.profile_budget(budget_factory=make_meter)`: AmaFloat releases resident weights
before calling `make_meter`, then evaluates its returned budget callback after the pass.

<a id="reproduce"></a>

## 🔁 Reproduce

SANA, full pipeline ([`scripts/diffusion_bench.py`](../scripts/diffusion_bench.py)):

```bash
python scripts/diffusion_bench.py embed   --model models/sana-600m-1024 --out out/diff  # text encoder once, on the CPU
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode bf16
python scripts/diffusion_bench.py run     --model models/sana-600m-1024 --out out/diff --mode amaf  # --budget auto | MiB
python scripts/diffusion_bench.py compare --out out/diff                                     # latents identical?
```

Methodology:

- The prompt embeddings are computed once, so only the denoiser and the VAE are on the GPU: SANA's
  2.6B Gemma 2 text encoder does not fit next to them in 4 GB. In the Wan runs the conditioning is
  random (the 11 GB UMT5-XXL encoder did not fit on the test machine's disk), which does not change
  the cost of a denoising step.
- The GPU is cooled to ≤ 55 °C before every run, BF16 and AmaFloat runs are interleaved. The laptop
  GPU loses ~5 % over 12 steps as it heats up, so Wan's step times come from 12 consecutive steps from
  a cooled GPU, in the same sequence for both.
- SANA's checkpoint is the fp16 variant loaded as BF16: the BF16 pipeline is the reference.

LoRAs ([`scripts/bench_lora.py`](../scripts/bench_lora.py)):

```bash
python scripts/bench_lora.py models/sana-600m-1024/transformer
```
