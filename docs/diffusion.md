# Diffusion models (PyTorch / diffusers)

`crates/amafloat-torch` is a Python package (`amafloat`, built with maturin) that keeps the BF16
weights of a PyTorch model Huffman-coded in VRAM. Before a layer runs, its weight is decoded into a
shared BF16 scratch buffer; the next group of layers is decoded ahead on a side CUDA stream. The
decoded weights are bit-identical to the originals, so a diffusion pipeline produces **bit-identical
latents and images** to the BF16 pipeline.

It works on any module with a BF16 `weight` parameter that its `forward` reads from `self.weight`
(`nn.Linear`, `nn.Conv1d/2d/3d`, `nn.Embedding`, …), so DiTs, UNets and video models need no
per-architecture code.

## Usage

```bash
python -m venv .venv && . .venv/bin/activate
pip install maturin torch diffusers transformers accelerate
cd crates/amafloat-torch && maturin develop --release   # needs nvcc (CUDA 12 or 13)
```

```python
import torch, amafloat
from diffusers import SanaPipeline

pipe = SanaPipeline.from_pretrained("Efficient-Large-Model/Sana_600M_1024px_diffusers",
                                    variant="fp16", torch_dtype=torch.bfloat16)
amafloat.compress(pipe.transformer)   # encodes on the CPU, compressed weights go to the GPU
pipe.to("cuda")                       # the rest of the model (norms, biases, VAE, ...)
image = pipe("a cat").images[0]

amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # compressed + other tensors
# later: build the model on the meta device and amafloat.load(model, path)
```

`compress(module, min_numel=65536, exclude=(), gps=0, unit_elems=1<<24, block=64, prefetch=True, budget=None)`:
weights with fewer than `min_numel` values stay BF16. Inference only (`torch.no_grad()`): a decoded
weight lives in the scratch buffer only until later layers reuse it.

### VRAM budget (hybrid)

```python
pipe.to("cuda")
amafloat.set_budget(pipe.transformer)              # free VRAM minus 1 GiB reserve for activations
amafloat.set_budget(pipe.transformer, 256 << 20)   # or: at most 256 MiB more than fully compressed
amafloat.set_budget(pipe.transformer, 0)           # back to fully compressed
```

Weights within the budget are decoded once and kept as BF16 (*resident*): they cost no decode time,
and their compressed copy moves to host RAM (kept for `save` and for streaming them again when the
budget shrinks). The budget counts the extra VRAM: BF16 size minus the compressed blob. Resident
weights are chosen by the fewest activation rows per weight row seen on the first forward pass (the
layers whose decode is hardest to hide, e.g. cross-attention K/V over the caption), so a budget set
before that pass is applied right after it. `set_budget` can be called again at any time; outputs
stay bit-identical. With the whole budget the model runs at BF16 speed with BF16 memory; with none it
saves the most memory.

### Placement and dtype

`cm.offload()` moves the compressed weights to pinned host memory and frees all their VRAM;
`cm.onload()` brings them back (and applies a changed budget). `cm.set_dtype(torch.float16)` makes
the kernel write FP16 instead of BF16, rounded to nearest even exactly like `weight.to(torch.float16)`
(checked on all 65 280 non-NaN BF16 values), for pipelines that compute in FP16; it also takes a
function of the module, for a dtype per layer. `compress(..., offloaded=True)` and
`load(..., offloaded=True)` leave the weights in host memory until `onload()`.

## ComfyUI

[`comfyui/`](../comfyui) holds three nodes: **AmaFloat Compress Model** (after *Load Diffusion
Model*), **AmaFloat Save Compressed Model** and **AmaFloat Load Compressed Model** (never builds the
BF16 weights). Install and limits: [comfyui/README.md](../comfyui/README.md).

How it fits into ComfyUI's model management:

- The compressed layers become plain `torch.nn` modules (a forward that casts weight and bias to the
  input's dtype and device, like `comfy.ops`), so ComfyUI's dynamic VRAM loader neither stages nor
  casts their weights; their biases and every other parameter stay under ComfyUI's control.
- Each layer is decoded straight into the dtype ComfyUI would cast it to (`weight_comfy_model_dtype`):
  on GPUs where ComfyUI computes in FP16, BF16 checkpoints run in FP16, so most layers are decoded to
  FP16 and nothing is cast per step.
- `ON_LOAD` / `ON_DETACH` callbacks of the `ModelPatcher` call `onload()` / `offload()`: unloading the
  model (for the VAE, the text encoder, another model) frees all of its VRAM.
- `budget_mb = -1` is resolved after the first sampling step, from the free VRAM minus the working
  memory measured during that step minus `reserve_mb`.
- Weight patches (LoRA) on compressed layers are refused with an error.

### Wan2.1 T2V 1.3B in ComfyUI

ComfyUI 0.48.0 (dynamic VRAM, the default), RTX 3050 Laptop 4 GB,
[`wan2.1_t2v_1.3B_bf16.safetensors`](https://hf.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged), 480×320,
17 frames, 10 steps, CFG 5, euler. Conditioning is random (the 11 GB UMT5-XXL text encoder does not
fit on the local disk), which does not change the denoiser's cost. ComfyUI computes this model in FP16
on this GPU.

| | BF16 | AmaFloat | Delta |
| :--- | :--- | :--- | :--- |
| Latents | `361fad6c…` | `361fad6c…` | **bit-identical** |
| Compressed layers | 307 layers, 2704 MiB | 1859 MiB | **68.8 %** |
| VRAM peak while sampling (nvidia-smi) | 3370 MiB | 2474 MiB | **−896 MiB** |

Bit-identical latents were also checked for *Save → Load Compressed Model*, for `budget_mb = -1`, and
with `--disable-dynamic-vram --bf16-unet` (BF16 compute: latents `4755b2fb…` in both modes).

Speed, transformer step (CFG batch 2), 12 consecutive steps from a cooled GPU, same sequence in
both runs (this laptop GPU loses ~5 % over 12 steps as it heats up, so only sequence-matched runs
are compared):

| | ms per step (mean of 12) | Delta |
| :--- | :--- | :--- |
| BF16 (ComfyUI) | 1829.6 | |
| AmaFloat, fully compressed | 1873.2 | +2.4 % |
| AmaFloat, `budget_mb = 768` (252 of 307 layers resident) | 1847.6 | +1.0 % |

The profiler shows where the 2.4 % goes: the GEMMs on the compute stream take ~3 % longer while the
side stream decodes (shared memory bandwidth), and the compute stream waits ~30 ms per step for
decodes; the decode kernels themselves take 31 ms of GPU time per step.

With `--disable-dynamic-vram --bf16-unet` the BF16 model does not fit next to its activations in
4 GB and ComfyUI keeps part of it in host memory: there the compressed model is faster (1.77 s vs
1.91 s per step, 10-step progress bar) and peaks 508 MiB lower (2474 vs 2982 MiB).

## Format and kernel

- A tensor of `n` BF16 values, zero-padded to rows of 256 (a multiple of 4 rows), is stored as the
  same layout as the GEMV path (`amafloat-core` `hgemv.rs`): 4 rows per group, code length limit 8,
  64 row groups per slice. High bytes (sign + exponent + top mantissa bit) are Huffman-coded per
  tensor, low bytes stay raw.
- `kernels/flat.cu`: one thread decodes one stream; a warp writes 512 contiguous bytes per row
  group. Several tensors (a *unit*, up to 16 M values of consecutive layers) are decoded in one
  launch. On the RTX 3050 the decoder writes BF16 at **~93 GB/s** (plus ~64 GB/s of compressed
  reads): faster than a plain BF16 `copy_` of the same tensor, i.e. memory-bound.
- Two scratch slots: unit *i* computes from one slot while unit *i + 1* is decoded into the other on
  a side stream; the order of units is learned on the first forward pass.
- Decoded views keep the original strides (cuBLAS / cuDNN pick kernels by stride).

## Benchmarks

RTX 3050 Laptop GPU (4 GB, sm_86, 40 W), PyTorch 2.14.1 + CUDA 13.0, diffusers 0.43.0.
Model: [SANA 600M 1024px](https://hf.co/Efficient-Large-Model/Sana_600M_1024px_diffusers)
(fp16 checkpoint loaded as BF16 — the BF16 pipeline is the reference), CFG (batch 2), 20 steps,
seed 42. Prompt embeddings are precomputed (the 2.6B Gemma 2 text encoder does not fit next to the
denoiser in 4 GB). GPU cooled to ≤ 55 °C before every run, BF16 and AmaFloat runs interleaved.

### Quality

| | BF16 | AmaFloat |
| :--- | :--- | :--- |
| Final latents (SHA-256) | `f38b0fb58a80e1a3…` | `f38b0fb58a80e1a3…` |
| Max abs difference of latents | — | **0.0** |
| Decoded PNG | — | **byte-identical** |

### Memory

| | BF16 | AmaFloat | Delta |
| :--- | :--- | :--- | :--- |
| Transformer weights (285 layers compressed) | 1124 MiB | 772 MiB (+ 63 MiB scratch) | **−289 MiB** |
| Compression ratio of compressed layers | — | **68.6 %** | |
| Allocated after load (transformer + VAE) | 1735 MiB | 1453 MiB | −282 MiB |
| Peak allocated while generating | 1815 MiB | 1535 MiB | −280 MiB |
| Load time (`from_pretrained` + compress + `.to`) | 0.75 s | 1.41 s | +0.66 s (CPU encode) |

### Speed

Full pipeline, 1024×1024, 20 steps (`scripts/diffusion_bench.py`, median of 2 runs, 2 rounds):

| | BF16 | AmaFloat | Delta |
| :--- | :--- | :--- | :--- |
| Time per image | 7.19 s | 7.50 s | +4.3 % |

Transformer forward only, ms per step (CFG batch 2, average of 3 interleaved rounds):

| Resolution (latent) | BF16 | AmaFloat | Delta |
| :--- | :--- | :--- | :--- |
| 512² (16²) | 101.2 | 112.9 | +11.6 % |
| 1024² (32²) | 348.8 | 356.4 | +2.2 % |
| 2048² (64²) | 1352.2 | 1361.5 | +0.7 % |

Decoding the whole transformer once takes 13.2 ms. That cost is per forward pass and does not grow
with resolution, so its share falls as the compute per step grows (higher resolution, video).

### Speed vs. VRAM budget

Transformer forward only, ms per step, BF16 reference without `requires_grad` (same matmul path as
AmaFloat, so these deltas are a little larger than in the table above); average of 3 interleaved
rounds. "Weights" = VRAM of the transformer's large layers (compressed + resident + scratch).

| Budget | Resident layers (512² / 1024²) | Weights | 512² | 1024² |
| :--- | :--- | :--- | :--- | :--- |
| BF16 | — | 1124 MiB | 102.2 | 359.3 |
| 0 (fully compressed) | 0 / 285 | 835 MiB | 114.1 (+11.7 %) | 371.9 (+3.5 %) |
| 64 MiB | 18 / 66 | 899 MiB | 112.6 (+10.2 %) | 370.6 (+3.1 %) |
| 128 MiB | 37 / 82 | 963 MiB | 109.9 (+7.5 %) | 369.1 (+2.7 %) |
| 256 MiB | 163 / 162 | 1088 MiB | 105.2 (+3.0 %) | 364.2 (+1.4 %) |
| all | 285 | 1124 MiB | 102.2 (+0.0 %) | 361.5 (+0.6 %) |

Full pipeline, 1024², `set_budget` auto on the 4 GB card (everything fits, so all 285 layers become
resident): 7.28 s vs 7.24 s per image for BF16 (+0.6 %, within run-to-run noise), latents identical.
The step time falls about linearly with the bytes kept resident: on this memory-bound GPU the
decode is mostly paid as extra memory traffic, wherever it is scheduled. The budget is a straight
memory/speed knob — compressed weights make a model fit, the free VRAM buys the speed back.

### Why it is not free yet

The diffusion denoiser is compute-bound (M = tokens × batch ≫ 1), so compressed weights cannot make
the GEMMs faster: BF16 reads the weights once per step (~7 ms here), AmaFloat additionally writes the
decoded BF16 copy and reads the compressed one (~1.7× the weight bytes, ~13 ms). Overlapping the
decode with compute on a side stream hides only part of it:

Each row: AmaFloat vs BF16 measured in the same interleaved series (1024², transformer step, ms):

| Variant | BF16 | AmaFloat | Delta |
| :--- | :--- | :--- | :--- |
| Decode on the compute stream (`prefetch=False`), 256-thread blocks | 355.3 | 364.5 | +2.6 % |
| Side-stream prefetch, 256-thread blocks | 355.3 | 363.6 | +2.3 % |
| Side-stream prefetch, 256-thread blocks | 349.1 | 355.7 | +1.9 % |
| Side-stream prefetch, 64-thread blocks (default) | 349.1 | 354.8 | +1.6 % |
| Side-stream decode capped at 1 / 2 / 4 blocks per SM | 346.7 | 375.7 / 364.3 / 358.4 | +8.4 / +5.1 / +3.4 % |
| Side-stream decode, full grid (default) | 346.7 | 355.5 | +2.5 % |

- 64-thread decode blocks (38 registers) fit beside cuBLAS GEMM blocks on the same SM; 256-thread
  blocks do not.
- Capping the background decode at a few blocks per SM makes it finish too late: the compute stream
  waits for it.
- A higher side-stream priority made no difference.
- With BF16, diffusers parameters have `requires_grad=True`, so `torch.matmul` folds 3-D inputs with
  an extra copy (`mm` + `copy_`); AmaFloat's decoded views do not require grad and run `bmm` without
  the copy (~4 ms per step less). The numbers above include this effect.

## Not yet covered

- Larger models (FLUX.1, Wan2.1 14B, SD3.5) on Modal; Wan2.1 1.3B with its real text encoder (the
  UMT5-XXL encoder does not fit on the local disk).
- LoRA on compressed layers (would need the patch applied after the decode, per layer).
- FP16-native checkpoints (SD 1.5 / SDXL in FP16): only BF16 weights are compressed.
- `torch.compile` / CUDA graphs: the decode schedule runs in Python forward hooks.
