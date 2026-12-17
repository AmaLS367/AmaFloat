# 🧩 AmaFloat nodes for ComfyUI

Lossless compression of a diffusion model's BF16 weights in VRAM: the large layers stay
Huffman-coded on the GPU (~69 % of BF16) and are decoded right before each use.

> [!NOTE]
> Sampling results are **bit-identical** to the uncompressed model. Wan2.1 1.3B on a 4 GB RTX 3050:
> **−896 MiB** of peak VRAM, +2.4 % per step. Details and benchmarks: [docs/diffusion.md](../docs/diffusion.md#comfyui).

## 📦 Install

```bash
# 1. the amafloat package, into ComfyUI's Python (needs nvcc, CUDA 12 or 13)
cd AmaFloat/crates/amafloat-torch
/path/to/ComfyUI/python -m pip install maturin && /path/to/ComfyUI/python -m maturin build --release
/path/to/ComfyUI/python -m pip install ../../target/wheels/amafloat_torch-*.whl
# 2. the nodes
ln -s "$PWD/../../comfyui" /path/to/ComfyUI/custom_nodes/ComfyUI-AmaFloat
```

## 🗂️ Nodes

| Node | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. Put it right after *Load Diffusion Model* (BF16 checkpoint, `weight_dtype` default). Encodes on the CPU (a few seconds per GB). |
| 💾 **AmaFloat Save Compressed Model** | Writes `models/diffusion_models/<name>.amaf.safetensors` (compressed weights + everything else). |
| 📂 **AmaFloat Load Compressed Model** | Loads such a file: the BF16 weights are never materialized, in RAM or VRAM. |

`budget_mb`: extra VRAM for layers kept decoded (no decode work for them). `0` = fully compressed
(least memory), `-1` = what is free after the first sampling step, minus `reserve_mb`.

The compressed weights follow ComfyUI's model management: they move to the GPU when ComfyUI loads
the model and back to host memory when it unloads it (e.g. to make room for the VAE or the text
encoder).

## ⚠️ Limitations

- BF16 checkpoints only, and the weights must reach the model as BF16: that is the case with
  ComfyUI's default dynamic VRAM mode. With `--disable-dynamic-vram`, ComfyUI converts BF16
  checkpoints to FP16 at load on GPUs where it computes in FP16; start it with `--bf16-unet` then.
- LoRAs and other weight patches cannot be applied to compressed layers (the node raises an error).
  Model patches that do not touch weights (sampling, attention, ...) work.
- No `torch.compile` on the compressed layers.
