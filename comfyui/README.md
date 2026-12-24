# 🧩 AmaFloat nodes for ComfyUI

Lossless compression of a diffusion model's BF16 weights in VRAM: the large layers stay
Huffman-coded on the GPU (~69 % of BF16) and are decoded right before each use.

> [!NOTE]
> Sampling results are **bit-identical** to the uncompressed model. Wan2.1 1.3B on a 4 GB RTX 3050:
> **−896 MiB** of peak VRAM, +2.4 % per step. Details and benchmarks: [docs/diffusion.md](../docs/diffusion.md#comfyui).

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

## 🗂️ Nodes

| Node | |
| :--- | :--- |
| 🗜️ **AmaFloat Compress Model** | `MODEL` → `MODEL`. Put it right after *Load Diffusion Model* (BF16 checkpoint, `weight_dtype` default). Encodes on the CPU (a few seconds per GB). |
| 💾 **AmaFloat Save Compressed Model** | Writes `models/diffusion_models/<name>.amaf.safetensors` (compressed weights + everything else). |
| 📂 **AmaFloat Load Compressed Model** | Loads such a file: the BF16 weights are never materialized, in RAM or VRAM. Also loads a `.amaf` file in `models/diffusion_models` (`amafloat compress`) directly. |

> [!TIP]
> `amafloat compress model.safetensors models/diffusion_models/model.amaf` needs no GPU and no
> ComfyUI. The loader decodes it one tensor at a time on the CPU and re-encodes it for the GPU,
> so loading takes longer than for a saved `.amaf.safetensors`. The checkpoint must use ComfyUI's
> own key layout (not diffusers).

`budget_mb`: extra VRAM for layers kept decoded (no decode work for them). `0` = fully compressed
(least memory), `-1` = what is free after the first sampling step, minus `reserve_mb`.

`host_streaming`: `auto` streams compressed layer groups from pinned host RAM when the compressed
model and its decode buffers exceed GPU capacity. `on` forces host streaming, and `off` keeps the
compressed weights in VRAM. Host streaming supports larger models at the cost of PCIe transfers
on each denoising pass.

The compressed weights follow ComfyUI's model management: they move to the GPU when ComfyUI loads
the model and back to host memory when it unloads it (e.g. to make room for the VAE or the text
encoder).

## ⚠️ Limitations

- BF16 checkpoints only, and the weights must reach the model as BF16: that is the case with
  ComfyUI's default dynamic VRAM mode. With `--disable-dynamic-vram`, ComfyUI converts BF16
  checkpoints to FP16 at load on GPUs where it computes in FP16; start it with `--bf16-unet` then.
- Load ordinary LoRAs after `AmaFloat Load Compressed Model` or `AmaFloat Compress Model` using
  ComfyUI's `Load LoRA (Model Only)`. Patches are applied to each decoded layer during sampling.
  The experimental `Load LoRA (Bypass, Model Only)` also supports adapters targeting complete
  weight matrices. Use the standard loader for adapters targeting separate slices of fused QKV weights.
- Shape-changing and tied-weight patches require additional support. Save the base compressed
  checkpoint before applying adapters, or merge the adapters before compression.
- No `torch.compile` on the compressed layers.
