<p align="center">
  <img src="docs/readme/amafloat-avatar.webp" width="260" height="260" alt="AmaFloat project emblem">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Lossless BF16 weight compression for LLMs — bit-exact weights, less VRAM, faster decode</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AmaLS367/AmaFloat/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI" alt="CI"></a>
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__75%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_75+"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

### Chat with a model

Download the wheel for your platform from [GitHub Releases](https://github.com/AmaLS367/AmaFloat/releases/latest), or extract the ZIP and keep the three executables together. The Vulkan build needs a compatible GPU driver and `curl`. No Rust or CUDA toolkit is required.

```bash
python -m pip install --no-index --find-links . amafloat  # from the wheel folder
amafloat run HuggingFaceTB/SmolLM2-135M-Instruct
```

Replace the example with **any compatible Hugging Face repository ID**, its URL, a local model directory, or a weights file alongside its config and tokenizer. The CLI downloads ready-made `.amaf` weights when present. Otherwise it downloads BF16 `.safetensors` and compresses each shard locally. Use `/clear` to reset the chat and `/exit` to quit.

[CLI details and supported models](#cli-usage) · [Build from source](#quick-start)

<p align="center">
  <a href="https://hf.co/collections/AmaLS367/amafloat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Ready--to--run%20.amaf%20models-FFD21E?style=for-the-badge" alt="AmaFloat models on Hugging Face"></a>
  <br>
  <sub>SmolLM2 · Qwen2.5 · Qwen3 · Qwen3.5 · LFM3 · Gemma 4, up to Qwen3.5-9B on a 16 GB T4 — lossless <code>.amaf</code> weights, download and run</sub>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run%20on%20a%20free%20T4-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/AmaLS367/AmaFloat/blob/master/notebooks/amafloat_kaggle.ipynb"><img src="https://img.shields.io/badge/Kaggle-Run%20on%20a%20free%20T4-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Open in Kaggle"></a>
  <br>
  <sub>Try it in the browser: build, download a model, compare BF16 and <code>--hz</code> on a free GPU</sub>
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#mistralrs">mistral.rs Integration</a> ·
  <a href="docs/serving.md">Server &amp; Unsloth Studio</a> ·
  <a href="docs/diffusion.md">Diffusion Models</a> ·
  <a href="#megakernel">Megakernel</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#prior-art">Prior Art</a>
</p>

**AmaFloat** is a lossless compression codec and CUDA inference runtime for BF16 LLM weights written in pure Rust and CUDA: **same outputs, less VRAM, faster decode**.

Each BF16 weight gets only the bits its exponent actually needs instead of a flat 16 bits. Weights stay compressed in VRAM and are decoded on the fly in registers inside the GEMV kernel — with zero calibration data and zero quantization error.

- 🎯 **Bit-exact lossless BF16.** Compresses weights to **~67%** of their BF16 size with a **SHA-256 bit-identical** roundtrip, zero perplexity loss, and no calibration dataset.
- 🚀 **Decode speed varies by GPU and model size.** On Qwen3-0.6B, `--hz` rose **13.3%** on the [RTX 3050](docs/model-benchmarks.md#rtx-3050), **+2.0%** on the [RTX 4080 Laptop](docs/community-benchmarks.md#10-nvidia-geforce-rtx-4080-laptop-gpu), fell **8.3%** on the [RTX 5080](docs/community-benchmarks.md#3-nvidia-geforce-rtx-5080), and fell **34.8%** on the [RTX 2050](docs/community-benchmarks.md#2-nvidia-geforce-rtx-2050). On larger models on an **RTX 5080 16 GB**, `--hz` sped up 4B–7B models in VRAM by **+16.8% to +27.2%** ([Gemma 4 E4B](docs/community-benchmarks.md#5-nvidia-geforce-rtx-5080) `83.7 → 97.8`, [Qwen3-4B](docs/community-benchmarks.md#6-nvidia-geforce-rtx-5080) `108.5 → 131.2`, [Mistral-7B-v0.2](docs/community-benchmarks.md#7-nvidia-geforce-rtx-5080) `65.7 → 83.6 tok/s`, saving **2.0–3.7 GiB** VRAM) and 8B–9B models by **×15.0 to ×27.1** ([Llama-3.1-8B](docs/community-benchmarks.md#9-nvidia-geforce-rtx-5080) `5.3 → 79.4`, [Qwen3-8B](docs/community-benchmarks.md#8-nvidia-geforce-rtx-5080) `2.6 → 70.6`, [Qwen3.5-9B](docs/community-benchmarks.md#4-nvidia-geforce-rtx-5080) `3.0 → 71.1 tok/s`) by keeping all weights inside 16 GB VRAM instead of spilling to system RAM. On the RTX 3050 4 GB, AmaFloat speeds up `mistral.rs` decode by **+6.8%** on Qwen3.5-0.8B, and achieves **×16.7** faster decode on LFM3-1.7B by keeping all 24 layers inside 4 GB VRAM without CPU offload.
- 💾 **Gemma 4 E2B on a 4 GB GPU.** In BF16 its decoder streams 4384 MiB of weights per token and does not fit in 4 GB at all; with AmaFloat (`--hz`) the same weights take 2959 MiB, the whole model 3174 MiB, and it decodes at **40.8 tok/s** on an RTX 3050 4 GB, losslessly ([details](docs/model-benchmarks.md#gemma-4-e2b-in-4-gb)).
- 🧩 **Drop-in `mistral.rs` ISQ codec (`--isq amaf`).** Integrated as `QuantMethod` / `IsqType::AmaFloat` so every `mistral.rs` architecture (Qwen, LFM3, Llama, Gemma, etc.) works out of the box with CUDA Graphs, PagedAttention, `M == 1` compressed GEMV, `M > 1` temporary BF16 prefill, and O(1) embedding row gather.
- 🦀 **Zero-dependency core codec.** `amafloat-core` is pure Rust (no CUDA or candle dependencies) with an independent 4096-weight block container (`.amaf`, CRC-32 on every tensor, validated before decoding) and warp-level GPU layout (`hgemv.rs`).

### Backend Support

| Backend | Status | Notes |
| :--- | :--- | :--- |
| **CUDA** (`sm_75+`) | ✅ Supported | Standalone megakernel & `mistral.rs --isq amaf`. One build runs on any NVIDIA GPU from Turing up (T4, A10/A10G, A100, L4, H100, B200, RTX 20xx–50xx): the kernels ship as `sm_75` PTX that the driver compiles for the GPU at hand. With a CUDA 12 toolkit the target drops to `sm_70` (V100, untested). |
| **CPU** | ✅ Supported | `mistral.rs --cpu --dtype bf16 --isq amaf` (memory savings over the shared `HgemvLayout`) |
| **Vulkan** | ✅ Supported | `amafloat-run` / `amafloat-serve --backend vulkan` (AMD, Intel, NVIDIA): Llama-like models, LFM3, Nanbeige, Phi-3 / Phi-4-mini, Qwen3.5, Gemma 4, Qwen4 MoE with experts in host-visible memory; BF16 and `--hz`, `--kvz`, batched prefill, snapshots ([details](#vulkan-engine)). `amafloat-gpu` kernels bit-exact on NVIDIA and Intel ([details](#vulkan-metal)) |
| **Metal** | 🧪 Implemented, not run on hardware | `amafloat-run` / `amafloat-serve --backend metal` (Apple silicon, Metal 3): the Vulkan engine's kernels translated to MSL at build time, every model and option of the Vulkan engine ([details](#metal-engine)); `amafloat-gpu` kernels in MSL (`simdgroup`). Verified by CPU emulation of the MSL and an `aarch64-apple-darwin` build |

---

<a id="benchmarks"></a>

## 📊 Benchmarks

Unless otherwise noted, GPU measurements were taken on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, sm_86, ~172 GB/s measured peak, 40 W power cap)**.

> [!TIP]
> **Measure it on your machine:** `python3 scripts/benchmark.py` (GPU or CPU only, one command) and share the result. Independent results: [docs/community-benchmarks.md](docs/community-benchmarks.md).

### Lossless Weight Compression (`.safetensors` → `.amaf`)

<p align="center">
  <img src="docs/readme/compression.webp" width="960" alt="BF16 .safetensors weights compressed to .amaf: Qwen3.5-0.8B 1.747 → 1.177 GB, LFM3-1.7B 3.458 → 2.325 GB, SHA-256 bit-identical roundtrip">
</p>

| Model | BF16 Size | `.amaf` Size | Ratio | Roundtrip Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.5-0.8B** | `1.747 GB` | `1.177 GB` | **67.4 %** | Bit-identical (SHA-256) |
| **LFM3-1.7B** | `3.458 GB` | `2.325 GB` | **67.2 %** | Bit-identical |

> [!TIP]
> **8-bit (`FP8` / `INT8`) & arbitrary bit-width benchmarks (`1..=64` bits)**: See [docs/varbit-and-8bit.md](docs/varbit-and-8bit.md) for `.amaf` v2 compression ratios (`~82.6%` on `FP8 E4M3`, `~88.3–89.0%` on `INT8`), dynamic `LB=8/12` GPU kernel results, and end-to-end VRAM/speed comparisons on Qwen3.5-0.8B and LFM3-1.7B.

<a id="mistralrs"></a>

### End-to-End in `mistral.rs` (`--features cuda`, without `flash-attn`)

Integrated as `IsqType::AmaFloat` (`--isq amaf`), compressing linear projections and tied embeddings while automatically falling back to `UnquantLinear` for incompatible shapes/dtypes.

#### Qwen3.5-0.8B (`ISQ AmaFloat x187`, 0 skipped, CUDA Graphs active)

<p align="center">
  <img src="docs/readme/mistral-qwen.webp" width="960" alt="Qwen3.5-0.8B in mistral.rs: 512 MiB less VRAM, 420 MiB more free, 2.2–2.6x KV cache context, decode 6.8% faster">
</p>

| Metric | Pure BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Delta |
| :--- | :--- | :--- | :--- |
| **VRAM occupancy (startup)** | `2031 MiB` | `1519 MiB` | **−512 MiB** |
| **Free VRAM after startup (`run`)** | `1751 MiB` | `2171 MiB` | **+420 MiB** |
| **Auto KV cache budget** | `48 MiB` (`4,096` tok) | `107–127 MiB` (`9,056–10,784` tok) | **×2.2–2.6 context** |
| **Decode (`bench`, 128 tok @ d4, 3 iters)** | `100.0 ± 0.1 T/s` (`10.00 ms/tok`) | `106.8 ± 0.1 T/s` (`9.36 ms/tok`) | **+6.8 % faster** |
| **Prefill / TTFT (`bench`, 64 tok)** | `21.07 ms` (`3037.4 T/s`) | `39.84 ms` (`1606.4 T/s`) | +18.77 ms (temp unpack) |
| **Prefill / TTFT (`bench`, 256 tok)** | `58.53 ms` (`4374.3 T/s`) | `76.94 ms` (`3327.2 T/s`) | +18.41 ms (temp unpack) |

#### LFM3-1.7B (`3.3 GB` BF16 — 4 GB VRAM Fit Showcase)

<p align="center">
  <img src="docs/readme/mistral-lfm3.webp" width="960" alt="LFM3-1.7B on a 4 GB GPU: BF16 offloads 6 of 24 layers to CPU, AmaFloat keeps all 24 on GPU, decode 16.7x faster">
</p>

| Metric | Pure BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf -n 0:24`) | Delta |
| :--- | :--- | :--- | :--- |
| **Fits 100% on 4 GB GPU (24/24 layers)** | **No** (`3439 MiB`, `0 MiB` left for KV) | **Yes** (`ISQ AmaFloat x154`, all 24 on GPU) | **Fits in 4 GB** |
| **VRAM occupancy (24 layers on GPU)** | `3439 MiB` | `2415 MiB` | **−1024 MiB** |
| **Free VRAM after startup** | `0 MiB` (cannot launch all-GPU) | `1345 MiB` (with `16 MiB` KV / `512` ctx) | **+1345 MiB** |
| **Working layer placement** | `18 GPU + 6 CPU` (auto-offload) | `24 GPU + 0 CPU` | **Zero CPU offload** |
| **Decode (`bench`, 64 tok @ d4, 2 iters)** | `3.1 ± 0.0 T/s` (`321.90 ms/tok`) | `51.7 ± 0.1 T/s` (`19.35 ms/tok`) | **×16.7 faster** |
| **Prefill / TTFT (`bench`, 64 tok)** | `506.95 ms` (`126.2 T/s`) | `82.16 ms` (`779.0 T/s`) | **×6.2 faster** |
| **Prefill / TTFT (`bench`, 256 tok)** | `1052.17 ms` (`243.4 T/s`) | `140.03 ms` (`1828.2 T/s`) | **×7.5 faster** |

> [!NOTE]
> **Accuracy in `mistral.rs`**: `dequantize_w()`, `M > 1` cuBLAS matmul, and `embedding_forward` are verified **bit-for-bit identical** to BF16 in `mistralrs-quant` CUDA tests. Greedy factual decoding matches word-for-word; long greedy continuations can only diverge on near-tied logits due to BF16 FMA summation order differences between `hgemv` and `UnquantLinear`'s `gemv`/cuBLAS.

<a id="cpu-benchmarks"></a>

#### CPU (`mistral.rs --cpu --dtype bf16`, Qwen3.5-0.8B on Intel Core i5-11400H, 6C/12T)

<p align="center">
  <img src="docs/readme/cpu.webp" width="960" alt="Qwen3.5-0.8B on CPU: 46% less RAM, same decode speed">
</p>

Measured with `mistralrs bench --cpu --dtype bf16 --prompt-len 64 --gen-len 32` (`ISQ AmaFloat x187`); memory sampled via `/proc/<pid>/status` (`--prompt-len 16 --gen-len 16`). On CPU, the main benefit is **~46 % lower steady-state RAM**, while decode throughput matches BF16 and prefill is ~25 % slower due to temporary BF16 unpacking.

| Metric | Pure BF16 (`--dtype bf16`) | AmaFloat (`--dtype bf16 --isq amaf`) | Delta |
| :--- | :--- | :--- | :--- |
| **Steady-state RSS (loaded / bench)** | `3.3–3.4 GiB` | `1.78–1.87 GiB` | **−1.5 GiB (~−46 %)** |
| **Load peak RSS (`VmHWM`, transient)** | `~3.88 GiB` | `~3.92 GiB` | Transient during ISQ encoding |
| **TTFT / Prefill (`bench`, 64 tok)** | `54.3 ± 4.8 T/s` (`1188 ms`) | `40.7 ± 1.1 T/s` (`1575 ms`) | ~25 % slower (temp unpack) |
| **Decode (`bench`, 32 tok @ d4)** | `1.5 ± 0.1 T/s` (`648 ms/tok`) | `1.5 ± 0.0 T/s` (`656 ms/tok`) | Same decode speed |

<a id="megakernel"></a>

### Standalone Persistent Megakernel (`amafloat-run --hz`)

<p align="center">
  <img src="docs/readme/megakernel.webp" width="960" alt="Earlier standalone megakernel benchmark with Huffman-coded weights"><br>
  <em>Earlier run. The table below uses the <a href="docs/model-benchmarks.md#rtx-3050">RTX 3050 benchmark suite</a>.</em>
</p>

Qwen3.5-0.8B decode, batch 1, BF16, RTX 3050 Laptop 4 GB (~172 GB/s measured peak):

| Engine | tok/s | ms/token | Of BF16 Memory Roofline |
| :--- | :--- | :--- | :--- |
| candle reference | `58.6` | `17.1` | 51 % |
| per-op CUDA kernels + CUDA graph | `94` | `10.6` | 82 % |
| persistent megakernel (`amafloat-run` default) | `102.0` | `9.80` | 90 % |
| **megakernel, Huffman-coded weights in VRAM (`--hz`)** | **`117.7`** | **`8.50`** | **Above the BF16 roofline** |

- **Roofline**: 1.505 GB of weights read per token / 172 GB/s = 8.75 ms; DeltaNet states add ~36 MB of `f32` reads and writes per token (8.96 ms, of which the megakernel reaches 91%).
- **WikiText-2 perplexity (2048 tokens)**: `9.52` megakernel, `9.52` `--hz`, `9.52` per-op, `9.48` candle.
- **Bit-exactness & VRAM (`--hz`)**: Logits and 400-token greedy text are bit-identical to BF16; VRAM `1638 -> 1222 MiB` (matrices `1434 -> 1006 MiB`), **+15.4% decode speed** (interleaved A/B, 3 × 400 tokens: `102.0 vs 117.7 tok/s`).

#### Llama-like models (Llama, Mistral, Qwen2/2.5, Qwen3), LFM3, Gemma 4

The same megakernel runs any Llama-like decoder (`model_type` `llama`, `mistral`, `qwen2`, `qwen3`): RMSNorm → attention (RoPE with `default` / `linear` / `llama3` scaling, GQA, optional q/k/v bias, optional per-head q/k RMSNorm, sliding window; `head_dim` 64 / 128 / 256) → SwiGLU MLP. With `--hz`, any K % 8 == 0 (K ≥ 256) is coded natively (see below). `--ctx` sets the KV cache length (default 4096).

Decode, batch 1, interleaved A/B, 3 × 400 tokens; perplexity on WikiText-2 (1023 tokens). All models side by side, BF16 `.safetensors` vs `.amaf` (on disk only, and `--hz`): [docs/model-benchmarks.md](docs/model-benchmarks.md).

| Model | BF16 megakernel | `--hz` | VRAM BF16 → `--hz` | PPL candle / megakernel / `--hz` |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3-0.6B** | `124.1 tok/s` | **`140.6 tok/s` (+13.3 %)** | `1670 -> 1350 MiB` | `12.25` / `12.24` / `12.24` |
| **SmolLM2-360M** (Llama) | `193.9 tok/s` | `193.2 tok/s` (−0.4 %) | `934 -> 774 MiB` | `9.26` / `9.27` / `9.27` |
| **Qwen2.5-0.5B** | `152.9 tok/s` | **`163.2 tok/s` (+6.7 %)** | `1062 -> 806 MiB` | `8.22` / `8.20` / `8.20` |

- `--hz` logits are bit-identical to the BF16 megakernel on all three models.
- **K % 256 ≠ 0** (SmolLM2 hidden 960, Qwen2.5 hidden 896): `HgemvLayout` numbers the 8-value chunks of a row group's rows consecutively and lane `j % 32` owns chunk `j`, so no zero padding is stored or decoded; a slice that starts mid-window gives its first lanes 8 dummy symbols (masked). BF16 GEMVs use the same lane rotation, so logits stay bit-identical. This build (`mega_hz_anyk`) costs ~5 % more per decoded window, so the engine estimates decode windows per model and picks native or zero-padded K (`AMAF_HZ_KPAD=0/1` forces it): Qwen2.5 goes native (`147.7 -> 158.2 tok/s`, `870 -> 806 MiB` vs padded); SmolLM2 stays padded (native: `-2 %` speed, `-32 MiB`).
- **Stream layout v2 (default)**: the CUDA megakernel decodes rows in pairs, one forward and one backward from the same region, each pair with its own height. Weights shrink by about 2 % (Qwen3-0.6B `802.5 -> 785.8 MiB`) and load about 9 % faster, with bit-identical logits. `AMAF_HZ2=0` selects the v1 layout ([log](research/hz2/README.md)).
- **LFM3** (`model_type` `lfm3`, own builds `mega_*_sw`): gated short-conv layers (`conv` op, width ≤ 8, ring of the last 8 positions), attention with a per-head sigmoid output gate, partial-rotary / sliding layers with their own RoPE, sandwich norms (the post-norm of each block is fused into the next GEMV's input stage). LFM3-1.7B: BF16 `47.2 tok/s` / `3462 MiB` → `--hz` **`56.4 tok/s` (+19.5 %)** / `2438 MiB`; PPL `9.64` / `9.64` (logits bit-identical); next-token log-probs match an independent `f32` NumPy reference within bf16 noise.
- **Gemma 4** (`model_type` `gemma4`, dense text decoder; same `_sw` builds): GeGLU (`gelu_pytorch_tanh`), sandwich norms, q/k/v RMSNorm, sliding (head_dim 256) and global (head_dim 512, `proportional` RoPE) layers, KV shared by the last layers, double-wide MLP, per-layer inputs (the 4.7 GB `embed_tokens_per_layer` table stays in pinned host memory, one row per token), `layer_scalar`, final logit softcap; `<bos>` is prepended. Gemma-4-E2B-it does not fit in BF16 (4384 MiB of GEMV weights); `--hz`: **`40.8 tok/s`**, `3174 MiB`, matching an independent `f32` NumPy reference of the `transformers` model within bf16 rounding.
- **Nanbeige 4.3** (`model_type` `nanbeige`): Llama layers looped `num_loops` times per token (shared weights, a KV cache per pass, the final norm between passes; one `OP_NORM` op in the megakernel). Nanbeige4.3-3B on a T4: BF16 `18.7 tok/s` / `8914 MiB` → `--hz` `15.0 tok/s` / **`6706 MiB`**, logits bit-identical, PPL `25.00` / `25.00` (`transformers` `24.79`); see [model benchmarks](docs/model-benchmarks.md#nanbeige43-3b-looped-layers).
- **Phi-3 / Phi-3.5 / Phi-4-mini** (`model_type` `phi3`): fused `qkv_proj` / `gate_up_proj`, RoPE on the first `head_dim × partial_rotary_factor` dims of a head (rotate-half within them), `longrope` (short factors up to the original context, long factors for a larger `--ctx`, cos / sin times the attention factor), head_dim 96 (a key on 16 lanes, 12 used). On a T4: Phi-4-mini BF16 `33.7 tok/s` / `8050 MiB` → `--hz` `29.1 tok/s` / **`5938 MiB`**, PPL `6.3268` / `6.3268` (`transformers` `6.3303`); Phi-3.5-mini `34.5 tok/s` / `9042 MiB` → `29.8 tok/s` / **`6930 MiB`**, PPL `4.6669` / `4.6669` (`transformers` `4.6634`); logits bit-identical; see [model benchmarks](docs/model-benchmarks.md#phi-4-mini-and-phi-35-mini).
- **Lossless KV cache (`--kvz`)**: K and V rows are stored bit-exactly in fixed-stride form (`kernels/kvz.cuh`): per value one byte of sign + mantissa and a 4-bit exponent code relative to the row's largest exponent, plus an 8-byte row header with up to three escaped exponents; rows with more escapes go raw into an overflow pool that grows on demand (a prefill chunk that runs it out is rerun after the pool grows). That is `1.5 × head_dim + 8` bytes per row instead of `2 × head_dim` (`0.78×` at head_dim 128, `0.81×` at 64). Decode attention and both batched-prefill attention kernels decode it on the fly. KV cache at `--ctx 4096`: Qwen3-0.6B `448 → 354 MiB`, SmolLM2-360M `160 → 132 MiB`, Qwen2.5-0.5B `48 → 40 MiB`, LFM3-1.7B `88 → 70 MiB` (its attention rows carry a few channels of near-zero values, so ~15 % of them land in the pool, ~10 MiB after a 3.6k-token prompt). The batched-prefill cache is bit-identical to the BF16 one (logits checked after a ~3.6k-token prompt with the same decode-attention split). Decode attention fetches and decodes each K / V row once for a pair of q heads sharing it (GQA) and splits the keys over more blocks; its logits equal the BF16 cache's up to the summation order of that split (bit-identical with the same split, checked). Decode at ~3.3k context: Qwen3-0.6B `10.2 → 11.8 ms/token`, SmolLM2 `6.4 → 7.8`, Qwen2.5 `7.5 → 8.4`, LFM3 `21.7 → 22.3`; short context `+3–7 %`. Qwen3.5-0.8B (head_dim 256, `0.77×`): KV cache `96 → 74 MiB` at its 8192 context, decode `11.3 → 10.9 ms/token` (its KVZ attention also splits the keys over idle blocks, which the BF16 path does not yet). Gemma 4 E2B (`--hz`; its head_dim-512 rows are stored as two rows of 256): KV cache `72 → 57 MiB` at `--ctx 4096`, decode at ~2.9k context `27.3 → 27.9 ms/token` (the same pair-and-split decode attention). Qwen4 (its own engine, also with `--kv-host`): QSA writes KVZ rows and its attention decodes the selected ones (`0.77×` at head_dim 256; logits bit-identical on a tiny test model). Llama-like models, LFM3, Qwen3.5, Gemma 4 and Qwen4, megakernel only; KVZ has its own megakernel builds (`_kvz`), so the BF16 builds carry no KVZ code.
- **Decode attention over idle blocks**: with fewer heads than megakernel blocks, each head's keys are split over several blocks (partial max / sum / output in a scratch buffer, the last block of a head combines them). Qwen3-0.6B at ~3.6k context: `13.5 → 11.0 ms/token`.
- Not yet supported: Gemma 4 MoE / `attention_k_eq_v` variants, `head_dim` other than 64 / 96 / 128 / 256, `yarn` RoPE, hidden > 4096, 8-bit weights and the per-op path (`--no-mega`) for Llama-like models.

---

<a id="vulkan-metal"></a>

### Vulkan & Metal Kernels (`amafloat-gpu`)

The `mistral.rs` kernel set (`hgemv` + bias, `dequant_bf16`, `gather_rows`) and the 8-bit `hgemv8` (`LB = 8 / 12`, row scales, bf16 / residual / f32 output) as Vulkan compute (GLSL → SPIR-V, `ash`) and Metal (MSL, `objc2-metal`). Same layout (`hgemv.rs`) and the same summation order as the CUDA kernels (per-lane FMA chain, xor butterfly 16..1); outputs equal the CPU replica (`reference.rs`) bit for bit.

`gpu-bench` (Vulkan), RTX 3050 Laptop, Qwen3.5-0.8B layer-0 matrices — Huffman vs plain BF16 with the same loop:

| Matrix | BF16 | Huffman (Vulkan) | Vulkan | CUDA (`gemv-bench hg`) |
| :--- | :--- | :--- | :--- | :--- |
| `mlp.gate_up` 7168×1024 | `91.6 us` | `84.2 us` | x1.09–1.26 | x1.24 |
| `mlp.down` 1024×3584 | `46.5 us` | `37.6 us` | x1.24 | x1.26 |
| `delta.in_proj` 8192×1024 | `102.6 us` | `80.8 us` | x1.27 | x1.29 |
| `delta.out_proj` 1024×2048 | `27.7 us` | `23.8 us` | x1.16 | x1.17 |
| `lm_head` 248320×1024 | `3031 us` | `2234 us` | **x1.36** | x1.33 |

- **Bit-exactness**: every kernel is checked against the CPU replica on the RTX 3050 and on an Intel UHD (TGL) iGPU (`cargo test -p amafloat-gpu`, `gpu-bench`). NVIDIA's Vulkan driver flushes `f32` denormals (no `DenormPreserve`), so there the replica runs with FTZ; on devices with `DenormPreserve` (Intel) it runs without.
- **Portability**: Vulkan 1.1 + subgroup shuffle + `shaderInt64`; a warp is a 32-lane subgroup cluster (subgroup size 32 is requested via subgroup size control on Intel / AMD RDNA, wave64 works as two clusters). Stream buffers are `u64` on NVIDIA (one funnel shift per code, +10 %) and 32-bit pairs on Intel (64-bit shifts are emulated there).
- **Intel iGPU**: correct but ~10× slower than BF16 — at SIMD32 the decoder spills (333 spills), the loop is built for 32-wide register files.
- **8-bit (`LB = 12`)**: x0.57–0.62 vs plain 8-bit on Vulkan, same as CUDA (x0.52–0.59): 2 codes per refill and a 16 KB LUT make it ALU-bound.
- **Metal**: `shaders/amafloat.metal` mirrors the Vulkan kernels (`simd_shuffle_xor`, function constant for bf16 x staging, fast math off). `tools/metal-emu/run.sh` rewrites the MSL to C++ and runs it on the CPU with one thread per GPU thread (barrier-synchronized `simd_shuffle_xor`): all kernels bit-exact. Not yet run on Apple hardware.

```bash
cargo run --release -p amafloat-gpu --bin gpu-bench -- list                      # Vulkan devices
cargo run --release -p amafloat-gpu --bin gpu-bench -- --device 1 all           # check + benchmark
cargo run --release -p amafloat-gpu --bin gpu-bench -- --backend metal all      # on macOS
cd crates/amafloat-gpu && tools/metal-emu/run.sh ../../models/qwen3.5-0.8B      # MSL on the CPU
```

Building the Vulkan backend needs `glslc` (shaderc / Vulkan SDK, or `GLSLC=path`). `AMAF_VK_STATS=1` prints the driver's per-pipeline statistics (registers, spills).

<a id="vulkan-engine"></a>

### Vulkan Engine (`amafloat-run --backend vulkan`)

The fast engine's op list on Vulkan, for GPUs without CUDA (AMD, Intel; NVIDIA works too). Grid-wide sync is not portable, so the cooperative megakernel is not ported: every op of a token is one compute dispatch (`shaders/ops.comp`, ops read an op table through buffer device addresses), recorded once into a command buffer with a barrier after each dispatch and replayed per token. The ops keep the CUDA kernels' summation order (per-lane FMA chains, the same lane rotation, xor butterflies), so BF16 and `--hz` give bit-identical logits on Vulkan as they do in the megakernel.

- **Models**: Llama-like (Llama, Mistral, Qwen2/2.5, Qwen3, Phi-3 / Phi-3.5 / Phi-4-mini), LFM3, Nanbeige (looped layers), Qwen3.5, Gemma 4 (dense), Qwen4 MoE. BF16 or `--hz` weights.
- **Qwen4 MoE**: routed experts live in device memory while `--expert-vram` lasts (default: the free device memory minus `--reserve`), the rest in host-visible memory that the GPU reads in place; on unified memory (Strix Halo, iGPUs) that memory is host-visible *and* device-local. `--expert-cache` keeps every expert in host-visible memory and the expert budget as slots for copies of the most used ones (decayed routing counts, swapped between tokens; same logits as without). `--kv-host`: KV caches in host-visible memory.
- **`--kvz`**: the megakernel's lossless KV format (same planes, escapes and raw-row overflow pool, grown by the host before each submission); logits bit-identical to the plain cache. Qwen3-0.6B at 300 tokens: 109 KB of raw rows; Gemma 4 E2B: KV 36 → 27.6 MiB.
- **Batched prefill**: prompts go in chunks of up to 256 tokens, one submission each (sized to ~1 s at most: `AMAF_VK_PF_SECS`). Buffers allocate lazily starting at 16 tokens and grow dynamically within available VRAM (`AMAF_VK_PF_MB` overrides the cap in MiB), falling back to token-by-token prefill if VRAM is too tight; recorded graphs are kept in a bounded 16-entry LRU cache. The prefill op table holds a copy of every op per token of the chunk with its activations in per-token rows; each GEMV becomes input stage → one tiled GEMM over the chunk (Huffman weights decoded to a dense scratch matrix first, so BF16 and `--hz` stay bit-identical) → row stores; attention writes the chunk's K / V rows, then attends; recurrent and position-ordered ops (conv, delta, Qwen4 PLE conv and QSA) run token by token; MoE runs every token at once. `AMAF_VK_PREFILL=0`: token by token.
- **Snapshots**: save / restore / rewind as on CUDA (the `amafloat-serve` conversation cache), for every model but Qwen4 and `--kvz`.
- **Devices**: `--device N` picks a device in `gpu-bench list` order (default: the first discrete GPU, or `AMAF_VK_DEVICE`). Needs Vulkan 1.2 with buffer device address, scalar block layout, 16-bit storage, `shaderInt64` and subgroup size 32 (requested via subgroup size control; wave64 runs as two 32-lane clusters).
- **Checks**: `vk-check` compares the engine with the CPU reference (greedy tokens, teacher-forced logits), with the other weight format (`--both`, bit-identical) and, in CUDA builds, with the megakernel (`--cuda`), with the other KV cache (`--both-kv`, bit-identical); `cargo test -p amafloat-engine --no-default-features --features vulkan` runs synthetic Qwen3, LFM3, Nanbeige, Phi-3 (partial rotary + longrope, head_dim 96) and Qwen4 MoE models (vs the CPU reference or the CUDA engine; KVZ, `--kv-host`, `--expert-cache`, dynamic prefill/fallback and snapshots against plain runs) on every machine with a Vulkan device. Pass `AMAF_REQUIRE_VULKAN=1` (or `scripts/check.sh --vulkan`, mirrored in `.github/workflows/vulkan-hw.yml`) to fail instead of skipping when no usable Vulkan device is present.

| Model (RTX 3050 Laptop, Vulkan) | BF16 | `--hz` | vs CPU reference (teacher-forced, 200 steps) |
| :--- | ---: | ---: | :--- |
| Qwen3-0.6B | `112 tok/s` | `120 tok/s` | max \|Δlogit\| 0.56, argmax differs only at 2 near-ties |
| Qwen3.5-0.8B | `93 tok/s` | `99 tok/s` | max \|Δlogit\| 0.38, 4 near-ties |
| Gemma 4 E2B (`--hz` only: BF16 does not fit in 4 GB) | | `34 tok/s` | vs the CUDA megakernel (its CPU reference does not fit in RAM next to it): max \|Δlogit\| 0.94, 5 near-ties |
| Qwen4 MoE (6-layer random test model) | | | max \|Δlogit\| 0.60, 8 near-ties; experts in device or host memory: same logits |

Batched prefill, ~2.2k-token prompt (README text), RTX 3050 Laptop:

| Model | token by token | batched | |
| :--- | ---: | ---: | ---: |
| Qwen3-0.6B (BF16 / `--hz`) | `134 / 131 tok/s` | `856 / 785 tok/s` | x6.4 / x6.0 |
| Qwen3.5-0.8B | `137 tok/s` | `1227 tok/s` | x9.0 |
| Gemma 4 E2B `--hz` | `40 tok/s` | `349 tok/s` | x8.7 |
| Qwen4 MoE (6-layer test model) | `837 tok/s` | `4507 tok/s` | x5.4 |

On the Intel UHD (TGL): Qwen3-0.6B `10 → 28 tok/s` (534 tokens). The GEMM is plain FP32 FMA on shared-memory tiles (no cooperative matrices yet); at long prompts the attention, a decode kernel per token, takes a growing share.

The same models run correctly on an Intel UHD (TGL) iGPU (slowly: Gemma 4 E2B `0.2 tok/s`). On the same RTX 3050 the CUDA megakernel is faster (BF16 / `--hz`: Qwen3-0.6B `124 / 141`, Qwen3.5-0.8B `102 / 118`, Gemma 4 E2B `--hz` `40.8 tok/s`): a barrier after every dispatch idles the GPU between ops.

Not yet supported on Vulkan: Gemma 4 with `K % 256 != 0`, snapshots of Qwen4 (as on CUDA) and with `--kvz`. lavapipe (llvmpipe) is not usable: its subgroups are 8 or 16 wide (32 only with `LP_NATIVE_VECTOR_WIDTH=1024`, where llvmpipe crashes). Not yet run on AMD hardware.

```bash
cargo build --release -p amafloat-engine --no-default-features --features vulkan --bin amafloat-run --bin amafloat-serve
target/release/amafloat-run --model models/qwen3-0.6b --backend vulkan --hz --chat --prompt "Hi"
target/release/amafloat-serve --model models/qwen3.5-0.8B --backend vulkan --device 0 --hz --port 8080
target/release/vk-check --model models/qwen3-0.6b --chat --both          # vs the CPU reference
```

<a id="metal-engine"></a>

### Metal Engine (`amafloat-run --backend metal`)

> [!NOTE]
> Built and verified without a Mac: the generated MSL runs in a CPU emulator and the Metal host code compiles for `aarch64-apple-darwin`. Not yet run on Apple hardware, so no speed numbers yet.

The Vulkan engine on Apple silicon, with the same engine code (`vkfast.rs`, `vkq4.rs`, `vkprefill.rs`) over a backend-neutral device API (`amafloat-gpu` `device.rs`). The kernels are not a second copy: at build time `ops.comp` goes GLSL → SPIR-V (`glslc`) → MSL 3.0 (`spirv-cross`), so every op, mode and fix lands on both backends at once.

- **Same ops, same order**: buffer device addresses become Metal 3 `gpuAddress` pointers in the same op table; the x staging length (a specialization constant that sizes a threadgroup array) becomes a preprocessor macro, the input / output modes function constants. Every buffer is made resident per encoder, dispatches run concurrently with a buffer barrier after each one, as on Vulkan.
- **Unified memory**: all buffers are shared storage. Qwen4 MoE experts, `--kv-host` and the prefill scratch need no copies or staging; the device budget is the recommended working set.
- **Everything the Vulkan engine has**: Llama-like models, LFM3, Nanbeige, Phi-3 / Phi-4-mini, Qwen3.5, Gemma 4, Qwen4 MoE; BF16 and `--hz`, `--kvz`, batched prefill, snapshots, `amafloat-serve`.
- **Checks without a Mac** (`--features metal-emu`, Linux): `--backend metal` runs the generated MSL rewritten as C++ (`tools/metal-emu/ops2cpp.py`), each GPU thread a fiber, threadgroups in parallel. The emulator found a `spirv-cross` bug before any Mac did: a load through a buffer pointer was forwarded past a store to the same address (the LFM3 / Qwen4 conv ring read its new value); the build passes `--force-temporary` since.

| Model (Metal path in the CPU emulator) | vs reference (teacher-forced) | BF16 vs `--hz` | KVZ vs plain KV |
| :--- | :--- | :---: | :---: |
| Qwen3-0.6B | max \|Δlogit\| 0.28 (CPU reference), greedy tokens identical | bit-identical | bit-identical |
| Qwen3.5-0.8B | max \|Δlogit\| 0.47, greedy tokens identical | bit-identical | bit-identical |
| Gemma 4 E2B `--hz` | max \|Δlogit\| 0.63 vs the CUDA megakernel | | |
| Qwen4 MoE (6-layer test model) | max \|Δlogit\| 0.06 (Vulkan: 0.06) | bit-identical | |
| 2-layer synthetic Qwen3, LFM3, Nanbeige, Phi-3, Qwen4 MoE | `cargo test` suite as on Vulkan: KVZ, `--kv-host`, `--expert-cache`, prefill fallback, snapshots | ✅ | ✅ |

Building on the Mac needs `glslc` and `spirv-cross` (`brew install shaderc spirv-cross`, or `GLSLC` / `SPIRV_CROSS`). Threadgroup memory is 32 KB on Apple GPUs (48 KB on the RTX 3050): a GEMV stages its input as bf16, so `K` up to about 14k (`intermediate_size` of most models up to 8B) fits. `AMAF_MTL_CORES` overrides the GPU core count guessed from the device name, `AMAF_MTL_U64=1` selects the 64-bit stream builds.

```bash
cargo build --release -p amafloat-engine --no-default-features --features metal --bin amafloat-run --bin amafloat-serve --bin vk-check
target/release/amafloat-run --model models/qwen3-0.6b --hz --chat --prompt "Hi"    # metal is the default without CUDA
target/release/vk-check --model models/qwen3-0.6b --chat --both --both-kv              # vs the CPU reference
# on Linux, the Metal path in the CPU emulator (slow: seconds per token)
cargo build --release -p amafloat-engine --no-default-features --features vulkan,metal-emu --bin vk-check
target/release/vk-check --model models/qwen3-0.6b --backend metal --tokens 4 --ctx 256
AMAF_TEST_BACKEND=metal cargo test --release -p amafloat-engine --no-default-features --features metal-emu --test vulkan_synthetic
```

---

<a id="how-it-works"></a>

## ⚙️ How It Works

Each BF16 value consists of an **8-bit high byte** (sign + 7-bit exponent + top mantissa bit — highly skewed in trained neural networks) and an **8-bit low byte** (mantissa tail — near-uniform entropy).

```
BF16 weight [16 bits] ──┬──► High byte (sign + exp + m[6]) ──► Canonical Huffman (len ≤ 8, 256-entry LUT)
                        └──► Low byte  (mantissa[5:0]... ) ──► Stored raw (natural row-major order)
```

In `mistral.rs` (`AmaFloatLayer`), weights remain compressed in VRAM and dispatch cleanly by operation:

```
                   ┌── M == 1 (Decode) ─────► amafloat_hgemv (register Huffman decode + FMA + bias)
AmaFloatLayer ─────┼── M > 1  (Prefill) ────► amafloat_dequant_bf16 (temp BF16) ─► cuBLAS matmul ─► drop
                   └── Embedding lookup ────► amafloat_gather_rows (O(1) slice, warp-per-row decode)
```

<details>
<summary><strong>Technical deep-dive: GPU layout, register decoding &amp; hardware limits</strong></summary>

- **Layout (`crates/amafloat-core/src/hgemv.rs`)**, built at load time: canonical Huffman on the high byte (sign + exponent), codes `<= 8` bits so a 256-entry LUT in shared memory decodes one code per lookup; the low byte stays raw. Rows are grouped in `R = 4`, groups in `slices`; each lane keeps 4 independent bit streams (one per row), stored as word columns for coalesced loads.
- **Decode loop**: Each lane runs 4 independent bit streams interleaved, with a 64-bit left-aligned buffer refilled one word ahead; FMAs follow `dot8`'s evaluation order, producing bit-exact results.
- **Megakernel scheduling**: Slices come from the megakernel's atomic work queue; the first slice per warp is warmed into L2 before the barrier.
- **Random row access (embeddings)**: Supported via bit offsets of every 4th group (~3.8 MB) in the megakernel, or O(1) direct slice seek + warp-per-row decode in `mistral.rs` (`amafloat_gather_rows`) with zero extra VRAM.
- **Register / power characteristics**: `128` registers, `2` blocks/SM, `0` spills (`3` blocks/SM at `80` registers measured slower on every op). On the 40 W power-capped RTX 3050 Laptop, the decoder is ALU-bound (`~1360 MHz` vs `~1560 MHz` for BF16, `~15–17` instructions per weight vs `~8` theoretical floor).
- **Batched prefill**: every prompt token gets its own copy of the op table (own activations, token, position). A GEMV of a chunk becomes `pf_stage` (the same input stage, as bf16 rows) → cuBLAS GEMM (`--hz`: the matrix is first decoded to a BF16 scratch by `pf_dequant`) → `pf_finish`; DeltaNet runs `pf_delta` (state slice in registers across the chunk), attention `pf_attn_kq`, then on sm_80+ a FlashAttention-2-style kernel on tensor cores (`fattn.cu`: bf16 `mma.sync`, f32 online softmax, K / V tiles via `cp.async`; `AMAF_PF_FA=0` disables it), else and for Gemma 4 (head_dim 512, shared KV) `pf_attn_q` on CUDA cores, LFM3's conv `pf_conv`, the rest (Gemma 4 per-layer inputs) token by token in `mega_step`. Qwen4 skips only `lm_head` for prompt tokens. Chunks of `AMAF_PREFILL_T` tokens (default 512, `--hz` 1024 so each matrix is decoded half as often; smaller when VRAM is short); `AMAF_PREFILL=0` feeds prompts token by token, `AMAF_PF_PROF=1` times each phase. The prompt's last token goes through the normal decode step, so its logits come from the decode path; the cache it attends to differs from token-by-token prefill only by GEMM summation order (perplexity within 1 %).
- **Microbenchmarking**: `gemv-bench hg` isolates the Huffman decoder vs plain BF16 per matrix (`x1.17–1.34` on RTX 3050); `--profile` with a `-DHZ_TRACE` build (`AMAF_MEGA_PTX`, `AMAF_TRACE=file`) gives per-block timelines.

</details>

---

<a id="cli-usage"></a>

## Terminal commands

```bash
amafloat doctor                           # Check the installation and GPU
amafloat models                           # Optional shortcuts
amafloat pull owner/model                 # Download without starting inference
amafloat list                             # Show cached models
amafloat run ./models/my-model            # Use local files directly
amafloat serve owner/model                # Local API on 127.0.0.1:8080
amafloat benchmark owner/model            # Time compressed GPU generation
```

Use a model supported by the [engine](crates/amafloat-engine/src/lib.rs) with `config.json`, `tokenizer.json` and full BF16 or AmaFloat weights in the repository root. Chat uses the model's template or a built-in ChatML / Llama 3 template. GGUF, quantized checkpoints and adapter-only repositories are unsupported. For gated models, obtain access and set `HF_TOKEN`.

The first download pins a Hub revision under `~/.amafloat/models` (override with `AMAFLOAT_MODELS`). Retry the same command to resume. Subsequent runs use the cache offline. Leave space for the compressed weights plus one uncompressed shard during conversion. Context selection uses an estimated memory budget. Override with `--ctx 2048` or select an available backend with `--backend vulkan`, `cuda` or `metal`.

To build the CLI bundle locally with Rust and `glslc`:

```bash
cargo build --release --locked -p amafloat-cli -p amafloat-engine --no-default-features --features amafloat-engine/vulkan --bin amafloat --bin amafloat-run --bin amafloat-serve
target/release/amafloat doctor
```

<a id="quick-start"></a>

## 🚀 Quick Start

### 1. Standalone Codec & Megakernel (`AmaFloat`)

Requires Rust and the CUDA toolkit (`nvcc` and toolkit libraries are auto-detected from `CUDA_ROOT`, `CUDA_PATH`, `CUDA_HOME`, `PATH`, or standard paths; see [`.cargo/config.toml`](.cargo/config.toml) for `CUDA_COMPUTE_CAP`). The engine's own kernels do not depend on `CUDA_COMPUTE_CAP` (it only selects candle's kernels): they are built as PTX for the oldest architecture the toolkit supports, or for `AMAF_PTX_ARCH=<cap>`. The NVIDIA driver must be at least as new as the toolkit (`nvidia-smi` shows the CUDA version it supports).

On Windows with CUDA 13+, `scripts/benchmark.py` sets up MSVC and CUDA automatically; when running `cargo build` directly, use a Visual Studio x64 Native Tools prompt (`vcvars64.bat`) with `NVCC_APPEND_FLAGS="-Xcompiler /Zc:preprocessor"` (needed by `candle-kernels`), and add `<CUDA>\bin\x64` to `PATH` if running the compiled `.exe` outside `cargo run`.

```bash
cargo build --release

# Inspect entropy, compress & verify bit-exact roundtrip
cargo run --release --bin amafloat -- analyze models/qwen3.5-0.8B
cargo run --release --bin amafloat -- compress model.safetensors model.amaf   # or dir -> dir; --force to overwrite
cargo run --release --bin amafloat -- verify model.safetensors model.amaf
cargo run --release --bin amafloat -- check model.amaf      # CRC-32 of every tensor, no original needed
cargo run --release --bin amafloat -- info model.amaf       # format, sizes, ratio per dtype (--tensors: per tensor)
cargo run --release --bin amafloat -- decompress model.amaf model.safetensors

# Run the persistent megakernel (compressed weights in VRAM)
cargo run --release --bin amafloat-run -- --model models/qwen3.5-0.8B --hz --chat --prompt "Hi"

# Llama-like models (Llama, Mistral, Qwen2/2.5, Qwen3): same flags, KV cache length via --ctx
cargo run --release --bin amafloat-run -- --model models/qwen3-0.6b --hz --ctx 8192 --chat --prompt "Hi"
# + lossless compressed KV cache
cargo run --release --bin amafloat-run -- --model models/qwen3-0.6b --hz --kvz --ctx 8192 --chat --prompt "Hi"

# candle reference and perplexity
cargo run --release --bin amafloat-run -- --model models/qwen3-0.6b --engine candle --ppl wikitext2_test.txt --ppl-tokens 1024
```

### 2. Running Any Model in `mistral.rs` (`--isq amaf`)

In the `mistral.rs-amafloat` integration workspace (build with `--features cuda`, without `flash-attn`):

```bash
cargo build --release -p mistralrs-cli --bin mistralrs --features cuda

# Interactive / one-shot inference in lossless BF16 (~33% less weight VRAM)
./target/release/mistralrs run --dtype bf16 --isq amaf -m models/qwen3.5-0.8B

# Benchmark TTFT and decode throughput
./target/release/mistralrs bench --dtype bf16 --isq amaf -m models/qwen3.5-0.8B --prompt-len 64,256 --gen-len 128

# Force all 24 layers of a 1.7B model onto a 4 GB GPU
./target/release/mistralrs bench --dtype bf16 --isq amaf -n 0:24 --max-model-len 512 --kv-cache 16MiB -m models/lfm3-1.7b

# Run on CPU (requires `--dtype bf16`, saves ~46% steady-state RAM)
./target/release/mistralrs run --cpu --dtype bf16 --isq amaf -m models/qwen3.5-0.8B
```

### 3. OpenAI-Compatible Server (`amafloat-serve`), e.g. for Unsloth Studio

`amafloat-serve` runs the megakernel behind three APIs at once: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), Ollama (`/api/chat`, `/api/generate`, `/api/tags`, ...) and Anthropic (`/v1/messages`), with streaming, plus `/health`, `/metrics`, `/tokenize`, `/detokenize` and `/apply-template`. It takes the same model flags as `amafloat-run` (`--hz`, `--ctx`, `--weights`, and for Qwen4 `--expert-vram` / `--expert-cache` / `--kv-host`).

```bash
cargo run --release --bin amafloat-serve -- --model models/qwen3.5-0.8B --weights qwen.amaf --hz --port 8080

# Qwen4-35B-A3B: experts that do not fit in VRAM stay in host RAM
# hf download AmaLS367/Qwen4-35B-A3B-AmaFloat --local-dir models/Qwen4-35B-A3B-AmaFloat
cargo run --release --bin amafloat-serve -- --model models/Qwen4-35B-A3B-AmaFloat --weights models/Qwen4-35B-A3B-AmaFloat --hz --ctx 32768 --port 8080
```

Step-by-step guide (build, models, all options, Unsloth Studio, Open WebUI, Python, remote access, troubleshooting): **[docs/serving.md](docs/serving.md)**.

Point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`, for example Unsloth Studio (Settings → Connections) or Open WebUI. Prompts use the model's own chat template (`chat_template.jinja` or `tokenizer_config.json`, rendered as in `transformers`). Template variables such as `enable_thinking` can be set with `--chat-template-kwargs '{"enable_thinking": true}'` or per request with `chat_template_kwargs`. Reasoning between `<think>` and `</think>` is returned in `reasoning_content`; pass `--reasoning-format none` to keep it in `content`. Sampling defaults come from `generation_config.json`. Requests support `temperature`, `top_p`, `top_k`, `min_p`, the repetition, presence and frequency penalties, `seed`, `stop`, `max_tokens`, `n`, `logprobs` / `top_logprobs`, `logit_bias`, and structured output (`response_format` JSON / JSON schema, Lark grammars) through [llguidance](https://github.com/guidance-ai/llguidance).

Requests run one at a time. Only the part of a prompt the model has not processed yet is prefilled: the server reuses the longest shared prefix, and keeps up to 8 earlier conversations in host RAM (`--cache-slots`, `--cache-ram`), so switching between chats, regenerating an answer or the next turn of a Qwen3.5 chat skip the prefill ([details](docs/serving.md#conversation-cache)). Tool calls work with Qwen2.5/3/3.5/4 and Gemma 4, and `tool_choice: "required"` is enforced with a grammar ([docs/serving.md](docs/serving.md#tool-calls)); images are not supported yet. `--api-key` makes the server require `Authorization: Bearer <key>`; `--rate-limit`, `--max-queue`, `--cors-origin` and a TOML `--config` file are there for shared deployments, and `Ctrl-C` / `SIGTERM` let the requests in flight finish ([options](docs/serving.md#options)). `--engine mock` runs the whole server without a GPU or weights, with scripted answers, for testing clients ([details](docs/serving.md#mock-engine)).

---

<a id="architecture"></a>

## 🏗️ Architecture & Repository Layout

| Component | Role |
| :--- | :--- |
| [`crates/amafloat-core`](crates/amafloat-core) | Pure-Rust Huffman codec, `.amaf` container, safetensors reader, entropy stats, GPU layout (`hgemv.rs`), and rayon CPU GEMV / dequant / row gather (`cpu.rs`) |
| [`crates/amafloat-cli`](crates/amafloat-cli) | CLI tools: `amafloat analyze \| compress \| decompress \| verify \| check \| info` |
| [`crates/amafloat-engine`](crates/amafloat-engine) | candle references for Qwen3.5 (Gated DeltaNet + gated attention, `qwen35.rs`) and Llama-like models (`llama.rs`), cooperative megakernel (`fast.rs` + `mega.cu`), standalone `hgemv.cu`, CUDA-graph `decode.cu`, `amafloat-run`, the OpenAI-compatible `amafloat-serve`, and `gemv-bench` |
| [`crates/amafloat-gpu`](crates/amafloat-gpu) | Vulkan (`shaders/amafloat.comp`, `vulkan.rs`) and Metal (`shaders/amafloat.metal`, `metal.rs`) kernels: Huffman GEMV (BF16 / 8-bit), dequant, row gather; the decode engine's ops (`shaders/ops.comp`, SPIR-V and generated MSL) behind one device API (`device.rs`); CPU replica (`reference.rs`), `gpu-bench`, MSL CPU emulators (`tools/metal-emu`, `emu.rs`) |
| [`crates/amafloat-torch`](crates/amafloat-torch) | Python package `amafloat` (PyTorch / `diffusers`): Huffman-coded BF16 weights of any `Linear` / `Conv` in VRAM, decoded per group of layers into a shared scratch buffer (`kernels/flat.cu`) with side-stream prefetch, bit-identical outputs; `save` / `load`; `set_budget` keeps layers decoded as BF16 within a VRAM budget (BF16 speed when the model fits); ComfyUI nodes in [`comfyui/`](comfyui). Benchmarks: [docs/diffusion.md](docs/diffusion.md) |
| `mistralrs-quant` integration | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), CUDA kernels (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), CPU path via `amafloat_core::cpu`, and safe `UnquantLinear` fallback |

---

<a id="roadmap"></a>

## 🗺️ Roadmap

- [x] Codec: `.safetensors` ↔ `.amaf`, CPU reference (`amafloat-core`)
- [x] Qwen3.5 inference baseline in Rust (`candle`)
- [x] Megakernel for Llama-like models (Llama, Mistral, Qwen2/2.5, Qwen3), BF16 and `--hz`
- [x] Megakernel: native K % 256 ≠ 0 in `HgemvLayout` (no zero padding)
- [x] Megakernel: LFM3
- [x] Megakernel: Gemma 4
- [x] Fast BF16 baseline: hand-written CUDA, persistent megakernel (`~90%` of roofline)
- [x] Compressed weights in VRAM, decoded inside the matvec kernel (`--hz`)
- [x] `mistral.rs` integration: `QuantMethod` / `IsqType::AmaFloat` (`--isq amaf`) across architectures
- [x] CPU backend (`mistral.rs --cpu --dtype bf16 --isq amaf`)
- [x] Vulkan kernels (`amafloat-gpu`): GEMV / dequant / gather, bit-exact, x1.09–1.36 vs BF16 on RTX 3050
- [x] Metal kernels (`amafloat-gpu`, MSL): verified in CPU emulation
- [x] OpenAI-compatible server (`amafloat-serve`): chat template, streaming, sampling, prefix reuse
- [x] Batched prefill: per-token op tables, GEMM (cuBLAS) over a chunk, multi-token DeltaNet and flash attention kernels
- [x] Lossless compressed KV cache (`--kvz`): Llama-like models, LFM3, Qwen3.5, Gemma 4, Qwen4
- [x] `amafloat-serve`: tool calls, structured output, logprobs, `n`, Ollama and Anthropic APIs, conversation cache
- [x] CI without a GPU: clippy, tests, the server against the official SDKs (mock engine), CUDA kernels compiled in a container
- [ ] `amafloat-serve`: concurrent requests
- [x] Metal `amafloat-run` / `amafloat-serve` (`--backend metal`): the Vulkan engine's kernels as generated MSL, verified in CPU emulation
- [ ] Metal: run and tune on Apple Silicon
- [x] Vulkan `amafloat-run` / `amafloat-serve` (`--backend vulkan`): Llama-like, Qwen3.5, Gemma 4, Qwen4 MoE
- [x] Vulkan: batched prefill (x5–9), `--kvz`, snapshots, LFM3 / Nanbeige, Qwen4 `--kv-host` / `--expert-cache`
- [ ] Vulkan: cooperative-matrix GEMM and a prefill attention kernel; run and tune on AMD (Strix Halo)
- [ ] Vulkan / Metal backends in `mistral.rs`
- [ ] FP16 (`F16`) weight support: lossless entropy coding for FP16-native models (~15–17% reduction over raw storage)
- [x] Arbitrary bit-width support (1..=64 bits, 8-bit FP8/INT8, 12-bit, 16-bit, 32-bit, 64-bit) with dynamic `LB=8/12` CPU/CUDA GEMV — see [docs/varbit-and-8bit.md](docs/varbit-and-8bit.md)
- [x] Diffusion models in PyTorch / `diffusers` (`amafloat-torch`): bit-identical images, −31 % transformer VRAM on SANA 600M ([docs/diffusion.md](docs/diffusion.md))
- [x] Diffusion: VRAM-budget hybrid (`set_budget`): BF16 speed when VRAM allows, linear memory/speed trade-off below that
- [x] Diffusion: ComfyUI nodes (compress / save / load), bit-identical Wan2.1 1.3B, −896 MiB VRAM peak on a 4 GB GPU
- [ ] Diffusion: FLUX / Wan 14B / SD3.5 benchmarks; fully compressed decode overhead (+0.7–12 % per step on RTX 3050, depending on resolution)
- [ ] Compressed N-gram tables: lossless BF16 compression with fast O(1) entry lookup to reduce SSD/RAM footprint of large N-gram tables
- [ ] UQFF serialization (`serialize_uqff` / `deserialize_uqff`) for instant load without startup encoding
- [ ] Fused QKV / Gate+Up group kernels (`group_member`) in `mistral.rs`
- [ ] Fewer instructions per decoded weight (decoder is ALU/power-bound)
- [ ] Cross-weight correlation modeling beyond per-weight entropy

---

<a id="contributing"></a>

## 🤝 Contributing

Bug reports, benchmarks on your hardware and new architectures are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
`scripts/check.sh` runs what CI runs, without a GPU. What changed and when: [CHANGELOG.md](CHANGELOG.md).

---

<a id="prior-art"></a>

## 📚 Prior Art & License

| Project | Relation |
| :--- | :--- |
| **DFloat11** | Entropy-coded lossless weight compression for LLMs |
| **[NWC](https://github.com/parda21/NWC)** | Neural weight compression |
| **[nf12](https://github.com/dphnAI/nf12)** | Lossless/near-lossless floating-point weight compression |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Fast GPU decompression for LLM serving |
| **[q12h](https://github.com/wcarsond/q12h)** | Fixed-stride lossless bf16 for weights and FlashAttention KV cache (Q12KV); inspired AmaFloat's lossless KV-cache compression |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | High-performance Rust LLM inference engine hosting the `--isq amaf` integration |

Licensed under [Apache-2.0](LICENSE).
