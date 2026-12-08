<p align="center">
  <img src="docs/readme/amafloat-avatar.webp" width="260" height="260" alt="AmaFloat project emblem">
</p>

<h1 align="center">AmaFloat</h1>

<p align="center"><strong>Lossless BF16 weight compression for LLMs — bit-exact weights, less VRAM, faster decode</strong></p>

<p align="center">
  <a href="https://github.com/AmaLS367/AmaFloat"><img src="https://img.shields.io/badge/Rust-2024%20Edition-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/CUDA-sm__86%2B-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_86+"></a>
  <a href="#cpu-benchmarks"><img src="https://img.shields.io/badge/CPU-x86__64%2FARM64-0EA5E9?style=flat-square" alt="CPU"></a>
  <a href="#mistralrs"><img src="https://img.shields.io/badge/mistral.rs---isq%20amaf-38BDF8?style=flat-square" alt="mistral.rs ISQ amaf"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Precision-Lossless%20BF16-4F46E5?style=flat-square" alt="Lossless BF16"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#mistralrs">mistral.rs Integration</a> ·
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
- 🚀 **Faster decode on memory-bound GPUs.** Beats the BF16 memory roofline by **+17%** in the standalone persistent megakernel, speeds up `mistral.rs` decode by **+6.8%** on Qwen3.5-0.8B, and achieves **×16.7** faster decode on LFM3-1.7B by keeping all 24 layers inside 4 GB VRAM without CPU offload.
- 🧩 **Drop-in `mistral.rs` ISQ codec (`--isq amaf`).** Integrated as `QuantMethod` / `IsqType::AmaFloat` so every `mistral.rs` architecture (Qwen, LFM3, Llama, Gemma, etc.) works out of the box with CUDA Graphs, PagedAttention, `M == 1` compressed GEMV, `M > 1` temporary BF16 prefill, and O(1) embedding row gather.
- 🦀 **Zero-dependency core codec.** `amafloat-core` is pure Rust (no CUDA or candle dependencies) with an independent 4096-weight block container (`.amaf`) and warp-level GPU layout (`hgemv.rs`).

### Backend Support

| Backend | Status | Notes |
| :--- | :--- | :--- |
| **CUDA** (`sm_86+`) | ✅ Supported | Standalone megakernel & `mistral.rs --isq amaf` |
| **CPU** | ✅ Supported | `mistral.rs --cpu --dtype bf16 --isq amaf` (memory savings over the shared `HgemvLayout`) |
| **Metal** | Planned | Apple Silicon (`simdgroup` port) |
| **Vulkan** | Planned | Cross-vendor GPU compute |

---

<a id="benchmarks"></a>

## 📊 Benchmarks

All GPU measurements were taken on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB, sm_86, ~172 GB/s measured peak, 40 W power cap)**.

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
  <img src="docs/readme/megakernel.webp" width="960" alt="Standalone megakernel decode: Huffman-coded weights reach ~120 tok/s, above the BF16 memory roofline">
</p>

Qwen3.5-0.8B decode, batch 1, BF16, RTX 3050 Laptop 4 GB (~172 GB/s measured peak):

| Engine | tok/s | ms/token | Of BF16 Memory Roofline |
| :--- | :--- | :--- | :--- |
| candle reference | `58.6` | `17.1` | 51 % |
| per-op CUDA kernels + CUDA graph | `94` | `10.6` | 82 % |
| persistent megakernel (`amafloat-run` default) | `~102.5` | `~9.75` | 90 % |
| **megakernel, Huffman-coded weights in VRAM (`--hz`)** | **`~120`** | **`~8.3`** | **Above the BF16 roofline** |

- **Roofline**: 1.505 GB of weights read per token / 172 GB/s = 8.75 ms; DeltaNet states add ~36 MB of `f32` reads and writes per token (8.96 ms, of which the megakernel reaches 92%).
- **WikiText-2 perplexity (2048 tokens)**: `9.52` megakernel, `9.52` `--hz`, `9.52` per-op, `9.48` candle.
- **Bit-exactness & VRAM (`--hz`)**: Logits and 400-token greedy text are bit-identical to BF16; VRAM `1638 -> 1222 MiB` (matrices `1434 -> 1006 MiB`), **+17% decode speed** (interleaved A/B, 3 × 400 tokens: `102.7 vs 120.3 tok/s`).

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
- **Microbenchmarking**: `gemv-bench hg` isolates the Huffman decoder vs plain BF16 per matrix (`x1.17–1.34` on RTX 3050); `--profile` with a `-DHZ_TRACE` build (`AMAF_MEGA_PTX`, `AMAF_TRACE=file`) gives per-block timelines.

</details>

---

<a id="quick-start"></a>

## 🚀 Quick Start

### 1. Standalone Codec & Megakernel (`AmaFloat`)

Requires Rust and the CUDA toolkit (see [`.cargo/config.toml`](.cargo/config.toml) for `/opt/cuda` and `sm_86` settings).

```bash
cargo build --release

# Inspect entropy, compress & verify bit-exact roundtrip
cargo run --release --bin amafloat -- analyze models/qwen3.5-0.8B
cargo run --release --bin amafloat -- compress model.safetensors model.amaf
cargo run --release --bin amafloat -- verify model.safetensors model.amaf

# Run the persistent megakernel (compressed weights in VRAM)
cargo run --release --bin amafloat-run -- --model models/qwen3.5-0.8B --hz --chat --prompt "Hi"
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

---

<a id="architecture"></a>

## 🏗️ Architecture & Repository Layout

| Component | Role |
| :--- | :--- |
| [`crates/amafloat-core`](crates/amafloat-core) | Pure-Rust Huffman codec, `.amaf` container, safetensors reader, entropy stats, GPU layout (`hgemv.rs`), and rayon CPU GEMV / dequant / row gather (`cpu.rs`) |
| [`crates/amafloat-cli`](crates/amafloat-cli) | CLI tools: `amafloat analyze \| compress \| decompress \| verify` |
| [`crates/amafloat-engine`](crates/amafloat-engine) | Qwen3.5 (Gated DeltaNet + gated attention) reference (`qwen35.rs`), cooperative megakernel (`fast.rs` + `mega.cu`), standalone `hgemv.cu`, CUDA-graph `decode.cu`, `amafloat-run`, and `gemv-bench` |
| `mistralrs-quant` integration | `AmaFloatLayer` (`QuantMethod`), `IsqType::AmaFloat` (`--isq amaf`), CUDA kernels (`amafloat_hgemv`, `amafloat_dequant_bf16`, `amafloat_gather_rows`), CPU path via `amafloat_core::cpu`, and safe `UnquantLinear` fallback |

---

<a id="roadmap"></a>

## 🗺️ Roadmap

- [x] Codec: `.safetensors` ↔ `.amaf`, CPU reference (`amafloat-core`)
- [x] Qwen3.5 inference baseline in Rust (`candle`)
- [x] Fast BF16 baseline: hand-written CUDA, persistent megakernel (`~90%` of roofline)
- [x] Compressed weights in VRAM, decoded inside the matvec kernel (`--hz`)
- [x] `mistral.rs` integration: `QuantMethod` / `IsqType::AmaFloat` (`--isq amaf`) across architectures
- [x] CPU backend (`mistral.rs --cpu --dtype bf16 --isq amaf`)
- [ ] Metal backend (Apple Silicon / `simdgroup` port)
- [ ] Vulkan backend (cross-vendor GPU compute for AMD, Intel, and other non-NVIDIA systems)
- [ ] FP16 (`F16`) weight support: lossless entropy coding for FP16-native models (~15–17% reduction over raw storage)
- [x] Arbitrary bit-width support (1..=64 bits, 8-bit FP8/INT8, 12-bit, 16-bit, 32-bit, 64-bit) with dynamic `LB=8/12` CPU/CUDA GEMV — see [docs/varbit-and-8bit.md](docs/varbit-and-8bit.md)
- [ ] Diffusion model support (DiT / UNet): shape-agnostic GPU block decompression into a reusable scratch buffer with PyTorch / `diffusers` / ComfyUI bindings
- [ ] Compressed N-gram tables: lossless BF16 compression with fast O(1) entry lookup to reduce SSD/RAM footprint of large N-gram tables
- [ ] UQFF serialization (`serialize_uqff` / `deserialize_uqff`) for instant load without startup encoding
- [ ] Fused QKV / Gate+Up group kernels (`group_member`) in `mistral.rs`
- [ ] Fewer instructions per decoded weight (decoder is ALU/power-bound)
- [ ] Cross-weight correlation modeling beyond per-weight entropy

---

<a id="prior-art"></a>

## 📚 Prior Art & License

| Project | Relation |
| :--- | :--- |
| **DFloat11** | Entropy-coded lossless weight compression for LLMs |
| **[NWC](https://github.com/parda21/NWC)** | Neural weight compression |
| **[nf12](https://github.com/dphnAI/nf12)** | Lossless/near-lossless floating-point weight compression |
| **[ZipServ](https://github.com/HPMLL/ZipServ_ASPLOS26)** | Fast GPU decompression for LLM serving |
| **[mistral.rs](https://github.com/EricLBuehler/mistral.rs)** | High-performance Rust LLM inference engine hosting the `--isq amaf` integration |

Licensed under [Apache-2.0](LICENSE).
