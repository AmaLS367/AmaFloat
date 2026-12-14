# 🌍 Community benchmarks

Community measurements and maintainer reference runs. Each independent result comes from
[`scripts/benchmark.py`](../scripts/benchmark.py) and a
[benchmark issue](https://github.com/AmaLS367/AmaFloat/issues/new?template=benchmark.yml) with the full
JSON attached, so anyone can check where a number came from. The curated per-model results are in
[model-benchmarks.md](model-benchmarks.md).

**Part 1 · How it works:** [Run it](#run-it) · [Options](#options) · [What is measured](#what-is-measured) · [Reading the results](#reading-the-results) · [How results are added](#how-results-are-added)

**Part 2 · Results:** [Overview](#results) · [Submissions](#submissions)

> [!TIP]
> **Add your machine:** run one command, open the link it prints, submit. Any NVIDIA GPU from Turing up
> (`sm_75+`), or no GPU at all: the CPU suites run on any x86-64 or ARM64 machine.

---

# 📖 Part 1 · How it works

<a id="run-it"></a>

## 🏃 Run it

Requirements: Python 3.8+ (standard library only), Rust (stable, `rustup update stable`), git.
For the GPU suite also the CUDA toolkit (driver at least as new as the toolkit; see the
[Quick Start](../README.md#quick-start)).

```bash
git clone https://github.com/AmaLS367/AmaFloat.git
cd AmaFloat
python3 scripts/benchmark.py
```

That downloads [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (1.75 GB) into `models/`, builds
the binaries, runs every suite the machine supports (5–10 min on a laptop, most of it the build) and prints:

- a summary block and a link that opens the issue form already filled in;
- `bench-results/<model>-<device>-<time>.json`: everything measured, plus CPU / GPU / OS / driver /
  commit. No host names, user names or paths.

<a id="options"></a>

## 🎛️ Options

| Option | What it does |
| :--- | :--- |
| `--model DIR` | Use a local model directory or comma-separated directories (`config.json`, `tokenizer.json`, `*.safetensors`). |
| `--hf REPO` | Download another Hugging Face model or comma-separated repos (`HF_TOKEN` for gated repos, `HF_ENDPOINT` for a mirror). |
| `--group NAME` | Run a model group: `auto` (picks a tier for your GPU VRAM & RAM), `quick`, `4gb`, `8gb`, `12gb`, `16gb`, `all-fit`, or comma-separated catalog keys/repos. |
| `--list-groups` | Print detected hardware, auto-selected group, tuned parameters, and catalog models without running. |
| `--dry-run` | Print the planned models and parameters without downloading, building, or running. |
| `--suite codec,cpu,gpu,vulkan` | Run only these suites (default: `codec` + `cpu`, plus `gpu` when `nvidia-smi` sees a GPU, else `vulkan` when a Vulkan driver is present). |
| `--vk-device N` | Vulkan: device index (as `gpu-bench list`; default: first discrete GPU). |
| `--kvz` | GPU / Vulkan: pass `--kvz` (lossless compressed KV cache). |
| `--cool-to 55` | GPU: wait until the GPU cools to 55 °C before every run. Recommended on laptops. |
| `--ppl FILE --ppl-tokens 1024` | GPU: also compute perplexity of a text file (e.g. WikiText-2 test) with both variants. |
| `--tokens 400 --rounds 3` | GPU: tokens decoded per run, interleaved rounds per variant (auto-lowered to `128` × `2` on slow iGPUs when unset). |
| `--ctx N` | GPU: KV cache length (engine default 4096, auto-reduced to 2048 when VRAM headroom is tight). |
| `--threads N`, `--cpu-iters 10` | CPU: worker threads (default all), timed passes. |
| `--no-build` | Reuse the binaries already in `target/release`. |

Results are comparable only on the same model, so please run the default model first; other models are
welcome as extra runs. Supported architectures: Qwen3.5, Llama / Mistral / Qwen2 / Qwen2.5 / Qwen3, LFM3,
Gemma 4, Nanbeige 4.3 (GPU suite); the codec and CPU suites accept any BF16 `.safetensors` checkpoint.

<a id="what-is-measured"></a>

## 📏 What is measured

| Suite | Binary | Measurement |
| :--- | :--- | :--- |
| 🗜️ **codec** | `amafloat compress`, `amafloat verify` | `.safetensors` → `.amaf` size, compression speed, and a byte-for-byte check that the `.amaf` decodes back to the original file. |
| 🧮 **cpu** | `amafloat bench` | One GEMV with every linear weight of the model (the weight traffic of one decoded token), plain BF16 vs the AmaFloat layout used by `mistral.rs --cpu --isq amaf`. Median of 10 passes, the two variants interleaved; the AmaFloat layout is first decoded back and checked bit for bit. The BF16 baseline is a straightforward vectorized kernel (AVX2+FMA / NEON), so it runs near memory bandwidth. |
| 💻 **gpu** | `amafloat-run` | Batch-1 greedy decode with the CUDA megakernel: original `.safetensors` in BF16 vs the `.amaf` with `--hz` (weights stay Huffman-coded in VRAM). 400 tokens (`--ignore-eos`), 3 interleaved rounds, mean (min–max). VRAM as reported by `nvidia-smi` for the process. Last-position logits of the `--hz` run are compared with the BF16 run: `identical` means bit for bit. |

<a id="reading-the-results"></a>

## 🔎 Reading the results

- 💻 **GPU**: `--hz` reads ~33 % fewer bytes per token. It wins where decode is memory-bound and the GPU has
  ALU to spare for the Huffman decoder, or when BF16 overflows VRAM. On Qwen3-0.6B, decode throughput rose
  13.3 % on the [RTX 3050](model-benchmarks.md#rtx-3050), fell 8.3 % on the
  [RTX 5080](#3-nvidia-geforce-rtx-5080), and fell 34.8 % on the [RTX 2050](#2-nvidia-geforce-rtx-2050).
  On larger models on the RTX 5080 (16 GB), `--hz` sped up [Gemma 4 E4B](#5-nvidia-geforce-rtx-5080) by
  16.8 % (both fitting in VRAM) and [Qwen3.5-9B](#4-nvidia-geforce-rtx-5080) by 2238.8 % (3.0 → 71.1 tok/s,
  keeping weights inside 16 GB instead of spilling to system RAM).
- 🧮 **CPU**: the Huffman decoder is ALU-bound on CPUs, so the GEMV pass is slower than plain BF16; what
  AmaFloat buys on CPU is RAM (~31 % less for the weights). The pass time is the floor for one decoded
  token's matrix work, not end-to-end tok/s.
- 🗜️ **Codec**: the ratio depends only on the model (Qwen3-0.6B: 1503.3 → 1015.0 MB, 67.52 %); the speed
  depends on the CPU and the disk.
- ⏭️ **`skipped`**: the CPU suite only covers matrices with `K % 256 == 0` (as `--isq amaf`); models such as
  SmolLM2 or Qwen2.5 have hidden sizes that are not, and the summary says how many parameters were left out.

<a id="how-results-are-added"></a>

## 📜 How results are added

- One submission = one issue = one section under [Submissions](#submissions), plus one line in the
  [overview](#results). The section links the issue.
- Both are generated from the JSON attached to the issue, so the numbers are not edited by hand:

  ```bash
  python3 scripts/benchmark.py --section results.json --number 2 --issue 42 --by @user   # or --section - to paste the JSON
  ```

  It prints the overview row and the section; paste them at the end of each list.
- Runs from a modified checkout (`-dirty` commit) go in only when the change is explained in the issue.
- A result that disagrees with the others is not dropped: we ask for a rerun and add a note.
- Submissions marked *ref* were run by the maintainer on a machine that is not used for development.

---

<a id="results"></a>

# 📊 Part 2 · Results

Compare rows only within the same model: Δ is AmaFloat vs BF16 on that model and that machine.

| # | Hardware | Model | Suites | GPU decode Δ | CPU GEMV Δ | Codec compress / verify | Commit | Source |
| ---: | :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | [Intel Core i7-3770, no GPU](#1-intel-core-i7-3770) | Qwen3-0.6B | cpu, codec | — | −82 % | 1.11 / 2.15 GB/s | `878f45b` | *ref* |
| 2 | [NVIDIA GeForce RTX 2050 · Intel Core i7-12650H](#2-nvidia-geforce-rtx-2050) | Qwen3-0.6B | gpu, cpu, codec | −34.8 % | −84 % | 0.426 / 1.854 GB/s | `5114e0b010cf-dirty` | [#4](https://github.com/AmaLS367/AmaFloat/issues/4) |
| 3 | [NVIDIA GeForce RTX 5080 · AMD Ryzen 7 5700X3D 8-Core Processor](#3-nvidia-geforce-rtx-5080) | Qwen3-0.6B | gpu, cpu, codec | −8.3 % | −80.9 % | 1.052 / 1.82 GB/s | `b4ebbfd719ee-dirty` | [#12](https://github.com/AmaLS367/AmaFloat/issues/12) |
| 4 | [NVIDIA GeForce RTX 5080 · AMD Ryzen 7 5700X3D 8-Core Processor](#4-nvidia-geforce-rtx-5080) | Qwen3.5-9B | gpu, codec | +2238.8 % | — | 0.636 / 0.744 GB/s | `b4ebbfd719ee-dirty` | [#15](https://github.com/AmaLS367/AmaFloat/issues/15) |
| 5 | [NVIDIA GeForce RTX 5080 · AMD Ryzen 7 5700X3D 8-Core Processor](#5-nvidia-geforce-rtx-5080) | gemma-4-E4B-it | gpu, codec | +16.8 % | — | 0.644 / 1.0 GB/s | `77b2beaf2bb8` | [#16](https://github.com/AmaLS367/AmaFloat/issues/16) |

<a id="submissions"></a>


<a id="1-intel-core-i7-3770"></a>

## 1 · Intel Core i7-3770, no GPU

**Submitted by:** maintainer (*ref*, not a development machine) · **AmaFloat:** `878f45b` · **Model:** Qwen3-0.6B

| | |
| :--- | :--- |
| **CPU** | Intel Core i7-3770, 8 threads, no AVX2 |
| **RAM / OS** | 16 GB, Linux |
| **GPU** | none (GPU suite not run) |

### 🧮 CPU: GEMV pass

Qwen3-0.6B, 596 M params, weights 1137 → 785 MiB.

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 79.2 | 15.1 |
| AmaFloat | 448.7 | 1.8 |
| **Δ** | **−82 %** | |

### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.11 GB/s | 2.15 GB/s | yes |

<a id="2-nvidia-geforce-rtx-2050"></a>

## 2 · NVIDIA GeForce RTX 2050 · Intel Core i7-12650H

**Submitted by:** @wizardpro417-design in [#4](https://github.com/AmaLS367/AmaFloat/issues/4) · **Date:** 2026-12-10 · **AmaFloat:** `5114e0b010cf-dirty` · **Model:** Qwen3-0.6B

| | |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 2050, 4096 MiB, `sm_86`, driver 617.14, CUDA 13.4 |
| **CPU** | Intel Core i7-12650H, 16 threads |
| **RAM / OS** | 31.7 GiB, Windows 11 |

### 💻 GPU: decode, BF16 vs `--hz`

Decode was measured over 3 interleaved rounds of 400 tokens. Free VRAM and load time come from
a separate `amafloat-run.exe --ctx 4096` check that also confirmed bit-identical output.

| Variant | Decode, tok/s | Free VRAM | GEMV weights | Load time | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 43.9 (43.4–45.0) | 2301 MiB | 1136.8 MiB | 3.45 s | baseline |
| `.amaf` → `--hz` | 28.6 (28.0–29.7) | 2621 MiB | 802.3 MiB | 2.90 s | identical |
| **Δ** | **−34.8 %** | **+320 MiB** | **−334.5 MiB** | **−0.55 s** | |

The [submission notes](https://github.com/AmaLS367/AmaFloat/issues/4) explain the `-dirty` suffix.
For Windows compatibility, the contributor replaced Unix-only `read_exact_at` in `loader.rs` with
portable seek and read operations.

### 🧮 CPU: GEMV pass

Qwen3-0.6B, 596 M params, weights 1137 → 785 MiB, 16 threads, median of 10 passes.

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 24.246 | 49.16 |
| AmaFloat | 151.419 | 5.44 |
| **Δ** | **−84 %** | |

### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 0.426 GB/s | 1.854 GB/s | yes |

<a id="3-nvidia-geforce-rtx-5080"></a>

## 3 · NVIDIA GeForce RTX 5080 · AMD Ryzen 7 5700X3D 8-Core Processor

**Submitted by:** @watchowski in [#12](https://github.com/AmaLS367/AmaFloat/issues/12) · **Date:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Model:** Qwen3-0.6B

| | |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5080, 16303 MiB, `sm_120`, driver 621.47, CUDA 13.5, power limit 360.00 W |
| **CPU** | AMD Ryzen 7 5700X3D 8-Core Processor, 16 threads |
| **RAM / OS** | 31.9 GiB, Windows 11 |

### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 520.6 (507.5–527.3) | 7316 MiB (whole GPU) | 1136.8 MiB | 1.56 s | — |
| `.amaf` → `--hz` | 477.6 (466.6–483.4) | 7167 MiB (whole GPU) | 840.4 MiB | 2.24 s | identical |
| **Δ** | **−8.3 %** | **−149 MiB** | | | |

The `-dirty` suffix is the Windows `loader.rs` portability fix documented in [#13](https://github.com/AmaLS367/AmaFloat/issues/13) and merged in [#14](https://github.com/AmaLS367/AmaFloat/pull/14).

### 🧮 CPU: GEMV pass

Qwen3-0.6B, 596 M params, weights 1137 → 785 MiB, 16 threads, median of 10 passes.

| Variant | Pass, ms | GB/s |
| :--- | ---: | ---: |
| BF16 | 33.022 | 36.1 |
| AmaFloat | 172.915 | 4.76 |
| **Δ** | **−80.9 %** | |

### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 1503.3 → 1015.0 MB | 67.52 % | 1.052 GB/s | 1.82 GB/s | yes |

<a id="4-nvidia-geforce-rtx-5080"></a>

## 4 · NVIDIA GeForce RTX 5080 · AMD Ryzen 7 5700X3D 8-Core Processor

**Submitted by:** @watchowski in [#15](https://github.com/AmaLS367/AmaFloat/issues/15) · **Date:** 2026-12-12 · **AmaFloat:** `b4ebbfd719ee-dirty` · **Model:** Qwen3.5-9B

| | |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5080, 16303 MiB, `sm_120`, driver 621.47, CUDA 13.5, power limit 360.00 W |
| **CPU** | AMD Ryzen 7 5700X3D 8-Core Processor, 16 threads |
| **RAM / OS** | 31.9 GiB, Windows 11 |

### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 3.0 (2.7–3.3) | 16280 MiB (whole GPU) | 17076.0 MiB | 34.23 s | — |
| `.amaf` → `--hz` | 71.1 (70.9–71.2) | 14120 MiB (whole GPU) | 11750.0 MiB | 30.36 s | max \|diff\| 0.125, argmax same |
| **Δ** | **+2238.8 %** | **−2160 MiB** | | | |

Same `-dirty` `loader.rs` fix as [#12](https://github.com/AmaLS367/AmaFloat/issues/12) ([#13](https://github.com/AmaLS367/AmaFloat/issues/13) / [#14](https://github.com/AmaLS367/AmaFloat/pull/14)). The BF16 GEMV weights (`17076.0 MiB`) exceed the GPU's `16303 MiB` VRAM and spill into system RAM on Windows WDDM, whereas `--hz` (`11750.0 MiB`) stays inside VRAM.

### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 19306.3 → 12938.2 MB | 67.02 % | 0.636 GB/s | 0.744 GB/s | yes |

<a id="5-nvidia-geforce-rtx-5080"></a>

## 5 · NVIDIA GeForce RTX 5080 · AMD Ryzen 7 5700X3D 8-Core Processor

**Submitted by:** @watchowski in [#16](https://github.com/AmaLS367/AmaFloat/issues/16) · **Date:** 2026-12-12 · **AmaFloat:** `77b2beaf2bb8` · **Model:** gemma-4-E4B-it

| | |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5080, 16303 MiB, `sm_120`, driver 621.47, CUDA 13.5, power limit 360.00 W |
| **CPU** | AMD Ryzen 7 5700X3D 8-Core Processor, 16 threads |
| **RAM / OS** | 31.9 GiB, Windows 11 |

### 💻 GPU: decode, BF16 vs `--hz`

400 tokens × 3 interleaved rounds.

| Variant | Decode, tok/s | VRAM | GEMV weights | Load | Logits vs BF16 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| safetensors → BF16 | 83.7 (82.9–84.6) | 11765 MiB (whole GPU) | 8700.0 MiB | 17.36 s | — |
| `.amaf` → `--hz` | 97.8 (96.8–98.8) | 9623 MiB (whole GPU) | 6102.0 MiB | 20.18 s | identical |
| **Δ** | **+16.8 %** | **−2142 MiB** | | | |

`77b2beaf2bb8` is the PR [#14](https://github.com/AmaLS367/AmaFloat/pull/14) commit (merged into `master` as `4c0726c`). In the submitted JSON, `tok_s` aggregates 2 completed rounds (`runs: 2`).

### 🗜️ Codec

| `.safetensors` → `.amaf` | Ratio | Compress | Verify (decode) | Bit-identical |
| :--- | ---: | ---: | ---: | :--- |
| 15992.6 → 10732.2 MB | 67.11 % | 0.644 GB/s | 1.0 GB/s | yes |
