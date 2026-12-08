<a id="model-benchmarks"></a>

# 📊 Model benchmarks

**Smaller files. Lower VRAM use. Hardware-dependent decode speed.**

Benchmarks of the standalone `amafloat-run` megakernel, comparing original BF16 checkpoints with AmaFloat storage and inference.

> [!IMPORTANT]
> These are results for the tested models, hardware and settings below—not a universal speedup claim. File compression, GPU memory savings and decode speed are separate measurements.

<a id="at-a-glance"></a>

## ✨ At a glance

- **Disk:** `.amaf` files are about **33% smaller** than the original BF16 `.safetensors` checkpoints. Decoding was verified byte for byte.
- **RTX 3050 Laptop · 4 GB:** compressed inference saves **160–1024 MiB** of total VRAM on models with a working BF16 baseline. Decode speed changes range from **−0.4% to +19.5%**.
- **Gemma-4-E2B-it · 4 GB:** runs at **40.8 tok/s** with **3174 MiB** total VRAM; BF16 does not fit. Its **4.7 GB per-layer embedding table stays in host RAM** in both modes.
- **Tesla T4 · 16 GB:** the tested **7–9B models fit with AmaFloat**, while their BF16 runs do not. This is a capacity benefit: small-model comparisons on the T4 show `--hz` is about **10% slower** than BF16.

<a id="on-this-page"></a>

## 🧭 On this page

- [Choose a mode](#choose-a-mode)
- [RTX 3050 Laptop: memory and speed](#rtx-3050-laptop-memory-and-speed)
- [Tesla T4: fitting 7–9B models](#tesla-t4-fitting-79b-models)
- [File sizes](#file-sizes)
- [Quality and verification](#quality-and-verification)
- [Full measurements](#full-measurements)
- [Methodology](#methodology)
- [Reproduce](#reproduce)

<a id="choose-a-mode"></a>

## ⚙️ Choose a mode

| Mode | On disk | Weights in VRAM | Main benefit |
| :--- | :--- | :--- | :--- |
| Original BF16 | `.safetensors` | BF16 | Reference baseline |
| AmaFloat → BF16 | `.amaf` | Decoded BF16 | Smaller files; no VRAM reduction |
| AmaFloat `--hz` | `.amaf` | Huffman-coded; decoded inside GEMVs | Smaller files and lower VRAM use |

Use `--weights model.amaf` for AmaFloat → BF16. Add `--hz` for compressed inference.

<a id="rtx-3050-laptop-memory-and-speed"></a>

## 💻 RTX 3050 Laptop: memory and speed

![RTX 3050 Laptop: total VRAM and decode throughput, Original BF16 versus AmaFloat --hz](assets/rtx-3050-benchmarks.svg)

*Five models with measured BF16 baselines. Exact values are in the tables below; Gemma is reported separately because BF16 does not fit.*

<a id="how-much-vram-does-it-use"></a>

### 🧠 How much VRAM does it use?

Total VRAM includes weights, KV cache, activations and the CUDA context—not just compressed matrices. On the five models with a BF16 baseline, GEMV weight memory drops by about 24–31%.

| Model | BF16 · MiB | `--hz` · MiB | Saved · MiB |
| :--- | ---: | ---: | ---: |
| SmolLM2-360M | 934 | **774** | 160 |
| Qwen2.5-0.5B | 1062 | **806** | 256 |
| Qwen3-0.6B | 1670 | **1350** | 320 |
| Qwen3.5-0.8B | 1638 | **1222** | 416 |
| LFM3-1.7B | 3462 | **2438** | 1024 |
| Gemma-4-E2B-it | does not fit | **3174** | — |

**Gemma caveat:** the per-layer embedding table is in pinned host memory. This is not a fully GPU-resident model; see the detailed breakdown below.

<a id="how-fast-does-it-decode"></a>

### ⚡ How fast does it decode?

Mean decode throughput; all comparisons here are on the RTX 3050 Laptop. Ranges are available in the full measurements.

| Model | BF16 · tok/s | `--hz` · tok/s | Change |
| :--- | ---: | ---: | ---: |
| SmolLM2-360M | 193.9 | **193.2** | −0.4 % |
| Qwen2.5-0.5B | 152.9 | **163.2** | +6.7 % |
| Qwen3-0.6B | 124.1 | **140.6** | +13.3 % |
| Qwen3.5-0.8B | 102.0 | **117.7** | +15.4 % |
| LFM3-1.7B | 47.2 | **56.4** | +19.5 % |
| Gemma-4-E2B-it | — | **40.8** | — |

SmolLM2-360M is too small to benefit in these measurements: its short GEMVs leave fixed costs such as barriers, attention and norms dominating the step. On the larger tested models, reading fewer weight bytes outweighs the decoding work.

Loading `--hz` is about 0.4–1.3 s slower here because the matrices are re-encoded into the GEMV layout. Loading `.amaf` into BF16 is roughly comparable to loading the original file: CPU decoding at 1–3 GB/s costs about what reading fewer bytes saves.

<a id="tesla-t4-fitting-79b-models"></a>

## 🖥️ Tesla T4: fitting 7–9B models

**The benefit here is fitting the model, not a measured speedup over BF16.** None of the three BF16 runs below fits the tested T4 configuration.

| Model | BF16 | `--hz` · total MiB | `--hz` · tok/s |
| :--- | :--- | ---: | ---: |
| Qwen2.5-7B-Instruct | Does not fit | **10344** | **16.7** |
| Qwen3-8B | Does not fit | **11528** | **15.4** |
| Qwen3.5-9B | Does not fit | **12104** | **15.2** |

> [!NOTE]
> Qwen2.5-7B and Qwen3-8B were measured over three runs. **Qwen3.5-9B has one run**, so its speed result has no measured run-to-run range.

<a id="trade-off-small-models-on-t4"></a>

### ⚖️ Trade-off: small models on T4

| Model | BF16 · tok/s | `--hz` · tok/s |
| :--- | ---: | ---: |
| Qwen3-0.6B | 171 | 153 |
| Qwen3.5-0.8B | 144 | 132 |

On these T4 comparisons, `--hz` is about 10% slower. The T4 has little compute per byte of bandwidth, so Huffman decoding becomes the limit rather than reading memory. The RTX 3050 results above must not be generalized to the T4.

Load time on the T4 VM is **130–150 s**, including re-encoding on two CPU cores. Peak host RAM is **7–8 GB**: tensors are read from mapped `.safetensors` or decoded one at a time from `.amaf`, allowing models larger than host RAM to load.

<a id="file-sizes"></a>

## 📦 File sizes

The percentage is **space remaining**, not space saved: 67% of the original size means about 33% saved. MB/GB are disk units; GPU memory elsewhere is in MiB.

`amafloat compress` then `amafloat verify`. Every file decodes back to the original `.safetensors`, byte for byte.

| Model | `.safetensors` | `.amaf` | Ratio | `verify` decode |
| :--- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 723.7 MB | 486.9 MB | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 988.1 MB | 664.6 MB | 67.3 % | 0.76 s |
| Qwen3-0.6B | 1503.3 MB | 1015.0 MB | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 1746.9 MB | 1177.3 MB | 67.4 % | 0.81 s |
| LFM3-1.7B | 3457.6 MB | 2324.7 MB | 67.2 % | 1.70 s |
| Gemma-4-E2B-it | 10246.6 MB | 6869.1 MB | 67.0 % | 12.19 s |

The Gemma 4 file includes the vision and audio towers; the megakernel loads only the text decoder from it.

### Larger checkpoints tested on T4

| Model | `.safetensors` · GB | `.amaf` · GB | Space remaining |
| :--- | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 15.231 | 10.257 | 67.3% |
| Qwen3-8B | 16.382 | 11.088 | 67.7% |
| Qwen3.5-9B | 19.306 | 12.938 | 67.0% |

<a id="quality-and-verification"></a>

## 🔍 Quality and verification

**Lossless file storage and inference equivalence are different checks.** The evidence depends on which baseline fits.

### RTX 3050: five models with a BF16 baseline

For SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B and LFM3-1.7B:

- Decoded `.amaf` files match the original checkpoint byte for byte.
- The tested last-position logits match BF16 bit for bit in both AmaFloat modes.
- `--hz` perplexity matches BF16 on the evaluated WikiText-2 sample. The AmaFloat → BF16 PPL cells were not reported separately.

### Gemma: no same-GPU BF16 baseline

The megakernel was checked against an independent `f32` NumPy implementation of the `transformers` model: matching top-5 next tokens on test prompts, log-probabilities within BF16 rounding of the logits, and perplexity **93.6 vs 93.2 on the first 64 tokens**.

The full reported WikiText sample gives **69.94 PPL** for `--hz`. This is a different evaluation length from the 64-token check above. The original benchmark attributes the high raw-text WikiText perplexity to the instruction-tuned checkpoint rather than the kernel.

### T4: file equivalence and a separate kernel check

- Every `.amaf` shard was verified byte for byte after decoding.
- `--hz` loaded from `.amaf` gives the same logits as `--hz` loaded from the original `.safetensors`. **This compares two inputs to the compressed path, not compressed inference against a BF16 run.**
- Qwen3.5-9B uses grouped DeltaNet heads: 32 value heads on 16 key heads. The same kernel path was checked on **Qwen3.5-4B**, which fits in BF16 and has the same grouping, against `transformers` on T4: matching top-5 next tokens, logits within **0.16** (BF16 rounding at logit ≈18), and PPL **5.6205 vs 5.6339** over 1023 WikiText tokens.

<a id="full-measurements"></a>

## 📋 Full measurements

Expand a model for load time, weight memory, throughput ranges and quality metrics. All original measurements are retained below; **— means no value was reported**, not zero.

### RTX 3050 Laptop · per-model results

<details>
<summary><strong>SmolLM2-360M</strong> — all three modes</summary>

> **Original BF16**
>
> 🧠 Total VRAM: **934 MiB** · ⚡ Decode: **193.9 tok/s**
>
> Load: 0.64 s · GEMV weights: 690 MiB
>
> Decode range: 193.6–194.6 tok/s
>
> WikiText-2 PPL: 9.2723 · Logits vs BF16: —

> **AmaFloat → BF16**
>
> 🧠 Total VRAM: **934 MiB** · ⚡ Decode: **194.1 tok/s** (+0.1 % vs BF16)
>
> Load: 0.67 s · GEMV weights: 690 MiB
>
> Decode range: 193.7–194.8 tok/s
>
> WikiText-2 PPL: — · Logits vs BF16: identical

> **AmaFloat `--hz`**
>
> 🧠 Total VRAM: **774 MiB** · ⚡ Decode: **193.2 tok/s** (−0.4 % vs BF16)
>
> Load: 1.03 s · GEMV weights: 525 MiB
>
> Decode range: 187.3–196.2 tok/s
>
> WikiText-2 PPL: 9.2723 · Logits vs BF16: identical


</details>

<details>
<summary><strong>Qwen2.5-0.5B</strong> — all three modes</summary>

> **Original BF16**
>
> 🧠 Total VRAM: **1062 MiB** · ⚡ Decode: **152.9 tok/s**
>
> Load: 0.88 s · GEMV weights: 942 MiB
>
> Decode range: 152.9–152.9 tok/s
>
> WikiText-2 PPL: 8.2040 · Logits vs BF16: —

> **AmaFloat → BF16**
>
> 🧠 Total VRAM: **1062 MiB** · ⚡ Decode: **152.5 tok/s** (−0.3 % vs BF16)
>
> Load: 0.85 s · GEMV weights: 942 MiB
>
> Decode range: 152.4–152.6 tok/s
>
> WikiText-2 PPL: — · Logits vs BF16: identical

> **AmaFloat `--hz`**
>
> 🧠 Total VRAM: **806 MiB** · ⚡ Decode: **163.2 tok/s** (+6.7 % vs BF16)
>
> Load: 1.28 s · GEMV weights: 664 MiB
>
> Decode range: 161.5–164.5 tok/s
>
> WikiText-2 PPL: 8.2040 · Logits vs BF16: identical


</details>

<details>
<summary><strong>Qwen3-0.6B</strong> — all three modes</summary>

> **Original BF16**
>
> 🧠 Total VRAM: **1670 MiB** · ⚡ Decode: **124.1 tok/s**
>
> Load: 0.98 s · GEMV weights: 1137 MiB
>
> Decode range: 124.1–124.2 tok/s
>
> WikiText-2 PPL: 12.2372 · Logits vs BF16: —

> **AmaFloat → BF16**
>
> 🧠 Total VRAM: **1670 MiB** · ⚡ Decode: **123.8 tok/s** (−0.2 % vs BF16)
>
> Load: 1.08 s · GEMV weights: 1137 MiB
>
> Decode range: 123.5–124.3 tok/s
>
> WikiText-2 PPL: — · Logits vs BF16: identical

> **AmaFloat `--hz`**
>
> 🧠 Total VRAM: **1350 MiB** · ⚡ Decode: **140.6 tok/s** (+13.3 % vs BF16)
>
> Load: 1.60 s · GEMV weights: 802 MiB
>
> Decode range: 140.0–141.1 tok/s
>
> WikiText-2 PPL: 12.2372 · Logits vs BF16: identical


</details>

<details>
<summary><strong>Qwen3.5-0.8B</strong> — all three modes</summary>

> **Original BF16**
>
> 🧠 Total VRAM: **1638 MiB** · ⚡ Decode: **102.0 tok/s**
>
> Load: 1.30 s · GEMV weights: 1434 MiB
>
> Decode range: 102.0–102.1 tok/s
>
> WikiText-2 PPL: 10.7724 · Logits vs BF16: —

> **AmaFloat → BF16**
>
> 🧠 Total VRAM: **1638 MiB** · ⚡ Decode: **102.0 tok/s** (0.0 % vs BF16)
>
> Load: 1.38 s · GEMV weights: 1434 MiB
>
> Decode range: 101.9–102.0 tok/s
>
> WikiText-2 PPL: — · Logits vs BF16: identical

> **AmaFloat `--hz`**
>
> 🧠 Total VRAM: **1222 MiB** · ⚡ Decode: **117.7 tok/s** (+15.4 % vs BF16)
>
> Load: 1.94 s · GEMV weights: 1006 MiB
>
> Decode range: 117.3–118.2 tok/s
>
> WikiText-2 PPL: 10.7724 · Logits vs BF16: identical


</details>

<details>
<summary><strong>LFM3-1.7B</strong> — all three modes</summary>

> **Original BF16**
>
> 🧠 Total VRAM: **3462 MiB** · ⚡ Decode: **47.2 tok/s**
>
> Load: 4.38 s · GEMV weights: 3297 MiB
>
> Decode range: 47.2–47.2 tok/s
>
> WikiText-2 PPL: 9.6433 · Logits vs BF16: —

> **AmaFloat → BF16**
>
> 🧠 Total VRAM: **3462 MiB** · ⚡ Decode: **47.2 tok/s** (0.0 % vs BF16)
>
> Load: 3.95 s · GEMV weights: 3297 MiB
>
> Decode range: 47.2–47.2 tok/s
>
> WikiText-2 PPL: — · Logits vs BF16: identical

> **AmaFloat `--hz`**
>
> 🧠 Total VRAM: **2438 MiB** · ⚡ Decode: **56.4 tok/s** (+19.5 % vs BF16)
>
> Load: 5.23 s · GEMV weights: 2273 MiB
>
> Decode range: 56.2–56.6 tok/s
>
> WikiText-2 PPL: 9.6433 · Logits vs BF16: identical


</details>

<details>
<summary><strong>Gemma-4-E2B-it</strong> — compressed inference; BF16 does not fit</summary>

> **Original BF16 / AmaFloat → BF16**
>
> Does not fit in 4 GB. BF16 GEMV weights alone require **4384 MiB**.

> **AmaFloat `--hz`**
>
> 🧠 Total VRAM: **3174 MiB** · ⚡ Decode: **40.8 tok/s**
>
> Load: 10.95 s · GEMV weights: 2959 MiB
>
> Decode range: 40.6–41.1 tok/s
>
> WikiText-2 PPL: 69.94 · Logits vs BF16: see below

See [Quality and verification](#quality-and-verification) for the independent Gemma check; no same-GPU BF16 inference comparison was available.


</details>

“GEMV weights” counts matrices streamed per token (layers plus embedding / `lm_head`). Total VRAM adds KV cache (4096 tokens for Llama-like models), activations and the CUDA context. For Gemma's logits check, use the quality discussion above.

### Gemma-4-E2B-it · memory breakdown

<details>
<summary><strong>Why Gemma fits in 4 GB</strong> — GPU and host-memory breakdown</summary>

"E2B" counts the *effective* parameters (about 2 B per token). The text decoder holds about 4.7 B:

> **35 decoder layers**
>
> Parameters: ~1.9 B · BF16: 3590 MiB

> **Embedding (262144 × 1536, tied `lm_head`)**
>
> Parameters: ~0.4 B · BF16: 768 MiB

> **Per-layer input projection**
>
> Parameters: ~14 M · BF16: 26 MiB

> **GEMV weights read every token (VRAM)**
>
> BF16: 4384 MiB · With AmaFloat `--hz`: 2959 MiB

> **Per-layer embedding table (one row per token)**
>
> Parameters: ~2.35 B · BF16: 4.7 GB, pinned host memory · With AmaFloat `--hz`: same

> **Total VRAM**
>
> BF16: does not fit in 4 GB (out of memory) · With AmaFloat `--hz`: 3174 MiB (≈ 600 MiB free)


The per-layer embedding table is read one 17.5 KB row per token, so it stays in host memory in both cases. Even without it, BF16 exceeds the 4 GB card before any KV cache or activations. AmaFloat stores the same weights losslessly in 67 % of the space, so the model fits with room to spare and decodes at 40.8 tok/s.

</details>

### Tesla T4 · detailed results

<details>
<summary><strong>7–9B models</strong> — weight memory, throughput ranges and perplexity</summary>

> **Qwen2.5-7B-Instruct**
>
> BF16 GEMV weights · MiB: **14525**
>
> BF16 run: **Does not fit**
>
> `--hz` GEMV weights · MiB: **9990**
>
> `--hz` total VRAM · MiB: **10344**
>
> `--hz` decode · tok/s: **16.7 (16.5–16.9)**
>
> Runs: **3**
>
> `--hz` PPL: **5.5902**

> **Qwen3-8B**
>
> BF16 GEMV weights · MiB: **~15620**
>
> BF16 run: **Out of memory**
>
> `--hz` GEMV weights · MiB: **10834**
>
> `--hz` total VRAM · MiB: **11528**
>
> `--hz` decode · tok/s: **15.4 (15.35–15.36)**
>
> Runs: **3**
>
> `--hz` PPL: **5.8158**

> **Qwen3.5-9B**
>
> BF16 GEMV weights · MiB: **~17400**
>
> BF16 run: **Out of memory**
>
> `--hz` GEMV weights · MiB: **11681**
>
> `--hz` total VRAM · MiB: **12104**
>
> `--hz` decode · tok/s: **15.2**
>
> Runs: **1**
>
> `--hz` PPL: **5.4372**


BF16 GEMV sizes marked **~** are computed from tensor shapes; the BF16 run stops before printing them. Throughput means and ranges are reproduced as reported; the original rounded mean for Qwen3-8B is 15.4, with a reported range of 15.35–15.36.

</details>

<a id="methodology"></a>

## 🧪 Methodology

### RTX 3050 Laptop

- RTX 3050 Laptop GPU, 4 GB, `sm_86`, driver 620.73, CUDA 13.5.
- Decode: batch 1, greedy, default prompt, 400 tokens (`--ignore-eos`), 3 rounds with the variants interleaved. Before every run the GPU cools down to 55 °C (a laptop GPU slows down by ~10 % when hot). The table shows the mean, with min–max in brackets.
- Perplexity: WikiText-2 test, 1023 tokens (`--ppl out/wikitext2_test.txt --ppl-tokens 1024`).
- Logits: last-position logits of the default prompt, compared with the safetensors BF16 run (`--dump-logits` / `--ref-logits`).

### Tesla T4

- Free Colab T4, `sm_75`, **15360 MiB**, approximately 320 GB/s.
- Driver 580.82; CUDA 13.0; two CPU cores; 12 GB host RAM.
- Decode: 400 tokens, greedy.
- Qwen2.5-7B and Qwen3-8B: three-run averages, reported spread below 2.5%.
- Qwen3.5-9B: one run.
- File and logits checks are described in [Quality and verification](#quality-and-verification).

<a id="reproduce"></a>

## 🔁 Reproduce

The commands below reproduce the three execution modes for Qwen3-0.6B. They are an example, not a script that reproduces every table automatically.

```bash
cargo build --release
amafloat compress models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat verify   models/qwen3-0.6b/model.safetensors out/bench/qwen3-0.6b.amaf
amafloat-run --model models/qwen3-0.6b --max-tokens 400 --ignore-eos                                            # safetensors -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --max-tokens 400 --ignore-eos       # .amaf -> BF16
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --max-tokens 400 --ignore-eos  # .amaf -> --hz
amafloat-run --model models/qwen3-0.6b --weights out/bench/qwen3-0.6b.amaf --hz --ppl wikitext2_test.txt --ppl-tokens 1024
```

### Regenerate the chart

The SVG is generated from the RTX 3050 summary tables above using Python 3 (standard library only). No image generator or new benchmark run is involved. After updating measured results, run from the repository root:

```bash
python3 scripts/render_benchmarks.py
```
