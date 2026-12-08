# 📊 Model benchmarks

Standalone `amafloat-run` megakernel. **Measured results for these models and configurations, not a universal speedup claim.**

[RTX 3050](#rtx-3050) · [T4](#t4) · [Files](#files) · [Additional measurements](#additional-measurements) · [Verification](#quality-and-verification) · [Methodology](#methodology) · [Reproduce](#reproduce)

## ⚙️ Execution modes

- **BF16:** original `.safetensors`, BF16 weights in VRAM.
- **AmaFloat decoded to BF16:** `--weights model.amaf`; smaller files, but the same VRAM use as BF16. Separate throughput measurements are listed below.
- **AmaFloat `--hz`:** add `--hz`; weights stay Huffman-coded in VRAM and decode inside GEMVs.

<a id="rtx-3050"></a>

## 💻 RTX 3050 Laptop · 4 GB

<img src="assets/rtx-3050-benchmarks.svg" alt="RTX 3050: BF16 and AmaFloat total VRAM and decode speed for five models; exact measured values on each bar" width="900">

Three interleaved rounds per variant. Total VRAM includes weights, KV cache, activations and the CUDA context. GEMV weight memory drops by about 24–31%; it is not the same metric as total VRAM.

SmolLM2-360M is too small to benefit: short GEMVs leave barriers, attention and norms dominating the step. On larger tested models, reduced weight traffic outweighs Huffman decoding work.

Loading `--hz` adds about 0.4–1.3 s here for GEMV-layout re-encoding. Loading `.amaf` into BF16 is roughly comparable to the original file: CPU decoding at 1–3 GB/s costs about what reading fewer bytes saves.

### Gemma-4-E2B-it · no BF16 baseline

BF16 does not fit. `--hz`: **3174 MiB** total VRAM, **40.8 tok/s**, range **40.6–41.1 tok/s**, load **10.95 s**; approximately **600 MiB** remains free.

“E2B” is effective parameters per token, not the full decoder size (about 4.7 B). The memory breakdown is:

- 35 decoder layers: ~1.9 B parameters, **3590 MiB** in BF16.
- Tied embedding / `lm_head` (262144 × 1536): ~0.4 B, **768 MiB** in BF16.
- Per-layer input projection: ~14 M, **26 MiB** in BF16.
- GEMV weights: **4384 MiB BF16 / 2959 MiB `--hz`**.
- Per-layer embedding table: ~2.35 B, **4.7 GB pinned host RAM in both modes**, reading one **17.5 KB row per token** over PCIe. This is not a fully GPU-resident run. BF16 GEMV weights alone exceed card capacity before KV cache or activations.

<a id="t4"></a>

## 🖥️ Tesla T4 · 16 GB

<img src="assets/t4-benchmarks.svg" alt="T4: AmaFloat VRAM and speed for 7–9B models; BF16 does not fit, so no BF16 throughput comparison is plotted" width="900">

All three BF16 runs do not fit. These are capacity results, not measured speedups over BF16. Qwen2.5-7B and Qwen3-8B are three-run averages (spread below 2.5%); Qwen3.5-9B has one run.

| Model | BF16 GEMV · MiB | `--hz` GEMV · MiB | Decode range · tok/s | `--hz` PPL |
| :--- | ---: | ---: | :--- | ---: |
| Qwen2.5-7B-Instruct | 14525 | 9990 | 16.5–16.9 | 5.5902 |
| Qwen3-8B | ~15620 | 10834 | 15.35–15.36 | 5.8158 |
| Qwen3.5-9B | ~17400 | 11681 | Not measured (one run) | 5.4372 |

BF16 GEMV values marked ~ are computed from tensor shapes; the BF16 run stops before printing them. The original rounded Qwen3-8B mean and its reported min–max range are retained as reported, not recomputed.

Load takes **130–150 s** on two CPU cores; peak host RAM is **7–8 GB**. Tensors are read from mapped `.safetensors` or decoded one at a time from `.amaf`, allowing models larger than host RAM to load.

**Small-model trade-off:** on T4, `--hz` is about **10% slower**. Qwen3-0.6B: **171 / 153 tok/s**; Qwen3.5-0.8B: **144 / 132 tok/s** (BF16 / `--hz`). Low compute per byte of bandwidth makes Huffman decoding the limit. RTX results must not be generalized to T4.

<a id="files"></a>

## 📦 Checkpoint files

<img src="assets/checkpoint-sizes.svg" alt="Checkpoint storage: original size normalized to 100 percent; AmaFloat takes 67.0–67.7 percent, with exact file sizes labeled" width="900">

Bars show space remaining, not savings, and are normalized independently per checkpoint—not absolute-size comparisons. Disk uses MB/GB; GPU memory uses MiB. The Gemma checkpoint includes vision/audio towers; inference loads the text decoder only.

| Model | Space remaining | `verify` decode |
| :--- | ---: | ---: |
| SmolLM2-360M | 67.3 % | 0.25 s |
| Qwen2.5-0.5B | 67.3 % | 0.76 s |
| Qwen3-0.6B | 67.5 % | 1.39 s |
| Qwen3.5-0.8B | 67.4 % | 0.81 s |
| LFM3-1.7B | 67.2 % | 1.70 s |
| Gemma-4-E2B-it | 67.0 % | 12.19 s |

Larger checkpoints: space remaining is **67.3%** (Qwen2.5-7B-Instruct), **67.7%** (Qwen3-8B), **67.0%** (Qwen3.5-9B).

<a id="additional-measurements"></a>

## 📋 Additional RTX measurements

Only metrics not already labeled on the graph are listed here. GEMV weights count matrices streamed per token (layers plus embedding / `lm_head`); KV cache is 4096 tokens for Llama-like models.

**SmolLM2-360M** · PPL (BF16 and `--hz`): **9.2723** · `--hz` speed change: **−0.4 %**

- BF16: load **0.64 s**; GEMV weights **690 MiB**; decode range **193.6–194.6 tok/s**.
- AmaFloat decoded to BF16: load **0.67 s**; GEMV weights **690 MiB**; decode range **193.7–194.8 tok/s**; mean **194.1 tok/s** (+0.1 % vs BF16).
- `--hz`: load **1.03 s**; GEMV weights **525 MiB**; decode range **187.3–196.2 tok/s**.

**Qwen2.5-0.5B** · PPL (BF16 and `--hz`): **8.2040** · `--hz` speed change: **+6.7 %**

- BF16: load **0.88 s**; GEMV weights **942 MiB**; decode range **152.9–152.9 tok/s**.
- AmaFloat decoded to BF16: load **0.85 s**; GEMV weights **942 MiB**; decode range **152.4–152.6 tok/s**; mean **152.5 tok/s** (−0.3 % vs BF16).
- `--hz`: load **1.28 s**; GEMV weights **664 MiB**; decode range **161.5–164.5 tok/s**.

**Qwen3-0.6B** · PPL (BF16 and `--hz`): **12.2372** · `--hz` speed change: **+13.3 %**

- BF16: load **0.98 s**; GEMV weights **1137 MiB**; decode range **124.1–124.2 tok/s**.
- AmaFloat decoded to BF16: load **1.08 s**; GEMV weights **1137 MiB**; decode range **123.5–124.3 tok/s**; mean **123.8 tok/s** (−0.2 % vs BF16).
- `--hz`: load **1.60 s**; GEMV weights **802 MiB**; decode range **140.0–141.1 tok/s**.

**Qwen3.5-0.8B** · PPL (BF16 and `--hz`): **10.7724** · `--hz` speed change: **+15.4 %**

- BF16: load **1.30 s**; GEMV weights **1434 MiB**; decode range **102.0–102.1 tok/s**.
- AmaFloat decoded to BF16: load **1.38 s**; GEMV weights **1434 MiB**; decode range **101.9–102.0 tok/s**; mean **102.0 tok/s** (0.0 % vs BF16).
- `--hz`: load **1.94 s**; GEMV weights **1006 MiB**; decode range **117.3–118.2 tok/s**.

**LFM3-1.7B** · PPL (BF16 and `--hz`): **9.6433** · `--hz` speed change: **+19.5 %**

- BF16: load **4.38 s**; GEMV weights **3297 MiB**; decode range **47.2–47.2 tok/s**.
- AmaFloat decoded to BF16: load **3.95 s**; GEMV weights **3297 MiB**; decode range **47.2–47.2 tok/s**; mean **47.2 tok/s** (0.0 % vs BF16).
- `--hz`: load **5.23 s**; GEMV weights **2273 MiB**; decode range **56.2–56.6 tok/s**.


<a id="quality-and-verification"></a>

## 🔍 Quality and verification

**Lossless file storage and inference equivalence are different checks.** The evidence depends on which baseline fits.

### RTX 3050: five models with a BF16 baseline

For SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B, Qwen3.5-0.8B and LFM3-1.7B:

- Decoded `.amaf` files match the original checkpoint byte for byte.
- The tested last-position logits match BF16 bit for bit in both AmaFloat modes.
- `--hz` perplexity matches BF16 on the evaluated WikiText-2 sample. The AmaFloat  /  BF16 PPL cells were not reported separately.

### Gemma: no same-GPU BF16 baseline

The megakernel was checked against an independent `f32` NumPy implementation of the `transformers` model: matching top-5 next tokens on test prompts, log-probabilities within BF16 rounding of the logits, and perplexity **93.6 vs 93.2 on the first 64 tokens**.

The full reported WikiText sample gives **69.94 PPL** for `--hz`. This is a different evaluation length from the 64-token check above. The original benchmark attributes the high raw-text WikiText perplexity to the instruction-tuned checkpoint rather than the kernel.

### T4: file equivalence and a separate kernel check

- Every `.amaf` shard was verified byte for byte after decoding.
- `--hz` loaded from `.amaf` gives the same logits as `--hz` loaded from the original `.safetensors`. **This compares two inputs to the compressed path, not compressed inference against a BF16 run.**
- Qwen3.5-9B uses grouped DeltaNet heads: 32 value heads on 16 key heads. The same kernel path was checked on **Qwen3.5-4B**, which fits in BF16 and has the same grouping, against `transformers` on T4: matching top-5 next tokens, logits within **0.16** (BF16 rounding at logit ≈18), and PPL **5.6205 vs 5.6339** over 1023 WikiText tokens.

<a id="methodology"></a>

## 🧪 Methodology

### RTX 3050 Laptop

- RTX 3050 Laptop GPU, 4 GB, `sm_86`, driver 620.73, CUDA 13.5.
- Decode: batch 1, greedy, default prompt, 400 tokens (`--ignore-eos`), Before every run the GPU cools down to 55 °C (a laptop GPU slows down by ~10 % when hot). The table shows the mean, with min–max in brackets.
- Perplexity: WikiText-2 test, 1023 tokens (`--ppl out/wikitext2_test.txt --ppl-tokens 1024`).
- Logits: last-position logits of the default prompt, compared with the safetensors BF16 run (`--dump-logits` / `--ref-logits`).

### Tesla T4

- Free Colab T4, `sm_75`, **15360 MiB**, approximately 320 GB/s.
- Driver 580.82; CUDA 13.0; two CPU cores; 12 GB host RAM.
- Decode: 400 tokens, greedy.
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
### Regenerate the charts

Run `python3 scripts/render_benchmarks.py` (Python 3 standard library only). Machine-readable chart inputs are stored in the HTML comment below, in this same file, and are not rendered as duplicate tables. Update those inputs when new measurements are available. The script runs no benchmarks.

<!-- benchmark-chart-data
{
  "| Model | BF16 · MiB | `--hz` · MiB | Saved · MiB |": [
    [
      "SmolLM2-360M",
      "934",
      "774",
      "160"
    ],
    [
      "Qwen2.5-0.5B",
      "1062",
      "806",
      "256"
    ],
    [
      "Qwen3-0.6B",
      "1670",
      "1350",
      "320"
    ],
    [
      "Qwen3.5-0.8B",
      "1638",
      "1222",
      "416"
    ],
    [
      "LFM3-1.7B",
      "3462",
      "2438",
      "1024"
    ],
    [
      "Gemma-4-E2B-it",
      "does not fit",
      "3174",
      "—"
    ]
  ],
  "| Model | BF16 · tok/s | `--hz` · tok/s | Change |": [
    [
      "SmolLM2-360M",
      "193.9",
      "193.2",
      "−0.4 %"
    ],
    [
      "Qwen2.5-0.5B",
      "152.9",
      "163.2",
      "+6.7 %"
    ],
    [
      "Qwen3-0.6B",
      "124.1",
      "140.6",
      "+13.3 %"
    ],
    [
      "Qwen3.5-0.8B",
      "102.0",
      "117.7",
      "+15.4 %"
    ],
    [
      "LFM3-1.7B",
      "47.2",
      "56.4",
      "+19.5 %"
    ],
    [
      "Gemma-4-E2B-it",
      "—",
      "40.8",
      "—"
    ]
  ],
  "| Model | BF16 | `--hz` · total MiB | `--hz` · tok/s |": [
    [
      "Qwen2.5-7B-Instruct",
      "Does not fit",
      "10344",
      "16.7"
    ],
    [
      "Qwen3-8B",
      "Does not fit",
      "11528",
      "15.4"
    ],
    [
      "Qwen3.5-9B",
      "Does not fit",
      "12104",
      "15.2"
    ]
  ],
  "| Model | `.safetensors` | `.amaf` | Ratio | `verify` decode |": [
    [
      "SmolLM2-360M",
      "723.7 MB",
      "486.9 MB",
      "67.3 %",
      "0.25 s"
    ],
    [
      "Qwen2.5-0.5B",
      "988.1 MB",
      "664.6 MB",
      "67.3 %",
      "0.76 s"
    ],
    [
      "Qwen3-0.6B",
      "1503.3 MB",
      "1015.0 MB",
      "67.5 %",
      "1.39 s"
    ],
    [
      "Qwen3.5-0.8B",
      "1746.9 MB",
      "1177.3 MB",
      "67.4 %",
      "0.81 s"
    ],
    [
      "LFM3-1.7B",
      "3457.6 MB",
      "2324.7 MB",
      "67.2 %",
      "1.70 s"
    ],
    [
      "Gemma-4-E2B-it",
      "10246.6 MB",
      "6869.1 MB",
      "67.0 %",
      "12.19 s"
    ]
  ],
  "| Model | `.safetensors` · GB | `.amaf` · GB | Space remaining |": [
    [
      "Qwen2.5-7B-Instruct",
      "15.231",
      "10.257",
      "67.3%"
    ],
    [
      "Qwen3-8B",
      "16.382",
      "11.088",
      "67.7%"
    ],
    [
      "Qwen3.5-9B",
      "19.306",
      "12.938",
      "67.0%"
    ]
  ]
}
-->
