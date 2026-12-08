# 📊 Model benchmarks

**Lossless BF16 storage and inference.** Measured with the standalone `amafloat-run` megakernel.

[Full measurements](benchmark-details.md#full-measurements) · [Verification](benchmark-details.md#quality-and-verification) · [Methodology](benchmark-details.md#methodology) · [Reproduce](benchmark-details.md#reproduce)

## 💻 RTX 3050 Laptop · 4 GB

<img src="assets/rtx-3050-benchmarks.svg" alt="RTX 3050: BF16 and AmaFloat total VRAM and decode speed for five models; exact measured values on each bar" width="900">

**Measurement:** three interleaved rounds per variant.

**Five models with a BF16 baseline:** total VRAM drops by **160–1024 MiB**; decode changes range from **−0.4% to +19.5%**. These are hardware-specific results, not a universal speedup claim.

**Gemma-4-E2B-it:** BF16 does not fit; `--hz` uses **3174 MiB** at **40.8 tok/s**. Its **4.7 GB per-layer embedding table stays in host RAM**—not a fully GPU-resident run. [Memory breakdown](benchmark-details.md#gemma-4-e2b-it--memory-breakdown)

## 🖥️ Tesla T4 · 16 GB

<img src="assets/t4-benchmarks.svg" alt="T4: AmaFloat VRAM and speed for 7–9B models; BF16 does not fit, so no BF16 throughput comparison is plotted" width="900">

**Capacity, not a speedup comparison:** all three BF16 runs do not fit. Qwen2.5-7B and Qwen3-8B are three-run averages; **Qwen3.5-9B has one run**. Load time: **130–150 s**; peak host RAM: **7–8 GB**.

**Current small-model trade-off:** `--hz` is about **10% slower** on T4: Qwen3-0.6B **171 / 153 tok/s**, Qwen3.5-0.8B **144 / 132 tok/s** (BF16 / `--hz`). These results remain unchanged pending new measurements.

## 📦 Checkpoint size

<img src="assets/checkpoint-sizes.svg" alt="Checkpoint storage: original size normalized to 100 percent; AmaFloat takes 67.0–67.7 percent, with exact file sizes labeled" width="900">

**About 33% less disk space**, verified byte for byte after decoding. Bars show **space remaining**, not savings. Each checkpoint is normalized independently; this is not an absolute-size comparison. The Gemma checkpoint includes vision and audio towers; inference loads the text decoder only.

## 🔍 What was verified?

- **Files:** decoded `.amaf` matches the original checkpoint byte for byte.
- **Five RTX models with BF16 baselines:** tested logits match bit for bit; evaluated PPL is identical.
- **Gemma and T4:** separate checks with different comparison scopes—not a blanket BF16-equivalence claim. [Exact checks and PPL](benchmark-details.md#quality-and-verification).

## ⚙️ Execution modes

- **Original BF16:** `.safetensors`, BF16 weights in VRAM.
- **AmaFloat / BF16:** smaller `.amaf` on disk, decoded to BF16 at load time; no VRAM savings.
- **AmaFloat `--hz`:** weights stay Huffman-coded in VRAM and decode inside GEMVs.

[All numeric results, ranges, load times and commands](benchmark-details.md)

### Regenerate the charts

From the repository root, run `python3 scripts/render_benchmarks.py` (Python 3 standard library only). Charts read the summary tables in `docs/benchmark-details.md`; update those measured values before regenerating. No new benchmarks are run by this script.
