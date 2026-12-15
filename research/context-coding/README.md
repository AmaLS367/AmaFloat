# 🧪 Context-dependent encoding: research (experimental, not in master)

> [!NOTE]
> Study of December 2026: can context modelling, combined with Huffman, make AmaFloat's
> weights smaller while staying **bit-exact**, **decodable in a fused GPU GEMV** and **as fast**?
> Short answer: no variant is both smaller and as fast. Block codebooks save ~0.9 pt of ratio but
> cost ~9 % of GEMV speed on an RTX 3050.

**Contents:** [Setup](#-setup) · [Compression](#-compression-potential) · [GPU](#-real-gpu-benchmark) ·
[Conclusions](#-conclusions) · [Reproduce](#-reproduce) · [Files](#-files)

## 🔬 Setup

- **8 models, 249 tensors:** Qwen3.5-0.8B, Qwen3-0.6B, Qwen3-8B, Qwen4-35B-A3B (MoE), LFM3-1.7B,
  Gemma 4 E2B, SmolLM2-360M, Nanbeige4.3-3B. 4 layers each (first, 1/3, 2/3, last), plus embed and lm_head.
  Tensors are fetched with HTTP range requests, at most 8M weights per tensor. Qwen4's fused experts:
  only the first expert.
- **Two measures, kept apart:** Shannon entropy (`ideal`) and real length-limited canonical Huffman
  (package-merge, limit 8 = the current GPU LUT, or 12). Real sizes include code tables
  (256 B per book), block ids (`ceil(log2 K)` bits per block) and, on the GPU, the column padding of the
  stream layout.
- **Generalisation:** codebooks trained on half the blocks and evaluated on the other half, and
  codebooks trained on the first half of the layers of a tensor type and applied to the other layers.
  The tensor's own table is the fallback for blocks no learned book can code.
- **Contexts tried:** previous 1 and 2 symbols, quantised previous symbol, causal local scale (max of
  the previous 8-value chunk), static and adaptive (Lloyd) row and column groups, block clustering for
  B ∈ {32 … 4096} × K ∈ {2 … 64} books, deterministic scale contexts (block max/mean), hierarchical
  (block × previous symbol, block × scale), row × column.
- **Alphabets:** high byte (`hi`, current: sign + top 7 exponent bits, low byte raw), full 8-bit
  exponent (`exp8`, sign + mantissa raw), joint 9-bit sign + exponent.

## 📉 Compression potential

Saving against the current codec (`hi`, limit 8, one table per tensor), size-weighted over all tensors,
all costs included. 0.16 bit/weight = 1 point of ratio.

| Variant | bit/weight | ratio pt |
|---|---:|---:|
| Symbol contexts (prev 1/2, local scale, hierarchical), entropy only | ≤ 0.006 | ~0 |
| `hi`, code length limit 12 instead of 8 | 0.056 | 0.35 |
| `hi` + block codebooks (B 256–1024, 16–32 books) | 0.057 | 0.36 |
| `hi` + column clustering (16 books, LUT switches per symbol) | 0.088 | 0.55 |
| `exp8`, limit 8 | 0.108 | 0.67 |
| `exp8` + block codebooks, limit 8 | 0.178 | 1.11 |
| `exp8`, limit 12, + block codebooks | 0.197 | 1.23 |

**Reading the numbers**

- Weights are i.i.d. within a tensor: no symbol-level context helps on any architecture.
- The current limit-8 Huffman is 0.093 bit/weight above the high-byte entropy. Most of what block
  codebooks gain at limit 8 is that length-limit loss: at limit 12 they add only 0.01–0.03.
- Block size: B = 256–512 is best; at B = 32 the ids eat the gain. Beyond 16 books it barely moves.
- Held-out blocks of the same tensor gain as much as in-sample (no overfitting). Books shared by all
  layers of a type lose ~0.013 bit/weight against per-tensor books.
- Per tensor type the picture is the same; `q` and Qwen3.5's linear-attention projections gain a little
  more, Gemma's per-layer embeddings and `v` the least (tables G and H of `agg3.sql`).

## ⚡ Real GPU benchmark

`gemv-bench hgc`: kernel `hgemv_cb` (one LUT per block, picked once per 8-value chunk, symbols stay
independent) against `hgemv` and BF16 from the same PTX, RTX 3050 Laptop (40 W cap), mid layer of
every model plus embed and lm_head. All 1642 configurations are bit-exact.

| Variant | real ratio | GEMV speed vs `hgemv` |
|---|---:|---:|
| `hi` blocks, 4 books | −0.68 pt | ×0.91 |
| `hi` blocks, 16–32 books | −0.90 pt | ×0.90 |
| `hi` blocks, 64 books | | ×0.83 (tables cut occupancy) |
| `exp8`, 1 book (MINB=2) | −0.7 pt | ~×0.83 |
| `exp8` + 16 books (MINB=2) | −1.6 pt | ~×0.70 vs BF16 (`hgemv`: ×1.03) |

**What it took to get there**

- Interleaved books in the LUT (`[code][book]`) cause bank conflicts: ×0.5. Books stay contiguous.
- Ids: one u32 per row group (4 rows), loaded 2 iterations ahead; a PRMT turns byte r into the byte
  offset, and the LUT address stays one SHF + one LOP3. Four byte loads per iteration cost 12 %.
- The remaining ~9 % is register pressure at the 80-register cap (MINB=3): with MINB=2 the overhead is
  4 %, but the whole kernel is slower.
- `exp8` needs one more op per symbol to assemble the float and spills at 80 registers.

## 🎯 Conclusions

- Context-dependent coding is not worth integrating: the best GPU-compatible variant trades ~1 pt of
  VRAM for ~9 % of decode speed.
- **The bigger lever is elsewhere:** the column padding of the stream layout costs **2.7 pt** of ratio
  today, more than any context gains.

## 🔁 Reproduce

```bash
research/context-coding/tools/reproduce.sh    # fetch + CPU study + SQL tables (hours, ~3 GB)
research/context-coding/tools/gpu.sh          # GPU grid (CUDA, sm_86 PTX)
python3 research/context-coding/tools/gpu_summary.py   # needs the duckdb CLI
```

`AMAF_CTX_DIR` (default `~/.cache/amaf-ctx`) holds data and results. To look at the saved results
without recomputing: unpack `results/*.tar.gz` there and run `duckdb -c ".read <tools>/agg3.sql"`
(also `agg.sql`, `agg2.sql`) from that directory.

## 📁 Files

| Path | What |
|---|---|
| `crates/amafloat-core/src/hgemv_cb.rs` | block clustering (Lloyd + exact code costs), encoder, `Alpha::{Hi, Exp8}` |
| `crates/amafloat-engine/kernels/hgemv.cu` | kernel `hgemv_cb` (`-DCBS`, `-DNCB`, `-DIDD`, `-DE8`) |
| `crates/amafloat-engine/src/bin/gemv-bench.rs` | mode `hgc` |
| `tools/fetch.py`, `tools/meta.py` | sampled tensors via range requests, full shapes |
| `tools/ctx2.py` | the grid: alphabets, contexts, clustering, blocks |
| `tools/heldout.py` | same-tensor and cross-layer generalisation |
| `tools/agg*.sql` | tables of this page |
| `results/study.tar.gz` | `res_*.jsonl`, `ho_*.jsonl` |
| `results/gpu.tar.gz` | raw `gemv-bench hgc` logs and parsed rows |
