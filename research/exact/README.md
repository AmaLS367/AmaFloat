# 🧬 Hidden structure: rebuilding weights from other weights (Qwen3.5-0.8B)

**Question.** Are there mathematical regularities inside the weights that let some weights be
rebuilt bit-exactly from other weights, so that they need not be stored, with the formula and
all its side information taking less space than the compressed weights it replaces?

> [!TIP]
> **Yes. 12.26 MB net saving, bit-exact.** The structure-aware container is **1 146 914 218 B**
> against **1 159 195 055 B** for the same coder without the structure (−12 280 837 B, −1.06 %).
> The decoder ran under `bwrap` with `models/` hidden. SHA-256 of the rebuilt safetensors file:
> `04b1c301…4696`, identical to the original, and `cmp` agrees.
> On the tensors where the structure lives, it also beats the project's best per-number coder
> BBCM1 (34.43 %) by **6.31 MB**. Best per tensor of the two gives **34.79 %**.

[Findings](#-findings) · [Result](#-result) · [Controls](#-controls-is-it-chance) · [Negative results](#-what-is-not-there) · [Codec](#-how-the-codec-works) · [Reproduce](#-reproduce)

---

## 🔎 Findings

| # | Regularity | Where | Exact? | Mechanism (our reading) |
|---|---|---|---|---|
| 1 | **Untrained-token attractor**: 268 embedding rows are bit-identical to one of two vectors A (row 124) and B; A and B differ in 51 of 1024 elements by ≤ 4 ULP. 211 rows equal A exactly. 1 609 more rows sit a few ULP from A | `embed_tokens` (tied with `lm_head`) | **yes**: 211 rows cost only their mode flag | Tokens never seen in training (13 invalid UTF-8 byte tokens `0xC0 0xC1 0xF5…0xFF`, the 250 padding rows ≥ 248 070) get identical gradients through the tied output head, so they converge to the same fixed point |
| 2 | **Shared mean direction**: each embedding row ≈ M + q·v (M = mean row, v = first principal direction, q = an 8-bit coefficient per row), with a per-column noise scale τ. A is close to M (corr 0.94) | `embed_tokens`, 246 497 rows | residual | Embedding anisotropy: a common offset all tokens share. The attractor of #1 is that offset |
| 3 | **Clamped dead channels**: 7 q dims and the *same* 7 k dims of DeltaNet head 3 (dims 13 39 54 69 86 92 95), plus their conv1d taps: every \|w\| equals exactly 10·FLT_MIN (bf16 `0x0220`) | layer 0 `in_proj_qkv`, `conv1d` | **yes**: only the 14 392 sign bits are information | A `sign(w)·max(\|w\|, 10·tiny)` clamp. The signs are random (q/k agreement 0.48–0.51) |
| 4 | **GQA head groups**: the 4 query heads that share one KV head are correlated (ρ up to 0.69 in layer 19); their gate halves too (≈ 0.35); and so are the matching `o_proj` column blocks | full-attention `q_proj`, `o_proj` (6 layers + MTP) | residual | Heads that read the same keys learn similar queries |
| 5 | **Smooth position field**: `pos_embed` is a smooth 48×48 field of 768-vectors | vision tower | residual | Spatial smoothness. A low-resolution grid does not fit exactly, so it is not a stored interpolation |
| 6 | **2×2 sub-patch blocks**: the 4 column blocks of the merger (one per merged patch) correlate at ρ 0.60–0.78 | `visual.merger.linear_fc1` | residual | Neighbouring patches carry similar features |
| 7 | **Temporal kernel pair**: the t=1 slice of the 3-D patch kernel is predictable from t=0 | `visual.patch_embed` | residual | Frames are duplicated for still images |
| 8 | q↔k↔v row blocks of the vision attention | `visual.blocks.*.attn.qkv` | residual | weak, mostly a row-scale effect (see controls) |

"Exact" means the weights are rebuilt with no residual. "Residual" means a deterministic
prediction from already decoded weights plus an entropy-coded correction. Either way the rebuild
is bit-exact; only the amount of side information differs.

## 📊 Result

Real coded sizes. The range coder is restarted for each tensor, and the side information
(coefficients, scales, flags, mode streams, raw-JSON meta) is counted.
The baseline is the **same** coder with structure off: adaptive order-0 over the whole 16-bit
symbol, which is the v1/Huffman family.

| Group | Tensors | Weights | Baseline (B) | **Structure (B)** | Saving (B) | of which structural¹ | BBCM1 (B) | Structure vs BBCM1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Embedding (#1 + #2) | 1 | 254 279 680 | 336 837 220 | **327 273 134** | 9 564 086 | 8 762 597 | 332 352 158 | **−5 079 024** |
| GQA `q_proj` (#4) | 7 | 29 360 128 | 39 014 343 | **38 315 022** | 699 321 | 396 087 | 38 508 777 | −193 755 |
| GQA `o_proj` (#4) | 7 | 14 680 064 | 19 600 093 | **19 352 567** | 247 526 | 145 163 | 19 315 796 | +36 771 |
| Vision merger (#6) | 1 | 9 437 184 | 12 487 586 | **11 758 152** | 729 434 | 729 434 | 12 366 303 | **−608 151** |
| Vision `pos_embed` (#5) | 1 | 1 769 472 | 2 402 974 | **1 716 672** | 686 302 | 227 925 | 1 998 554 | **−281 882** |
| Vision patch kernel (#7) | 1 | 1 179 648 | 1 563 748 | **1 466 658** | 97 090 | 90 434 | 1 552 671 | −86 013 |
| Vision qkv (#8) | 12 | 21 233 664 | 28 187 165 | **27 949 864** | 237 301 | 90 498 | 27 878 736 | +71 128 |
| Dead channels (#3) | 2 | 6 316 032 | 8 361 576 | **8 360 489** | 1 087 | 1 087 | 8 246 623 | +113 866 |
| **Total** | 32 | 338 255 872 | 448 454 705 | **436 192 558** | **12 262 147** | **10 443 225** | 442 219 618 | **−6 027 060** |

¹ Saving minus the saving on the structure-destroyed control copy (next section).

**Whole file, one container:** baseline 1 159 195 055 B → structure 1 146 914 218 B (meta 26 544 B
lzma, stream 1 146 887 654 B). Encode 407 s, decode 332–354 s on CPU.

**Reading the numbers**
- 🥇 **Embedding is where the structure is.** One mean vector and one principal direction save
  0.30 bits/weight over 254 M weights. The attractor rows and exact duplicates come on top.
- 🧩 **Exact formulas are real but small.** 211 rows are free copies of row 124, and 14 336 + 56
  layer-0 weights are "sign × 10·FLT_MIN". The adaptive baseline already learns the clamp value
  locally, so #3 is worth only 1.1 KB over it (≈ 15 KB over a static order-0 table). Against BBCM1
  it even loses, because BBCM1 codes that tensor better as a whole.
- 🖼️ **The vision tower is full of geometry.** Patch neighbourhoods (merger, pos field, temporal
  kernel) give 1.0 MB of structural saving on 12 M weights.
- ⚖️ **Against the strongest coder.** Per tensor, BBCM1 (bitwise context mixing) and the structure
  coder can be swapped. Taking the better one per tensor: BBCM1 archive 1 145 480 556 B − 6 308 506 B
  = **1 139 172 050 B (34.79 % vs 34.43 %)**. This figure is assembled from two verified parts (the
  BBCM1 per-tensor payloads of its SHA-checked archive, and this coder's per-tensor sizes). It was
  not packed as one archive.

## 🧪 Controls: is it chance?

For every structured tensor, the same coder ran on a **control copy** that keeps each block's
values and each row's statistics but destroys the claimed relation:

| Structure | Control transformation | Saving on real | Saving on control |
|---|---|---:|---:|
| Embedding mean/attractor | every row's 1024 values permuted independently | 9 564 086 | 801 489 |
| GQA / qkv / merger / patch blocks | rows (row blocks) or columns (column blocks) permuted inside each block, which breaks the element alignment between blocks | 2 010 672 | 558 030 |
| `pos_embed` | the 2 304 grid cells shuffled | 686 302 | 458 377 |

- The control saving comes from the **per-row / per-dimension noise scale** that the conditional
  model sends. It is a modelling gain, not a relation between weights, and it is subtracted in the
  "structural" column.
- Merger (−1 KB on control) and embedding attractor rows are **purely structural**.
  `pos_embed` is ⅔ scale modelling and ⅓ spatial smoothness.
- 268 bit-identical 2 KB rows, or 14 392 weights all equal to `0x0220`, cannot happen by chance:
  the typical equality between random embedding rows is 1.2 / 1024 elements (max 31 in 2 000 rows).
- No cross-tensor duplicates: elementwise equality between same-shape tensors is ≤ 0.002, which
  is chance level for this value distribution.

## 🚫 What is not there

Measured and rejected (scripts in this directory):
- **Text MLP and DeltaNet blocks**: gate↔up, gate↔downᵀ, q↔k, v↔z, v↔outᵀ, head↔head all |ρ| ≤ 0.05.
  No exploitable cross-block structure.
- **Copies**: no duplicated rows across tensors, no MTP layer copied from a backbone layer, no
  layer copied from another layer.
- **Column / row means outside the embedding**: ≤ 9 KB per tensor (137 KB over the whole model). Not used.
- **More principal directions** for the embedding: rank 2 gives +0.01 MB; rank ≥ 4 loses to the coefficient cost.
- **Per-row regression coefficients** instead of one per block: ±5 %, not worth the side information.
- **Exact interpolation grid** behind `pos_embed` (12…32² bilinear, align-corners on/off): error falls smoothly with grid size, so no exact source grid exists.
- **Vision double rounding**: P(lsb = 0) = 0.545 in the vision blocks (not in the merger). This is
  statistical only, worth ≈ 0.007 bit/weight, and was already known from the mantissa study.
- `conv1d` taps, spatial neighbours inside the 16×16 patch kernel, pairs of merger heads: no gain.
- Permutation/sign symmetries (MLP neuron order, q/k sign flips) carry information, but the original
  file fixes one choice, so a bit-exact rebuild must still store it.

## ⚙️ How the codec works

- **One binary range coder** (`rc.c`, LZMA-style carry, 16-bit probabilities).
- **Baseline path**: adaptive order-0 bit tree over all 16 bits, one model per tensor. F32 tensors
  are coded as two 16-bit halves.
- **Conditional path** for a weight with prediction μ and scale σ: the 65 536 bf16 codes are ordered
  by value, and the code is found by 16 bisection steps. Each step's probability is the mass of
  `(1−ε)·N(μ, σ) + ε·N(0, σ₀)` over the bf16 rounding cells of the left half, so there are no tables.
  Tail-accurate `erfc`; probabilities clamped to [16, 65520]/65536.
- **Predictions** are deterministic float64 sums `Σ cⱼ·Pⱼ` in a fixed order. The coefficients are
  float32 values stored in the meta. Scales are 8-bit log₂/8 indices coded with an adaptive byte tree.
- **Embedding**: row 124 first; a 2-bit mode per row (order-0 / attractor / mean model); 8-bit
  coefficient q and 8-bit σ per mean-model row; M, v, τ (3 × 1024 float32) in the meta.
  Final split: 214 / 1 609 / 246 497 rows.
- **Blocks**: block 0 order-0, block j predicted from blocks 0…j−1 by least squares. The encoder
  keeps a block on the conditional path only if the estimate wins by more than 64 bits.
- **`pos_embed`**: coarse 24×24 grid (left/up), then midpoints from the mean of left and right,
  then rows from the mean of up and down; one σ per dimension per level.
- **Dead rows**: a row whose every magnitude equals one tiny value is stored as its sign bits plus
  the magnitude and the row index (in the meta).
- Encoder and decoder are **one function** (`process`) driven in two modes, so the decoder gets
  exactly what is counted.

## 🔁 Reproduce

```bash
uv venv ~/.cache/amaf-exact && VIRTUAL_ENV=~/.cache/amaf-exact uv pip install numpy scipy
gcc -O2 -fPIC -shared -o librc.so rc.c -lm
PY=~/.cache/amaf-exact/bin/python
$PY codec.py enc base   out/base.amex      # 1 159 195 055 B
$PY codec.py enc struct out/struct.amex    # 1 146 914 218 B
bash out/bwrap_dec.sh                      # decode with models/ hidden (edit paths inside)
sha256sum rec.safetensors                  # 04b1c301…4696
$PY measure.py                             # per-tensor real vs control -> out/measure.json
```

Memory peaks: encode 7.7 GB, measure 4.8 GB. Run it under `systemd-run -p MemoryMax=9G`.

Logs: `out/enc_struct.log`, `out/enc_base.log`, `out/dec_struct.log`, `out/dec_bwrap.log`,
`out/sha256.txt`, `out/measure.json` (real + control per tensor), `out/bbcm1_sizes.json`
(per-tensor payloads of the BBCM1 archive), `out/meanscan.log`.

## ⚠️ Limitations

- The decoder is a CPU research tool, about 1 µs per conditionally coded weight. It has no GPU path, and
  random access inside the embedding is lost.
- The hybrid with BBCM1 is computed from verified parts, not packed into one archive. A CM coder
  that *also* uses μ/σ as contexts should beat both. Not tried.
- Only Qwen3.5-0.8B was examined. #1–#2 should exist in any model with tied embeddings and unused
  tokens, #4 in any GQA model, and #5–#7 in Qwen-VL-style vision towers. Not checked.
