# 🔬 Bit budget: how many bits does each BF16 weight really need? (Qwen3.5-0.8B)

Idea: give every number exactly the bits it needs; boundaries without separators (like Huffman);
re-coding; dynamic bit width; code the tail of a number conditioned on its already decoded head.
Cross-layer prediction (AM20, 36.26%) is **not** used in part 1: every number is coded only from its own
bits and the already decoded neighbours in the same tensor.

## Result (whole file, all metadata, bit-exact check)

| Codec | Size (B) | bpw | Saving vs whole file |
|---|---:|---:|---:|
| safetensors | 1 746 942 600 | 16 | — |
| AmaFloat v1 `.amaf` (hi-byte Huffman L12 + 8 raw bits) | 1 177 352 293 | 10.78 | 32.60% |
| **BBCM1: bitwise CM coder (this directory)** | **1 145 480 556** | **10.492** | **34.43%** |

- The archive holds the original safetensors JSON header (xz, 4 652 B), the 36 F32 tensors (xz, 4 620 B), parameters and 452 streams.
- `unpack.py`, run as a separate process under `bwrap` with `models/` hidden, rebuilt the whole file:
  SHA-256 `04b1c301…4696` matches the original (decode 307 s, 10 processes).

## Other models (same settings, `run_model.sh`)

| Model | safetensors | v1 `.amaf` | BBCM1 | bpw | Saving v1 → BBCM1 | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| Qwen3.5-0.8B | 1 746 942 600 | 1 177 352 293 | 1 145 480 556 | 10.492 | 32.60% → **34.43%** | ✅ |
| Qwen3-0.6B | 1 503 300 328 | 1 015 047 182 | 984 798 984 | 10.482 | 32.48% → **34.49%** | ✅ |
| LFM3-1.7B | 3 457 635 448 | 2 324 712 941 | 2 264 345 595 | 10.478 | 32.77% → **34.51%** | ✅ |

LFM3: the source file was rebuilt from `out/lfm3/model.amaf`; v1 was re-compressed with the current `amafloat compress`.
The decoder always ran under `bwrap` with the source directory hidden.

## How a number is coded
16 binary decisions, MSB first: `e7..e0, m6..m0, sign`. Each bit is predicted from
- the already decoded prefix of the same number (tree node, 65 536 nodes);
- the same node × causal column scale (mean log2|w| above), × row+column scale, × exponents of the left/upper neighbours;
- a logistic mixer (bit position × scale level) → 32-bit binary arithmetic coder.
No tables in the archive: the model is adaptive and is reset for every tensor.

## Answers (51 M-weight sample, then the whole file)

**Cost of each bit of the number** (bits/weight, best coder):
```
e7..e4 0.025 | e3 0.908 e2 0.173 e1 0.580 e0 0.889   (exponent ≈ 2.58)
m6 0.946  m5 0.985  m4 0.997 | m3 m2 m1 m0 sign = 1.000
```
5 of 16 bits (m3..m0, sign) are noise and cannot be compressed by anything. All headroom is in the exponent and m6/m5.

**Bits each number needs after compression** (−log2 p, share of weights):
`<9: 0.3% | 9–10: 43.5% | 10–11: 33.8% | 11–12: 11.6% | 12–13: 5.6% | 13–16: 4.5% | >16: 0.7%`,
median 10.2, p99 15.4, p99.9 19.1. v1: 10 bits — 54.6%, 11 — 28.1%, 12 — 10.0%, ≥13 — 7.3%.
"50% of weights need 16 bits" in raw BF16 is just the sign bit being set.

**Dynamic bit width / short numbers:** trailing zeros of the mantissa are distributed like random numbers
(0.496 / 0.252 / 0.126 … vs 0.5 / 0.25 / 0.125) — there are no "short" numbers, the gain is zero.

**Huffman-delimited fields** (prefix of the top k magnitude bits Huffman-coded per tensor with L16, rest raw, table counted):
k=8 10.665, k=9 10.617, k=10 10.597, k=11 10.594, k=12 10.594 bpw. Static "whole number" limit: 10.555.

**Using the already decoded part of the number:** mantissa given the exponent is 6.929 bits instead of 7
(−0.071); the main step is coding the whole exponent (in v1 bit e0 sits in the raw low byte: −0.17).

**Re-coding:** v1 output (200 MB chunk of `.amaf`) → zstd -19: +0.001%, xz -9e: +0.004%. Zero.

**What contexts add beyond the number's own bits:** adaptive order-0 10.513 → all contexts 10.503 (−0.01).
Row/column scales as metadata (two passes): −0.0025. Keeping the model across tensors: −0.003.
SSE made it worse (+0.008).

## Conclusion
Within this idea (each number independent, context = itself and neighbours) the ceiling is ≈ 10.49 bpw ≈ 34.4–34.5%.
It is bounded by the 6 noise bits of mantissa/sign and by ≈ 2.6 bits of exponent at known scale.
Going further requires predicting the **value** of a weight (not only its scale) — that is the cross-layer AM20 path.

## Files
`a1_bitbudget.py` (bit budget, v1, entropies, trailing zeros) · `a2_huffvariants.py` · `cm.c` + `cmrun.py`
(coder) · `tune.py`, `poscost.py`, `side.py`, `persist.py`, `gmax.py` (sample experiments) · `pack.py` / `unpack.py`
(full archive and independent decoder) · `run_model.sh` · `results_a1.json`.

---

# 🧮 Part 2: number length (leading zeros) — can it be restored for less than the removed bits?

Theory: for a field X with length L = bit_length(X) and payload bits after the implicit leading one,
`H(L|ctx) + E[payload] ≥ H(X|ctx)` (chain rule). On uniform 8-bit values the gain is exactly 0:
≈2 bits are removed and the length costs ≈2 bits. The gain equals the non-uniformity of the field that the context sees.
Note: the BF16 exponent itself *is* the "length" (leading zeros of a fixed-point value + implicit one).

## L1: conditional entropy of lengths (`l1_lz.py`, layers 3 and 18, 37 M weights, bits/weight, model cost not counted)

| Field | bits removed | H(L) | H(L\|hi byte) | H(L\|exponent+neighbour) | H(L\|prev. layer) | net gain (best) | limit H(field\|ctx) |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 low byte (8 raw bits) | 2.114 | 2.101 | **1.985** | 1.086* | 2.104 | **+0.129** (ctx = hi) | 7.830 (+0.170) |
| mantissa, 7 bits | 2.215 | 2.190 | 2.164 | 2.154 | 2.190 | +0.061 | 6.931 (+0.069) |
| residual to left / upper neighbour | 4.71 | 2.35 | — | 2.34 | — | — | 11.65–11.73 (1.2 worse than direct) |
| residual to same position in previous layer | 4.71 | 2.35 | — | — | 2.25 | — | 11.29 (worse than direct) |

\* the exponent contains e0, the top bit of the low byte, i.e. this is already a "decoded part of the number".
Neighbours, rows, columns and the previous layer change H(L) by ≤ 0.007.

## L2: group variants (`l2_group.py`)
- Shared length per group (shared max L, low byte): 8.20 / 8.02 / 8.00 bits at g = 2 / 4 / ≥ 8 — worse than 8 raw bits.
- Max L per group + lengths given the max: 8.04 (g=2) → 7.871 (g ≥ 16) = per-weight LZ. Grouping adds nothing.
- Block exponent (max per group + differences): 2.609 (g=64) vs H(e)=2.650 — but inside the CM coder it
  loses: G=16 10.519, G=64 10.506 vs 10.503 without it (metadata eats the gain; the adaptive context already sees the local scale).
- Bitmask of e0 + remainder = exactly H(lo|hi) (7.830): a mask is the same chain.

## Implemented codecs (whole Qwen3.5-0.8B file, header and F32 included)

| Codec | Bytes | bpw | Saving | Check |
|---|---:|---:|---:|---|
| v1 `.amaf` | 1 177 352 293 | 10.784 | 32.605% | — |
| **LZ** (`lz.c`, `lzpack.py`): Huffman hi + Huffman of the low-byte length conditioned on hi + payload without the leading one, all tables in the stream | 1 165 552 493 | 10.676 | **33.280%** | SHA-256 of the whole file ✅ |
| BBCM1 (part 1, bitwise CM from own bits and neighbours) | 1 145 480 556 | 10.492 | 34.429% | SHA-256 of the whole file ✅ |
| AM20 (cross-layer) + header/F32 (9 280 B) | 1 113 492 709 | 10.199 | 36.260% | 452/452 tensor SHA-256 ✅ |
| **AM20 + CM2** (`cm2.c`, `am20hook.py`): AM20 values re-coded with a bitwise CM on top of its (mu, σ) | 1 113 353 014 | 10.198 | **36.268%** | ✅ SHA (bwrap) |

AM20 + CM2: MSB-first binary decomposition of ord; every prefix is an interval, so P(bit) comes from the AM20 CDF and is
corrected by adaptive counters (AM20 confidence, split position in σ units, absolute prefix × scale) + a mixer;
one model state for the whole archive. AM20 side info is untouched; only the 307 value streams are replaced (−139 695 B).

Why so little: AM20 residuals are white — corr(z, z_neighbour) < 0.001, corr(|z|, |z_neighbour|) < 0.006,
H(qz | qz_neighbour) = H(qz) on embed, LM and ViT (`zdep.py`). The AM20 model is almost perfectly calibrated (CM2 vs its
ideal length: −0.0013 bits/weight). Lengths/LZ on top of AM20 add nothing: it is the same chain with the same context.

## Part 2 conclusion
- Removing leading zeros pays exactly the non-uniformity of the field: +0.13 bits/weight on the v1 low byte
  (+0.68 pt of the file in practice), the limit for this context is +0.17. That is less than coding the whole number (BBCM1, +1.8 pt).
- Neither groups, masks, block exponents nor neighbours/rows/columns/previous layer let the length be restored cheaper —
  except the high byte itself (i.e. the already decoded part of the number).
- Cross-layer information only helps as a prediction of the value (AM20), not of the length.
- Best verified result: AM20 + CM2 = 36.268% (+0.008 pt over AM20).
