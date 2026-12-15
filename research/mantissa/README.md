# 🔬 Can the BF16 mantissa be compressed? · 2026-12-15

Experimental branch `experiment/mantissa-prediction`, base `a1e40f2`. The engine is not touched.
The models are **Qwen3-0.6B** (596 M weights without the tied `lm_head`) and **Qwen3.5-0.8B**
(873 M BF16 weights, vision tower and MTP head included). A third model, Qwen3-0.6B-Base, is used
only for the related-model test.

> [!NOTE]
> **Short answer: yes, but only by about 1 %, and almost all of it comes from the exponent.**
> A mantissa costs 7 bits raw. Bit-exact coding of each whole model gives **6.933 bits** on both
> models. A zero-metadata "formula" that derives the mantissa distribution from the exponent
> histogram alone gets the same result. That saves 0.067 bits per weight, or 0.42 % of the BF16 size.
> Neighbours, position, the previous layer, value predictors (FCM, DFCM, Lorenzo, XOR), low-rank
> structure, a learned MLP and zstd, xz and brotli add **nothing** on top. Each one scores the same
> on real mantissas as on mantissas shuffled inside each (sign, exponent) group.
> The only large gain comes from a **related model**: given Qwen3-0.6B-Base, the instruct
> model's mantissas cost **6.616 bits** (−0.32), and its whole words cost **8.29** instead of 10.57 bits.

Nav: [Method](#-method-how-cheating-is-ruled-out) · [Results](#-results) ·
[Hypotheses](#-hypotheses-and-verdicts) · [Literature](#-prior-work) · [What it means for AmaFloat](#-what-it-means-for-amafloat) ·
[Reproduce](#-reproduce) · [Limitations](#-limitations)

---

## 🧪 Method: how cheating is ruled out

BF16 is `s:1 | e:8 | m:7`. Every context below is **causal** for a decoder that first decodes the
signs and exponents of a whole tensor, as the AmaFloat codec already does, and then decodes the
mantissas in row-major order. So any function of all exponents is allowed for free: row and column
scale, the neighbours' exponents, the exponent histogram.

| Safeguard | How |
|---|---|
| No in-sample entropy as a result | Each conditional entropy is reported as **2-fold held-out cross-entropy**: the fold is row parity, with KT smoothing α=0.5. Plug-in values are shown only to expose overfitting. |
| Real sizes | Exp 4 encodes every tensor of both models with a binary adaptive range coder (count-based rates, 16-bit probabilities), **decodes it and compares bit for bit**. All tensors match. |
| Metadata counted | Each stream pays a 64-bit header. Static tables are counted at 1 byte per symbol plus the exponent id. Low-rank factors are counted as BF16. MLP parameters are reported, at 35.6 k × 16 bit, about 0.001 bit/weight. |
| Controls | `shufSE` permutes the mantissas **inside each (sign, exponent) group** of a tensor. It keeps H(M\|S,E) exactly and destroys any positional or neighbour structure. `rand` uses uniform 7-bit mantissas. A finding counts only if real beats `shufSE`. |
| No overfitting in learned models | The MLP trains on **even layers** and is tested on **odd layers**. Those are whole tensors it never saw. |
| Duplicates | Qwen3-0.6B `lm_head` is bit-identical to `embed_tokens` (tied) and is counted once. |

Code lives in this folder: `mlib.py` (loader and estimators), `mstat.py` (numba kernels: KT,
FCM/DFCM, range coder), and `exp1…exp7`. Raw per-tensor rows are in `results/*.jsonl`, and the
aggregated tables are in `results/summary.md` and `summary.json`.

---

## 📊 Results

### 1 · Conditional entropy H(M | context)

Bits per mantissa, weighted by weights, held-out. The gain is measured against H(M|E).

| context | Qwen3-0.6B real | shufSE | Qwen3.5-0.8B real | shufSE | rand |
|---|---:|---:|---:|---:|---:|
| none | 6.9729 | 6.9729 | 6.9715 | 6.9715 | 7.0001 |
| sign | 6.9730 | 6.9730 | 6.9716 | 6.9716 | 7.0001 |
| **exponent E** | **6.9338** | 6.9337 | **6.9327** | 6.9327 | 7.0010 |
| sign + E | 6.9349 | 6.9348 | 6.9335 | 6.9335 | 7.0018 |
| E + (E − row mean E) | 6.9321 | 6.9355 | 6.9299 | 6.9342 | 7.0024 |
| E + (E − column mean E) | 6.9346 | 6.9353 | 6.9324 | 6.9337 | 7.0020 |
| E + 4 neighbour exponents | 6.9442 | 6.9450 | 6.9404 | 6.9414 | 7.0097 |
| E + left mantissa (128) | 7.0069 | 7.0069 | 6.9914 | 6.9914 | 7.0598 |
| E + left mantissa, top 3 bits | 6.9403 | 6.9401 | 6.9378 | 6.9378 | 7.0061 |
| E + upper mantissa, top 3 bits | 6.9403 | 6.9401 | 6.9372 | 6.9378 | 7.0061 |
| E + left mantissa, low 2 bits | 6.9368 | 6.9367 | 6.9351 | 6.9351 | 7.0033 |
| E + column mod 16 | 6.9464 | 6.9463 | 6.9426 | 6.9428 | 7.0110 |
| E + column / row bucket (16) | 6.9453 | 6.9463 | 6.9417 | 6.9427 | 7.0110 |

**Reading the numbers**
- 🎯 The exponent explains **0.039 bits** (6.973 → 6.934). Nothing else is worth more than 0.003.
- 🪞 Real equals `shufSE` to the 4th decimal for every neighbour or position context. Weights
  carry **no local mantissa structure**.
- 📉 Large contexts look good in-sample (left mantissa: plug-in 6.866) and lose held-out
  (7.007). That is pure overfitting, and it is the trap a plug-in estimate falls into.
- 🔎 The only context that beats its control is the **row scale**: +0.0017 and +0.0028 bits
  against −0.0018 and −0.0015 for `shufSE`. The signal is real but negligible. The sign adds nothing.

Per category the picture is the same. H(M|E) ranges from 6.92 (embeddings, vision tower) to
6.94 (attention q/k/v).

### 2 · Bit planes

Mantissa bit m6 is the MSB. Held-out results:

| bit | P(1) Qwen3 | H\|E,higher bits | + neighbour bits (real) | + neighbour bits (shufSE) | corr(left) |
|---|---:|---:|---:|---:|---:|
| m6 | 0.417 | 0.9514 | 0.9514 | 0.9513 | 0.0000 |
| m5 | 0.458 | 0.9863 | 0.9864 | 0.9864 | 0.0000 |
| m4 | 0.480 | 0.9966 | 0.9968 | 0.9968 | 0.0000 |
| m3 | 0.491 | 0.9993 | 0.9995 | 0.9995 | 0.0000 |
| m2 | 0.497 | 0.9999 | 1.0004 | 1.0004 | 0.0000 |
| m1 | 0.499 | 1.0001 | 1.0009 | 1.0009 | 0.0001 |
| m0 | 0.500 | 1.0003 | 1.0018 | 1.0018 | 0.0000 |

Qwen3.5-0.8B is identical to 3 decimals, apart from m0 (see the rounding artefact below).
**About 73 % of the whole gain sits in the top bit m6**, and m0–m3 are coin flips.
This is the textbook within-binade slope: a decreasing density makes the low half of each binade
more likely, which works like a Benford effect for one binade.

**Where it lives:** H(M|e) is ≈6.9995 for small weights (e ≤ −8, density flat across the binade) and
drops to 6.81 / 6.35 / 6.28 at e = −5 / −4 / −3, the tail where the density falls steeply.

### 3 · Inter-layer correlation (layer l vs l−1, same tensor type, same index)

| metric | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---:|---:|
| corr(values) | 0.0016 | 0.0060 |
| corr(mantissas) | 0.0001 | 0.0000 |
| H(M\|E) | 6.9341 | 6.9342 |
| H(M\|E, prev-layer mantissa top 3) | 6.9406 | 6.9388 |
| same, prev layer shuffled | 6.9406 | 6.9388 |
| H(word) | 10.573 | 10.585 |
| H(word XOR prev layer) | 11.122 | 11.211 |

Layers are independent at the same index. XOR with the previous layer *adds* 0.55–0.63 bits.

### 4 · Value predictors (FPC / fpzip family)

The residual is `w XOR pred` (or the difference in the order-preserving integer view). It is coded
as hi byte + lo byte given the hi byte, held-out. The "mantissa" column is H(residual m | residual s,e).

| predictor | word XOR Qwen3 | word SUB | mantissa XOR | Qwen3.5 word XOR | mantissa XOR |
|---|---:|---:|---:|---:|---:|
| **none (raw)** | **10.576** | **10.576** | **6.9350** | **10.579** | **6.9333** |
| left | 11.125 | 11.730 | 7.0023 | 11.206 | 7.0021 |
| up | 11.133 | 11.729 | 7.0021 | 11.205 | 7.0011 |
| Lorenzo 2-D | 11.151 | 11.763 | 7.0017 | 11.191 | 7.0012 |
| average(left, up) | 11.141 | 11.728 | 7.0020 | 11.242 | 7.0019 |
| FCM order 1 / 2 / 3 | 11.145 / 11.844 / 11.518 | 11.740 / 12.238 / 11.667 | 7.003 / 6.983 / 6.955 | 11.220 / 11.870 / 11.633 | 7.002 / 6.985 / 6.956 |
| DFCM order 1 / 2 | 11.907 / 11.941 | 12.402 / 12.426 | 6.997 / 6.996 | 11.933 / 12.015 | 6.996 / 6.994 |
| FCM 2 column-major | 11.846 | 12.239 | 6.9827 | 11.865 | 6.9842 |

Every predictor is **worse than predicting nothing**, by 0.5 to 1.4 bits per word. The exact hit rate
is at most 0.11 %. Given that the sign and exponent match, the mantissa matches 0.8–0.9 % of the time,
which is chance (1/128). FCM tables are effectively random lookups. XOR or subtraction against an
uncorrelated guess only *destroys* the exponent's skew. Results on `shufSE` are the same.

### 5 · Low-rank prediction (SVD, every 6th layer, all projections)

The prediction is used as a **context**, not as an XOR residual: sign+exponent are coded given the
bucketed predicted value, and the mantissa given (exponent, position of the prediction within the binade).
The factors are stored as BF16.

| rank k | energy captured (Qwen3) | bits/weight without metadata | mantissa | metadata | **total** Qwen3 | **total** Qwen3.5 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 10.571 | 6.9336 | 0 | **10.571** | **10.584** |
| 1 | 1.3 % | 10.571 | 6.9378 | 0.023 | 10.593 | 10.585 |
| 16 | 8.4 % | 10.524 | 6.9375 | 0.367 | 10.891 | 10.831 |
| 64 | 23 % | 10.406 | 6.9348 | 1.467 | 11.873 | 11.691 |
| 256 | 59 % | 9.961 | 6.9110 | 5.867 | 15.828 | 15.184 |

The spectrum is flat: 64 of 1024 components hold 23 % of the energy. Removing structure buys at most
0.6 bits per word even with free metadata, the mantissa gains ≤0.02, and the factors cost 10× more
than they save.

### 6 · Real bit-exact compression of the mantissa stream (whole models)

Bits per weight, all tensors and all metadata included. All streams decode bit-identically.

| scheme | metadata | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---|---:|---:|
| raw | – | 7.0000 | 7.0000 |
| adaptive, context (sign, E) | none | 6.9356 | 6.9349 |
| **adaptive, context (E, E − row mean E)** | none | **6.9332** | **6.9331** |
| **formula: P(m\|e) from the exponent histogram only** | **none** | **6.9335** | **6.9330** |
| formula + adaptation | none | 6.9336 | 6.9329 |
| static per-tensor tables (8-bit) | 1 KiB per exponent | 6.9479 | 6.9467 |

The **"formula"** works like this. For each binade e the density per unit |w| is `count(e) / 2^e`.
The log-density is interpolated linearly between binade midpoints, and P(m|e) is proportional to it,
evaluated at `2^e·(1 + (m+½)/128)`. It is computed by the decoder from data it already has. It
reaches the adaptive coder and beats stored tables, which lose 0.014 bits to their own metadata.
This is a law of the *distribution* (smaller values inside a binade are slightly more frequent), not a
formula that predicts individual mantissas. It is worth 0.067 bits per weight, and nothing predicts more.

General-purpose compressors on the packed 7-bit stream (first 32 M weights):

| stream | zstd -19 --long | xz -9e | brotli -q11 |
|---|---:|---:|---:|
| Qwen3 real | 6.9990 | 6.9991 | 7.0000 |
| Qwen3 shufSE | 7.0002 | 7.0004 | 7.0000 |
| Qwen3.5 real | 6.9962 | 6.9971 | 7.0000 |
| random | 7.0002 | 7.0004 | 7.0000 |

They miss even the exponent-driven 0.067 because they never see the exponent.

### 7 · Learned predictor (MLP 190→128→128, softmax over 128 mantissas)

The features are the exponent relative to the row, column and tensor mode; the top 3 bits of the
left, left-left and upper mantissas; the four neighbour exponent differences; the sign; the
previous-layer mantissa and exponent; and the tensor type. It trains on even layers and is tested
on odd layers. There are 0.6–0.8 M samples on each side.

| model | variant | count model P(m\|e, e−row) | formula | **MLP test** | MLP train |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | real | 6.9350 | 6.9356 | **6.9415** | 6.9073 |
| Qwen3-0.6B | shufSE | 6.9404 | 6.9358 | 6.9484 | 6.9135 |
| Qwen3.5-0.8B | real | 6.9405 | 6.9362 | **6.9455** | 6.8992 |
| Qwen3.5-0.8B | shufSE | 6.9454 | 6.9348 | 6.9498 | 6.9083 |

The MLP fits the training layers by 0.03 bits and loses on unseen layers. It is worse than the
zero-parameter formula, so it learned noise. Under the plan's rule ("explore learned predictors only
if earlier results are promising") this is as far as the idea goes: there is no signal for a bigger
model to find.

### 8 · Related model: Qwen3-0.6B (instruct) given Qwen3-0.6B-Base

The base mantissa is used as context when (sign, exponent) agree. The adaptive coder runs over all
tensors and is bit-exact. Embeddings are coded on their middle 8 M weights.

| | bits/weight |
|---|---:|
| mantissa raw | 7.000 |
| mantissa \| E (no base) | 6.936 |
| **mantissa \| E, base mantissa** | **6.616** |
| whole word, instruct alone (plug-in) | 10.572 |
| **whole word, ord(instruct) − ord(base) (plug-in)** | **8.289** |

Only 1.5 % of words are identical, and 67 % share (sign, exponent). The values correlate at 0.9915,
so the instruct weight lies *near* the base one, and the base mantissa narrows the distribution
without predicting it exactly. This is the only experiment where weights carry information about a
mantissa beyond the exponent, and the information comes from **another model**, not from inside this one.

### 9 · Small artefacts found along the way

- **Double rounding in the Qwen3.5 vision tower.** The LSB is 0 for 55 % of weights across all
  binades (99 M weights; the language model is at 0.500). This matches a value that passed through a
  wider format such as FP16 (3 extra mantissa bits) before RNE to BF16: ties round to even and push
  P(LSB=0) towards 0.5625. It is worth 0.007 bits on those tensors, which is nothing in practice.
- **Duplicate embedding rows:** 439 extra copies in Qwen3-0.6B and 266 in Qwen3.5. These are
  presumably unused padding tokens.
- **No low-precision origin:** trailing-zero frequencies match uniform within 0.0003 (the language
  model of both). Neither model was upcast from FP8 or a 4-bit format.

---

## 🧭 Hypotheses and verdicts

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | The mantissa depends on the exponent | ✅ 0.039–0.067 bit | §1, §6 |
| H2 | …and the sign | ❌ 0.000 | §1 |
| H3 | …on its neighbours (left, up, neighbour exponents) | ❌ real = shuffled | §1, §2 |
| H4 | …on its position (column mod k, row and column buckets) | ❌ overfits | §1 |
| H5 | …on the row and column scale | ⚠️ real but ≤0.003 bit | §1 |
| H6 | Bit planes are correlated with each other or with neighbours | ❌ chain = conditional, corr < 0.001 | §2 |
| H7 | Consecutive layers are correlated at the same index | ❌ corr 0.002, XOR costs more | §3 |
| H8 | FCM, DFCM, Lorenzo or XOR residuals help | ❌ +0.5 to +1.4 bits per word | §4 |
| H9 | Low-rank structure predicts values | ❌ metadata ≫ gain | §5 |
| H10 | A formula predicts individual mantissas | ❌ none found; only the distribution shape P(m\|e) follows from the exponent histogram (0.067 bit) | §6 |
| H11 | A learned predictor finds hidden structure | ❌ overfits, worse than the formula | §7 |
| H12 | General-purpose compressors find something | ❌ 6.996–7.000 | §6 |
| H13 | Rounding or low-precision artefacts (LSB, trailing zeros) | ⚠️ only the Qwen3.5 vision tower, 0.007 bit | §9 |
| H14 | i.i.d. smooth distribution theory explains everything | ✅ Gaussian 6.919 / Laplace 6.944, real 6.933 | §1, theory |
| H15 | A related model predicts the mantissa | ✅ −0.32 bit mantissa, −2.3 bits per word | §8 |

**On the "formula like π" idea.** π compresses because a short program generates all its digits.
For trained weights the shortest known program is the training run itself: the data, seed,
optimizer, hardware reduction order and a trillion-token corpus. That is far larger than the weights.
What is left in the mantissa after the exponent is the accumulated rounding noise of billions of
non-associative floating-point updates. Within the reach of these tests (contexts, predictors, linear
structure, a learned model, LZ/LZMA/Brotli) it is indistinguishable from random. The part that *is*
lawful is the shape of the distribution, and it is fully captured by the exponent-histogram formula.

---

## 📚 Prior work

- **DFloat11** ([arXiv 2504.11651](https://arxiv.org/abs/2504.11651)) and **ZipNN**
  ([project page](https://borgr.github.io/papers/zipnn-lossless-compression-for-ai-models/)) code
  the exponent with Huffman and leave the mantissa raw, which gives ~30–33 %. Their premise is that the
  mantissa is near maximum entropy, and §1–§7 confirm it.
- **NeuZip** ([arXiv 2410.20650](https://arxiv.org/html/2410.20650)) keeps the exponent lossless
  and compresses the mantissa *lossily*.
- **FPC** ([Burtscher & Ratanaworabhan, DCC'06](https://userweb.cs.txstate.edu/~burtscher/papers/dcc06.pdf))
  is the origin of the FCM/DFCM + XOR scheme for scientific doubles. It works for smooth fields
  and fails here (§4) because weights are not a smooth field. **FCBench**
  ([arXiv 2312.10301](https://arxiv.org/pdf/2312.10301)) benchmarks the family.
- **Lossless compression of NN components in low-precision formats**
  ([arXiv 2508.19263](https://www.arxiv.org/pdf/2508.19263)) codes exponent and mantissa separately and
  reports up to 62 % for BF16. That figure was not verified here, and it does not match the
  6.93/7 measured on these models. It probably counts the exponent gain or uses a different baseline.
- An [embedding-compression paper (arXiv 2602.00079)](https://arxiv.org/pdf/2602.00079) puts the
  exponent-only ceiling for FP32 at about 1.33× for the same reason.
- **PTWM** ([GitHub tue-p8n/ptwm](https://github.com/tue-p8n/ptwm)) uses order-1 contexts that help
  for MX/NVFP4 *scale bytes*. Those are structured metadata, not mantissas.

---

## 🛠 What it means for AmaFloat

1. **There is no mantissa codec worth building.** The ceiling is 0.067 bit/weight (0.42 % of the model,
   ≈5 MB on Qwen3-0.6B and ≈7 MB on Qwen3.5-0.8B), and it costs an arithmetic decoder per weight.
2. **A cheap way to collect most of it:** 73 % of the gain is in m6. Huffman-coding the symbol
   `(sign, exponent, m6)` instead of `(sign, exponent)` would collect ~0.049 bit/weight with the same
   decoder structure (a 10-bit alphabet). The earlier context study showed that wider alphabets
   spill registers on sm_86 (exp8: ×0.87), so this is likely a net loss on the GPU. It was not tested
   in the engine.
3. **Fine-tune sets:** serving several fine-tunes of one base model could store **deltas against the
   base** (−2.3 bits per word). That is a separate product feature, not a single-model codec.
4. Exponent-side work (L limit, padding, see the context study) is still where the remaining percent lives.

---

## ▶️ Reproduce

```bash
uv venv ~/.cache/amaf-mant/venv && VIRTUAL_ENV=~/.cache/amaf-mant/venv uv pip install numpy numba
cd research/mantissa; P=~/.cache/amaf-mant/venv/bin/python
for M in Qwen3-0.6B Qwen3.5-0.8B; do
  $P exp1_condent.py    $M results/exp1_$M.jsonl     # conditional entropies + controls
  $P exp2_planes.py     $M results/exp2_$M.jsonl     # bit planes, inter-layer, duplicates
  $P exp3_predictors.py $M results/exp3_$M.jsonl     # FCM/DFCM/Lorenzo/XOR
  $P exp4_realcode.py   $M results/exp4_$M.jsonl     # real bit-exact coding
  SCR=/tmp $P exp5_misc.py $M results/exp5_$M.jsonl  # compressors, rounding, theory
  $P exp6_learned.py    $M results/exp6_$M.jsonl     # MLP, held-out layers
  $P exp7_lowrank_delta.py lowrank $M results/exp7lr_$M.jsonl
done
$P exp7_lowrank_delta.py delta results/exp7delta_Qwen3-0.6B.jsonl   # needs models/qwen3-0.6b-base
$P agg.py > results/summary.md
```

Model paths are set in `mlib.py` (`models/qwen3-0.6b`, `models/qwen3.5-0.8B`,
`models/qwen3-0.6b-base`). Exp 1/2/5 run on up to 8 M weights per tensor (the middle rows of the
embeddings). Exp 3 uses the first 4 M weights per tensor. Exp 4 covers every weight. Peak RAM is
about 4 GB per process.

## ⚠️ Limitations

- Two small models from one family. The conclusion rests on the mechanism (smooth density + rounding
  noise), so it should transfer, but it has not been checked on other families or on models trained in FP8.
- The adaptive coder resets per tensor (or per 8 M-weight chunk). Cross-tensor adaptation could save
  a few more thousandths.
- The MLP is small and trained on ~0.7 M samples. A larger model is not ruled out in principle, but
  the controls show nothing for it to learn: every context it uses is at chance on its own.
- The "plug-in" whole-word delta numbers in §8 are slightly optimistic, by about 0.05 bit (65 k symbols).
  The mantissa delta (6.616) is a real encoded size.
- The FP16-origin explanation for the vision-tower LSB is inferred from the bias size, not confirmed
  against the training pipeline.
