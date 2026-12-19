# 🧭 Sign maps: local formulas for the sign bit (LFM3-1.7B)

**Question.** A sign heatmap of `embed_tokens` (black = negative, white = positive) is not uniform
noise to the eye: there is a sharp "barcode" line, vertical streaks, and bands that lean white.
**Hypothesis:** if each local region of the map follows a formula that reproduces its signs, only
the formulas (plus their exceptions) need to be stored. How much the compression gains depends on
how many such regions exist and how exact the formulas are.

> [!TIP]
> **The structure is real, and some of it was not known before. In bytes it is small.**
> About **14 MB** of the 3 457 635 448 B model (~0.4 %) can be predicted. That is about 70 M sign
> bits saved: on average **0.90 bit per sign instead of 1**, which is like guessing about 68 % of
> signs right instead of 50 %. It also includes 3 788 embedding rows that collapse onto one vector.
> The ceiling is low for a simple reason: the sign is 1 bit of 16. Even a perfect sign predictor
> would save at most 6.25 % of a BF16 file.
>
> Two findings are new for the project:
> 1. **The unused vocabulary tail is one big attractor block.** 3 100 padding rows plus 821
>    untrained in-vocabulary rows all equal the barcode vector to within a few ULP.
> 2. **Signs are predictable across tensors, not within them.** Column *i* of `w2` matches the signs
>    of row *i* of `w3` (the same FFN neuron) up to 80 %. Inside any single layer matrix, every
>    local formula we tried costs exactly 1.000 bit/sign.

[Map](#-what-the-map-shows) · [Embedding](#-embedding) · [Layers](#-layer-matrices) · [Cross-tensor](#-cross-tensor-formulas) · [Totals](#-totals) · [Negative results](#-what-is-not-there) · [Method](#-method) · [Reproduce](#-reproduce) · [Next](#-next)

---

## 🗺️ What the map shows

![Sign map, rows 0–511 of embed_tokens](assets/signmap_rows0-511.png)

*Rows 0–511 × all 2048 columns, 1 pixel per weight (rendered by the user's SignMap tool).*

To measure each row against the barcode, we computed the share of its signs that match row 190,
straight from the PNG:

| Rows | Agreement with row 190 | Reading |
|---|---|---|
| 133, 134, 186–196 | **1.00** | the barcode: one vector repeated |
| ~136–230 | 0.55–0.72 | a "shadow": neighbours lean towards the same vector |
| 8–100, 264–511 | 0.35–0.45 | **anti**-aligned: the vertical streaks are the inverted barcode |
| 104–132, 231–263 | ≈ 0.50 | blocks that do not see this direction at all |

So one shared direction **v** drives the signs of the whole embedding, with a different polarity for
each group of tokens (+v, −v or none).

## 🔤 Embedding

### The barcode and the tail are one attractor

The barcode rows are byte tokens that cannot occur in valid UTF-8 (`À Á õ ö … ÿ`, i.e. `0xC0 0xC1
0xF5–0xFF`). They never get a direct training signal, so they converge onto one vector: scale
1.0000 against row 190, relative residual 0.2–0.6 %. Only 18–48 % of their values are bit-identical
to row 190; the rest differ by ±1–2 ULP. That is why a plain duplicate-row search finds **0 duplicates**.

The same vector fills the unused tail of the matrix. The tokenizer has 125 033 ids but the matrix has
128 000 rows. Rows 124 900–128 000 have cosine **0.99998** with the barcode vector and 99.4 % sign
agreement with the tail mean. Including untrained rows inside the real vocabulary, **3 788 rows**
are attractor rows (821 of them below id 125 033).

![Rows 124700–125211: real tokens above, special tokens, then the attractor tail](assets/tail_attractor_rows.png)

*Rows 124 700–125 211. Trained tokens at the top, a thin band of special tokens (`<|im_end|>` is
row 124 900), then thousands of copies of the same barcode.*

Coded as a per-column median vector plus an ULP delta per value (adaptive, side info counted):

| Coding of the 3 788 attractor rows (15.5 MB raw) | bits/value | size |
|---|---|---|
| typical per-number coder (≈ 34.4 % family) | ≈ 10.5 | 10.18 MB |
| v + ULP delta, one global table | 3.41 | 3.68 MB |
| **v + ULP delta, per-column tables** | **3.06** | **3.35 MB** (−6.8 MB) |

ULP delta quantiles: median 1, 90 % ≤ 7, 99 % ≤ 76. A few values flip sign and are escaped.

### Vertical streaks: column bias that drifts along the vocabulary

![Rows 90000–90511](assets/vocab_90000_column_drift.png)

*Rows 90 000–90 511. The "white lines" are columns where one sign dominates for a stretch of tokens.*

The streaks are **lines, not squares**: a column keeps a bias over a range of token ids, and the
bias changes slowly along the vocabulary. An adaptive per-column estimate with exponential
forgetting fits this best. Sign cost of the full 128 000 × 2048 embedding:

| Formula for the sign | bits/sign |
|---|---|
| none | 1.0000 |
| column bias, whole tensor | 0.9535 |
| column bias, forgetting 0.8 (≈ 5 rows) | 0.9908 |
| column bias, forgetting 0.95 (≈ 20 rows) | 0.9424 |
| **column bias, forgetting 0.99 (≈ 100 rows)** | **0.9289** |
| column bias, forgetting 0.999 (≈ 1 000 rows) | 0.9302 |
| row class (projection on v, 16 classes, 4 b/row side) × column | 0.9033 |
| **logistic mix of all of the above + row templates + column partners** | **0.9012** (incl. 0.0073 side) |

A tile map of the mixed cost (64 × 64 tiles) shows where the structure lives:

| Token-id range | bits/sign (row-band mean) |
|---|---|
| 0 – ~63 000 | 0.96–0.97 |
| ~64 000 – 124 800 | **0.75–0.93** (bands at ~67 000, ~87 000, ~106 000, ~115 000 reach 0.70–0.79) |
| 124 860 – 128 000 | **≈ 0.00** (the attractor tail) |

38 % of tiles cost < 0.9 bit/sign, 2.5 % cost < 0.5. The second half of the vocabulary (later, rarer
merges) is clearly closer to the shared direction than the first half.

## 🧱 Layer matrices

The same mixer (column bias with 5 forgetting rates, row class, best-of-128 previous row template,
causal best column partner, per-quality-bucket mixing weights) on five layer matrices, in **both
orientations** (rows as lines and columns as lines):

| Tensor | rows-as-lines | columns-as-lines |
|---|---|---|
| L0 `conv.in_proj` 6144×2048 | 1.0036 | 1.0001 |
| L0 `feed_forward.w1` 7680×2048 | 1.0007 | 1.0025 |
| L12 `feed_forward.w2` 2048×7680 | 1.0015 | 1.0073 |
| L23 `feed_forward.w3` 7680×2048 | 1.0059 | 1.0007 |

No tile under 0.9 bit/sign, no row-template hits. Inside one layer matrix, the sign map really is
unpredictable with these formula families (values > 1 are the price of the side info).

## 🔗 Cross-tensor formulas

FFN neuron *i* is row *i* of `w1` and `w3` and column *i* of `w2`, and all three live in the same
2048-dim hidden space. Per-neuron sign agreement between those vectors:

| Pair (per neuron) | mean \|a − 0.5\| | max \|a − 0.5\| |
|---|---|---|
| `w3[i,:]` ~ `w2[:,i]` | 0.05–0.14 | **0.33** |
| `w1[i,:]` ~ `w2[:,i]` | 0.04–0.06 | 0.30 |
| `w1[i,:]` ~ `w3[i,:]` | 0.01–0.04 | 0.34 |
| `w1⊙w3` ~ `w2` | 0.009 | 0.05 |

Formula used for coding: the sign of the target element is predicted from the aligned predictor
element's sign. Each row gets its polarity (1 bit) and a strength bucket (3 bits) as side info, and
the context also includes the exponent buckets of the target and the predictor. Every layer was coded:

| Formula | bits/sign | signs | saves |
|---|---|---|---|
| **`w2` ← `w3`, `w1`** | **0.9022** | 377.5 M | **4.62 MB** |
| `w2` ← `w3` | 0.9160 | 377.5 M | 3.96 MB |
| conv `out_proj`ᵀ ← `in_proj` x, B chunks | 0.9368 | 54.5 M | 0.43 MB |
| attn `o_proj`ᵀ ← `v_proj` (GQA-aligned: q head h ↔ kv head h/4) | 0.9485 | 46.1 M | 0.30 MB |
| conv `in_proj` C ← B | 0.9853 | 54.5 M | 0.10 MB |
| `w1` ← `w3` | 0.9954 | 377.5 M | 0.22 MB |

**Reading the numbers**
- 📉 The `w2 ← w3` link is strongest early: layers 0–4 reach **0.81–0.86** bit/sign. It fades with depth to 0.95–0.99 in layers 17–23.
- 🧠 Our reading: `w3` (up projection) and `w2` (down projection) of one neuron write to and read from the same directions, so their signs align. `w1` (gate) adds a little on top.
- 🚫 This is invisible to any per-tensor coder, which is why the bit-budget study saw the sign as pure 1.000-bit noise.

## 🧮 Totals

| Source | saves |
|---|---|
| Embedding attractor rows (full values) | 6.8 MB |
| Embedding signs, other rows (column drift + row class) | ≈ 3 MB |
| FFN `w2` signs from `w3`, `w1` | 4.6 MB |
| conv + attention signs | 0.7 MB |
| **Total** | **≈ 14–15 MB (~0.4 % of the file)** |

These are **estimates** (adaptive KT code lengths with all side info counted), not a working codec.
The embedding numbers overlap a little: attractor rows are also cheap in the sign mixer.

## 🙅 What is not there

- **Bit-identical duplicate rows**: none. Attractor rows differ by ULPs.
- **Horizontal sign context** (left neighbour in a row): 49.98 % agreement, independent.
- **Square tiles** as the unit of structure: the embedding structure runs along columns over token
  ranges (lines). Fixed 512-row blocks × column (0.933) lose to adaptive forgetting (0.929).
- **Any local formula inside a layer matrix**: ≈ 1.000 bit/sign in both orientations (see above).
- **Cross-tensor exponents**: predicting the `w2` exponent from the aligned `w3`/`w1` exponents gains
  ≤ 0.017 bit, and with two predictors it is *worse* (context dilution): 2.559 → 2.541 → 2.572 at L0.
  Signs align across tensors, magnitudes do not.

## ⚙️ Method

- **Cost measure.** Adaptive Krichevsky–Trofimov code length, Σ log Γ form (exactly what an adaptive
  arithmetic coder pays, independent of order), plus all side info: row classes, template indices,
  polarity and strength buckets, stored vectors and row ids.
- **Sign mixer** (`03_sign_mixer.py`). Rows are coded in order. Inputs: per-column adaptive
  probabilities with forgetting 0.8/0.95/0.99/0.999/1.0; a row class × column table; the best of the
  previous 128 rows as a template (index, inversion and quality as side info); a causal column
  partner chosen from the previous 512-row block (no side info); a bias. These are combined by online
  logistic mixing, with weights selected by template quality. Bits are accumulated into a 64×64 tile map.
- **Row class.** Projection of each row on the global sign-mean pattern (or on the barcode vector),
  cut into 16 quantile classes.

## 🔁 Reproduce

> [!WARNING]
> These scripts load whole tensors. Run them in a memory-capped unit. An uncapped run of an early
> version (whole-matrix `np.unique` + int64 copies, ~6 GB) took down the terminal through systemd-oomd.

```bash
cap() { systemd-run --user --collect --wait -q -p MemoryMax=3G -p MemorySwapMax=0 -p Nice=19 \
        -p WorkingDirectory=$PWD bash -c "$*"; }
py="uv run -q --with numpy --with scipy --with pillow python -I"
cap "$py research/signs/01_baseline_contexts.py  > research/signs/out/01.log 2>&1"   # dup rows, sign/exp contexts
cap "$py research/signs/02_barcode_rows.py       > research/signs/out/02.log 2>&1"   # barcode rows vs v, id-block contexts
cap "$py research/signs/03_sign_mixer.py model.embed_tokens.weight emb > research/signs/out/03.log 2>&1"
cap "$py research/signs/03_sign_mixer.py model.layers.0.feed_forward.w1.weight T l0w1_T > research/signs/out/03b.log 2>&1"
cap "$py research/signs/04_tail_inspect.py       > research/signs/out/04.log 2>&1"   # tail tokens, window PNGs
cap "$py research/signs/05_attractor_cost.py     > research/signs/out/05.log 2>&1"   # v + ULP delta cost
cap "$py research/signs/06_ffn_sign_agreement.py > research/signs/out/06.log 2>&1"   # per-neuron agreement
cap "$py research/signs/07_cross_tensor_signs.py > research/signs/out/07.log 2>&1"   # all 24 layers, totals
cap "$py research/signs/08_cross_tensor_exponent.py > research/signs/out/08.log 2>&1"
```

Create `research/signs/out/` first. The model path defaults to `models/lfm3-1.7b`; override it with
`LFM3_DIR`. The embedding mixer takes about 40 s and the cross-tensor pass a few minutes on CPU.

## ⏭️ Next

- **Mantissa maps.** The sign is 1 of 16 bits, so the same "formula per region" idea pays off far more
  on the top mantissa bits, if they have visible structure. The user is building mantissa heatmaps.
- **Real codec.** Add the aligned-`w3` sign context and the attractor-row mode to the bit-budget CM
  coder (`research/bitbudget`, 34.43 %) and measure a bit-exact file size.
- **Other models.** Check whether `w2 ← w3` sign alignment holds in Qwen3.5 and other SwiGLU models.
