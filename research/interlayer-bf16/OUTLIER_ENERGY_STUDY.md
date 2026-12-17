# Energy concentration and abnormally large weights inside the channels of Qwen3.5-0.8B

> [!NOTE]
> **Headline number (452/452 BF16 tensors verified bit-exactly):**
> **34.49% compression** (**`10.4823` bits/weight**, **`1 144 456 465` bytes** instead of `1 746 872 384` bytes).
> Evolution: AmaFloat `.amaf` (`32.63%`, `10.7800 bpw`) → Phase 6 (`33.99%`, `10.5617 bpw`) → Phase 10 (`34.47%`, `10.4851 bpw`) → **Phase 13 (`34.49%`, `10.4823 bpw`)**, an extra **−301 521 bytes** over Phase 10 and **−32.50 MB** over `.amaf`.

---

## 1. Anatomy of energy concentration and abnormally large weights (Phase 11)

[11_outlier_energy_anatomy.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/11_outlier_energy_anatomy.py) studied the distribution of the energy $\sum w^2$, spatial localisation, coordinate co-occurrence and the bit structure of outliers (`|w| > 4·MAD`):

1. **Row concentration and the dominance of `Row 0`:**
   - In the readers (`in_proj_qkv`, `q_proj`, `gate_proj`, `in_proj_z`) **42.1% to 49.6%** of all top-0.1% largest weights sit in just **1% of the rows**!
   - In all three residual-stream writers (`down_proj`, `o_proj`, `out_proj`) the dominant outlier channel is **row `0`** (`dominant_row_id = 0`), while the top 1% of weights carry `11.1–12.7%` of the matrix energy (`18.0%` in `gate_proj`).
2. **Intra-layer coordinate coupling of outliers:**
   - Abnormally large weights in functionally related matrices appear at **the same coordinates `(i, c)`** dozens of times more often than chance:
     - `L23.gate -> up`: **lift = 99.7×** on the top 0.1% (5.81× on the top 1%)
     - `L23.gate -> down.T`: **lift = 56.4×** on the top 0.1%
     - `L0.linV -> Z`: **lift = 48.6×** (in `L12.linV -> Z` `sign_both = 0.290` — sign anti-correlation!)
     - `L22.linZ -> out.T`: **lift = 45.3×**
   - Since these are `0.1%–1%` of weights, their contribution to the conditional exponent entropy is `0.0002–0.0022 bpw`.
3. **Bit structure of outliers (`|w| > 4σ`) vs the bulk (`≤ 4σ`):**
   - The entropy `H(u16)` of the outliers themselves is clearly lower: **`5.84–7.84 bpw`** vs **`10.49–10.65 bpw`** for the bulk (outliers occupy only the 1–2 top exponents).
   - The main side effect of outliers on compression is a **distorted `L2 RMS` estimate**: rare spikes inflate `L2 RMS` relative to the robust scale of the bulk (`L2/MedScale` up to **3.41×** in `out_proj`, **2.45×** in `in_proj_qkv`, **1.93×** in `gate_proj`), shifting the octave context `k` and the phase `phi` for millions of ordinary weights.

---

## 2. Testing lossless hypotheses (Phase 12)

In [12_outlier_and_robust_scale_hypotheses.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/12_outlier_and_robust_scale_hypotheses.py) every hypothesis was tested with a real C-rANS, counting all metadata bytes and frequency tables:

1. **Robust scale estimate (`L1 mean(|w|)` and `geom_mean`) vs `L2 RMS` — SUCCESS:**
   - Replacing `L2 RMS` with **`L1 mean(|w|)`** (or the geometric mean) inside `dual_shift_phi8` consistently improves compression on all dense LM matrices (`gate_proj`: `10.5353 -> 10.5313`, `q_proj`: `10.5329 -> 10.5278`, `in_proj_qkv`: `10.5377 -> 10.5347`, `out_proj`: `10.5492 -> 10.5471`, `o_proj`: `10.5393 -> 10.5370`, `down_proj`: `10.5133 -> 10.5124`).
2. **Separating the top 0.5% outliers explicitly (`sparse_out05pct`) — NEGATIVE:**
   - Compressing the position bitmask of `0.5%` of weights costs `~0.045 bpw` (`H(0.005) = 0.0454` bits/weight), more than the gain from cleaning the remainder (net loss `+0.007..+0.025 bpw`).
3. **Sub-blocks of 256 (`block256_geom_phi8`) — NEGATIVE:**
   - The overhead of the 256-element block scales outweighs the local gain (`+0.03..+0.11 bpw` worse than `dual_shift_phi8`).
4. **Two-axis scale and 16 mantissa contexts on `embed_tokens` — NEGATIVE; adaptive `m4/m8` — SUCCESS:**
   - 16 mantissa contexts per each of the 1024 columns add ~4.2 MB of tables (`10.3788 -> 10.4416 bpw`), while the adaptive per-column choice `min(m4, m8)` saves tables and improves `embed_tokens` to **`10.3967 bpw`**.

---

## 3. Full 452/452 verification and exhaustion of the direction (Phase 13)

[13_full_model_outlier_codec_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/13_full_model_outlier_codec_verify.py) combined `L1 dual_shift_phi8` (on 198 matrices) with compact tables of active symbols, the adaptive `m4/m8` per-channel C-rANS on `embed_tokens` (with 266 duplicate rows removed) and dedicated codecs (`visual.pos_embed`, `visual.patch_embed`, `layernorm`).

- **Result:** **452/452 BF16 tensors verified bit-exactly** (`1 144 456 465 B` = **`10.4823 bpw`**, **`34.49%` saving**).
- The remaining ~10.48 bpw split into `~2.55 bpw` (conditional exponent) + `~1.00 bpw` (sign) + `~6.93 bpw` (mantissa `mant7 | exp8`), which practically matches the empirical limit of independent channels and shows that this direction is exhausted.

## Artifacts
- [scripts/11_outlier_energy_anatomy.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/11_outlier_energy_anatomy.py) → [results/phase11_outlier_anatomy.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase11_outlier_anatomy.json)
- [scripts/12_outlier_and_robust_scale_hypotheses.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/12_outlier_and_robust_scale_hypotheses.py) → [results/phase12_outlier_hypotheses.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase12_outlier_hypotheses.json)
- [scripts/13_full_model_outlier_codec_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/13_full_model_outlier_codec_verify.py) → [results/phase13_full_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase13_full_verified.json)
