# In-depth experimental study of cross-layer dependencies of Qwen3.5-0.8B BF16 weights for lossless compression

> [!NOTE]
> **Updates:**
> - **Channel RMS profiles:** [CHANNEL_RMS_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/CHANNEL_RMS_STUDY.md) — **10.4851 bpw (34.47%)**.
> - **Energy concentration and outliers:** [OUTLIER_ENERGY_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/OUTLIER_ENERGY_STUDY.md) — **10.4823 bpw (34.49%)**.
> - **Joint coding of conjugate matrices (`Gate, Up, Down.T` + VQ64 EmpCDF):** [CONJUGATE_JOINT_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/CONJUGATE_JOINT_STUDY.md) — **10.44165 bpw (34.74%, 1 140 014 092 B)**, 452/452 verified bit-exactly by an independent decoder.
> - **Phase 17 — breaking 35% (`embed` + `D->G->U` + DeltaNet/FullAttn/ViT DAG + float32 Cauchy LUT + Sinkhorn):** [PHASE17_BREAKTHROUGH_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE17_BREAKTHROUGH_STUDY.md) — **10.39805 bpw (35.012%, 1 135 253 657 B)**, 452/452 verified bit-exactly by an independent C decoder (`SHA-256` 100%, `-4 760 435 B` vs Phase 16).
> - **Phase 18 — standalone archive + self-dictionary OMP + 2×2 patch-phase DAG:** [PHASE18_STANDALONE_OMP_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE18_STANDALONE_OMP_STUDY.md) — **10.26925 bpw (35.817%, 1 121 191 345 B by the actual file [qwen3.5-0.8B.p18.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p18.bin))**, 452/452 restored in a separate process by [18_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18_decode_verify.py) (`SHA-256` 100%, `-14 062 312 B` vs Phase 17).
> - **Phase 19 — cross-layer sliding dictionaries (`W=2`) + unified adaptive OLS-OMP + crossing 36%:** [PHASE19_CROSS_LAYER_ADAPTIVE_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE19_CROSS_LAYER_ADAPTIVE_STUDY.md) — **10.23430 bpw (36.036%, 1 117 376 030 B by the actual file [qwen3.5-0.8B.p19.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p19.bin))**, 452/452 restored in a separate process by [19_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/19_decode_verify.py) (`SHA-256` 100%, exact `EOF`, `171.5 s`, `RSS=858 MB`, `-3 815 315 B` vs Phase 18).
> - **Phase 20 — streaming 64-bit CDF + zero-overhead 2D block Cholesky (`ColChol`) + whitened IRLS OMP + `SortedGaps` + ViT `even_bias`:** [PHASE20_2D_CHOLESKY_IRLS_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE20_2D_CHOLESKY_IRLS_STUDY.md) — **10.19865 bpw (36.258%, 1 113 483 429 B by the actual file [qwen3.5-0.8B.p20.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p20.bin))**, 452/452 restored in a separate process by [20_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/20_decode_verify.py) (`SHA-256` 100%, exact `EOF`, `378.1 s`, `RSS=1130.2 MB`, `-3 892 601 B` vs Phase 19).
> - **Phase 21 — transferring AM20 to other models (Qwen3-0.6B/-Base, Qwen2.5-0.5B, LFM3-1.7B, Gemma-3-1B, Llama-3.2-1B) with fixed settings:** [PHASE21_CROSS_MODEL_TRANSFER_STUDY.md](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/PHASE21_CROSS_MODEL_TRANSFER_STUDY.md) — **35.71–35.94%** on all models, −4.5…−5.2% vs AmaFloat v1, all tensors restored by SHA-256 in a separate process with the source weights masked.

> [!NOTE]
> **Main conclusion of the study (written at Phase 6; later phases went further, see the updates above):**
> - **The >33% target is reached and verified bit-exactly on the whole model (452/452 BF16 tensors, SHA-256 100% match):**
>   the real C-rANS codec turned **1 746 872 384 B → 1 153 117 207 B** (**10.5617 bits/weight**, **33.99%** saving), **23.84 MB** (+1.36 pt) smaller than the current `.amaf` (`10.780 bpw`, `32.63%`).
> - **The ambitious ≥50% target (≤8.00 bits/weight) is mathematically unreachable** through cross-layer or structural dependencies of Qwen3.5-0.8B BF16 weights: the sign (`0.9999` bits) and the 7 mantissa bits (`6.9716` bits, of which `b3..b0` have entropy `0.9997..1.0000` bits/bit) are practically statistically independent both within a layer and across layers under any linear, subspace, permutation or non-linear neural predictor. Taking into account all cross-layer and structural patterns found at that stage (VQ on `embed_tokens`, channel heteroscedasticity, 2D/temporal predictors in `visual`, `layernorm` and `in_proj_a/b`), the information limit for the whole model was estimated at **~10.45–10.47 bpw (~34.6–34.7% saving)**.

---

## 1. Qwen3.5-0.8B architecture and basic bit anatomy (Phase 1)

The model (`model.safetensors-00001-of-00001.safetensors`) contains **488 tensors**, of which **452 are BF16** (**873 436 192** weights = **1 746 872 384 bytes**) and 36 are small F32 tensors (2 592 elements = 0.01 MB).

| Architecture block | Tensors | Parameters (BF16) | Share of model | Ideal `H(hi)+8` | `H(se)+CE(mant\|exp)` |
|---|---|---:|---:|---:|---:|
| **`lm_embed`** (`embed_tokens [248320, 1024]`, tied `lm_head`) | 1 | 254 279 680 | **29.11%** | 10.6867 bpw | 10.5001 bpw |
| **`lm_mlp`** (24 layers × `gate`, `up`, `down`) | 72 | 264 241 152 | **30.25%** | 10.7315 bpw | 10.5538 bpw |
| **`lm_linattn`** (18 Gated DeltaNet layers: `in_proj_qkv/z/a/b`, `out_proj`, `conv1d`, `dt_bias`) | 126 | 190 480 416 | **21.81%** | 10.7582 bpw | 10.6186 bpw |
| **`lm_fullattn`** (6 layers `3,7,11,15,19,23`: `q/k/v/o_proj`, `q/k_norm`) | 36 | 44 046 336 | **5.04%** | 10.7773 bpw | 10.6433 bpw |
| **`lm_norm`** (48 per-layer + 1 final RMSNorm) | 49 | 50 176 | 0.01% | 8.8668 bpw | 7.9107 bpw |
| **`model.visual`** (12 ViT blocks, `patch_embed`, `pos_embed`, `merger`) | 153 | 100 592 896 | **11.52%** | 10.6929 bpw | 10.5453 bpw |
| **`mtp`** (multi-token prediction: `fc` + `layers.0` + norms) | 15 | 20 451 328 | **2.34%** | 10.7852 bpw | 10.6464 bpw |
| **Whole model (weighted over 452 tensors)** | **452** | **873 436 192** | **100.00%** | **10.7236 bpw** | **10.5580 bpw** |

### Per-bit BF16 entropy (`b15..b0`) over the whole model

- **Sign `b15`:** `H = 0.9999` bits (`p1 ≈ 0.500`)
- **Exponent `b14..b7` (`exp8`):** `[0.0004, 0.0006, 0.0006, 0.0214, 0.9935, 0.9835, 0.9783, 0.9999]` (joint `H(exp8) = 2.6271` bits/weight)
- **Mantissa `b6..b0` (`mant7`):** `[0.9798, 0.9947, 0.9988, 0.9997, 1.0000, 1.0000, 0.9999]` (`H(mant7) = 6.9716` bits/weight)
- **Intra-weight coupling:** `H(u16) = 10.5555 bpw`, `H(sign, exp8) + CE_oot(mant7 | exp8) = 10.5580 bpw`.

> [!IMPORTANT]
> **Why `H(mant7) = 6.9716 < 7.000`?** Inside each exponent the values are not uniformly distributed (the density $\propto 2^{-e}(1+m/128)^{-(\nu+1)}$ decreases with the mantissa in the tails and is bell-shaped near zero), giving `~0.028 bpw` on `b6..b4`. The low bits `b3..b0` have entropy of exactly `1.0000` bits/bit (`b0_p1 = 0.5001` in the LM part).

---

## 2. Methodological finding: why a naive ULP residual breaks and how continuous CDF fixes it

In the first stages we used the bijective BF16 ordinal difference `ord(w_true) - ord(w_pred)`. It gave a **negative** gain (`-0.39 .. -1.48 bpw`) even with strong correlations ($r = 0.91$ in `conv1d`, $R^2 = 0.24$ for VQ on `embed_tokens`).

**Reason:** in BF16, ~126 unused exponents (~16 000 "dead" ULP codes on each side of zero) lie between `+0.0` and typical weights `~1e-4`. When the sign of the prediction `w_pred` differs from the sign of `w_true`, the `ord` difference jumps across `~32 000` dead codes and blows up the residual entropy.

**Solution (Phase 5B):** **continuous-CDF bin-integral lossless coding** — every finite BF16 code $u$ gets an exact interval $[a_u, b_u] \subset \mathbb{R}$, and its exact lossless probability under a continuous forecast $(\hat{w}, \sigma, \nu)$ is:
$$P(u \mid \hat{w}, \sigma) = (1 - \varepsilon)\bigl[F_\nu((b_u - \hat{w})/\sigma) - F_\nu((a_u - \hat{w})/\sigma)\bigr] + \frac{\varepsilon}{65536}, \quad \sum_{u=0}^{65535} P(u) = 1.$$
This immediately moved several hypotheses (`embed_tokens` VQ, `in_proj_b`, `Git Re-Basin`, `down_proj` channel scales) from deeply negative to an honest, statistically significant positive.

---

## 3. Summary of all tested hypotheses (positive and negative)

All estimates are on held-out (`out-of-sample`) slices, counting the full cost of predictors, matrices, codebooks, permutations and frequency tables.

| ID | Hypothesis and scope | Base (bpw) | Held-out (bpw) | Overhead (bpw) | Net gain | Status |
|---|---|---:|---:|---:|---:|---|
| **P1** | Replace `H(hi)+8` with `H(sign, exp8) + CE(mant7\|exp8)` (whole model) | 10.780 | 10.558 | 0.000 | **+0.222 bpw** | **Success** |
| **P2-lin** | Coordinate-wise linear regression $W_B \approx \alpha W_A + \beta$ (MLP, LinAttn, FullAttn, ViT, MTP) | 10.56–10.65 | `R² ≈ 0.000` | 0.000 | **≤ 0.000 bpw** | **Failure** |
| **P2-gauss** | Multi-layer Gaussian ceiling (24 MLP / 18 LinAttn / 6 FullAttn / 12 ViT layers) | 10.56 | — | 0.000 | **0.0000–0.0018** | **Failure** |
| **P2-ln** | Cross-layer AR on `layernorm` (`L11 -> L12`, $r = 0.9905$) with CDF (Phase 5B) | 9.224 | 5.981 | ~0.01 | **+3.242 bpw** | **Success** (0.01% of model) |
| **P2-ab** | Cross-layer regression of `in_proj_b` (`L12 -> L13`, $r = 0.5444$) with CDF (Phase 5B) | 10.653 | 10.551 | ~0.00 | **+0.103 bpw** | **Success** (0.03% of model) |
| **P3-op** | Matrix operators $W_B \approx W_A M$ ($r \in \{32..1024\}$) on held-out rows | 10.58 | `R²_oot < 0` | 1.27–4.00 | **-1.27..-1.60** | **Failure** |
| **P3-perm** | MLP neuron + sign alignment (Git Re-Basin, `L22 -> L23`) with CDF (Phase 5B) | 10.572 | 10.525 | 0.0039 | **+0.043 bpw** | **Marginal** |
| **P3-klt** | Shared channel KLT basis (`L0..11 -> L12..23`, `gate_proj`) on top of channel scaling | 10.58 | — | — | **+0.005 bpw** | **Failure** |
| **P4-nn** | GPU MLP (values, exponents, individual bits `b15, b6, b3, b0`) | 10.58 | `R²_te < 0` | 0.000 | **0.0000 bpb** (bits) | **Failure** |
| **P5B-het-qkv** | Heteroscedastic row+column scale $\sigma_{i,j}$ with CDF (`L12.in_proj_qkv`) | 10.667 | 10.518 | 0.018 | **+0.131 bpw** | **Success** |
| **P5B-het-dp** | `down_proj` channel scale from the previous layer ($R^2_{\text{oot}} = 0.9855$) with CDF | 10.645 | 10.554 | ~0.00 | **+0.091 bpw** | **Success** |
| **P5B-emb-dup** | Exact deduplication of **266 rows** in `embed_tokens` (IDs 177..248319) | 10.500 | 10.498 | 0.0002 | **+0.011 bpw** (per tensor) | **Success** (29.1% of model) |
| **P5B-emb-vq** | VQ `K=64` on `embed_tokens` with **CDF** (evaluated on 16k held-out rows) | 10.504 | 10.337 | 0.010 | **+0.157 bpw** | **Success** (29.1% of model) |
| **P5B-emb-svd** | Low-rank SVD of `embed_tokens` (`r=64, 128, 256`) with CDF | 10.504 | 10.00–10.24 | 1.00–4.02 | **-0.74..-3.52** | **Failure** |
| **P5B-pos** | 2D spatial AR (`left, top, topleft`) on `visual.pos_embed [48,48,768]` with CDF | 10.767 | 7.739 | ~0.00 | **+3.029 bpw** | **Success** (0.20% of model) |
| **P5B-patch** | Temporal predictor `t0 -> t1` (`r=0.931`) on `visual.patch_embed` with CDF | 10.864 (`t1`) | 9.445 (`t1`) | ~0.00 | **+1.419 bpw** (`t1`) | **Success** (0.14% of model) |
| **P5B-conv1d** | Causal AR over the taps of `linear_attn.conv1d` with CDF | 13.067 | 13.362 | ~0.00 | **-0.295 bpw** | **Failure** |
| **P6-verified** | **Full real C-rANS codec (all 452 tensors, SHA-256 452/452)** | **10.780** | **10.5617** | counted | **+0.218 bpw** | **Verified** |

---

## 4. Key scientific findings about the structure of Qwen3.5-0.8B weights

1. **Residual stream and channel heteroscedasticity ($r = 0.98 - 0.996$):**
   Unlike the weight values themselves (practically orthogonal/uncorrelated across layers), **the RMS profiles of residual-stream channels (`d=1024`) are strongly correlated across the whole depth of the model**: for `mlp.down_proj` the correlation of adjacent layers reaches `0.98–0.996` (mean off-diagonal over all 24 layers `0.7805`), and cross-layer prediction of the channel scale gives $R^2_{\text{oot}} = 0.9855$ and a real gain of `+0.091 bpw` at zero cost for column scales. In `linear_attn.in_proj_qkv` the row-column scale gives `+0.131 bpw`.
2. **Anatomy of `embed_tokens` (`29.11%` of the whole model):**
   - The `[248320, 1024]` matrix has an effective rank of only **370.2 out of 1024**, contains **266 exact duplicate rows** (in the ID range `177..248319` — unused/reserved tokens) and right singular vectors that noticeably overlap with the output subspace of layer 23 (`mean_cos = 0.309`).
   - The 1-NN cosine similarity over 12 000 random rows has a median of `0.631` (90th percentile `0.775`, only `0.59%` of pairs > `0.9`). Yet VQ with only `K=64` centroids combined with CDF gives **+0.157 bpw** of net saving on the whole `embed_tokens`.
3. **Forensics of the vision encoder (`model.visual`, `11.52%` of the model):**
   - Unlike the language part (where the lowest mantissa bit is strictly uniform: `b0_p1 = 0.5001`), **all** vision layers show a systematic shift of `b0` towards `0`: `vis_attn_qkv` (`0.4613`), `vis_attn_proj` (`0.4636`), `vis_mlp_fc1/fc2` (`0.477–0.478`), `vis_patch_embed` (`0.4667`). This is the typical trace of training/conversion through FP16 with round-to-nearest-even.
   - `visual.pos_embed` (`[48, 48, 768]`) has strong 2D spatial smoothness ($r_x = 0.9847$, $r_y = 0.9855$), lowering the bitrate to **8.6972 bpw** in the real C-rANS (and to **7.739 bpw** with 2D AR + CDF).
   - `visual.patch_embed.proj` (`[768, 3, 2, 16, 16]`) has a high temporal correlation between frames `t=0` and `t=1` ($r = 0.9308$).
4. **2D FFT peaks (`q_proj`, `embed_tokens`):**
   The high peak-to-mean ratio of the 2D FFT (`427.85x` in `q_proj`, `302.81x` in `embed_tokens`) is partly caused by row/column means (`ky=0` bands); after subtracting them a structured spectrum remains at `kx=51` in `q_proj` (`195.66x`) — but its amplitude is not enough to compress mantissas, since most of the energy stays as uniform noise in `b3..b0`.
5. **Information-theoretic limit for the 50% target (≤8.00 bpw):**
   - The sign (`1.000` bit) and the low 4 mantissa bits (`4.000` bits) give **5.000 bits** of practically pure noise (GPU predictors gained `0.0000` bits/bit), the top 3 mantissa bits (`b6..b4`) carry another `~2.97` bits, and the exponent `exp8` `~2.55–2.63` bits.
   - The total conditional entropy under any tested cross-layer predictor never dropped below **~10.45 bpw** (~34.7% compression) at this stage. Reaching 50% (8.00 bpw) losslessly would require guessing not only the whole exponent and sign but also ~2.5 mantissa bits of every weight — which contradicts the measured entropy and the statistical independence of weights across layers.

---

## 5. Bit-exact verification of the whole model (Phase 6)

A fast C codec `fast_rans.c` (`libfast_rans.so`, 32-bit rANS, $M=16384$) was implemented with streaming chunking (`<=4M` elements), bit-exact comparison of every chunk and a **SHA-256 check of all 452/452 BF16 tensors** (including all frequency tables, headers, the `embed_tokens` duplicate bitmask and predictor metadata):

| Variant | Size (bytes) | Bits/weight (bpw) | Saving vs BF16 | Verification |
|---|---:|---:|---:|---|
| Raw BF16 (`.safetensors`) | 1 746 872 384 | 16.0000 | 0.00% | reference |
| AmaFloat `.amaf` v1 (current) | ~1 176 955 268 | 10.7800 | 32.63% | SHA-256 |
| AmaFloat v1 ideal `H(hi)+8` | — | 10.7236 | 32.98% | entropy |
| **Our verified C-rANS codec** | **1 153 117 207** | **10.5617** | **33.99%** | **452/452 SHA-256 OK** |
| *Ceiling estimate with CDF-VQ (`embed_tokens`) + channel scales* | *~1 141 000 000* | *~10.45* | *~34.7%* | *out-of-sample CDF* |

### Key verified C-rANS components:
- `embed_tokens` (254.28M): **10.4981 bpw** (`34.39%` saving, 266 duplicates removed, SHA-256 OK)
- `lm_mlp_up` (88.08M): **10.5269 bpw** (`34.21%`)
- `vis_mlp_fc1/fc2` (56.67M): **10.5528–10.5593 bpw** (`34.00–34.05%`)
- `lm_mlp_down` (88.08M): **10.5708 bpw** (`33.93%`)
- `lm_mlp_gate` (88.08M): **10.5911 bpw** (`33.81%`)
- `lm_linattn_in_proj_qkv` (113.25M): **10.6099 bpw** (`33.69%`)
- `visual.pos_embed` (1.77M): **8.6972 bpw** (`45.64%`, 2D left ULP + class+suffix C-rANS, SHA-256 OK)
- `visual.patch_embed.proj` (1.18M): **10.6818 bpw** (`33.24%`, `t0 -> t1` + class+suffix C-rANS, SHA-256 OK)

---

## 6. Reproduction and artifacts

All scripts and raw results live in `research/interlayer-bf16/`:
- [scripts/common.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/common.py) — basic utilities, the `bf16_to_ord` bijection, rANS, logger.
- [scripts/fast_rans.c](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/fast_rans.c) — C99 rANS core.
- [scripts/01_inventory_baseline.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/01_inventory_baseline.py) → [results/phase1_inventory.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase1_inventory.json)
- [scripts/02_direct_interlayer_scan.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/02_direct_interlayer_scan.py) → [results/phase2_interlayer_scan.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase2_interlayer_scan.json)
- [scripts/03_subspace_alignment.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/03_subspace_alignment.py) → [results/phase3_subspace_alignment.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase3_subspace_alignment.json)
- [scripts/04_nonlinear_and_bitlevel.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/04_nonlinear_and_bitlevel.py) → [results/phase4_nonlinear_bitlevel.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase4_nonlinear_bitlevel.json)
- [scripts/05_special_structures.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/05_special_structures.py) → [results/phase5_special_structures.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase5_special_structures.json)
- [scripts/05b_deep_forensics_and_cdf.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/05b_deep_forensics_and_cdf.py) → [results/phase5b_deep_forensics.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase5b_deep_forensics.json)
- [scripts/06_deep_dive_and_codec.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/06_deep_dive_and_codec.py) → [results/phase6_codec_verification.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase6_codec_verification.json)
- Log of all experiments: [results/experiments.jsonl](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/experiments.jsonl)
