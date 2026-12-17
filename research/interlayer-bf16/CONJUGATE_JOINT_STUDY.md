# Joint lossless coding of conjugate matrices (`Gate`, `Up`, `Down.T`, Attention, ViT) in Qwen3.5-0.8B

> [!NOTE]
> **Headline number (452/452 BF16 tensors verified bit-exactly by an independent decoder):**
> **34.74% compression** (**`10.4416` bits/weight**, **`1 140 014 092` bytes** instead of the `1 746 872 384` bytes of raw BF16).
> The `34.7%` target is beaten: an extra **−4 442 373 bytes (−4.44 MB)** over Phase 13 (`34.49%`, `10.4823 bpw`) and **−36 941 177 bytes (−36.94 MB)** over AmaFloat `.amaf` (`32.63%`, `10.7800 bpw`).

---

## 1. Discovery of per-neuron conjugate dependence (Phase 14)

Earlier the global correlation between `Gate`, `Up` and `Down.T` looked like zero (`r ≈ 0.000`) only because different neurons `i ∈ [0..3583]` have **opposite signs** of co-direction, which cancel out when averaged over the matrix.

[14_mlp_conjugate_24layers.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/14_mlp_conjugate_24layers.py), on all 24 LM layers (checked strictly out-of-sample: coefficients fitted on columns `0:512`, evaluated on `512:1024`), found:

1. **The dependence holds on ordinary weights (`bulk ≤ 2σ`, ~79.3% of the matrix) AFTER removing row and column scales (`dual-norm`):**
   - `r_aligned(G, D)` on ordinary weights: `+0.075` (L0) → `+0.143` (L6) → `+0.156` (L12) → **`+0.259` (L23)**.
   - `r_aligned(U, D)` on ordinary weights: **`+0.306` (L0)** → `+0.289` (L6) → `+0.219` (L12) → **`+0.250` (L23)**.
   - Sign agreement of `b15` on ordinary weights reaches **`0.5920`** (L23), giving **`+0.0460` bits/weight** on the sign alone!
   - Meanwhile the mantissa bits `b6, b4, b0` individually stay at `~0.0000 bpb`, so the gain is realised through the **continuous conditional distribution $P(w_B \mid \hat{\mu}_{i,c}, \hat{\sigma}_{i,c})$**, which compresses the sign, the exponent and the top mantissa bits at once.
2. **Optimal orders and magnitudes across the model (out-of-sample, bpw):**
   - **LM MLP (24 layers):** optimal order `U -> G -> D` (`Down.T | Gate, Up` gives on average **`+0.1475 bpw`** across all 24 layers, up to `+0.2230 bpw` on L23).
   - **LM LinearAttn (18 layers):** `K | Q` = **`+0.0787 bpw`**, `Z | V` = `+0.0340 bpw`, `O.T | V, Z` = **`+0.1264 bpw`**.
   - **LM FullAttn (6 layers):** `O.T | Qh, Qgate` = `+0.0307 bpw`.
   - **Visual ViT (12 blocks):** `fc2.T | fc1` = **`+0.1345 bpw`**, `proj.T | V` = **`+0.1870 bpw`**.

---

## 2. Modelling conditional distributions (Phase 15)

[15_conditional_dist_modeling.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/15_conditional_dist_modeling.py) measured the exact cross-entropy (over all 65,536 BF16 bins, out-of-sample `512:1024`) of several models of the conditional distribution $P(w_B \mid \text{decoded } A)$:

| Target | Single-tensor `EmpCDF` | Per-neuron mean + `EmpCDF` | + Heteroscedastic scale | Net gain (with coefficients) |
|---|---:|---:|---:|---:|
| `L0.down_proj \| G, U` | 10.4715 | 10.3252 | 10.3254 | **+0.1149 bpw** |
| `L6.down_proj \| G, U` | 10.4826 | 10.3177 | 10.3173 | **+0.1340 bpw** |
| `L12.down_proj \| G, U` | 10.4766 | 10.3501 | 10.3492 | **+0.0961 bpw** |
| `L23.down_proj \| G, U` | 10.4763 | 10.2511 | 10.2508 | **+0.1943 bpw** |
| `L12.lin.K \| Q` | 10.4832 | 10.3767 | 10.3765 | **+0.0911 bpw** |
| `L12.lin.O.T \| V, Z` | 10.4894 | 10.4340 | 10.4333 | **+0.0249 bpw** |
| `vis6.fc2.T \| fc1` | 10.4799 | 10.2683 | 10.2677 | **+0.1914 bpw** |
| `vis6.proj.T \| V` | 10.4790 | 10.3781 | 10.3775 | **+0.0807 bpw** |

- **A GPU MLP (RTX 3050)** on top of the linear conditional mean and the two-axis L1 scale added no further gain (`-0.0001 bpw` on the `L22 -> L23` transfer).
- **`embed_tokens` (`29.11%` of the model):** switching to **`VQ K=64 + Empirical-CDF Range Coder`** with a per-channel L1 scale lowered the held-out bitrate to `10.3326 bpw` (`+0.126 bpw` vs the single-tensor CDF).

---

## 3. Standalone 64-bit C range coder and full 452/452 verification (Phase 16)

[fast_cdf_coder.c](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/fast_cdf_coder.c) implements a 64-bit carryless range encoder and a **fully independent decoder** (a 16-step binary search over the cumulative frequencies of all 65,536 BF16 bins through a 4096-point LUT).

[16_joint_codec_full_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/16_joint_codec_full_verify.py) ran over **all 452/452 BF16 tensors** with independent decoding and `SHA-256` / `np.array_equal` checks:

| Family / stage | Weights | Phase 13 (bpw) | Phase 16 (bpw) | Saving (Phase 16) | Joint-mode wins |
|---|---:|---:|---:|---:|---|
| **`lm_embed` (`VQ K=64 + EmpCDF`)** | 254.28M | 10.3967 | **10.3250** | **35.47%** | 266 dup. + VQ64 |
| **`lm_mlp_down` (`\| G, U`)** | 88.08M | 10.5097 | **10.4257** | **34.84%** | **24 / 24** layers |
| **`lm_linattn_out_proj` (`\| V, Z`)** | 37.75M | 10.5406 | **10.4622** | **34.61%** | **17 / 18** layers |
| **`lm_linattn_in_proj_qkv` (`K \| Q`)** | 113.25M | 10.5278 | **10.5111** | **34.31%** | **16 / 18** layers |
| **`vis_mlp_fc2` (`\| fc1`)** | 28.32M | 10.5171 | **10.4168** | **34.90%** | **8 / 12** blocks |
| **`vis_attn_proj` (`\| V`)** | 7.08M | 10.5280 | **10.4712** | **34.56%** | **7 / 12** blocks |
| **Whole model (452/452 BF16)** | **873.44M** | **10.4823** | **10.4416** | **34.74%** | **1 140 014 092 B** |

## Artifacts
- [scripts/fast_cdf_coder.c](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/fast_cdf_coder.c) — 64-bit C range encoder / independent decoder
- [scripts/14_mlp_conjugate_24layers.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/14_mlp_conjugate_24layers.py) → [results/phase14_mlp_conjugate.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase14_mlp_conjugate.json)
- [scripts/15_conditional_dist_modeling.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/15_conditional_dist_modeling.py) → [results/phase15_conditional_dist.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase15_conditional_dist.json)
- [scripts/16_joint_codec_full_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/16_joint_codec_full_verify.py) → [results/phase16_joint_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase16_joint_verified.json)
