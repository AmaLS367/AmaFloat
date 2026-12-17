# Phase 17: breaking 35.00% lossless compression of Qwen3.5-0.8B BF16 weights (`10.39805 bpw`)

> [!NOTE]
> **Main verified result:**
> - **Bit-exact verification:** **452 / 452** BF16 tensors (`873 436 192` weights, `1 746 872 384 B`) restored **bit-exactly** (`np.array_equal` and `SHA-256` 100%) by an independent 64-bit C range decoder (`libfast_cdf_coder.so`) and C rANS decoder (`libfast_rans.so`).
> - **Final Phase 17 stream size:** **`1 135 253 657 B`** (**`10.39805 bpw`**, **`35.012%`** saving).
> - **Progress against previous baselines:**
>   - AmaFloat `.amaf v1`: `10.7800 bpw` (`32.63%`) → **`41 701 612 B` saved** (`+2.38 pt`).
>   - Phase 16 ([phase16_joint_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase16_joint_verified.json)): `10.44165 bpw` (`34.74%`, `1 140 014 092 B`) → **another `4 760 435 B` saved** (`+0.04360 bpw`; the `≥ 35.00% / ≥ 4 547 043 B` target is beaten by `213 392 B`).

---

## 1. Direction A — `lm_embed` (`embed_tokens [248320, 1024]`, 29.11% of the model)

Phase 16 baseline: `10.32496 bpw` (`328 178 324 B`).
Verified Phase 17 result: **`10.29109 bpw`** (`327 102 039 B`, **`35.681%`** saving, **`-1 076 285 B`** vs Phase 16).

### Tested hypotheses (strictly out-of-sample, counting all codebooks, indices and scales)
1. **Product Quantization (PQ) and 2-stage Residual VQ (`17a_embed_pq_rvq.py`, [phase17a_embed_pq_rvq.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17a_embed_pq_rvq.json)):**
   - Splitting the `1024` columns into `M ∈ {2, 4, 8, 16}` subspaces (`K ∈ {64, 128, 256, 512}`) does lower the net residual entropy `cdf_bpw` from `10.31429` (`M=1, K=64`) to `10.22391 bpw` (`M=16, K=512`), but the index cost `idx_bpw` (`0.13244 bpw`) and the codebook (`0.03303 bpw`) outweigh the gain (`total_bpw = 10.3895`).
   - 2-stage RVQ (`1×64 + 4×64`, `1×64 + 8×256`) also loses to single-space VQ (`10.32567` and `10.34342` vs `10.32255 bpw`).
   - Adding a 1-scalar per-row residual scale (`M=1, K=64 + row_scale`) gave **`10.30774 bpw`** held-out (`cdf_bpw=10.29388`, `idx_bpw=0.00374`, `cb_bpw=0.00413`, `row_scale_bpw=0.00586`).
2. **Water-filling quantised low-rank PCA and hybrid VQ64+PCA (`17d_embed_waterfill_pca.py`, [phase17d_embed_pca.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17d_embed_pca.json)):**
   - With `r ∈ {32, 64, 128, 256, 512}` and `step_mult ∈ {0.5..1.5} * sigma_noise` the quantised projections `q` lower `data_bpw` to `9.684–10.233 bpw`, but the entropy `q_bpw` (`0.063–1.666 bpw`) puts the total above the baseline: best `PCA (r=32, step=1.5, rs=True)` = `10.30260 bpw`, best `Hybrid VQ64+PCA` = `10.30950 bpw` (vs `10.27684 bpw` on the same split).
3. **Shape-gain VQ (`17f_embed_shapegain_test.py`):**
   - L2-normalising rows before VQ (`K=64..512`) destroys the shared per-channel shifts (`10.43727..10.44963 bpw`, negative result).
4. **What gave the gain in the full run (`10.32496 → 10.29109 bpw`):**
   - Random K-means centroid initialisation over `65 536` unique rows (`30` iterations) instead of `f_tr[:64]` (which biased the codebook towards ASCII tokens).
   - **Fixing the collapse of `log2` scales:** in `embed_tokens` one almost-zero row (`log2 = -13.29`) stretched the `min..max` range so that 99% of rows fell into a few quantisation levels. Percentile clipping (`clip_p=0.2`, `levels=24`, rANS) removed this degradation.
   - A `float32 + 0.001*Cauchy(z/2)` 1024-point LUT (no more zero tail probabilities under `uint16` LUT quantisation).

---

## 2. Direction B — the conjugate MLP triad (`24 LM + MTP + 12 ViT`)

All 6 decoding orders of the triad were studied (`50/50` column OOT, `17b_mlp_triad_orders.py`, [phase17b_mlp_triad.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17b_mlp_triad.json)):

| Triad decoding order | Mean `bpw` over 24 LM MLP layers (OOT) | Comment |
|---|---:|---|
| **`D.T -> G\|D.T -> U\|D.T,G`** | **10.45093** | **Winner:** both large nodes (`G` and `U`) get context, and `U\|D.T,G` gives the largest conditional gain (up to `-0.16 bpw` per layer) |
| `D.T -> U\|D.T -> G\|D.T,U` | 10.45094 | Practically equivalent, slightly worse on most layers |
| `G -> D.T\|G -> U\|D.T,G` | 10.45129 | — |
| `G -> U\|G -> D.T\|G,U` | 10.45470 | Order with independent `G, U` |
| `U -> G\|U -> D.T\|G,U` | 10.45479 | Phase 16 baseline order (`U` and `G` without context) |
| `U -> D.T\|U -> G\|D.T,U` | 10.45484 | — |

The full codec (`17_phase17_full_verify.py`) additionally uses:
- **5-iteration Sinkhorn L1 dual scaling** (0 extra metadata bits, `-0.00047 .. -0.00089 bpw`).
- **Heteroscedastic scale modulation** $\sigma_{r,c} = \sigma_{\text{base}} \cdot \text{clip}(1 + \sum_s \beta_s (|X_{r,c,s}|/\bar{X}_{r,s} - 1), 0.35, 4.0)$ (only `2·S` bytes of `float16` per matrix).
- **Rate-distortion optimal quantisation of metadata** (`levels=16` for conditional scales/coefficients, `levels=24` for unconditional scales, a sparse rANS frequency-table header).

As a result, LM MLP (264.24M weights) went from `10.48243 bpw` (Phase 16) to **`10.44441 bpw`** (`-1 255 772 B`), `mtp_mlp` from `10.50817` to **`10.46988 bpw`**, and `vis_mlp_fc2` from `10.41815` to **`10.37074 bpw`**.

---

## 3. Direction C — the full dependency graph of Gated DeltaNet, FullAttn and ViT

`17c_deltanet_and_attn_graph.py` ([phase17c_attn_graph.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17c_attn_graph.json)) built matrices of pairwise and multivariate conditional gains:
1. **18 Gated DeltaNet layers (`lm_linattn_*`, 190.48M weights):**
   - The subsystem splits into two weakly connected clusters bridged through `O.T, Z, V`: `{Q, K}` (`Q -> K` gives `+0.1041 bpw`, `K -> Q` `+0.0985 bpw`) and `{O.T, Z, V}` (`O.T -> Z` `+0.0281 bpw`, `O.T -> V` `+0.0237 bpw`).
   - The full run implements the graph **`O.T -> Z|O.T -> V|O.T,Z -> Q|O.T,Z,V -> K|Q[,O.T,Z,V]`**:
     - `lm_linattn_in_proj_qkv`: `10.51111 → 10.43904 bpw` (**`-1 020 133 B`**!).
     - `lm_linattn_in_proj_z`: `10.52146 → 10.44490 bpw` (**`-361 260 B`**).
     - `lm_linattn_out_proj` (root instead of target): `10.46218 → 10.50672 bpw` (`+210 158 B`); net saving over the three large DeltaNet matrices **`-1 171 235 B`**.
2. **7 FullAttn blocks with 4:1 GQA (`6 LM + MTP`):**
   - Aligning 8 `Q/O` heads to 2 `K/V` heads (4-fold repetition `K_rep, V_rep`) and the graph `K, V -> Qh|K_rep -> Qg|Qh,K_rep -> O.T|V_rep,Qh,Qg`:
     - `lm_fullattn_q_proj`: `10.52249 → 10.44195 bpw` (`-253 376 B`).
     - `lm_fullattn_o_proj`: `10.53495 → 10.39838 bpw` (`-214 804 B`).
     - `mtp_attn`: `10.53573 → 10.42096 bpw` (`-105 317 B`).
3. **12 ViT blocks (`model.visual.blocks.*`):**
   - Graph `Q -> K|Q -> V|Q,K -> P.T|V,Q,K`:
     - `vis_attn_qkv`: `10.54177 → 10.45648 bpw` (`-226 673 B`).
     - `vis_attn_proj`: `10.46129 → 10.32923 bpw` (`-116 994 B`).

---

## 4. Engineering breakthroughs in the C codec (`17e`, `17g`, `17_phase17_full_verify.py`)

1. **Removing the tail penalty of the `uint16` LUT (`build_emp_lut_f32`):** quantising the LUT to `uint16` zeroed CDF increments in rare tails, triggering the 28-bit fallback in `fast_cdf_coder.c`. Switching to a per-family `1024`-point **`float32` LUT (`4 100 B` once per family)** mixed with `0.001 * Cauchy(z/2)` saved `0.0023–0.0049 bpw` per matrix.
2. **Percentile clipping and RD-optimal quantisation levels:** moving from `min..max` and `levels=64/128` to `clip_p=0.1/0.2` and `levels=16/24` saved up to `0.0084 bpw` on conditional matrices by compressing metadata with almost no loss in the accuracy of the distribution model.

---

## 5. Per-family breakdown (452/452 verified)

| Tensor family | Tensors | Parameters | Share | Phase 16 `bpw` | Phase 17 `bpw` | Phase 17 bytes | Saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lm_embed` | 1 | 254 279 680 | 29.11% | 10.32496 | **10.29109** | 327 102 039 | **35.681%** |
| `lm_linattn_in_proj_qkv` | 18 | 113 246 208 | 12.97% | 10.51111 | **10.43904** | 147 772 737 | **34.756%** |
| `lm_mlp_down` | 24 | 88 080 384 | 10.08% | 10.42572 | 10.49219 | 115 519 568 | 34.424% |
| `lm_mlp_gate` | 24 | 88 080 384 | 10.08% | 10.51554 | **10.44982** | 115 053 009 | **34.689%** |
| `lm_mlp_up` | 24 | 88 080 384 | 10.08% | 10.50604 | **10.39123** | 114 407 904 | **35.055%** |
| `lm_linattn_out_proj` | 18 | 37 748 736 | 4.32% | 10.46218 | 10.50672 | 49 576 939 | 34.333% |
| `lm_linattn_in_proj_z` | 18 | 37 748 736 | 4.32% | 10.52146 | **10.44490** | 49 285 230 | **34.719%** |
| `vis_mlp_fc1` | 24 | 28 348 416 | 3.25% | 10.52244 | **10.51168** | 37 248 686 | **34.302%** |
| `vis_mlp_fc2` | 24 | 28 320 768 | 3.24% | 10.41815 | **10.37074** | 36 713 401 | **35.183%** |
| `lm_fullattn_q_proj` | 6 | 25 165 824 | 2.88% | 10.52249 | **10.44195** | 32 847 521 | **34.738%** |
| `vis_attn_qkv` | 24 | 21 261 312 | 2.43% | 10.54177 | **10.45648** | 27 789 820 | **34.647%** |
| `vis_merger` | 6 | 12 588 544 | 1.44% | 10.49037 | **10.47788** | 16 487 656 | **34.513%** |
| `lm_fullattn_o_proj` | 6 | 12 582 912 | 1.44% | 10.53495 | **10.39838** | 16 355 243 | **35.010%** |
| `mtp_mlp` | 3 | 11 010 048 | 1.26% | 10.50817 | **10.46988** | 14 409 240 | **34.563%** |
| `mtp_attn` | 6 | 7 340 544 | 0.84% | 10.53573 | **10.42096** | 9 561 936 | **34.869%** |
| `vis_attn_proj` | 24 | 7 087 104 | 0.81% | 10.46129 | **10.32923** | 9 150 540 | **35.442%** |
| `lm_fullattn_k_proj` | 6 | 3 145 728 | 0.36% | 10.58083 | **10.51337** | 4 134 025 | **34.291%** |
| `lm_fullattn_v_proj` | 6 | 3 145 728 | 0.36% | 10.59195 | **10.57275** | 4 157 376 | **33.920%** |
| `mtp_fc` | 1 | 2 097 152 | 0.24% | 10.52041 | **10.50963** | 2 755 036 | **34.315%** |
| `vis_pos_embed` | 1 | 1 769 472 | 0.20% | 7.86891 | 7.88432 | 1 743 885 | 50.723% |
| `vis_patch_embed` | 2 | 1 180 416 | 0.14% | 10.17539 | **10.16839** | 1 500 366 | **36.448%** |
| `lm_linattn_conv1d` | 18 | 442 368 | 0.05% | 12.25836 | 12.25836 | 677 838 | 23.385% |
| `lm_linattn_in_proj_a` | 18 | 294 912 | 0.03% | 11.63178 | 11.63178 | 428 794 | 27.301% |
| `lm_linattn_in_proj_b` | 18 | 294 912 | 0.03% | 11.65923 | 11.65923 | 429 806 | 27.130% |
| `lm_norm` | 49 | 50 176 | 0.01% | 9.22911 | 9.22911 | 57 885 | 42.318% |
| `vis_norm` | 48 | 36 864 | 0.00% | 15.50499 | 15.50499 | 71 447 | 3.094% |
| `mtp_norm` | 5 | 5 120 | 0.00% | 14.03125 | 14.03125 | 8 980 | 12.305% |
| `lm_fullattn_k_norm` | 6 | 1 536 | 0.00% | 16.03125 | 16.03125 | 3 078 | -0.195% |
| `lm_fullattn_q_norm` | 6 | 1 536 | 0.00% | 16.03125 | 16.03125 | 3 078 | -0.195% |
| `lm_linattn_dt_bias` | 18 | 288 | 0.00% | 16.50000 | 16.50000 | 594 | -3.125% |
| **TOTAL (whole model)** | **452** | **873 436 192** | **100.00%** | **10.44165** | **10.39805** | **1 135 253 657** | **35.012%** |

---

## 6. Phase 17 scripts and artifacts
- [17a_embed_pq_rvq.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/17a_embed_pq_rvq.py) → [phase17a_embed_pq_rvq.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17a_embed_pq_rvq.json)
- [17b_mlp_triad_orders.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/17b_mlp_triad_orders.py) → [phase17b_mlp_triad.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17b_mlp_triad.json)
- [17c_deltanet_and_attn_graph.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/17c_deltanet_and_attn_graph.py) → [phase17c_attn_graph.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17c_attn_graph.json)
- [17d_embed_waterfill_pca.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/17d_embed_waterfill_pca.py) → [phase17d_embed_pca.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17d_embed_pca.json)
- [17_phase17_full_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/17_phase17_full_verify.py) → [phase17_full_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase17_full_verified.json)
- Log of all experiments: [experiments.jsonl](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/experiments.jsonl)
