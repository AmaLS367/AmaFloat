# Phase 19: cross-layer sliding dictionaries, unified adaptive OLS-OMP and crossing the 36% threshold

> [!IMPORTANT]
> **Final verified result (Phase 19, `AM19`):**
> - **Actual size of the standalone archive** [qwen3.5-0.8B.p19.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p19.bin): **`1 117 376 030 B`** (**`10.23430 bpw`**, **`36.036%`** saving from `1 746 872 384 B`).
> - **Gain over Phase 18 (`1 121 191 345 B`, `35.817%`):** **`-3 815 315 B`** (`+0.219 pt`, `-0.03495 bpw`).
> - **Independent bit-exact verification:** [19_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/19_decode_verify.py), in a separate process (no `safetensors` import, no access to `model.safetensors`), restored **452/452** BF16 tensors with a 100% `SHA-256` match and exact `EOF = 1 117 376 030 B`, in `171.5 s` with peak RAM `858.2 MB`.

---

## 1. Key Phase 19 experiments

### 1.1. Ordering `embed_tokens` (MST/BFS vs natural order) — Phase 19A
Run in [19a_embed_mst_and_adaptive_omp.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/19a_embed_mst_and_adaptive_omp.py) ([phase19a_embed.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase19a_embed.json)) in a streaming low-RAM mode (`VmRSS ≤ 2162 MiB`) on all `248 320` rows of `embed_tokens`:

| Row order (`B=256`, `K_max=12`, 1D MP) | Bitrate (no permutation) | Size (no permutation) | With permutation cost (18 bits/row) | `avg_k` | Status |
|---|---:|---:|---:|---:|---|
| **Natural order (vocab ID)** | **10.05026 bpw** | **319 447 224 B** | **10.05026 bpw** (0 bits) | 4.973 | **Best** |
| Global MST/BFS (top-16 `\|cos\|` graph) | 10.05104 bpw | 319 471 890 B | 10.06862 bpw (`+558 720 B`) | 4.426 | Negative |
| Clustered MST (`K=64` + local MST) | 10.08240 bpw | 320 468 716 B | 10.09998 bpw (`+558 720 B`) | 4.774 | Negative |

**Conclusion:** the `Qwen3.5` vocabulary is already locally ordered by language ranges and BPE merges; an MST/BFS permutation not only costs ~559 KB to store the permutation itself but also loses to the natural order even before that cost.

For the final `embed_tokens` codec in `AM19` I combined:
- deduplication of the `266` exact duplicate rows from Phase 18;
- **adaptive joint OLS-OMP** (`B_emb = 1024`, `K_max = 10`, penalty `pen_bits = 20.0` bits per predictor under the criterion `0.5·D·log₂(e_k) + k·pen_bits`);
- **`delta_class_sfx` pointer coding** (`write_omp_indices_v2`).

As a result `embed_tokens` dropped below `10.0 bpw` for the first time in the project: **`9.99695 bpw` (`317 752 513 B`, `-261 566 B` vs Phase 18)**.

---

### 1.2. Cross-layer sliding dictionaries (`W ∈ {0,1,2}`), block sizes and grouping of small tensors — Phase 19B
Run in [19b_crosslayer_and_adaptive_sweep.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/19b_crosslayer_and_adaptive_sweep.py) ([phase19b_crosslayer.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase19b_crosslayer.json)):
- **Sliding window of `W=2` previous layers:** on `L12.lin.O.T` going `W=0 -> W=1 -> W=2` lowered the bitrate `10.4032 -> 10.3734 -> 10.3646 bpw` with 1D MP (`avg_k = 5.03`), and with the **unified joint OLS-OMP + Sinkhorn + shared LUT** to **`10.31088 bpw`** (`-0.194 bpw` vs the Phase 18 root baseline).
- **`embed_even` bank on deep layers:** on `L23.down.T` adding `embed_even` on top of `W=1` lowered the bitrate from `10.3730` to **`10.2861 bpw`**.
- **Grouping 241 small tensors (`≤ 200 000` weights, `1 217 568` weights in total):** merging them with a `zlib` table of names/shapes (`887 B`) and one shared `joint_u16_rans` stream cut the size from `1 931 819 B` to `1 761 425 B` (**`-170 394 B`**).
- **Non-uniform `asinh` LUT (`N=1024`)** — tested in exploration (`10.4860–10.4864 bpw` vs `10.4856 bpw` for the linear `float32+Cauchy` LUT) — **negative result**.

---

### 1.3. Why the first `AM19 v1` build gave `35.908%` and how unification brought it to `36.036%`
The first `AM19 v1` (`1 119 612 815 B`, `35.908%`) used `write_cdf_matrix_adapt` (`rec_type = 8`) with 1D matching pursuit, a private 4 KB LUT per matrix (`155 × 4096 B = 635 KB` of overhead) and no combination with the Phase 18 DAG parents.

The final `AM19 v2` ([p19_codec_core.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/p19_codec_core.py), `write_cdf_matrix_unified`, `rec_type = 9`) combined all the best components:
1. **Joint OLS-OMP (`torch.linalg.solve`)** over a **merged basis**: DAG parents of the current layer + a sliding window of `W=2` decoded `uint16` matrices of previous layers + already decoded matrices of the current layer + `embed_even` (on `L17..23, MTP down.T`).
2. **Adaptive choice of `k_i ∈ {0..8}`** per row (`pen_bits = 20.0`).
3. **4 shared `family_luts`** (0 bytes per matrix instead of 4096 bytes).
4. **Two-axis `sinkhorn_l1(iters=4)` scale (`levels=24`) + conditional heteroscedasticity `b_het`** (enabled only when it lowers the Laplace NLL).
5. **Per-record choice of the smaller of** `p18_dag` (`rec_type=1`) and `p19_unified` (`rec_type=9`): **the unified codec won in `260` of `278` nodes (including `200/200` LM + MTP nodes)**.

---

## 2. Per-family breakdown: Phase 18 → Phase 19

| Family | Tensors | Weights | Phase 18 (B) | Phase 19 (B) | Difference (B) | Phase 19 bpw | Saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lm_embed` | 1 | 254 279 680 | 318 014 079 | **317 752 513** | -261 566 | **9.99695** | 37.519% |
| `lm_linattn_in_proj_qkv` | 18 | 113 246 208 | 147 099 083 | **146 328 417** | -770 666 | **10.33701** | 35.394% |
| `lm_mlp_gate` | 24 | 88 080 384 | 114 769 164 | **114 349 534** | -419 630 | **10.38593** | 35.088% |
| `lm_mlp_down` | 24 | 88 080 384 | 114 898 015 | **114 621 988** | -276 027 | **10.41067** | 34.933% |
| `lm_mlp_up` | 24 | 88 080 384 | 114 260 783 | **114 093 854** | -166 929 | **10.36270** | 35.233% |
| `lm_linattn_out_proj` | 18 | 37 748 736 | 49 312 250 | **48 856 125** | -456 125 | **10.35396** | 35.288% |
| `lm_linattn_in_proj_z` | 18 | 37 748 736 | 48 780 734 | **48 499 617** | -281 117 | **10.27841** | 35.760% |
| `vis_mlp_fc1` | 24 | 28 348 416 | 36 488 456 | **36 329 836** | -158 620 | **10.25238** | 35.923% |
| `vis_mlp_fc2` | 24 | 28 320 768 | 36 846 447 | **36 735 240** | -111 207 | **10.37691** | 35.144% |
| `lm_fullattn_q_proj` | 6 | 25 165 824 | 32 166 883 | **31 912 887** | -253 996 | **10.14483** | 36.595% |
| `vis_attn_qkv` | 24 | 21 261 312 | 27 668 633 | **27 537 007** | -131 626 | **10.36136** | 35.242% |
| `lm_fullattn_o_proj` | 6 | 12 582 912 | 16 143 102 | **16 052 706** | -90 396 | **10.20604** | 36.212% |
| `vis_merger` | 6 | 12 588 544 | 15 851 154 | **15 848 402** | -2 752 | **10.07163** | 37.052% |
| `mtp_mlp` | 3 | 11 010 048 | 14 275 949 | **14 181 383** | -94 566 | **10.30432** | 35.598% |
| `mtp_attn` | 6 | 7 340 544 | 9 431 373 | **9 374 938** | -56 435 | **10.21716** | 36.143% |
| `vis_attn_proj` | 24 | 7 087 104 | 9 156 644 | **9 134 964** | -21 680 | **10.31165** | 35.552% |
| **Model total** | **452** | **873 436 192** | **1 121 191 345** | **1 117 376 030** | **-3 815 315** | **10.23430** | **36.036%** |

---

## 3. Promising unimplemented reserves for future phases
1. **Widening the dictionary window `W > 2` (or a global selection of "hub rows" from all previous layers):** Phase 19 used `W=2` because of RAM limits, but `L12` had not saturated at `W=2` compared with `W=1`.
2. **Re-tuning `embed_tokens` for `B=512` and `K_max=12` with `embed_even`-style indexing:** the adaptive `K_max=10` already gave `-261 KB`, and the curve had not plateaued.
3. **Joint cross-layer scale estimation and context modelling of sign/exponent** on top of the `OLS-OMP` residual.
