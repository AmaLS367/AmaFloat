# Phase 20: streaming 64-bit CDF, zero-overhead 2D block Cholesky (`ColChol`), whitened IRLS OMP and adaptive `embed_tokens` — a breakthrough to **36.258%** (**1 113 483 429 B**)

> [!NOTE]
> **Final verified Phase 20 result (AM20):**
> - **Actual archive size:** **[qwen3.5-0.8B.p20.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p20.bin)** = **`1 113 483 429 B`** (instead of the raw `1 746 872 384 B`).
> - **Bitrate and saving:** **`10.19865 bpw`** (**`36.258%` lossless saving**).
> - **Gain over Phase 19 (`1 117 376 030 B`, `36.036%`):** **`-3 892 601 B` (`-0.222 pt`)**; the Phase 20 target (`≤ 1 114 504 580 B` / `≥ 36.200%`) is beaten with a margin of **`1 021 151 B`**.
> - **Independent bit-exact verification:** [20_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/20_decode_verify.py) (a separate process with no `safetensors` and no access to the source model file) restored **`452/452` BF16 tensors** with a `100%` `SHA-256` match and exact `EOF = 1113483429 == 1113483429` in **`378.1 s`** with peak memory **`RSS = 1130.2 MB`** ([phase20_archive_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase20_archive_verified.json)).
> - **The Phase 19 archive is kept untouched:** [qwen3.5-0.8B.p19.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p19.bin) (`1 117 376 030 B`).

---

## 1. Key architectural improvements of the AM20 codec

1. **Streaming 64-bit carryless range coder ([fast_cdf_coder_v2.c](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/fast_cdf_coder_v2.c)):**
   - Removed per-frame headers/flushes on every block of `32–64` rows and supported **2D causal decoding over column blocks (`bc=16`)** with no per-stream overhead.
   - Built in the lowest-mantissa-bit probability shift **`even_bias`** (`eval_cum_bias`), removing the FP16→BF16 skew (`P(b0=0) ≈ 0.544`) in the vision encoder.

2. **Zero-overhead 2D column Cholesky (`ColChol`, `bc=16`) with EMA and intra-layer updates ([p20_codec_core.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/p20_codec_core.py)):**
   - The column dependency matrix `A` is built causally from already decoded matrices of the same type (only a 2-byte scalar `gamma_f16` is written to the archive).
   - **LM:** `decay = 0.35` per layer, rebuilding `A` inside the layer after each matrix (from `rows >= 1024`) and a merged covariance buffer `mlp_out + attn_out` for `out_proj` / `o_proj`.
   - **ViT:** added `ColChol (768×768, decay = 0.40, reg_mult = 1e-2)` for `in` (`qkv`, `fc1`) and `out` (`proj.T`, `fc2.T`), from `rows >= 768`.
   - **`embed_tokens`:** causal `ColChol (bc=16, reg_mult=2e-3)` with EMA `decay = 0.50` over superblocks (`S_blk=8192`).

3. **`SortedGaps` coding of OMP edges:**
   - Sorting the `k_i` selected atom indices of each row in descending order and coding the positive differences with `delta_class_sfx` saves $\log_2(k_i!)$ bits per row (`+0.010 bpw` on `embed_tokens` and large matrices).

4. **Specialised column-whitened IRLS vs L2-OLS and the wider `W=6` window + `embed_even`:**
   - Heavy-tailed matrices (`down.T`, `gate`, `out_proj.T`, `o_proj.T`) are coded with **column-whitened IRLS OMP** (`pen_bits = 23.0`), the rest (`up`, `qkv`, `Z`, `q/k/v_proj`, `ViT`) with **L2-OLS OMP** (`pen_bits = 18.5`).
   - The sliding bank of past layers was widened to **`W = 6`**; access to `embed_even` (`124 160` even rows of `embed_tokens`) was added for LM layers `L >= 14`, `mtp` and the root matrices `L0.lin.Q/K/V`.

5. **Optimising `embed_tokens` (`rec_type=12`):**
   - Blocks `B_emb = 512`, `K_max = 12`, `pen_bits = 18.0`, no cyclic shift (`shift = 0`, since `shift = 32768` worsened the middle and late vocabulary ranges by `+0.010 bpw` in the proxy), per-channel scales `col_sig_q` per superblock `S_blk = 8192` and a single precomputation pass.
   - `embed_tokens` total: **`316 493 164 B` (`9.95732 bpw`, `37.767%` saving)** — **`-1 259 349 B`** vs Phase 19 (`317 752 513 B`).

6. **ViT LUT4 and `vis_merger.linear_fc2`:**
   - Added a separate `lut4` for the first block `ViT0` and enabled `fit_even_bias=True` + `L2-OLS` for `vis_merger.linear_fc2`.

---

## 2. Tested negative hypotheses (Phase 20 ablations)

- **Context of the sign of OLS-OMP residuals (`mu != 0`):** `P(sign(res) == sign(mu)) = 0.4935..0.5005` — the residuals are sign-symmetric, no useful gain.
- **Window `W = 12` and `W = 18` vs `W = 6`:** on `L18.gate/up/out_proj` they worsen the total by `+0.00023..+0.00107 bpw` because of the growing index cost of new distant atoms.
- **Cyclic shift of `embed_tokens` (`shift = 32768` vs `shift = 0`):** loses on the `40k..221k` ranges by `-0.01016 bpw` on average for `shift=0`.
- **Higher coefficient quantisation precision (`coef_lvl = 48/64`), `row_lvl = 48`, `K_max = 16`, `het` on `embed_tokens`, column permutation `perm_c` in `ColChol`, local LUTs per LM tensor (`+666..+792 B` because of the `1 KB` table cost), 12 parametric Student-t/GenNorm LUTs:** all tested experimentally and rejected by net bitrate.

---

## 3. Per-family comparison (Phase 20 vs Phase 19)

| Family | Weights | Phase 19 (B) | Phase 19 (bpw) | Phase 20 (B) | Phase 20 (bpw) | Δ (bytes) | Saving (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`lm_embed`** | 254 279 680 | 317 752 513 | 9.99695 | **316 493 164** | **9.95732** | **-1 259 349** | 37.767% |
| **`lm_linattn_in_proj_qkv`** | 113 246 208 | 146 328 417 | 10.33701 | **145 928 935** | **10.30879** | **-399 482** | 35.570% |
| **`lm_mlp_gate`** | 88 080 384 | 114 349 534 | 10.38593 | **113 799 784** | **10.33599** | **-549 750** | 35.400% |
| **`lm_mlp_down`** | 88 080 384 | 114 621 988 | 10.41067 | **114 259 656** | **10.37776** | **-362 332** | 35.139% |
| **`lm_mlp_up`** | 88 080 384 | 114 093 854 | 10.36270 | **113 741 543** | **10.33070** | **-352 311** | 35.433% |
| **`lm_linattn_out_proj`** | 37 748 736 | 48 856 125 | 10.35396 | **48 628 905** | **10.30581** | **-227 220** | 35.589% |
| **`lm_linattn_in_proj_z`** | 37 748 736 | 48 499 617 | 10.27841 | **48 392 506** | **10.25571** | **-107 111** | 35.902% |
| **`vis_mlp_fc1`** | 28 348 416 | 36 329 836 | 10.25238 | **36 235 426** | **10.22574** | **-94 410** | 36.089% |
| **`vis_mlp_fc2`** | 28 320 768 | 36 735 240 | 10.37691 | **36 671 204** | **10.35882** | **-64 036** | 35.257% |
| **`lm_fullattn_q_proj`** | 25 165 824 | 31 912 887 | 10.14483 | **31 839 363** | **10.12146** | **-73 524** | 36.741% |
| **`vis_attn_qkv`** | 21 261 312 | 27 537 007 | 10.36136 | **27 389 805** | **10.30597** | **-147 202** | 35.588% |
| **`vis_merger`** | 12 588 544 | 15 848 402 | 10.07163 | **15 847 550** | **10.07109** | **-852** | 37.056% |
| **`lm_fullattn_o_proj`** | 12 582 912 | 16 052 706 | 10.20604 | **15 989 373** | **10.16577** | **-63 333** | 36.464% |
| **`mtp_mlp`** | 11 010 048 | 14 181 383 | 10.30432 | **14 096 192** | **10.24242** | **-85 191** | 35.985% |
| **`mtp_attn`** | 7 340 544 | 9 374 938 | 10.21716 | **9 327 103** | **10.16503** | **-47 835** | 36.469% |
| **`vis_attn_proj`** | 7 087 104 | 9 134 964 | 10.31165 | **9 125 011** | **10.30041** | **-9 953** | 35.622% |
| **`lm_fullattn_k_proj`** | 3 145 728 | 4 076 697 | 10.36758 | **4 055 229** | **10.31298** | **-21 468** | 35.544% |
| **`lm_fullattn_v_proj`** | 3 145 728 | 4 030 195 | 10.24932 | **4 003 171** | **10.18059** | **-27 024** | 36.371% |
| **`mtp_fc`** | 2 097 152 | 2 754 892 | 10.50908 | **2 750 578** | **10.49262** | **-4 314** | 34.421% |
| **`vis_pos_embed` + `vis_patch_embed` + other small** | 4 127 792 | 4 904 835 | — | **4 904 835** | — | 0 | — |
| **MODEL TOTAL (452 tensors)** | **873 436 192** | **1 117 376 030** | **10.23430** | **1 113 483 429** | **10.19865** | **-3 892 601** | **36.258%** |

---

## 4. Artifacts and open directions

- **Code and binaries:** [fast_cdf_coder_v2.c](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/fast_cdf_coder_v2.c), [p20_codec_core.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/p20_codec_core.py), [20_encode_archive.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/20_encode_archive.py), [20_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/20_decode_verify.py).
- **Results:** [qwen3.5-0.8B.p20.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p20.bin), [phase20_archive_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase20_archive_verified.json), [phase20a_ablation.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase20a_ablation.json).
- **Promising directions for future phases** (a strict information limit has not been proven):
  1. Non-linear / intra-block predictors on `ColChol` residuals for `embed_tokens` and `lm_mlp`/`lm_linattn` (reducing `bc=16 -> bc=4/8` with a regularised causal `ColChol` on the post-OMP residuals `res_omp`).
  2. Possible reordering of `embed_tokens` rows by cluster/hierarchical proximity with compact permutation coding, if the permutation cost is paid back by stronger `SortedGaps` and local covariance.
  3. A multi-threaded C range coder for a multiple-fold speed-up of encoding and decoding.
