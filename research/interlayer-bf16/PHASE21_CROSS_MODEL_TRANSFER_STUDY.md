# 🔁 Phase 21: transferring AM20 to other models (Qwen3, Qwen2.5, LFM3, Gemma-3, Llama-3.2): **35.7–35.9%** with no per-model tuning

> [!NOTE]
> **Phase 21 result.** The AM20 codec (adaptive dictionary OMP + `ColChol` + 64-bit range coder) with **the fixed Phase 20 settings** was transferred to 6 models of 5 families (Qwen3, Qwen2.5, LFM3, Gemma-3, Llama-3.2) without tuning a single parameter for a specific model.
> For each model a standalone archive was built (metadata, config, tensor list and LUTs inside) and decoded **by a separate process in a `bwrap` sandbox where the directories with the source weights are masked by an empty `tmpfs`**. All tensors matched independent reference SHA-256 hashes computed directly from the `.safetensors` bytes, and EOF matched exactly.
> - All models give **≥ 35.7%** saving (the 35.5% threshold is passed everywhere); AM21 is **4.5…5.2%** smaller than AmaFloat v1 (`.amaf`, `bf16_hi_huff`) on the same BF16 tensors.
> - These are **not** inference measurements: decoding time refers to the research Python decoder.

## 🧭 Navigation

- [1. Summary table](#-1-summary-table)
- [2. What transferred and what did not](#-2-what-transferred-and-what-did-not)
- [3. Per tensor family vs v1](#-3-per-tensor-family-vs-v1)
- [4. Architecture mapping](#-4-architecture-mapping)
- [5. Verification protocol](#-5-verification-protocol)
- [6. Reading the numbers](#-6-reading-the-numbers)
- [7. Artifacts](#-7-artifacts)

---

## 📊 1. Summary table

All bytes are actual file sizes. `bpw` = bytes × 8 / number of BF16 weights. v1 is the actual `.amaf` of the same `safetensors`, compressed with `amafloat compress` (v1 codec `bf16_hi_huff`).

| Model | Tensors (SHA-256) | Weights | BF16, B | **AM21, B** | **bpw** | **Saving** | v1 `.amaf`, B | v1 saving | AM21 vs v1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-0.6b-base` | 310/310 | 596 049 920 | 1 192 099 840 | **763 606 109** | **10.24889** | **35.944%** | 805 535 213 | 32.427% | −5.205% |
| `qwen3-0.6b` (instruct, without `lm_head`) | 310 unique | 596 049 920 | 1 192 099 840 | **764 444 891** | **10.26013** | **35.874%** | 805 335 986 | 32.444% | −5.078% |
| `qwen3-0.6b` (whole file, `lm_head` = copy of `embed`) | 311/311 | 751 632 384 | 1 503 264 768 | 764 444 945 | 8.13637 | 49.148% | 1 015 047 182 | 32.477% | −24.689% |
| `qwen2.5-0.5b` | 290/290 | 494 032 768 | 988 065 536 | **633 431 438** | **10.25732** | **35.892%** | 664 670 337 | 32.730% | −4.700% |
| `lfm3-1.7b` (hybrid conv + attention) | 286/286 | 1 728 801 536 | 3 457 603 072 | **2 220 366 673** | **10.27471** | **35.783%** | 2 324 721 643 | 32.765% | −4.489% |
| `gemma-3-1b-it` | 340/340 | 999 885 952 | 1 999 771 904 | **1 285 583 078** | **10.28584** | **35.714%** | 1 346 876 407 | 32.649% | −4.551% |
| `llama-3.2-1b` | 146/146 | 1 235 814 400 | 2 471 628 800 | **1 585 526 029** | **10.26385** | **35.851%** | 1 661 541 081 | 32.776% | −4.575% |
| _reference: Qwen3.5-0.8B, AM20 (Phase 20)_ | 452/452 | 873 436 192 | 1 746 872 384 | 1 113 483 429 | 10.19865 | 36.258% | — | — | — |

> [!IMPORTANT]
> `qwen3-0.6b` (instruct) stores `lm_head.weight` as a separate tensor that is **bit-identical** to `embed_tokens` (with `tie_word_embeddings=true`). AM21 codes it as a reference record (`rec 22`, 54 B), v1 compresses it again. The fair comparison is the "without `lm_head`" row; the 49.15% for the whole file comes only from deduplication and is not counted as a codec achievement.

Time and memory (CPU RAM — peak process `ru_maxrss`; GPU — RTX 3050 Laptop 4 GB):

| Model | Encoding | Encoder peak RSS | Encoder peak GPU | Decoding (separate process) | Decoder peak RSS |
|---|---:|---:|---:|---:|---:|
| `qwen3-0.6b` | 740 s | 3 542 MB | 1 245 MB | 288 s | 1 942 MB |
| `qwen3-0.6b-base` | 754 s | 3 501 MB | 1 245 MB | 273 s | 1 419 MB |
| `qwen2.5-0.5b` | 627 s | 3 234 MB | 1 663 MB | 204 s | 1 362 MB |
| `lfm3-1.7b` | 2 799 s | 3 955 MB | 1 404 MB | 882 s | 3 046 MB |
| `gemma-3-1b-it` | 1 381 s | 5 385 MB | 846 MB | 387 s | 2 109 MB |
| `llama-3.2-1b` | 1 724 s | 4 963 MB | 1 411 MB | 670 s | 3 190 MB |

For comparison, v1 (Rust, multi-threaded): compression 0.9–1.1 s, decode check 0.4–1.0 s per model.

---

## 🔬 2. What transferred and what did not

| AM20 component | Transfer | Observation |
|---|---|---|
| `embed_tokens`: dedup + `B_emb=512`, `K_max=12` OLS-OMP + `SortedGaps` + causal `ColChol` + streaming CDF | ✅ **better on Qwen3/Qwen2.5/LFM3 than on Qwen3.5** | 9.82–9.90 bpw on Qwen3/Qwen2.5/LFM3 (Qwen3.5: 9.957); Llama-3.2 — 9.990, Gemma-3 — 10.030 (vocabulary of 262 144 rows, `H=1152`). The strongest transfer: −6.9…−9.0% vs v1. |
| Layers: sliding bank `W=6` + IRLS (`G`, `D.T`, `O.T`) / OLS + 4 EMA `ColChol` + het-σ | ✅ transferred, weaker than on Qwen3.5 | 10.36–10.40 bpw vs ~10.30–10.38 on Qwen3.5. Gain vs v1 −3.0…−5.6% per family, stable across all architectures. |
| GQA parent `K#GQA → Q`, `V#GQA, Q → O.T` | ✅ | `attn_q` and `attn_o` give the largest gain among layer matrices (−4.2…−6.4% vs v1) for any GQA ratio (2:1, 4:1, 7:1). |
| `v_proj` without parents | ⚠️ weak spot | The smallest gain (−2.6…−3.2% vs v1) in all models. |
| LN chain of ULP residuals (`input_layernorm`, `post_attention_layernorm`, `rec 7`) | ⚠️ **model-dependent** | On Qwen3/Qwen2.5 the chain is **worse than v1** (100.7 KB vs 81.9 KB); the close variant `ln_chain=[]` (all small tensors in one joint `rec 10` group) saves −19 084 / −19 118 / −23 901 B for `qwen3-0.6b` / `-base` / `qwen2.5` (≈ 0.002 pt). On **Llama-3.2** the chain, on the contrary, works: 65.5 KB vs 77.3 KB for v1, and the single-group variant is worse by +2 791 B. On Gemma-3 the rule applies (`input`/`post_attention`), but the norms are still worse than v1 (variant not computed: the temporary source had already been removed from `/dev/shm`). On LFM3 the norm names do not match the rule (variant: −31 B). The variant was computed with the same coder (`21c_norms_variant.py`); separate archives were not built. |
| Threshold "embed_even in the bank from `L ≥ 14` of 24" | ✅ transferred as the depth share `14/24` | `L=28 → 17`, `L=26 → 16`, `L=24 → 14`. |
| Per-layer MLP DAG plan (Phase 18) | replaced by a fixed one | The most frequent Qwen3.5 plan is used: `G → D.T(G) → U(D.T, G)`, the same for all layers and models. |

> [!TIP]
> The main source of gain over v1 in transfer is `embed_tokens` (15–30% of weights in models with a large vocabulary). Layer matrices give a stable but smaller −3…−5%.

---

## 📐 3. Per tensor family vs v1

bpw from actual record bytes (v1 — the sum of payload sections from the `.amaf` manifest).

| Family | qwen3-0.6b-base v1 → AM21 | qwen2.5-0.5b v1 → AM21 | lfm3-1.7b v1 → AM21 | gemma-3-1b v1 → AM21 | llama-3.2-1b v1 → AM21 |
|---|---|---|---|---|---|
| `embed` | 10.790 → **9.869** (−8.5%) | 10.715 → **9.885** (−7.7%) | 10.798 → **9.821** (−9.0%) | 10.769 → **10.030** (−6.9%) | 10.762 → **9.990** (−7.2%) |
| `mlp_gate` | 10.801 → 10.396 (−3.7%) | 10.774 → 10.420 (−3.3%) | 10.761 → 10.394 (−3.4%) | 10.785 → 10.396 (−3.6%) | 10.771 → 10.388 (−3.6%) |
| `mlp_up` | 10.795 → 10.381 (−3.8%) | 10.745 → 10.382 (−3.4%) | 10.734 → 10.308 (−4.0%) | 10.776 → 10.392 (−3.6%) | 10.721 → 10.307 (−3.9%) |
| `mlp_down` | 10.801 → 10.396 (−3.8%) | 10.769 → 10.427 (−3.2%) | 10.732 → 10.406 (−3.0%) | 10.756 → 10.424 (−3.1%) | 10.728 → 10.388 (−3.2%) |
| `attn_q` | 10.877 → 10.320 (−5.1%) | 10.906 → 10.290 (−5.6%) | 10.816 → 10.280 (−5.0%) | 10.821 → 10.311 (−4.7%) | 10.872 → 10.178 (−6.4%) |
| `attn_k` | 10.838 → 10.398 (−4.1%) | 10.868 → 10.394 (−4.4%) | 10.835 → 10.349 (−4.5%) | 10.831 → 10.424 (−3.8%) | 10.834 → 10.284 (−5.1%) |
| `attn_v` | 10.819 → 10.480 (−3.1%) | 10.823 → 10.522 (−2.8%) | 10.790 → 10.448 (−3.2%) | 10.764 → 10.483 (−2.6%) | 10.784 → 10.417 (−3.4%) |
| `attn_o` | 10.805 → 10.351 (−4.2%) | 10.838 → 10.292 (−5.0%) | 10.751 → 10.244 (−4.7%) | 10.793 → 10.281 (−4.7%) | 10.762 → 10.213 (−5.1%) |
| `conv_in` / `conv_out` (LFM3) | — | — | 10.762 → 10.349 (−3.8%) / 10.767 → 10.224 (−5.0%) | — | — |
| norms | 9.995 → 12.303 (+23%) | 9.313 → 14.052 (+51%) | 9.164 → 11.078 (+21%) | 10.326 → 13.352 (+29%) | 9.146 → **7.753** (−15%) |

Norms are < 0.02% of the weights (up to 0.3 MB per model); they do not affect the total, but for Qwen/Gemma/LFM3 this is an honest transfer regression, for Llama a gain (see §2).

---

## 🧩 4. Architecture mapping

An AM21 archive is the same set of AM20 records plus explicit markup so that the decoder does not parse tensor names:

- `rec 20` — layer boundary: shift of the `W=6` window, clearing the parent store, decay of the `ColChol` covariances (0.35).
- `rec 21` — AM20 node (`write_cdf_matrix_v20` unchanged) with flags: transpose, `embed_even` bank, bank membership, covariance type (or "no covariance"), reshape.
- `rec 22` — exact copy of another tensor (by SHA-256): `lm_head` of `qwen3-0.6b`.
- `rec 12` — the AM20 `embed_tokens` record unchanged (also used for an untied `lm_head`, if present).
- GQA parameters (`n_kv`, `head_dim`, multiplicity) are written directly into the parent reference (`…k_proj.weight#GQA:8:128:2`), so layers can have different heads.
- Header: `config.json`, the full tensor list with shapes, all settings and 3 LUTs (≈ 30 KB).

| Model | Layers | Layer nodes (coding order) | GQA |
|---|---|---|---|
| Qwen3 / Qwen2.5 / Llama / Gemma-3 | all `self_attn` | `G`, `D.T(G)`, `U(D.T,G)`, `K`, `V`, `Q(K#GQA)`, `O.T(V#GQA,Q)` | 2:1 / 7:1 / 4:1 / 4:1 |
| LFM3 | 13 `conv` + 11 `attention` | MLP (`w1`=G, `w3`=U, `w2`=D) + `CI`=`conv.in_proj`, `CO.T`=`conv.out_proj.T` (IRLS) or attention as above | 4:1 |

`q_norm`/`k_norm`, `bias`, `conv.conv.weight`, `self_attn.gate_proj` (LFM3) and the final norms go into a joint `rec 10` group.

Changes that do not affect the format: the OMP search (`search_unified_irls_gpu`) for `21b_encode_generic.py` was copied with batched row processing (1024) and pool blocks (8192) to fit in 4 GB VRAM at `H=2048`, `I=7680…8192`. The per-row maths is the same; encoder decisions may differ within fp16 rounding, which does not affect the format or the decoder. The Qwen archives were built with the original function (`21_encode_archive.py`).

---

## ✅ 5. Verification protocol

1. `21_ref_hashes.py` — SHA-256 of every tensor directly from the byte ranges of `.safetensors` (no `torch`/`safetensors`), independent of the encoder.
2. The encoder writes `<model>.am21.bin` (temporary body on disk, then header + body).
3. `21_decode_verify.py` runs as a separate process in `bwrap --tmpfs models/ --tmpfs results/phase21/src --tmpfs /dev/shm/p21src`: the source weights are physically inaccessible. The decoder gets only the archive and the reference hash file; it takes the configuration, tensor list and LUTs from the archive.
4. Checked: SHA-256 and shape of every tensor, no duplicates, the tensor set equals both the list in the archive and the reference, `f.tell() == file size` and an empty read past the end.
5. v1: `amafloat compress` + `amafloat check` (CRC-32 of every tensor) on the same files; for LFM3 the v1 file `out/lfm3/model.amaf` already existed and is also the source of the weights (unpacked byte by byte with `amafloat decompress`).

> [!WARNING]
> The research decoder is row-by-row and written in Python: 200–900 s per model. This is not the speed a production decoder would have, let alone inference.

---

## 📖 6. Reading the numbers

- **Saving** = `1 − archive / (2 × number of BF16 weights)`. The archive includes all bytes: header, metadata, LUTs, service records.
- **AM21 vs v1** is the relative difference of file sizes: −5% means AM21 is 5% smaller than `.amaf`. `.amaf` has a container (JSON manifest with the original `safetensors` header and Huffman tables, 64 B alignment): 0.16–0.32 MB per model, < 0.03% of the file; it does not affect the conclusions.
- `qwen3-0.6b` and `qwen3-0.6b-base` are different weights: `embed_tokens` differs in 98.5% of values; the results are close but not identical.
- The transfer was evaluated "as is": no setting was tuned on the new models (the only tested variation is the norms, §2).

---

## 📦 7. Artifacts

- Encoders: [21_encode_archive.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/21_encode_archive.py) (Qwen), [21b_encode_generic.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/21b_encode_generic.py) (generic); decoder [21_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/21_decode_verify.py); references [21_ref_hashes.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/21_ref_hashes.py); v1 comparison [21_v1_breakdown.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/21_v1_breakdown.py); norms variant [21c_norms_variant.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/21c_norms_variant.py); summary [21d_summary.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/21d_summary.py); drivers `21_run_model.sh`, `21b_run_model.sh`, `21b_queue.sh`.
- Archives: `results/phase21/<model>.am21.bin`; per model also `*.ref_sha256.json`, `*.am21.enc_stats.json` (per node: bytes, OMP edges, mean `k`, `ColChol`), `*.am21.verified.json`, `*.v1_vs_am21.json`, `*.norms_variant.json`, log `*.log`.
- v1: `results/phase21/v1/*.amaf` (Qwen), `out/lfm3/model.amaf` (LFM3), manifests `v1/*.v1_manifest.json` (Gemma, Llama: the `.amaf` files themselves were created in a temporary `/dev/shm`).
- Summary: [phase21_summary.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase21/phase21_summary.json).
- Not tested: **Nanbeige4.3-3B** (8.3 GB, does not fit on disk together with the archive and v1; ≈ 3.5 GB free), **Gemma-4-E2B** (available locally, but its per-layer embedding table `262144 × 8960` = 2.35 billion weights does not fit in 4 GB VRAM for the dictionary OMP search and has no mapping in AM20).
