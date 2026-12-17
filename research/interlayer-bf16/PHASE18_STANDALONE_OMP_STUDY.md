# Phase 18: standalone archive, self-dictionary OMP and a breakthrough to 35.817% (`10.26925 bpw`)

> [!NOTE]
> **Single final Phase 18 result (fully independent decompression):**
> - **Actual archive file on disk:** [qwen3.5-0.8B.p18.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p18.bin) — **`1 121 191 345 B`** (instead of the `1 746 872 384 B` of the original BF16 weights).
> - **Bitrate and compression by actual archive size:** **`10.26925 bpw`**, **`35.817%`** saving (`+0.805 pt` over Phase 17, **`-14 062 312 B`** vs Phase 17 and **`-55 763 924 B`** vs AmaFloat `.amaf v1`).
> - **Independent decompression in a separate process:** [18_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18_decode_verify.py) (no `safetensors` import, no access to `model.safetensors`, `168.4 s`, peak RSS `1037 MB`) restored **452 / 452** BF16 tensors with a **100% `SHA-256` match** ([ref_sha256_452.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/ref_sha256_452.json)) and reached EOF exactly.

---

## 1. Contribution of each direction in bytes (Phase 17 → Phase 18)

| Direction and tensor families | Phase 17 (bytes) | Phase 18 (bytes) | Saving (bytes) | Phase 17 `bpw` | Phase 18 `bpw` |
|---|---:|---:|---:|---:|---:|
| **1. `lm_embed`** (block-causal OMP `k=6, B=2048`) | 327 102 039 | **318 014 079** | **+9 087 960** | 10.29109 | **10.00517** |
| **2. `lm_linattn_*`** (120 orders + joint OMP + `b_het`) | 246 634 906 | **245 192 067** | **+1 442 839** | 10.35869 | **10.29809** |
| **3. `lm_mlp_*` + `mtp_mlp`** (6 orders + joint OMP + `embed->L17..23`) | 359 389 721 | **358 203 911** | **+1 185 810** | 10.44545 | **10.41099** |
| **4. `lm_fullattn_*` + `mtp_attn`** (GQA DAG + joint OMP) | 67 056 101 | **65 984 412** | **+1 071 689** | 10.43667 | **10.26987** |
| **5. `vis_merger`** (`fc1` 2×2 patch-phase DAG + OMP) | 16 487 656 | **15 851 154** | **+636 502** | 10.47788 | **10.07338** |
| **6. `vis_mlp_*`** (`fc2.T -> fc1` in 10/12 blocks + OMP) | 73 962 087 | **73 334 903** | **+627 184** | 10.44123 | **10.35269** |
| **7. `vis_attn_*`** (24 DAG orders + OMP) | 36 940 360 | **36 825 277** | **+115 083** | 10.42561 | **10.39313** |
| Small tensors, `AM18` header, LUTs and the names of 452 tensors | 7 680 787 | 7 785 542 | -104 755 | — | — |
| **TOTAL (actual archive `qwen3.5-0.8B.p18.bin`)** | **1 135 253 657** | **1 121 191 345** | **+14 062 312** | **10.39805** | **10.26925** |

---

## 2. Study by direction (positive and negative results)

### Direction 1: `embed_tokens` (29.11% of the model) — RD-VQ vs self-dictionary OMP
Script: [18a_embed_rd_vq_vs_omp.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18a_embed_rd_vq_vs_omp.py), results: [phase18a_embed.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase18a_embed.json).

1. **Rate-optimised VQ (RD-VQ, 6 IRLS iterations + NLL assignment):**
   - On a `32 768 / 16 384` row split, sweeping `K ∈ {32, 64, 128, 256}` showed that RD-VQ and L2-VQ practically coincide: `K=32` (`10.27256` vs `10.27267`), `K=64` (`10.27230` vs `10.27253`), `K=128` (`10.27519` vs `10.27956`).
   - **Reason:** at `D = 1024` the index cost `-log2 p(k)` (`~0.003 bpw`) is negligible compared with the sum over 1024 coordinates, and minimising the residual bitrate at fixed `col_sig` is almost equivalent to a weighted L1/L2 distance. A large bitrate reduction is limited not by the choice among 64 centroids but by the limited expressiveness of a fixed codebook.
2. **Self-dictionary block-causal OMP (`B_emb = 2048`, `k_omp = 6`, no codebook):**
   - Every new row is predicted as a linear combination of the `k=6` most correlated previously decoded rows of the vocabulary (`coef_q` 24 levels + `omp_idx` byte-split rANS / bitpack).
   - On three vocabulary slices (`40k`, `140k`, `220k`) the bitrate dropped to **`9.958–9.982 bpw`**, and over the whole tensor in the real archive it was **`10.00517 bpw`** (`318 014 079 B`, saving **`+9 087 960 B`**).
3. **Negative experiment — dyadic strided whitened OMP (`k=5,6,6,7,7`):**
   - With a dyadic sparse traversal (`idx % 16 == 0`, `% 16 == 8`, `% 8 == 4`, `% 4 == 2`, `% 2 == 1`) the `embed_tokens` bitrate worsened to `10.04609 bpw` (`319 314 511 B`, **`-1 300 432 B`** vs sequential traversal).
   - **Reason:** tokens in the `Qwen3.5` vocabulary are locally clustered by language/BPE ranges; with a dyadic traversal the first 50% of the vocabulary has a pool of only `15k–62k` rows instead of `124k–246k` in sequential order, and `k=7` adds extra pointer and coefficient bits.

### Direction 2: 18 Gated DeltaNet layers — all 120 orders and joint-pool OMP
Script: [18b_deltanet_120_orders.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18b_deltanet_120_orders.py), results: [phase18b_deltanet.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase18b_deltanet.json).

- An individual sweep of all `5! = 120` orders and all `5 × 16 = 80` parent subsets showed that the order of layer 12 (`O.T -> Z -> V -> Q -> K`) is **not universal**: optimal orders change with depth (e.g. `['O.T', 'V', 'Z', 'K', 'Q']` in L00, `['K', 'Q', 'V', 'O.T', 'Z']` in L01, `['K', 'O.T', 'V', 'Z', 'Q']` in L10..L16), giving **`+33 960 B`**.
- Adding block-causal OMP on top of the conjugate parents gave **`+1 289 669 B`** (`L00`: `+146 129 B`, `L10`: `+120 479 B`, `L14`: `+108 825 B`), and extending it to a joint cross-matrix pool + `b_het` in the archive brought the total DeltaNet gain to **`+1 442 839 B`**.

### Direction 3: Vision Transformer (12 blocks + `vis_merger`)
Script: [18c_vit_and_mlp_orders.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18c_vit_and_mlp_orders.py), results: [phase18c_vit_mlp.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase18c_vit_mlp.json).

- **ViT attention (all 24 orders per block):** blocks B00–B01 prefer `['V', 'Q', 'K', 'P.T']` and `['V', 'K', 'Q', 'P.T']`, most others `['K', 'Q', 'V', 'P.T']`. Together with OMP the saving was **`+115 083 B`**.
- **ViT MLP (both directions):** in **10 of 12 blocks** (all but B00 and B08) the reverse order **`fc2.T -> fc1`** (not `fc1 -> fc2.T`) was optimal, which with OMP brought **`+627 184 B`**.
- **Discovery in `vis_merger.linear_fc1` (`[3072, 3072]`):** regrouping the columns into the 4 spatial phases of a 2×2 patch (`[4, 768, 3072]`, cosine similarity `0.60–0.78`) allowed a 4-node DAG `P0 -> P1 -> P2 -> P3` with zero pointer cost + OMP, saving **`+636 502 B`** on one tensor (`10.07338 bpw` for `vis_merger`).

### Direction 4: 25 MLPs + 7 FullAttn + cross-layer transfer `embed -> MLP`
- **25 MLPs (6 orders per layer):** the global order `D.T -> G -> U` lost to per-layer orders (`G -> D.T -> U` in L00..L02 and L14..L21, `D.T -> U -> G` in L05..L13 and L23, `G -> U -> D.T` in MTP).
- **Cross-layer OMP `embed_tokens -> late MLP down_proj.T`:** a strong one-way dependence of the output projections of late layers on the `embed_tokens` token space was found: on `L0..L12` the gain is negative (`-0.02 .. -0.06 bpw`), but from `L18` (`+0.062 bpw`), `L23` (`+0.160 bpw`) and `MTP` (`+0.037 bpw`) the cross-layer `embed_even` dictionary gives a net saving, bringing the total over 25 MLPs to **`+1 185 810 B`**.
- **7 FullAttn (GQA 4:1 + joint OMP):** `q_proj` (`10.22558 bpw`), `o_proj` (`10.26351 bpw`) and `mtp_attn` (`10.27866 bpw`) brought **`+1 071 689 B`**.

---

## 3. Most promising patterns found but not yet implemented

1. **Global permutation of `embed_tokens` rows (MST / greedy nearest-neighbour path):**
   In sequential traversal the first blocks have a small pool, and distant language clusters are split apart. Ordering the rows by a minimum spanning tree (or hierarchical clusters) lets the parent index be sent as a short offset (delta pointer) and could give another `~1.5–2.5 MB` on `embed_tokens`.
2. **Adaptive `k_i ∈ {0..10}` per row and delta-pointer compression:**
   Different rows in `embed_tokens`, `FullAttn` and `DeltaNet` have different degrees of degeneracy: simple rows want `k=1..2`, complex ones `k=8..10`. An adaptive R-D choice of `k_i` would remove the excess `0.02–0.05 bpw` spent on pointers and coefficients.
3. **Cross-layer dictionary bank `L_{l-k}..L_{l-1}` for root matrices:**
   Confirmed experimentally on the pairs `L11.MLP -> L12.down.T` (`+0.0332 bpw`) and `L22.MLP -> L23.down.T` (`+0.0822 bpw`). Keeping a sliding window of the decoded matrices of the previous 1–2 layers as an OMP pool for `down_proj.T` and `out_proj.T` could further compress all root nodes of the middle and upper layers.
4. **Non-uniform `asinh` LUT grid for the CDF coder and grouping of small tensors:**
   Extending `fast_cdf_coder.c` with a non-uniform (`asinh`) grid would increase node density at the centre of the distribution, and packing the 146 small norm/bias tensors into one stream would remove `~105 KB` of header overhead.

---

## 4. Phase 18 artifacts
- Archive and reference hashes: [qwen3.5-0.8B.p18.bin](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/qwen3.5-0.8B.p18.bin), [ref_sha256_452.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/ref_sha256_452.json)
- Deterministic core, encoder and independent decoder: [p18_codec_core.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/p18_codec_core.py), [18_encode_archive.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18_encode_archive.py), [18_decode_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18_decode_verify.py)
- Per-direction scripts and results: [18a_embed_rd_vq_vs_omp.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18a_embed_rd_vq_vs_omp.py), [18b_deltanet_120_orders.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18b_deltanet_120_orders.py), [18c_vit_and_mlp_orders.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/18c_vit_and_mlp_orders.py), [phase18_archive_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase18_archive_verified.json)
