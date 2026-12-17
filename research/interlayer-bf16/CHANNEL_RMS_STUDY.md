# Cross-layer correlation of channel RMS profiles (r = 0.98–0.996) in Qwen3.5-0.8B

> [!NOTE]
> **Main result:**
> 1. We fully explained the nature of the cross-layer correlation `r = 0.98–0.996`, its exact information-theoretic ceiling and the hidden post-RMS structure of the channels (including the role of the **fractional log₂ phase $\phi_c$** and the **two-axis scale**).
> 2. A new channel-aware C-rANS codec (**per-channel `embed_tokens` + two-axis shift-phase normalisation `dual_shift_phi8`**) was built and **verified bit-exactly on all 452/452 BF16 tensors** (`873 436 192` weights). It reduced the model from **1 153 117 207 B (`10.5617` bpw, `33.99%`)** to **1 144 757 986 B (`10.4851` bpw, `34.47%` saving)** — an extra **+8.36 MB** of net saving over Phase 6 and **+32.20 MB** over AmaFloat `.amaf` (`32.63%`).

---

## 1. Why are channel RMS profiles so strongly correlated?

Analysis of all **208 `log2(RMS)` vectors** of residual-stream channels (`d=1024` in LM/MTP/`embed_tokens`, `d=768` in ViT) in [07_channel_rms_mechanisms.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/07_channel_rms_mechanisms.py) showed:

1. **Global low rank of the profiles:** just **10 global SVD modes** (out of 208 vectors) explain **90% of all variance** of `log2(RMS)` across the model (`20` modes — 95%, `46` modes — 99%).
2. **This is NOT a multiply-divide calibration symmetry (`writer * gamma`) but persistent residual-stream channels:**
   - Under pure Pre-Norm scale invariance ($\tilde{x} = \gamma \odot \text{RMSNorm}(x)$) a growth of the writer weight $\sigma_c^{\text{writer}}$ would be compensated by a drop of $|\gamma_c|$ ($r < 0$).
   - In reality **two independent writers** inside one layer (`mlp.down_proj` and `linear_attn.out_proj`/`self_attn.o_proj`) correlate in `log2(RMS)` with mean **`r = +0.9358`**, and they correlate **positively** with `post_attention_layernorm` (`r = +0.3651`), the next `input_layernorm` (`r = +0.3148`) and the reader `mlp.gate_proj` (`r = +0.5444`).
   - The same effect is seen in the ViT (`d=768`): `vis.mlp.fc2` correlates between adjacent layers with `r = 0.8525`, and `vis.attn.proj` with `r = 0.6531`.
   - **Cause:** the residual stream $x_{l+1} = x_l + f_l(x_l)$ carries dedicated "high-amplitude" and "quiet" channels through all 24 layers; to keep gradients and contributions to those channels balanced, all projections scale their weights consistently along the same indices `c`.

---

## 2. Why does pure channel RMS give only ~0.091 bpw on `down_proj`?

The exact Gaussian/scale Jensen ceiling $\Delta H_{\text{Jensen}} = \frac{1}{2}\log_2(\text{mean}(\sigma_c^2)) - \text{mean}(\log_2 \sigma_c)$ was measured in Phase 7 for each model family:

| Family | Share of model | `CV(rms)` | `max / min` | Jensen ceiling | Potential (Mbit) |
|---|---:|---:|---:|---:|---:|
| `lm_embed` (`embed_tokens` columns) | 29.11% | 0.191 | 4.7× | **0.0446 bpw** | 11.34 |
| `lm_linattn_in_proj_qkv` | 12.97% | 0.080 | 2.0× | 0.0110 bpw | 1.24 |
| `lm_mlp_down` | 10.08% | 0.194 | 8.6× | **0.0677 bpw** | 5.96 |
| `lm_mlp_gate` / `lm_mlp_up` | 20.16% | 0.080 / 0.114 | 2.7× / 3.7× | 0.0100 / 0.0222 bpw | 0.88 / 1.96 |
| `lm_linattn_out_proj` | 4.32% | 0.209 | 10.4× | **0.0842 bpw** | 3.18 |
| `lm_fullattn_o_proj` | 1.44% | 0.216 | 9.1× | **0.0919 bpw** | 1.16 |
| **Whole model (pure channel RMS)** | **100%** | — | — | **0.03342 bpw** | **29.19 Mbit** |

**Why so little with `max/min = 8.6x–14.8x`?**
1. The log of the scale depends on the **variance of $\log_2 \sigma_c$** over all 1024 channels, not on the `max/min` extremes. Most channels have `CV ≈ 0.08–0.21` (±15–20% around the median), and the outliers are concentrated in a few channels.
2. On `L12.mlp.down_proj` the Jensen ceiling is `0.1030 bpw`, so the Phase 5B result (`0.0909 bpw`) already captured **88%** of the theoretical maximum of pure channel RMS.

---

## 3. What hides inside channels AFTER RMS normalisation?

In [08_post_rms_channel_anatomy.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/08_post_rms_channel_anatomy.py) we normalised every channel $\tilde{W}_c^{(L)} = W_c^{(L)} / \sigma_c^{(L)}$ and checked all moments, head structure, the fractional phase $\phi_c$ and bit-level predictability:

1. **Higher moments and coordinates after normalisation:**
   - **Mean and sign (`r_norm_mean ≈ 0.00`, `r_sign_bias ≈ -0.01..-0.04`):** there is no cross-layer per-channel sign consistency.
   - **Individual weights (including the top 32 loud, quiet and heaviest-tailed channels):** `r_wn_coord ≈ 0.000..0.004` — the weights are fully independent.
   - **Distribution shape (`r_log_kurtosis = 0.31..0.82`, `r_sparsity = 0.27..0.48`):** the tail-heaviness and sparsity of channels persist across layers!
2. **Origin of the extreme kurtosis (`378.4` in `o_proj`, `98.3` in `gate_proj`, `76.7` in `down_proj`):**
   - In `o_proj` (channel `425`, `kurt = 378.35`) just **5 individual weights carry 49.45% of the channel's energy** (`max|wn| = 29.61`), while the RMS spread between attention heads inside one channel reaches `3.89×` (and the 2D `channel × head` structure adds `+0.0366 bpw` in `o_proj` and `+0.0516 bpw` in `out_proj` on top of channel RMS!).
   - The same channels (`510, 376, 565, 602`) have extreme kurtosis in several projections at once.
3. **Key BF16 effect — the fractional `log2` phase $\phi_c = \log_2(\sigma_c) \bmod 1$:**
   - In `L12.mlp.down_proj` the integer octave shift `k_c = floor(log2(rms_c))` lowers `H(exp8)` by **`+0.0281 bpw`**, and **the fractional phase $\phi_c$ (8 bins) adds another `+0.0564 bpw`** (twice the octave shift itself!) -> **`+0.0845 bpw`** on the exponent in total.
   - In `L11.self_attn.o_proj` `(k_c, phi_c)` gives **`+0.1364 bpw`** (`+0.0951` on bit `b10`, `+0.0561` on `b9`, `+0.0156` on `b8`).
4. **Can the sign and mantissa bits be predicted from the channel profile?**
   - In `L12.mlp.down_proj` knowing `exp8` of the weight lowers the mantissa entropy to `6.9312 bpw`, and `(e_shift, phi8)` adds another `~0.0025 bpw`.
   - But a direct test with a **GPU MLP** (`L12 -> L13`, trained on 25 features of the cross-layer channel profile + the top bits of the target weight) gave **exactly `0.0000 bpb`** on `b15` (sign), `b6`, `b4`, `b0`. Post-RMS mantissas and signs are not predictable from the channel profile.

---

## 4. Optimisation and full 452/452 verification of the lossless codec (Phases 9–10)

In [09_channel_codec_optimization.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/09_channel_codec_optimization.py) we found two schemes that, on a real C-rANS (counting **all** tables and metadata), clearly beat the baseline `joint_c_rans`:

1. **Two-axis shift-phase normalisation `dual_shift_phi8`** for dense 2D matrices:
   the logs of row and column scales `log2(row_rms_i) + log2(col_rms_j) - log2(global_rms)` (quantised in `1/8` octave steps = 6 bits per row/column) are merged into one shift `k_{i,j}` and phase `phi_{i,j} ∈ {0..7}`, and `se' = (sign, exp8 - k_{i,j})` is coded in the context of `phi_{i,j}`. This captures both the **cross-layer channel RMS** and the **head/neuron structure** on the orthogonal axis:
   - `11.self_attn.o_proj`: `10.6980 -> 10.5384 bpw` (**+0.1595 bpw**)
   - `12.linear_attn.out_proj`: `10.6968 -> 10.5485 bpw` (**+0.1483 bpw**)
   - `12.linear_attn.in_proj_qkv`: `10.6501 -> 10.5374 bpw` (**+0.1127 bpw**)
   - `12.mlp.gate_proj`: `10.6334 -> 10.5348 bpw` (**+0.0986 bpw**)
   - `12.mlp.down_proj`: `10.6062 -> 10.5127 bpw` (**+0.0934 bpw**)
2. **Per-channel C-rANS + deduplication of 266 rows for `embed_tokens`** (`29.11%` of the model):
   each of the 1024 `embed_tokens` columns holds `248 054` unique weights, so a separate C-rANS per column pays for its tables with a huge margin, lowering the bitrate from `10.4981 bpw` to **`10.4017 bpw`** (**34.99% saving** on the largest tensor of the model!).

### Full bit-exact verification ([10_full_model_channel_codec_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/10_full_model_channel_codec_verify.py))

| Stage / codec | Size (bytes) | Bits/weight (bpw) | Saving vs BF16 | Verification |
|---|---:|---:|---:|---|
| Raw BF16 (`.safetensors`) | 1 746 872 384 | 16.0000 | 0.00% | reference |
| AmaFloat `.amaf` v1 | ~1 176 955 268 | 10.7800 | 32.63% | SHA-256 |
| Phase 6 `joint_c_rans` | 1 153 117 207 | 10.5617 | 33.99% | 452/452 SHA-256 OK |
| **Phase 10 Channel-Aware C-rANS** | **1 144 757 986** | **10.4851** | **34.47%** | **452/452 bit-exact OK** |

- `dual_shift_phi8` was applied to **199** dense matrices (plus per-channel `embed_tokens` and dedicated 2D/temporal codecs for `visual` and `layernorm`).
- Saving over Phase 6: **8 359 221 bytes**; over `.amaf` v1: **32 197 283 bytes**.

---

## Artifacts of this stage
- [scripts/07_channel_rms_mechanisms.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/07_channel_rms_mechanisms.py) → [results/phase7_channel_mechanisms.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase7_channel_mechanisms.json)
- [scripts/08_post_rms_channel_anatomy.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/08_post_rms_channel_anatomy.py) → [results/phase8_post_rms_anatomy.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase8_post_rms_anatomy.json)
- [scripts/09_channel_codec_optimization.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/09_channel_codec_optimization.py) → [results/phase9_channel_codec_sweep.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase9_channel_codec_sweep.json)
- [scripts/10_full_model_channel_codec_verify.py](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts/10_full_model_channel_codec_verify.py) → [results/phase10_full_channel_verified.json](file:///home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase10_full_channel_verified.json)
