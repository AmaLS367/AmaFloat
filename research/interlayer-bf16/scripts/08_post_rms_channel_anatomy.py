"""Step 2 (Phase 8): Post-RMS channel anatomy — higher moments, kurtosis origin, log2 phase, and GPU bit predictability."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from common import (
    MODEL_PATH,
    RESULTS_DIR,
    bf16_u16_to_float,
    cleanup,
    cond_cross_entropy_oot,
    empirical_entropy,
    ensure_dirs,
    log_experiment,
)


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def channel_moments(w: np.ndarray, axis_reduce: int) -> Dict[str, np.ndarray]:
    """Compute per-channel RMS, normalized mean, sign_p1, excess kurtosis, and sparsity(|w_norm|<0.25)."""
    # Make channel axis 0
    arr = w if axis_reduce == 1 else w.T
    rms = np.sqrt((arr * arr).mean(axis=1)) + 1e-12
    wn = arr / rms[:, None]
    mu_n = wn.mean(axis=1)
    p_neg = (arr < 0).mean(axis=1)
    kurt = ((wn - mu_n[:, None]) ** 4).mean(axis=1)
    sparse = (np.abs(wn) < 0.25).mean(axis=1)
    return {"rms": rms, "mu_n": mu_n, "p_neg": p_neg, "kurt": kurt, "sparse": sparse, "wn": wn}


def analyze_post_rms_persistence() -> Dict[str, Any]:
    """Check cross-layer persistence of normalized mean, sign bias, kurtosis, and sparsity."""
    res: Dict[str, Any] = {}
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for fam, l_pairs, ax in [
            ("mlp.down_proj", [(l, l + 1) for l in [0, 5, 11, 12, 22]], 1),
            ("mlp.gate_proj", [(l, l + 1) for l in [0, 11, 12, 22]], 0),
            ("linear_attn.out_proj", [(0, 1), (12, 13), (21, 22)], 1),
            ("self_attn.o_proj", [(3, 7), (11, 15), (19, 23)], 1),
        ]:
            r_mu, r_pneg, r_kurt, r_sp = [], [], [], []
            r_wn_top32, r_wn_bot32, r_wn_kurt32, r_wn_all = [], [], [], []
            for l1, l2 in l_pairs:
                k1 = f"model.language_model.layers.{l1}.{fam}.weight"
                k2 = f"model.language_model.layers.{l2}.{fam}.weight"
                w1 = sf.get_tensor(k1).to(torch.float32).numpy()
                w2 = sf.get_tensor(k2).to(torch.float32).numpy()
                m1 = channel_moments(w1, ax)
                m2 = channel_moments(w2, ax)
                r_mu.append(round(float(np.corrcoef(m1["mu_n"], m2["mu_n"])[0, 1]), 4))
                r_pneg.append(round(float(np.corrcoef(m1["p_neg"], m2["p_neg"])[0, 1]), 4))
                r_kurt.append(round(float(np.corrcoef(np.log1p(m1["kurt"]), np.log1p(m2["kurt"]))[0, 1]), 4))
                r_sp.append(round(float(np.corrcoef(m1["sparse"], m2["sparse"])[0, 1]), 4))

                # Normalized coordinate-wise correlation in extreme channel subsets
                top32 = np.argsort(-m1["rms"])[:32]
                bot32 = np.argsort(m1["rms"])[:32]
                k32 = np.argsort(-m1["kurt"])[:32]
                r_wn_top32.append(round(float(np.corrcoef(m1["wn"][top32].ravel(), m2["wn"][top32].ravel())[0, 1]), 5))
                r_wn_bot32.append(round(float(np.corrcoef(m1["wn"][bot32].ravel(), m2["wn"][bot32].ravel())[0, 1]), 5))
                r_wn_kurt32.append(round(float(np.corrcoef(m1["wn"][k32].ravel(), m2["wn"][k32].ravel())[0, 1]), 5))
                r_wn_all.append(round(float(np.corrcoef(m1["wn"].ravel(), m2["wn"].ravel())[0, 1]), 5))
                del w1, w2, m1, m2
            res[fam] = {
                "pairs": [f"L{a}-L{b}" for a, b in l_pairs],
                "r_norm_mean": r_mu,
                "r_sign_bias": r_pneg,
                "r_log_kurtosis": r_kurt,
                "r_sparsity": r_sp,
                "r_wn_coord_top32_rms": r_wn_top32,
                "r_wn_coord_bot32_rms": r_wn_bot32,
                "r_wn_coord_top32_kurt": r_wn_kurt32,
                "r_wn_coord_all": r_wn_all,
            }
    cleanup()
    return res


def analyze_kurtosis_origin() -> Dict[str, Any]:
    """Inspect top-kurtosis channels in o_proj, out_proj, down_proj, gate_proj: head-block structure vs isolated spikes."""
    out = {}
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for nm, ax, n_heads in [
            ("model.language_model.layers.11.self_attn.o_proj.weight", 1, 8),
            ("model.language_model.layers.12.linear_attn.out_proj.weight", 1, 16),
            ("model.language_model.layers.12.mlp.down_proj.weight", 1, 16),
            ("model.language_model.layers.12.mlp.gate_proj.weight", 0, 16),
        ]:
            w = sf.get_tensor(nm).to(torch.float32).numpy()
            m = channel_moments(w, ax)
            wn = m["wn"]  # [1024, inner]
            inner = wn.shape[1]
            head_dim = inner // n_heads
            top5 = np.argsort(-m["kurt"])[:5]
            details = []
            for c in top5:
                row = wn[c]
                # Head-level RMS inside this channel
                h_rms = np.sqrt((row.reshape(n_heads, head_dim) ** 2).mean(axis=1))
                # Max single weight |wn| and top-5 weights fraction of energy
                abs_r = np.abs(row)
                top5_e = float((np.sort(abs_r)[-5:] ** 2).sum() / (abs_r ** 2).sum())
                details.append(
                    {
                        "ch": int(c),
                        "kurt": round(float(m["kurt"][c]), 2),
                        "rms": round(float(m["rms"][c]), 5),
                        "max_abs_wn": round(float(abs_r.max()), 2),
                        "top5_weights_energy_frac": round(top5_e, 4),
                        "head_rms_max_min_ratio": round(float(h_rms.max() / max(h_rms.min(), 1e-8)), 2),
                    }
                )
            # Also check how much (channel x head) variance exists across ALL 1024 channels
            wn_heads = wn.reshape(1024, n_heads, head_dim)
            ch_head_rms = np.sqrt((wn_heads ** 2).mean(axis=2))  # [1024, n_heads]
            g_ceil_head = float(0.5 * np.log2((ch_head_rms ** 2).mean()) - np.log2(np.maximum(ch_head_rms, 1e-12)).mean())
            out[nm.split(".layers.")[-1]] = {
                "top5_kurt_channels": details,
                "post_rms_channel_x_head_jensen_bpw": round(g_ceil_head, 5),
            }
            del w, m
    cleanup()
    return out


def analyze_log2_phase_and_bits() -> Dict[str, Any]:
    """
    Decompose out-of-sample bit-level and (sign, exp8, mant7) gains from:
      1) integer octave shift k_c = floor(log2(rms_c))
      2) fractional phase phi_c = log2(rms_c) mod 1 (8 bins)
      3) mant7 | (exp8, phi_c)
      4) per-channel sign bias
    """
    out = {}
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for nm, ax in [
            ("model.language_model.layers.12.mlp.down_proj.weight", 1),
            ("model.language_model.layers.12.linear_attn.out_proj.weight", 1),
            ("model.language_model.layers.11.self_attn.o_proj.weight", 1),
            ("model.language_model.layers.12.linear_attn.in_proj_qkv.weight", 0),
        ]:
            t = sf.get_tensor(nm)
            u = t.view(torch.uint16).numpy()
            w = t.to(torch.float32).numpy()
            if ax == 0:
                u = u.T
                w = w.T
            # u: [1024, inner]
            n_ch, inner = u.shape
            h = inner // 2
            # Compute channel rms on train half (cols 0..h) ONLY for strict OOT!
            rms_tr = np.sqrt((w[:, :h] ** 2).mean(axis=1))
            log2_rms = np.log2(np.maximum(rms_tr, 1e-12))
            k_c = np.floor(log2_rms).astype(np.int32)
            phi_c = np.clip(np.floor((log2_rms - k_c) * 8).astype(np.int64), 0, 7)

            # Target arrays
            exp8 = ((u >> 7) & 0xFF).astype(np.int64)
            sign = ((u >> 15) & 1).astype(np.int64)
            mant7 = (u & 0x7F).astype(np.int64)

            # Shift-normalized exponent e' = clip(exp8 - (k_c + 127) + 16, 0, 31) (BF16 exp bias is 127)
            e_shift = np.clip(exp8 - (k_c[:, None] + 127) + 16, 0, 31)
            phi_grid = np.broadcast_to(phi_c[:, None], (n_ch, inner))
            ch_grid = np.broadcast_to(np.arange(n_ch, dtype=np.int64)[:, None], (n_ch, inner))

            # Marginal OOT baselines on eval half (cols h..)
            h_exp_va = empirical_entropy(exp8[:, h:], 256)
            h_sign_va = empirical_entropy(sign[:, h:], 2)
            h_mant_va = empirical_entropy(mant7[:, h:], 128)

            # 1) Conditional exp8 given k_c (via e_shift marginal)
            ce_exp_given_k = empirical_entropy(e_shift[:, h:], 32)
            # 2) Conditional e_shift given phi_c (8 bins)
            ce_exp_given_k_phi = cond_cross_entropy_oot(phi_grid[:, :h], e_shift[:, :h], phi_grid[:, h:], e_shift[:, h:], 8, 32, alpha=0.5)
            # 3) Conditional sign given channel_id
            ce_sign_given_ch = cond_cross_entropy_oot(ch_grid[:, :h], sign[:, :h], ch_grid[:, h:], sign[:, h:], n_ch, 2, alpha=0.5)
            # 4) Conditional mant7 given exp8 vs given (e_shift, phi_c)
            ce_mant_given_exp = cond_cross_entropy_oot(exp8[:, :h], mant7[:, :h], exp8[:, h:], mant7[:, h:], 256, 128, alpha=0.5)
            ctx_ep = e_shift * 8 + phi_grid
            ce_mant_given_ep = cond_cross_entropy_oot(ctx_ep[:, :h], mant7[:, :h], ctx_ep[:, h:], mant7[:, h:], 256, 128, alpha=0.5)

            # 5) Per-bit OOT gains from (k_c, phi_c) for b14..b0
            bit_gains = {}
            for b in [15, 10, 9, 8, 7, 6, 5, 4, 3, 0]:
                bk = ((u >> b) & 1).astype(np.int64)
                hb = empirical_entropy(bk[:, h:], 2)
                if b == 15:
                    ceb = ce_sign_given_ch
                else:
                    # Context: k_phi (mapped to 64 bins)
                    k_rel = np.clip(k_c - int(np.median(k_c)) + 4, 0, 7)
                    ctx_b = np.broadcast_to((k_rel * 8 + phi_c)[:, None], (n_ch, inner))
                    ceb = cond_cross_entropy_oot(ctx_b[:, :h], bk[:, :h], ctx_b[:, h:], bk[:, h:], 64, 2, alpha=0.5)
                bit_gains[f"b{b}"] = round(hb - ceb, 5)

            out[nm.split(".layers.")[-1]] = {
                "H_exp_va": round(h_exp_va, 5),
                "CE_exp_given_k": round(ce_exp_given_k, 5),
                "CE_exp_given_k_phi8": round(ce_exp_given_k_phi, 5),
                "gain_exp_from_k": round(h_exp_va - ce_exp_given_k, 5),
                "gain_exp_from_phi8_extra": round(ce_exp_given_k - ce_exp_given_k_phi, 5),
                "gain_exp_total_oot": round(h_exp_va - ce_exp_given_k_phi, 5),
                "gain_sign_given_ch_oot": round(h_sign_va - ce_sign_given_ch, 5),
                "CE_mant_given_exp": round(ce_mant_given_exp, 5),
                "CE_mant_given_e_shift_phi": round(ce_mant_given_ep, 5),
                "extra_mant_gain_from_phi": round(ce_mant_given_exp - ce_mant_given_ep, 5),
                "bit_gains_oot": bit_gains,
            }
            del t, u, w
    cleanup()
    return out


def gpu_channel_bit_predictor() -> Dict[str, Any]:
    """
    Train GPU MLP on channel cross-layer profile + target higher bits to test if
    any extra bit-level predictability exists in b6, b5, b4, b3, b0 on down_proj L12 (test on L13!).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        # Build 1024-dim channel features from L0..L10 down_proj + L11 down_proj + L12.post_ln
        ch_feats = []
        for l in [8, 9, 10, 11]:
            w = sf.get_tensor(f"model.language_model.layers.{l}.mlp.down_proj.weight").to(torch.float32).numpy()
            m = channel_moments(w, 1)
            lr = np.log2(m["rms"])
            phi = lr - np.floor(lr)
            ch_feats.extend([lr, np.sin(2 * np.pi * phi), np.cos(2 * np.pi * phi), np.log1p(m["kurt"]), m["mu_n"], m["p_neg"]])
            del w, m
        ln12 = sf.get_tensor("model.language_model.layers.12.post_attention_layernorm.weight").to(torch.float32).numpy()
        ch_feats.append(np.log2(np.abs(ln12) + 1e-8))
        C_tr = np.stack(ch_feats, axis=1).astype(np.float32)  # [1024, 25]

        # Same features shifted +1 layer for L13 transfer test
        ch_feats13 = []
        for l in [9, 10, 11, 12]:
            w = sf.get_tensor(f"model.language_model.layers.{l}.mlp.down_proj.weight").to(torch.float32).numpy()
            m = channel_moments(w, 1)
            lr = np.log2(m["rms"])
            phi = lr - np.floor(lr)
            ch_feats13.extend([lr, np.sin(2 * np.pi * phi), np.cos(2 * np.pi * phi), np.log1p(m["kurt"]), m["mu_n"], m["p_neg"]])
            del w, m
        ln13 = sf.get_tensor("model.language_model.layers.13.post_attention_layernorm.weight").to(torch.float32).numpy()
        ch_feats13.append(np.log2(np.abs(ln13) + 1e-8))
        C_te = np.stack(ch_feats13, axis=1).astype(np.float32)

        u12 = sf.get_tensor("model.language_model.layers.12.mlp.down_proj.weight").view(torch.uint16).numpy()  # [1024, 3584]
        u13 = sf.get_tensor("model.language_model.layers.13.mlp.down_proj.weight").view(torch.uint16).numpy()

    # Subsample 512 cols of L12 for train, 512 cols of L13 for transfer test (N = 524,288)
    mu_c = C_tr.mean(axis=0, keepdims=True)
    sd_c = C_tr.std(axis=0, keepdims=True) + 1e-6
    C_trn = (C_tr - mu_c) / sd_c
    C_ten = (C_te - mu_c) / sd_c

    def make_xy(u_mat: np.ndarray, c_mat: np.ndarray, cols_slice: slice) -> Tuple[np.ndarray, np.ndarray]:
        us = u_mat[:, cols_slice]  # [1024, 512]
        nc, ni = us.shape
        c_rep = np.repeat(c_mat, ni, axis=0)
        u_flat = us.ravel()
        return c_rep, u_flat

    X_base_tr, u_tr = make_xy(u12, C_trn, slice(0, 512))
    X_base_te, u_te = make_xy(u13, C_ten, slice(0, 512))

    res = {}
    for b_idx in [15, 6, 4, 0]:
        if b_idx == 15:
            X_tr = X_base_tr
            X_te = X_base_te
        else:
            def add_high_bits(xb: np.ndarray, uv: np.ndarray) -> np.ndarray:
                cols_e = [((uv >> 15) & 1).astype(np.float32), ((uv >> 7) & 0xFF).astype(np.float32) / 255.0]
                for hb in range(6, b_idx, -1):
                    cols_e.append(((uv >> hb) & 1).astype(np.float32))
                return np.concatenate([xb, np.stack(cols_e, axis=1)], axis=1)
            X_tr = add_high_bits(X_base_tr, u_tr)
            X_te = add_high_bits(X_base_te, u_te)

        y_tr = ((u_tr >> b_idx) & 1).astype(np.float32)
        y_te = ((u_te >> b_idx) & 1).astype(np.float32)
        p1 = float(y_te.mean())
        h_marg = 0.0 if (p1 <= 0 or p1 >= 1) else float(-p1 * math.log2(p1) - (1 - p1) * math.log2(1 - p1))

        Xt = torch.from_numpy(X_tr).to(device)
        yt = torch.from_numpy(y_tr).to(device)
        Xev = torch.from_numpy(X_te).to(device)
        yev = torch.from_numpy(y_te).to(device)

        net = nn.Sequential(nn.Linear(X_tr.shape[1], 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        bs = 16384
        for _ in range(5):
            perm = torch.randperm(Xt.shape[0], device=device)
            for i in range(0, Xt.shape[0], bs):
                b = perm[i : i + bs]
                loss = F.binary_cross_entropy_with_logits(net(Xt[b]).squeeze(-1), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            bce = float(F.binary_cross_entropy_with_logits(net(Xev).squeeze(-1), yev).item()) / math.log(2.0)
        res[f"b{b_idx}"] = {"H_marg_te": round(h_marg, 5), "BCE_te": round(bce, 5), "gain_bpb": round(h_marg - bce, 5)}
        del Xt, yt, Xev, yev, net

    cleanup()
    return res


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 8: Post-RMS Channel Anatomy (RSS={rss_mb():.0f}MB)...", flush=True)

    p_pers = analyze_post_rms_persistence()
    print(f"1. Post-RMS moment persistence done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    p_kurt = analyze_kurtosis_origin()
    print(f"2. Kurtosis origin done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    p_phi = analyze_log2_phase_and_bits()
    print(f"3. Log2 phase & bit gains done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    p_gpu = gpu_channel_bit_predictor()
    print(f"4. GPU channel bit predictor done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    out = {
        "post_rms_persistence": p_pers,
        "kurtosis_origin": p_kurt,
        "log2_phase_and_bits": p_phi,
        "gpu_channel_bit_predictor_L12_to_L13": p_gpu,
    }
    with open(RESULTS_DIR / "phase8_post_rms_anatomy.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P8_post_rms_channel_anatomy",
        phase="phase8",
        hypothesis="Post-RMS higher moments, kurtosis origin, log2 phase phi_c, and GPU bit predictability",
        scope="lm_channels_d1024",
        split="50/50_oot_and_L12_to_L13",
        n_weights=1024 * 3584,
        baseline_bpw=10.5708,
        metric_in_sample=p_phi["12.mlp.down_proj.weight"]["gain_exp_total_oot"],
        metric_heldout=p_phi["12.mlp.down_proj.weight"]["gain_exp_total_oot"],
        overhead_bpw=0.0,
        net_gain_bpw=p_phi["12.mlp.down_proj.weight"]["gain_exp_total_oot"],
        status="diagnostic",
        details=out,
    )

    print("\n=== PHASE 8 SUMMARY ===")
    print("Persistence (down_proj):", json.dumps(p_pers["mlp.down_proj"], indent=2))
    print("Kurtosis origin:", json.dumps(p_kurt, indent=2))
    print("Log2 phase & bit gains:", json.dumps(p_phi, indent=2))
    print("GPU channel bit predictor (L12->L13):", p_gpu)


if __name__ == "__main__":
    main()
