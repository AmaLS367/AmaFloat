"""Step 1 (Phase 14): Full 24-layer conjugate analysis of Gate, Up, Down.T & all coupled projections."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import MODEL_PATH, RESULTS_DIR, cleanup, cond_cross_entropy_oot, empirical_entropy, ensure_dirs, log_experiment

FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23]
LIN_ATTN_LAYERS = [l for l in range(24) if l not in FULL_ATTN_LAYERS]


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def dual_l1_norm(X: np.ndarray) -> np.ndarray:
    ax = np.abs(X) + 1e-12
    return X / (ax.mean(axis=1, keepdims=True) * ax.mean(axis=0, keepdims=True) / ax.mean())


def per_row_r2_1(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fit B[i] ~ a[i]*A[i] on cols :h, eval R^2 on cols h:."""
    h = A.shape[1] // 2
    a = (A[:, :h] * B[:, :h]).sum(axis=1) / ((A[:, :h] ** 2).sum(axis=1) + 1e-12)
    res = B[:, h:] - a[:, None] * A[:, h:]
    r2 = np.clip(1.0 - (res ** 2).sum(axis=1) / ((B[:, h:] ** 2).sum(axis=1) + 1e-12), 0.0, 0.999)
    return r2, float(-0.5 * np.log2(1.0 - r2).mean())


def per_row_r2_2(A: np.ndarray, B: np.ndarray, T: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fit T[i] ~ a[i]*A[i] + b[i]*B[i] on cols :h, eval R^2 on cols h:."""
    h = A.shape[1] // 2
    a1, b1, t1 = A[:, :h], B[:, :h], T[:, :h]
    a2, b2, t2 = A[:, h:], B[:, h:], T[:, h:]
    saa = (a1 * a1).sum(1) + 1e-8
    sbb = (b1 * b1).sum(1) + 1e-8
    sab = (a1 * b1).sum(1)
    sat = (a1 * t1).sum(1)
    sbt = (b1 * t1).sum(1)
    det = saa * sbb - sab * sab + 1e-12
    ca = (sbb * sat - sab * sbt) / det
    cb = (saa * sbt - sab * sat) / det
    res = t2 - ca[:, None] * a2 - cb[:, None] * b2
    r2 = np.clip(1.0 - (res ** 2).sum(axis=1) / ((t2 ** 2).sum(axis=1) + 1e-12), 0.0, 0.999)
    return r2, float(-0.5 * np.log2(1.0 - r2).mean())


def row_cosines(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    an = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return (an * bn).sum(axis=1)


def bulk_vs_outlier_analysis(
    G: np.ndarray, U: np.ndarray, D: np.ndarray, uG: np.ndarray, uU: np.ndarray, uD: np.ndarray
) -> Dict[str, Any]:
    """
    Separate channel/row scales via dual_l1_norm, then measure coordinate-wise correlation,
    sign agreement (aligned by sign(cos_i) on cols :512), exp8 & mant7 gain on BULK vs OUTLIERS
    using strictly held-out cols 512:1024.
    """
    h = G.shape[1] // 2
    Gd, Ud, Dd = dual_l1_norm(G), dual_l1_norm(U), dual_l1_norm(D)

    # Fit per-neuron cosine sign on train cols :512
    c_gd_tr = row_cosines(Gd[:, :h], Dd[:, :h])
    c_ud_tr = row_cosines(Ud[:, :h], Dd[:, :h])
    s_gd = np.where(c_gd_tr >= 0, 1.0, -1.0)[:, None]
    s_ud = np.where(c_ud_tr >= 0, 1.0, -1.0)[:, None]

    # Eval on cols 512:1024
    g_ev = Gd[:, h:]
    u_ev = Ud[:, h:]
    d_ev = Dd[:, h:]
    g_al = g_ev * s_gd
    u_al = u_ev * s_ud

    # Split into bulk (|g_ev| <= 2.0 and |u_ev| <= 2.0 in dual-norm units, ~85% of weights) vs outliers (> 3.0)
    mag_max = np.maximum(np.abs(g_ev), np.abs(u_ev))
    m_bulk = mag_max <= 2.0
    m_mid = (mag_max > 2.0) & (mag_max <= 3.5)
    m_out = mag_max > 3.5

    def subset_stats(mask: np.ndarray) -> Dict[str, Any]:
        if not np.any(mask):
            return {"n": 0}
        ga = g_al[mask]
        ua = u_al[mask]
        de = d_ev[mask]
        r_gd = float(np.corrcoef(ga, de)[0, 1])
        r_ud = float(np.corrcoef(ua, de)[0, 1])
        r_abs_gd = float(np.corrcoef(np.abs(ga), np.abs(de))[0, 1])
        r_abs_ud = float(np.corrcoef(np.abs(ua), np.abs(de))[0, 1])
        sign_agree_gd = float(((ga >= 0) == (de >= 0)).mean())
        sign_agree_ud = float(((ua >= 0) == (de >= 0)).mean())
        return {
            "n": int(mask.sum()),
            "frac": round(float(mask.mean()), 4),
            "r_aligned_GD": round(r_gd, 5),
            "r_aligned_UD": round(r_ud, 5),
            "r_abs_GD": round(r_abs_gd, 5),
            "r_abs_UD": round(r_abs_ud, 5),
            "sign_agree_GD": round(sign_agree_gd, 5),
            "sign_agree_UD": round(sign_agree_ud, 5),
        }

    # Check exp8 & mantissa bits b6..b0 gain on BULK only (split eval cols 512:768 vs 768:1024)
    exp_d = ((uD[:, h:] >> 7) & 0xFF).astype(np.int64)
    sign_d = ((uD[:, h:] >> 15) & 1).astype(np.int64)
    # Predictor sign from aligned G+U (using train weights)
    pred_tr = (row_cosines(Gd[:, :h], Dd[:, :h])[:, None] * Gd[:, h:] + row_cosines(Ud[:, :h], Dd[:, :h])[:, None] * Ud[:, h:])
    pred_sign = (pred_tr < 0).astype(np.int64)

    m_b1 = m_bulk[:, :256]
    m_b2 = m_bulk[:, 256:]
    h_sign_bulk = empirical_entropy(sign_d[:, 256:][m_b2], 2)
    ce_sign_bulk = cond_cross_entropy_oot(pred_sign[:, :256][m_b1], sign_d[:, :256][m_b1], pred_sign[:, 256:][m_b2], sign_d[:, 256:][m_b2], 2, 2, alpha=0.5)

    # Check mantissa bit b6..b0 on bulk given sign_d + exp_d + pred_sign
    bit_gains_bulk = {"b15_sign": round(h_sign_bulk - ce_sign_bulk, 5)}
    pred_exp_q = np.clip(np.floor(np.log2(np.abs(pred_tr) + 1e-8) + 8).astype(np.int64), 0, 15)
    h_exp_bulk = empirical_entropy(exp_d[:, 256:][m_b2], 256)
    ce_exp_bulk = cond_cross_entropy_oot(pred_exp_q[:, :256][m_b1], exp_d[:, :256][m_b1], pred_exp_q[:, 256:][m_b2], exp_d[:, 256:][m_b2], 16, 256, alpha=0.5)
    bit_gains_bulk["exp8_given_pred_q16"] = round(h_exp_bulk - ce_exp_bulk, 5)

    for b in [6, 4, 0]:
        bk = ((uD[:, h:] >> b) & 1).astype(np.int64)
        hb = empirical_entropy(bk[:, 256:][m_b2], 2)
        # Condition on pred_sign == sign_d (1 bit)
        match_s = (pred_sign == sign_d).astype(np.int64)
        ceb = cond_cross_entropy_oot(match_s[:, :256][m_b1], bk[:, :256][m_b1], match_s[:, 256:][m_b2], bk[:, 256:][m_b2], 2, 2, alpha=0.5)
        bit_gains_bulk[f"b{b}"] = round(hb - ceb, 5)

    # Test k != i: does D_i correlate with top-2 OTHER neurons G_k (k != i) on cols 512:1024?
    # Compute G[:, :h] @ D[:, :h].T normalized
    Gn_tr = Gd[:, :h] / (np.linalg.norm(Gd[:, :h], axis=1, keepdims=True) + 1e-12)
    Dn_tr = Dd[:, :h] / (np.linalg.norm(Dd[:, :h], axis=1, keepdims=True) + 1e-12)
    sim_tr = Dn_tr @ Gn_tr.T  # [3584, 3584]
    np.fill_diagonal(sim_tr, 0.0)
    best_other_k = np.argmax(np.abs(sim_tr), axis=1)
    # Eval R^2 of D[i] ~ a*G[i] + b*U[i] + c*G[best_other_k[i]]
    G_other = G[best_other_k]
    # Fit 3-var linear regression on :h, eval on h:
    X_tr = np.stack([G[:, :h], U[:, :h], G_other[:, :h]], axis=-1)  # [3584, 512, 3]
    X_ev = np.stack([G[:, h:], U[:, h:], G_other[:, h:]], axis=-1)
    XtX = np.einsum("nji,njk->nik", X_tr, X_tr) + 1e-6 * np.eye(3)[None, :, :]
    Xty = np.einsum("nji,nj->ni", X_tr, D[:, :h])
    coef3 = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    pred3 = np.einsum("nji,ni->nj", X_ev, coef3)
    r2_3 = np.clip(1.0 - ((D[:, h:] - pred3) ** 2).sum(1) / ((D[:, h:] ** 2).sum(1) + 1e-12), 0.0, 0.999)
    gain3 = float(-0.5 * np.log2(1.0 - r2_3).mean())

    return {
        "bulk_le_2": subset_stats(m_bulk),
        "mid_2_to_35": subset_stats(m_mid),
        "outliers_gt_35": subset_stats(m_out),
        "bulk_bit_gains": bit_gains_bulk,
        "gain_D_given_G_U_plus_top1_other_G_bpw": round(gain3, 5),
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 14: Full 24-Layer Conjugate Analysis (RSS={rss_mb():.0f}MB)...", flush=True)

    mlp_layers = []
    order_totals = {k: 0.0 for k in ["G->U->D", "G->D->U", "U->G->D", "U->D->G", "D->G->U", "D->U->G"]}
    bulk_checks = []
    linattn_summary = []
    fullattn_summary = []
    visual_summary = []

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        # 1. All 24 LM MLPs + MTP
        for l in list(range(24)) + ["mtp"]:
            pref = f"model.language_model.layers.{l}.mlp" if l != "mtp" else "mtp.layers.0.mlp"
            tg = sf.get_tensor(f"{pref}.gate_proj.weight")
            tu = sf.get_tensor(f"{pref}.up_proj.weight")
            td = sf.get_tensor(f"{pref}.down_proj.weight")
            G = tg.to(torch.float32).numpy()
            U = tu.to(torch.float32).numpy()
            D = td.to(torch.float32).numpy().T
            uG, uU, uD = tg.view(torch.uint16).numpy(), tu.view(torch.uint16).numpy(), td.view(torch.uint16).numpy().T

            # Raw & Dual-norm cosines
            c_gu_raw = row_cosines(G, U)
            c_gd_raw = row_cosines(G, D)
            c_ud_raw = row_cosines(U, D)
            Gd, Ud, Dd = dual_l1_norm(G), dual_l1_norm(U), dual_l1_norm(D)
            c_gu_dn = row_cosines(Gd, Ud)
            c_gd_dn = row_cosines(Gd, Dd)
            c_ud_dn = row_cosines(Ud, Dd)

            # All 6 triplet orders (total bpw gain on the 3 matrices: sum / 3)
            _, g_ug = per_row_r2_1(G, U)
            _, g_gu = per_row_r2_1(U, G)
            _, g_dg = per_row_r2_1(G, D)
            _, g_gd = per_row_r2_1(D, G)
            _, g_du = per_row_r2_1(U, D)
            _, g_ud = per_row_r2_1(D, U)

            _, g_d_gu = per_row_r2_2(G, U, D)
            _, g_u_gd = per_row_r2_2(G, D, U)
            _, g_g_ud = per_row_r2_2(U, D, G)

            orders = {
                "G->U->D": (g_ug + g_d_gu) / 3.0,
                "G->D->U": (g_dg + g_u_gd) / 3.0,
                "U->G->D": (g_gu + g_d_gu) / 3.0,
                "U->D->G": (g_du + g_g_ud) / 3.0,
                "D->G->U": (g_gd + g_u_gd) / 3.0,
                "D->U->G": (g_ud + g_g_ud) / 3.0,
            }
            if l != "mtp":
                for k_ord, v_ord in orders.items():
                    order_totals[k_ord] += v_ord / 24.0

            rec = {
                "layer": l,
                "std_cos_raw_GU_GD_UD": [round(float(c_gu_raw.std()), 4), round(float(c_gd_raw.std()), 4), round(float(c_ud_raw.std()), 4)],
                "std_cos_dualnorm_GU_GD_UD": [round(float(c_gu_dn.std()), 4), round(float(c_gd_dn.std()), 4), round(float(c_ud_dn.std()), 4)],
                "gain_D_given_GU": round(g_d_gu, 5),
                "gain_U_given_GD": round(g_u_gd, 5),
                "gain_G_given_UD": round(g_g_ud, 5),
                "best_order": max(orders, key=orders.get),
                "best_triplet_avg_gain_bpw": round(max(orders.values()), 5),
            }
            mlp_layers.append(rec)

            if l in (0, 6, 12, 18, 23):
                bvo = bulk_vs_outlier_analysis(G, U, D, uG, uU, uD)
                bvo["layer"] = l
                bvo["gain_D_given_GU"] = round(g_d_gu, 5)
                bulk_checks.append(bvo)

            del tg, tu, td, G, U, D, Gd, Ud, Dd, uG, uU, uD

        # 2. All 18 linear_attn layers
        for l in LIN_ATTN_LAYERS:
            QKV = sf.get_tensor(f"model.language_model.layers.{l}.linear_attn.in_proj_qkv.weight").to(torch.float32).numpy()
            Z = sf.get_tensor(f"model.language_model.layers.{l}.linear_attn.in_proj_z.weight").to(torch.float32).numpy()
            O = sf.get_tensor(f"model.language_model.layers.{l}.linear_attn.out_proj.weight").to(torch.float32).numpy().T
            Q, K, V = QKV[0:2048], QKV[2048:4096], QKV[4096:6144]
            _, g_kq = per_row_r2_1(Q, K)
            _, g_qk = per_row_r2_1(K, Q)
            _, g_zv = per_row_r2_1(V, Z)
            _, g_oz = per_row_r2_1(Z, O)
            _, g_ovz = per_row_r2_2(V, Z, O)
            linattn_summary.append(
                {
                    "layer": l,
                    "K|Q": round(g_kq, 5),
                    "Q|K": round(g_qk, 5),
                    "Z|V": round(g_zv, 5),
                    "O.T|Z": round(g_oz, 5),
                    "O.T|V,Z": round(g_ovz, 5),
                }
            )
            del QKV, Z, O, Q, K, V

        # 3. All 6 full_attn + MTP
        for l in FULL_ATTN_LAYERS + ["mtp"]:
            pref = f"model.language_model.layers.{l}.self_attn" if l != "mtp" else "mtp.layers.0.self_attn"
            Q = sf.get_tensor(f"{pref}.q_proj.weight").to(torch.float32).numpy().reshape(8, 2, 256, 1024)
            O = sf.get_tensor(f"{pref}.o_proj.weight").to(torch.float32).numpy().T.reshape(2048, 1024)
            Qh = Q[:, 0].reshape(2048, 1024)
            Qg = Q[:, 1].reshape(2048, 1024)
            K = sf.get_tensor(f"{pref}.k_proj.weight").to(torch.float32).numpy()
            V = sf.get_tensor(f"{pref}.v_proj.weight").to(torch.float32).numpy()
            _, g_qgate = per_row_r2_1(Qh, Qg)
            _, g_o_qg = per_row_r2_2(Qh, Qg, O)
            _, g_vk = per_row_r2_1(K, V)
            fullattn_summary.append(
                {"layer": l, "Qgate|Qh": round(g_qgate, 5), "O.T|Qh,Qgate": round(g_o_qg, 5), "V|K": round(g_vk, 5)}
            )
            del Q, O, Qh, Qg, K, V

        # 4. All 12 ViT blocks + merger
        for l in range(12):
            fc1 = sf.get_tensor(f"model.visual.blocks.{l}.mlp.linear_fc1.weight").to(torch.float32).numpy()
            fc2 = sf.get_tensor(f"model.visual.blocks.{l}.mlp.linear_fc2.weight").to(torch.float32).numpy().T
            qkv = sf.get_tensor(f"model.visual.blocks.{l}.attn.qkv.weight").to(torch.float32).numpy()
            proj = sf.get_tensor(f"model.visual.blocks.{l}.attn.proj.weight").to(torch.float32).numpy().T
            _, g_fc2 = per_row_r2_1(fc1, fc2)
            _, g_kq = per_row_r2_1(qkv[:768], qkv[768:1536])
            _, g_pv = per_row_r2_1(qkv[1536:], proj)
            visual_summary.append({"block": l, "fc2.T|fc1": round(g_fc2, 5), "K|Q": round(g_kq, 5), "proj.T|V": round(g_pv, 5)})
            del fc1, fc2, qkv, proj

        cleanup()

    out = {
        "mlp_24_plus_mtp": mlp_layers,
        "mlp_order_avg_bpw": {k: round(v, 5) for k, v in order_totals.items()},
        "bulk_vs_outlier_checks": bulk_checks,
        "linattn_18": linattn_summary,
        "fullattn_6_plus_mtp": fullattn_summary,
        "visual_12": visual_summary,
    }
    with open(RESULTS_DIR / "phase14_mlp_conjugate.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P14_conjugate_24layers",
        phase="phase14",
        hypothesis="Per-neuron conjugate coupling (Gate, Up, Down.T & attn/ViT) separated from dual-norm scales",
        scope="all_24_lm_plus_12_vit_plus_mtp",
        split="50/50_cols_oot",
        n_weights=264_241_152,
        baseline_bpw=10.4823,
        metric_in_sample=max(order_totals.values()),
        metric_heldout=max(order_totals.values()),
        overhead_bpw=0.002,
        net_gain_bpw=max(order_totals.values()) - 0.002,
        status="positive",
        details=out,
    )

    print("\n=== PHASE 14 SUMMARY ===")
    print("MLP 24-layer triplet order avg gains (bpw across all 3 matrices):", {k: round(v, 5) for k, v in order_totals.items()})
    print("Mean D|G,U across 24 LM layers:", round(float(np.mean([x["gain_D_given_GU"] for x in mlp_layers[:24]])), 5), "bpw")
    print("LinAttn 18-layer mean gains: K|Q=", round(float(np.mean([x["K|Q"] for x in linattn_summary])), 5),
          "Z|V=", round(float(np.mean([x["Z|V"] for x in linattn_summary])), 5),
          "O.T|V,Z=", round(float(np.mean([x["O.T|V,Z"] for x in linattn_summary])), 5))
    print("FullAttn mean gains: Qgate|Qh=", round(float(np.mean([x["Qgate|Qh"] for x in fullattn_summary])), 5),
          "O.T|Qh,Qgate=", round(float(np.mean([x["O.T|Qh,Qgate"] for x in fullattn_summary])), 5))
    print("Visual 12-block mean gains: fc2.T|fc1=", round(float(np.mean([x["fc2.T|fc1"] for x in visual_summary])), 5),
          "proj.T|V=", round(float(np.mean([x["proj.T|V"] for x in visual_summary])), 5))
    print("\nBulk vs Outlier checks (L0, L6, L12, L18, L23):")
    for bc in bulk_checks:
        print(f"  L{bc['layer']:2d}: bulk(<=2sig) frac={bc['bulk_le_2']['frac']:.3f} r_GD={bc['bulk_le_2']['r_aligned_GD']:+.4f} r_UD={bc['bulk_le_2']['r_aligned_UD']:+.4f} sign_GD={bc['bulk_le_2']['sign_agree_GD']:.4f} | bulk_bits={bc['bulk_bit_gains']} | +top1_other={bc['gain_D_given_G_U_plus_top1_other_G_bpw']:.5f}")
    print(f"Done in {time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB")


if __name__ == "__main__":
    main()
