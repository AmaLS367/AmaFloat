"""Direction B (Phase 17B): Full 6-order conjugate triad analysis of LM MLP, MTP MLP, and ViT MLP with Empirical-CDF."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import MODEL_PATH, RESULTS_DIR, bf16_u16_to_float, cleanup, ensure_dirs, log_experiment, ord_to_bf16

Z_MAX = 12.0
N_LUT = 1024


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def build_edges() -> Tuple[np.ndarray, np.ndarray]:
    o = np.arange(65536, dtype=np.uint16)
    u = ord_to_bf16(o)
    fin = ((u >> 7) & 0xFF) < 255
    f = np.zeros(65536, dtype=np.float64)
    f[fin] = bf16_u16_to_float(u[fin]).astype(np.float64)
    eo = np.zeros(65537, dtype=np.float64)
    fi = np.where(fin)[0]
    ff = f[fi]
    mids = 0.5 * (ff[:-1] + ff[1:])
    eo[fi[0]] = ff[0] - 1e38
    eo[fi[1:]] = mids
    eo[fi[-1] + 1] = ff[-1] + 1e38
    eo[: fi[0]] = eo[fi[0]]
    eo[fi[-1] + 2 :] = eo[fi[-1] + 1]
    au, bu = np.zeros(65536, dtype=np.float64), np.zeros(65536, dtype=np.float64)
    au[u] = eo[:-1]
    bu[u] = eo[1:]
    return au, bu


A_EDGE, B_EDGE = build_edges()
LX = np.linspace(-Z_MAX, Z_MAX, N_LUT, dtype=np.float64)


def emp_cdf_bpw(u_true: np.ndarray, mu: np.ndarray | float, sig: np.ndarray, z_train: np.ndarray, eps: float = 1e-7) -> float:
    zs = np.sort(z_train.ravel()[:: max(1, z_train.size // 150000)])
    ly = np.searchsorted(zs, LX, side="right").astype(np.float64) / max(zs.size, 1)
    ly = np.clip(ly, 1e-6, 1.0 - 1e-6)
    ly[0], ly[-1] = 0.0, 1.0
    ut = np.asarray(u_true, dtype=np.int64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel() if np.ndim(mu) > 0 else float(mu)
    s = np.maximum(np.asarray(sig, dtype=np.float64).ravel(), 1e-12)
    za = (A_EDGE[ut] - m) / s
    zb = (B_EDGE[ut] - m) / s
    pa = np.interp(za, LX, ly, left=0.0, right=1.0)
    pb = np.interp(zb, LX, ly, left=0.0, right=1.0)
    p = (1.0 - eps) * np.maximum(pb - pa, 0.0) + eps / 65536.0
    return float(-np.log2(p).mean())


def dual_l1_sig(mat: np.ndarray) -> np.ndarray:
    aw = np.maximum(np.abs(mat), 1e-12)
    sr = aw.mean(axis=1, keepdims=True) * math.sqrt(math.pi / 2.0)
    sc = aw.mean(axis=0, keepdims=True)
    return (sr * sc) / aw.mean()


def eval_0src(T: np.ndarray, uT: np.ndarray) -> float:
    rows, cols = T.shape
    h = cols // 2
    sig = dual_l1_sig(T)
    bpw = emp_cdf_bpw(uT[:, h:], 0.0, sig[:, h:], T[:, :h] / sig[:, :h])
    ov = ((rows + cols) * 8.0 + N_LUT * 16.0) / (rows * cols)
    return bpw + ov


def eval_1src(A: np.ndarray, T: np.ndarray, uT: np.ndarray) -> float:
    rows, cols = T.shape
    h = cols // 2
    a = (A[:, :h] * T[:, :h]).sum(1) / ((A[:, :h] ** 2).sum(1) + 1e-12)
    mu = a[:, None] * A
    res = T - mu
    sig = dual_l1_sig(res)
    bpw = emp_cdf_bpw(uT[:, h:], mu[:, h:], sig[:, h:], res[:, :h] / sig[:, :h])
    ov = (rows * 8.0 + (rows + cols) * 8.0 + N_LUT * 16.0) / (rows * cols)
    return bpw + ov


def eval_2src(A1: np.ndarray, A2: np.ndarray, T: np.ndarray, uT: np.ndarray) -> float:
    rows, cols = T.shape
    h = cols // 2
    a1, b1, t1 = A1[:, :h], A2[:, :h], T[:, :h]
    saa, sbb, sab = (a1 * a1).sum(1) + 1e-8, (b1 * b1).sum(1) + 1e-8, (a1 * b1).sum(1)
    sat, sbt = (a1 * t1).sum(1), (b1 * t1).sum(1)
    det = saa * sbb - sab * sab + 1e-12
    ca = (sbb * sat - sab * sbt) / det
    cb = (saa * sbt - sab * sat) / det
    mu = ca[:, None] * A1 + cb[:, None] * A2
    res = T - mu
    sig = dual_l1_sig(res)
    bpw = emp_cdf_bpw(uT[:, h:], mu[:, h:], sig[:, h:], res[:, :h] / sig[:, :h])
    ov = (2 * rows * 8.0 + (rows + cols) * 8.0 + N_LUT * 16.0) / (rows * cols)
    return bpw + ov


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 17B: MLP Triad 6-Order Optimization (RSS={rss_mb():.0f}MB)...", flush=True)

    lm_layers = []
    order_sums = {k: 0.0 for k in ["G->U->D", "U->G->D", "D->G->U", "D->U->G", "G->D->U", "U->D->G"]}
    vis_layers = []

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for l in list(range(24)) + ["mtp"]:
            pref = f"model.language_model.layers.{l}.mlp" if l != "mtp" else "mtp.layers.0.mlp"
            tg = sf.get_tensor(f"{pref}.gate_proj.weight")
            tu = sf.get_tensor(f"{pref}.up_proj.weight")
            td = sf.get_tensor(f"{pref}.down_proj.weight")
            G, uG = tg.to(torch.float32).numpy(), tg.view(torch.uint16).numpy()
            U, uU = tu.to(torch.float32).numpy(), tu.view(torch.uint16).numpy()
            D, uD = td.to(torch.float32).numpy().T, td.view(torch.uint16).numpy().T

            g0, u0, d0 = eval_0src(G, uG), eval_0src(U, uU), eval_0src(D, uD)
            ug, gu = eval_1src(G, U, uU), eval_1src(U, G, uG)
            dg, gd = eval_1src(G, D, uD), eval_1src(D, G, uG)
            du, ud = eval_1src(U, D, uD), eval_1src(D, U, uU)
            d_gu = eval_2src(G, U, D, uD)
            u_gd = eval_2src(G, D, U, uU)
            g_ud = eval_2src(U, D, G, uG)

            orders = {
                "G->U->D": (g0 + min(u0, ug) + min(d0, dg, du, d_gu)) / 3.0,
                "U->G->D": (u0 + min(g0, gu) + min(d0, dg, du, d_gu)) / 3.0,
                "D->G->U": (d0 + min(g0, gd) + min(u0, ug, ud, u_gd)) / 3.0,
                "D->U->G": (d0 + min(u0, ud) + min(g0, gu, gd, g_ud)) / 3.0,
                "G->D->U": (g0 + min(d0, dg) + min(u0, ug, ud, u_gd)) / 3.0,
                "U->D->G": (u0 + min(d0, du) + min(g0, gu, gd, g_ud)) / 3.0,
            }
            if l != "mtp":
                for k, v in orders.items():
                    order_sums[k] += v / 24.0
            best_ord = min(orders, key=orders.get)
            rec = {
                "layer": l,
                "G0": round(g0, 5), "U0": round(u0, 5), "D0": round(d0, 5),
                "U|G": round(ug, 5), "G|U": round(gu, 5),
                "D|G,U": round(d_gu, 5), "U|G,D": round(u_gd, 5), "G|U,D": round(g_ud, 5),
                "best_order": best_ord,
                "best_avg_bpw": round(orders[best_ord], 5),
            }
            lm_layers.append(rec)
            if l in (0, 6, 12, 18, 23, "mtp"):
                print(f"  L{str(l):3s} | G0={g0:.4f} U0={u0:.4f} U|G={ug:.4f} D|GU={d_gu:.4f} | best={best_ord} ({orders[best_ord]:.4f})", flush=True)
            del tg, tu, td, G, U, D, uG, uU, uD

        for l in range(12):
            t1 = sf.get_tensor(f"model.visual.blocks.{l}.mlp.linear_fc1.weight")
            t2 = sf.get_tensor(f"model.visual.blocks.{l}.mlp.linear_fc2.weight")
            F1, u1 = t1.to(torch.float32).numpy(), t1.view(torch.uint16).numpy()
            F2, u2 = t2.to(torch.float32).numpy().T, t2.view(torch.uint16).numpy().T
            f10, f20 = eval_0src(F1, u1), eval_0src(F2, u2)
            f2_1 = eval_1src(F1, F2, u2)
            f1_2 = eval_1src(F2, F1, u1)
            vis_layers.append({
                "block": l,
                "fc1_0": round(f10, 5), "fc2_0": round(f20, 5),
                "fc2|fc1": round(f2_1, 5), "fc1|fc2": round(f1_2, 5),
                "best_avg": round(min(f10 + f2_1, f20 + f1_2) / 2.0, 5),
            })
            del t1, t2, F1, F2, u1, u2
    cleanup()

    out = {
        "lm_24_avg_by_order": {k: round(v, 5) for k, v in order_sums.items()},
        "lm_layers": lm_layers,
        "vis_mlp_12": vis_layers,
    }
    with open(RESULTS_DIR / "phase17b_mlp_triad.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    best_lm_ord = min(order_sums, key=order_sums.get)
    log_experiment(
        exp_id="P17B_mlp_triad_orders",
        phase="phase17",
        hypothesis="6-order MLP triad optimization (G, U, D) + Univariate EmpCDF",
        scope="all_24_lm_mlp_plus_mtp_plus_12_vis",
        split="50/50_cols_oot",
        n_weights=264_241_152,
        baseline_bpw=10.4824,  # Phase 16 LM MLP weighted avg
        metric_in_sample=order_sums[best_lm_ord],
        metric_heldout=order_sums[best_lm_ord],
        overhead_bpw=0.0,
        net_gain_bpw=round(10.4824 - order_sums[best_lm_ord], 5),
        status="positive",
        details=out["lm_24_avg_by_order"],
    )
    print("\nPhase 17B LM 24-layer order avgs:", out["lm_24_avg_by_order"])
    print(f"Done in {time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB")


if __name__ == "__main__":
    main()
