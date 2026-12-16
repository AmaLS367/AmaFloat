"""Step 2 (Phase 15): Conditional probability distribution modeling P(w_B | A) via exact 65536-bin BF16 CDF."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from scipy.special import ndtr, stdtr

from common import MODEL_PATH, RESULTS_DIR, bf16_u16_to_float, cleanup, ensure_dirs, log_experiment


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def build_bf16_edges() -> Tuple[np.ndarray, np.ndarray]:
    u = np.arange(65536, dtype=np.uint16)
    exp8 = (u >> 7) & 0xFF
    fin = exp8 < 255
    f = np.zeros(65536, dtype=np.float64)
    f[fin] = bf16_u16_to_float(u[fin]).astype(np.float64)
    fin_idx = np.where(fin)[0]
    order = np.argsort(f[fin_idx], kind="mergesort")
    s_idx = fin_idx[order]
    s_vals = f[s_idx]
    a = np.zeros(65536, dtype=np.float64)
    b = np.zeros(65536, dtype=np.float64)
    mids = 0.5 * (s_vals[:-1] + s_vals[1:])
    a[s_idx[1:]] = mids
    a[s_idx[0]] = s_vals[0] - (mids[0] - s_vals[0])
    b[s_idx[:-1]] = mids
    b[s_idx[-1]] = s_vals[-1] + (s_vals[-1] - mids[-1])
    lz, rz = a[0x8000], b[0x0000]
    a[0x8000], b[0x8000] = lz, 0.0
    a[0x0000], b[0x0000] = 0.0, rz
    return a, b


A_EDGE, B_EDGE = build_bf16_edges()


def exact_cdf_bpw(u_true: np.ndarray, mu: np.ndarray | float, sigma: np.ndarray | float, lut_x: np.ndarray | None = None, lut_y: np.ndarray | None = None, df: float = 6.0, eps: float = 1e-7) -> float:
    ut = np.asarray(u_true, dtype=np.int64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel() if np.ndim(mu) > 0 else float(mu)
    s = np.maximum(np.asarray(sigma, dtype=np.float64).ravel() if np.ndim(sigma) > 0 else float(sigma), 1e-12)
    za = (A_EDGE[ut] - m) / s
    zb = (B_EDGE[ut] - m) / s
    if lut_x is not None and lut_y is not None:
        pa = np.interp(za, lut_x, lut_y, left=0.0, right=1.0)
        pb = np.interp(zb, lut_x, lut_y, left=0.0, right=1.0)
        p = pb - pa
    elif df >= 100.0:
        p = ndtr(zb) - ndtr(za)
    else:
        p = stdtr(df, zb) - stdtr(df, za)
    p = (1.0 - eps) * np.maximum(p, 0.0) + eps / 65536.0
    return float(-np.log2(p).mean())


def build_empirical_lut(z_train: np.ndarray, n_pts: int = 4096, z_max: float = 12.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build monotonic 4096-point empirical CDF LUT on standardized residuals z = (w - mu)/sigma."""
    lx = np.linspace(-z_max, z_max, n_pts, dtype=np.float64)
    zs = np.sort(z_train.ravel())
    idx = np.searchsorted(zs, lx, side="right")
    ly = idx.astype(np.float64) / zs.size
    # Ensure strict monotonicity & tail bounds
    ly = np.clip(ly, 1e-6, 1.0 - 1e-6)
    ly[0] = 0.0
    ly[-1] = 1.0
    return lx, ly


def dual_l1_sigma(mat: np.ndarray) -> np.ndarray:
    aw = np.maximum(np.abs(mat), 1e-12)
    sr = aw.mean(axis=1, keepdims=True)
    sc = aw.mean(axis=0, keepdims=True)
    return (sr * sc) / aw.mean()


def evaluate_joint_models_on_target(
    A_list: List[np.ndarray],
    T: np.ndarray,
    uT: np.ndarray,
    name: str,
) -> Dict[str, Any]:
    """
    Compare Models 1, 2, 3, and Empirical CDF vs Student-t on held-out cols h:
      Fit per-row linear coeffs & heteroscedastic gamma on cols :h, evaluate on cols h:.
    """
    rows, cols = T.shape
    h = cols // 2
    n_src = len(A_list)

    # Model 1: mu = 0, dual-axis L1 sigma
    sig_m1 = dual_l1_sigma(T) * math.sqrt(math.pi / 2.0)  # L1 -> std calibration
    z1_tr = (T[:, :h] / sig_m1[:, :h]).ravel()
    lx1, ly1 = build_empirical_lut(z1_tr)
    m1_t_bpw = exact_cdf_bpw(uT[:, h:], 0.0, sig_m1[:, h:] * math.sqrt(4.0 / 6.0), df=6.0)
    m1_emp_bpw = exact_cdf_bpw(uT[:, h:], 0.0, sig_m1[:, h:], lut_x=lx1, lut_y=ly1)

    # Model 2: per-row linear mean mu_i = sum_k c_{i,k} * A_k[i] (fit on :h) + dual-axis residual sigma
    if n_src == 1:
        A1 = A_list[0]
        ca = (A1[:, :h] * T[:, :h]).sum(1) / ((A1[:, :h] ** 2).sum(1) + 1e-12)
        mu_pred = ca[:, None] * A1
        coef_ov_bpw = (rows * 16.0) / (rows * cols)
    else:
        A1, A2 = A_list[0], A_list[1]
        a1, b1, t1 = A1[:, :h], A2[:, :h], T[:, :h]
        saa = (a1 * a1).sum(1) + 1e-8
        sbb = (b1 * b1).sum(1) + 1e-8
        sab = (a1 * b1).sum(1)
        sat = (a1 * t1).sum(1)
        sbt = (b1 * t1).sum(1)
        det = saa * sbb - sab * sab + 1e-12
        ca = (sbb * sat - sab * sbt) / det
        cb = (saa * sbt - sab * sat) / det
        mu_pred = ca[:, None] * A1 + cb[:, None] * A2
        coef_ov_bpw = (2 * rows * 16.0) / (rows * cols)

    res = T - mu_pred
    sig_m2 = dual_l1_sigma(res) * math.sqrt(math.pi / 2.0)
    z2_tr = (res[:, :h] / sig_m2[:, :h]).ravel()
    lx2, ly2 = build_empirical_lut(z2_tr)
    m2_t_bpw = exact_cdf_bpw(uT[:, h:], mu_pred[:, h:], sig_m2[:, h:] * math.sqrt(4.0 / 6.0), df=6.0)
    m2_emp_bpw = exact_cdf_bpw(uT[:, h:], mu_pred[:, h:], sig_m2[:, h:], lut_x=lx2, lut_y=ly2)

    # Model 3: heteroscedastic conditional scale multiplier sqrt(g0 + sum_k g_k * A_norm_k^2)
    # Fit ridge regression predicting (res/sig_m2)^2 on :h from [1, A_norm^2]
    feats_tr = [np.ones(rows * h, dtype=np.float64)]
    feats_ev = [np.ones(rows * (cols - h), dtype=np.float64)]
    for Ak in A_list:
        Ak_n = Ak / (np.abs(Ak).mean(axis=1, keepdims=True) + 1e-12)
        feats_tr.append((Ak_n[:, :h] ** 2).ravel())
        feats_ev.append((Ak_n[:, h:] ** 2).ravel())
    X_tr = np.stack(feats_tr, axis=1)
    X_ev = np.stack(feats_ev, axis=1)
    y_var_tr = np.clip((res[:, :h].ravel() / sig_m2[:, :h].ravel()) ** 2, 0.0, 25.0)
    gamma, _, _, _ = np.linalg.lstsq(X_tr, y_var_tr, rcond=None)
    mult_tr = np.sqrt(np.clip(X_tr @ gamma, 0.25, 16.0)).reshape(rows, h)
    mult_ev = np.sqrt(np.clip(X_ev @ gamma, 0.25, 16.0)).reshape(rows, cols - h)
    sig_m3_tr = sig_m2[:, :h] * mult_tr
    sig_m3_ev = sig_m2[:, h:] * mult_ev
    z3_tr = (res[:, :h] / sig_m3_tr).ravel()
    lx3, ly3 = build_empirical_lut(z3_tr)
    m3_emp_bpw = exact_cdf_bpw(uT[:, h:], mu_pred[:, h:], sig_m3_ev, lut_x=lx3, lut_y=ly3)

    return {
        "target": name,
        "m1_scale_only_student_t": round(m1_t_bpw, 5),
        "m1_scale_only_emp_cdf": round(m1_emp_bpw, 5),
        "m2_linmean_student_t": round(m2_t_bpw, 5),
        "m2_linmean_emp_cdf": round(m2_emp_bpw, 5),
        "m3_het_emp_cdf": round(m3_emp_bpw, 5),
        "coef_overhead_bpw": round(coef_ov_bpw, 5),
        "net_gain_m2_vs_m1_emp": round(m1_emp_bpw - m2_emp_bpw - coef_ov_bpw, 5),
        "net_gain_m3_vs_m2_emp": round(m2_emp_bpw - m3_emp_bpw, 5),
        "net_gain_m3_vs_m1_emp": round(m1_emp_bpw - m3_emp_bpw - coef_ov_bpw, 5),
    }


def gpu_neural_density_test() -> Dict[str, Any]:
    """
    Train GPU MLP on L22 (cols :512) predicting (delta_mu, log_sigma_mult) on top of linear mean + dual scale,
    minimizing exact Gaussian-bin NLL, and evaluate on L22 held-out cols 512:1024 AND transfer to L23!
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        def load_mlp(l: int):
            G = sf.get_tensor(f"model.language_model.layers.{l}.mlp.gate_proj.weight").to(torch.float32).numpy()
            U = sf.get_tensor(f"model.language_model.layers.{l}.mlp.up_proj.weight").to(torch.float32).numpy()
            tD = sf.get_tensor(f"model.language_model.layers.{l}.mlp.down_proj.weight")
            D = tD.to(torch.float32).numpy().T
            uD = tD.view(torch.uint16).numpy().T.copy()
            return G, U, D, uD

        G22, U22, D22, uD22 = load_mlp(22)
        G23, U23, D23, uD23 = load_mlp(23)

    def prep(G, U, D):
        h = 512
        a1, b1, t1 = G[:, :h], U[:, :h], D[:, :h]
        det = (a1 * a1).sum(1) * (b1 * b1).sum(1) - (a1 * b1).sum(1) ** 2 + 1e-12
        ca = ((b1 * b1).sum(1) * (a1 * t1).sum(1) - (a1 * b1).sum(1) * (b1 * t1).sum(1)) / det
        cb = ((a1 * a1).sum(1) * (b1 * t1).sum(1) - (a1 * b1).sum(1) * (a1 * t1).sum(1)) / det
        mu = ca[:, None] * G + cb[:, None] * U
        res = D - mu
        sig = dual_l1_sigma(res) * math.sqrt(math.pi / 2.0)
        Gn = G / (np.abs(G).mean(1, keepdims=True) + 1e-12)
        Un = U / (np.abs(U).mean(1, keepdims=True) + 1e-12)
        X = np.stack([Gn, Un, np.abs(Gn), np.abs(Un), np.repeat(ca[:, None], 1024, 1), np.repeat(cb[:, None], 1024, 1)], axis=-1)
        return X, mu, sig, res

    X22, mu22, sig22, res22 = prep(G22, U22, D22)
    X23, mu23, sig23, res23 = prep(G23, U23, D23)

    X_tr = torch.from_numpy(X22[:, :512].reshape(-1, 6).astype(np.float32)).to(device)
    y_tr = torch.from_numpy((res22[:, :512] / sig22[:, :512]).ravel().astype(np.float32)).to(device)

    net = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 32768
    for _ in range(5):
        p = torch.randperm(X_tr.shape[0], device=device)
        for i in range(0, X_tr.shape[0], bs):
            b = p[i : i + bs]
            out = net(X_tr[b])
            dmu = out[:, 0]
            log_s = out[:, 1].clamp(-2.0, 2.0)
            s = torch.exp(log_s)
            # Student-t-like / Gaussian NLL on standardized residual
            loss = (0.5 * ((y_tr[b] - dmu) / s) ** 2 + log_s).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def eval_layer(X, mu, sig, res, uD):
        X_ev = torch.from_numpy(X[:, 512:].reshape(-1, 6).astype(np.float32)).to(device)
        with torch.no_grad():
            o = net(X_ev).cpu().numpy()
        dmu = o[:, 0].reshape(3584, 512)
        s_mult = np.exp(np.clip(o[:, 1], -2.0, 2.0)).reshape(3584, 512)
        mu_nn = mu[:, 512:] + dmu * sig[:, 512:]
        sig_nn = sig[:, 512:] * s_mult
        # Build empirical LUT on L22 train standardized residuals
        z_tr = (res22[:, :512] / sig22[:, :512]).ravel()
        lx, ly = build_empirical_lut(z_tr)
        bpw_lin = exact_cdf_bpw(uD[:, 512:], mu[:, 512:], sig[:, 512:], lut_x=lx, lut_y=ly)
        bpw_nn = exact_cdf_bpw(uD[:, 512:], mu_nn, sig_nn, lut_x=lx, lut_y=ly)
        return round(bpw_lin, 5), round(bpw_nn, 5), round(bpw_lin - bpw_nn, 5)

    r22 = eval_layer(X22, mu22, sig22, res22, uD22)
    r23 = eval_layer(X23, mu23, sig23, res23, uD23)
    del X_tr, y_tr, net, G22, U22, D22, uD22, G23, U23, D23, uD23
    cleanup()
    return {
        "L22_same_layer_oot": {"lin_emp": r22[0], "nn_emp": r22[1], "nn_extra_gain": r22[2]},
        "L23_transfer_oot": {"lin_emp": r23[0], "nn_emp": r23[1], "nn_extra_gain": r23[2]},
    }


def embed_tokens_vq_emp_cdf_test() -> Dict[str, Any]:
    """Check if VQ (K=64, 256) + Empirical-CDF + per-column scale beats 10.3967 bpw on held-out embed_tokens rows."""
    key = "model.language_model.embed_tokens.weight"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(42)
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(key)
        nr, nc = sl.get_shape()
        idx = rng.permutation(nr)
        tr_idx = np.sort(idx[:32768])
        ev_idx = np.sort(idx[32768:49152])
        f_tr = sl[tr_idx.tolist(), :].to(device=device, dtype=torch.float32)
        t_ev = sl[ev_idx.tolist(), :]
        u_ev = t_ev.view(torch.uint16).numpy().copy()
        f_ev_np = t_ev.to(torch.float32).numpy()
        f_ev = torch.from_numpy(f_ev_np).to(device)
        del t_ev

    # Per-column L1 scale on train
    col_l1 = (f_tr.abs().mean(dim=0).cpu().numpy() * math.sqrt(math.pi / 2.0))[None, :]
    z_base = (f_tr.cpu().numpy() / col_l1).ravel()
    lx_b, ly_b = build_empirical_lut(z_base)
    bpw_col_only = exact_cdf_bpw(u_ev, 0.0, np.broadcast_to(col_l1, u_ev.shape), lut_x=lx_b, lut_y=ly_b)

    res_vq = {}
    for K in [64, 256]:
        cents = f_tr[:K].clone()
        for _ in range(12):
            cn = (cents * cents).sum(1, keepdim=True).T
            a = torch.cat([torch.argmin((f_tr[o:o+4096]**2).sum(1,keepdim=True)+cn-2*(f_tr[o:o+4096]@cents.T), 1) for o in range(0, f_tr.shape[0], 4096)])
            nc_ = torch.zeros_like(cents)
            cnt = torch.bincount(a, minlength=K).clamp(min=1).unsqueeze(1).float()
            nc_.index_add_(0, a, f_tr)
            cents = nc_ / cnt
        cn = (cents * cents).sum(1, keepdim=True).T
        a_tr = torch.cat([torch.argmin((f_tr[o:o+4096]**2).sum(1,keepdim=True)+cn-2*(f_tr[o:o+4096]@cents.T), 1) for o in range(0, f_tr.shape[0], 4096)])
        a_ev = torch.cat([torch.argmin((f_ev[o:o+4096]**2).sum(1,keepdim=True)+cn-2*(f_ev[o:o+4096]@cents.T), 1) for o in range(0, f_ev.shape[0], 4096)])
        pred_tr = cents[a_tr].cpu().numpy()
        pred_ev = cents[a_ev].cpu().numpy()
        res_tr = f_tr.cpu().numpy() - pred_tr
        res_ev = f_ev_np - pred_ev
        col_sig_res = (np.abs(res_tr).mean(axis=0, keepdims=True) * math.sqrt(math.pi / 2.0))
        lx_v, ly_v = build_empirical_lut((res_tr / col_sig_res).ravel())
        bpw_vq = exact_cdf_bpw(u_ev, pred_ev, np.broadcast_to(col_sig_res, u_ev.shape), lut_x=lx_v, lut_y=ly_v)
        ov = math.log2(K) / nc + (K * nc * 16.0) / (nr * nc)
        res_vq[f"K{K}"] = {
            "vq_emp_cdf": round(bpw_vq, 5),
            "overhead": round(ov, 5),
            "total": round(bpw_vq + ov, 5),
            "gain_vs_col_only": round(bpw_col_only - (bpw_vq + ov), 5),
        }

    del f_tr, f_ev, cents
    cleanup()
    return {"col_only_emp_cdf": round(bpw_col_only, 5), **res_vq}


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 15: Conditional Distribution Modeling (RSS={rss_mb():.0f}MB)...", flush=True)

    joint_models = []
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for l in [0, 6, 12, 23]:
            G = sf.get_tensor(f"model.language_model.layers.{l}.mlp.gate_proj.weight").to(torch.float32).numpy()
            U = sf.get_tensor(f"model.language_model.layers.{l}.mlp.up_proj.weight").to(torch.float32).numpy()
            tD = sf.get_tensor(f"model.language_model.layers.{l}.mlp.down_proj.weight")
            D, uD = tD.to(torch.float32).numpy().T, tD.view(torch.uint16).numpy().T.copy()
            joint_models.append(evaluate_joint_models_on_target([G, U], D, uD, f"L{l}.down_proj|G,U"))
            del G, U, tD, D, uD

        # LinAttn L12: K|Q and O.T|V,Z
        tQKV = sf.get_tensor("model.language_model.layers.12.linear_attn.in_proj_qkv.weight")
        QKV = tQKV.to(torch.float32).numpy()
        uQKV = tQKV.view(torch.uint16).numpy().copy()
        tZ = sf.get_tensor("model.language_model.layers.12.linear_attn.in_proj_z.weight")
        Z, uZ = tZ.to(torch.float32).numpy(), tZ.view(torch.uint16).numpy().copy()
        tO = sf.get_tensor("model.language_model.layers.12.linear_attn.out_proj.weight")
        O, uO = tO.to(torch.float32).numpy().T, tO.view(torch.uint16).numpy().T.copy()
        joint_models.append(evaluate_joint_models_on_target([QKV[0:2048]], QKV[2048:4096], uQKV[2048:4096], "L12.lin.K|Q"))
        joint_models.append(evaluate_joint_models_on_target([QKV[4096:6144], Z], O, uO, "L12.lin.O.T|V,Z"))
        del tQKV, QKV, uQKV, tZ, Z, uZ, tO, O, uO

        # Visual block 6: fc2.T|fc1 and proj.T|V
        fc1 = sf.get_tensor("model.visual.blocks.6.mlp.linear_fc1.weight").to(torch.float32).numpy()
        tfc2 = sf.get_tensor("model.visual.blocks.6.mlp.linear_fc2.weight")
        fc2, ufc2 = tfc2.to(torch.float32).numpy().T, tfc2.view(torch.uint16).numpy().T.copy()
        joint_models.append(evaluate_joint_models_on_target([fc1], fc2, ufc2, "vis6.fc2.T|fc1"))
        qkv = sf.get_tensor("model.visual.blocks.6.attn.qkv.weight").to(torch.float32).numpy()
        tproj = sf.get_tensor("model.visual.blocks.6.attn.proj.weight")
        proj, uproj = tproj.to(torch.float32).numpy().T, tproj.view(torch.uint16).numpy().T.copy()
        joint_models.append(evaluate_joint_models_on_target([qkv[1536:]], proj, uproj, "vis6.proj.T|V"))
        del fc1, tfc2, fc2, ufc2, qkv, tproj, proj, uproj
        cleanup()

    print(f"1. Joint models done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)
    gpu_res = gpu_neural_density_test()
    print(f"2. GPU neural density done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)
    emb_res = embed_tokens_vq_emp_cdf_test()
    print(f"3. embed_tokens VQ+CDF done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    out = {"joint_models": joint_models, "gpu_neural_density": gpu_res, "embed_tokens_vq_cdf": emb_res}
    with open(RESULTS_DIR / "phase15_conditional_dist.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    for jm in joint_models:
        log_experiment(
            exp_id=f"P15_conddist_{jm['target']}",
            phase="phase15",
            hypothesis="Conditional distribution P(w_B | A) with per-neuron linear mean + heteroscedastic scale + emp CDF",
            scope=jm["target"],
            split="50/50_cols_oot",
            n_weights=1,
            baseline_bpw=jm["m1_scale_only_emp_cdf"],
            metric_in_sample=jm["m2_linmean_emp_cdf"],
            metric_heldout=jm["m3_het_emp_cdf"],
            overhead_bpw=jm["coef_overhead_bpw"],
            net_gain_bpw=jm["net_gain_m3_vs_m1_emp"],
            status="positive" if jm["net_gain_m3_vs_m1_emp"] > 0.05 else "marginal",
            details=jm,
        )

    print("\n=== PHASE 15 SUMMARY ===")
    for jm in joint_models:
        print(
            f"  {jm['target']:18s} | M1(emp)={jm['m1_scale_only_emp_cdf']:.4f} | M2(lin)={jm['m2_linmean_emp_cdf']:.4f} | "
            f"M3(het)={jm['m3_het_emp_cdf']:.4f} | net_gain={jm['net_gain_m3_vs_m1_emp']:+.4f} bpw"
        )
    print("GPU neural density:", gpu_res)
    print("embed_tokens VQ+CDF:", emb_res)


if __name__ == "__main__":
    main()
