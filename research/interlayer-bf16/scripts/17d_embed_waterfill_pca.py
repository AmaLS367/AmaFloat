"""Direction A (Phase 17D): Water-Filling Quantized Low-Rank PCA and Hybrid VQ+PCA on embed_tokens."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import (
    MODEL_PATH,
    RESULTS_DIR,
    bf16_u16_to_float,
    cleanup,
    empirical_entropy,
    ensure_dirs,
    log_experiment,
    ord_to_bf16,
)

Z_MAX = 12.0
N_LUT = 1024


def build_bf16_edges() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    o = np.arange(65536, dtype=np.uint16)
    u = ord_to_bf16(o)
    fin = ((u >> 7) & 0xFF) < 255
    f = np.zeros(65536, dtype=np.float64)
    f[fin] = bf16_u16_to_float(u[fin]).astype(np.float64)
    edges_ord = np.zeros(65537, dtype=np.float64)
    fi = np.where(fin)[0]
    ff = f[fi]
    mids = 0.5 * (ff[:-1] + ff[1:])
    edges_ord[fi[0]] = ff[0] - 1e38
    edges_ord[fi[1:]] = mids
    edges_ord[fi[-1] + 1] = ff[-1] + 1e38
    edges_ord[: fi[0]] = edges_ord[fi[0]]
    edges_ord[fi[-1] + 2 :] = edges_ord[fi[-1] + 1]
    a_u = np.zeros(65536, dtype=np.float64)
    b_u = np.zeros(65536, dtype=np.float64)
    a_u[u] = edges_ord[:-1]
    b_u[u] = edges_ord[1:]
    return np.ascontiguousarray(edges_ord), a_u, b_u


ORD_EDGES, A_EDGE, B_EDGE = build_bf16_edges()


def build_emp_lut(z_sample: np.ndarray) -> np.ndarray:
    lx = np.linspace(-Z_MAX, Z_MAX, N_LUT, dtype=np.float64)
    zs = np.sort(z_sample.ravel())
    ly = np.searchsorted(zs, lx, side="right").astype(np.float64) / max(zs.size, 1)
    ly = np.clip(ly, 1e-6, 1.0 - 1e-6)
    ly[0] = 0.0
    ly[-1] = 1.0
    return np.ascontiguousarray(ly, dtype=np.float64)


def exact_emp_cdf_bpw(u_true: np.ndarray, mu: np.ndarray, sig: np.ndarray, lut_y: np.ndarray, eps: float = 1e-7) -> float:
    lx = np.linspace(-Z_MAX, Z_MAX, N_LUT, dtype=np.float64)
    ut = np.asarray(u_true, dtype=np.int64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel()
    s = np.maximum(np.asarray(sig, dtype=np.float64).ravel(), 1e-12)
    za = (A_EDGE[ut] - m) / s
    zb = (B_EDGE[ut] - m) / s
    pa = np.interp(za, lx, lut_y, left=0.0, right=1.0)
    pb = np.interp(zb, lx, lut_y, left=0.0, right=1.0)
    p = np.maximum(pb - pa, eps)
    return float(-np.mean(np.log2(p)))


def quantize_u8_log2(x: np.ndarray, levels: int = 64) -> Tuple[np.ndarray, float, float, float]:
    lx = np.log2(np.maximum(x.astype(np.float64), 1e-12))
    lo = float(np.min(lx))
    hi = float(np.max(lx))
    if hi <= lo + 1e-12:
        q = np.zeros(x.shape, dtype=np.uint8)
        return q, lo, hi, 0.0
    q = np.clip(np.round((lx - lo) / (hi - lo) * (levels - 1)), 0, levels - 1).astype(np.uint8)
    x_rec = np.exp2(lo + q.astype(np.float64) / (levels - 1) * (hi - lo))
    _, counts = np.unique(q, return_counts=True)
    p = counts / counts.sum()
    ent_bits = float(-np.sum(counts * np.log2(p))) + 16 * levels
    return x_rec, lo, hi, ent_bits / 8.0


def entropy_bytes_int(q: np.ndarray) -> float:
    """Exact empirical entropy bytes + small table overhead for integer array q."""
    flat = q.ravel()
    vals, counts = np.unique(flat, return_counts=True)
    p = counts / counts.sum()
    ent_bits = float(-np.sum(counts * np.log2(p)))
    # Table overhead: ~4 bytes per distinct symbol
    return ent_bits / 8.0 + len(vals) * 4.0


def kmeans_torch(x: torch.Tensor, k: int, iters: int = 25, seed: int = 42) -> torch.Tensor:
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    idx = torch.randperm(x.shape[0], generator=g, device=x.device)[:k]
    c = x[idx].clone()
    for _ in range(iters):
        d = torch.cdist(x, c)
        a = torch.argmin(d, dim=1)
        nc = torch.zeros_like(c)
        nc.index_add_(0, a, x)
        cnt = torch.bincount(a, minlength=k).clamp(min=1).unsqueeze(1).to(x.dtype)
        c = nc / cnt
    return c


def eval_waterfill_pca(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    u_te: np.ndarray,
    mean_tr: np.ndarray,
    col_scale: np.ndarray,
    V_r: np.ndarray,
    evals: np.ndarray,
    r: int,
    step_mult: float,
    use_row_scale: bool,
    total_rows: int = 248320,
) -> Dict[str, Any]:
    D = x_tr.shape[1]
    N_te = x_te.shape[0]
    # Normalize
    xn_tr = (x_tr - mean_tr) / col_scale
    xn_te = (x_te - mean_tr) / col_scale

    # Residual noise std outside rank r
    # Remaining eigenvalues sum / (D - r)
    if r < D:
        sigma_noise = float(np.sqrt(max(np.mean(evals[r:]), 1e-12)))
    else:
        sigma_noise = float(np.sqrt(max(evals[-1], 1e-12)))
    delta = step_mult * sigma_noise

    # Project and quantize
    z_tr = xn_tr @ V_r
    q_tr = np.round(z_tr / delta).astype(np.int32)
    mu_tr = mean_tr + (q_tr.astype(np.float64) * delta @ V_r.T) * col_scale
    res_tr = x_tr - mu_tr

    z_te = xn_te @ V_r
    q_te = np.round(z_te / delta).astype(np.int32)
    mu_te = mean_tr + (q_te.astype(np.float64) * delta @ V_r.T) * col_scale
    res_te = x_te - mu_te

    # Scale of residual
    sig_col = np.maximum(np.mean(np.abs(res_tr), axis=0) * 1.414, 1e-6)
    sig_te = np.broadcast_to(sig_col[None, :], (N_te, D)).copy()
    row_scale_bytes = 0.0
    if use_row_scale:
        rs_tr = np.maximum(np.mean(np.abs(res_tr / sig_col[None, :]), axis=1), 0.1)
        rs_te_raw = np.maximum(np.mean(np.abs(res_te / sig_col[None, :]), axis=1), 0.1)
        rs_te, _, _, row_scale_bytes = quantize_u8_log2(rs_te_raw, levels=64)
        sig_tr = sig_col[None, :] * rs_tr[:, None]
        sig_te = sig_col[None, :] * rs_te[:, None]
    else:
        sig_tr = np.broadcast_to(sig_col[None, :], x_tr.shape)

    z_res_tr = (res_tr / sig_tr).ravel()
    if z_res_tr.size > 4_000_000:
        rng = np.random.default_rng(42)
        z_res_tr = rng.choice(z_res_tr, size=4_000_000, replace=False)
    lut = build_emp_lut(z_res_tr)

    data_bpw = exact_emp_cdf_bpw(u_te, mu_te, sig_te, lut)

    # Overhead accounting (scaled to full model 248320 rows for V_r / mean / LUT, and N_te for q_te / row_scale)
    q_bytes = entropy_bytes_int(q_te)
    q_bpw = (q_bytes * 8.0) / (N_te * D)
    rs_bpw = (row_scale_bytes * 8.0) / (N_te * D)
    # V_r (D*r fp16) + mean (D fp16) + col_scale (D fp16) + sig_col (D fp16) + LUT (N_LUT fp16)
    global_bytes = (D * r + 3 * D + N_LUT) * 2
    global_bpw = (global_bytes * 8.0) / (total_rows * D)
    total_bpw = data_bpw + q_bpw + rs_bpw + global_bpw
    return {
        "r": r,
        "step_mult": step_mult,
        "use_row_scale": use_row_scale,
        "delta": round(delta, 6),
        "sigma_noise": round(sigma_noise, 6),
        "data_bpw": round(data_bpw, 6),
        "q_bpw": round(q_bpw, 6),
        "rs_bpw": round(rs_bpw, 6),
        "global_bpw": round(global_bpw, 6),
        "total_bpw": round(total_bpw, 6),
        "q_unique": int(len(np.unique(q_te))),
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Phase 17D Embed Water-Filling PCA on {device}...")

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as f:
        sl = f.get_slice("model.language_model.embed_tokens.weight")
        # 32k train rows + 16k held-out rows (strided to cover full vocab)
        raw_all = sl[0:248320:5].view(torch.uint16).numpy().copy()  # ~49,664 rows
    n_tr = 32000
    n_te = 16000
    u_tr = raw_all[:n_tr]
    u_te = raw_all[n_tr : n_tr + n_te]
    del raw_all
    cleanup()

    x_tr = bf16_u16_to_float(u_tr).astype(np.float64)
    x_te = bf16_u16_to_float(u_te).astype(np.float64)
    D = x_tr.shape[1]

    # Baseline Phase 17A VQ K=64 + row_scale on this exact split for apples-to-apples comparison
    x_tr_t = torch.from_numpy(x_tr.astype(np.float32)).to(device)
    x_te_t = torch.from_numpy(x_te.astype(np.float32)).to(device)
    C64 = kmeans_torch(x_tr_t, 64, iters=25).cpu().numpy().astype(np.float64)
    d_tr = np.sum((x_tr[:, None, :] - C64[None, :, :]) ** 2, axis=2) if False else None
    # Fast distance via torch
    a_tr = torch.argmin(torch.cdist(x_tr_t, torch.from_numpy(C64.astype(np.float32)).to(device)), dim=1).cpu().numpy()
    a_te = torch.argmin(torch.cdist(x_te_t, torch.from_numpy(C64.astype(np.float32)).to(device)), dim=1).cpu().numpy()
    mu_vq_tr = C64[a_tr]
    mu_vq_te = C64[a_te]
    res_vq_tr = x_tr - mu_vq_tr
    res_vq_te = x_te - mu_vq_te
    sig_vq_col = np.maximum(np.mean(np.abs(res_vq_tr), axis=0) * 1.414, 1e-6)
    rs_vq_tr = np.maximum(np.mean(np.abs(res_vq_tr / sig_vq_col[None, :]), axis=1), 0.1)
    rs_vq_te, _, _, rs_vq_bytes = quantize_u8_log2(np.maximum(np.mean(np.abs(res_vq_te / sig_vq_col[None, :]), axis=1), 0.1), levels=64)
    z_vq_tr = (res_vq_tr / (sig_vq_col[None, :] * rs_vq_tr[:, None])).ravel()
    if z_vq_tr.size > 4_000_000:
        z_vq_tr = np.random.default_rng(42).choice(z_vq_tr, size=4_000_000, replace=False)
    lut_vq = build_emp_lut(z_vq_tr)
    vq_data_bpw = exact_emp_cdf_bpw(u_te, mu_vq_te, sig_vq_col[None, :] * rs_vq_te[:, None], lut_vq)
    vq_idx_bpw = (entropy_bytes_int(a_te) * 8.0) / (n_te * D)
    vq_rs_bpw = (rs_vq_bytes * 8.0) / (n_te * D)
    vq_cb_bpw = ((64 * D + D + N_LUT) * 2 * 8.0) / (248320 * D)
    vq_total_bpw = vq_data_bpw + vq_idx_bpw + vq_rs_bpw + vq_cb_bpw
    print(f"Baseline VQ K=64 + row_scale: {vq_total_bpw:.6f} bpw (data={vq_data_bpw:.5f}, idx={vq_idx_bpw:.5f}, rs={vq_rs_bpw:.5f})")

    # Compute PCA on normalized x_tr
    mean_tr = np.mean(x_tr, axis=0)
    col_scale = np.maximum(np.std(x_tr - mean_tr, axis=0), 1e-6)
    xn_tr_t = torch.from_numpy(((x_tr - mean_tr) / col_scale).astype(np.float32)).to(device)
    cov = (xn_tr_t.T @ xn_tr_t) / n_tr
    evals_t, evecs_t = torch.linalg.eigh(cov)
    # Sort descending
    idx = torch.argsort(evals_t, descending=True)
    evals = evals_t[idx].cpu().numpy().astype(np.float64)
    evecs = evecs_t[:, idx].cpu().numpy().astype(np.float64)
    del xn_tr_t, cov, evals_t, evecs_t
    cleanup()

    results: List[Dict[str, Any]] = []
    best = {"total_bpw": 999.0}

    for r in [32, 64, 128, 256, 512]:
        V_r = evecs[:, :r]
        for step_mult in [0.5, 0.75, 1.0, 1.25, 1.5]:
            for use_rs in [False, True]:
                res = eval_waterfill_pca(x_tr, x_te, u_te, mean_tr, col_scale, V_r, evals, r, step_mult, use_rs)
                results.append(res)
                if res["total_bpw"] < best["total_bpw"]:
                    best = {"mode": "pca_only", **res}
                print(
                    f"  PCA r={r:3d} step={step_mult:.2f} rs={str(use_rs):5s} -> "
                    f"total={res['total_bpw']:.5f} (data={res['data_bpw']:.5f}, q={res['q_bpw']:.5f}, rs={res['rs_bpw']:.5f}, glob={res['global_bpw']:.5f})"
                )

    # Also test Hybrid: VQ K=64 + Quantized Residual PCA
    res_vq_mean = np.mean(res_vq_tr, axis=0)
    res_vq_col = np.maximum(np.std(res_vq_tr - res_vq_mean, axis=0), 1e-6)
    rvq_t = torch.from_numpy(((res_vq_tr - res_vq_mean) / res_vq_col).astype(np.float32)).to(device)
    cov_r = (rvq_t.T @ rvq_t) / n_tr
    ev_r_t, evec_r_t = torch.linalg.eigh(cov_r)
    idx_r = torch.argsort(ev_r_t, descending=True)
    evals_r = ev_r_t[idx_r].cpu().numpy().astype(np.float64)
    evecs_r = evec_r_t[:, idx_r].cpu().numpy().astype(np.float64)
    del rvq_t, cov_r, ev_r_t, evec_r_t
    cleanup()

    hybrid_results: List[Dict[str, Any]] = []
    for r in [32, 64, 128, 256]:
        V_r = evecs_r[:, :r]
        for step_mult in [0.75, 1.0, 1.25]:
            # Compute hybrid: VQ K=64 + Quantized Residual PCA
            xn_tr_r = (res_vq_tr - res_vq_mean) / res_vq_col
            xn_te_r = (res_vq_te - res_vq_mean) / res_vq_col
            sigma_noise = float(np.sqrt(max(np.mean(evals_r[r:]), 1e-12)))
            delta = step_mult * sigma_noise
            q_tr_h = np.round((xn_tr_r @ V_r) / delta).astype(np.int32)
            q_te_h = np.round((xn_te_r @ V_r) / delta).astype(np.int32)
            mu_h_tr = mu_vq_tr + res_vq_mean + (q_tr_h.astype(np.float64) * delta @ V_r.T) * res_vq_col
            mu_h_te = mu_vq_te + res_vq_mean + (q_te_h.astype(np.float64) * delta @ V_r.T) * res_vq_col
            res_h_tr = x_tr - mu_h_tr
            res_h_te = x_te - mu_h_te
            sig_h_col = np.maximum(np.mean(np.abs(res_h_tr), axis=0) * 1.414, 1e-6)
            rs_h_tr = np.maximum(np.mean(np.abs(res_h_tr / sig_h_col[None, :]), axis=1), 0.1)
            rs_h_te, _, _, rs_h_bytes = quantize_u8_log2(np.maximum(np.mean(np.abs(res_h_te / sig_h_col[None, :]), axis=1), 0.1), levels=64)
            z_h_tr = (res_h_tr / (sig_h_col[None, :] * rs_h_tr[:, None])).ravel()
            if z_h_tr.size > 4_000_000:
                z_h_tr = np.random.default_rng(42).choice(z_h_tr, size=4_000_000, replace=False)
            lut_h = build_emp_lut(z_h_tr)
            data_h_bpw = exact_emp_cdf_bpw(u_te, mu_h_te, sig_h_col[None, :] * rs_h_te[:, None], lut_h)
            q_h_bpw = (entropy_bytes_int(q_te_h) * 8.0) / (n_te * D)
            rs_h_bpw = (rs_h_bytes * 8.0) / (n_te * D)
            glob_h_bpw = ((64 * D + D * r + 4 * D + N_LUT) * 2 * 8.0) / (248320 * D)
            tot_h_bpw = data_h_bpw + vq_idx_bpw + q_h_bpw + rs_h_bpw + glob_h_bpw
            hrec = {
                "r": r,
                "step_mult": step_mult,
                "data_bpw": round(data_h_bpw, 6),
                "vq_idx_bpw": round(vq_idx_bpw, 6),
                "q_bpw": round(q_h_bpw, 6),
                "rs_bpw": round(rs_h_bpw, 6),
                "global_bpw": round(glob_h_bpw, 6),
                "total_bpw": round(tot_h_bpw, 6),
            }
            hybrid_results.append(hrec)
            if tot_h_bpw < best["total_bpw"]:
                best = {"mode": "hybrid_vq64_pca", **hrec}
            print(f"  Hybrid VQ64+PCA r={r:3d} step={step_mult:.2f} -> total={tot_h_bpw:.5f} (data={data_h_bpw:.5f}, q={q_h_bpw:.5f})")

    out = {
        "baseline_vq64_rs_bpw": round(vq_total_bpw, 6),
        "best": best,
        "pca_results": results,
        "hybrid_results": hybrid_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = RESULTS_DIR / "phase17d_embed_pca.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    gain = vq_total_bpw - best["total_bpw"]
    log_experiment(
        exp_id="phase17d_embed_waterfill_pca",
        phase="17D",
        hypothesis="Water-filling quantized low-rank PCA (or hybrid VQ64+PCA) exploits embed_tokens eff_rank~370/1024 better than VQ K=64 alone",
        scope="model.embed_tokens.weight (32k train / 16k held-out)",
        split="32000/16000 strided OOT",
        n_weights=16000 * 1024,
        baseline_bpw=vq_total_bpw,
        metric_in_sample=vq_total_bpw,
        metric_heldout=best["total_bpw"],
        overhead_bpw=best.get("q_bpw", 0.0) + best.get("global_bpw", 0.0) + best.get("rs_bpw", 0.0),
        net_gain_bpw=gain,
        status="positive" if gain > 0 else "negative",
        details={"best": best},
    )
    print(f"Done in {time.time() - t0:.1f}s. Best: {best} (gain vs VQ64+rs = {gain:+.6f} bpw)")


if __name__ == "__main__":
    main()
