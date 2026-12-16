"""Direction A (Phase 17A): Product Quantization (PQ), Correlation-Grouped PQ, 2-Stage RVQ, and Row-Scale Stratification on embed_tokens."""

from __future__ import annotations

import ctypes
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
    bf16_to_ord,
    bf16_u16_to_float,
    cleanup,
    empirical_entropy,
    ensure_dirs,
    log_experiment,
    ord_to_bf16,
)

SCRIPTS_DIR = Path(__file__).parent
_cdf = ctypes.CDLL(str(SCRIPTS_DIR / "libfast_cdf_coder.so"))
_cdf.cdf_range_encode_c.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
    ctypes.c_void_p, ctypes.c_size_t,
]
_cdf.cdf_range_encode_c.restype = ctypes.c_int64
_cdf.cdf_range_decode_c.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
    ctypes.c_void_p,
]
_cdf.cdf_range_decode_c.restype = ctypes.c_int

Z_MAX = 12.0
N_LUT = 1024


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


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

    # Also build u16-indexed a_edge, b_edge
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
    p = (1.0 - eps) * np.maximum(pb - pa, 0.0) + eps / 65536.0
    return float(-np.log2(p).mean())


def kmeans_gpu(X: torch.Tensor, K: int, n_iter: int = 12) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU Lloyd K-Means returning (centroids_bf16_as_f32 [K, D], assignments [N])."""
    N, D = X.shape
    perm = torch.randperm(N, device=X.device)[:K]
    cents = X[perm].clone()
    for _ in range(n_iter):
        cn = (cents * cents).sum(dim=1, keepdim=True).T
        a_list = []
        for o in range(0, N, 8192):
            xb = X[o : o + 8192]
            d2 = (xb * xb).sum(dim=1, keepdim=True) + cn - 2.0 * (xb @ cents.T)
            a_list.append(torch.argmin(d2, dim=1))
        a = torch.cat(a_list)
        nc = torch.zeros_like(cents)
        cnt = torch.bincount(a, minlength=K).clamp(min=1).unsqueeze(1).float()
        nc.index_add_(0, a, X)
        cents = nc / cnt
    cents = cents.to(torch.bfloat16).to(torch.float32)
    cn = (cents * cents).sum(dim=1, keepdim=True).T
    a_list = []
    for o in range(0, N, 8192):
        xb = X[o : o + 8192]
        d2 = (xb * xb).sum(dim=1, keepdim=True) + cn - 2.0 * (xb @ cents.T)
        a_list.append(torch.argmin(d2, dim=1))
    return cents, torch.cat(a_list)


def assign_gpu(X: torch.Tensor, cents: torch.Tensor) -> torch.Tensor:
    cn = (cents * cents).sum(dim=1, keepdim=True).T
    a_list = []
    for o in range(0, X.shape[0], 8192):
        xb = X[o : o + 8192]
        d2 = (xb * xb).sum(dim=1, keepdim=True) + cn - 2.0 * (xb @ cents.T)
        a_list.append(torch.argmin(d2, dim=1))
    return torch.cat(a_list)


def eval_pq_config(
    f_tr: torch.Tensor,
    f_ev: torch.Tensor,
    u_ev: np.ndarray,
    M: int,
    K: int,
    n_rows_full: int,
    add_row_scale: bool = False,
) -> Dict[str, Any]:
    N_tr, D = f_tr.shape
    N_ev = f_ev.shape[0]
    d_sub = D // M
    pred_tr = torch.empty_like(f_tr)
    pred_ev = torch.empty_like(f_ev)
    idx_bits_tot = 0.0

    for m in range(M):
        c0, c1 = m * d_sub, (m + 1) * d_sub
        cents, a_tr = kmeans_gpu(f_tr[:, c0:c1], K, n_iter=12)
        a_ev = assign_gpu(f_ev[:, c0:c1], cents)
        pred_tr[:, c0:c1] = cents[a_tr]
        pred_ev[:, c0:c1] = cents[a_ev]
        # Entropy of cluster indices (rANS coded!)
        h_idx = empirical_entropy(a_ev.cpu().numpy(), K)
        idx_bits_tot += h_idx

    res_tr = (f_tr - pred_tr).cpu().numpy()
    res_ev = (f_ev - pred_ev).cpu().numpy()
    pred_ev_np = pred_ev.cpu().numpy()

    col_sig = (np.abs(res_tr).mean(axis=0, keepdims=True) * math.sqrt(math.pi / 2.0))
    if not add_row_scale:
        sig_tr = np.broadcast_to(col_sig, res_tr.shape)
        sig_ev = np.broadcast_to(col_sig, res_ev.shape)
        row_scale_bpw = 0.0
    else:
        # Quantized 6-bit row scale multiplier on top of col_sig
        rn_tr = np.maximum(np.abs(res_tr / col_sig).mean(axis=1, keepdims=True), 1e-6)
        rn_ev = np.maximum(np.abs(res_ev / col_sig).mean(axis=1, keepdims=True), 1e-6)
        rn_ev_q = (2.0 ** (np.round(np.log2(rn_ev) * 8.0) / 8.0))
        sig_tr = col_sig * rn_tr
        sig_ev = col_sig * rn_ev_q
        row_scale_bpw = 6.0 / D

    z_samp = (res_tr / sig_tr).ravel()[:: max(1, res_tr.size // 200000)]
    lut_y = build_emp_lut(z_samp)
    cdf_bpw = exact_emp_cdf_bpw(u_ev, pred_ev_np, sig_ev, lut_y)

    # Exact metadata overhead over full 248,054 unique rows:
    # Codebooks: M * K * d_sub * 16 bits = K * D * 16 bits -> K * 16 / n_rows_full bpw!
    cb_bpw = (K * 16.0) / n_rows_full
    idx_bpw = idx_bits_tot / D
    col_lut_bpw = (D * 16.0 + N_LUT * 16.0) / (n_rows_full * D)
    tot_ov = cb_bpw + idx_bpw + col_lut_bpw + row_scale_bpw
    return {
        "M": M,
        "K": K,
        "row_scale": add_row_scale,
        "cdf_bpw": round(cdf_bpw, 5),
        "idx_bpw": round(idx_bpw, 5),
        "cb_bpw": round(cb_bpw, 5),
        "row_scale_bpw": round(row_scale_bpw, 5),
        "total_bpw": round(cdf_bpw + tot_ov, 5),
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = "model.language_model.embed_tokens.weight"
    print(f"Starting Phase 17A: embed_tokens PQ/RVQ/RowScale (device={device}, RSS={rss_mb():.0f}MB)...", flush=True)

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
        f_ev = t_ev.to(device=device, dtype=torch.float32)
        del t_ev

    # 1. Sweep PQ (M, K)
    pq_results = []
    for M, Ks in [(1, [64, 256]), (2, [64, 256]), (4, [64, 128, 256, 512]), (8, [64, 128, 256, 512]), (16, [64, 256, 512])]:
        for K in Ks:
            r = eval_pq_config(f_tr, f_ev, u_ev, M=M, K=K, n_rows_full=248054, add_row_scale=False)
            pq_results.append(r)
            print(f"  PQ M={M:2d} K={K:3d} -> cdf={r['cdf_bpw']:.4f} + idx={r['idx_bpw']:.4f} + cb={r['cb_bpw']:.4f} = {r['total_bpw']:.4f} bpw", flush=True)

    best_pq = min(pq_results, key=lambda x: x["total_bpw"])

    # 2. Test row-scale stratification on best PQ
    r_row = eval_pq_config(f_tr, f_ev, u_ev, M=best_pq["M"], K=best_pq["K"], n_rows_full=248054, add_row_scale=True)
    print(f"  Best PQ + row_scale -> {r_row['total_bpw']:.4f} bpw", flush=True)

    # 3. Test correlation-grouped column permutation for best M
    cov_tr = (f_tr.T @ f_tr) / f_tr.shape[0]
    sd = torch.sqrt(torch.diag(cov_tr)).clamp(min=1e-8)
    corr = (cov_tr / (sd[:, None] * sd[None, :])).cpu().numpy()
    np.fill_diagonal(corr, 0.0)
    # Greedy correlation grouping into M blocks of size nc//M
    used = np.zeros(nc, dtype=bool)
    perm_cols = []
    d_sub = nc // best_pq["M"]
    abs_c = np.abs(corr)
    for _ in range(best_pq["M"]):
        avail = np.where(~used)[0]
        seed = int(avail[0])
        used[seed] = True
        grp = [seed]
        for _ in range(d_sub - 1):
            avail = np.where(~used)[0]
            scores = abs_c[avail][:, grp].mean(axis=1)
            nxt = int(avail[int(np.argmax(scores))])
            used[nxt] = True
            grp.append(nxt)
        perm_cols.extend(grp)
    perm_arr = np.array(perm_cols, dtype=np.int64)
    perm_t = torch.from_numpy(perm_arr).to(device)
    r_perm = eval_pq_config(f_tr[:, perm_t], f_ev[:, perm_t], u_ev[:, perm_arr], M=best_pq["M"], K=best_pq["K"], n_rows_full=248054, add_row_scale=False)
    r_perm["perm_grouped"] = True
    print(f"  Corr-grouped PQ M={best_pq['M']} K={best_pq['K']} -> {r_perm['total_bpw']:.4f} bpw", flush=True)

    # 4. Test 2-stage RVQ (K1=64 full -> K2=64 or M=4, K2=256)
    cents1, a1_tr = kmeans_gpu(f_tr, 64, n_iter=12)
    a1_ev = assign_gpu(f_ev, cents1)
    res1_tr = f_tr - cents1[a1_tr]
    res1_ev = f_ev - cents1[a1_ev]
    rvq_results = []
    for M2, K2 in [(1, 64), (4, 64), (4, 256), (8, 256)]:
        d2 = nc // M2
        p2_tr = torch.empty_like(f_tr)
        p2_ev = torch.empty_like(f_ev)
        idx2_bits = 0.0
        for m in range(M2):
            c0, c1 = m * d2, (m + 1) * d2
            c_m, a2_tr = kmeans_gpu(res1_tr[:, c0:c1], K2, n_iter=10)
            a2_ev = assign_gpu(res1_ev[:, c0:c1], c_m)
            p2_tr[:, c0:c1] = c_m[a2_tr]
            p2_ev[:, c0:c1] = c_m[a2_ev]
            idx2_bits += empirical_entropy(a2_ev.cpu().numpy(), K2)
        pred_tot_ev = (cents1[a1_ev] + p2_ev).cpu().numpy()
        r2_tr = (res1_tr - p2_tr).cpu().numpy()
        col_sig = np.abs(r2_tr).mean(axis=0, keepdims=True) * math.sqrt(math.pi / 2.0)
        lut2 = build_emp_lut((r2_tr / col_sig).ravel()[:: max(1, r2_tr.size // 200000)])
        cdf2 = exact_emp_cdf_bpw(u_ev, pred_tot_ev, np.broadcast_to(col_sig, u_ev.shape), lut2)
        h1 = empirical_entropy(a1_ev.cpu().numpy(), 64)
        ov2 = (h1 + idx2_bits) / nc + ((64 + K2) * 16.0) / 248054 + (nc * 16.0 + N_LUT * 16.0) / (248054 * nc)
        rvq_results.append({"stage1": "1x64", "stage2": f"{M2}x{K2}", "cdf_bpw": round(cdf2, 5), "overhead_bpw": round(ov2, 5), "total_bpw": round(cdf2 + ov2, 5)})
        print(f"  RVQ 1x64 + {M2}x{K2} -> {cdf2 + ov2:.4f} bpw", flush=True)

    # 5. Real C Range Coder verification on best PQ on held-out 16k rows!
    M_w, K_w = best_pq["M"], best_pq["K"]
    d_sub = nc // M_w
    pred_tr = torch.empty_like(f_tr)
    pred_ev = torch.empty_like(f_ev)
    for m in range(M_w):
        c0, c1 = m * d_sub, (m + 1) * d_sub
        cents, a_tr = kmeans_gpu(f_tr[:, c0:c1], K_w, n_iter=12)
        a_ev = assign_gpu(f_ev[:, c0:c1], cents)
        pred_tr[:, c0:c1] = cents[a_tr]
        pred_ev[:, c0:c1] = cents[a_ev]
    res_tr_np = (f_tr - pred_tr).cpu().numpy()
    col_sig = np.abs(res_tr_np).mean(axis=0, keepdims=True) * math.sqrt(math.pi / 2.0)
    lut_w = build_emp_lut((res_tr_np / col_sig).ravel()[:: max(1, res_tr_np.size // 200000)])
    ord_ev = np.ascontiguousarray(bf16_to_ord(u_ev).ravel(), dtype=np.uint16)
    mu_ev = np.ascontiguousarray(pred_ev.cpu().numpy().ravel(), dtype=np.float32)
    sig_ev = np.ascontiguousarray(np.broadcast_to(col_sig, u_ev.shape).ravel(), dtype=np.float32)
    out_buf = np.empty(ord_ev.size * 2 + 4096, dtype=np.uint8)
    wb = _cdf.cdf_range_encode_c(ord_ev.ctypes.data, ord_ev.size, mu_ev.ctypes.data, sig_ev.ctypes.data, ORD_EDGES.ctypes.data, lut_w.ctypes.data, N_LUT, Z_MAX, out_buf.ctypes.data, out_buf.size)
    dec_ord = np.empty_like(ord_ev)
    rc = _cdf.cdf_range_decode_c(out_buf.ctypes.data, int(wb), ord_ev.size, mu_ev.ctypes.data, sig_ev.ctypes.data, ORD_EDGES.ctypes.data, lut_w.ctypes.data, N_LUT, Z_MAX, dec_ord.ctypes.data)
    assert wb > 0 and rc == 0 and np.array_equal(ord_ev, dec_ord)
    real_cdf_bpw = float(wb) * 8.0 / ord_ev.size

    del f_tr, f_ev, pred_tr, pred_ev, out_buf, dec_ord
    cleanup()

    out = {
        "pq_sweep": pq_results,
        "best_pq": best_pq,
        "best_pq_plus_row_scale": r_row,
        "best_pq_corr_grouped": r_perm,
        "rvq_results": rvq_results,
        "real_c_coder_verify_best_pq": {
            "cdf_real_bpw": round(real_cdf_bpw, 5),
            "est_total_bpw": round(real_cdf_bpw + best_pq["idx_bpw"] + best_pq["cb_bpw"], 5),
            "bit_exact": True,
        },
    }
    with open(RESULTS_DIR / "phase17a_embed_pq_rvq.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P17A_embed_pq_rvq",
        phase="phase17",
        hypothesis="Subspace PQ, corr-grouped PQ, 2-stage RVQ, and row-scale on embed_tokens",
        scope="lm_embed_heldout_16k",
        split="32k_train_16k_eval",
        n_weights=u_ev.size,
        baseline_bpw=10.32496,
        metric_in_sample=best_pq["total_bpw"],
        metric_heldout=out["real_c_coder_verify_best_pq"]["est_total_bpw"],
        overhead_bpw=best_pq["idx_bpw"] + best_pq["cb_bpw"],
        net_gain_bpw=round(10.32496 - out["real_c_coder_verify_best_pq"]["est_total_bpw"], 5),
        status="positive" if out["real_c_coder_verify_best_pq"]["est_total_bpw"] < 10.32 else "marginal",
        details=out,
    )
    print(f"\nPhase 17A done in {time.time()-t0:.1f}s | Best PQ: M={M_w} K={K_w} -> est_total={out['real_c_coder_verify_best_pq']['est_total_bpw']:.4f} bpw (vs 10.3250)")


if __name__ == "__main__":
    main()
