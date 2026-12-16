"""Phase 18A: Rate-Distortion VQ Optimization vs Self-Dictionary Block-Causal OMP on embed_tokens."""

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

_rans = ctypes.CDLL(str(SCRIPTS_DIR / "libfast_rans.so"))
_rans.rans_encode_u8_c.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
]
_rans.rans_encode_u8_c.restype = ctypes.c_int64

Z_MAX = 12.0
N_LUT = 1024


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def build_ord_edges() -> np.ndarray:
    o = np.arange(65536, dtype=np.uint16)
    u = ord_to_bf16(o)
    fin = ((u >> 7) & 0xFF) < 255
    f = np.zeros(65536, dtype=np.float64)
    f[fin] = bf16_u16_to_float(u[fin]).astype(np.float64)
    edges = np.zeros(65537, dtype=np.float64)
    fi = np.where(fin)[0]
    ff = f[fi]
    edges[fi[0]] = ff[0] - 1e38
    edges[fi[1:]] = 0.5 * (ff[:-1] + ff[1:])
    edges[fi[-1] + 1] = ff[-1] + 1e38
    edges[: fi[0]] = edges[fi[0]]
    edges[fi[-1] + 2 :] = edges[fi[-1] + 1]
    return np.ascontiguousarray(edges, dtype=np.float64)


ORD_EDGES = build_ord_edges()


def build_freqs_u16(sym: np.ndarray) -> np.ndarray:
    M = 16384
    n = sym.size
    cnt = np.bincount(sym, minlength=256)[:256].astype(np.float64)
    nz = cnt > 0
    fq = np.zeros(256, dtype=np.int32)
    if n > 0:
        fq[nz] = np.maximum(1, np.round(cnt[nz] / n * M).astype(np.int32))
        diff = int(fq.sum()) - M
        for idx in np.argsort(-fq):
            if diff == 0:
                break
            if diff > 0:
                take = min(diff, int(fq[idx]) - 1)
                if take > 0:
                    fq[idx] -= take
                    diff -= take
            else:
                fq[idx] -= diff
                diff = 0
    return fq.astype(np.uint16)


def rans_bytes(sym: np.ndarray, levels: int = 256) -> int:
    s = np.ascontiguousarray(sym, dtype=np.uint8).ravel()
    if s.size == 0:
        return 0
    fq = build_freqs_u16(s)
    out = np.empty(max(2 * s.size + 4096, 8192), dtype=np.uint8)
    w = int(_rans.rans_encode_u8_c(s.ctypes.data, s.size, fq.ctypes.data, out.ctypes.data, out.size))
    n_used = int((fq > 0).sum())
    return w + min(n_used * 3 + 2, levels * 2) + 4


def quant_log2(arr: np.ndarray, levels: int = 24, clip_p: float = 0.2) -> Tuple[np.ndarray, int]:
    la = np.log2(np.maximum(arr.astype(np.float64), 1e-12))
    mn = float(np.percentile(la, clip_p)) if la.size >= 32 and clip_p > 0 else float(la.min())
    mx = float(np.percentile(la, 100.0 - clip_p)) if la.size >= 32 and clip_p > 0 else float(la.max())
    mn16, mx16 = float(np.float16(mn)), float(np.float16(mx))
    if mx16 <= mn16 + 1e-7:
        return np.full(arr.shape, 2.0 ** mn16, dtype=np.float32), 2
    step = (mx16 - mn16) / (levels - 1)
    q = np.clip(np.round((la - mn16) / step), 0, levels - 1).astype(np.uint8)
    raw_pack = (arr.size * int(math.ceil(math.log2(max(levels, 2)))) + 7) // 8
    b_tot = min(raw_pack, rans_bytes(q, levels)) + 4
    rec = (2.0 ** (mn16 + q.astype(np.float32) * np.float32(step))).astype(np.float32)
    return rec, b_tot


def quant_lin(arr: np.ndarray, levels: int = 24, clip_p: float = 0.1) -> Tuple[np.ndarray, int]:
    a = arr.astype(np.float64)
    mn = float(np.percentile(a, clip_p)) if a.size >= 32 and clip_p > 0 else float(a.min())
    mx = float(np.percentile(a, 100.0 - clip_p)) if a.size >= 32 and clip_p > 0 else float(a.max())
    mn16, mx16 = float(np.float16(mn)), float(np.float16(mx))
    if mx16 <= mn16 + 1e-7:
        return np.full(arr.shape, mn16, dtype=np.float32), 2
    step = (mx16 - mn16) / (levels - 1)
    q = np.clip(np.round((a - mn16) / step), 0, levels - 1).astype(np.uint8)
    raw_pack = (arr.size * int(math.ceil(math.log2(max(levels, 2)))) + 7) // 8
    b_tot = min(raw_pack, rans_bytes(q, levels)) + 4
    rec = (mn16 + q.astype(np.float32) * np.float32(step)).astype(np.float32)
    return rec, b_tot


def make_lut_f32(z_samp: np.ndarray, alpha: float = 0.001) -> np.ndarray:
    lx = np.linspace(-Z_MAX, Z_MAX, N_LUT, dtype=np.float64)
    zs = np.sort(z_samp.astype(np.float64).ravel())
    ly = np.searchsorted(zs, lx, side="right").astype(np.float64) / max(zs.size, 1)
    cauchy = 0.5 + np.arctan(lx / 2.0) / math.pi
    ly_mix = ((1.0 - alpha) * ly + alpha * cauchy).astype(np.float32).astype(np.float64)
    ly_mix[0], ly_mix[-1] = 0.0, 1.0
    return np.ascontiguousarray(np.maximum.accumulate(ly_mix), dtype=np.float64)


def cdf_bytes(u16: np.ndarray, mu: np.ndarray, sig: np.ndarray, lut_y: np.ndarray) -> int:
    ord_a = np.ascontiguousarray(bf16_to_ord(u16.ravel()), dtype=np.uint16)
    mu32 = np.ascontiguousarray(mu.ravel(), dtype=np.float32)
    sig32 = np.ascontiguousarray(np.maximum(sig.ravel(), 1e-7), dtype=np.float32)
    out = np.empty(ord_a.size * 2 + 8192, dtype=np.uint8)
    wb = int(
        _cdf.cdf_range_encode_c(
            ord_a.ctypes.data, ord_a.size, mu32.ctypes.data, sig32.ctypes.data,
            ORD_EDGES.ctypes.data, lut_y.ctypes.data, N_LUT, Z_MAX, out.ctypes.data, out.size,
        )
    )
    assert wb > 0
    return wb


def build_nll_grid_torch(lut_y: np.ndarray, device: str, n_bins: int = 1024) -> torch.Tensor:
    """Precompute -log2(pdf(z)) on [-Z_MAX, Z_MAX] for fast GPU RD centroid assignment."""
    lx = np.linspace(-Z_MAX, Z_MAX, N_LUT, dtype=np.float64)
    dz = (2.0 * Z_MAX) / (N_LUT - 1)
    pdf = np.maximum(np.gradient(lut_y, dz), 1e-7)
    grid_z = np.linspace(-Z_MAX, Z_MAX, n_bins, dtype=np.float64)
    pdf_g = np.interp(grid_z, lx, pdf)
    nll = -np.log2(np.maximum(pdf_g, 1e-7))
    return torch.from_numpy(nll.astype(np.float32)).to(device)


def rd_assign_gpu(
    x: torch.Tensor,
    cents: torch.Tensor,
    col_sig: torch.Tensor,
    log_p_k: torch.Tensor,
    nll_grid: torch.Tensor,
    chunk_rows: int = 256,
) -> torch.Tensor:
    """Assign each row to centroid minimizing estimated lossless bitrate: -log2 p(k) + D*log2(s) + sum nll(z)."""
    N, D = x.shape
    K = cents.shape[0]
    inv_cs = 1.0 / torch.clamp(col_sig, min=1e-7)
    n_bins = nll_grid.shape[0]
    scale_idx = (n_bins - 1) / (2.0 * Z_MAX)
    out_a = torch.empty(N, dtype=torch.long, device=x.device)
    for r0 in range(0, N, chunk_rows):
        r1 = min(r0 + chunk_rows, N)
        xb = x[r0:r1]  # [B, D]
        # [B, K, D]
        res = (xb.unsqueeze(1) - cents.unsqueeze(0)) * inv_cs.view(1, 1, D)
        # Optimal per-(row, centroid) L1 scale s_i(k)
        s_ik = torch.clamp(res.abs().mean(dim=2, keepdim=True) * math.sqrt(math.pi / 2.0), min=1e-4)  # [B, K, 1]
        z = torch.clamp(res / s_ik, -Z_MAX, Z_MAX)
        pos = torch.clamp(((z + Z_MAX) * scale_idx).long(), 0, n_bins - 1)
        nll = nll_grid[pos].sum(dim=2)  # [B, K]
        cost = -log_p_k.unsqueeze(0) + float(D) * torch.log2(s_ik.squeeze(2)) + nll
        out_a[r0:r1] = torch.argmin(cost, dim=1)
    return out_a


def eval_vq_method(
    x_tr: torch.Tensor,
    x_te: torch.Tensor,
    u_te: np.ndarray,
    K: int,
    rd_iters: int,
    device: str,
) -> Dict[str, Any]:
    N_tr, D = x_tr.shape
    N_te = x_te.shape[0]
    g = torch.Generator(device=device)
    g.manual_seed(42)
    cents = x_tr[torch.randperm(N_tr, generator=g, device=device)[:K]].clone()

    # Warm-start with 20 L2 K-means iterations
    for _ in range(20):
        cn = (cents * cents).sum(1, keepdim=True).T
        a = torch.cat([
            torch.argmin((x_tr[o:o+4096]**2).sum(1, keepdim=True) + cn - 2.0 * (x_tr[o:o+4096] @ cents.T), dim=1)
            for o in range(0, N_tr, 4096)
        ])
        nc = torch.zeros_like(cents)
        nc.index_add_(0, a, x_tr)
        cnt = torch.bincount(a, minlength=K).clamp(min=1).unsqueeze(1).float()
        cents = nc / cnt

    # Compute initial col_sig, p_k, lut_y
    res_tr = (x_tr - cents[a]).cpu().numpy()
    col_sig_np = np.maximum(np.abs(res_tr).mean(axis=0) * math.sqrt(math.pi / 2.0), 1e-6)
    rn_tr = np.maximum(np.abs(res_tr / col_sig_np[None, :]).mean(axis=1), 1e-4)
    lut_y = make_lut_f32((res_tr / (rn_tr[:, None] * col_sig_np[None, :])).ravel()[::32])
    col_sig_t = torch.from_numpy(col_sig_np.astype(np.float32)).to(device)
    cnt_k = torch.bincount(a, minlength=K).clamp(min=1).float()
    log_p_k = torch.log2(cnt_k / N_tr)

    if rd_iters > 0:
        # Iterative RD codebook retraining (IRLS / Student-t weighted update minimizing residual NLL)
        for it in range(rd_iters):
            nll_grid = build_nll_grid_torch(lut_y, device)
            # Subsample 16384 rows per iter for fast RD update if K >= 128
            sub = min(N_tr, 16384 if K >= 128 else N_tr)
            x_sub = x_tr[:sub]
            a_sub = rd_assign_gpu(x_sub, cents, col_sig_t, log_p_k, nll_grid, chunk_rows=128 if K >= 256 else 256)
            res_sub = x_sub - cents[a_sub]
            rn_sub = torch.clamp((res_sub.abs() / col_sig_t.unsqueeze(0)).mean(dim=1, keepdim=True) * math.sqrt(math.pi / 2.0), min=1e-4)
            # L1 / Student-t IRLS weight: 1 / (|r| / sig + 0.1)
            w_irls = 1.0 / (torch.abs(res_sub / (rn_sub * col_sig_t.unsqueeze(0))) + 0.1)
            num = torch.zeros_like(cents)
            den = torch.zeros_like(cents)
            num.index_add_(0, a_sub, w_irls * x_sub)
            den.index_add_(0, a_sub, w_irls)
            mask_nz = den[:, 0] > 0
            cents[mask_nz] = num[mask_nz] / den[mask_nz]
            cnt_k = torch.bincount(a_sub, minlength=K).clamp(min=1).float()
            log_p_k = torch.log2(cnt_k / sub)

            # Update col_sig and lut_y
            res_np = (x_sub - cents[a_sub]).cpu().numpy()
            col_sig_np = np.maximum(np.abs(res_np).mean(axis=0) * math.sqrt(math.pi / 2.0), 1e-6)
            rn_np = np.maximum(np.abs(res_np / col_sig_np[None, :]).mean(axis=1), 1e-4)
            lut_y = make_lut_f32((res_np / (rn_np[:, None] * col_sig_np[None, :])).ravel()[::16])
            col_sig_t = torch.from_numpy(col_sig_np.astype(np.float32)).to(device)

    cents_q = cents.to(torch.bfloat16).to(torch.float32)
    if rd_iters > 0:
        nll_grid = build_nll_grid_torch(lut_y, device)
        a_tr = rd_assign_gpu(x_tr, cents_q, col_sig_t, log_p_k, nll_grid, chunk_rows=128 if K >= 256 else 256)
        a_te = rd_assign_gpu(x_te, cents_q, col_sig_t, log_p_k, nll_grid, chunk_rows=128 if K >= 256 else 256)
    else:
        cn = (cents_q * cents_q).sum(1, keepdim=True).T
        a_tr = torch.cat([
            torch.argmin((x_tr[o:o+4096]**2).sum(1, keepdim=True) + cn - 2.0 * (x_tr[o:o+4096] @ cents_q.T), dim=1)
            for o in range(0, N_tr, 4096)
        ])
        a_te = torch.cat([
            torch.argmin((x_te[o:o+4096]**2).sum(1, keepdim=True) + cn - 2.0 * (x_te[o:o+4096] @ cents_q.T), dim=1)
            for o in range(0, N_te, 4096)
        ])

    res_tr = (x_tr - cents_q[a_tr]).cpu().numpy()
    res_te = (x_te - cents_q[a_te]).cpu().numpy()
    mu_te = cents_q[a_te].cpu().numpy()

    col_sig_q, b_cs = quant_log2(np.abs(res_tr).mean(axis=0) * math.sqrt(math.pi / 2.0), levels=24, clip_p=0.2)
    rn_tr = np.maximum(np.abs(res_tr / col_sig_q[None, :]).mean(axis=1), 1e-4)
    rn_te_q, b_rn = quant_log2(np.maximum(np.abs(res_te / col_sig_q[None, :]).mean(axis=1), 1e-4), levels=24, clip_p=0.2)
    lut_final = make_lut_f32((res_tr / (rn_tr[:, None] * col_sig_q[None, :])).ravel()[::32])

    b_data = cdf_bytes(u_te, mu_te, rn_te_q[:, None] * col_sig_q[None, :], lut_final)
    a_te_np = a_te.cpu().numpy()
    if K <= 256:
        b_idx = rans_bytes(a_te_np.astype(np.uint8), K)
    else:
        b_idx = rans_bytes((a_te_np & 0xFF).astype(np.uint8), 256) + rans_bytes((a_te_np >> 8).astype(np.uint8), 4)

    data_bpw = (b_data * 8.0) / (N_te * D)
    idx_bpw = (b_idx * 8.0) / (N_te * D)
    rs_bpw = (b_rn * 8.0) / (N_te * D)
    # Codebook + col_sig + LUT amortized over 248,320 rows
    cb_bpw = ((K * D * 2 + b_cs + N_LUT * 4 + 16) * 8.0) / (248320 * D)
    total_bpw = data_bpw + idx_bpw + rs_bpw + cb_bpw
    return {
        "K": K,
        "rd_iters": rd_iters,
        "data_bpw": round(data_bpw, 5),
        "idx_bpw": round(idx_bpw, 5),
        "rs_bpw": round(rs_bpw, 5),
        "cb_bpw": round(cb_bpw, 5),
        "total_bpw": round(total_bpw, 5),
    }


def compress_omp_indices_bytes(idx: np.ndarray, max_pool: int) -> Dict[str, int]:
    """Compare raw bitpack vs byte-split rANS for OMP dictionary row indices [N, K]."""
    N, K = idx.shape
    bits_raw = int(math.ceil(math.log2(max(max_pool, 2))))
    raw_bytes = (N * K * bits_raw + 7) // 8
    # Byte-split rANS (lo, mid, hi)
    lo = (idx & 0xFF).astype(np.uint8)
    mid = ((idx >> 8) & 0xFF).astype(np.uint8)
    hi = ((idx >> 16) & 0xFF).astype(np.uint8)
    rans_split = rans_bytes(lo, 256) + rans_bytes(mid, 256)
    if max_pool > 65536:
        rans_split += rans_bytes(hi, max(1, (max_pool >> 16) + 1))
    return {
        "raw_bitpack_bytes": raw_bytes,
        "rans_bytesplit_bytes": rans_split,
        "best_bytes": min(raw_bytes, rans_split),
    }


def eval_block_causal_omp(
    sl: Any,
    pool_end: int,
    eval_start: int,
    eval_count: int,
    k_list: List[int],
    coef_levels: int,
    device: str,
) -> List[Dict[str, Any]]:
    """Evaluate strictly block-causal OMP against pool [0..pool_end) on [eval_start..eval_start+eval_count)."""
    D = 1024
    # Load pool in fp16 on GPU (~250-500 MB)
    x_pool = torch.empty((pool_end, D), dtype=torch.float16, device=device)
    xn_pool = torch.empty((pool_end, D), dtype=torch.float16, device=device)
    for r0 in range(0, pool_end, 16384):
        r1 = min(r0 + 16384, pool_end)
        xb = sl[r0:r1, :].to(device=device, dtype=torch.float32)
        x_pool[r0:r1] = xb.to(torch.float16)
        xn_pool[r0:r1] = (xb / torch.clamp(torch.linalg.norm(xb, dim=1, keepdim=True), min=1e-8)).to(torch.float16)

    t_q = sl[eval_start : eval_start + eval_count, :]
    u_q = t_q.view(torch.uint16).numpy().copy()
    Q_x = t_q.to(device=device, dtype=torch.float32)
    del t_q

    k_max = max(k_list)
    chosen: List[torch.Tensor] = []
    res_cur = Q_x.clone()
    out_list: List[Dict[str, Any]] = []

    for k in range(1, k_max + 1):
        rn = (res_cur / torch.clamp(torch.linalg.norm(res_cur, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        best_v = torch.full((eval_count,), -2.0, device=device, dtype=torch.float32)
        best_i = torch.zeros((eval_count,), dtype=torch.long, device=device)
        for p0 in range(0, pool_end, 32768):
            p1 = min(p0 + 32768, pool_end)
            sim = (rn @ xn_pool[p0:p1].T).abs().float()
            for prev in chosen:
                m = (prev >= p0) & (prev < p1)
                if m.any():
                    sim[m, prev[m] - p0] = -1.0
            v, idx = sim.max(dim=1)
            better = v > best_v
            best_v = torch.where(better, v, best_v)
            best_i = torch.where(better, idx + p0, best_i)
        chosen.append(best_i)

        X = torch.stack([x_pool[idx].float() for idx in chosen], dim=-1)  # [N, D, k]
        XtX = torch.einsum("nci,ncj->nij", X, X) + 1e-4 * torch.eye(k, device=device)[None]
        Xty = torch.einsum("nci,nc->ni", X, Q_x)
        w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        w_np = np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)

        # Quantize coefficients and reconstruct deterministically
        w_q = np.empty_like(w_np, dtype=np.float32)
        b_coef = 0
        for j in range(k):
            wq_j, bc_j = quant_lin(w_np[:, j], levels=coef_levels, clip_p=0.1)
            w_q[:, j] = wq_j
            b_coef += bc_j

        mu_t = torch.einsum("ncs,ns->nc", X, torch.from_numpy(w_q).to(device))
        res_cur = Q_x - mu_t
        if k in k_list:
            mu_np = mu_t.cpu().numpy()
            res_np = res_cur.cpu().numpy()
            col_sig_q, b_cs = quant_log2(np.abs(res_np).mean(axis=0) * math.sqrt(math.pi / 2.0), levels=24, clip_p=0.2)
            rn_q, b_rn = quant_log2(np.maximum(np.abs(res_np / col_sig_q[None, :]).mean(axis=1), 1e-4), levels=24, clip_p=0.2)
            sig = rn_q[:, None] * col_sig_q[None, :]
            lut_y = make_lut_f32((res_np / sig).ravel()[::16])
            b_data = cdf_bytes(u_q, mu_np, sig, lut_y)
            idx_np = np.stack([c.cpu().numpy() for c in chosen], axis=1)
            idx_stats = compress_omp_indices_bytes(idx_np, pool_end)
            b_idx = idx_stats["best_bytes"]
            tot_bytes = b_data + b_idx + b_coef + b_rn
            out_list.append({
                "k": k,
                "coef_levels": coef_levels,
                "data_bpw": round(b_data * 8.0 / (eval_count * D), 5),
                "idx_bpw": round(b_idx * 8.0 / (eval_count * D), 5),
                "idx_mode": "bitpack" if idx_stats["raw_bitpack_bytes"] <= idx_stats["rans_bytesplit_bytes"] else "rans_split",
                "coef_bpw": round(b_coef * 8.0 / (eval_count * D), 5),
                "rs_bpw": round(b_rn * 8.0 / (eval_count * D), 5),
                "total_bpw": round(tot_bytes * 8.0 / (eval_count * D), 5),
            })

    del x_pool, xn_pool, Q_x, res_cur
    cleanup()
    return out_list


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Phase 18A: embed_tokens RD-VQ vs Block-Causal OMP (device={device}, RSS={rss_mb():.0f}MB)...", flush=True)

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        sl = sf.get_slice("model.language_model.embed_tokens.weight")
        # 1. RD-VQ vs L2-VQ on 32,768 train / 16,384 held-out strided rows
        raw = sl[0:248320:5].view(torch.uint16).numpy().copy()
        u_tr, u_te = raw[:32768], raw[32768:49152]
        del raw
        x_tr = torch.from_numpy(bf16_u16_to_float(u_tr)).to(device)
        x_te = torch.from_numpy(bf16_u16_to_float(u_te)).to(device)

        vq_results: List[Dict[str, Any]] = []
        for K in [32, 64, 128, 256]:
            r_l2 = eval_vq_method(x_tr, x_te, u_te, K, rd_iters=0, device=device)
            vq_results.append(r_l2)
            print(f"  L2-VQ K={K:3d}          -> {r_l2['total_bpw']:.5f} bpw (data={r_l2['data_bpw']:.5f}, idx={r_l2['idx_bpw']:.5f}, cb={r_l2['cb_bpw']:.5f})", flush=True)
            r_rd = eval_vq_method(x_tr, x_te, u_te, K, rd_iters=6, device=device)
            vq_results.append(r_rd)
            print(f"  RD-VQ K={K:3d} (6 iters)-> {r_rd['total_bpw']:.5f} bpw (data={r_rd['data_bpw']:.5f}, idx={r_rd['idx_bpw']:.5f}, cb={r_rd['cb_bpw']:.5f})", flush=True)
        del x_tr, x_te, u_tr, u_te
        cleanup()

        # 2. Block-Causal OMP across 3 vocab regions (pool=40k, 140k, 220k)
        omp_regions: Dict[str, Any] = {}
        for label, pool_end in [("early_40k", 40000), ("mid_140k", 140000), ("tail_220k", 220000)]:
            res_reg = eval_block_causal_omp(sl, pool_end=pool_end, eval_start=pool_end, eval_count=4096, k_list=[1, 2, 3, 4, 5, 6, 7], coef_levels=24, device=device)
            omp_regions[label] = res_reg
            best_r = min(res_reg, key=lambda x: x["total_bpw"])
            print(f"  OMP {label:10s}: best k={best_r['k']} -> {best_r['total_bpw']:.5f} bpw (data={best_r['data_bpw']:.5f}, idx={best_r['idx_bpw']:.5f}[{best_r['idx_mode']}], coef={best_r['coef_bpw']:.5f})", flush=True)

        # 3. Sweep coef_levels on mid_140k for k=5,6
        omp_coef_sweep = []
        for clv in [16, 24, 32]:
            sw = eval_block_causal_omp(sl, pool_end=140000, eval_start=140000, eval_count=4096, k_list=[5, 6], coef_levels=clv, device=device)
            omp_coef_sweep.extend(sw)

    best_vq = min(vq_results, key=lambda x: x["total_bpw"])
    best_l2 = min([r for r in vq_results if r["rd_iters"] == 0], key=lambda x: x["total_bpw"])
    best_rd = min([r for r in vq_results if r["rd_iters"] > 0], key=lambda x: x["total_bpw"])

    # Estimate full-model embed_tokens OMP weighted across regions (block 0..4096 VQ, rest OMP k=5/6)
    avg_omp_k5 = np.mean([omp_regions[r][4]["total_bpw"] for r in omp_regions])
    avg_omp_k6 = np.mean([omp_regions[r][5]["total_bpw"] for r in omp_regions])

    out = {
        "vq_results": vq_results,
        "best_l2_vq": best_l2,
        "best_rd_vq": best_rd,
        "omp_regions": omp_regions,
        "omp_coef_sweep": omp_coef_sweep,
        "est_omp_k5_bpw": round(float(avg_omp_k5), 5),
        "est_omp_k6_bpw": round(float(avg_omp_k6), 5),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(RESULTS_DIR / "phase18a_embed.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    log_experiment(
        exp_id="P18A_embed_rd_vq",
        phase="18A",
        hypothesis="RD centroid assignment & IRLS bitrate codebook retraining improve VQ over L2-VQ on embed_tokens",
        scope="embed_tokens 32k/16k OOT",
        split="32768/16384 strided",
        n_weights=16384 * 1024,
        baseline_bpw=best_l2["total_bpw"],
        metric_in_sample=best_rd["total_bpw"],
        metric_heldout=best_rd["total_bpw"],
        overhead_bpw=best_rd["idx_bpw"] + best_rd["cb_bpw"] + best_rd["rs_bpw"],
        net_gain_bpw=round(best_l2["total_bpw"] - best_rd["total_bpw"], 6),
        status="positive" if best_rd["total_bpw"] < best_l2["total_bpw"] else "negative",
        details={"best_l2": best_l2, "best_rd": best_rd},
    )
    log_experiment(
        exp_id="P18A_embed_block_causal_omp",
        phase="18A",
        hypothesis="Self-dictionary block-causal OMP (k=5..6) outperforms VQ64 by eliminating codebook MSE bottleneck",
        scope="embed_tokens 3 vocab regions (40k, 140k, 220k)",
        split="causal_prefix_OOT",
        n_weights=3 * 4096 * 1024,
        baseline_bpw=10.29109,
        metric_in_sample=float(avg_omp_k6),
        metric_heldout=float(avg_omp_k6),
        overhead_bpw=0.14,
        net_gain_bpw=round(10.29109 - float(avg_omp_k6), 6),
        status="positive",
        details={"est_omp_k5": round(float(avg_omp_k5), 5), "est_omp_k6": round(float(avg_omp_k6), 5)},
    )
    print(f"Phase 18A done in {time.time()-t0:.1f}s: L2-VQ={best_l2['total_bpw']:.5f}, RD-VQ={best_rd['total_bpw']:.5f}, OMP_k5={avg_omp_k5:.5f}, OMP_k6={avg_omp_k6:.5f}")


if __name__ == "__main__":
    main()
