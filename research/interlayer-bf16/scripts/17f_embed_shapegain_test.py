"""Quick test of Shape-Gain VQ (row-normalized VQ with K=64, 128, 256, 512 + quantized row gain) on embed_tokens."""
from __future__ import annotations

import math
import time
import numpy as np
import torch
from safetensors import safe_open

from common import MODEL_PATH, bf16_u16_to_float, cleanup, ord_to_bf16

Z_MAX = 12.0
N_LUT = 1024


def build_edges():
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
    a_u = np.zeros(65536, dtype=np.float64)
    b_u = np.zeros(65536, dtype=np.float64)
    a_u[u] = edges[:-1]
    b_u[u] = edges[1:]
    return a_u, b_u


A_EDGE, B_EDGE = build_edges()


def exact_cdf_bpw(u_true: np.ndarray, mu: np.ndarray, sig: np.ndarray, z_samp: np.ndarray) -> float:
    lx = np.linspace(-Z_MAX, Z_MAX, N_LUT, dtype=np.float64)
    zs = np.sort(z_samp.ravel())
    ly = np.searchsorted(zs, lx, side="right").astype(np.float64) / max(zs.size, 1)
    ly = np.clip(ly, 1e-6, 1.0 - 1e-6)
    ly[0], ly[-1] = 0.0, 1.0
    ut = u_true.ravel().astype(np.int64)
    za = (A_EDGE[ut] - mu.ravel()) / np.maximum(sig.ravel(), 1e-12)
    zb = (B_EDGE[ut] - mu.ravel()) / np.maximum(sig.ravel(), 1e-12)
    p = np.maximum(np.interp(zb, lx, ly, 0.0, 1.0) - np.interp(za, lx, ly, 0.0, 1.0), 1e-7)
    return float(-np.mean(np.log2(p)))


def quant_log2(x: np.ndarray, levels: int = 64):
    lx = np.log2(np.maximum(x.astype(np.float64), 1e-12))
    lo, hi = float(lx.min()), float(lx.max())
    q = np.clip(np.round((lx - lo) / max(hi - lo, 1e-12) * (levels - 1)), 0, levels - 1).astype(np.uint8)
    xr = np.exp2(lo + q.astype(np.float64) / (levels - 1) * (hi - lo))
    _, cnt = np.unique(q, return_counts=True)
    p = cnt / cnt.sum()
    ent_b = float(-np.sum(cnt * np.log2(p))) / 8.0 + len(cnt) * 4.0
    return xr, ent_b


def ent_bytes(q: np.ndarray) -> float:
    vals, cnt = np.unique(q.ravel(), return_counts=True)
    p = cnt / cnt.sum()
    return float(-np.sum(cnt * np.log2(p))) / 8.0 + len(vals) * 4.0


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        sl = sf.get_slice("model.language_model.embed_tokens.weight")
        raw = sl[0:248320:5].view(torch.uint16).numpy().copy()
    n_tr, n_te, D = 32000, 16000, 1024
    u_tr, u_te = raw[:n_tr], raw[n_tr : n_tr + n_te]
    del raw
    x_tr = bf16_u16_to_float(u_tr).astype(np.float32)
    x_te = bf16_u16_to_float(u_te).astype(np.float32)

    # Normalize each row by L2 norm for Shape-Gain VQ
    g_tr = np.maximum(np.sqrt(np.mean(x_tr ** 2, axis=1)), 1e-6)
    g_te_raw = np.maximum(np.sqrt(np.mean(x_te ** 2, axis=1)), 1e-6)
    g_te_q, g_bytes = quant_log2(g_te_raw, levels=64)
    xn_tr = torch.from_numpy(x_tr / g_tr[:, None]).to(device)
    xn_te = torch.from_numpy(x_te / g_te_q.astype(np.float32)[:, None]).to(device)

    for K in [64, 128, 256, 512]:
        torch.manual_seed(42)
        c = xn_tr[:K].clone()
        for _ in range(20):
            d = torch.cdist(xn_tr, c)
            a = torch.argmin(d, dim=1)
            nc = torch.zeros_like(c)
            nc.index_add_(0, a, xn_tr)
            cnt = torch.bincount(a, minlength=K).clamp(min=1).unsqueeze(1).float()
            c = nc / cnt
            # Re-normalize centroids to unit RMS
            c = c / torch.clamp(torch.sqrt((c ** 2).mean(dim=1, keepdim=True)), min=1e-6)

        a_tr = torch.argmin(torch.cdist(xn_tr, c), dim=1).cpu().numpy()
        a_te = torch.argmin(torch.cdist(xn_te, c), dim=1).cpu().numpy()
        c_np = c.cpu().numpy()
        mu_tr = g_tr[:, None] * c_np[a_tr]
        mu_te = g_te_q.astype(np.float32)[:, None] * c_np[a_te]
        res_tr = x_tr - mu_tr
        res_te = x_te - mu_te

        col_sig = np.maximum(np.abs(res_tr).mean(axis=0) * math.sqrt(math.pi / 2.0), 1e-6)
        rs_tr = np.maximum(np.abs(res_tr / col_sig[None, :]).mean(axis=1), 1e-4)
        rs_te, rs_bytes = quant_log2(np.maximum(np.abs(res_te / col_sig[None, :]).mean(axis=1), 1e-4), levels=64)
        z_samp = (res_tr / (col_sig[None, :] * rs_tr[:, None])).ravel()[::32]

        data_bpw = exact_cdf_bpw(u_te, mu_te, col_sig[None, :] * rs_te[:, None], z_samp)
        idx_bpw = (ent_bytes(a_te) * 8.0) / (n_te * D)
        g_bpw = (g_bytes * 8.0) / (n_te * D)
        rs_bpw = (rs_bytes * 8.0) / (n_te * D)
        cb_bpw = ((K * D + D + N_LUT) * 2 * 8.0) / (248320 * D)
        tot = data_bpw + idx_bpw + g_bpw + rs_bpw + cb_bpw
        print(f"Shape-Gain VQ K={K:3d} -> total={tot:.6f} (data={data_bpw:.5f}, idx={idx_bpw:.5f}, g={g_bpw:.5f}, rs={rs_bpw:.5f}, cb={cb_bpw:.5f})")


if __name__ == "__main__":
    main()
