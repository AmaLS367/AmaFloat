"""Quick targeted ablation on Layer 12 MLP (D->G->U) and embed_tokens:
1) Alternating Sinkhorn L1 dual-scaling (0 extra metadata)
2) Heteroscedastic sigma_rc = base_sig * (1 + sum_s beta_s * |X_s|/rms_s) (exact OOT, 2-4 bytes overhead)
3) Z_MAX sweep (6, 8, 12) & N_LUT (1024, 2048, 4096)
4) Shape-Gain VQ on embed_tokens (row L1/L2 normalize -> VQ K=64, 128, 256, 512 -> mu = g_i * C[idx])
"""
from __future__ import annotations

import ctypes
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import MODEL_PATH, bf16_to_ord, bf16_u16_to_float, ord_to_bf16

SCRIPTS_DIR = Path(__file__).parent
_cdf = ctypes.CDLL(str(SCRIPTS_DIR / "libfast_cdf_coder.so"))
_cdf.cdf_range_encode_c.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
    ctypes.c_void_p, ctypes.c_size_t,
]
_cdf.cdf_range_encode_c.restype = ctypes.c_int64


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
    return np.ascontiguousarray(edges)


ORD_EDGES = build_ord_edges()


def quant_u8_log2_sim(x: np.ndarray, levels: int = 64) -> np.ndarray:
    lx = np.log2(np.maximum(x.astype(np.float64), 1e-12))
    lo, hi = float(lx.min()), float(lx.max())
    if hi <= lo + 1e-12:
        return np.full_like(x, np.exp2(lo), dtype=np.float32)
    q = np.clip(np.round((lx - lo) / (hi - lo) * (levels - 1)), 0, levels - 1)
    return np.exp2(lo + q / (levels - 1) * (hi - lo)).astype(np.float32)


def sinkhorn_l1_scales(aw: np.ndarray, iters: int = 5) -> Tuple[np.ndarray, np.ndarray, float]:
    sr = aw.mean(axis=1) * math.sqrt(math.pi / 2.0)
    sc = np.ones(aw.shape[1], dtype=np.float64)
    for _ in range(iters):
        sc = np.maximum((aw / np.maximum(sr[:, None], 1e-12)).mean(axis=0), 1e-12)
        sc /= max(float(sc.mean()), 1e-12)
        sr = np.maximum((aw / np.maximum(sc[None, :], 1e-12)).mean(axis=1) * math.sqrt(math.pi / 2.0), 1e-12)
    sr_q = quant_u8_log2_sim(sr, 64)
    sc_q = quant_u8_log2_sim(sc, 64)
    return sr_q, sc_q, float(np.float16(1.0))


def test_cdf_bytes(u16: np.ndarray, mu: np.ndarray, sig: np.ndarray, z_samp: np.ndarray, n_lut: int, z_max: float) -> float:
    lx = np.linspace(-z_max, z_max, n_lut, dtype=np.float64)
    zs = np.sort(z_samp.astype(np.float64))
    ly = np.searchsorted(zs, lx, side="right").astype(np.float64) / max(zs.size, 1)
    ly = np.clip(np.round(ly * 65535.0) / 65535.0, 1e-6, 1.0 - 1e-6)
    ly[0], ly[-1] = 0.0, 1.0
    ly = np.maximum.accumulate(ly)

    ord_a = np.ascontiguousarray(bf16_to_ord(u16.ravel()), dtype=np.uint16)
    mu32 = np.ascontiguousarray(mu.ravel(), dtype=np.float32)
    sig32 = np.ascontiguousarray(sig.ravel(), dtype=np.float32)
    out = np.empty(u16.size * 2 + 4096, dtype=np.uint8)
    wb = _cdf.cdf_range_encode_c(
        ord_a.ctypes.data, ord_a.size, mu32.ctypes.data, sig32.ctypes.data,
        ORD_EDGES.ctypes.data, ly.ctypes.data, n_lut, z_max, out.ctypes.data, out.size,
    )
    return float(wb * 8.0 / u16.size)


def main() -> None:
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        td = sf.get_tensor("model.language_model.layers.12.mlp.down_proj.weight")
        ud_T, fd_T = td.view(torch.uint16).numpy().T.copy(), td.to(torch.float32).numpy().T
        tg = sf.get_tensor("model.language_model.layers.12.mlp.gate_proj.weight")
        ug, fg = tg.view(torch.uint16).numpy().copy(), tg.to(torch.float32).numpy()
        tu = sf.get_tensor("model.language_model.layers.12.mlp.up_proj.weight")
        uu, fu = tu.view(torch.uint16).numpy().copy(), tu.to(torch.float32).numpy()

    # Test 1: Down.T (univariate) baseline vs Sinkhorn vs Z_MAX/N_LUT
    aw = np.maximum(np.abs(fd_T), 1e-12)
    sr1 = quant_u8_log2_sim(aw.mean(axis=1) * math.sqrt(math.pi / 2.0))
    sc1 = quant_u8_log2_sim(aw.mean(axis=0))
    sig1 = (sr1[:, None] * sc1[None, :]) / float(np.float16(aw.mean()))
    zs1 = (fd_T / sig1).ravel()[::15]
    print(f"L12.down_proj.T baseline (N=1024, Z=12): {test_cdf_bytes(ud_T, np.zeros_like(fd_T), sig1, zs1, 1024, 12.0):.5f} bpw")

    sr_s, sc_s, _ = sinkhorn_l1_scales(aw, iters=6)
    sig_s = sr_s[:, None] * sc_s[None, :]
    zs_s = (fd_T / sig_s).ravel()[::15]
    for nl in [1024, 2048, 4096]:
        for zm in [6.0, 8.0, 12.0]:
            print(f"  Sinkhorn N={nl:4d} Z={zm:4.1f}: {test_cdf_bytes(ud_T, np.zeros_like(fd_T), sig_s, zs_s, nl, zm):.5f} bpw")

    # Test 2: U | D.T, G with Sinkhorn + Heteroscedastic |D.T| and |G|
    X = np.stack([fd_T, fg], axis=-1)
    XtX = np.einsum("rci,rcj->rij", X, X) + 1e-6 * np.eye(2)[None, :, :]
    Xty = np.einsum("rci,rc->ri", X, fu)
    coef = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    mu_u = np.einsum("rcs,rs->rc", X, coef).astype(np.float32)
    res_u = fu - mu_u
    aw_u = np.maximum(np.abs(res_u), 1e-12)

    sr1u = quant_u8_log2_sim(aw_u.mean(axis=1) * math.sqrt(math.pi / 2.0))
    sc1u = quant_u8_log2_sim(aw_u.mean(axis=0))
    sig1u = (sr1u[:, None] * sc1u[None, :]) / float(np.float16(aw_u.mean()))
    print(f"\nL12.up_proj | D,G baseline (N=1024, Z=12): {test_cdf_bytes(uu, mu_u, sig1u, (res_u/sig1u).ravel()[::15], 1024, 12.0):.5f} bpw")

    sr_su, sc_su, _ = sinkhorn_l1_scales(aw_u, iters=6)
    sig_su = sr_su[:, None] * sc_su[None, :]
    print(f"  Sinkhorn only:                           {test_cdf_bytes(uu, mu_u, sig_su, (res_u/sig_su).ravel()[::15], 1024, 12.0):.5f} bpw")

    # Heteroscedastic factor from normalized |D.T| and |G| (OOT on half cols -> eval on other half)
    nD = np.abs(fd_T) / np.maximum(np.mean(np.abs(fd_T), axis=1, keepdims=True), 1e-12)
    nG = np.abs(fg) / np.maximum(np.mean(np.abs(fg), axis=1, keepdims=True), 1e-12)
    # Fit on even cols, test on all
    y_norm = np.abs(res_u[:, ::2]) / np.maximum(sig_su[:, ::2], 1e-12)
    A = np.stack([np.ones_like(y_norm), nD[:, ::2] - 1.0, nG[:, ::2] - 1.0], axis=-1).reshape(-1, 3)
    b_het, _, _, _ = np.linalg.lstsq(A, y_norm.ravel(), rcond=None)
    print(f"  Heteroscedastic coeffs (1 + b1*(|D|-1) + b2*(|G|-1)): {b_het}")
    for scale_b in [0.5, 1.0, 1.5]:
        mult = np.clip(1.0 + scale_b * (b_het[1] * (nD - 1.0) + b_het[2] * (nG - 1.0)), 0.35, 4.0).astype(np.float32)
        sig_het = sig_su * mult
        # Re-normalize row scale so median/mean |res/sig_het| matches
        zs_h = (res_u / sig_het).ravel()[::15]
        print(f"  Sinkhorn + Het (scale={scale_b:.1f}):             {test_cdf_bytes(uu, mu_u, sig_het, zs_h, 1024, 12.0):.5f} bpw")


if __name__ == "__main__":
    main()
