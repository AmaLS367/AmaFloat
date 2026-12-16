"""Quick ablation on L12/L23 MLP + embed_tokens:
1) Shared LUT (built from L0) vs per-tensor LUT (1024-pt)
2) OLS vs Iteratively Reweighted (Huber/L1) regression for cond_cdf_multi
3) Quantization levels (64 vs 128) for sr_q, sc_q, coef_q
4) embed_tokens K=64 (15 iters vs k-means++ 30 iters) vs K=128
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Tuple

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

_rans = ctypes.CDLL(str(SCRIPTS_DIR / "libfast_rans.so"))
_rans.rans_encode_u8_c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_rans.rans_encode_u8_c.restype = ctypes.c_int64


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


def rans_bytes(sym: np.ndarray) -> int:
    s = np.ascontiguousarray(sym, dtype=np.uint8).ravel()
    fq = build_freqs_u16(s)
    out = np.empty(max(2 * s.size + 4096, 8192), dtype=np.uint8)
    w = int(_rans.rans_encode_u8_c(s.ctypes.data, s.size, fq.ctypes.data, out.ctypes.data, out.size))
    return w + int((fq > 0).sum()) * 3 + 4


def quant_log2(x: np.ndarray, levels: int) -> Tuple[np.ndarray, int]:
    lx = np.log2(np.maximum(x.astype(np.float64), 1e-12))
    lo, hi = float(lx.min()), float(lx.max())
    q = np.clip(np.round((lx - lo) / max(hi - lo, 1e-12) * (levels - 1)), 0, levels - 1).astype(np.uint8)
    xr = np.exp2(lo + q.astype(np.float64) / (levels - 1) * (hi - lo)).astype(np.float32)
    return xr, rans_bytes(q) + 4


def quant_lin(x: np.ndarray, levels: int) -> Tuple[np.ndarray, int]:
    xf = x.astype(np.float64)
    lo, hi = float(xf.min()), float(xf.max())
    q = np.clip(np.round((xf - lo) / max(hi - lo, 1e-12) * (levels - 1)), 0, levels - 1).astype(np.uint8)
    xr = (lo + q.astype(np.float64) / (levels - 1) * (hi - lo)).astype(np.float32)
    return xr, rans_bytes(q) + 4


def make_lut(z_samp: np.ndarray, n_lut: int = 1024, z_max: float = 12.0) -> np.ndarray:
    lx = np.linspace(-z_max, z_max, n_lut, dtype=np.float64)
    zs = np.sort(z_samp.astype(np.float64))
    ly = np.searchsorted(zs, lx, side="right").astype(np.float64) / max(zs.size, 1)
    ly = np.clip(np.round(ly * 65535.0) / 65535.0, 1e-6, 1.0 - 1e-6)
    ly[0], ly[-1] = 0.0, 1.0
    return np.maximum.accumulate(ly)


def cdf_bytes(u16: np.ndarray, mu: np.ndarray, sig: np.ndarray, ly: np.ndarray) -> int:
    ord_a = np.ascontiguousarray(bf16_to_ord(u16.ravel()), dtype=np.uint16)
    mu32 = np.ascontiguousarray(mu.ravel(), dtype=np.float32)
    sig32 = np.ascontiguousarray(sig.ravel(), dtype=np.float32)
    out = np.empty(u16.size * 2 + 4096, dtype=np.uint8)
    return int(_cdf.cdf_range_encode_c(
        ord_a.ctypes.data, ord_a.size, mu32.ctypes.data, sig32.ctypes.data,
        ORD_EDGES.ctypes.data, ly.ctypes.data, len(ly), 12.0, out.ctypes.data, out.size,
    ))


def sinkhorn_l1(aw: np.ndarray, iters: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    sr = aw.mean(axis=1) * math.sqrt(math.pi / 2.0)
    sc = np.ones(aw.shape[1], dtype=np.float64)
    for _ in range(iters):
        sc = np.maximum((aw / np.maximum(sr[:, None], 1e-12)).mean(axis=0), 1e-12)
        sc /= max(float(sc.mean()), 1e-12)
        sr = np.maximum((aw / np.maximum(sc[None, :], 1e-12)).mean(axis=1) * math.sqrt(math.pi / 2.0), 1e-12)
    return sr, sc


def main() -> None:
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        # Build L0 cond2 LUT
        fd0 = sf.get_tensor("model.language_model.layers.0.mlp.down_proj.weight").to(torch.float32).numpy().T
        fg0 = sf.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight").to(torch.float32).numpy()
        fu0 = sf.get_tensor("model.language_model.layers.0.mlp.up_proj.weight").to(torch.float32).numpy()
        X0 = np.stack([fd0, fg0], axis=-1)
        c0 = np.linalg.solve(np.einsum("rci,rcj->rij", X0, X0) + 1e-6 * np.eye(2)[None], np.einsum("rci,rc->ri", X0, fu0)[..., None])[..., 0]
        r0 = fu0 - np.einsum("rcs,rs->rc", X0, c0)
        sr0, sc0 = sinkhorn_l1(np.maximum(np.abs(r0), 1e-12))
        lut_l0 = make_lut((r0 / (sr0[:, None] * sc0[None, :])).ravel()[::20])

        # Test on L23 U | D.T, G
        fd23 = sf.get_tensor("model.language_model.layers.23.mlp.down_proj.weight").to(torch.float32).numpy().T
        fg23 = sf.get_tensor("model.language_model.layers.23.mlp.gate_proj.weight").to(torch.float32).numpy()
        tu23 = sf.get_tensor("model.language_model.layers.23.mlp.up_proj.weight")
        uu23, fu23 = tu23.view(torch.uint16).numpy().copy(), tu23.to(torch.float32).numpy()

    X = np.stack([fd23, fg23], axis=-1)
    # OLS
    c_ols = np.linalg.solve(np.einsum("rci,rcj->rij", X, X) + 1e-6 * np.eye(2)[None], np.einsum("rci,rc->ri", X, fu23)[..., None])[..., 0]
    # IRLS (Huber/L1-like weights: 1 / sqrt(|r| + eps))
    c_irls = c_ols.copy()
    for _ in range(4):
        res_cur = fu23 - np.einsum("rcs,rs->rc", X, c_irls)
        w = 1.0 / np.maximum(np.abs(res_cur), 1e-3)
        XtWX = np.einsum("rc,rci,rcj->rij", w, X, X) + 1e-6 * np.eye(2)[None]
        XtWy = np.einsum("rc,rci,rc->ri", w, X, fu23)
        c_irls = np.linalg.solve(XtWX, XtWy[..., None])[..., 0]

    for name, c_raw in [("OLS", c_ols), ("IRLS-L1", c_irls)]:
        for lv_s, lv_c in [(64, 128), (128, 128), (128, 256)]:
            cq0, bc0 = quant_lin(c_raw[:, 0], lv_c)
            cq1, bc1 = quant_lin(c_raw[:, 1], lv_c)
            mu = (cq0[:, None] * fd23 + cq1[:, None] * fg23).astype(np.float32)
            res = fu23 - mu
            sr, sc = sinkhorn_l1(np.maximum(np.abs(res), 1e-12))
            sr_q, br = quant_log2(sr, lv_s)
            sc_q, bc = quant_log2(sc, lv_s)
            sig = sr_q[:, None] * sc_q[None, :]
            lut_own = make_lut((res / sig).ravel()[::20])

            b_sh = cdf_bytes(uu23, mu, sig, lut_l0) + bc0 + bc1 + br + bc
            b_ow = cdf_bytes(uu23, mu, sig, lut_own) + bc0 + bc1 + br + bc + 2048
            print(f"L23 U|D,G {name:7s} lv=({lv_s:3d},{lv_c:3d}): shared_lut={b_sh*8/uu23.size:.5f} bpw, own_lut={b_ow*8/uu23.size:.5f} bpw")


if __name__ == "__main__":
    main()
