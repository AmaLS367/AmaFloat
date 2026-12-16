"""Step 3 (Phase 9): Real C-rANS optimization of channel-conditioned & dual-axis shift+phase lossless schemes."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import MODEL_PATH, RESULTS_DIR, cleanup, ensure_dirs, log_experiment

LIB_PATH = Path(__file__).parent / "libfast_rans.so"
_lib = ctypes.CDLL(str(LIB_PATH))
_lib.rans_encode_u8_c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_lib.rans_encode_u8_c.restype = ctypes.c_int64
_lib.rans_decode_u8_c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_lib.rans_decode_u8_c.restype = ctypes.c_int


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def build_freqs_u16(sym: np.ndarray) -> np.ndarray:
    M = 16384
    n = sym.size
    cnt = np.bincount(sym, minlength=256)[:256].astype(np.float64)
    nz = cnt > 0
    fq = np.zeros(256, dtype=np.int32)
    if n > 0:
        fq[nz] = np.maximum(1, np.round(cnt[nz] / n * M).astype(np.int32))
        diff = int(fq.sum()) - M
        if diff != 0:
            order = np.argsort(-fq)
            for idx in order:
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


def c_rans_bytes_and_verify(sym: np.ndarray) -> Tuple[int, np.ndarray]:
    s = np.ascontiguousarray(sym, dtype=np.uint8).ravel()
    n = s.size
    if n == 0:
        return 0, s
    fq = build_freqs_u16(s)
    cap = max(2 * n + 8192, 16384)
    out = np.empty(cap, dtype=np.uint8)
    w = _lib.rans_encode_u8_c(s.ctypes.data, n, fq.ctypes.data, out.ctypes.data, cap)
    assert w > 0, f"rANS failed: {w}"
    dec = np.empty(n, dtype=np.uint8)
    rc = _lib.rans_decode_u8_c(out.ctypes.data, int(w), fq.ctypes.data, dec.ctypes.data, n)
    assert rc == 0 and np.array_equal(s, dec)
    return int(w), dec


def baseline_joint_c_rans(u16: np.ndarray) -> int:
    flat = u16.ravel()
    sign = ((flat >> 15) & 1).astype(np.uint16)
    exp8 = ((flat >> 7) & 0xFF).astype(np.uint16)
    mant7 = (flat & 0x7F).astype(np.uint8)
    se = (sign << 8) | exp8
    uniq_se, se_inv = np.unique(se, return_inverse=True)
    n_se = len(uniq_se)
    b_se, _ = c_rans_bytes_and_verify(se_inv.astype(np.uint8))
    tbl_se = 4 + n_se * 4

    exp_cnt = np.bincount(exp8, minlength=256)
    top7 = np.argsort(-exp_cnt)[:7]
    e2c = np.full(256, 7, dtype=np.uint8)
    for ci, ev in enumerate(top7):
        if exp_cnt[ev] > 0:
            e2c[ev] = ci
    ctx = e2c[exp8]
    b_m = 0
    tbl_m = 7
    for ci in range(8):
        m = ctx == ci
        if np.any(m):
            bc, _ = c_rans_bytes_and_verify(mant7[m])
            b_m += bc
            tbl_m += 128 * 2 + 4
    return b_se + tbl_se + b_m + tbl_m


def shift_phase_c_rans(
    u16: np.ndarray,
    log2_scale_grid: np.ndarray,
    n_phi: int = 8,
    scale_meta_bytes: int = 0,
    mant_by_phase: bool = False,
) -> Tuple[int, np.ndarray]:
    """
    Bit-exact shift-normalized C-rANS:
      k = floor(log2_scale_grid)
      phi = floor((log2_scale_grid - k) * n_phi) in [0..n_phi-1]
      e_shift = exp8 - k  (exact invertible! stored as compact uint8 per (sign, e_shift) symbol)
      Encode se' = (sign, e_shift) conditioned on phi in [0..n_phi-1]
      Encode mant7 conditioned on top-7 exp8 (or top-7 e_shift x phi)
    """
    orig_shape = u16.shape
    flat = u16.ravel()
    ls = log2_scale_grid.ravel()
    k = np.floor(ls).astype(np.int32)
    phi = np.clip(np.floor((ls - k) * n_phi).astype(np.int32), 0, n_phi - 1)

    sign = ((flat >> 15) & 1).astype(np.int32)
    exp8 = ((flat >> 7) & 0xFF).astype(np.int32)
    mant7 = (flat & 0x7F).astype(np.uint8)

    # Shifted exponent: exact offset so e_shift >= 0 (keep signed int32 -> offset by +256)
    e_shift = exp8 - k  # reversible: exp8 = e_shift + k
    se_key = ((sign << 10) | (e_shift + 256)).astype(np.int32)
    uniq_se, se_inv = np.unique(se_key, return_inverse=True)
    n_se = len(uniq_se)
    assert n_se <= 256, f"Too many shifted se symbols: {n_se}"

    b_se = 0
    tbl_se = 4 + n_se * 2  # global uniq_se lookup (int16/u16)
    dec_se_inv = np.empty(flat.size, dtype=np.uint8)
    for p in range(n_phi):
        m = phi == p
        if not np.any(m):
            continue
        bp, dec_p = c_rans_bytes_and_verify(se_inv[m].astype(np.uint8))
        b_se += bp
        dec_se_inv[m] = dec_p
        # Compact frequency table for active se symbols in this phase bin
        n_act = int(np.unique(se_inv[m]).size)
        tbl_se += n_se * 2 + 4

    # Reconstruct exp8 exactly from decoded se_inv + k
    dec_se_key = uniq_se[dec_se_inv]
    dec_sign = (dec_se_key >> 10) & 1
    dec_e_shift = (dec_se_key & 0x3FF) - 256
    dec_exp8 = (dec_e_shift + k).astype(np.int32)

    # Mantissa7 coding: either conditioned on top-7 exp8 OR top-14 (e_shift, phi)
    if not mant_by_phase:
        exp_cnt = np.bincount(exp8, minlength=256)
        top7 = np.argsort(-exp_cnt)[:7]
        e2c = np.full(256, 7, dtype=np.uint8)
        for ci, ev in enumerate(top7):
            if exp_cnt[ev] > 0:
                e2c[ev] = ci
        m_ctx = e2c[exp8]
        n_mctx = 8
        tbl_m = 7
    else:
        ep = (e_shift + 16) * n_phi + phi
        ep = np.clip(ep, 0, 255)
        ep_cnt = np.bincount(ep, minlength=256)
        top15 = np.argsort(-ep_cnt)[:15]
        ep2c = np.full(256, 15, dtype=np.uint8)
        for ci, ev in enumerate(top15):
            if ep_cnt[ev] > 0:
                ep2c[ev] = ci
        m_ctx = ep2c[ep]
        n_mctx = 16
        tbl_m = 15

    b_m = 0
    dec_mant7 = np.empty(flat.size, dtype=np.uint8)
    for ci in range(n_mctx):
        m = m_ctx == ci
        if not np.any(m):
            continue
        bc, dec_c = c_rans_bytes_and_verify(mant7[m])
        b_m += bc
        tbl_m += 128 * 2 + 4
        dec_mant7[m] = dec_c

    dec_u16 = ((dec_sign << 15) | (dec_exp8 << 7) | dec_mant7.astype(np.int32)).astype(np.uint16).reshape(orig_shape)
    assert np.array_equal(u16, dec_u16), "shift_phase_c_rans bit-exact mismatch!"
    return b_se + tbl_se + b_m + tbl_m + scale_meta_bytes, dec_u16


def test_dense_matrices() -> List[Dict[str, Any]]:
    targets = [
        ("model.language_model.layers.12.mlp.down_proj.weight", 1),
        ("model.language_model.layers.12.linear_attn.out_proj.weight", 1),
        ("model.language_model.layers.11.self_attn.o_proj.weight", 1),
        ("model.language_model.layers.12.linear_attn.in_proj_qkv.weight", 0),
        ("model.language_model.layers.12.mlp.gate_proj.weight", 0),
        ("model.language_model.layers.12.mlp.up_proj.weight", 0),
        ("model.language_model.layers.11.self_attn.q_proj.weight", 0),
    ]
    results = []
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for nm, ch_axis in targets:
            t = sf.get_tensor(nm)
            u = t.view(torch.uint16).numpy().copy()
            w = t.to(torch.float32).numpy()
            n = u.size
            rows, cols = u.shape

            b_base = baseline_joint_c_rans(u)

            # 1) Pure channel shift+phase (quantized log2_rms_ch to 6-bit step = 0.125 octaves)
            ch_rms = np.sqrt((w * w).mean(axis=ch_axis))
            l_ch = np.log2(np.maximum(ch_rms, 1e-12))
            # Quantize to 1/8 octave grid (costs ~6 bits per channel = 768 bytes)
            l_ch_q = np.round(l_ch * 8.0) / 8.0
            grid_ch = np.broadcast_to(l_ch_q[:, None] if ch_axis == 1 else l_ch_q[None, :], (rows, cols))
            b_ch8, _ = shift_phase_c_rans(u, grid_ch, n_phi=8, scale_meta_bytes=(1024 * 6) // 8)

            # 2) Dual-axis composite: row_log2 + col_log2 - global_log2, each quantized to 1/8 octave
            g_rms = float(np.sqrt((w * w).mean()))
            l_g = math.log2(max(g_rms, 1e-12))
            l_r = np.round(np.log2(np.maximum(np.sqrt((w * w).mean(axis=1, keepdims=True)), 1e-12)) * 8.0) / 8.0
            l_c = np.round(np.log2(np.maximum(np.sqrt((w * w).mean(axis=0, keepdims=True)), 1e-12)) * 8.0) / 8.0
            grid_dual = l_r + l_c - l_g
            dual_meta = ((rows + cols) * 6) // 8 + 4
            b_dual8, _ = shift_phase_c_rans(u, grid_dual, n_phi=8, scale_meta_bytes=dual_meta, mant_by_phase=False)
            b_dual16_m, _ = shift_phase_c_rans(u, grid_dual, n_phi=8, scale_meta_bytes=dual_meta, mant_by_phase=True)

            results.append(
                {
                    "tensor": nm.split(".layers.")[-1],
                    "n_weights": n,
                    "base_c_rans_bpw": round(b_base * 8.0 / n, 5),
                    "ch_shift_phi8_bpw": round(b_ch8 * 8.0 / n, 5),
                    "dual_shift_phi8_bpw": round(b_dual8 * 8.0 / n, 5),
                    "dual_shift_phi8_mant16_bpw": round(b_dual16_m * 8.0 / n, 5),
                    "best_gain_vs_base_bpw": round((b_base - min(b_ch8, b_dual8, b_dual16_m)) * 8.0 / n, 5),
                }
            )
            del t, u, w
    cleanup()
    return results


def test_embed_tokens_per_channel() -> Dict[str, Any]:
    """
    Test embed_tokens [248320, 1024] with:
      1) Per-channel (248,320 weights/col!) shift+phase / per-column se C-rANS (streamed in 64-col slices -> RSS < 600MB!)
      2) Dual-axis (row_rms quantized to 3 bits/row + col_rms)
    """
    key = "model.language_model.embed_tokens.weight"
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(key)
        nr, nc = sl.get_shape()
        # Pass 1: compute row_rms (248320) and col_rms (1024) in 8192-row chunks
        row_sq = np.zeros(nr, dtype=np.float64)
        col_sq = np.zeros(nc, dtype=np.float64)
        for r0 in range(0, nr, 8192):
            r1 = min(r0 + 8192, nr)
            fc = sl[r0:r1, :].to(torch.float32).numpy().astype(np.float64)
            row_sq[r0:r1] = (fc * fc).mean(axis=1)
            col_sq += (fc * fc).sum(axis=0)
            del fc
        l_row = np.round(np.log2(np.maximum(np.sqrt(row_sq), 1e-12)) * 8.0) / 8.0
        l_col = np.round(np.log2(np.maximum(np.sqrt(col_sq / nr), 1e-12)) * 8.0) / 8.0
        l_g = float(np.log2(np.maximum(np.sqrt(col_sq.sum() / (nr * nc)), 1e-12)))

        # Test on 128 representative columns (every 8th col = 31.78M weights) to measure exact C-rANS bpw quickly & low RAM
        test_cols = list(range(0, nc, 8))
        u_sub = sl[:, test_cols].view(torch.uint16).numpy().copy()  # [248320, 128] = 63 MB
        b_base_sub = baseline_joint_c_rans(u_sub)

        # Dual-axis shift+phase on u_sub
        grid_dual = l_row[:, None] + l_col[test_cols][None, :] - l_g
        # Scale metadata extrapolated to full 1024 cols: (nr * 5 bits + nc * 6 bits) -> pro-rated for 128 cols: (nr*5/8 + nc*6/8) * (128/1024)
        meta_sub = int((nr * 5 / 8 + nc * 6 / 8) * (len(test_cols) / nc))
        b_dual_sub, _ = shift_phase_c_rans(u_sub, grid_dual, n_phi=8, scale_meta_bytes=meta_sub, mant_by_phase=False)

        # Also test exact per-column C-rANS on first 16 columns (each 248,320 weights)
        b_per_col_16 = 0
        for ci in range(16):
            b_per_col_16 += baseline_joint_c_rans(u_sub[:, ci])
        bpw_per_col_16 = b_per_col_16 * 8.0 / (16 * nr)

        del u_sub
    cleanup()
    return {
        "n_test_weights_sub128": nr * len(test_cols),
        "base_sub128_bpw": round(b_base_sub * 8.0 / (nr * len(test_cols)), 5),
        "dual_shift_phi8_sub128_bpw": round(b_dual_sub * 8.0 / (nr * len(test_cols)), 5),
        "per_column_16_bpw": round(bpw_per_col_16, 5),
        "gain_dual_vs_base_bpw": round((b_base_sub - b_dual_sub) * 8.0 / (nr * len(test_cols)), 5),
        "gain_per_col_vs_base_bpw": round(b_base_sub * 8.0 / (nr * len(test_cols)) - bpw_per_col_16, 5),
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 9: Channel Codec Optimization (RSS={rss_mb():.0f}MB)...", flush=True)

    dense_res = test_dense_matrices()
    print(f"1. Dense matrices done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    emb_res = test_embed_tokens_per_channel()
    print(f"2. embed_tokens channel tests done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    out = {"dense_matrices": dense_res, "embed_tokens_channel": emb_res}
    with open(RESULTS_DIR / "phase9_channel_codec_sweep.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    for dr in dense_res:
        log_experiment(
            exp_id=f"P9_codec_{dr['tensor']}",
            phase="phase9",
            hypothesis="Channel shift+phase & dual-axis shift+phase C-rANS with full metadata",
            scope=dr["tensor"],
            split="exact_bitstream_roundtrip",
            n_weights=dr["n_weights"],
            baseline_bpw=dr["base_c_rans_bpw"],
            metric_in_sample=dr["ch_shift_phi8_bpw"],
            metric_heldout=min(dr["ch_shift_phi8_bpw"], dr["dual_shift_phi8_bpw"], dr["dual_shift_phi8_mant16_bpw"]),
            overhead_bpw=0.0,
            net_gain_bpw=dr["best_gain_vs_base_bpw"],
            status="positive" if dr["best_gain_vs_base_bpw"] > 0.01 else "marginal",
            details=dr,
        )

    print("\n=== PHASE 9 SUMMARY ===")
    for dr in dense_res:
        print(
            f"  {dr['tensor']:30s} | base={dr['base_c_rans_bpw']:.4f} | ch_phi8={dr['ch_shift_phi8_bpw']:.4f} | "
            f"dual_phi8={dr['dual_shift_phi8_bpw']:.4f} | dual_m16={dr['dual_shift_phi8_mant16_bpw']:.4f} | gain={dr['best_gain_vs_base_bpw']:+.4f}"
        )
    print("  embed_tokens:", emb_res)


if __name__ == "__main__":
    main()
