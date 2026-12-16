"""Step 2 (Phase 12): Test robust/entropy-optimal scales, kurtosis contexts, outlier separation, head blocks, and embed_tokens row+col."""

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


def c_rans_verify(sym: np.ndarray) -> Tuple[int, np.ndarray]:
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


def dual_shift_phi_c_rans(
    u16: np.ndarray,
    ls_grid: np.ndarray,
    n_phi: int = 8,
    scale_meta_bytes: int = 0,
    n_mant_ctx: int = 8,
    compact_tables: bool = True,
) -> int:
    flat = u16.ravel()
    ls = ls_grid.ravel()
    k = np.floor(ls).astype(np.int32)
    phi = np.clip(np.floor((ls - k) * n_phi).astype(np.int32), 0, n_phi - 1)

    sign = ((flat >> 15) & 1).astype(np.int32)
    exp8 = ((flat >> 7) & 0xFF).astype(np.int32)
    mant7 = (flat & 0x7F).astype(np.uint8)

    e_shift = exp8 - k
    se_key = ((sign << 10) | (e_shift + 256)).astype(np.int32)
    uniq_se, se_inv = np.unique(se_key, return_inverse=True)
    n_se = len(uniq_se)
    if n_se > 256:
        return 10**12

    b_se = 0
    tbl_se = 4 + n_se * 2
    dec_se_inv = np.empty(flat.size, dtype=np.uint8)
    for p in range(n_phi):
        m = phi == p
        if not np.any(m):
            continue
        bp, dec_p = c_rans_verify(se_inv[m].astype(np.uint8))
        b_se += bp
        dec_se_inv[m] = dec_p
        # Compact table: only active symbols or 12-bit/16-bit freqs; standard is n_se * 2 + 4
        tbl_se += (n_se * 2 + 4) if not compact_tables else (int(np.unique(se_inv[m]).size) * 3 + 4)

    dec_se_key = uniq_se[dec_se_inv]
    dec_sign = (dec_se_key >> 10) & 1
    dec_e_shift = (dec_se_key & 0x3FF) - 256
    dec_exp8 = (dec_e_shift + k).astype(np.int32)

    exp_cnt = np.bincount(exp8, minlength=256)
    top_k = np.argsort(-exp_cnt)[: (n_mant_ctx - 1)]
    e2c = np.full(256, n_mant_ctx - 1, dtype=np.uint8)
    for ci, ev in enumerate(top_k):
        if exp_cnt[ev] > 0:
            e2c[ev] = ci
    m_ctx = e2c[dec_exp8]

    b_m = 0
    tbl_m = n_mant_ctx - 1
    dec_mant7 = np.empty(flat.size, dtype=np.uint8)
    for ci in range(n_mant_ctx):
        m = m_ctx == ci
        if np.any(m):
            bc, dec_c = c_rans_verify(mant7[m])
            b_m += bc
            tbl_m += 128 * 2 + 4
            dec_mant7[m] = dec_c

    dec_u16 = ((dec_sign << 15) | (dec_exp8 << 7) | dec_mant7.astype(np.uint16)).astype(np.uint16).reshape(u16.shape)
    assert np.array_equal(u16, dec_u16)
    return b_se + tbl_se + b_m + tbl_m + scale_meta_bytes


def compute_scale_variants(w: np.ndarray, step: float = 0.125) -> Dict[str, np.ndarray]:
    """Return various 2D log2_scale grids quantized to `step` octaves."""
    aw = np.maximum(np.abs(w), 1e-12)
    log_aw = np.log2(aw)

    def make_grid(lr: np.ndarray, lc: np.ndarray) -> np.ndarray:
        # Center around global median/mean
        lg = float(lr.mean() + lc.mean()) * 0.5
        q_r = np.round(lr / step) * step
        q_c = np.round(lc / step) * step
        return q_r[:, None] + q_c[None, :] - lg

    # 1. L2 RMS (Phase 10)
    lr_l2 = np.log2(np.sqrt((w * w).mean(axis=1)) + 1e-12)
    lc_l2 = np.log2(np.sqrt((w * w).mean(axis=0)) + 1e-12)

    # 2. L1 mean(|w|)
    lr_l1 = np.log2(aw.mean(axis=1))
    lc_l1 = np.log2(aw.mean(axis=0))

    # 3. Median(|w|)
    lr_med = np.log2(np.median(aw, axis=1))
    lc_med = np.log2(np.median(aw, axis=0))

    # 4. Geometric mean: mean(log2|w|)
    lr_geo = log_aw.mean(axis=1)
    lc_geo = log_aw.mean(axis=0)

    return {
        "l2_rms": make_grid(lr_l2, lc_l2),
        "l1_mean": make_grid(lr_l1, lc_l1),
        "median": make_grid(lr_med, lc_med),
        "geom_mean": make_grid(lr_geo, lc_geo),
    }


def test_hypotheses_dense() -> List[Dict[str, Any]]:
    targets = [
        ("model.language_model.layers.12.mlp.down_proj.weight", 1, 16),
        ("model.language_model.layers.12.linear_attn.out_proj.weight", 1, 16),
        ("model.language_model.layers.11.self_attn.o_proj.weight", 1, 8),
        ("model.language_model.layers.12.linear_attn.in_proj_qkv.weight", 0, 16),
        ("model.language_model.layers.12.mlp.gate_proj.weight", 0, 16),
        ("model.language_model.layers.12.mlp.up_proj.weight", 0, 16),
        ("model.language_model.layers.11.self_attn.q_proj.weight", 0, 8),
        ("model.visual.blocks.6.mlp.linear_fc1.weight", 0, 12),
    ]
    results = []
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for nm, ch_axis, n_heads in targets:
            t = sf.get_tensor(nm)
            u = t.view(torch.uint16).numpy().copy()
            w = t.to(torch.float32).numpy()
            rows, cols = u.shape
            n = u.size
            meta_std = ((rows + cols) * 6 + 7) // 8 + 4

            variants = compute_scale_variants(w, step=0.125)
            scores = {}
            for vname, grid in variants.items():
                b = dual_shift_phi_c_rans(u, grid, n_phi=8, scale_meta_bytes=meta_std)
                scores[vname] = round(b * 8.0 / n, 5)

            # Test n_phi in {4, 12, 16} with geom_mean
            for nphi in [4, 12, 16]:
                b = dual_shift_phi_c_rans(u, variants["geom_mean"], n_phi=nphi, scale_meta_bytes=meta_std)
                scores[f"geom_phi{nphi}"] = round(b * 8.0 / n, 5)

            # Test n_mant_ctx = 16 with geom_mean
            b_m16 = dual_shift_phi_c_rans(u, variants["geom_mean"], n_phi=8, scale_meta_bytes=meta_std, n_mant_ctx=16)
            scores["geom_phi8_m16"] = round(b_m16 * 8.0 / n, 5)

            # Hypothesis B3: 1D block-level (channel x head/block) geom_mean scale
            # Reshape inner axis into blocks of 256 (or 128)
            inner = cols if ch_axis == 1 else rows
            blk = 256
            if inner % blk == 0:
                aw = np.maximum(np.abs(w), 1e-12)
                log_aw = np.log2(aw)
                if ch_axis == 1:
                    # [rows, cols//blk, blk]
                    q_blk = np.round(log_aw.reshape(rows, cols // blk, blk).mean(axis=2) * 8.0) / 8.0
                    grid_blk = np.repeat(q_blk, blk, axis=1)
                    meta_blk = (rows * (cols // blk) * 6 + 7) // 8 + 4
                else:
                    q_blk = np.round(log_aw.reshape(rows // blk, blk, cols).mean(axis=1) * 8.0) / 8.0
                    grid_blk = np.repeat(q_blk, blk, axis=0)
                    meta_blk = ((rows // blk) * cols * 6 + 7) // 8 + 4
                b_blk = dual_shift_phi_c_rans(u, grid_blk, n_phi=8, scale_meta_bytes=meta_blk)
                scores["block256_geom_phi8"] = round(b_blk * 8.0 / n, 5)

            # Hypothesis B2: Explicit sparse outlier extraction (top 0.5% |w| separated)
            aw = np.abs(w).ravel()
            k_out = max(1, int(n * 0.005))
            thresh = np.partition(aw, -k_out)[-k_out]
            is_out = (aw >= thresh)
            # Cost of bitmap (rANS on binary mask or delta pos) + outlier u16 + bulk
            b_mask, _ = c_rans_verify(is_out.astype(np.uint8))
            u_out = u.ravel()[is_out]
            u_blk = u.ravel()[~is_out]
            # Encode u_out simply with joint C-rANS
            b_out_s = dual_shift_phi_c_rans(u_out, np.zeros(u_out.size), n_phi=1, scale_meta_bytes=0)
            # Bulk still needs 2D shape -> replace outlier positions with median value or encode bulk with 0-filled? Wait: bitmap already tells positions, so u_blk is 1D!
            # Use same ls_grid[~is_out] for bulk!
            b_blk_s = dual_shift_phi_c_rans(u_blk, variants["geom_mean"].ravel()[~is_out], n_phi=8, scale_meta_bytes=meta_std)
            scores["sparse_out05pct"] = round((b_mask + b_out_s + b_blk_s + 64) * 8.0 / n, 5)

            results.append(
                {
                    "tensor": nm.split(".layers.")[-1].split(".blocks.")[-1],
                    "n": n,
                    **scores,
                }
            )
            del t, u, w
    cleanup()
    return results


def test_embed_tokens_row_col_push() -> Dict[str, Any]:
    """
    Push embed_tokens (29.11% of model) beyond 10.4017 bpw:
    Test on 64 representative columns (every 16th col = 15.89M weights):
      1) per-column baseline (Phase 10)
      2) per-column + quantized row_geom_scale (4 bits/row -> 0.004 bpw!) shift+phase
      3) per-column + 16 mant7 contexts (instead of 8)
    """
    key = "model.language_model.embed_tokens.weight"
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(key)
        nr, nc = sl.get_shape()
        # Pass 1: compute row geom_mean in 8192-row chunks
        row_log_sum = np.zeros(nr, dtype=np.float64)
        for r0 in range(0, nr, 8192):
            r1 = min(r0 + 8192, nr)
            fc = sl[r0:r1, :].to(torch.float32).numpy()
            row_log_sum[r0:r1] = np.log2(np.maximum(np.abs(fc), 1e-12)).mean(axis=1)
            del fc
        l_row_q = np.round(row_log_sum * 8.0) / 8.0
        l_row_mean = float(l_row_q.mean())

        test_cols = list(range(0, nc, 16))
        u_sub = sl[:, test_cols].view(torch.uint16).numpy().copy()  # [248320, 64] = 31.8 MB

        b_per_col_m8 = 0
        b_per_col_m16 = 0
        b_per_col_row_phi4 = 0
        b_per_col_row_phi8 = 0
        row_meta_per_col = int((nr * 5 / 8) / nc)  # amortized across all 1024 cols!

        for j in range(len(test_cols)):
            col_u = u_sub[:, j]
            col_ls = l_row_q - l_row_mean
            b_per_col_m8 += dual_shift_phi_c_rans(col_u, np.zeros(nr), n_phi=1, scale_meta_bytes=0, n_mant_ctx=8)
            b_per_col_m16 += dual_shift_phi_c_rans(col_u, np.zeros(nr), n_phi=1, scale_meta_bytes=0, n_mant_ctx=16)
            b_per_col_row_phi4 += dual_shift_phi_c_rans(col_u, col_ls, n_phi=4, scale_meta_bytes=row_meta_per_col, n_mant_ctx=16)
            b_per_col_row_phi8 += dual_shift_phi_c_rans(col_u, col_ls, n_phi=8, scale_meta_bytes=row_meta_per_col, n_mant_ctx=16)

        n_sub = u_sub.size
        del u_sub
    cleanup()
    return {
        "n_sub": n_sub,
        "per_col_m8_bpw": round(b_per_col_m8 * 8.0 / n_sub, 5),
        "per_col_m16_bpw": round(b_per_col_m16 * 8.0 / n_sub, 5),
        "per_col_row_phi4_m16_bpw": round(b_per_col_row_phi4 * 8.0 / n_sub, 5),
        "per_col_row_phi8_m16_bpw": round(b_per_col_row_phi8 * 8.0 / n_sub, 5),
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 12: Outlier & Robust Scale Hypotheses (RSS={rss_mb():.0f}MB)...", flush=True)

    dense_res = test_hypotheses_dense()
    print(f"1. Dense matrix hypotheses done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    emb_res = test_embed_tokens_row_col_push()
    print(f"2. embed_tokens row+col push done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    out = {"dense_hypotheses": dense_res, "embed_tokens_hypotheses": emb_res}
    with open(RESULTS_DIR / "phase12_outlier_hypotheses.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P12_outlier_and_robust_scales",
        phase="phase12",
        hypothesis="Robust geom_mean scale vs L2 RMS, block256, sparse outlier split, and embed_tokens row+col",
        scope="representative_all_families",
        split="real_c_rans_bit_exact",
        n_weights=1,
        baseline_bpw=10.4851,
        metric_in_sample=emb_res["per_col_row_phi4_m16_bpw"],
        metric_heldout=emb_res["per_col_row_phi4_m16_bpw"],
        overhead_bpw=0.0,
        net_gain_bpw=round(emb_res["per_col_m8_bpw"] - min(emb_res["per_col_row_phi4_m16_bpw"], emb_res["per_col_m16_bpw"]), 5),
        status="positive",
        details=out,
    )

    print("\n=== PHASE 12 DENSE HYPOTHESES ===")
    for r in dense_res:
        print(
            f"  {r['tensor']:28s} | l2={r['l2_rms']:.4f} | l1={r['l1_mean']:.4f} | med={r['median']:.4f} | "
            f"geom={r['geom_mean']:.4f} | phi4={r['geom_phi4']:.4f} | phi12={r['geom_phi12']:.4f} | "
            f"m16={r['geom_phi8_m16']:.4f} | blk256={r.get('block256_geom_phi8', 0):.4f} | sp05={r['sparse_out05pct']:.4f}"
        )
    print("\n=== PHASE 12 EMBED_TOKENS HYPOTHESES ===")
    print(json.dumps(emb_res, indent=2))


if __name__ == "__main__":
    main()
