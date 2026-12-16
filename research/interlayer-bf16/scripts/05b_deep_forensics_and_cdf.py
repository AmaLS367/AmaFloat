"""Phase 5B: Deep mantissa/FFT forensics & Continuous-CDF bin-integral lossless evaluation (strict low-RAM)."""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open
from scipy.optimize import linear_sum_assignment
from scipy.special import stdtr

from common import (
    MODEL_PATH,
    RESULTS_DIR,
    LazyModel,
    bf16_u16_to_float,
    cleanup,
    empirical_entropy,
    ensure_dirs,
    log_experiment,
)


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def build_bf16_bin_edges() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact [a_u, b_u] real intervals for all 65,536 uint16 BF16 codes.
    Returns (a_edge, b_edge, finite_mask) in float64.
    For each finite non-zero BF16 value x with ULP spacing d_lo, d_hi to adjacent finite values,
    its Voronoi cell is [x - 0.5*d_lo, x + 0.5*d_hi] (or half-open at extremes).
    """
    u = np.arange(65536, dtype=np.uint16)
    exp8 = (u >> 7) & 0xFF
    finite_mask = exp8 < 255
    f = bf16_u16_to_float(u).astype(np.float64)

    # Sort finite values by value (tie-breaking -0.0 before +0.0)
    fin_idx = np.where(finite_mask)[0]
    fin_vals = f[fin_idx]
    order = np.argsort(fin_vals, kind="mergesort")
    s_idx = fin_idx[order]
    s_vals = fin_vals[order]

    a = np.zeros(65536, dtype=np.float64)
    b = np.zeros(65536, dtype=np.float64)

    mids = 0.5 * (s_vals[:-1] + s_vals[1:])
    # Left edges
    a[s_idx[1:]] = mids
    a[s_idx[0]] = s_vals[0] - (mids[0] - s_vals[0])
    # Right edges
    b[s_idx[:-1]] = mids
    b[s_idx[-1]] = s_vals[-1] + (s_vals[-1] - mids[-1])

    # Split [-0.0, +0.0] interval cleanly so neither has 0 probability
    # In sorted order: ... < -min_sub < -0.0 <= +0.0 < +min_sub < ...
    neg_zero_pos = int(np.where(s_idx == 0x8000)[0][0])
    pos_zero_pos = int(np.where(s_idx == 0x0000)[0][0])
    # Ensure [-min_sub/2, +min_sub/2] is split in half: [-min_sub/2, 0] and [0, +min_sub/2]
    left_z = a[0x8000]
    right_z = b[0x0000]
    if abs(left_z) > 0 and abs(right_z) > 0:
        a[0x8000] = left_z
        b[0x8000] = 0.0
        a[0x0000] = 0.0
        b[0x0000] = right_z

    return a, b, finite_mask


A_EDGE, B_EDGE, FINITE_MASK = build_bf16_bin_edges()


def cdf_lossless_bpw(
    u_true: np.ndarray,
    w_pred: np.ndarray | float,
    sigma: np.ndarray | float,
    df: float = 8.0,
    eps: float = 1e-8,
) -> float:
    """
    Exact continuous-CDF bin-integral lossless code length in bits/weight:
      P(u | w_pred, sigma) = (1 - eps) * [F((b_u - w_pred)/sigma) - F((a_u - w_pred)/sigma)] + eps / 65536
    Strictly normalized over all 65,536 uint16 symbols (valid Kraft inequality lossless code!).
    """
    ut = np.asarray(u_true, dtype=np.int64).ravel()
    wp = np.asarray(w_pred, dtype=np.float64).ravel() if np.ndim(w_pred) > 0 else float(w_pred)
    sg = np.asarray(sigma, dtype=np.float64).ravel() if np.ndim(sigma) > 0 else float(sigma)
    sg = np.maximum(sg, 1e-12)

    za = (A_EDGE[ut] - wp) / sg
    zb = (B_EDGE[ut] - wp) / sg
    if df >= 100.0:
        # Fast Gaussian CDF via erfc
        from scipy.special import ndtr
        p = ndtr(zb) - ndtr(za)
    else:
        p = stdtr(df, zb) - stdtr(df, za)
    p = (1.0 - eps) * np.maximum(p, 0.0) + eps / 65536.0
    return float(-np.log2(p).mean())


def best_df_and_sigma_cdf(u_tr: np.ndarray, res_tr: np.ndarray, u_ev: np.ndarray, pred_ev: np.ndarray) -> Tuple[float, float, float]:
    """Fit global scale factor & Student-t df on train split, evaluate exact CDF lossless bpw on eval split."""
    # Subsample train for fast grid search
    n_tr = min(res_tr.size, 200_000)
    r_sub = res_tr.ravel()[:n_tr].astype(np.float64)
    sd0 = float(np.sqrt((r_sub * r_sub).mean()) + 1e-12)
    best_bpw = 99.0
    best_df = 8.0
    best_s = sd0
    u_sub = u_tr.ravel()[:n_tr]
    pred_sub = (bf16_u16_to_float(u_sub).astype(np.float64) - r_sub)
    for df in [3.0, 5.0, 8.0, 15.0, 200.0]:
        for mult in [0.6, 0.75, 0.9, 1.0, 1.15]:
            s = sd0 * mult
            # For Student-t variance = df/(df-2) * s^2 -> adjust s
            if df < 100:
                s_eff = s * math.sqrt((df - 2.0) / df)
            else:
                s_eff = s
            bpw = cdf_lossless_bpw(u_sub, pred_sub, s_eff, df=df)
            if bpw < best_bpw:
                best_bpw = bpw
                best_df = df
                best_s = s_eff
    eval_bpw = cdf_lossless_bpw(u_ev, pred_ev, best_s, df=best_df)
    return eval_bpw, best_df, best_s


def forensics_mantissa_and_fft() -> Dict[str, Any]:
    p1 = json.load(open(RESULTS_DIR / "phase1_inventory.json", encoding="utf-8"))
    by_fam: Dict[str, List[float]] = defaultdict(list)
    for t in p1["tensors"]:
        by_fam[t["family"]].append(t["bit_means_15_to_0"][15])  # index 15 is b0!

    fam_b0 = {
        fam: {
            "n_tensors": len(vals),
            "b0_p1_mean": round(float(np.mean(vals)), 5),
            "b0_p1_min": round(float(np.min(vals)), 5),
            "b0_p1_max": round(float(np.max(vals)), 5),
        }
        for fam, vals in sorted(by_fam.items())
    }

    with LazyModel() as m:
        # Compare mantissa 128-bin histogram in top exponent for vis6.fc1 vs L12.gate_proj
        hist_compare = {}
        for nm in ["model.visual.blocks.6.mlp.linear_fc1.weight", "model.language_model.layers.12.mlp.gate_proj.weight"]:
            u = m.get_bf16_u16(nm).ravel()
            exp8 = (u >> 7) & 0xFF
            mant = u & 0x7F
            top_e = int(np.argmax(np.bincount(exp8, minlength=256)))
            m_top = mant[exp8 == top_e]
            cnt = np.bincount(m_top, minlength=128)
            even_sum = int(cnt[0::2].sum())
            odd_sum = int(cnt[1::2].sum())
            mod4 = [int(cnt[i::4].sum()) for i in range(4)]
            hist_compare[nm] = {
                "top_exp": top_e,
                "n_in_top_exp": int(m_top.size),
                "even_cnt": even_sum,
                "odd_cnt": odd_sum,
                "b0_p1_in_top_exp": round(odd_sum / m_top.size, 5),
                "mod4_counts": mod4,
                "first_16_bins": cnt[:16].tolist(),
                "last_16_bins": cnt[-16:].tolist(),
            }
            del u

        # 2D FFT peak localization on 1024x1024 slices before & after row/col mean subtraction
        fft_res = {}
        for nm in ["model.language_model.layers.11.self_attn.q_proj.weight", "model.language_model.embed_tokens.weight"]:
            if "embed" in nm:
                with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
                    u2 = sf.get_slice(nm)[:1024, :1024].view(torch.uint16).numpy()
            else:
                u2 = m.get_bf16_u16(nm)[:1024, :1024]
            f2 = bf16_u16_to_float(u2).astype(np.float64)
            f2_dc = f2 - f2.mean()
            pwr_raw = np.abs(np.fft.rfft2(f2_dc)) ** 2
            pwr_raw[0, 0] = 0.0
            peak_raw = float(pwr_raw.max() / pwr_raw.mean())
            ky_raw, kx_raw = np.unravel_index(np.argmax(pwr_raw), pwr_raw.shape)

            # Subtract row & col means
            f2_rc = f2 - f2.mean(axis=1, keepdims=True) - f2.mean(axis=0, keepdims=True) + f2.mean()
            pwr_rc = np.abs(np.fft.rfft2(f2_rc)) ** 2
            pwr_rc[0, 0] = 0.0
            peak_rc = float(pwr_rc.max() / pwr_rc.mean())
            ky_rc, kx_rc = np.unravel_index(np.argmax(pwr_rc), pwr_rc.shape)
            fft_res[nm] = {
                "raw_peak_to_mean": round(peak_raw, 2),
                "raw_peak_ky_kx": [int(ky_raw), int(kx_raw)],
                "after_rowcol_mean_sub_peak_to_mean": round(peak_rc, 2),
                "after_rowcol_peak_ky_kx": [int(ky_rc), int(kx_rc)],
            }
            del u2, f2, f2_dc, f2_rc, pwr_raw, pwr_rc
    cleanup()
    return {"b0_by_family": fam_b0, "mantissa_hist_top_exp": hist_compare, "fft_localization": fft_res}


def evaluate_heteroscedastic_cdf(m: LazyModel) -> List[Dict[str, Any]]:
    """Test row/col heteroscedastic scale via exact CDF lossless coding."""
    results = []
    targets = [
        ("model.language_model.layers.12.mlp.down_proj.weight", "model.language_model.layers.11.mlp.down_proj.weight", True),
        ("model.language_model.layers.12.mlp.gate_proj.weight", "model.language_model.layers.11.mlp.gate_proj.weight", False),
        ("model.language_model.layers.12.linear_attn.in_proj_qkv.weight", "model.language_model.layers.10.linear_attn.in_proj_qkv.weight", False),
        ("model.language_model.layers.11.self_attn.q_proj.weight", "model.language_model.layers.7.self_attn.q_proj.weight", False),
        ("model.visual.blocks.6.mlp.linear_fc1.weight", "model.visual.blocks.5.mlp.linear_fc1.weight", False),
    ]
    for cur_k, prev_k, row_is_channel in targets:
        u_cur = m.get_bf16_u16(cur_k)
        f_cur = bf16_u16_to_float(u_cur).astype(np.float64)
        rows, cols = f_cur.shape
        h_r = rows // 2
        # Baseline marginal H(u16) and global CDF on bottom half
        h_u16_ev = empirical_entropy(u_cur[h_r:], 65536)
        glob_cdf_ev, best_df, best_s = best_df_and_sigma_cdf(u_cur[:h_r], f_cur[:h_r], u_cur[h_r:], np.zeros_like(f_cur[h_r:]))

        # Row + Col scale sigma_{i,j} = s_row[i] * s_col[j] / global_rms
        # Fit s_col on top half rows, s_row on left half cols -> evaluate on bottom-right quadrant?
        # Even simpler: fit s_row and s_col on full tensor and count exact overhead (rows + cols) * 16 bits!
        g_rms = float(np.sqrt((f_cur * f_cur).mean()) + 1e-12)
        s_row = np.sqrt((f_cur * f_cur).mean(axis=1, keepdims=True))
        s_col = np.sqrt((f_cur * f_cur).mean(axis=0, keepdims=True))
        sig_rc = (s_row * s_col) / g_rms
        # Scale factor adjustment for Student-t
        mult = best_s / g_rms
        rc_cdf_ev = cdf_lossless_bpw(u_cur[h_r:], 0.0, sig_rc[h_r:] * mult, df=best_df)
        overhead_rc = ((rows + cols) * 16.0) / (rows * cols)

        # Also test cross-layer predicted channel scale (zero channel overhead!)
        u_prev = m.get_bf16_u16(prev_k)
        f_prev = bf16_u16_to_float(u_prev).astype(np.float64)
        if row_is_channel:
            ch_prev = np.sqrt((f_prev * f_prev).mean(axis=1))
            ch_cur = np.sqrt((f_cur * f_cur).mean(axis=1))
            # Fit linear ch_cur ~ a*ch_prev + b on first half of channels
            hc = rows // 2
            coef = np.polyfit(ch_prev[:hc], ch_cur[:hc], 1)
            ch_pred = np.clip(coef[0] * ch_prev + coef[1], 1e-6, None)
            r2_ch = float(np.corrcoef(ch_prev[hc:], ch_cur[hc:])[0, 1] ** 2)
            sig_pred = ch_pred[:, None] * np.ones((1, cols))
            pred_cdf_ev = cdf_lossless_bpw(u_cur[hc:], 0.0, sig_pred[hc:] * mult, df=best_df)
        else:
            ch_prev = np.sqrt((f_prev * f_prev).mean(axis=0))
            ch_cur = np.sqrt((f_cur * f_cur).mean(axis=0))
            hc = cols // 2
            coef = np.polyfit(ch_prev[:hc], ch_cur[:hc], 1)
            ch_pred = np.clip(coef[0] * ch_prev + coef[1], 1e-6, None)
            r2_ch = float(np.corrcoef(ch_prev[hc:], ch_cur[hc:])[0, 1] ** 2)
            sig_pred = np.ones((rows, 1)) * ch_pred[None, :]
            pred_cdf_ev = cdf_lossless_bpw(u_cur[:, hc:], 0.0, sig_pred[:, hc:] * mult, df=best_df)

        results.append(
            {
                "tensor": cur_k,
                "H_u16_ev": round(h_u16_ev, 5),
                "global_cdf_bpw": round(glob_cdf_ev, 5),
                "best_df": best_df,
                "rowcol_cdf_bpw": round(rc_cdf_ev, 5),
                "rowcol_overhead_bpw": round(overhead_rc, 5),
                "rowcol_net_gain_vs_glob_cdf": round(glob_cdf_ev - rc_cdf_ev - overhead_rc, 5),
                "cross_layer_ch_R2_oot": round(r2_ch, 4),
                "cross_layer_ch_cdf_gain_vs_glob": round(glob_cdf_ev - pred_cdf_ev, 5),
            }
        )
        del u_cur, f_cur, u_prev, f_prev
    cleanup()
    return results


def embed_tokens_deep_cdf() -> Dict[str, Any]:
    """Chunked, low-RAM analysis of embed_tokens: dup IDs, 1-NN cosine similarity on GPU, VQ/SVD with exact CDF."""
    key = "model.language_model.embed_tokens.weight"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Stream all 248,320 rows in 8192-row chunks to find exact duplicate IDs & compute X^T X
    seen: Dict[bytes, int] = {}
    dup_pairs: List[Tuple[int, int]] = []
    cov = torch.zeros((1024, 1024), dtype=torch.float64, device=device)

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(key)
        n_rows, n_cols = sl.get_shape()
        for r0 in range(0, n_rows, 8192):
            r1 = min(r0 + 8192, n_rows)
            chunk_t = sl[r0:r1, :]
            u_c = chunk_t.view(torch.uint16).numpy()
            for i in range(u_c.shape[0]):
                rb = u_c[i].tobytes()
                prev = seen.get(rb)
                if prev is not None:
                    dup_pairs.append((r0 + i, prev))
                else:
                    seen[rb] = r0 + i
            fc = chunk_t.to(device=device, dtype=torch.float64)
            cov += fc.T @ fc
            del chunk_t, u_c, fc
    del seen
    cleanup()

    dup_ids = [d[0] for d in dup_pairs]
    print(f"  embed_tokens: {len(dup_pairs)} dup rows; id range [{min(dup_ids) if dup_ids else -1}..{max(dup_ids) if dup_ids else -1}], RSS={rss_mb():.0f}MB", flush=True)

    # 2. 1-NN cosine similarity for 12,000 sampled query rows against all 248,320 rows (excluding self)
    rng = np.random.default_rng(42)
    q_idx = np.sort(rng.choice(n_rows, size=12000, replace=False))
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(key)
        q_t = sl[q_idx.tolist(), :].to(device=device, dtype=torch.float16)
        q_norm = q_t / (q_t.norm(dim=1, keepdim=True) + 1e-8)
        best_sim = torch.full((12000,), -1.0, device=device, dtype=torch.float32)

        for r0 in range(0, n_rows, 16384):
            r1 = min(r0 + 16384, n_rows)
            db_t = sl[r0:r1, :].to(device=device, dtype=torch.float16)
            db_norm = db_t / (db_t.norm(dim=1, keepdim=True) + 1e-8)
            sim = (q_norm @ db_norm.T).to(torch.float32)  # [12000, <=16384]
            # Mask self
            in_chunk = (q_idx >= r0) & (q_idx < r1)
            if np.any(in_chunk):
                rows_q = np.where(in_chunk)[0]
                cols_db = q_idx[in_chunk] - r0
                sim[torch.from_numpy(rows_q).to(device), torch.from_numpy(cols_db).to(device)] = -2.0
            chunk_max = sim.max(dim=1).values
            best_sim = torch.maximum(best_sim, chunk_max)
            del db_t, db_norm, sim
    sim_np = best_sim.cpu().numpy()
    del q_t, q_norm, best_sim
    cleanup()

    # 3. Re-evaluate VQ (K=64, 512, 2048) & SVD (r=64, 128, 256) with exact CDF coding on 32k train / 16k held-out
    idx_perm = rng.permutation(n_rows)
    tr_idx = np.sort(idx_perm[:32768])
    ev_idx = np.sort(idx_perm[32768:49152])
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        sl = sf.get_slice(key)
        f_tr = sl[tr_idx.tolist(), :].to(device=device, dtype=torch.float32)
        t_ev = sl[ev_idx.tolist(), :]
        u_ev = t_ev.view(torch.uint16).numpy().copy()
        f_ev_np = t_ev.to(torch.float32).numpy()
        f_ev = torch.from_numpy(f_ev_np).to(device)
        del t_ev

    h_u16_ev = empirical_entropy(u_ev, 65536)
    glob_cdf_ev, _, _ = best_df_and_sigma_cdf(u_ev[:4096], f_ev_np[:4096], u_ev[4096:], np.zeros_like(f_ev_np[4096:]))

    vq_cdf_res = []
    for K in [64, 512, 2048]:
        cents = f_tr[:K].clone()
        for _ in range(12):
            c_norm = (cents * cents).sum(dim=1, keepdim=True).T
            assigns = []
            for o in range(0, f_tr.shape[0], 4096):
                xb = f_tr[o : o + 4096]
                d2 = (xb * xb).sum(dim=1, keepdim=True) + c_norm - 2.0 * (xb @ cents.T)
                assigns.append(torch.argmin(d2, dim=1))
            a = torch.cat(assigns)
            nc = torch.zeros_like(cents)
            cnt = torch.bincount(a, minlength=K).clamp(min=1).unsqueeze(1).to(torch.float32)
            nc.index_add_(0, a, f_tr)
            cents = nc / cnt
        # Eval
        c_norm = (cents * cents).sum(dim=1, keepdim=True).T
        ev_a = []
        for o in range(0, f_ev.shape[0], 4096):
            xb = f_ev[o : o + 4096]
            d2 = (xb * xb).sum(dim=1, keepdim=True) + c_norm - 2.0 * (xb @ cents.T)
            ev_a.append(torch.argmin(d2, dim=1))
        a_ev = torch.cat(ev_a)
        pred_ev = cents[a_ev].cpu().numpy()
        res_ev = f_ev_np - pred_ev
        cdf_bpw, _, _ = best_df_and_sigma_cdf(u_ev[:4096], res_ev[:4096], u_ev[4096:], pred_ev[4096:])
        idx_bpw = math.log2(K) / n_cols
        cent_bpw = (K * n_cols * 16.0) / (n_rows * n_cols)
        vq_cdf_res.append(
            {
                "K": K,
                "glob_cdf_bpw": round(glob_cdf_ev, 5),
                "vq_cdf_res_bpw": round(cdf_bpw, 5),
                "overhead_bpw": round(idx_bpw + cent_bpw, 5),
                "net_gain_bpw": round(glob_cdf_ev - cdf_bpw - idx_bpw - cent_bpw, 5),
            }
        )

    # SVD with exact CDF
    cov /= n_rows
    evals, evecs = torch.linalg.eigh(cov)
    V = evecs[:, torch.argsort(evals, descending=True)].to(torch.float32)
    svd_cdf_res = []
    for r in [64, 128, 256]:
        Vr = V[:, :r]
        proj_bf16 = (f_ev @ Vr).to(torch.bfloat16).to(torch.float32)
        pred_ev = (proj_bf16 @ Vr.T).cpu().numpy()
        res_ev = f_ev_np - pred_ev
        cdf_bpw, _, _ = best_df_and_sigma_cdf(u_ev[:4096], res_ev[:4096], u_ev[4096:], pred_ev[4096:])
        ov = (r * 16.0) / n_cols + (r * 16.0) / n_rows
        svd_cdf_res.append(
            {
                "rank": r,
                "svd_cdf_res_bpw": round(cdf_bpw, 5),
                "overhead_bpw": round(ov, 5),
                "net_gain_bpw": round(glob_cdf_ev - cdf_bpw - ov, 5),
            }
        )

    # 4. Cross-layer subspace alignment: top-64 right singular vectors of embed_tokens vs L0.gate_proj and L23.down_proj
    V64_emb = V[:, :64]
    with LazyModel() as m:
        w0 = m.get_f32_torch("model.language_model.layers.0.mlp.gate_proj.weight", device=device)
        _, _, vh0 = torch.linalg.svd(w0, full_matrices=False)
        V64_L0 = vh0[:64].T
        s_ang0 = torch.linalg.svdvals(V64_emb.T @ V64_L0)
        var_in_emb_L0 = float(((w0 @ V64_emb) ** 2).sum().item() / (w0 ** 2).sum().item())
        del w0, vh0

        w23 = m.get_f32_torch("model.language_model.layers.23.mlp.down_proj.weight", device=device).T
        _, _, vh23 = torch.linalg.svd(w23, full_matrices=False)
        V64_L23 = vh23[:64].T
        s_ang23 = torch.linalg.svdvals(V64_emb.T @ V64_L23)
        var_in_emb_L23 = float(((w23 @ V64_emb) ** 2).sum().item() / (w23 ** 2).sum().item())
        del w23, vh23

    del f_tr, f_ev, cov, evals, evecs, V, V64_emb, V64_L0, V64_L23
    cleanup()
    return {
        "n_dup_rows": len(dup_pairs),
        "dup_id_min_max": [int(min(dup_ids)), int(max(dup_ids))] if dup_ids else [],
        "dup_id_sample_first10": dup_ids[:10],
        "nn1_cosine_quantiles_0_10_50_90_99_100": [round(float(x), 4) for x in np.quantile(sim_np, [0.0, 0.1, 0.5, 0.9, 0.99, 1.0])],
        "nn1_frac_gt_0.9": round(float((sim_np > 0.9).mean()), 5),
        "h_u16_ev": round(h_u16_ev, 5),
        "glob_cdf_ev": round(glob_cdf_ev, 5),
        "vq_cdf": vq_cdf_res,
        "svd_cdf": svd_cdf_res,
        "subspace_emb64_vs_L0_mean_cos": round(float(s_ang0.mean().item()), 4),
        "subspace_emb64_var_frac_L0": round(var_in_emb_L0, 4),
        "subspace_emb64_vs_L23_mean_cos": round(float(s_ang23.mean().item()), 4),
        "subspace_emb64_var_frac_L23": round(var_in_emb_L23, 4),
    }


def special_and_small_cdf(m: LazyModel) -> Dict[str, Any]:
    """Re-evaluate pos_embed, patch_embed, conv1d, in_proj_a/b, layernorm, and Git Re-Basin using exact CDF."""
    out = {}

    # 1. pos_embed [48, 48, 768]: 2D AR fit on top 24 rows, eval on bottom 24 rows
    upos = m.get_bf16_u16("model.visual.pos_embed.weight").reshape(48, 48, 768)
    fpos = bf16_u16_to_float(upos).astype(np.float64)
    h_pos = empirical_entropy(upos[24:, 1:, :], 65536)
    X_tr = np.stack([fpos[1:24, :-1, :].ravel(), fpos[:23, 1:, :].ravel(), fpos[:23, :-1, :].ravel()], axis=1)
    y_tr = fpos[1:24, 1:, :].ravel()
    coef, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    X_ev = np.stack([fpos[25:, :-1, :].ravel(), fpos[24:47, 1:, :].ravel(), fpos[24:47, :-1, :].ravel()], axis=1)
    pred_ev = X_ev @ coef
    y_ev = fpos[25:, 1:, :].ravel()
    u_ev = upos[25:, 1:, :].ravel()
    cdf_pos_base, _, _ = best_df_and_sigma_cdf(upos[:24].ravel(), fpos[:24].ravel(), u_ev, np.zeros_like(y_ev))
    cdf_pos_ar, df_pos, _ = best_df_and_sigma_cdf(upos[1:24, 1:].ravel(), y_tr - X_tr @ coef, u_ev, pred_ev)
    out["pos_embed_2d_ar"] = {
        "coefs_left_top_tl": [round(float(c), 4) for c in coef],
        "H_u16_ev": round(h_pos, 5),
        "glob_cdf_bpw": round(cdf_pos_base, 5),
        "ar_cdf_bpw": round(cdf_pos_ar, 5),
        "gain_bpw": round(cdf_pos_base - cdf_pos_ar, 5),
    }
    del upos, fpos

    # 2. patch_embed [768, 3, 2, 16, 16]: predict t=1 from t=0 + RGB neighbors
    up = m.get_bf16_u16("model.visual.patch_embed.proj.weight")
    fp = bf16_u16_to_float(up).astype(np.float64)
    # Split 768 output channels 50/50
    alpha_t = float((fp[:384, :, 0] * fp[:384, :, 1]).sum() / ((fp[:384, :, 0] ** 2).sum() + 1e-12))
    pred_t1 = alpha_t * fp[384:, :, 0]
    u_t1 = up[384:, :, 1]
    cdf_p_base, _, _ = best_df_and_sigma_cdf(up[:384, :, 1], fp[:384, :, 1], u_t1, np.zeros_like(pred_t1))
    cdf_p_t1, _, _ = best_df_and_sigma_cdf(up[:384, :, 1], fp[:384, :, 1] - alpha_t * fp[:384, :, 0], u_t1, pred_t1)
    out["patch_embed_t0_to_t1"] = {
        "alpha": round(alpha_t, 5),
        "glob_cdf_t1": round(cdf_p_base, 5),
        "pred_cdf_t1": round(cdf_p_t1, 5),
        "gain_on_t1_bpw": round(cdf_p_base - cdf_p_t1, 5),
    }
    del up, fp

    # 3. linear_attn.conv1d [6144, 4] at L12: causal tap AR (tap3 from tap0..2)
    uc = m.get_bf16_u16("model.language_model.layers.12.linear_attn.conv1d.weight").reshape(6144, 4)
    fc = bf16_u16_to_float(uc).astype(np.float64)
    coef_c, _, _, _ = np.linalg.lstsq(fc[:3072, :3], fc[:3072, 3], rcond=None)
    pred_c = fc[3072:, :3] @ coef_c
    cdf_c_base, _, _ = best_df_and_sigma_cdf(uc[:3072, 3], fc[:3072, 3], uc[3072:, 3], np.zeros_like(pred_c))
    cdf_c_ar, _, _ = best_df_and_sigma_cdf(uc[:3072, 3], fc[:3072, 3] - fc[:3072, :3] @ coef_c, uc[3072:, 3], pred_c)
    out["conv1d_tap3_ar"] = {
        "glob_cdf": round(cdf_c_base, 5),
        "ar_cdf": round(cdf_c_ar, 5),
        "gain_bpw": round(cdf_c_base - cdf_c_ar, 5),
    }

    # 4. linear_attn.in_proj_b L12 -> L13
    ub1 = m.get_bf16_u16("model.language_model.layers.12.linear_attn.in_proj_b.weight")
    ub2 = m.get_bf16_u16("model.language_model.layers.13.linear_attn.in_proj_b.weight")
    fb1 = bf16_u16_to_float(ub1).astype(np.float64)
    fb2 = bf16_u16_to_float(ub2).astype(np.float64)
    h = fb1.shape[1] // 2
    ab = float((fb1[:, :h] * fb2[:, :h]).sum() / ((fb1[:, :h] ** 2).sum() + 1e-12))
    cdf_b_base, _, _ = best_df_and_sigma_cdf(ub2[:, :h], fb2[:, :h], ub2[:, h:], np.zeros_like(fb2[:, h:]))
    cdf_b_pred, _, _ = best_df_and_sigma_cdf(ub2[:, :h], fb2[:, :h] - ab * fb1[:, :h], ub2[:, h:], ab * fb1[:, h:])
    out["in_proj_b_L12_to_L13"] = {
        "alpha": round(ab, 5),
        "glob_cdf": round(cdf_b_base, 5),
        "pred_cdf": round(cdf_b_pred, 5),
        "gain_bpw": round(cdf_b_base - cdf_b_pred, 5),
    }

    # 5. layernorm L11 -> L12
    ul1 = m.get_bf16_u16("model.language_model.layers.11.post_attention_layernorm.weight")
    ul2 = m.get_bf16_u16("model.language_model.layers.12.post_attention_layernorm.weight")
    fl1 = bf16_u16_to_float(ul1).astype(np.float64)
    fl2 = bf16_u16_to_float(ul2).astype(np.float64)
    hl = fl1.size // 2
    c_ln = np.polyfit(fl1[:hl], fl2[:hl], 1)
    pred_ln = c_ln[0] * fl1[hl:] + c_ln[1]
    cdf_ln_base, _, _ = best_df_and_sigma_cdf(ul2[:hl], fl2[:hl] - fl2[:hl].mean(), ul2[hl:], np.full_like(pred_ln, fl2[:hl].mean()))
    cdf_ln_pred, _, _ = best_df_and_sigma_cdf(ul2[:hl], fl2[:hl] - (c_ln[0] * fl1[:hl] + c_ln[1]), ul2[hl:], pred_ln)
    out["layernorm_L11_to_L12"] = {
        "glob_cdf": round(cdf_ln_base, 5),
        "pred_cdf": round(cdf_ln_pred, 5),
        "gain_bpw": round(cdf_ln_base - cdf_ln_pred, 5),
    }

    # 6. Git Re-Basin L22 -> L23 gate_proj with exact CDF
    g1 = m.get_f32("model.language_model.layers.22.mlp.gate_proj.weight")
    g2 = m.get_f32("model.language_model.layers.23.mlp.gate_proj.weight")
    ug2 = m.get_bf16_u16("model.language_model.layers.23.mlp.gate_proj.weight")
    sig1 = g1[:, :512] / (np.linalg.norm(g1[:, :512], axis=1, keepdims=True) + 1e-12)
    sig2 = g2[:, :512] / (np.linalg.norm(g2[:, :512], axis=1, keepdims=True) + 1e-12)
    sim = sig1 @ sig2.T
    ri, ci = linear_sum_assignment(-np.abs(sim))
    signs = np.where(sim[ri, ci] >= 0, 1.0, -1.0)
    inv_p = np.empty_like(ci)
    inv_s = np.empty_like(signs)
    inv_p[ci] = ri
    inv_s[ci] = signs
    g1_al = (g1[inv_p, 512:] * inv_s[:, None]).astype(np.float64)
    g2_ev = g2[:, 512:].astype(np.float64)
    ag = float((g1_al * g2_ev).sum() / ((g1_al ** 2).sum() + 1e-12))
    cdf_gr_base, _, _ = best_df_and_sigma_cdf(ug2[:, :512], g2[:, :512], ug2[:, 512:], np.zeros_like(g2_ev))
    cdf_gr_pred, _, _ = best_df_and_sigma_cdf(ug2[:, 512:768], g2_ev[:, :256] - ag * g1_al[:, :256], ug2[:, 768:], ag * g1_al[:, 256:])
    out["git_rebasin_L22_L23_cdf"] = {
        "alpha": round(ag, 5),
        "glob_cdf": round(cdf_gr_base, 5),
        "pred_cdf": round(cdf_gr_pred, 5),
        "raw_gain_bpw": round(cdf_gr_base - cdf_gr_pred, 5),
        "perm_overhead_bpw": 0.0039,
        "net_gain_bpw": round(cdf_gr_base - cdf_gr_pred - 0.0039, 5),
    }
    del g1, g2, ug2, sim
    cleanup()
    return out


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 5B (RSS={rss_mb():.0f}MB)...", flush=True)

    print("1. Mantissa b0 & 2D FFT forensics...", flush=True)
    f_res = forensics_mantissa_and_fft()
    print(f"   Done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    print("2. Heteroscedastic row/col scale CDF evaluation...", flush=True)
    with LazyModel() as m:
        het_res = evaluate_heteroscedastic_cdf(m)
    print(f"   Done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    print("3. embed_tokens deep dive (chunked, GPU 1-NN, VQ/SVD CDF, subspace)...", flush=True)
    emb_res = embed_tokens_deep_cdf()
    print(f"   Done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    print("4. Special & cross-layer CDF evaluation...", flush=True)
    with LazyModel() as m:
        sp_res = special_and_small_cdf(m)
    print(f"   Done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

    out = {
        "forensics": f_res,
        "heteroscedastic_cdf": het_res,
        "embed_tokens_cdf": emb_res,
        "special_and_cross_layer_cdf": sp_res,
    }
    with open(RESULTS_DIR / "phase5b_deep_forensics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # Log key Phase 5B experiments
    for hr in het_res:
        log_experiment(
            exp_id=f"P5B_het_cdf_{hr['tensor'].split('.')[-2]}",
            phase="phase5b",
            hypothesis="Heteroscedastic row/col scale via exact Continuous-CDF lossless coding",
            scope=hr["tensor"],
            split="50/50_oot",
            n_weights=1,
            baseline_bpw=hr["global_cdf_bpw"],
            metric_in_sample=hr["cross_layer_ch_R2_oot"],
            metric_heldout=hr["rowcol_cdf_bpw"],
            overhead_bpw=hr["rowcol_overhead_bpw"],
            net_gain_bpw=hr["rowcol_net_gain_vs_glob_cdf"],
            status="positive" if hr["rowcol_net_gain_vs_glob_cdf"] > 0.02 else "marginal",
            details=hr,
        )
    for k_sp, v_sp in sp_res.items():
        gain = v_sp.get("gain_bpw", v_sp.get("gain_on_t1_bpw", v_sp.get("net_gain_bpw", 0.0)))
        log_experiment(
            exp_id=f"P5B_cdf_{k_sp}",
            phase="phase5b",
            hypothesis=f"Continuous-CDF lossless evaluation of {k_sp}",
            scope=k_sp,
            split="50/50_oot",
            n_weights=1,
            baseline_bpw=v_sp.get("glob_cdf", v_sp.get("glob_cdf_bpw", v_sp.get("glob_cdf_t1", 0.0))),
            metric_in_sample=0.0,
            metric_heldout=v_sp.get("ar_cdf_bpw", v_sp.get("pred_cdf", v_sp.get("pred_cdf_t1", v_sp.get("ar_cdf", 0.0)))),
            overhead_bpw=v_sp.get("perm_overhead_bpw", 0.0),
            net_gain_bpw=gain,
            status="positive" if gain > 0.05 else ("marginal" if gain > 0.01 else "negative"),
            details=v_sp,
        )

    print("\n=== PHASE 5B SUMMARY ===")
    print("FFT:", json.dumps(f_res["fft_localization"], indent=2))
    print("b0 in vis vs lm:", {k: v for k, v in f_res["b0_by_family"].items() if "vis" in k or "lm_mlp" in k or "lm_embed" in k})
    print("Heteroscedastic CDF:", json.dumps(het_res, indent=2))
    print("embed_tokens CDF:", json.dumps(emb_res, indent=2))
    print("Special CDF:", json.dumps(sp_res, indent=2))


if __name__ == "__main__":
    main()
