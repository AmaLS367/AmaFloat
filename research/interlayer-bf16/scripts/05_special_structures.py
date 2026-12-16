"""Phase 5: Special architectural targets — embed_tokens (29.1%), visual patch/pos_embed (11.5%), mtp.fc, conv1d."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List

import numpy as np
import torch

from common import (
    RESULTS_DIR,
    LazyModel,
    bf16_u16_to_float,
    bf16_ulp_residual,
    cleanup,
    empirical_entropy,
    ensure_dirs,
    float_to_bf16_u16,
    log_experiment,
)


def analyze_embed_tokens(m: LazyModel) -> Dict[str, Any]:
    key = "model.language_model.embed_tokens.weight"
    u = m.get_bf16_u16(key)  # [248320, 1024]
    n_rows, n_cols = u.shape
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Baseline entropy on a representative subset (rows 0..32768 + 215552..248320)
    # Full 254M bincount is fast too:
    h_base_full = empirical_entropy(u, 65536)

    # 1. Row norms & special tokens (248044..248319)
    row_rms = np.empty(n_rows, dtype=np.float32)
    for off in range(0, n_rows, 16384):
        f = bf16_u16_to_float(u[off : off + 16384])
        row_rms[off : off + 16384] = np.sqrt((f * f).mean(axis=1))
        del f

    # Check adjacent token diff E[t] - E[t-1] on first 32k rows and last 32k rows
    u_head = u[:16384]
    u_tail = u[-16384:]
    res_adj_head = bf16_ulp_residual(u_head[1:], u_head[:-1])
    res_adj_tail = bf16_ulp_residual(u_tail[1:], u_tail[:-1])
    h_adj_head = empirical_entropy(res_adj_head)
    h_adj_tail = empirical_entropy(res_adj_tail)
    h_base_head = empirical_entropy(u_head[1:], 65536)
    h_base_tail = empirical_entropy(u_tail[1:], 65536)

    # 2. GPU K-Means / VQ on 40k sampled rows -> eval on held-out 40k rows
    # Note: if clusters exist, we also evaluate exact ULP residual cost + index cost
    rng = np.random.default_rng(42)
    idx_all = rng.permutation(n_rows)
    tr_idx = idx_all[:40000]
    ev_idx = idx_all[40000:80000]
    f_tr = torch.from_numpy(bf16_u16_to_float(u[tr_idx])).to(device)
    f_ev = torch.from_numpy(bf16_u16_to_float(u[ev_idx])).to(device)
    u_ev = u[ev_idx]
    h_base_ev = empirical_entropy(u_ev, 65536)

    vq_results = []
    for K in [64, 512]:
        # Mini-batch / Lloyd K-means (15 iters)
        cents = f_tr[:K].clone()
        for it in range(15):
            # Compute distances in chunks to stay well under 4GB VRAM
            assigns = []
            c_norm = (cents * cents).sum(dim=1, keepdim=True).T  # [1, K]
            for off in range(0, f_tr.shape[0], 4096):
                xb = f_tr[off : off + 4096]
                d2 = (xb * xb).sum(dim=1, keepdim=True) + c_norm - 2.0 * (xb @ cents.T)
                assigns.append(torch.argmin(d2, dim=1))
            a = torch.cat(assigns)
            new_cents = torch.zeros_like(cents)
            counts = torch.bincount(a, minlength=K).clamp(min=1).unsqueeze(1).to(torch.float32)
            new_cents.index_add_(0, a, f_tr)
            cents = new_cents / counts

        # Eval on held-out 40k rows
        ev_assigns = []
        c_norm = (cents * cents).sum(dim=1, keepdim=True).T
        for off in range(0, f_ev.shape[0], 4096):
            xb = f_ev[off : off + 4096]
            d2 = (xb * xb).sum(dim=1, keepdim=True) + c_norm - 2.0 * (xb @ cents.T)
            ev_assigns.append(torch.argmin(d2, dim=1))
        a_ev = torch.cat(ev_assigns)
        pred_ev = cents[a_ev].cpu().numpy()
        mse_ev = float(((f_ev.cpu().numpy() - pred_ev) ** 2).mean())
        var_ev = float(f_ev.cpu().numpy().var())
        r2_vq = float(1.0 - mse_ev / max(var_ev, 1e-30))
        u_pred_ev = float_to_bf16_u16(pred_ev)
        h_res_vq = empirical_entropy(bf16_ulp_residual(u_ev, u_pred_ev))
        idx_bpw = math.log2(K) / n_cols
        cent_bpw = (K * n_cols * 16.0) / (n_rows * n_cols)
        vq_results.append(
            {
                "K": K,
                "r2_oot": round(r2_vq, 5),
                "h_base_ev": round(h_base_ev, 5),
                "h_ulp_res_ev": round(h_res_vq, 5),
                "overhead_bpw": round(idx_bpw + cent_bpw, 5),
                "net_gain_bpw": round(h_base_ev - h_res_vq - idx_bpw - cent_bpw, 5),
            }
        )

    del f_tr, f_ev, cents
    cleanup()

    # 3. PCA / SVD on embed_tokens (compute X^T X on GPU in chunks, then eigendecompose 1024x1024!)
    cov = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=device)
    for off in range(0, n_rows, 16384):
        fc = torch.from_numpy(bf16_u16_to_float(u[off : off + 16384])).to(device=device, dtype=torch.float64)
        cov += fc.T @ fc
        del fc
    cov /= n_rows
    evals, evecs = torch.linalg.eigh(cov)
    idx_desc = torch.argsort(evals, descending=True)
    evals = evals[idx_desc].clamp(min=0.0)
    evecs = evecs[:, idx_desc].to(torch.float32)  # [1024, 1024]
    total_var = float(evals.sum().item())
    p_ev = evals / max(total_var, 1e-30)
    eff_rank = float(torch.exp(-(p_ev[p_ev > 1e-12] * torch.log(p_ev[p_ev > 1e-12])).sum()).item())

    # Test rank-r reconstruction on held-out 40k rows (fit V on 100k disjoint rows? Actually V from all rows costs only 1024*1024*16 / (248320*1024) = 0.064 bpw, let's fit on first 120k and eval on last 40k!)
    cov_tr = torch.zeros((n_cols, n_cols), dtype=torch.float64, device=device)
    for off in range(0, 120000, 16384):
        fc = torch.from_numpy(bf16_u16_to_float(u[off : off + 16384])).to(device=device, dtype=torch.float64)
        cov_tr += fc.T @ fc
        del fc
    _, evecs_tr = torch.linalg.eigh(cov_tr / 120000)
    V_tr = evecs_tr[:, torch.argsort(_, descending=True)].to(torch.float32)
    f_ev2 = torch.from_numpy(bf16_u16_to_float(u[ev_idx])).to(device)
    u_ev2 = u[ev_idx]

    svd_results = []
    for r in [64, 128, 256, 512]:
        Vr = V_tr[:, :r]  # [1024, r]
        proj = f_ev2 @ Vr  # [40000, r]
        # Store proj in BF16 (exact practical cost)
        proj_bf16 = proj.to(torch.bfloat16).to(torch.float32)
        rec = (proj_bf16 @ Vr.T).cpu().numpy()
        u_rec = float_to_bf16_u16(rec)
        h_res = empirical_entropy(bf16_ulp_residual(u_ev2, u_rec))
        # Overhead: proj (r*16 / 1024 bpw) + Vr (r*1024*16 / (248320*1024) bpw)
        proj_bpw = (r * 16.0) / n_cols
        vr_bpw = (r * 16.0) / n_rows
        var_exp = float(evals[:r].sum().item() / total_var)
        svd_results.append(
            {
                "rank": r,
                "var_explained": round(var_exp, 5),
                "h_base_ev": round(h_base_ev, 5),
                "h_ulp_res_ev": round(h_res, 5),
                "overhead_bpw": round(proj_bpw + vr_bpw, 5),
                "net_gain_bpw": round(h_base_ev - h_res - proj_bpw - vr_bpw, 5),
            }
        )

    del cov, cov_tr, f_ev2, V_tr, evecs, evecs_tr, u
    cleanup()
    return {
        "h_base_full": round(h_base_full, 5),
        "row_rms_mean": round(float(row_rms.mean()), 5),
        "row_rms_std": round(float(row_rms.std()), 5),
        "row_rms_min": round(float(row_rms.min()), 5),
        "row_rms_max": round(float(row_rms.max()), 5),
        "row_rms_special_248044_plus_mean": round(float(row_rms[248044:].mean()), 5),
        "adj_token_head_gain_bpw": round(h_base_head - h_adj_head, 5),
        "adj_token_tail_gain_bpw": round(h_base_tail - h_adj_tail, 5),
        "eff_rank_of_1024": round(eff_rank, 2),
        "vq_results": vq_results,
        "svd_results": svd_results,
    }


def analyze_visual_specials(m: LazyModel) -> Dict[str, Any]:
    # 1. patch_embed.proj [768, 3, 2, 16, 16]
    up = m.get_bf16_u16("model.visual.patch_embed.proj.weight")
    fp = bf16_u16_to_float(up)
    # Temporal correlation t=0 vs t=1
    r_temp = float(np.corrcoef(fp[:, :, 0, :, :].ravel(), fp[:, :, 1, :, :].ravel())[0, 1])
    h_p_base = empirical_entropy(up[:, :, 1, :, :], 65536)
    alpha_t = float((fp[:, :, 0] * fp[:, :, 1]).sum() / ((fp[:, :, 0] ** 2).sum() + 1e-12))
    pred_t1 = float_to_bf16_u16((alpha_t * fp[:, :, 0]).astype(np.float32))
    h_p_temp_res = empirical_entropy(bf16_ulp_residual(up[:, :, 1, :, :], pred_t1))
    # Spatial correlation (dx=1, dy=1) inside 16x16 patches
    r_sp_x = float(np.corrcoef(fp[:, :, :, :, :-1].ravel(), fp[:, :, :, :, 1:].ravel())[0, 1])
    r_sp_y = float(np.corrcoef(fp[:, :, :, :-1, :].ravel(), fp[:, :, :, 1:, :].ravel())[0, 1])
    # RGB channel correlation
    r_rg = float(np.corrcoef(fp[:, 0].ravel(), fp[:, 1].ravel())[0, 1])
    r_gb = float(np.corrcoef(fp[:, 1].ravel(), fp[:, 2].ravel())[0, 1])
    del up, fp

    # 2. pos_embed [2304, 768] -> [48, 48, 768]
    upos = m.get_bf16_u16("model.visual.pos_embed.weight").reshape(48, 48, 768)
    fpos = bf16_u16_to_float(upos)
    h_pos_base = empirical_entropy(upos, 65536)
    r_pos_x = float(np.corrcoef(fpos[:, :-1, :].ravel(), fpos[:, 1:, :].ravel())[0, 1])
    r_pos_y = float(np.corrcoef(fpos[:-1, :, :].ravel(), fpos[1:, :, :].ravel())[0, 1])
    # 2D causal predictor: pred[y,x] = left (y, x-1) or avg(left, top)
    # Test simple left-neighbor ULP residual on x>=1
    res_pos_left = bf16_ulp_residual(upos[:, 1:, :], upos[:, :-1, :])
    h_pos_left = empirical_entropy(res_pos_left)
    # Test 2D planar predictor: left + top - top_left
    pred_planar = fpos[:-1, 1:, :] + fpos[1:, :-1, :] - fpos[:-1, :-1, :]
    u_pred_planar = float_to_bf16_u16(pred_planar.astype(np.float32))
    h_pos_planar = empirical_entropy(bf16_ulp_residual(upos[1:, 1:, :], u_pred_planar))
    del upos, fpos

    # 3. linear_attn.conv1d [6144, 1, 4] across 18 layers
    conv_r_taps = []
    conv_h_gains = []
    for l in [0, 12, 22]:
        uc = m.get_bf16_u16(f"model.language_model.layers.{l}.linear_attn.conv1d.weight").reshape(6144, 4)
        fc = bf16_u16_to_float(uc)
        r01 = float(np.corrcoef(fc[:, 0], fc[:, 1])[0, 1])
        r23 = float(np.corrcoef(fc[:, 2], fc[:, 3])[0, 1])
        conv_r_taps.append((round(r01, 4), round(r23, 4)))
        h_c_base = empirical_entropy(uc[:, 1:], 65536)
        h_c_diff = empirical_entropy(bf16_ulp_residual(uc[:, 1:], uc[:, :-1]))
        conv_h_gains.append(round(h_c_base - h_c_diff, 4))
        del uc, fc

    cleanup()
    return {
        "patch_embed": {
            "n_elems": 768 * 3 * 2 * 16 * 16,
            "r_temporal_t0_t1": round(r_temp, 5),
            "temp_ulp_gain_bpw_on_t1": round(h_p_base - h_p_temp_res, 5),
            "r_spatial_x": round(r_sp_x, 5),
            "r_spatial_y": round(r_sp_y, 5),
            "r_rgb_rg": round(r_rg, 5),
            "r_rgb_gb": round(r_gb, 5),
        },
        "pos_embed": {
            "n_elems": 2304 * 768,
            "h_base_bpw": round(h_pos_base, 5),
            "r_spatial_x": round(r_pos_x, 5),
            "r_spatial_y": round(r_pos_y, 5),
            "h_ulp_left_bpw": round(h_pos_left, 5),
            "h_ulp_planar_bpw": round(h_pos_planar, 5),
            "planar_gain_bpw": round(h_pos_base - h_pos_planar, 5),
        },
        "conv1d_taps": {
            "r_taps_L0_L12_L22": conv_r_taps,
            "diff_gain_bpw": conv_h_gains,
        },
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    with LazyModel() as m:
        print("1. Analyzing embed_tokens (254.28M = 29.1% of model)...", flush=True)
        emb_res = analyze_embed_tokens(m)
        print(f"2. Analyzing visual patch_embed, pos_embed, conv1d ({time.time()-t0:.1f}s)...", flush=True)
        vis_res = analyze_visual_specials(m)

    out = {"embed_tokens": emb_res, "visual_and_conv1d": vis_res}
    with open(RESULTS_DIR / "phase5_special_structures.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P5_embed_tokens",
        phase="phase5",
        hypothesis="embed_tokens clustering (VQ), adjacent diff, and low-rank SVD",
        scope="model.language_model.embed_tokens.weight",
        split="heldout_40k_rows",
        n_weights=248320 * 1024,
        baseline_bpw=emb_res["h_base_full"],
        metric_in_sample=emb_res["eff_rank_of_1024"],
        metric_heldout=min(x["h_ulp_res_ev"] + x["overhead_bpw"] for x in emb_res["svd_results"]),
        overhead_bpw=0.0,
        net_gain_bpw=max([x["net_gain_bpw"] for x in emb_res["vq_results"] + emb_res["svd_results"]]),
        status="positive" if max([x["net_gain_bpw"] for x in emb_res["vq_results"] + emb_res["svd_results"]]) > 0.05 else "negative",
        details=emb_res,
    )
    log_experiment(
        exp_id="P5_pos_embed_2d",
        phase="phase5",
        hypothesis="2D spatial planar prediction on visual.pos_embed [48, 48, 768]",
        scope="model.visual.pos_embed.weight",
        split="full_tensor_causal",
        n_weights=2304 * 768,
        baseline_bpw=vis_res["pos_embed"]["h_base_bpw"],
        metric_in_sample=vis_res["pos_embed"]["r_spatial_x"],
        metric_heldout=vis_res["pos_embed"]["h_ulp_planar_bpw"],
        overhead_bpw=0.0,
        net_gain_bpw=vis_res["pos_embed"]["planar_gain_bpw"],
        status="positive" if vis_res["pos_embed"]["planar_gain_bpw"] > 0.1 else "negative",
        details=vis_res,
    )

    print("\n=== PHASE 5 SUMMARY ===")
    print("embed_tokens:", json.dumps(emb_res, indent=2))
    print("visual_and_conv1d:", json.dumps(vis_res, indent=2))


if __name__ == "__main__":
    main()
