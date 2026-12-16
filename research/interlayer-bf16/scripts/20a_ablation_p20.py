#!/usr/bin/env python3
"""
Phase 20A Ablation:
Compare P19 (W=2, L2-OLS, per-block CDF) vs P20 (W=6, Whitened-IRLS, omp_het, streaming CDF,
type-specific ColChol bc=32) on representative LM matrices, plus embed_tokens [140k:+4k] slice.
"""
import gc
import io
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LazyModel, RESULTS_DIR, bf16_u16_to_float, ensure_dirs, log_experiment
from p18_codec_core import build_emp_lut_f32, cdf_encode_bytes, encode_rans_u8_bytes, sinkhorn_l1, write_quant_1d
from p19_codec_core import write_cdf_matrix_unified
from p20_codec_core import StreamCdfEncoder, build_block_chol, update_running_cov, write_cdf_matrix_v20


def search_omp_ablation(
    target_u16: np.ndarray,
    ext_bank_u16: np.ndarray | None,
    block_size: int,
    K_max: int,
    use_whiten_irls: bool,
    pen_bits: float,
):
    N, D = target_u16.shape
    M = 0 if ext_bank_u16 is None else ext_bank_u16.shape[0]
    pool_u16 = np.vstack([ext_bank_u16, target_u16]) if ext_bank_u16 is not None else target_u16
    pool_total = M + N
    device = "cuda"
    tgt_f32 = bf16_u16_to_float(target_u16)

    if use_whiten_irls:
        _, col_s = sinkhorn_l1(np.maximum(np.abs(tgt_f32), 1e-12), iters=3)
        inv_c_t = torch.from_numpy((1.0 / np.maximum(col_s, 1e-6)).astype(np.float32)).to(device)
    else:
        inv_c_t = torch.ones(D, dtype=torch.float32, device=device)

    xn_gpu = torch.empty((pool_total, D), dtype=torch.float16, device=device)
    for c0 in range(0, pool_total, 8192):
        c1 = min(c0 + 8192, pool_total)
        xc = torch.from_numpy(bf16_u16_to_float(pool_u16[c0:c1])).to(device=device, dtype=torch.float32) * inv_c_t
        xn_gpu[c0:c1] = (xc / torch.clamp(torch.linalg.norm(xc, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        del xc

    tgt_w_t = torch.from_numpy(tgt_f32).to(device) * inv_c_t
    res_w = tgt_w_t.clone()
    err_hist = [
        res_w.abs().mean(dim=1).cpu().numpy()
        if use_whiten_irls
        else (res_w * res_w).sum(dim=1).cpu().numpy()
    ]
    w_hist = [np.zeros((N, 0), dtype=np.float32)]
    chosen = []
    blk_start_t = torch.from_numpy(M + (np.arange(N) // block_size) * block_size).to(device)

    for k in range(1, K_max + 1):
        if use_whiten_irls:
            r_scale = torch.clamp(res_w.abs().mean(dim=1, keepdim=True), min=1e-6)
            r_rob = torch.clamp(res_w / r_scale, -4.0, 4.0)
            rn = (r_rob / torch.clamp(torch.linalg.norm(r_rob, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        else:
            rn = (res_w / torch.clamp(torch.linalg.norm(res_w, dim=1, keepdim=True), min=1e-8)).to(torch.float16)

        best_v = torch.full((N,), -2.0, device=device, dtype=torch.float32)
        best_i = torch.zeros((N,), dtype=torch.long, device=device)
        for p0 in range(0, pool_total, 16384):
            p1 = min(p0 + 16384, pool_total)
            sim = (rn @ xn_gpu[p0:p1].T).abs().float()
            col_ids = torch.arange(p0, p1, device=device).unsqueeze(0)
            sim = sim.masked_fill(col_ids >= blk_start_t.unsqueeze(1), -1.0)
            for prev in chosen:
                m = (prev >= p0) & (prev < p1)
                if m.any():
                    sim[m, prev[m] - p0] = -1.0
            v, idx = sim.max(dim=1)
            bt = v > best_v
            best_v = torch.where(bt, v, best_v)
            best_i = torch.where(bt, idx + p0, best_i)
        chosen.append(best_i)

        X_w = torch.cat(
            [
                (torch.from_numpy(bf16_u16_to_float(pool_u16[idx_t.cpu().numpy()])).to(device) * inv_c_t).unsqueeze(-1)
                for idx_t in chosen
            ],
            dim=-1,
        )
        XtX = torch.einsum("nci,ncj->nij", X_w, X_w) + 1e-4 * torch.eye(k, device=device)[None]
        Xty = torch.einsum("nci,nc->ni", X_w, tgt_w_t)
        w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        res_w = tgt_w_t - torch.einsum("ncs,ns->nc", X_w, w)

        if use_whiten_irls:
            for _ in range(2):
                rs = torch.clamp(res_w.abs().mean(dim=1, keepdim=True), min=1e-6)
                wt = 1.0 / (res_w.abs() / rs + 0.5)
                Xw_wt = X_w * wt.unsqueeze(-1)
                XtX = torch.einsum("nci,ncj->nij", Xw_wt, X_w) + 1e-4 * torch.eye(k, device=device)[None]
                Xty = torch.einsum("nci,nc->ni", Xw_wt, tgt_w_t)
                w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
                res_w = tgt_w_t - torch.einsum("ncs,ns->nc", X_w, w)

        if M == 0:
            res_w[:block_size] = tgt_w_t[:block_size]
        err_hist.append(
            res_w.abs().mean(dim=1).cpu().numpy()
            if use_whiten_irls
            else (res_w * res_w).sum(dim=1).cpu().numpy()
        )
        w_hist.append(np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0))

    idx_all = np.stack([c.cpu().numpy() for c in chosen], axis=1).astype(np.int32)
    del xn_gpu, tgt_w_t, res_w, pool_u16
    torch.cuda.empty_cache()

    mult = D if use_whiten_irls else 0.5 * D
    scores = np.stack([mult * np.log2(np.maximum(err_hist[k], 1e-12)) + k * pen_bits for k in range(K_max + 1)], axis=1)
    if M == 0:
        scores[:block_size, 1:] = 1e18
    k_arr = np.argmin(scores, axis=1).astype(np.uint8)

    all_i, all_p, all_s, all_c = [], [], [], []
    for r in range(N):
        kr = int(k_arr[r])
        if kr > 0:
            all_i.append(idx_all[r, :kr])
            all_p.append(np.full(kr, M + r, dtype=np.int32))
            all_s.append(np.arange(kr, dtype=np.uint8))
            all_c.append(w_hist[kr][r])
    cat_i = np.concatenate(all_i) if all_i else np.zeros(0, dtype=np.int32)
    cat_p = np.concatenate(all_p) if all_p else np.zeros(0, dtype=np.int32)
    cat_s = np.concatenate(all_s) if all_s else np.zeros(0, dtype=np.uint8)
    cat_c = np.concatenate(all_c) if all_c else np.zeros(0, dtype=np.float32)
    return k_arr, cat_i, cat_p, cat_s, cat_c


def load_layers_bank(lm: LazyModel, layers: list[int]):
    mats = []
    for l in layers:
        pfx = f"model.language_model.layers.{l}"
        for suf in [
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "linear_attn.out_proj.weight",
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
        ]:
            k = f"{pfx}.{suf}"
            if k in lm.keys:
                u = lm.get_bf16_u16(k)
                mats.append(u if u.shape[1] == 1024 else np.ascontiguousarray(u.T))
    return np.vstack(mats) if mats else None


def fit_type_cov(lm: LazyModel, layers: list[int], suffixes: list[str], D: int = 1024):
    cov = np.zeros((D, D), dtype=np.float64)
    for l in layers:
        pfx = f"model.language_model.layers.{l}"
        for suf in suffixes:
            k = f"{pfx}.{suf}"
            if k in lm.keys:
                u = lm.get_bf16_u16(k)
                xf = bf16_u16_to_float(u if u.shape[1] == D else u.T)
                update_running_cov(cov, xf, normalize_rows=True)
    return cov


def main():
    ensure_dirs()
    lm = LazyModel()

    w0 = bf16_u16_to_float(lm.get_bf16_u16("model.language_model.layers.12.mlp.down_proj.weight").T.copy())
    sr0, sc0 = sinkhorn_l1(np.maximum(np.abs(w0), 1e-12), iters=4)
    lut0 = build_emp_lut_f32((w0 / (sr0[:, None] * sc0[None, :])).ravel()[::16]).astype(np.float32).astype(np.float64)

    cases = [
        ("L12.gate", 12, "model.language_model.layers.12.mlp.gate_proj.weight", False, ["mlp.gate_proj.weight", "mlp.up_proj.weight"], 32),
        ("L12.down.T", 12, "model.language_model.layers.12.mlp.down_proj.weight", True, ["mlp.down_proj.weight"], 32),
        ("L12.lin.O.T", 12, "model.language_model.layers.12.linear_attn.out_proj.weight", True, ["linear_attn.out_proj.weight", "self_attn.o_proj.weight"], 16),
        ("L20.gate", 20, "model.language_model.layers.20.mlp.gate_proj.weight", False, ["mlp.gate_proj.weight", "mlp.up_proj.weight"], 32),
        ("L23.o_proj.T", 23, "model.language_model.layers.23.self_attn.o_proj.weight", True, ["linear_attn.out_proj.weight", "self_attn.o_proj.weight"], 16),
    ]

    emb_even = np.ascontiguousarray(lm.get_bf16_u16("model.language_model.embed_tokens.weight")[::2])
    lm_results = []

    for name, l, key, tr, cov_sufs, bs in cases:
        u = lm.get_bf16_u16(key)
        if tr:
            u = np.ascontiguousarray(u.T)
        N, D = u.shape

        # P19 baseline: W=2, L2-OLS, K_max=8, pen=20.0, write_cdf_matrix_unified
        bk_w2 = load_layers_bank(lm, list(range(max(0, l - 2), l)))
        k19, ci19, cp19, cs19, cc19 = search_omp_ablation(u, bk_w2, bs, 8, use_whiten_irls=False, pen_bits=20.0)
        b19 = io.BytesIO()
        write_cdf_matrix_unified(b19, u, [], bk_w2, 0, lut0, bs, 8, k19, None, ci19, cp19, cs19, cc19, use_het=True)
        bpw19 = b19.tell() * 8.0 / (N * D)
        del bk_w2

        # P20: W=6 (+ emb_even if l >= 14), Whitened-IRLS, K_max=10, pen=25.0, ColChol bc=32, streaming CDF
        bk_w6 = load_layers_bank(lm, list(range(max(0, l - 6), l)))
        if l >= 14:
            bk_w6 = np.vstack([emb_even, bk_w6])
        cov = fit_type_cov(lm, list(range(l)), cov_sufs, D=D)
        A = build_block_chol(cov, bc=32, reg_mult=5e-3)
        k20, ci20, cp20, cs20, cc20 = search_omp_ablation(u, bk_w6, bs, 10, use_whiten_irls=True, pen_bits=25.0)
        b20 = io.BytesIO()
        write_cdf_matrix_v20(b20, u, [], bk_w6, 0, lut0, bs, 10, k20, None, ci20, cp20, cs20, cc20, col_chol_A=A, bc=32, use_het=True)
        bpw20 = b20.tell() * 8.0 / (N * D)
        del bk_w6

        rec = {
            "name": name,
            "p19_bytes": int(b19.tell()),
            "p19_bpw": round(bpw19, 5),
            "p20_bytes": int(b20.tell()),
            "p20_bpw": round(bpw20, 5),
            "gain_bpw": round(bpw19 - bpw20, 5),
            "gain_bytes": int(b19.tell() - b20.tell()),
        }
        lm_results.append(rec)
        print(f"{name:14s}: P19={bpw19:.5f} ({b19.tell():,} B) -> P20={bpw20:.5f} ({b20.tell():,} B) | gain={bpw19-bpw20:+.5f} bpw ({rec['gain_bytes']:+,} B)", flush=True)
        gc.collect()

    del emb_even
    gc.collect()

    # Embed_tokens slice [140000:144096] ablation: P19 (B=1024, K=10) vs P20 (B=512, K=12 + ColChol + StreamCDF)
    u_emb = lm.get_bf16_u16("model.language_model.embed_tokens.weight")
    u_fit_chol = u_emb[120000:140000]
    u_ev = u_emb[140000:144096]
    u_pool = u_emb[:140000]

    # P19-style on slice (K=10, pen=20, per-block CDF)
    k_e19, ci_e19, cp_e19, cs_e19, cc_e19 = search_omp_ablation(u_ev, u_pool, 1024, 10, use_whiten_irls=False, pen_bits=20.0)
    b_e19 = io.BytesIO()
    write_cdf_matrix_unified(b_e19, u_ev, [], u_pool, 0, lut0, 1024, 10, k_e19, None, ci_e19, cp_e19, cs_e19, cc_e19, use_het=False)
    bpw_e19 = b_e19.tell() * 8.0 / u_ev.size

    # P20-style on slice (B=512, K=12, pen=20, ColChol from OMP residuals on 120k..140k, StreamCDF)
    cov_emb = np.zeros((1024, 1024), dtype=np.float64)
    for c0 in range(0, len(u_fit_chol), 2048):
        c1 = min(c0 + 2048, len(u_fit_chol))
        u_sub = u_fit_chol[c0:c1]
        kf, cif, _, _, ccf = search_omp_ablation(u_sub, u_emb[:120000], 512, 12, use_whiten_irls=False, pen_bits=20.0)
        mu_sub = np.zeros((len(u_sub), 1024), dtype=np.float32)
        ptr = 0
        for r in range(len(u_sub)):
            kr = int(kf[r])
            if kr > 0:
                mu_sub[r] = (ccf[ptr:ptr+kr, None] * bf16_u16_to_float(u_emb[cif[ptr:ptr+kr]])).sum(axis=0)
                ptr += kr
        update_running_cov(cov_emb, bf16_u16_to_float(u_sub) - mu_sub, normalize_rows=False)
    A_emb = build_block_chol(cov_emb, bc=32, reg_mult=2e-3)

    k_e20, ci_e20, cp_e20, cs_e20, cc_e20 = search_omp_ablation(u_ev, u_pool, 512, 12, use_whiten_irls=False, pen_bits=20.0)
    b_e20 = io.BytesIO()
    write_cdf_matrix_v20(b_e20, u_ev, [], u_pool, 0, lut0, 512, 12, k_e20, None, ci_e20, cp_e20, cs_e20, cc_e20, col_chol_A=A_emb, bc=32, use_het=True)
    bpw_e20 = b_e20.tell() * 8.0 / u_ev.size

    emb_rec = {
        "name": "embed_tokens[140k:+4k]",
        "p19_bytes": int(b_e19.tell()),
        "p19_bpw": round(bpw_e19, 5),
        "p20_bytes": int(b_e20.tell()),
        "p20_bpw": round(bpw_e20, 5),
        "gain_bpw": round(bpw_e19 - bpw_e20, 5),
        "gain_bytes": int(b_e19.tell() - b_e20.tell()),
    }
    print(f"embed[140k:+4k]: P19={bpw_e19:.5f} -> P20={bpw_e20:.5f} | gain={bpw_e19-bpw_e20:+.5f} bpw ({emb_rec['gain_bytes']:+,} B)", flush=True)

    lm.close()

    out_path = os.path.join(RESULTS_DIR, "phase20a_ablation.json")
    with open(out_path, "w") as f:
        json.dump({"phase": "20A", "lm_results": lm_results, "embed_result": emb_rec}, f, indent=2)
    print(f"Saved {out_path}", flush=True)

    for r in lm_results + [emb_rec]:
        log_experiment(
            exp_id=f"p20a_{r['name']}",
            phase="20A",
            hypothesis="W=6 + Whitened-IRLS + omp_het + streaming CDF + type-specific ColChol(bc=32)",
            scope=r["name"],
            split="causal_heldout",
            n_weights=3584 * 1024 if "down" in r["name"] or "gate" in r["name"] else 2048 * 1024,
            baseline_bpw=r["p19_bpw"],
            metric_in_sample=r["p20_bpw"],
            metric_heldout=r["p20_bpw"],
            overhead_bpw=0.0,
            net_gain_bpw=r["gain_bpw"],
            status="PASS" if r["gain_bpw"] > 0 else "FAIL",
            details=r,
        )


if __name__ == "__main__":
    main()
