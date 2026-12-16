"""Phase 3: Subspace alignment, linear operators, neuron/head permutations (Git Re-Basin), joint SVD, and RoPE structure."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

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


def test_right_linear_op(
    m: LazyModel,
    key_a: str,
    key_b: str,
    label: str,
    ridge: float = 1e-2,
    ranks: List[int] = (32, 128, 256, 0),
) -> Dict[str, Any]:
    """Fit W_B ≈ W_A @ M on first 50% rows, evaluate on held-out 50% rows (rank=0 means full rank)."""
    ua = m.get_bf16_u16(key_a)
    ub = m.get_bf16_u16(key_b)
    fa = bf16_u16_to_float(ua)
    fb = bf16_u16_to_float(ub)
    assert fa.shape == fb.shape and fa.ndim == 2
    rows, cols = fa.shape
    half = rows // 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    A_tr = torch.from_numpy(fa[:half]).to(device)
    B_tr = torch.from_numpy(fb[:half]).to(device)
    A_va = torch.from_numpy(fa[half:]).to(device)
    B_va = torch.from_numpy(fb[half:]).to(device)

    XtX = A_tr.T @ A_tr + ridge * torch.eye(cols, device=device)
    M_full = torch.linalg.solve(XtX, A_tr.T @ B_tr)

    b_va_np = fb[half:]
    ub_va = ub[half:]
    h_base = empirical_entropy(ub_va, 65536)
    var_va = float(((B_va - B_va.mean()) ** 2).sum().item())

    # SVD of M_full for low-rank variants
    U_m, S_m, Vh_m = torch.linalg.svd(M_full, full_matrices=False)

    res_by_rank = []
    for r in ranks:
        if r == 0 or r >= cols:
            M_use = M_full
            n_op_params = cols * cols
        else:
            M_use = (U_m[:, :r] * S_m[:r]) @ Vh_m[:r, :]
            n_op_params = r * (cols + cols)
        pred_va = (A_va @ M_use).cpu().numpy()
        mse_va = float(((b_va_np - pred_va) ** 2).sum())
        r2_oot = float(1.0 - mse_va * b_va_np.size / max(var_va * b_va_np.size, 1e-30))
        # Exact var_va is sum over all elements
        r2_oot = float(1.0 - mse_va / max(var_va, 1e-30))

        u_pred = float_to_bf16_u16(pred_va)
        ulp_res = bf16_ulp_residual(ub_va, u_pred)
        h_res = empirical_entropy(ulp_res)
        # Cost of operator in bpw over full matrix (rows * cols)
        op_bpw = (n_op_params * 16.0) / (rows * cols)
        net_gain = h_base - h_res - op_bpw
        res_by_rank.append(
            {
                "rank": r if r > 0 else cols,
                "r2_oot": round(r2_oot, 6),
                "h_base_bpw": round(h_base, 5),
                "h_res_bpw": round(h_res, 5),
                "op_overhead_bpw": round(op_bpw, 5),
                "net_gain_bpw": round(net_gain, 5),
            }
        )

    del A_tr, B_tr, A_va, B_va, XtX, M_full, U_m, S_m, Vh_m, ua, ub, fa, fb
    cleanup()
    return {"label": label, "shape": [rows, cols], "variants": res_by_rank}


def test_mlp_neuron_permutation(m: LazyModel, l1: int, l2: int) -> Dict[str, Any]:
    """
    Git Re-Basin test for MLP neurons between layer l1 and l2.
    Split d=1024 columns 50/50 into match-split (0..512) and eval-split (512..1024)
    so permutation+sign matching CANNOT overfit.
    """
    g1 = m.get_f32(f"model.language_model.layers.{l1}.mlp.gate_proj.weight")
    u1 = m.get_f32(f"model.language_model.layers.{l1}.mlp.up_proj.weight")
    d1 = m.get_f32(f"model.language_model.layers.{l1}.mlp.down_proj.weight").T  # [3584, 1024]

    g2 = m.get_f32(f"model.language_model.layers.{l2}.mlp.gate_proj.weight")
    u2 = m.get_f32(f"model.language_model.layers.{l2}.mlp.up_proj.weight")
    d2 = m.get_f32(f"model.language_model.layers.{l2}.mlp.down_proj.weight").T

    ug2 = m.get_bf16_u16(f"model.language_model.layers.{l2}.mlp.gate_proj.weight")
    uu2 = m.get_bf16_u16(f"model.language_model.layers.{l2}.mlp.up_proj.weight")

    # Match split: cols 0..512
    sig1 = np.concatenate([g1[:, :512], u1[:, :512], d1[:, :512]], axis=1)
    sig2 = np.concatenate([g2[:, :512], u2[:, :512], d2[:, :512]], axis=1)
    sig1 /= np.linalg.norm(sig1, axis=1, keepdims=True) + 1e-12
    sig2 /= np.linalg.norm(sig2, axis=1, keepdims=True) + 1e-12
    sim = sig1 @ sig2.T  # [3584, 3584]

    # Allow sign flip: maximize |sim|
    row_ind, col_ind = linear_sum_assignment(-np.abs(sim))
    signs = np.where(sim[row_ind, col_ind] >= 0, 1.0, -1.0)

    # Evaluate on held-out cols 512..1024
    # Reorder layer 1 neurons to match layer 2: neuron col_ind[k] of L2 matches row_ind[k] of L1
    inv_perm = np.empty_like(col_ind)
    inv_signs = np.empty_like(signs)
    inv_perm[col_ind] = row_ind
    inv_signs[col_ind] = signs

    g1_aligned = g1[inv_perm, 512:] * inv_signs[:, None]
    u1_aligned = u1[inv_perm, 512:] * inv_signs[:, None]
    d1_aligned = d1[inv_perm, 512:] * inv_signs[:, None]

    g2_ev = g2[:, 512:]
    u2_ev = u2[:, 512:]
    d2_ev = d2[:, 512:]

    r_g = float(np.corrcoef(g1_aligned.ravel(), g2_ev.ravel())[0, 1])
    r_u = float(np.corrcoef(u1_aligned.ravel(), u2_ev.ravel())[0, 1])
    r_d = float(np.corrcoef(d1_aligned.ravel(), d2_ev.ravel())[0, 1])
    r_match = float(np.mean(np.abs(sim[row_ind, col_ind])))

    # ULP residual on gate_proj eval split
    alpha_g = float((g1_aligned * g2_ev).sum() / ((g1_aligned ** 2).sum() + 1e-12))
    pred_g = float_to_bf16_u16((alpha_g * g1_aligned).astype(np.float32))
    h_base = empirical_entropy(ug2[:, 512:], 65536)
    h_res = empirical_entropy(bf16_ulp_residual(ug2[:, 512:], pred_g))
    # Permutation overhead across gate+up+down = log2(3584!) + 3584 bits / (3 * 3584 * 1024)
    perm_bits = sum(math.log2(k) for k in range(1, 3585)) + 3584.0
    perm_bpw = perm_bits / (3 * 3584 * 1024)

    del g1, u1, d1, g2, u2, d2, ug2, uu2, sig1, sig2, sim
    cleanup()
    return {
        "pair": f"L{l1}->L{l2}",
        "mean_abs_cos_match_split": round(r_match, 5),
        "r_gate_eval": round(r_g, 5),
        "r_up_eval": round(r_u, 5),
        "r_down_eval": round(r_d, 5),
        "h_base_gate_eval": round(h_base, 5),
        "h_ulp_res_gate_eval": round(h_res, 5),
        "perm_overhead_bpw": round(perm_bpw, 5),
        "net_gain_bpw": round(h_base - h_res - perm_bpw, 5),
    }


def test_joint_svd_and_klt(m: LazyModel) -> Dict[str, Any]:
    """
    Compare individual layer singular spectrum vs stacked layers [W_0; ...; W_{K-1}],
    and test cross-layer channel KLT generalization (fit on L0..11, test on L12..23).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 1. Single layer vs stacked gate_proj (24 layers -> 86016 x 1024)
    # Build 1024x1024 covariance on train layers 0..11 and test layers 12..23
    cov_tr = torch.zeros((1024, 1024), dtype=torch.float64, device=device)
    cov_te = torch.zeros((1024, 1024), dtype=torch.float64, device=device)
    n_tr = 0
    n_te = 0
    single_sv_eff_rank = []
    for l in range(24):
        w = m.get_f32_torch(f"model.language_model.layers.{l}.mlp.gate_proj.weight", device=device).to(torch.float64)
        c = w.T @ w
        if l < 12:
            cov_tr += c
            n_tr += w.shape[0]
        else:
            cov_te += c
            n_te += w.shape[0]
        if l in (0, 12, 23):
            evals = torch.linalg.eigvalsh(c / w.shape[0]).clamp(min=1e-12)
            p = evals / evals.sum()
            eff_r = float(torch.exp(-(p * torch.log(p)).sum()).item())
            single_sv_eff_rank.append({"layer": l, "eff_rank_of_1024": round(eff_r, 2)})
        del w, c

    cov_tr /= n_tr
    cov_te /= n_te
    evals_tr, Q_tr = torch.linalg.eigh(cov_tr)
    # Projected variance on test layers using Q_tr
    proj_cov_te = Q_tr.T @ cov_te @ Q_tr
    diag_proj_te = torch.diag(proj_cov_te).clamp(min=1e-12)
    raw_diag_te = torch.diag(cov_te).clamp(min=1e-12)

    # Gaussian entropy saving per weight from diagonal scaling vs KLT whitening:
    # Raw channel-wise diag entropy vs KLT rotated entropy: 0.5 * mean(log2(raw_diag)) vs 0.5 * mean(log2(proj_diag))
    raw_gauss_diff = float(0.5 * (torch.log2(raw_diag_te.mean()) - torch.log2(raw_diag_te).mean()).item())
    klt_gauss_diff = float(0.5 * (torch.log2(diag_proj_te.mean()) - torch.log2(diag_proj_te).mean()).item())
    # Extra gain of full KLT over simple diagonal channel scaling:
    extra_klt_over_diag = klt_gauss_diff - raw_gauss_diff

    # Also check actual BF16 ULP/mantissa entropy after KLT rotation on L12.gate_proj (must be lossless, so check bit cost!)
    # Note: orthogonal transform of BF16 weights creates non-BF16 floats, so lossless KLT requires storing float residuals -> only helps if variance drops enough!
    p_tr = evals_tr.clamp(min=1e-12)
    p_tr = p_tr / p_tr.sum()
    stacked_eff_rank = float(torch.exp(-(p_tr * torch.log(p_tr)).sum()).item())

    del cov_tr, cov_te, evals_tr, Q_tr, proj_cov_te
    cleanup()
    return {
        "single_layer_eff_rank": single_sv_eff_rank,
        "stacked_L0_11_eff_rank_of_1024": round(stacked_eff_rank, 2),
        "test_L12_23_raw_channel_diag_gauss_gain_bpw": round(raw_gauss_diff, 5),
        "test_L12_23_klt_gauss_gain_bpw": round(klt_gauss_diff, 5),
        "extra_klt_over_channel_diag_bpw": round(extra_klt_over_diag, 5),
    }


def test_rope_structure(m: LazyModel) -> Dict[str, Any]:
    """Check 25% interleaved RoPE vs 75% NoPE dims in full_attention q_proj and k_proj."""
    res = []
    for l in [3, 11, 23]:
        uq = m.get_bf16_u16(f"model.language_model.layers.{l}.self_attn.q_proj.weight")
        # q_proj is [4096, 1024] -> 8 heads * 2 (Q, gate) * 256 head_dim
        # Even without knowing exact Q/gate split, head_dim=256 has 25% rotary = 64 dims
        fq = bf16_u16_to_float(uq).reshape(16, 256, 1024)
        # Check std across the 256 head_dim positions
        dim_std = fq.std(axis=(0, 2))
        rope_std = float(dim_std[:64].mean())
        nope_std = float(dim_std[64:].mean())
        # Pairwise correlation between adjacent dims (2k, 2k+1) in RoPE [0..64] vs NoPE [64..256]
        even_r = fq[:, 0:64:2, :].ravel()
        odd_r = fq[:, 1:64:2, :].ravel()
        r_pair_rope = float(np.corrcoef(even_r, odd_r)[0, 1])
        even_n = fq[:, 64:256:2, :].ravel()
        odd_n = fq[:, 65:256:2, :].ravel()
        r_pair_nope = float(np.corrcoef(even_n, odd_n)[0, 1])
        res.append(
            {
                "layer": l,
                "rope64_mean_std": round(rope_std, 6),
                "nope192_mean_std": round(nope_std, 6),
                "pair_2k_2k1_r_rope": round(r_pair_rope, 6),
                "pair_2k_2k1_r_nope": round(r_pair_nope, 6),
            }
        )
        del uq, fq
    cleanup()
    return {"rope_checks": res}


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    with LazyModel() as m:
        print("1. Testing cross-layer & within-layer linear operators W_B ≈ W_A @ M...", flush=True)
        lin_ops = [
            test_right_linear_op(m, "model.language_model.layers.0.mlp.gate_proj.weight", "model.language_model.layers.1.mlp.gate_proj.weight", "L0->L1.gate"),
            test_right_linear_op(m, "model.language_model.layers.12.mlp.gate_proj.weight", "model.language_model.layers.13.mlp.gate_proj.weight", "L12->L13.gate"),
            test_right_linear_op(m, "model.language_model.layers.12.mlp.gate_proj.weight", "model.language_model.layers.12.mlp.up_proj.weight", "L12.gate->up"),
            test_right_linear_op(m, "model.language_model.layers.12.linear_attn.in_proj_qkv.weight", "model.language_model.layers.13.linear_attn.in_proj_qkv.weight", "L12->L13.in_proj_qkv"),
            test_right_linear_op(m, "model.language_model.layers.23.mlp.gate_proj.weight", "mtp.layers.0.mlp.gate_proj.weight", "L23->mtp.gate"),
            test_right_linear_op(m, "model.language_model.layers.23.self_attn.q_proj.weight", "mtp.layers.0.self_attn.q_proj.weight", "L23->mtp.q_proj"),
            test_right_linear_op(m, "model.visual.blocks.5.mlp.linear_fc1.weight", "model.visual.blocks.6.mlp.linear_fc1.weight", "vis5->vis6.fc1"),
        ]

        print(f"2. Testing MLP neuron permutation + sign alignment ({time.time()-t0:.1f}s)...", flush=True)
        perm_tests = [
            test_mlp_neuron_permutation(m, 0, 1),
            test_mlp_neuron_permutation(m, 12, 13),
            test_mlp_neuron_permutation(m, 22, 23),
        ]

        print(f"3. Testing joint SVD & cross-layer channel KLT ({time.time()-t0:.1f}s)...", flush=True)
        klt_res = test_joint_svd_and_klt(m)

        print(f"4. Testing RoPE vs NoPE structure ({time.time()-t0:.1f}s)...", flush=True)
        rope_res = test_rope_structure(m)

    out = {
        "linear_operators": lin_ops,
        "mlp_neuron_permutations": perm_tests,
        "joint_svd_and_klt": klt_res,
        "rope_structure": rope_res,
    }
    with open(RESULTS_DIR / "phase3_subspace_alignment.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    for lo in lin_ops:
        best = max(lo["variants"], key=lambda v: v["net_gain_bpw"])
        log_experiment(
            exp_id=f"P3_linop_{lo['label']}",
            phase="phase3",
            hypothesis="Cross-layer / within-layer linear basis rotation W_B ≈ W_A @ M",
            scope=lo["label"],
            split="50/50_rows_oot",
            n_weights=int(np.prod(lo["shape"])),
            baseline_bpw=best["h_base_bpw"],
            metric_in_sample=best["r2_oot"],
            metric_heldout=best["h_res_bpw"],
            overhead_bpw=best["op_overhead_bpw"],
            net_gain_bpw=best["net_gain_bpw"],
            status="positive" if best["net_gain_bpw"] > 0.05 else "negative",
            details=lo,
        )

    for pt in perm_tests:
        log_experiment(
            exp_id=f"P3_perm_{pt['pair']}",
            phase="phase3",
            hypothesis="Git Re-Basin neuron permutation + sign alignment across layers",
            scope=pt["pair"],
            split="50/50_cols_oot",
            n_weights=3584 * 1024,
            baseline_bpw=pt["h_base_gate_eval"],
            metric_in_sample=pt["mean_abs_cos_match_split"],
            metric_heldout=pt["h_ulp_res_gate_eval"],
            overhead_bpw=pt["perm_overhead_bpw"],
            net_gain_bpw=pt["net_gain_bpw"],
            status="positive" if pt["net_gain_bpw"] > 0.05 else "negative",
            details=pt,
        )

    print("\n=== PHASE 3 SUMMARY ===")
    for lo in lin_ops:
        best = max(lo["variants"], key=lambda v: v["net_gain_bpw"])
        print(f"  LinOp {lo['label']:22s} | best rank={best['rank']:4d} | R2_oot={best['r2_oot']:+.5f} | net_gain={best['net_gain_bpw']:+.4f} bpw")
    for pt in perm_tests:
        print(f"  Perm  {pt['pair']:10s} | match_cos={pt['mean_abs_cos_match_split']:.4f} | eval_r_g={pt['r_gate_eval']:+.4f} | net_gain={pt['net_gain_bpw']:+.4f} bpw")
    print("  KLT:", klt_res)
    print("  RoPE:", rope_res)


if __name__ == "__main__":
    main()
