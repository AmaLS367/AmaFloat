"""Phase 2: Exhaustive direct & statistical inter-layer and within-layer dependency scan."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from common import (
    RESULTS_DIR,
    LazyModel,
    bf16_to_ord,
    bf16_u16_to_float,
    bf16_ulp_residual,
    cleanup,
    cond_cross_entropy_oot,
    empirical_entropy,
    ensure_dirs,
    float_to_bf16_u16,
    log_experiment,
)

FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23]
LIN_ATTN_LAYERS = [l for l in range(24) if l not in FULL_ATTN_LAYERS]


def analyze_pair(
    u_a: np.ndarray,
    u_b: np.ndarray,
    name_a: str,
    name_b: str,
    max_n: int = 4_000_000,
) -> Dict[str, Any]:
    """Strict 50/50 out-of-sample pairwise dependency metrics between two equal-sized BF16 arrays."""
    a = u_a.ravel()
    b = u_b.ravel()
    assert a.size == b.size, f"Size mismatch: {name_a} {a.size} vs {name_b} {b.size}"
    if a.size > max_n:
        a = a[:max_n]
        b = b[:max_n]
    n = int(a.size)
    half = n // 2

    fa = bf16_u16_to_float(a).astype(np.float64)
    fb = bf16_u16_to_float(b).astype(np.float64)

    # Split 50/50
    fa_tr, fa_va = fa[:half], fa[half:]
    fb_tr, fb_va = fb[:half], fb[half:]

    # Float linear regression B ~ alpha * A + beta on train, eval on val
    va_mean = fb_va.mean()
    va_var = float(((fb_va - va_mean) ** 2).sum())
    a_tr_c = fa_tr - fa_tr.mean()
    b_tr_c = fb_tr - fb_tr.mean()
    denom = float((a_tr_c * a_tr_c).sum())
    if denom > 1e-30 and va_var > 1e-30:
        alpha = float((a_tr_c * b_tr_c).sum() / denom)
        beta = float(fb_tr.mean() - alpha * fa_tr.mean())
        r_float = float(np.corrcoef(fa_va, fb_va)[0, 1])
        pred_va = alpha * fa_va + beta
        mse_va = float(((fb_va - pred_va) ** 2).sum())
        r2_oot = float(1.0 - mse_va / va_var)
    else:
        alpha, beta, r_float, r2_oot = 0.0, float(fb_tr.mean()), 0.0, 0.0
        pred_va = np.full_like(fb_va, beta)

    # Magnitude and exponent correlation on val
    abs_a_va = np.abs(fa_va)
    abs_b_va = np.abs(fb_va)
    r_abs = float(np.corrcoef(abs_a_va, abs_b_va)[0, 1]) if abs_a_va.std() > 1e-12 and abs_b_va.std() > 1e-12 else 0.0

    exp_a = ((a >> 7) & 0xFF).astype(np.int64)
    exp_b = ((b >> 7) & 0xFF).astype(np.int64)
    r_exp = float(np.corrcoef(exp_a[half:], exp_b[half:])[0, 1]) if exp_a[half:].std() > 1e-12 and exp_b[half:].std() > 1e-12 else 0.0

    # Exact & sign agreement
    exact_eq = float((a[half:] == b[half:]).mean())
    sign_a = (a >> 15) & 1
    sign_b = (b >> 15) & 1
    sign_agree = float((sign_a[half:] == sign_b[half:]).mean())

    # Out-of-sample marginal H(exp_B) vs conditional CE(exp_B | exp_A)
    # Remap active exponents or use full 256 (with alpha=0.05)
    h_exp_b_va = empirical_entropy(exp_b[half:], 256)
    ce_exp_b_given_a = cond_cross_entropy_oot(
        exp_a[:half], exp_b[:half], exp_a[half:], exp_b[half:], 256, 256, alpha=0.05
    )
    exp_gain_bpw = float(h_exp_b_va - ce_exp_b_given_a)

    # Shuffled null control for CE(exp_B | exp_A)
    rng = np.random.default_rng(12345)
    perm_tr = rng.permutation(half)
    perm_va = rng.permutation(n - half)
    ce_exp_shuf = cond_cross_entropy_oot(
        exp_a[:half][perm_tr], exp_b[:half], exp_a[half:][perm_va], exp_b[half:], 256, 256, alpha=0.05
    )

    # Per-bit OOT gain across all 16 bits
    bit_gains = []
    for k in range(15, -1, -1):
        bk_a = ((a >> k) & 1).astype(np.int64)
        bk_b = ((b >> k) & 1).astype(np.int64)
        hb_va = empirical_entropy(bk_b[half:], 2)
        ce_b_given_a = cond_cross_entropy_oot(
            bk_a[:half], bk_b[:half], bk_a[half:], bk_b[half:], 2, 2, alpha=0.5
        )
        bit_gains.append(round(hb_va - ce_b_given_a, 6))

    # Exact ULP residual entropy vs marginal ord(B) entropy on val
    u_pred_va = float_to_bf16_u16(pred_va.astype(np.float32))
    ulp_res_va = bf16_ulp_residual(b[half:], u_pred_va)
    h_u16_b_va = empirical_entropy(b[half:], 65536)
    h_ulp_res_va = empirical_entropy(ulp_res_va)
    ulp_gain_bpw = float(h_u16_b_va - h_ulp_res_va)

    return {
        "pair": f"{name_a} -> {name_b}",
        "n_eval": n - half,
        "alpha": round(alpha, 6),
        "r_float": round(r_float, 6),
        "r2_oot": round(r2_oot, 6),
        "r_abs": round(r_abs, 6),
        "r_exp": round(r_exp, 6),
        "exact_eq": round(exact_eq, 6),
        "sign_agree": round(sign_agree, 6),
        "H_exp_B_va": round(h_exp_b_va, 5),
        "CE_exp_B_given_A_oot": round(ce_exp_b_given_a, 5),
        "CE_exp_shuf_null": round(ce_exp_shuf, 5),
        "exp_gain_bpw": round(exp_gain_bpw, 5),
        "H_u16_B_va": round(h_u16_b_va, 5),
        "H_ulp_res_va": round(h_ulp_res_va, 5),
        "ulp_gain_bpw": round(ulp_gain_bpw, 5),
        "max_bit_gain_bpb": round(max(bit_gains), 6),
        "bit_gains_15_to_0": bit_gains,
    }


def multilayer_corr_ceiling(
    m: LazyModel,
    keys: List[str],
    label: str,
    max_elems: int = 2_000_000,
) -> Dict[str, Any]:
    """Build KxK correlation matrices for raw floats, |W|, and exp8, plus LOO R^2 on held-out half."""
    K = len(keys)
    # Determine common size
    _, shape0 = m.info(keys[0])
    n0 = int(np.prod(shape0))
    n = min(n0, max_elems)
    half = n // 2

    W = np.empty((K, n), dtype=np.float32)
    E = np.empty((K, n), dtype=np.float32)
    for i, k in enumerate(keys):
        u = m.get_bf16_u16(k).ravel()[:n]
        W[i] = bf16_u16_to_float(u)
        E[i] = ((u >> 7) & 0xFF).astype(np.float32)

    A = np.abs(W)
    Rw = np.corrcoef(W)
    Ra = np.corrcoef(A)
    Re = np.corrcoef(E)

    def gauss_redundancy(R: np.ndarray) -> float:
        sign, logdet = np.linalg.slogdet(R)
        if sign <= 0:
            return 0.0
        return float(-0.5 * logdet / (K * np.log(2.0)))

    # Leave-one-layer-out (predict last layer K-1 from layers 0..K-2 on train half, eval on val half)
    X_tr = W[:-1, :half].T  # (half, K-1)
    y_tr = W[-1, :half]
    X_va = W[:-1, half:].T
    y_va = W[-1, half:]
    # Ridge tiny for stability
    XtX = X_tr.T @ X_tr + 1e-4 * np.eye(K - 1)
    coef = np.linalg.solve(XtX, X_tr.T @ y_tr)
    pred_va = X_va @ coef
    y_var = float(((y_va - y_va.mean()) ** 2).sum())
    loo_r2 = float(1.0 - ((y_va - pred_va) ** 2).sum() / y_var) if y_var > 0 else 0.0

    # Off-diagonal max |r|
    mask = ~np.eye(K, dtype=bool)
    max_off_w = float(np.abs(Rw[mask]).max())
    max_off_a = float(np.abs(Ra[mask]).max())
    max_off_e = float(np.abs(Re[mask]).max())

    del W, A, E
    cleanup()
    return {
        "family": label,
        "K": K,
        "n_elems_used": n,
        "max_offdiag_abs_r_float": round(max_off_w, 6),
        "max_offdiag_abs_r_abs": round(max_off_a, 6),
        "max_offdiag_abs_r_exp": round(max_off_e, 6),
        "gauss_redundancy_float_bpw": round(gauss_redundancy(Rw), 6),
        "gauss_redundancy_abs_bpw": round(gauss_redundancy(Ra), 6),
        "gauss_redundancy_exp_bpw": round(gauss_redundancy(Re), 6),
        "loo_last_layer_r2_oot": round(loo_r2, 6),
        "Rw_adj_diag1": [round(float(Rw[i, i + 1]), 5) for i in range(K - 1)],
        "Ra_adj_diag1": [round(float(Ra[i, i + 1]), 5) for i in range(K - 1)],
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    pair_results: List[Dict[str, Any]] = []
    multilayer_results: List[Dict[str, Any]] = []
    channel_profiles: Dict[str, Any] = {}

    with LazyModel() as m:
        print("1. Scanning adjacent & skip cross-layer pairs...", flush=True)
        # LM MLP adjacent & skip-4
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            for l in [0, 1, 2, 11, 12, 22]:
                ka = f"model.language_model.layers.{l}.mlp.{proj}.weight"
                kb = f"model.language_model.layers.{l+1}.mlp.{proj}.weight"
                ua, ub = m.get_bf16_u16(ka), m.get_bf16_u16(kb)
                pair_results.append(analyze_pair(ua, ub, f"L{l}.{proj}", f"L{l+1}.{proj}"))
                del ua, ub
            # Skip-4
            ka = f"model.language_model.layers.3.mlp.{proj}.weight"
            kb = f"model.language_model.layers.7.mlp.{proj}.weight"
            ua, ub = m.get_bf16_u16(ka), m.get_bf16_u16(kb)
            pair_results.append(analyze_pair(ua, ub, f"L3.{proj}", f"L7.{proj}"))
            del ua, ub
            cleanup()

        # LM linear_attn adjacent
        for part in ["in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b", "conv1d"]:
            for l1, l2 in [(0, 1), (1, 2), (12, 13), (21, 22)]:
                ka = f"model.language_model.layers.{l1}.linear_attn.{part}.weight"
                kb = f"model.language_model.layers.{l2}.linear_attn.{part}.weight"
                ua, ub = m.get_bf16_u16(ka), m.get_bf16_u16(kb)
                pair_results.append(analyze_pair(ua, ub, f"L{l1}.lin.{part}", f"L{l2}.lin.{part}"))
                del ua, ub
            cleanup()

        # LM full_attn adjacent & MTP bridge
        for part in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
            for l1, l2 in [(3, 7), (11, 15), (19, 23)]:
                ka = f"model.language_model.layers.{l1}.self_attn.{part}.weight"
                kb = f"model.language_model.layers.{l2}.self_attn.{part}.weight"
                ua, ub = m.get_bf16_u16(ka), m.get_bf16_u16(kb)
                pair_results.append(analyze_pair(ua, ub, f"L{l1}.{part}", f"L{l2}.{part}"))
                del ua, ub
            # Bridge L23 -> mtp.layers.0
            ka = f"model.language_model.layers.23.self_attn.{part}.weight"
            kb = f"mtp.layers.0.self_attn.{part}.weight"
            ua, ub = m.get_bf16_u16(ka), m.get_bf16_u16(kb)
            pair_results.append(analyze_pair(ua, ub, f"L23.{part}", f"mtp.{part}"))
            del ua, ub
            cleanup()

        # MTP MLP vs L23 MLP
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            ka = f"model.language_model.layers.23.mlp.{proj}.weight"
            kb = f"mtp.layers.0.mlp.{proj}.weight"
            ua, ub = m.get_bf16_u16(ka), m.get_bf16_u16(kb)
            pair_results.append(analyze_pair(ua, ub, f"L23.mlp.{proj}", f"mtp.mlp.{proj}"))
            del ua, ub

        # Visual ViT adjacent
        for part in ["attn.qkv.weight", "attn.proj.weight", "mlp.linear_fc1.weight", "mlp.linear_fc2.weight", "norm1.weight", "norm2.weight"]:
            for l in [0, 5, 10]:
                ka = f"model.visual.blocks.{l}.{part}"
                kb = f"model.visual.blocks.{l+1}.{part}"
                ua, ub = m.get_bf16_u16(ka), m.get_bf16_u16(kb)
                pair_results.append(analyze_pair(ua, ub, f"vis{l}.{part}", f"vis{l+1}.{part}"))
                del ua, ub
            cleanup()

        # LM LayerNorms
        for l in [0, 3, 11, 22]:
            for nm in ["input_layernorm", "post_attention_layernorm"]:
                ka = f"model.language_model.layers.{l}.{nm}.weight"
                kb = f"model.language_model.layers.{l+1}.{nm}.weight"
                ua, ub = m.get_bf16_u16(ka), m.get_bf16_u16(kb)
                pair_results.append(analyze_pair(ua, ub, f"L{l}.{nm}", f"L{l+1}.{nm}"))
                del ua, ub

        print(f"2. Scanning within-layer coupled pairs ({time.time()-t0:.1f}s)...", flush=True)
        for l in [0, 12, 23]:
            ug = m.get_bf16_u16(f"model.language_model.layers.{l}.mlp.gate_proj.weight")
            uu = m.get_bf16_u16(f"model.language_model.layers.{l}.mlp.up_proj.weight")
            ud = m.get_bf16_u16(f"model.language_model.layers.{l}.mlp.down_proj.weight")
            pair_results.append(analyze_pair(ug, uu, f"L{l}.gate", f"L{l}.up"))
            pair_results.append(analyze_pair(ug, ud.T, f"L{l}.gate", f"L{l}.down.T"))
            del ug, uu, ud
        # full_attn q_proj halves (4096 = 8 heads * 256 * 2?) vs interleaved
        for l in [3, 23]:
            uq = m.get_bf16_u16(f"model.language_model.layers.{l}.self_attn.q_proj.weight")
            uk = m.get_bf16_u16(f"model.language_model.layers.{l}.self_attn.k_proj.weight")
            uv = m.get_bf16_u16(f"model.language_model.layers.{l}.self_attn.v_proj.weight")
            uo = m.get_bf16_u16(f"model.language_model.layers.{l}.self_attn.o_proj.weight")
            pair_results.append(analyze_pair(uq[:2048], uq[2048:], f"L{l}.q_half0", f"L{l}.q_half1"))
            # Also check interleaved [8 heads, 2, 256, 1024]
            uq_h = uq.reshape(8, 2, 256, 1024)
            pair_results.append(analyze_pair(uq_h[:, 0], uq_h[:, 1], f"L{l}.q_headQ", f"L{l}.q_headGate"))
            pair_results.append(analyze_pair(uq_h[:, 0], uo.T.reshape(8, 256, 1024), f"L{l}.q_headQ", f"L{l}.o_proj.T"))
            pair_results.append(analyze_pair(uk, uv, f"L{l}.k_proj", f"L{l}.v_proj"))
            del uq, uk, uv, uo, uq_h
        # linear_attn coupled pairs
        for l in [0, 12]:
            uqkv = m.get_bf16_u16(f"model.language_model.layers.{l}.linear_attn.in_proj_qkv.weight")
            uz = m.get_bf16_u16(f"model.language_model.layers.{l}.linear_attn.in_proj_z.weight")
            uo = m.get_bf16_u16(f"model.language_model.layers.{l}.linear_attn.out_proj.weight")
            pair_results.append(analyze_pair(uqkv[0:2048], uqkv[2048:4096], f"L{l}.lin_Q", f"L{l}.lin_K"))
            pair_results.append(analyze_pair(uqkv[2048:4096], uqkv[4096:6144], f"L{l}.lin_K", f"L{l}.lin_V"))
            pair_results.append(analyze_pair(uqkv[4096:6144], uz, f"L{l}.lin_V", f"L{l}.lin_Z"))
            pair_results.append(analyze_pair(uz, uo.T, f"L{l}.lin_Z", f"L{l}.lin_out.T"))
            del uqkv, uz, uo
        # mtp.fc halves
        umtp = m.get_bf16_u16("mtp.fc.weight")
        pair_results.append(analyze_pair(umtp[:, :1024], umtp[:, 1024:], "mtp.fc_L", "mtp.fc_R"))
        del umtp
        cleanup()

        print(f"3. Multi-layer Gaussian linear ceilings ({time.time()-t0:.1f}s)...", flush=True)
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            keys = [f"model.language_model.layers.{l}.mlp.{proj}.weight" for l in range(24)] + [
                f"mtp.layers.0.mlp.{proj}.weight"
            ]
            multilayer_results.append(multilayer_corr_ceiling(m, keys, f"lm_mlp_{proj}_plus_mtp"))
        for part in ["in_proj_qkv", "in_proj_z", "out_proj", "in_proj_a", "in_proj_b"]:
            keys = [f"model.language_model.layers.{l}.linear_attn.{part}.weight" for l in LIN_ATTN_LAYERS]
            multilayer_results.append(multilayer_corr_ceiling(m, keys, f"lm_linattn_{part}"))
        for part in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            keys = [f"model.language_model.layers.{l}.self_attn.{part}.weight" for l in FULL_ATTN_LAYERS] + [
                f"mtp.layers.0.self_attn.{part}.weight"
            ]
            multilayer_results.append(multilayer_corr_ceiling(m, keys, f"lm_fullattn_{part}_plus_mtp"))
        for part in ["attn.qkv.weight", "attn.proj.weight", "mlp.linear_fc1.weight", "mlp.linear_fc2.weight"]:
            keys = [f"model.visual.blocks.{l}.{part}" for l in range(12)]
            multilayer_results.append(multilayer_corr_ceiling(m, keys, f"vis_{part}"))

        print(f"4. Residual-stream channel RMS profiles across layers ({time.time()-t0:.1f}s)...", flush=True)
        # Compute 1024-dim channel RMS for gate_proj (cols), down_proj (rows), input_layernorm across L0..23
        gate_ch_rms = np.zeros((24, 1024), dtype=np.float64)
        down_ch_rms = np.zeros((24, 1024), dtype=np.float64)
        ln_in = np.zeros((24, 1024), dtype=np.float64)
        ln_post = np.zeros((24, 1024), dtype=np.float64)
        for l in range(24):
            fg = m.get_f32(f"model.language_model.layers.{l}.mlp.gate_proj.weight")
            gate_ch_rms[l] = np.sqrt((fg * fg).mean(axis=0))
            del fg
            fd = m.get_f32(f"model.language_model.layers.{l}.mlp.down_proj.weight")
            down_ch_rms[l] = np.sqrt((fd * fd).mean(axis=1))
            del fd
            ln_in[l] = m.get_f32(f"model.language_model.layers.{l}.input_layernorm.weight")
            ln_post[l] = m.get_f32(f"model.language_model.layers.{l}.post_attention_layernorm.weight")
        # Also embed_tokens column RMS (chunked)
        emb_sq = np.zeros(1024, dtype=np.float64)
        u_emb = m.get_bf16_u16("model.language_model.embed_tokens.weight")
        for off in range(0, u_emb.shape[0], 16384):
            fe = bf16_u16_to_float(u_emb[off : off + 16384]).astype(np.float64)
            emb_sq += (fe * fe).sum(axis=0)
            del fe
        emb_ch_rms = np.sqrt(emb_sq / u_emb.shape[0])
        del u_emb

        R_gate_ch = np.corrcoef(gate_ch_rms)
        R_down_ch = np.corrcoef(down_ch_rms)
        R_ln_in = np.corrcoef(ln_in)
        R_ln_post = np.corrcoef(ln_post)
        mask24 = ~np.eye(24, dtype=bool)
        channel_profiles = {
            "gate_col_rms_adj_r": [round(float(R_gate_ch[i, i + 1]), 4) for i in range(23)],
            "gate_col_rms_mean_offdiag_r": round(float(R_gate_ch[mask24].mean()), 4),
            "down_row_rms_adj_r": [round(float(R_down_ch[i, i + 1]), 4) for i in range(23)],
            "down_row_rms_mean_offdiag_r": round(float(R_down_ch[mask24].mean()), 4),
            "ln_in_adj_r": [round(float(R_ln_in[i, i + 1]), 4) for i in range(23)],
            "ln_post_adj_r": [round(float(R_ln_post[i, i + 1]), 4) for i in range(23)],
            "emb_vs_L0_gate_ch_r": round(float(np.corrcoef(emb_ch_rms, gate_ch_rms[0])[0, 1]), 4),
            "emb_vs_L23_down_ch_r": round(float(np.corrcoef(emb_ch_rms, down_ch_rms[23])[0, 1]), 4),
            "gate_col_rms_cv_across_channels": [round(float(gate_ch_rms[l].std() / gate_ch_rms[l].mean()), 4) for l in range(24)],
            "down_row_rms_cv_across_channels": [round(float(down_ch_rms[l].std() / down_ch_rms[l].mean()), 4) for l in range(24)],
        }
        cleanup()

    out = {
        "pair_results": pair_results,
        "multilayer_results": multilayer_results,
        "channel_profiles": channel_profiles,
    }
    with open(RESULTS_DIR / "phase2_interlayer_scan.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # Log top findings to experiments.jsonl
    top_pairs = sorted(pair_results, key=lambda x: -max(abs(x["r_float"]), x["r_abs"], x["exp_gain_bpw"], x["ulp_gain_bpw"]))[:10]
    for tp in top_pairs:
        status = "positive" if (tp["ulp_gain_bpw"] > 0.05 or tp["exp_gain_bpw"] > 0.05) else ("marginal" if max(abs(tp["r_float"]), tp["r_abs"]) > 0.05 else "negative")
        log_experiment(
            exp_id=f"P2_pair_{tp['pair'].replace(' ', '_').replace('->', 'to')}",
            phase="phase2",
            hypothesis="Direct coordinate-wise dependency between coupled/adjacent tensors",
            scope=tp["pair"],
            split="50/50_oot",
            n_weights=tp["n_eval"] * 2,
            baseline_bpw=tp["H_u16_B_va"],
            metric_in_sample=tp["r_float"],
            metric_heldout=tp["H_ulp_res_va"],
            overhead_bpw=0.0,
            net_gain_bpw=tp["ulp_gain_bpw"],
            status=status,
            details=tp,
        )

    print("\n=== PHASE 2 TOP PAIRS BY |r_float| / r_abs / exp_gain ===")
    for tp in top_pairs[:12]:
        print(
            f"  {tp['pair']:34s} | r={tp['r_float']:+.4f} | r_abs={tp['r_abs']:+.4f} | "
            f"exp_gain={tp['exp_gain_bpw']:+.4f} | ulp_gain={tp['ulp_gain_bpw']:+.4f} | max_bit={tp['max_bit_gain_bpb']:+.4f}"
        )
    print("\n=== MULTILAYER GAUSSIAN CEILINGS ===")
    for mr in multilayer_results:
        print(
            f"  {mr['family']:26s} (K={mr['K']:2d}) | max|r|={mr['max_offdiag_abs_r_float']:.4f} | "
            f"max|r_abs|={mr['max_offdiag_abs_r_abs']:.4f} | G_float={mr['gauss_redundancy_float_bpw']:.4f} | "
            f"G_abs={mr['gauss_redundancy_abs_bpw']:.4f} | LOO_R2={mr['loo_last_layer_r2_oot']:+.4f}"
        )
    print("\n=== CHANNEL RMS PROFILES ===")
    print(json.dumps(channel_profiles, indent=2))


if __name__ == "__main__":
    main()
