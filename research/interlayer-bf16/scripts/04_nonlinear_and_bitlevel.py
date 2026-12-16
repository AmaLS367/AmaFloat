"""Phase 4: Nonlinear GPU neural predictors, heteroscedastic scale decomposition, and mantissa/FFT forensics."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


def build_features_and_targets(
    m: LazyModel,
    src_keys: List[str],
    tgt_key: str,
    max_rows: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build feature matrix X [N, F], target float y [N], and target uint16 u [N]
    using first `max_rows` rows of equal-shaped matrices (or reshaped).
    Features per weight (i, j):
      For each src matrix S: S[i,j], |S[i,j]|, exp(S[i,j])/255, log_rms_row_S[i], log_rms_col_S[j]
      Plus target row/col index normalized (0..1) to check spatial smoothness.
    """
    ut = m.get_bf16_u16(tgt_key)
    rows = min(ut.shape[0], max_rows)
    cols = ut.shape[1]
    ut = ut[:rows]
    ft = bf16_u16_to_float(ut)

    feats = []
    for sk in src_keys:
        us = m.get_bf16_u16(sk)[:rows]
        fs = bf16_u16_to_float(us)
        exp_s = ((us >> 7) & 0xFF).astype(np.float32) / 255.0
        r_rms = np.log(np.sqrt((fs * fs).mean(axis=1, keepdims=True)) + 1e-8)
        c_rms = np.log(np.sqrt((fs * fs).mean(axis=0, keepdims=True)) + 1e-8)
        r_rms_b = np.broadcast_to(r_rms, (rows, cols))
        c_rms_b = np.broadcast_to(c_rms, (rows, cols))
        feats.extend(
            [
                fs.ravel(),
                np.abs(fs).ravel(),
                exp_s.ravel(),
                r_rms_b.ravel(),
                c_rms_b.ravel(),
            ]
        )
        del us, fs, exp_s

    X = np.stack(feats, axis=1).astype(np.float32)
    return X, ft.ravel().astype(np.float32), ut.ravel()


class SmallMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_gpu_neural_predictors(
    m: LazyModel,
    src_keys: List[str],
    tgt_key: str,
    label: str,
    transfer_src_keys: List[str] | None = None,
    transfer_tgt_key: str | None = None,
) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, y_f, u_t = build_features_and_targets(m, src_keys, tgt_key, max_rows=1024)
    n = X.shape[0]
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_tr = int(0.6 * n)
    n_va = int(0.2 * n)
    idx_tr = perm[:n_tr]
    idx_va = perm[n_tr : n_tr + n_va]
    idx_te = perm[n_tr + n_va :]

    mu = X[idx_tr].mean(axis=0, keepdims=True)
    sd = X[idx_tr].std(axis=0, keepdims=True) + 1e-6
    Xn = (X - mu) / sd

    X_tr = torch.from_numpy(Xn[idx_tr]).to(device)
    X_te = torch.from_numpy(Xn[idx_te]).to(device)
    y_tr = torch.from_numpy(y_f[idx_tr]).to(device)
    y_te = torch.from_numpy(y_f[idx_te]).to(device)

    # Head A: Value regression (Huber)
    model_val = SmallMLP(X.shape[1], 1, hidden=128).to(device)
    opt = torch.optim.AdamW(model_val.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 16384
    for epoch in range(8):
        p = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            b = p[i : i + bs]
            pred = model_val(X_tr[b]).squeeze(-1)
            loss = F.huber_loss(pred, y_tr[b], delta=0.02)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        pred_te = model_val(X_te).squeeze(-1).cpu().numpy()
    y_te_np = y_f[idx_te]
    var_te = float(((y_te_np - y_te_np.mean()) ** 2).sum())
    mse_te = float(((y_te_np - pred_te) ** 2).sum())
    r2_val_te = float(1.0 - mse_te / max(var_te, 1e-30))
    u_pred_te = float_to_bf16_u16(pred_te)
    h_u16_te = empirical_entropy(u_t[idx_te], 65536)
    h_ulp_te = empirical_entropy(bf16_ulp_residual(u_t[idx_te], u_pred_te))
    val_gain_bpw = float(h_u16_te - h_ulp_te)

    # Head B: Exponent distribution predictor P(exp8 | X)
    exp_all = ((u_t >> 7) & 0xFF).astype(np.int64)
    # Map active exponents
    uniq_exp, exp_mapped = np.unique(exp_all, return_inverse=True)
    n_cls = len(uniq_exp)
    exp_tr = torch.from_numpy(exp_mapped[idx_tr]).to(device)
    exp_te = torch.from_numpy(exp_mapped[idx_te]).to(device)
    h_exp_te = empirical_entropy(exp_mapped[idx_te], n_cls)

    model_exp = SmallMLP(X.shape[1], n_cls, hidden=128).to(device)
    opt_e = torch.optim.AdamW(model_exp.parameters(), lr=2e-3, weight_decay=1e-4)
    for epoch in range(8):
        p = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            b = p[i : i + bs]
            logits = model_exp(X_tr[b])
            loss = F.cross_entropy(logits, exp_tr[b])
            opt_e.zero_grad()
            loss.backward()
            opt_e.step()
    with torch.no_grad():
        ce_exp_nats = float(F.cross_entropy(model_exp(X_te), exp_te).item())
    ce_exp_bits = ce_exp_nats / math.log(2.0)
    exp_gain_bpw = float(h_exp_te - ce_exp_bits)

    # Cross-layer transfer evaluation if provided
    transfer_exp_gain = None
    if transfer_src_keys and transfer_tgt_key:
        X2, _, u_t2 = build_features_and_targets(m, transfer_src_keys, transfer_tgt_key, max_rows=1024)
        X2n = torch.from_numpy(((X2 - mu) / sd).astype(np.float32)).to(device)
        exp2 = ((u_t2 >> 7) & 0xFF).astype(np.int64)
        # Keep only classes present in uniq_exp
        lut = np.full(256, -1, dtype=np.int64)
        for ci, ev in enumerate(uniq_exp):
            lut[ev] = ci
        mapped2 = lut[exp2]
        valid = mapped2 >= 0
        h_exp2 = empirical_entropy(mapped2[valid], n_cls)
        with torch.no_grad():
            ce2_nats = float(F.cross_entropy(model_exp(X2n[valid]), torch.from_numpy(mapped2[valid]).to(device)).item())
        transfer_exp_gain = round(float(h_exp2 - ce2_nats / math.log(2.0)), 5)
        del X2, X2n

    # Head C: Bit-level predictors for sign (b15) and mantissa bits b6, b3, b0
    # Give X + higher bits of target weight (sign + exp8 + higher mantissa bits)
    bit_results = {}
    for b_idx in [15, 6, 3, 0]:
        # Higher bits: bits > b_idx
        if b_idx == 15:
            extra = np.zeros((n, 0), dtype=np.float32)
        else:
            # include sign (b15) + exp8 + mantissa bits above b_idx
            cols_extra = [((u_t >> 15) & 1).astype(np.float32), ((u_t >> 7) & 0xFF).astype(np.float32) / 255.0]
            for hb in range(6, b_idx, -1):
                cols_extra.append(((u_t >> hb) & 1).astype(np.float32))
            extra = np.stack(cols_extra, axis=1)
        Xb = np.concatenate([Xn, extra], axis=1).astype(np.float32)
        yb = ((u_t >> b_idx) & 1).astype(np.float32)
        Xb_tr = torch.from_numpy(Xb[idx_tr]).to(device)
        Xb_te = torch.from_numpy(Xb[idx_te]).to(device)
        yb_tr = torch.from_numpy(yb[idx_tr]).to(device)
        yb_te = torch.from_numpy(yb[idx_te]).to(device)

        p1 = float(yb[idx_te].mean())
        h_bit = 0.0 if (p1 <= 0 or p1 >= 1) else float(-p1 * math.log2(p1) - (1 - p1) * math.log2(1 - p1))
        m_bit = SmallMLP(Xb.shape[1], 1, hidden=64).to(device)
        opt_b = torch.optim.AdamW(m_bit.parameters(), lr=2e-3, weight_decay=1e-4)
        for epoch in range(5):
            p = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bs):
                b = p[i : i + bs]
                loss = F.binary_cross_entropy_with_logits(m_bit(Xb_tr[b]).squeeze(-1), yb_tr[b])
                opt_b.zero_grad()
                loss.backward()
                opt_b.step()
        with torch.no_grad():
            bce_nats = float(F.binary_cross_entropy_with_logits(m_bit(Xb_te).squeeze(-1), yb_te).item())
        bce_bits = bce_nats / math.log(2.0)
        se_bits = float(1.0 / math.sqrt(len(idx_te)))
        bit_results[f"b{b_idx}"] = {
            "H_marg_te": round(h_bit, 5),
            "BCE_te": round(bce_bits, 5),
            "gain_bpb": round(h_bit - bce_bits, 5),
            "SE_approx": round(se_bits, 5),
        }
        del Xb_tr, Xb_te, yb_tr, yb_te, m_bit

    del X, Xn, X_tr, X_te, y_tr, y_te, model_val, model_exp
    cleanup()
    return {
        "label": label,
        "n_test": len(idx_te),
        "r2_val_te": round(r2_val_te, 6),
        "h_u16_te": round(h_u16_te, 5),
        "h_ulp_te": round(h_ulp_te, 5),
        "val_gain_bpw": round(val_gain_bpw, 5),
        "h_exp_te": round(h_exp_te, 5),
        "ce_exp_te": round(ce_exp_bits, 5),
        "exp_gain_bpw": round(exp_gain_bpw, 5),
        "transfer_exp_gain_bpw": transfer_exp_gain,
        "bit_predictors": bit_results,
    }


def heteroscedastic_scale_decomposition(m: LazyModel) -> List[Dict[str, Any]]:
    """
    Quantify how much of H(exp8) is explained by row/col scale (a_i + b_j)
    and whether col scales b_j^{(L)} can be predicted from layer L-1 + layernorm!
    """
    results = []
    # Test on gate_proj L12 (predicting col scale from L11 + L12.input_layernorm)
    # and up_proj L12 (predicting row scale from L12.gate_proj + col scale from L11)
    for l in [1, 12, 23]:
        u_cur = m.get_bf16_u16(f"model.language_model.layers.{l}.mlp.gate_proj.weight")
        u_prev = m.get_bf16_u16(f"model.language_model.layers.{l-1}.mlp.gate_proj.weight")
        f_cur = bf16_u16_to_float(u_cur)
        f_prev = bf16_u16_to_float(u_prev)
        ln_cur = m.get_f32(f"model.language_model.layers.{l}.input_layernorm.weight")

        exp_cur = ((u_cur >> 7) & 0xFF).astype(np.int64)
        rows, cols = exp_cur.shape
        # Split rows 50/50 for out-of-sample conditional table
        h = rows // 2

        # Compute log2_rms of rows and cols (quantized to 16 bins)
        col_log2 = np.log2(np.sqrt((f_cur * f_cur).mean(axis=0)) + 1e-12)
        col_log2_prev = np.log2(np.sqrt((f_prev * f_prev).mean(axis=0)) + 1e-12)
        row_log2 = np.log2(np.sqrt((f_cur * f_cur).mean(axis=1)) + 1e-12)

        # Quantize predicted scale into 16 bins (0..15)
        def quant_scale(s: np.ndarray, lo: float, hi: float, nb: int = 16) -> np.ndarray:
            q = np.floor((s - lo) / max(hi - lo, 1e-9) * nb).astype(np.int64)
            return np.clip(q, 0, nb - 1)

        # Marginal H(exp) on val rows
        h_marg = empirical_entropy(exp_cur[h:], 256)

        # (1) Own col_log2 (cost: 1024 * 4 bits = 4096 bits / 3.67M = 0.0011 bpw!)
        c_lo, c_hi = float(col_log2.min()), float(col_log2.max())
        cq = quant_scale(col_log2, c_lo, c_hi, 16)[None, :]
        cq_grid = np.broadcast_to(cq, (rows, cols))
        # Out-of-sample CE(exp | col_bin)
        from common import cond_cross_entropy_oot
        ce_own_col = cond_cross_entropy_oot(cq_grid[:h], exp_cur[:h], cq_grid[h:], exp_cur[h:], 16, 256, alpha=0.5)

        # (2) Own row_log2 + col_log2 combined (additive scale quantized to 32 bins)
        rc_sum = row_log2[:, None] + col_log2[None, :]
        r_lo, r_hi = float(rc_sum[:h].min()), float(rc_sum[:h].max())
        rcq = quant_scale(rc_sum, r_lo, r_hi, 32)
        ce_own_rowcol = cond_cross_entropy_oot(rcq[:h], exp_cur[:h], rcq[h:], exp_cur[h:], 32, 256, alpha=0.5)

        # (3) Predict col_log2[j] from prev layer col_log2_prev[j] + log2(|ln_cur[j]|) on first 512 cols -> eval on 512..1024
        X_c = np.stack([col_log2_prev, np.log2(np.abs(ln_cur) + 1e-8), np.ones_like(col_log2_prev)], axis=1)
        coef_c, _, _, _ = np.linalg.lstsq(X_c[:512], col_log2[:512], rcond=None)
        pred_col = X_c @ coef_c
        r2_col_pred = float(1.0 - ((col_log2[512:] - pred_col[512:]) ** 2).sum() / (((col_log2[512:] - col_log2[512:].mean()) ** 2).sum() + 1e-12))
        pcq_grid = np.broadcast_to(quant_scale(pred_col, c_lo, c_hi, 16)[None, :], (rows, cols))
        ce_pred_col = cond_cross_entropy_oot(pcq_grid[:h, 512:], exp_cur[:h, 512:], pcq_grid[h:, 512:], exp_cur[h:, 512:], 16, 256, alpha=0.5)
        h_marg_c2 = empirical_entropy(exp_cur[h:, 512:], 256)

        results.append(
            {
                "layer": l,
                "H_exp_marg": round(h_marg, 5),
                "CE_exp_given_own_col16": round(ce_own_col, 5),
                "gain_own_col16_bpw": round(h_marg - ce_own_col, 5),
                "CE_exp_given_own_rowcol32": round(ce_own_rowcol, 5),
                "gain_own_rowcol32_bpw": round(h_marg - ce_own_rowcol, 5),
                "col_scale_pred_from_prev_R2_oot": round(r2_col_pred, 4),
                "gain_pred_col16_oot_bpw": round(h_marg_c2 - ce_pred_col, 5),
            }
        )
        del u_cur, u_prev, f_cur, f_prev
    cleanup()
    return results


def mantissa_and_fft_forensics(m: LazyModel) -> Dict[str, Any]:
    """Check chi2 uniformity of 128 mantissa bins (global & per-exponent) and 2D FFT peak-to-mean ratio."""
    targets = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.12.mlp.gate_proj.weight",
        "model.language_model.layers.12.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.11.self_attn.q_proj.weight",
        "model.visual.blocks.6.mlp.linear_fc1.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
    ]
    out = []
    for k in targets:
        u = m.get_bf16_u16(k)
        flat = u.ravel()
        if flat.size > 4_000_000:
            flat = flat[:4_000_000]
        mant = (flat & 0x7F).astype(np.int64)
        exp = ((flat >> 7) & 0xFF).astype(np.int64)
        cnt = np.bincount(mant, minlength=128).astype(np.float64)
        exp_mean = cnt.mean()
        chi2_glob = float(((cnt - exp_mean) ** 2 / max(exp_mean, 1.0)).sum())
        # Check top-1 exponent mantissa uniformity
        top_e = int(np.argmax(np.bincount(exp, minlength=256)))
        m_top = mant[exp == top_e]
        cnt_top = np.bincount(m_top, minlength=128).astype(np.float64)
        chi2_top_exp = float(((cnt_top - cnt_top.mean()) ** 2 / max(cnt_top.mean(), 1.0)).sum())
        b0_p1 = float((mant & 1).mean())

        # 2D FFT power spectrum flatness on up to 1024x1024 slice
        u2 = u[: min(u.shape[0], 1024), : min(u.shape[1], 1024)]
        f2 = bf16_u16_to_float(u2)
        f2 = f2 - f2.mean()
        pwr = np.abs(np.fft.rfft2(f2)) ** 2
        pwr_flat = pwr.ravel()[1:]  # exclude DC
        fft_peak_to_mean = float(pwr_flat.max() / max(pwr_flat.mean(), 1e-30))

        out.append(
            {
                "name": k,
                "mant_chi2_df127": round(chi2_glob, 2),
                "top_exp": top_e,
                "top_exp_n": int(m_top.size),
                "top_exp_mant_chi2_df127": round(chi2_top_exp, 2),
                "b0_p1": round(b0_p1, 5),
                "fft_peak_to_mean": round(fft_peak_to_mean, 2),
            }
        )
        del u, f2, pwr
    cleanup()
    return {"forensics": out}


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    with LazyModel() as m:
        print("1. Running GPU neural predictors (Value, Exponent, Bit-level)...", flush=True)
        nn_res = [
            run_gpu_neural_predictors(
                m,
                [
                    "model.language_model.layers.10.mlp.gate_proj.weight",
                    "model.language_model.layers.11.mlp.gate_proj.weight",
                ],
                "model.language_model.layers.12.mlp.gate_proj.weight",
                "L10,L11->L12.gate_proj",
                transfer_src_keys=[
                    "model.language_model.layers.11.mlp.gate_proj.weight",
                    "model.language_model.layers.12.mlp.gate_proj.weight",
                ],
                transfer_tgt_key="model.language_model.layers.13.mlp.gate_proj.weight",
            ),
            run_gpu_neural_predictors(
                m,
                [
                    "model.language_model.layers.12.mlp.gate_proj.weight",
                    "model.language_model.layers.11.mlp.up_proj.weight",
                ],
                "model.language_model.layers.12.mlp.up_proj.weight",
                "L12.gate+L11.up->L12.up",
            ),
            run_gpu_neural_predictors(
                m,
                [
                    "model.language_model.layers.22.mlp.gate_proj.weight",
                    "model.language_model.layers.23.mlp.gate_proj.weight",
                ],
                "mtp.layers.0.mlp.gate_proj.weight",
                "L22,L23->mtp.gate",
            ),
            run_gpu_neural_predictors(
                m,
                [
                    "model.visual.blocks.4.mlp.linear_fc1.weight",
                    "model.visual.blocks.5.mlp.linear_fc1.weight",
                ],
                "model.visual.blocks.6.mlp.linear_fc1.weight",
                "vis4,vis5->vis6.fc1",
            ),
        ]

        print(f"2. Running heteroscedastic scale decomposition ({time.time()-t0:.1f}s)...", flush=True)
        scale_res = heteroscedastic_scale_decomposition(m)

        print(f"3. Running mantissa & 2D FFT forensics ({time.time()-t0:.1f}s)...", flush=True)
        forensics_res = mantissa_and_fft_forensics(m)

    out = {
        "gpu_neural_predictors": nn_res,
        "heteroscedastic_scale_decomposition": scale_res,
        "mantissa_and_fft_forensics": forensics_res,
    }
    with open(RESULTS_DIR / "phase4_nonlinear_bitlevel.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    for nr in nn_res:
        log_experiment(
            exp_id=f"P4_nn_{nr['label']}",
            phase="phase4",
            hypothesis="Nonlinear GPU MLP predicting value, exponent distribution, and individual bits",
            scope=nr["label"],
            split="60/20/20_coords_plus_transfer",
            n_weights=nr["n_test"],
            baseline_bpw=nr["h_u16_te"],
            metric_in_sample=nr["r2_val_te"],
            metric_heldout=nr["h_ulp_te"],
            overhead_bpw=0.0,
            net_gain_bpw=max(nr["val_gain_bpw"], nr["exp_gain_bpw"]),
            status="positive" if (nr["exp_gain_bpw"] > 0.05 or nr["val_gain_bpw"] > 0.05) else "negative",
            details=nr,
        )

    print("\n=== PHASE 4 SUMMARY ===")
    for nr in nn_res:
        print(
            f"  NN {nr['label']:26s} | R2_te={nr['r2_val_te']:+.5f} | val_gain={nr['val_gain_bpw']:+.4f} | "
            f"exp_gain={nr['exp_gain_bpw']:+.4f} | transfer_exp={nr['transfer_exp_gain_bpw']}"
        )
        print("     bits:", {k: v["gain_bpb"] for k, v in nr["bit_predictors"].items()})
    print("  Scale decomposition:", scale_res)
    print("  Forensics:", forensics_res)


if __name__ == "__main__":
    main()
