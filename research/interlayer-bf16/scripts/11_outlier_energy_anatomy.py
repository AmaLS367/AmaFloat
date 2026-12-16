"""Step 1 (Phase 11): Intra-channel energy concentration, outlier coordinate coupling, and BF16 bit anatomy."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import MODEL_PATH, RESULTS_DIR, cleanup, empirical_entropy, ensure_dirs, log_experiment


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def energy_concentration_stats(w: np.ndarray, u: np.ndarray, name: str) -> Dict[str, Any]:
    aw = np.abs(w).ravel()
    e = aw.astype(np.float64) ** 2
    tot_e = float(e.sum())
    n = aw.size

    # Top-k% energy shares
    shares = {}
    for pct in [0.01, 0.1, 1.0, 5.0]:
        k = max(1, int(n * pct / 100.0))
        top_e = float(np.partition(e, -k)[-k:].sum())
        shares[f"top_{pct}pct_energy"] = round(top_e / max(tot_e, 1e-30), 4)

    # Spatial concentration of top 0.1% weights into rows vs cols
    rows, cols = w.shape
    k01 = max(1, int(n * 0.001))
    thresh = np.partition(np.abs(w).ravel(), -k01)[-k01]
    mask01 = np.abs(w) >= thresh
    row_hits = mask01.sum(axis=1)
    col_hits = mask01.sum(axis=0)
    top1_r = max(1, int(rows * 0.01))
    top1_c = max(1, int(cols * 0.01))
    frac_in_top1pct_rows = float(np.sort(row_hits)[-top1_r:].sum() / max(mask01.sum(), 1))
    frac_in_top1pct_cols = float(np.sort(col_hits)[-top1_c:].sum() / max(mask01.sum(), 1))
    top_row = int(np.argmax(row_hits))

    # Robust scale vs L2 RMS
    l2_r = np.sqrt((w * w).mean(axis=1))
    med_r = np.maximum(np.median(np.abs(w), axis=1) / 0.6745, 1e-12)
    geom_r = np.exp(np.mean(np.log(np.maximum(np.abs(w), 1e-12)), axis=1)) * 1.4826  # ~normal-calibrated geom
    l2_c = np.sqrt((w * w).mean(axis=0))
    med_c = np.maximum(np.median(np.abs(w), axis=0) / 0.6745, 1e-12)

    # Bit anatomy of outliers (|w| > 4 * global med_scale) vs bulk
    g_rob = float(np.median(aw) / 0.6745)
    out_m = aw > 4.0 * g_rob
    blk_m = ~out_m
    u_flat = u.ravel()
    u_out = u_flat[out_m]
    u_blk = u_flat[blk_m]

    def bit_summary(arr_u: np.ndarray) -> Dict[str, Any]:
        if arr_u.size == 0:
            return {"n": 0}
        sign = (arr_u >> 15) & 1
        exp8 = (arr_u >> 7) & 0xFF
        mant7 = arr_u & 0x7F
        return {
            "n": int(arr_u.size),
            "H_sign": round(empirical_entropy(sign, 2), 4),
            "p_neg": round(float(sign.mean()), 4),
            "H_exp8": round(empirical_entropy(exp8, 256), 4),
            "H_mant7": round(empirical_entropy(mant7, 128), 4),
            "H_u16": round(empirical_entropy(arr_u, 65536), 4),
            "b0_p1": round(float((mant7 & 1).mean()), 4),
        }

    # Row 0 sign bias (if rows >= 16)
    row0_pneg = float(((u[0] >> 15) & 1).mean())

    return {
        "name": name,
        "shape": [rows, cols],
        **shares,
        "top01pct_in_top1pct_rows": round(frac_in_top1pct_rows, 4),
        "top01pct_in_top1pct_cols": round(frac_in_top1pct_cols, 4),
        "dominant_row_id": top_row,
        "row0_p_neg": round(row0_pneg, 4),
        "l2_med_row_max": round(float((l2_r / med_r).max()), 3),
        "l2_med_col_max": round(float((l2_c / med_c).max()), 3),
        "outliers_gt4sig": bit_summary(u_out),
        "bulk_le4sig": bit_summary(u_blk),
    }


def outlier_coupling(wa: np.ndarray, wb: np.ndarray, ua: np.ndarray, ub: np.ndarray, label: str) -> Dict[str, Any]:
    """Measure coordinate-wise outlier overlap, lift, sign agreement, and conditional exp entropy."""
    assert wa.shape == wb.shape
    aa = np.abs(wa).ravel()
    ab = np.abs(wb).ravel()
    n = aa.size
    res: Dict[str, Any] = {"pair": label, "n": n}

    for pct in [0.1, 0.5, 1.0]:
        k = max(1, int(n * pct / 100.0))
        ta = np.partition(aa, -k)[-k]
        tb = np.partition(ab, -k)[-k]
        ma = aa >= ta
        mb = ab >= tb
        inter = int((ma & mb).sum())
        union = int((ma | mb).sum())
        expected = k * (k / n)
        lift = inter / max(expected, 1e-9)
        jacc = inter / max(union, 1)
        sign_a = (ua.ravel()[ma] >> 15) & 1
        sign_b = (ub.ravel()[ma] >> 15) & 1
        sign_agree_on_ma = float((sign_a == sign_b).mean())
        sign_agree_both = float((((ua.ravel()[ma & mb] >> 15) & 1) == ((ub.ravel()[ma & mb] >> 15) & 1)).mean()) if inter > 0 else 0.5
        res[f"top_{pct}pct"] = {
            "overlap": inter,
            "expected": round(expected, 1),
            "lift": round(lift, 2),
            "jaccard": round(jacc, 4),
            "sign_agree_on_A_outliers": round(sign_agree_on_ma, 4),
            "sign_agree_on_both": round(sign_agree_both, 4),
        }

    # Conditional exp8 entropy of B given whether A is in top 1%
    k1 = max(1, int(n * 0.01))
    t1 = np.partition(aa, -k1)[-k1]
    ma1 = aa >= t1
    exp_b = (ub.ravel() >> 7) & 0xFF
    h_exp_b = empirical_entropy(exp_b, 256)
    h_exp_b_out = empirical_entropy(exp_b[ma1], 256)
    h_exp_b_blk = empirical_entropy(exp_b[~ma1], 256)
    p_out = float(ma1.mean())
    h_cond = p_out * h_exp_b_out + (1.0 - p_out) * h_exp_b_blk
    res["exp_b_marg"] = round(h_exp_b, 5)
    res["exp_b_on_A_top1pct"] = round(h_exp_b_out, 5)
    res["exp_b_cond_gain_bpw"] = round(h_exp_b - h_cond, 5)
    return res


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 11: Outlier Energy Anatomy (RSS={rss_mb():.0f}MB)...", flush=True)

    conc_stats = []
    couplings = []

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        targets = [
            "model.language_model.layers.12.mlp.gate_proj.weight",
            "model.language_model.layers.12.mlp.up_proj.weight",
            "model.language_model.layers.12.mlp.down_proj.weight",
            "model.language_model.layers.11.self_attn.o_proj.weight",
            "model.language_model.layers.11.self_attn.q_proj.weight",
            "model.language_model.layers.12.linear_attn.out_proj.weight",
            "model.language_model.layers.12.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.12.linear_attn.in_proj_z.weight",
            "model.visual.blocks.6.mlp.linear_fc1.weight",
            "model.visual.blocks.6.mlp.linear_fc2.weight",
            "mtp.layers.0.mlp.gate_proj.weight",
            "mtp.layers.0.mlp.down_proj.weight",
        ]
        for nm in targets:
            t = sf.get_tensor(nm)
            u = t.view(torch.uint16).numpy().copy()
            w = t.to(torch.float32).numpy()
            conc_stats.append(energy_concentration_stats(w, u, nm.replace("model.language_model.", "")))
            del t, u, w

        # Chunked embed_tokens sample (64 cols = 31.8 MB)
        sl = sf.get_slice("model.language_model.embed_tokens.weight")
        t_emb = sl[:, :64]
        conc_stats.append(
            energy_concentration_stats(
                t_emb.to(torch.float32).numpy(),
                t_emb.view(torch.uint16).numpy().copy(),
                "embed_tokens[:, :64]",
            )
        )
        del t_emb
        cleanup()

        # Coordinate coupling tests
        for l in [0, 6, 12, 18, 23]:
            tg = sf.get_tensor(f"model.language_model.layers.{l}.mlp.gate_proj.weight")
            tu = sf.get_tensor(f"model.language_model.layers.{l}.mlp.up_proj.weight")
            td = sf.get_tensor(f"model.language_model.layers.{l}.mlp.down_proj.weight")
            wg, ug = tg.to(torch.float32).numpy(), tg.view(torch.uint16).numpy()
            wu, uu = tu.to(torch.float32).numpy(), tu.view(torch.uint16).numpy()
            wd, ud = td.to(torch.float32).numpy().T, td.view(torch.uint16).numpy().T
            couplings.append(outlier_coupling(wg, wu, ug, uu, f"L{l}.gate->up"))
            couplings.append(outlier_coupling(wg, wd, ug, ud, f"L{l}.gate->down.T"))
            del tg, tu, td, wg, wu, wd, ug, uu, ud

        # Linear attn & full attn couplings
        for l in [0, 12, 22]:
            tqkv = sf.get_tensor(f"model.language_model.layers.{l}.linear_attn.in_proj_qkv.weight")
            tz = sf.get_tensor(f"model.language_model.layers.{l}.linear_attn.in_proj_z.weight")
            to = sf.get_tensor(f"model.language_model.layers.{l}.linear_attn.out_proj.weight")
            wqkv, uqkv = tqkv.to(torch.float32).numpy(), tqkv.view(torch.uint16).numpy()
            wz, uz = tz.to(torch.float32).numpy(), tz.view(torch.uint16).numpy()
            wo, uo = to.to(torch.float32).numpy().T, to.view(torch.uint16).numpy().T
            couplings.append(outlier_coupling(wqkv[4096:6144], wz, uqkv[4096:6144], uz, f"L{l}.linV->Z"))
            couplings.append(outlier_coupling(wz, wo, uz, uo, f"L{l}.linZ->out.T"))
            del tqkv, tz, to, wqkv, wz, wo, uqkv, uz, uo

        # Cross-layer outlier coupling L11->L12 gate & down
        tg11 = sf.get_tensor("model.language_model.layers.11.mlp.gate_proj.weight")
        tg12 = sf.get_tensor("model.language_model.layers.12.mlp.gate_proj.weight")
        couplings.append(
            outlier_coupling(
                tg11.to(torch.float32).numpy(),
                tg12.to(torch.float32).numpy(),
                tg11.view(torch.uint16).numpy(),
                tg12.view(torch.uint16).numpy(),
                "L11.gate->L12.gate",
            )
        )
        del tg11, tg12
        cleanup()

    out = {"energy_concentration": conc_stats, "outlier_couplings": couplings}
    with open(RESULTS_DIR / "phase11_outlier_anatomy.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P11_outlier_energy_anatomy",
        phase="phase11",
        hypothesis="Spatial energy concentration & cross-projection outlier coordinate coupling",
        scope="representative_all_families",
        split="full_tensors",
        n_weights=1,
        baseline_bpw=10.4851,
        metric_in_sample=max(c["top_1.0pct"]["lift"] for c in couplings),
        metric_heldout=max(c["exp_b_cond_gain_bpw"] for c in couplings),
        overhead_bpw=0.0,
        net_gain_bpw=0.0,
        status="diagnostic",
        details=out,
    )

    print("\n=== PHASE 11 ENERGY CONCENTRATION ===")
    for s in conc_stats:
        print(
            f"  {s['name']:34s} | top0.1%={s['top_0.1pct_energy']*100:5.1f}% | top1%={s['top_1.0pct_energy']*100:5.1f}% | "
            f"in_1%rows={s['top01pct_in_top1pct_rows']*100:5.1f}% | dom_row={s['dominant_row_id']:4d} | "
            f"out_H={s['outliers_gt4sig']['H_u16']:.2f} vs blk_H={s['bulk_le4sig']['H_u16']:.2f}"
        )
    print("\n=== PHASE 11 OUTLIER COUPLINGS ===")
    for c in couplings:
        print(
            f"  {c['pair']:20s} | top0.1%_lift={c['top_0.1pct']['lift']:5.1f}x | top1%_lift={c['top_1.0pct']['lift']:4.2f}x | "
            f"sign_both={c['top_0.1pct']['sign_agree_on_both']:.3f} | exp_gain={c['exp_b_cond_gain_bpw']:+.5f} bpw"
        )
    print(f"Done in {time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB")


if __name__ == "__main__":
    main()
