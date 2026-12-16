"""Phase 1: Full-model inventory, bit-plane anatomy, and single-tensor baselines for all 452 BF16 tensors."""

from __future__ import annotations

import bz2
import json
import lzma
import time
import zlib
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
import torch

from common import (
    RESULTS_DIR,
    LazyModel,
    bf16_u16_to_float,
    cleanup,
    classify_tensor,
    cond_cross_entropy_oot,
    empirical_entropy,
    ensure_dirs,
    log_experiment,
)


def binary_entropies_16(u16: np.ndarray) -> List[float]:
    """Exact entropy H(b_k) for k=0..15 (returned in order k=15 down to 0)."""
    flat = u16.ravel()
    n = flat.size
    out = []
    for k in range(15, -1, -1):
        p1 = float(((flat >> k) & 1).sum()) / n
        if p1 <= 0.0 or p1 >= 1.0:
            out.append(0.0)
        else:
            out.append(float(-p1 * np.log2(p1) - (1.0 - p1) * np.log2(1.0 - p1)))
    return out


def bit_means_16(u16: np.ndarray) -> List[float]:
    flat = u16.ravel()
    n = flat.size
    return [float(((flat >> k) & 1).sum()) / n for k in range(15, -1, -1)]


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    tensors_meta: List[Dict[str, Any]] = []
    family_stats: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {
            "count": 0,
            "n_elems": 0,
            "sum_H_u16": 0.0,
            "sum_H_hi": 0.0,
            "sum_H_exp8": 0.0,
            "sum_H_sign": 0.0,
            "sum_H_mant7": 0.0,
            "sum_H_se": 0.0,
            "sum_CE_mant7_given_exp8": 0.0,
            "sum_zeros": 0.0,
            "sum_subnormals": 0.0,
        }
    )

    global_bit_ones = np.zeros(16, dtype=np.int64)
    global_n = 0
    global_hi_cnt = np.zeros(256, dtype=np.int64)
    global_exp8_cnt = np.zeros(256, dtype=np.int64)
    global_mant7_cnt = np.zeros(128, dtype=np.int64)

    # Sample representative tensors for real zlib/lzma baseline
    rep_targets = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.12.mlp.gate_proj.weight",
        "model.language_model.layers.12.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.11.self_attn.q_proj.weight",
        "model.visual.blocks.6.mlp.linear_fc1.weight",
        "model.visual.pos_embed.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
    }
    compressor_benchmarks: List[Dict[str, Any]] = []

    with LazyModel() as m:
        bf16_keys = [k for k in m.keys if m.info(k)[0] == "BF16"]
        print(f"Found {len(bf16_keys)} BF16 tensors.")

        for idx, k in enumerate(bf16_keys):
            u16 = m.get_bf16_u16(k)
            shape = list(u16.shape)
            flat = u16.ravel()
            n = int(flat.size)
            fam = classify_tensor(k)

            hi = (flat >> 8).astype(np.uint8)
            exp8 = ((flat >> 7) & 0xFF).astype(np.uint8)
            sign = ((flat >> 15) & 1).astype(np.uint8)
            mant7 = (flat & 0x7F).astype(np.uint8)

            # Global accumulators
            global_n += n
            global_hi_cnt += np.bincount(hi, minlength=256)
            global_exp8_cnt += np.bincount(exp8, minlength=256)
            global_mant7_cnt += np.bincount(mant7, minlength=128)
            for b in range(16):
                global_bit_ones[15 - b] += int(((flat >> b) & 1).sum())

            h_hi = empirical_entropy(hi, 256)
            h_exp8 = empirical_entropy(exp8, 256)
            h_sign = empirical_entropy(sign, 2)
            h_mant7 = empirical_entropy(mant7, 128)
            se = (sign.astype(np.uint16) << 8) | exp8.astype(np.uint16)
            h_se = empirical_entropy(se, 512)

            # Exact H(u16) via bincount
            u16_cnt = np.bincount(flat, minlength=65536)
            n_unique_u16 = int((u16_cnt > 0).sum())
            p_u = u16_cnt[u16_cnt > 0].astype(np.float64) / n
            h_u16 = float(-(p_u * np.log2(p_u)).sum())

            # Out-of-sample H(mant7 | exp8) on 50/50 split (only if n >= 256)
            if n >= 256:
                half = n // 2
                ce_mant_given_exp = cond_cross_entropy_oot(
                    exp8[:half], mant7[:half], exp8[half:], mant7[half:], 256, 128, alpha=0.5
                )
            else:
                ce_mant_given_exp = h_mant7

            # Special values
            n_pos_zero = int((flat == 0x0000).sum())
            n_neg_zero = int((flat == 0x8000).sum())
            n_zeros = n_pos_zero + n_neg_zero
            n_subnormal = int(((exp8 == 0) & (mant7 != 0)).sum())
            n_nan_inf = int((exp8 == 255).sum())

            # Float stats (chunked for large tensors to avoid >1 GB float32 allocation)
            if n <= 16_000_000:
                f32 = bf16_u16_to_float(flat)
                mean_v = float(f32.mean())
                std_v = float(f32.std())
                max_abs = float(np.abs(f32).max())
                del f32
            else:
                chunk_sz = 8_000_000
                sum_x = 0.0
                sum_x2 = 0.0
                max_abs = 0.0
                for off in range(0, n, chunk_sz):
                    fc = bf16_u16_to_float(flat[off : off + chunk_sz]).astype(np.float64)
                    sum_x += float(fc.sum())
                    sum_x2 += float((fc * fc).sum())
                    mc = float(np.abs(fc).max())
                    if mc > max_abs:
                        max_abs = mc
                    del fc
                mean_v = sum_x / n
                std_v = float(np.sqrt(max(0.0, sum_x2 / n - mean_v * mean_v)))

            # Bit entropies
            b_ent = binary_entropies_16(flat)
            b_mean = bit_means_16(flat)

            # Row duplicates check for 2D tensors (especially embed_tokens)
            dup_rows = 0
            if len(shape) == 2 and shape[0] >= 16:
                # Hash rows quickly using uint64 view or bytes
                row_bytes = np.ascontiguousarray(u16).view(np.uint8).reshape(shape[0], -1)
                # Fast check via 64-bit random projection or exact unique on small/medium, exact bytes for <= 250k
                if shape[0] <= 260000:
                    # Use python set of bytes for exact count when rows <= 250k and cols <= 4096
                    # For speed, only do exact row-dup check on embed_tokens or small-ish matrices
                    if k == "model.language_model.embed_tokens.weight" or shape[0] <= 4096:
                        seen = set()
                        for r in range(shape[0]):
                            seen.add(row_bytes[r].tobytes())
                        dup_rows = shape[0] - len(seen)

            rec = {
                "name": k,
                "family": fam,
                "shape": shape,
                "n": n,
                "n_unique_u16": n_unique_u16,
                "h_u16": round(h_u16, 5),
                "h_hi": round(h_hi, 5),
                "amaf_v1_ideal_bpw": round(h_hi + 8.0, 5),
                "h_exp8": round(h_exp8, 5),
                "h_sign": round(h_sign, 5),
                "h_mant7": round(h_mant7, 5),
                "h_se": round(h_se, 5),
                "ce_mant7_given_exp8": round(ce_mant_given_exp, 5),
                "ideal_se_plus_mant_bpw": round(h_se + ce_mant_given_exp, 5),
                "n_zeros": n_zeros,
                "n_neg_zero": n_neg_zero,
                "n_subnormal": n_subnormal,
                "n_nan_inf": n_nan_inf,
                "dup_rows": dup_rows,
                "mean": round(mean_v, 7),
                "std": round(std_v, 6),
                "max_abs": round(max_abs, 5),
                "bit_entropies_15_to_0": [round(x, 5) for x in b_ent],
                "bit_means_15_to_0": [round(x, 5) for x in b_mean],
            }
            tensors_meta.append(rec)

            fs = family_stats[fam]
            fs["count"] += 1
            fs["n_elems"] += n
            fs["sum_H_u16"] += n * h_u16
            fs["sum_H_hi"] += n * h_hi
            fs["sum_H_exp8"] += n * h_exp8
            fs["sum_H_sign"] += n * h_sign
            fs["sum_H_mant7"] += n * h_mant7
            fs["sum_H_se"] += n * h_se
            fs["sum_CE_mant7_given_exp8"] += n * ce_mant_given_exp
            fs["sum_zeros"] += n_zeros
            fs["sum_subnormals"] += n_subnormal

            if k in rep_targets:
                sl = flat[: min(n, 4_000_000)]
                nsl = int(sl.size)
                hi_sl = (sl >> 8).astype(np.uint8)
                lo_sl = (sl & 0xFF).astype(np.uint8)
                hi_bytes = hi_sl.tobytes()
                lo_bytes = lo_sl.tobytes()
                raw_bytes = sl.tobytes()
                # Bit-plane pack in loop (low memory)
                bp_parts = [
                    np.packbits(((sl >> b) & 1).astype(np.uint8)).tobytes()
                    for b in range(15, -1, -1)
                ]
                bp = b"".join(bp_parts)
                z_raw = len(zlib.compress(raw_bytes, 6)) * 8.0 / nsl
                z_split = (len(zlib.compress(hi_bytes, 6)) + len(zlib.compress(lo_bytes, 6))) * 8.0 / nsl
                lz_split = (len(lzma.compress(hi_bytes, preset=3)) + len(lzma.compress(lo_bytes, preset=3))) * 8.0 / nsl
                z_bp = len(zlib.compress(bp, 6)) * 8.0 / nsl
                lz_bp = len(lzma.compress(bp, preset=3)) * 8.0 / nsl
                compressor_benchmarks.append(
                    {
                        "name": k,
                        "n": n,
                        "bench_n": nsl,
                        "h_hi_plus_8": round(h_hi + 8.0, 4),
                        "h_se_plus_mant": round(h_se + ce_mant_given_exp, 4),
                        "zlib_raw_bpw": round(z_raw, 4),
                        "zlib_hilo_bpw": round(z_split, 4),
                        "lzma_hilo_bpw": round(lz_split, 4),
                        "zlib_bitplane_bpw": round(z_bp, 4),
                        "lzma_bitplane_bpw": round(lz_bp, 4),
                    }
                )
                del bp_parts, bp, raw_bytes, hi_bytes, lo_bytes

            if (idx + 1) % 50 == 0 or (idx + 1) == len(bf16_keys):
                print(f"  Processed {idx + 1}/{len(bf16_keys)} tensors ({time.time() - t0:.1f}s)", flush=True)
                cleanup()

    # Global aggregates
    tot = global_n
    fam_summary = {}
    agg_h_u16 = 0.0
    agg_h_hi = 0.0
    agg_h_exp8 = 0.0
    agg_h_sign = 0.0
    agg_h_mant7 = 0.0
    agg_h_se = 0.0
    agg_ce_mant = 0.0
    for fam, fs in sorted(family_stats.items(), key=lambda x: -x[1]["n_elems"]):
        ne = fs["n_elems"]
        agg_h_u16 += fs["sum_H_u16"]
        agg_h_hi += fs["sum_H_hi"]
        agg_h_exp8 += fs["sum_H_exp8"]
        agg_h_sign += fs["sum_H_sign"]
        agg_h_mant7 += fs["sum_H_mant7"]
        agg_h_se += fs["sum_H_se"]
        agg_ce_mant += fs["sum_CE_mant7_given_exp8"]
        fam_summary[fam] = {
            "count": int(fs["count"]),
            "n_elems": int(ne),
            "pct_model": round(100.0 * ne / tot, 3),
            "H_u16": round(fs["sum_H_u16"] / ne, 5),
            "H_hi_plus_8": round(fs["sum_H_hi"] / ne + 8.0, 5),
            "H_exp8": round(fs["sum_H_exp8"] / ne, 5),
            "H_sign": round(fs["sum_H_sign"] / ne, 5),
            "H_mant7": round(fs["sum_H_mant7"] / ne, 5),
            "H_se": round(fs["sum_H_se"] / ne, 5),
            "CE_mant7_given_exp8": round(fs["sum_CE_mant7_given_exp8"] / ne, 5),
            "ideal_joint_bpw": round((fs["sum_H_se"] + fs["sum_CE_mant7_given_exp8"]) / ne, 5),
            "zero_pct": round(100.0 * fs["sum_zeros"] / ne, 4),
            "subnormal_pct": round(100.0 * fs["sum_subnormals"] / ne, 5),
        }

    global_bit_p1 = [float(x) / tot for x in global_bit_ones]
    global_bit_h = [
        0.0 if (p <= 0.0 or p >= 1.0) else float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))
        for p in global_bit_p1
    ]

    summary = {
        "total_bf16_tensors": len(tensors_meta),
        "total_bf16_elems": tot,
        "total_bf16_bytes": tot * 2,
        "weighted_H_u16": round(agg_h_u16 / tot, 5),
        "weighted_amaf_v1_ideal_bpw": round(agg_h_hi / tot + 8.0, 5),
        "weighted_H_exp8": round(agg_h_exp8 / tot, 5),
        "weighted_H_sign": round(agg_h_sign / tot, 5),
        "weighted_H_mant7": round(agg_h_mant7 / tot, 5),
        "weighted_H_se": round(agg_h_se / tot, 5),
        "weighted_CE_mant7_given_exp8": round(agg_ce_mant / tot, 5),
        "weighted_ideal_se_plus_mant_bpw": round((agg_h_se + agg_ce_mant) / tot, 5),
        "sum_global_bit_entropies": round(sum(global_bit_h), 5),
        "global_bit_p1_15_to_0": [round(x, 6) for x in global_bit_p1],
        "global_bit_H_15_to_0": [round(x, 6) for x in global_bit_h],
        "family_summary": fam_summary,
        "compressor_benchmarks": compressor_benchmarks,
        "tensors": tensors_meta,
    }

    out_path = RESULTS_DIR / "phase1_inventory.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P1_inventory_baseline",
        phase="phase1",
        hypothesis="Single-tensor marginal BF16 anatomy & off-the-shelf baselines",
        scope="all_452_bf16_tensors",
        split="full_plus_50_50_oot_for_cond_mant",
        n_weights=tot,
        baseline_bpw=10.784,  # AmaFloat .amaf 67.4%
        metric_in_sample=summary["weighted_amaf_v1_ideal_bpw"],
        metric_heldout=summary["weighted_ideal_se_plus_mant_bpw"],
        overhead_bpw=0.0,
        net_gain_bpw=10.784 - summary["weighted_ideal_se_plus_mant_bpw"],
        status="baseline",
        details={
            "H_exp8": summary["weighted_H_exp8"],
            "H_sign": summary["weighted_H_sign"],
            "H_mant7": summary["weighted_H_mant7"],
            "CE_mant7_given_exp8": summary["weighted_CE_mant7_given_exp8"],
        },
    )

    print("\n=== PHASE 1 SUMMARY ===")
    print(f"Total BF16 weights: {tot:,} ({tot*2/1e6:.2f} MB)")
    print(f"Weighted H(hi)+8 (AmaFloat v1 ideal): {summary['weighted_amaf_v1_ideal_bpw']:.4f} bpw")
    print(f"Weighted H(exp8): {summary['weighted_H_exp8']:.4f} | H(sign): {summary['weighted_H_sign']:.4f} | H(mant7): {summary['weighted_H_mant7']:.4f}")
    print(f"Weighted H(sign,exp8) + CE(mant7|exp8): {summary['weighted_ideal_se_plus_mant_bpw']:.4f} bpw")
    print(f"Global bit H (b15..b0): {[round(x, 4) for x in global_bit_h]}")
    print("Top families:")
    for fam, fs in fam_summary.items():
        print(f"  {fam:22s}: {fs['pct_model']:6.2f}% | H_hi+8={fs['H_hi_plus_8']:.4f} | H_se+mant={fs['ideal_joint_bpw']:.4f} | H_mant7={fs['H_mant7']:.4f}")


if __name__ == "__main__":
    main()
