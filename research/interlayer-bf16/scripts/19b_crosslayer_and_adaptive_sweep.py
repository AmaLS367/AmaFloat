#!/usr/bin/env python3
"""
Phase 19B (Low-RAM): Sweep cross-layer sliding dictionary window W in {0, 1, 2}
on L12.down.T & L12.lin.O.T, embed_even bank on L18/L23/MTP, block_size in {16, 32, 64},
K_max in {6, 8}, pointer modes, and grouped small tensors.
Keeps pool in uint16 + norms_f32 (never materializes full float32 pool on CPU).
"""
import gc
import io
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LazyModel, RESULTS_DIR, ensure_dirs, log_experiment
from p18_codec_core import (
    build_emp_lut_f32,
    cdf_encode_bytes,
    encode_rans_u8_bytes,
    write_joint_u16_rans,
    write_quant_1d,
)


def get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def rans_len_u8(arr: np.ndarray) -> int:
    return len(encode_rans_u8_bytes(np.ascontiguousarray(arr, dtype=np.uint8)))


def quant_1d_len_and_rec(arr: np.ndarray, levels: int, clip_p: float, is_log2: bool):
    buf = io.BytesIO()
    rec = write_quant_1d(buf, arr.astype(np.float32), levels, clip_p, is_log2)
    return buf.tell(), rec


def quantize_coef_slot(coef_f32: np.ndarray, slot: int):
    levels = 24 if slot < 2 else (16 if slot < 6 else 12)
    lo, hi = np.percentile(coef_f32, [0.2, 99.8])
    if hi <= lo:
        hi = lo + 1e-6
    step = (hi - lo) / (levels - 1)
    q = np.clip(np.round((coef_f32 - lo) / step), 0, levels - 1).astype(np.uint8)
    rec = (lo + q.astype(np.float32) * step).astype(np.float32)
    return q, rec


def ptr_cost_all_modes(idx: np.ndarray, pos_in_pool: np.ndarray, pool_size: int) -> dict:
    n = len(idx)
    if n == 0:
        return {"bitpack": 0, "byte_split_rans": 0, "delta_class_sfx": 0, "best_mode": "bitpack", "best_bytes": 0}
    bits = max(1, int(np.ceil(np.log2(max(2, pool_size)))))
    bitpack_bytes = (n * bits + 7) // 8
    n_bytes = (bits + 7) // 8
    bs_bytes = 0
    idx_u32 = idx.astype(np.uint32)
    for b in range(n_bytes):
        bs_bytes += rans_len_u8(((idx_u32 >> (8 * b)) & 0xFF).astype(np.uint8))

    delta = (pos_in_pool - idx).astype(np.int64)
    if np.all(delta >= 1):
        cls = np.floor(np.log2(delta)).astype(np.uint8)
        dcs_bytes = rans_len_u8(cls) + (int(cls.sum()) + 7) // 8
    else:
        dcs_bytes = 10**12

    best_mode = min(
        [("bitpack", bitpack_bytes), ("byte_split_rans", bs_bytes), ("delta_class_sfx", dcs_bytes)],
        key=lambda x: x[1],
    )
    return {
        "bitpack": int(bitpack_bytes),
        "byte_split_rans": int(bs_bytes),
        "delta_class_sfx": int(dcs_bytes),
        "best_mode": best_mode[0],
        "best_bytes": int(best_mode[1]),
    }


def eval_adaptive_omp_with_bank(
    name: str,
    target_u16: np.ndarray,
    ext_bank_u16: np.ndarray | None,
    block_size: int,
    K_max: int,
    gain_ratio_thresh: float = 0.975,
):
    t0 = time.time()
    N, D = target_u16.shape
    M = 0 if ext_bank_u16 is None else ext_bank_u16.shape[0]
    pool_u16 = np.vstack([ext_bank_u16, target_u16]) if ext_bank_u16 is not None else target_u16
    pool_total = M + N

    pool_norms = np.empty(pool_total, dtype=np.float32)
    xn_gpu = torch.empty((pool_total, D), dtype=torch.float16, device="cuda")
    for c0 in range(0, pool_total, 8192):
        c1 = min(c0 + 8192, pool_total)
        x_c = bf16_u16_to_f32(pool_u16[c0:c1])
        n_c = np.maximum(np.linalg.norm(x_c, axis=1), 1e-8).astype(np.float32)
        pool_norms[c0:c1] = n_c
        xn_gpu[c0:c1] = torch.from_numpy((x_c / n_c[:, None]).astype(np.float16)).cuda()

    k_arr = np.zeros(N, dtype=np.uint8)
    all_idx, all_pos, all_slots, all_coef = [], [], [], []

    for b0 in range(0, N, block_size):
        b1 = min(b0 + block_size, N)
        bs = b1 - b0
        pool_end = M + b0
        if pool_end == 0:
            continue

        res = torch.from_numpy(bf16_u16_to_f32(target_u16[b0:b1])).cuda()
        chosen_idx = torch.full((bs, K_max), -1, dtype=torch.int32, device="cpu")
        chosen_coef = torch.zeros((bs, K_max), dtype=torch.float32, device="cpu")
        active = torch.ones(bs, dtype=torch.bool, device="cuda")
        e_prev = (res * res).sum(dim=1)

        for s in range(K_max):
            if not active.any():
                break
            act_rows = torch.where(active)[0]
            act_rows_cpu = act_rows.cpu()
            R_act = res[act_rows].half()
            best_abs = torch.full((len(act_rows),), -1.0, dtype=torch.float16, device="cuda")
            best_i = torch.zeros((len(act_rows),), dtype=torch.int32, device="cuda")

            for p0 in range(0, pool_end, 16384):
                p1 = min(p0 + 16384, pool_end)
                dots = torch.matmul(R_act, xn_gpu[p0:p1].T).abs_()
                for prev_s in range(s):
                    prev_i = chosen_idx[act_rows_cpu, prev_s]
                    m = (prev_i >= p0) & (prev_i < p1)
                    if m.any():
                        dots[torch.where(m)[0].cuda(), (prev_i[m] - p0).long().cuda()] = -1.0
                v, loc = torch.max(dots, dim=1)
                upd = v > best_abs
                best_abs[upd] = v[upd]
                best_i[upd] = loc[upd].to(torch.int32) + p0

            best_i_cpu = best_i.cpu()
            bi_np = best_i_cpu.numpy()
            dict_f32 = bf16_u16_to_f32(pool_u16[bi_np])
            dict_u = torch.from_numpy(dict_f32 / pool_norms[bi_np][:, None]).cuda()
            coef = (res[act_rows] * dict_u).sum(dim=1)
            new_res = res[act_rows] - coef.unsqueeze(1) * dict_u
            e_new = (new_res * new_res).sum(dim=1)

            keep = (e_new <= e_prev[act_rows] * gain_ratio_thresh) & (e_prev[act_rows] > 1e-9)
            kept_rows = act_rows[keep]
            if len(kept_rows) > 0:
                keep_cpu = keep.cpu()
                kept_rows_cpu = kept_rows.cpu()
                chosen_idx[kept_rows_cpu, s] = best_i_cpu[keep_cpu]
                chosen_coef[kept_rows_cpu, s] = coef[keep].cpu()
                res[kept_rows] = new_res[keep]
                e_prev[kept_rows] = e_new[keep]
                k_arr[b0 + kept_rows_cpu.numpy()] = s + 1
            drop_rows = act_rows[~keep]
            if len(drop_rows) > 0:
                active[drop_rows] = False

        for r in range(bs):
            kr = int(k_arr[b0 + r])
            if kr > 0:
                all_idx.append(chosen_idx[r, :kr].numpy())
                all_pos.append(np.full(kr, M + b0 + r, dtype=np.int32))
                all_slots.append(np.arange(kr, dtype=np.uint8))
                all_coef.append(chosen_coef[r, :kr].numpy())

    del xn_gpu
    torch.cuda.empty_cache()

    cat_idx = np.concatenate(all_idx) if all_idx else np.zeros(0, dtype=np.int32)
    cat_pos = np.concatenate(all_pos) if all_pos else np.zeros(0, dtype=np.int32)
    cat_slots = np.concatenate(all_slots) if all_slots else np.zeros(0, dtype=np.uint8)
    cat_coef = np.concatenate(all_coef) if all_coef else np.zeros(0, dtype=np.float32)

    cat_coef_rec = np.zeros_like(cat_coef)
    coef_bytes = 0
    for s in range(K_max):
        m = cat_slots == s
        if not np.any(m):
            continue
        q, rec = quantize_coef_slot(cat_coef[m], s)
        cat_coef_rec[m] = rec
        coef_bytes += rans_len_u8(q) + 8

    # CPU float32 reconstruction (target matrix <= 3584x1024 -> <= 15 MB, fast and safe)
    mu_all = np.zeros((N, D), dtype=np.float32)
    ptr = 0
    for i in range(N):
        ki = int(k_arr[i])
        if ki > 0:
            idxs = cat_idx[ptr : ptr + ki]
            coefs = cat_coef_rec[ptr : ptr + ki]
            vecs = bf16_u16_to_f32(pool_u16[idxs]) / pool_norms[idxs][:, None]
            mu_all[i] = (coefs[:, None] * vecs).sum(axis=0)
            ptr += ki

    tgt_f32 = bf16_u16_to_f32(target_u16)
    res_all = tgt_f32 - mu_all
    row_s = np.mean(np.abs(res_all), axis=1).astype(np.float32)
    row_s_bytes, row_s_rec = quant_1d_len_and_rec(row_s, 255, 0.0, True)
    res_norm = res_all / np.maximum(row_s_rec[:, None], 1e-8)
    col_s = np.mean(np.abs(res_norm), axis=0).astype(np.float32)
    col_s_bytes, col_s_rec = quant_1d_len_and_rec(col_s, 255, 0.0, True)
    sig_all = np.maximum(row_s_rec[:, None] * col_s_rec[None, :], 1e-8).astype(np.float32)

    z = (res_all / sig_all).ravel()
    step = max(1, len(z) // 1_500_000)
    lut_f32 = build_emp_lut_f32(z[::step], alpha=0.001).astype(np.float32)
    lut_bytes = len(lut_f32) * 4
    lut_y = np.ascontiguousarray(lut_f32.astype(np.float64), dtype=np.float64)

    payload_bytes = len(cdf_encode_bytes(target_u16, mu_all, sig_all, lut_y))
    k_bytes = rans_len_u8(k_arr)
    ptr_info = ptr_cost_all_modes(cat_idx, cat_pos, pool_total)
    total_bytes = payload_bytes + k_bytes + ptr_info["best_bytes"] + coef_bytes + row_s_bytes + col_s_bytes + lut_bytes
    bpw = total_bytes * 8.0 / (N * D)
    del pool_u16
    gc.collect()

    return {
        "name": name,
        "N": int(N),
        "D": int(D),
        "M_ext": int(M),
        "block_size": int(block_size),
        "K_max": int(K_max),
        "avg_k": round(float(k_arr.mean()), 4),
        "payload_bytes": int(payload_bytes),
        "k_bytes": int(k_bytes),
        "ptr_info": ptr_info,
        "coef_bytes": int(coef_bytes),
        "scale_lut_bytes": int(row_s_bytes + col_s_bytes + lut_bytes),
        "total_bytes": int(total_bytes),
        "bpw": round(bpw, 6),
        "rss_mb": round(get_rss_mb(), 1),
        "elapsed_s": round(time.time() - t0, 2),
    }


def load_lm_layer_bank(lm: LazyModel, layers: list[int], include_embed_even: np.ndarray | None = None) -> np.ndarray | None:
    mats = []
    if include_embed_even is not None:
        mats.append(include_embed_even)
    for l in layers:
        pfx = f"model.language_model.layers.{l}"
        for suffix in [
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
            k = f"{pfx}.{suffix}"
            if k in lm.keys:
                u = lm.get_bf16_u16(k)
                if u.shape[1] == 1024:
                    mats.append(u)
                elif u.shape[0] == 1024:
                    mats.append(np.ascontiguousarray(u.T))
    return np.vstack(mats) if mats else None


def load_vit_layer_bank(lm: LazyModel, blocks: list[int]) -> np.ndarray | None:
    mats = []
    for b in blocks:
        pfx = f"model.visual.blocks.{b}"
        for suffix in ["mlp.linear_fc1.weight", "mlp.linear_fc2.weight", "attn.qkv.weight", "attn.proj.weight"]:
            k = f"{pfx}.{suffix}"
            if k in lm.keys:
                u = lm.get_bf16_u16(k)
                if u.shape[1] == 768:
                    mats.append(u)
                elif u.shape[0] == 768:
                    mats.append(np.ascontiguousarray(u.T))
    return np.vstack(mats) if mats else None


def eval_small_tensors_group(lm: LazyModel) -> dict:
    small_keys = []
    for k in lm.keys:
        dt, shp = lm.info(k)
        if "BF16" not in dt and "bfloat16" not in dt:
            continue
        n = int(np.prod(shp))
        if n <= 200_000:
            small_keys.append((k, shp, n))

    indiv_bytes = 0
    all_u16 = []
    for k, shp, _ in small_keys:
        u = lm.get_bf16_u16(k)
        all_u16.append(u.ravel())
        buf = io.BytesIO()
        write_joint_u16_rans(buf, u)
        indiv_bytes += buf.tell() + len(k.encode()) + 16

    meta_str = "\n".join([f"{k}|{'x'.join(map(str, shp))}" for k, shp, _ in small_keys]).encode("utf-8")
    meta_zlib = zlib.compress(meta_str, level=9)
    concat_u16 = np.concatenate(all_u16)
    buf = io.BytesIO()
    write_joint_u16_rans(buf, concat_u16)
    grouped_bytes = 8 + len(meta_zlib) + buf.tell()
    return {
        "n_small_tensors": len(small_keys),
        "total_weights": int(len(concat_u16)),
        "indiv_bytes": int(indiv_bytes),
        "grouped_bytes": int(grouped_bytes),
        "meta_zlib_bytes": int(len(meta_zlib)),
        "savings_bytes": int(indiv_bytes - grouped_bytes),
    }


def main():
    ensure_dirs()
    lm = LazyModel()
    results = []

    # 1. Sliding window W in {0, 1, 2} on L12.down.T & L12.lin.O.T
    t_down12 = np.ascontiguousarray(lm.get_bf16_u16("model.language_model.layers.12.mlp.down_proj.weight").T)
    for W in [0, 1, 2]:
        bank = load_lm_layer_bank(lm, list(range(max(0, 12 - W), 12)))
        for B in ([16, 32, 64] if W == 1 else [16, 64]):
            for K_max in ([6, 8] if (W == 1 and B == 16) else [6]):
                r = eval_adaptive_omp_with_bank(f"L12.down.T_W{W}_B{B}_K{K_max}", t_down12, bank, B, K_max)
                results.append(r)
                print(r["name"], r["bpw"], r["avg_k"], r["ptr_info"]["best_mode"], f"RSS={r['rss_mb']:.0f}M", flush=True)
        del bank
        gc.collect()
    del t_down12

    t_lin12 = np.ascontiguousarray(lm.get_bf16_u16("model.language_model.layers.12.linear_attn.out_proj.weight").T)
    for W in [0, 1, 2]:
        bank = load_lm_layer_bank(lm, list(range(max(0, 12 - W), 12)))
        for B in [16, 64]:
            r = eval_adaptive_omp_with_bank(f"L12.lin.O.T_W{W}_B{B}_K6", t_lin12, bank, B, 6)
            results.append(r)
            print(r["name"], r["bpw"], r["avg_k"], r["ptr_info"]["best_mode"], f"RSS={r['rss_mb']:.0f}M", flush=True)
        del bank
        gc.collect()
    del t_lin12

    # 2. L1, L6, L18, L23, MTP down.T with W=1 vs W=1+embed_even
    emb_key = [k for k in lm.keys if "embed_tokens" in k][0]
    emb_even = np.ascontiguousarray(lm.get_bf16_u16(emb_key)[::2])
    for lbl, k_target, prev_ls in [
        ("L1.down.T", "model.language_model.layers.1.mlp.down_proj.weight", [0]),
        ("L6.down.T", "model.language_model.layers.6.mlp.down_proj.weight", [5]),
        ("L18.down.T", "model.language_model.layers.18.mlp.down_proj.weight", [17]),
        ("L23.down.T", "model.language_model.layers.23.mlp.down_proj.weight", [22]),
        ("MTP.down.T", "mtp.layers.0.mlp.down_proj.weight", [23]),
    ]:
        if k_target not in lm.keys:
            continue
        tgt = np.ascontiguousarray(lm.get_bf16_u16(k_target).T)
        bank_w1 = load_lm_layer_bank(lm, prev_ls, None)
        r1 = eval_adaptive_omp_with_bank(f"{lbl}_W1_B16_K6", tgt, bank_w1, 16, 6)
        results.append(r1)
        print(r1["name"], r1["bpw"], r1["avg_k"], f"RSS={r1['rss_mb']:.0f}M", flush=True)
        if lbl in ("L18.down.T", "L23.down.T", "MTP.down.T"):
            bank_emb = load_lm_layer_bank(lm, prev_ls, emb_even)
            r2 = eval_adaptive_omp_with_bank(f"{lbl}_W1+emb_even_B16_K6", tgt, bank_emb, 16, 6)
            results.append(r2)
            print(r2["name"], r2["bpw"], r2["avg_k"], f"RSS={r2['rss_mb']:.0f}M", flush=True)
            del bank_emb
        del tgt, bank_w1
        gc.collect()
    del emb_even
    gc.collect()

    # 3. ViT B1, B6, B11 fc2.T with W=0 vs W=1
    for b_idx in [1, 6, 11]:
        k_tgt = f"model.visual.blocks.{b_idx}.mlp.linear_fc2.weight"
        tgt = np.ascontiguousarray(lm.get_bf16_u16(k_tgt).T)
        r0 = eval_adaptive_omp_with_bank(f"ViT{b_idx}.fc2.T_W0_B16_K6", tgt, None, 16, 6)
        bank_v = load_vit_layer_bank(lm, [b_idx - 1])
        r1 = eval_adaptive_omp_with_bank(f"ViT{b_idx}.fc2.T_W1_B16_K6", tgt, bank_v, 16, 6)
        results.extend([r0, r1])
        print(r0["name"], r0["bpw"], "|", r1["name"], r1["bpw"], f"RSS={r1['rss_mb']:.0f}M", flush=True)
        del tgt, bank_v
        gc.collect()

    # 4. Small tensors group
    small_res = eval_small_tensors_group(lm)
    print("Small tensors group:", small_res, flush=True)
    lm.close()

    out_path = os.path.join(RESULTS_DIR, "phase19b_crosslayer.json")
    with open(out_path, "w") as f:
        json.dump({"phase": "19B", "results": results, "small_tensors_group": small_res}, f, indent=2)
    print(f"Saved {out_path}", flush=True)

    for r in results:
        oh = r["k_bytes"] + r["ptr_info"]["best_bytes"] + r["coef_bytes"] + r["scale_lut_bytes"]
        n_w = r["N"] * r["D"]
        log_experiment(
            exp_id=f"p19b_{r['name']}",
            phase="19B",
            hypothesis="Cross-layer sliding dictionary bank + block_size + K_max + pointer mode sweep",
            scope=r["name"],
            split="full_causal",
            n_weights=n_w,
            baseline_bpw=10.486,
            metric_in_sample=r["bpw"],
            metric_heldout=r["bpw"],
            overhead_bpw=oh * 8.0 / n_w,
            net_gain_bpw=10.486 - r["bpw"],
            status="PASS" if r["bpw"] < 10.486 else "FAIL",
            details=r,
        )


if __name__ == "__main__":
    main()
