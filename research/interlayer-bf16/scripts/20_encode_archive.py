#!/usr/bin/env python3
"""
Phase 20 Standalone Archive Encoder (AM20) ->
  results/qwen3.5-0.8B.p20.bin + results/ref_sha256_452_p20.json

Combines:
  - embed_tokens (rec_type=12): 266 row-dedup + B_emb=512, K_max=12 adaptive OLS-OMP
    + delta_class_sfx pointers + causal running ColChol(bc=32) + superblock StreamCdfEncoder
  - Layer-by-layer LM (0..23, mtp) with sliding W=6 bank + embed_even (L>=14, mtp)
    + Whitened-IRLS OMP (K_max=10, L1_bits pen=25.0) + 4 running type-specific ColChol(bc=32)
    + write_cdf_matrix_v20 (rec_type=11, streaming 64-bit CDF + [parents, mu_omp, abs_energy] het)
  - ViT (0..11) with sliding W=6 bank: min(p18_dag, p20_v20)
  - Small tensors (non-LN) grouped via write_small_group (rec_type=10)
"""
from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
import struct
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    MODEL_PATH,
    RESULTS_DIR,
    bf16_u16_to_float,
    bf16_ulp_residual,
    classify_tensor,
    cleanup,
    ensure_dirs,
    zigzag_encode,
)
from p18_codec_core import (
    N_LUT,
    build_emp_lut_f32,
    cdf_decode_u16,
    cdf_encode_bytes,
    decode_rans_u8_bytes,
    encode_rans_u8_bytes,
    pack_bits,
    read_quant_1d,
    sinkhorn_l1,
    write_cdf_matrix,
    write_joint_u16_rans,
    write_quant_1d,
)
from p19_codec_core import read_omp_indices_v2, write_omp_indices_v2, write_small_group
from p20_codec_core import (
    StreamCdfEncoder,
    build_block_chol,
    read_sorted_omp_edges,
    update_running_cov,
    write_cdf_matrix_v20,
    write_sorted_omp_edges,
)

ARCHIVE_PATH = RESULTS_DIR / "qwen3.5-0.8B.p20.bin"
REF_SHA_PATH = RESULTS_DIR / "ref_sha256_452_p20.json"


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def sha256_u16(u16: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(u16, dtype=np.uint16).tobytes()).hexdigest()


def write_tensor_record_header(f: io.BufferedWriter, name: str, shape: Tuple[int, ...]) -> None:
    nb = name.encode("utf-8")
    f.write(struct.pack("<H", len(nb)) + nb)
    f.write(struct.pack("<B", len(shape)))
    for d in shape:
        f.write(struct.pack("<I", int(d)))


def write_parent_refs(f: io.BufferedWriter, parent_names: List[str]) -> None:
    f.write(struct.pack("<B", len(parent_names)))
    for pn in parent_names:
        pb = pn.encode("utf-8")
        f.write(struct.pack("<H", len(pb)) + pb)


def search_omp_gpu_p18(
    tgt_np: np.ndarray,
    srcs_np: List[np.ndarray],
    k_omp: int,
    block_size: int,
    device: str,
    pool_mode: int = 0,
    extra_pool_f32: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    R, C = tgt_np.shape
    S = len(srcs_np)
    P_ext = 0 if extra_pool_f32 is None else int(extra_pool_f32.shape[0])
    tgt_t = torch.from_numpy(tgt_np).to(device)
    Xc = torch.stack([torch.from_numpy(s).to(device) for s in srcs_np], dim=-1) if S > 0 else None

    if k_omp == 0:
        if S == 0:
            del tgt_t
            return None, None, None
        XtX = torch.einsum("rci,rcj->rij", Xc, Xc) + 1e-4 * torch.eye(S, device=device)[None]
        Xty = torch.einsum("rci,rc->ri", Xc, tgt_t)
        w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        w_np = np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
        del tgt_t, Xc
        return None, None, w_np

    if pool_mode == 0:
        coef_blk0 = None
        if S > 0:
            XtX0 = torch.einsum("rci,rcj->rij", Xc[:block_size], Xc[:block_size]) + 1e-4 * torch.eye(S, device=device)[None]
            Xty0 = torch.einsum("rci,rc->ri", Xc[:block_size], tgt_t[:block_size])
            w0 = torch.linalg.solve(XtX0, Xty0.unsqueeze(-1)).squeeze(-1)
            coef_blk0 = np.clip(np.nan_to_num(w0.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
            XtX = torch.einsum("rci,rcj->rij", Xc, Xc) + 1e-4 * torch.eye(S, device=device)[None]
            Xty = torch.einsum("rci,rc->ri", Xc, tgt_t)
            wc = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
            res_cur = tgt_t - torch.einsum("rcs,rs->rc", Xc, wc)
        else:
            res_cur = tgt_t.clone()

        xn = tgt_t / torch.clamp(torch.linalg.norm(tgt_t, dim=1, keepdim=True), min=1e-8)
        row_ids = torch.arange(R, device=device)
        blk_start = (row_ids // block_size) * block_size
        col_ids = torch.arange(R, device=device)
        mask = col_ids.unsqueeze(0) < blk_start.unsqueeze(1)
        chosen: List[torch.Tensor] = []
        valid = torch.arange(block_size, R, device=device)
        for k in range(1, k_omp + 1):
            rn = res_cur / torch.clamp(torch.linalg.norm(res_cur, dim=1, keepdim=True), min=1e-8)
            sim = (rn @ xn.T).abs().masked_fill(~mask, -1.0)
            for prev in chosen:
                sim.scatter_(1, prev.unsqueeze(1), -1.0)
            best_j = torch.argmax(sim, dim=1)
            chosen.append(best_j)
            parts = [Xc[valid]] if S > 0 else []
            for idx_t in chosen:
                parts.append(tgt_t[idx_t[valid]].unsqueeze(-1))
            X_all = torch.cat(parts, dim=-1)
            Ktot = S + k
            XtX = torch.einsum("nci,ncj->nij", X_all, X_all) + 1e-4 * torch.eye(Ktot, device=device)[None]
            Xty = torch.einsum("nci,nc->ni", X_all, tgt_t[valid])
            w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
            res_cur[valid] = tgt_t[valid] - torch.einsum("ncs,ns->nc", X_all, w)

        w_rest = np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
        omp_idx = np.stack([c[valid].cpu().numpy() for c in chosen], axis=1).astype(np.int32)
        del tgt_t, Xc, res_cur, xn
        return omp_idx, coef_blk0, w_rest

    if S > 0:
        XtX = torch.einsum("rci,rcj->rij", Xc, Xc) + 1e-4 * torch.eye(S, device=device)[None]
        Xty = torch.einsum("rci,rc->ri", Xc, tgt_t)
        wc = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        res_cur = tgt_t - torch.einsum("rcs,rs->rc", Xc, wc)
    else:
        res_cur = tgt_t.clone()

    xn_intra = (tgt_t / torch.clamp(torch.linalg.norm(tgt_t, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
    row_ids = torch.arange(R, device=device)
    blk_start = (row_ids // block_size) * block_size
    col_ids = torch.arange(R, device=device)
    intra_mask = col_ids.unsqueeze(0) < blk_start.unsqueeze(1)
    ext_cpu_fp16 = None
    xn_ext = None
    if P_ext > 0:
        assert extra_pool_f32 is not None
        ext_cpu_fp16 = torch.from_numpy(extra_pool_f32).to(torch.float16)
        xn_ext = torch.empty((P_ext, C), dtype=torch.float16, device=device)
        for p0 in range(0, P_ext, 16384):
            p1 = min(p0 + 16384, P_ext)
            eb = ext_cpu_fp16[p0:p1].to(device=device, dtype=torch.float32)
            xn_ext[p0:p1] = (eb / torch.clamp(torch.linalg.norm(eb, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
            del eb

    chosen = []
    for k in range(1, k_omp + 1):
        rn = (res_cur / torch.clamp(torch.linalg.norm(res_cur, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        best_v = torch.full((R,), -2.0, device=device, dtype=torch.float32)
        best_i = torch.zeros((R,), dtype=torch.long, device=device)
        if P_ext > 0:
            for p0 in range(0, P_ext, 16384):
                p1 = min(p0 + 16384, P_ext)
                sim = (rn @ xn_ext[p0:p1].T).abs().float()
                for prev in chosen:
                    m = (prev >= p0) & (prev < p1)
                    if m.any():
                        sim[m, prev[m] - p0] = -1.0
                v, idx = sim.max(dim=1)
                bt = v > best_v
                best_v = torch.where(bt, v, best_v)
                best_i = torch.where(bt, idx + p0, best_i)
        sim_in = (rn @ xn_intra.T).abs().float().masked_fill(~intra_mask, -1.0)
        for prev in chosen:
            m = prev >= P_ext
            if m.any():
                sim_in[m, prev[m] - P_ext] = -1.0
        v_in, idx_in = sim_in.max(dim=1)
        bt_in = v_in > best_v
        best_i = torch.where(bt_in, idx_in + P_ext, best_i)
        chosen.append(best_i)

        parts = [Xc] if S > 0 else []
        for idx_t in chosen:
            m_ext = idx_t < P_ext
            atoms = torch.empty((R, C), dtype=torch.float32, device=device)
            if m_ext.any() and ext_cpu_fp16 is not None:
                atoms[m_ext] = ext_cpu_fp16[idx_t[m_ext].cpu()].to(device=device, dtype=torch.float32)
            if (~m_ext).any():
                atoms[~m_ext] = tgt_t[idx_t[~m_ext] - P_ext]
            parts.append(atoms.unsqueeze(-1))
        X_all = torch.cat(parts, dim=-1)
        Ktot = S + k
        XtX = torch.einsum("nci,ncj->nij", X_all, X_all) + 1e-4 * torch.eye(Ktot, device=device)[None]
        Xty = torch.einsum("nci,nc->ni", X_all, tgt_t)
        w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        res_cur = tgt_t - torch.einsum("ncs,ns->nc", X_all, w)

    w_rest = np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
    omp_idx = np.stack([c.cpu().numpy() for c in chosen], axis=1).astype(np.int32)
    del tgt_t, Xc, res_cur, xn_intra, xn_ext, ext_cpu_fp16
    return omp_idx, None, w_rest


def search_unified_irls_gpu(
    target_u16: np.ndarray,
    parent_f32s: List[np.ndarray],
    ext_bank_u16: Optional[np.ndarray],
    block_size: int = 32,
    K_max: int = 10,
    pen_bits: float = 25.0,
    use_whiten_irls: bool = True,
):
    """Low-RAM GPU Column-Whitened IRLS-OMP search combining DAG parents + ext_bank_u16 + causal intra blocks."""
    N, D = target_u16.shape
    S = len(parent_f32s)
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
    Xc_w = torch.stack([torch.from_numpy(s).to(device) * inv_c_t for s in parent_f32s], dim=-1) if S > 0 else None

    if S > 0:
        XtX0 = torch.einsum("rci,rcj->rij", Xc_w, Xc_w) + 1e-4 * torch.eye(S, device=device)[None]
        Xty0 = torch.einsum("rci,rc->ri", Xc_w, tgt_w_t)
        w0 = torch.linalg.solve(XtX0, Xty0.unsqueeze(-1)).squeeze(-1)
        res_w = tgt_w_t - torch.einsum("rcs,rs->rc", Xc_w, w0)
        w_hist = [np.clip(np.nan_to_num(w0.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)]
    else:
        res_w = tgt_w_t.clone()
        w_hist = [np.zeros((N, 0), dtype=np.float32)]

    err_hist = [res_w.abs().mean(dim=1).cpu().numpy() if use_whiten_irls else (res_w * res_w).sum(dim=1).cpu().numpy()]
    chosen: List[torch.Tensor] = []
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

        parts = [Xc_w] if S > 0 else []
        for idx_t in chosen:
            atoms_w = torch.from_numpy(bf16_u16_to_float(pool_u16[idx_t.cpu().numpy()])).to(device) * inv_c_t
            parts.append(atoms_w.unsqueeze(-1))
        X_w = torch.cat(parts, dim=-1)
        Ktot = S + k
        XtX = torch.einsum("nci,ncj->nij", X_w, X_w) + 1e-4 * torch.eye(Ktot, device=device)[None]
        Xty = torch.einsum("nci,nc->ni", X_w, tgt_w_t)
        w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        res_w = tgt_w_t - torch.einsum("ncs,ns->nc", X_w, w)

        if use_whiten_irls:
            for _ in range(2):
                rs = torch.clamp(res_w.abs().mean(dim=1, keepdim=True), min=1e-6)
                wt = 1.0 / (res_w.abs() / rs + 0.5)
                Xw_wt = X_w * wt.unsqueeze(-1)
                XtX = torch.einsum("nci,ncj->nij", Xw_wt, X_w) + 1e-4 * torch.eye(Ktot, device=device)[None]
                Xty = torch.einsum("nci,nc->ni", Xw_wt, tgt_w_t)
                w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
                res_w = tgt_w_t - torch.einsum("ncs,ns->nc", X_w, w)

        if M == 0:
            res_w[:block_size] = tgt_w_t[:block_size] if S == 0 else (
                tgt_w_t[:block_size] - torch.einsum("rcs,rs->rc", Xc_w[:block_size], w0[:block_size])
            )
        err_hist.append(res_w.abs().mean(dim=1).cpu().numpy() if use_whiten_irls else (res_w * res_w).sum(dim=1).cpu().numpy())
        w_hist.append(np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0))

    idx_all = np.stack([c.cpu().numpy() for c in chosen], axis=1).astype(np.int32)
    del xn_gpu, tgt_w_t, Xc_w, res_w, pool_u16
    torch.cuda.empty_cache()

    mult = D if use_whiten_irls else 0.5 * D
    scores = np.stack([mult * np.log2(np.maximum(err_hist[k], 1e-12)) + k * pen_bits for k in range(K_max + 1)], axis=1)
    if M == 0:
        scores[:block_size, 1:] = 1e18
    k_arr = np.argmin(scores, axis=1).astype(np.uint8)

    w_par_raw = np.zeros((N, S), dtype=np.float32) if S > 0 else None
    all_i, all_p, all_s, all_c = [], [], [], []
    for r in range(N):
        kr = int(k_arr[r])
        if S > 0:
            w_par_raw[r] = w_hist[kr][r, :S]
        if kr > 0:
            all_i.append(idx_all[r, :kr])
            all_p.append(np.full(kr, M + r, dtype=np.int32))
            all_s.append(np.arange(kr, dtype=np.uint8))
            all_c.append(w_hist[kr][r, S : S + kr])

    cat_idx = np.concatenate(all_i) if all_i else np.zeros(0, dtype=np.int32)
    cat_pos = np.concatenate(all_p) if all_p else np.zeros(0, dtype=np.int32)
    cat_slots = np.concatenate(all_s) if all_s else np.zeros(0, dtype=np.uint8)
    cat_coef = np.concatenate(all_c) if all_c else np.zeros(0, dtype=np.float32)
    return k_arr, w_par_raw, cat_idx, cat_pos, cat_slots, cat_coef


def build_family_luts(sf: Any) -> List[np.ndarray]:
    def quick_lut(key: str, trans: bool = False) -> np.ndarray:
        w = sf.get_tensor(key).to(torch.float32).numpy()
        if trans:
            w = w.T.copy()
        sr, sc = sinkhorn_l1(np.maximum(np.abs(w), 1e-12), iters=4)
        sig = (sr[:, None] * sc[None, :]).astype(np.float32)
        return build_emp_lut_f32((w / sig).ravel()[::16])

    lut0 = quick_lut("model.language_model.layers.12.mlp.down_proj.weight", True)

    fd = sf.get_tensor("model.language_model.layers.12.mlp.down_proj.weight").to(torch.float32).numpy().T
    fg = sf.get_tensor("model.language_model.layers.12.mlp.gate_proj.weight").to(torch.float32).numpy()
    fu = sf.get_tensor("model.language_model.layers.12.mlp.up_proj.weight").to(torch.float32).numpy()
    X = np.stack([fd, fg], axis=-1)
    c = np.linalg.solve(np.einsum("rci,rcj->rij", X, X) + 1e-4 * np.eye(2)[None], np.einsum("rci,rc->ri", X, fu)[..., None])[..., 0]
    ru = fu - np.einsum("rcs,rs->rc", X, c)
    sr, sc = sinkhorn_l1(np.maximum(np.abs(ru), 1e-12), iters=4)
    lut1 = build_emp_lut_f32((ru / (sr[:, None] * sc[None, :])).ravel()[::16])

    fqkv = sf.get_tensor("model.language_model.layers.12.linear_attn.in_proj_qkv.weight").to(torch.float32).numpy()
    fq, fk = fqkv[:2048], fqkv[2048:4096]
    c2 = (fq * fk).sum(axis=1) / ((fq * fq).sum(axis=1) + 1e-4)
    rk = fk - c2[:, None] * fq
    sr2, sc2 = sinkhorn_l1(np.maximum(np.abs(rk), 1e-12), iters=4)
    lut2 = build_emp_lut_f32((rk / (sr2[:, None] * sc2[None, :])).ravel()[::16])

    f1 = sf.get_tensor("model.visual.blocks.6.mlp.linear_fc1.weight").to(torch.float32).numpy()
    f2 = sf.get_tensor("model.visual.blocks.6.mlp.linear_fc2.weight").to(torch.float32).numpy().T
    c3 = (f2 * f1).sum(axis=1) / ((f2 * f2).sum(axis=1) + 1e-4)
    r3 = f1 - c3[:, None] * f2
    sr3, sc3 = sinkhorn_l1(np.maximum(np.abs(r3), 1e-12), iters=4)
    lut3 = build_emp_lut_f32((r3 / (sr3[:, None] * sc3[None, :])).ravel()[::16])

    lut4 = quick_lut("model.visual.blocks.0.mlp.linear_fc1.weight", False)
    return [lut0, lut1, lut2, lut3, lut4]


def classify_lm_cov_kind(name: str) -> str:
    if "mlp.down_proj" in name:
        return "mlp_out"
    if "mlp.gate_proj" in name or "mlp.up_proj" in name:
        return "mlp_in"
    if "out_proj" in name or "o_proj" in name:
        return "attn_out"
    return "attn_in"


def get_lm_col_chol_A(
    covs: Dict[str, np.ndarray], cov_rows: Dict[str, int], cov_kind: str
) -> Optional[np.ndarray]:
    if cov_kind == "attn_out":
        if cov_rows["attn_out"] + cov_rows["mlp_out"] < 1024:
            return None
        return build_block_chol(covs["attn_out"] + covs["mlp_out"], bc=16, reg_mult=5e-3)
    if cov_rows[cov_kind] < 1024:
        return None
    return build_block_chol(covs[cov_kind], bc=16, reg_mult=5e-3)


def classify_vit_cov_kind(name: str) -> str:
    if "attn.proj.weight" in name or "mlp.linear_fc2.weight" in name:
        return "out"
    return "in"


def get_vit_col_chol_A(
    vit_covs: Dict[str, np.ndarray], vit_cov_rows: Dict[str, int], vkind: str
) -> Optional[np.ndarray]:
    if vit_cov_rows[vkind] < 768:
        return None
    return build_block_chol(vit_covs[vkind], bc=16, reg_mult=1e-2)


def encode_embed_omp_record_p20(
    f: io.BufferedWriter,
    sf: Any,
    ref_hashes: Dict[str, Any],
    device: str,
) -> Tuple[int, int, np.ndarray]:
    """
    Encode embed_tokens (rec_type=12):
      Cyclic shift 32768 (0 perm bits) + 266 row-dedup + B_emb=512, K_max=12 adaptive OLS-OMP (pen=18.0)
      + SortedGaps edges + causal running ColChol(bc=16) + POST-ColChol Sinkhorn/LUT + superblock StreamCdfEncoder.
    """
    key = "model.language_model.embed_tokens.weight"
    sl = sf.get_slice(key)
    n_rows, n_cols = sl.get_shape()
    n = n_rows * n_cols
    B_emb = 512
    K_max = 12
    pen_bits = 18.0
    S_blk = 8192
    bc = 16
    shift = 0

    def get_shifted_u16(b0: int, b1: int) -> np.ndarray:
        return sl[b0:b1, :].view(torch.uint16).numpy().copy()

    # Hash original order [0..n_rows) for SHA-256 verification
    sha_orig = hashlib.sha256()
    for b0 in range(0, n_rows, 16384):
        b1 = min(b0 + 16384, n_rows)
        sha_orig.update(sl[b0:b1, :].view(torch.uint16).numpy().tobytes())
    ref_hashes[key] = {"shape": [n_rows, n_cols], "sha256": sha_orig.hexdigest()}

    row_hashes: Dict[bytes, int] = {}
    is_dup = np.zeros(n_rows, dtype=bool)
    dup_src = np.zeros(n_rows, dtype=np.int32)

    x_pool = torch.empty((n_rows, n_cols), dtype=torch.float16, device="cpu")
    for b0 in range(0, n_rows, 16384):
        b1 = min(b0 + 16384, n_rows)
        u_b = get_shifted_u16(b0, b1)
        x_pool[b0:b1] = torch.from_numpy(bf16_u16_to_float(u_b)).to(torch.float16)
        for i in range(b1 - b0):
            rb = u_b[i].tobytes()
            gi = b0 + i
            if rb in row_hashes:
                is_dup[gi] = True
                dup_src[gi] = row_hashes[rb]
            else:
                row_hashes[rb] = gi

    xn_pool = torch.empty((n_rows, n_cols), dtype=torch.float16, device=device)
    for b0 in range(0, n_rows, 16384):
        b1 = min(b0 + 16384, n_rows)
        xb = x_pool[b0:b1].to(device=device, dtype=torch.float32)
        xn_pool[b0:b1] = (xb / torch.clamp(torch.linalg.norm(xb, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        del xb

    blk_meta: List[Tuple[Optional[np.ndarray], Optional[List[np.ndarray]], Optional[List[np.ndarray]]]] = []
    uniq_count = int((~is_dup).sum())

    for bi, b0 in enumerate(range(0, n_rows, B_emb)):
        b1 = min(b0 + B_emb, n_rows)
        if bi == 0:
            blk_meta.append((None, None, None))
            continue

        Q_x = x_pool[b0:b1].to(device=device, dtype=torch.float32)
        res_cur = Q_x.clone()
        chosen: List[torch.Tensor] = []
        e_hist = [(res_cur * res_cur).sum(dim=1).cpu().numpy()]
        w_hist = [np.zeros((b1 - b0, 0), dtype=np.float32)]
        for _ in range(K_max):
            rn = (res_cur / torch.clamp(torch.linalg.norm(res_cur, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
            best_v = torch.full((b1 - b0,), -2.0, device=device, dtype=torch.float32)
            best_i = torch.zeros((b1 - b0,), dtype=torch.long, device=device)
            for p0 in range(0, b0, 16384):
                p1 = min(p0 + 16384, b0)
                sim = (rn @ xn_pool[p0:p1].T).abs().float()
                for prev in chosen:
                    m = (prev >= p0) & (prev < p1)
                    if m.any():
                        sim[m, prev[m] - p0] = -1.0
                v, idx = sim.max(dim=1)
                bt = v > best_v
                best_v = torch.where(bt, v, best_v)
                best_i = torch.where(bt, idx + p0, best_i)
            chosen.append(best_i)

            X_cols = [x_pool[idx_t.cpu()].to(device=device, dtype=torch.float32).unsqueeze(-1) for idx_t in chosen]
            X = torch.cat(X_cols, dim=-1)
            XtX = torch.einsum("nci,ncj->nij", X, X) + 1e-4 * torch.eye(len(chosen), device=device)[None]
            Xty = torch.einsum("nci,nc->ni", X, Q_x)
            w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
            res_cur = Q_x - torch.einsum("ncs,ns->nc", X, w)
            e_hist.append((res_cur * res_cur).sum(dim=1).cpu().numpy())
            w_hist.append(np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0))

        scores = np.stack([0.5 * n_cols * np.log2(np.maximum(e_hist[k], 1e-12)) + k * pen_bits for k in range(K_max + 1)], axis=1)
        best_k = np.argmin(scores, axis=1).astype(np.uint8)
        idx_np = np.stack([c.cpu().numpy() for c in chosen], axis=1).astype(np.int32)

        w_sel: List[np.ndarray] = []
        idx_sel: List[np.ndarray] = []
        for r in range(b1 - b0):
            kr = int(best_k[r])
            if kr > 0:
                idx_sel.append(idx_np[r, :kr])
                w_sel.append(w_hist[kr][r])
            else:
                idx_sel.append(np.zeros(0, dtype=np.int32))
                w_sel.append(np.zeros(0, dtype=np.float32))
        blk_meta.append((best_k, idx_sel, w_sel))
        del Q_x, res_cur, X, XtX, Xty, w

    del xn_pool
    cleanup()

    start_pos = f.tell()
    write_tensor_record_header(f, key, (n_rows, n_cols))
    # rec_type = 12 (embed P20 v2: B_emb=512, K_max=12, S_blk=8192, bc=16, shift=32768)
    f.write(struct.pack("<BHBHBI", 12, B_emb, K_max, S_blk, bc, shift))

    dup_bits = np.packbits(is_dup.astype(np.uint8)).tobytes()
    n_dups = int(is_dup.sum())
    f.write(struct.pack("<I", n_dups))
    f.write(dup_bits)
    if n_dups > 0:
        f.write(pack_bits(dup_src[is_dup], 18))

    # Single preprocessing pass: SortedGaps edge blobs + EMA cov_pre + per-superblock col_sig_q + row_mult_raw & z_samp_list
    blk_k_bytes: List[bytes] = [b""] * ((n_rows + B_emb - 1) // B_emb)
    blk_edge_bytes: List[bytes] = [b""] * ((n_rows + B_emb - 1) // B_emb)
    sb_cs_bytes: List[bytes] = []
    cov_pre = np.zeros((n_cols, n_cols), dtype=np.float64)
    row_mult_raw = np.ones(n_rows, dtype=np.float32)
    z_samp_list: List[np.ndarray] = []

    for sb0 in range(0, n_rows, S_blk):
        sb1 = min(sb0 + S_blk, n_rows)
        bi_start = sb0 // B_emb
        bi_end = (sb1 + B_emb - 1) // B_emb
        A_pre = build_block_chol(cov_pre, bc=bc, reg_mult=2e-3) if sb0 >= S_blk else None
        cov_pre *= 0.50

        sb_items = []
        sb_mc = []
        for bi in range(bi_start, bi_end):
            b0 = bi * B_emb
            b1 = min(b0 + B_emb, n_rows)
            u_b = get_shifted_u16(b0, b1)
            m_u = ~is_dup[b0:b1]
            n_u = int(m_u.sum())
            best_k, idx_sel, w_sel = blk_meta[bi]
            if bi == 0:
                res_u = bf16_u16_to_float(u_b[m_u])
            else:
                u_locs = np.where(m_u)[0]
                k_u = best_k[m_u]
                enc_k = encode_rans_u8_bytes(k_u)
                blk_k_bytes[bi] = struct.pack("<I", len(enc_k)) + enc_k

                cat_i_list, cat_c_list = [], []
                for r_loc in u_locs:
                    kr = int(best_k[r_loc])
                    if kr > 0:
                        cat_i_list.append(idx_sel[r_loc])
                        cat_c_list.append(w_sel[r_loc])
                cat_i = np.concatenate(cat_i_list) if cat_i_list else np.zeros(0, dtype=np.int32)
                cat_c = np.concatenate(cat_c_list) if cat_c_list else np.zeros(0, dtype=np.float32)

                e_buf = io.BytesIO()
                s_idx, s_cq = write_sorted_omp_edges(e_buf, k_u, cat_i, cat_c, M=0, row_offsets=b0 + u_locs)
                blk_edge_bytes[bi] = e_buf.getvalue()

                mu_u = np.zeros((n_u, n_cols), dtype=np.float32)
                ptr = 0
                for ri in range(n_u):
                    kr = int(k_u[ri])
                    if kr > 0:
                        mu_u[ri] = (s_cq[ptr : ptr + kr, None] * x_pool[s_idx[ptr : ptr + kr]].float().numpy()).sum(axis=0)
                        ptr += kr
                res_u = bf16_u16_to_float(u_b[m_u]) - mu_u

            if n_u > 0:
                sb_items.append((b0, b1, m_u, res_u))
                if A_pre is not None:
                    sb_mc.append(res_u @ A_pre.T)
                update_running_cov(cov_pre, res_u, normalize_rows=False)

        g_pre = 0.0
        if A_pre is not None and sb_mc:
            r_cat = np.concatenate([it[3] for it in sb_items], axis=0)
            mc_cat = np.concatenate(sb_mc, axis=0)
            g_raw = float(np.clip((r_cat * mc_cat).sum() / ((mc_cat * mc_cat).sum() + 1e-12), 0.0, 1.2))
            cand = np.float16(g_raw)
            if float(cand) >= 0.05 and float(np.mean(np.abs(r_cat - float(cand) * mc_cat))) < float(np.mean(np.abs(r_cat))) * 0.999:
                g_pre = float(cand)
            del r_cat, mc_cat

        r_post_list = []
        for mc_ptr, (b0, b1, m_u, res_u) in enumerate(sb_items):
            res_post = res_u if (g_pre == 0.0 or A_pre is None) else (res_u - g_pre * sb_mc[mc_ptr])
            r_post_list.append((b0, b1, m_u, res_post))

        r_post_cat = np.concatenate([it[3] for it in r_post_list], axis=0)
        cs_raw = np.maximum(np.abs(r_post_cat).mean(axis=0) * math.sqrt(math.pi / 2.0), 1e-6)
        del r_post_cat
        b_cs = io.BytesIO()
        cs_q = write_quant_1d(b_cs, cs_raw, levels=24, clip_p=0.2, is_log2=True)
        sb_cs_bytes.append(b_cs.getvalue())

        for b0, b1, m_u, res_post in r_post_list:
            rn = np.maximum(np.abs(res_post / cs_q[None, :]).mean(axis=1), 1e-4)
            row_mult_raw[b0:b1][m_u] = rn
            z_samp_list.append((res_post / (cs_q[None, :] * rn[:, None]))[::24].ravel())
        del sb_items, sb_mc, r_post_list

    del x_pool, blk_meta, cov_pre
    cleanup()

    uniq_ids = np.where(~is_dup)[0]
    b_rn = io.BytesIO()
    write_quant_1d(b_rn, row_mult_raw[uniq_ids], levels=24, clip_p=0.2, is_log2=True)
    raw_rn = b_rn.getvalue()
    f.write(raw_rn)
    rn_uniq_q = read_quant_1d(io.BytesIO(raw_rn), uniq_ids.size, is_log2=True)
    row_mult_all = np.ones(n_rows, dtype=np.float32)
    row_mult_all[uniq_ids] = rn_uniq_q

    lut_y = build_emp_lut_f32(np.concatenate(z_samp_list), alpha=0.001)
    f.write(lut_y.astype(np.float32).tobytes())
    lut_f32_64 = lut_y.astype(np.float32).astype(np.float64)
    del z_samp_list, row_mult_raw, rn_uniq_q

    dec_u16_all = np.empty((n_rows, n_cols), dtype=np.uint16)
    cov_emb = np.zeros((n_cols, n_cols), dtype=np.float64)

    for sb_idx, sb0 in enumerate(range(0, n_rows, S_blk)):
        sb1 = min(sb0 + S_blk, n_rows)
        bi_start = sb0 // B_emb
        bi_end = (sb1 + B_emb - 1) // B_emb

        A_emb = build_block_chol(cov_emb, bc=bc, reg_mult=2e-3) if sb0 >= S_blk else None
        cov_emb *= 0.50

        f.write(sb_cs_bytes[sb_idx])
        col_sig_q = read_quant_1d(io.BytesIO(sb_cs_bytes[sb_idx]), n_cols, is_log2=True)

        sb_blocks = []
        res_for_gamma = []
        mu_col_for_gamma = []
        for bi in range(bi_start, bi_end):
            b0 = bi * B_emb
            b1 = min(b0 + B_emb, n_rows)
            u_b = get_shifted_u16(b0, b1)
            m_u = ~is_dup[b0:b1]
            n_u = int(m_u.sum())
            if bi > 0 and n_u > 0:
                k_io = io.BytesIO(blk_k_bytes[bi])
                len_k = struct.unpack("<I", k_io.read(4))[0]
                k_u = decode_rans_u8_bytes(io.BytesIO(k_io.read(len_k)), n_u)
                u_locs = np.where(m_u)[0]
                s_idx, s_cq = read_sorted_omp_edges(io.BytesIO(blk_edge_bytes[bi]), k_u, M=0, row_offsets=b0 + u_locs)
                mu_u = np.zeros((n_u, n_cols), dtype=np.float32)
                ptr = 0
                for ri in range(n_u):
                    kr = int(k_u[ri])
                    if kr > 0:
                        mu_u[ri] = (s_cq[ptr : ptr + kr, None] * bf16_u16_to_float(dec_u16_all[s_idx[ptr : ptr + kr]])).sum(axis=0)
                        ptr += kr
            else:
                mu_u = np.zeros((n_u, n_cols), dtype=np.float32)

            if n_u > 0:
                u_uniq = u_b[m_u]
                res_u = bf16_u16_to_float(u_uniq) - mu_u
                if A_emb is not None:
                    res_for_gamma.append(res_u)
                    mu_col_for_gamma.append(res_u @ A_emb.T)
                ptr = 0
                for i in range(b1 - b0):
                    gi = b0 + i
                    if not is_dup[gi]:
                        dec_u16_all[gi] = u_uniq[ptr]
                        ptr += 1
                    else:
                        dec_u16_all[gi] = dec_u16_all[int(dup_src[gi])]
                update_running_cov(cov_emb, res_u, normalize_rows=False)
                sb_blocks.append((bi, b0, b1, m_u, n_u, u_uniq, mu_u, res_u))
            else:
                for i in range(b1 - b0):
                    gi = b0 + i
                    dec_u16_all[gi] = dec_u16_all[int(dup_src[gi])]
                sb_blocks.append((bi, b0, b1, m_u, 0, None, None, None))

        for bi, b0, b1, m_u, n_u, _, _, _ in sb_blocks:
            if bi > 0 and n_u > 0:
                f.write(blk_k_bytes[bi])
                f.write(blk_edge_bytes[bi])

        gamma_f16 = np.float16(0.0)
        if A_emb is not None and res_for_gamma:
            r_cat = np.concatenate(res_for_gamma, axis=0)
            mc_cat = np.concatenate(mu_col_for_gamma, axis=0)
            g_raw = float(np.clip((r_cat * mc_cat).sum() / ((mc_cat * mc_cat).sum() + 1e-12), 0.0, 1.2))
            cand = np.float16(g_raw)
            if float(cand) >= 0.05 and float(np.mean(np.abs(r_cat - float(cand) * mc_cat))) < float(np.mean(np.abs(r_cat))) * 0.999:
                gamma_f16 = cand
            del r_cat, mc_cat
        if sb0 >= 8192:
            f.write(gamma_f16.tobytes())

        g_val = float(gamma_f16)
        enc = StreamCdfEncoder(cap_bytes=max(2 * (sb1 - sb0) * n_cols + 32768, 65536))
        for bi, b0, b1, m_u, n_u, u_uniq, mu_u, res_u in sb_blocks:
            if n_u == 0:
                continue
            sig_u = (row_mult_all[b0:b1][m_u, None] * col_sig_q[None, :]).astype(np.float32)
            if g_val == 0.0 or A_emb is None:
                enc.push(u_uniq, mu_u, sig_u, lut_f32_64)
            else:
                for c0 in range(0, n_cols, bc):
                    c1 = min(c0 + bc, n_cols)
                    mu_bc = mu_u[:, c0:c1] if c0 == 0 else (mu_u[:, c0:c1] + g_val * (res_u[:, :c0] @ A_emb[c0:c1, :c0].T))
                    enc.push(u_uniq[:, c0:c1], mu_bc, sig_u[:, c0:c1], lut_f32_64)
        pay_sb = enc.finish()
        f.write(struct.pack("<I", len(pay_sb)))
        f.write(pay_sb)
        del sb_blocks, res_for_gamma, mu_col_for_gamma, pay_sb

    # Unshifted SHA-256 verification and even-row extraction
    h_dec = hashlib.sha256(dec_u16_all.tobytes())
    assert h_dec.hexdigest() == sha_orig.hexdigest(), "embed_tokens SHA-256 mismatch!"
    embed_even_u16 = dec_u16_all[0:n_rows:2].copy()
    del dec_u16_all, row_mult_all, blk_k_bytes, blk_edge_bytes, cov_emb, sb_cs_bytes
    cleanup()
    return f.tell() - start_pos, n, embed_even_u16


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Phase 20 Archive Encoder (RSS={rss_mb():.0f}MB, device={device})...", flush=True)

    with open(RESULTS_DIR / "phase18b_deltanet.json", "r", encoding="utf-8") as fp:
        p18b = {r["layer"]: r for r in json.load(fp)["layers"]}
    with open(RESULTS_DIR / "phase18c_vit_mlp.json", "r", encoding="utf-8") as fp:
        p18c = json.load(fp)
    vit_attn_plan = {r["block"]: r for r in p18c["vit_attn"]}
    vit_mlp_plan = {r["block"]: r for r in p18c["vit_mlp"]}
    merger_fc1_plan = p18c["vis_merger_fc1"]
    merger_fc2_plan = p18c["vis_merger_fc2"]
    mlp_25_plan = {r["layer"]: r for r in p18c["mlp_25"]}
    fullattn_plan = {r["layer"]: r for r in p18c["fullattn_7"]}

    ref_hashes: Dict[str, Any] = {}
    family_totals: Dict[str, Dict[str, int]] = {}
    n_records = 0
    mode_counts = {"p18_dag": 0, "p20_v20": 0}

    def add_fam(fam: str, n: int, enc_b: int) -> None:
        if fam not in family_totals:
            family_totals[fam] = {"count": 0, "n": 0, "raw_bytes": 0, "enc_bytes": 0}
        family_totals[fam]["count"] += 1
        family_totals[fam]["n"] += n
        family_totals[fam]["raw_bytes"] += n * 2
        family_totals[fam]["enc_bytes"] += enc_b

    body_path = RESULTS_DIR / "qwen3.5-0.8B.p20.body.tmp"
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        luts = build_family_luts(sf)
        bf16_keys = [k for k in sf.keys() if str(sf.get_slice(k).get_dtype()) == "BF16"]
        done_keys = set()

        with open(body_path, "wb") as bf:

            def emit_p18_bytes(
                vname: str,
                u16: np.ndarray,
                parent_names: List[str],
                parent_f32: List[np.ndarray],
                lut_id: int,
                k_omp: int,
                transposed: bool,
                block_size: int = 64,
            ) -> Tuple[bytes, np.ndarray]:
                f_np = bf16_u16_to_float(u16)
                buf = io.BytesIO()
                write_tensor_record_header(buf, vname, u16.shape)
                buf.write(struct.pack("<BBB", 1, 1 if transposed else 0, 0))
                write_parent_refs(buf, parent_names)
                ep = np.concatenate(parent_f32, axis=0) if (len(parent_f32) > 0 and k_omp > 0) else None
                pm = 1 if (len(parent_f32) > 0 and k_omp > 0) else 0
                omp_idx, c0, cr = search_omp_gpu_p18(f_np, parent_f32, k_omp, block_size, device, pool_mode=pm, extra_pool_f32=ep)
                dec_v = write_cdf_matrix(
                    buf, u16, parent_f32, lut_id, luts[lut_id], block_size, omp_idx, c0, cr,
                    pool_mode=pm, extra_pool_f32=ep, use_het=True,
                )
                return buf.getvalue(), dec_v

            def emit_v20_node(
                vname: str,
                u16: np.ndarray,
                parent_names: List[str],
                parent_f32: List[np.ndarray],
                lut_id: int,
                k_omp_p18: int,
                transposed: bool,
                bank_list_u16: List[np.ndarray],
                col_chol_A: Optional[np.ndarray] = None,
                use_emb_even: bool = False,
                emb_even_u16: Optional[np.ndarray] = None,
                compare_p18: bool = False,
                use_whiten_irls: bool = True,
                pen_bits: float = 25.0,
                fit_even_bias: bool = False,
            ) -> Tuple[int, np.ndarray]:
                nonlocal n_records
                mats = ([emb_even_u16] if (use_emb_even and emb_even_u16 is not None) else []) + bank_list_u16
                ext_bank_u16 = np.vstack(mats) if len(mats) > 0 else None
                bs_uni = 32 if u16.shape[0] > 2048 else 16
                k_arr, w_par_raw, c_idx, c_pos, c_slots, c_coef = search_unified_irls_gpu(
                    u16, parent_f32, ext_bank_u16, block_size=bs_uni, K_max=10, pen_bits=pen_bits, use_whiten_irls=use_whiten_irls
                )
                buf20 = io.BytesIO()
                write_tensor_record_header(buf20, vname, u16.shape)
                bank_flags = (1 if transposed else 0) | (2 if (use_emb_even and emb_even_u16 is not None) else 0)
                buf20.write(struct.pack("<BB", 11, bank_flags))
                write_parent_refs(buf20, parent_names)
                dec20 = write_cdf_matrix_v20(
                    buf20, u16, parent_f32, ext_bank_u16, lut_id, luts[lut_id],
                    bs_uni, 10, k_arr, w_par_raw, c_idx, c_pos, c_slots, c_coef,
                    col_chol_A=col_chol_A, bc=16, use_het=True, fit_even_bias=fit_even_bias,
                )
                best_b, best_dec, chosen = buf20.getvalue(), dec20, "p20_v20"
                del ext_bank_u16, mats

                if compare_p18:
                    b18, dec18 = emit_p18_bytes(vname, u16, parent_names, parent_f32, lut_id, k_omp_p18, transposed, 64)
                    if len(b18) < len(best_b):
                        best_b, best_dec, chosen = b18, dec18, "p18_dag"

                bf.write(best_b)
                n_records += 1
                mode_counts[chosen] += 1
                return len(best_b), best_dec

            def emit_assemble(real_name: str, shape: Tuple[int, ...], sub_mode: int, part_names: List[str]) -> int:
                nonlocal n_records
                p0 = bf.tell()
                write_tensor_record_header(bf, real_name, shape)
                bf.write(struct.pack("<BB", 3, sub_mode))
                write_parent_refs(bf, part_names)
                n_records += 1
                return bf.tell() - p0

            # 1. embed_tokens
            eb, en, embed_even_u16 = encode_embed_omp_record_p20(bf, sf, ref_hashes, device)
            n_records += 1
            add_fam("lm_embed", en, eb)
            done_keys.add("model.language_model.embed_tokens.weight")
            print(f"  [ENCODED] embed_tokens: {eb*8/en:.5f} bpw ({eb:,} B), RSS={rss_mb():.0f}MB ({time.time()-t0:.1f}s)", flush=True)

            # 2. Layer-by-layer LM (0..23 + mtp) with W=6 sliding bank + 4 EMA ColChols (decay=0.35, intra-layer rebuild)
            lm_window: deque[List[np.ndarray]] = deque(maxlen=6)
            lm_covs = {k: np.zeros((1024, 1024), dtype=np.float64) for k in ("mlp_in", "mlp_out", "attn_in", "attn_out")}
            lm_cov_rows = {k: 0 for k in lm_covs}
            full_layers = {3, 7, 11, 15, 19, 23}

            for li, l in enumerate(list(range(24)) + ["mtp"]):
                cur_bank: List[np.ndarray] = []
                win_mats = [m for lst in lm_window for m in lst]
                use_emb = (l == "mtp") or (isinstance(l, int) and l >= 14)

                if li >= 1:
                    for ck in lm_covs:
                        lm_covs[ck] *= 0.35

                # 2A. MLP
                pref_m = f"model.language_model.layers.{l}.mlp" if l != "mtp" else "mtp.layers.0.mlp"
                plan_m = mlp_25_plan[l]
                t_map = {
                    "G": sf.get_tensor(f"{pref_m}.gate_proj.weight").view(torch.uint16).numpy().copy(),
                    "U": sf.get_tensor(f"{pref_m}.up_proj.weight").view(torch.uint16).numpy().copy(),
                    "D.T": sf.get_tensor(f"{pref_m}.down_proj.weight").view(torch.uint16).numpy().T.copy(),
                }
                name_map = {"G": f"{pref_m}.gate_proj.weight", "U": f"{pref_m}.up_proj.weight", "D.T": f"{pref_m}.down_proj.weight"}
                fam_map = {
                    "G": "lm_mlp_gate" if l != "mtp" else "mtp_mlp",
                    "U": "lm_mlp_up" if l != "mtp" else "mtp_mlp",
                    "D.T": "lm_mlp_down" if l != "mtp" else "mtp_mlp",
                }
                dec_f32: Dict[str, np.ndarray] = {}
                for node in plan_m["opt_order"]:
                    ni = plan_m["nodes"][node]
                    parents, k_omp = ni["parents"], int(ni["best_k"])
                    u_cur = t_map[node]
                    trans = (node == "D.T")
                    orig_u = u_cur.T.copy() if trans else u_cur
                    ref_hashes[name_map[node]] = {"shape": list(orig_u.shape), "sha256": sha256_u16(orig_u)}
                    lut_id = 1 if len(parents) > 0 else 0
                    cov_kind = classify_lm_cov_kind(name_map[node])
                    A_cur = get_lm_col_chol_A(lm_covs, lm_cov_rows, cov_kind)
                    is_ht = node in ("D.T", "G")
                    b_sz, dec_u = emit_v20_node(
                        name_map[node], u_cur, [name_map[p] for p in parents], [dec_f32[p] for p in parents],
                        lut_id, k_omp, trans, win_mats + cur_bank, col_chol_A=A_cur,
                        use_emb_even=use_emb, emb_even_u16=embed_even_u16, compare_p18=False,
                        use_whiten_irls=is_ht, pen_bits=23.0 if is_ht else 18.5,
                    )
                    dec_f = bf16_u16_to_float(dec_u)
                    dec_f32[node] = dec_f
                    cur_bank.append(dec_u)
                    update_running_cov(lm_covs[cov_kind], dec_f, normalize_rows=True)
                    lm_cov_rows[cov_kind] += dec_u.shape[0]
                    add_fam(fam_map[node], orig_u.size, b_sz)
                    done_keys.add(name_map[node])
                del t_map, dec_f32

                # 2B. Attention
                if l not in full_layers and l != "mtp":
                    pref_a = f"model.language_model.layers.{l}.linear_attn"
                    plan_a = p18b[l]
                    uqkv = sf.get_tensor(f"{pref_a}.in_proj_qkv.weight").view(torch.uint16).numpy().copy()
                    uz = sf.get_tensor(f"{pref_a}.in_proj_z.weight").view(torch.uint16).numpy().copy()
                    uo = sf.get_tensor(f"{pref_a}.out_proj.weight").view(torch.uint16).numpy().copy()
                    ref_hashes[f"{pref_a}.in_proj_qkv.weight"] = {"shape": list(uqkv.shape), "sha256": sha256_u16(uqkv)}
                    a_map = {"Q": uqkv[:2048], "K": uqkv[2048:4096], "V": uqkv[4096:6144], "Z": uz, "O.T": uo.T.copy()}
                    vname_map = {
                        "Q": f"{pref_a}.in_proj_qkv.weight#Q",
                        "K": f"{pref_a}.in_proj_qkv.weight#K",
                        "V": f"{pref_a}.in_proj_qkv.weight#V",
                        "Z": f"{pref_a}.in_proj_z.weight",
                        "O.T": f"{pref_a}.out_proj.weight",
                    }
                    dec_a: Dict[str, np.ndarray] = {}
                    qkv_bytes = 0
                    for node in plan_a["opt_order"]:
                        ni = plan_a["nodes"][node]
                        parents, k_omp = ni["parents"], int(ni["best_k"])
                        trans = (node == "O.T")
                        lut_id = 2 if len(parents) > 0 else 0
                        cov_kind = classify_lm_cov_kind(vname_map[node])
                        A_cur = get_lm_col_chol_A(lm_covs, lm_cov_rows, cov_kind)
                        is_ht = (node == "O.T")
                        use_emb_qkv = (l == 0 and node in ("Q", "K", "V")) or (use_emb and node == "O.T")
                        b_sz, dec_u = emit_v20_node(
                            vname_map[node], a_map[node], [vname_map[p] for p in parents], [dec_a[p] for p in parents],
                            lut_id, k_omp, trans, win_mats + cur_bank, col_chol_A=A_cur,
                            use_emb_even=use_emb_qkv, emb_even_u16=embed_even_u16, compare_p18=False,
                            use_whiten_irls=is_ht, pen_bits=23.0 if is_ht else 18.5,
                        )
                        dec_f = bf16_u16_to_float(dec_u)
                        dec_a[node] = dec_f
                        cur_bank.append(dec_u)
                        update_running_cov(lm_covs[cov_kind], dec_f, normalize_rows=True)
                        lm_cov_rows[cov_kind] += dec_u.shape[0]
                        if node in ("Q", "K", "V"):
                            qkv_bytes += b_sz
                        elif node == "Z":
                            ref_hashes[vname_map["Z"]] = {"shape": list(uz.shape), "sha256": sha256_u16(uz)}
                            add_fam("lm_linattn_in_proj_z", uz.size, b_sz)
                        else:
                            ref_hashes[vname_map["O.T"]] = {"shape": list(uo.shape), "sha256": sha256_u16(uo)}
                            add_fam("lm_linattn_out_proj", uo.size, b_sz)
                    b_asm = emit_assemble(f"{pref_a}.in_proj_qkv.weight", uqkv.shape, 0, [vname_map["Q"], vname_map["K"], vname_map["V"]])
                    add_fam("lm_linattn_in_proj_qkv", uqkv.size, qkv_bytes + b_asm)
                    done_keys.update([f"{pref_a}.in_proj_qkv.weight", f"{pref_a}.in_proj_z.weight", f"{pref_a}.out_proj.weight"])
                    del uqkv, uz, uo, a_map, dec_a
                else:
                    pref_a = f"model.language_model.layers.{l}.self_attn" if l != "mtp" else "mtp.layers.0.self_attn"
                    fam_p = "lm_fullattn_" if l != "mtp" else "mtp_attn"
                    plan_f = fullattn_plan[l]
                    uk = sf.get_tensor(f"{pref_a}.k_proj.weight").view(torch.uint16).numpy().copy()
                    uv = sf.get_tensor(f"{pref_a}.v_proj.weight").view(torch.uint16).numpy().copy()
                    uq = sf.get_tensor(f"{pref_a}.q_proj.weight").view(torch.uint16).numpy().copy()
                    uo = sf.get_tensor(f"{pref_a}.o_proj.weight").view(torch.uint16).numpy().copy()

                    k_K = int(max(plan_f["K"], key=lambda k: -plan_f["K"][k]))
                    k_V = int(max(plan_f["V"], key=lambda k: -plan_f["V"][k]))
                    A_k = get_lm_col_chol_A(lm_covs, lm_cov_rows, "attn_in")
                    bk, dec_k = emit_v20_node(f"{pref_a}.k_proj.weight", uk, [], [], 0, k_K, False, win_mats + cur_bank, col_chol_A=A_k, use_whiten_irls=False, pen_bits=18.5)
                    cur_bank.append(dec_k)
                    update_running_cov(lm_covs["attn_in"], bf16_u16_to_float(dec_k), normalize_rows=True)
                    lm_cov_rows["attn_in"] += dec_k.shape[0]
                    A_v = get_lm_col_chol_A(lm_covs, lm_cov_rows, "attn_in")
                    bv, dec_v = emit_v20_node(f"{pref_a}.v_proj.weight", uv, [], [], 0, k_V, False, win_mats + cur_bank, col_chol_A=A_v, use_whiten_irls=False, pen_bits=18.5)
                    cur_bank.append(dec_v)
                    update_running_cov(lm_covs["attn_in"], bf16_u16_to_float(dec_v), normalize_rows=True)
                    lm_cov_rows["attn_in"] += dec_v.shape[0]
                    ref_hashes[f"{pref_a}.k_proj.weight"] = {"shape": list(uk.shape), "sha256": sha256_u16(uk)}
                    ref_hashes[f"{pref_a}.v_proj.weight"] = {"shape": list(uv.shape), "sha256": sha256_u16(uv)}
                    add_fam(fam_p + "k_proj" if l != "mtp" else fam_p, uk.size, bk)
                    add_fam(fam_p + "v_proj" if l != "mtp" else fam_p, uv.size, bv)

                    K_rep = np.repeat(bf16_u16_to_float(dec_k).reshape(2, 256, 1024), 4, axis=0).reshape(2048, 1024)
                    V_rep = np.repeat(bf16_u16_to_float(dec_v).reshape(2, 256, 1024), 4, axis=0).reshape(2048, 1024)
                    uq_h = uq.reshape(8, 2, 256, 1024)
                    uQh, uQg = np.ascontiguousarray(uq_h[:, 0].reshape(2048, 1024)), np.ascontiguousarray(uq_h[:, 1].reshape(2048, 1024))
                    k_Qh = int(max(plan_f["Qh"], key=lambda k: -plan_f["Qh"][k]))
                    k_Qg = int(max(plan_f["Qg"], key=lambda k: -plan_f["Qg"][k]))
                    k_O = int(max(plan_f["O"], key=lambda k: -plan_f["O"][k]))

                    A_qh = get_lm_col_chol_A(lm_covs, lm_cov_rows, "attn_in")
                    bqh, dec_qh = emit_v20_node(f"{pref_a}.q_proj.weight#Qh", uQh, [f"{pref_a}.k_proj.weight#GQA"], [K_rep], 2, k_Qh, False, win_mats + cur_bank, col_chol_A=A_qh, use_whiten_irls=False, pen_bits=18.5)
                    cur_bank.append(dec_qh)
                    fQh = bf16_u16_to_float(dec_qh)
                    update_running_cov(lm_covs["attn_in"], fQh, normalize_rows=True)
                    lm_cov_rows["attn_in"] += dec_qh.shape[0]
                    A_qg = get_lm_col_chol_A(lm_covs, lm_cov_rows, "attn_in")
                    bqg, dec_qg = emit_v20_node(f"{pref_a}.q_proj.weight#Qg", uQg, [f"{pref_a}.q_proj.weight#Qh", f"{pref_a}.k_proj.weight#GQA"], [fQh, K_rep], 2, k_Qg, False, win_mats + cur_bank, col_chol_A=A_qg, use_whiten_irls=False, pen_bits=18.5)
                    cur_bank.append(dec_qg)
                    fQg = bf16_u16_to_float(dec_qg)
                    update_running_cov(lm_covs["attn_in"], fQg, normalize_rows=True)
                    lm_cov_rows["attn_in"] += dec_qg.shape[0]
                    ref_hashes[f"{pref_a}.q_proj.weight"] = {"shape": list(uq.shape), "sha256": sha256_u16(uq)}
                    b_asm_q = emit_assemble(f"{pref_a}.q_proj.weight", uq.shape, 1, [f"{pref_a}.q_proj.weight#Qh", f"{pref_a}.q_proj.weight#Qg"])
                    add_fam(fam_p + "q_proj" if l != "mtp" else fam_p, uq.size, bqh + bqg + b_asm_q)

                    A_o = get_lm_col_chol_A(lm_covs, lm_cov_rows, "attn_out")
                    bo, dec_o = emit_v20_node(
                        f"{pref_a}.o_proj.weight", uo.T.copy(),
                        [f"{pref_a}.v_proj.weight#GQA", f"{pref_a}.q_proj.weight#Qh", f"{pref_a}.q_proj.weight#Qg"],
                        [V_rep, fQh, fQg], 2, k_O, True, win_mats + cur_bank, col_chol_A=A_o,
                        use_emb_even=use_emb, emb_even_u16=embed_even_u16, use_whiten_irls=True, pen_bits=23.0,
                    )
                    cur_bank.append(dec_o)
                    update_running_cov(lm_covs["attn_out"], bf16_u16_to_float(dec_o), normalize_rows=True)
                    lm_cov_rows["attn_out"] += dec_o.shape[0]
                    ref_hashes[f"{pref_a}.o_proj.weight"] = {"shape": list(uo.shape), "sha256": sha256_u16(uo)}
                    add_fam(fam_p + "o_proj" if l != "mtp" else fam_p, uo.size, bo)
                    done_keys.update([f"{pref_a}.k_proj.weight", f"{pref_a}.v_proj.weight", f"{pref_a}.q_proj.weight", f"{pref_a}.o_proj.weight"])
                    del uk, uv, uq, uo, dec_k, dec_v, K_rep, V_rep, dec_qh, dec_qg, fQh, fQg

                lm_window.append(cur_bank)
                if l in (5, 11, 17, 23, "mtp"):
                    print(f"  [ENCODED] LM layer {l}, modes={mode_counts}, RSS={rss_mb():.0f}MB ({time.time()-t0:.1f}s)", flush=True)

            del embed_even_u16, lm_window, lm_covs, lm_cov_rows
            cleanup()

            # 3. 12 ViT blocks with W=6 sliding bank + EMA ColChol (decay=0.40) + lut4 for ViT0
            vit_window: deque[List[np.ndarray]] = deque(maxlen=6)
            vit_covs = {"in": np.zeros((768, 768), dtype=np.float64), "out": np.zeros((768, 768), dtype=np.float64)}
            vit_cov_rows = {"in": 0, "out": 0}
            for b in range(12):
                if b >= 1:
                    vit_covs["in"] *= 0.40
                    vit_covs["out"] *= 0.40
                cur_vbank: List[np.ndarray] = []
                vwin_mats = [m for lst in vit_window for m in lst]
                pref = f"model.visual.blocks.{b}"
                pa = vit_attn_plan[b]
                uqkv = sf.get_tensor(f"{pref}.attn.qkv.weight").view(torch.uint16).numpy().copy()
                up = sf.get_tensor(f"{pref}.attn.proj.weight").view(torch.uint16).numpy().copy()
                ref_hashes[f"{pref}.attn.qkv.weight"] = {"shape": list(uqkv.shape), "sha256": sha256_u16(uqkv)}
                amap = {"Q": uqkv[:768], "K": uqkv[768:1536], "V": uqkv[1536:], "P.T": up.T.copy()}
                aname = {"Q": f"{pref}.attn.qkv.weight#Q", "K": f"{pref}.attn.qkv.weight#K", "V": f"{pref}.attn.qkv.weight#V", "P.T": f"{pref}.attn.proj.weight"}
                dec_f32 = {}
                qkv_b = 0
                for node in pa["opt_order"]:
                    ni = pa["nodes"][node]
                    parents, k_omp = ni["parents"], int(ni["best_k"])
                    trans = (node == "P.T")
                    lut_id = 4 if b == 0 else (3 if len(parents) > 0 else 0)
                    vkind = classify_vit_cov_kind(aname[node])
                    A_vit = get_vit_col_chol_A(vit_covs, vit_cov_rows, vkind)
                    b_sz, dec_u = emit_v20_node(
                        aname[node], amap[node], [aname[p] for p in parents], [dec_f32[p] for p in parents],
                        lut_id, k_omp, trans, vwin_mats + cur_vbank, col_chol_A=A_vit, compare_p18=True,
                        use_whiten_irls=False, pen_bits=18.5, fit_even_bias=True,
                    )
                    dec_f = bf16_u16_to_float(dec_u)
                    dec_f32[node] = dec_f
                    cur_vbank.append(dec_u)
                    update_running_cov(vit_covs[vkind], dec_f, normalize_rows=True)
                    vit_cov_rows[vkind] += dec_u.shape[0]
                    if node in ("Q", "K", "V"):
                        qkv_b += b_sz
                    else:
                        ref_hashes[aname["P.T"]] = {"shape": list(up.shape), "sha256": sha256_u16(up)}
                        add_fam("vis_attn_proj", up.size, b_sz)
                b_asm = emit_assemble(f"{pref}.attn.qkv.weight", uqkv.shape, 0, [aname["Q"], aname["K"], aname["V"]])
                add_fam("vis_attn_qkv", uqkv.size, qkv_b + b_asm)

                pm = vit_mlp_plan[b]
                u1 = sf.get_tensor(f"{pref}.mlp.linear_fc1.weight").view(torch.uint16).numpy().copy()
                u2 = sf.get_tensor(f"{pref}.mlp.linear_fc2.weight").view(torch.uint16).numpy().copy()
                mmap = {"fc1": u1, "fc2.T": u2.T.copy()}
                mname = {"fc1": f"{pref}.mlp.linear_fc1.weight", "fc2.T": f"{pref}.mlp.linear_fc2.weight"}
                dec_m = {}
                for node in pm["opt_order"]:
                    ni = pm["nodes"][node]
                    parents, k_omp = ni["parents"], int(ni["best_k"])
                    trans = (node == "fc2.T")
                    lut_id = 4 if b == 0 else (3 if len(parents) > 0 else 0)
                    vkind = classify_vit_cov_kind(mname[node])
                    A_vit = get_vit_col_chol_A(vit_covs, vit_cov_rows, vkind)
                    b_sz, dec_u = emit_v20_node(
                        mname[node], mmap[node], [mname[p] for p in parents], [dec_m[p] for p in parents],
                        lut_id, k_omp, trans, vwin_mats + cur_vbank, col_chol_A=A_vit, compare_p18=True,
                        use_whiten_irls=False, pen_bits=18.5, fit_even_bias=True,
                    )
                    dec_f = bf16_u16_to_float(dec_u)
                    dec_m[node] = dec_f
                    cur_vbank.append(dec_u)
                    update_running_cov(vit_covs[vkind], dec_f, normalize_rows=True)
                    vit_cov_rows[vkind] += dec_u.shape[0]
                    orig_u = u2 if trans else u1
                    ref_hashes[mname[node]] = {"shape": list(orig_u.shape), "sha256": sha256_u16(orig_u)}
                    add_fam("vis_mlp_fc2" if trans else "vis_mlp_fc1", orig_u.size, b_sz)
                done_keys.update([f"{pref}.attn.qkv.weight", f"{pref}.attn.proj.weight", f"{pref}.mlp.linear_fc1.weight", f"{pref}.mlp.linear_fc2.weight"])
                vit_window.append(cur_vbank)
                del uqkv, up, amap, dec_f32, u1, u2, mmap, dec_m
            del vit_window, vit_covs, vit_cov_rows
            cleanup()
            print(f"  [ENCODED] 12 ViT blocks done, modes={mode_counts}, RSS={rss_mb():.0f}MB ({time.time()-t0:.1f}s)", flush=True)

            # 4. vis_merger.linear_fc1 & linear_fc2
            um1 = sf.get_tensor("model.visual.merger.linear_fc1.weight").view(torch.uint16).numpy().copy()
            ref_hashes["model.visual.merger.linear_fc1.weight"] = {"shape": list(um1.shape), "sha256": sha256_u16(um1)}
            um1_p = um1.reshape(3072, 4, 768).transpose(1, 2, 0).copy()
            p_dec = {}
            m1_bytes = 0
            for node in merger_fc1_plan["opt_order"]:
                ni = merger_fc1_plan["nodes"][node]
                parents, k_omp = ni["parents"], int(ni["best_k"])
                idx_p = int(node[1])
                b_sz, dec_u = emit_v20_node(
                    f"model.visual.merger.linear_fc1.weight#{node}", um1_p[idx_p],
                    [f"model.visual.merger.linear_fc1.weight#{p}" for p in parents], [p_dec[p] for p in parents],
                    3 if len(parents) > 0 else 0, k_omp, False, [], col_chol_A=None, compare_p18=True,
                    use_whiten_irls=False, pen_bits=18.5, fit_even_bias=True,
                )
                p_dec[node] = bf16_u16_to_float(dec_u)
                m1_bytes += b_sz
            b_asm_m1 = emit_assemble("model.visual.merger.linear_fc1.weight", um1.shape, 2, [f"model.visual.merger.linear_fc1.weight#P{i}" for i in range(4)])
            add_fam("vis_merger", um1.size, m1_bytes + b_asm_m1)
            done_keys.add("model.visual.merger.linear_fc1.weight")
            del um1, um1_p, p_dec

            um2 = sf.get_tensor("model.visual.merger.linear_fc2.weight").view(torch.uint16).numpy().copy()
            r_best = min(merger_fc2_plan["row_bytes_by_k"].items(), key=lambda kv: kv[1])
            c_best = min(merger_fc2_plan["colT_bytes_by_k"].items(), key=lambda kv: kv[1])
            use_t = c_best[1] < r_best[1]
            k_m2 = int(c_best[0] if use_t else r_best[0])
            bm2, _ = emit_v20_node(
                "model.visual.merger.linear_fc2.weight", um2.T.copy() if use_t else um2, [], [], 0, k_m2, use_t, [],
                col_chol_A=None, compare_p18=True, use_whiten_irls=False, pen_bits=18.5, fit_even_bias=True,
            )
            ref_hashes["model.visual.merger.linear_fc2.weight"] = {"shape": list(um2.shape), "sha256": sha256_u16(um2)}
            add_fam("vis_merger", um2.size, bm2)
            done_keys.add("model.visual.merger.linear_fc2.weight")
            del um2

            # 5. vis_pos_embed (rec_type = 5)
            upos = sf.get_tensor("model.visual.pos_embed.weight").view(torch.uint16).numpy().copy()
            p0 = bf.tell()
            write_tensor_record_header(bf, "model.visual.pos_embed.weight", upos.shape)
            bf.write(struct.pack("<B", 5))
            upos3 = upos.reshape(48, 48, 768)
            write_joint_u16_rans(bf, upos3[:, 0, :])
            write_joint_u16_rans(bf, upos3[0, 1:, :])
            fpos = bf16_u16_to_float(upos3).astype(np.float64)
            mu_all = (0.8141 * fpos[1:, :-1, :] + 0.7770 * fpos[:-1, 1:, :] - 0.5934 * fpos[:-1, :-1, :]).astype(np.float32)
            res_pos = fpos[1:, 1:, :] - mu_all
            sig_pos = float(np.float32(np.abs(res_pos).mean() * math.sqrt(math.pi / 2.0)))
            lut_pos = build_emp_lut_f32(res_pos.ravel()[::4] / sig_pos)
            lut_pos64 = lut_pos.astype(np.float32).astype(np.float64)
            bf.write(struct.pack("<f", sig_pos))
            bf.write(lut_pos.astype(np.float32).tobytes())
            dec_pos = np.zeros_like(fpos, dtype=np.float32)
            dec_pos[:, 0, :] = bf16_u16_to_float(upos3[:, 0, :])
            dec_pos[0, 1:, :] = bf16_u16_to_float(upos3[0, 1:, :])
            for d in range(2, 95):
                coords = [(r, d - r) for r in range(1, 48) if 1 <= d - r < 48]
                if not coords:
                    continue
                rs = np.array([c[0] for c in coords])
                cs = np.array([c[1] for c in coords])
                mu_d = (0.8141 * dec_pos[rs, cs - 1, :] + 0.7770 * dec_pos[rs - 1, cs, :] - 0.5934 * dec_pos[rs - 1, cs - 1, :]).astype(np.float32)
                cb_d = cdf_encode_bytes(upos3[rs, cs, :], mu_d, np.full_like(mu_d, sig_pos), lut_pos64)
                bf.write(struct.pack("<I", len(cb_d)) + cb_d)
                dec_u_d = cdf_decode_u16(cb_d, (len(coords), 768), mu_d, np.full_like(mu_d, sig_pos), lut_pos64)
                dec_pos[rs, cs, :] = bf16_u16_to_float(dec_u_d)
            ref_hashes["model.visual.pos_embed.weight"] = {"shape": list(upos.shape), "sha256": sha256_u16(upos)}
            n_records += 1
            add_fam("vis_pos_embed", upos.size, bf.tell() - p0)
            done_keys.add("model.visual.pos_embed.weight")
            del upos, upos3, fpos, mu_all, res_pos, dec_pos

            # 6. vis_patch_embed (rec_type = 6)
            up = sf.get_tensor("model.visual.patch_embed.proj.weight").view(torch.uint16).numpy().copy()
            p0 = bf.tell()
            write_tensor_record_header(bf, "model.visual.patch_embed.proj.weight", up.shape)
            bf.write(struct.pack("<B", 6))
            write_joint_u16_rans(bf, up[:, :, 0, :, :])
            ft0 = bf16_u16_to_float(up[:, :, 0, :, :])
            ft1 = bf16_u16_to_float(up[:, :, 1, :, :])
            alpha_t = float(np.float16((ft0 * ft1).sum() / ((ft0 * ft0).sum() + 1e-12)))
            mu_t1 = (alpha_t * ft0).astype(np.float32)
            res_t1 = ft1 - mu_t1
            sig_t1 = float(np.float32(np.abs(res_t1).mean() * math.sqrt(math.pi / 2.0)))
            lut_t1 = build_emp_lut_f32(res_t1.ravel() / sig_t1)
            bf.write(np.float16(alpha_t).tobytes() + struct.pack("<f", sig_t1))
            bf.write(lut_t1.astype(np.float32).tobytes())
            cb_t1 = cdf_encode_bytes(up[:, :, 1, :, :], mu_t1, np.full_like(mu_t1, sig_t1), lut_t1.astype(np.float32).astype(np.float64))
            bf.write(struct.pack("<I", len(cb_t1)) + cb_t1)
            ref_hashes["model.visual.patch_embed.proj.weight"] = {"shape": list(up.shape), "sha256": sha256_u16(up)}
            n_records += 1
            add_fam("vis_patch_embed", up.size, bf.tell() - p0)
            done_keys.add("model.visual.patch_embed.proj.weight")
            del up, ft0, ft1, mu_t1, res_t1

            # 7. Remaining BF16 tensors: LN (0/7 on-place), large 2D (v20/p18), small group (10)
            prev_ln: Dict[str, Tuple[str, np.ndarray]] = {}
            small_group_items: List[Tuple[str, np.ndarray]] = []
            small_group_fams: List[Tuple[str, int]] = []

            for k in bf16_keys:
                if k in done_keys:
                    continue
                fam = classify_tensor(k)
                u = sf.get_tensor(k).view(torch.uint16).numpy().copy()
                ref_hashes[k] = {"shape": list(u.shape), "sha256": sha256_u16(u)}

                ln_type = "lm_in_ln" if "input_layernorm.weight" in k else ("lm_post_ln" if "post_attention_layernorm.weight" in k else None)
                if ln_type is not None and ln_type in prev_ln and prev_ln[ln_type][1].shape == u.shape:
                    pname, pu = prev_ln[ln_type]
                    res_ulp = bf16_ulp_residual(u, pu)
                    zz = zigzag_encode(res_ulp.ravel())
                    if zz.max() < 256:
                        p0 = bf.tell()
                        write_tensor_record_header(bf, k, u.shape)
                        bf.write(struct.pack("<B", 7))
                        write_parent_refs(bf, [pname])
                        bf.write(encode_rans_u8_bytes(zz.astype(np.uint8)))
                        n_records += 1
                        add_fam(fam, u.size, bf.tell() - p0)
                        prev_ln[ln_type] = (k, u)
                        continue

                if u.ndim == 2 and u.size >= 131_072:
                    b_sz, _ = emit_v20_node(k, u, [], [], 0, 0, False, [], col_chol_A=None, compare_p18=True)
                    add_fam(fam, u.size, b_sz)
                elif ln_type is not None:
                    p0 = bf.tell()
                    write_tensor_record_header(bf, k, u.shape)
                    bf.write(struct.pack("<B", 0))
                    write_joint_u16_rans(bf, u)
                    n_records += 1
                    add_fam(fam, u.size, bf.tell() - p0)
                else:
                    small_group_items.append((k, u))
                    small_group_fams.append((fam, u.size))

                if ln_type is not None:
                    prev_ln[ln_type] = (k, u)

            if small_group_items:
                p0 = bf.tell()
                write_tensor_record_header(bf, "__small_group__", (0,))
                bf.write(struct.pack("<B", 10))
                write_small_group(bf, small_group_items)
                n_records += 1
                grp_bytes = bf.tell() - p0
                tot_small_w = sum(sz for _, sz in small_group_fams)
                for fam, sz in small_group_fams:
                    add_fam(fam, sz, round(grp_bytes * sz / tot_small_w))

    with open(ARCHIVE_PATH, "wb") as out_f:
        out_f.write(b"AM20")
        out_f.write(struct.pack("<HB", n_records, len(luts)))
        for ly in luts:
            out_f.write(ly.astype(np.float32).tobytes())
        with open(body_path, "rb") as bf:
            while True:
                chunk = bf.read(1 << 20)
                if not chunk:
                    break
                out_f.write(chunk)
    os.remove(body_path)

    with open(REF_SHA_PATH, "w", encoding="utf-8") as fp:
        json.dump(ref_hashes, fp, indent=2)

    arch_bytes = os.path.getsize(ARCHIVE_PATH)
    tot_w = sum(v["n"] for v in family_totals.values())
    bpw = arch_bytes * 8.0 / tot_w
    sav = (1.0 - arch_bytes / (tot_w * 2)) * 100.0
    print(f"\nArchive written: {ARCHIVE_PATH} ({arch_bytes:,} B, {bpw:.5f} bpw, {sav:.3f}% savings, {n_records} records, {len(ref_hashes)} tensors) in {time.time()-t0:.1f}s")
    print(f"Node mode counts: {mode_counts}")

    fam_out = {}
    for fam, v in sorted(family_totals.items(), key=lambda kv: -kv[1]["n"]):
        fam_out[fam] = {
            "count": v["count"],
            "n_weights": v["n"],
            "raw_bytes": v["raw_bytes"],
            "enc_bytes": v["enc_bytes"],
            "bpw": round(v["enc_bytes"] * 8.0 / v["n"], 5),
            "savings_pct": round((1.0 - v["enc_bytes"] / v["raw_bytes"]) * 100.0, 3),
        }
    with open(RESULTS_DIR / "phase20_archive_stats_enc.json", "w", encoding="utf-8") as fp:
        json.dump(
            {
                "archive_bytes": arch_bytes,
                "bpw": round(bpw, 5),
                "savings_pct": round(sav, 3),
                "mode_counts": mode_counts,
                "family_breakdown": fam_out,
            },
            fp,
            indent=2,
        )


if __name__ == "__main__":
    main()
