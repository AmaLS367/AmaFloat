#!/usr/bin/env python3
"""
Phase 19 Standalone Archive Encoder (AM19) ->
  results/qwen3.5-0.8B.p19.bin + results/ref_sha256_452_p19.json

Combines:
  - embed_tokens: 266 row-dedup + B_emb=2048, k=6 + write_omp_indices_v2 (delta_class_sfx)
  - Layer-by-layer LM (0..23, mtp) & ViT (0..11) with sliding W=2 decoded uint16 bank
    + within-layer bank + embed_even (for L17..23, MTP): per-tensor min(P18 DAG+het, P19 adapt_bank B=16 K=6)
  - Small tensors (<= 200,000 weights, non-ULP-delta) grouped via write_small_group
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
from p19_codec_core import (
    read_omp_indices_v2,
    write_cdf_matrix_unified,
    write_omp_indices_v2,
    write_small_group,
)

ARCHIVE_PATH = RESULTS_DIR / "qwen3.5-0.8B.p19.bin"
REF_SHA_PATH = RESULTS_DIR / "ref_sha256_452_p19.json"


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


def search_omp_gpu(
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
            mu_v = torch.einsum("ncs,ns->nc", X_all, w)
            res_cur[valid] = tgt_t[valid] - mu_v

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


def search_unified_omp_gpu(
    target_u16: np.ndarray,
    parent_f32s: List[np.ndarray],
    ext_bank_u16: Optional[np.ndarray],
    block_size: int = 32,
    K_max: int = 8,
    pen_bits: float = 20.0,
):
    """
    Low-RAM GPU joint OLS-OMP search combining DAG parents + ext_bank_u16 + causal intra blocks.
    Does NOT materialize float16 copy of ext_bank_u16; builds xn_gpu in 8192-row chunks and
    fetches only chosen atoms from uint16 pool.
    Returns (k_arr, w_par_raw, cat_idx, cat_pos, cat_slots, cat_coef).
    """
    N, D = target_u16.shape
    S = len(parent_f32s)
    M = 0 if ext_bank_u16 is None else ext_bank_u16.shape[0]
    pool_u16 = np.vstack([ext_bank_u16, target_u16]) if ext_bank_u16 is not None else target_u16
    pool_total = M + N
    device = "cuda"

    xn_gpu = torch.empty((pool_total, D), dtype=torch.float16, device=device)
    for c0 in range(0, pool_total, 8192):
        c1 = min(c0 + 8192, pool_total)
        xc = torch.from_numpy(bf16_u16_to_float(pool_u16[c0:c1])).to(device=device, dtype=torch.float32)
        xn_gpu[c0:c1] = (xc / torch.clamp(torch.linalg.norm(xc, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        del xc

    tgt_t = torch.from_numpy(bf16_u16_to_float(target_u16)).to(device)
    Xc = torch.stack([torch.from_numpy(s).to(device) for s in parent_f32s], dim=-1) if S > 0 else None

    if S > 0:
        XtX0 = torch.einsum("rci,rcj->rij", Xc, Xc) + 1e-4 * torch.eye(S, device=device)[None]
        Xty0 = torch.einsum("rci,rc->ri", Xc, tgt_t)
        w0 = torch.linalg.solve(XtX0, Xty0.unsqueeze(-1)).squeeze(-1)
        res_cur = tgt_t - torch.einsum("rcs,rs->rc", Xc, w0)
        w_hist = [np.clip(np.nan_to_num(w0.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)]
    else:
        res_cur = tgt_t.clone()
        w_hist = [np.zeros((N, 0), dtype=np.float32)]

    e_hist = [(res_cur * res_cur).sum(dim=1).cpu().numpy()]
    chosen: List[torch.Tensor] = []
    blk_start_t = torch.from_numpy(M + (np.arange(N) // block_size) * block_size).to(device)

    for k in range(1, K_max + 1):
        rn = (res_cur / torch.clamp(torch.linalg.norm(res_cur, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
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

        parts = [Xc] if S > 0 else []
        for idx_t in chosen:
            atoms = torch.from_numpy(bf16_u16_to_float(pool_u16[idx_t.cpu().numpy()])).to(device)
            parts.append(atoms.unsqueeze(-1))
        X_all = torch.cat(parts, dim=-1)
        Ktot = S + k
        XtX = torch.einsum("nci,ncj->nij", X_all, X_all) + 1e-4 * torch.eye(Ktot, device=device)[None]
        Xty = torch.einsum("nci,nc->ni", X_all, tgt_t)
        w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        res_cur = tgt_t - torch.einsum("ncs,ns->nc", X_all, w)
        if M == 0:
            res_cur[:block_size] = tgt_t[:block_size] if S == 0 else (
                tgt_t[:block_size] - torch.einsum("rcs,rs->rc", Xc[:block_size], w0[:block_size])
            )
        e_hist.append((res_cur * res_cur).sum(dim=1).cpu().numpy())
        w_hist.append(np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0))

    idx_all = np.stack([c.cpu().numpy() for c in chosen], axis=1).astype(np.int32)
    del xn_gpu, tgt_t, Xc, res_cur, pool_u16
    torch.cuda.empty_cache()

    scores = np.stack([0.5 * D * np.log2(np.maximum(e_hist[k], 1e-12)) + k * pen_bits for k in range(K_max + 1)], axis=1)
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

    return [lut0, lut1, lut2, lut3]


def encode_embed_omp_record_p19(
    f: io.BufferedWriter,
    sf: Any,
    ref_hashes: Dict[str, Any],
    device: str,
) -> Tuple[int, int, np.ndarray]:
    """Encode embed_tokens with 266 row-dedup + B_emb=2048, k=6 + write_omp_indices_v2 (delta_class_sfx)."""
    key = "model.language_model.embed_tokens.weight"
    sl = sf.get_slice(key)
    n_rows, n_cols = sl.get_shape()
    n = n_rows * n_cols
    B_emb = 1024
    K_max = 10
    pen_bits = 20.0

    row_hashes: Dict[bytes, int] = {}
    is_dup = np.zeros(n_rows, dtype=bool)
    dup_src = np.zeros(n_rows, dtype=np.int32)
    sha_orig = hashlib.sha256()

    x_pool = torch.empty((n_rows, n_cols), dtype=torch.float16, device="cpu")
    for b0 in range(0, n_rows, 16384):
        b1 = min(b0 + 16384, n_rows)
        t_b = sl[b0:b1, :]
        u_b = t_b.view(torch.uint16).numpy()
        sha_orig.update(u_b.tobytes())
        x_pool[b0:b1] = t_b.to(torch.float16)
        for i in range(b1 - b0):
            rb = u_b[i].tobytes()
            gi = b0 + i
            if rb in row_hashes:
                is_dup[gi] = True
                dup_src[gi] = row_hashes[rb]
            else:
                row_hashes[rb] = gi

    ref_hashes[key] = {"shape": [n_rows, n_cols], "sha256": sha_orig.hexdigest()}

    xn_pool = torch.empty((n_rows, n_cols), dtype=torch.float16, device=device)
    for b0 in range(0, n_rows, 16384):
        b1 = min(b0 + 16384, n_rows)
        xb = x_pool[b0:b1].to(device=device, dtype=torch.float32)
        xn_pool[b0:b1] = (xb / torch.clamp(torch.linalg.norm(xb, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        del xb

    blk_meta: List[Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[np.ndarray]]]] = []
    col_l1_sum = np.zeros(n_cols, dtype=np.float64)
    uniq_count = int((~is_dup).sum())

    for bi, b0 in enumerate(range(0, n_rows, B_emb)):
        b1 = min(b0 + B_emb, n_rows)
        m_u = ~is_dup[b0:b1]
        if bi == 0:
            col_l1_sum += np.abs(x_pool[b0:b1][m_u].float().numpy()).sum(axis=0)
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

        # Accumulate col_l1_sum from best_k residuals
        res_best = Q_x.cpu().numpy().copy()
        w_sel: List[np.ndarray] = []
        idx_sel: List[np.ndarray] = []
        for r in range(b1 - b0):
            kr = int(best_k[r])
            if kr > 0:
                idxs = idx_np[r, :kr]
                ws = w_hist[kr][r]
                res_best[r] -= (ws[:, None] * x_pool[idxs].float().numpy()).sum(axis=0)
                idx_sel.append(idxs)
                w_sel.append(ws)
            else:
                idx_sel.append(np.zeros(0, dtype=np.int32))
                w_sel.append(np.zeros(0, dtype=np.float32))
        if np.any(m_u):
            col_l1_sum += np.abs(res_best[m_u]).sum(axis=0)
        blk_meta.append((best_k, idx_sel, w_sel))
        del Q_x, res_cur, X, XtX, Xty, w, res_best

    del xn_pool
    cleanup()

    start_pos = f.tell()
    write_tensor_record_header(f, key, (n_rows, n_cols))
    # rec_type = 4 (embed P19 with write_omp_indices_v2)
    f.write(struct.pack("<BHB", 4, B_emb, K_max))

    dup_bits = np.packbits(is_dup.astype(np.uint8)).tobytes()
    n_dups = int(is_dup.sum())
    f.write(struct.pack("<I", n_dups))
    f.write(dup_bits)
    if n_dups > 0:
        f.write(pack_bits(dup_src[is_dup], 18))

    col_sig_raw = (col_l1_sum / uniq_count) * math.sqrt(math.pi / 2.0)
    b_cs = io.BytesIO()
    write_quant_1d(b_cs, col_sig_raw, levels=24, clip_p=0.2, is_log2=True)
    raw_cs = b_cs.getvalue()
    f.write(raw_cs)
    col_sig_q = read_quant_1d(io.BytesIO(raw_cs), n_cols, is_log2=True)

    dec_u16_all = np.empty((n_rows, n_cols), dtype=np.uint16)
    row_mult_raw = np.ones(n_rows, dtype=np.float32)
    z_samp_list: List[np.ndarray] = []
    blk_k_bytes: List[bytes] = []
    blk_coef_bytes: List[bytes] = []
    blk_idx_bytes: List[bytes] = []

    for bi, b0 in enumerate(range(0, n_rows, B_emb)):
        b1 = min(b0 + B_emb, n_rows)
        u_b = sl[b0:b1, :].view(torch.uint16).numpy()
        m_u = ~is_dup[b0:b1]
        best_k, idx_sel, w_sel = blk_meta[bi]
        if bi == 0:
            blk_k_bytes.append(b"")
            blk_coef_bytes.append(b"")
            blk_idx_bytes.append(b"")
            res_b = bf16_u16_to_float(u_b)
        else:
            u_locs = np.where(m_u)[0]
            k_u = best_k[m_u]
            n_u = int(m_u.sum())
            enc_k = encode_rans_u8_bytes(k_u)
            blk_k_bytes.append(struct.pack("<I", len(enc_k)) + enc_k)

            cat_i_list, cat_p_list, cat_s_list, cat_c_list = [], [], [], []
            for r_loc in u_locs:
                kr = int(best_k[r_loc])
                if kr > 0:
                    cat_i_list.append(idx_sel[r_loc])
                    cat_p_list.append(np.full(kr, b0 + r_loc, dtype=np.int64))
                    cat_s_list.append(np.arange(kr, dtype=np.uint8))
                    cat_c_list.append(w_sel[r_loc])

            cat_i = np.concatenate(cat_i_list) if cat_i_list else np.zeros(0, dtype=np.int32)
            cat_p = np.concatenate(cat_p_list) if cat_p_list else np.zeros(0, dtype=np.int64)
            cat_s = np.concatenate(cat_s_list) if cat_s_list else np.zeros(0, dtype=np.uint8)
            cat_c = np.concatenate(cat_c_list) if cat_c_list else np.zeros(0, dtype=np.float32)

            c_buf = io.BytesIO()
            cat_cq = np.zeros_like(cat_c)
            slot_mask = 0
            for s in range(K_max):
                if np.any(cat_s == s):
                    slot_mask |= 1 << s
            c_buf.write(struct.pack("<H", slot_mask))
            for s in range(K_max):
                ms = cat_s == s
                if np.any(ms):
                    cat_cq[ms] = write_quant_1d(c_buf, cat_c[ms], levels=24 if s < 6 else 16, clip_p=0.1, is_log2=False)
            blk_coef_bytes.append(c_buf.getvalue())

            i_buf = io.BytesIO()
            write_omp_indices_v2(i_buf, cat_i, pool_size=b0, pos_in_pool=cat_p)
            blk_idx_bytes.append(i_buf.getvalue())

            mu_u = np.zeros((n_u, n_cols), dtype=np.float32)
            ptr = 0
            for ri, r_loc in enumerate(u_locs):
                kr = int(best_k[r_loc])
                if kr > 0:
                    idxs = cat_i[ptr : ptr + kr]
                    cs = cat_cq[ptr : ptr + kr]
                    mu_u[ri] = (cs[:, None] * x_pool[idxs].float().numpy()).sum(axis=0)
                    ptr += kr
            res_b = np.zeros((b1 - b0, n_cols), dtype=np.float32)
            res_b[m_u] = bf16_u16_to_float(u_b[m_u]) - mu_u

        if np.any(m_u):
            rn = np.maximum(np.abs(res_b[m_u] / col_sig_q[None, :]).mean(axis=1), 1e-4)
            row_mult_raw[b0:b1][m_u] = rn
            z_samp_list.append((res_b[m_u] / (col_sig_q[None, :] * rn[:, None]))[::24].ravel())

    del x_pool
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

    for bi, b0 in enumerate(range(0, n_rows, B_emb)):
        b1 = min(b0 + B_emb, n_rows)
        u_b = sl[b0:b1, :].view(torch.uint16).numpy()
        m_u = ~is_dup[b0:b1]
        n_u = int(m_u.sum())
        if bi > 0 and n_u > 0:
            f.write(blk_k_bytes[bi])
            f.write(blk_coef_bytes[bi])
            f.write(blk_idx_bytes[bi])
            k_io = io.BytesIO(blk_k_bytes[bi])
            len_k = struct.unpack("<I", k_io.read(4))[0]
            k_u = decode_rans_u8_bytes(io.BytesIO(k_io.read(len_k)), n_u)
            n_edges = int(k_u.sum())

            c_io = io.BytesIO(blk_coef_bytes[bi])
            slot_mask = struct.unpack("<H", c_io.read(2))[0]
            cat_s = np.concatenate([np.arange(int(kr), dtype=np.uint8) for kr in k_u if kr > 0]) if n_edges > 0 else np.zeros(0, dtype=np.uint8)
            cat_cq = np.zeros(n_edges, dtype=np.float32)
            for s in range(K_max):
                if slot_mask & (1 << s):
                    cnt_s = int((cat_s == s).sum())
                    cat_cq[cat_s == s] = read_quant_1d(c_io, cnt_s, is_log2=False)

            u_locs = np.where(m_u)[0]
            pos_vec = np.concatenate([np.full(int(k_u[ri]), b0 + int(r_loc), dtype=np.int64) for ri, r_loc in enumerate(u_locs) if k_u[ri] > 0]) if n_edges > 0 else np.zeros(0, dtype=np.int64)
            cat_i = read_omp_indices_v2(io.BytesIO(blk_idx_bytes[bi]), n_edges, pool_size=b0, pos_in_pool=pos_vec)

            mu_u = np.zeros((n_u, n_cols), dtype=np.float32)
            ptr = 0
            for ri in range(n_u):
                kr = int(k_u[ri])
                if kr > 0:
                    idxs = cat_i[ptr : ptr + kr]
                    cs = cat_cq[ptr : ptr + kr]
                    mu_u[ri] = (cs[:, None] * bf16_u16_to_float(dec_u16_all[idxs])).sum(axis=0)
                    ptr += kr
        elif n_u > 0:
            mu_u = np.zeros((n_u, n_cols), dtype=np.float32)

        if n_u > 0:
            sig_u = (row_mult_all[b0:b1][m_u, None] * col_sig_q[None, :]).astype(np.float32)
            cb = cdf_encode_bytes(u_b[m_u], mu_u, sig_u, lut_f32_64)
            f.write(struct.pack("<I", len(cb)))
            f.write(cb)
            dec_u = cdf_decode_u16(cb, (n_u, n_cols), mu_u, sig_u, lut_f32_64)
            assert np.array_equal(u_b[m_u], dec_u)

        ptr = 0
        for i in range(b1 - b0):
            gi = b0 + i
            if not is_dup[gi]:
                dec_u16_all[gi] = dec_u[ptr]
                ptr += 1
            else:
                dec_u16_all[gi] = dec_u16_all[int(dup_src[gi])]

    assert sha256_u16(dec_u16_all) == sha_orig.hexdigest(), "embed_tokens SHA-256 mismatch!"
    embed_even_u16 = dec_u16_all[0:n_rows:2].copy()
    del dec_u16_all, row_mult_all, blk_meta, blk_k_bytes, blk_coef_bytes, blk_idx_bytes
    cleanup()
    return f.tell() - start_pos, n, embed_even_u16


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Phase 19 Archive Encoder (RSS={rss_mb():.0f}MB, device={device})...", flush=True)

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
    mode_counts = {"p18_dag": 0, "p19_adapt": 0}

    def add_fam(fam: str, n: int, enc_b: int) -> None:
        if fam not in family_totals:
            family_totals[fam] = {"count": 0, "n": 0, "raw_bytes": 0, "enc_bytes": 0}
        family_totals[fam]["count"] += 1
        family_totals[fam]["n"] += n
        family_totals[fam]["raw_bytes"] += n * 2
        family_totals[fam]["enc_bytes"] += enc_b

    body_path = RESULTS_DIR / "qwen3.5-0.8B.p19.body.tmp"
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
                block_size: int,
                ext_pool_f32: Optional[np.ndarray] = None,
            ) -> Tuple[bytes, np.ndarray]:
                f_np = bf16_u16_to_float(u16)

                def build_variant(use_ext: bool, k_val: int) -> Tuple[bytes, np.ndarray]:
                    buf = io.BytesIO()
                    write_tensor_record_header(buf, vname, u16.shape)
                    buf.write(struct.pack("<BBB", 1, 1 if transposed else 0, 1 if use_ext else 0))
                    write_parent_refs(buf, parent_names)
                    if use_ext:
                        assert ext_pool_f32 is not None
                        ep = np.concatenate([ext_pool_f32] + parent_f32, axis=0) if len(parent_f32) > 0 else ext_pool_f32
                        pm = 1
                    elif len(parent_f32) > 0 and k_val > 0:
                        ep = np.concatenate(parent_f32, axis=0)
                        pm = 1
                    else:
                        ep = None
                        pm = 0
                    omp_idx, c0, cr = search_omp_gpu(f_np, parent_f32, k_val, block_size, device, pool_mode=pm, extra_pool_f32=ep)
                    dec_v = write_cdf_matrix(
                        buf, u16, parent_f32, lut_id, luts[lut_id], block_size, omp_idx, c0, cr,
                        pool_mode=pm, extra_pool_f32=ep, use_het=True,
                    )
                    return buf.getvalue(), dec_v

                best_b, best_d = build_variant(False, k_omp)
                if ext_pool_f32 is not None:
                    eb, ed = build_variant(True, 3)
                    if len(eb) < len(best_b):
                        best_b, best_d = eb, ed
                return best_b, best_d

            def emit_best_node(
                vname: str,
                u16: np.ndarray,
                parent_names: List[str],
                parent_f32: List[np.ndarray],
                lut_id: int,
                k_omp: int,
                transposed: bool,
                bank_list_u16: List[np.ndarray],
                use_emb_even: bool = False,
                emb_even_u16: Optional[np.ndarray] = None,
                allow_adapt: bool = True,
            ) -> Tuple[int, np.ndarray]:
                nonlocal n_records
                ext_f32 = bf16_u16_to_float(emb_even_u16) if (use_emb_even and emb_even_u16 is not None) else None
                b18, dec18 = emit_p18_bytes(vname, u16, parent_names, parent_f32, lut_id, k_omp, transposed, 64, ext_f32)
                del ext_f32

                best_b, best_dec, chosen = b18, dec18, "p18_dag"

                if allow_adapt and (len(bank_list_u16) > 0 or u16.shape[0] >= 512):
                    mats = ([emb_even_u16] if (use_emb_even and emb_even_u16 is not None) else []) + bank_list_u16
                    ext_bank_u16 = np.vstack(mats) if len(mats) > 0 else None
                    bs_uni = 32 if u16.shape[0] > 2048 else 16
                    k_arr, w_par_raw, c_idx, c_pos, c_slots, c_coef = search_unified_omp_gpu(
                        u16, parent_f32, ext_bank_u16, block_size=bs_uni, K_max=8, pen_bits=20.0
                    )
                    buf19 = io.BytesIO()
                    write_tensor_record_header(buf19, vname, u16.shape)
                    bank_flags = (1 if transposed else 0) | (2 if (use_emb_even and emb_even_u16 is not None) else 0)
                    buf19.write(struct.pack("<BB", 9, bank_flags))
                    write_parent_refs(buf19, parent_names)
                    write_cdf_matrix_unified(
                        buf19, u16, parent_f32, ext_bank_u16, lut_id, luts[lut_id],
                        bs_uni, 8, k_arr, w_par_raw, c_idx, c_pos, c_slots, c_coef, use_het=True,
                    )
                    b19 = buf19.getvalue()
                    if len(b19) < len(best_b):
                        best_b = b19
                        best_dec = np.ascontiguousarray(u16)
                        chosen = "p19_adapt"
                    del ext_bank_u16, mats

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
            eb, en, embed_even_u16 = encode_embed_omp_record_p19(bf, sf, ref_hashes, device)
            n_records += 1
            add_fam("lm_embed", en, eb)
            done_keys.add("model.language_model.embed_tokens.weight")
            print(f"  [ENCODED] embed_tokens: {eb*8/en:.5f} bpw ({eb:,} B), RSS={rss_mb():.0f}MB ({time.time()-t0:.1f}s)", flush=True)

            # 2. Layer-by-layer LM (0..23 + mtp) with sliding W=2 decoded uint16 bank (D=1024)
            lm_window: deque[List[np.ndarray]] = deque(maxlen=2)
            full_layers = {3, 7, 11, 15, 19, 23}

            for l in list(range(24)) + ["mtp"]:
                cur_bank: List[np.ndarray] = []
                win_mats = [m for lst in lm_window for m in lst]
                use_emb = (l == "mtp") or (isinstance(l, int) and l >= 17)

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
                    b_sz, dec_u = emit_best_node(
                        name_map[node], u_cur, [name_map[p] for p in parents], [dec_f32[p] for p in parents],
                        lut_id, k_omp, trans, win_mats + cur_bank,
                        use_emb_even=(use_emb and node == "D.T"), emb_even_u16=embed_even_u16,
                    )
                    dec_f32[node] = bf16_u16_to_float(dec_u)
                    cur_bank.append(dec_u)
                    add_fam(fam_map[node], orig_u.size, b_sz)
                    done_keys.add(name_map[node])
                del t_map, dec_f32

                # 2B. Attention (DeltaNet or FullAttn)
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
                        b_sz, dec_u = emit_best_node(
                            vname_map[node], a_map[node], [vname_map[p] for p in parents], [dec_a[p] for p in parents],
                            lut_id, k_omp, trans, win_mats + cur_bank,
                            use_emb_even=False, emb_even_u16=None,
                        )
                        dec_a[node] = bf16_u16_to_float(dec_u)
                        cur_bank.append(dec_u)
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
                    bk, dec_k = emit_best_node(f"{pref_a}.k_proj.weight", uk, [], [], 0, k_K, False, win_mats + cur_bank)
                    cur_bank.append(dec_k)
                    bv, dec_v = emit_best_node(f"{pref_a}.v_proj.weight", uv, [], [], 0, k_V, False, win_mats + cur_bank)
                    cur_bank.append(dec_v)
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

                    bqh, dec_qh = emit_best_node(f"{pref_a}.q_proj.weight#Qh", uQh, [f"{pref_a}.k_proj.weight#GQA"], [K_rep], 2, k_Qh, False, win_mats + cur_bank)
                    cur_bank.append(dec_qh)
                    fQh = bf16_u16_to_float(dec_qh)
                    bqg, dec_qg = emit_best_node(f"{pref_a}.q_proj.weight#Qg", uQg, [f"{pref_a}.q_proj.weight#Qh", f"{pref_a}.k_proj.weight#GQA"], [fQh, K_rep], 2, k_Qg, False, win_mats + cur_bank)
                    cur_bank.append(dec_qg)
                    fQg = bf16_u16_to_float(dec_qg)
                    ref_hashes[f"{pref_a}.q_proj.weight"] = {"shape": list(uq.shape), "sha256": sha256_u16(uq)}
                    b_asm_q = emit_assemble(f"{pref_a}.q_proj.weight", uq.shape, 1, [f"{pref_a}.q_proj.weight#Qh", f"{pref_a}.q_proj.weight#Qg"])
                    add_fam(fam_p + "q_proj" if l != "mtp" else fam_p, uq.size, bqh + bqg + b_asm_q)

                    bo, dec_o = emit_best_node(
                        f"{pref_a}.o_proj.weight", uo.T.copy(),
                        [f"{pref_a}.v_proj.weight#GQA", f"{pref_a}.q_proj.weight#Qh", f"{pref_a}.q_proj.weight#Qg"],
                        [V_rep, fQh, fQg], 2, k_O, True, win_mats + cur_bank,
                    )
                    cur_bank.append(dec_o)
                    ref_hashes[f"{pref_a}.o_proj.weight"] = {"shape": list(uo.shape), "sha256": sha256_u16(uo)}
                    add_fam(fam_p + "o_proj" if l != "mtp" else fam_p, uo.size, bo)
                    done_keys.update([f"{pref_a}.k_proj.weight", f"{pref_a}.v_proj.weight", f"{pref_a}.q_proj.weight", f"{pref_a}.o_proj.weight"])
                    del uk, uv, uq, uo, dec_k, dec_v, K_rep, V_rep, dec_qh, dec_qg, fQh, fQg

                lm_window.append(cur_bank)
                if l in (5, 11, 17, 23, "mtp"):
                    print(f"  [ENCODED] LM layer {l}, modes={mode_counts}, RSS={rss_mb():.0f}MB ({time.time()-t0:.1f}s)", flush=True)

            del embed_even_u16, lm_window
            cleanup()

            # 3. 12 ViT blocks with sliding W=2 decoded uint16 bank (D=768)
            vit_window: deque[List[np.ndarray]] = deque(maxlen=2)
            for b in range(12):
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
                    lut_id = 3 if len(parents) > 0 else 0
                    b_sz, dec_u = emit_best_node(aname[node], amap[node], [aname[p] for p in parents], [dec_f32[p] for p in parents], lut_id, k_omp, trans, vwin_mats + cur_vbank)
                    dec_f32[node] = bf16_u16_to_float(dec_u)
                    cur_vbank.append(dec_u)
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
                    lut_id = 3 if len(parents) > 0 else 0
                    b_sz, dec_u = emit_best_node(mname[node], mmap[node], [mname[p] for p in parents], [dec_m[p] for p in parents], lut_id, k_omp, trans, vwin_mats + cur_vbank)
                    dec_m[node] = bf16_u16_to_float(dec_u)
                    cur_vbank.append(dec_u)
                    orig_u = u2 if trans else u1
                    ref_hashes[mname[node]] = {"shape": list(orig_u.shape), "sha256": sha256_u16(orig_u)}
                    add_fam("vis_mlp_fc2" if trans else "vis_mlp_fc1", orig_u.size, b_sz)
                done_keys.update([f"{pref}.attn.qkv.weight", f"{pref}.attn.proj.weight", f"{pref}.mlp.linear_fc1.weight", f"{pref}.mlp.linear_fc2.weight"])
                vit_window.append(cur_vbank)
                del uqkv, up, amap, dec_f32, u1, u2, mmap, dec_m
            del vit_window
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
                b_sz, dec_u = emit_best_node(
                    f"model.visual.merger.linear_fc1.weight#{node}", um1_p[idx_p],
                    [f"model.visual.merger.linear_fc1.weight#{p}" for p in parents], [p_dec[p] for p in parents],
                    3 if len(parents) > 0 else 0, k_omp, False, [], allow_adapt=False,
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
            bm2, _ = emit_best_node("model.visual.merger.linear_fc2.weight", um2.T.copy() if use_t else um2, [], [], 0, k_m2, use_t, [], allow_adapt=True)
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

            # 7. Remaining BF16 tensors: ULP-delta LN (rec_type = 7), large 2D (rec_type 1/8), and small group (rec_type = 10)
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
                    b_sz, _ = emit_best_node(k, u, [], [], 0, 0, False, [], allow_adapt=True)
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
                    # Proportional attribution of grouped bytes
                    add_fam(fam, sz, round(grp_bytes * sz / tot_small_w))

    with open(ARCHIVE_PATH, "wb") as out_f:
        out_f.write(b"AM19")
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
    with open(RESULTS_DIR / "phase19_archive_stats_enc.json", "w", encoding="utf-8") as fp:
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
