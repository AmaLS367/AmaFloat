"""Phase 18 Full-Model Standalone Archive Encoder -> results/qwen3.5-0.8B.p18.bin + results/ref_sha256_452.json."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import (
    MODEL_PATH,
    RESULTS_DIR,
    bf16_u16_to_float,
    bf16_ulp_residual,
    cleanup,
    classify_tensor,
    ensure_dirs,
    zigzag_encode,
)
from p18_codec_core import (
    N_LUT,
    build_emp_lut_f32,
    cdf_decode_u16,
    cdf_encode_bytes,
    encode_rans_u8_bytes,
    pack_bits,
    read_omp_indices,
    read_quant_1d,
    sinkhorn_l1,
    write_cdf_matrix,
    write_joint_u16_rans,
    write_omp_indices,
    write_quant_1d,
)

ARCHIVE_PATH = RESULTS_DIR / "qwen3.5-0.8B.p18.bin"
REF_SHA_PATH = RESULTS_DIR / "ref_sha256_452.json"


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def sha256_u16(u16: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(u16, dtype=np.uint16).tobytes()).hexdigest()


def search_omp_gpu(
    tgt_np: np.ndarray,
    srcs_np: List[np.ndarray],
    k_omp: int,
    block_size: int,
    device: str,
    pool_mode: int = 0,
    extra_pool_f32: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Use GPU to find OMP indices and OLS coefficients (pool_mode 0=intra, 1=joint extra_pool+intra)."""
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

    # pool_mode == 1: extra_pool [0..P_ext) + intra-matrix previous blocks [P_ext..P_ext+b0)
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


def build_family_luts(sf: Any, device: str) -> List[np.ndarray]:
    """Build 4 shared 1024-pt float32+Cauchy LUTs: 0=univar, 1=mlp_cond, 2=attn_cond, 3=vis_cond."""
    # Sample representative z distributions for each family
    def quick_lut(key: str, trans: bool = False) -> np.ndarray:
        w = sf.get_tensor(key).to(torch.float32).numpy()
        if trans:
            w = w.T.copy()
        sr, sc = sinkhorn_l1(np.maximum(np.abs(w), 1e-12), iters=4)
        sig = (sr[:, None] * sc[None, :]).astype(np.float32)
        return build_emp_lut_f32((w / sig).ravel()[::16])

    lut0 = quick_lut("model.language_model.layers.12.mlp.down_proj.weight", True)

    # Cond LUT from L12 MLP up|D,G
    fd = sf.get_tensor("model.language_model.layers.12.mlp.down_proj.weight").to(torch.float32).numpy().T
    fg = sf.get_tensor("model.language_model.layers.12.mlp.gate_proj.weight").to(torch.float32).numpy()
    fu = sf.get_tensor("model.language_model.layers.12.mlp.up_proj.weight").to(torch.float32).numpy()
    X = np.stack([fd, fg], axis=-1)
    c = np.linalg.solve(np.einsum("rci,rcj->rij", X, X) + 1e-4 * np.eye(2)[None], np.einsum("rci,rc->ri", X, fu)[..., None])[..., 0]
    ru = fu - np.einsum("rcs,rs->rc", X, c)
    sr, sc = sinkhorn_l1(np.maximum(np.abs(ru), 1e-12), iters=4)
    lut1 = build_emp_lut_f32((ru / (sr[:, None] * sc[None, :])).ravel()[::16])

    # Attn cond LUT from L12 LinAttn K|Q
    fqkv = sf.get_tensor("model.language_model.layers.12.linear_attn.in_proj_qkv.weight").to(torch.float32).numpy()
    fq, fk = fqkv[:2048], fqkv[2048:4096]
    c2 = (fq * fk).sum(axis=1) / ((fq * fq).sum(axis=1) + 1e-4)
    rk = fk - c2[:, None] * fq
    sr2, sc2 = sinkhorn_l1(np.maximum(np.abs(rk), 1e-12), iters=4)
    lut2 = build_emp_lut_f32((rk / (sr2[:, None] * sc2[None, :])).ravel()[::16])

    # Vis cond LUT from ViT B6 fc1|fc2.T
    f1 = sf.get_tensor("model.visual.blocks.6.mlp.linear_fc1.weight").to(torch.float32).numpy()
    f2 = sf.get_tensor("model.visual.blocks.6.mlp.linear_fc2.weight").to(torch.float32).numpy().T
    c3 = (f2 * f1).sum(axis=1) / ((f2 * f2).sum(axis=1) + 1e-4)
    r3 = f1 - c3[:, None] * f2
    sr3, sc3 = sinkhorn_l1(np.maximum(np.abs(r3), 1e-12), iters=4)
    lut3 = build_emp_lut_f32((r3 / (sr3[:, None] * sc3[None, :])).ravel()[::16])

    return [lut0, lut1, lut2, lut3]


def encode_embed_omp_record(
    f: io.BufferedWriter,
    sf: Any,
    ref_hashes: Dict[str, Any],
    device: str,
) -> Tuple[int, int, np.ndarray]:
    """Encode embed_tokens with 266 row-dedup + Sequential Block-Causal OMP (k=6, B_emb=2048)."""
    key = "model.language_model.embed_tokens.weight"
    sl = sf.get_slice(key)
    n_rows, n_cols = sl.get_shape()
    n = n_rows * n_cols
    B_emb = 2048
    k_omp = 6

    sha_orig = hashlib.sha256()
    seen: Dict[bytes, int] = {}
    is_dup = np.zeros(n_rows, dtype=bool)
    dup_src = np.zeros(n_rows, dtype=np.int32)
    for r0 in range(0, n_rows, 8192):
        r1 = min(r0 + 8192, n_rows)
        u_c = sl[r0:r1, :].view(torch.uint16).numpy()
        sha_orig.update(np.ascontiguousarray(u_c).tobytes())
        for i in range(u_c.shape[0]):
            rb = u_c[i].tobytes()
            prev = seen.get(rb)
            if prev is not None:
                is_dup[r0 + i] = True
                dup_src[r0 + i] = prev
            else:
                seen[rb] = r0 + i
        del u_c
    del seen
    ref_hashes[key] = {"shape": [n_rows, n_cols], "sha256": sha_orig.hexdigest()}

    x_pool = torch.empty((n_rows, n_cols), dtype=torch.float16, device="cpu")
    xn_pool = torch.empty((n_rows, n_cols), dtype=torch.float16, device=device)
    for r0 in range(0, n_rows, 16384):
        r1 = min(r0 + 16384, n_rows)
        xb = sl[r0:r1, :].to(device=device, dtype=torch.float32)
        x_pool[r0:r1] = xb.to(torch.float16).cpu()
        xn_pool[r0:r1] = (xb / torch.clamp(torch.linalg.norm(xb, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        del xb
    cleanup()

    col_l1_sum = np.zeros(n_cols, dtype=np.float64)
    uniq_count = int((~is_dup).sum())
    blk_meta: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = []

    for b0 in range(0, n_rows, B_emb):
        b1 = min(b0 + B_emb, n_rows)
        if b0 == 0:
            res_np = x_pool[b0:b1].float().numpy()
            col_l1_sum += np.abs(res_np[~is_dup[b0:b1]]).sum(axis=0)
            blk_meta.append((None, None))
            continue

        Q_x = x_pool[b0:b1].to(device=device, dtype=torch.float32)
        N_b = Q_x.shape[0]
        chosen: List[torch.Tensor] = []
        res_cur = Q_x.clone()
        for k in range(1, k_omp + 1):
            rn = (res_cur / torch.clamp(torch.linalg.norm(res_cur, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
            best_v = torch.full((N_b,), -2.0, device=device, dtype=torch.float32)
            best_i = torch.zeros((N_b,), dtype=torch.long, device=device)
            for p0 in range(0, b0, 16384):
                p1 = min(p0 + 16384, b0)
                sim = (rn @ xn_pool[p0:p1].T).abs().float()
                for prev in chosen:
                    m = (prev >= p0) & (prev < p1)
                    if m.any():
                        sim[m, prev[m] - p0] = -1.0
                v, idx = sim.max(dim=1)
                better = v > best_v
                best_v = torch.where(better, v, best_v)
                best_i = torch.where(better, idx + p0, best_i)
            chosen.append(best_i)
            X = torch.stack([x_pool[idx.cpu()].to(device=device, dtype=torch.float32) for idx in chosen], dim=-1)
            XtX = torch.einsum("nci,ncj->nij", X, X) + 1e-4 * torch.eye(k, device=device)[None]
            Xty = torch.einsum("nci,nc->ni", X, Q_x)
            w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
            res_cur = Q_x - torch.einsum("ncs,ns->nc", X, w)
        w_np = np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
        idx_np = np.stack([c.cpu().numpy() for c in chosen], axis=1).astype(np.int32)
        res_np = res_cur.cpu().numpy()
        m_u = ~is_dup[b0:b1]
        if np.any(m_u):
            col_l1_sum += np.abs(res_np[m_u]).sum(axis=0)
        blk_meta.append((idx_np, w_np))
        del Q_x, res_cur, X, XtX, Xty, w

    del xn_pool
    cleanup()

    start_pos = f.tell()
    kb = key.encode("utf-8")
    f.write(struct.pack("<H", len(kb)) + kb)
    f.write(struct.pack("<BII", 2, n_rows, n_cols))
    f.write(struct.pack("<BHB", 4, B_emb, k_omp))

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
    blk_coef_bytes: List[bytes] = []
    blk_idx_bytes: List[bytes] = []

    for bi, b0 in enumerate(range(0, n_rows, B_emb)):
        b1 = min(b0 + B_emb, n_rows)
        u_b = sl[b0:b1, :].view(torch.uint16).numpy()
        m_u = ~is_dup[b0:b1]
        idx_np, w_np = blk_meta[bi]
        if bi == 0:
            blk_coef_bytes.append(b"")
            blk_idx_bytes.append(b"")
            res_b = bf16_u16_to_float(u_b)
        else:
            u_idx = idx_np[m_u]
            u_w = w_np[m_u]
            n_u = int(m_u.sum())
            c_buf = io.BytesIO()
            wq_u = np.empty((n_u, k_omp), dtype=np.float32)
            for j in range(k_omp):
                one_b = io.BytesIO()
                write_quant_1d(one_b, u_w[:, j], levels=24, clip_p=0.1, is_log2=False)
                raw_one = one_b.getvalue()
                c_buf.write(raw_one)
                wq_u[:, j] = read_quant_1d(io.BytesIO(raw_one), n_u, is_log2=False)
            blk_coef_bytes.append(c_buf.getvalue())

            i_buf = io.BytesIO()
            write_omp_indices(i_buf, u_idx, b0)
            blk_idx_bytes.append(i_buf.getvalue())

            mu_u = np.zeros((n_u, n_cols), dtype=np.float32)
            p_f32 = x_pool[u_idx.ravel()].float().numpy().reshape(n_u, k_omp, n_cols)
            for j in range(k_omp):
                mu_u += wq_u[:, j : j + 1] * p_f32[:, j, :]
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
            f.write(blk_coef_bytes[bi])
            f.write(blk_idx_bytes[bi])
            c_io = io.BytesIO(blk_coef_bytes[bi])
            wq_u = np.empty((n_u, k_omp), dtype=np.float32)
            for j in range(k_omp):
                wq_u[:, j] = read_quant_1d(c_io, n_u, is_log2=False)
            u_idx = read_omp_indices(io.BytesIO(blk_idx_bytes[bi]), n_u, k_omp, b0)

            mu_u = np.zeros((n_u, n_cols), dtype=np.float32)
            for j in range(k_omp):
                mu_u += wq_u[:, j : j + 1] * bf16_u16_to_float(dec_u16_all[u_idx[:, j]])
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
    del dec_u16_all, row_mult_all, blk_meta, blk_coef_bytes, blk_idx_bytes
    cleanup()
    return f.tell() - start_pos, n, embed_even_u16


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


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Phase 18 Full-Model Archive Encoder (RSS={rss_mb():.0f}MB, device={device})...", flush=True)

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

    def add_fam(fam: str, n: int, enc_b: int) -> None:
        if fam not in family_totals:
            family_totals[fam] = {"count": 0, "n": 0, "raw_bytes": 0, "enc_bytes": 0}
        family_totals[fam]["count"] += 1
        family_totals[fam]["n"] += n
        family_totals[fam]["raw_bytes"] += n * 2
        family_totals[fam]["enc_bytes"] += enc_b

    # Write records to a temp body first, then prepend header with exact record count
    body_path = RESULTS_DIR / "qwen3.5-0.8B.p18.body.tmp"
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        luts = build_family_luts(sf, device)
        bf16_keys = [k for k in sf.keys() if str(sf.get_slice(k).get_dtype()) == "BF16"]
        done_keys = set()

        with open(body_path, "wb") as bf:
            # Helper to encode one virtual/real 2D node (rec_type = 1)
            def emit_cdf_node(
                vname: str,
                u16: np.ndarray,
                parent_names: List[str],
                parent_f32: List[np.ndarray],
                lut_id: int,
                k_omp: int,
                transposed: bool = False,
                block_size: int = 64,
                ext_pool_f32: Optional[np.ndarray] = None,
            ) -> Tuple[int, np.ndarray]:
                nonlocal n_records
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

                best_bytes, best_dec = build_variant(False, k_omp)
                if ext_pool_f32 is not None:
                    ext_bytes, ext_dec = build_variant(True, 3)
                    if len(ext_bytes) < len(best_bytes):
                        best_bytes, best_dec = ext_bytes, ext_dec
                bf.write(best_bytes)
                n_records += 1
                return len(best_bytes), best_dec

            def emit_assemble(real_name: str, shape: Tuple[int, ...], sub_mode: int, part_names: List[str], fam: str, u_orig: np.ndarray) -> int:
                nonlocal n_records
                p0 = bf.tell()
                write_tensor_record_header(bf, real_name, shape)
                bf.write(struct.pack("<BB", 3, sub_mode))
                write_parent_refs(bf, part_names)
                ref_hashes[real_name] = {"shape": list(shape), "sha256": sha256_u16(u_orig)}
                n_records += 1
                return bf.tell() - p0

            # 1. embed_tokens
            eb, en, embed_even_u16 = encode_embed_omp_record(bf, sf, ref_hashes, device)
            embed_even_f32 = bf16_u16_to_float(embed_even_u16)
            del embed_even_u16
            n_records += 1
            add_fam("lm_embed", en, eb)
            done_keys.add("model.language_model.embed_tokens.weight")
            print(f"  [ENCODED+VERIFIED] embed_tokens: {eb*8/en:.5f} bpw ({eb:,} B), RSS={rss_mb():.0f}MB ({time.time()-t0:.1f}s)", flush=True)

            # 2. 25 MLPs (24 LM + MTP)
            for l in list(range(24)) + ["mtp"]:
                pref = f"model.language_model.layers.{l}.mlp" if l != "mtp" else "mtp.layers.0.mlp"
                plan = mlp_25_plan[l]
                t_map = {
                    "G": sf.get_tensor(f"{pref}.gate_proj.weight").view(torch.uint16).numpy().copy(),
                    "U": sf.get_tensor(f"{pref}.up_proj.weight").view(torch.uint16).numpy().copy(),
                    "D.T": sf.get_tensor(f"{pref}.down_proj.weight").view(torch.uint16).numpy().T.copy(),
                }
                name_map = {"G": f"{pref}.gate_proj.weight", "U": f"{pref}.up_proj.weight", "D.T": f"{pref}.down_proj.weight"}
                fam_map = {
                    "G": "lm_mlp_gate" if l != "mtp" else "mtp_mlp",
                    "U": "lm_mlp_up" if l != "mtp" else "mtp_mlp",
                    "D.T": "lm_mlp_down" if l != "mtp" else "mtp_mlp",
                }
                dec_f32: Dict[str, np.ndarray] = {}
                for node in plan["opt_order"]:
                    ninfo = plan["nodes"][node]
                    parents = ninfo["parents"]
                    k_omp = int(ninfo["best_k"])
                    u_cur = t_map[node]
                    trans = (node == "D.T")
                    orig_u = u_cur.T.copy() if trans else u_cur
                    ref_hashes[name_map[node]] = {"shape": list(orig_u.shape), "sha256": sha256_u16(orig_u)}
                    lut_id = 1 if len(parents) > 0 else 0
                    use_emb_ext = embed_even_f32 if (node == "D.T" and (l == "mtp" or (isinstance(l, int) and l >= 17))) else None
                    b_sz, dec_u = emit_cdf_node(
                        name_map[node], u_cur, [name_map[p] for p in parents], [dec_f32[p] for p in parents],
                        lut_id, k_omp, transposed=trans, block_size=64, ext_pool_f32=use_emb_ext,
                    )
                    dec_f32[node] = bf16_u16_to_float(dec_u)
                    add_fam(fam_map[node], orig_u.size, b_sz)
                    done_keys.add(name_map[node])
                del t_map, dec_f32
            del embed_even_f32
            cleanup()
            print(f"  [ENCODED+VERIFIED] 25 MLPs done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

            # 3. 18 DeltaNet layers
            for l in [x for x in range(24) if x not in (3, 7, 11, 15, 19, 23)]:
                pref = f"model.language_model.layers.{l}.linear_attn"
                plan = p18b[l]
                uqkv = sf.get_tensor(f"{pref}.in_proj_qkv.weight").view(torch.uint16).numpy().copy()
                uz = sf.get_tensor(f"{pref}.in_proj_z.weight").view(torch.uint16).numpy().copy()
                uo = sf.get_tensor(f"{pref}.out_proj.weight").view(torch.uint16).numpy().copy()
                t_map = {"Q": uqkv[:2048], "K": uqkv[2048:4096], "V": uqkv[4096:6144], "Z": uz, "O.T": uo.T.copy()}
                vname_map = {
                    "Q": f"{pref}.in_proj_qkv.weight#Q",
                    "K": f"{pref}.in_proj_qkv.weight#K",
                    "V": f"{pref}.in_proj_qkv.weight#V",
                    "Z": f"{pref}.in_proj_z.weight",
                    "O.T": f"{pref}.out_proj.weight",
                }
                dec_f32 = {}
                qkv_bytes = 0
                for node in plan["opt_order"]:
                    ninfo = plan["nodes"][node]
                    parents = ninfo["parents"]
                    k_omp = int(ninfo["best_k"])
                    trans = (node == "O.T")
                    lut_id = 2 if len(parents) > 0 else 0
                    b_sz, dec_u = emit_cdf_node(
                        vname_map[node], t_map[node], [vname_map[p] for p in parents], [dec_f32[p] for p in parents],
                        lut_id, k_omp, transposed=trans, block_size=64,
                    )
                    dec_f32[node] = bf16_u16_to_float(dec_u)
                    if node in ("Q", "K", "V"):
                        qkv_bytes += b_sz
                    elif node == "Z":
                        ref_hashes[vname_map["Z"]] = {"shape": list(uz.shape), "sha256": sha256_u16(uz)}
                        add_fam("lm_linattn_in_proj_z", uz.size, b_sz)
                    else:
                        ref_hashes[vname_map["O.T"]] = {"shape": list(uo.shape), "sha256": sha256_u16(uo)}
                        add_fam("lm_linattn_out_proj", uo.size, b_sz)

                b_asm = emit_assemble(
                    f"{pref}.in_proj_qkv.weight", uqkv.shape, 0,
                    [vname_map["Q"], vname_map["K"], vname_map["V"]], "lm_linattn_in_proj_qkv", uqkv,
                )
                add_fam("lm_linattn_in_proj_qkv", uqkv.size, qkv_bytes + b_asm)
                done_keys.update([f"{pref}.in_proj_qkv.weight", f"{pref}.in_proj_z.weight", f"{pref}.out_proj.weight"])
                del uqkv, uz, uo, t_map, dec_f32
            cleanup()
            print(f"  [ENCODED+VERIFIED] 18 DeltaNet done ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

            # 4. 7 FullAttn layers (6 LM + MTP)
            for l in [3, 7, 11, 15, 19, 23, "mtp"]:
                pref = f"model.language_model.layers.{l}.self_attn" if l != "mtp" else "mtp.layers.0.self_attn"
                fam_p = "lm_fullattn_" if l != "mtp" else "mtp_attn"
                plan = fullattn_plan[l]
                uk = sf.get_tensor(f"{pref}.k_proj.weight").view(torch.uint16).numpy().copy()
                uv = sf.get_tensor(f"{pref}.v_proj.weight").view(torch.uint16).numpy().copy()
                uq = sf.get_tensor(f"{pref}.q_proj.weight").view(torch.uint16).numpy().copy()
                uo = sf.get_tensor(f"{pref}.o_proj.weight").view(torch.uint16).numpy().copy()

                k_K = int(max(plan["K"], key=lambda k: -plan["K"][k]))
                k_V = int(max(plan["V"], key=lambda k: -plan["V"][k]))
                bk, dec_k = emit_cdf_node(f"{pref}.k_proj.weight", uk, [], [], 0, k_K, False, 64)
                bv, dec_v = emit_cdf_node(f"{pref}.v_proj.weight", uv, [], [], 0, k_V, False, 64)
                ref_hashes[f"{pref}.k_proj.weight"] = {"shape": list(uk.shape), "sha256": sha256_u16(uk)}
                ref_hashes[f"{pref}.v_proj.weight"] = {"shape": list(uv.shape), "sha256": sha256_u16(uv)}
                add_fam(fam_p + "k_proj" if l != "mtp" else fam_p, uk.size, bk)
                add_fam(fam_p + "v_proj" if l != "mtp" else fam_p, uv.size, bv)

                K_rep = np.repeat(bf16_u16_to_float(dec_k).reshape(2, 256, 1024), 4, axis=0).reshape(2048, 1024)
                V_rep = np.repeat(bf16_u16_to_float(dec_v).reshape(2, 256, 1024), 4, axis=0).reshape(2048, 1024)
                uq_h = uq.reshape(8, 2, 256, 1024)
                uQh, uQg = uq_h[:, 0].reshape(2048, 1024), uq_h[:, 1].reshape(2048, 1024)
                k_Qh = int(max(plan["Qh"], key=lambda k: -plan["Qh"][k]))
                k_Qg = int(max(plan["Qg"], key=lambda k: -plan["Qg"][k]))
                k_O = int(max(plan["O"], key=lambda k: -plan["O"][k]))

                bqh, dec_qh = emit_cdf_node(f"{pref}.q_proj.weight#Qh", uQh, [f"{pref}.k_proj.weight#GQA"], [K_rep], 2, k_Qh, False, 64)
                fQh = bf16_u16_to_float(dec_qh)
                bqg, dec_qg = emit_cdf_node(f"{pref}.q_proj.weight#Qg", uQg, [f"{pref}.q_proj.weight#Qh", f"{pref}.k_proj.weight#GQA"], [fQh, K_rep], 2, k_Qg, False, 64)
                fQg = bf16_u16_to_float(dec_qg)
                b_asm_q = emit_assemble(f"{pref}.q_proj.weight", uq.shape, 1, [f"{pref}.q_proj.weight#Qh", f"{pref}.q_proj.weight#Qg"], fam_p, uq)
                add_fam(fam_p + "q_proj" if l != "mtp" else fam_p, uq.size, bqh + bqg + b_asm_q)

                bo, _ = emit_cdf_node(
                    f"{pref}.o_proj.weight", uo.T.copy(),
                    [f"{pref}.v_proj.weight#GQA", f"{pref}.q_proj.weight#Qh", f"{pref}.q_proj.weight#Qg"],
                    [V_rep, fQh, fQg], 2, k_O, True, 64,
                )
                ref_hashes[f"{pref}.o_proj.weight"] = {"shape": list(uo.shape), "sha256": sha256_u16(uo)}
                add_fam(fam_p + "o_proj" if l != "mtp" else fam_p, uo.size, bo)
                done_keys.update([f"{pref}.k_proj.weight", f"{pref}.v_proj.weight", f"{pref}.q_proj.weight", f"{pref}.o_proj.weight"])
                del uk, uv, uq, uo, dec_k, dec_v, K_rep, V_rep, dec_qh, dec_qg, fQh, fQg
            cleanup()

            # 5. 12 ViT blocks
            for b in range(12):
                pref = f"model.visual.blocks.{b}"
                pa = vit_attn_plan[b]
                uqkv = sf.get_tensor(f"{pref}.attn.qkv.weight").view(torch.uint16).numpy().copy()
                up = sf.get_tensor(f"{pref}.attn.proj.weight").view(torch.uint16).numpy().copy()
                amap = {"Q": uqkv[:768], "K": uqkv[768:1536], "V": uqkv[1536:], "P.T": up.T.copy()}
                aname = {"Q": f"{pref}.attn.qkv.weight#Q", "K": f"{pref}.attn.qkv.weight#K", "V": f"{pref}.attn.qkv.weight#V", "P.T": f"{pref}.attn.proj.weight"}
                dec_f32 = {}
                qkv_b = 0
                for node in pa["opt_order"]:
                    ni = pa["nodes"][node]
                    parents, k_omp = ni["parents"], int(ni["best_k"])
                    trans = (node == "P.T")
                    lut_id = 3 if len(parents) > 0 else 0
                    b_sz, dec_u = emit_cdf_node(aname[node], amap[node], [aname[p] for p in parents], [dec_f32[p] for p in parents], lut_id, k_omp, trans, 64)
                    dec_f32[node] = bf16_u16_to_float(dec_u)
                    if node in ("Q", "K", "V"):
                        qkv_b += b_sz
                    else:
                        ref_hashes[aname["P.T"]] = {"shape": list(up.shape), "sha256": sha256_u16(up)}
                        add_fam("vis_attn_proj", up.size, b_sz)
                b_asm = emit_assemble(f"{pref}.attn.qkv.weight", uqkv.shape, 0, [aname["Q"], aname["K"], aname["V"]], "vis_attn_qkv", uqkv)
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
                    b_sz, dec_u = emit_cdf_node(mname[node], mmap[node], [mname[p] for p in parents], [dec_m[p] for p in parents], lut_id, k_omp, trans, 64)
                    dec_m[node] = bf16_u16_to_float(dec_u)
                    orig_u = u2 if trans else u1
                    ref_hashes[mname[node]] = {"shape": list(orig_u.shape), "sha256": sha256_u16(orig_u)}
                    add_fam("vis_mlp_fc2" if trans else "vis_mlp_fc1", orig_u.size, b_sz)
                done_keys.update([f"{pref}.attn.qkv.weight", f"{pref}.attn.proj.weight", f"{pref}.mlp.linear_fc1.weight", f"{pref}.mlp.linear_fc2.weight"])
                del uqkv, up, amap, dec_f32, u1, u2, mmap, dec_m
            cleanup()

            # 6. vis_merger.linear_fc1 (2x2 Patch-Phase 4-node DAG) & linear_fc2
            um1 = sf.get_tensor("model.visual.merger.linear_fc1.weight").view(torch.uint16).numpy().copy()
            um1_p = um1.reshape(3072, 4, 768).transpose(1, 2, 0).copy()
            p_dec = {}
            m1_bytes = 0
            for node in merger_fc1_plan["opt_order"]:
                ni = merger_fc1_plan["nodes"][node]
                parents, k_omp = ni["parents"], int(ni["best_k"])
                idx_p = int(node[1])
                b_sz, dec_u = emit_cdf_node(
                    f"model.visual.merger.linear_fc1.weight#{node}", um1_p[idx_p],
                    [f"model.visual.merger.linear_fc1.weight#{p}" for p in parents], [p_dec[p] for p in parents],
                    3 if len(parents) > 0 else 0, k_omp, False, 64,
                )
                p_dec[node] = bf16_u16_to_float(dec_u)
                m1_bytes += b_sz
            b_asm_m1 = emit_assemble(
                "model.visual.merger.linear_fc1.weight", um1.shape, 2,
                [f"model.visual.merger.linear_fc1.weight#P{i}" for i in range(4)], "vis_merger", um1,
            )
            add_fam("vis_merger", um1.size, m1_bytes + b_asm_m1)
            done_keys.add("model.visual.merger.linear_fc1.weight")
            del um1, um1_p, p_dec

            um2 = sf.get_tensor("model.visual.merger.linear_fc2.weight").view(torch.uint16).numpy().copy()
            r_best = min(merger_fc2_plan["row_bytes_by_k"].items(), key=lambda kv: kv[1])
            c_best = min(merger_fc2_plan["colT_bytes_by_k"].items(), key=lambda kv: kv[1])
            use_t = c_best[1] < r_best[1]
            k_m2 = int(c_best[0] if use_t else r_best[0])
            bm2, _ = emit_cdf_node("model.visual.merger.linear_fc2.weight", um2.T.copy() if use_t else um2, [], [], 0, k_m2, use_t, 64)
            ref_hashes["model.visual.merger.linear_fc2.weight"] = {"shape": list(um2.shape), "sha256": sha256_u16(um2)}
            add_fam("vis_merger", um2.size, bm2)
            done_keys.add("model.visual.merger.linear_fc2.weight")
            del um2

            # 7. vis_pos_embed (rec_type = 5, diagonal-causal 2D AR so decoder needs no ground-truth!)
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

            # 8. vis_patch_embed (rec_type = 6)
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

            # 9. All remaining BF16 tensors (norms, biases, conv1d, in_proj_a/b, mtp.fc)
            prev_ln: Dict[str, Tuple[str, np.ndarray]] = {}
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
                    # Check if rANS on uint8 zigzag beats joint_u16_rans
                    if zz.max() < 256:
                        p0 = bf.tell()
                        write_tensor_record_header(bf, k, u.shape)
                        bf.write(struct.pack("<B", 7))
                        write_parent_refs(bf, [pname])
                        bf.write(encode_rans_u8_bytes(zz.astype(np.uint8)))
                        b_ln = bf.tell() - p0
                        n_records += 1
                        add_fam(fam, u.size, b_ln)
                        prev_ln[ln_type] = (k, u)
                        continue

                if u.ndim == 2 and u.size >= 131_072:
                    b_sz, _ = emit_cdf_node(k, u, [], [], 0, 0, False, 64)
                    add_fam(fam, u.size, b_sz)
                else:
                    p0 = bf.tell()
                    write_tensor_record_header(bf, k, u.shape)
                    bf.write(struct.pack("<B", 0))
                    write_joint_u16_rans(bf, u)
                    n_records += 1
                    add_fam(fam, u.size, bf.tell() - p0)
                if ln_type is not None:
                    prev_ln[ln_type] = (k, u)

    # Assemble final archive: magic + header + LUTs + body
    with open(ARCHIVE_PATH, "wb") as out_f:
        out_f.write(b"AM18")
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

    # Save family breakdown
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
    with open(RESULTS_DIR / "phase18_archive_stats_enc.json", "w", encoding="utf-8") as fp:
        json.dump({"archive_bytes": arch_bytes, "bpw": round(bpw, 5), "savings_pct": round(sav, 3), "family_breakdown": fam_out}, fp, indent=2)


if __name__ == "__main__":
    main()
