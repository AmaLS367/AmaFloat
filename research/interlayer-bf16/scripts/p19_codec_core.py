#!/usr/bin/env python3
"""
Phase 19 Standalone Codec Core (AM19, Streaming Low-RAM).
Extends p18_codec_core with:
  - write_omp_indices_v2 / read_omp_indices_v2 (mode 0=bitpack, 1=byte_split_rans, 2=delta_class_sfx)
  - write_cdf_matrix_adapt / read_cdf_matrix_adapt (mode=4: adaptive k_i, per-slot coef_q,
    streaming 4-pass low-RAM scales/LUT, causal block decode, optional ext_bank_u16 & het scale)
  - write_small_group / read_small_group (zlib name/shape table + joint_u16_rans)
"""
import io
import os
import struct
import sys
import zlib
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p18_codec_core import (
    N_LUT,
    ORD_EDGES,
    Z_MAX,
    apply_het_scale_cpu,
    build_emp_lut_f32,
    cdf_decode_u16,
    cdf_encode_bytes,
    decode_rans_u8_bytes,
    encode_rans_u8_bytes,
    pack_bits,
    read_cdf_matrix,
    read_joint_u16_rans,
    read_quant_1d,
    sinkhorn_l1,
    unpack_bits,
    write_cdf_matrix,
    write_joint_u16_rans,
    write_quant_1d,
)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _pack_var_bits(vals: np.ndarray, bit_widths: np.ndarray) -> bytes:
    total_bits = int(bit_widths.sum())
    if total_bits == 0:
        return b""
    out = bytearray((total_bits + 7) // 8)
    bit_pos = 0
    for v, bw in zip(vals.tolist(), bit_widths.tolist()):
        if bw == 0:
            continue
        rem = bw
        cur = int(v)
        while rem > 0:
            byte_i = bit_pos >> 3
            bit_off = bit_pos & 7
            take = min(rem, 8 - bit_off)
            out[byte_i] |= (cur & ((1 << take) - 1)) << bit_off
            cur >>= take
            bit_pos += take
            rem -= take
    return bytes(out)


def _unpack_var_bits(data: bytes, bit_widths: np.ndarray) -> np.ndarray:
    n = len(bit_widths)
    out = np.zeros(n, dtype=np.int64)
    bit_pos = 0
    for i, bw in enumerate(bit_widths.tolist()):
        if bw == 0:
            continue
        rem = bw
        val = 0
        shift = 0
        while rem > 0:
            byte_i = bit_pos >> 3
            bit_off = bit_pos & 7
            take = min(rem, 8 - bit_off)
            chunk = (data[byte_i] >> bit_off) & ((1 << take) - 1)
            val |= chunk << shift
            shift += take
            bit_pos += take
            rem -= take
        out[i] = val
    return out


def write_omp_indices_v2(
    f,
    idx: np.ndarray,
    pool_size: int,
    pos_in_pool: Optional[np.ndarray] = None,
    force_mode: Optional[int] = None,
) -> int:
    idx = np.ascontiguousarray(idx, dtype=np.int64)
    n = len(idx)
    if n == 0:
        f.write(struct.pack("<B", 0))
        return 0

    bits = max(1, int(np.ceil(np.log2(max(2, pool_size)))))
    candidates = []

    if force_mode is None or force_mode == 0:
        candidates.append((0, pack_bits(idx.astype(np.uint32), bits)))

    if force_mode is None or force_mode == 1:
        n_bytes = (bits + 7) // 8
        buf1 = io.BytesIO()
        buf1.write(struct.pack("<B", n_bytes))
        idx_u32 = idx.astype(np.uint32)
        for b in range(n_bytes):
            enc = encode_rans_u8_bytes(((idx_u32 >> (8 * b)) & 0xFF).astype(np.uint8))
            buf1.write(struct.pack("<I", len(enc)))
            buf1.write(enc)
        candidates.append((1, buf1.getvalue()))

    if (force_mode is None or force_mode == 2) and pos_in_pool is not None:
        delta = np.ascontiguousarray(pos_in_pool, dtype=np.int64) - idx
        if np.all(delta >= 1):
            cls = np.floor(np.log2(delta)).astype(np.uint8)
            sfx = delta - (1 << cls.astype(np.int64))
            enc_cls = encode_rans_u8_bytes(cls)
            sfx_bytes = _pack_var_bits(sfx, cls)
            buf2 = io.BytesIO()
            buf2.write(struct.pack("<II", len(enc_cls), len(sfx_bytes)))
            buf2.write(enc_cls)
            buf2.write(sfx_bytes)
            candidates.append((2, buf2.getvalue()))

    best_mode, best_bytes = min(candidates, key=lambda x: len(x[1]))
    f.write(struct.pack("<B", best_mode))
    f.write(best_bytes)
    return best_mode


def read_omp_indices_v2(
    f,
    n: int,
    pool_size: int,
    pos_in_pool: Optional[np.ndarray] = None,
) -> np.ndarray:
    mode = struct.unpack("<B", f.read(1))[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    bits = max(1, int(np.ceil(np.log2(max(2, pool_size)))))

    if mode == 0:
        n_bytes = (n * bits + 7) // 8
        return unpack_bits(f.read(n_bytes), n, bits).astype(np.int32)
    elif mode == 1:
        n_bytes = struct.unpack("<B", f.read(1))[0]
        res = np.zeros(n, dtype=np.uint32)
        for b in range(n_bytes):
            blen = struct.unpack("<I", f.read(4))[0]
            dec = decode_rans_u8_bytes(io.BytesIO(f.read(blen)), n).astype(np.uint32)
            res |= dec << (8 * b)
        return res.astype(np.int32)
    elif mode == 2:
        assert pos_in_pool is not None
        len_cls, len_sfx = struct.unpack("<II", f.read(8))
        cls = decode_rans_u8_bytes(io.BytesIO(f.read(len_cls)), n)
        sfx = _unpack_var_bits(f.read(len_sfx), cls)
        delta = (1 << cls.astype(np.int64)) + sfx
        return (np.ascontiguousarray(pos_in_pool, dtype=np.int64) - delta).astype(np.int32)
    else:
        raise ValueError(f"Unknown omp_indices_v2 mode {mode}")


def _quantize_coef_slot(coef_f32: np.ndarray, slot: int) -> Tuple[np.ndarray, float, float, np.ndarray]:
    levels = 24 if slot < 2 else (16 if slot < 6 else 12)
    lo = float(np.percentile(coef_f32, 0.2))
    hi = float(np.percentile(coef_f32, 99.8))
    if hi <= lo:
        hi = lo + 1e-6
    step = (hi - lo) / (levels - 1)
    q = np.clip(np.round((coef_f32 - lo) / step), 0, levels - 1).astype(np.uint8)
    rec = (lo + q.astype(np.float32) * step).astype(np.float32)
    return q, lo, hi, rec


def _compute_pool_norms(ext_bank_u16: Optional[np.ndarray], tgt_u16: np.ndarray, chunk: int = 4096) -> np.ndarray:
    N = tgt_u16.shape[0]
    M = 0 if ext_bank_u16 is None else ext_bank_u16.shape[0]
    norms = np.empty(M + N, dtype=np.float32)
    if ext_bank_u16 is not None:
        for c0 in range(0, M, chunk):
            c1 = min(c0 + chunk, M)
            x_c = _bf16_u16_to_f32(ext_bank_u16[c0:c1])
            norms[c0:c1] = np.maximum(np.linalg.norm(x_c, axis=1), 1e-8).astype(np.float32)
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        x_c = _bf16_u16_to_f32(tgt_u16[c0:c1])
        norms[M + c0 : M + c1] = np.maximum(np.linalg.norm(x_c, axis=1), 1e-8).astype(np.float32)
    return norms


def _fetch_unit_pool_rows(
    idxs: np.ndarray,
    M: int,
    ext_bank_u16: Optional[np.ndarray],
    tgt_u16: np.ndarray,
    pool_norms: np.ndarray,
) -> np.ndarray:
    """Fetch unit-normalized float32 rows for indices in [0, M+N) without copying full pool."""
    D = tgt_u16.shape[1]
    out = np.empty((len(idxs), D), dtype=np.float32)
    m_ext = idxs < M
    if np.any(m_ext):
        assert ext_bank_u16 is not None
        e_idx = idxs[m_ext]
        out[m_ext] = _bf16_u16_to_f32(ext_bank_u16[e_idx]) / pool_norms[e_idx][:, None]
    m_tgt = ~m_ext
    if np.any(m_tgt):
        t_idx = idxs[m_tgt] - M
        out[m_tgt] = _bf16_u16_to_f32(tgt_u16[t_idx]) / pool_norms[M + t_idx][:, None]
    return out


def _reconstruct_mu_slice(
    c0: int,
    c1: int,
    D: int,
    M: int,
    k_u8: np.ndarray,
    row_edge_start: np.ndarray,
    cat_idx: np.ndarray,
    cat_coef_rec: np.ndarray,
    ext_bank_u16: Optional[np.ndarray],
    tgt_u16: np.ndarray,
    pool_norms: np.ndarray,
) -> np.ndarray:
    mu_c = np.zeros((c1 - c0, D), dtype=np.float32)
    s_start = int(row_edge_start[c0])
    s_end = int(row_edge_start[c1 - 1] + k_u8[c1 - 1])
    if s_end > s_start:
        sub_idx = cat_idx[s_start:s_end]
        uniq_idx, inv = np.unique(sub_idx, return_inverse=True)
        u_vecs = _fetch_unit_pool_rows(uniq_idx, M, ext_bank_u16, tgt_u16, pool_norms)
        for r, i in enumerate(range(c0, c1)):
            ki = int(k_u8[i])
            if ki > 0:
                off0 = int(row_edge_start[i]) - s_start
                u_pos = inv[off0 : off0 + ki]
                coefs = cat_coef_rec[row_edge_start[i] : row_edge_start[i] + ki]
                mu_c[r] = (coefs[:, None] * u_vecs[u_pos]).sum(axis=0)
    return mu_c


def write_cdf_matrix_adapt(
    f,
    target_u16: np.ndarray,
    k_arr: np.ndarray,
    cat_idx: np.ndarray,
    cat_pos: np.ndarray,
    cat_slots: np.ndarray,
    cat_coef_f32: np.ndarray,
    ext_bank_u16: Optional[np.ndarray],
    block_size: int,
    K_max: int,
    b_het_f16: Optional[np.ndarray] = None,
    het_srcs_f32: Optional[List[np.ndarray]] = None,
) -> dict:
    """
    Mode 4 adaptive causal OMP + CDF matrix encoder (Streaming Low-RAM).
    Peak temporary extra RAM < 32 MiB even for embed_tokens [248320, 1024].
    """
    N, D = target_u16.shape
    M = 0 if ext_bank_u16 is None else ext_bank_u16.shape[0]
    pool_size = M + N
    has_het = 1 if (b_het_f16 is not None and het_srcs_f32 is not None) else 0

    f.write(struct.pack("<IIIIBB", N, D, M, block_size, K_max, has_het))

    k_u8 = np.ascontiguousarray(k_arr, dtype=np.uint8)
    enc_k = encode_rans_u8_bytes(k_u8)
    f.write(struct.pack("<I", len(enc_k)))
    f.write(enc_k)

    n_edges = len(cat_idx)
    f.write(struct.pack("<I", n_edges))
    ptr_mode = write_omp_indices_v2(f, cat_idx, pool_size=pool_size, pos_in_pool=cat_pos)

    cat_coef_rec = np.zeros(n_edges, dtype=np.float32)
    slot_mask_bits = 0
    slot_blobs = []
    for s in range(K_max):
        m = cat_slots == s
        if not np.any(m):
            continue
        slot_mask_bits |= 1 << s
        q, lo, hi, rec = _quantize_coef_slot(cat_coef_f32[m], s)
        cat_coef_rec[m] = rec
        slot_blobs.append((lo, hi, encode_rans_u8_bytes(q)))

    f.write(struct.pack("<H", slot_mask_bits))
    for lo, hi, enc_q in slot_blobs:
        f.write(struct.pack("<ffI", lo, hi, len(enc_q)))
        f.write(enc_q)

    row_edge_start = np.zeros(N, dtype=np.int64)
    cur = 0
    for i in range(N):
        row_edge_start[i] = cur
        cur += int(k_u8[i])
    assert cur == n_edges

    pool_norms = _compute_pool_norms(ext_bank_u16, target_u16, chunk=4096)

    # Streaming 4 passes (chunk=4096)
    chunk = 4096
    row_s = np.empty(N, dtype=np.float32)
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        x_c = _bf16_u16_to_f32(target_u16[c0:c1])
        mu_c = _reconstruct_mu_slice(
            c0, c1, D, M, k_u8, row_edge_start, cat_idx, cat_coef_rec, ext_bank_u16, target_u16, pool_norms
        )
        row_s[c0:c1] = np.mean(np.abs(x_c - mu_c), axis=1)
    row_s_rec = write_quant_1d(f, row_s, 255, 0.0, True)

    col_sum = np.zeros(D, dtype=np.float64)
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        x_c = _bf16_u16_to_f32(target_u16[c0:c1])
        mu_c = _reconstruct_mu_slice(
            c0, c1, D, M, k_u8, row_edge_start, cat_idx, cat_coef_rec, ext_bank_u16, target_u16, pool_norms
        )
        rs = np.maximum(row_s_rec[c0:c1, None], 1e-8)
        col_sum += np.sum(np.abs(x_c - mu_c) / rs, axis=0)
    col_s = (col_sum / N).astype(np.float32)
    col_s_rec = write_quant_1d(f, col_s, 255, 0.0, True)

    b_het_arr = None
    if has_het:
        b_het_arr = np.ascontiguousarray(b_het_f16, dtype=np.float16)
        f.write(struct.pack("<B", len(b_het_arr)))
        f.write(b_het_arr.tobytes())

    z_parts = []
    step_sample = max(1, (N * D) // 1_500_000)
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        x_c = _bf16_u16_to_f32(target_u16[c0:c1])
        mu_c = _reconstruct_mu_slice(
            c0, c1, D, M, k_u8, row_edge_start, cat_idx, cat_coef_rec, ext_bank_u16, target_u16, pool_norms
        )
        sig_c = np.maximum(row_s_rec[c0:c1, None] * col_s_rec[None, :], 1e-8).astype(np.float32)
        if has_het:
            sig_c = apply_het_scale_cpu(sig_c, [s[c0:c1] for s in het_srcs_f32], b_het_arr)
        z_parts.append(((x_c - mu_c) / sig_c).ravel()[::step_sample])

    z_sample = np.concatenate(z_parts)
    lut_f32 = build_emp_lut_f32(z_sample, alpha=0.001).astype(np.float32)
    f.write(lut_f32.tobytes())
    lut_y = np.ascontiguousarray(lut_f32.astype(np.float64), dtype=np.float64)

    n_blocks = (N + block_size - 1) // block_size
    total_payload = 0
    for b0 in range(0, N, block_size):
        b1 = min(b0 + block_size, N)
        mu_b = _reconstruct_mu_slice(
            b0, b1, D, M, k_u8, row_edge_start, cat_idx, cat_coef_rec, ext_bank_u16, target_u16, pool_norms
        )
        sig_b = np.maximum(row_s_rec[b0:b1, None] * col_s_rec[None, :], 1e-8).astype(np.float32)
        if has_het:
            sig_b = apply_het_scale_cpu(sig_b, [s[b0:b1] for s in het_srcs_f32], b_het_arr)
        pay = cdf_encode_bytes(target_u16[b0:b1], mu_b, sig_b, lut_y)
        f.write(struct.pack("<I", len(pay)))
        f.write(pay)
        total_payload += 4 + len(pay)

    return {
        "N": N,
        "D": D,
        "M": M,
        "n_edges": n_edges,
        "ptr_mode": ptr_mode,
        "n_blocks": n_blocks,
        "payload_bytes": total_payload,
    }


def read_cdf_matrix_adapt(
    f,
    ext_bank_u16: Optional[np.ndarray] = None,
    het_srcs_f32: Optional[List[np.ndarray]] = None,
) -> np.ndarray:
    N, D, M, block_size, K_max, has_het = struct.unpack("<IIIIBB", f.read(18))
    if M > 0:
        assert ext_bank_u16 is not None and ext_bank_u16.shape == (M, D)

    len_k = struct.unpack("<I", f.read(4))[0]
    k_u8 = decode_rans_u8_bytes(io.BytesIO(f.read(len_k)), N)

    n_edges = struct.unpack("<I", f.read(4))[0]
    cat_pos = np.empty(n_edges, dtype=np.int32)
    row_edge_start = np.zeros(N, dtype=np.int64)
    cur = 0
    for i in range(N):
        row_edge_start[i] = cur
        ki = int(k_u8[i])
        if ki > 0:
            cat_pos[cur : cur + ki] = M + i
            cur += ki
    assert cur == n_edges

    cat_idx = read_omp_indices_v2(f, n_edges, pool_size=M + N, pos_in_pool=cat_pos)

    slot_mask_bits = struct.unpack("<H", f.read(2))[0]
    cat_slots = np.empty(n_edges, dtype=np.uint8)
    cur = 0
    for i in range(N):
        ki = int(k_u8[i])
        if ki > 0:
            cat_slots[cur : cur + ki] = np.arange(ki, dtype=np.uint8)
            cur += ki

    cat_coef_rec = np.zeros(n_edges, dtype=np.float32)
    for s in range(K_max):
        if not (slot_mask_bits & (1 << s)):
            continue
        levels = 24 if s < 2 else (16 if s < 6 else 12)
        lo, hi, len_q = struct.unpack("<ffI", f.read(12))
        q = decode_rans_u8_bytes(io.BytesIO(f.read(len_q)), int((cat_slots == s).sum()))
        step = (hi - lo) / (levels - 1)
        cat_coef_rec[cat_slots == s] = (lo + q.astype(np.float32) * step).astype(np.float32)

    row_s_rec = read_quant_1d(f, N, True)
    col_s_rec = read_quant_1d(f, D, True)

    b_het_arr = None
    if has_het:
        n_het = struct.unpack("<B", f.read(1))[0]
        b_het_arr = np.frombuffer(f.read(n_het * 2), dtype=np.float16).copy()
        assert het_srcs_f32 is not None

    lut_y = np.ascontiguousarray(
        np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64),
        dtype=np.float64,
    )

    pool_norms = np.ones(M + N, dtype=np.float32)
    if ext_bank_u16 is not None:
        for c0 in range(0, M, 4096):
            c1 = min(c0 + 4096, M)
            x_c = _bf16_u16_to_f32(ext_bank_u16[c0:c1])
            pool_norms[c0:c1] = np.maximum(np.linalg.norm(x_c, axis=1), 1e-8).astype(np.float32)

    out_u16 = np.empty((N, D), dtype=np.uint16)
    for b0 in range(0, N, block_size):
        b1 = min(b0 + block_size, N)
        bs = b1 - b0
        mu_b = _reconstruct_mu_slice(
            b0, b1, D, M, k_u8, row_edge_start, cat_idx, cat_coef_rec, ext_bank_u16, out_u16, pool_norms
        )
        sig_b = np.maximum(row_s_rec[b0:b1, None] * col_s_rec[None, :], 1e-8).astype(np.float32)
        if has_het:
            sig_b = apply_het_scale_cpu(sig_b, [s[b0:b1] for s in het_srcs_f32], b_het_arr)
        plen = struct.unpack("<I", f.read(4))[0]
        u16_b = cdf_decode_u16(f.read(plen), (bs, D), mu_b, sig_b, lut_y)
        out_u16[b0:b1] = u16_b
        blk_f32 = _bf16_u16_to_f32(u16_b)
        pool_norms[M + b0 : M + b1] = np.maximum(np.linalg.norm(blk_f32, axis=1), 1e-8).astype(np.float32)

    return out_u16


def _fetch_raw_pool_rows(
    idxs: np.ndarray,
    M: int,
    ext_bank_u16: Optional[np.ndarray],
    tgt_u16: np.ndarray,
) -> np.ndarray:
    """Fetch raw float32 rows for indices in [0, M+N) without unit normalization."""
    D = tgt_u16.shape[1]
    out = np.empty((len(idxs), D), dtype=np.float32)
    m_ext = idxs < M
    if np.any(m_ext):
        assert ext_bank_u16 is not None
        out[m_ext] = _bf16_u16_to_f32(ext_bank_u16[idxs[m_ext]])
    m_tgt = ~m_ext
    if np.any(m_tgt):
        out[m_tgt] = _bf16_u16_to_f32(tgt_u16[idxs[m_tgt] - M])
    return out


def write_cdf_matrix_unified(
    f,
    target_u16: np.ndarray,
    parent_f32s: List[np.ndarray],
    ext_bank_u16: Optional[np.ndarray],
    lut_id: int,
    lut_f64: np.ndarray,
    block_size: int,
    K_max: int,
    k_arr: np.ndarray,
    w_par_raw: Optional[np.ndarray],
    cat_idx: np.ndarray,
    cat_pos: np.ndarray,
    cat_slots: np.ndarray,
    cat_coef_f32: np.ndarray,
    use_het: bool = True,
) -> np.ndarray:
    """
    Mode 9 unified causal OLS-OMP + DAG parents + Sinkhorn + shared LUT encoder.
    Uses raw pool rows (no L2 normalization) to match joint OLS-OMP exactly.
    """
    N, D = target_u16.shape
    M = 0 if ext_bank_u16 is None else ext_bank_u16.shape[0]
    S = len(parent_f32s)
    pool_size = M + N

    f.write(struct.pack("<IIIIBBB", N, D, M, block_size, K_max, lut_id, S))

    k_u8 = np.ascontiguousarray(k_arr, dtype=np.uint8)
    enc_k = encode_rans_u8_bytes(k_u8)
    f.write(struct.pack("<I", len(enc_k)))
    f.write(enc_k)

    n_edges = len(cat_idx)
    f.write(struct.pack("<I", n_edges))
    write_omp_indices_v2(f, cat_idx, pool_size=pool_size, pos_in_pool=cat_pos)

    w_par_q = np.zeros((N, S), dtype=np.float32)
    if S > 0:
        assert w_par_raw is not None and w_par_raw.shape == (N, S)
        for j in range(S):
            w_par_q[:, j] = write_quant_1d(f, w_par_raw[:, j].astype(np.float32), levels=24, clip_p=0.1, is_log2=False)

    cat_coef_rec = np.zeros(n_edges, dtype=np.float32)
    slot_mask_bits = 0
    for s in range(K_max):
        if np.any(cat_slots == s):
            slot_mask_bits |= 1 << s
    f.write(struct.pack("<H", slot_mask_bits))
    for s in range(K_max):
        m = cat_slots == s
        if not np.any(m):
            continue
        levels = 24 if s < 4 else 16
        cat_coef_rec[m] = write_quant_1d(f, cat_coef_f32[m].astype(np.float32), levels=levels, clip_p=0.1, is_log2=False)

    # Exact CPU float32 reconstruction
    mu = np.zeros((N, D), dtype=np.float32)
    for j in range(S):
        mu += w_par_q[:, j : j + 1] * parent_f32s[j]

    cur = 0
    for i in range(N):
        ki = int(k_u8[i])
        if ki > 0:
            idxs = cat_idx[cur : cur + ki]
            cs = cat_coef_rec[cur : cur + ki]
            mu[i] += (cs[:, None] * _fetch_raw_pool_rows(idxs, M, ext_bank_u16, target_u16)).sum(axis=0)
            cur += ki
    assert cur == n_edges

    tgt_f32 = _bf16_u16_to_f32(target_u16)
    res = tgt_f32 - mu
    sr, sc = sinkhorn_l1(np.maximum(np.abs(res), 1e-12), iters=4)
    sr_q = write_quant_1d(f, sr, levels=24, clip_p=0.2, is_log2=True)
    sc_q = write_quant_1d(f, sc, levels=24, clip_p=0.2, is_log2=True)
    sig = np.maximum(sr_q[:, None] * sc_q[None, :], 1e-7).astype(np.float32)

    has_het = 0
    if S > 0 and use_het:
        feats = [
            np.log(np.maximum(np.abs(s) / np.maximum(np.abs(s).mean(axis=1, keepdims=True), 1e-8), 0.05))
            for s in parent_f32s
        ]
        y_log = np.log(np.maximum(np.abs(res) / sig, 0.05)).ravel()[::8]
        X_het = np.stack([ft.ravel()[::8] for ft in feats] + [np.ones_like(y_log)], axis=1)
        b_het = np.linalg.lstsq(X_het, y_log, rcond=None)[0].astype(np.float16)
        sig_het = apply_het_scale_cpu(sig, parent_f32s, b_het)
        # Keep het only if it improves Laplace NLL: mean(log(sig) + |res|/sig)
        nll_base = float(np.mean(np.log(sig) + np.abs(res) / sig))
        nll_het = float(np.mean(np.log(sig_het) + np.abs(res) / sig_het))
        if nll_het < nll_base:
            has_het = 1
            sig = sig_het
            f.write(struct.pack("<BB", 1, len(b_het)))
            f.write(b_het.tobytes())
    if has_het == 0:
        f.write(struct.pack("<B", 0))

    lut_y = np.ascontiguousarray(lut_f64, dtype=np.float64)
    for b0 in range(0, N, block_size):
        b1 = min(b0 + block_size, N)
        pay = cdf_encode_bytes(target_u16[b0:b1], mu[b0:b1], sig[b0:b1], lut_y)
        f.write(struct.pack("<I", len(pay)))
        f.write(pay)

    return np.ascontiguousarray(target_u16)


def read_cdf_matrix_unified(
    f,
    parent_f32s: List[np.ndarray],
    ext_bank_u16: Optional[np.ndarray],
    luts: List[np.ndarray],
) -> np.ndarray:
    N, D, M, block_size, K_max, lut_id, S = struct.unpack("<IIIIBBB", f.read(19))
    assert len(parent_f32s) == S
    if M > 0:
        assert ext_bank_u16 is not None and ext_bank_u16.shape == (M, D)

    len_k = struct.unpack("<I", f.read(4))[0]
    k_u8 = decode_rans_u8_bytes(io.BytesIO(f.read(len_k)), N)

    n_edges = struct.unpack("<I", f.read(4))[0]
    cat_pos = np.empty(n_edges, dtype=np.int32)
    row_edge_start = np.zeros(N, dtype=np.int64)
    cur = 0
    for i in range(N):
        row_edge_start[i] = cur
        ki = int(k_u8[i])
        if ki > 0:
            cat_pos[cur : cur + ki] = M + i
            cur += ki
    assert cur == n_edges

    cat_idx = read_omp_indices_v2(f, n_edges, pool_size=M + N, pos_in_pool=cat_pos)

    w_par_q = np.zeros((N, S), dtype=np.float32)
    for j in range(S):
        w_par_q[:, j] = read_quant_1d(f, N, is_log2=False)

    slot_mask_bits = struct.unpack("<H", f.read(2))[0]
    cat_slots = np.empty(n_edges, dtype=np.uint8)
    cur = 0
    for i in range(N):
        ki = int(k_u8[i])
        if ki > 0:
            cat_slots[cur : cur + ki] = np.arange(ki, dtype=np.uint8)
            cur += ki

    cat_coef_rec = np.zeros(n_edges, dtype=np.float32)
    for s in range(K_max):
        if not (slot_mask_bits & (1 << s)):
            continue
        cnt_s = int((cat_slots == s).sum())
        cat_coef_rec[cat_slots == s] = read_quant_1d(f, cnt_s, is_log2=False)

    sr_q = read_quant_1d(f, N, is_log2=True)
    sc_q = read_quant_1d(f, D, is_log2=True)
    sig = np.maximum(sr_q[:, None] * sc_q[None, :], 1e-7).astype(np.float32)

    has_het = struct.unpack("<B", f.read(1))[0]
    if has_het:
        n_het = struct.unpack("<B", f.read(1))[0]
        b_het = np.frombuffer(f.read(n_het * 2), dtype=np.float16).copy()
        sig = apply_het_scale_cpu(sig, parent_f32s, b_het)

    mu_par = np.zeros((N, D), dtype=np.float32)
    for j in range(S):
        mu_par += w_par_q[:, j : j + 1] * parent_f32s[j]

    lut_y = np.ascontiguousarray(luts[lut_id], dtype=np.float64)
    out_u16 = np.empty((N, D), dtype=np.uint16)
    for b0 in range(0, N, block_size):
        b1 = min(b0 + block_size, N)
        bs = b1 - b0
        mu_b = mu_par[b0:b1].copy()
        for r, i in enumerate(range(b0, b1)):
            ki = int(k_u8[i])
            if ki > 0:
                s0 = int(row_edge_start[i])
                idxs = cat_idx[s0 : s0 + ki]
                cs = cat_coef_rec[s0 : s0 + ki]
                mu_b[r] += (cs[:, None] * _fetch_raw_pool_rows(idxs, M, ext_bank_u16, out_u16)).sum(axis=0)
        plen = struct.unpack("<I", f.read(4))[0]
        out_u16[b0:b1] = cdf_decode_u16(f.read(plen), (bs, D), mu_b, sig[b0:b1], lut_y)

    return out_u16


def write_small_group(f, named_tensors: List[Tuple[str, np.ndarray]]) -> None:
    meta_lines = []
    flats = []
    for name, arr in named_tensors:
        shp_str = "x".join(map(str, arr.shape))
        meta_lines.append(f"{name}|{shp_str}")
        flats.append(np.ascontiguousarray(arr, dtype=np.uint16).ravel())
    meta_zlib = zlib.compress("\n".join(meta_lines).encode("utf-8"), level=9)
    concat = np.concatenate(flats) if flats else np.zeros(0, dtype=np.uint16)
    f.write(struct.pack("<II", len(named_tensors), len(meta_zlib)))
    f.write(meta_zlib)
    write_joint_u16_rans(f, concat)


def read_small_group(f) -> List[Tuple[str, np.ndarray]]:
    n_tensors, meta_len = struct.unpack("<II", f.read(8))
    meta_raw = zlib.decompress(f.read(meta_len)).decode("utf-8")
    specs = []
    total_n = 0
    for line in meta_raw.split("\n"):
        if not line:
            continue
        name, shp_str = line.split("|")
        shp = tuple(int(x) for x in shp_str.split("x"))
        cnt = int(np.prod(shp))
        specs.append((name, shp, cnt))
        total_n += cnt
    assert len(specs) == n_tensors
    concat = read_joint_u16_rans(f, (total_n,))
    out = []
    ptr = 0
    for name, shp, cnt in specs:
        out.append((name, concat[ptr : ptr + cnt].reshape(shp).copy()))
        ptr += cnt
    return out


def _selftest():
    rng = np.random.default_rng(123)
    print("Testing write_omp_indices_v2 / read_omp_indices_v2 (modes 0, 1, 2)...")
    n = 1000
    pos = np.arange(500, 500 + n, dtype=np.int32)
    idx = pos - rng.integers(1, 450, size=n, dtype=np.int32)
    for m in [0, 1, 2]:
        buf = io.BytesIO()
        assert write_omp_indices_v2(buf, idx, pool_size=2000, pos_in_pool=pos, force_mode=m) == m
        buf.seek(0)
        assert np.array_equal(idx, read_omp_indices_v2(buf, n, pool_size=2000, pos_in_pool=pos))
    print("  indices_v2 PASS")

    print("Testing write_cdf_matrix_adapt / read_cdf_matrix_adapt (has_het=0 & 1, ext & no-ext)...")
    N, D, M, B, K_max = 64, 128, 32, 16, 8
    ext_f32 = rng.normal(0, 0.02, size=(M, D)).astype(np.float32)
    ext_u16 = (ext_f32.view(np.uint32) >> 16).astype(np.uint16)
    tgt_f32 = rng.normal(0, 0.02, size=(N, D)).astype(np.float32)
    tgt_u16 = (tgt_f32.view(np.uint32) >> 16).astype(np.uint16)
    het_src = [rng.normal(0, 0.02, size=(N, D)).astype(np.float32)]
    b_het = np.array([0.15, 0.05], dtype=np.float16)

    for use_ext, use_het in [(True, False), (False, False), (True, True)]:
        M_cur = M if use_ext else 0
        k_arr = np.zeros(N, dtype=np.uint8)
        k_arr[B:] = rng.integers(0, K_max + 1, size=N - B, dtype=np.uint8)
        idxs, poss, slots, coefs = [], [], [], []
        for i in range(N):
            ki = int(k_arr[i])
            if ki > 0:
                c_idx = rng.choice(M_cur + (i // B) * B, size=ki, replace=False).astype(np.int32)
                idxs.append(c_idx)
                poss.append(np.full(ki, M_cur + i, dtype=np.int32))
                slots.append(np.arange(ki, dtype=np.uint8))
                coefs.append(rng.normal(0, 0.1, size=ki).astype(np.float32))
        buf = io.BytesIO()
        write_cdf_matrix_adapt(
            buf,
            tgt_u16,
            k_arr,
            np.concatenate(idxs),
            np.concatenate(poss),
            np.concatenate(slots),
            np.concatenate(coefs),
            ext_u16 if use_ext else None,
            B,
            K_max,
            b_het_f16=b_het if use_het else None,
            het_srcs_f32=het_src if use_het else None,
        )
        end_pos = buf.tell()
        buf.seek(0)
        dec_u16 = read_cdf_matrix_adapt(
            buf,
            ext_bank_u16=ext_u16 if use_ext else None,
            het_srcs_f32=het_src if use_het else None,
        )
        assert buf.tell() == end_pos
        assert np.array_equal(tgt_u16, dec_u16)
    print("  cdf_matrix_adapt PASS")

    print("Testing write_small_group / read_small_group...")
    tlist = [
        ("norm1.weight", rng.integers(0, 65535, size=(1024,), dtype=np.uint16)),
        ("norm2.weight", rng.integers(0, 65535, size=(32, 64), dtype=np.uint16)),
    ]
    buf = io.BytesIO()
    write_small_group(buf, tlist)
    end_pos = buf.tell()
    buf.seek(0)
    dec_list = read_small_group(buf)
    assert buf.tell() == end_pos
    for (n1, a1), (n2, a2) in zip(tlist, dec_list):
        assert n1 == n2 and np.array_equal(a1, a2)
    print("  small_group PASS")

    print("Testing write_cdf_matrix_unified / read_cdf_matrix_unified...")
    shared_lut = build_emp_lut_f32(rng.normal(0, 1, size=50000), alpha=0.001).astype(np.float32).astype(np.float64)
    luts = [shared_lut]
    for S_cur, use_ext, use_het in [(0, True, False), (2, True, True), (1, False, True)]:
        M_cur = M if use_ext else 0
        pars = [rng.normal(0, 0.02, size=(N, D)).astype(np.float32) for _ in range(S_cur)]
        w_par = rng.normal(0, 0.2, size=(N, S_cur)).astype(np.float32) if S_cur > 0 else None
        k_arr = np.zeros(N, dtype=np.uint8)
        k_arr[B:] = rng.integers(0, K_max + 1, size=N - B, dtype=np.uint8)
        idxs, poss, slots, coefs = [], [], [], []
        for i in range(N):
            ki = int(k_arr[i])
            if ki > 0:
                c_idx = rng.choice(M_cur + (i // B) * B, size=ki, replace=False).astype(np.int32)
                idxs.append(c_idx)
                poss.append(np.full(ki, M_cur + i, dtype=np.int32))
                slots.append(np.arange(ki, dtype=np.uint8))
                coefs.append(rng.normal(0, 0.1, size=ki).astype(np.float32))
        buf = io.BytesIO()
        write_cdf_matrix_unified(
            buf,
            tgt_u16,
            pars,
            ext_u16 if use_ext else None,
            0,
            shared_lut,
            B,
            K_max,
            k_arr,
            w_par,
            np.concatenate(idxs),
            np.concatenate(poss),
            np.concatenate(slots),
            np.concatenate(coefs),
            use_het=use_het,
        )
        end_pos = buf.tell()
        buf.seek(0)
        dec_u16 = read_cdf_matrix_unified(buf, pars, ext_u16 if use_ext else None, luts)
        assert buf.tell() == end_pos
        assert np.array_equal(tgt_u16, dec_u16)
    print("  cdf_matrix_unified PASS")
    print("ALL p19_codec_core SELFTESTS PASSED!")


if __name__ == "__main__":
    _selftest()
