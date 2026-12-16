#!/usr/bin/env python3
"""
Phase 20 Standalone Codec Core (AM20 v2).
Adds:
  - StreamCdfEncoder / StreamCdfDecoder backed by libfast_cdf_coder_v2.so (with even_bias)
  - write_sorted_omp_edges / read_sorted_omp_edges (descending gap delta_class_sfx -> log2(k!) savings)
  - build_block_chol & update_running_cov for zero-overhead 2D Column-Cholesky
  - write_cdf_matrix_v20 / read_cdf_matrix_v20 (rec_type=11)
"""
from __future__ import annotations

import ctypes
import io
import os
import struct
import sys
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p18_codec_core import (
    N_LUT,
    ORD_EDGES,
    Z_MAX,
    apply_het_scale_cpu,
    bf16_to_ord,
    build_emp_lut_f32,
    decode_rans_u8_bytes,
    encode_rans_u8_bytes,
    ord_to_bf16,
    read_quant_1d,
    sinkhorn_l1,
    write_quant_1d,
)
from p19_codec_core import _pack_var_bits, _unpack_var_bits

_DIR = os.path.dirname(os.path.abspath(__file__))
_LIB_V2_PATH = os.path.join(_DIR, "libfast_cdf_coder_v2.so")
_cdf_v2 = ctypes.CDLL(_LIB_V2_PATH)


class _RcEncState(ctypes.Structure):
    _fields_ = [
        ("low", ctypes.c_uint64),
        ("range", ctypes.c_uint64),
        ("out_buf", ctypes.POINTER(ctypes.c_uint8)),
        ("out_cap", ctypes.c_size_t),
        ("out_pos", ctypes.c_size_t),
    ]


class _RcDecState(ctypes.Structure):
    _fields_ = [
        ("low", ctypes.c_uint64),
        ("range", ctypes.c_uint64),
        ("code", ctypes.c_uint64),
        ("in_buf", ctypes.POINTER(ctypes.c_uint8)),
        ("in_len", ctypes.c_size_t),
        ("in_pos", ctypes.c_size_t),
    ]


_cdf_v2.rc_enc_init.argtypes = [ctypes.POINTER(_RcEncState), ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
_cdf_v2.rc_enc_init.restype = None
_cdf_v2.rc_enc_push.argtypes = [
    ctypes.POINTER(_RcEncState),
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double,
]
_cdf_v2.rc_enc_push.restype = ctypes.c_int
_cdf_v2.rc_enc_finish.argtypes = [ctypes.POINTER(_RcEncState)]
_cdf_v2.rc_enc_finish.restype = ctypes.c_int64

_cdf_v2.rc_dec_init.argtypes = [ctypes.POINTER(_RcDecState), ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
_cdf_v2.rc_dec_init.restype = ctypes.c_int
_cdf_v2.rc_dec_pull.argtypes = [
    ctypes.POINTER(_RcDecState),
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_void_p,
]
_cdf_v2.rc_dec_pull.restype = ctypes.c_int


class StreamCdfEncoder:
    def __init__(self, cap_bytes: int):
        self.buf = np.empty(max(cap_bytes, 16384), dtype=np.uint8)
        self.st = _RcEncState()
        _cdf_v2.rc_enc_init(
            ctypes.byref(self.st),
            self.buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.buf.size,
        )

    def push(
        self, u16: np.ndarray, mu: np.ndarray, sig: np.ndarray, lut_f64: np.ndarray, even_bias: float = 0.0
    ) -> None:
        ord_true = np.ascontiguousarray(bf16_to_ord(u16).ravel(), dtype=np.uint16)
        n = ord_true.size
        if n == 0:
            return
        mu32 = np.ascontiguousarray(mu.ravel(), dtype=np.float32)
        sig32 = np.ascontiguousarray(np.maximum(sig.ravel(), 1e-7), dtype=np.float32)
        lut64 = np.ascontiguousarray(lut_f64, dtype=np.float64)
        rc = _cdf_v2.rc_enc_push(
            ctypes.byref(self.st),
            ord_true.ctypes.data,
            n,
            mu32.ctypes.data,
            sig32.ctypes.data,
            ORD_EDGES.ctypes.data,
            lut64.ctypes.data,
            N_LUT,
            Z_MAX,
            float(even_bias),
        )
        assert rc == 0, f"rc_enc_push overflow (cap={self.buf.size})"

    def finish(self) -> bytes:
        wb = int(_cdf_v2.rc_enc_finish(ctypes.byref(self.st)))
        assert wb > 0
        return self.buf[:wb].tobytes()


class StreamCdfDecoder:
    def __init__(self, payload: bytes):
        self.in_buf = np.frombuffer(payload, dtype=np.uint8)
        self.st = _RcDecState()
        rc = _cdf_v2.rc_dec_init(
            ctypes.byref(self.st),
            self.in_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            len(payload),
        )
        assert rc == 0

    def pull(
        self, shape: Tuple[int, ...], mu: np.ndarray, sig: np.ndarray, lut_f64: np.ndarray, even_bias: float = 0.0
    ) -> np.ndarray:
        n = int(np.prod(shape))
        if n == 0:
            return np.empty(shape, dtype=np.uint16)
        mu32 = np.ascontiguousarray(mu.ravel(), dtype=np.float32)
        sig32 = np.ascontiguousarray(np.maximum(sig.ravel(), 1e-7), dtype=np.float32)
        lut64 = np.ascontiguousarray(lut_f64, dtype=np.float64)
        dec_ord = np.empty(n, dtype=np.uint16)
        rc = _cdf_v2.rc_dec_pull(
            ctypes.byref(self.st),
            n,
            mu32.ctypes.data,
            sig32.ctypes.data,
            ORD_EDGES.ctypes.data,
            lut64.ctypes.data,
            N_LUT,
            Z_MAX,
            float(even_bias),
            dec_ord.ctypes.data,
        )
        assert rc == 0
        return ord_to_bf16(dec_ord).reshape(shape)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def build_block_chol(cov: np.ndarray, bc: int = 16, reg_mult: float = 5e-3) -> np.ndarray:
    D = cov.shape[0]
    diag_mean = float(np.mean(np.diag(cov)))
    reg = max(reg_mult * diag_mean, 1e-12)
    A = np.zeros((D, D), dtype=np.float32)
    for b0 in range(bc, D, bc):
        b1 = min(b0 + bc, D)
        C_pp = cov[:b0, :b0] + reg * np.eye(b0, dtype=np.float64)
        C_tp = cov[b0:b1, :b0]
        A[b0:b1, :b0] = np.linalg.solve(C_pp, C_tp.T).T.astype(np.float32)
    return A


def update_running_cov(cov: np.ndarray, x_f32: np.ndarray, normalize_rows: bool = True, chunk: int = 4096) -> int:
    n = x_f32.shape[0]
    for c0 in range(0, n, chunk):
        c1 = min(c0 + chunk, n)
        xb = x_f32[c0:c1].astype(np.float64)
        if normalize_rows:
            norms = np.maximum(np.linalg.norm(xb, axis=1, keepdims=True), 1e-8)
            xb = xb / norms
        cov += xb.T @ xb
    return n


def write_sorted_omp_edges(
    f,
    k_u8: np.ndarray,
    cat_idx: np.ndarray,
    cat_coef_f32: np.ndarray,
    M: int,
    row_offsets: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sort each row's OMP indices in descending order (idx_0 > idx_1 > ... > idx_{k-1}),
    encode positive gaps d_0 = (M + row_pos) - idx_0, d_j = idx_{j-1} - idx_j via delta_class_sfx,
    and encode all sorted coefficients with one write_quant_1d(levels=24).
    Returns (sorted_idx, sorted_coef_rec).
    """
    n_edges = int(len(cat_idx))
    f.write(struct.pack("<I", n_edges))
    if n_edges == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)

    sorted_idx = np.empty(n_edges, dtype=np.int32)
    sorted_coef = np.empty(n_edges, dtype=np.float32)
    deltas = np.empty(n_edges, dtype=np.int64)

    ptr = 0
    for r in range(len(k_u8)):
        kr = int(k_u8[r])
        if kr > 0:
            idxs = cat_idx[ptr : ptr + kr]
            coefs = cat_coef_f32[ptr : ptr + kr]
            ord_d = np.argsort(-idxs, kind="mergesort")
            s_idx = idxs[ord_d]
            sorted_idx[ptr : ptr + kr] = s_idx
            sorted_coef[ptr : ptr + kr] = coefs[ord_d]
            prev = M + (int(row_offsets[r]) if row_offsets is not None else r)
            for j in range(kr):
                x = int(s_idx[j])
                deltas[ptr + j] = prev - x
                prev = x
            ptr += kr
    assert ptr == n_edges
    assert np.all(deltas >= 1), f"Non-positive gap detected: min={deltas.min()}"

    cls = np.floor(np.log2(deltas)).astype(np.uint8)
    sfx = deltas - (1 << cls.astype(np.int64))
    enc_cls = encode_rans_u8_bytes(cls)
    sfx_bytes = _pack_var_bits(sfx, cls)
    f.write(struct.pack("<II", len(enc_cls), len(sfx_bytes)))
    f.write(enc_cls)
    f.write(sfx_bytes)

    sorted_coef_rec = write_quant_1d(f, sorted_coef, levels=24, clip_p=0.1, is_log2=False)
    return sorted_idx, sorted_coef_rec


def read_sorted_omp_edges(
    f,
    k_u8: np.ndarray,
    M: int,
    row_offsets: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n_edges = struct.unpack("<I", f.read(4))[0]
    if n_edges == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)

    len_cls, len_sfx = struct.unpack("<II", f.read(8))
    cls = decode_rans_u8_bytes(io.BytesIO(f.read(len_cls)), n_edges)
    sfx = _unpack_var_bits(f.read(len_sfx), cls)
    deltas = (1 << cls.astype(np.int64)) + sfx

    sorted_idx = np.empty(n_edges, dtype=np.int32)
    ptr = 0
    for r in range(len(k_u8)):
        kr = int(k_u8[r])
        if kr > 0:
            prev = M + (int(row_offsets[r]) if row_offsets is not None else r)
            for j in range(kr):
                prev -= int(deltas[ptr + j])
                sorted_idx[ptr + j] = prev
            ptr += kr
    assert ptr == n_edges

    sorted_coef_rec = read_quant_1d(f, n_edges, is_log2=False)
    return sorted_idx, sorted_coef_rec


def _fetch_raw_pool_rows(
    idxs: np.ndarray,
    M: int,
    ext_bank_u16: Optional[np.ndarray],
    tgt_u16: np.ndarray,
) -> np.ndarray:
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


def write_cdf_matrix_v20(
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
    col_chol_A: Optional[np.ndarray] = None,
    bc: int = 16,
    use_het: bool = True,
    fit_even_bias: bool = False,
) -> np.ndarray:
    """
    Mode 11 unified causal Row-OMP (SortedGaps) + DAG parents + Column-Cholesky +
    Sinkhorn + [parents, mu_omp, abs_energy] het + optional even_bias + streaming 64-bit CDF.
    """
    N, D = target_u16.shape
    M = 0 if ext_bank_u16 is None else ext_bank_u16.shape[0]
    S = len(parent_f32s)
    bc_eff = bc if col_chol_A is not None else 0

    even_bias_f16 = np.float16(0.0)
    has_eb = 0
    if fit_even_bias:
        p_even = float(np.mean((target_u16 & 1) == 0))
        if abs(p_even - 0.5) > 0.012:
            even_bias_f16 = np.float16(np.clip(p_even - 0.5, -0.15, 0.15))
            if float(even_bias_f16) != 0.0:
                has_eb = 1
    eb_val = float(even_bias_f16)
    bc_byte = (bc_eff & 0x7F) | (0x80 if has_eb else 0)

    f.write(struct.pack("<IIIIBBBB", N, D, M, block_size, K_max, lut_id, S, bc_byte))
    if has_eb:
        f.write(even_bias_f16.tobytes())

    k_u8 = np.ascontiguousarray(k_arr, dtype=np.uint8)
    enc_k = encode_rans_u8_bytes(k_u8)
    f.write(struct.pack("<I", len(enc_k)))
    f.write(enc_k)

    sorted_idx, sorted_coef_rec = write_sorted_omp_edges(f, k_u8, cat_idx, cat_coef_f32, M)
    n_edges = len(sorted_idx)

    w_par_q = np.zeros((N, S), dtype=np.float32)
    if S > 0:
        assert w_par_raw is not None and w_par_raw.shape == (N, S)
        for j in range(S):
            w_par_q[:, j] = write_quant_1d(f, w_par_raw[:, j].astype(np.float32), levels=24, clip_p=0.1, is_log2=False)

    mu_omp = np.zeros((N, D), dtype=np.float32)
    for j in range(S):
        mu_omp += w_par_q[:, j : j + 1] * parent_f32s[j]

    abs_energy = np.zeros((N, D), dtype=np.float32)
    cur = 0
    for i in range(N):
        ki = int(k_u8[i])
        if ki > 0:
            idxs = sorted_idx[cur : cur + ki]
            cs = sorted_coef_rec[cur : cur + ki]
            vecs = _fetch_raw_pool_rows(idxs, M, ext_bank_u16, target_u16)
            mu_omp[i] += (cs[:, None] * vecs).sum(axis=0)
            abs_energy[i] = (np.abs(cs)[:, None] * np.abs(vecs)).sum(axis=0)
            cur += ki
    assert cur == n_edges

    tgt_f32 = _bf16_u16_to_f32(target_u16)
    res_omp = tgt_f32 - mu_omp

    gamma_f16 = np.float16(0.0)
    mu_tot = mu_omp
    if col_chol_A is not None:
        mu_col_raw = res_omp @ col_chol_A.T
        denom = float((mu_col_raw * mu_col_raw).sum()) + 1e-12
        gamma_raw = float(np.clip((res_omp * mu_col_raw).sum() / denom, 0.0, 1.2))
        cand_f16 = np.float16(gamma_raw)
        g_val = float(cand_f16)
        if g_val >= 0.05:
            mu_cand = mu_omp + g_val * mu_col_raw
            if float(np.mean(np.abs(tgt_f32 - mu_cand))) < float(np.mean(np.abs(res_omp))) * 0.999:
                gamma_f16 = cand_f16
                mu_tot = mu_cand
        f.write(gamma_f16.tobytes())

    res_tot = tgt_f32 - mu_tot
    sr, sc = sinkhorn_l1(np.maximum(np.abs(res_tot), 1e-12), iters=4)
    sr_q = write_quant_1d(f, sr, levels=24, clip_p=0.2, is_log2=True)
    sc_q = write_quant_1d(f, sc, levels=24, clip_p=0.2, is_log2=True)
    sig = np.maximum(sr_q[:, None] * sc_q[None, :], 1e-7).astype(np.float32)

    het_srcs = list(parent_f32s)
    if n_edges > 0:
        het_srcs.extend([mu_omp, abs_energy])

    has_het = 0
    if len(het_srcs) > 0 and use_het:
        feats = [
            np.log(np.maximum(np.abs(s) / np.maximum(np.abs(s).mean(axis=1, keepdims=True), 1e-8), 0.05))
            for s in het_srcs
        ]
        y_log = np.log(np.maximum(np.abs(res_tot) / sig, 0.05)).ravel()[::8]
        X_het = np.stack([ft.ravel()[::8] for ft in feats] + [np.ones_like(y_log)], axis=1)
        b_het = np.linalg.lstsq(X_het, y_log, rcond=None)[0].astype(np.float16)
        sig_het = apply_het_scale_cpu(sig, het_srcs, b_het)
        nll_base = float(np.mean(np.log(sig) + np.abs(res_tot) / sig))
        nll_het = float(np.mean(np.log(sig_het) + np.abs(res_tot) / sig_het))
        if nll_het < nll_base:
            has_het = 1
            sig = sig_het
            f.write(struct.pack("<BB", 1, len(b_het)))
            f.write(b_het.tobytes())
    if has_het == 0:
        f.write(struct.pack("<B", 0))

    enc = StreamCdfEncoder(cap_bytes=max(2 * N * D + 16384, 32768))
    g_val = float(gamma_f16)
    if g_val == 0.0 or col_chol_A is None:
        for b0 in range(0, N, block_size):
            b1 = min(b0 + block_size, N)
            enc.push(target_u16[b0:b1], mu_omp[b0:b1], sig[b0:b1], lut_f64, even_bias=eb_val)
    else:
        for b0 in range(0, N, block_size):
            b1 = min(b0 + block_size, N)
            res_b = res_omp[b0:b1]
            for c0 in range(0, D, bc_eff):
                c1 = min(c0 + bc_eff, D)
                if c0 == 0:
                    mu_bc = mu_omp[b0:b1, c0:c1]
                else:
                    mu_bc = mu_omp[b0:b1, c0:c1] + g_val * (res_b[:, :c0] @ col_chol_A[c0:c1, :c0].T)
                enc.push(target_u16[b0:b1, c0:c1], mu_bc, sig[b0:b1, c0:c1], lut_f64, even_bias=eb_val)

    payload = enc.finish()
    f.write(struct.pack("<I", len(payload)))
    f.write(payload)
    return np.ascontiguousarray(target_u16)


def read_cdf_matrix_v20(
    f,
    parent_f32s: List[np.ndarray],
    ext_bank_u16: Optional[np.ndarray],
    luts: List[np.ndarray],
    col_chol_A: Optional[np.ndarray] = None,
) -> np.ndarray:
    N, D, M, block_size, K_max, lut_id, S, bc_byte = struct.unpack("<IIIIBBBB", f.read(20))
    assert len(parent_f32s) == S
    if M > 0:
        assert ext_bank_u16 is not None and ext_bank_u16.shape == (M, D)

    has_eb = (bc_byte & 0x80) != 0
    bc_eff = bc_byte & 0x7F
    eb_val = float(np.frombuffer(f.read(2), dtype=np.float16)[0]) if has_eb else 0.0

    len_k = struct.unpack("<I", f.read(4))[0]
    k_u8 = decode_rans_u8_bytes(io.BytesIO(f.read(len_k)), N)

    sorted_idx, sorted_coef_rec = read_sorted_omp_edges(f, k_u8, M)
    n_edges = len(sorted_idx)

    row_edge_start = np.zeros(N, dtype=np.int64)
    cur = 0
    for i in range(N):
        row_edge_start[i] = cur
        cur += int(k_u8[i])
    assert cur == n_edges

    w_par_q = np.zeros((N, S), dtype=np.float32)
    for j in range(S):
        w_par_q[:, j] = read_quant_1d(f, N, is_log2=False)

    gamma_f16 = np.float16(0.0)
    if bc_eff > 0:
        assert col_chol_A is not None
        gamma_f16 = np.frombuffer(f.read(2), dtype=np.float16)[0]

    sr_q = read_quant_1d(f, N, is_log2=True)
    sc_q = read_quant_1d(f, D, is_log2=True)
    sig_base = np.maximum(sr_q[:, None] * sc_q[None, :], 1e-7).astype(np.float32)

    has_het = struct.unpack("<B", f.read(1))[0]
    b_het = None
    if has_het:
        n_het = struct.unpack("<B", f.read(1))[0]
        b_het = np.frombuffer(f.read(n_het * 2), dtype=np.float16).copy()

    plen = struct.unpack("<I", f.read(4))[0]
    payload = f.read(plen)
    dec = StreamCdfDecoder(payload)

    mu_par = np.zeros((N, D), dtype=np.float32)
    for j in range(S):
        mu_par += w_par_q[:, j : j + 1] * parent_f32s[j]

    lut_y = np.ascontiguousarray(luts[lut_id], dtype=np.float64)
    out_u16 = np.empty((N, D), dtype=np.uint16)
    g_val = float(gamma_f16)

    for b0 in range(0, N, block_size):
        b1 = min(b0 + block_size, N)
        bs = b1 - b0
        mu_b = mu_par[b0:b1].copy()
        abs_e_b = np.zeros((bs, D), dtype=np.float32) if (has_het and n_edges > 0) else None

        for r, i in enumerate(range(b0, b1)):
            ki = int(k_u8[i])
            if ki > 0:
                s0 = int(row_edge_start[i])
                idxs = sorted_idx[s0 : s0 + ki]
                cs = sorted_coef_rec[s0 : s0 + ki]
                vecs = _fetch_raw_pool_rows(idxs, M, ext_bank_u16, out_u16)
                mu_b[r] += (cs[:, None] * vecs).sum(axis=0)
                if abs_e_b is not None:
                    abs_e_b[r] = (np.abs(cs)[:, None] * np.abs(vecs)).sum(axis=0)

        sig_b = sig_base[b0:b1]
        if has_het:
            het_srcs_b = [p[b0:b1] for p in parent_f32s]
            if n_edges > 0:
                het_srcs_b.extend([mu_b, abs_e_b])
            sig_b = apply_het_scale_cpu(sig_b, het_srcs_b, b_het)

        if g_val == 0.0 or bc_eff == 0:
            out_u16[b0:b1] = dec.pull((bs, D), mu_b, sig_b, lut_y, even_bias=eb_val)
        else:
            res_b = np.empty((bs, D), dtype=np.float32)
            for c0 in range(0, D, bc_eff):
                c1 = min(c0 + bc_eff, D)
                if c0 == 0:
                    mu_bc = mu_b[:, c0:c1]
                else:
                    mu_bc = mu_b[:, c0:c1] + g_val * (res_b[:, :c0] @ col_chol_A[c0:c1, :c0].T)
                u_bc = dec.pull((bs, c1 - c0), mu_bc, sig_b[:, c0:c1], lut_y, even_bias=eb_val)
                out_u16[b0:b1, c0:c1] = u_bc
                res_b[:, c0:c1] = _bf16_u16_to_f32(u_bc) - mu_b[:, c0:c1]

    return out_u16


def _selftest() -> None:
    rng = np.random.default_rng(77)
    print("1) Testing StreamCdfEncoder / StreamCdfDecoder multi-chunk (with even_bias)...")
    N, D = 96, 128
    u_test = (rng.normal(0, 0.02, size=(N, D)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    mu_test = rng.normal(0, 0.005, size=(N, D)).astype(np.float32)
    sig_test = np.full((N, D), 0.02, dtype=np.float32)
    lut = build_emp_lut_f32(rng.normal(0, 1, size=50000), alpha=0.001).astype(np.float32).astype(np.float64)

    for eb in [0.0, 0.05, -0.05]:
        enc = StreamCdfEncoder(cap_bytes=2 * N * D + 16384)
        enc.push(u_test[:32, :64], mu_test[:32, :64], sig_test[:32, :64], lut, even_bias=eb)
        enc.push(u_test[:32, 64:], mu_test[:32, 64:], sig_test[:32, 64:], lut, even_bias=eb)
        enc.push(u_test[32:], mu_test[32:], sig_test[32:], lut, even_bias=eb)
        pay = enc.finish()

        dec = StreamCdfDecoder(pay)
        d1 = dec.pull((32, 64), mu_test[:32, :64], sig_test[:32, :64], lut, even_bias=eb)
        d2 = dec.pull((32, 64), mu_test[:32, 64:], sig_test[:32, 64:], lut, even_bias=eb)
        d3 = dec.pull((64, 128), mu_test[32:], sig_test[32:], lut, even_bias=eb)
        assert np.array_equal(u_test[:32, :64], d1)
        assert np.array_equal(u_test[:32, 64:], d2)
        assert np.array_equal(u_test[32:], d3)
    print("   StreamCdfEncoder / StreamCdfDecoder PASS")

    print("2) Testing write_sorted_omp_edges / read_sorted_omp_edges...")
    k_u8 = rng.integers(0, 8, size=64, dtype=np.uint8)
    idxs, coefs = [], []
    for r, kr in enumerate(k_u8):
        if kr > 0:
            idxs.append(rng.choice(100 + r, size=int(kr), replace=False).astype(np.int32))
            coefs.append(rng.normal(0, 0.2, size=int(kr)).astype(np.float32))
    cat_i = np.concatenate(idxs)
    cat_c = np.concatenate(coefs)
    buf = io.BytesIO()
    si, sc = write_sorted_omp_edges(buf, k_u8, cat_i, cat_c, M=100)
    end_pos = buf.tell()
    buf.seek(0)
    di, dc = read_sorted_omp_edges(buf, k_u8, M=100)
    assert buf.tell() == end_pos
    assert np.array_equal(si, di) and np.allclose(sc, dc, atol=1e-6)
    print("   write_sorted_omp_edges / read_sorted_omp_edges PASS")

    print("3) Testing write_cdf_matrix_v20 / read_cdf_matrix_v20 (bc=16, fit_even_bias)...")
    M, B, K_max = 32, 16, 8
    ext_f32 = rng.normal(0, 0.02, size=(M, D)).astype(np.float32)
    ext_u16 = (ext_f32.view(np.uint32) >> 16).astype(np.uint16)
    base_f = rng.normal(0, 0.02, size=(N, D)).astype(np.float32)
    for c in range(16, D):
        base_f[:, c] += 0.35 * base_f[:, c - 16]
    tgt_u16 = (base_f.view(np.uint32) >> 16).astype(np.uint16)
    # Create an even-biased target as well
    tgt_even_u16 = tgt_u16 & np.uint16(0xFFFE)
    cov = np.zeros((D, D), dtype=np.float64)
    update_running_cov(cov, _bf16_u16_to_f32(tgt_u16), normalize_rows=False)
    chol_A = build_block_chol(cov, bc=16, reg_mult=5e-3)
    luts = [lut]

    for S_cur, use_ext, use_chol, use_het, use_eb in [
        (0, True, True, False, False),
        (2, True, True, True, False),
        (0, True, False, True, True),
        (1, True, False, True, False),
    ]:
        M_cur = M if use_ext else 0
        u_cur = tgt_even_u16 if use_eb else tgt_u16
        pars = [rng.normal(0, 0.02, size=(N, D)).astype(np.float32) for _ in range(S_cur)]
        w_par = rng.normal(0, 0.2, size=(N, S_cur)).astype(np.float32) if S_cur > 0 else None
        k_arr = np.zeros(N, dtype=np.uint8)
        k_arr[B if not use_ext else 0 :] = rng.integers(0, K_max + 1, size=N - (B if not use_ext else 0), dtype=np.uint8)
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
        write_cdf_matrix_v20(
            buf,
            u_cur,
            pars,
            ext_u16 if use_ext else None,
            0,
            lut,
            B,
            K_max,
            k_arr,
            w_par,
            np.concatenate(idxs) if idxs else np.zeros(0, dtype=np.int32),
            np.concatenate(poss) if poss else np.zeros(0, dtype=np.int32),
            np.concatenate(slots) if slots else np.zeros(0, dtype=np.uint8),
            np.concatenate(coefs) if coefs else np.zeros(0, dtype=np.float32),
            col_chol_A=chol_A if use_chol else None,
            bc=16,
            use_het=use_het,
            fit_even_bias=use_eb,
        )
        end_pos = buf.tell()
        buf.seek(0)
        dec_u16 = read_cdf_matrix_v20(
            buf,
            pars,
            ext_u16 if use_ext else None,
            luts,
            col_chol_A=chol_A if use_chol else None,
        )
        assert buf.tell() == end_pos, f"EOF mismatch {buf.tell()} != {end_pos}"
        assert np.array_equal(u_cur, dec_u16), f"Data mismatch for {(S_cur, use_ext, use_chol, use_het, use_eb)}"
    print("   write_cdf_matrix_v20 / read_cdf_matrix_v20 PASS")
    print("ALL p20_codec_core SELFTESTS PASSED!")


if __name__ == "__main__":
    _selftest()
