"""Shared deterministic binary codec core for Phase 18 standalone archive encoding and decoding."""

from __future__ import annotations

import ctypes
import io
import math
import struct
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

import numpy as np

from common import (
    bf16_from_ulp_residual,
    bf16_to_ord,
    bf16_u16_to_float,
    bf16_ulp_residual,
    ord_to_bf16,
    zigzag_decode,
    zigzag_encode,
)

SCRIPTS_DIR = Path(__file__).parent
_rans = ctypes.CDLL(str(SCRIPTS_DIR / "libfast_rans.so"))
_rans.rans_encode_u8_c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_rans.rans_encode_u8_c.restype = ctypes.c_int64
_rans.rans_decode_u8_c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_rans.rans_decode_u8_c.restype = ctypes.c_int

_cdf = ctypes.CDLL(str(SCRIPTS_DIR / "libfast_cdf_coder.so"))
_cdf.cdf_range_encode_c.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
    ctypes.c_void_p, ctypes.c_size_t,
]
_cdf.cdf_range_encode_c.restype = ctypes.c_int64
_cdf.cdf_range_decode_c.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
    ctypes.c_void_p,
]
_cdf.cdf_range_decode_c.restype = ctypes.c_int

Z_MAX = 12.0
N_LUT = 1024


def build_ord_edges() -> np.ndarray:
    o = np.arange(65536, dtype=np.uint16)
    u = ord_to_bf16(o)
    fin = ((u >> 7) & 0xFF) < 255
    f = np.zeros(65536, dtype=np.float64)
    f[fin] = bf16_u16_to_float(u[fin]).astype(np.float64)
    edges = np.zeros(65537, dtype=np.float64)
    fi = np.where(fin)[0]
    ff = f[fi]
    edges[fi[0]] = ff[0] - 1e38
    edges[fi[1:]] = 0.5 * (ff[:-1] + ff[1:])
    edges[fi[-1] + 1] = ff[-1] + 1e38
    edges[: fi[0]] = edges[fi[0]]
    edges[fi[-1] + 2 :] = edges[fi[-1] + 1]
    return np.ascontiguousarray(edges, dtype=np.float64)


ORD_EDGES = build_ord_edges()


def build_emp_lut_f32(z_sample: np.ndarray, alpha: float = 0.001) -> np.ndarray:
    lx = np.linspace(-Z_MAX, Z_MAX, N_LUT, dtype=np.float64)
    zs = np.sort(z_sample.astype(np.float64).ravel())
    ly = np.searchsorted(zs, lx, side="right").astype(np.float64) / max(zs.size, 1)
    cauchy = 0.5 + np.arctan(lx / 2.0) / math.pi
    ly_mix = ((1.0 - alpha) * ly + alpha * cauchy).astype(np.float32).astype(np.float64)
    ly_mix[0] = 0.0
    ly_mix[-1] = 1.0
    return np.ascontiguousarray(np.maximum.accumulate(ly_mix), dtype=np.float64)


def pack_bits(vals: np.ndarray, bits_per_sym: int) -> bytes:
    """Pack non-negative integers with `bits_per_sym` bits each into bytes."""
    flat = np.asarray(vals, dtype=np.uint64).ravel()
    if flat.size == 0 or bits_per_sym == 0:
        return b""
    out = bytearray((flat.size * bits_per_sym + 7) // 8)
    bit_pos = 0
    for v in flat.tolist():
        val = int(v)
        b_rem = bits_per_sym
        while b_rem > 0:
            byte_i = bit_pos >> 3
            bit_off = bit_pos & 7
            take = min(b_rem, 8 - bit_off)
            out[byte_i] |= ((val >> (b_rem - take)) & ((1 << take) - 1)) << (8 - bit_off - take)
            bit_pos += take
            b_rem -= take
    return bytes(out)


def unpack_bits(data: bytes, n: int, bits_per_sym: int) -> np.ndarray:
    if n == 0 or bits_per_sym == 0:
        return np.zeros(n, dtype=np.int32)
    res = np.empty(n, dtype=np.int32)
    bit_pos = 0
    for i in range(n):
        val = 0
        b_rem = bits_per_sym
        while b_rem > 0:
            byte_i = bit_pos >> 3
            bit_off = bit_pos & 7
            take = min(b_rem, 8 - bit_off)
            chunk = (data[byte_i] >> (8 - bit_off - take)) & ((1 << take) - 1)
            val = (val << take) | chunk
            bit_pos += take
            b_rem -= take
        res[i] = val
    return res


def build_freqs_u16(sym: np.ndarray) -> np.ndarray:
    M = 16384
    n = sym.size
    cnt = np.bincount(sym, minlength=256)[:256].astype(np.float64)
    nz = cnt > 0
    fq = np.zeros(256, dtype=np.int32)
    if n > 0:
        fq[nz] = np.maximum(1, np.round(cnt[nz] / n * M).astype(np.int32))
        diff = int(fq.sum()) - M
        for idx in np.argsort(-fq):
            if diff == 0:
                break
            if diff > 0:
                take = min(diff, int(fq[idx]) - 1)
                if take > 0:
                    fq[idx] -= take
                    diff -= take
            else:
                fq[idx] -= diff
                diff = 0
    return fq.astype(np.uint16)


def encode_rans_u8_bytes(sym: np.ndarray) -> bytes:
    s = np.ascontiguousarray(sym, dtype=np.uint8).ravel()
    if s.size == 0:
        return b""
    fq = build_freqs_u16(s)
    cap = max(2 * s.size + 8192, 16384)
    out = np.empty(cap, dtype=np.uint8)
    w = int(_rans.rans_encode_u8_c(s.ctypes.data, s.size, fq.ctypes.data, out.ctypes.data, cap))
    assert w > 0
    nz_idx = np.where(fq > 0)[0]
    buf = io.BytesIO()
    buf.write(struct.pack("<HI", len(nz_idx), w))
    for k in nz_idx:
        buf.write(struct.pack("<BH", int(k), int(fq[k])))
    buf.write(out[:w].tobytes())
    return buf.getvalue()


def decode_rans_u8_bytes(f: BinaryIO, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    n_used, w = struct.unpack("<HI", f.read(6))
    fq = np.zeros(256, dtype=np.uint16)
    for _ in range(n_used):
        k, v = struct.unpack("<BH", f.read(3))
        fq[k] = v
    payload = np.frombuffer(f.read(w), dtype=np.uint8)
    dec = np.empty(n, dtype=np.uint8)
    rc = int(_rans.rans_decode_u8_c(payload.ctypes.data, w, fq.ctypes.data, dec.ctypes.data, n))
    assert rc == 0
    return dec


def write_quant_1d(f: BinaryIO, arr: np.ndarray, levels: int, clip_p: float, is_log2: bool) -> np.ndarray:
    a = np.log2(np.maximum(arr.astype(np.float64), 1e-12)) if is_log2 else arr.astype(np.float64)
    if a.size >= 32 and clip_p > 0.0:
        mn = float(np.percentile(a, clip_p))
        mx = float(np.percentile(a, 100.0 - clip_p))
    else:
        mn, mx = float(a.min()), float(a.max())
    mn16 = np.float16(mn)
    mx16 = np.float16(mx)
    mn_f = float(mn16)
    mx_f = float(mx16)
    if mx_f <= mn_f + 1e-7:
        f.write(struct.pack("<B", 0))
        f.write(mn16.tobytes())
        val = (2.0 ** mn_f) if is_log2 else mn_f
        return np.full(arr.shape, val, dtype=np.float32)

    step = (mx_f - mn_f) / (levels - 1)
    q = np.clip(np.round((a - mn_f) / step), 0, levels - 1).astype(np.uint8)
    bps = int(math.ceil(math.log2(max(levels, 2))))
    raw_b = pack_bits(q, bps)
    rans_b = encode_rans_u8_bytes(q)
    if len(raw_b) <= len(rans_b):
        f.write(struct.pack("<BB", 1, levels))
        f.write(mn16.tobytes() + mx16.tobytes())
        f.write(raw_b)
    else:
        f.write(struct.pack("<BB", 2, levels))
        f.write(mn16.tobytes() + mx16.tobytes())
        f.write(rans_b)
    if is_log2:
        return (2.0 ** (mn_f + q.astype(np.float32) * np.float32(step))).astype(np.float32)
    return (mn_f + q.astype(np.float32) * np.float32(step)).astype(np.float32)


def read_quant_1d(f: BinaryIO, n: int, is_log2: bool) -> np.ndarray:
    flag = struct.unpack("<B", f.read(1))[0]
    if flag == 0:
        mn_f = float(np.frombuffer(f.read(2), dtype=np.float16)[0])
        val = (2.0 ** mn_f) if is_log2 else mn_f
        return np.full(n, val, dtype=np.float32)
    levels = struct.unpack("<B", f.read(1))[0]
    mn_f = float(np.frombuffer(f.read(2), dtype=np.float16)[0])
    mx_f = float(np.frombuffer(f.read(2), dtype=np.float16)[0])
    step = (mx_f - mn_f) / (levels - 1)
    if flag == 1:
        bps = int(math.ceil(math.log2(max(levels, 2))))
        raw_len = (n * bps + 7) // 8
        q = unpack_bits(f.read(raw_len), n, bps).astype(np.float32)
    elif flag == 2:
        q = decode_rans_u8_bytes(f, n).astype(np.float32)
    else:
        raise ValueError(f"Unknown quant flag: {flag}")
    if is_log2:
        return (2.0 ** (mn_f + q * np.float32(step))).astype(np.float32)
    return (mn_f + q * np.float32(step)).astype(np.float32)


def write_omp_indices(f: BinaryIO, idx: np.ndarray, max_pool: int) -> None:
    """Serialize int32[N, K] OMP indices using smaller of bitpack or byte-split rANS."""
    arr = np.asarray(idx, dtype=np.int32)
    flat = arr.ravel()
    bps = int(math.ceil(math.log2(max(max_pool, 2))))
    raw_b = pack_bits(flat, bps)
    lo_b = encode_rans_u8_bytes((flat & 0xFF).astype(np.uint8))
    mid_b = encode_rans_u8_bytes(((flat >> 8) & 0xFF).astype(np.uint8))
    hi_b = encode_rans_u8_bytes(((flat >> 16) & 0xFF).astype(np.uint8)) if max_pool > 65536 else b""
    rans_tot = lo_b + mid_b + hi_b
    if len(raw_b) <= len(rans_tot):
        f.write(struct.pack("<B", 0))
        f.write(raw_b)
    else:
        f.write(struct.pack("<B", 1))
        f.write(rans_tot)


def read_omp_indices(f: BinaryIO, n: int, k: int, max_pool: int) -> np.ndarray:
    total = n * k
    mode = struct.unpack("<B", f.read(1))[0]
    if mode == 0:
        bps = int(math.ceil(math.log2(max(max_pool, 2))))
        raw_len = (total * bps + 7) // 8
        flat = unpack_bits(f.read(raw_len), total, bps).astype(np.int32)
    elif mode == 1:
        lo = decode_rans_u8_bytes(f, total).astype(np.int32)
        mid = decode_rans_u8_bytes(f, total).astype(np.int32)
        hi = decode_rans_u8_bytes(f, total).astype(np.int32) if max_pool > 65536 else 0
        flat = lo | (mid << 8) | (hi << 16)
    else:
        raise ValueError(f"Unknown omp index mode: {mode}")
    return flat.reshape(n, k)


def cdf_encode_bytes(u_true: np.ndarray, mu: np.ndarray, sig: np.ndarray, lut_y: np.ndarray) -> bytes:
    ord_true = np.ascontiguousarray(bf16_to_ord(u_true).ravel(), dtype=np.uint16)
    n = ord_true.size
    mu32 = np.ascontiguousarray(mu.ravel(), dtype=np.float32)
    sig32 = np.ascontiguousarray(np.maximum(sig.ravel(), 1e-7), dtype=np.float32)
    assert np.all(np.isfinite(mu32)) and np.all(np.isfinite(sig32)), "Non-finite mu/sig before CDF encode!"
    cap = max(2 * n + 8192, 16384)
    out = np.empty(cap, dtype=np.uint8)
    wb = int(
        _cdf.cdf_range_encode_c(
            ord_true.ctypes.data, n, mu32.ctypes.data, sig32.ctypes.data,
            ORD_EDGES.ctypes.data, lut_y.ctypes.data, N_LUT, Z_MAX, out.ctypes.data, cap,
        )
    )
    assert wb > 0
    return out[:wb].tobytes()


def cdf_decode_u16(payload: bytes, shape: Tuple[int, ...], mu: np.ndarray, sig: np.ndarray, lut_y: np.ndarray) -> np.ndarray:
    n = int(np.prod(shape))
    mu32 = np.ascontiguousarray(mu.ravel(), dtype=np.float32)
    sig32 = np.ascontiguousarray(np.maximum(sig.ravel(), 1e-7), dtype=np.float32)
    in_buf = np.frombuffer(payload, dtype=np.uint8)
    dec_ord = np.empty(n, dtype=np.uint16)
    rc = int(
        _cdf.cdf_range_decode_c(
            in_buf.ctypes.data, len(payload), n, mu32.ctypes.data, sig32.ctypes.data,
            ORD_EDGES.ctypes.data, lut_y.ctypes.data, N_LUT, Z_MAX, dec_ord.ctypes.data,
        )
    )
    assert rc == 0
    return ord_to_bf16(dec_ord).reshape(shape)


def write_joint_u16_rans(f: BinaryIO, u16: np.ndarray) -> None:
    """Serialize tensor using smaller of raw BF16 (mode 0) or joint_c_rans (mode 1)."""
    flat = np.ascontiguousarray(u16, dtype=np.uint16).ravel()
    raw_bytes = flat.tobytes()
    buf = io.BytesIO()
    sign = ((flat >> 15) & 1).astype(np.uint16)
    exp8 = ((flat >> 7) & 0xFF).astype(np.uint16)
    mant7 = (flat & 0x7F).astype(np.uint8)
    se = (sign << 8) | exp8
    uniq_se, se_inv = np.unique(se, return_inverse=True)
    if len(uniq_se) <= 256:
        buf.write(struct.pack("<H", len(uniq_se)))
        buf.write(uniq_se.astype(np.uint16).tobytes())
        buf.write(encode_rans_u8_bytes(se_inv.astype(np.uint8)))
        exp_cnt = np.bincount(exp8, minlength=256)
        top7 = np.argsort(-exp_cnt)[:7].astype(np.uint8)
        buf.write(top7.tobytes())
        e2c = np.full(256, 7, dtype=np.uint8)
        for ci, ev in enumerate(top7):
            if exp_cnt[ev] > 0:
                e2c[ev] = ci
        ctx = e2c[exp8]
        for ci in range(8):
            m = ctx == ci
            if np.any(m):
                buf.write(encode_rans_u8_bytes(mant7[m]))
        j_bytes = buf.getvalue()
        if len(j_bytes) < len(raw_bytes):
            f.write(struct.pack("<B", 1))
            f.write(j_bytes)
            return
    f.write(struct.pack("<B", 0))
    f.write(raw_bytes)


def read_joint_u16_rans(f: BinaryIO, shape: Tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape))
    mode = struct.unpack("<B", f.read(1))[0]
    if mode == 0:
        return np.frombuffer(f.read(n * 2), dtype=np.uint16).reshape(shape).copy()
    if mode != 1:
        raise ValueError(f"Unknown joint mode: {mode}")
    n_se = struct.unpack("<H", f.read(2))[0]
    uniq_se = np.frombuffer(f.read(n_se * 2), dtype=np.uint16)
    se_inv = decode_rans_u8_bytes(f, n)
    se_key = uniq_se[se_inv]
    sign = ((se_key >> 8) & 1).astype(np.uint16)
    exp8 = (se_key & 0xFF).astype(np.uint16)
    top7 = np.frombuffer(f.read(7), dtype=np.uint8)
    e2c = np.full(256, 7, dtype=np.uint8)
    for ci, ev in enumerate(top7):
        e2c[int(ev)] = ci
    ctx = e2c[exp8]
    mant7 = np.empty(n, dtype=np.uint8)
    for ci in range(8):
        m = ctx == ci
        cnt = int(m.sum())
        if cnt > 0:
            mant7[m] = decode_rans_u8_bytes(f, cnt)
    return ((sign << 15) | (exp8 << 7) | mant7.astype(np.uint16)).reshape(shape)


def sinkhorn_l1(aw: np.ndarray, iters: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    sr = aw.mean(axis=1) * math.sqrt(math.pi / 2.0)
    sc = np.ones(aw.shape[1], dtype=np.float64)
    for _ in range(iters):
        sc = np.maximum((aw / np.maximum(sr[:, None], 1e-12)).mean(axis=0), 1e-12)
        sc /= max(float(sc.mean()), 1e-12)
        sr = np.maximum((aw / np.maximum(sc[None, :], 1e-12)).mean(axis=1) * math.sqrt(math.pi / 2.0), 1e-12)
    return sr, sc


def apply_het_scale_cpu(sig_base: np.ndarray, srcs_f32: List[np.ndarray], b_het_f16: np.ndarray) -> np.ndarray:
    if len(srcs_f32) == 0 or b_het_f16.size == 0:
        return sig_base
    b_het = b_het_f16.astype(np.float32)
    if float(np.max(np.abs(b_het))) == 0.0:
        return sig_base
    mult = np.ones_like(sig_base, dtype=np.float32)
    for s_idx, src in enumerate(srcs_f32):
        if float(b_het[s_idx]) != 0.0:
            nx = np.abs(src) / np.maximum(np.abs(src).mean(axis=1, keepdims=True), 1e-12) - 1.0
            mult += b_het[s_idx] * nx
    return (sig_base * np.clip(mult, 0.35, 4.0)).astype(np.float32)


def write_cdf_matrix(
    f: BinaryIO,
    u16: np.ndarray,
    srcs_f32: List[np.ndarray],
    lut_id: int,
    lut_y: np.ndarray,
    block_size: int = 64,
    omp_idx: Optional[np.ndarray] = None,
    coef_blk0: Optional[np.ndarray] = None,
    coef_rest: Optional[np.ndarray] = None,
    pool_mode: int = 0,
    extra_pool_f32: Optional[np.ndarray] = None,
    use_het: bool = True,
) -> np.ndarray:
    """
    Serialize matrix u16 [R, C] with S_conj parents + optional OMP (pool_mode 0=intra, 1=joint extra_pool+intra) + b_het.
    Guaranteed deterministic: encoder unpacks its own quantized parameters and runs CPU reconstruction!
    """
    R, C = u16.shape
    S = len(srcs_f32)
    k_omp = 0 if omp_idx is None else int(omp_idx.shape[1])
    P_ext = 0 if extra_pool_f32 is None else int(extra_pool_f32.shape[0])
    het_flag = 1 if (S > 0 and use_het) else 0
    # Mode 3 supports pool_mode & het_flag
    f.write(struct.pack("<BBHBBBB", 3, lut_id, block_size, S, k_omp, pool_mode, het_flag))

    coef0_q = None
    if pool_mode == 0 and S > 0 and k_omp > 0:
        assert coef_blk0 is not None
        coef0_q = np.empty((block_size, S), dtype=np.float32)
        for s in range(S):
            buf = io.BytesIO()
            write_quant_1d(buf, coef_blk0[:, s], levels=16, clip_p=0.1, is_log2=False)
            raw = buf.getvalue()
            f.write(raw)
            coef0_q[:, s] = read_quant_1d(io.BytesIO(raw), block_size, is_log2=False)

    coef_r_q = None
    if S + k_omp > 0:
        assert coef_rest is not None
        n_r = (R - block_size) if (k_omp > 0 and pool_mode == 0) else R
        coef_r_q = np.empty((n_r, S + k_omp), dtype=np.float32)
        for j in range(S + k_omp):
            buf = io.BytesIO()
            write_quant_1d(buf, coef_rest[:, j], levels=16, clip_p=0.1, is_log2=False)
            raw = buf.getvalue()
            f.write(raw)
            coef_r_q[:, j] = read_quant_1d(io.BytesIO(raw), n_r, is_log2=False)

    if k_omp > 0:
        assert omp_idx is not None
        n_idx_rows = R if pool_mode == 1 else (R - block_size)
        max_pool = (P_ext + R) if pool_mode == 1 else R
        buf = io.BytesIO()
        write_omp_indices(buf, omp_idx, max_pool)
        raw = buf.getvalue()
        f.write(raw)
        omp_idx_dec = read_omp_indices(io.BytesIO(raw), n_idx_rows, k_omp, max_pool)
    else:
        omp_idx_dec = None

    # Compute CPU mu_cpu for scale estimation
    mu_cpu = np.zeros((R, C), dtype=np.float32)
    f_exact = bf16_u16_to_float(u16)
    if k_omp == 0:
        for s in range(S):
            mu_cpu += coef_r_q[:, s : s + 1] * srcs_f32[s]
    elif pool_mode == 0:
        if S > 0:
            for s in range(S):
                mu_cpu[:block_size] += coef0_q[:, s : s + 1] * srcs_f32[s][:block_size]
        for b0 in range(block_size, R, block_size):
            b1 = min(b0 + block_size, R)
            sl_r = slice(b0 - block_size, b1 - block_size)
            for s in range(S):
                mu_cpu[b0:b1] += coef_r_q[sl_r, s : s + 1] * srcs_f32[s][b0:b1]
            for j in range(k_omp):
                mu_cpu[b0:b1] += coef_r_q[sl_r, S + j : S + j + 1] * f_exact[omp_idx_dec[sl_r, j]]
    else:
        for s in range(S):
            mu_cpu += coef_r_q[:, s : s + 1] * srcs_f32[s]
        for b0 in range(0, R, block_size):
            b1 = min(b0 + block_size, R)
            for j in range(k_omp):
                idx_col = omp_idx_dec[b0:b1, j]
                m_ext = idx_col < P_ext
                atoms = np.empty((b1 - b0, C), dtype=np.float32)
                if np.any(m_ext):
                    atoms[m_ext] = extra_pool_f32[idx_col[m_ext]]
                if np.any(~m_ext):
                    atoms[~m_ext] = f_exact[idx_col[~m_ext] - P_ext]
                mu_cpu[b0:b1] += coef_r_q[b0:b1, S + j : S + j + 1] * atoms

    res_true = f_exact - mu_cpu
    aw = np.maximum(np.abs(res_true), 1e-12)
    sr, sc = sinkhorn_l1(aw, iters=4)
    lv_sr = 16 if (S + k_omp > 0) else 24

    b_sr = io.BytesIO()
    write_quant_1d(b_sr, sr, levels=lv_sr, clip_p=0.2, is_log2=True)
    raw_sr = b_sr.getvalue()
    f.write(raw_sr)
    sr_q = read_quant_1d(io.BytesIO(raw_sr), R, is_log2=True)

    b_sc = io.BytesIO()
    write_quant_1d(b_sc, sc, levels=24, clip_p=0.2, is_log2=True)
    raw_sc = b_sc.getvalue()
    f.write(raw_sc)
    sc_q = read_quant_1d(io.BytesIO(raw_sc), C, is_log2=True)

    sig_base = (sr_q[:, None] * sc_q[None, :]).astype(np.float32)

    if het_flag:
        norm_X = [np.abs(s) / np.maximum(np.abs(s).mean(axis=1, keepdims=True), 1e-12) - 1.0 for s in srcs_f32]
        y_sub = (np.abs(res_true[::8, ::2]) / np.maximum(sig_base[::8, ::2], 1e-12)).ravel()
        A_sub = np.stack([np.ones_like(y_sub)] + [nx[::8, ::2].ravel() for nx in norm_X], axis=-1)
        b_ols, _, _, _ = np.linalg.lstsq(A_sub, y_sub, rcond=None)
        b_het_f16 = np.clip(np.nan_to_num(b_ols[1:], nan=0.0), 0.0, 0.5).astype(np.float16)
        f.write(b_het_f16.tobytes())
        sig_cpu = apply_het_scale_cpu(sig_base, srcs_f32, b_het_f16)
    else:
        sig_cpu = sig_base

    if k_omp == 0:
        cb = cdf_encode_bytes(u16, mu_cpu, sig_cpu, lut_y)
        f.write(struct.pack("<I", len(cb)))
        f.write(cb)
        dec_u16 = cdf_decode_u16(cb, (R, C), mu_cpu, sig_cpu, lut_y)
        assert np.array_equal(u16, dec_u16)
        return dec_u16

    dec_u16 = np.empty((R, C), dtype=np.uint16)
    dec_f32 = np.empty((R, C), dtype=np.float32)

    start_b = 0 if pool_mode == 1 else block_size
    if pool_mode == 0:
        cb0 = cdf_encode_bytes(u16[:block_size], mu_cpu[:block_size], sig_cpu[:block_size], lut_y)
        f.write(struct.pack("<I", len(cb0)))
        f.write(cb0)
        dec_u16[:block_size] = cdf_decode_u16(cb0, (block_size, C), mu_cpu[:block_size], sig_cpu[:block_size], lut_y)
        dec_f32[:block_size] = bf16_u16_to_float(dec_u16[:block_size])

    for b0 in range(start_b, R, block_size):
        b1 = min(b0 + block_size, R)
        sl_r = slice(b0, b1) if pool_mode == 1 else slice(b0 - block_size, b1 - block_size)
        mu_b = np.zeros((b1 - b0, C), dtype=np.float32)
        for s in range(S):
            mu_b += coef_r_q[sl_r, s : s + 1] * srcs_f32[s][b0:b1]
        for j in range(k_omp):
            idx_col = omp_idx_dec[sl_r, j]
            if pool_mode == 1:
                m_ext = idx_col < P_ext
                atoms = np.empty((b1 - b0, C), dtype=np.float32)
                if np.any(m_ext):
                    atoms[m_ext] = extra_pool_f32[idx_col[m_ext]]
                if np.any(~m_ext):
                    atoms[~m_ext] = dec_f32[idx_col[~m_ext] - P_ext]
            else:
                atoms = dec_f32[idx_col]
            mu_b += coef_r_q[sl_r, S + j : S + j + 1] * atoms
        cb = cdf_encode_bytes(u16[b0:b1], mu_b, sig_cpu[b0:b1], lut_y)
        f.write(struct.pack("<I", len(cb)))
        f.write(cb)
        dec_u16[b0:b1] = cdf_decode_u16(cb, (b1 - b0, C), mu_b, sig_cpu[b0:b1], lut_y)
        dec_f32[b0:b1] = bf16_u16_to_float(dec_u16[b0:b1])

    assert np.array_equal(u16, dec_u16)
    return dec_u16


def read_cdf_matrix(
    f: BinaryIO,
    shape: Tuple[int, int],
    srcs_f32: List[np.ndarray],
    luts: List[np.ndarray],
    extra_pool_f32: Optional[np.ndarray] = None,
) -> np.ndarray:
    R, C = shape
    mode, lut_id, block_size, S, k_omp, pool_mode, het_flag = struct.unpack("<BBHBBBB", f.read(8))
    assert mode == 3 and S == len(srcs_f32)
    lut_y = luts[lut_id]
    P_ext = 0 if extra_pool_f32 is None else int(extra_pool_f32.shape[0])

    coef0_q = None
    if pool_mode == 0 and S > 0 and k_omp > 0:
        coef0_q = np.empty((block_size, S), dtype=np.float32)
        for s in range(S):
            coef0_q[:, s] = read_quant_1d(f, block_size, is_log2=False)

    coef_r_q = None
    if S + k_omp > 0:
        n_r = (R - block_size) if (k_omp > 0 and pool_mode == 0) else R
        coef_r_q = np.empty((n_r, S + k_omp), dtype=np.float32)
        for j in range(S + k_omp):
            coef_r_q[:, j] = read_quant_1d(f, n_r, is_log2=False)

    if k_omp > 0:
        n_idx_rows = R if pool_mode == 1 else (R - block_size)
        max_pool = (P_ext + R) if pool_mode == 1 else R
        omp_idx_dec = read_omp_indices(f, n_idx_rows, k_omp, max_pool)
    else:
        omp_idx_dec = None

    sr_q = read_quant_1d(f, R, is_log2=True)
    sc_q = read_quant_1d(f, C, is_log2=True)
    sig_base = (sr_q[:, None] * sc_q[None, :]).astype(np.float32)

    if het_flag:
        b_het_f16 = np.frombuffer(f.read(S * 2), dtype=np.float16)
        sig_cpu = apply_het_scale_cpu(sig_base, srcs_f32, b_het_f16)
    else:
        sig_cpu = sig_base

    if k_omp == 0:
        mu_cpu = np.zeros((R, C), dtype=np.float32)
        for s in range(S):
            mu_cpu += coef_r_q[:, s : s + 1] * srcs_f32[s]
        blen = struct.unpack("<I", f.read(4))[0]
        return cdf_decode_u16(f.read(blen), (R, C), mu_cpu, sig_cpu, lut_y)

    dec_u16 = np.empty((R, C), dtype=np.uint16)
    dec_f32 = np.empty((R, C), dtype=np.float32)
    start_b = 0 if pool_mode == 1 else block_size
    if pool_mode == 0:
        mu0 = np.zeros((block_size, C), dtype=np.float32)
        if S > 0:
            for s in range(S):
                mu0 += coef0_q[:, s : s + 1] * srcs_f32[s][:block_size]
        blen0 = struct.unpack("<I", f.read(4))[0]
        dec_u16[:block_size] = cdf_decode_u16(f.read(blen0), (block_size, C), mu0, sig_cpu[:block_size], lut_y)
        dec_f32[:block_size] = bf16_u16_to_float(dec_u16[:block_size])

    for b0 in range(start_b, R, block_size):
        b1 = min(b0 + block_size, R)
        sl_r = slice(b0, b1) if pool_mode == 1 else slice(b0 - block_size, b1 - block_size)
        mu_b = np.zeros((b1 - b0, C), dtype=np.float32)
        for s in range(S):
            mu_b += coef_r_q[sl_r, s : s + 1] * srcs_f32[s][b0:b1]
        for j in range(k_omp):
            idx_col = omp_idx_dec[sl_r, j]
            if pool_mode == 1:
                m_ext = idx_col < P_ext
                atoms = np.empty((b1 - b0, C), dtype=np.float32)
                if np.any(m_ext):
                    atoms[m_ext] = extra_pool_f32[idx_col[m_ext]]
                if np.any(~m_ext):
                    atoms[~m_ext] = dec_f32[idx_col[~m_ext] - P_ext]
            else:
                atoms = dec_f32[idx_col]
            mu_b += coef_r_q[sl_r, S + j : S + j + 1] * atoms
        blen = struct.unpack("<I", f.read(4))[0]
        dec_u16[b0:b1] = cdf_decode_u16(f.read(blen), (b1 - b0, C), mu_b, sig_cpu[b0:b1], lut_y)
        dec_f32[b0:b1] = bf16_u16_to_float(dec_u16[b0:b1])
    return dec_u16


def _selftest() -> None:
    rng = np.random.default_rng(123)
    u_src = rng.integers(0x3B00, 0x3E00, size=(128, 64), dtype=np.uint16)
    f_src = bf16_u16_to_float(u_src)
    u_tgt = rng.integers(0x3B00, 0x3E00, size=(128, 64), dtype=np.uint16)
    lut = build_emp_lut_f32(rng.normal(size=10000))

    b1 = io.BytesIO()
    write_joint_u16_rans(b1, u_tgt)
    d1 = read_joint_u16_rans(io.BytesIO(b1.getvalue()), u_tgt.shape)
    assert np.array_equal(u_tgt, d1), "joint_u16_rans mismatch"

    omp_i = rng.integers(0, 64, size=(64, 2), dtype=np.int32)
    c0 = rng.normal(0, 0.2, size=(64, 1)).astype(np.float32)
    cr = rng.normal(0, 0.2, size=(64, 3)).astype(np.float32)
    b2 = io.BytesIO()
    dec2_enc = write_cdf_matrix(b2, u_tgt, [f_src], 0, lut, block_size=64, omp_idx=omp_i, coef_blk0=c0, coef_rest=cr, pool_mode=0)
    dec2_dec = read_cdf_matrix(io.BytesIO(b2.getvalue()), u_tgt.shape, [f_src], [lut])
    assert np.array_equal(u_tgt, dec2_enc) and np.array_equal(u_tgt, dec2_dec), "cdf_matrix pool_mode=0 mismatch"

    # Mode 3 pool_mode=1 (joint extra_pool + intra)
    omp_i3 = rng.integers(0, 128, size=(128, 2), dtype=np.int32)
    cr3 = rng.normal(0, 0.2, size=(128, 3)).astype(np.float32)
    b3 = io.BytesIO()
    dec3_enc = write_cdf_matrix(b3, u_tgt, [f_src], 0, lut, block_size=64, omp_idx=omp_i3, coef_rest=cr3, pool_mode=1, extra_pool_f32=f_src)
    dec3_dec = read_cdf_matrix(io.BytesIO(b3.getvalue()), u_tgt.shape, [f_src], [lut], extra_pool_f32=f_src)
    assert np.array_equal(u_tgt, dec3_enc) and np.array_equal(u_tgt, dec3_dec), "cdf_matrix pool_mode=1 mismatch"
    print("p18_codec_core self-test PASSED 100%!")


if __name__ == "__main__":
    _selftest()
