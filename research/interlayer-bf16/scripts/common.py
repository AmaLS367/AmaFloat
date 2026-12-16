"""Common utilities for Qwen3.5-0.8B BF16 interlayer dependency research."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

MODEL_PATH = Path(
    "/home/ama/Coding_projects/wip/AmaFloat/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
)
RESEARCH_DIR = Path("/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16")
RESULTS_DIR = RESEARCH_DIR / "results"
EXPERIMENTS_LOG = RESULTS_DIR / "experiments.jsonl"


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def log_experiment(
    exp_id: str,
    phase: str,
    hypothesis: str,
    scope: str,
    split: str,
    n_weights: int,
    baseline_bpw: float,
    metric_in_sample: float,
    metric_heldout: float,
    overhead_bpw: float,
    net_gain_bpw: float,
    status: str,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    ensure_dirs()
    rec = {
        "exp_id": exp_id,
        "phase": phase,
        "hypothesis": hypothesis,
        "scope": scope,
        "split": split,
        "n_weights": int(n_weights),
        "baseline_bpw": round(float(baseline_bpw), 6),
        "metric_in_sample": round(float(metric_in_sample), 6),
        "metric_heldout": round(float(metric_heldout), 6),
        "overhead_bpw": round(float(overhead_bpw), 6),
        "net_gain_bpw": round(float(net_gain_bpw), 6),
        "status": status,
        "details": details or {},
    }
    with open(EXPERIMENTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LazyModel:
    """Lazy safetensors reader returning uint16 / bfloat16 / float32 without retaining tensors."""

    def __init__(self, path: Path = MODEL_PATH):
        self.path = path
        self._handle = safe_open(str(path), framework="pt", device="cpu")
        self.keys = list(self._handle.keys())

    def __enter__(self) -> "LazyModel":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        self._handle = None

    def info(self, key: str) -> Tuple[str, Tuple[int, ...]]:
        sl = self._handle.get_slice(key)
        return str(sl.get_dtype()), tuple(sl.get_shape())

    def get_bf16_u16(self, key: str) -> np.ndarray:
        t = self._handle.get_tensor(key)
        assert t.dtype == torch.bfloat16, f"{key} has dtype {t.dtype}, expected bfloat16"
        return t.view(torch.uint16).numpy().copy()

    def get_bf16_torch(self, key: str, device: str = "cpu") -> torch.Tensor:
        t = self._handle.get_tensor(key)
        assert t.dtype == torch.bfloat16, f"{key} has dtype {t.dtype}, expected bfloat16"
        return t.to(device)

    def get_f32(self, key: str) -> np.ndarray:
        t = self._handle.get_tensor(key)
        return t.to(torch.float32).numpy()

    def get_f32_torch(self, key: str, device: str = "cpu") -> torch.Tensor:
        t = self._handle.get_tensor(key)
        return t.to(device=device, dtype=torch.float32)


def bf16_to_ord(u16: np.ndarray) -> np.ndarray:
    """Bijective order-preserving map from BF16 uint16 bits to sortable uint16 [0..65535]."""
    u = u16.astype(np.uint16, copy=False)
    return np.where((u & 0x8000) == 0, u ^ 0x8000, (~u) & 0xFFFF).astype(np.uint16)


def ord_to_bf16(o16: np.ndarray) -> np.ndarray:
    """Exact inverse of bf16_to_ord over all 65,536 uint16 values."""
    o = o16.astype(np.uint16, copy=False)
    return np.where((o & 0x8000) != 0, o ^ 0x8000, (~o) & 0xFFFF).astype(np.uint16)


def bf16_ulp_residual(u_true: np.ndarray, u_pred: np.ndarray) -> np.ndarray:
    """Exact signed integer ULP residual: ord(true) - ord(pred) as int32."""
    return bf16_to_ord(u_true).astype(np.int32) - bf16_to_ord(u_pred).astype(np.int32)


def bf16_from_ulp_residual(u_pred: np.ndarray, res: np.ndarray) -> np.ndarray:
    """Exact lossless reconstruction from u_pred and ULP residual."""
    o = bf16_to_ord(u_pred).astype(np.int32) + res.astype(np.int32)
    return ord_to_bf16(o.astype(np.uint16))


def float_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    return t.to(torch.bfloat16).view(torch.uint16).numpy().copy()


def bf16_u16_to_float(u16: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(np.asarray(u16, dtype=np.uint16)).view(torch.bfloat16)
    return t.to(torch.float32).numpy()


def sha256_u16(u16: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(u16, dtype=np.uint16).tobytes()).hexdigest()


def shannon_entropy_from_counts(counts: np.ndarray) -> float:
    c = counts[counts > 0].astype(np.float64)
    total = c.sum()
    if total == 0:
        return 0.0
    p = c / total
    return float(-(p * np.log2(p)).sum())


def empirical_entropy(arr: np.ndarray, minlength: int = 0) -> float:
    flat = np.asarray(arr).ravel()
    if flat.size == 0:
        return 0.0
    if flat.min() < 0:
        _, inv = np.unique(flat, return_inverse=True)
        counts = np.bincount(inv)
    else:
        counts = np.bincount(flat.astype(np.int64, copy=False), minlength=minlength)
    return shannon_entropy_from_counts(counts)


def cross_entropy_oot(
    train_sym: np.ndarray,
    val_sym: np.ndarray,
    alphabet_size: int,
    alpha: float = 0.5,
) -> float:
    """Out-of-sample cross-entropy (bits/symbol) with Jeffreys (alpha=0.5) smoothing."""
    tr = np.asarray(train_sym, dtype=np.int64).ravel()
    va = np.asarray(val_sym, dtype=np.int64).ravel()
    tr_cnt = np.bincount(tr, minlength=alphabet_size).astype(np.float64) + alpha
    probs = tr_cnt / tr_cnt.sum()
    va_cnt = np.bincount(va, minlength=alphabet_size).astype(np.float64)
    mask = va_cnt > 0
    return float(-(va_cnt[mask] * np.log2(probs[mask])).sum() / va.size)


def cond_cross_entropy_oot(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    nx: int,
    ny: int,
    alpha: float = 0.5,
) -> float:
    """Out-of-sample H(Y | X) in bits/symbol using smoothed train joint counts."""
    tx = np.asarray(train_x, dtype=np.int64).ravel()
    ty = np.asarray(train_y, dtype=np.int64).ravel()
    vx = np.asarray(val_x, dtype=np.int64).ravel()
    vy = np.asarray(val_y, dtype=np.int64).ravel()

    tr_joint = np.bincount(tx * ny + ty, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
    tr_joint += alpha
    probs = tr_joint / tr_joint.sum(axis=1, keepdims=True)

    va_joint = np.bincount(vx * ny + vy, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
    mask = va_joint > 0
    return float(-(va_joint[mask] * np.log2(probs[mask])).sum() / vy.size)


def zigzag_encode(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.int32)
    return ((a << 1) ^ (a >> 31)).astype(np.uint32)


def zigzag_decode(arr: np.ndarray) -> np.ndarray:
    u = np.asarray(arr, dtype=np.uint32)
    return ((u >> 1).astype(np.int32) ^ -(u & 1).astype(np.int32)).astype(np.int32)


def canonical_huffman_lengths(freqs: np.ndarray, max_len: int = 16) -> np.ndarray:
    """Compute length-limited or standard Huffman code lengths for non-zero freqs (package-merge / fallback)."""
    # Use simple Huffman tree for exact entropy-like lengths; if any > max_len, clamp with Kraft repair
    import heapq

    n = len(freqs)
    lengths = np.zeros(n, dtype=np.uint8)
    nz = np.where(freqs > 0)[0]
    if len(nz) == 0:
        return lengths
    if len(nz) == 1:
        lengths[nz[0]] = 1
        return lengths

    heap: List[Tuple[int, int, Any]] = []
    uid = 0
    for s in nz:
        heapq.heappush(heap, (int(freqs[s]), uid, int(s)))
        uid += 1
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (n1, n2)))
        uid += 1

    def walk(node: Any, d: int) -> None:
        if isinstance(node, int):
            lengths[node] = d
        else:
            walk(node[0], d + 1)
            walk(node[1], d + 1)

    walk(heap[0][2], 0)
    if lengths.max() <= max_len:
        return lengths

    # Simple length-limiting via scaling frequencies until max_len <= limit
    scaled = freqs.astype(np.float64).copy()
    while True:
        scaled = np.where(freqs > 0, np.maximum(1.0, np.floor(scaled * 0.5)), 0.0)
        l2 = canonical_huffman_lengths(scaled.astype(np.int64), max_len=999)
        if l2.max() <= max_len:
            return l2


def rans_encode_u8(symbols: np.ndarray, probs_q: Optional[np.ndarray] = None) -> Tuple[bytes, np.ndarray]:
    """
    Pure-Python/NumPy-friendly 32-bit rANS encoder for 8-bit or small-alphabet symbols.
    Returns (bitstream_bytes, quantized_freq_table_uint16) where sum(freq) = 1 << 14 = 16384.
    Used for real bit-exact verification on representative/full tensors.
    """
    sym = np.asarray(symbols, dtype=np.uint8).ravel()
    M_BITS = 14
    M = 1 << M_BITS
    if probs_q is None:
        cnt = np.bincount(sym, minlength=256).astype(np.float64)
        nz = cnt > 0
        # Ensure every seen symbol gets >= 1 count
        scaled = np.zeros(256, dtype=np.int32)
        if sym.size > 0:
            raw = cnt / cnt.sum() * M
            scaled[nz] = np.maximum(1, np.round(raw[nz]).astype(np.int32))
            diff = int(scaled.sum()) - M
            if diff != 0:
                idx_max = int(np.argmax(scaled))
                scaled[idx_max] -= diff
                if scaled[idx_max] < 1:
                    # Fallback uniform adjustment
                    order = np.argsort(-scaled)
                    for i in order:
                        if diff == 0:
                            break
                        take = min(diff, int(scaled[i]) - 1)
                        if take > 0:
                            scaled[i] -= take
                            diff -= take
        freqs = scaled.astype(np.uint16)
    else:
        freqs = np.asarray(probs_q, dtype=np.uint16)
        assert int(freqs.sum()) == M

    cum = np.zeros(257, dtype=np.int32)
    cum[1:] = np.cumsum(freqs, dtype=np.int32)

    RANS_L = 1 << 16
    x = RANS_L
    out_words = bytearray()
    freqs_list = freqs.tolist()
    cum_list = cum.tolist()
    # Encode in reverse so decoder reads forward
    for s in sym[::-1].tolist():
        f = freqs_list[s]
        c = cum_list[s]
        x_max = ((RANS_L >> M_BITS) << 16) * f
        while x >= x_max:
            out_words.append(x & 0xFF)
            out_words.append((x >> 8) & 0xFF)
            x >>= 16
        x = ((x // f) << M_BITS) + (x % f) + c
    # Flush final state (4 bytes little-endian)
    out_words.extend(int(x).to_bytes(4, "little"))
    out_words.reverse()
    return bytes(out_words), freqs


def rans_decode_u8(data: bytes, freqs: np.ndarray, n_symbols: int) -> np.ndarray:
    """Exact bit-exact decoder for rans_encode_u8."""
    M_BITS = 14
    M = 1 << M_BITS
    MASK = M - 1
    cum = np.zeros(257, dtype=np.int32)
    cum[1:] = np.cumsum(freqs, dtype=np.int32)
    lut = np.empty(M, dtype=np.uint8)
    for s in range(256):
        if freqs[s] > 0:
            lut[cum[s] : cum[s + 1]] = s
    freqs_list = freqs.tolist()
    cum_list = cum.tolist()
    lut_list = lut.tolist()

    pos = 0
    x = int.from_bytes(data[0:4], "big")
    pos = 4
    RANS_L = 1 << 16
    out = [0] * n_symbols
    dlen = len(data)
    for i in range(n_symbols):
        slot = x & MASK
        s = lut_list[slot]
        out[i] = s
        f = freqs_list[s]
        c = cum_list[s]
        x = f * (x >> M_BITS) + slot - c
        while x < RANS_L and pos + 1 < dlen:
            w = (data[pos] << 8) | data[pos + 1]
            pos += 2
            x = (x << 16) | w
    return np.array(out, dtype=np.uint8)


def classify_tensor(name: str) -> str:
    if name == "model.language_model.embed_tokens.weight":
        return "lm_embed"
    if name.startswith("model.language_model.layers."):
        if ".mlp.gate_proj." in name:
            return "lm_mlp_gate"
        if ".mlp.up_proj." in name:
            return "lm_mlp_up"
        if ".mlp.down_proj." in name:
            return "lm_mlp_down"
        if ".linear_attn." in name:
            part = name.split(".linear_attn.")[1].split(".")[0]
            return f"lm_linattn_{part}"
        if ".self_attn." in name:
            part = name.split(".self_attn.")[1].split(".")[0]
            return f"lm_fullattn_{part}"
        if "layernorm" in name:
            return "lm_norm"
    if name == "model.language_model.norm.weight":
        return "lm_norm"
    if name.startswith("model.visual.blocks."):
        if ".attn.qkv." in name:
            return "vis_attn_qkv"
        if ".attn.proj." in name:
            return "vis_attn_proj"
        if ".mlp.linear_fc1." in name:
            return "vis_mlp_fc1"
        if ".mlp.linear_fc2." in name:
            return "vis_mlp_fc2"
        if "norm" in name:
            return "vis_norm"
    if name.startswith("model.visual.patch_embed."):
        return "vis_patch_embed"
    if name.startswith("model.visual.pos_embed."):
        return "vis_pos_embed"
    if name.startswith("model.visual.merger."):
        return "vis_merger"
    if name.startswith("mtp."):
        if ".mlp." in name:
            return "mtp_mlp"
        if ".self_attn." in name:
            return "mtp_attn"
        if "mtp.fc." in name:
            return "mtp_fc"
        return "mtp_norm"
    return "other"


def self_test() -> None:
    u = np.arange(65536, dtype=np.uint16)
    o = bf16_to_ord(u)
    assert np.array_equal(np.sort(o), u), "bf16_to_ord is not a bijection"
    u2 = ord_to_bf16(o)
    assert np.array_equal(u, u2), "ord_to_bf16 inverse failed"
    # Monotonicity check on finite BF16 values
    t = torch.from_numpy(u).view(torch.bfloat16).to(torch.float32).numpy()
    finite = np.isfinite(t)
    uf = u[finite]
    tf = t[finite]
    of = o[finite]
    order = np.argsort(tf, kind="mergesort")
    # Note: -0.0 < +0.0 in ord
    assert np.all(np.diff(of[order]) >= 0), "bf16_to_ord monotonicity failed"

    # rANS roundtrip test
    rng = np.random.default_rng(42)
    sym = rng.integers(0, 256, size=20000, dtype=np.uint8)
    sym[:5000] = 127
    bs, freqs = rans_encode_u8(sym)
    dec = rans_decode_u8(bs, freqs, len(sym))
    assert np.array_equal(sym, dec), "rANS roundtrip failed"
    print(f"common.py self_test PASSED (rANS {len(sym)}B -> {len(bs)}B, {len(bs)*8/len(sym):.3f} bps)")


if __name__ == "__main__":
    self_test()
