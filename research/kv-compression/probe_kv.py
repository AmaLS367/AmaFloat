#!/usr/bin/env python3
"""Empirical benchmark of lossless BF16 KV-cache compression schemes on real model activations.

Compares:
  1. Old KVZ (per-row 4-bit exponent code anchored at emax, 8B header, up to 3 escapes -> raw overflow)
  2. New KVZ (per-row 4-bit exponent code with optimal window top H lowered past up to 3 high outliers)
  3. Glyd-style 12-bit paged per-channel (4-bit window of 16 exponents per (head, ch), 16-token pages)
  4. Proposed KVZ v2: 11-bit fixed-stride per-channel (8-bit sm + 3-bit code 0..6 = base[h][ch]+c, 7=escape)
     evaluated with both oracle base and online base estimated from the first 64 / 128 / 256 tokens
  5. LoomKV-style 3-bit two-level high-byte coding (7 primary + 7 secondary + escape, 256-scalar tiles)
  6. Per-channel / global BF16 entropy lower bound
"""
import argparse
import math
import os
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def bf16_to_u16(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).cpu().view(torch.uint16).numpy()


def entropy_bits(arr: np.ndarray) -> float:
    vals, counts = np.unique(arr, return_counts=True)
    p = counts.astype(np.float64) / arr.size
    return float(-np.sum(p * np.log2(p)))


def eval_kvz_per_row(u16: np.ndarray, optimal_h: bool) -> dict:
    """u16: [L, H, T, D] -> bytes & overflow rate."""
    L, H, T, D = u16.shape
    sub = D // 256 if D > 256 else 1
    w = D // sub
    rows = u16.reshape(-1, w)
    exp = ((rows >> 7) & 0xFF).astype(np.int32)
    n_rows = rows.shape[0]
    overflow = 0
    for i in range(n_rows):
        e = exp[i]
        top = int(e.max())
        total = int((top - e > 14).sum())
        if optimal_h and total > 3:
            cur = top
            for _ in range(3):
                if cur == 0:
                    break
                below = e[e < cur]
                cand = int(below.max()) if below.size else 0
                above = int((e > cand).sum())
                tot = int(((e > cand) | (cand - e > 14)).sum())
                if tot <= 3:
                    total = tot
                    break
                if above >= 3:
                    break
                cur = cand
        if total > 3:
            overflow += 1
    base_bytes = n_rows * (w * 3 // 2 + 8)
    pool_bytes = overflow * w * 2
    raw_bytes = u16.size * 2
    return {
        "ratio": (base_bytes + pool_bytes) / raw_bytes,
        "bits_per_val": (base_bytes + pool_bytes) * 8 / u16.size,
        "overflow_pct": 100.0 * overflow / max(1, n_rows),
        "pool_kib": pool_bytes / 1024.0,
        "base_ratio": base_bytes / raw_bytes,
    }


def best_window_bases(exp_htd: np.ndarray, width: int) -> np.ndarray:
    """exp_htd: [H, T, D] int32 in [0..255] -> best base [H, D] maximizing coverage in [b, b+width-1]."""
    H, T, D = exp_htd.shape
    bases = np.zeros((H, D), dtype=np.int32)
    for h in range(H):
        for d in range(D):
            hist = np.bincount(exp_htd[h, :, d], minlength=256)
            cs = np.concatenate([[0], np.cumsum(hist)])
            sums = cs[width:] - cs[:-width]
            bases[h, d] = int(np.argmax(sums))
    return bases


def eval_per_channel_fixed(u16: np.ndarray, code_bits: int, calib_tokens: int | None) -> dict:
    """Fixed-stride per-channel window: 8b sign|mant + code_bits exponent code.
    Window holds (2**code_bits - 1) contiguous exponents; max code is escape.
    Each escape costs 4 bytes (Glyd-style 32-bit packed entry) + amortized header.
    """
    L, H, T, D = u16.shape
    width = (1 << code_bits) - 1  # 15 for 4-bit, 7 for 3-bit
    exp = ((u16 >> 7) & 0xFF).astype(np.int32)
    total_vals = u16.size
    esc_count = 0
    for l in range(L):
        src = exp[l] if calib_tokens is None else exp[l, :, : min(calib_tokens, T), :]
        bases = best_window_bases(src, width)
        b = bases[:, None, :]
        # Evaluate on tokens after calibration (or all if oracle)
        ev = exp[l] if calib_tokens is None else exp[l, :, min(calib_tokens, T) :, :]
        if ev.size == 0:
            continue
        out = (ev < b) | (ev >= b + width)
        esc_count += int(out.sum())
    eval_vals = total_vals if calib_tokens is None else L * H * max(0, T - calib_tokens) * D
    esc_rate = esc_count / max(1, eval_vals)
    # Packed bits: 8 (sm) + code_bits + escape entry (32b per escape) + 1 byte/page/head-dim table overhead
    payload_bits = eval_vals * (8 + code_bits)
    esc_bits = esc_count * 32
    table_bits = L * H * D * 8  # 1 byte base per (layer, head, ch)
    bits_per_val = (payload_bits + esc_bits + table_bits) / max(1, eval_vals)
    return {
        "ratio": bits_per_val / 16.0,
        "bits_per_val": bits_per_val,
        "esc_pct": 100.0 * esc_rate,
    }


def eval_loomkv_two_level(u16: np.ndarray, tile: int = 256) -> dict:
    """Global top-7 primary + next-7 secondary high bytes; low byte verbatim.
    Primary: 3 bits (0..6 symbol, 7 = escape to secondary).
    Secondary: 3 bits per primary-escape (0..6 symbol, 7 = rare raw byte -> 8 bits).
    Adds minimal tile index overhead (2 bytes per tile amortized across 256 vals).
    """
    hi = ((u16 >> 8) & 0xFF).ravel()
    vals, counts = np.unique(hi, return_counts=True)
    order = np.argsort(-counts)
    top14 = vals[order[:14]]
    p_set = set(int(x) for x in top14[:7])
    s_set = set(int(x) for x in top14[7:14])
    n = hi.size
    n_prim = int(np.isin(hi, list(p_set)).sum())
    n_sec = int(np.isin(hi, list(s_set)).sum())
    n_rare = n - n_prim - n_sec
    bits = n * 8 + n * 3 + (n_sec + n_rare) * 3 + n_rare * 8 + (n / tile) * 16
    bpv = bits / n
    return {
        "ratio": bpv / 16.0,
        "bits_per_val": bpv,
        "prim_pct": 100.0 * n_prim / n,
        "sec_pct": 100.0 * n_sec / n,
        "rare_pct": 100.0 * n_rare / n,
    }


def collect_kv(model_path: str, prompt_text: str, max_tokens: int) -> tuple[np.ndarray, np.ndarray]:
    print(f"Loading {model_path} ...")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    ids = tok.encode(prompt_text, return_tensors="pt").to("cuda")
    if ids.shape[1] > max_tokens:
        ids = ids[:, :max_tokens]
    print(f"  Running forward pass on {ids.shape[1]} tokens ...")
    with torch.no_grad():
        out = model(ids, use_cache=True)
    pkv = out.past_key_values
    ks, vs = [], []
    if hasattr(pkv, "layers"):
        for layer in pkv.layers:
            if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None:
                ks.append(bf16_to_u16(layer.keys[0]))
                vs.append(bf16_to_u16(layer.values[0]))
    elif hasattr(pkv, "key_cache"):
        for k, v in zip(pkv.key_cache, pkv.value_cache):
            if k is not None and v is not None:
                ks.append(bf16_to_u16(k[0]))
                vs.append(bf16_to_u16(v[0]))
    else:
        for pair in pkv:
            if isinstance(pair, (tuple, list)) and len(pair) == 2 and pair[0] is not None:
                ks.append(bf16_to_u16(pair[0][0]))
                vs.append(bf16_to_u16(pair[1][0]))
    K = np.stack(ks, axis=0)
    V = np.stack(vs, axis=0)
    print(f"  Captured K: {K.shape}, V: {V.shape} (bf16)")
    return K, V


def load_corpus(max_chars: int = 24000) -> str:
    p = "models/wikitext-2-raw/wiki.test.raw"
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read(max_chars)
            if len(txt) > 1000:
                return txt
    return ("The quick brown fox jumps over the lazy dog. " * 400)


def report_tensor(name: str, u16: np.ndarray) -> None:
    hi = ((u16 >> 8) & 0xFF).ravel()
    exp = ((u16 >> 7) & 0xFF).ravel()
    h_hi = entropy_bits(hi)
    h_exp = entropy_bits(exp)
    # 8-bit low byte is nearly random (~7.98b); give conservative bound
    old_kvz = eval_kvz_per_row(u16, optimal_h=False)
    new_kvz = eval_kvz_per_row(u16, optimal_h=True)
    glyd_ora = eval_per_channel_fixed(u16, 4, None)
    glyd_128 = eval_per_channel_fixed(u16, 4, 128)
    kv11_ora = eval_per_channel_fixed(u16, 3, None)
    kv11_64 = eval_per_channel_fixed(u16, 3, 64)
    kv11_128 = eval_per_channel_fixed(u16, 3, 128)
    kv11_256 = eval_per_channel_fixed(u16, 3, 256)
    loom = eval_loomkv_two_level(u16)

    print(f"\n--- {name} shape={u16.shape} ({u16.size * 2 / 1024 / 1024:.2f} MiB) ---")
    print(f"  Entropy: exp={h_exp:.2f} b/v (=> ~{h_exp + 8:.2f} b/v, {(h_exp + 8) / 16:.3f}x), "
          f"hi_byte={h_hi:.2f} b/v (=> ~{h_hi + 8:.2f} b/v, {(h_hi + 8) / 16:.3f}x)")
    print(f"  Old KVZ (emax):      {old_kvz['ratio']:.4f}x ({old_kvz['bits_per_val']:5.2f} b/v) | "
          f"overflow={old_kvz['overflow_pct']:5.2f}% pool={old_kvz['pool_kib']:6.1f} KiB")
    print(f"  New KVZ (opt H):     {new_kvz['ratio']:.4f}x ({new_kvz['bits_per_val']:5.2f} b/v) | "
          f"overflow={new_kvz['overflow_pct']:5.2f}% pool={new_kvz['pool_kib']:6.1f} KiB")
    print(f"  Glyd 12b (oracle):   {glyd_ora['ratio']:.4f}x ({glyd_ora['bits_per_val']:5.2f} b/v) | esc={glyd_ora['esc_pct']:5.2f}%")
    print(f"  Glyd 12b (cal=128):  {glyd_128['ratio']:.4f}x ({glyd_128['bits_per_val']:5.2f} b/v) | esc={glyd_128['esc_pct']:5.2f}%")
    print(f"  KVZ-11b  (oracle):   {kv11_ora['ratio']:.4f}x ({kv11_ora['bits_per_val']:5.2f} b/v) | esc={kv11_ora['esc_pct']:5.2f}%")
    print(f"  KVZ-11b  (cal=64):   {kv11_64['ratio']:.4f}x ({kv11_64['bits_per_val']:5.2f} b/v) | esc={kv11_64['esc_pct']:5.2f}%")
    print(f"  KVZ-11b  (cal=128):  {kv11_128['ratio']:.4f}x ({kv11_128['bits_per_val']:5.2f} b/v) | esc={kv11_128['esc_pct']:5.2f}%")
    print(f"  KVZ-11b  (cal=256):  {kv11_256['ratio']:.4f}x ({kv11_256['bits_per_val']:5.2f} b/v) | esc={kv11_256['esc_pct']:5.2f}%")
    print(f"  LoomKV 3+3 (global): {loom['ratio']:.4f}x ({loom['bits_per_val']:5.2f} b/v) | "
          f"p={loom['prim_pct']:.1f}% s={loom['sec_pct']:.1f}% rare={loom['rare_pct']:.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=1024)
    args = ap.parse_args()
    text = load_corpus()
    K, V = collect_kv(args.model, text, args.tokens)
    report_tensor(f"{args.model} K", K)
    report_tensor(f"{args.model} V", V)


if __name__ == "__main__":
    main()
