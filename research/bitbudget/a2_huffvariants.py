"""A2: Huffman-delimited 'dynamic bit width' variants on the whole model.
Prefix = top k bits (sign+exponent[+top mantissa]) Huffman-coded per tensor (L<=16), rest raw.
Counts table cost as 4 bits per used symbol (code length)."""
import json, numpy as np, st
from ent import pm_lengths, H
res = {}
for name, shape, u in st.tensors():
    u = np.asarray(u); n = u.size
    mag = (u & 0x7fff).astype(np.int64); s = (u >> 15).astype(np.int64)
    # reorder: (e8, m top bits..., sign last) as symbol = top k bits of magnitude, + raw rest + sign
    for k in (8, 9, 10, 11, 12):
        sym = mag >> (15 - k)
        c = np.bincount(sym, minlength=1 << k)
        L = pm_lengths(c.tolist(), 16)
        bits = int((c * L).sum()) + (15 - k) * n + n + 4 * int((c > 0).sum())
        ent = H(c) + (15 - k) * n + n
        r = res.setdefault(k, [0, 0]); r[0] += bits; r[1] += ent
    res.setdefault("N", 0); res["N"] += n
N = res.pop("N")
for k, (b, e) in res.items():
    print(f"prefix {k:2d} bits Huffman + {15-k} raw mant + raw sign: {b/N:.4f} bpw (order-0 entropy {e/N:.4f})")
