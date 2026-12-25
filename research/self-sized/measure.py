"""Bits/weight of BF16 codes whose length depends on the value itself (no frequency table)
vs the current Huffman on the high byte. Usage: measure.py model.safetensors [...]"""
import json, sys, heapq, numpy as np

def tensors(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little"); hdr = json.loads(f.read(n)); base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    for name, t in hdr.items():
        if name == "__metadata__" or t["dtype"] != "BF16" or len(t["shape"]) != 2: continue
        a, b = t["data_offsets"]
        yield name, np.frombuffer(mm[base + a: base + b], dtype=np.uint16)

def huff_bits(counts):
    c = [x for x in counts if x]
    if len(c) == 1: return float(c[0])
    h = list(map(float, c)); heapq.heapify(h); tot = 0.0
    while len(h) > 1:
        s = heapq.heappop(h) + heapq.heappop(h); tot += s; heapq.heappush(h, s)
    return tot  # sum of count*len

def ent(counts):
    p = counts[counts > 0] / counts.sum(); return float(-(p * np.log2(p)).sum()) * counts.sum()

QMAX = 15
def rice_cost(ecnt, etop, k):
    """exponent coded as d = etop - e with Rice(k); q >= QMAX or e > etop -> escape (QMAX ones + 8 raw bits)."""
    e = np.arange(256); d = etop - e; q = np.where(d >= 0, d >> k, QMAX)
    cost = np.where(q < QMAX, q + 1 + k, QMAX + 8)
    return float((cost * ecnt).sum())

def expgolomb_cost(ecnt, etop, k):
    e = np.arange(256); d = etop - e
    v = np.where(d >= 0, d, 0) + (1 << k)
    cost = 2 * np.floor(np.log2(v)).astype(int) + 1 - k
    cost = np.where((d >= 0) & (cost < QMAX + 8), cost, QMAX + 8 + 1)
    return float((cost * ecnt).sum())

def tz_cost(w):
    """drop trailing zero mantissa bits, 3-bit length field."""
    m = (w & 0x7F).astype(np.int64); tz = np.where(m == 0, 7, 0)
    for b in range(6, -1, -1):
        tz = np.where((m != 0) & (m % (1 << b) == 0) & (tz == 0), b, tz)
    return float((16 - tz + 3).sum())

for path in sys.argv[1:]:
    T = dict(n=0, hi_huff=0, exp_ent=0, mant_ent_given_e=0, rice=0, rice0=0, eg=0, tz=0)
    for name, w in tensors(path):
        n = w.size; T["n"] += n
        hi = np.bincount(w >> 8, minlength=256)
        T["hi_huff"] += huff_bits(hi) + 8 * n
        ex = np.bincount((w >> 7) & 0xFF, minlength=256)
        T["exp_ent"] += ent(ex) + 8 * n
        # H(mantissa | exponent) to see whether sign+mantissa are compressible at all
        joint = np.bincount(w & 0x7FFF, minlength=1 << 15).reshape(256, 128)
        T["mant_ent_given_e"] += sum(ent(r) for r in joint if r.sum()) + ent(ex) + n  # + sign bit raw
        emax = int(np.nonzero(ex)[0].max())
        T["rice0"] += rice_cost(ex, emax, 0) + 8 * n  # zero params beyond e_max: plain unary from top
        T["rice"] += min(rice_cost(ex, t, k) for t in range(emax - 6, emax + 1) for k in range(4)) + 8 * n
        T["eg"] += min(expgolomb_cost(ex, t, k) for t in range(emax - 6, emax + 1) for k in range(4)) + 8 * n
        if n <= 4_000_000: T["tz"] += tz_cost(w)
        else: T["tz"] += tz_cost(w[:: max(1, n // 1_000_000)]) * n / len(w[:: max(1, n // 1_000_000)])
    n = T.pop("n")
    print(f"\n{path}  ({n/1e6:.0f}M weights)")
    lab = dict(hi_huff="current: Huffman(hi byte) + raw lo byte", exp_ent="ideal: entropy(exponent) + raw sign/mant",
               mant_ent_given_e="ideal: H(exp) + H(mant|exp) + sign", rice0="self-sized: unary(e_max - e)",
               rice="self-sized: Rice(k) from e_top, 2 params/tensor", eg="self-sized: exp-Golomb(k), 2 params/tensor",
               tz="self-sized: trim mantissa trailing zeros")
    for k, v in T.items(): print(f"  {v/n:6.3f} bit  {100*v/n/16:5.1f}%  {lab[k]}")
