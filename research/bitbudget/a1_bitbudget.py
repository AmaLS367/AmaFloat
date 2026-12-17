"""A1: how many bits does each BF16 weight need, before and after AmaFloat v1 coding.
Per tensor: v1 = hi-byte (sign+7 exp bits) canonical Huffman L12 + raw low byte;
order-0 ideal of hi byte, of full u16; conditional terms H(lo|hi), H(m|s,e), trailing-zero stats."""
import heapq, json, sys, numpy as np, st

def pm_lengths(freq, L):
    # package-merge, length-limited optimal code lengths
    syms = [i for i in range(len(freq)) if freq[i] > 0]
    if len(syms) == 1: 
        out = np.zeros(len(freq), np.int64); out[syms[0]] = 1; return out
    leaves = sorted((freq[i], [i]) for i in syms)
    pk = leaves
    for _ in range(L - 1):
        merged = [(pk[j][0] + pk[j+1][0], pk[j][1] + pk[j+1][1]) for j in range(0, len(pk) - 1, 2)]
        pk = sorted(leaves + merged, key=lambda t: t[0])
    out = np.zeros(len(freq), np.int64)
    for w, items in pk[:2 * len(syms) - 2]:
        for i in items: out[i] += 1
    return out

def H(cnt):
    c = cnt[cnt > 0].astype(np.float64); n = c.sum()
    return float(-(c * np.log2(c / n)).sum())  # total bits

rows = []
glob_len_hist = np.zeros(32, np.int64)       # v1 per-weight total bits
glob_self_hist = np.zeros(200, np.int64)      # order-0 u16 self-info, 0.1-bit bins
glob_raw_width = np.zeros(17, np.int64)       # bit length of raw u16 (user's earlier measure)
tz_hist = np.zeros(8, np.int64)               # trailing zeros of 7-bit mantissa (7 = m==0)
for name, shape, u in st.tensors():
    u = np.asarray(u); n = u.size
    hi = (u >> 8).astype(np.int64); lo = (u & 0xFF).astype(np.int64)
    ch = np.bincount(hi, minlength=256)
    lens = pm_lengths(ch.tolist(), 12)
    v1_bits = int((ch * lens).sum()) + 8 * n
    c16 = np.bincount(u, minlength=65536)
    h16 = H(c16); hhi = H(ch)
    se = (u >> 7).astype(np.int64)            # sign+exp (9 bits)
    m = (u & 0x7F).astype(np.int64)
    cse = np.bincount(se, minlength=512)
    # H(m | s,e) = H(u16) - H(se)
    hse = H(cse)
    tz = np.where(m == 0, 7, np.log2((m & -m).clip(1)).astype(np.int64))
    tzc = np.bincount(tz, minlength=8); tz_hist += tzc
    # per-weight v1 length histogram
    np.add.at(glob_len_hist, lens + 8, ch)
    p = c16[c16 > 0] / n; si = -np.log2(p); idx = np.minimum((si * 10).astype(np.int64), 199)
    np.add.at(glob_self_hist, idx, c16[c16 > 0])
    w = np.where(u == 0, 0, np.floor(np.log2(np.maximum(u, 1))).astype(np.int64) + 1)
    glob_raw_width += np.bincount(w, minlength=17)
    # mantissa entropy under uniform (7 bits) vs conditional
    rows.append(dict(name=name, n=n, v1_bits=v1_bits, hi_H=hhi, u16_H=h16, se_H=hse,
                     m_given_se=h16 - hse, lo_given_hi=h16 - hhi, tz=tzc.tolist()))
N = sum(r["n"] for r in rows)
tot = {k: sum(r[k] for r in rows) / N for k in ["v1_bits", "hi_H", "u16_H", "se_H", "m_given_se", "lo_given_hi"]}
print(json.dumps({"N": N, "per_weight": tot}, indent=1))
print("v1 per-weight bits hist:", {i: int(c) for i, c in enumerate(glob_len_hist) if c})
print("raw u16 bit-width hist (frac):", {i: round(c / N, 4) for i, c in enumerate(glob_raw_width) if c})
print("mantissa trailing zeros frac:", (tz_hist / N).round(5).tolist(), "uniform:", [2**-(k+1) for k in range(7)] + [2**-7])
json.dump(dict(rows=rows, len_hist=glob_len_hist.tolist(), self_hist=glob_self_hist.tolist(),
               raw_width=glob_raw_width.tolist(), tz=tz_hist.tolist(), tot=tot),
          open("results_a1.json", "w"))
