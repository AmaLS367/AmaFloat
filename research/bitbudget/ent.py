import numpy as np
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

