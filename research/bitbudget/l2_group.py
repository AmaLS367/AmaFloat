"""L2: group / shared-length / bitmask variants (plug-in entropies, side info counted per group)."""
import numpy as np, st, re
from l1_lz import bl, Hj, get, SAMPLE
acc = {}
def add(k, v, n): a = acc.setdefault(k, [0.0, 0]); a[0] += v * n; a[1] += n
for name, shape, prev in SAMPLE:
    u = get(name); R, C = shape; n = u.size
    lo = (u & 0xff).astype(np.int64); hi = (u >> 8).astype(np.int64); e = ((u >> 7) & 0xff).astype(np.int64)
    L = bl(lo)
    add("v1 lo raw", 8, n)
    add("LZ per weight, ctx hi", Hj(L, hi) - Hj(hi) + np.maximum(L - 1, 0).mean(), n)
    add("H(lo|hi) bound", Hj(lo, hi) - Hj(hi), n)
    for g in (2, 4, 8, 16, 32, 64):
        Lg = L.reshape(-1, g); Lm = Lg.max(1)
        # shared length: each weight stores Lm bits (no implicit one: other weights may be shorter)
        add(f"group{g:<2d} shared maxL (lo byte)", Hj(Lm) / g + Lm.mean(), n)
        # max length per group + per weight length coded given group max
        add(f"group{g:<2d} maxL + L|maxL,hi + payload", Hj(Lm) / g + (Hj(np.repeat(Lm, g), L, hi) - Hj(np.repeat(Lm, g), hi)) + np.maximum(L - 1, 0).mean(), n)
        # bitmask: 1 bit per weight 'L==8' + others coded
        eg = e.reshape(-1, g); em = eg.max(1)
        add(f"group{g:<2d} block-float exp: maxE + (maxE-e)", Hj(em) / g + Hj(np.repeat(em, g) - e, np.repeat(em, g)) - Hj(np.repeat(em, g)), n)
    add("exp direct H(e)", Hj(e), n)
    # bitmask of top bit of lo (e0) + remaining
    add("bitmask e0 (1 bit/weight, ctx hi) + rest|e0,hi", (Hj(lo >> 7, hi) - Hj(hi)) + (Hj(lo, hi) - Hj(lo >> 7, hi)), n)
    # run-length of L along row
    Lr = L.reshape(R, C); same = (Lr[:, 1:] == Lr[:, :-1]).ravel()
    add("P(L == left L)", same.mean(), n)
for k, (s, n) in acc.items(): print(f"{k:48s} {s/n:8.4f}")
