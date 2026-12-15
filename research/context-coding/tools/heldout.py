# Generalisation of block codebooks: (i) other half of the same tensor, (ii) other layers of the same type.
# Fallback for blocks no learned book can code: the tensor's own global table (stored anyway).
import sys, os, glob, json, math, re, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import ctx2
from ctx2 import hist_rows, lloyd, agg, huff_lens, ttype
SAMPLE = 1_000_000
CFG = [(B, K) for B in (64, 256, 1024) for K in (4, 16, 64)]

def blocks(fn, sym, B):
    u = np.load(fn, mmap_mode='r'); R, C = u.shape
    rows = max(1, min(R, SAMPLE // C)); r0 = (R - rows) // 2; us = np.asarray(u[r0:r0 + rows])
    S = ((us >> 8) if sym == 'hi' else ((us >> 7) & 0xff)).astype(np.int64).ravel()
    nbk = S.size // B
    return hist_rows(S[:nbk * B].reshape(nbk, B), nbk)

def eval_books(Hb, books, glob_len, K, B):
    lens = np.vstack([books, glob_len[None]]).astype(np.float64)
    lens = np.where(lens == 0, 64.0, lens)
    cost = Hb.astype(np.float64) @ lens.T
    best = cost.min(1)
    idb = math.ceil(math.log2(K + 1))
    return (best.sum() + idb * len(Hb)) / (Hb.sum()), (cost.argmin(1) == K).mean()

def books_from(Hb, K, L):
    a = lloyd(Hb, K); C = agg(a, Hb, K)
    return np.stack([huff_lens(C[k], L) for k in range(K)])

def layer(fn):
    m = re.search(r'layers\.(\d+)\.', fn); return int(m.group(1)) if m else None

out = open(sys.argv[2], 'a'); model = os.path.basename(sys.argv[1].rstrip('/'))
files = sorted(glob.glob(f'{sys.argv[1]}/*.npy'))
bytype = {}
for f in files:
    if layer(f) is not None: bytype.setdefault(ttype(os.path.basename(f)), []).append(f)
for t, fl in bytype.items():
    fl = sorted(fl, key=layer)
    if len(fl) < 2: continue
    A, Bset = fl[:len(fl) // 2], fl[len(fl) // 2:]
    for sym in ('hi', 'exp8'):
        for L in (8, 12):
            for B, K in CFG:
                HA = [blocks(f, sym, B) for f in A]; HB = [blocks(f, sym, B) for f in Bset]
                shared = books_from(np.vstack(HA), K, L)
                for f, Hb in zip(Bset, HB):
                    g = huff_lens(Hb.sum(0), L); n = Hb.sum()
                    base = (Hb.sum(0) * g).sum() / n
                    cross, fb = eval_books(Hb, shared, g, K, B)
                    # within-tensor: train on even 64-block chunks, test on odd
                    tr = (np.arange(len(Hb)) // 64) % 2 == 0
                    own = books_from(Hb[tr], K, L)
                    w_ho, fb2 = eval_books(Hb[~tr], own, g, K, B)
                    base_te = (Hb[~tr].sum(0) * g).sum() / Hb[~tr].sum()
                    # in-sample with fallback (same accounting, ids log2(K+1))
                    ins, _ = eval_books(Hb, books_from(Hb, K, L), g, K, B)
                    out.write(json.dumps(dict(model=model, type=t, tensor=os.path.basename(f)[:-4], sym=sym, L=L, B=B, K=K,
                        base=base, cross=cross, cross_fallback=fb, within_ho=w_ho, base_test=base_te, within_fallback=fb2, insample=ins)) + '\n')
                out.flush()
    print(t, flush=True)
