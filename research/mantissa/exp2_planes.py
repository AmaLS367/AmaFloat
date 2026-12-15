# Exp 2: bit-plane analysis of the mantissa, inter-layer correlations, duplicates.
import hashlib, json, sys, time
from collections import defaultdict
import numpy as np
from mlib import tensors, split, category, layer_of, h_plugin, h_heldout, to_f32, H

MIN = 65536
CAP = 8 << 20
rng = np.random.default_rng(99)


def cap(w):
    R, C = w.shape
    if R * C > CAP:
        r0 = R // 2 - CAP // C // 2
        w = np.asarray(w[r0:r0 + CAP // C])
    return np.asarray(w)


def planes(name, w, f, variant):
    s, e, m = split(w)
    R, C = w.shape
    fold = np.broadcast_to((np.arange(R) % 2)[:, None], (R, C)).ravel()
    ei = e.astype(np.int64).ravel()
    mi = m.astype(np.int64)
    left = np.zeros_like(mi)
    left[:, 1:] = mi[:, :-1]
    up = np.zeros_like(mi)
    up[1:, :] = mi[:-1, :]
    mi = mi.ravel(); left = left.ravel(); up = up.ravel()
    row = {"tensor": name, "cat": category(name), "n": int(R * C), "variant": variant, "planes": []}
    for k in range(6, -1, -1):
        b = (mi >> k) & 1
        hi = mi >> (k + 1)          # higher mantissa bits (already decoded)
        nhi = 1 << (6 - k)
        lb = (left >> k) & 1
        ub = (up >> k) & 1
        c_e = ei
        c_eh = ei * nhi + hi
        c_ehl = c_eh * 4 + lb * 2 + ub
        p = {
            "bit": k,
            "p1": float(b.mean()),
            "H": H(np.bincount(b, minlength=2)),
            "H|E": h_heldout(c_e, b, 256, fold, nsym=2),
            "H|E,hi": h_heldout(c_eh, b, 256 * nhi, fold, nsym=2),
            "H|E,hi,nbr": h_heldout(c_ehl, b, 256 * nhi * 4, fold, nsym=2),
            "corr_left": float(np.corrcoef(b, lb)[0, 1]) if b.std() > 0 else 0.0,
            "corr_up": float(np.corrcoef(b, ub)[0, 1]) if b.std() > 0 else 0.0,
        }
        row["planes"].append(p)
    f.write(json.dumps(row) + "\n")


def interlayer(model, f):
    groups = defaultdict(list)
    for name, shape, w in tensors(model, MIN):
        if layer_of(name) >= 0 and "visual" not in name and not name.startswith("mtp."):
            groups[(category(name), tuple(shape))].append((layer_of(name), name))
    store = {}
    for name, shape, w in tensors(model, MIN):
        store[name] = w
    for (cat, shape), lst in groups.items():
        lst.sort()
        for (l0, n0), (l1, n1) in zip(lst, lst[1:]):
            a = np.asarray(store[n0]).ravel()
            b = np.asarray(store[n1]).ravel()
            if a.size > CAP:
                a = a[:CAP]; b = b[:CAP]
            sa, ea, ma = split(a)
            sb, eb, mb = split(b)
            fold = (np.arange(b.size) // shape[-1]) % 2
            ebi = eb.astype(np.int64)
            perm = rng.permutation(a.size)
            r = {"cat": cat, "shape": list(shape), "l0": l0, "l1": l1,
                 "corr_val": float(np.corrcoef(to_f32(a), to_f32(b))[0, 1]),
                 "corr_mant": float(np.corrcoef(ma.astype(float), mb.astype(float))[0, 1]),
                 "H(M|E)": h_heldout(ebi, mb, 256, fold),
                 "H(M|E,Mprev_hi3)": h_heldout(ebi * 8 + (ma >> 4), mb, 256 * 8, fold),
                 "H(M|E,Mprev_hi3)_shuf": h_heldout(ebi * 8 + (ma[perm] >> 4), mb, 256 * 8, fold),
                 "H(M|E,Eprev)": h_heldout(ebi * 256 + ea, mb, 256 * 256, fold),
                 "H(M|E,Sprev,Mprev_hi2)": h_heldout((ebi * 2 + sa) * 4 + (ma >> 5), mb, 256 * 8, fold),
                 "H(word)": H(np.bincount(b, minlength=65536)),
                 "H(word xor prev)": H(np.bincount(a ^ b, minlength=65536)),
                 "H(word - prev)": H(np.bincount((b.astype(np.int64) - a) & 0xFFFF, minlength=65536)),
                 }
            f.write(json.dumps(r) + "\n")
            f.flush()


def dups(model, f):
    seen = {}
    for name, shape, w in tensors(model, 1):
        h = hashlib.sha1(np.ascontiguousarray(w).tobytes()).hexdigest()
        if h in seen:
            f.write(json.dumps({"dup": name, "of": seen[h], "n": int(w.size)}) + "\n")
        else:
            seen[h] = name
        if w.size >= MIN and w.shape[0] > 1:
            rows = np.ascontiguousarray(w).view(np.dtype((np.void, w.shape[1] * 2))).ravel()
            u, cnt = np.unique(rows, return_counts=True)
            nd = int((cnt - 1).sum())
            if nd:
                f.write(json.dumps({"dup_rows": name, "extra_copies": nd, "rows": int(w.shape[0])}) + "\n")


def main(model, out):
    f = open(out, "w")
    t0 = time.time()
    for name, shape, w in tensors(model, MIN):
        if w.shape[0] < 2:
            continue
        w = cap(w)
        planes(name, w, f, "real")
        s, e, m = split(w)
        key = (s.astype(np.int64) * 256 + e).ravel()
        o1 = np.lexsort((rng.random(key.size), key)); o2 = np.lexsort((rng.random(key.size), key))
        mf = m.ravel(); ms = np.empty_like(mf); ms[o2] = mf[o1]
        planes(name, ((w & 0xFF80) | ms.reshape(w.shape)).astype(np.uint16), f, "shufSE")
        f.flush()
        print(f"{time.time()-t0:7.1f}s {name}", flush=True)
    fi = open(out.replace(".jsonl", "_inter.jsonl"), "w")
    interlayer(model, fi)
    fd = open(out.replace(".jsonl", "_dups.jsonl"), "w")
    dups(model, fd)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
