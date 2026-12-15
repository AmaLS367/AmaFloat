# Exp 3: value predictors from lossless float compression (FPC/fpzip family) on BF16 weights.
# For each predictor P the residual r = w XOR P (or w - P in the order-preserving integer
# view) is entropy-coded as hi byte + lo byte|hi byte (held-out, 2-fold by row parity).
# Mantissa share: H(res_m | res_se) vs baseline H(m | s,e).
import json, sys, time
import numpy as np
from mlib import tensors, split, category, layer_of, h_heldout, to_f32, from_f32_rne
from mstat import fcm_predict, dfcm_predict

MIN = 65536
CAP = 4 << 20
rng = np.random.default_rng(7)


def ord16(w):  # sign-magnitude -> monotone unsigned
    w = w.astype(np.int64)
    return np.where(w & 0x8000, 0x7FFF - (w & 0x7FFF), w + 0x8000).astype(np.int64)


def unord16(o):
    o = o.astype(np.int64)
    return np.where(o >= 0x8000, o - 0x8000, (0x7FFF - o) | 0x8000).astype(np.uint16)


def cost(res, fold):
    """bits/weight of a 16-bit residual: hi byte + lo byte | hi byte; and the 7 low bits | 9 high."""
    r = res.astype(np.int64)
    hi = r >> 8
    lo = r & 0xFF
    h_hi = h_heldout(np.zeros_like(hi), hi, 1, fold, nsym=256)
    h_lo = h_heldout(hi, lo, 256, fold, nsym=256)
    se = r >> 7
    m = r & 0x7F
    h_se = h_heldout(np.zeros_like(se), se, 1, fold, nsym=512)
    h_m = h_heldout(se, m, 512, fold, nsym=128)
    return {"bytes": h_hi + h_lo, "se": h_se, "m|se": h_m, "total9+7": h_se + h_m}


def predictions(w2, prev_layer):
    R, C = w2.shape
    flat = w2.ravel()
    P = {}
    P["zero"] = np.zeros_like(flat)
    left = np.zeros_like(w2); left[:, 1:] = w2[:, :-1]
    up = np.zeros_like(w2); up[1:, :] = w2[:-1, :]
    ul = np.zeros_like(w2); ul[1:, 1:] = w2[:-1, :-1]
    P["left"] = left.ravel()
    P["up"] = up.ravel()
    fl, fu, ful = to_f32(left), to_f32(up), to_f32(ul)
    P["lorenzo2d"] = from_f32_rne(fl + fu - ful).ravel()
    P["avg_lu"] = from_f32_rne(0.5 * (fl + fu)).ravel()
    for o, tb in ((1, 16), (2, 20), (3, 22)):
        P[f"fcm{o}"] = fcm_predict(flat, o, tb)
    for o, tb in ((1, 16), (2, 20)):
        # DFCM on the order-preserving view, mapped back
        P[f"dfcm{o}"] = unord16(dfcm_predict(ord16(flat).astype(np.uint16), o, tb).astype(np.int64))
    # column-major FCM (walk down columns)
    P["fcm2_col"] = fcm_predict(np.ascontiguousarray(w2.T).ravel(), 2, 20).reshape(C, R).T.ravel()
    if prev_layer is not None:
        P["prev_layer"] = prev_layer.ravel()
    return P


def run(model, out):
    f = open(out, "w")
    t0 = time.time()
    last = {}
    for name, shape, w in tensors(model, MIN):
        R, C = w.shape
        if R < 2:
            continue
        w2 = np.asarray(w[: max(2, min(R, CAP // C))])
        cat = category(name)
        L = layer_of(name)
        prev = last.get((cat, tuple(w2.shape), L - 1)) if L > 0 else None
        last[(cat, tuple(w2.shape), L)] = w2  # memmap-backed view, no copy
        s, e, m = split(w2)
        kk = (s.astype(np.int64) * 256 + e).ravel()
        o1 = np.lexsort((rng.random(kk.size), kk)); o2 = np.lexsort((rng.random(kk.size), kk))
        mf = m.ravel(); ms = np.empty_like(mf); ms[o2] = mf[o1]
        shuf = ((w2 & 0xFF80) | ms.reshape(w2.shape)).astype(np.uint16)
        fold = np.broadcast_to((np.arange(w2.shape[0]) % 2)[:, None], w2.shape).ravel()
        for variant, ww in (("real", w2), ("shufSE", shuf)):
            P = predictions(ww, prev if variant == "real" else None)
            flat = ww.ravel()
            row = {"model": model, "tensor": name, "cat": cat, "n": int(flat.size), "variant": variant}
            for pn, p in P.items():
                c = cost(flat ^ p, fold)
                d = cost((ord16(flat) - ord16(p)) & 0xFFFF, fold)
                row[pn] = {"xor": c, "sub": d, "hit": float((p == flat).mean()),
                           "hit_m_given_se": float(((p & 0x7F) == (flat & 0x7F))[(p >> 7) == (flat >> 7)].mean())
                           if ((p >> 7) == (flat >> 7)).any() else 0.0}
            f.write(json.dumps(row) + "\n")
        f.flush()
        print(f"{time.time()-t0:7.1f}s {name}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
