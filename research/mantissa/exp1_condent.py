# Exp 1: conditional entropy of the 7-bit mantissa given sign, exponent, position, neighbours.
# Every context below is causal for a decoder that first decodes the whole sign+exponent
# field of a tensor (as the AmaFloat codec does), then mantissas in row-major order.
# Estimators: plug-in (in-sample, biased low) and 2-fold held-out cross-entropy
# (fold = row parity, KT alpha=0.5), the honest one.
# Controls: 'shufSE' = mantissas permuted inside each (sign, exponent) group of the tensor
# (keeps H(M|S,E) exactly, destroys any position/neighbour structure);
# 'rand' = uniform random mantissas.
import json, sys, time
import numpy as np
from mlib import tensors, split, category, layer_of, h_plugin, h_heldout, H, NM

MIN = 65536
CAP = 8 << 20
rng = np.random.default_rng(1234)


def shuffle_within(key, m):
    r1 = rng.random(key.size)
    r2 = rng.random(key.size)
    o1 = np.lexsort((r1, key))
    o2 = np.lexsort((r2, key))
    out = np.empty_like(m)
    out[o2] = m[o1]
    return out


def contexts(s, e, m, R, C):
    """Return dict name -> (ctx int array (flat), nctx). s,e,m are [R,C] arrays."""
    ei = e.astype(np.int64)
    si = s.astype(np.int64)
    ctx = {}
    ctx["none"] = (np.zeros(R * C, np.int64), 1)
    ctx["S"] = (si.ravel(), 2)
    ctx["E"] = (ei.ravel(), 256)
    se = si * 256 + ei
    ctx["SE"] = (se.ravel(), 512)
    # exponent relative to the row / column typical exponent (legit: exps decoded first)
    rmed = np.round(ei.mean(1, keepdims=True)).astype(np.int64)
    cmed = np.round(ei.mean(0, keepdims=True)).astype(np.int64)
    dr = np.clip(ei - rmed, -12, 7) + 12
    dc = np.clip(ei - cmed, -12, 7) + 12
    ctx["E+rowscale"] = ((ei * 20 + dr).ravel(), 256 * 20)
    ctx["E+colscale"] = ((ei * 20 + dc).ravel(), 256 * 20)
    # neighbour exponents (known before mantissas): left, right, up, down
    pad = np.pad(ei, 1, mode="edge")
    nb = (pad[1:-1, :-2] + pad[1:-1, 2:] + pad[:-2, 1:-1] + pad[2:, 1:-1])
    dn = np.clip(4 * ei - nb, -16, 15) + 16  # local contrast
    ctx["E+nbrExp4"] = ((ei * 32 + dn).ravel(), 256 * 32)
    # previous mantissa in the row (causal)
    mi = m.astype(np.int64)
    pm = np.zeros_like(mi)
    pm[:, 1:] = mi[:, :-1]
    ctx["E+prevM"] = ((ei * 128 + pm).ravel(), 256 * 128)
    ctx["E+prevM_hi3"] = ((ei * 8 + (pm >> 4)).ravel(), 256 * 8)
    # mantissa above (previous row, same column)
    um = np.zeros_like(mi)
    um[1:, :] = mi[:-1, :]
    ctx["E+upM"] = ((ei * 128 + um).ravel(), 256 * 128)
    ctx["E+upM_hi3"] = ((ei * 8 + (um >> 4)).ravel(), 256 * 8)
    # positional
    col = np.broadcast_to(np.arange(C)[None, :], (R, C))
    row = np.broadcast_to(np.arange(R)[:, None], (R, C))
    ctx["E+col%16"] = ((ei * 16 + (col % 16)).ravel(), 256 * 16)
    ctx["E+colbucket16"] = ((ei * 16 + (col * 16 // C)).ravel(), 256 * 16)
    ctx["E+rowbucket16"] = ((ei * 16 + (row * 16 // R)).ravel(), 256 * 16)
    ctx["E+row%2"] = ((ei * 2 + (row % 2)).ravel(), 512)
    # mantissa parity / low bits of left neighbour (rounding-artifact hypothesis)
    ctx["E+prevM_lo2"] = ((ei * 4 + (pm & 3)).ravel(), 256 * 4)
    return ctx


def main(model, out):
    f = open(out, "w")
    t0 = time.time()
    for name, shape, w in tensors(model, MIN):
        R, C = w.shape
        if R < 2:
            continue
        if R * C > CAP:  # embeddings: contiguous block of rows from the middle
            r0 = R // 2 - CAP // C // 2
            w = np.asarray(w[r0:r0 + CAP // C])
            R = w.shape[0]
        s, e, m = split(w)
        fold = np.broadcast_to((np.arange(R) % 2)[:, None], (R, C)).ravel()
        key = (s.astype(np.int64) * 256 + e).ravel()
        mflat = m.ravel()
        variants = {
            "real": m,
            "shufSE": shuffle_within(key, mflat).reshape(R, C),
            "rand": rng.integers(0, NM, size=(R, C), dtype=np.uint8),
        }
        for vname, mv in variants.items():
            ctxs = contexts(s, e, mv, R, C)
            row = {"model": model, "tensor": name, "cat": category(name), "layer": layer_of(name),
                   "n": int(R * C), "variant": vname}
            mf = mv.ravel()
            for cname, (cx, nc) in ctxs.items():
                row["pi:" + cname] = h_plugin(cx, mf, nc)
                row["ho:" + cname] = h_heldout(cx, mf, nc, fold)
            f.write(json.dumps(row) + "\n")
        f.flush()
        print(f"{time.time()-t0:7.1f}s {name} {shape}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
