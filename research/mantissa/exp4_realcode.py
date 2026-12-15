# Exp 4: real, bit-exact compression of the mantissa stream of whole models.
# Every stream is actually encoded with the range coder, decoded and compared bit by bit.
# Sizes include all per-tensor metadata (header + tables where a scheme needs them).
#
# Schemes (mantissa only; sign+exponent are assumed decoded first, as in the AmaFloat codec):
#   raw          7 bits/weight
#   adSE         adaptive binary-tree coder, context = (sign, exponent)       no tables
#   adE_row      adaptive, context = (exponent, exponent - row mean exponent)  no tables
#   formula      static P(m|e) derived ONLY from the tensor's exponent histogram
#                (log-density interpolated across binades)                    no tables
#   formula+ad   adaptive coder initialised from `formula`                      no tables
#   static       two-pass per-tensor table P(m|e), 8-bit quantised, stored      tables counted
import json, subprocess, sys, time, os
import numpy as np
from mlib import tensors, split, category, layer_of
from mstat import rc_encode, rc_decode, tree_probs

HDR_BITS = 64  # per tensor per scheme: stream length


def formula_P(e):
    """P[256,128]: P(m|e) from the exponent histogram only."""
    cnt = np.bincount(e.ravel(), minlength=256).astype(np.float64)
    P = np.full((256, 128), 1.0 / 128)
    used = np.nonzero(cnt)[0]
    if used.size < 2:
        return P
    # density per unit |w| at binade e is cnt/2^e; work in log2 domain, x = e + 0.5 (binade midpoint)
    lg = np.log2(cnt[used]) - used
    xs = used + 0.5
    m = np.arange(128)
    for e_ in used:
        xm = e_ + np.log2(1.0 + (m + 0.5) / 128.0)
        ld = np.interp(xm, xs, lg)  # linear interpolation, flat beyond the ends
        # extrapolate at the ends with the slope of the nearest segment
        if e_ == used[0] and used.size > 1:
            sl = (lg[1] - lg[0]) / (xs[1] - xs[0])
            ld = lg[0] + sl * (xm - xs[0])
        if e_ == used[-1] and used.size > 1:
            sl = (lg[-1] - lg[-2]) / (xs[-1] - xs[-2])
            ld = lg[-1] + sl * (xm - xs[-1])
        p = np.exp2(ld - ld.max())
        P[e_] = p / p.sum()
    return P


def static_tables(e, m):
    """Per-exponent 8-bit quantised tables for exponents with >= 2048 samples; others uniform."""
    cnt = np.bincount(e.astype(np.int64) * 128 + m, minlength=256 * 128).reshape(256, 128).astype(np.float64)
    tot = cnt.sum(1)
    P = np.full((256, 128), 1.0 / 128)
    nt = 0
    for e_ in np.nonzero(tot >= 2048)[0]:
        q = np.maximum(np.round(cnt[e_] / tot[e_] * 255 * 128 / 128), 1)  # 8-bit levels, >=1
        P[e_] = q / q.sum()
        nt += 1
    meta = nt * (8 + 128 * 8)  # exponent id + 128 bytes
    return P, meta


def code(ctx, sym, nctx, init=None, adapt=True):
    n = sym.size
    out = np.zeros(n * 2 + 64, np.uint8)
    ini = np.zeros(0) if init is None else init
    L = rc_encode(ctx, sym, nctx, 7, out, ini, adapt)
    buf = np.concatenate([out[:L], np.zeros(8, np.uint8)])
    dec = np.zeros(n, np.int64)
    rc_decode(buf, n, ctx, nctx, 7, dec, ini, adapt)
    ok = bool((dec == sym).all())
    return L * 8 + HDR_BITS, ok


SCHEMES = ("adSE", "adE_row", "formula", "formula+ad", "static")
CHUNK = 8 << 20  # big tensors (embeddings) are coded in independent row chunks (memory)


def code_block(w):
    s, e, m = split(w)
    mm = m.ravel().astype(np.int64)
    ei = e.ravel().astype(np.int64)
    se = (s.ravel().astype(np.int64) * 256 + ei)
    rmed = np.round(e.astype(np.float64).mean(1, keepdims=True)).astype(np.int64)
    dr = (np.clip(e.astype(np.int64) - rmed, -12, 7) + 12).ravel()
    Pf = formula_P(e)
    Ps, meta = static_tables(ei, mm)
    res = {}
    res["adSE"] = code(se, mm, 512)
    res["adE_row"] = code(ei * 20 + dr, mm, 256 * 20)
    res["formula"] = code(ei, mm, 256, tree_probs(Pf), False)
    res["formula+ad"] = code(ei, mm, 256, tree_probs(Pf), True)
    b, ok = code(ei, mm, 256, tree_probs(Ps), False)
    res["static"] = (b + meta, ok)
    return res


def main(model, out):
    f = open(out, "w")
    tot = {}
    allok = True
    t0 = time.time()
    for name, shape, w in tensors(model, 1):
        R, C = w.shape
        n = w.size
        row = {"tensor": name, "cat": category(name), "n": int(n), "raw": 7 * n}
        if n < 4096:
            # tiny tensors (norms, biases): store raw, scheme overhead would dominate
            for k in SCHEMES:
                row[k] = 7 * n
            row["ok"] = True
        else:
            rows_per = max(1, CHUNK // C)
            acc = {k: 0 for k in SCHEMES}
            ok = True
            nch = 0
            for r0 in range(0, R, rows_per):
                res = code_block(np.ascontiguousarray(w[r0:r0 + rows_per]))
                for k, v in res.items():
                    acc[k] += v[0]
                    ok &= v[1]
                nch += 1
            row.update(acc)
            row["ok"] = bool(ok)
            row["chunks"] = nch
        allok &= row["ok"]
        for k, v in row.items():
            if isinstance(v, int) and not isinstance(v, bool) and k not in ("n", "chunks"):
                tot[k] = tot.get(k, 0) + v
        tot["n"] = tot.get("n", 0) + n
        f.write(json.dumps(row) + "\n")
        f.flush()
        print(f"{time.time()-t0:7.1f}s {name} ok={row['ok']}", flush=True)
    tot["all_ok"] = allok
    tot["bpw"] = {k: v / tot["n"] for k, v in tot.items() if isinstance(v, int) and not isinstance(v, bool) and k != "n"}
    f.write(json.dumps({"TOTAL": tot}) + "\n")
    print(json.dumps(tot["bpw"], indent=1), "all_ok", allok)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
