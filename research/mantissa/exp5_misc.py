# Exp 5: extra hypotheses.
#  (a) general-purpose compressors (zstd/xz/brotli) on the mantissa stream vs random/shuffled
#  (b) rounding artefacts: LSB balance, trailing-zero histogram, mantissa histogram flatness
#  (c) sign <-> mantissa dependence
#  (d) where the H(M|E) gain lives: per |exponent - typical| band
#  (e) Gaussian/Laplace theory: expected H(M|E) for an ideal i.i.d. distribution of the same scale
import json, os, subprocess, sys, tempfile
import numpy as np
from mlib import tensors, split, category, H, h_heldout

SCR = os.environ.get("SCR", tempfile.gettempdir())
rng = np.random.default_rng(5)


def collect(model, limit=64 << 20):
    ms, es, ss = [], [], []
    tot = 0
    for name, shape, w in tensors(model, 65536):
        if "lm_head" in name:
            continue
        w = np.asarray(w).ravel()
        if w.size > 1 << 19:
            w = w[: 1 << 19]
        s, e, m = split(w)
        ms.append(m); es.append(e); ss.append(s)
        tot += w.size
    m = np.concatenate(ms); e = np.concatenate(es); s = np.concatenate(ss)
    return s, e, m


def pack7(m):
    bits = np.unpackbits(m.reshape(-1, 1), axis=1)[:, 1:]  # drop the zero MSB
    return np.packbits(bits.ravel()).tobytes()


def compressors(m, tag):
    res = {}
    n = m.size
    data = pack7(m)
    p = os.path.join(SCR, f"mant_{tag}.bin")
    open(p, "wb").write(data)
    for name, cmd in (("zstd-19", ["zstd", "-19", "--long=27", "-q", "-c", p]),
                      ("xz-9e", ["xz", "-9e", "-T1", "-c", p]),
                      ("brotli-q11", ["brotli", "-q", "11", "-w", "24", "-c", p])):
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
        res[name] = len(out) * 8 / n
    # byte-per-symbol variant (gives byte-oriented compressors an easier alphabet)
    p2 = p + ".u8"
    open(p2, "wb").write(m.tobytes())
    out = subprocess.run(["xz", "-9e", "-T1", "-c", p2], capture_output=True, check=True).stdout
    res["xz-9e(u8)"] = len(out) * 8 / n
    os.remove(p); os.remove(p2)
    return res


def main(model, out):
    f = open(out, "w")
    s, e, m = collect(model)
    N = 32 << 20  # compressor sample: first 32M weights of the concatenated model
    key = s[:N].astype(np.int64) * 256 + e[:N]
    o1 = np.lexsort((rng.random(N), key)); o2 = np.lexsort((rng.random(N), key))
    shuf = np.empty(N, np.uint8); shuf[o2] = m[:N][o1]
    r = {"model": model, "N": N}
    r["real"] = compressors(m[:N], "real")
    r["shufSE"] = compressors(shuf, "shuf")
    r["rand"] = compressors(rng.integers(0, 128, N, dtype=np.uint8), "rand")
    r["H(M)"] = H(np.bincount(m[:N], minlength=128))
    r["H(M|S,E)"] = float(np.nan)
    f.write(json.dumps({"compressors": r}) + "\n"); f.flush()

    # (b) rounding artefacts (first 64M weights of the per-tensor sample, memory)
    s, e, m = s[:64 << 20], e[:64 << 20], m[:64 << 20]
    mi = m.astype(np.int64)
    tz = np.zeros(8, np.int64)
    for k in range(7):
        tz[k] = int(((mi & ((1 << (k + 1)) - 1)) == 0).sum())
    hist = np.bincount(mi, minlength=128)
    f.write(json.dumps({"rounding": {
        "p_lsb1": float((mi & 1).mean()),
        "frac_low_k_bits_zero": {str(k + 1): float(tz[k] / mi.size) for k in range(7)},
        "uniform_expect": {str(k + 1): 2.0 ** -(k + 1) for k in range(7)},
        "mant_hist_min_max_ratio": float(hist.min() / hist.max()),
        "mant_hist": hist.tolist()}}) + "\n")

    # (c) sign-mantissa: I(M;S|E)
    ei = e.astype(np.int64)
    fold = (np.arange(mi.size) >> 10) & 1
    hE = h_heldout(ei, mi, 256, fold)
    hSE = h_heldout(ei * 2 + s, mi, 512, fold)
    f.write(json.dumps({"sign": {"H(M|E)": hE, "H(M|S,E)": hSE}}) + "\n")

    # (d) gain by exponent band (relative to the per-tensor modal exponent is approximated by
    #     the global modal exponent of the concatenation; good enough to show the shape)
    cnt = np.bincount(ei, minlength=256)
    rows = []
    for e_ in np.nonzero(cnt > 10000)[0]:
        sel = ei == e_
        rows.append({"e": int(e_) - 127, "share": float(cnt[e_] / mi.size),
                     "H(M|e)": H(np.bincount(mi[sel], minlength=128))})
    f.write(json.dumps({"by_exponent": rows}) + "\n")

    # (e) theory: H(M|E) of i.i.d. Gaussian / Laplace samples rounded to bf16
    th = {}
    for dist in ("gauss", "laplace"):
        x = rng.standard_normal(16 << 20) if dist == "gauss" else rng.laplace(size=16 << 20)
        x = (x * 0.02).astype(np.float32)
        u = x.view(np.uint32)
        b = ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)
        ss, ee, mm = split(b)
        th[dist] = {"H(M)": H(np.bincount(mm, minlength=128)),
                    "H(M|E)": h_heldout(ee.astype(np.int64), mm.astype(np.int64), 256,
                                        (np.arange(b.size) >> 10) & 1)}
    f.write(json.dumps({"theory_iid": th}) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
