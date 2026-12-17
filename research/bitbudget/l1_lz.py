"""L1: leading-zero (length) coding of BF16 fields on real weights.
For each field: length L = bit_length(v), payload = L-1 bits after the implicit leading one.
Report per weight: raw width, E[payload], H(L|ctx) for many contexts, LZ total = H(L|ctx)+E[payload],
H(payload|L,ctx) (is the payload still compressible?) and full H(field|ctx) (best any coder can do with ctx).
Plug-in entropies (no model cost): lower bounds; realised later with the adaptive coder."""
import json, re, numpy as np, st
def bl(v):  # bit length
    v = v.astype(np.int64); out = np.zeros(v.shape, np.int64); t = v.copy()
    for s in (32, 16, 8, 4, 2, 1):
        m = t >= (1 << s); out[m] += s; t[m] >>= s
    return out + (v > 0)
def Hj(*keys):
    k = np.zeros(keys[0].shape, np.int64); mul = 1
    for a in keys:
        a = a.astype(np.int64); a = a - a.min(); k = k + a * mul; mul *= int(a.max()) + 1
    _, c = np.unique(k, return_counts=True); c = c.astype(np.float64); n = c.sum()
    return float(-(c * np.log2(c / n)).sum()) / n
def ordm(u):  # monotone integer order of bf16
    u = u.astype(np.int64); return np.where(u & 0x8000, 0x8000 - (u & 0x7fff) - 1, 0x8000 + u)
idx = st.load_index()[1]
cache = {}
def get(name):
    n, hdr, _ = st.load_index(); t = hdr[name]; mm = np.memmap(st.MODEL, dtype=np.uint8, mode="r")
    a, b = t["data_offsets"]; return np.array(mm[8 + n + a: 8 + n + b].view(np.uint16))
SAMPLE = []
for name, t in idx.items():
    if t["dtype"] != "BF16" or len(t["shape"]) != 2: continue
    m = re.search(r"layers\.(\d+)\.", name)
    if m and int(m.group(1)) in (3, 18) and "visual" not in name:
        prev = name.replace(f"layers.{m.group(1)}.", f"layers.{int(m.group(1))-1}.")
        SAMPLE.append((name, t["shape"], prev if prev in idx and idx[prev]["shape"] == t["shape"] else None))
acc = {}
def add(key, val, n):
    a = acc.setdefault(key, [0.0, 0]); a[0] += val * n; a[1] += n
if __name__ == '__main__':
    for name, shape, prev in SAMPLE:
        u = get(name); R, C = shape; n = u.size
        hi = (u >> 8); e = (u >> 7) & 0xff; m = u & 0x7f; lo = u & 0xff; s = u >> 15
        U = u.reshape(R, C)
        left = np.concatenate([np.zeros((R, 1), np.uint16), U[:, :-1]], 1).ravel()
        above = np.concatenate([np.zeros((1, C), np.uint16), U[:-1]], 0).ravel()
        E2 = e.reshape(R, C).astype(np.float64)
        rowb = np.repeat(np.round(E2.mean(1) * 4), C)          # row scale (side info, cost ignored here)
        colb = np.tile(np.round(E2.mean(0) * 4), R)
        pu = get(prev) if prev else None
        fields = {
            "lo_byte(v1 raw)": (lo, 8),
            "mantissa7": (m, 7),
            "res_left": (None, None), "res_above": (None, None), "res_prevlayer": (None, None),
        }
        ou = ordm(u)
        def zz(r): return np.where(r >= 0, 2 * r, -2 * r - 1)
        fields["res_left"] = (zz(ou - ordm(left)), 16)
        fields["res_above"] = (zz(ou - ordm(above)), 16)
        if pu is not None: fields["res_prevlayer"] = (zz(ou - ordm(pu)), 16)
        else: fields.pop("res_prevlayer")
        for fname, (v, w) in fields.items():
            L = bl(v); pay = np.maximum(L - 1, 0)
            ctxs = {"none": [], "hi_byte": [hi], "exp": [e], "sign+exp": [s, e],
                    "L_left": [bl(np.concatenate([[0], v[:-1]]))],
                    "row": [rowb], "col": [colb], "row+col": [rowb + colb],
                    "exp+L_left": [e, bl(np.concatenate([[0], v[:-1]]))]}
            if pu is not None:
                pe = (pu >> 7) & 0xff; ctxs["prev_layer_exp"] = [pe]; ctxs["exp+prev_layer_exp"] = [e, pe]
            if fname.startswith("res"): ctxs.pop("hi_byte"); ctxs.pop("exp"); ctxs.pop("sign+exp"); ctxs.pop("exp+L_left", None); ctxs.pop("exp+prev_layer_exp", None)
            add((fname, "raw_width"), w, n); add((fname, "E_payload"), pay.mean(), n)
            add((fname, "removed_bits"), w - pay.mean(), n)
            for cn, cl in ctxs.items():
                hL = Hj(L, *cl) - (Hj(*cl) if cl else 0)
                hF = Hj(v, *cl) - (Hj(*cl) if cl else 0)
                add((fname, f"H(L|{cn})"), hL, n); add((fname, f"H(field|{cn})"), hF, n)
            add((fname, "H(payload|L)"), Hj(v, L) - Hj(L), n)
        print("done", name, flush=True)
    out = {}
    for (f, k), (s_, n) in acc.items(): out.setdefault(f, {})[k] = round(s_ / n, 4)
    json.dump(out, open("results_l1.json", "w"), indent=1)
    for f, d in out.items():
        print("\n==", f); [print(f"  {k:28s} {v:8.4f}") for k, v in d.items()]

