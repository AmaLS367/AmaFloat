# Exp 6: learned mantissa predictor (MLP, softmax over 128 mantissas).
# Train on even layers, test on odd layers (whole tensors never seen in training).
# Features are causal for a decoder that has all signs/exponents and the mantissas
# before the current one in row-major order (+ the previous layer, fully decoded).
# Baselines on the same test samples: uniform (7 bits), count model P(m | e_rel_row)
# fitted on the training layers, and per-tensor exponent-histogram formula (exp4).
import json, sys, time
import numpy as np
from mlib import tensors, split, category, layer_of
from exp4_realcode import formula_P

rng = np.random.default_rng(11)
ROWS = 64           # sampled rows per tensor
COLS = 128          # sampled columns per sampled row (memory)
CATS = ["attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down", "la_qkv", "la_z", "la_out"]


def oh(x, lo, hi):
    x = np.clip(x, lo, hi) - lo
    out = np.zeros((x.size, hi - lo + 1), np.float32)
    out[np.arange(x.size), x] = 1
    return out


def feats(w, prev, rows, cat, shuffle_m=False):
    s, e, m = split(w)
    ei = e.astype(np.int64); mi = m.astype(np.int64)
    if shuffle_m:  # control: permute mantissas within (sign, exponent) of the tensor
        key = (s.astype(np.int64) * 256 + ei).ravel()
        o1 = np.lexsort((rng.random(key.size), key)); o2 = np.lexsort((rng.random(key.size), key))
        mf = mi.ravel(); ms = np.empty_like(mf); ms[o2] = mf[o1]; mi = ms.reshape(mi.shape)
    R, C = w.shape
    rmean = np.round(ei.mean(1)).astype(np.int64)
    cmean = np.round(ei.mean(0)).astype(np.int64)
    mode = int(np.bincount(ei.ravel()).argmax())
    pe = np.pad(ei, 1, mode="edge")
    pm = np.pad(mi, 1, mode="constant")
    pll = np.pad(mi, ((0, 0), (2, 0)), mode="constant")
    F, Y, E = [], [], []
    for r in rows:
        cols = np.arange(C)
        e0 = ei[r]
        f = [oh(e0 - rmean[r], -12, 7), oh(e0 - cmean, -12, 7), oh(e0 - mode, -12, 7),
             oh(pm[r + 1, cols] >> 4, 0, 7),          # left mantissa hi3
             oh(pll[r, cols] >> 4, 0, 7),             # left-left mantissa hi3
             oh(pm[r, cols + 1] >> 4, 0, 7),          # up mantissa hi3
             oh(pe[r + 1, cols] - e0, -4, 4), oh(pe[r + 1, cols + 2] - e0, -4, 4),
             oh(pe[r, cols + 1] - e0, -4, 4), oh(pe[r + 2, cols + 1] - e0, -4, 4),
             s[r][:, None].astype(np.float32)]
        if prev is not None:
            ps, pe_, pm_ = split(prev[r])
            f += [oh(pm_.astype(np.int64) >> 4, 0, 7), oh(pe_.astype(np.int64) - e0, -4, 4)]
        else:
            f += [np.zeros((C, 8), np.float32), np.zeros((C, 9), np.float32)]
        c = np.zeros((C, len(CATS)), np.float32)
        if cat in CATS:
            c[:, CATS.index(cat)] = 1
        f.append(c)
        sel = np.sort(rng.choice(C, min(COLS, C), replace=False))
        F.append(np.concatenate(f, 1)[sel]); Y.append(mi[r][sel]); E.append(np.stack([e0, e0 - rmean[r]], 1)[sel])
    return np.concatenate(F), np.concatenate(Y), np.concatenate(E)


def build(model, shuffle_m=False):
    store = {}
    for name, shape, w in tensors(model, 65536):
        cat = category(name)
        if cat in CATS:
            store[(cat, layer_of(name))] = (name, w)
    tr, te = [], []
    for (cat, L), (name, w) in sorted(store.items()):
        prev = store.get((cat, L - 1))
        prev = prev[1] if prev is not None and prev[1].shape == w.shape else None
        rows = rng.choice(np.arange(1, w.shape[0] - 1), ROWS, replace=False)
        X, Y, E = feats(np.asarray(w), None if prev is None else np.asarray(prev), rows, cat, shuffle_m)
        Pf = formula_P(split(np.asarray(w))[1])
        lf = -np.log2(Pf[E[:, 0], Y])
        (tr if L % 2 == 0 else te).append((X, Y, E, lf))
    cat_ = lambda L, i: np.concatenate([t[i] for t in L])
    return [cat_(tr, i) for i in range(4)], [cat_(te, i) for i in range(4)]


def train_mlp(X, Y, Xt, Yt, H=128, epochs=6, lr=2e-3, bs=4096):
    d = X.shape[1]
    W1 = (rng.standard_normal((d, H)) * np.sqrt(2 / d)).astype(np.float32); b1 = np.zeros(H, np.float32)
    W2 = (rng.standard_normal((H, 128)) * 0.01).astype(np.float32); b2 = np.zeros(128, np.float32)
    params = [W1, b1, W2, b2]
    mom = [np.zeros_like(p) for p in params]; vel = [np.zeros_like(p) for p in params]
    t = 0
    def fwd(Xb):
        h = np.maximum(Xb @ W1 + b1, 0)
        z = h @ W2 + b2
        z -= z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return h, lp
    def evalce(Xe, Ye):
        tot = 0.0
        for i in range(0, Xe.shape[0], 65536):
            _, lp = fwd(Xe[i:i + 65536])
            tot += -lp[np.arange(lp.shape[0]), Ye[i:i + 65536]].sum()
        return tot / Xe.shape[0] / np.log(2)
    log = []
    for ep in range(epochs):
        perm = rng.permutation(X.shape[0])
        for i in range(0, X.shape[0], bs):
            idx = perm[i:i + bs]
            Xb, Yb = X[idx], Y[idx]
            h, lp = fwd(Xb)
            g = np.exp(lp); g[np.arange(len(idx)), Yb] -= 1; g /= len(idx)
            gW2 = h.T @ g; gb2 = g.sum(0)
            gh = g @ W2.T; gh[h <= 0] = 0
            gW1 = Xb.T @ gh; gb1 = gh.sum(0)
            t += 1
            for p, gr, mo, ve in zip(params, [gW1, gb1, gW2, gb2], mom, vel):
                mo *= 0.9; mo += 0.1 * gr
                ve *= 0.999; ve += 0.001 * gr * gr
                p -= lr * (mo / (1 - 0.9 ** t)) / (np.sqrt(ve / (1 - 0.999 ** t)) + 1e-8)
        log.append({"epoch": ep, "train": evalce(X[:500000], Y[:500000]), "test": evalce(Xt, Yt)})
        print(log[-1], flush=True)
    return log, sum(p.size for p in params)


def count_model(E, Y, Et, Yt):
    key = lambda E_: E_[:, 0] * 20 + np.clip(E_[:, 1], -12, 7) + 12
    c = np.bincount(key(E) * 128 + Y, minlength=256 * 20 * 128).reshape(-1, 128) + 0.5
    lp = np.log2(c / c.sum(1, keepdims=True))
    return float(-lp[key(Et), Yt].mean())


def main(model, out):
    f = open(out, "w")
    for variant in ("real", "shufSE"):
        t0 = time.time()
        (X, Y, E, lf), (Xt, Yt, Et, lft) = build(model, shuffle_m=(variant == "shufSE"))
        print(variant, X.shape, Xt.shape, time.time() - t0, flush=True)
        log, npar = train_mlp(X, Y, Xt, Yt)
        r = {"model": model, "variant": variant, "n_train": int(X.shape[0]), "n_test": int(Xt.shape[0]),
             "params": int(npar), "uniform": 7.0,
             "count_E_rowrel(train layers)": count_model(E, Y, Et, Yt),
             "formula(test tensor exps)": float(lft.mean()),
             "mlp_test": log[-1]["test"], "mlp_train": log[-1]["train"], "curve": log,
             "mlp_param_cost_bpw": npar * 16 / 600e6}
        f.write(json.dumps(r) + "\n"); f.flush()
        print(json.dumps({k: v for k, v in r.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
