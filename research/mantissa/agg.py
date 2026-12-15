# Aggregate results/*.jsonl into markdown tables (stdout) and results/summary.json.
import glob, json, os, sys
from collections import defaultdict
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODELS = ["Qwen3-0.6B", "Qwen3.5-0.8B"]
SKIP_DUP = {"lm_head"}  # Qwen3-0.6B lm_head == embed_tokens (tied), counted once
summary = {}


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def wavg(rows, key, w="n"):
    v = [(r[w], key(r)) for r in rows]
    v = [(a, b) for a, b in v if b is not None and np.isfinite(b)]
    if not v:
        return float("nan")
    a = np.array(v)
    return float((a[:, 0] * a[:, 1]).sum() / a[:, 0].sum())


def exp1():
    print("\n## exp1: H(M | context), bits per mantissa, weighted by weights (held-out / plug-in)\n")
    out = {}
    for M in MODELS:
        rows = [r for r in load(f"{R}/exp1_{M}.jsonl") if r["cat"] not in SKIP_DUP]
        if not rows:
            continue
        ctxs = [k[3:] for k in rows[0] if k.startswith("ho:") and k != "ho:E+row%2"]
        print(f"### {M}  ({len(rows)//3} tensors)\n")
        print("| context | real (held-out) | shufSE (held-out) | rand (held-out) | real (plug-in) | gain vs E, real | gain vs E, shufSE |")
        print("|---|---|---|---|---|---|---|")
        res = {}
        for c in ctxs:
            v = {var: wavg([r for r in rows if r["variant"] == var], lambda r: r["ho:" + c]) for var in ("real", "shufSE", "rand")}
            p = wavg([r for r in rows if r["variant"] == "real"], lambda r: r["pi:" + c])
            res[c] = {**v, "plugin_real": p}
        for c in ctxs:
            v = res[c]
            print(f"| {c} | {v['real']:.4f} | {v['shufSE']:.4f} | {v['rand']:.4f} | {v['plugin_real']:.4f} | "
                  f"{res['E']['real']-v['real']:+.4f} | {res['E']['shufSE']-v['shufSE']:+.4f} |")
        # per category, E only
        print("\n| category | weights | H(M) | H(M|E) | H(M|S,E) | best ctx (real, held-out) |")
        print("|---|---|---|---|---|---|")
        cats = sorted(set(r["cat"] for r in rows))
        for cat in cats:
            rr = [r for r in rows if r["cat"] == cat and r["variant"] == "real"]
            n = sum(r["n"] for r in rr)
            best = min(ctxs, key=lambda c: wavg(rr, lambda r: r["ho:" + c]))
            print(f"| {cat} | {n/1e6:.1f}M | {wavg(rr, lambda r: r['ho:none']):.4f} | {wavg(rr, lambda r: r['ho:E']):.4f} | "
                  f"{wavg(rr, lambda r: r['ho:SE']):.4f} | {best} {wavg(rr, lambda r: r['ho:'+best]):.4f} |")
        print()
        out[M] = res
    summary["exp1"] = out


def exp2():
    print("\n## exp2: bit planes (real vs shufSE), held-out\n")
    out = {}
    for M in MODELS:
        rows = [r for r in load(f"{R}/exp2_{M}.jsonl") if r.get("cat") not in SKIP_DUP]
        if not rows:
            continue
        print(f"### {M}\n")
        print("| bit | P(1) | H | H|E | H|E,higher bits | H|E,hi,nbr real | H|E,hi,nbr shufSE | corr left | corr up |")
        print("|---|---|---|---|---|---|---|---|---|")
        res = []
        for k in range(7):
            g = lambda var, key: wavg([r for r in rows if r["variant"] == var], lambda r: r["planes"][k][key])
            row = {"bit": 6 - k, **{key: g("real", key) for key in ("p1", "H", "H|E", "H|E,hi", "H|E,hi,nbr", "corr_left", "corr_up")},
                   "H|E,hi,nbr_shuf": g("shufSE", "H|E,hi,nbr")}
            res.append(row)
            print(f"| m{row['bit']} | {row['p1']:.4f} | {row['H']:.4f} | {row['H|E']:.4f} | {row['H|E,hi']:.4f} | {row['H|E,hi,nbr']:.4f} | "
                  f"{row['H|E,hi,nbr_shuf']:.4f} | {row['corr_left']:+.4f} | {row['corr_up']:+.4f} |")
        out[M] = {"planes": res}
        inter = load(f"{R}/exp2_{M}_inter.jsonl")
        if inter:
            print("\n**Inter-layer (layer l vs l-1, same tensor type, same position):**\n")
            keys = ["corr_val", "corr_mant", "H(M|E)", "H(M|E,Mprev_hi3)", "H(M|E,Mprev_hi3)_shuf", "H(M|E,Eprev)",
                    "H(M|E,Sprev,Mprev_hi2)", "H(word)", "H(word xor prev)", "H(word - prev)"]
            for r in inter:
                r["n"] = int(np.prod(r["shape"]))
            print("| metric | mean | min | max |\n|---|---|---|---|")
            ir = {}
            for k in keys:
                vals = np.array([r[k] for r in inter])
                ir[k] = wavg(inter, lambda r: r[k])
                print(f"| {k} | {ir[k]:.4f} | {vals.min():.4f} | {vals.max():.4f} |")
            out[M]["inter"] = ir
        d = load(f"{R}/exp2_{M}_dups.jsonl")
        if d:
            print("\n**Duplicates:**", "; ".join(json.dumps(x) for x in d[:10]))
        out.setdefault(M, {})["dups"] = d
        print()
    summary["exp2"] = out


def exp3():
    print("\n## exp3: predictors, bits/weight of the whole 16-bit word and of the mantissa (held-out)\n")
    out = {}
    for M in MODELS:
        rows = [r for r in load(f"{R}/exp3_{M}.jsonl") if r["cat"] not in SKIP_DUP]
        if not rows:
            continue
        print(f"### {M}\n")
        print("| predictor | word bits XOR | word bits SUB | mantissa bits (res m | res s,e) XOR | same, shufSE | exact hit | P(m hit | s,e hit) |")
        print("|---|---|---|---|---|---|---|---|")
        preds = [k for k in rows[0] if isinstance(rows[0][k], dict)]
        res = {}
        for p in preds:
            real = [r for r in rows if r["variant"] == "real" and p in r]
            shuf = [r for r in rows if r["variant"] == "shufSE" and p in r]
            v = {"xor_bytes": wavg(real, lambda r: r[p]["xor"]["bytes"]),
                 "sub_bytes": wavg(real, lambda r: r[p]["sub"]["bytes"]),
                 "xor_m": wavg(real, lambda r: r[p]["xor"]["m|se"]),
                 "xor_m_shuf": wavg(shuf, lambda r: r[p]["xor"]["m|se"]) if shuf else float("nan"),
                 "hit": wavg(real, lambda r: r[p]["hit"]),
                 "hit_m": wavg(real, lambda r: r[p]["hit_m_given_se"])}
            res[p] = v
            print(f"| {p} | {v['xor_bytes']:.3f} | {v['sub_bytes']:.3f} | {v['xor_m']:.4f} | {v['xor_m_shuf']:.4f} | {v['hit']:.4f} | {v['hit_m']:.4f} |")
        out[M] = res
        print()
    summary["exp3"] = out


def exp4():
    print("\n## exp4: real bit-exact mantissa coding, whole model (bits per weight incl. metadata)\n")
    out = {}
    print("| model | raw | adSE | adE_row | formula (0 metadata) | formula+ad | static (tables) | bit-exact |")
    print("|---|---|---|---|---|---|---|---|")
    for M in MODELS:
        rows = load(f"{R}/exp4_{M}.jsonl")
        t = [r for r in rows if "TOTAL" in r]
        if not t:
            continue
        rows = [r for r in rows if "TOTAL" not in r]
        nodup = [r for r in rows if r["cat"] not in SKIP_DUP]
        n = sum(r["n"] for r in nodup)
        b = {k: sum(r[k] for r in nodup) / n for k in ("raw", "adSE", "adE_row", "formula", "formula+ad", "static")}
        ok = all(r["ok"] for r in rows)
        out[M] = {**b, "ok": ok, "n": n}
        print(f"| {M} | {b['raw']:.4f} | {b['adSE']:.4f} | {b['adE_row']:.4f} | {b['formula']:.4f} | {b['formula+ad']:.4f} | {b['static']:.4f} | {ok} |")
    summary["exp4"] = out


def exp5():
    print("\n## exp5: misc\n")
    out = {}
    for M in MODELS:
        rows = load(f"{R}/exp5_{M}.jsonl")
        if not rows:
            continue
        print(f"### {M}\n")
        o = {}
        for r in rows:
            o.update(r)
        c = o.get("compressors")
        if c:
            print("| stream | zstd-19 | xz-9e | brotli-11 | xz (u8) |\n|---|---|---|---|---|")
            for v in ("real", "shufSE", "rand"):
                x = c[v]
                print(f"| {v} | {x['zstd-19']:.4f} | {x['xz-9e']:.4f} | {x['brotli-q11']:.4f} | {x['xz-9e(u8)']:.4f} |")
        if "rounding" in o:
            rr = o["rounding"]
            print(f"\nP(lsb=1) = {rr['p_lsb1']:.4f}; P(low k bits zero) = " +
                  ", ".join(f"k={k}: {v:.4f} (unif {rr['uniform_expect'][k]:.4f})" for k, v in rr["frac_low_k_bits_zero"].items()))
        if "sign" in o:
            print(f"\nH(M|E) = {o['sign']['H(M|E)']:.4f}, H(M|S,E) = {o['sign']['H(M|S,E)']:.4f}")
        if "theory_iid" in o:
            print("\nIID theory (bf16-rounded samples):", json.dumps(o["theory_iid"]))
        if "by_exponent" in o:
            print("\n| e (unbiased) | share | H(M|e) |\n|---|---|---|")
            for b in o["by_exponent"]:
                print(f"| {b['e']} | {b['share']:.4f} | {b['H(M|e)']:.4f} |")
        out[M] = {k: v for k, v in o.items() if k != "rounding"} | {"rounding": {k: v for k, v in o.get("rounding", {}).items() if k != "mant_hist"}}
        print()
    summary["exp5"] = out


def exp6():
    print("\n## exp6: learned predictor (train even layers, test odd layers)\n")
    out = {}
    print("| model | variant | train n | test n | uniform | count P(m|e,e_rel) | formula | MLP test | MLP train |")
    print("|---|---|---|---|---|---|---|---|---|")
    for M in MODELS:
        for r in load(f"{R}/exp6_{M}.jsonl"):
            print(f"| {M} | {r['variant']} | {r['n_train']} | {r['n_test']} | 7 | {r['count_E_rowrel(train layers)']:.4f} | "
                  f"{r['formula(test tensor exps)']:.4f} | {r['mlp_test']:.4f} | {r['mlp_train']:.4f} |")
            out.setdefault(M, {})[r["variant"]] = {k: v for k, v in r.items() if k != "curve"}
    summary["exp6"] = out


if __name__ == "__main__":
    for f in (exp1, exp2, exp3, exp4, exp5, exp6):
        f()
    json.dump(summary, open(f"{R}/summary.json", "w"), indent=1)
