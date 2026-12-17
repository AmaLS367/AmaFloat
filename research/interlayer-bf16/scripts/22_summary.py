#!/usr/bin/env python3
"""Phase 22 summary: extrapolate quartile-layer ablation to whole models, per variant.

Whole-model savings = 1 - bits / (16 * N) over all BF16 2D weights of the text model
(embed + every layer); a family's bpw measured on the sampled layers is applied to all
tensors of that family.  Tensors not sampled by any family (norms, 1D) are counted at v1L12.
Per tensor, the best orientation (row / col) is taken for each variant; 'gpu_best' takes the
best GPU-decodable variant per tensor (scale or anc_*), 'chain' is the non-GPU reference.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

from safetensors import safe_open

RES = os.path.join(os.path.dirname(__file__), "..", "results")
MODELS = {
    "qwen3-0.6b-base": "models/qwen3-0.6b-base/model.safetensors",
    "qwen2.5-0.5b": "models/qwen2.5-0.5b/model.safetensors",
    "qwen3.5-0.8b": "models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors",
    "lfm3-1.7b": "research/interlayer-bf16/results/phase21/src/lfm3-1.7b/model.safetensors",
}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def family(name: str) -> str:
    if "embed_tokens" in name:
        return "embed"
    if "lm_head" in name:
        return "lm_head"
    s = re.sub(r"^.*layers\.\d+\.", "", name)
    return re.sub(r"\.weight$", "", s)


def gpu_variants(res: dict) -> list[str]:
    return [v for v in res if v == "scale" or v.startswith("anc_")]


def main():
    tags = sys.argv[1:] or list(MODELS)
    out = {}
    for tag in tags:
        path = os.path.join(RES, "phase22", f"{tag}.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(ln) for ln in open(path)]
        # best orientation per (tensor, variant)
        per = defaultdict(dict)
        for r in recs:
            for v, d in r["res"].items():
                cur = per[r["name"]].get(v)
                if cur is None or d["bpw"] < cur:
                    per[r["name"]][v] = d["bpw"]
        for nm, d in per.items():
            g = [d[v] for v in d if v == "scale" or v.startswith("anc_")]
            d["gpu_best"] = min(g)
        fam_bits = defaultdict(lambda: defaultdict(float))
        fam_n = defaultdict(float)
        sizes = {r["name"]: r["n"] for r in recs}
        for nm, d in per.items():
            f = family(nm)
            fam_n[f] += sizes[nm]
            for v, b in d.items():
                fam_bits[f][v] += b * sizes[nm]
        fam_bpw = {f: {v: fam_bits[f][v] / fam_n[f] for v in fam_bits[f]} for f in fam_bits}
        # whole model
        sf = safe_open(os.path.join(ROOT, MODELS[tag]), "pt")
        variants = sorted({v for f in fam_bpw for v in fam_bpw[f]})
        tot_bits = defaultdict(float)
        tot_n = 0
        unsampled = 0
        for nm in sf.keys():
            if "visual" in nm or "mtp" in nm:
                continue
            sl = sf.get_slice(nm)
            if sl.get_dtype() != "BF16":
                continue
            n = 1
            for s in sl.get_shape():
                n *= s
            f = family(nm)
            tot_n += n
            if f in fam_bpw:
                for v in variants:
                    tot_bits[v] += n * fam_bpw[f].get(v, fam_bpw[f]["v1L12"])
            else:
                unsampled += n
                for v in variants:
                    tot_bits[v] += n * 10.8  # norms / small: ~v1
        summary = {v: {"bpw": tot_bits[v] / tot_n, "savings_pct": 100 * (1 - tot_bits[v] / (16 * tot_n))} for v in variants}
        out[tag] = {"n": tot_n, "unsampled": unsampled, "whole": summary, "families": fam_bpw}
        print(f"\n== {tag}  N={tot_n:,}  (unsampled {unsampled:,})")
        order = ["v1", "v1L12", "static", "scale"] + sorted(v for v in variants if v.startswith("anc_")) + ["gpu_best", "chain_k4"]
        print("  variant      bpw     saved")
        for v in order:
            if v in summary:
                print(f"  {v:10s} {summary[v]['bpw']:.4f}  {summary[v]['savings_pct']:.3f}%")
        print("  families (bpw): " + ", ".join(f"{f}: v1 {d['v1']:.3f} -> gpu {d['gpu_best']:.3f} / chain {d.get('chain_k4', float('nan')):.3f}" for f, d in fam_bpw.items()))
    with open(os.path.join(RES, "phase22", "summary.json"), "w") as fo:
        json.dump(out, fo, indent=1)


if __name__ == "__main__":
    main()
