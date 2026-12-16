#!/usr/bin/env python3
import json, os, sys
R = "/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/results/phase21"
rows = []
for tag in sys.argv[1:]:
    s = json.load(open(f"{R}/{tag}.am21.enc_stats.json")); v = json.load(open(f"{R}/{tag}.am21.verified.json"))
    b = json.load(open(f"{R}/{tag}.v1_vs_am21.json"))
    nv = json.load(open(f"{R}/{tag}.norms_variant.json")) if os.path.exists(f"{R}/{tag}.norms_variant.json") else None
    raw = s["raw_bytes"]; w = s["total_weights"]; a = s["archive_bytes"]; v1 = b["amaf_file_bytes"]
    alias = s["families"].get("lm_head_alias")
    r = dict(tag=tag, tensors=v["sha256_match"], weights=w, raw=raw, am21=a, bpw=a * 8 / w, sav=(1 - a / raw) * 100,
             v1=v1, v1_bpw=v1 * 8 / w, v1_sav=(1 - v1 / raw) * 100, gain_vs_v1=(1 - a / v1) * 100,
             enc_s=s["encode_time_s"], dec_s=v["decode_time_s"], enc_rss=s["encode_peak_rss_mb"], dec_rss=v["decode_peak_rss_mb"],
             gpu=s["encode_peak_gpu_mb"], embed_bpw=s["families"]["embed"]["bpw"],
             layers_bpw=sum(f["enc_bytes"] for k, f in s["families"].items() if k.startswith(("mlp", "attn", "conv"))) * 8
             / sum(f["n"] for k, f in s["families"].items() if k.startswith(("mlp", "attn", "conv"))),
             norms_variant_delta=nv["delta_bytes"] if nv else None)
    if alias:
        n_alias = alias["n"]; w_u = w - n_alias; a_u = a - alias["enc_bytes"]; v1_u = v1 - b["families"]["lm_head"]["v1_bytes"]
        r.update(unique_weights=w_u, am21_unique=a_u, bpw_unique=a_u * 8 / w_u, sav_unique=(1 - a_u / (2 * w_u)) * 100,
                 v1_unique=v1_u, v1_sav_unique=(1 - v1_u / (2 * w_u)) * 100, gain_vs_v1_unique=(1 - a_u / v1_u) * 100)
    rows.append(r)
json.dump(rows, open(f"{R}/phase21_summary.json", "w"), indent=1)
for r in rows:
    print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()})
