#!/usr/bin/env python3
"""Per-family stored bytes of an AmaFloat v1 (.amaf, bf16_hi_huff) file from its manifest, vs an AM21 enc_stats file."""
import importlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
family_of = importlib.import_module("21b_encode_generic").family_of

if sys.argv[1] == "--dump-manifest":
    src, dst = sys.argv[2], sys.argv[3]
    with open(src, "rb") as f:
        f.seek(4)
        ver = struct.unpack("<I", f.read(4))[0]
        f.seek(-(32 if ver >= 3 else 24), 2)
        off, ln = struct.unpack("<QQ", f.read(16))
        f.seek(off)
        man = json.loads(f.read(ln))
    man["_file_bytes"] = os.path.getsize(src)
    man["_path"] = src
    json.dump(man, open(dst, "w"))
    sys.exit(0)

amaf, am21_stats, out = sys.argv[1], sys.argv[2], sys.argv[3]
if amaf.endswith(".json"):
    man = json.load(open(amaf))
    size = man["_file_bytes"]
else:
    size = os.path.getsize(amaf)
    with open(amaf, "rb") as f:
        f.seek(4)
        ver = struct.unpack("<I", f.read(4))[0]
        f.seek(-(32 if ver >= 3 else 24), 2)
        off, ln = struct.unpack("<QQ", f.read(16))
        f.seek(off)
        man = json.loads(f.read(ln))


def sec_bytes(d):
    tot = 0
    for v in d.values():
        if isinstance(v, dict) and set(v) == {"offset", "len"}:
            tot += v["len"]
        elif isinstance(v, dict):
            tot += sec_bytes(v)
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    tot += sec_bytes(x)
    return tot


fam = {}
payload = 0
for t in man["tensors"]:
    n = 1
    for s in t["shape"]:
        n *= s
    b = sec_bytes(t)
    payload += b
    d = fam.setdefault(family_of(t["name"]), {"n": 0, "v1_bytes": 0, "encodings": {}})
    d["n"] += n
    d["v1_bytes"] += b
    d["encodings"][t["encoding"]] = d["encodings"].get(t["encoding"], 0) + 1
a = json.load(open(am21_stats))
for k, d in fam.items():
    d["v1_bpw"] = d["v1_bytes"] * 8 / d["n"]
    am = a["families"].get(k) or {}
    if k == "lm_head" and "lm_head_alias" in a["families"]:
        am = a["families"]["lm_head_alias"]
    d["am21_bytes"] = am.get("enc_bytes")
    d["am21_bpw"] = am["enc_bytes"] * 8 / d["n"] if am else None
    d["am21_vs_v1_pct"] = (1 - am["enc_bytes"] / d["v1_bytes"]) * 100 if am else None
res = {"amaf": amaf, "amaf_file_bytes": size, "amaf_payload_bytes": payload, "amaf_container_overhead": size - payload,
       "am21_archive_bytes": a["archive_bytes"], "families": fam}
json.dump(res, open(out, "w"), indent=1)
for k, d in sorted(fam.items(), key=lambda kv: -kv[1]["n"]):
    print(f"{k:14s} n={d['n']:>11,} v1={d['v1_bytes']:>12,} ({d['v1_bpw']:.4f}) am21={d['am21_bytes']} "
          f"({d['am21_bpw'] and round(d['am21_bpw'],4)}) gain={d['am21_vs_v1_pct'] and round(d['am21_vs_v1_pct'],3)}%")
print(f"file v1={size:,} am21={a['archive_bytes']:,}")
