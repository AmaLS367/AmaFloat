#!/usr/bin/env python3
"""Exact tail-size comparison: AM20 LN ULP chain (as in the archive) vs ln_chain=[] (all small tensors in one rec-10 group)."""
import io, json, struct, sys, os, importlib
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p19_codec_core import write_small_group
enc20 = importlib.import_module("20_encode_archive")
st, stats_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
s = json.load(open(stats_p))
big = {"embed", "lm_head", "mlp_gate", "mlp_up", "mlp_down", "attn_q", "attn_k", "attn_v", "attn_o", "conv_in", "conv_out", "layer_markers", "lm_head_alias"}
tail_now = sum(v["enc_bytes"] for k, v in s["families"].items() if k not in big)
sf = safe_open(st, "pt")
coded = {n["name"] for n in s["nodes"]}
items = []
for k in sf.keys():
    sh = sf.get_slice(k).get_shape()
    n = int(np.prod(sh))
    if k in coded or n >= 131072:
        continue
    items.append((k, sf.get_tensor(k).view(torch.uint16).numpy().copy()))
b = io.BytesIO()
enc20.write_tensor_record_header(b, "__small_group__", (0,)); b.write(struct.pack("<B", 10)); write_small_group(b, items)
tail_var = len(b.getvalue())
# records saved: LN records collapse into one group record (n_records field size unchanged)
r = {"tail_bytes_am20_chain": tail_now, "tail_bytes_one_group": tail_var, "delta_bytes": tail_var - tail_now,
     "archive_bytes": s["archive_bytes"], "variant_archive_bytes": s["archive_bytes"] + tail_var - tail_now,
     "n_small_tensors": len(items), "variant_savings_pct": (1 - (s["archive_bytes"] + tail_var - tail_now) / s["raw_bytes"]) * 100}
json.dump(r, open(out_p, "w"), indent=1); print(r)
