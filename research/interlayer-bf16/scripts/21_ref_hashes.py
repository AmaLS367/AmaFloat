#!/usr/bin/env python3
"""Independent reference SHA-256 per tensor straight from the raw .safetensors byte ranges (no torch/safetensors)."""
import hashlib
import json
import struct
import sys

src, dst = sys.argv[1], sys.argv[2]
with open(src, "rb") as f:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen))
    base = 8 + hlen
    out = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "BF16", name
        a, b = info["data_offsets"]
        f.seek(base + a)
        h = hashlib.sha256()
        left = b - a
        while left:
            ch = f.read(min(left, 1 << 24))
            h.update(ch)
            left -= len(ch)
        out[name] = {"shape": info["shape"], "sha256": h.hexdigest()}
with open(dst, "w") as fp:
    json.dump(out, fp, indent=1)
print(f"{len(out)} tensors hashed -> {dst}")
