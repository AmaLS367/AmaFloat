import json, struct, numpy as np
import os
MODEL = os.environ.get("AMAF_MODEL", "/home/ama/Coding_projects/wip/AmaFloat/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors")
def load_index(path=MODEL):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr.pop("__metadata__", None)
    return n, hdr, meta
def tensors(path=MODEL, dtype="BF16"):
    n, hdr, _ = load_index(path)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    for name, t in hdr.items():
        if dtype and t["dtype"] != dtype: continue
        a, b = t["data_offsets"]
        yield name, t["shape"], mm[8 + n + a: 8 + n + b].view(np.uint16)
