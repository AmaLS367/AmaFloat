"""All BF16 2D weights: how many mantissa bits each really uses (trailing zeros dropped)."""
import json, sys, numpy as np
path = sys.argv[1]
with open(path, "rb") as f:
    n = int.from_bytes(f.read(8), "little"); hdr = json.loads(f.read(n)); base = 8 + n
mm = np.memmap(path, dtype=np.uint8, mode="r")
lut = np.array([0] + [7 - ((x & -x).bit_length() - 1) for x in range(1, 128)], dtype=np.uint8)
cnt = np.zeros(8, dtype=np.int64); zeros = 0
for k, t in hdr.items():
    if k == "__metadata__" or t["dtype"] != "BF16" or len(t["shape"]) != 2: continue
    a, b = t["data_offsets"]; w = np.frombuffer(mm[base + a: base + b], dtype=np.uint16)
    cnt += np.bincount(lut[w & 0x7F], minlength=8); zeros += int(((w & 0x7FFF) == 0).sum())
tot = cnt.sum(); print(f"всего весов: {tot:,}\n")
for u in range(8): print(f"  {9+u:2d} бит: {cnt[u]:>12,}  {100*cnt[u]/tot:6.2f}%")
print(f"\nв среднем: {9 + (cnt * np.arange(8)).sum() / tot:.3f} бит;  нулей: {zeros:,}")
