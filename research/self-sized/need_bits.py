"""Sample N random BF16 weights; count how many mantissa bits each really uses (trailing zeros dropped)."""
import json, sys, numpy as np
path, N = sys.argv[1], int(sys.argv[2])
with open(path, "rb") as f:
    n = int.from_bytes(f.read(8), "little"); hdr = json.loads(f.read(n)); base = 8 + n
mm = np.memmap(path, dtype=np.uint8, mode="r")
ts = [t for k, t in hdr.items() if k != "__metadata__" and t["dtype"] == "BF16" and len(t["shape"]) == 2]
sizes = np.array([(t["data_offsets"][1] - t["data_offsets"][0]) // 2 for t in ts]); total = sizes.sum()
rng = np.random.default_rng(0); idx = np.sort(rng.choice(total, N, replace=False))
starts = np.concatenate([[0], np.cumsum(sizes)]); out = []
for i, t in enumerate(ts):
    sel = idx[(idx >= starts[i]) & (idx < starts[i + 1])] - starts[i]
    if len(sel): out.append(np.frombuffer(mm[base + t["data_offsets"][0]: base + t["data_offsets"][1]], dtype=np.uint16)[sel])
w = np.concatenate(out)
print(f"всего весов в модели: {total:,}, взято случайно: {len(w):,}\n")
m = (w & 0x7F).astype(np.int32); used = np.zeros_like(m)
for b in range(7): used = np.where(m >> b != 0, 7 - b, used) if False else used
used = np.where(m == 0, 0, 7 - np.array([int(x & -x).bit_length() - 1 if x else 7 for x in range(128)])[m])
print("бит нужно (знак 1 + порядок 8 + значащие биты дроби):")
for u in range(8):
    c = int((used == u).sum()); print(f"  {9+u:2d} бит: {c:>10,}  {100*c/len(w):6.2f}%")
print(f"\nв среднем: {9 + used.mean():.2f} бит")
print(f"нулей ровно: {int(((w & 0x7FFF) == 0).sum()):,}")
