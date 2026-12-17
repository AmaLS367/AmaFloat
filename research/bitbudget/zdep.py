import json, numpy as np, sys
sys.path.insert(0, "../interlayer-bf16/scripts")
from p18_codec_core import ORD_EDGES
from l1_lz import Hj
D = "/home/ama/bbdump"; idx = [json.loads(l) for l in open(f"{D}/index.jsonl")]
O = np.memmap(f"{D}/ord.u16", np.uint16, "r"); M = np.memmap(f"{D}/mu.f32", np.float32, "r"); S = np.memmap(f"{D}/sig.f32", np.float32, "r")
off = np.cumsum([0] + [r[1] for r in idx])
for name, (a, b) in {"embed": (2000, 2400), "LM": (115461, 140000), "LM late": (600000, 640000), "ViT": (1500000, 1520000)}.items():
    o = np.asarray(O[off[a]:off[b]]); mu = np.asarray(M[off[a]:off[b]], np.float64); s = np.asarray(S[off[a]:off[b]], np.float64)
    x = ORD_EDGES[o]  # approx value
    z = (x - mu) / s
    q = np.clip(np.floor(z * 2) + 16, 0, 31).astype(np.int64)
    qa = np.clip(np.floor(np.abs(z) * 2), 0, 15).astype(np.int64)
    p = np.roll(q, 1); pa = np.roll(qa, 1)
    print(name, f"n={len(z)} corr(z,zprev)={np.corrcoef(z[1:], z[:-1])[0,1]:+.4f} corr|z|={np.corrcoef(np.abs(z[1:]), np.abs(z[:-1]))[0,1]:+.4f} "
          f"H(qz)={Hj(q):.4f} H(qz|qz_prev)={Hj(q,p)-Hj(p):.4f} H(qz||z_prev|)={Hj(q,pa)-Hj(pa):.4f} std z={z.std():.3f}")
