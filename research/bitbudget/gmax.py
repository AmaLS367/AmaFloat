import sys, json, numpy as np, ctypes, tune, cmrun
from l1_lz import Hj
cfg = json.loads(sys.argv[1]); G = int(sys.argv[2]); lib = cmrun.lib; N = B = SB = 0
for name, shape, u in tune.sample():
    rows, cols = cmrun.shape2(shape)
    e = ((u >> 7) & 0xff).astype(np.int64).reshape(rows, cols)
    ng = -(-cols // G); pad = np.zeros((rows, ng * G), np.int64); pad[:, :cols] = e
    gm = pad.reshape(rows, ng, G).max(2)
    gfull = np.ascontiguousarray(np.repeat(gm, G, axis=1)[:, :cols].astype(np.uint8))
    prev = np.concatenate([np.zeros((rows, 1), np.int64), gm[:, :-1]], 1)
    SB += (Hj(gm.ravel(), prev.ravel()) - Hj(prev.ravel())) * gm.size
    lib.set_gmax(gfull.ctypes.data_as(ctypes.c_void_p), G)
    b, bits, ok = cmrun.enc(u, shape, cfg, verify=cfg.get("verify", False))
    lib.set_gmax(None, G); N += u.size; B += len(b) * 8
    assert ok in (None, True)
print("G", G, f"values {B/N:.4f} side {SB/N:.4f} total {(B+SB)/N:.4f}", flush=True)
