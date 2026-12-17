import sys, json, numpy as np, ctypes, tune, cmrun
from ent import H
cfg = json.loads(sys.argv[1]); q = float(sys.argv[2])
lib = cmrun.lib; N = B = SB = 0
for name, shape, u in tune.sample():
    rows, cols = cmrun.shape2(shape)
    e = ((u >> 7) & 0xff).astype(np.float32); m = (u & 0x7f).astype(np.float32)
    L = (e + m / 128).reshape(rows, cols)
    L[e.reshape(rows, cols) == 0] = np.nan
    g = np.nanmean(L); rs = np.zeros(rows, np.float32); cs = np.zeros(cols, np.float32)
    for _ in range(4):
        cs = np.nanmean(L - rs[:, None], axis=0); rs = np.nanmean(L - cs[None, :], axis=1)
    rq = np.round(rs / q).astype(np.int64); cq = np.round(cs / q).astype(np.int64)
    side_bits = 0
    if rows > 1 and cols > 1:
        side_bits = H(np.bincount(rq - rq.min())) + H(np.bincount(cq - cq.min())) + 64 + 256 * 0
        rsf = (rq * q).astype(np.float32); csf = (cq * q).astype(np.float32)
        lib.set_side(rsf.ctypes.data_as(ctypes.c_void_p), csf.ctypes.data_as(ctypes.c_void_p))
    else:
        lib.set_side(None, None)
    b, bits, ok = cmrun.enc(u, shape, cfg)
    lib.set_side(None, None)
    N += u.size; B += len(b) * 8; SB += side_bits
print(cfg, "q", q, f"values {B/N:.4f} side {SB/N:.4f} total {(B+SB)/N:.4f}")
