import sys, json, numpy as np, ctypes, tune, cmrun
cfg = json.loads(sys.argv[1]); per = int(sys.argv[2]); lib = cmrun.lib
lib.set_persist(per); N = B = 0
H = (ctypes.c_long * 400).in_dll(lib, "g_hist")
S = tune.sample()
# group by kind so persistence carries over similar tensors
import re
S.sort(key=lambda t: (re.sub(r"\.\d+\.", ".#.", t[0]), t[0]))
for name, shape, u in S:
    b, bits, ok = cmrun.enc(u, shape, cfg); N += u.size; B += len(b) * 8
print("persist", per, f"{B/N:.4f}")
h = np.array(H[:]); np.save(f"hist_persist{per}.npy", h)
