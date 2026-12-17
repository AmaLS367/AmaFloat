import sys, json, numpy as np, ctypes, tune, cmrun
cfg = json.loads(sys.argv[1]); tot = np.zeros(16); N = 0
for name, shape, u in tune.sample():
    arr = (ctypes.c_double * 16).in_dll(cmrun.lib, "g_poscost")
    for i in range(16): arr[i] = 0
    cmrun.enc(u, shape, cfg); tot += np.array(arr[:]); N += u.size
lab = ["e7","e6","e5","e4","e3","e2","e1","e0","m6","m5","m4","m3","m2","m1","m0","s"]
print(" ".join(f"{l}:{c/N:.4f}" for l, c in zip(lab, tot)), "sum", round(tot.sum()/N, 4))
