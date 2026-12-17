"""Offline CM2 tuning on the AM20 dump: replays pulls [a, b) in decode order with a persistent model."""
import sys, json, ctypes, numpy as np, cm2run, time
from p18_codec_core import Z_MAX
D = sys.argv[1]; cfg = json.loads(sys.argv[2]); a = int(sys.argv[3]); b = int(sys.argv[4])
idx = []
for l in open(f"{D}/index.jsonl"):
    try: idx.append(json.loads(l))
    except Exception: break
luts = np.load(f"{D}/luts.npz")
O = np.memmap(f"{D}/ord.u16", np.uint16, "r"); M = np.memmap(f"{D}/mu.f32", np.float32, "r"); S_ = np.memmap(f"{D}/sig.f32", np.float32, "r")
S = cm2run.new(cfg); E = np.ascontiguousarray(cm2run.__dict__.get("_E") or __import__("p18_codec_core").ORD_EDGES, dtype=np.float64)
buf = np.empty(1 << 28, np.uint8); cm2run.lib.cm2_enc_begin(S, buf.ctypes.data, buf.size)
off = 0; n_tot = 0; t = time.time()
for j, (iid, n, key, eb) in enumerate(idx):
    if a <= j < b:
        o = np.ascontiguousarray(O[off:off + n]); m = np.ascontiguousarray(M[off:off + n]); s = np.ascontiguousarray(S_[off:off + n])
        l = np.ascontiguousarray(luts[key])
        cm2run.lib.cm2_enc_push(S, o.ctypes.data, n, m.ctypes.data, s.ctypes.data, E.ctypes.data, l.ctypes.data, l.size, Z_MAX, eb)
        n_tot += n
    off += n
    if j >= b: break
st = cm2run.stats(S)
print(json.dumps(cfg), f"N={n_tot} am={st[0]/n_tot:.4f} cm={st[1]/n_tot:.4f} d={(st[1]-st[0])/n_tot:+.4f} {time.time()-t:.0f}s")
if len(sys.argv) > 5:
    print("pos am", np.round(st[2:18] / n_tot, 4).tolist()); print("pos cm", np.round(st[18:34] / n_tot, 4).tolist())
