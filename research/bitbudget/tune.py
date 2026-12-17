import sys, json, time, numpy as np, st, cmrun
from multiprocessing import Pool
def sample():
    out = []
    for name, shape, u in st.tensors():
        if "embed_tokens" in name:
            out.append((name + "[:4096]", [4096, shape[1]], np.array(u[:4096 * shape[1]]))); continue
        if any(f"layers.{l}." in name for l in (3, 18)) or "blocks.5." in name:
            out.append((name, shape, np.array(u)))
    return out
def job(a):
    name, shape, u, cfg = a
    b, bits, ok = cmrun.enc(u, shape, cfg, verify=cfg.get("verify", False))
    return name, u.size, len(b), bits, ok
if __name__ == "__main__":
    cfg = json.loads(sys.argv[1])
    S = sample()
    t = time.time()
    with Pool(10) as p:
        res = p.map(job, [(n, s, u, cfg) for n, s, u in S], chunksize=1)
    N = sum(r[1] for r in res); B = sum(r[2] for r in res)
    print(json.dumps(cfg), f"N={N} bpw={B*8/N:.4f} ideal={sum(r[3] for r in res)/N:.4f} ok={set(r[4] for r in res)} {time.time()-t:.0f}s", flush=True)

def baseline():
    from ent import pm_lengths, H
    N = v1 = h16 = 0
    for name, shape, u in sample():
        ch = np.bincount(u >> 8, minlength=256); L = pm_lengths(ch.tolist(), 12)
        v1 += int((ch * L).sum()) + 8 * u.size; h16 += H(np.bincount(u, minlength=65536)); N += u.size
    print(f"sample N={N} v1={v1/N:.4f} order0_u16={h16/N:.4f}")
