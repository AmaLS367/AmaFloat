"""H9: alphabet choices for the Huffman symbol (rest raw). Entropy and L-limited+escape Huffman, whole model."""
import sys, numpy as np, torch, importlib
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts')
ab = importlib.import_module('22_gpu_ablation')
from safetensors import safe_open
def esc_bits(cnt, L, R):
    order = np.argsort(-cnt); nz = int((cnt > 0).sum()); best = None
    for K in sorted(set(min(nz, k) for k in (8, 16, 24, 32, 48, 64, 96, 128, 160, 200, 255, 320, 400, 511))):
        if K < 2: continue
        keep = order[:K]; rest = cnt.sum() - cnt[keep].sum()
        c2 = np.append(cnt[keep], rest) if rest > 0 else cnt[keep]
        b = (c2 * ab.package_merge(c2, L)).sum() + rest * R
        best = b if best is None or b < best else best
    return best
def H(c): c = c[c > 0]; return float(-(c * np.log2(c / c.sum())).sum())
alph = {  # name: (extract fn, symbol bits)
    'e8':      (lambda u: (u >> 7) & 0xFF, 8),
    's,e8':    (lambda u: (u >> 7) & 0x1FF, 9),
    'e8,m6':   (lambda u: (u >> 6) & 0x1FF, 9),
    's,e8,m6': (lambda u: (u >> 6) & 0x3FF, 10),
}
Ls = {'e8': [8], 's,e8': [8, 9, 10], 'e8,m6': [8, 9, 10], 's,e8,m6': [9, 10, 12]}
f = safe_open(sys.argv[1], 'pt'); n = 0
acc = {(a, L): 0.0 for a in alph for L in Ls[a]}; ent = {a: 0.0 for a in alph}
for nm in f.keys():
    if 'visual' in nm or 'mtp' in nm: continue
    t = f.get_tensor(nm)
    if t.dtype != torch.bfloat16 or t.dim() != 2 or t.numel() < 65536: continue
    u = t.view(torch.int16).numpy().view(np.uint16).ravel().astype(np.int64); n += u.size
    for a, (fn, sb) in alph.items():
        cnt = np.bincount(fn(u), minlength=1 << sb); ent[a] += H(cnt) + (16 - sb) * u.size
        for L in Ls[a]: acc[(a, L)] += esc_bits(cnt, L, sb) + (16 - sb) * u.size
print(sys.argv[1].split('/')[-2])
for a in alph:
    print(f"  {a:8s} H={ent[a]/n:.4f}  " + "  ".join(f"L{L}esc={acc[(a,L)]/n:.4f}" for L in Ls[a]))
