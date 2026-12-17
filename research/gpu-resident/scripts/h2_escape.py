"""H2: exp8 alphabet, L-limited Huffman with an escape symbol (escape + R raw bits for rare exponents)."""
import sys, numpy as np, torch, importlib
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts')
ab = importlib.import_module('22_gpu_ablation')
from safetensors import safe_open
f = safe_open(sys.argv[1], 'pt')
cfg = [(8, None), (8, 5), (8, 8), (9, 5), (10, None), (12, None)]
tot = {c: 0.0 for c in cfg}; n = 0; Hs = 0.0; esc_rate = {c: 0.0 for c in cfg}
for nm in f.keys():
    if 'visual' in nm or 'mtp' in nm: continue
    t = f.get_tensor(nm)
    if t.dtype != torch.bfloat16 or t.dim() != 2 or t.numel() < 65536: continue
    u = t.view(torch.int16).numpy().view(np.uint16).ravel()
    ce = np.bincount(((u >> 7) & 0xFF).astype(np.int64), minlength=256).astype(np.int64)
    n += u.size
    p = ce[ce > 0] / u.size; Hs += -(p * np.log2(p)).sum() * u.size
    for (L, R) in cfg:
        if R is None:
            tot[(L, R)] += (ce * ab.package_merge(ce, L)).sum(); continue
        # escape: keep top-K symbols, rest -> ESC + R raw bits (R=5: index into 32 rare ones, R=8: raw exponent)
        best = None
        order = np.argsort(-ce)
        nz = int((ce > 0).sum())
        for K in range(4, min(nz, 255)):
            keep = order[:K]; rest = ce.sum() - ce[keep].sum()
            if R == 5 and nz - K > 32: continue
            c2 = np.append(ce[keep], rest)
            ln = ab.package_merge(c2, L)
            b = (c2 * ln).sum() + rest * R
            if best is None or b < best[0]: best = (b, rest)
        tot[(L, R)] += best[0]; esc_rate[(L, R)] += best[1]
print(sys.argv[1].split('/')[-2], f"H(exp8)+8 = {Hs/n+8:.4f}")
for c in cfg:
    b = tot[c] / n + 8
    print(f"  L{c[0]} esc={c[1]}: {b:.4f}  ({100*(1-b/16):.2f}%)  esc/sym={esc_rate[c]/n:.5f}")
