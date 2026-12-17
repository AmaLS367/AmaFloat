"""H1: Huffman alphabet = full exponent (8 bit), raw byte = sign + 7 mantissa, vs current hi byte (sign+exp7)."""
import sys, re, numpy as np, torch
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts')
import importlib; ab = importlib.import_module('22_gpu_ablation')
from safetensors import safe_open
path = sys.argv[1]
f = safe_open(path, 'pt')
Ls = [8, 9, 10, 12]
acc = {k: 0.0 for k in ['n', 'Hhi', 'Hexp', 'Hu16'] + [f'hi{L}' for L in Ls] + [f'exp{L}' for L in Ls]}
for nm in f.keys():
    if 'visual' in nm or 'mtp' in nm: continue
    t = f.get_tensor(nm)
    if t.dtype != torch.bfloat16 or t.dim() != 2 or t.numel() < 65536: continue
    u = t.view(torch.int16).numpy().view(np.uint16).ravel()
    hi = (u >> 8).astype(np.int64); ex = ((u >> 7) & 0xFF).astype(np.int64)
    ch = np.bincount(hi, minlength=256); ce = np.bincount(ex, minlength=256)
    H = lambda c: float(-(c[c > 0] * np.log2(c[c > 0] / c.sum())).sum())
    acc['n'] += u.size; acc['Hhi'] += H(ch); acc['Hexp'] += H(ce)
    acc['Hu16'] += H(np.bincount(u, minlength=65536)) - 8 * u.size  # store minus raw 8 for uniform compare
    for L in Ls:
        acc[f'hi{L}'] += float((ch * ab.package_merge(ch, L)).sum())
        acc[f'exp{L}'] += float((ce * ab.package_merge(ce, L)).sum())
n = acc['n']
print(path.split('/')[-2], f"N={n:.0f}")
print(f"  entropy: hi(s,e7)+8 = {acc['Hhi']/n+8:.4f}  exp8+8 = {acc['Hexp']/n+8:.4f}  H(u16) = {acc['Hu16']/n+8:.4f}")
for L in Ls:
    a, b = acc[f'hi{L}']/n+8, acc[f'exp{L}']/n+8
    print(f"  L{L:2d}: hi {a:.4f} ({100*(1-a/16):.2f}%)  exp8 {b:.4f} ({100*(1-b/16):.2f}%)  gain {a-b:+.4f} b/w = {100*(a-b)/16:.2f} pt")
