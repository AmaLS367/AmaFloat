"""H7: exp8 alphabet with integer exponent offsets: e' = (e - r_i - c_j) mod 256 (zero/denormal e=0 kept as is).
Offsets chosen by iterated median of e over nonzero elements. Reports Huffman L8+esc8 bits (and entropy)."""
import sys, numpy as np, torch, importlib
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts')
ab = importlib.import_module('22_gpu_ablation')
from safetensors import safe_open

def esc_bits(ce, L=8, R=8):
    order = np.argsort(-ce); nz = int((ce > 0).sum()); best = None
    for K in range(4, min(nz, 255)):
        keep = order[:K]; rest = ce.sum() - ce[keep].sum()
        c2 = np.append(ce[keep], rest); b = (c2 * ab.package_merge(c2, L)).sum() + rest * R
        best = b if best is None or b < best else best
    return best if best is not None else (ce * ab.package_merge(ce, L)).sum()

def H(c): c = c[c > 0]; return float(-(c * np.log2(c / c.sum())).sum())

def offsets(E, rows, cols, iters=3):
    r = np.zeros(E.shape[0]); c = np.zeros(E.shape[1]); m = E > 0
    Ef = np.where(m, E, np.nan).astype(np.float64)
    for _ in range(iters):
        if rows: r = np.round(np.nanmean(Ef - c[None, :], 1)); r -= np.round(np.nanmedian(r))
        if cols: c = np.round(np.nanmean(Ef - r[:, None], 0)); c -= np.round(np.nanmedian(c))
    r = np.nan_to_num(r); c = np.nan_to_num(c)
    return r.astype(np.int64), c.astype(np.int64)

f = safe_open(sys.argv[1], 'pt')
modes = {'none': (0, 0), 'row': (1, 0), 'col': (0, 1), 'row+col': (1, 1)}
tot = {k: [0.0, 0.0] for k in modes}; n = 0
for nm in f.keys():
    if 'visual' in nm or 'mtp' in nm: continue
    t = f.get_tensor(nm)
    if t.dtype != torch.bfloat16 or t.dim() != 2 or t.numel() < 65536: continue
    u = t.view(torch.int16).numpy().view(np.uint16)
    E = ((u >> 7) & 0xFF).astype(np.int64); n += u.size
    for k, (ro, co) in modes.items():
        r, c = offsets(E, ro, co)
        Es = np.where(E > 0, (E - r[:, None] - c[None, :]) % 256, 0)
        # side info: 4 bits per offset
        side = 4 * (E.shape[0] * ro + E.shape[1] * co)
        ce = np.bincount(Es.ravel(), minlength=256)
        tot[k][0] += H(ce) + side; tot[k][1] += esc_bits(ce) + side
print(sys.argv[1].split('/')[-2])
for k, (h, b) in tot.items():
    print(f"  {k:8s} H(e')+8 = {h/n+8:.4f}   L8+esc = {b/n+8:.4f} ({100*(1-(b/n+8)/16):.2f}%)")
