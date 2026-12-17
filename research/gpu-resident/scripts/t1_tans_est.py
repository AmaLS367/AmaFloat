"""T1: tANS (per-tensor table, 2^R states) vs L8 Huffman for symbol alphabets; rest of the 16 bits raw.
tANS cost ~= cross-entropy with probabilities quantized to 2^R (+ spread loss, measured separately in t2)."""
import sys, numpy as np, torch, importlib
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts')
ab = importlib.import_module('22_gpu_ablation')
from safetensors import safe_open
def H(c): c = c[c > 0]; return float(-(c * np.log2(c / c.sum())).sum())
def quantize(cnt, R, fmin=1):
    """Normalized freqs summing to 2^R, every present symbol >= 1 (FSE-like: largest absorbs rounding)."""
    T = 1 << R; nz = cnt > 0; f = np.zeros_like(cnt)
    p = cnt / cnt.sum(); f[nz] = np.maximum(fmin, np.floor(p[nz] * T + 0.5)).astype(np.int64)
    # fix the sum greedily by smallest CE change
    while f.sum() != T:
        d = f.sum() - T
        idx = np.where(nz & (f > fmin))[0] if d > 0 else np.where(nz)[0]
        # cost of changing f by -1 (d>0) or +1
        step = -1 if d > 0 else 1
        dc = cnt[idx] * (np.log2(f[idx]) - np.log2(f[idx] + step))
        k = int(np.ceil(abs(d) / 8)); j = idx[np.argsort(dc)[:k]]
        f[j] += step
    return f
def ce(cnt, f, R):
    nz = cnt > 0; return float((cnt[nz] * (R - np.log2(f[nz]))).sum())
alph = {
    'hi':     (lambda u: u >> 8, 8),
    'e8':     (lambda u: (u >> 7) & 0xFF, 8),
    's,e8':   (lambda u: (u >> 7) & 0x1FF, 9),
    'e8,m1':  (lambda u: (u >> 6) & 0x1FF, 9),
    'e8,m2':  (lambda u: (u >> 5) & 0x3FF, 10),
}
def main():
    Rs = [9, 10, 11, 12]
    import os
    FM = int(os.environ.get('FMIN_NB', '0'))
    f = safe_open(sys.argv[1], 'pt'); n = 0
    ent = {a: 0.0 for a in alph}; tans = {(a, R): 0.0 for a in alph for R in Rs + [14]}; huf = 0.0
    for nm in f.keys():
        if 'visual' in nm or 'mtp' in nm: continue
        t = f.get_tensor(nm)
        if t.dtype != torch.bfloat16 or t.dim() != 2 or t.numel() < 65536: continue
        u = t.view(torch.int16).numpy().view(np.uint16).ravel().astype(np.int64); n += u.size
        ch = np.bincount(u >> 8, minlength=256); huf += (ch * ab.package_merge(ch, 8)).sum() + 8 * u.size
        for a, (fn, sb) in alph.items():
            cnt = np.bincount(fn(u), minlength=1 << sb); raw = (16 - sb) * u.size
            ent[a] += H(cnt) + raw
            for R in Rs + [14]: tans[(a, R)] += ce(cnt, quantize(cnt, R, max(1, 1 << (R - FM)) if FM else 1), R) + raw
    print(sys.argv[1].split('/')[-2], f"hi-L8-Huffman={huf/n:.4f}")
    for a in alph:
        print(f"  {a:6s} H={ent[a]/n:.4f}  " + "  ".join(f"R{R}={tans[(a,R)]/n:.4f}" for R in Rs + [14]))
if __name__ == '__main__':
    main()
