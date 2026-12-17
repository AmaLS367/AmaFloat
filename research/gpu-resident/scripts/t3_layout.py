"""T3: honest in-VRAM size per coder x layout, with real slicing (suggest_slices(n, 256 warps, 16)).
Streams: (slice, r, lane), symbols in (g, u, e) order. Costs per symbol: Huffman lengths or tANS -log2(f/T).
Layouts: v1 (pad every stream to the slice max), hz2 (row pair shares a region: max over lanes of A+B),
nopad (sum of bits; = continuous streams). tANS adds RT bits of state per stream unless 'chained'."""
import sys, numpy as np, torch, importlib
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts'); sys.path.insert(0, '.')
ab = importlib.import_module('22_gpu_ablation'); t1 = importlib.import_module('t1_tans_est')
from safetensors import safe_open
NW, GPS, RT = 256, 16, 11
def slices(n): g = n // 4; return max(1, min(g, NW * max(1, round(g / (NW * GPS)))))
def costs(u, kind):
    if kind == 'huf_hi':
        c = np.bincount(u >> 8, minlength=256); L = ab.package_merge(c, 8).astype(np.float32); return L[u >> 8] + 8
    sym, sb = {'tans_hi': (u >> 8, 8), 'tans_e8': ((u >> 7) & 0xFF, 8), 'tans_e8m1': ((u >> 6) & 0x1FF, 9)}[kind]
    c = np.bincount(sym, minlength=1 << sb); f = t1.quantize(c, RT)
    cost = np.where(f > 0, RT - np.log2(np.maximum(f, 1)), 0).astype(np.float32); return cost[sym] + (16 - sb)
KINDS = ['huf_hi', 'tans_hi', 'tans_e8', 'tans_e8m1']
f = safe_open(sys.argv[1], 'pt'); tot = {}; nw_ = 0
for nm in f.keys():
    if 'visual' in nm or 'mtp' in nm: continue
    t = f.get_tensor(nm)
    if t.dtype != torch.bfloat16 or t.dim() != 2 or t.numel() < 65536: continue
    n, k = t.shape
    if n % 4 or k % 256: continue
    u = t.view(torch.int16).numpy().view(np.uint16).astype(np.int64).ravel(); nw_ += u.size
    S = slices(n); G = n // 4; nu = k // 256
    bounds = [(s * G // S, (s + 1) * G // S) for s in range(S)]
    for kind in KINDS:
        c = costs(u, kind).reshape(G, 4, nu, 32, 8).transpose(0, 1, 3, 2, 4).reshape(G, 4, 32, -1).sum(-1)  # bits per (g, r, lane) excl raw? (incl raw)
        raw = (16 - (9 if kind == 'tans_e8m1' else 8)) * nu * 8  # raw bits per (g,r,lane), kept in separate array
        c = c - raw
        cs = np.concatenate([np.zeros((1, 4, 32)), np.cumsum(c, 0)]); sl = np.stack([cs[b] - cs[a] for a, b in bounds])  # (S,4,32)
        state = 0 if kind == 'huf_hi' else RT
        words = np.ceil((sl + state) / 32)
        v1 = (words.max(2) * 32).sum() * 32  # bits
        pair = np.ceil((sl[:, 0::2] + sl[:, 1::2] + 2 * state) / 32).max(2).sum() * 32 * 32
        nopad = sl.sum() + (state * sl.size)
        chained = sl.sum()
        rawb = raw * G * 4 * 32
        for lay, b in (('v1', v1), ('hz2', pair), ('nopad', nopad), ('chained', chained)):
            tot[(kind, lay)] = tot.get((kind, lay), 0) + b + rawb
print(sys.argv[1].split('/')[-2], f"weights={nw_/1e6:.1f}M  (saving % of BF16)")
for kind in KINDS:
    print(f"  {kind:10s} " + "  ".join(f"{lay}={100*(1-tot[(kind,lay)]/(16*nw_)):.2f}%" for lay in ('v1', 'hz2', 'nopad', 'chained')))
