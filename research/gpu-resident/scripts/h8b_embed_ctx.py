"""H8b: embed anchors (1/F, OMP k<=K) -> realizable coding: per element class q = bucket(|mu|/sigma_row),
symbol = (sign xor sign(mu), exp8) coded with one Huffman table per class (L8/L9 + escape), mantissa raw 7.
Reports empirical entropies and Huffman bits; side info (edges) counted."""
import sys, math, numpy as np, torch, importlib
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts')
ab = importlib.import_module('22_gpu_ablation')
from safetensors import safe_open

def esc_bits(cnt, L=8, R=9):
    order = np.argsort(-cnt); nz = int((cnt > 0).sum()); best = None
    if nz <= 1: return float(cnt.sum())
    for K in sorted(set(min(nz, k) for k in (8, 16, 24, 32, 48, 64, 96, 128, 200, 300, 400, 511))):
        keep = order[:K]; rest = cnt.sum() - cnt[keep].sum()
        c2 = np.append(cnt[keep], rest) if rest > 0 else cnt[keep]
        b = (c2 * ab.package_merge(c2, L)).sum() + rest * R
        best = b if best is None or b < best else best
    return best
def H(c): c = c[c > 0]; return float(-(c * np.log2(c / c.sum())).sum())

path, F, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
f = safe_open(path, 'pt')
nm = [k for k in f.keys() if k.endswith('embed_tokens.weight') and 'visual' not in k][0]
U = f.get_tensor(nm).view(torch.int16).numpy().view(np.uint16)
N, D = U.shape
x = torch.from_numpy((U.astype(np.uint32) << 16).view(np.float32)).to('cuda')
g = torch.Generator().manual_seed(0); perm = torch.randperm(N, generator=g)
na = N // F; A = perm[:na].sort().values.cuda(); C = perm[na:].sort().values.cuda()
mu_c, k_c, eb = ab.omp_predict(x, A, C, K, False)
del x; torch.cuda.empty_cache()
mu = np.zeros((N, D), np.float32); mu[C.cpu().numpy()] = mu_c
edges = int(k_c.sum()); side = edges * eb + 2 * N
W = (U.astype(np.uint32) << 16).view(np.float32)
sig_row = np.abs(W - mu).mean(1, keepdims=True) * math.sqrt(math.pi / 2)
ratio = np.abs(mu) / np.maximum(sig_row, 1e-12)
sgn = (U >> 15).astype(np.int64); sgn_mu = (mu < 0).astype(np.int64)
flip = np.where(mu == 0, sgn, sgn ^ sgn_mu)
E = ((U >> 7) & 0xFF).astype(np.int64)
sym = (flip << 8) | E
for nb in (1, 4, 8, 12):
    if nb == 1: q = np.zeros_like(E)
    else:
        edges_q = np.quantile(ratio[mu != 0], np.linspace(0, 1, nb)[1:-1]) if (mu != 0).any() else []
        q = np.where(mu == 0, 0, 1 + np.searchsorted(edges_q, ratio)).astype(np.int64)
    nq = int(q.max()) + 1
    ent = 0.0; hb8 = 0.0; hb9 = 0.0
    for c in range(nq):
        cnt = np.bincount(sym[q == c], minlength=512)
        if cnt.sum() == 0: continue
        ent += H(cnt); hb8 += esc_bits(cnt, 8); hb9 += esc_bits(cnt, 9)
    tables = nq * 512 * 4
    print(f"  F={F} K={K} classes={nq:2d}: H={(ent+side)/U.size+7:.4f}  L8esc={(hb8+side+tables)/U.size+7:.4f}  L9esc={(hb9+side+tables)/U.size+7:.4f}")
# references
cnt0 = np.bincount(((U >> 7) & 0x1FF).ravel().astype(np.int64), minlength=512)
print(f"  ref no-pred (sign,exp8) H={H(cnt0)/U.size+7:.4f}  L8esc={esc_bits(cnt0,8)/U.size+7:.4f}; ideal model anc_{F}_k{K} from phase22 ~10.15")
