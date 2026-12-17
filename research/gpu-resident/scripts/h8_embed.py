"""H8: GPU-realizable embed/lm_head prediction.
Anchors: random 1/F of rows, coded plain (exp8 L8+esc + 8 raw).
Child row i: best single anchor a (max |cos|), c = fp16 LS coef, mu = bf16(c*w_a);
symbol d = ord(w) - ord(mu) coded by ONE tensor-wide Huffman table (L8, escape -> 16 raw bits),
OR plain exp8 if cheaper (1 flag bit/row). Side: anchor idx + fp16 coef per child row."""
import sys, math, numpy as np, torch, importlib
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts')
ab = importlib.import_module('22_gpu_ablation')
from common import bf16_to_ord
from safetensors import safe_open

def esc_table(cnt, L=8, R=8, maxK=255):
    """returns (total_bits, lens dict) for top-K + escape."""
    order = np.argsort(-cnt); nz = int((cnt > 0).sum()); best = None
    for K in sorted(set([min(nz, k) for k in (8, 16, 24, 32, 48, 64, 96, 128, 160, 200, 254)])):
        keep = order[:K]; rest = cnt.sum() - cnt[keep].sum()
        c2 = np.append(cnt[keep], rest) if rest > 0 else cnt[keep]
        ln = ab.package_merge(c2, L); b = (c2 * ln).sum() + rest * R
        if best is None or b < best[0]:
            cost = np.full(cnt.size, ln[-1] + R if rest > 0 else 99, dtype=np.float64)
            cost[keep] = ln[:K]
            best = (b, cost)
    return best

path, F = sys.argv[1], int(sys.argv[2])
f = safe_open(path, 'pt')
nm = [k for k in f.keys() if k.endswith('embed_tokens.weight') and 'visual' not in k][0]
U = f.get_tensor(nm).view(torch.int16).numpy().view(np.uint16)
N, D = U.shape
X = torch.from_numpy((U.astype(np.uint32) << 16).view(np.float32)).cuda()
g = torch.Generator().manual_seed(0); perm = torch.randperm(N, generator=g)
na = N // F; A = perm[:na].sort().values.cuda(); C = perm[na:].sort().values.cuda()
An = X[A] / X[A].norm(dim=1, keepdim=True).clamp_min(1e-8); An16 = An.half()
best_a = torch.empty(len(C), dtype=torch.long); coef = torch.empty(len(C))
for b0 in range(0, len(C), 2048):
    rb = C[b0:b0 + 2048]; y = X[rb]
    s = (y / y.norm(dim=1, keepdim=True).clamp_min(1e-8)).half() @ An16.T
    j = s.float().abs().argmax(1); a = X[A[j]]
    c = ((y * a).sum(1) / (a * a).sum(1).clamp_min(1e-30)).half().float()
    best_a[b0:b0 + 2048] = A[j].cpu(); coef[b0:b0 + 2048] = c.cpu()
Xc = X.cpu().numpy(); del X; torch.cuda.empty_cache()
Cn = C.cpu().numpy()
mu = (coef.numpy()[:, None] * Xc[best_a.numpy()]).astype(np.float32)
mu_u = (torch.from_numpy(mu).bfloat16().view(torch.int16).numpy().view(np.uint16))
d = bf16_to_ord(U[Cn]).astype(np.int64) - bf16_to_ord(mu_u).astype(np.int64)
# plain exp8 table over all rows
E = ((U >> 7) & 0xFF).astype(np.int64)
_, ecost = esc_table(np.bincount(E.ravel(), minlength=256))
plain_row = ecost[E].sum(1) + 8 * D  # bits per row plain
# delta table: symbols d in [-127,127] + escape(16 raw)
dc = np.clip(d, -128, 128) + 128  # 0 and 256 = out of range -> forced escape
cnt = np.bincount(dc.ravel(), minlength=257); cnt_in = cnt.copy(); cnt_in[[0, 256]] = 0
tb, dcost = esc_table(cnt_in[1:256], L=8, R=16)
dcost = np.concatenate([[99], dcost, [99]]); esc_c = dcost[1:256].max()
dcost[0] = dcost[256] = esc_c  # out-of-range via escape
child_delta = dcost[dc].sum(1)
side = math.ceil(math.log2(na)) + 16
child = np.minimum(child_delta + side, plain_row[Cn]) + 1
total = plain_row.sum() - plain_row[Cn].sum() + child.sum()
base = plain_row.sum()
print(f"{path.split('/')[-2]} embed {N}x{D} F={F}: plain exp8 {base/U.size:.4f} bpw -> anchors+delta {total/U.size:.4f} bpw "
      f"(gain {(base-total)/U.size:.4f}); children using delta {np.mean(child_delta + side < plain_row[Cn]):.3f}; "
      f"median |d| {np.median(np.abs(d)):.0f}")
