"""Can the other tensors of a model predict a whole tensor?

Every matrix that touches the residual stream becomes rows of length d (its hidden side).
For a target tensor, with each row scaled to unit power, bits per weight saved against a plain
Gaussian by what a decoder learns from OTHER tensors only (no coefficients are stored):
  colvar   variance of each of the d positions
  cov      full d x d covariance: each weight predicted from the earlier ones of its row
  nearest  the most similar single row anywhere else, less 24 bits for its index and scale
  own      cov fitted on half of the tensor's own rows (what sharing can at most hope for)
Controls: `perm` is cov with the target's positions shuffled, `nearperm` the same for nearest.
"""
import re, sys, torch
from safetensors import safe_open

D = "cuda" if torch.cuda.is_available() else "cpu"
f = safe_open(sys.argv[1], "pt")
names = [k for k in f.keys() if f.get_slice(k).get_shape().__len__() == 2]
d = f.get_slice("model.embed_tokens.weight").get_shape()[1]
WRITES = ("o_proj", "down_proj")

def rows(k):
    w = f.get_tensor(k).float()
    if any(r in k for r in WRITES): w = w.T
    return w / w.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)

T = {k: rows(k) for k in names}
T = {k: v for k, v in T.items() if v.shape[1] == d}
L = lambda k: int(m[1]) if (m := re.search(r"layers\.(\d+)\.", k)) else -1
role = lambda k: k.split(".")[-2]
S = {k: (lambda x: (x.T @ x / len(x)).cpu())(v[:20000].to(D)) for k, v in T.items()}
layers = max(map(L, T)) + 1

def saved(C, X, full=True):
    """Bits per weight of X (unit-power rows) under N(0, C), saved against N(0, 1)."""
    C, X = C.double().to(D), X.double().to(D)
    if full:
        C = 0.98 * C + 0.02 * torch.diag(C.diagonal())
        l = torch.linalg.cholesky(C)
        q = torch.linalg.solve_triangular(l, X.T, upper=False).square().mean(1)
        logdet = 2 * l.diagonal().log().mean()
    else:
        v = C.diagonal(); q = X.square().mean(0) / v; logdet = v.log().mean()
    return (0.5 * (1 - q.mean() - logdet) / torch.log(torch.tensor(2.0))).item()

def nearest(k, X, pool):
    best = torch.zeros(len(X), device=D)
    for o in pool:
        for part in T[o].split(8192):
            best = torch.maximum(best, ((X @ part.to(D).T) / d).abs().amax(1))
    g = -0.5 * d * torch.log2(1 - best.square().clamp(max=1 - 1e-6)) - 24
    return g.clamp_min(0).sum().item() / X.numel(), best.median().item()

torch.manual_seed(0)
out = {}
targets = [k for k in T if L(k) in (2, layers // 2, layers - 3)] + [k for k in T if L(k) < 0]
print(f"{'tensor':44}{'colvar':>8}{'cov:role':>9}{'cov:all':>9}{'cov:layer':>10}{'own':>8}{'perm':>8}{'nearest':>9}{'nearperm':>9}{'medcos':>8}")
for k in targets:
    X = T[k][torch.randperm(len(T[k]))[:4096]]
    others = [o for o in T if o != k and not torch.equal(T[o][:4], T[k][:4])]
    near = [o for o in others if L(o) == L(k)] or others
    mean = lambda ks: sum(S[o] for o in ks) / len(ks)
    p = torch.randperm(d)
    half = T[k][torch.randperm(len(T[k]))]
    n = len(half) // 2
    A = half[:n][:20000].to(D)
    shr = 0.2 if n < 4 * d else 0.02
    own = (1 - shr) * (A.T @ A / len(A)).cpu() + shr * mean(others)
    Xd = X[:1024].to(D)
    ne, med = nearest(k, Xd, others); nep, _ = nearest(k, Xd[:, p.to(D)], others)
    r = [saved(mean(same), X, False), saved(mean(same), X), saved(mean(others), X), saved(mean(near), X), saved(own, half[n:][:4096]), saved(mean(same), X[:, p]), ne, nep]
    w = T[k].numel(); out.setdefault(role(k), []).append((w, r))
    print(f"{k[-44:]:44}" + "".join(f"{v:{c}.4f}" for v, c in zip(r, (8, 9, 9, 10, 8, 8, 9, 9))) + f"{med:8.3f}", flush=True)
