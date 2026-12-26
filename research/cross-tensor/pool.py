"""Rows of a tensor as short sums of rows of OTHER, already decoded tensors.

usage: pool.py model.safetensors [terms] [rows sampled per tensor]

Rows live on the residual-stream side (length d) and have unit power. Every term pays BITS for
its index and coefficient, so in-sample selection is priced, not hidden. Only what a decoder
already has may be used, so nothing is counted twice:
  inside  earlier rows of the same tensor (what row_formula sees)
  neuron  the same neuron in the MLP matrices decoded before (what neuron_link sees)
  layer   tensors of the same layer decoded before
  past    all earlier layers
  all     everything above
  perm    `all` with the target's positions shuffled: must be 0
"""
import re, sys, torch
from safetensors import safe_open

torch.manual_seed(0)
D, BITS = "cuda", 26
K, M = int((sys.argv + [8])[2]) if len(sys.argv) > 2 else 8, int(sys.argv[3]) if len(sys.argv) > 3 else 256
f = safe_open(sys.argv[1], "pt")
ORDER = ["embed_tokens", "gate_proj", "up_proj", "down_proj", "q_proj", "k_proj", "v_proj", "o_proj", "lm_head"]
role = lambda k: k.split(".")[-2]
L = lambda k: int(m[1]) if (m := re.search(r"layers\.(\d+)\.", k)) else -1
d = f.get_slice("model.embed_tokens.weight").get_shape()[1]
names = sorted((k for k in f.keys() if k.endswith(".weight") and role(k) in ORDER and L(k) >= 0), key=lambda k: (L(k), ORDER.index(role(k))))
parts, start = [], {}
n = 0
for k in names:
    w = f.get_tensor(k).float()
    if role(k) in ("o_proj", "down_proj"): w = w.T
    w = w / w.norm(dim=1, keepdim=True).clamp_min(1e-12)
    start[k] = (n, n + len(w)); n += len(w); parts.append(w.half())
P = torch.cat(parts).to(D); del parts

def pursue(X, lo, hi, own=None):
    """Orthogonal matching pursuit of unit rows X in P[lo:hi]; `own`: first index each row may not read."""
    R, left, best, idx = X.clone(), torch.ones(len(X), device=D), torch.zeros(len(X), device=D), []
    if hi <= lo: return best
    for t in range(K):
        top, at = torch.zeros(len(X), device=D), torch.zeros(len(X), dtype=torch.long, device=D)
        for a in range(lo, hi, 65536):
            b = min(hi, a + 65536)
            c = (R.half() @ P[a:b].T).abs()
            if own is not None: c.masked_fill_(torch.arange(a, b, device=D)[None] >= own[:, None], 0)
            for i in idx: c.masked_fill_(torch.arange(a, b, device=D)[None] == i[:, None], 0)
            v, j = c.max(1)
            at = torch.where(v > top, j + a, at); top = torch.maximum(top, v.float())
        idx.append(at)
        B = P[torch.stack(idx, 1)].double()
        G = B @ B.transpose(1, 2) + 1e-6 * torch.eye(t + 1, device=D, dtype=torch.double)
        w = torch.linalg.solve(G, (B @ X.double()[:, :, None]))
        R = (X.double() - (w.transpose(1, 2) @ B)[:, 0]).float()
        best = torch.maximum(best, (-0.5 * d * torch.log2(R.square().sum(1).clamp_min(1e-6)) - BITS * (t + 1)).float())
    return best

layers = L(names[-1]) + 1
picked = [k for k in names if L(k) in {layers // 6, layers // 2, layers - 3}]
print(f"{'tensor':34}" + "".join(f"{h:>9}" for h in ("inside", "neuron", "layer", "past", "all", "perm")))
tot = {}
for k in picked:
    a, b = start[k]
    first = min(start[o][0] for o in names if L(o) == L(k))
    at = a + torch.randperm(b - a)[:M].to(D)
    X = P[at].float(); X = X / X.norm(dim=1, keepdim=True)
    zero = torch.zeros(len(X), device=D)
    neuron = zero
    if role(k) in ("up_proj", "down_proj"):
        before = [o for o in names if L(o) == L(k) and role(o) in ORDER[1:ORDER.index(role(k))]]
        B = torch.stack([P[at - a + start[o][0]] for o in before], 1).double()
        w = torch.linalg.solve(B @ B.transpose(1, 2) + 1e-6 * torch.eye(len(before), device=D), B @ X.double()[:, :, None])
        left = (X.double() - (w.transpose(1, 2) @ B)[:, 0]).square().sum(1)
        neuron = (-0.5 * d * torch.log2(left) - 8 * len(before)).clamp_min(0).float()
    perm = torch.randperm(d, device=D)
    r = [pursue(X, a, b, at), neuron, pursue(X, first, a), pursue(X, 0, first), pursue(X, 0, b, at), pursue(X[:, perm], 0, b, at)]
    r = [v.clamp_min(0).mean().item() / d for v in r]
    print(f"{k[13:47]:34}" + "".join(f"{v:9.4f}" for v in r), flush=True)
    s = tot.setdefault("sum", [0] * 7)
    for i, v in enumerate(r): s[i] += v * (b - a)
    s[6] += b - a
s = tot["sum"]
print(f"{'weighted by size':34}" + "".join(f"{v / s[6]:9.4f}" for v in s[:6]) + "  bits per weight")
