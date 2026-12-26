"""Bits of the stored BF16 numbers themselves, with and without a formula of earlier rows.

usage: exact.py file.safetensors-or-raw-dir tensor [terms] [rows sampled]
Ideal code length of every BF16 value: the mass a Gaussian (row scale, or prediction plus
residual scale) puts on the interval that rounds to it. Coefficients are rounded to 8 bits and
26 bits a term plus 16 a row are charged."""
import sys, json, struct, math, torch, numpy as np
D = "cuda"; path, name = sys.argv[1:3]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 8; M = int(sys.argv[4]) if len(sys.argv) > 4 else 256
with open(path, "rb") as f:
    h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])); base = f.tell(); t = h[name]
    f.seek(base + t["data_offsets"][0]); raw = np.frombuffer(f.read(t["data_offsets"][1] - t["data_offsets"][0]), np.int16).copy()
W = torch.from_numpy(raw).view(torch.bfloat16).reshape(t["shape"])
if "down_proj" in name or "o_proj" in name: W = W.T.contiguous()
n, d = W.shape; norm = W.float().norm(dim=1)
P = (W.float() / norm[:, None].clamp_min(1e-20)).half().to(D)
torch.manual_seed(0); at = (n // 2 + torch.randperm(n - n // 2)[:M]).to(D)
Y = W[at.cpu()].double().to(D); X = Y / Y.norm(dim=1, keepdim=True)

def bits(y, mean, sigma):
    e = torch.floor(torch.log2(y.abs().clamp_min(2.0 ** -126))); half = 2.0 ** (e - 8)
    cdf = lambda v: 0.5 * torch.erfc(-(v) / math.sqrt(2))
    z = -((y - mean).abs()) / sigma; s = half / sigma
    p = cdf(z + s) - cdf(z - s)
    # Far tails: density times width.
    q = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) * 2 * s
    p = torch.where(p > 1e-12, p, q).clamp_min(1e-30)
    return -torch.log2(p).sum(1)

rms = Y.square().mean(1, keepdim=True).sqrt()
plain = bits(Y, 0 * Y, rms) + 16
best, R, idx, used = plain.clone(), X.clone(), [], torch.zeros(len(at), device=D)
for k in range(K):
    c = (R.half() @ P.T).abs().masked_fill_(torch.arange(n, device=D)[None] >= at[:, None], 0)
    for i in idx: c.scatter_(1, i[:, None], 0)
    idx.append(c.argmax(1)); B = P[torch.stack(idx, 1)].double()
    w = torch.linalg.solve(B @ B.transpose(1, 2) + 1e-6 * torch.eye(k + 1, device=D), B @ X[:, :, None])
    top = w.abs().amax(1, keepdim=True).clamp_min(1e-9); w = torch.round(w / top * 127) / 127 * top
    R = X - (w.transpose(1, 2) @ B)[:, 0]
    pred = (X - R) * Y.norm(dim=1, keepdim=True)
    cost = bits(Y, pred, (Y - pred).square().mean(1, keepdim=True).sqrt()) + 16 + 26 * (k + 1)
    used = torch.where(cost < best, k + 1, used); best = torch.minimum(best, cost)
g = (plain - best) / d; ns = norm[at.cpu()].to(D)
o = ns.argsort(); q = lambda v: " ".join(f"{x:.3g}" for x in v)
print(f"{name[-34:]:34} {n}x{d} plain {plain.mean()/d:.3f} -> {best.mean()/d:.3f} bits/weight, saved {g.mean():.3f}; rows helped {(g>0).float().mean():.2f}, terms {used.mean():.1f}")
print("   by row norm, quartiles: norm", q([ns[p].mean().item() for p in o.chunk(4)]), "| saved", q([g[p].mean().item() for p in o.chunk(4)]), flush=True)
