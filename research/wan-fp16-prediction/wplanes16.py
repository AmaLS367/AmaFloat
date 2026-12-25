"""Largest singular value of every bit plane (given the exponent) against the random-matrix edge sqrt(N)+sqrt(n): above 1 = stripes / repeats."""
import torch,ideal as I
def pl(T):
    U=T.reshape(T.shape[0],-1).view(torch.int16).int()&0xffff; ex=(U>>10&31).flatten().long(); o=[]
    for s in range(16):
        x=(U>>s&1).float().flatten(); c=torch.bincount(ex,minlength=32).clamp_min(1)
        if s<10: x=x-(torch.bincount(ex,x.double(),32)/c).float()[ex]      # mantissa: remove what the exponent alone tells
        else: x=x-x.mean()
        x=x/x.std().clamp_min(1e-6); M=x.view(U.shape).cuda(); G=M.T@M if M.shape[0]>M.shape[1] else M@M.T
        w=torch.linalg.eigvalsh(G.double()); edge=(M.shape[0]**.5+M.shape[1]**.5)**2; o.append(((w[-1]/edge).sqrt().item(),int((w>edge*1.02).sum())))
    return o
print("tensor | sign | e4..e0 | m9..m0  (ratio to noise edge)")
for b in (0,8,15,22,29):
    for t in ("self_attn.q","self_attn.k","self_attn.v","self_attn.o","cross_attn.q","cross_attn.k","cross_attn.v","cross_attn.o","ffn.0","ffn.2"):
        o=pl(I.f.get_tensor(f"model.diffusion_model.blocks.{b}.{t}.weight")); g=lambda r:" ".join(f"{o[s][0]:.2f}" for s in r); print(f"{b:2}.{t:13}| {o[15][0]:.2f}({o[15][1]}) | {g(range(14,9,-1))} | {g(range(9,-1,-1))}",flush=True)
