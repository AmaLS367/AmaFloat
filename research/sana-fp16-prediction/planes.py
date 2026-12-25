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
print("tensor | sign | e4..e0 | m9..m0   (ratio to noise edge, number of directions above it)")
names=[f"{b}.ff.conv_inverted" for b in range(0,28,3)]+[f"{b}.ff.conv_point" for b in (0,12,27)]+["0.attn1.to_q","22.attn2.to_q","24.attn2.to_q"]
for n in names:
    o=pl(I.f.get_tensor(f"transformer_blocks.{n}.weight")); f=lambda r:" ".join(f"{o[s][0]:.2f}({o[s][1]})" for s in r); print(f"{n:22}| {f([15])} | {f(range(14,9,-1))} | {f(range(9,-1,-1))}")
g=torch.Generator().manual_seed(0); T=I.f.get_tensor("transformer_blocks.27.ff.conv_inverted.weight").reshape(-1); o=pl(T[torch.randperm(len(T),generator=g)].view(5760,1152)); print("27 shuffled           |"," ".join(f"{a:.2f}({c})" for a,c in o[::-1]))
