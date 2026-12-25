"""Weights stuck at BF16 rounding midpoints: m mod 8 given the exponent. saved = bits/weight against 3 raw bits, tables paid for.
rows/cols: variance of the per-line share of residue 4 over binomial (1 = evenly spread); rowtab: 8 groups of rows by that share, 3-bit index paid."""
import torch,ideal as I,re,math,sys
ks=[k for k in I.f.keys() if k.endswith("weight") and math.prod(I.f.get_slice(k).get_shape())>=1<<20 and I.f.get_slice(k).get_dtype()=="F16"]
def H(c): p=c/c.sum(-1,keepdim=True).clamp_min(1); return -(c*p.clamp_min(1e-300).log2()).sum().item()
out=[]
for k in ks[int(sys.argv[1])::int(sys.argv[2])]:
    T=I.f.get_tensor(k); T=T.reshape(T.shape[0],-1).cuda(); U=T.view(torch.int16).int()&0xffff; N,n=U.shape; ex=(U>>10&31).long(); r=(U&7).long(); q=N*n
    c=torch.bincount((ex*8+r).flatten(),minlength=256).double().view(32,8); s1=3-(H(c)+32*7*12)/q
    big=ex>=9; s=((r==4)&big).double(); b=big.double(); p=s.sum()/b.sum(); od=lambda d:(((s.sum(d)-b.sum(d)*p)**2)/(b.sum(d)*p*(1-p)).clamp_min(1e-9)).mean().item()
    g=[]
    for d,L in ((1,N),(0,n)):
        o=(s.sum(d)/b.sum(d).clamp_min(1)).argsort().argsort()*8//L; o=o[:,None] if d==1 else o[None]
        cc=torch.bincount(((o*32+ex)*8+r).flatten(),minlength=2048).double().view(8,32,8); g.append(3-(H(cc)+8*32*7*12+3*L)/q)
    pr=c[10]/c[10].sum()*8
    out.append((s1,k.replace("model.diffusion_model.",""),q,p.item(),od(1),od(0),g,[round(x,2) for x in pr.tolist()]))
for s1,k,q,p,a,b,g,pr in out: print(f"{k[:-7]} {q} saved {s1:.5f} | share of 4 {p:.4f} (even 0.125) | rows {a:.2f} cols {b:.2f} | row groups {g[0]:.5f} col groups {g[1]:.5f} | exp10 residues 0..7 {pr}",flush=True)
