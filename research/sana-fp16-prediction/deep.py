"""FP16-only structure beyond stripes, on every large tensor. Each number is a z-score or ratio against pure noise.
lag   : 2-D autocorrelation (all shifts at once, FFT) of each mantissa bit: strongest shift, in sigmas (noise max ~5-5.5)
grid  : hidden step size: strongest harmonic of w/row scale over 4000 step sizes (noise max ~4.5-5)
codes : chi2/dof of the mantissa histogram inside each exponent, against a smooth curve (noise 1.00)
cross : same mantissa as the same position in the next block (z), and strongest shared direction (ratio to noise edge)"""
import sys,torch,math,ideal as I
f=I.f; dev="cuda"; ks=[k for k in f.keys() if k.endswith("weight") and math.prod(f.get_slice(k).get_shape())>=1<<20]
import re
def bits(k):
    T=f.get_tensor(k); T=T.reshape(T.shape[0],-1).to(dev); U=T.view(torch.int16).int()&0xffff; return T,U
def cen(U,s):
    ex=(U>>10&31).flatten().long(); x=(U>>s&1).float().flatten(); c=torch.bincount(ex,minlength=32).clamp_min(1); x=x-(torch.bincount(ex,x.double(),32)/c).float()[ex]; return (x/x.std()).view(U.shape)
R={}; names=ks[int(sys.argv[1])::int(sys.argv[2])]
for k in names:
    T,U=bits(k); N,n=U.shape; m=U&1023; lag=[]
    for s in range(10):
        F=torch.fft.rfft2(cen(U,s)); a=torch.fft.irfft2(F.abs()**2,s=(N,n))/math.sqrt(N*n); a[0,0]=0; i=a.abs().argmax().item(); lag.append((a.flatten()[i].abs().item(),(i//n,i%n)))
    W=T.double(); r=W[:64]; r=r/r.abs().amax(1,True); q=torch.exp(torch.linspace(math.log(3),math.log(3000),4000,device=dev,dtype=torch.float64)); g=0
    for c in q.split(250): z=(2*math.pi*r[None]*c[:,None,None]); g=max(g,((z.cos().sum(2)**2+z.sin().sum(2)**2)/n).sqrt()[c>40].max().item() if (c>40).any() else 0)
    ex=(U>>10&31); chi=d=0
    for e in range(5,16):
        h=torch.bincount(m[ex==e].long(),minlength=1024).double(); t=h.sum()
        if t<200000: continue
        x=torch.linspace(-1,1,1024,device=dev,dtype=torch.float64); V=torch.stack([x**p for p in range(5)],1); p=V@torch.linalg.lstsq(V,h[:,None]).solution; chi+=((h-p[:,0])**2/p[:,0]).sum().item(); d+=1019
    mt=re.search(r"blocks\.(\d+)\.",k); cz=cr=float("nan")
    if mt:
        k2=k.replace(f"blocks.{mt[1]}.",f"blocks.{int(mt[1])+1}.")
        if k2 in ks:
            _,U2=bits(k2); q_=N*n/1024; cz=(((U2&1023)==m).sum().item()-q_)/math.sqrt(q_); cr=0
            for s in (9,8,7,5,2,0): A,B=cen(U,s),cen(U2,s); G=(A.T@B)/math.sqrt(N); G=G if n<=2880 else (A@B.T)/math.sqrt(n); D_=G.shape[0]; M_=N if n<=2880 else n; e_=torch.linalg.eigvalsh((G.T@G).double())[-1].sqrt().item(); nl=cen(U2,s)[torch.randperm(N,device=dev)] if n<=2880 else cen(U2,s)[:,torch.randperm(n,device=dev)]; G0=(A.T@nl)/math.sqrt(N) if n<=2880 else (A@nl.T)/math.sqrt(n); e0=torch.linalg.eigvalsh((G0.T@G0).double())[-1].sqrt().item(); cr=max(cr,e_/e0) if s<9 else cr; c9=e_/e0 if s==9 else c9
            cr=(round(c9,2),round(cr,2))
    top=max(lag[:8]); print(f"{k.replace('transformer_blocks.','')[:-7]:26} lag m9 {lag[9][0]:.1f}{lag[9][1]} m8 {lag[8][0]:.1f} rest {top[0]:.1f} | grid {g:.1f} | codes {chi/max(d,1):.3f} | cross z {cz:.1f} m9,rest {cr}",flush=True)
