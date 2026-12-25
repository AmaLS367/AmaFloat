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

def stats(T):
    N,n=T.shape; U=T.view(torch.int16).int()&0xffff; m=U&1023; lag=[]
    for b in range(10):
        F=torch.fft.rfft2(cen(U,b)); a=torch.fft.irfft2(F.abs()**2,s=(N,n))/math.sqrt(N*n); a[0,0]=0; i=a.abs().argmax().item(); lag.append((round(a.flatten()[i].abs().item(),1),i//n,i%n))
    r=T[:48].double(); r=r/r.abs().amax(1,True); q=torch.exp(torch.linspace(math.log(40),math.log(3000),3000,device=dev,dtype=torch.float64)); g=(0,0)
    for c in q.split(250):
        z=2*math.pi*r[None]*c[:,None,None]; p=((z.cos().sum(2)**2+z.sin().sum(2)**2)/n).sqrt(); j=p.argmax().item(); g=max(g,(p.flatten()[j].item(),c[j//p.shape[1]].item()))
    ex=(U>>10&31); chi=d=0; x=torch.linspace(-1,1,1024,device=dev,dtype=torch.float64); V=torch.stack([x**p for p in range(5)],1)
    for e in range(5,16):
        h=torch.bincount(m[ex==e].long(),minlength=1024).double()
        if h.sum()<200000: continue
        p=(V@torch.linalg.lstsq(V,h[:,None]).solution)[:,0]; chi+=((h-p)**2/p).sum().item(); d+=1019
    return max(lag[:8]),lag[8],lag[9],g,chi/max(d,1),m
k0=int(sys.argv[1]); K=int(sys.argv[2]); import time; t0=time.time()
for k in ks[k0::K]:
    T=f.get_tensor(k); T=T.reshape(T.shape[0],-1).to(dev); torch.manual_seed(0)
    C=(T.float()*(1+(torch.rand_like(T,dtype=torch.float32)-.5)*.06)).to(torch.float16)   # control: low bits randomised, rest kept
    a=stats(T); c=stats(C); mt=re.search(r"blocks\.(\d+)\.",k); z=z0=float("nan")
    if mt:
        k2=k.replace(f"blocks.{mt[1]}.",f"blocks.{int(mt[1])+1}.")
        if k2 in ks:
            B=bits(k2)[1]&1023; eq=lambda x,y:(x==y).sum().item(); q_=B.numel()/1024; z=(eq(a[5],B)-q_)/q_**.5; z0=(eq(a[5],B.roll(17,0))-q_)/q_**.5
    print(f"{k.replace('transformer_blocks.','')[:-7]:26} lag low8 {a[0]} / {c[0][0]} m8 {a[1]} / {c[1][0]} m9 {a[2]} / {c[2][0]} | grid {a[3][0]:.1f}@{a[3][1]:.0f} / {c[3][0]:.1f}@{c[3][1]:.0f} | codes {a[4]:.3f} / {c[4]:.3f} | cross {z:.1f} / {z0:.1f}",flush=True)
print("n",len(ks),"sec",round(time.time()-t0))
