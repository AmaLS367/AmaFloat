import numpy as np
from scipy.stats import norm, laplace, logistic, t as tdist
from st import *
h,mm,o=open_st()
E=np.array(get(h,mm,o,'model.language_model.embed_tokens.weight'))
cnt=np.bincount(E.ravel(),minlength=65536).astype(np.float64)
L=-np.log2(np.where(cnt>0,cnt,1)/cnt.sum()); cb=L[E].sum(1)
def ordv(u): u=u.astype(np.int32); return np.where(u&0x8000, -(u&0x7fff), u)
a=E[124]; OA=ordv(a)
ulp=2.0**(np.maximum(((a>>7)&0xff).astype(int),1)-127-7)
R=(ordv(E)-OA[None,:]).astype(np.float64)
med=np.median(np.abs(R),1); cand=np.where(med<=200)[0]
Rc=R[cand]; ulpn=ulp/ulp.mean()
def cost(dist,shape_extra=None):
    best=np.full(len(cand),np.inf); bs=np.zeros(len(cand))
    for ls in np.arange(-4,12,0.25):   # sigma in units of mean-ulp, log2 grid -> 64 levels (6 bits)
        s=(2**ls)/ulpn  # per-element scale in own ULPs
        s=s[None,:]
        p=dist.cdf((Rc+0.5)/s)-dist.cdf((Rc-0.5)/s)
        c=-np.log2(np.maximum(p,2**-30)).sum(1)
        m=c<best; best[m]=c[m]; bs[m]=ls
    return best+6
for name,d in [('gauss',norm),('laplace',laplace),('logistic',logistic),('t4',tdist(4))]:
    cr=cost(d); g=cb[cand]-cr-18
    print(name,'rows',(g>0).sum(),'net KB',g[g>0].sum()/8/1024 - 2, flush=True)
