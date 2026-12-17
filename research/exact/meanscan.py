import numpy as np, codec
from st import *
h,mm,o=open_st(); rng=np.random.default_rng(0)
tot={'col':0,'row':0}
for k in sorted(h):
    v=h[k]
    if v['dtype']!='BF16' or len(v['shape'])<2 or 'embed' in k: continue
    T=np.array(get(h,mm,o,k)); T=T.reshape(T.shape[0],-1); R,C=T.shape
    hist=np.bincount(T.ravel(),minlength=65536).astype(float)
    X=codec.f32(T).astype(np.float64); s0=np.sqrt((X**2).mean())
    b=codec.est_base(T,hist).sum()
    def cost(mu,axis):
        sg=codec.dqsig(codec.qsig(np.sqrt(((X-mu)**2).mean(axis,keepdims=True))))
        return codec.est_param(T,mu,sg,s0,0.01).sum()+8*(R if axis==1 else C)
    z=cost(np.zeros((1,1)),1)   # control: per-row sigma only
    cm=cost(codec.f32(codec.f32(T).mean(0).astype(np.float32).view(np.uint32)>>16).astype(np.float64)[None,:] if False else X.mean(0,keepdims=True),1)+16*C
    rm=cost(X.mean(1,keepdims=True),1)+16*R
    gc=(z-cm)/8/1024; gr=(z-rm)/8/1024
    if gc>1 or gr>1: print(f'{k:60s} colmean {gc:8.1f} KB  rowmean {gr:8.1f} KB  (sigma-only vs base {(b-z)/8/1024:7.1f})',flush=True)
    tot['col']+=max(gc,0); tot['row']+=max(gr,0)
print(tot)
