import os
MD=os.environ.get('LFM3_DIR','models/lfm3-1.7b')
import json,struct,numpy as np
from scipy.special import gammaln
P=MD+'/model.safetensors'
f=open(P,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
def X(k):
    t=h[k];a,b=t['data_offsets'];return np.asarray(np.memmap(P,dtype=np.uint16,mode='r',offset=8+n+a,shape=tuple(t['shape'])))
def kt(sym,ctx,K):
    _,inv=np.unique(ctx.ravel(),return_inverse=True)
    c=np.bincount(inv*K+sym.ravel(),minlength=K*(inv.max()+1)).reshape(-1,K).astype(np.float64);nn=c.sum(1)
    return ((gammaln(nn+K*.5)-gammaln(K*.5)).sum()-(gammaln(c+.5)-gammaln(.5)).sum())/np.log(2)
E=lambda x:((x>>7)&0xff).astype(np.int64)
for L in [0,5,12,20,23]:
    pf=f'model.layers.{L}.feed_forward.'
    T=X(pf+'w2.weight').T; A=X(pf+'w3.weight'); B=X(pf+'w1.weight')
    e=E(T); R,C=T.shape; N=e.size
    rows=np.repeat(np.arange(R),C).reshape(R,C); cols=np.tile(np.arange(C),(R,1))
    # baselines: row/col scale buckets (what per-tensor coders already use)
    rb=np.clip((E(T).mean(1)*4).astype(np.int64)-int(E(T).mean()*4)+8,0,15)[:,None]+0*cols
    cb=np.clip((E(T).mean(0)*4).astype(np.int64)-int(E(T).mean()*4)+8,0,15)[None,:]+0*rows
    base=kt(e,rb*16+cb,256)/N
    ea=np.clip(E(A)-int(np.median(E(A)))+8,0,15); eb=np.clip(E(B)-int(np.median(E(B)))+8,0,15)
    c1=kt(e,(rb*16+cb)*16+ea,256)/N
    c2=kt(e,((rb*16+cb)*16+ea)*16+eb,256)/N
    print(f'L{L} w2 exp: row*col {base:.4f} | +w3 exp {c1:.4f} | +w3,w1 exp {c2:.4f}',flush=True)
