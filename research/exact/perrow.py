import numpy as np, codec
from st import *
h,mm,o=open_st()
def G(k): return np.array(get(h,mm,o,k))
def test(k):
    T=G(k); sh,V,Pd=codec.rule_views(k,T.shape); T=T.reshape(sh)
    hist=np.bincount(T.ravel(),minlength=65536).astype(float)
    tot={'glob':0,'row':0,'base':0}
    for v,ps in zip(V,Pd):
        if not ps: continue
        tgt=T[v]; y=f32(tgt).astype(np.float64); Xs=[f32(T[V[p]]).astype(np.float64) for p in ps]
        tot['base']+=codec.est_base(tgt,hist).sum()
        X=np.stack([x.ravel() for x in Xs],1); c,*_=np.linalg.lstsq(X,y.ravel(),rcond=None); mu=(X@c).reshape(y.shape)
        s0=np.sqrt((y**2).mean())
        sg=codec.dqsig(codec.qsig(np.sqrt(((y-mu)**2).mean(1,keepdims=True))))
        tot['glob']+=codec.est_param(tgt,mu,sg,s0,0.02).sum()+8*y.shape[0]
        # per-row coefficients (fp16 each)
        Xr=np.stack(Xs,-1)  # rows, cols, m
        A=np.einsum('rcm,rcn->rmn',Xr,Xr)+1e-12*np.eye(len(ps)); b=np.einsum('rcm,rc->rm',Xr,y)
        cr=np.linalg.solve(A,b[...,None])[...,0].astype(np.float16).astype(np.float64)
        mu2=np.einsum('rcm,rm->rc',Xr,cr)
        sg2=codec.dqsig(codec.qsig(np.sqrt(((y-mu2)**2).mean(1,keepdims=True))))
        tot['row']+=codec.est_param(tgt,mu2,sg2,s0,0.02).sum()+8*y.shape[0]+16*len(ps)*y.shape[0]
    print(k,{a:round((tot['base']-b)/8/1024,1) for a,b in tot.items() if a!='base'})
for k in ['model.visual.merger.linear_fc1.weight','model.language_model.layers.19.self_attn.q_proj.weight','model.language_model.layers.7.self_attn.o_proj.weight','model.visual.patch_embed.proj.weight','model.visual.blocks.0.attn.qkv.weight']: test(k)
