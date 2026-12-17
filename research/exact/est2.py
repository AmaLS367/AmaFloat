import numpy as np
from st import *; from est import *
h,mm,o=open_st()
def G(k): return np.array(get(h,mm,o,k))
def ls_pred(T,Ps):
    y=f32(T).astype(np.float64).ravel(); X=np.stack([f32(p).astype(np.float64).ravel() for p in Ps],1)
    c,*_=np.linalg.lstsq(X,y,rcond=None); return (X@c).reshape(T.shape),c
def run(name,W,blocks):  # blocks: list of (target_view_fn idx, list of predictor idx); W list of uint16 blocks
    hist=np.bincount(np.concatenate([w.ravel() for w in W]),minlength=65536).astype(float)
    tot_b=tot_r=0
    for t,ps in blocks:
        bb=base_bits(W[t],hist)
        pr,c=ls_pred(W[t],[W[p] for p in ps]); rb=param_bits(W[t],pr,hist)
        tot_b+=bb; tot_r+=min(rb,bb)
    print(f'{name}: base {tot_b/8/1024:.1f} KB -> {tot_r/8/1024:.1f} KB, save {(tot_b-tot_r)/8/1024:.1f} KB',flush=True)
    return (tot_b-tot_r)/8/1024
S=0
W=G('model.visual.merger.linear_fc1.weight'); B=[W[:,i*768:(i+1)*768] for i in range(4)]
S+=run('merger fc1',B,[(1,[0]),(2,[0,1]),(3,[0,1,2])])
P=G('model.visual.patch_embed.proj.weight'); S+=run('patch t1<-t0',[P[:,:,0],P[:,:,1]],[(1,[0])])
import re
for k in [k for k in h if k.endswith('self_attn.q_proj.weight')]:
    W=G(k).reshape(8,2,256,1024); blocks=[]; Bl=[]
    for part in [0,1]:
        for g in [0,1]:
            base=len(Bl); Bl+= [W[g*4+i,part] for i in range(4)]
            blocks+=[(base+i,list(range(base,base+i))) for i in range(1,4)]
    S+=run(k,Bl,blocks)
for k in [k for k in h if k.endswith('self_attn.o_proj.weight')]:
    W=G(k); Bl=[W[:,i*256:(i+1)*256] for i in range(8)]
    S+=run(k,Bl,[(g*4+i,list(range(g*4,g*4+i))) for g in [0,1] for i in range(1,4)])
for k in sorted(k for k in h if k.endswith('attn.qkv.weight')):
    W=G(k); Bl=[W[:768],W[768:1536],W[1536:]]
    S+=run(k,Bl,[(1,[0]),(2,[0,1])])
print('TOTAL KB',S)
