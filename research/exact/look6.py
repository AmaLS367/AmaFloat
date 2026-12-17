import numpy as np
from st import *
h,mm,o=open_st()
Q=np.array(get(h,mm,o,'model.language_model.layers.0.linear_attn.in_proj_qkv.weight'))
dq=[397,423,438,453,470,476,479]; dk=[d+2048 for d in dq]
s=lambda r:(Q[r]>>15).astype(int)
for a,b in zip(dq,dk): print(a,'q/k sign agree',(s(a)==s(b)).mean())
print('pairwise q-q agree', np.mean([(s(dq[0])==s(d)).mean() for d in dq[1:]]))
# exact value of the clamp
print(hex(Q[397,0]&0x7fff), float(f32(np.array([0x0220],np.uint16))[0]), 10*np.finfo(np.float32).tiny)
# are the dead dims also near-dead in v? in z? in other layers' corresponding rows?
for k in ['in_proj_z','out_proj']:
    W=np.array(get(h,mm,o,f'model.language_model.layers.0.linear_attn.{k}.weight'))
    print(k, W.shape)
# norms of rows across qkv for dead neighborhood
f=f32(Q); n=np.sqrt((f**2).sum(1)); print('row norm pct',np.percentile(n,[0,1,5,50]), 'smallest rows', np.argsort(n)[:20])
# vision lsb / fp16 provenance
import collections
for k in ['model.visual.blocks.0.mlp.linear_fc1.weight','model.visual.blocks.5.attn.qkv.weight','model.visual.merger.linear_fc1.weight','model.visual.patch_embed.proj.weight','model.language_model.layers.5.mlp.up_proj.weight']:
    a=np.array(get(h,mm,o,k)).ravel(); e=(a>>7)&0xff
    print(k.split('.')[-3:], 'P(lsb0)',1-(a&1).mean(), 'P(low2==0)',((a&3)==0).mean(),'min nonzero exp',e[e>0].min(), 'exp<=103 count',((e<=103)&(e>0)).sum(), 'zeros',(a&0x7fff==0).sum())
