import numpy as np
from st import *
h,mm,o=open_st()
G=lambda k:f32(np.array(get(h,mm,o,k)))
c=lambda a,b: np.corrcoef(a.ravel()[:2000000],b.ravel()[:2000000])[0,1]
for L in [0,5,12,22]:
    p=f'model.language_model.layers.{L}.'
    print(L,'gate~up',round(c(G(p+'mlp.gate_proj.weight'),G(p+'mlp.up_proj.weight')),3),'gate~down.T',round(c(G(p+'mlp.gate_proj.weight'),G(p+'mlp.down_proj.weight').T),3))
    if L%4!=3:
        Q=G(p+'linear_attn.in_proj_qkv.weight'); Z=G(p+'linear_attn.in_proj_z.weight'); O=G(p+'linear_attn.out_proj.weight')
        print('  q~k',round(c(Q[:2048],Q[2048:4096]),3),'v~z',round(c(Q[4096:],Z),3),'v~out.T',round(c(Q[4096:],O.T),3),'z~out.T',round(c(Z,O.T),3))
        qh=Q[:2048].reshape(16,-1); print('  q heads max offdiag', np.round(np.sort(np.abs(np.corrcoef(qh))-np.eye(16),1)[:,-1].mean(),3))
for b in [0,6]:
    p=f'model.visual.blocks.{b}.'
    print('vis',b,'fc1~fc2.T',round(c(G(p+'mlp.linear_fc1.weight'),G(p+'mlp.linear_fc2.weight').T),3))
