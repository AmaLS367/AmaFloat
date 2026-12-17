import numpy as np
from st import *
h,mm,o=open_st()
P=np.array(get(h,mm,o,'model.visual.pos_embed.weight'))
def ordv(u): u=u.astype(np.int32); return np.where(u&0x8000, -(u&0x7fff), u)
O=ordv(P).astype(np.int32)
best=[]
for i in range(0,2304):
    d=np.median(np.abs(O-O[i]),1); d[i]=1e9; best.append(d.min())
best=np.array(best); print('pos_embed NN median-ULP pct',np.percentile(best,[0,1,5,50]))
F=f32(P).reshape(48,48,768)
pred=(F[:-2,1:-1]+F[2:,1:-1]+F[1:-1,:-2]+F[1:-1,2:])/4
print('smoothness rel err',np.abs(pred-F[1:-1,1:-1]).mean()/np.abs(F).mean())
