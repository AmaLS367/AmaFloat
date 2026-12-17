import numpy as np
from st import *
h,mm,o=open_st()
def ordv(u): u=u.astype(np.int64); return np.where(u&0x8000, -(u&0x7fff), u)
def H(r):
    c=np.bincount(r-r.min()); p=c[c>0]/c.sum(); return -(p*np.log2(p)).sum()
W=np.array(get(h,mm,o,'model.visual.merger.linear_fc1.weight')); F=f32(W)
B=[F[:,i*768:(i+1)*768] for i in range(4)]
for i in range(4):
    for j in range(4):
        if i<j: print(i,j,'corr',np.corrcoef(B[i].ravel(),B[j].ravel())[0,1])
print('order0',H(W.ravel().astype(np.int64)))
print('blk1<-blk0',H((ordv(W[:,768:1536])-ordv(W[:,:768])).ravel()))
