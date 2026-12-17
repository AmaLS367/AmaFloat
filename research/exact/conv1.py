import numpy as np
from st import *
h,mm,o=open_st()
def ordv(u): u=u.astype(np.int64); return np.where(u&0x8000, -(u&0x7fff), u)
def H(r):
    c=np.bincount(r-r.min()); p=c[c>0]/c.sum(); return -(p*np.log2(p)).sum()
ks=[k for k in h if 'conv1d' in k]; W=np.stack([np.array(get(h,mm,o,k)).reshape(6144,4) for k in ks])
print('order0',H(W.ravel().astype(np.int64)))
for t in range(1,4): print('tap',t,'<- tap',t-1, H((ordv(W[:,:,t])-ordv(W[:,:,t-1])).ravel()), 'vs', H(W[:,:,t].ravel().astype(np.int64)))
