import numpy as np, collections
from st import *
h,mm,o=open_st()
ks=sorted(h)
for k in ks:
    a=get(h,mm,o,k)
    if h[k]['dtype']=='F32':
        print('F32',k,a.shape,'low16 zero frac',((a&0xffff)==0).mean(), a.view(np.float32)[:4]); continue
    e=(a>>7)&0xff
    tiny=e<100   # |w| < 2^-27
    if tiny.sum():
        c=collections.Counter((a[tiny]&0x7fff).tolist())
        print(k,a.shape,'tiny',tiny.sum(),'distinct mags',len(c),c.most_common(4))
