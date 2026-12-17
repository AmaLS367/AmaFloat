import numpy as np
from st import *
h,mm,o=open_st()
out=[]
for k in sorted(h):
    if h[k]['dtype']!='BF16' or len(h[k]['shape'])!=2 or 'embed' in k: continue
    F=f32(np.array(get(h,mm,o,k))); R,C=F.shape
    for ax,n in [(0,R),(1,C)]:
        for parts in [2,3,4,8,16]:
            if n%parts: continue
            s=n//parts
            B=[F[i*s:(i+1)*s] if ax==0 else F[:,i*s:(i+1)*s] for i in range(parts)]
            c=np.mean([abs(np.corrcoef(B[i].ravel()[:200000],B[i+1].ravel()[:200000])[0,1]) for i in range(parts-1)])
            if c>0.05: out.append((c,k,ax,parts))
out.sort(reverse=True)
for x in out[:40]: print(x)
