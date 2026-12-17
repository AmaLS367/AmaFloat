import numpy as np, re
from st import *
h,mm,o=open_st()
res=[]
for k in sorted(h):
    if h[k]['dtype']!='BF16' or len(h[k]['shape'])!=2 or 'embed' in k: continue
    if re.search(r'layers\.([1-9]|1[0-9]|2[0-2])\.',k) and not re.search(r'layers\.(2|3|19)\.',k): continue
    F=f32(np.array(get(h,mm,o,k))); R,C=F.shape
    for ax in [0,1]:
        n=F.shape[ax]
        for bs in [128,256,768]:
            if n%bs or n//bs<2 or n//bs>48: continue
            B=np.stack([(F[i*bs:(i+1)*bs] if ax==0 else F[:,i*bs:(i+1)*bs].T).ravel()[:300000] for i in range(n//bs)])
            Cm=np.abs(np.corrcoef(B)); np.fill_diagonal(Cm,0)
            best=Cm.max(1)  # best partner per block
            if best.mean()>0.15: res.append((round(best.mean(),3),k,ax,bs,n//bs))
res.sort(reverse=True)
for r in res: print(r)
