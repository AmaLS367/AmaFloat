import numpy as np, collections
from st import *
h,mm,o=open_st()
by=collections.defaultdict(list)
for k in h:
    if h[k]['dtype']=='BF16' and len(h[k]['shape'])>=2 and 'embed' not in k: by[tuple(h[k]['shape'])].append(k)
res=[]
for s,ks in by.items():
    ks=sorted(ks); arrs={k:np.array(get(h,mm,o,k)).ravel()[:1<<20] for k in ks}
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            a,b=arrs[ks[i]],arrs[ks[j]]
            eq=(a==b).mean(); res.append((eq,ks[i],ks[j]))
res.sort(reverse=True)
for r in res[:15]: print(r)
print('median',np.median([r[0] for r in res]))
