import numpy as np, collections
from st import *
h,mm,o=open_st()
E=np.array(get(h,mm,o,'model.language_model.embed_tokens.weight'))
F=f32(E)
def ordv(u): u=u.astype(np.int32); return np.where(u&0x8000, -(u&0x7fff), u)
OA=ordv(E[124]); medA=np.median(np.abs(ordv(E)-OA),1)
rng=np.random.default_rng(1)
pairs=set()
for band in range(24):
    d=rng.choice(1024,10,replace=False)
    q=np.floor(F[:,d]/0.008+rng.random()).astype(np.int16)
    key=np.ascontiguousarray(q).view(np.dtype((np.void,20))).ravel()
    u,inv,c=np.unique(key,return_inverse=True,return_counts=True)
    for g in np.where((c>1)&(c<50))[0]:
        rows=np.where(inv==g)[0]
        for i in range(len(rows)):
            for j in range(i+1,len(rows)): pairs.add((rows[i],rows[j]))
print('cand pairs',len(pairs))
P=np.array(sorted(pairs))
OE=None
md=np.array([np.median(np.abs(ordv(E[a])-ordv(E[b]))) for a,b in P])
good=P[md<=8]
print('pairs med<=8:',len(good))
far=[(a,b,m) for (a,b),m in zip(P,md) if m<=8 and medA[a]>32 and medA[b]>32]
print('near pairs not near A:',len(far)); print(far[:30])
np.save('nearpairs.npy',np.array([(a,b,m) for (a,b),m in zip(P,md) if m<=16]))
