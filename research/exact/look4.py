import numpy as np
from st import *
h,mm,o=open_st()
E=np.array(get(h,mm,o,'model.language_model.embed_tokens.weight'))
A=E[124]; B=E[125]
print('A vs B differ elems', (A!=B).sum(), np.where(A!=B)[0][:20], A[A!=B][:10], B[A!=B][:10])
eqA=(E==A).sum(1); eqB=(E==B).sum(1)
m=np.maximum(eqA,eqB)
for t in [1024,1000,900,800,600,400,200,100,50,30,20,10]:
    print(t,(m>=t).sum())
# baseline chance: compare with random row's equality to typical row
rng=np.random.default_rng(0); r=rng.integers(0,248000,2000)
print('typical eq with A among random rows: mean',eqA[r].mean(),'max',eqA[r].max())
idx=np.argsort(-m)[:400]
np.save('near_idx.npy',np.argsort(-m))
print([ (int(i),int(m[i])) for i in idx[260:400:5]])
# ULP distance of near rows to A
def ordv(u): u=u.astype(np.int32); return np.where(u&0x8000, -(u&0x7fff), u)
for i in idx[266:290]:
    d=ordv(E[i])-ordv(A); print(i, m[i], np.abs(d).max(), np.percentile(np.abs(d),[50,90]))
