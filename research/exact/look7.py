import numpy as np
from st import *
h,mm,o=open_st()
E=np.array(get(h,mm,o,'model.language_model.embed_tokens.weight'))
sel=np.load('sel_rows.npy'); A=f32(E[124]).astype(np.float64)
def ordv(u): u=u.astype(np.int32); return np.where(u&0x8000, -(u&0x7fff), u)
D=f32(E[sel]).astype(np.float64)-A
R=ordv(E[sel])-ordv(E[124])
med=np.median(np.abs(R),1); o_=np.argsort(med)
for i in o_[[270,300,350,400,500,600,680]]:
    d=D[i]; print(sel[i],'medULP',med[i],'delta pct',np.percentile(np.abs(d),[10,50,90,99]), 'corr(d,A)',np.corrcoef(d,A)[0,1])
X=D[med>2]; X=X-X.mean(0)
s=np.linalg.svd(X,compute_uv=False); ev=s**2/np.sum(s**2)
print('nrows',len(X),'PCA cum var',np.cumsum(ev)[[0,1,2,4,9,19,49]])
# delta vs A direction: d ≈ c*A?
c=(D@A)/(A@A); print('c pct',np.percentile(c[med>2],[5,50,95]))
r2=1-((D-c[:,None]*A)**2).sum(1)/(D**2).sum(1); print('R2 along A pct',np.percentile(r2[med>2],[5,50,95]))
# mean delta direction
m=D[med>2].mean(0); cm=(D@m)/(m@m); r2m=1-((D-cm[:,None]*m)**2).sum(1)/(D**2).sum(1); print('R2 along mean delta',np.percentile(r2m[med>2],[5,50,95]))
