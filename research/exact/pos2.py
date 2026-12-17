import numpy as np
from st import *
h,mm,o=open_st()
def ordv(u): u=u.astype(np.int64); return np.where(u&0x8000, -(u&0x7fff), u)
def bf16rne(x):
    u=x.astype(np.float32).view(np.uint32); r=((u>>16)&1)+0x7FFF; return ((u+r)>>16).astype(np.uint16)
def H(r):
    c=np.bincount(r-r.min()); p=c[c>0]/c.sum(); return -(p*np.log2(p)).sum()
P=np.array(get(h,mm,o,'model.visual.pos_embed.weight')).reshape(48,48,768); F=f32(P).astype(np.float64)
def sh(a,dy,dx):
    b=np.zeros_like(a); b[dy:,dx:]=a[:48-dy,:48-dx] if dx>=0 else 0; return b
feats=[sh(F,1,0),sh(F,0,1),sh(F,1,1),sh(F,2,0),sh(F,0,2)]
ur=np.zeros_like(F); ur[1:,:-1]=F[:-1,1:]; feats.append(ur)
A=np.stack([f.reshape(-1,768) for f in feats],-1)
m=np.zeros((48,48),bool); m[2:,2:-1]=True; mm_=m.ravel()
for nf in [2,3,6]:
    X=A[mm_][:,:,:nf].reshape(-1,nf); y=F.reshape(-1,768)[mm_].ravel()
    c,*_=np.linalg.lstsq(X,y,rcond=None)
    pred=(A[:,:,:nf]@c).reshape(48,48,768)
    r=(ordv(P)-ordv(bf16rne(pred)))
    print(nf,'coef',np.round(c,3),'H',H(r[m].ravel()),'order0 same',H(P[m].ravel().astype(np.int64)))
# per-dim LS (768 dims x 6 coef) 
r_all=[]
for d in range(768):
    X=A[mm_,d,:]; y=F.reshape(-1,768)[mm_,d]; c,*_=np.linalg.lstsq(X,y,rcond=None)
    pred=A[:,d,:]@c; r_all.append(ordv(P.reshape(-1,768)[:,d])-ordv(bf16rne(pred)))
R=np.stack(r_all,1)[mm_]; print('per-dim LS H',H(R.ravel()))
# conditional on per-dim scale: entropy of r grouped by dim-scale class
s=np.median(np.abs(R),0); cls=np.round(np.log2(s+1)*2).astype(int)
tot=0
for c_ in np.unique(cls): sub=R[:,cls==c_].ravel(); tot+=H(sub)*sub.size
print('per-dim LS + scale class H',tot/R.size)
