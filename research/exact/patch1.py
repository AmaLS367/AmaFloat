import numpy as np
from st import *
h,mm,o=open_st()
W=np.array(get(h,mm,o,'model.visual.patch_embed.proj.weight'))  # 768,3,2,16,16
F=f32(W).astype(np.float64)
def ordv(u): u=u.astype(np.int64); return np.where(u&0x8000, -(u&0x7fff), u)
def bf16rne(x):
    u=x.astype(np.float32).view(np.uint32); r=((u>>16)&1)+0x7FFF; return ((u+r)>>16).astype(np.uint16)
def H(r):
    c=np.bincount(r-r.min()); p=c[c>0]/c.sum(); return -(p*np.log2(p)).sum()
def rb(pred,mask):
    r=(ordv(W)-ordv(bf16rne(pred)))[mask]; return H(r), np.median(np.abs(r))
cnt=np.bincount(W.ravel()); p=cnt[cnt>0]/cnt.sum(); print('order0',-(p*np.log2(p)).sum())
m=np.zeros(W.shape,bool); m[:,:,1]=True
pr=F.copy(); pr[:,:,1]=F[:,:,0]; print('t1<-t0',rb(pr,m))
m=np.zeros(W.shape,bool); m[:,1:]=True
pr=F.copy(); pr[:,1:]=F[:,:-1]; print('c<-c-1',rb(pr,m))
m=np.zeros(W.shape,bool); m[...,1:]=True
pr=F.copy(); pr[...,1:]=F[...,:-1]; print('x<-x-1',rb(pr,m))
# LS causal predictor with neighbors: t0 same pos (for t1), left, up, upleft, prev channel same pos
X=[];feat=[]
def sh(a,ax,k):
    b=np.zeros_like(a); s=[slice(None)]*a.ndim; d=[slice(None)]*a.ndim
    s[ax]=slice(k,None); d[ax]=slice(None,-k); b[tuple(s)]=a[tuple(d)]; return b
fs=[sh(F,4,1),sh(F,3,1),sh(sh(F,3,1),4,1),sh(F,2,1),sh(F,1,1),sh(sh(F,1,1),2,1)*0+sh(sh(F,2,1),4,1)]
A=np.stack([f.ravel() for f in fs],1); y=F.ravel()
mask=np.ones(W.shape,bool); mask[...,0]=False; mask[...,0,:]=False
coef,*_=np.linalg.lstsq(A[mask.ravel()],y[mask.ravel()],rcond=None); print('coef',coef)
pred=(A@coef).reshape(F.shape); print('LS causal',rb(pred,mask), 'order0 on same mask',H(W[mask].astype(np.int64)))
