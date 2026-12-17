import numpy as np
from st import *
h,mm,o=open_st()
P=np.array(get(h,mm,o,'model.visual.pos_embed.weight'))
F=f32(P).astype(np.float64).reshape(48,48,768)
def ordv(u): u=u.astype(np.int64); return np.where(u&0x8000, -(u&0x7fff), u)
def bf16rne(x):
    u=x.astype(np.float32).view(np.uint32); r=((u>>16)&1)+0x7FFF; return ((u+r)>>16).astype(np.uint16)
def resid_bits(pred):
    q=bf16rne(pred); r=(ordv(P.reshape(48,48,768))-ordv(q)).ravel()
    c=np.bincount(r-r.min()); p=c[c>0]/c.sum(); return -(p*np.log2(p)).sum(), np.median(np.abs(r))
cnt=np.bincount(P.ravel()); p=cnt[cnt>0]/cnt.sum(); print('baseline order0 bits',-(p*np.log2(p)).sum())
# planar (Lorenzo) prediction
pr=F.copy(); pr[1:,1:]=F[:-1,1:]+F[1:,:-1]-F[:-1,:-1]; print('lorenzo',resid_bits(pr))
pr=F.copy(); pr[1:]=F[:-1]; print('up',resid_bits(pr))
# bilinear interpolation of k x k grid (align_corners variants), least squares
def interp_mat(n,k,ac):
    M=np.zeros((n,k))
    for i in range(n):
        x=i*(k-1)/(n-1) if ac else max((i+0.5)*k/n-0.5,0)
        x0=min(int(np.floor(x)),k-1); x1=min(x0+1,k-1); w=x-x0
        M[i,x0]+=1-w; M[i,x1]+=w
    return M
for k in [12,16,24,27,32]:
  for ac in [0,1]:
    M=interp_mat(48,k,ac); Mp=np.linalg.pinv(M)
    G=np.einsum('ik,jl,kld->ijd',Mp,Mp,F)   # LS grid (separable)
    pred=np.einsum('ik,jl,kld->ijd',M,M,G)
    print(k,ac,'rel err',np.abs(pred-F).mean()/np.abs(F).mean(), resid_bits(pred))
