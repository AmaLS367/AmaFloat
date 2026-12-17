import numpy as np
from st import *
h,mm,o=open_st()
E=np.array(get(h,mm,o,'model.language_model.embed_tokens.weight'))
cnt=np.bincount(E.ravel(),minlength=65536).astype(np.float64)
L=-np.log2(np.where(cnt>0,cnt,1)/cnt.sum())
cb=L[E].sum(1)
print('baseline bpw',cb.sum()/E.size)
def ordv(u): u=u.astype(np.int32); return np.where(u&0x8000, -(u&0x7fff), u)
OA=ordv(E[124])
R=ordv(E)-OA[None,:]
med=np.median(np.abs(R),1)
for t in [0,1,2,4,8,16,32]: print('rows med<=',t,(med<=t).sum())
# class by med
cls=np.minimum(np.ceil(np.log2(med+1)*2).astype(int),40)
tot_save=0; sel=np.zeros(len(E),bool)
for it in range(3):
    save=0; newsel=np.zeros(len(E),bool); costr=np.full(len(E),np.inf)
    for c in np.unique(cls):
        rows=np.where((cls==c)&(sel if it else med<=64))[0]
        if len(rows)==0: continue
        rr=np.clip(R[rows],-4096,4096)+4096
        hc=np.bincount(rr.ravel(),minlength=8193).astype(float)+0.01
        Lr=-np.log2(hc/hc.sum())
        allrows=np.where(cls==c)[0]
        rr2=np.clip(R[allrows],-4096,4096)+4096
        esc=(np.abs(R[allrows])>=4096).sum(1)*16
        costr[allrows]=Lr[rr2].sum(1)+esc
    gain=cb-costr-18  # 18 bits per row index
    newsel=gain>0
    tab=sum((np.bincount((np.clip(R[newsel&(cls==c)],-4096,4096)+4096).ravel(),minlength=8193)>0).sum()*20 for c in np.unique(cls[newsel]))
    print('iter',it,'rows',newsel.sum(),'gain bits',gain[newsel].sum(),'table bits ~',tab,'net KB',(gain[newsel].sum()-tab-16*1024)/8/1024)
    sel=newsel
np.save('sel_rows.npy',np.where(sel)[0])
s=np.where(sel)[0]; print('example rows',s[:30], 'per-row gain mean bits/weight', (gain[sel]/1024).mean())
