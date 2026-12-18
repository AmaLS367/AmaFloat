"""First pass over all rows of the tied embedding. No tokenizer or side model."""
from model import *
from collections import Counter

def runs(ids):
    return [(int(g[0]),int(g[-1]),len(g)) for g in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if g.size]

def main():
    e=Model()[EMBED]
    ref=e[124]
    a=[]
    for i in range(0,len(e),4096):
        u=e[i:i+4096]
        d=(u-ref).view(np.int16).astype('i4')
        s=np.abs(d)
        v=bf(u)-bf(ref)
        a.append(np.stack([np.sum(s==0,1),np.sum(s<=1,1),np.sum(s<=7,1),np.sum(s<=127,1),np.sum(s>=32700,1),
              np.sqrt(np.mean(v**2,1)),np.max(s,1),np.median(s,1), np.max(np.abs(v),1),np.sum((u>>8)==(ref>>8),1)]))
    ar=np.concatenate(a,axis=1).T
    np.set_printoptions(precision=4,linewidth=150)
    print('metrics: eq,<=1,<=7,<=127,>32700, rms, max abs d, median abs d, max abs error, equal hi')
    ix=np.argsort(ar[:,5])
    for i in [0,209,210,211,250,267,268,269,270,300,350,400,500,600,700,800,900,1000,1200,1400,1600,1800,2000,2500,3000,4000,5000,8000,10000,20000,50000,100000,200000,len(ix)-1]:
        print(i,ix[i],ar[ix[i]])
    for p,v in enumerate([.0,1e-6,5e-6,1e-5,2e-5,5e-5,1e-4,2e-4,5e-4,1e-3,2e-3,5e-3,.01,.015,.02,.03,.04,.05]):
        ids=np.flatnonzero(ar[:,5]<=v)
        if not len(ids):continue
        print('RMS<=',v,'N',len(ids),'runs',len(runs(ids)),'top runs',sorted(runs(ids),key=lambda x:-x[-1])[:5])
        if len(ids)>12000: continue
        q=e[ids]
        d=(q-ref).view(np.int16)
        h=np.bincount(d.view(np.uint16).ravel(),minlength=65536)
        total=0
        for row in d:
            _,counts=np.unique(row,return_counts=True)
            total+=entropy(counts)
        print('transformed entropy',round(entropy(h),5),'avg row',round(total/len(q),5),'eq',round(h[0]/d.size,4),'d most',[(int(np.int32(t+32768)%65536-32768),int(h[t])) for t in h.argsort()[-7:][::-1]])
    print('matching >= 16', (ar[:,0]>=16).sum(), '>= 32',(ar[:,0]>=32).sum(),'>=128',(ar[:,0]>=128).sum())
    ids=ix[:5000]
    near=bf(e[ids])-bf(ref)
    for a,b in [(211,268),(268,320),(320,700),(700,1400),(1400,2000),(2000,5000)]:
        d=near[a:b]
        s=np.linalg.svd(d,compute_uv=False)
        p=np.cumsum(s*s)/(s@s)
        print(a,b,'cum energy',p[[0,1,2,4,9,15,31,47]],'num unique',len(np.unique(e[ids[a:b]],axis=0)))
    for target in (124,ix[215]):
        print('ref',target,'matches',runs(np.flatnonzero(np.concatenate([np.all(e[i:i+4096]==e[target],axis=1) for i in range(0,len(e),4096)]))))
    np.save('work/metrics.npy',ar)
if __name__=='__main__':main()
