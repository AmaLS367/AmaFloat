"""Integer alignment tuned to actual bounded-prefix lengths, one byte per
row. Prefix-sum evaluation avoids one full GEMV traversal per candidate.
All row shifts can be added to the BF16 word in the register file.
"""
from model import Model
from phases import lengths
from channel_inverse import layouts
from channels import fit
import csv,time,numpy as np

def tune(u,initial,iters):
    r=initial.astype('i4')//8
    n,k=u.shape
    # Histograms at eight-code resolution. Only keep nonempty bins.
    v=(u>>3).astype('i4')
    have=np.unique(v)
    lookup=np.zeros(8192,'i4')
    lookup[have]=np.arange(len(have))
    ix=lookup[v]+np.arange(n,dtype='i4')[:,None]*len(have)
    h=np.bincount(ix.ravel(),minlength=n*len(have)).reshape(n,-1).astype('i4')
    shifts=np.array(sorted(range(-128,128),key=abs),dtype='i4')
    # Matrix of symbols obtained with each candidate (always modular).
    sym=((have[None,:]-shifts[:,None])&8191)>>5
    def cost(rr):
        bins=((have[None,:]-rr[:,None])&8191)>>5
        f=np.bincount(bins.ravel(),h.ravel(),minlength=256).astype('i8')
        lengths8=lengths(f)
        return int(f@lengths8),lengths8
    base,l=cost(r)
    best,ch=base,r
    # A code length can change only at a multiple of 32 extended bins.
    # Use the cumulative histograms at boundaries.
    F=np.cumsum(np.c_[np.zeros(n,'i4'),h],axis=1,dtype='i4')
    for _ in range(iters):
        l[l==0]=9
        jump=l-np.roll(l,1)
        t=np.zeros((n,len(shifts)),'i4')
        # For each boundary B, use #X < B+d. If the boundary wraps, the
        # missing full laps are constant corrections independent of X.
        for j in np.flatnonzero(jump):
            b=j*32+shifts
            q=b//8192
            g=np.searchsorted(have,b&8191)
            t+=int(jump[j])*(F[:,g]+(q*k))
        z=shifts[np.argmax(t,axis=1)]
        if np.array_equal(z,r):break
        r=z
        b,l=cost(z)
        if b<best:best,ch=b,z
    return (ch*8).astype('<i2'),base,best

if __name__=='__main__':
    m=Model();total=np.zeros(3,'i8');plan={}
    from channels import choose
    start=time.time()
    with open('logs/tuned-scan.csv','w') as f:
        writer=csv.writer(f);writer.writerow('tensor base initial tuned'.split())
        for i,keys in enumerate(layouts()):
            u=np.concatenate([m[t] for t in keys])
            r,_,_,_,b0=fit(u,'rows',1,8)
            rr,b1,b2=tune(u,r,4)
            assert b0==b1 and b2<=b1
            assert choose(u-rr.view('u2')[:,None],256)[0]==b2
            b=choose(u,256)[0]
            plan[f'r{i}']=rr
            total+=[b,b1,b2]
            writer.writerow([keys[0],b,b1,b2])
            if i%4==3: print('groups',i+1,'L8 bits',*total,'bytes saved',*((total[0]-total[1:])//8),'seconds',round(time.time()-start,2))
    np.savez('work/tuned.npz',**plan)
