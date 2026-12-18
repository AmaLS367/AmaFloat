"""Entropy fitting of exponent translations with a separable (row, column) inverse.

c[j] is subtracted once per column, r[i] once per row, in unsigned exponent
space. Inputs with a very small exponent receive no translation. This is
an integer bijection. CUDA can either add the shifts or fold powers of two
into the GEMV in the nonsaturating normal range.
"""
import numpy as np
from phases import lengths
from model import Model,EMBED
from channel_inverse import layouts
from channel_screen import biases
from pathlib import Path
import sys,time,csv

def hist(v):
    # Sign and exponent in one 9-bit symbol.
    n,k=v.shape
    h=np.zeros((n,512),'i4')
    for i in range(0,n,4096):
        part=v[i:i+4096]
        x=part.astype('i4')+(np.arange(len(part),dtype='i4')[:,None]<<9)
        h[i:i+len(part)]=np.bincount(x.ravel(),minlength=len(part)*512).reshape(len(part),512)
    return h

def step(h,sign,initial,iterations=4,limit=6):
    n=len(h)
    nz=np.flatnonzero(h.sum(axis=0))
    raw=h[:,nz]
    base=raw.astype('f8')
    candidates=np.array(sorted(range(-limit,limit+1),key=abs),dtype='i4')
    if sign:candidates=np.r_[candidates,candidates+256]
    shifted=(nz[None,:]-candidates[:,None])&511
    symbols=shifted>>1
    # Permit the shift only if both representations are normal. For
    # very small words, including zeros, leave the exponent unchanged.
    bad=(nz&255)<64
    small=(raw[:,bad].sum(1)!=0) if bad.any() else None
    def evaluate(d):
        s=((nz[None,:]-d[:,None])&511)>>1
        f=np.bincount(s.ravel(),raw.ravel(),minlength=256).astype('i8')
        l=lengths(f)
        return int(f@l),l
    best=10**18,None
    for init in initial:
        d=np.broadcast_to(np.asarray(init,dtype='i4'),(n,)).copy()
        if small is not None:d[small]=0
        for it in range(1+iterations):
            b,l=evaluate(d)
            if b<best[0]:best=b,d.copy()
            if it==iterations:break
            # An unused high byte is priced as an escape, then the full
            # codebook is rebuilt and charged, even for a single rare symbol.
            l[l==0]=9
            costs=base@l[symbols].astype('f8').T
            z=candidates[costs.argmin(axis=1)]
            if small is not None:z[small]=0
            if np.array_equal(z,d):break
            d=z
    return best

def fit(u,cols=True,sign=False):
    n,k=u.shape
    v=u>>7
    r,c,_=biases(u)
    def init(t):
        return [0]+[np.rint((t.ravel()+p)/128).astype('i4').clip(-6,6) for p in [-64,0,64,128]]
    # r- and c-passes share a scalar degree of freedom. Starting from
    # different quantization origins avoids fixing one poor local minimum.
    zeros=np.zeros(k,'i4')
    base=np.bincount((v>>1).ravel(),minlength=256)
    b0=int(base@lengths(base))
    b,rr=step(hist(v),sign,init(r))
    cc=zeros
    ronly=b,rr,cc
    best=ronly
    if cols:
        for i in range(3):
            y=(v-rr.astype('u2')[:,None])&511
            b,cc2=step(hist(y.T),sign,([cc]+init(c) if i==0 else [cc]),3,limit=4)
            if b<best[0]:best=b,rr,cc2
            if np.array_equal(cc2,cc):break
            cc=cc2
            y=(v-cc.astype('u2')[None,:])&511
            b,rr2=step(hist(y),sign,[rr],3)
            if b<best[0]:best=b,rr2,cc
            if np.array_equal(rr2,rr):break
            rr=rr2
    def words(z):
        return (z.astype('<u2')<<7).view('<i2')
    b,r,c=best
    new=u-words(r).view('u2')[:,None]-words(c).view('u2')[None,:]
    orig=(u>>7)&255
    changed=(new>>7)&255
    bad=(orig<64)|(orig>244)
    assert np.all(changed[bad]==orig[bad]) and np.all(changed[~bad]>=50) and np.all(changed[~bad]<255)
    h=np.bincount((new>>8).ravel(),minlength=256)
    assert b==int(h@lengths(h)) and b<=ronly[0]<=b0
    return b0,ronly[0],b,words(ronly[1]),words(r),words(c)

def create(sign=False):
    model=Model()
    plan={}
    start=time.time()
    stem='signed' if sign else 'scale'
    with open(f'logs/{stem}-scan.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow('tensor N K base row both nonzero_rows nonzero_cols'.split())
        total=np.zeros(3,'i8')
        for i,names in enumerate(layouts()):
            x=np.concatenate([model[key] for key in names])
            b0,b1,b2,r1,r2,c2=fit(x,sign=sign)
            plan[f'r{i}']=r1;plan[f'a{i}']=r2;plan[f'b{i}']=c2
            total+=np.array([b0,b1,b2])
            writer.writerow([names[0],*x.shape,b0,b1,b2,np.count_nonzero(r2),np.count_nonzero(c2)])
            if i%4==3:print(i+1,'base, row, both bits',*total,'saved B',*(total[0]-total[1:])//8,'elapsed',round(time.time()-start,2))
    np.savez(f'work/{stem}.npz',**plan)

if __name__=='__main__':create('signed' in sys.argv)
