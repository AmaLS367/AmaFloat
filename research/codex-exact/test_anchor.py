from model import *
from phases import lengths,histcols,score
from anchor import *
from collections import Counter

def report(h,d,tag):
    q=score(h,1,d).sum(0)
    print(f'{tag:26} N={q.sum()} support={(q>0).sum()} H={entropy(q):.7f} L8={q@lengths(q)/q.sum():.7f} L12={q@lengths(q,12)/q.sum():.7f}')

def main():
    e=Model()[EMBED]
    mask=np.load('work/metrics.npy')[:,5]>=5e-5
    # Exact per-column histograms for float-free translations (no trimming of tails).
    h=np.empty((1024,65536),np.uint32)
    for j in range(0,1024,32):
        b=np.ascontiguousarray(e[mask,j:j+32].T)
        for p,x in enumerate(b):
            h[j+p]=np.bincount(x,minlength=65536)
    # Drop all-zero groups for speed.
    a=e[A_ID];rng=np.random.default_rng(25175)
    for mode in ['plain','common','common128','sign','dyadic','hinge','hinge16']:
        d=translate(a,mode);report(h,d,mode)
    d=translate(a,'hinge')
    for i in range(4):
        report(h,rng.permutation(d),f'permute columns {i}')
    h=h.reshape(1024,256,256)
    # Retain whole distributions but randomize the alignment of row A.
    # An exact two-sided test of dot(|A|, conditional sign agreement) by permutation.
    n=h[:,0:128,:].sum((1,2)).astype(np.int64)
    total=int(h[0].sum()); sign=np.where(a&0x8000,-1,1)
    dot=(n*2-total)*sign
    print('mean sign hit',((dot/total+1)/2).mean(),'max',((dot/total+1)/2).max())
    samples=np.array([np.sum((n*2-total)*rng.permutation(sign)) for _ in range(9999)])
    print('sign prediction total excess',int(dot.sum()),'permutation count',len(samples),'min max',int(samples.min()),int(samples.max()),'p_two_abs',(1+np.sum(abs(samples)>=abs(dot.sum())))/(1+len(samples)))
    for ix in np.array_split(np.argsort(a&32767),8):
        print('octile |A|',float(abs(bf(a[ix])).min()),float(abs(bf(a[ix])).max()),float((dot[ix]/total+1).mean()/2))
if __name__=='__main__':main()
