"""Find per-column translations in Z/2^16. Count length-limited package-merge bits.
Experimental training: randomly selected halves, independent validation."""
from model import *
from collections import Counter

def lengths(h,bits=8):
    a=sorted((int(h[i]),[int(i)]) for i in np.flatnonzero(h))
    x=a
    for _ in range(1,bits):
        x=sorted(a+[(u[0]+v[0],u[1]+v[1]) for u,v in zip(x[::2],x[1::2])],key=lambda t:t[0])
    l=np.zeros(256,np.int32)
    if len(a)==1:l[a[0][1]]=1
    else:
        for _,sy in x[:len(a)*2-2]:
            for i in sy:l[i]+=1
    assert (not len(a)) or np.sum(1.0/np.exp2(l[l>0]))<=1
    return l

def histcols(e,step=16):
    k=e.shape[1];n=65536//step
    # Tiled histograms, bounded scratch.
    a=np.zeros((k,n),np.uint32)
    j=np.arange(k,dtype=np.int32)*n
    for i in range(0,len(e),16384):
        b=(e[i:i+16384]//step)+j
        a+=np.bincount(b.ravel(),minlength=k*n).reshape(k,n).astype('u4')
    return a

def score(h,step,d):
    x=np.asarray(d,'i4')
    if x.ndim==0:x=np.full(len(h),x,dtype='i4')
    n=h.shape[1]
    assert n*step==65536
    s=((np.arange(n,dtype='i4')[None,:]+x[:,None]//step) % n)
    return np.take_along_axis(h,s,axis=1).reshape(len(h),256,-1).sum(2,dtype='i8')

def table(h,step,choices):
    nz=np.flatnonzero(h.sum(0))
    hb=h[:,nz].astype('f8')
    pos=(nz*step)
    sym=((pos[None,:]-choices[:,None])&65535)>>8
    def cost(l):
        return hb@l[sym].astype('f8').T
    return cost

def solve(h,step,choices,d,lb=8,iters=10):
    cost=table(h,step,choices)
    for it in range(iters):
        y=score(h,step,d).sum(0)
        l=lengths(y,lb)
        l[l==0]=lb+1
        j=cost(l).argmin(1)
        new=choices[j]
        if np.array_equal(d,new):break
        d=new
    return d

def desc(h,lb=8):
    l=lengths(h,lb)
    return '@%.6f H%.6f'%(h@l/h.sum(),entropy(h))

def main():
    model=Model()
    e=model[EMBED]
    rng=np.random.default_rng(807631)
    ix=rng.permutation(len(e))
    # Exclude the exact attractor cluster to separate the two effects.
    ix=ix[np.load('work/metrics.npy')[ix,5]>=5e-5]
    step=8
    train=histcols(e[ix[::2]],step);test=histcols(e[ix[1::2]],step)
    all_=train+test
    print('N train/test',train[0].sum(),test[0].sum())
    def report(name,d):
        tr=score(train,step,d).sum(0)
        te=score(test,step,d).sum(0)
        q=tr+te; l=lengths(tr);l[l==0]=9
        print(f'{name:22s} train {desc(tr)} test {desc(te)} fixed={l@te/te.sum():.6f} L12 {desc(q,12)}',Counter(np.asarray(d).ravel().tolist()).most_common(5))
        return q@lengths(q)/q.sum()
    base=report('baseline',0)
    d=e[124]&32768
    ref=report('row 124 sign',d)
    for t in [1,4,16,64,256,1024,4096]:
        j=ix[::2][:t]
        u=(np.mean(bf(e[j]),axis=0)<0).astype('i4')*32768
        report('mean signs '+str(t),u)
    rng.shuffle(u);report('shuffled signs',u)
    s=np.where(train[:,:train.shape[1]//2].sum(1)*2<train[0].sum(),32768,0)
    report('mode signs',s)
    best={}
    for prec in [512,256,128,64,32,16,8]:
        shifts=np.array([0],dtype='i4') if prec==512 else np.arange(-512,513,prec,dtype='i4')
        choices=np.concatenate([shifts,shifts+32768])
        scores=[]
        for initial in [s,s+128,s+64,s+192]:
            d=solve(train,step,choices,initial,8)
            h=score(train,step,d).sum(0)
            scores.append((h@lengths(h)/h.sum(),d))
        _,d=min(scores,key=lambda t:t[0])
        z=report('fit step '+str(prec),d)
        best[prec]=d
        np.save('work/phase%d.npy'%prec,d.astype('<u2'))
        print('  est raw bits saving bytes',int((base-z)*all_.sum()/8),'vs ref',int((ref-z)*all_.sum()/8))
    # Conditional tables by sorted reference magnitude/sign, shrinking each code to
    # a one-byte residual at most. Compare uniform rephasing to column-specific fit.
    for nph in [1,2,4,8,16,32]:
        levels=np.arange(256//step)*step
        besthp=[(score(train,step,c).sum(0),c) for c in levels]
        c=min(besthp,key=lambda p:p[0]@lengths(p[0]))[1]
        if nph==1:report('global best phase',c)
        groups=np.array_split(np.argsort(e[124]&32767),nph)
        for typ in ['ref','fit']:
            p=(e[124]&32768 if typ=='ref' else s).astype('i4')
            acc=0
            for group in groups:
                a=score(train[group],step,p[group]+c).sum(0)
                b=score(test[group],step,p[group]+c).sum(0)
                l=lengths(a);l[l==0]=9;acc+=b@l
            print('tables by |A|',nph,typ,'test avg',round(acc/test.sum(),6))
    for prec in [128,8]:
        dd=best[prec].copy(); rng.shuffle(dd);report('shuffled d '+str(prec),dd)
        # Control: each row's columns permuted, then retrain and evaluate.
    x=e[ix[::2][:8192]];y=e[ix[1::2][:8192]]
    for ctrl in [False,True]:
        if ctrl:x,y=rng.permuted(x,axis=1),rng.permuted(y,axis=1)
        a=histcols(x,step);b=histcols(y,step)
        s=np.where(a[:,:a.shape[1]//2].sum(1)*2<a[0].sum(),32768,0)
        for prec in [128,8]:
            shifts=np.arange(-512,513,prec,dtype='i4')
            d=solve(a,step,np.r_[shifts,shifts+32768],s)
            print('shuffled train/test' if ctrl else 'real train/test','prec',prec)
            for k,z in [('plain',0),('sign',s),('fit',d)]:
                tr=score(a,step,z).sum(0); te=score(b,step,z).sum(0)
                l=lengths(tr);l[l==0]=9
                print(k,'train',desc(tr),'test fixed length',float(te@l/te.sum()))
if __name__=='__main__':main()
