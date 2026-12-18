"""Independent permutation tests for full-word flags, row/column and sign structure.
Run after probes, with data in the original unshifted BF16 code space.
"""
from anchor import A_ID
from channels import choose
from channel_inverse import layouts
from dictionary import targets
from pack import cpu_alias
from model import Model,EMBED
import numpy as np
import csv,sys

def pilot_null(m, seed=837455, ntrials=9999):
    e,_=cpu_alias(m[EMBED])
    pilot=e[::16]
    hist=np.zeros((1024,512),'i8')
    # Test histograms of the 512 possible codes in the selected band.
    for i in range(0,len(e),4096):
        x=e[i:i+4096]
        x=x[(np.arange(len(x))+i)%16!=0]
        r,j=np.where((x&0x7f00)==0x3d00)
        v=x[r,j]
        ix=j*512+(v&255)+((v>>7)&256)
        hist+=np.bincount(ix,minlength=1024*512).reshape(hist.shape)
    ref=e[A_ID]
    # 32 strata of 32 columns, adjacent in the order defined by the raw
    # reference row. This largely preserves its sign + magnitude, a real effect.
    strata=np.argsort(ref,kind='stable').reshape(32,32)
    print('retained rows',len(e),'pilot',len(pilot),'control assignment across columns or inside groups of 32 sorted by A')
    for k in [1,128]:
        q=targets(pilot,k,0)
        Q=np.zeros_like(hist)
        Q[np.arange(1024)[:,None],(q&255)+((q>>7)&256)]=1
        scores=np.rint(hist.astype('f8')@Q.T.astype('f8')).astype('i8')
        actual=scores.trace()
        print('K',k,'hits',actual,'swap513',scores[np.arange(1024),(np.arange(1024)-513)%1024].sum())
        for stratified in (False,True):
            rng=np.random.default_rng(seed+stratified)
            assignment=np.arange(1024)
            null=np.empty(ntrials,'i8')
            for t in range(ntrials):
                if stratified:
                    assignment[strata]=rng.permuted(strata,axis=1)
                else: rng.shuffle(assignment)
                null[t]=scores[np.arange(1024),assignment].sum()
            print('stratified',stratified,'trials',len(null),'null min/mean/max',null.min(),null.mean(),null.max(),
                'obs-mean',round(actual-null.mean(),1),'p upper',(1+int((null>=actual).sum()))/(ntrials+1))

def checker(u):
    # A balanced checkerboard partition of each original matrix. Both a row
    # offset and a column offset can be evaluated on previously unseen cells.
    n,k=u.shape
    assert n%2==k%2==0
    def pair(x,y):
        return np.stack((x,y),axis=1).reshape(n,k//2)
    a=u[::2,::2];b=u[1::2,1::2]
    train=pair(a,b)
    test=pair(u[::2,1::2],u[1::2,::2])
    x=(train&32767).clip(0x3500,0x4000)
    mu=x.mean()
    def to_shift(offset):
        return (np.rint(offset/8).astype('i4')*8).clip(-880,880).astype('<u2')
    r=to_shift(x.mean(1)-mu)
    c=to_shift(np.stack((x[::2].mean(0),x[1::2].mean(0)),axis=1).ravel()-mu)
    return train,test,r,c

def channel_null(m,seed=45732):
    rng=np.random.default_rng(seed)
    totals={}
    n=0
    def transform(x,r,c,even):
        y=x-r[:,None]
        y[::2]-=c[0 if even else 1::2]
        y[1::2]-=c[1 if even else 0::2]
        return y
    with open('logs/checker.csv','w') as fp:
        w=csv.writer(fp)
        w.writerow('tensor test_words raw global row both selected permuted selected_model'.split())
        for names in layouts():
            u=np.concatenate([m[key] for key in names])
            train,test,r,c=checker(u);n+=test.size
            zr,zc=np.zeros_like(r),np.zeros_like(c)
            candidates=[]
            for method,R,C in [('global',zr,zc),('row',r,zc),('col',zr,c),('both',r,c)]:
                b,d=choose(transform(train,R,C,True),8)
                candidates.append((b,d,method,R,C))
            best=min(candidates,key=lambda a:a[0])
            def bits(x):
                # Optimally recode the held-out high-byte stream for each
                # scheme. No mask or weight predictor is fitted on this half.
                return choose(x,256)[0]
            def eval_(cand,shuffle=False):
                b,d,method,R,C=cand
                if shuffle: R,C=rng.permutation(R),rng.permutation(C)
                return bits(transform(test,R,C,False)-np.uint16(d))
            results={'raw':bits(test),'global':eval_(candidates[0]),'row':eval_(candidates[1]),
                     'both':eval_(candidates[3]),'selected':eval_(best),'permuted':eval_(best,True)}
            for key,x in results.items():totals[key]=totals.get(key,0)+int(x)
            w.writerow([names[0],test.size,*results.values(),best[2]])
    print('held-out positions',n)
    for key,val in totals.items():
        print(key,'L8 bits',val,'bits/heldout high byte',round(val/n,7),'delta vs global (bits)',val-totals['global'])
    lines=list(csv.DictReader(open('logs/checker.csv')))
    for key in ['raw','global','permuted']:
        print('heldout selected wins / ties / losses vs',key,*[sum(np.sign(int(row[key])-int(row['selected']))==d for row in lines) for d in (1,0,-1)])
if __name__=='__main__':
    m=Model()
    if len(sys.argv)<2 or 'pilot' in sys.argv:pilot_null(m)
    if len(sys.argv)<2 or 'channels' in sys.argv:channel_null(m)
