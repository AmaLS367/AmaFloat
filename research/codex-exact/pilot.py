"""Screen exact one-word predictors derived from a disjoint subset of E rows."""
from model import *
from dict_screen import hists,lookup
from phases import lengths
from scipy.special import gammaln

def positions(n,h):
    return (gammaln(n+1)-gammaln(h+1)-gammaln(n-h+1))/np.log(2.)
def select(train,lab,spacing=1):
    # Every prediction must occur in the retained rows. The high byte alone
    # determines the cost of a literal under the ordinary AmaFloat table.
    # Score each code by expected saved bits vs position cost, with mild smoothing.
    hi=np.bincount(lab>>8,weights=train.sum(0),minlength=256)
    price=lengths(hi,12)[lab>>8]+8
    n=train[0].sum()
    coarsened=np.cumsum(np.pad(train,((0,0),(spacing,spacing))),axis=1,dtype='i8')
    sm=coarsened[:,2*spacing:]-coarsened[:,:-2*spacing]
    sm=sm/(2.*spacing)
    cnt=(train+sm*4)/5
    merit=cnt*(price+np.log2(np.maximum(cnt,1)/n)-1.443)
    merit[train==0]=-1e10
    return merit.argmax(1),merit.max(1)

def main():
    e=Model()[EMBED]
    e=e[np.load('work/metrics.npy')[:,5]>.00005]
    lab=lookup(e);h=hists(e,lab);k=len(h)
    p=np.arange(k);rng=np.random.default_rng(29483)
    hi=np.bincount(lab>>8,weights=h.sum(0),minlength=256).astype('i8'); baseline=hi@lengths(hi,12)
    for stride in [16,8,4,2]:
        train=hists(e[::stride],lab)
        test=h-train;n=test[0].sum()
        price=lengths(np.bincount(lab>>8,weights=train.sum(0),minlength=256),12)
        for method in ['mode','expensive-3d','weighted','smooth4','smooth16','smooth64','rare-band']:
            if method=='mode':j=train.argmax(1)
            elif method=='expensive-3d':j=(train*((lab>>8)&127==0x3d)).argmax(1)
            elif method=='weighted':
                cnt=np.maximum(train,1)
                j=(cnt*(price[lab>>8]+8+np.log2(cnt/train[0].sum())-1.443)).argmax(1)
            elif method=='rare-band':j=(train*(price[lab>>8]>=4)).argmax(1)
            else:j,_=select(train,lab,int(method[6:]))
            ok=train[p,j]>0
            for ctrl in [0,1]:
                if ctrl:j=rng.permutation(j)
                rows=test[p,j]*ok
                hits=rows.sum()
                cost=positions(n,rows).sum()
                remaining=hi-np.bincount(lab[j]>>8,weights=rows,minlength=256).astype('i8')
                saving=(baseline-remaining@lengths(remaining,12)+8*hits-cost)/8
                benefit=(rows*(price[lab[j]>>8]+8)-positions(n,rows))/8
                print(f'{stride=:{2}} {method:<15} {ctrl=} hits={hits:7} net before map header {saving:10.1f} B profitable columns={(benefit>0).sum()} max p={rows.max()/n:.5f}')
if __name__=='__main__':main()
