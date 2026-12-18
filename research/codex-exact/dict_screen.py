"""Screen exact dictionary hits supplied only by retained rows, positions counted."""
from model import *
from phases import lengths
from scipy.special import gammaln

def full(hi,lb=12):return int(hi@lengths(hi,lb)+hi.sum()*8)
def bits(n,k):return (gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1))/np.log(2.)
def lookup(e):
    # Compact observed alphabet. Encoding/decoding can use full histograms directly.
    lab=np.unique(e[:4096])
    hist=np.zeros(65536,'i8')
    for i in range(0,len(e),1<<14):hist+=np.bincount(e[i:i+(1<<14)].ravel(),minlength=65536)
    return np.flatnonzero(hist).astype('u2')
def hists(e,lab):
    cnt=np.zeros((1024,len(lab)),'i8')
    for j in range(0,1024,32):
        for k,v in enumerate(np.ascontiguousarray(e[:,j:j+32].T)):
            cnt[j+k]=np.bincount(v,minlength=65536)[lab]
    return cnt
def screen(label,train,test,lab):
    n=test[0].sum()
    idx=np.argsort(-train,axis=1,kind='stable')[:,:1024]
    tags=np.take_along_axis(train,idx,1)
    hh=np.take_along_axis(test,idx,1)*(tags>0)
    base=np.bincount((lab>>8),weights=test.sum(0),minlength=256).astype('i8')
    residual=base.copy();cc=np.zeros(len(test),'i8');ii=0
    assert base.sum()==n*len(test)
    for l in range(11):
        k=1<<l; sub=hh[:,ii:k];cc+=sub.sum(1)
        residual-=np.bincount((lab[idx[:,ii:k]]>>8).ravel(),weights=sub.ravel(),minlength=256).astype('i8')
        # Optimistic position cost (per-column hit counts not included yet)
        charge_col=bits(n,cc).sum()+l*cc.sum()
        charge_global=bits(n*len(test),cc.sum())+l*cc.sum()
        total=full(base)-full(residual)
        print(f'{label:23s} K={k:4} p={cc.sum()/test.sum():.6f} hits={cc.sum():9} est net MB global={(total-charge_global)/8e6:+.5f} col={(total-charge_col)/8e6:+.5f} L8col={(full(base,8)-full(residual,8)-charge_col)/8e6:+.5f}')
        ii=k

def main():
    m=Model();e=m[EMBED]
    ar=np.load('work/metrics.npy')
    # Do not allow the near-exact copies to enter the training or the estimate.
    e=e[ar[:,5]>.00005]
    lab=lookup(e)
    total=hists(e,lab);print('support',len(lab),'shape',e.shape)
    rng=np.random.default_rng(61233)
    for skip in [64,16,8,4,2]:
        train=hists(e[::skip],lab)
        test=total-train
        screen('stride '+str(skip),train,test,lab)
        if skip==8:
            screen('misaligned',train[rng.permutation(1024)],test,lab)
            screen('global modes',np.broadcast_to(train.sum(0),train.shape),test,lab)
            a=lab[None,:]
            b=bf(m[EMBED][124])[:,None]
            # Closest codes to the reference, no data-dependent histogram.
            q=np.where(train>0,-abs(bf(a)-b),-1e3)
            screen('near reference',q+2,test,lab)
if __name__=='__main__':main()
