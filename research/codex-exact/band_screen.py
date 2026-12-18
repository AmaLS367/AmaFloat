"""A held-out search over a fixed high-price band of BF16 words."""
from model import *
from dict_screen import hists,lookup,full,bits

def main():
    m=Model();e=m[EMBED];a=e[124]
    e=e[np.load('work/metrics.npy')[:,5]>.00005]
    lab=lookup(e);h=hists(e,lab)
    p=np.arange(1024)
    index=np.zeros(65536,'i4');index[lab]=np.arange(len(lab))
    band=(np.arange(256)+0x3d00)|np.array([0,32768])[:,None]
    ix=index[band].ravel();z=lab[ix]!=band.ravel()
    def lookup_band(tbl):
        y=tbl[:,ix].copy();y[:,z]=0
        return y
    bh=lookup_band(h)
    hi=np.bincount(lab>>8,weights=h.sum(0),minlength=256).astype('i8')
    for skip in [0,16,8]:
        if skip:
            tr=lookup_band(hists(e[::skip],lab));test=bh-tr
            n=len(e)-len(e[::skip])
            order=np.argsort(-tr,axis=1,kind='stable')
        else:
            test=bh;n=len(e)
            order=np.arange(512)[None,:]^((a&0x8000).astype('i4')[:,None]>>7)
        for l in range(0,9):
            k=1<<l; ids=order[:,:k]
            q=np.take_along_axis(test,ids,1)
            if skip:q*=np.take_along_axis(tr,ids,1)>0
            remaining=hi.copy()
            remaining[0x3d]-=q[ids<256].sum()
            remaining[0xbd]-=q[ids>=256].sum()
            pos=bits(n,q.sum(1)).sum()
            price=q.sum()*l+pos
            saving=full(hi)-full(remaining)-price
            print(f'stride={skip:2} K={k:3} hit={q.sum():9} mask={pos/8e6:.5f} MB  est L12 gain {saving/8e6:+.6f} MB  L8 {(full(hi,8)-full(remaining,8)-price)/8e6:+.6f} MB')
if __name__=='__main__':main()
