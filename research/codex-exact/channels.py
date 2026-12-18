"""Learn integer offsets for the actual 96 concatenated text GEMVs.

The alignment is in BF16 *code* space, never in floating point. Optimize the
shared origin against the real package-merge cost of the transformed symbols.
"""
from channel_inverse import LAYERS,layouts
from channel_screen import biases
from phases import lengths
from model import *
import csv

def choose(u,step,objective=8):
    # Enumerate the low-byte origin. High symbols rotate every 256;
    # no need to search further. Use a length cap of 8 for HZ2.
    h=np.bincount(u.ravel(),minlength=65536)
    cdf=np.cumsum(np.r_[0,h,h[:256]],dtype='i8')
    v=np.arange(257,dtype='i4')*256
    best=None
    for delta in range(0,256,step):
        hi=np.diff(cdf[v+delta])
        l=lengths(hi,objective)
        b=(int(hi@l),delta)
        if best is None or b<best:best=b
    return best

def fit(u,kind,flags,step):
    r,c,_=biases(u)
    z=np.zeros((1,1),'i4')
    variants=[('both',r,c),('row',r,z),('col',z,c),('global',z,z)]
    opts=[]
    for name,R,C in variants:
        if (not flags&1 and R.size>1) or (not flags&2 and C.size>1):continue
        if kind=='scalar' and name!='global':continue
        if kind=='powers':
            # Two choices of origin relative to the 128-spaced quantizer.
            for phase in [0,32,64,96]:
                rr=np.rint((R+phase)/128).astype('i4')*128
                cc=np.rint(C/128).astype('i4')*128
                lo=np.clip(rr,-768,768)
                w=u-lo.astype('u2')-cc.astype('u2')
                cost,delta=choose(w,128)
                opts.append((cost,delta,name,lo,cc))
        else:
            rr=(np.rint(R/step).astype('i4')*step).clip(-880,880)
            cc=(np.rint(C/step).astype('i4')*step).clip(-880,880)
            w=u-rr.astype('u2')-cc.astype('u2')
            cost,delta=choose(w,max(4,step))
            opts.append((cost,delta,name,rr,cc))
    cost,delta,name,rr,cc=min(opts,key=lambda t:t[0])
    delta=delta if delta<128 else delta-256
    if flags&1:rr=rr+delta
    else:cc=cc+delta
    r=np.broadcast_to(rr,(u.shape[0],1)).ravel().astype('<i2')
    c=np.broadcast_to(cc,(1,u.shape[1])).ravel().astype('<i2')
    return r,c,name,delta,cost

def apply(m,tensors,kind):
    flags={'tuned':1,'scaler':1,'scalerc':3,'wide':3,'rows':1,'scalar':1,'powers':1,'columns':2,'wide16':3}[kind]
    step=1 if kind in ('wide16','powers','scalar') else 8
    def as_aux(t):
        if step==1:return t.view('<u2')
        assert t.min()>=-1024 and t.max()<=1016 and (t%8==0).all()
        return (t//8).astype('i1').view('<u2')
    side=[];s=0
    if kind in ('scaler','scalerc','tuned'): scales=np.load('work/tuned.npz' if kind=='tuned' else 'work/scale.npz')
    with open(f'logs/{kind}-plan.csv','w') as f:
        out=csv.writer(f);out.writerow('group n k method z rmin rmax cmin cmax L8base L8after'.split())
        for idx,names in enumerate(layouts()):
            u=np.concatenate([m[k] for k in names])
            n,k=u.shape
            baseline=choose(u,256)[0]
            if kind in ('scaler','scalerc','tuned'):
                r=scales[f'r{idx}' if kind!='scalerc' else f'a{idx}']
                c=scales[f'b{idx}'] if kind=='scalerc' else np.zeros(k,'<i2')
                if kind!='tuned':
                    assert np.max(abs(r))<=768 and np.max(abs(c))<=512
                    assert ((r%128)==0).all() and ((c%128)==0).all()
                name,z=kind,0
                cost=choose(u-r.view('u2')[:,None]-c.view('u2')[None,:],256)[0]
            else:r,c,name,z,cost=fit(u,kind,flags,step)
            s+=baseline-cost
            out.writerow([names[0],n,k,name,z,r.min(),r.max(),c.min(),c.max(),baseline,cost])
            assert cost<=baseline
            v=u-r.view('u2')[:,None]-c.view('u2')[None,:]
            assert np.array_equal(v+r.view('u2')[:,None]+c.view('u2')[None,:],u)
            if kind=='powers':
                if not np.all((((v>>7)&255)>0)&(((v>>7)&255)<255)):
                    r.fill(0);v=u
            start=0
            for t in names:
                end=start+m[t].shape[0]
                tensors[t]=v[start:end];start=end
            side.append(np.array([n,k,flags,step],'<u2'))
            if flags&1:side.append(as_aux(r))
            if flags&2:side.append(as_aux(c))
    tensors[LAYERS]=np.concatenate(side)
    print('text groups',idx+1,'aux bytes',tensors[LAYERS].nbytes,'projected L8 bits saving before metadata & padding',s)
