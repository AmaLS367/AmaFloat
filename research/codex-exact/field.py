"""Statistics and candidate predictors for the 48x48 visual position field."""
from model import *
from copy_search import rne
PKEY='model.visual.pos_embed.weight'

def report(name,target,predict):
    z=target.reshape(-1,768);a=predict.reshape(-1,768)
    d=(z-a).view('i2').astype('i4')
    H=entropy(np.bincount((d.ravel()&65535)))
    print(f'{name:19} n={d.size:8} equal={np.sum(d==0):6} p={np.mean(d==0):.5f} med={np.median(abs(d)):.1f} H={H:.3f}')
    raw=[b+16*np.mean(np.abs(d)>=(1<<(b-1)),axis=0) for b in range(2,11)]
    print('  fixed b 2..10',np.round(np.mean(raw,axis=1),3),'optimal individual channels',np.round(np.min(raw,axis=0).mean(),4),'q',np.round(np.quantile(np.min(raw,axis=0),[.01,.1,.25,.5,.75,.9,.99]),2))
    return d
def lattice(u,step=2):
    # Separable anchored cells, last boundary repeats final anchor.
    i=np.arange(48)
    lo=i//step;hi=np.minimum(lo+1,(47//step))
    offset=(i%step).astype('f4')/np.float32(step)
    base=bf(u[::step,::step])
    left=base[lo]*(1-offset[:,None,None])+base[hi]*offset[:,None,None]
    p=left[:,lo]*(1-offset[None,:,None])+left[:,hi]*offset[None,:,None]
    m=np.ones((48,48),bool);m[::step,::step]=0
    return u[m],rne(p[m])
def main():
    u=Model()[PKEY].reshape(48,48,768)
    f=bf(u);print('RMS',np.sqrt((f*f).mean()),'shape',f.shape)
    report('above',u[1:],u[:-1])
    report('left',u[:,1:],u[:,:-1])
    report('planar',u[1:,1:],rne(f[1:,:-1]+f[:-1,1:]-f[:-1,:-1]))
    report('nearest H',u[:,1::2],u[:,::2])
    report('nearest V',u[1::2],u[::2])
    report('horizontal',u[:,1:47:2],rne((f[:,:46:2]+f[:,2::2])*.5))
    report('vertical',u[1:47:2],rne((f[:46:2]+f[2::2])*.5))
    row,col=np.indices((48,48))
    h=(row+col)%2==1
    z=(np.roll(f,1,0)+np.roll(f,-1,0)+np.roll(f,1,1)+np.roll(f,-1,1))*.25
    report('checkerboard',u[h],rne(z[h]))
    for step in [2,3,4,6,8]:
        t,p=lattice(u,step)
        report(f'lattice {step}',t,p)
    # Row + column low-rank fields and a constant spatial DC per channel.
    m=~((row==0)|(col==0))
    report('axes',u[m],rne((f[0:1,:,:]+f[:,0:1,:]-f[:1,:1,:])[m]))
    mean=f.mean((0,1))
    report('spatial mean',u,np.broadcast_to(rne(mean),u.shape))
    print('channel spatial sd/abs(mean)',np.quantile(f.std((0,1))/abs(mean),[0,.01,.05,.25,.5,.75,.95,1]))
if __name__=='__main__':main()
