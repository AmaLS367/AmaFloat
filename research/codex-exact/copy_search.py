"""Look for *entire* bit patterns predictable frequently enough to skip.
This is an optimistic screen. Use real payloads for any savings claim."""
from model import *
from phases import lengths
import math
from scipy.special import gammaln

def rne(x):
    bits=x.astype('f4').view('u4')
    return ((bits+32767+((bits>>16)&1))>>16).astype('u2')

def maskbits(n,k):
    return (gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1))/np.log(2.)
def huff(u,bits):
    h=np.bincount((u>>8).ravel(),minlength=256)
    return int(h@lengths(h,bits))+u.size*8
def screen(name,u,q,axis=None):
    y=u==q
    if axis is not None:
        k=y.sum(axis)
        n=u.shape[axis]
        bits=maskbits(n,k).sum()
    else:bits=maskbits(u.size,int(y.sum()))
    v=u[~y]
    cb=huff(u,12)
    cb8=huff(u,8)
    diff=(cb-huff(v,12)-bits)/8
    print(f'{name:37} n={u.size:10} hit={y.sum():8}  p={y.mean():.7f}  pos~{bits/8:10.1f} B  L12~{diff:10.1f} B  L8~{(cb8-huff(v,8)-bits)/8:10.1f} B')
    return diff
def main():
    m=Model()
    # Compare previous layer(s) without any learned payload.
    for prefix in ['input_layernorm','post_attention_layernorm','self_attn.k_norm','self_attn.q_norm','linear_attn.in_proj_b','linear_attn.in_proj_a']:
        x=np.array([m[k] for k in sorted([k for k in m.names if k.startswith('model.language_model.layers.') and k.endswith(prefix+'.weight')],key=lambda k:int(k.split('.')[3]))])
        screen(prefix+' prev',x[1:],x[:-1])
        screen(prefix+' midpoint',x[1:-1:2],rne((bf(x[:-2:2])+bf(x[2::2]))*.5))
    # Local predictor for the position field. Interleaved lifting, no cycles.
    v=m['model.visual.pos_embed.weight'].reshape(48,48,768)
    screen('pos horizontal neighbour',v[:,1:],v[:,:-1])
    screen('pos horizontal mean',v[:,1:47:2],rne((bf(v[:,0:46:2])+bf(v[:,2::2]))*.5))
    y=v[1:47,1:47][::2,::2]
    z=rne((bf(v[:46:2,1:47:2])+bf(v[2::2,1:47:2])+bf(v[1:47:2,:46:2])+bf(v[1:47:2,2::2]))*.25)
    screen('pos mean four',y,z)
    u=m['model.visual.patch_embed.proj.weight']
    screen('patch temporal',u[:,:,1],u[:,:,0])
    screen('patch temporal sign flip',u[:,:,1],u[:,:,0]^32768)
    v=m['model.visual.merger.linear_fc1.weight'].reshape(-1,4,768)
    screen('merger block 0',v[:,1:],v[:,:1])
    v=np.array([u.reshape(-1,4) for k,u in m if k.endswith('.linear_attn.conv1d.weight')])
    for i in range(3):
        screen(f'conv{i} vs last',v[:,:,i],v[:,:,3])
        screen(f'conv{i} vs last -',v[:,:,i],v[:,:,3]^32768)
    e=m[EMBED];a=e[124]; ar=np.load('work/metrics.npy')
    for i,j in zip([.00005,.0005,.002,.005,.01,.015],[.0005,.002,.005,.01,.015,.1]):
        u=e[(ar[:,5]>=i)&(ar[:,5]<j)]
        screen(f'embed A rms={i}..{j}',u,a)
        del u
    ix=np.flatnonzero(ar[:,5]>=.00005)
    # Predict *exact* code values by column. Fit modes only on held-out source rows.
    rng=np.random.default_rng(606280);rng.shuffle(ix)
    training=e[ix[:32768]]
    def col_mode(u):
        return np.array([np.bincount(z,minlength=65536).argmax() for z in u.T],dtype='u2')
    b=col_mode(training)
    y=bf(training)
    mean=y.mean(0)
    sigma=y.std(0)
    # Approximate peak of a BF16 cell probability under a Gaussian column.
    peak=rne(np.where(mean>=0,.5,-.5)*(abs(mean)+np.sqrt(mean*mean+4*sigma*sigma)))
    test=e[ix[32768:32768+32768]]
    for name,q in [('A',a),('pilot mode',b),('pilot peak',peak)]:
        screen('E '+name,test,q)
        pred=np.argsort(-np.mean(training==q,axis=0))
        for kk in [8,32,128,256,512]:
            jj=np.sort(pred[:kk])
            screen(f'E {name} best-{kk}',test[:,jj],q[jj])
    # Causal same-position model for visual biases and weights.
    for prefix in ['norm1.weight','norm1.bias','attn.proj.bias','attn.qkv.bias','mlp.linear_fc1.bias','mlp.linear_fc2.bias']:
        x=np.stack([m[f'model.visual.blocks.{t}.{prefix}'] for t in range(12)])
        screen('visual '+prefix,x[1:],x[:-1])
if __name__=='__main__':main()
