"""Which rows/columns can be aligned by a reversible power of two?
This pass counts symbol costs, metadata and support, but NOT warp padding."""
from model import *
from phases import lengths
import csv

def text_groups(m):
    for i in range(24):
        p=f'model.language_model.layers.{i}.'
        for names in (['linear_attn.in_proj_qkv','linear_attn.in_proj_z','linear_attn.in_proj_b','linear_attn.in_proj_a'] if i%4!=3 else ['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'],['linear_attn.out_proj' if i%4!=3 else 'self_attn.o_proj'],['mlp.gate_proj','mlp.up_proj'],['mlp.down_proj']):
            keys=[p+t+'.weight' for t in names]
            yield str(i)+':'+names[0].split('.')[-1],keys,np.concatenate([m[k] for k in keys])

def cost(x):
    a=np.bincount((x>>8).ravel(),minlength=256)
    return int(a@lengths(a,8)),int(a@lengths(a,12)),int(np.sum(a>0))

def biases(x):
    u=(x&32767).astype('f4')
    # Log magnitude is nearly affine in the BF16 integer. Avoid isolated zeros.
    np.clip(u,0x3500,0x4000,out=u)
    mu=u.mean(dtype='f8')
    r=u.mean(1,keepdims=True,dtype='f8')-mu
    c=u.mean(0,keepdims=True,dtype='f8')-mu
    return r,c,mu

def methods(x,extra):
    r,c,mu=biases(x)
    yield 'raw',x,0
    yield 'global',x-np.uint16(128),0
    for step in ([128,16] if extra else [128]):
        if step==128:initials=[0,64]
        else:initials=[0,64,128,192]
        for z in initials:
            for name,v in [('c',c),('r',r)]:
                q=np.rint((v+z)/step)*step
                if step==128:
                    # Centring modulo 256: subtracting 256 everywhere merely rotates the alphabet.
                    q=np.clip(q,-512,512)
                if np.ptp(q)==0:continue
                yield f'{name}{step}:{z}',x-q.astype('i4').astype('u2'),v.size*2
            rr=(np.rint((r+z)/step)*step).astype('i4').astype('u2')
            cc=(np.rint(c/step)*step).astype('i4').astype('u2')
            yield f'both{step}:{z}',x-rr-cc,(r.size+c.size)*2

def main():
    m=Model();tot={}
    with open('logs/channel-screen.csv','w') as f:
        w=csv.writer(f);w.writerow(['key','method','numel','l8','l12','support','metadata','gain8','gain12'])
        for k,keys,x in text_groups(m):
            init=cost(x)
            best={}
            for name,y,extra in methods(x,True):
                a,b,n=cost(y)
                w.writerow([k,name,x.size,a,b,n,extra,(init[0]-a)/8-extra,(init[1]-b)/8-extra])
                for mode,allowed in [('global',['global']),('column',['global','c128']),('row',['global','r128']),('dyadic',['global','c128','r128','both128']),('fine',['global','c128','r128','both128','c16','r16','both16']),('colfine',['global','c128','c16'])]:
                    if any(name.startswith(s) for s in allowed):
                        for col,v in [('8',(init[0]-a)/8-extra),('12',(init[1]-b)/8-extra)]:
                            key=mode+':'+col
                            best[key]=max(best.get(key,(0,'raw')),(v,name))
            for key,(v,n) in best.items():tot[key]=tot.get(key,0)+v
            print(k,'global/col/row/both/colfine/fine L8',*[best[t+':8'] for t in ['global','column','row','dyadic','colfine','fine']])
    print('total projected',tot)
if __name__=='__main__':main()
