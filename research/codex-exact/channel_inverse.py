"""Self-contained inverse of the channel translations, Qwen3.5-0.8B."""
import numpy as np
LAYERS='model.language_model.cx_layers'
def layouts():
    # Same row concatenation and order as the text megakernel.
    for i in range(24):
        p=f'model.language_model.layers.{i}.'
        if i%4!=3:
            yield [p+'linear_attn.'+k+'.weight' for k in ('in_proj_qkv','in_proj_z','in_proj_b','in_proj_a')]
            yield [p+'linear_attn.out_proj.weight']
        else:
            yield [p+'self_attn.'+k+'_proj.weight' for k in ('q','k','v')]
            yield [p+'self_attn.o_proj.weight']
        yield [p+'mlp.'+k+'_proj.weight' for k in ('gate','up')]
        yield [p+'mlp.down_proj.weight']

def vectors(aux,header):
    pos=0;result={}
    for names in layouts():
        n,k,flags,step=map(int,aux[pos:pos+4]);pos+=4
        assert sum(header[key]['shape'][0] for key in names)==n
        assert all(header[key]['shape'][1]==k for key in names)
        assert flags in [1,2,3] and step in [1,8]
        def read(count):
            nonlocal pos
            size=count if step==1 else count//2
            d=aux[pos:pos+size];pos+=size
            return d if step==1 else (d.view('i1').astype('<u2')<<3)
        r=read(n) if flags&1 else np.zeros(n,'<u2')
        c=read(k) if flags&2 else np.zeros(k,'<u2')
        base=0
        for key in names:
            end=base+header[key]['shape'][0]
            result[key]=(r[base:end],c)
            base=end
    assert pos==len(aux)
    return result

def undo(t,rc):
    r,c=rc
    return t+r[:,None]+c[None,:]
