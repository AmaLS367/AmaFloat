import os
MD=os.environ.get('LFM3_DIR','models/lfm3-1.7b')
import json,struct,numpy as np
P=MD+'/model.safetensors'
f=open(P,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
def S(k):
    t=h[k];a,b=t['data_offsets'];return (np.memmap(P,dtype=np.uint16,mode='r',offset=8+n+a,shape=tuple(t['shape']))>>15).astype(np.float32)*-2+1
def H(p): p=np.clip(p,1e-9,1-1e-9); return -(p*np.log2(p)+(1-p)*np.log2(1-p))
for L in [0,6,12,18,23]:
    pre=f'model.layers.{L}.feed_forward.'
    w1,w2,w3=S(pre+'w1.weight'),S(pre+'w2.weight').T,S(pre+'w3.weight')   # all (7680,2048) per neuron
    out=[]
    for nm,A,B in [('w1~w2',w1,w2),('w3~w2',w3,w2),('w1~w3',w1,w3),('w1*w3~w2',w1*w3,w2)]:
        a=((A*B).mean(1)+1)/2          # per-neuron agreement rate
        cost=(H(a).mean())             # bits/sign if we know the rate per neuron (side ~ negligible)
        out.append(f'{nm}: |a-.5| mean {np.abs(a-.5).mean():.4f} max {np.abs(a-.5).max():.3f} -> {cost:.4f} b/sign')
    # elementwise across dims too: same hidden dim column-wise
    print(L,' | '.join(out),flush=True)
