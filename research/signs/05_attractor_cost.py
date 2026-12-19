import os
MD=os.environ.get('LFM3_DIR','models/lfm3-1.7b')
import json,struct,numpy as np
from scipy.special import gammaln
P=MD+'/model.safetensors'
f=open(P,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
t=h['model.embed_tokens.weight'];a,b=t['data_offsets'];R,C=t['shape']
x=np.memmap(P,dtype=np.uint16,mode='r',offset=8+n+a,shape=(R,C))
L2=np.log(2)
def kt(c,K):
    c=c.astype(np.float64);nn=c.sum(1);return ((gammaln(nn+K*.5)-gammaln(K*.5)).sum()-(gammaln(c+.5)-gammaln(.5)).sum())/L2
S=(np.asarray(x[100000:])>>15); ref=np.asarray(x[127999])
ag=(S==(ref>>15)).mean(1); rows=100000+np.where(ag>0.98)[0]
A=np.asarray(x[rows]).astype(np.int32)
# attractor = per-column median (bit pattern); delta in ULP (same sign so int diff = ULP diff)
v=np.median(A,0).astype(np.int32); d=A-v
print('attractor rows',len(rows),'inside real vocab',(rows<125033).sum(),'raw MB',A.size*2/1e6)
print('|delta| ULP quantiles',np.quantile(np.abs(d),[.5,.9,.99,.999,1]))
dc=np.clip(d,-64,63)+64; esc=(np.abs(d)>63).sum()
cnt=np.stack([np.bincount(dc[:,c],minlength=128) for c in range(C)])
bits_col=kt(cnt,128); bits_g=kt(cnt.sum(0,keepdims=True),128)
side=C*16+len(rows)*17   # store v + row ids
for nm,bb in [('global',bits_g),('per-col',bits_col)]:
    tot=(bb+side+esc*32)/8
    print(f'{nm}: {bb/A.size:.3f} b/val -> {tot/1e6:.3f} MB (vs ~10.5 b/val baseline = {A.size*10.5/8/1e6:.2f} MB)')
