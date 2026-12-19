# Cross-tensor sign formulas: target sign predicted by aligned predictor signs (per-row
# polarity+strength as side info) and magnitude buckets. Honest adaptive KT cost.
import os
MD=os.environ.get('LFM3_DIR','models/lfm3-1.7b')
import json,struct,numpy as np
from scipy.special import gammaln
P=MD+'/model.safetensors'
f=open(P,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
cfg=json.load(open(MD+'/config.json'))
def X(k):
    t=h[k];a,b=t['data_offsets'];return np.asarray(np.memmap(P,dtype=np.uint16,mode='r',offset=8+n+a,shape=tuple(t['shape'])))
def kt(c):
    c=c.astype(np.float64);nn=c.sum(1);return ((gammaln(nn+1)-gammaln(1)).sum()-(gammaln(c+.5)-gammaln(.5)).sum())/np.log(2)
def ebk(x,k):
    e=((x>>7)&0xff).astype(np.int32); m=int(np.median(e)); return np.clip(e-m+k//2,0,k-1)
def cost(T,preds):
    s=(T>>15).astype(np.int64); R,C=T.shape; ctx=ebk(T,8).astype(np.int64); side=0
    for Pr in preds:
        ps=(Pr>>15).astype(np.int64)
        a=((s==ps).mean(1)); flip=(a<0.5); st=np.minimum(7,(np.abs(a-.5)*32).astype(np.int64))
        al=ps^flip[:,None]
        ctx=ctx*16+st[:,None]*2+al
        ctx=ctx*4+ebk(Pr,4)
        side+=R*4
    _,inv=np.unique(ctx.ravel(),return_inverse=True)
    cnt=np.bincount(inv*2+s.ravel(),minlength=2*(inv.max()+1)).reshape(-1,2)
    return kt(cnt),side,s.size
tot={}
for L,lt in enumerate(cfg['layer_types']):
    pf=f'model.layers.{L}.'
    jobs=[('ffn w2|w3',X(pf+'feed_forward.w2.weight').T,[X(pf+'feed_forward.w3.weight')]),
          ('ffn w2|w3,w1',X(pf+'feed_forward.w2.weight').T,[X(pf+'feed_forward.w3.weight'),X(pf+'feed_forward.w1.weight')]),
          ('ffn w1|w3',X(pf+'feed_forward.w1.weight'),[X(pf+'feed_forward.w3.weight')])]
    if lt=='conv':
        ip=X(pf+'conv.in_proj.weight'); op=X(pf+'conv.out_proj.weight').T
        jobs+=[('conv out|in_x',op,[ip[4096:]]),('conv out|in_x,in_B',op,[ip[4096:],ip[:2048]]),('conv in_C|in_B',ip[2048:4096],[ip[:2048]])]
    else:
        v=X(pf+'self_attn.v_proj.weight'); o=X(pf+'self_attn.o_proj.weight').T; q=X(pf+'self_attn.q_proj.weight')
        vr=v.reshape(4,128,-1)[np.repeat(np.arange(4),4)].reshape(2048,-1)
        jobs+=[('attn o|v',o,[vr]),('attn o|v,q',o,[vr,q])]
    out=[]
    for nm,T,pr in jobs:
        b,sd,N=cost(T,pr); r=(b+sd)/N
        d=tot.setdefault(nm,[0,0]); d[0]+=b+sd; d[1]+=N
        out.append(f'{nm} {r:.4f}')
    print(L,lt,' | '.join(out),flush=True)
print('== totals')
for nm,(b,N) in tot.items(): print(f'{nm:20s} {b/N:.4f} b/sign over {N/1e6:.1f}M signs -> saves {(N-b)/8/1e6:.2f} MB')
