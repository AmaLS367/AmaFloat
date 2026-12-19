import os
MD=os.environ.get('LFM3_DIR','models/lfm3-1.7b')
import json,struct,numpy as np
from scipy.special import gammaln
p=MD+'/model.safetensors'
f=open(p,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
t=h['model.embed_tokens.weight'];a,b=t['data_offsets'];R,C=t['shape']
x=np.memmap(p,dtype=np.uint16,mode='r',offset=8+n+a,shape=(R,C))
F=lambda r:(x[r].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
tok=json.load(open(MD+'/tokenizer.json'))
id2={v:k for k,v in tok['model']['vocab'].items()}
for e in tok.get('added_tokens',[]): id2[e['id']]=e['content']
ids=[133,134]+list(range(184,200))
v=F(190)
for r in ids:
    y=F(r);s=(y@v)/(v@v);res=y-s*v
    print(r,repr(id2.get(r))[:22],'sign==v',((y>0)==(v>0)).mean().round(3),'scale',round(s,4),'rel.resid',round(np.linalg.norm(res)/np.linalg.norm(y),4),'exact-equal-v',int((x[r]==x[190]).sum()))
print('v stats: |v| mean',np.abs(v).mean(),'unique bf16 vals',len(np.unique(x[190])))
print('v first 16 hex',[hex(z) for z in x[190][:16]])
print('row 191 first16',[hex(z) for z in x[191][:16]])
for r in [104,120,240,255,300,1000,50000]: print('tok',r,repr(id2.get(r))[:30])
# sign cost with local id-block contexts only
L2=np.log(2);N=R*C
def kt(c,K):
    c=c.astype(np.float64);nn=c.sum(1);return ((gammaln(nn+K*.5)-gammaln(K*.5)).sum()-(gammaln(c+.5)-gammaln(.5)).sum())/L2
for B in [64,512,4096]:
    nc=(R//B+1)*C;cs=np.zeros(nc*2,np.int64)
    for i in range(0,R,2048):
        j=min(R,i+2048);cx=(np.arange(i,j)//B)[:,None]*C+np.arange(C)[None,:]
        cs+=np.bincount((cx*2+(x[i:j]>>15)).ravel(),minlength=nc*2)
    print('sign | col*idblk',B,round(kt(cs.reshape(nc,2),2)/N,4),flush=True)
