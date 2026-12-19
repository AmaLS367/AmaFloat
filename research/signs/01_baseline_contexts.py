import os
MD=os.environ.get('LFM3_DIR','models/lfm3-1.7b')
import json,struct,hashlib,collections,numpy as np
from scipy.special import gammaln
p=MD+'/model.safetensors'
f=open(p,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
t=h['model.embed_tokens.weight'];a,b=t['data_offsets'];R,C=t['shape']
x=np.memmap(p,dtype=np.uint16,mode='r',offset=8+n+a,shape=(R,C))
N=R*C;L2=np.log(2);CH=2048
def kt(c,K):
    c=c.astype(np.float64);nn=c.sum(1)
    return ((gammaln(nn+K*.5)-gammaln(K*.5)).sum()-(gammaln(c+.5)-gammaln(.5)).sum())/L2
print('rows',R,'cols',C,'MB',N*2/1e6,flush=True)
hs=collections.defaultdict(list)
for i in range(R): hs[hashlib.blake2b(x[i].tobytes(),digest_size=12).digest()].append(i)
g=sorted((v for v in hs.values() if len(v)>1),key=len,reverse=True)
d=sum(len(v)-1 for v in g);print('dup rows',d,'groups',len(g),'save MB',d*C*2/1e6)
for v in g[:5]: print('  size',len(v),'ids',v[:20],flush=True)
v=(x[190].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
al=np.empty(R)
for i in range(0,R,CH): al[i:i+CH]=((x[i:i+CH].astype(np.uint32)<<16).view(np.float32)@v)/(v@v)
q=np.quantile(al,np.linspace(0,1,17)[1:-1]);cls=np.searchsorted(q,al).astype(np.int32)
print('alpha q',np.round(np.quantile(al,[0,.01,.1,.5,.9,.99,1]),3),flush=True)
col=np.arange(C,dtype=np.int32)[None,:]
specs={'none':(lambda i,j:0*col,1),'col':(lambda i,j:col+0*cls[i:j,None],C),
 'cls16':(lambda i,j:cls[i:j,None]+0*col,16),'col*cls16':(lambda i,j:cls[i:j,None]*C+col,16*C)}
for name,(fn,nc) in specs.items():
    cs=np.zeros(nc*2,np.int64);ce=np.zeros(nc*256,np.int64)
    for i in range(0,R,CH):
        j=min(R,i+CH);xx=x[i:j];cx=fn(i,j).astype(np.int64)
        cs+=np.bincount((cx*2+(xx>>15)).ravel(),minlength=nc*2)
        ce+=np.bincount((cx*256+((xx>>7)&0xff)).ravel(),minlength=nc*256)
    print(f'{name:13s} sign {kt(cs.reshape(nc,2),2)/N:.4f}  exp8 {kt(ce.reshape(nc,256),256)/N:.4f}',flush=True)
cm=np.zeros(256*128,np.int64)
for i in range(0,R,CH):
    xx=x[i:i+CH];cm+=np.bincount((((xx>>7)&0xff).astype(np.int64)*128+(xx&0x7f)).ravel(),minlength=256*128)
print('mant7|exp',round(kt(cm.reshape(256,128),128)/N,4))
