# Sign-structure MDL study. Codes the sign bits of one tensor row by row with a
# logistic mix of "local formula" predictors; reports honest bits/sign incl. side info.
import os
MD=os.environ.get('LFM3_DIR','models/lfm3-1.7b')
import json,struct,sys,time,numpy as np
P=MD+'/model.safetensors'
name=sys.argv[1]; T=('T' in sys.argv[2:]); tag=sys.argv[-1]
f=open(P,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
t=h[name];a,b=t['data_offsets'];sh=t['shape'];R0=sh[0];C0=int(np.prod(sh[1:]))
x=np.memmap(P,dtype=np.uint16,mode='r',offset=8+n+a,shape=(R0,C0))
S=np.empty((R0,C0),np.uint8)
for i in range(0,R0,4096): S[i:i+4096]=x[i:i+4096]>>15
if T: S=np.ascontiguousarray(S.T)
R,C=S.shape
# row class: projection of +-1 sign row onto the global column-mean sign pattern (side info 4 b/row)
mu=S.mean(0,dtype=np.float64); v=(1-2*mu).astype(np.float32)
pr=np.concatenate([(1-2*S[i:i+4096].astype(np.float32))@v for i in range(0,R,4096)])
qs=np.quantile(pr,np.linspace(0,1,17)[1:-1]);cls=np.searchsorted(qs,pr)
Pk=np.packbits(S,axis=1)
W=128; L2=np.log(2)
st=lambda p:np.log(p/(1-p))
decays=[0.8,0.95,0.99,0.999,1.0]
D=len(decays); n1=np.zeros((D,C),np.float32); nn=np.zeros((D,C),np.float32)
c1=np.zeros((16,C),np.float32); cn=np.zeros((16,C),np.float32)
BLK=512; partner=np.zeros(C,np.int64); pq=np.zeros(C,np.float32)   # causal column partner from previous block
M=D+1+1+1+1   # decays, class-col, template, partner, bias
w=np.zeros((9,M),np.float32); w[:,D-2]=0.3; w[:,D]=0.3
lr=0.02
single=np.zeros(D+1); mix=0.0; side_row=0.0
tiles=np.zeros(((R+63)//64,(C+63)//64))
tmpl_hits=0
t0=time.time()
for i in range(R):
    s=S[i].astype(np.float32)
    if i%BLK==0 and i>=BLK:
        B=1-2*S[i-BLK:i].astype(np.float32); G=B.T@B/BLK; np.fill_diagonal(G,0)
        G=np.tril(G); j=np.abs(G).argmax(1); partner=j; pq=G[np.arange(C),j]; pq[0]=0
    X=np.empty((M,C),np.float32)
    p=(n1+.4)/(nn+.8); X[:D]=st(p)
    pc=(c1[cls[i]]+.4)/(cn[cls[i]]+.8); X[D]=st(pc)
    # row template: best previous row in window (side info: index+inversion+quality)
    bset=0
    if i>0:
        lo=max(0,i-W); hd=np.bitwise_count(Pk[lo:i]^Pk[i]).sum(1)
        k=int(np.argmin(np.minimum(hd,C-hd))); d=hd[k]; inv=d>C/2; agree=1-min(d,C-d)/C
        q=min(7,int((agree-0.5)*16)) if agree>0.5 else 0   # 8 quality buckets
        tb=S[lo+k].astype(np.float32); tb=1-tb if inv else tb
        X[D+1]=(2*tb-1)*st(min(0.999,0.5+q/16+1/32)) if q>0 else 0
        bset=q+1 if q>0 else 0
        side_row+=np.log2(min(i,W))+1+3
        if q>=4: tmpl_hits+=1
    else: X[D+1]=0
    bset=min(bset,8)
    # column partner bit in this row (partner<c already decoded)
    pb=S[i,partner].astype(np.float32); pb=np.where(pq<0,1-pb,pb)
    X[D+2]=(2*pb-1)*st(np.clip(0.5+np.abs(pq)/2,0.5,0.999))
    X[D+3]=1
    z=w[bset]@X; pm=1/(1+np.exp(-z)); pm=np.clip(pm,1e-4,1-1e-4)
    cost=-np.log2(np.where(s>0,pm,1-pm))
    mix+=cost.sum()
    tiles[i//64]+=np.add.reduceat(cost,np.arange(0,C,64))
    allp=np.vstack([p,pc[None]]); single+=(-np.log2(np.where(s>0,allp,1-allp))).sum(1)
    w[bset]+=lr*(X@(s-pm))/C
    n1=n1*np.array(decays,np.float32)[:,None]+s; nn=nn*np.array(decays,np.float32)[:,None]+1
    c1[cls[i]]+=s; cn[cls[i]]+=1
    if i%20000==0: print(i,round(time.time()-t0),'mix so far',round(mix/((i+1)*C),4),flush=True)
N=R*C; side=side_row+R*4
print(f'== {name} T={T} shape {R}x{C}')
for k,d in enumerate(decays): print(f'col adaptive decay {d}: {single[k]/N:.4f}')
print(f'class16 x col: {single[D]/N:.4f} (+4 b/row side = {(single[D]+4*R)/N:.4f})')
print(f'MIX: {mix/N:.4f}  +side {side/N:.4f} = {(mix+side)/N:.4f} bits/sign; template rows q>=4: {tmpl_hits}')
print('mix weights (bucket x [decays,cls,tmpl,partner,bias])\n',np.round(w,2))
cnt=np.outer(np.diff(np.r_[np.arange(0,R,64),R]),np.diff(np.r_[np.arange(0,C,64),C]))
os.makedirs('research/signs/out',exist_ok=True); bt=tiles/cnt; np.save(f'research/signs/out/tiles_{tag}.npy',bt)
print('tile bits/sign quantiles',np.round(np.quantile(bt,[0,.01,.05,.25,.5,.75,1]),3))
print('share of tiles <0.9 b:',(bt<0.9).mean().round(4),' <0.5 b:',(bt<0.5).mean().round(4))
