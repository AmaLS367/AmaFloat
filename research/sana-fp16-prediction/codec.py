"""Real lossless file for one matrix: prediction from 96 pivot rows + rANS-style range coder, decoded back and compared.
Usage: codec.py <tensor> <fp16|bf16> <pred|nopred>"""
import sys,os,torch,math,ctypes,subprocess,struct,numpy as np
import ideal as I
H=os.path.dirname(os.path.abspath(__file__)); so=H+"/rc.so"
subprocess.run(["gcc","-O2","-shared","-fPIC","-o",so,H+"/rc.c","-lm"],check=True); C=ctypes.CDLL(so); C.enc.restype=ctypes.c_long
name,kind,mode=sys.argv[1:4]; dt=torch.float16 if kind=="fp16" else torch.bfloat16
T=I.f.get_tensor("transformer_blocks."+name+".weight").to(dt); W=T.double(); n,m=W.shape; v,e=I.L[kind]; e=e.clone(); e[0],e[-1]=-1e300,1e300
assert not bool(((T==0)&torch.signbit(T)).any()),"negative zero: needs an escape"
p=lambda x:x.ctypes.data_as(ctypes.c_void_p)
K=8
if mode=="pred":
    P=I.pivots(W,96); nonP=torch.tensor([i for i in range(n) if i not in set(P.tolist())]); s=W.pow(2).mean(0,True).sqrt(); X=W/s; G=X@X.T; d=G.diagonal()
    sel=np.zeros((n,K),np.uint8); q=np.zeros((n,K),np.int8); sh=np.zeros(n,np.int8); cnt=np.zeros(n,np.uint8)
    for i in nonP.tolist():
        g=G[i,P]; S=[]; res=g.clone(); best=(0,None)
        for _ in range(K):
            a=res.abs()/d[P].sqrt(); a[S]=-1; S.append(int(a.argmax())); J=P[S]; co=torch.linalg.solve(G[J][:,J]+torch.eye(len(S)).double()*1e-6*d[i],G[i,J]); res=g-co@G[J][:,P]
            gain=-.5*math.log2(max(1-(co@G[i,J]/d[i]).item(),1e-6))*m-len(S)*15
            if gain>best[0]: best=(gain,(list(S),co))
        if best[1]:
            S,co=best[1]; k=len(S); x=math.ceil(math.log2(co.abs().max().item()+1e-12))-7; z=(co/2.**x).round().clamp(-128,127); cnt[i]=k; sel[i,:k]=S; q[i,:k]=z.numpy(); sh[i]=x
    P=P.numpy().astype(np.uint16)
else: P=np.zeros(0,np.uint16); cnt=np.zeros(n,np.uint8); sel=np.zeros((n,K),np.uint8); q=np.zeros((n,K),np.int8); sh=np.zeros(n,np.int8)
def means(rows):  # from decoded pivot rows only, so the decoder repeats it exactly
    mu=np.zeros((n,m))
    for i in range(n):
        for j in range(cnt[i]): mu[i]+=float(q[i,j])*2.**int(sh[i])*rows[P[sel[i,j]]]
    return mu
Wn=W.numpy(); mu=means(Wn); R=torch.from_numpy(Wn-mu); r=R.pow(2).mean(1).sqrt().clamp_min(1e-9); c=(R/r[:,None]).pow(2).mean(0).sqrt().clamp_min(1e-9)
rq=(r.log2()*8).round().to(torch.int16).numpy(); cq=(c.log2()*8).round().clamp(-127,127).to(torch.int8).numpy()
sc=lambda: 2.**(rq/8.)[:,None]*2.**(cq/8.)[None]
sg=sc(); idx=torch.searchsorted(v,W.contiguous()).numpy().astype(np.int32)
w=np.array([40,60,70,60,26],np.uint8)   # mixture weights /256, refined below by trying the ideal fit
sm=torch.from_numpy(sg); Q=[]
for mm in I.MUL:
    a=(e[torch.from_numpy(idx).long()]-torch.from_numpy(mu))/(sm*mm); b=(e[torch.from_numpy(idx).long()+1]-torch.from_numpy(mu))/(sm*mm); fl=a>0; a,b=torch.where(fl,-b,a),torch.where(fl,-a,b); Q.append(torch.special.ndtr(b)-torch.special.ndtr(a))
Q=torch.stack(Q); ww=torch.full((5,),.2).double()
for _ in range(20): t=Q*ww[:,None,None]; ww=(t/t.sum(0).clamp_min(1e-300)).mean((1,2))
w=np.maximum((ww*256).round().numpy(),1).astype(np.uint8); mul=I.MUL.numpy(); E=e.numpy(); buf=np.zeros(n*m*4,np.uint8)
order=np.concatenate([P.astype(np.int32),np.array([i for i in range(n) if i not in set(P.tolist())],np.int32)])
L=C.enc(p(idx[order].copy()),p(mu[order].copy()),p(sg[order].copy()),ctypes.c_long(n*m),p(E),len(v),p(w),p(mul),p(buf))
side=b"".join([struct.pack("<HHBB",n,m,len(P),0),P.tobytes(),cnt.tobytes(),*(sel[i,:cnt[i]].tobytes()+q[i,:cnt[i]].tobytes() for i in range(n)),sh.tobytes(),rq.tobytes(),cq.tobytes(),w.tobytes()])
# decode: pivots first (mean 0), then the rest from them
D=np.zeros((n,m)); st=(ctypes.c_uint64*4)(); C.dinit(st,p(buf)); out=np.zeros((n,m),np.int32); vv=v.numpy(); np_=len(P)
if np_:
    o=np.zeros((np_,m),np.int32); C.dec(st,p(buf),p(o),p(np.zeros((np_,m))),p(sg[order[:np_]].copy()),ctypes.c_long(np_*m),p(E),len(v),p(w),p(mul)); D[order[:np_]]=vv[o]; out[order[:np_]]=o
mu2=means(D); o=np.zeros((n-np_,m),np.int32); C.dec(st,p(buf),p(o),p(mu2[order[np_:]].copy()),p(sg[order[np_:]].copy()),ctypes.c_long((n-np_)*m),p(E),len(v),p(w),p(mul)); D[order[np_:]]=vv[o]
ok=torch.equal(torch.from_numpy(D).to(dt).view(torch.int16),T.view(torch.int16))
tot=L+len(side); print(f"{name} {kind} {mode}: {tot} B = {tot*8/(n*m):.3f} b/w (side {len(side)} B), bit-exact after decode: {ok}")
