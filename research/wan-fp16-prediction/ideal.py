"""Exact code length (bits/weight) of FP16/BF16 matrices with and without prediction, all side info counted.
order0: static sign+exponent table, raw mantissa (what AmaFloat does today)
scale : zero-mean Gaussian mixture, scale = row x column (no prediction)
rows8 : mean = up to 8 earlier rows (OMP), any earlier row may be used (serial decode)
base  : same, but only from R rows stored without prediction (depth 1, parallel decode)
lowrank: mean = U V, factors quantised to b bits (parallel decode)"""
import sys,torch,math
from safetensors import safe_open
torch.set_num_threads(2); torch.set_grad_enabled(False); D=torch.float64
import os
f=safe_open(os.environ.get("MODEL","models/sana-600m-1024/transformer/diffusion_pytorch_model.fp16.safetensors"),"pt")
def lut(dt):   # finite values in order, and the cell edges around them
    u=torch.arange(65536,dtype=torch.int32).to(torch.int16) if False else torch.arange(-32768,32768,dtype=torch.int16)
    v=u.view(dt).double(); v=v[torch.isfinite(v)].unique()          # -0 and +0 merge: zeros are rare
    e=torch.cat([torch.tensor([-math.inf],dtype=D),(v[1:]+v[:-1])/2,torch.tensor([math.inf],dtype=D)]); return v,e
L={"fp16":lut(torch.float16),"bf16":lut(torch.bfloat16)}
MUL=torch.tensor([.35,.7,1.,1.5,2.6],dtype=D)
def bits(W,mu,kind,iters=2):
    """mixture code length; scales: row x column of the residual, 8 bits each"""
    v,e=L[kind]; R=W-mu; r=R.pow(2).mean(1,True).sqrt().clamp_min(1e-9); c=(R/r).pow(2).mean(0,True).sqrt().clamp_min(1e-9)
    q=lambda s:2**((s.log2()*16).round()/16); s=q(r)*q(c); i=torch.searchsorted(v,W.contiguous()); lo,hi=e[i],e[i+1]
    P=[]
    for m in MUL:
        a,b=(lo-mu)/(s*m),(hi-mu)/(s*m); flip=(a>0); a,b=torch.where(flip,-b,a),torch.where(flip,-a,b)
        P.append((torch.special.ndtr(b)-torch.special.ndtr(a)).clamp_min(0))
    P=torch.stack(P); w=torch.full((5,),.2,dtype=D)
    for _ in range(12): t=P*w[:,None,None]; w=(t/t.sum(0).clamp_min(1e-300)).mean((1,2))
    p=(P*w[:,None,None]).sum(0)*(1-2**-20)+2**-36
    side=8*(W.shape[0]+W.shape[1])+5*16
    return (-p.log2()).sum(1), side
def order0(T,kind):
    m=10 if kind=="fp16" else 7; h=(T.view(torch.int16).int()&0xffff)>>m; n=torch.bincount(h.flatten()).double(); p=n[n>0]/n.sum(); return m-(p*p.log2()).sum().item()
def omp(W,cand_of,k=8,cb=8):
    s=W.pow(2).mean(0,True).sqrt().clamp_min(1e-9); X=W/s; n=X.shape[0]; G=X@X.T; d=G.diagonal().clamp_min(1e-30); mu=torch.zeros_like(W); cost=torch.zeros(n,dtype=D); N=X.shape[1]
    for i in range(n):
        C=cand_of(i)
        if C is None or len(C)==0: continue
        g=G[i,C]; S=[]; res=g.clone(); best=(0.,None)
        for j in range(min(k,len(C))):
            a=res.abs()/d[C].sqrt(); a[S]=-1; S.append(int(a.argmax())); I=C[S]; A=G[I][:,I]+torch.eye(len(S),dtype=D)*1e-6*d[I]
            co=torch.linalg.solve(A,G[i,I]); res=g-co@G[I][:,C]; ve=1-(co@G[i,I]/d[i]).item(); gain=-.5*math.log2(max(ve,1e-6))*N-len(S)*(cb+math.log2(len(C)))
            if gain>best[0]: best=(gain,(list(S),co))
        if best[1]:
            S,co=best[1]; I=C[S]; t=(co*(d[I]/d[i]).sqrt()); st=2.**(math.ceil(math.log2(t.abs().max().item()+1e-12))-cb+1); t=(t/st).round()*st; co=t*(d[i]/d[I]).sqrt().float().double()
            mu[i]=(co@X[I])*s[0]; cost[i]=len(S)*(cb+math.log2(len(C)))+4+6
        else: cost[i]=4
    return mu,cost.sum().item()+16*(n+N)
def lowrank(W,r,b):
    s=W.pow(2).mean(0,True).sqrt().clamp_min(1e-9); t=(W/s).pow(2).mean(1,True).sqrt().clamp_min(1e-9); U,S,V=torch.linalg.svd(W/s/t,full_matrices=False); U=U[:,:r]*S[:r].sqrt(); V=V[:r]*S[:r].sqrt()[:,None]
    def q(x,dim): m=x.abs().amax(dim,True); st=m/(2**(b-1)-1); return (x/st).round()*st
    return q(U,0)@q(V,1)*s*t, b*r*sum(W.shape)+16*2*r+16*sum(W.shape)
def pivots(W,R):
    X=W/W.pow(2).mean(0,True).sqrt().clamp_min(1e-9); X=X/X.norm(dim=1,keepdim=True).clamp_min(1e-12); P=[]; 
    for _ in range(R):
        e=X.pow(2).sum(1); g=(X@X.T).pow(2).sum(1)/e.clamp_min(1e-9); g[e<1e-6]=-1; i=int(g.argmax()); P.append(i); u=X[i]/X[i].norm(); X=X-(X@u)[:,None]*u
    return torch.tensor(P)
def run(name,kind,ctl=False):
    T=f.get_tensor(name+".weight"); T=T.reshape(T.shape[0],-1); T=T[:1152].clone() if T.shape[0]>1152 else T; T=T if kind=="fp16" else T.to(torch.bfloat16)
    if ctl: g=torch.Generator().manual_seed(0); T=torch.stack([x[torch.randperm(len(x),generator=g)] for x in T])
    W=T.double(); n=W.numel(); out={"order0":order0(T,kind)}
    b,s=bits(W,torch.zeros_like(W),kind); zero=b; out["scale"]=(b.sum().item()+s)/n
    mu,c=omp(W,lambda i:torch.arange(i)); b,s=bits(W,mu,kind); out["rows8"]=(b.sum().item()+s+c)/n
    P=pivots(W,96); inP=set(P.tolist()); mu,c=omp(W,lambda i:None if i in inP else P); b,s=bits(W,mu,kind); out["base96"]=(b.sum().item()+s+c+96*11)/n
    best=min(((lambda m,c:((lambda b,s:(b.sum().item()+s+c)/n)(*bits(W,m,kind))))(*lowrank(W,r,q)),r,q) for r,q in ((4,8),(12,7),(24,7),(48,6))); out["lowrank"]=best[0]; out["r"]=best[1]
    return out
if __name__=="__main__":
    kind=sys.argv[1]
    for a in sys.argv[2:]:
        ctl=a.endswith("!"); o=run("transformer_blocks."+a.rstrip("!"),kind,ctl); print(kind,a," ".join(f"{k} {v:.3f}" if k!="r" else f"(r={v})" for k,v in o.items()),f"| gain of best over scale {o['scale']-min(o['rows8'],o['base96'],o['lowrank']):.3f}",flush=True)
