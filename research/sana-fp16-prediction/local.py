"""Does locality help? Natural row order. Candidate covariances for each row: all previous rows (global), same attention head,
last 16/64 rows, and the same split into column regions (relations between rows may differ per region). Best mix per row,
chosen by code length (4-bit index). Also: what the sign bit costs once the row is predicted."""
import sys,torch,math,ideal as I
torch.set_num_threads(3); D=torch.float64; v,e=I.L["fp16"]
def go(b,t,ctl):
    T=I.f.get_tensor(f"transformer_blocks.{b}.{t}.weight"); T=T.reshape(T.shape[0],-1)
    if ctl: G=torch.Generator().manual_seed(0); T=torch.stack([x[torch.randperm(x.numel(),generator=G)] for x in T])
    W=T.double(); N,n=W.shape; s=W.pow(2).mean(0).sqrt().clamp_min(1e-9); X=W/s; X=X/X.pow(2).mean(1,True).sqrt().clamp_min(1e-9)
    hd=32 if "attn1" in t else 72; E=torch.eye(n,dtype=D); step=max(37,N//30|1); rows=list(range(max(step//2,3),N,step)); j=torch.arange(n)
    mask={r:(j[:,None]//r==j[None]//r).double() for r in (64,288)}
    names=["global","head","near","region"]; res={k:[] for k in names+["all"]}; sg={k:[] for k in res}; base=[]; win={}
    for i in rows:
        A=X[:i].T@X[:i]/i; h0=i//hd*hd; cov=lambda a:(X[a:i].T@X[a:i]/(i-a)) if a<i else None
        H,R16,R64=cov(h0) if "to_out" not in t and "ff" not in t else None,cov(max(0,i-16)),cov(max(0,i-64)); y=X[i]; c=[]
        c+=[("global",a*A) for a in (.97,.9,.75,.5,.2)]
        if H is not None: c+=[("head",a*A+h*H) for a,h in ((.7,.2),(.5,.25),(.3,.5),(.1,.3))]
        c+=[("near",a*A+h*R) for R in (R16,R64) for a,h in ((.7,.2),(.4,.3),(.1,.4))]
        c+=[("region",a*A+m*(A*M)) for M in mask.values() for a,m in ((.6,.3),(.3,.4),(0,.9),(0,.4))]
        got={}
        for k,C in c:
            d0=1-C.diagonal().mean().clamp(max=.98); L=torch.linalg.cholesky(C+d0.clamp_min(.02)*E); z=torch.linalg.solve_triangular(L,y[:,None],upper=False)[:,0]; d=L.diagonal(); q=z.pow(2).mean().sqrt(); l=(d.log2().sum()+n*q.log2()).item()
            for kk in {k,"all"}:
                if kk not in got or l<got[kk][0]: got[kk]=(l,y-d*z,d*q,k)
        for k in list(names)[1:]:                           # each family may fall back to global
            if k not in got or got["global"][0]<got[k][0]: got[k]=got["global"]
        win[got["all"][3]]=win.get(got["all"][3],0)+1
        for k in res: res[k].append(got[k][1:3]); mu,sd=got[k][1:3]; sg[k].append(-torch.special.log_ndtr(mu/sd*torch.sign(y)).mean()/math.log(2))
    r=torch.tensor(rows); sc=W[r].div(s).pow(2).mean(1,True).sqrt()*s; Wr=W[r]; ix=torch.searchsorted(v,Wr.contiguous()); lo,hi=e[ix],e[ix+1]
    def ln(mu,sd):
        P=[]
        for m in I.MUL:
            a,b_=(lo-mu)/(sd*m),(hi-mu)/(sd*m); fl=a>0; a,b_=torch.where(fl,-b_,a),torch.where(fl,-a,b_); P.append((torch.special.ndtr(b_)-torch.special.ndtr(a)).clamp_min(0))
        P=torch.stack(P); w=torch.full((5,),.2,dtype=D)
        for _ in range(15): t_=P*w[:,None,None]; w=(t_/t_.sum(0).clamp_min(1e-300)).mean((1,2))
        return (-((P*w[:,None,None]).sum(0)+2**-40).log2()).mean()+12/n
    z=ln(torch.zeros_like(Wr),sc.expand_as(Wr)); o=[f"{k} {z-ln(torch.stack([a for a,_ in res[k]])*sc,torch.stack([q for _,q in res[k]])*sc):.3f}" for k in res]
    print(f"{b}.{t}{'!' if ctl else ''} {tuple(W.shape)} cost {z:.3f} | gain: "+" ".join(o)+f" | sign bit costs {torch.stack(sg['all']).mean():.3f} | best model {win}",flush=True)
for a in sys.argv[1:]: b,t=a.rstrip('!').split('.',1); go(int(b),t,a.endswith('!'))
