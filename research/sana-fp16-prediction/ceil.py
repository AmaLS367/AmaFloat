"""Near-ceiling of linear structure. Each row ~ N(0, a*Cov(previous rows) + b*Cov(rows of other matrices) + s*I); every weight is
predicted from all previous rows AND the already decoded weights of its own row (Cholesky). No stored coefficients: only an 8-bit
row scale and a 4-bit model index. Sampled rows, exact FP16 code length."""
import sys,torch,math,ideal as I
torch.set_num_threads(3); D=torch.float64; 
def g(b,t):
    tr=t.endswith("~"); x=I.f.get_tensor(f"transformer_blocks.{b}.{t.rstrip('~')}.weight"); x=x.reshape(x.shape[0],-1); x=x.T.contiguous() if tr else x
    assert x.shape[1]==1152,(t,x.shape); return x[torch.randperm(len(x),generator=torch.Generator().manual_seed(2))[:1152]].contiguous()
def go(b,t,ctl=False,kind="fp16",step=36):
    T=g(b,t); T=T.to(torch.bfloat16) if kind=="bf16" else T
    if ctl: G=torch.Generator().manual_seed(0); T=torch.stack([x[torch.randperm(len(x),generator=G)] for x in T])
    W=T.double(); W=W[torch.randperm(1152,generator=torch.Generator().manual_seed(1))]; s=W.pow(2).mean(0).sqrt().clamp_min(1e-9); X=W/s; X=X/X.pow(2).mean(1,True).sqrt().clamp_min(1e-9)
    O=[]
    if not ctl:
        for c in (b-1,b+1,b-2,b+2):
            if 0<=c<28: Y=g(c,t).double(); Y=Y/s; O.append(Y/Y.pow(2).mean(1,True).sqrt().clamp_min(1e-9))
        O=torch.cat(O)[:2304]; CO=O.T@O/len(O)
    n=1152; E=torch.eye(n,dtype=D); rows=list(range(step//2,n,step)); MU={k:[] for k in("own","all")}; SD={k:[] for k in MU}; ev={k:[] for k in MU}
    for i in rows:
        A=X[:i].T@X[:i]/i; y=X[i]
        for k in MU:
            best=None
            for a,bb,e in ([(.97,0,.03),(.9,0,.1),(.75,0,.25),(.5,0,.5),(.2,0,.8)] if k=="own" else ([] if ctl else [(.8,.15,.05),(.6,.3,.1),(.5,.25,.25),(.25,.25,.5),(0,.8,.2)])):
                C=a*A+(bb*CO if bb else 0)+e*E; L=torch.linalg.cholesky(C); z=torch.linalg.solve_triangular(L,y[:,None],upper=False)[:,0]; d=L.diagonal(); q=z.pow(2).mean().sqrt()
                l=(d.log2().sum()+n*q.log2()).item()
                if best is None or l<best[0]: best=(l,y-d*z,d*q,)
            if best: MU[k].append(best[1]); SD[k].append(best[2]); ev[k].append((y-best[1]).pow(2).sum()/y.pow(2).sum())
    r=torch.tensor(rows); sc=(W[r].div(s).pow(2).mean(1,True).sqrt())*s; v,e=I.L[kind]; Wr=W[r]; idx=torch.searchsorted(v,Wr.contiguous()); lo,hi=e[idx],e[idx+1]
    def ln(mu,sd):
        P=[]
        for m in I.MUL:
            a,b_=(lo-mu)/(sd*m),(hi-mu)/(sd*m); fl=a>0; a,b_=torch.where(fl,-b_,a),torch.where(fl,-a,b_); P.append((torch.special.ndtr(b_)-torch.special.ndtr(a)).clamp_min(0))
        P=torch.stack(P); w=torch.full((5,),.2,dtype=D)
        for _ in range(15): t_=P*w[:,None,None]; w=(t_/t_.sum(0).clamp_min(1e-300)).mean((1,2))
        return -((P*w[:,None,None]).sum(0)+2**-40).log2().mean(1)+(8+4)/n+8/n
    z=ln(torch.zeros_like(Wr),sc.expand_as(Wr)); out=f"{kind} {b}.{t}{'!' if ctl else ''} no prediction {z.mean():.3f}"
    for k in MU:
        if MU[k]:
            x=ln(torch.stack(MU[k])*sc,torch.stack(SD[k])*sc); h=len(rows)//2; out+=f" | {k} {x.mean():.3f} (gain {(z-x).mean():.3f}; 2nd half of rows {(z-x)[h:].mean():.3f}; best row {(z-x).max():.2f}; unexplained energy {torch.stack(ev[k]).mean():.2f})"
    print(out,flush=True)
for a in sys.argv[1:]: b,t=a.rstrip('!').split('.',1); go(int(b),t,a.endswith('!'))
