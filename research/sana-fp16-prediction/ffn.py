"""ff.conv_inverted: what each kind of structure adds. global = all previous rows; +neuron = the row's gate partner and its conv_point column;
+blocks = rows of neighbouring blocks; +expmap = variance predicted from the exponent pattern of earlier rows."""
import sys,torch,math,ideal as I
torch.set_num_threads(3); D=torch.float64; v,e=I.L["fp16"]; get=lambda b,t:(lambda x:x.reshape(x.shape[0],-1))(I.f.get_tensor(f"transformer_blocks.{b}.ff.{t}.weight")).double()
def go(b):
    W=get(b,"conv_inverted"); Pt=get(b,"conv_point").T; N,n=W.shape; H=N//2; E=torch.eye(n,dtype=D)
    s=W.pow(2).mean(0).sqrt().clamp_min(1e-9); nz=lambda x:x/x.pow(2).mean(-1,True).sqrt().clamp_min(1e-9); X=nz(W/s); PP=nz(Pt/Pt.pow(2).mean(0).sqrt().clamp_min(1e-9)); P2=nz(Pt/s)
    O=torch.cat([nz(get(c,"conv_inverted")/s)[::2] for c in (b-1,b+1) if 0<=c<28]); CO=O.T@O/len(O); del O
    LA=torch.log(X.abs().clamp_min(1e-3)); rowsL=LA-LA.mean(1,True); step=N//32|1; rows=list(range(step//2,N,step)); fam=("global","+neuron","+blocks","all"); M={k:[] for k in fam}; VL=[]; cs=[]
    for i in rows:
        A=X[:i].T@X[:i]/i; y=X[i]; h=i%H; part=[PP[h],P2[h]]+([X[i-H]] if i>=H else []); got={}
        cs.append([abs((y@p/n).item()) for p in part[:2]]+[abs((y@X[(i+H)%N]/n).item())]); K=torch.stack(part)
        c=[(k,a*A) for a in (.97,.85,.6,.3) for k in fam]+[(k,a*A+g*(K.T@K)) for a in (.8,.4) for g in (.003,.03) for k in ("+neuron","all")]+[(k,a*A+q*CO) for a,q in ((.6,.25),(.35,.35),(.1,.6),(.15,.2)) for k in ("+blocks","all")]+[("all",a*A+q*CO+.01*(K.T@K)) for a,q in ((.35,.35),(.15,.2))]
        memo={}
        for k,C in c:
            key=round(C[0,1].item(),15),round(C[5,9].item(),15)
            if key not in memo:
                d0=(1-C.diagonal().mean()).clamp_min(.02); L=torch.linalg.cholesky(C+d0*E); z=torch.linalg.solve_triangular(L,y[:,None],upper=False)[:,0]; d=L.diagonal(); q=z.pow(2).mean().sqrt(); memo[key]=((d.log2().sum()+n*q.log2()).item(),y-d*z,d*q)
            if k not in got or memo[key][0]<got[k][0]: got[k]=memo[key]
        for k in fam: M[k].append(got[k][1:])
        B=rowsL[:i]; B=B-B.mean(0); CL=B.T@B/i; m0=rowsL[:i].mean(0); t=rowsL[i]-m0; u=CL.diagonal().mean(); L=torch.linalg.cholesky(.7*CL+.3*u*E); z=torch.linalg.solve_triangular(L,t[:,None],upper=False)[:,0]; VL.append(m0+t-L.diagonal()*z)
    r=torch.tensor(rows); sc=W[r].div(s).pow(2).mean(1,True).sqrt()*s; Wr=W[r]; ix=torch.searchsorted(v,Wr.contiguous()); lo,hi=e[ix],e[ix+1]
    def ln(mu,sd):
        P=[]
        for m in I.MUL:
            a,b_=(lo-mu)/(sd*m),(hi-mu)/(sd*m); fl=a>0; a,b_=torch.where(fl,-b_,a),torch.where(fl,-a,b_); P.append((torch.special.ndtr(b_)-torch.special.ndtr(a)).clamp_min(0))
        P=torch.stack(P); w=torch.full((5,),.2,dtype=D)
        for _ in range(12): t_=P*w[:,None,None]; w=(t_/t_.sum(0).clamp_min(1e-300)).mean((1,2))
        return (-((P*w[:,None,None]).sum(0)+2**-40).log2()).mean().item()+14/n
    o0=I.order0(I.f.get_tensor(f"transformer_blocks.{b}.ff.conv_inverted.weight"),"fp16"); Z=torch.zeros_like(Wr); z=ln(Z,sc.expand_as(Wr)); out={k:z-ln(torch.stack([a for a,_ in M[k]])*sc,torch.stack([q for _,q in M[k]])*sc) for k in fam}
    V=torch.stack(VL); V=V-V.mean(1,True); mu=torch.stack([a for a,_ in M["all"]])*sc; sd=torch.stack([q for _,q in M["all"]])*sc; ex=z-min(ln(mu,sd*(b_*V).exp()) for b_ in (0,.15,.3,.6,1.))
    print(f"block {b:2}: static exponent table {o0:.3f} | row x column scale {z:.3f} | gain on top: "+" ".join(f"{k} {x:.3f}" for k,x in out.items())+f" +expmap {ex:.3f} | |cos| to own conv_point column {sum(c[0] for c in cs)/len(cs):.3f}, to gate {sum(c[2] for c in cs)/len(cs):.3f} (noise 0.024)",flush=True)
for a in sys.argv[1:]: go(int(a))
