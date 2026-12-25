"""Mantissa of ff.conv_inverted: is anything able to predict it? General compressors, and a neural net on the GPU that sees the
neighbourhood (16 rows above, 16 weights to the left, gate partner, neighbour blocks) plus the weight's own sign and exponent."""
import sys,lzma,torch,numpy as np,ideal as I,math,time
torch.set_grad_enabled(True); b=int(sys.argv[1]); G=lambda c:I.f.get_tensor(f"transformer_blocks.{c}.ff.conv_inverted.weight").reshape(5760,1152); T=G(b); U=T.view(torch.int16).int()&0xffff; m=U&1023; ex=(U>>10)&31
hi=(m>>2).to(torch.uint8).numpy()[:2048]; 
for nme,a in (("rows",hi),("columns",hi.T.copy())): x=lzma.compress(a.tobytes(),preset=6); print(f"block {b} mantissa top 8 bits, xz by {nme}: {len(x)/a.size*8:.3f} of 8 bits",flush=True)
dev="cuda"; torch.manual_seed(0); norm=lambda W:(W/W.pow(2).mean(0).sqrt()/ (W/W.pow(2).mean(0).sqrt()).pow(2).mean(1,True).sqrt())
def feats(W): return W
W=norm(T.float()).to(dev); Q=[norm(G(c).float()).to(dev) for c in (b-1,b+1) if 0<=c<28]; mm=m.to(dev); ee=ex.to(dev); sg=(U>>15).to(dev)
def batch(n,test):
    i=torch.randint(16,5760,(n,),device=dev); j=torch.randint(16,1152,(n,),device=dev); j=torch.where((j%8==0)!=test,(j//8*8+(0 if test else 1+0)),j); j=j.clamp(16,1151)
    k=torch.arange(1,17,device=dev); f=[W[i[:,None]-k,j[:,None]],W[i[:,None],j[:,None]-k],W[(i+2880)%5760,j][:,None]]+[q[i,j][:,None] for q in Q]
    fr=[(mm[i[:,None]-k,j[:,None]].float()/512-1),(mm[i[:,None],j[:,None]-k].float()/512-1),(mm[(i+2880)%5760,j].float()/512-1)[:,None]]
    e1=torch.nn.functional.one_hot(ee[i,j].long(),32).float(); return torch.cat(f+fr+[e1,sg[i,j][:,None].float()],1),mm[i,j].long(),ee[i,j].long()
def tg(x,y,sh):
    if sh>=0: return y>>sh,x
    t=x[:,-1].long(); x=x.clone(); x[:,-1]=0; return t,x
for name,sh,nc in (("SIGN (control)",-1,2),("top 3 bits",7,8),("bits 6..4",4,8),("low 3 bits",0,8)):
    if name=="top 3 bits" or True:
        x,_,_=batch(4,False); net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],512),torch.nn.GELU(),torch.nn.Linear(512,512),torch.nn.GELU(),torch.nn.Linear(512,nc)).to(dev); o=torch.optim.AdamW(net.parameters(),1e-3); t0=time.time(); st=0
        while time.time()-t0<11:
            x,y,_=batch(16384,False); y,x=tg(x,y,sh); l=torch.nn.functional.cross_entropy(net(x),y%nc); o.zero_grad(); l.backward(); o.step(); st+=1
        with torch.no_grad():
            r=[];h=torch.zeros(32,nc,device=dev,dtype=torch.float64)
            for _ in range(60): x,y,q=batch(32768,True); y,x=tg(x,y,sh); t=y%nc; r.append(torch.nn.functional.cross_entropy(net(x),t).item()/math.log(2)); h.index_put_((q,t),torch.ones(len(t),device=dev,dtype=torch.float64),accumulate=True)
        p=h/h.sum(1,True).clamp_min(1); base=-(h*p.clamp_min(1e-12).log2()).sum().item()/h.sum().item()
        print(f"block {b} {name}: exponent-only {base:.4f}, neural net {sum(r)/len(r):.4f} of {int(math.log2(nc))} bits ({st} steps, unseen columns)",flush=True)
