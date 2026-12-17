#!/usr/bin/env python3
"""Exact-structure codec for Qwen3.5-0.8B (research). Usage:
  codec.py enc {base|struct} OUT      encode the model
  codec.py dec IN OUT.safetensors     decode container, write file
Container = magic | len(meta) | meta (lzma JSON: header bytes, flags, coefs) | range-coder stream.
Same primitives drive encoder and decoder (symmetric process()), so every
byte counted in the container is all the decoder gets."""
import sys, json, lzma, struct, ctypes, hashlib, time, re, base64
import numpy as np
from st import P as SRC
L=ctypes.CDLL(__file__.rsplit('/',1)[0]+'/librc.so')
vp=ctypes.c_void_p; sz=ctypes.c_size_t; dp=ctypes.POINTER(ctypes.c_double)
for n,r,a in [('enc_new',vp,[]),('enc_finish',sz,[vp]),('enc_buf',vp,[vp]),('enc_free',None,[vp]),
              ('dec_new',vp,[vp,sz]),('dec_free',None,[vp]),('tree_new',vp,[ctypes.c_int]),('tree_free',None,[vp]),
              ('tree_enc',None,[vp,vp,vp,sz]),('tree_dec',None,[vp,vp,vp,sz]),('raw_enc',None,[vp,vp,sz]),('raw_dec',None,[vp,vp,sz]),
              ('param_enc',ctypes.c_double,[vp,vp,vp,vp,vp,ctypes.c_double,sz]),('param_dec',None,[vp,vp,vp,vp,vp,ctypes.c_double,sz])]:
    f=getattr(L,n); f.restype=r; f.argtypes=a
P_=lambda a: a.ctypes.data

def f32(u): return (np.asarray(u).astype(np.uint32)<<16).view(np.float32)
def qsig(s): return np.clip(np.round(8*np.log2(np.maximum(s,1e-30)))+200,0,255).astype(np.uint8)
def dqsig(q): return 2.0**((q.astype(np.float64)-200)/8)

class C:
    """enc: arrays in -> stream; dec: shapes in -> arrays out. Identical call sequence."""
    def __init__(s,mode,buf=None):
        s.mode=mode; s.trees={}; s.stats={}
        if mode=='enc': s.h=L.enc_new()
        else: s.buf=buf; s.h=L.dec_new(buf,len(buf))
    def tree(s,key,nbits=16):
        if key not in s.trees: s.trees[key]=L.tree_new(nbits)
        return s.trees[key]
    def sym(s,key,x,shape=None,nbits=16,tag='tree'):
        t=s.tree(key,nbits); dt=np.uint16
        if s.mode=='enc':
            a=np.ascontiguousarray(x,dtype=dt).ravel(); L.tree_enc(s.h,t,P_(a),a.size); return x
        a=np.empty(int(np.prod(shape)),dt); L.tree_dec(s.h,t,P_(a),a.size); return a.reshape(shape)
    def raw(s,bits,n=None):
        if s.mode=='enc':
            b=np.ascontiguousarray(bits,np.uint8); L.raw_enc(s.h,P_(b),b.size); return bits
        b=np.empty(n,np.uint8); L.raw_dec(s.h,P_(b),n); return b
    def param(s,x,mu,sg,s0,eps,shape=None):
        mu=np.ascontiguousarray(mu,np.float64).ravel(); sg=np.ascontiguousarray(np.broadcast_to(sg,mu.shape if shape is None else shape),np.float64).ravel()
        s0=np.ascontiguousarray(np.broadcast_to(s0,sg.shape),np.float64).ravel()
        if s.mode=='enc':
            a=np.ascontiguousarray(x,np.uint16).ravel(); L.param_enc(s.h,P_(a),P_(mu),P_(sg),P_(s0),eps,a.size); return x
        a=np.empty(mu.size,np.uint16); L.param_dec(s.h,P_(a),P_(mu),P_(sg),P_(s0),eps,a.size); return a.reshape(shape)
    def finish(s):
        n=L.enc_finish(s.h); return ctypes.string_at(L.enc_buf(s.h),n)

# ---------------- encoder-side helpers (decisions only; never needed by decoder) ----------------
from scipy.special import ndtr
def ulp_of(q): e=np.maximum(((q>>7)&0xff).astype(np.int64),1); return 2.0**(e-134)
def est_param(T,mu,sg,s0,eps):
    v=f32(T).astype(np.float64); u=ulp_of(T)
    m=((T&0x7f)==0)&(((T>>7)&0xff)>1); lo=np.where(m,u/2,u)
    a=np.where(v>=0,v-lo/2,v-u/2); b=np.where(v>=0,v+u/2,v+lo/2)
    p=(1-eps)*(ndtr((b-mu)/sg)-ndtr((a-mu)/sg))+eps*(ndtr(b/s0)-ndtr(a/s0))
    return -np.log2(np.maximum(p,1e-13))
def est_base(T,hist):
    return -np.log2(hist[T]/hist.sum())

# ---------------- structure rules ----------------
def lin(Ps,coef):  # deterministic linear predictor: fixed-order float64 accumulation
    acc=np.zeros(Ps[0].shape,np.float64)
    for c,p in zip(coef,Ps): acc=acc+np.float64(c)*f32(p).astype(np.float64)
    return acc

def code_blocks(c,meta,name,T,shape,views,preds,hist):
    """views: list of index tuples into T (2-D after reshape); preds[i]: list of earlier block ids."""
    enc=c.mode=='enc'; key=name; out=T if enc else np.zeros(shape,np.uint16)
    m=meta.setdefault(name,{}) if enc else meta[name]
    if enc: m['blk']=[]
    for i,(v,ps) in enumerate(zip(views,preds)):
        tgt=out[v] if True else None
        if enc:
            use=None
            if ps:
                y=f32(tgt).astype(np.float64).ravel(); X=np.stack([f32(out[views[p]]).astype(np.float64).ravel() for p in ps],1)
                coef,*_=np.linalg.lstsq(X,y,rcond=None); coef=coef.astype(np.float32).tolist()
                mu=lin([out[views[p]] for p in ps],coef)
                sg=dqsig(qsig(np.sqrt(((f32(tgt)-mu)**2).mean(1,keepdims=True))))
                s0=float(np.sqrt((f32(tgt).astype(np.float64)**2).mean()))
                best=None
                for eps in [0.005,0.02,0.08]:
                    b=est_param(tgt,mu,sg,s0,eps).sum()+8*tgt.shape[0]
                    if best is None or b<best[0]: best=(b,eps)
                base=est_base(tgt,hist).sum()
                if best[0]<base-64: use={'coef':coef,'eps':best[1],'s0':s0,'est_gain_bits':float(base-best[0])}
            m['blk'].append(use)
        use=m['blk'][i]
        if use is None:
            r=c.sym(key,tgt,shape=out[v].shape)
            if not enc: out[v]=r
        else:
            mu=lin([out[views[p]] for p in ps],use['coef'])
            q=c.sym(key+'#sig',qsig(np.sqrt(((f32(out[v])-mu)**2).mean(1))) if enc else None,shape=(mu.shape[0],),nbits=8)
            sg=dqsig(np.asarray(q))[:,None]
            r=c.param(out[v] if enc else None,mu,sg,use['s0'],use['eps'],shape=mu.shape)
            if not enc: out[v]=r
    return out

def rule_views(name,shape):
    """Returns (2-D shape, views, preds) for tensors with inter-block structure, else None."""
    if name.endswith('self_attn.q_proj.weight'):        # [8 heads x (q|gate) x 256, 1024]; GQA groups of 4
        sh=(4096,1024); V=[];Pd=[]
        for part in (0,1):
            for g in (0,1):
                base=len(V)
                for i in range(4):
                    h=g*4+i; r0=h*512+part*256; V.append((slice(r0,r0+256),slice(None))); Pd.append(list(range(base,base+i)))
        return sh,V,Pd
    if name.endswith('self_attn.o_proj.weight'):        # [1024, 8 heads x 256] column blocks
        V=[(slice(None),slice(h*256,(h+1)*256)) for h in range(8)]
        return (1024,2048),V,[list(range(g*4,g*4+i)) for g in (0,1) for i in range(4)]
    if re.match(r'model\.visual\.blocks\.\d+\.attn\.qkv\.weight',name):
        return (2304,768),[(slice(i*768,(i+1)*768),slice(None)) for i in range(3)],[[],[0],[0,1]]
    if name=='model.visual.merger.linear_fc1.weight':
        return (3072,3072),[(slice(None),slice(i*768,(i+1)*768)) for i in range(4)],[[],[0],[0,1],[0,1,2]]
    if name=='model.visual.patch_embed.proj.weight':    # [768,3,2,16,16] -> [768, 3*2*256]; t1 from t0
        V=[];Pd=[]
        for ch in range(3):
            for t in range(2):
                o=ch*512+t*256; V.append((slice(None),slice(o,o+256))); Pd.append([] if t==0 else [len(V)-2])
        return (768,1536),V,Pd
    return None

def code_pos(c,meta,name,T,hist):
    """2-D 48x48 grid of 768-vectors: coarse grid (even,even) predicted from coarse up/left,
    then (even,odd) from left/right mean, then (odd,*) from up/down mean."""
    enc=c.mode=='enc'; G=np.zeros((48,48,768),np.uint16) if not enc else T.reshape(48,48,768)
    m=meta.setdefault(name,{}) if enc else meta[name]
    F=lambda a:f32(a).astype(np.float64)
    def level(lv,cells,predfn):
        # cells: list of (y,x); predfn returns list of predictor arrays (uint16) per cell
        tgt=np.stack([G[y,x] for y,x in cells]) if enc else None
        Ps=[np.stack([predfn(y,x)[j] for y,x in cells]) for j in range(len(predfn(*cells[0])))]
        if enc:
            y=F(tgt).ravel(); X=np.stack([F(p).ravel() for p in Ps],1); coef,*_=np.linalg.lstsq(X,y,rcond=None)
            m[f'L{lv}']={'coef':np.asarray(coef,np.float32).tolist()}
            mu=lin(Ps,m[f'L{lv}']['coef']); m[f'L{lv}']['s0']=float(np.sqrt((F(tgt)**2).mean()))
        mu=lin(Ps,m[f'L{lv}']['coef'])
        q=c.sym(name+'#sig',qsig(np.sqrt(((F(tgt)-mu)**2).mean(0))) if enc else None,shape=(768,),nbits=8)
        sg=dqsig(np.asarray(q))[None,:]
        r=c.param(tgt,mu,sg,m[f'L{lv}']['s0'],0.02,shape=mu.shape)
        if not enc:
            for (y,x),row in zip(cells,r): G[y,x]=row
    # coarse grid (even,even): (0,0) by tree; row 0 from left, rows y>=2 from up; one sigma per dim
    r=c.sym(name,G[0,0] if enc else None,shape=(768,))
    if not enc: G[0,0]=r
    if enc:
        cg=F(G[0::2,0::2]); res=np.concatenate([(cg[0,1:]-cg[0,:-1]),(cg[1:]-cg[:-1]).reshape(-1,768)])
        m['C']={'s0':float(np.sqrt((cg**2).mean()))}
    q=c.sym(name+'#sig',qsig(np.sqrt((res**2).mean(0))) if enc else None,shape=(768,),nbits=8)
    sgc=dqsig(np.asarray(q))[None,:]
    def coarse(cells,src):
        tgt=np.stack([G[y,x] for y,x in cells]) if enc else None
        mu=F(np.stack([G[a,b] for a,b in src]))
        r=c.param(tgt,mu,sgc,m['C']['s0'],0.02,shape=mu.shape)
        if not enc:
            for (y,x),row in zip(cells,r): G[y,x]=row
    for x in range(2,48,2): coarse([(0,x)],[(0,x-2)])
    for y in range(2,48,2): coarse([(y,x) for x in range(0,48,2)],[(y-2,x) for x in range(0,48,2)])
    level(1,[(y,x) for y in range(0,48,2) for x in range(1,48,2)],lambda y,x:[G[y,x-1],G[y,x+1] if x+1<48 else G[y,x-1]])
    level(2,[(y,x) for y in range(1,48,2) for x in range(48)],lambda y,x:[G[y-1,x],G[y+1,x] if y+1<48 else G[y-1,x]])
    return G.reshape(2304,768)

def b64f(a): return base64.b64encode(np.asarray(a,np.float32).tobytes()).decode()
def f64b(s): return np.frombuffer(base64.b64decode(s),np.float32).astype(np.float64)

def code_embed(c,meta,name,T,hist,control=False):
    """Token embedding. Row modes: 0 = order-0 tree; 1 = attractor (mu = row 124, where untrained
    tokens collapse); 2 = shared mean model mu = M + q*step*v (M = mean row, v = 1st principal
    direction, q = 8-bit per-row coefficient), sigma_ij = sigma_row * tau_col."""
    enc=c.mode=='enc'; R,Cc=248320,1024; REF=124; CH=8192
    m=meta.setdefault(name,{}) if enc else meta[name]
    out=T if enc else np.zeros((R,Cc),np.uint16)
    r=c.sym(name,out[REF] if enc else None,shape=(Cc,))
    if not enc: out[REF]=r
    A=f32(out[REF]).astype(np.float64)
    if enc:
        rng=np.random.default_rng(0); fit=np.sort(rng.choice(R,30000,replace=False))
        Xf=f32(T[fit]).astype(np.float64); M=Xf.mean(0); _,_,Vt=np.linalg.svd(Xf-M,full_matrices=False); v=Vt[0]
        M=M.astype(np.float32).astype(np.float64); v=v.astype(np.float32).astype(np.float64)
        sd=float(np.float32(((Xf-M)@v).std()/4)); Rf=(Xf-M)-np.outer((Xf-M)@v,v); tau=np.sqrt((Rf**2).mean(0)); tau=(tau/np.sqrt((tau**2).mean())).astype(np.float32).astype(np.float64)
        s0=float(np.float32(np.sqrt((Xf**2).mean())))
        m.update({'M':b64f(M),'v':b64f(v),'step':sd,'tau':b64f(tau),'s0':s0,'eps1':0.01,'eps2':0.01})
        modes=np.zeros(R,np.uint16); qc=np.zeros(R,np.int64)
        def ordv(u): u=u.astype(np.int64); return np.where(u&0x8000,-(u&0x7fff),u)
        oA=ordv(T[REF])[None,:]; gain_tot=[0.0,0.0]
        for i in range(0,R,CH):
            X=f32(T[i:i+CH]).astype(np.float64); tb=est_base(T[i:i+CH],hist).sum(1)
            q=np.clip(np.round(((X-M)@v)/sd),-127,127); mu=M[None,:]+(q*sd)[:,None]*v[None,:]
            sg=dqsig(qsig(np.sqrt((((X-mu)/tau)**2).mean(1))))[:,None]*tau[None,:]
            c2=est_param(T[i:i+CH],mu,sg,s0,0.01).sum(1)+14
            med=np.median(np.abs(ordv(T[i:i+CH])-oA),1); c1=np.full(len(X),np.inf); cand=np.where(med<=150)[0]
            if len(cand):
                sg1=dqsig(qsig(np.sqrt(((X[cand]-A)**2).mean(1))))[:,None]
                c1[cand]=est_param(T[i+cand],A[None,:],sg1,s0,0.01).sum(1)+8
            best=np.argmin(np.stack([tb,c1,c2]),0); modes[i:i+CH]=best; qc[i:i+CH]=q
            gain_tot[0]+=float((tb-c1)[best==1].sum()); gain_tot[1]+=float((tb-c2)[best==2].sum())
        modes[REF]=0; m['est_gain_bits']=gain_tot
    else:
        M=f64b(m['M']); v=f64b(m['v']); tau=f64b(m['tau']); sd=m['step']; s0=m['s0']
    md=c.sym(name+'#mode',np.delete(modes,REF) if enc else None,shape=(R-1,),nbits=2)
    if not enc: modes=np.insert(np.asarray(md),REF,0)
    s1=np.where(modes==1)[0]; s2=np.where(modes==2)[0]; s0r=np.where((modes==0)&(np.arange(R)!=REF))[0]
    # mode 1: attractor rows
    q=c.sym(name+'#sig1',qsig(np.sqrt(((f32(T[s1])-A)**2).mean(1))) if enc else None,shape=(len(s1),),nbits=8)
    r=c.param(T[s1] if enc else None,np.broadcast_to(A,(len(s1),Cc)),dqsig(np.asarray(q))[:,None],s0,m['eps1'],shape=(len(s1),Cc))
    if not enc: out[s1]=r
    # mode 2: mean model
    qq=c.sym(name+'#coef',(qc[s2]+128).astype(np.uint16) if enc else None,shape=(len(s2),),nbits=8)
    qq=np.asarray(qq).astype(np.int64)-128
    for i in range(0,len(s2),CH):
        idx=s2[i:i+CH]; mu=M[None,:]+(qq[i:i+CH]*sd)[:,None]*v[None,:]
        sq=c.sym(name+'#sig2',qsig(np.sqrt((((f32(T[idx])-mu)/tau)**2).mean(1))) if enc else None,shape=(len(idx),),nbits=8)
        sg=dqsig(np.asarray(sq))[:,None]*tau[None,:]
        r=c.param(T[idx] if enc else None,mu,sg,s0,m['eps2'],shape=(len(idx),Cc))
        if not enc: out[idx]=r
    for i in range(0,len(s0r),16384):
        idx=s0r[i:i+16384]; r=c.sym(name,T[idx] if enc else None,shape=(len(idx),Cc))
        if not enc: out[idx]=r
    if enc: print('  embed modes',np.bincount(modes,minlength=3).tolist(),'est gain KB',[g/8/1024 for g in gain_tot],flush=True)
    return out

def code_dead(c,meta,name,T2,hist):
    """rows whose every |w| equals one magnitude (layer-0 clamp sign*10*FLT_MIN): only signs coded."""
    enc=c.mode=='enc'; m=meta[name]; rows=m['dead_rows']; mag=m['dead_mag']; R,Cc=m['shape2']
    out=T2 if enc else np.zeros((R,Cc),np.uint16)
    s=c.raw((T2[rows]>>15).astype(np.uint8).ravel() if enc else None,n=len(rows)*Cc)
    if not enc: out[rows]=(np.asarray(s,np.uint16).reshape(len(rows),Cc)<<15)|mag
    rest=[i for i in range(R) if i not in set(rows)]
    r=c.sym(name,T2[rest] if enc else None,shape=(len(rest),Cc))
    if not enc: out[rest]=r
    return out

def process(c,meta,hdr,mm,o,struct_mode):
    out={}
    for k in sorted(hdr, key=lambda k: hdr[k]['data_offsets'][0]):
        v=hdr[k]; shape=v['shape']; enc=c.mode=='enc'
        if v['dtype']=='F32':
            T=np.frombuffer(mm[o+v['data_offsets'][0]:o+v['data_offsets'][1]],np.uint16).reshape(-1,2) if enc else None
            lo=c.sym(k+'#lo',T[:,0] if enc else None,shape=(int(np.prod(shape)),)); hi=c.sym(k+'#hi',T[:,1] if enc else None,shape=(int(np.prod(shape)),))
            if not enc: out[k]=np.stack([lo,hi],1).ravel()
            continue
        T=np.array(np.frombuffer(mm[o+v['data_offsets'][0]:o+v['data_offsets'][1]],np.uint16)).reshape(shape) if enc else None
        hist=np.bincount(T.ravel(),minlength=65536).astype(np.float64) if enc else None
        if enc and T.size>1e8: print('hist ok',k,flush=True)
        rv=rule_views(k,shape) if struct_mode else None
        if struct_mode and k=='model.language_model.embed_tokens.weight': r=code_embed(c,meta,k,T,hist)
        elif struct_mode and k=='model.visual.pos_embed.weight': r=code_pos(c,meta,k,T,hist)
        elif rv: r=code_blocks(c,meta,k,T.reshape(rv[0]) if enc else None,rv[0],rv[1],rv[2],hist)
        elif struct_mode and (k in meta if not enc else len(shape)>=2):
            T2=T.reshape(shape[0],-1) if enc else None
            if enc:
                dead=[i for i in range(T2.shape[0]) if T2.shape[1]>1 and (T2[i,0]&0x7fff)<0x0800 and ((T2[i]&0x7fff)==(T2[i,0]&0x7fff)).all()]
                if not dead: r=c.sym(k,T); out[k]=None; continue
                mags=np.unique(T2[dead]&0x7fff); assert len(mags)==1
                meta[k]={'dead_rows':dead,'dead_mag':int(mags[0]),'shape2':list(T2.shape)}
            r=code_dead(c,meta,k,T2,hist)
        else: r=c.sym(k,T,shape=shape)
        if not enc: out[k]=np.asarray(r).ravel()
        print(f'  {k} done',flush=True) if enc and (rv or 'embed' in k or 'pos_embed' in k) else None
    return out

def main():
    if sys.argv[1]=='enc':
        smode=sys.argv[2]=='struct'
        f=open(SRC,'rb'); n=struct.unpack('<Q',f.read(8))[0]; hb=f.read(n); hdr=json.loads(hb); hdr.pop('__metadata__',None)
        mm=np.memmap(SRC,np.uint8,mode='r'); c=C('enc'); meta={}
        t=time.time(); process(c,meta,hdr,mm,8+n,smode); stream=c.finish()
        mb=lzma.compress(json.dumps({'header':base64.b64encode(hb).decode(),'s':smode,'meta':meta}).encode(),preset=9)
        with open(sys.argv[3],'wb') as g: g.write(b'AMEX'+struct.pack('<QQ',len(mb),len(stream))+mb+stream)
        print(json.dumps({'mode':sys.argv[2],'meta_bytes':len(mb),'stream_bytes':len(stream),'total':20+len(mb)+len(stream),'sec':round(time.time()-t,1)}))
        if smode:
            g={k:v for k,v in meta.items() if isinstance(v,dict)}
            json.dump(g,open(sys.argv[3]+'.meta.json','w'),indent=1)
    else:
        d=open(sys.argv[2],'rb').read(); assert d[:4]==b'AMEX'; lm,ls=struct.unpack('<QQ',d[4:20])
        M=json.loads(lzma.decompress(d[20:20+lm])); stream=d[20+lm:20+lm+ls]
        hb=base64.b64decode(M['header']); hdr=json.loads(hb); hdr.pop('__metadata__',None)
        buf=ctypes.create_string_buffer(stream,len(stream)); c=C('dec',buf)
        t=time.time(); out=process(c,M['meta'],hdr,None,0,M['s'])
        with open(sys.argv[3],'wb') as g:
            g.write(struct.pack('<Q',len(hb))); g.write(hb)
            for k in sorted(hdr,key=lambda k:hdr[k]['data_offsets'][0]): g.write(out[k].astype(np.uint16).tobytes())
        print('decoded in',round(time.time()-t,1),'s')
if __name__=='__main__': main()
