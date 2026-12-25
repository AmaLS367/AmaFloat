"""Fetch whole int4 matrices of AWQ / GPTQ checkpoints (range requests) for int4_bench.

usage: fetch.py CACHE_DIR OUT_DIR
File: magic "I4M1", n, k (u32); codes [n][k/2] (low nibble first); scales f16 [n][k/128]; zeros u8 [n][k/128]
"""
import json,struct,sys,os,hashlib,urllib.request as U
import numpy as np
D=sys.argv[1]
TOK=None
p=os.path.expanduser('~/.cache/huggingface/token')
if os.path.exists(p): TOK=open(p).read().strip()
def get(repo,f,a=None,b=None):
    k=os.path.join(D,hashlib.md5(f'{repo}/{f}/{a}/{b}'.encode()).hexdigest())
    if os.path.exists(k): return open(k,'rb').read()
    r=U.Request(f'https://huggingface.co/{repo}/resolve/main/{f}')
    if TOK: r.add_unredirected_header('Authorization','Bearer '+TOK)
    if a is not None: r.add_header('Range',f'bytes={a}-{b-1}')
    x=U.urlopen(r,timeout=120).read()
    if a is not None: assert len(x)==b-a,(len(x),b-a)
    open(k,'wb').write(x); return x
class ST:
    def __init__(s,repo):
        s.repo=repo; s.t={}
        try: fs=sorted(set(json.loads(get(repo,'model.safetensors.index.json'))['weight_map'].values()))
        except U.HTTPError as e:
            if e.code!=404: raise
            fs=['model.safetensors']
        for f in fs:
            n=struct.unpack('<Q',get(repo,f,0,8))[0]
            h=json.loads(get(repo,f,8,8+n))
            for k,v in h.items():
                if k!='__metadata__': s.t[k]=(f,8+n,v)
    def __call__(s,k,rows=None,mid=None):
        f,o,v=s.t[k]; a,b=v['data_offsets']
        dt={'BF16':'<u2','F16':'<u2','I32':'<u4','F8_E4M3':'u1','U8':'u1','I8':'u1','F32':'<u4'}[v['dtype']]
        sh=list(v['shape'])
        if rows is not None and rows<sh[0]:
            rb=(b-a)//sh[0]; st=(sh[0]//2)//rows*rows if mid is None else mid
            st=min(st,sh[0]-rows); b=a+(st+rows)*rb; a=a+st*rb; sh[0]=rows
        return np.frombuffer(get(s.repo,f,o+a,o+b),dt).reshape(sh)
nib=lambda q:((q[...,None]>>(4*np.arange(8,dtype=np.uint32)))&15).astype(np.uint8)
for repo,layer,kind,tag in (('Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4',14,'gptq','gptq'),('Qwen/Qwen2.5-7B-Instruct-AWQ',14,'awq','awq')):
    m=ST(repo)
    for t in ('self_attn.q_proj','self_attn.o_proj','mlp.gate_proj'):
        p=f'model.layers.{layer}.{t}.'; q,sc,z=m(p+'qweight'),m(p+'scales'),m(p+'qzeros')
        c=nib(q).reshape(q.shape[0],-1) if kind=='awq' else nib(q).transpose(0,2,1).reshape(-1,q.shape[1])
        zz=nib(z).reshape(sc.shape)
        c=c.T; n,k=c.shape; assert sc.shape==(k//128,n)
        if kind=='awq': # AutoAWQ packs weights 0..7 of a word as nibbles 0,2,4,6,1,3,5,7
            inv=np.argsort([0,2,4,6,1,3,5,7]); o=(np.arange(n)//8*8)+np.tile(inv,n//8); c=c[o]; zz=zz[:,o]
        f=os.path.join(sys.argv[2],f'{tag}.{t.split(".")[1]}.i4m')
        with open(f,'wb') as w:
            w.write(b'I4M1'+struct.pack('<II',n,k)); w.write((c[:,0::2]|c[:,1::2]<<4).astype('u1').tobytes()); w.write(sc.T.astype('<u2').tobytes()); w.write(zz.T.astype('u1').tobytes())
        print(f,n,k,'zeros',np.unique(zz).size,flush=True)
