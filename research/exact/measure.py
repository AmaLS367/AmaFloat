"""Per-tensor real coded sizes (fresh range coder per tensor): base vs struct, on the
original tensor and on a control copy whose structure is destroyed by a random permutation
that keeps every block's values and per-row statistics."""
import json, re, struct, sys, numpy as np
import codec
from st import P as SRC
f=open(SRC,'rb'); n=struct.unpack('<Q',f.read(8))[0]; hdr=json.loads(f.read(n)); hdr.pop('__metadata__',None); o=8+n
mm=np.memmap(SRC,np.uint8,mode='r')
rng=np.random.default_rng(12345)
def size(k,T,mode):
    # build a fake 1-tensor file view
    buf=np.frombuffer(T.astype(np.uint16).tobytes(),np.uint8)
    h={k:dict(hdr[k],data_offsets=[0,buf.size])}
    c=codec.C('enc'); meta={}
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()): codec.process(c,meta,h,buf,0,mode=='struct')
    return len(c.finish())+len(json.dumps(meta.get(k,{})))  # meta counted as raw JSON (upper bound)
def control(k,T):
    T=T.copy(); shp=T.shape
    if k.endswith('embed_tokens.weight'):
        for i in range(0,T.shape[0],8192):
            B=T[i:i+8192]; T[i:i+8192]=np.take_along_axis(B,np.argsort(rng.random(B.shape),1),1)
        return T
    if k.endswith('pos_embed.weight'): return T[rng.permutation(T.shape[0])]
    rv=codec.rule_views(k,shp); T2=T.reshape(rv[0])
    for v in rv[1]:
        B=T2[v]
        if v[0]==slice(None): T2[v]=B[:,rng.permutation(B.shape[1])]   # column block: permute columns within
        else: T2[v]=B[rng.permutation(B.shape[0])]                     # row block: permute rows within
    return T2.reshape(shp)
keys=[k for k in hdr if codec.rule_views(k,hdr[k]['shape']) or k.endswith('embed_tokens.weight') or k.endswith('pos_embed.weight')]
keys+=['model.language_model.layers.0.linear_attn.in_proj_qkv.weight','model.language_model.layers.0.linear_attn.conv1d.weight']
rows=[]
for k in sorted(keys):
    T=np.array(np.frombuffer(mm[o+hdr[k]['data_offsets'][0]:o+hdr[k]['data_offsets'][1]],np.uint16)).reshape(hdr[k]['shape'])
    b=size(k,T,'base'); s=size(k,T,'struct')
    if 'layers.0.linear_attn' in k: cb=cs=None
    else: C=control(k,T); cb=size(k,C,'base'); cs=size(k,C,'struct')
    r={'tensor':k,'n':int(T.size),'base':b,'struct':s,'save':b-s,'ctrl_base':cb,'ctrl_struct':cs,'ctrl_save':None if cb is None else cb-cs}
    print(json.dumps(r),flush=True); rows.append(r)
json.dump(rows,open('out/measure.json','w'),indent=1)
