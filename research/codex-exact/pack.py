"""Build a structurally reduced safetensors to be compressed with standard AmaFloat v3.

The compressed output is an experimental archive, not a drop-in model for stock
runners. All inverse data lives inside it. See restore.py and the CUDA variant.
"""
import argparse, json, lzma, base64, struct
from collections import Counter
from model import *
from anchor import A_ID, B_ID, translate
AUX='model.language_model.cx_aux'
PHYS=248064
MODES=('plain','sign','common','common128','dyadic','hinge','hinge16','fit','fit128')

def cpu_alias(e):
    ref=e[A_ID]
    # All sparse copies (no sign crossings or ULP assumption). Test full rows.
    close=[]
    for i in range(0,len(e),8192):
        close.extend((i+np.flatnonzero(np.count_nonzero(e[i:i+8192]!=ref,axis=1)<=64)).tolist())
    assert A_ID in close
    groups,patch=[],[]
    for i in close:
        if i==A_ID: continue
        cols=np.flatnonzero(e[i]!=ref)
        p=[[int(j),int(e[i,j])-int(ref[j])] for j in cols]
        if p not in patch:patch.append(p);groups.append([])
        groups[patch.index(p)].append(i)
    assert min(close)==A_ID
    keep=np.ones(len(e),bool); keep[close]=False;keep[A_ID]=True
    print('sparse E',[(len(g),len(p)) for g,p in zip(groups,patch)],'retained',int(keep.sum()))
    return e[keep],{'groups':groups,'patch':patch}

def gpu_alias(e):
    # Drop 256 *whole* rows. Fill holes 177..183 from the exceptional tail.
    # Remaining 10 duplicates are kept to keep both mappings arithmetic.
    assert e.shape==(248320,1024)
    a=e[A_ID];b=e[B_ID]
    inline=np.r_[PHYS:248070,248073]
    omit=np.r_[177:184,248070:248073,248074:248320]
    assert len(omit)==256 and len(inline)==7
    bits=(e[omit]==b).all(1)
    assert np.array_equal(e[omit],np.where(bits[:,None],b,a))
    x=e[:PHYS].copy();x[177:184]=e[inline]
    return x,np.packbits(bits,bitorder='little').view('<u2')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['sparse','exact','grid','omit','gpu','scaler','scalerc','tuned','phase','wide','wide16','rows','columns','powers','scalar','pilot1','pilot128','swap1','swap128','pilot64'])
    p.add_argument('mode',choices=MODES)
    p.add_argument('dest')
    p.add_argument('--source',default=MODEL)
    args=p.parse_args()
    m=Model(args.source);e=m[EMBED]
    # Keep the original JSON bytes including whitespace, offsets and metadata.
    meta=dict(v=1,kind=args.kind,mode=args.mode,src=m.raw.hex())
    aux=None
    gpu_kinds=('gpu','scaler','scalerc','tuned','rows','columns','powers','wide','wide16','scalar')
    if args.kind in gpu_kinds:
        x,bits=gpu_alias(e)
    elif args.kind=='phase':
        x=e.copy()
    else:
        x,meta['aliases']=cpu_alias(e)
    if args.mode in ('fit','fit128'):
        d=np.load('work/phase8.npy' if args.mode=='fit' else 'work/phase128.npy')
        if args.kind not in gpu_kinds:meta['d']=d.tobytes().hex()
    else:
        d=translate(e[A_ID],args.mode)
    if args.kind in gpu_kinds:
        # The GPU never needs another row fetch. Charge a complete 2 KiB
        # translation vector plus 256 one-bit selectors to both disk and VRAM.
        aux=np.concatenate((d,bits))
        x-=d
        if args.mode in ('dyadic','fit128'):
            assert not (d&127).any()
            assert np.all(((x>>7)&255)>=64) and np.all(((x>>7)&255)<240)
    else:
        # The anchor is literal, so there is no cycle in the inverse.
        x[:A_ID]-=d
        x[A_ID+1:]-=d
    tensors={EMBED:x}
    if args.kind in ('grid','omit'):
        from lattice import POS,SIDE,encode
        tensors[POS],tensors[SIDE]=encode(m[POS])
    if args.kind=='omit' or args.kind.startswith(('pilot','swap')):
        from dictionary import encode, NAME
        assert args.mode=='plain'
        nbits=0 if args.kind=='omit' else int(args.kind.lstrip('pilotswa')).bit_length()-1
        meta['nbits']=nbits
        tensors[EMBED],tensors[NAME]=encode(x,nbits,513 if args.kind.startswith('swap') else 0)
    if aux is not None:tensors[AUX]=aux
    if args.kind in ('exact','omit'):
        # Verify there is one shared magnitude in q, k and their 4-tap filters.
        q=m[QKV];rows=np.flatnonzero((q&32767).min(1)==(q&32767).max(1))
        val=int(q[rows[0],0]&32767)
        assert len(rows)==14 and np.array_equal(rows[7:],rows[:7]+2048)
        s=[]
        for name in [QKV,CONV]:
            v=m[name];u=v[rows].ravel();assert np.all((u&32767)==val)
            tensors[name]=np.delete(v,rows,axis=0)
            s.append(np.packbits((u>>15).astype('u1'),bitorder='little').tobytes().hex())
        meta['constant']=[rows[:7].tolist(),2048,val,s]
        for name,u in m:
            if u.itemsize!=4:continue
            z=u.view('<f4')
            a=np.float32(0 if name.endswith('A_log') else 1)
            assert name.endswith(('A_log','linear_attn.norm.weight'))
            t=z-a
            new=(t.view('<u4')>>16).astype('<u2')
            assert np.array_equal((bf(new)+a).view('<u4'),u)
            tensors[name]=new
    if args.kind in gpu_kinds and args.kind!='gpu':
        from channels import apply
        apply(m,tensors,args.kind)
    auxmeta=base64.b64encode(lzma.compress(json.dumps(meta,separators=(',',':')).encode(),preset=6)).decode()
    hdr={'__metadata__':{'codex_exact_v1':auxmeta}}
    order=m.names+[name for name in tensors if name not in m.meta]
    off=0
    for k in order:
        v=tensors[k] if k in tensors else m[k]
        hdr[k]=dict(dtype={1:'U8',2:'BF16',4:'F32'}[v.itemsize],shape=v.shape,data_offsets=[off,off+v.nbytes])
        off+=v.nbytes
    j=json.dumps(hdr,separators=(',',':')).encode()
    j+=b' '*(-len(j)%8)
    with open(args.dest,'wb') as f:
        f.write(struct.pack('<Q',len(j)));f.write(j)
        for k in order:
            v=tensors[k] if k in tensors else m[k]
            assert v.flags.c_contiguous
            f.write(memoryview(v))
    print(args.kind,args.mode,'header',8+len(j),'source header',len(m.raw),'metadata b64',len(auxmeta),'side tensor',aux.nbytes if aux is not None else 0,'bytes',off+8+len(j))
if __name__=='__main__':main()
