"""Standalone inverse following ordinary 'amafloat decompress'. No model access."""
import base64, json, lzma, mmap, struct, sys, hashlib
import numpy as np
from anchor import A_ID, B_ID, translate

def main(inp,out):
    with open(inp,'rb') as f:
        data=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
    start=struct.unpack_from('<Q',data)[0]+8
    h=json.loads(data[8:start])
    aux=json.loads(lzma.decompress(base64.b64decode(h['__metadata__']['codex_exact_v1'])))
    assert aux['v']==1
    raw=bytes.fromhex(aux['src'])
    full=json.loads(raw[8:])
    names=sorted((k for k in full if k!='__metadata__'),key=lambda k:full[k]['data_offsets'][0])
    qkv='model.language_model.layers.0.linear_attn.in_proj_qkv.weight'
    conv='model.language_model.layers.0.linear_attn.conv1d.weight'
    def get(k):
        t=h[k]
        return np.ndarray(t['shape'],{'BF16':'<u2','F32':'<u4','U8':'u1'}[t['dtype']],data,start+t['data_offsets'][0])
    def embed(k):
        shape=full[k]['shape']
        v=get(k)
        if 'nbits' in aux:
            from dictionary import decode, NAME
            v=decode(v,get(NAME),aux['nbits'])
        if 'model.language_model.cx_aux' in h:
            a=get('model.language_model.cx_aux')
            assert a.shape==(1040,) and v.shape==(248064,1024)
            d=a[:1024]
            p=np.unpackbits(a[1024:].view('u1'),bitorder='little')
            r=np.empty(shape,'<u2')
            np.add(v,d,out=r[:len(v)])
            r[248064:248070]=r[177:183]
            r[248073]=r[183]
            ids=np.r_[177:184,248070:248073,248074:248320]
            r[ids]=r[A_ID+p.astype('i4')]
            return r
        d=(np.frombuffer(bytes.fromhex(aux['d']),'<u2') if 'd' in aux else translate(v[A_ID],aux['mode']))
        if 'aliases' not in aux:
            r=v+d;r[A_ID]=v[A_ID]
            return r
        groups,templates=aux['aliases']['groups'],aux['aliases']['patch']
        ids=sum(groups,[])
        keep=np.ones(shape[0],bool);keep[ids]=False
        assert len(set(ids))==len(ids) and keep.sum()==len(v) and min(ids)>A_ID
        r=np.empty(shape,'<u2')
        r[keep]=v+d
        r[A_ID]=v[A_ID]
        for rows,patch in zip(groups,templates,strict=True):
            new=r[A_ID].copy()
            for i,diff in patch:new[i]=int(new[i])+diff
            r[rows]=new
        return r
    trans={}
    if 'model.language_model.cx_layers' in h:
        from channel_inverse import LAYERS,vectors,undo
        trans=vectors(get(LAYERS),full)
    with open(out,'wb') as f:
        f.write(raw)
        for k in names:
            t=full[k]
            assert f.tell()==len(raw)+t['data_offsets'][0]
            a=get(k)
            if k=='model.language_model.embed_tokens.weight':
                a=embed(k)
            elif k=='model.visual.pos_embed.weight' and 'model.visual.cx_positions' in h:
                from lattice import SIDE, decode
                a=decode(a,get(SIDE))
            elif 'constant' in aux and k in (qkv,conv):
                rows,step,mag,sign=aux['constant']
                rows=rows+[i+step for i in rows]
                y=np.empty(t['shape'],'<u2')
                keep=np.ones(len(y),bool);keep[rows]=False;y[keep]=a
                s=np.unpackbits(np.frombuffer(bytes.fromhex(sign[int(k==conv)]),'u1'),bitorder='little').astype('<u2')
                y[rows]=(mag|(s<<15)).reshape(y[rows].shape)
                a=y
            elif t['dtype']=='F32' and a.itemsize==2:
                b=(a.astype('<u4')<<16).view('<f4')
                a=(b+np.float32(0 if k.endswith('A_log') else 1)).view('<u4')
            if k in trans:a=undo(a,trans[k])
            assert list(a.shape)==t['shape']
            f.write(memoryview(a))
            assert f.tell()==len(raw)+t['data_offsets'][1]
        print('restored',len(names),'tensors,',f.tell(),'bytes')
if __name__=='__main__':main(*sys.argv[1:])
