import json, struct, numpy as np
P='/home/ama/Coding_projects/wip/AmaFloat/models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors'
def open_st(p=P):
    f=open(p,'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); h.pop('__metadata__',None)
    mm=np.memmap(p,dtype=np.uint8,mode='r'); return h,mm,8+n
def get(h,mm,o,k):
    v=h[k]; a,b=v['data_offsets']; dt={'BF16':np.uint16,'F32':np.uint32}[v['dtype']]
    return np.frombuffer(mm[o+a:o+b],dtype=dt).reshape(v['shape'])
def f32(u): return (u.astype(np.uint32)<<16).view(np.float32)
