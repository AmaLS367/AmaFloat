"""Raw words only. Offsets, dimensions and dtypes are taken from safetensors."""
from pathlib import Path
import hashlib, json, mmap, struct
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1]/'models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors'
EMBED = 'model.language_model.embed_tokens.weight'
QKV = 'model.language_model.layers.0.linear_attn.in_proj_qkv.weight'
CONV = 'model.language_model.layers.0.linear_attn.conv1d.weight'
DT = {'BF16':'<u2','F32':'<u4'}

def header(f):
    n = struct.unpack('<Q', f.read(8))[0]
    assert 0 < n < 1<<24
    f.seek(0)
    raw = f.read(n+8)
    return raw, sorted(((k,v) for k,v in json.loads(raw[8:]).items() if k!='__metadata__'),
                       key=lambda kv: kv[1]['data_offsets'][0])

class Model:
    def __init__(self,path=MODEL):
        with open(path,'rb') as f:
            self.raw, items = header(f)
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.meta = dict(items)
        self.names = list(self.meta)
        end = 0
        for name, t in items:
            a,b = t['data_offsets']
            assert a == end and b == a + np.dtype(DT[t['dtype']]).itemsize * int(np.prod(t['shape']))
            end = b
        assert end+len(self.raw) == len(self.data)
    def __getitem__(self,name):
        t = self.meta[name]
        return np.ndarray(tuple(t['shape']), dtype=DT[t['dtype']], buffer=self.data,
                          offset=len(self.raw)+t['data_offsets'][0])
    def __iter__(self):
        for k in self.names:
            yield k, self[k]
    def sha(self):
        return hashlib.sha256(self.data).hexdigest()

def bf(a):
    return (a.astype('<u4') << 16).view('<f4')

def entropy(h):
    p=h[h>0]/h.sum()
    return float(-p@np.log2(p))
