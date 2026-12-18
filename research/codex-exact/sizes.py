"""Account for every .amaf v3 byte without attributing metadata gains to copies."""
import os, csv, sys, json, struct, glob
from pathlib import Path

def sections(obj):
    if isinstance(obj,dict):
        if set(obj)=={'offset','len'}:yield obj
        else:
            for v in obj.values():yield from sections(v)
    elif isinstance(obj,list):
        for v in obj:yield from sections(v)
def size(path):
    with open(path,'rb') as f:
        assert f.read(8)==b'AMAF\3\0\0\0'
        f.seek(-32,2)
        pos,n=struct.unpack('<QQ',f.read(16))
        f.seek(pos); manifest=json.loads(f.read(n))
    tot=os.stat(path).st_size
    assert tot==pos+n+32
    s=dict(embed=0,qkv0=0,conv0=0,fp_group=0,aux=0,other=0)
    for t in manifest['tensors']:
        name=t['name']
        if name.endswith('.embed_tokens.weight'):g='embed'
        elif name.endswith('.language_model.layers.0.linear_attn.in_proj_qkv.weight'):g='qkv0'
        elif name.endswith('.language_model.layers.0.linear_attn.conv1d.weight'):g='conv0'
        elif name.endswith(('linear_attn.A_log','linear_attn.norm.weight')):g='fp_group'
        elif name.endswith(('.cx_aux','.cx_mask','.cx_layers','.cx_positions')):g='aux'
        else:g='other'
        s[g]+=sum(x['len'] for x in sections(t))
    s['header_padding_footer']=pos-sum(s.values())+32
    s['manifest']=n;s['total']=tot
    return s
if __name__=='__main__':
    baseline=size('work/stock.amaf')
    fields=list(baseline)
    f=csv.writer(sys.stdout)
    f.writerow(['archive',*fields,'net_vs_stock'])
    for file in (sys.argv[1:] or sorted(glob.glob('work/*.amaf'))):
        s=size(file)
        f.writerow([Path(file).name,*s.values(),baseline['total']-s['total']])
