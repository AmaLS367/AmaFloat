import os
MD=os.environ.get('LFM3_DIR','models/lfm3-1.7b')
import json,struct,numpy as np
from PIL import Image
P=MD+'/model.safetensors'
f=open(P,'rb');n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
t=h['model.embed_tokens.weight'];a,b=t['data_offsets'];R,C=t['shape']
x=np.memmap(P,dtype=np.uint16,mode='r',offset=8+n+a,shape=(R,C))
F=lambda r:(np.asarray(x[r]).astype(np.uint32)<<16).view(np.float32)
tok=json.load(open(MD+'/tokenizer.json'))
id2={v:k for k,v in tok['model']['vocab'].items()}
for e in tok.get('added_tokens',[]): id2[e['id']]=e['content']
print('vocab size in tokenizer',len(id2),'max id',max(id2))
for r in [64000,90000,124800,124850,124870,124900,126000,127999]: print(r,repr(id2.get(r))[:30])
A=F(slice(124900,128000)); m=A.mean(0)
print('tail rows: |row| mean',np.abs(A).mean(),' rel dev from tail mean',np.linalg.norm(A-m,axis=1).mean()/np.linalg.norm(m))
print('tail sign == mean sign',((A>0)==(m>0)).mean())
v=F(190);print('cos(tail mean, barcode v)',m@v/np.linalg.norm(m)/np.linalg.norm(v))
print('unique values per column in tail (median)',np.median([len(np.unique(x[124900:128000,c])) for c in range(0,C,64)]))
print('sample tail row hex',[hex(z) for z in x[127000][:8]],[hex(z) for z in x[127001][:8]])
# find exact start of tail
S=np.asarray(x[120000:128000])>>15; ms=(S.mean(0)>0.5)
ag=(S==ms).mean(1); st=np.where(ag>0.99)[0]; print('first row with >99% sign agreement to tail',120000+st[0], 'count',len(st))
os.makedirs('research/signs/out',exist_ok=True)
for lo in [0,64000,90000,124700]:
    S=(np.asarray(x[lo:lo+512])>>15).astype(np.uint8)
    Image.fromarray(((1-S)*255).astype(np.uint8)).save(f'research/signs/out/win{lo}.png')
