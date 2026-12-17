import numpy as np, collections, json
from st import *
h,mm,o=open_st()
E=get(h,mm,o,'model.language_model.embed_tokens.weight')
v=np.ascontiguousarray(E).view(np.dtype((np.void,2048))).ravel()
u,idx,inv,cnt=np.unique(v,return_index=True,return_inverse=True,return_counts=True)
g=np.where(cnt>1)[0]
print('groups',len(g),'sizes',sorted(cnt[g])[::-1][:20])
tok=json.load(open('../../models/qwen3.5-0.8B/tokenizer.json'))
vocab={i:t for t,i in tok['model']['vocab'].items()}
for a in tok['added_tokens']: vocab[a['id']]=a['content']
print('vocab max id',max(vocab), 'n',len(vocab))
for gi in g[:40]:
    rows=np.where(inv==gi)[0]
    print(cnt[gi], rows[:12], [vocab.get(r,'<none>') for r in rows[:6]], f32(E[rows[0],:6]))
# rows beyond vocab
nv=max(vocab)+1
print('rows >= vocab', E.shape[0]-nv, 'dup among them', len(np.unique(v[nv:])))
Q=get(h,mm,o,'model.language_model.layers.0.linear_attn.in_proj_qkv.weight')
a=np.ascontiguousarray(Q&0x7fff).view(np.dtype((np.void,2048))).ravel()
u,inv,cnt=np.unique(a,return_inverse=True,return_counts=True)
for gi in np.where(cnt>1)[0]:
    rows=np.where(inv==gi)[0]; print('qkv0',rows, (Q[rows[0]]^Q[rows[1]]).max()==0x8000 and ((Q[rows[0]]^Q[rows[1]])==0x8000).all(), f32(Q[rows[0],:4]),f32(Q[rows[1],:4]))
C=get(h,mm,o,'model.language_model.layers.0.linear_attn.conv1d.weight').reshape(6144,4)
a=np.ascontiguousarray(C&0x7fff).view(np.dtype((np.void,8))).ravel()
u,inv,cnt=np.unique(a,return_inverse=True,return_counts=True)
for gi in np.where(cnt>1)[0]:
    rows=np.where(inv==gi)[0]; print('conv0',rows, f32(C[rows]))
P=get(h,mm,o,'model.visual.patch_embed.proj.weight')
print('patch t0==t1 frac', (P[:,:,0]==P[:,:,1]).mean(), 'c equal frac',(P[:,0]==P[:,1]).mean())
