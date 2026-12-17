import numpy as np, hashlib, collections
from st import *
h,mm,o=open_st()
glob=collections.defaultdict(list)
for k in sorted(h):
    if h[k]['dtype']!='BF16': continue
    a=get(h,mm,o,k); a2=a.reshape(a.shape[0],-1) if a.ndim>1 else a.reshape(1,-1)
    R,C=a2.shape
    zero=(a2&0x7fff).max(1)==0
    const=(a2==a2[:,:1]).all(1)
    # dup rows exact
    v=np.ascontiguousarray(a2).view(np.dtype((np.void,2*C))).ravel()
    u,inv,cnt=np.unique(v,return_inverse=True,return_counts=True)
    dup=R-len(u)
    # up to sign
    vs=np.ascontiguousarray(a2&0x7fff).view(np.dtype((np.void,2*C))).ravel()
    dups=R-len(np.unique(vs))
    # columns
    dupc=0
    if a.ndim>1 and C<=20000 and R>1:
        vc=np.ascontiguousarray(a2.T).view(np.dtype((np.void,2*R))).ravel(); dupc=C-len(np.unique(vc))
    # all-values constant
    nu=len(np.unique(a2))
    if dup or dups or dupc or zero.any() or const.any() or nu<300:
        print(f'{k} {a.shape} dupRows={dup} dupAbs={dups} dupCols={dupc} zeroRows={zero.sum()} constRows={const.sum()} uniqVals={nu}',flush=True)
    if C>=64:
        for i,x in enumerate(v):
            pass
    for i in range(R) if R<=4096 else []:
        glob[(C,hashlib.md5(a2[i].tobytes()).digest())].append((k,i))
cross=[(key,v) for key,v in glob.items() if len(set(t[0] for t in v))>1]
print('cross-tensor dup rows (R<=4096 tensors):',len(cross))
for key,v in cross[:20]: print(key[0],v[:5])
