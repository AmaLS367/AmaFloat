"""Run OUTSIDE the decoder's isolated namespace, with the GPU dumps as evidence."""
from model import *
from channel_inverse import layouts
import sys
folder=Path(sys.argv[1])
m=Model();x=m[EMBED]
y=np.memmap(folder/'embedding.bin',dtype='<u2',mode='r')
assert x.size==y.size
n=sum(int(np.count_nonzero(x[i:i+1024]!=y.reshape(x.shape)[i:i+1024])) for i in range(0,len(x),1024))
print('GPU gather',x.size,'BF16 words, mismatches',n,'\nsha input',hashlib.sha256(x).hexdigest(),'\nsha GPU  ',hashlib.sha256(y).hexdigest())
assert n==0
z=np.memmap(folder/'dense.bin',dtype='<u2',mode='r')
pos=0; count=0; mismatch=0
orig=hashlib.sha256()
groups=0
for names in layouts():
    groups+=1
    for k in names:
        a=m[k].ravel()
        b=z[pos:pos+a.size]
        orig.update(a)
        diff=int(np.count_nonzero(a!=b))
        if diff:print('GPU mismatch',k,diff)
        mismatch+=diff;count+=1;pos+=a.size
assert pos==len(z)
print('GPU dense',groups,'matrices',count,'source tensors',pos,'BF16 words, mismatches',mismatch,
      '\nsha input',orig.hexdigest(),'\nsha GPU  ',hashlib.sha256(z).hexdigest())
assert mismatch==0
print('GPU checked sum',pos+x.size,'BF16 words')
