from lattice import *
from model import Model
import hashlib
v=Model()[POS].reshape(48,48,768)
for extra in (0,.0625,.125,.25,.5,-.125):
    mark=flags(v,extra)
    print('curvature',extra,'hits',mark.sum(),'even-channel / odd-channel',mark[:,::2].sum(),mark[:,1::2].sum())
# Negative control. Keep channel histograms and all cross-channel relations
# intact. Only permute locations of complete vectors on the position grid.
rng=np.random.default_rng(87515)
s=np.array([flags(rng.permutation(v.reshape(2304,768)).reshape(v.shape)).sum() for _ in range(128)])
print('whole position permutation',len(s),'min/mean/max',s.min(),s.mean(),s.max())
payload,side=encode(v)
w=decode(payload,side)
assert np.array_equal(w.ravel(),v.ravel())
print('position exact',len(payload),'retained. SHA',hashlib.sha256(w).hexdigest())
