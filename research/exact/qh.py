import numpy as np
from st import *
h,mm,o=open_st()
for L in [3,19]:
    F=f32(np.array(get(h,mm,o,f'model.language_model.layers.{L}.self_attn.q_proj.weight'))).reshape(8,2,256,1024)
    C=np.zeros((16,16))
    X=F.reshape(16,-1)
    C=np.corrcoef(X); np.set_printoptions(precision=2,suppress=True,linewidth=200); print(L); print(C)
