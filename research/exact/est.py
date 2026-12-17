import numpy as np
from st import *
def ordv(u): u=u.astype(np.int64); return np.where(u&0x8000, -(u&0x7fff), u)
def bf16rne(x):
    u=np.asarray(x,np.float32).view(np.uint32); r=((u>>16)&1)+0x7FFF; return ((u+r)>>16).astype(np.uint16)
def ulp_of(q): e=np.maximum(((q>>7)&0xff).astype(np.int64),1); return 2.0**(e-134)
def Hcount(x):
    c=np.bincount(x); p=c[c>0]/c.sum(); return -(c[c>0]*np.log2(p)).sum()
def resid_bits(T,pred):
    """T uint16 [rows,cols], pred float [rows,cols]; per-row scale class + ulp ctx, static per-class hist"""
    q=bf16rne(pred); r=ordv(T)-ordv(q); u=ulp_of(q)
    dv=np.abs(f32(T).astype(np.float64)-pred); s=np.maximum(dv.mean(1,keepdims=True),1e-30)
    sq=np.round(np.log2(s)*2)/2   # row scale, 0.5 log2 steps
    ctx=np.clip(np.round(2*(sq-np.log2(u))),0,47).astype(np.int64)
    z=np.clip(np.where(r>=0,2*r,-2*r-1),0,8191)
    bits=0
    for c in np.unique(ctx):
        m=ctx==c; bits+=Hcount(z[m])
    bits+= (z==8191).sum()*16 + T.shape[0]*6
    return bits
def base_bits(T,hist):
    p=hist/hist.sum(); return -np.log2(p[T]).sum()
from scipy.special import ndtr
def cell_bounds(T):
    v=f32(T).astype(np.float64); u=ulp_of(T)
    # lower cell edge: half ulp below, except at binade start (mantissa 0) where below spacing is half
    m=(T&0x7f)==0; lo_u=np.where(m&(((T>>7)&0xff)>1),u/2,u)
    a=np.where(v>=0, v-lo_u/2, v-u/2); b=np.where(v>=0, v+u/2, v+lo_u/2)
    return a,b
def param_bits(T,pred,hist,mix=0.02,rowwise=True):
    a,b=cell_bounds(T); v=f32(T).astype(np.float64)
    s=np.sqrt(((v-pred)**2).mean(1,keepdims=True)) if rowwise else np.sqrt(((v-pred)**2).mean())
    s=2**(np.round(np.log2(s)*4)/4)
    p=ndtr((b-pred)/s)-ndtr((a-pred)/s)
    ph=hist[T]/hist.sum()
    return -np.log2((1-mix)*p+mix*ph).sum()+T.shape[0]*6
