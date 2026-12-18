"""A reversible predictor on the 48 x 48 position grid. It stores *no*
residuals at successful cells. All operations have a fixed float32 order.
"""
import numpy as np
import struct
POS='model.visual.pos_embed.weight'
SIDE='model.visual.cx_positions'

def levels():
    # Coarsest samples V[::16,::16], then diagonals, then axial crosses.
    for stride in (8,4,2,1):
        i,j=np.indices((48//stride,48//stride))
        for diagonal in (True,False):
            group=((i&j)&1 if diagonal else (i+j)&1).astype(bool)
            yield i[group]*stride,j[group]*stride,stride,diagonal

def predict(v,i,j,stride,diagonal,extra=0.0):
    dirs=[(-1,-1),(-1,1),(1,-1),(1,1)] if diagonal else [(-1,0),(1,0),(0,-1),(0,1)]
    def stencil(a):
        z=np.zeros((len(i),768),'<f4')
        count=np.zeros((len(i),1),'<f4')
        for di,dj in dirs:
            r=i+di*stride*a;c=j+dj*stride*a
            ok=(r>=0)&(r<48)&(c>=0)&(c<48)
            count[ok]+=1
            z[ok]+=(v[r[ok],c[ok]].astype('<u4')<<16).view('<f4')
        return z/np.maximum(count,1),count
    mean,_=stencil(1)
    if extra:
        other,k=stencil(3)
        mean+=np.where(k==4,np.float32(extra)*(mean-other),np.float32(0))
    y=mean.view('<u4')
    return ((y+32767+((y>>16)&1))>>16).astype('<u2')

def flags(v,extra=0.0):
    return np.concatenate([v[i,j]==predict(v,i,j,stride,diag,extra) for i,j,stride,diag in levels()])

def encode(v):
    v=v.reshape(48,48,768)
    hit=flags(v)
    payload=[v[::16,::16].ravel()];cur=0
    for i,j,stride,diag in levels():
        q=hit[cur:cur+len(i)];cur+=len(i)
        payload.append(v[i,j][~q])
    assert cur==len(hit)
    # Single probability for the whole binary map. Serialize only that
    # number. All 1024 context slots share the same frequency at runtime.
    from dictionary import library
    f=int(round(hit.mean()*65536))
    freq=np.full(1024,f,'<u2')
    buf=np.empty(hit.size//2,'u1')
    n=library().pack_mask(hit.ctypes.data,hit.size,freq.ctypes.data,buf.ctypes.data,len(buf))
    assert n>0
    side=struct.pack('<H',f)+buf[-n:].tobytes()
    print('position grid',hit.size,'hits',int(hit.sum()),'flag side',len(side))
    return np.concatenate(payload),np.frombuffer(side,'u1')

def decode(data,side):
    f=struct.unpack_from('<H',side)[0]
    freq=np.full(1024,f,'<u2')
    hit=np.empty((48**2-9,768),'u1')
    from dictionary import library
    rc=library().unpack_mask(hit.ctypes.data,hit.size,freq.ctypes.data,side[2:].ctypes.data,len(side)-2)
    if rc:raise ValueError('corrupt position map')
    v=np.zeros((48,48,768),'<u2')
    v[::16,::16]=data[:9*768].reshape(3,3,768)
    pos=9*768;cur=0
    for i,j,stride,diag in levels():
        pred=predict(v,i,j,stride,diag)
        keep=hit[cur:cur+len(i)]==0;cur+=len(i)
        end=pos+int(keep.sum())
        pred[keep]=data[pos:end]
        v[i,j]=pred;pos=end
    assert cur==len(hit) and pos==len(data)
    return v.reshape(2304,768)
