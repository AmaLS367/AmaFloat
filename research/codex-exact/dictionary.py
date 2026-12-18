"""Predict complete words from retained pilot rows. No stored value dictionary.
The only side data are per-column mask probabilities, coded positions and,
when K>1, fixed-width selectors into the derived dictionary."""
import numpy as np
import ctypes as ct
from pathlib import Path
import struct
NAME='model.language_model.cx_mask'

def library():
    lib=ct.CDLL(str((Path(__file__).parent/('mask.so' if Path(__file__).with_name('mask.so').exists() else 'work/mask.so')).absolute()))
    for f in (lib.pack_mask,lib.unpack_mask):
        f.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_size_t]
    lib.pack_mask.restype=ct.c_size_t
    return lib

def targets(pilot,k,swap):
    # BF16 words in the two high-byte classes 0x3d and 0xbd.
    # Ties go to the smaller unsigned code, including the sign bit.
    band=np.r_[0x3d00:0x3e00,0xbd00:0xbe00].astype('<u2')
    counts=np.empty((1024,512),'i4')
    for j,x in enumerate(np.ascontiguousarray(pilot.T)):
        counts[j]=np.bincount(x,minlength=65536)[band]
    order=np.argsort(-counts,axis=1,kind='stable')[:,:k]
    picked=band[order]
    # Never predict a word absent in the pilot. Fill unused slots with
    # rank 0. Such slots need no special signal at the decoder.
    assert np.min(counts.max(1))>0
    picked=np.where(np.take_along_axis(counts,order,1)>0,picked,picked[:,:1])
    return np.roll(picked,swap,axis=0)

def encode(e,nbits,swap=0):
    assert e.shape[1]==1024 and 0<=nbits<=8
    train=np.arange(len(e))%16==0
    pilot=e[train];x=e[~train];k=1<<nbits
    q=targets(pilot,k,swap)
    # Each candidate is the code of a previously stored full word.
    lut=np.full((1024,512),256,'u2')
    a=(q&255)|((q>>7)&256)
    for j in reversed(range(k)):lut[np.arange(1024),a[:,j]]=j
    hit=np.empty(x.shape,'u1');ids=[]
    for i in range(0,len(x),4096):
        u=x[i:i+4096]
        z=lut[np.arange(1024),(u&255)|((u>>7)&256)]
        valid=((u&0x7f00)==0x3d00)&(z<k)
        hit[i:i+4096]=valid
        if nbits:ids.append(z[valid].astype('u1'))
    freq=np.clip(np.rint(hit.mean(0)*65536),1,65535).astype('<u2')
    buf=np.empty(hit.size//4+8192,'u1')
    n=library().pack_mask(hit.ctypes.data,hit.size,freq.ctypes.data,buf.ctypes.data,len(buf))
    assert n>0
    side=struct.pack('<IIH',len(e),n,swap)+freq.tobytes()+buf[-n:].tobytes()
    if nbits:
        a=np.concatenate(ids)
        side+=np.packbits(np.unpackbits(a[:,None],axis=1,bitorder='little')[:,:nbits],bitorder='little').tobytes()
    remain=x[hit==0]
    print('pilot rows',len(pilot),'test words',x.size,'K',k,'column rotation',swap,'hits',int(hit.sum()),'mask',n,'side all',len(side),'remaining',len(remain))
    return np.concatenate((pilot.ravel(),remain)),np.frombuffer(side,'u1')

def decode(data,side,nbits):
    rows,n,swap=struct.unpack_from('<IIH',side)
    train=np.arange(rows)%16==0
    p=int(train.sum());pilot=data[:p*1024].reshape(p,1024)
    q=targets(pilot,1<<nbits,swap)
    freq=np.frombuffer(side,'<u2',1024,10)
    raw=side[2058:2058+n]
    mark=np.empty((rows-p,1024),'u1')
    rc=library().unpack_mask(mark.ctypes.data,mark.size,freq.ctypes.data,raw.ctypes.data,len(raw))
    assert rc==0
    hit=mark.view(bool)
    count=int(hit.sum())
    assert data.size+count==rows*1024
    assert len(side)==2058+n+(count*nbits+7)//8
    e=np.empty((rows,1024),'<u2')
    e[train]=pilot
    test=np.empty(hit.shape,'<u2')
    test[~hit]=data[p*1024:]
    if nbits:
        b=np.unpackbits(side[2058+n:],bitorder='little',count=count*nbits).reshape(count,nbits)
        idx=np.packbits(b,axis=1,bitorder='little').ravel()
    else:idx=0
    cols=(np.flatnonzero(hit)&1023)
    test[hit]=q[cols,idx]
    e[~train]=test
    return e
