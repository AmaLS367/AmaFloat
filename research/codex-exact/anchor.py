"""Cheap, deterministic transforms computed from unmodified retained row A."""
import numpy as np
A_ID = 124
B_ID = 125

def translate(a, mode):
    sign = a & 32768
    mag = (a & 32767).astype('i4')
    if mode=='plain':return np.zeros_like(a)
    if mode=='sign':return sign
    if mode=='dyadic':return sign+np.uint16(128)
    if mode=='hinge':return sign+(64+np.maximum(0,mag-0x3bb0)//4).astype('<u2')
    if mode=='hinge16':return sign+(64+np.maximum(0,mag-0x3bb0)//4//16*16).astype('<u2')
    if mode=='common':return np.full_like(a,64)
    if mode=='common128':return np.full_like(a,128)
    raise ValueError(mode)
