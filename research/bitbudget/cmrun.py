import ctypes, os, numpy as np
NM = 6
class Params(ctypes.Structure):
    _fields_ = [("use", ctypes.c_int * NM), ("lr", ctypes.c_float), ("limit", ctypes.c_int),
                ("sse", ctypes.c_int), ("order", ctypes.c_int)]
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libcm.so"))
lib.cm_encode.restype = ctypes.c_long
def mkp(cfg):
    p = Params()
    for i in range(NM): p.use[i] = cfg["use"][i]
    p.lr = cfg["lr"]; p.limit = cfg["limit"]; p.sse = cfg["sse"]; p.order = cfg.get("order", 0)
    return p
def shape2(shape):
    if len(shape) == 1: return 1, shape[0]
    return shape[0], int(np.prod(shape[1:]))
def enc(u, shape, cfg, verify=False):
    rows, cols = shape2(shape)
    u = np.ascontiguousarray(u, dtype=np.uint16)
    cap = u.size * 3 + 1024
    out = np.empty(cap, np.uint8); bits = ctypes.c_double(0); p = mkp(cfg)
    n = lib.cm_encode(u.ctypes.data_as(ctypes.c_void_p), rows, cols, ctypes.byref(p),
                      out.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(cap), ctypes.byref(bits))
    assert n < cap
    ok = None
    if verify:
        d = np.empty_like(u)
        lib.cm_decode(out.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(n), rows, cols, ctypes.byref(p), d.ctypes.data_as(ctypes.c_void_p))
        ok = bool(np.array_equal(d, u))
    return out[:n].tobytes(), bits.value, ok
