import ctypes, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "libcm2.so"))
class P2(ctypes.Structure):
    _fields_ = [("lr", ctypes.c_float), ("limit", ctypes.c_int), ("use_b", ctypes.c_int), ("use_c", ctypes.c_int),
                ("use_d", ctypes.c_int), ("sse", ctypes.c_int), ("w0", ctypes.c_float)]
lib.cm2_new.restype = ctypes.c_void_p; lib.cm2_enc_finish.restype = ctypes.c_long
for f in ("cm2_enc_finish", "cm2_free"): getattr(lib, f).argtypes = [ctypes.c_void_p]
lib.cm2_enc_begin.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
lib.cm2_dec_begin.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
A = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double]
lib.cm2_enc_push.argtypes = A; lib.cm2_dec_pull.argtypes = A
lib.cm2_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_keep = []
def new(cfg):
    p = P2(cfg["lr"], cfg["limit"], cfg["use_b"], cfg["use_c"], 0, cfg["sse"], cfg["w0"]); _keep.append(p)
    return lib.cm2_new(ctypes.byref(p))
def stats(S):
    o = np.zeros(34); lib.cm2_stats(S, o.ctypes.data); return o
_E = None
def push(S, mode, out_u16, mu, sig, lut, eb, shape=None, ord_arr=None):
    global _E
    from p18_codec_core import bf16_to_ord, ord_to_bf16, ORD_EDGES, N_LUT, Z_MAX
    if _E is None: _E = np.ascontiguousarray(ORD_EDGES, dtype=np.float64)
    m = np.ascontiguousarray(mu.ravel(), dtype=np.float32); s = np.ascontiguousarray(np.maximum(sig.ravel(), 1e-7), dtype=np.float32)
    l = np.ascontiguousarray(lut, dtype=np.float64)
    if mode == 0:
        o = ord_arr if ord_arr is not None else np.ascontiguousarray(bf16_to_ord(out_u16).ravel(), dtype=np.uint16)
        lib.cm2_enc_push(S, o.ctypes.data, o.size, m.ctypes.data, s.ctypes.data, _E.ctypes.data, l.ctypes.data, l.size, Z_MAX, float(eb))
        return None
    n = int(np.prod(shape)); o = np.empty(n, np.uint16)
    lib.cm2_dec_pull(S, o.ctypes.data, n, m.ctypes.data, s.ctypes.data, _E.ctypes.data, l.ctypes.data, l.size, Z_MAX, float(eb))
    return ord_to_bf16(o).reshape(shape)
