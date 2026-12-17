"""Independent decoder: reads only the archive + libcm.so, rebuilds the safetensors file byte-by-byte,
prints SHA-256 of the reconstruction (optionally writes it)."""
import sys, json, struct, lzma, hashlib, time, numpy as np, ctypes, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmrun
from multiprocessing import Pool
def dec(a):
    i, shape, nbytes, pay, cfg = a
    rows, cols = cmrun.shape2(shape); u = np.empty(nbytes // 2, np.uint16); p = cmrun.mkp(cfg)
    buf = np.frombuffer(pay, np.uint8)
    cmrun.lib.cm_decode(buf.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(len(pay)), rows, cols, ctypes.byref(p), u.ctypes.data_as(ctypes.c_void_p))
    return i, u.tobytes()
if __name__ == "__main__":
    t = time.time(); arc = open(sys.argv[1], "rb").read(); outp = sys.argv[2] if len(sys.argv) > 2 else None
    assert arc[:5] == b"BBCM1"; lc, lh, lo = struct.unpack_from("<III", arc, 5); p = 17
    cfg = json.loads(arc[p:p + lc]); p += lc
    hjson = lzma.decompress(arc[p:p + lh]); p += lh
    other = lzma.decompress(arc[p:p + lo]); p += lo
    hdr = json.loads(hjson); hdr.pop("__metadata__", None)
    order = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])
    jobs = []
    for i, (k, v) in enumerate(order):
        if v["dtype"] != "BF16": continue
        L = struct.unpack_from("<I", arc, p)[0]; p += 4
        jobs.append((i, v["shape"], v["data_offsets"][1] - v["data_offsets"][0], arc[p:p + L], cfg)); p += L
    assert p == len(arc), "trailing bytes"
    h = hashlib.sha256(); h.update(struct.pack("<Q", len(hjson))); h.update(hjson)
    fo = open(outp, "wb") if outp else None
    if fo: fo.write(struct.pack("<Q", len(hjson))); fo.write(hjson)
    res = {}; nxt = 0; op = 0
    def emit(b):
        h.update(b)
        if fo: fo.write(b)
    with Pool(10) as pool:
        it = pool.imap(dec, jobs, chunksize=1); ji = 0
        for i, (k, v) in enumerate(order):
            if v["dtype"] == "BF16":
                j, b = next(it); assert j == i; emit(b)
            else:
                nb = v["data_offsets"][1] - v["data_offsets"][0]; emit(other[op:op + nb]); op += nb
    print(json.dumps(dict(sha256=h.hexdigest(), secs=round(time.time() - t))))
