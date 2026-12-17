"""Run the AM20 standalone decoder with hooks.
mode=dump      : decode the AM20 archive normally, dump (ord, mu, sigma, lut, even_bias) of every value pull.
mode=transcode : decode normally and re-encode every value stream with CM2 -> new archive (AM20 side info kept).
mode=decode    : decode a transcoded archive with CM2 streams; rebuild the whole safetensors byte stream and SHA-256 it.
"""
import sys, os, json, struct, hashlib, importlib.util, ctypes, lzma, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.join(HERE, "..", "interlayer-bf16", "scripts")
sys.path.insert(0, SCR); sys.path.insert(0, HERE)
import p20_codec_core as pc
from p18_codec_core import bf16_to_ord, ord_to_bf16, ORD_EDGES, N_LUT, Z_MAX
import cm2run

mode = sys.argv[1]; archive = sys.argv[2]; refsha = sys.argv[3]; extra = sys.argv[4:]
spec = importlib.util.spec_from_file_location("dec20", os.path.join(SCR, "20_decode_verify.py"))
dec20 = importlib.util.module_from_spec(spec); spec.loader.exec_module(dec20)

class TF:
    def __init__(self, f): self.f = f; self.last = {}
    def read(self, n=-1):
        p = self.f.tell(); b = self.f.read(n)
        if len(b) >= 16:
            self.last[id(b)] = (p, len(b), b)
            if len(self.last) > 64: self.last.pop(next(iter(self.last)))
        return b
    def __getattr__(self, k): return getattr(self.f, k)
    def __enter__(self): return self
    def __exit__(self, *a): self.f.close()
TRK = {}
def topen(path, m="r", *a, **k):
    f = open(path, m, *a, **k)
    if str(path) == str(archive) and "b" in m: t = TF(f); TRK["f"] = t; return t
    return f
dec20.open = topen

orig_init, orig_pull = pc.StreamCdfDecoder.__init__, pc.StreamCdfDecoder.pull
state = {"iid": -1, "streams": []}
E = np.ascontiguousarray(ORD_EDGES, dtype=np.float64)

if mode == "dump":
    D = extra[0]; os.makedirs(D, exist_ok=True)
    fo, fm, fs = open(f"{D}/ord.u16", "wb"), open(f"{D}/mu.f32", "wb"), open(f"{D}/sig.f32", "wb")
    idx = open(f"{D}/index.jsonl", "w"); luts = {}
    def init(self, payload):
        orig_init(self, payload); state["iid"] += 1
        off, ln, _ = TRK["f"].last[id(payload)]; state["streams"].append((off, ln))
    def pull(self, shape, mu, sig, lut, even_bias=0.0):
        out = orig_pull(self, shape, mu, sig, lut, even_bias)
        o = np.ascontiguousarray(bf16_to_ord(out).ravel(), dtype=np.uint16)
        m = np.ascontiguousarray(mu.ravel(), dtype=np.float32); s = np.ascontiguousarray(np.maximum(sig.ravel(), 1e-7), dtype=np.float32)
        l = np.ascontiguousarray(lut, dtype=np.float64); key = hashlib.sha1(l.tobytes()).hexdigest()[:16]; luts[key] = l
        fo.write(o.tobytes()); fm.write(m.tobytes()); fs.write(s.tobytes())
        idx.write(json.dumps([state["iid"], int(o.size), key, float(even_bias)]) + "\n")
        return out
    pc.StreamCdfDecoder.__init__, pc.StreamCdfDecoder.pull = init, pull
    sys.argv = ["x", "--archive", archive, "--ref-sha", refsha]
    dec20.main()
    for f in (fo, fm, fs, idx): f.close()
    np.savez(f"{D}/luts.npz", **luts)
    json.dump(state["streams"], open(f"{D}/streams.json", "w"))

elif mode == "transcode":
    out_path = extra[0]; cfg = json.loads(extra[1])
    S = cm2run.new(cfg); bufs = {}
    def close_cur():
        i = state["iid"]
        if i >= 0 and i in bufs and isinstance(bufs[i], np.ndarray):
            n = cm2run.lib.cm2_enc_finish(S); assert n > 0; bufs[i] = bytes(bufs[i][:n])
    def init(self, payload):
        orig_init(self, payload); close_cur(); state["iid"] += 1
        off, ln, _ = TRK["f"].last[id(payload)]; state["streams"].append((off, ln))
        b = np.empty(ln * 2 + 65536, np.uint8); bufs[state["iid"]] = b
        cm2run.lib.cm2_enc_begin(S, b.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(b.size))
    def pull(self, shape, mu, sig, lut, even_bias=0.0):
        out = orig_pull(self, shape, mu, sig, lut, even_bias)
        cm2run.push(S, 0, out, mu, sig, lut, even_bias)
        return out
    pc.StreamCdfDecoder.__init__, pc.StreamCdfDecoder.pull = init, pull
    sys.argv = ["x", "--archive", archive, "--ref-sha", refsha]
    dec20.main(); close_cur()
    st_ = cm2run.stats(S)
    raw = open(archive, "rb").read(); parts = []; p = 0; old = new = 0
    for i, (off, ln) in enumerate(state["streams"]):
        assert struct.unpack_from("<I", raw, off - 4)[0] == ln
        parts.append(raw[p:off - 4]); parts.append(struct.pack("<I", len(bufs[i]))); parts.append(bufs[i]); p = off + ln
        old += ln; new += len(bufs[i])
    parts.append(raw[p:])
    open(out_path, "wb").write(b"".join(parts))
    print(json.dumps(dict(streams=len(state["streams"]), am20_value_bytes=old, cm2_value_bytes=new,
                          ideal_am_bits=st_[0] / 8, ideal_cm_bits=st_[1] / 8, new_archive=os.path.getsize(out_path))))

elif mode == "decode":
    cfg = json.loads(extra[0]); model_hdr_xz = extra[1]
    S = cm2run.new(cfg); store = {}
    def init(self, payload):
        self._buf = np.frombuffer(payload, np.uint8)
        cm2run.lib.cm2_dec_begin(S, self._buf.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(len(payload)))
    def pull(self, shape, mu, sig, lut, even_bias=0.0):
        return cm2run.push(S, 1, None, mu, sig, lut, even_bias, shape=shape)
    pc.StreamCdfDecoder.__init__, pc.StreamCdfDecoder.pull = init, pull
    real_sha = hashlib.sha256
    class H:
        def __init__(self, data=b""): self.h = real_sha(data); self.d = data
        def update(self, d): self.h.update(d)
        def hexdigest(self):
            x = self.h.hexdigest()
            if len(self.d) > 0: store[x] = self.d
            return x
    class HL:
        sha256 = H
    dec20.hashlib = HL
    sys.argv = ["x", "--archive", archive, "--ref-sha", refsha]
    dec20.main()
    # rebuild the full safetensors byte stream: header + F32 come from the side file (xz), tensors in offset order
    blob = open(model_hdr_xz, "rb").read(); lh, lo = struct.unpack_from("<II", blob, 0)
    hjson = lzma.decompress(blob[8:8 + lh]); other = lzma.decompress(blob[8 + lh:8 + lh + lo])
    hdr = json.loads(hjson); hdr.pop("__metadata__", None); ref = json.load(open(refsha))
    h = real_sha(); h.update(struct.pack("<Q", len(hjson))); h.update(hjson); op = 0
    for k, v in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        nb = v["data_offsets"][1] - v["data_offsets"][0]
        if v["dtype"] == "BF16": b = store[ref[k]["sha256"]]; assert len(b) == nb; h.update(b)
        else: h.update(other[op:op + nb]); op += nb
    print(json.dumps(dict(full_file_sha256=h.hexdigest())))
