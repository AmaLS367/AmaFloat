"""LZ archive: per tensor [hi lengths 128 B][m][m hi symbols][(m+1) length tables 5 B each][u32 len][bits].
usage: lzpack.py pack <model> <out> | unpack <archive>   (unpack prints SHA-256 of the rebuilt file)"""
import sys, os, json, struct, lzma, hashlib, time, ctypes, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from multiprocessing import Pool
lib = ctypes.CDLL(os.path.join(HERE, "liblz.so")); lib.lz_encode.restype = ctypes.c_long
V = ctypes.c_void_p; Z = ctypes.c_size_t
lib.lz_encode.argtypes = [V, Z, V, V, V, V]; lib.lz_decode.argtypes = [V, Z, Z, V, V, V, V]
def nib(a): a = list(a) + [0] * (len(a) & 1); return bytes((a[i] << 4) | a[i + 1] for i in range(0, len(a), 2))
def unnib(b, n): return np.array([x for y in b for x in (y >> 4, y & 15)][:n], np.uint8)
def blen(lo): return np.where(lo == 0, 0, np.floor(np.log2(np.maximum(lo, 1))).astype(np.int64) + 1)
def enc_tensor(u):
    from ent import pm_lengths
    u = np.ascontiguousarray(u, np.uint16); hi = (u >> 8).astype(np.int64); L = blen((u & 0xff).astype(np.int64))
    ch = np.bincount(hi, minlength=256); hl = np.array(pm_lengths(ch.tolist(), 12), np.uint8)
    J = np.zeros((256, 9), np.int64); np.add.at(J, (hi, L), 1)
    best = None
    for T in (32, 128, 512, 2048, 8192, 1 << 62):
        own = [h for h in range(256) if ch[h] >= T][:255]
        shared = J[[h for h in range(256) if h not in set(own)]].sum(0)
        tabs = [pm_lengths(J[h].tolist(), 12) for h in own] + [pm_lengths(shared.tolist(), 12) if shared.sum() else [1] * 9]
        bits = sum(int((J[h] * np.array(tabs[i])).sum()) for i, h in enumerate(own)) + int((shared * np.array(tabs[-1])).sum())
        bits += 8 * (1 + len(own) + 5 * len(tabs))
        if best is None or bits < best[0]: best = (bits, own, tabs)
    _, own, tabs = best
    toh = np.full(256, len(own), np.uint8)
    for i, h in enumerate(own): toh[h] = i
    Ll = np.ascontiguousarray(np.array(tabs, np.uint8).ravel())
    assert hl.max() <= 15 and Ll.max() <= 15
    out = np.empty(u.size * 4 + 64, np.uint8)
    nb = lib.lz_encode(u.ctypes.data, ctypes.c_size_t(u.size), hl.ctypes.data, toh.ctypes.data, Ll.ctypes.data, out.ctypes.data)
    head = nib(hl) + bytes([len(own)]) + bytes(own) + b"".join(nib(t) for t in tabs)
    return head + struct.pack("<I", nb) + out[:nb].tobytes()
def dec_tensor(blob, n):
    hl = unnib(blob[:128], 256); m = blob[128]; own = list(blob[129:129 + m]); p = 129 + m
    tabs = [unnib(blob[p + 5 * i: p + 5 * i + 5], 9) for i in range(m + 1)]; p += 5 * (m + 1)
    toh = np.full(256, m, np.uint8)
    for i, h in enumerate(own): toh[h] = i
    Ll = np.ascontiguousarray(np.concatenate(tabs)); nb = struct.unpack_from("<I", blob, p)[0]; p += 4
    bits = np.frombuffer(blob[p:p + nb], np.uint8); out = np.empty(n, np.uint16)
    rc = lib.lz_decode(bits.ctypes.data, ctypes.c_size_t(nb), ctypes.c_size_t(n), hl.ctypes.data, toh.ctypes.data, Ll.ctypes.data, out.ctypes.data)
    assert rc == 0; return out.tobytes()
def pjob(a):
    path, off, a0, a1 = a
    mm = np.memmap(path, np.uint8, "r"); return enc_tensor(np.array(mm[off + a0: off + a1].view(np.uint16)))
def djob(a): return dec_tensor(*a)
if __name__ == "__main__":
    if sys.argv[1] == "pack":
        src, dst = sys.argv[2], sys.argv[3]; t = time.time()
        hl_ = struct.unpack("<Q", open(src, "rb").read(8))[0]; hj = open(src, "rb").read(8 + hl_)[8:]
        hdr = json.loads(hj); hdr.pop("__metadata__", None); order = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])
        mm = np.memmap(src, np.uint8, "r")
        other = b"".join(bytes(mm[8 + hl_ + v["data_offsets"][0]: 8 + hl_ + v["data_offsets"][1]]) for k, v in order if v["dtype"] != "BF16")
        jobs = [(src, 8 + hl_, *v["data_offsets"]) for k, v in order if v["dtype"] == "BF16"]
        with Pool(10) as p: blobs = p.map(pjob, jobs, chunksize=1)
        hx = lzma.compress(hj, preset=9 | lzma.PRESET_EXTREME); ox = lzma.compress(other, preset=9 | lzma.PRESET_EXTREME)
        with open(dst, "wb") as f:
            f.write(b"LZB1" + struct.pack("<II", len(hx), len(ox)) + hx + ox)
            for b in blobs: f.write(struct.pack("<I", len(b))); f.write(b)
        sz = os.path.getsize(dst); fs = os.path.getsize(src); nw = sum(j[3] - j[2] for j in jobs) // 2
        print(json.dumps(dict(archive=sz, file=fs, saving=1 - sz / fs, bpw=sz * 8 / nw, secs=round(time.time() - t))))
    else:
        arc = open(sys.argv[2], "rb").read(); assert arc[:4] == b"LZB1"; lh, lo = struct.unpack_from("<II", arc, 4); p = 12
        hj = lzma.decompress(arc[p:p + lh]); p += lh; other = lzma.decompress(arc[p:p + lo]); p += lo
        hdr = json.loads(hj); hdr.pop("__metadata__", None); order = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])
        jobs = []
        for k, v in order:
            if v["dtype"] != "BF16": continue
            L = struct.unpack_from("<I", arc, p)[0]; p += 4; jobs.append((arc[p:p + L], (v["data_offsets"][1] - v["data_offsets"][0]) // 2)); p += L
        assert p == len(arc)
        h = hashlib.sha256(); h.update(struct.pack("<Q", len(hj))); h.update(hj); op = 0
        with Pool(10) as pool:
            it = pool.imap(djob, jobs, chunksize=1)
            for k, v in order:
                if v["dtype"] == "BF16": h.update(next(it))
                else: nb = v["data_offsets"][1] - v["data_offsets"][0]; h.update(other[op:op + nb]); op += nb
        print(json.dumps(dict(sha256=h.hexdigest())))
