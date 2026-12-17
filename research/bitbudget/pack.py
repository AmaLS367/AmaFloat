"""Full-model archive: original safetensors header (xz) + per-tensor CM payloads (BF16) + raw F32 (xz)."""
import sys, json, struct, lzma, hashlib, time, numpy as np, st, cmrun
from multiprocessing import Pool
CFG = {"use": [1, 1, 1, 1, 0, 1], "lr": 0.002, "limit": 1023, "sse": 0, "order": 0}
def job(a):
    i, name, shape, off0, off1 = a
    n, hdr, _ = st.load_index()
    mm = np.memmap(st.MODEL, dtype=np.uint8, mode="r")
    u = np.array(mm[8 + n + off0: 8 + n + off1].view(np.uint16))
    b, bits, _ = cmrun.enc(u, shape, CFG)
    return i, b
if __name__ == "__main__":
    out = sys.argv[1]; t = time.time()
    raw = open(st.MODEL, "rb").read(8); hlen = struct.unpack("<Q", raw)[0]
    hjson = open(st.MODEL, "rb").read(8 + hlen)[8:]
    n, hdr, _ = st.load_index()
    order = sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])
    jobs = [(i, k, v["shape"], *v["data_offsets"]) for i, (k, v) in enumerate(order) if v["dtype"] == "BF16"]
    mm = np.memmap(st.MODEL, dtype=np.uint8, mode="r")
    other = b"".join(bytes(mm[8 + n + v["data_offsets"][0]: 8 + n + v["data_offsets"][1]]) for k, v in order if v["dtype"] != "BF16")
    pays = {}
    with Pool(10) as p:
        for i, b in p.imap_unordered(job, sorted(jobs, key=lambda j: -(j[4] - j[3])), chunksize=1):
            pays[i] = b
    cfgb = json.dumps(CFG).encode()
    hx = lzma.compress(hjson, preset=9 | lzma.PRESET_EXTREME); ox = lzma.compress(other, preset=9 | lzma.PRESET_EXTREME)
    with open(out, "wb") as f:
        f.write(b"BBCM1"); f.write(struct.pack("<III", len(cfgb), len(hx), len(ox)))
        f.write(cfgb); f.write(hx); f.write(ox)
        for i, *_ in jobs:
            f.write(struct.pack("<I", len(pays[i]))); f.write(pays[i])
    import os
    sz = os.path.getsize(out); fsz = os.path.getsize(st.MODEL)
    bf = sum(j[4] - j[3] for j in jobs)
    vb = sum(len(pays[i]) for i, *_ in jobs)
    print(json.dumps(dict(archive=sz, file=fsz, saving_file=1 - sz / fsz, bf16_bytes=bf, payload=vb,
        meta=sz - vb, bpw_all=sz * 8 / (bf / 2), bpw_values=vb * 8 / (bf / 2), header_xz=len(hx), f32_xz=len(ox),
        secs=round(time.time() - t))))
