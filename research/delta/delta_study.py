#!/usr/bin/env python3
"""AmaFloat Delta study: lossless coding of a derived model given its base.

Encodes TARGET (e.g. a Heretic abliteration) relative to BASE, writes a
container, decodes it back from the container + BASE only, and checks that
the reconstructed file is byte-identical (SHA-256) to TARGET.

Per tensor:
  * identical to base          -> 1 flag, 0 payload
  * changed, 2-D               -> rank-k factors of (target - base) in f32,
                                  prediction = bf16_rne(base + U @ V),
                                  residual = ordinal(target) - ordinal(pred)
                                  coded with xz; k chosen per tensor (0..K)
  * anything else              -> raw target bytes, xz
"""
import argparse, hashlib, io, json, lzma, struct, sys, time
import numpy as np


def st_open(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    hdr_bytes = f.read(n)
    hdr = json.loads(hdr_bytes)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    return hdr_bytes, hdr, mm, 8 + n


def tensor_u16(mm, off0, info):
    a, b = info["data_offsets"]
    return np.frombuffer(mm[off0 + a: off0 + b], dtype=np.uint16).reshape(info["shape"])


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_rne(x):
    u = x.astype(np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


def ordinal(u):
    """bf16 bits -> monotonic int32 (sign-magnitude to two's complement)."""
    v = u.astype(np.int32)
    return np.where(v & 0x8000, -(v & 0x7FFF), v)


def unordinal(o):
    o = o.astype(np.int32)
    return np.where(o < 0, (-o) | 0x8000, o).astype(np.uint16)


def xz(b):
    return lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)


def h0(x):
    _, c = np.unique(x, return_counts=True)
    p = c / c.sum()
    return float(-(c * np.log2(p)).sum())  # total bits


def pack_resid(r):
    lo, hi = int(r.min()), int(r.max())
    if -128 <= lo and hi <= 127:
        return b"\x01" + r.astype(np.int8).tobytes()
    return b"\x02" + r.astype(np.int32).astype(np.int16 if -32768 <= lo and hi <= 32767 else np.int32).tobytes()


def unpack_resid(b, n):
    if b[0] == 1:
        return np.frombuffer(b[1:], dtype=np.int8, count=n).astype(np.int32)
    dt = np.int16 if (len(b) - 1) == 2 * n else np.int32
    return np.frombuffer(b[1:], dtype=dt, count=n).astype(np.int32)


def lowrank(delta, k):
    U, S, Vt = np.linalg.svd(delta.astype(np.float64), full_matrices=False)
    A = (U[:, :k] * S[:k]).astype(np.float32)
    B = Vt[:k].astype(np.float32)
    return A, B


def predict(base_u, A, B):
    if A is None:
        return base_u
    return f32_to_bf16_rne(bf16_to_f32(base_u) + (A @ B))


def encode(base, target, out, kmax):
    bh, bhdr, bmm, boff = st_open(base)
    th, thdr, tmm, toff = st_open(target)
    total = len(tmm)
    blobs, index, rows = [], [], []
    for name, info in thdr.items():
        if name == "__metadata__":
            continue
        t = tensor_u16(tmm, toff, info) if info["dtype"] == "BF16" else None
        binfo = bhdr.get(name)
        n_el = int(np.prod(info["shape"]))
        a, b = info["data_offsets"]
        if t is not None and binfo and binfo["shape"] == info["shape"] and binfo["dtype"] == "BF16":
            bt = tensor_u16(bmm, boff, binfo)
            ndiff = int(np.count_nonzero(bt != t))
            if ndiff == 0:
                index.append({"n": name, "m": "same"})
                rows.append((name, n_el, 0, 0, "same", 0))
                continue
            if t.ndim == 2:
                tgt_o = ordinal(t)
                best = None
                delta = bf16_to_f32(t) - bf16_to_f32(bt)
                for k in range(0, kmax + 1):
                    if k == 0:
                        A = B = None
                    else:
                        A, B = lowrank(delta, k)
                    pred = predict(bt, A, B)
                    r = (tgt_o - ordinal(pred)).ravel()
                    fac = b"" if A is None else A.tobytes() + B.tobytes()
                    est = h0(r) / 8 + len(fac)
                    print(f"  {name} k={k} nz={np.count_nonzero(r)} est={est:.0f}B", file=sys.stderr, flush=True)
                    if best is None or est < best[0]:
                        best = (est, k, r, fac)
                _, k, r, fac = best
                payload = xz(pack_resid(r))
                cost, nz = len(payload) + len(fac), int(np.count_nonzero(r))
                index.append({"n": name, "m": "lr", "k": k, "fac": len(fac), "res": len(payload)})
                blobs += [fac, payload]
                rows.append((name, n_el, ndiff, nz, f"lowrank k={k}", cost))
                continue
        raw = bytes(tmm[toff + a: toff + b])
        payload = xz(raw)
        index.append({"n": name, "m": "raw", "res": len(payload)})
        blobs.append(payload)
        rows.append((name, n_el, -1, -1, "raw", len(payload)))
    hdr_x = xz(th)
    idx_x = xz(json.dumps(index).encode())
    with open(out, "wb") as f:
        f.write(struct.pack("<QQ", len(hdr_x), len(idx_x)))
        f.write(hdr_x); f.write(idx_x)
        for bl in blobs:
            f.write(bl)
    return rows, total


def decode(base, container, out):
    bh, bhdr, bmm, boff = st_open(base)
    data = open(container, "rb").read()
    lh, li = struct.unpack("<QQ", data[:16])
    p = 16
    th = lzma.decompress(data[p:p + lh]); p += lh
    index = json.loads(lzma.decompress(data[p:p + li])); p += li
    thdr = json.loads(th)
    toff = 8 + len(th)
    size = toff + max(v["data_offsets"][1] for k, v in thdr.items() if k != "__metadata__")
    buf = bytearray(size)
    buf[:8] = struct.pack("<Q", len(th)); buf[8:toff] = th
    for e in index:
        info = thdr[e["n"]]
        a, b = info["data_offsets"]
        if e["m"] == "same":
            binfo = bhdr[e["n"]]
            ba, bb = binfo["data_offsets"]
            buf[toff + a: toff + b] = bmm[boff + ba: boff + bb].tobytes()
        elif e["m"] == "lr":
            shape = info["shape"]; n = shape[0] * shape[1]
            fac = data[p:p + e["fac"]]; p += e["fac"]
            res = lzma.decompress(data[p:p + e["res"]]); p += e["res"]
            bt = tensor_u16(bmm, boff, bhdr[e["n"]])
            k = e["k"]
            if k:
                A = np.frombuffer(fac, dtype=np.float32, count=shape[0] * k).reshape(shape[0], k)
                B = np.frombuffer(fac, dtype=np.float32, offset=4 * shape[0] * k).reshape(k, shape[1])
            else:
                A = B = None
            pred_o = ordinal(predict(bt, A, B)).ravel()
            t = unordinal(pred_o + unpack_resid(res, n))
            buf[toff + a: toff + b] = t.tobytes()
        else:
            buf[toff + a: toff + b] = lzma.decompress(data[p:p + e["res"]]); p += e["res"]
    with open(out, "wb") as f:
        f.write(buf)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "decode"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--target")
    ap.add_argument("--container", required=True)
    ap.add_argument("--out")
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--report")
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd == "encode":
        rows, total = encode(a.base, a.target, a.container, a.kmax)
        import os
        csize = os.path.getsize(a.container)
        lines = ["| tensor | elems | changed | resid!=0 | mode | bytes |", "|---|---|---|---|---|---|"]
        for r in rows:
            if r[4] != "same":
                lines.append("| %s | %d | %d | %d | %s | %d |" % r)
        nsame = sum(1 for r in rows if r[4] == "same")
        summ = (f"tensors: {len(rows)}, identical to base: {nsame}\n"
                f"target file: {total} B, container: {csize} B = {100*csize/total:.4f}% "
                f"(saved {100*(1-csize/total):.4f}%), encode {time.time()-t0:.0f}s\n")
        txt = summ + "\n".join(lines) + "\n"
        print(txt)
        if a.report:
            open(a.report, "w").write(txt)
    else:
        decode(a.base, a.container, a.out)
        print(f"decoded in {time.time()-t0:.0f}s, sha256 {sha(a.out)}")
