# numba kernels: sequential KT cost, FCM/DFCM predictors, binary range coder.
import numpy as np
from numba import njit


@njit(cache=True)
def kt_sequential(ctx, sym, nctx, nsym, alpha):
    cnt = np.zeros(nctx * nsym, np.float64)
    tot = np.zeros(nctx, np.float64)
    bits = 0.0
    for i in range(ctx.shape[0]):
        c = ctx[i]
        s = sym[i]
        bits -= np.log2((cnt[c * nsym + s] + alpha) / (tot[c] + nsym * alpha))
        cnt[c * nsym + s] += 1.0
        tot[c] += 1.0
    return bits / ctx.shape[0]


# ---- FPC-style value predictors over a 1-D uint16 stream (row-major) ----

@njit(cache=True)
def fcm_predict(w, order, tbits):
    """Order-k finite context method: hash of last k words -> last word seen after it."""
    n = w.shape[0]
    size = 1 << tbits
    mask = size - 1
    table = np.zeros(size, np.uint16)
    pred = np.zeros(n, np.uint16)
    h = 0
    hist = np.zeros(8, np.uint32)
    for i in range(n):
        # hash of the last `order` values
        h = 0
        for k in range(order):
            h = (h * 0x9E3779B1 + hist[k] + 1) & 0xFFFFFFFF
        h = (h ^ (h >> 15)) & mask
        pred[i] = table[h]
        table[h] = w[i]
        for k in range(order - 1, 0, -1):
            hist[k] = hist[k - 1]
        hist[0] = w[i]
    return pred


@njit(cache=True)
def dfcm_predict(w, order, tbits):
    """Differential FCM on the ordered-integer view of bf16 (monotone in value):
    hash of last k deltas -> delta that followed; prediction = last + delta."""
    n = w.shape[0]
    size = 1 << tbits
    mask = size - 1
    table = np.zeros(size, np.int32)
    pred = np.zeros(n, np.uint16)
    dh = np.zeros(8, np.int32)
    last = 0
    for i in range(n):
        h = 0
        for k in range(order):
            h = (h * 0x9E3779B1 + (dh[k] & 0xFFFF) + 1) & 0xFFFFFFFF
        h = (h ^ (h >> 15)) & mask
        p = last + table[h]
        if p < 0:
            p = 0
        if p > 0xFFFF:
            p = 0xFFFF
        pred[i] = p
        x = np.int32(w[i])
        d = x - last
        table[h] = d
        for k in range(order - 1, 0, -1):
            dh[k] = dh[k - 1]
        dh[0] = d
        last = x
    return pred


# ---- adaptive binary range coder (LZMA style, 12-bit probs, two-rate mix) ----
# Codes 7 mantissa bits MSB-first through a binary tree; context = ctx id.
# prob state per (ctx, node): float P(0) with count-based rate 1/min(n+2, LIM).

PB = 16


LIM = 1024.0


@njit(cache=True)
def _p(p1, p2):
    # p1 = P(bit==0) as float, quantised to 16 bits for the coder
    q = np.int64(p1 * 65536.0)
    if q < 32:
        q = 32
    if q > 65536 - 32:
        q = 65536 - 32
    return q


@njit(cache=True)
def rc_encode(ctx, sym, nctx, nbits, out, init=np.zeros(0), adapt=True):
    nodes = 1 << nbits
    p1 = init.copy() if init.shape[0] else np.full(nctx * nodes, 0.5, np.float64)
    p2 = np.zeros(nctx * nodes, np.float64)  # counts
    low = np.uint64(0)
    rng = np.uint32(0xFFFFFFFF)
    cache = np.uint8(0)
    csize = np.int64(1)
    op = 0
    for i in range(ctx.shape[0]):
        base = ctx[i] * nodes
        node = 1
        s = sym[i]
        for b in range(nbits - 1, -1, -1):
            bit = (s >> b) & 1
            j = base + node
            q = _p(p1[j], p2[j])  # P(bit==0) in 12 bits
            bound = np.uint32((np.uint64(rng) >> np.uint64(16)) * np.uint64(q))
            if bit == 0:
                rng = bound
                if adapt:
                    p1[j] += (1.0 - p1[j]) / min(p2[j] + 2.0, LIM)
                    p2[j] += 1.0
            else:
                low += np.uint64(bound)
                rng = np.uint32(rng - bound)
                if adapt:
                    p1[j] -= p1[j] / min(p2[j] + 2.0, LIM)
                    p2[j] += 1.0
            while rng < np.uint32(1 << 24):
                rng = np.uint32((np.uint64(rng) << np.uint64(8)) & np.uint64(0xFFFFFFFF))
                # shift low
                if low < np.uint64(0xFF000000) or low >= np.uint64(1 << 32):
                    carry = np.uint8((low >> np.uint64(32)) & np.uint64(1))
                    tmp = cache
                    while True:
                        out[op] = np.uint8((tmp + carry) & 0xFF)
                        op += 1
                        tmp = np.uint8(0xFF)
                        csize -= 1
                        if csize == 0:
                            break
                    cache = np.uint8((low >> np.uint64(24)) & np.uint64(0xFF))
                csize += 1
                low = (low & np.uint64(0x00FFFFFF)) << np.uint64(8)
            node = (node << 1) | bit
    # flush 5 times
    for _ in range(5):
        if low < np.uint64(0xFF000000) or low >= np.uint64(1 << 32):
            carry = np.uint8((low >> np.uint64(32)) & np.uint64(1))
            tmp = cache
            while True:
                out[op] = np.uint8((tmp + carry) & 0xFF)
                op += 1
                tmp = np.uint8(0xFF)
                csize -= 1
                if csize == 0:
                    break
            cache = np.uint8((low >> np.uint64(24)) & np.uint64(0xFF))
        csize += 1
        low = (low & np.uint64(0x00FFFFFF)) << np.uint64(8)
    return op


@njit(cache=True)
def rc_decode(buf, n, ctx, nctx, nbits, outsym, init=np.zeros(0), adapt=True):
    nodes = 1 << nbits
    p1 = init.copy() if init.shape[0] else np.full(nctx * nodes, 0.5, np.float64)
    p2 = np.zeros(nctx * nodes, np.float64)  # counts
    rng = np.uint32(0xFFFFFFFF)
    code = np.uint32(0)
    ip = 1  # first byte is the cache byte (always 0)
    for _ in range(4):
        code = np.uint32(((np.uint64(code) << np.uint64(8)) | np.uint64(buf[ip])) & np.uint64(0xFFFFFFFF))
        ip += 1
    for i in range(n):
        base = ctx[i] * nodes
        node = 1
        for b in range(nbits):
            j = base + node
            q = _p(p1[j], p2[j])
            bound = np.uint32((np.uint64(rng) >> np.uint64(16)) * np.uint64(q))
            if code < bound:
                rng = bound
                if adapt:
                    p1[j] += (1.0 - p1[j]) / min(p2[j] + 2.0, LIM)
                    p2[j] += 1.0
                bit = 0
            else:
                code = np.uint32(code - bound)
                rng = np.uint32(rng - bound)
                if adapt:
                    p1[j] -= p1[j] / min(p2[j] + 2.0, LIM)
                    p2[j] += 1.0
                bit = 1
            while rng < np.uint32(1 << 24):
                rng = np.uint32((np.uint64(rng) << np.uint64(8)) & np.uint64(0xFFFFFFFF))
                code = np.uint32(((np.uint64(code) << np.uint64(8)) | np.uint64(buf[ip])) & np.uint64(0xFFFFFFFF))
                ip += 1
            node = (node << 1) | bit
        outsym[i] = node - nodes
    return ip


def tree_probs(P):
    """P[nctx, 2**nbits] symbol probabilities -> per-node P(bit==0) table (flat, nodes 1..)."""
    nctx, ns = P.shape
    out = np.full((nctx, ns), 0.5)
    nb = ns.bit_length() - 1
    for d in range(nb):
        w = ns >> d            # subtree width at depth d
        for k in range(1 << d):
            sub = P[:, k * w:(k + 1) * w]
            left = sub[:, : w // 2].sum(1)
            tot = sub.sum(1)
            out[:, (1 << d) + k] = np.where(tot > 0, left / np.maximum(tot, 1e-300), 0.5)
    return out.ravel()
