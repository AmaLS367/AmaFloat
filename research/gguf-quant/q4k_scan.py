"""Lossless size of GGUF quantized weights with a real codec, on tensors sampled over HTTP (run it on Colab).

Reads the GGUF headers, takes slices of tensors spread over the layers, codes them with length-limited
Huffman (L <= 12, restart point every CHUNK symbols, tables and offsets counted), decodes and compares.
Q4_K: weights are regrouped by sub-block and coded in pairs; the table is picked by the zero point the
decoder already knows (dmin*m / (d*s)), so the choice costs no side data. Other types: one table per field.
Usage: q4k_scan.py [--test]"""
import ctypes, heapq, os, re, struct, subprocess, sys, tempfile, time, json, collections
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np

C = r'''
#include <stdint.h>
#include <string.h>
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;
/* chunk = symbols between byte-aligned restart points; off[] gets their byte offsets */
long enc(const u8*s,const u8*c,long n,const u8*len,const u32*code,long chunk,u8*out,u32*off){
  long o=0;u64 b=0;int k=0;
  for(long i=0;i<n;i++){ if(i%chunk==0){ if(k){out[o++]=b<<(8-k);b=0;k=0;} off[i/chunk]=o; }
    int j=c[i]*256+s[i]; b=(b<<len[j])|code[j]; k+=len[j]; while(k>=8){k-=8;out[o++]=b>>k;} b&=((u64)1<<k)-1; }
  if(k)out[o++]=b<<(8-k); return o; }
/* lut[ctx][12 bits] = len<<8 | sym */
void dec(const u8*in,const u8*c,long n,const uint16_t*lut,long chunk,const u32*off,u8*s){
  for(long a=0;a<n;a+=chunk){ const u8*p=in+off[a/chunk];u64 b=0;int k=0;long e=a+chunk<n?a+chunk:n;
    for(long i=a;i<e;i++){ while(k<12){b=(b<<8)|*p++;k+=8;} uint16_t v=lut[c[i]*4096+((b>>(k-12))&4095)]; s[i]=v; k-=v>>8; b&=((u64)1<<k)-1; } } }
'''
def lib():
    d = tempfile.mkdtemp(); open(d + '/c.c', 'w').write(C)
    subprocess.check_call(['gcc', '-O2', '-shared', '-fPIC', '-o', d + '/c.so', d + '/c.c'])
    L = ctypes.CDLL(d + '/c.so'); L.enc.restype = ctypes.c_long; return L
L = lib(); P = lambda a: a.ctypes.data_as(ctypes.c_void_p); CHUNK = 8192

def lengths(h):
    """Huffman code lengths <= 12 (counts flattened until the limit holds)."""
    h = h.astype(np.int64); nz = np.flatnonzero(h); l = np.zeros(256, np.uint8)
    if len(nz) == 1: l[nz] = 1
    if len(nz) < 2: return l
    f = h[nz].copy()
    while True:
        q = [(int(w), i, (i,)) for i, w in enumerate(f)]; heapq.heapify(q); d = np.zeros(len(nz), int); t = len(nz)
        while len(q) > 1:
            a, b = heapq.heappop(q), heapq.heappop(q); m = a[2] + b[2]; d[list(m)] += 1; heapq.heappush(q, (a[0] + b[0], t, m)); t += 1
        if d.max() <= 12: l[nz] = d; return l
        f = (f + 1) // 2 + max(1, int(f.sum()) >> 13)

def code(s, c, nc):
    """Coded bytes of symbols s with table index c, everything needed to decode included. Verified."""
    s = np.ascontiguousarray(s, np.uint8); c = np.ascontiguousarray(c, np.uint8); n = len(s)
    H = np.bincount(c.astype(np.int32) * 256 + s, minlength=nc * 256).reshape(nc, 256)
    ln = np.stack([lengths(h) for h in H]); cd = np.zeros((nc, 256), np.uint32); lut = np.zeros((nc, 4096), np.uint16)
    for t in range(nc):
        x = 0; p = 0
        for y in sorted(np.flatnonzero(ln[t]), key=lambda y: (ln[t][y], y)):
            k = int(ln[t][y]); x <<= k - p; p = k; cd[t, y] = x; lut[t, x << (12 - k):(x + 1) << (12 - k)] = k << 8 | y; x += 1
    out = np.zeros(n * 2 + 64, np.uint8); off = np.zeros(n // CHUNK + 2, np.uint32)
    m = L.enc(P(s), P(c), ctypes.c_long(n), P(ln), P(cd), ctypes.c_long(CHUNK), P(out), P(off))
    back = np.zeros(n, np.uint8); L.dec(P(out), P(c), ctypes.c_long(n), P(lut), ctypes.c_long(CHUNK), P(off), P(back))
    assert np.array_equal(back, s), 'roundtrip failed'
    return min(n, m + 4 * (n // CHUNK + 1) + 128 * nc)

Z16 = np.zeros(1, np.uint8)
def zero_ctx(d, dm, sc, mn):
    """Table index 0..31 from the zero point in code units (half steps, clipped)."""
    with np.errstate(all='ignore'): z = dm[:, None].astype(np.float32) * mn / (d[:, None].astype(np.float32) * sc)
    return np.nan_to_num(np.clip(np.rint(np.nan_to_num(z, nan=0, posinf=99, neginf=0) * 2), 0, 31)).astype(np.uint8)
def q4k(b):
    """(order-0 size, coded size, sizes by part) of Q4_K blocks (n, 144)."""
    n = len(b); d = b[:, :2].copy().view(np.float16)[:, 0]; dm = b[:, 2:4].copy().view(np.float16)[:, 0]
    a, bb, c = b[:, 4:8], b[:, 8:12], b[:, 12:16]
    sc = np.concatenate([a & 63, (c & 15) | (a >> 6) << 4], 1); mn = np.concatenate([bb & 63, (c >> 4) | (bb >> 6) << 4], 1)
    q = b[:, 16:].reshape(n, 4, 32); w = np.stack([q & 15, q >> 4], 2).reshape(n, 8, 32)     # [block][sub-block][weight]
    pair = w[:, :, ::2] | w[:, :, 1::2] << 4
    # the inverse of the regrouping, bit for bit
    ww = np.stack([pair & 15, pair >> 4], -1).reshape(n, 4, 2, 32); r = np.empty_like(b); r[:, :4] = b[:, :4]; r[:, 16:] = (ww[:, :, 0] | ww[:, :, 1] << 4).reshape(n, 128)
    r[:, 4:8] = sc[:, :4] | (sc[:, 4:] >> 4) << 6; r[:, 8:12] = mn[:, :4] | (mn[:, 4:] >> 4) << 6; r[:, 12:16] = (sc[:, 4:] & 15) | (mn[:, 4:] & 15) << 4
    assert np.array_equal(r, b), 'regrouping failed'
    z = np.repeat(zero_ctx(d, dm, sc, mn).reshape(-1), 16)
    zero = lambda x: np.zeros(x.size, np.uint8)
    hdr = b[:, [0, 2]].size + code(b[:, 1], zero(b[:, 1]), 1) + code(b[:, 3], zero(b[:, 3]), 1)
    scales = min(12 * n, code(sc.reshape(-1), zero(sc), 1) + code(mn.reshape(-1), zero(mn), 1))
    one = code(pair.reshape(-1), zero(pair), 1); ctx = code(pair.reshape(-1), z, 32)
    return code(b.reshape(-1), zero(b), 1), hdr + scales + min(one, ctx), dict(header=hdr / (4 * n), scales=scales / (12 * n), weights_1table=one / (128 * n), weights_zero=ctx / (128 * n))

# type id: name, weights per block, bytes per block, field sizes
T = {0: ('F32', 1, 4, [1] * 4), 1: ('F16', 1, 2, [1, 1]), 30: ('BF16', 1, 2, [1, 1]), 2: ('Q4_0', 32, 18, [1, 1, 16]), 8: ('Q8_0', 32, 34, [1, 1, 32]),
     10: ('Q2_K', 256, 84, [16, 64, 1, 1, 1, 1]), 11: ('Q3_K', 256, 110, [32, 64, 12, 1, 1]), 12: ('Q4_K', 256, 144, None), 13: ('Q5_K', 256, 176, [1, 1, 1, 1, 12, 32, 128]),
     14: ('Q6_K', 256, 210, [128, 64, 16, 1, 1]), 18: ('IQ3_XXS', 256, 98, [1, 1, 64, 32]), 21: ('IQ3_S', 256, 110, [1, 1, 64, 8, 32, 4]), 23: ('IQ4_XS', 256, 136, [1, 1, 2, 4, 128])}
def fields(b, fs):
    s = 0; p = 0
    for f in fs: x = b[:, p:p + f].reshape(-1); s += code(x, np.zeros(x.size, np.uint8), 1); p += f
    return s

def get(u, a, n):
    for i in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'python-client', 'Range': f'bytes={a}-{a+n-1}'}), timeout=60).read()
        except Exception:
            if i == 3: raise
            time.sleep(2)
def header(u):
    n = 32 << 20; h = get(u, 0, n)
    def parse(h):
        p = 24; nt, nk = struct.unpack_from('<QQ', h, 8); al = 32; sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        def st(p): l = struct.unpack_from('<Q', h, p)[0]; return h[p + 8:p + 8 + l], p + 8 + l
        def skip(t, p):
            if t == 8: return p + 8 + struct.unpack_from('<Q', h, p)[0]
            if t == 9:
                e, c = struct.unpack_from('<IQ', h, p); p += 12
                if e in sz: return p + sz[e] * c
                for _ in range(c): p = skip(e, p)
                return p
            return p + sz[t]
        for _ in range(nk):
            k, p = st(p); t = struct.unpack_from('<I', h, p)[0]; p += 4
            if k == b'general.alignment': al = struct.unpack_from('<I', h, p)[0]
            p = skip(t, p)
        r = []
        for _ in range(nt):
            k, p = st(p); d = struct.unpack_from('<I', h, p)[0]; dims = struct.unpack_from(f'<{d}Q', h, p + 4); p += 4 + 8 * d; t, o = struct.unpack_from('<IQ', h, p); p += 12; r.append((k.decode(), dims, t, o))
        assert p <= len(h); return r, (p + al - 1) // al * al
    try: return parse(h)
    except (struct.error, AssertionError, IndexError): return parse(get(u, 0, 128 << 20))

def model(repo, pat):
    t0 = time.time(); fs = sorted(s['rfilename'] for s in json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}', timeout=30))['siblings'] if re.search(pat, s['rfilename']))
    with ThreadPoolExecutor(8) as ex:
        us = [f'https://huggingface.co/{repo}/resolve/main/{f}' for f in fs]; by = collections.defaultdict(list); tot = collections.Counter()
        for u, (ts, base) in zip(us, ex.map(header, us)):
            for k, dims, t, o in ts:
                n = int(np.prod(dims)); _, w, bb, _ = T.get(t, (f'type{t}', 1, 0, 0)); size = n // w * bb
                tot[t] += size; by[t].append((k, u, base + o, size, dims))
        res = {}; det = []
        for t, l in by.items():
            if t not in T or tot[t] < 0.004 * sum(tot.values()): continue
            l = [x for x in l if x[3] >= 1 << 20] or l; m = 12 if t == 12 else 4; cap = (12 if t == 12 else 4) << 20; bb = T[t][2]
            pick = [l[i * len(l) // m + len(l) // (2 * m)] for i in range(m)] if len(l) > m else l
            data = ex.map(lambda x: get(x[1], x[2], min(x[3], cap) // bb * bb), pick); raw = o0 = cod = 0
            for x, d in zip(pick, data):
                b = np.frombuffer(d, np.uint8).reshape(-1, bb)
                a, c, parts = q4k(b) if t == 12 else (*[fields(b, T[t][3])] * 2, None)
                raw += b.size; o0 += a; cod += c
                if t == 12: det.append(f"    {x[0]:36} {100*c/b.size:5.1f}%  " + ' '.join(f'{k} {100*v:.1f}' for k, v in parts.items()))
            res[t] = (raw, cod / raw)
    S = sum(tot.values()); unk = sum(v for t, v in tot.items() if t not in res)
    est = sum(tot[t] * r for t, (_, r) in res.items()) + unk
    o = [f'== {repo} {fs[0].split("/")[-1]}  {S/1e9:.1f} GB -> {est/1e9:.1f} GB ({100*est/S:.1f}%)  [{time.time()-t0:.0f} s]']
    o += [f'  {T[t][0]:8} {100*tot[t]/S:5.1f}% of file, coded to {100*r:5.1f}%  (sampled {n/1e6:.0f} MB)' for t, (n, r) in sorted(res.items(), key=lambda x: -tot[x[0]])]
    if unk: o.append(f'  not sampled {100*unk/S:.1f}%: types {sorted(set(tot)-set(res))}')
    return '\n'.join(o + det)

M = [('unsloth/Muse-Glimmer-1.5-30B-GGUF', r'^Muse.*UD-Q4_K_XL'), ('meta-models/Muse-Glimmer-1.5-30B-GGUF', r'^Muse.*INT4-Q4_K\.gguf'), ('unsloth/Qwen4-35B-A3B-GGUF', r'^UD-Q4_K_M/'),
     ('unsloth/Qwen3.8-27B-GGUF', r'^Qwen.*UD-Q4_K_M\.gguf'), ('unsloth/gemma-4-31B-it-GGUF', r'^gemma.*-it-Q4_K_M\.gguf'), ('bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', r'Q4_K_M\.gguf'), ('unsloth/Qwen3.8-Flash-Next-GGUF', r'^UD-Q4_K_XL/')]
if __name__ == '__main__':
    if '--test' in sys.argv:
        r = np.random.default_rng(0); b = r.integers(0, 256, (4096, 144), np.uint8); a, c, p = q4k(b); print('random blocks', a / b.size, c / b.size, p)
        b[:, 16:] = (lambda x: x[0] | x[1] << 4)(np.clip(np.rint(r.normal(8, 2, (2, 4096, 128))), 0, 15).astype(np.uint8)); a, c, p = q4k(b); print('normal, sigma 2 (ideal 3.05/4 = 76%)', a / b.size, c / b.size, p)
        for t, (n, _, bb, f) in T.items():
            assert f is None or sum(f) == bb, (n, sum(f), bb); f and fields(r.integers(0, 256, (512, bb), np.uint8), f)
        x = np.zeros(20000, np.uint8); x[7] = 1; print('constant', code(x, x * 0, 1))
        print('ok'); sys.exit()
    from concurrent.futures import ProcessPoolExecutor, as_completed
    bad = 0
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for f in as_completed({ex.submit(model, *m): m for m in M}):
            try: print(f.result(), flush=True)
            except Exception as e: bad += 1; print('FAILED', repr(e), flush=True)
    print('DONE' if not bad else f'{bad} FAILED')
