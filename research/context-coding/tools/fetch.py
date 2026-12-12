# Range-fetch a sample of 2D BF16 tensors from HF repos -> .npy (uint16)
import sys, json, struct, re, os, urllib.request, numpy as np
OUT = os.environ.get('AMAF_CTX_DIR', os.path.expanduser('~/.cache/amaf-ctx')) + '/data'
CAP = 8_000_000  # weights per tensor
def get(url, a=None, b=None):
    req = urllib.request.Request(url, headers={'User-Agent': 'amaf-research'})
    if a is not None: req.add_header('Range', f'bytes={a}-{b}')
    for _ in range(5):
        try: return urllib.request.urlopen(req, timeout=120).read()
        except Exception as e: err = e
    raise err
def header(url):
    n = struct.unpack('<Q', get(url, 0, 7))[0]
    return json.loads(get(url, 8, 8 + n - 1)), 8 + n
def files(repo):
    base = f'https://huggingface.co/{repo}/resolve/main/'
    d = json.loads(get(f'https://huggingface.co/api/models/{repo}'))
    return [base + s['rfilename'] for s in d['siblings'] if s['rfilename'].endswith('.safetensors')]
def layer_of(k):
    m = re.search(r'layers\.(\d+)\.', k); return int(m.group(1)) if m else None
def main(repo, nlayers, layers=None, expert_max=None):
    name = repo.split('/')[1]; od = f'{OUT}/{name}'; os.makedirs(od, exist_ok=True)
    fl = files(repo)
    hdrs = [(u,) + header(u) for u in fl] if len(fl) < 40 else None
    allk = [(u, k, v, base) for u, h, base in hdrs for k, v in h.items() if k != '__metadata__']
    L = max(layer_of(k) or 0 for _, k, _, _ in allk) + 1
    sel = layers or sorted({0, L // 3, 2 * L // 3, L - 1})
    print(name, 'layers', L, 'sel', sel, flush=True)
    for u, k, v, base in allk:
        if v['dtype'] != 'BF16' or len(v['shape']) not in (2, 3): continue
        li = layer_of(k)
        if li is not None and li not in sel: continue
        if 'vision' in k or 'audio' in k or 'mtp' in k: continue
        if expert_max is not None:
            m = re.search(r'experts\.(\d+)\.', k)
            if m and int(m.group(1)) >= expert_max: continue
        shape = v['shape']
        if len(shape) == 3: shape = [shape[1] * 1, shape[2]]; v = dict(v); v['data_offsets'] = [v['data_offsets'][0], v['data_offsets'][0] + shape[0]*shape[1]*2]  # first expert only
        R, C = shape
        if R * C < 200_000: continue
        fn = f'{od}/{k}.npy'
        if os.path.exists(fn): continue
        a, b = v['data_offsets']
        if R * C <= CAP:
            raw = get(u, base + a, base + b - 1); arr = np.frombuffer(raw, np.uint16).reshape(R, C)
        else:  # 4 separated contiguous row chunks
            rows = CAP // C // 4; parts = []
            for i in range(4):
                r0 = (R - rows) * i // 3
                raw = get(u, base + a + r0 * C * 2, base + a + (r0 + rows) * C * 2 - 1)
                parts.append(np.frombuffer(raw, np.uint16).reshape(rows, C))
            arr = np.concatenate(parts)
        np.save(fn, arr); print(' ', k, shape, '->', arr.shape, flush=True)
if __name__ == '__main__':
    repo = sys.argv[1]; em = int(sys.argv[2]) if len(sys.argv) > 2 else None
    main(repo, 4, expert_max=em)
