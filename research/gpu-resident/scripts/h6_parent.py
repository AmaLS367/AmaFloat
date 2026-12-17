"""H6: same-index parent prediction inside fused GEMVs (U|G, G|U, Q|K, K|Q via GQA head map).
Ideal bits (AM20 z-CDF model). mu = c_i * parent_ij (per-row LS, fp16 c), sigma = Sinkhorn(|res|),
optionally het: sigma *= (eps + |parent|/rowmean)^beta fitted."""
import sys, re, json, numpy as np, torch, importlib
sys.path.insert(0, '/home/ama/Coding_projects/wip/AmaFloat/research/interlayer-bf16/scripts')
ab = importlib.import_module('22_gpu_ablation')
from safetensors import safe_open
path, layers = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
cfg = json.load(open(path.rsplit('/', 1)[0] + '/config.json'))
cfg = cfg.get('text_config', cfg)
nh, nkv, hd = cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg.get('head_dim') or cfg['hidden_size'] // cfg['num_attention_heads']
f = safe_open(path, 'pt')
def u16(nm): return f.get_tensor(nm).view(torch.int16).numpy().view(np.uint16)
def f32(u): return (u.astype(np.uint32) << 16).view(np.float32)
def code(t_u, par):
    w = f32(t_u)
    base_sig, side = ab.scale_sigma(np.abs(w))
    b0 = ab.bits_model(t_u, np.zeros_like(w), base_sig) + side
    p = par.astype(np.float64)
    c = ((w * p).sum(1) / np.maximum((p * p).sum(1), 1e-30)).astype(np.float16).astype(np.float32)
    mu = (c[:, None] * par).astype(np.float32)
    sig, side = ab.scale_sigma(np.abs(w - mu))
    b1 = ab.bits_model(t_u, mu, sig) + side + 16 * w.shape[0]
    # het on |parent|
    a = np.abs(par) / np.maximum(np.abs(par).mean(1, keepdims=True), 1e-12)
    best = b1
    for beta in (0.1, 0.2, 0.3):
        s2 = sig * np.power(0.1 + a, beta).astype(np.float32)
        best = min(best, ab.bits_model(t_u, mu, s2) + side + 16 * w.shape[0] + 16)
    return b0 / w.size, b1 / w.size, best / w.size
pre = [k for k in f.keys() if re.search(r'layers\.0\.', k)][0].split('layers.0.')[0]
res = {}
for L in layers:
    p = f"{pre}layers.{L}."
    names = set(f.keys())
    g, uu = p + 'mlp.gate_proj.weight', p + 'mlp.up_proj.weight'
    if g in names:
        G, U = u16(g), u16(uu)
        for tag, t, par in (('U|G', U, f32(G)), ('G|U', G, f32(U))):
            res.setdefault(tag, []).append(code(t, par))
    q, k = p + 'self_attn.q_proj.weight', p + 'self_attn.k_proj.weight'
    if q in names and f.get_slice(q).get_shape()[0] == nh * hd:
        Q, K = u16(q), u16(k)
        grp = nh // nkv
        kidx = np.repeat(np.arange(nkv), grp)  # q head -> kv head
        Kexp = f32(K).reshape(nkv, hd, -1)[kidx].reshape(nh * hd, -1)
        res.setdefault('Q|K', []).append(code(Q, Kexp))
        # K|Q: parent = mean of the group's q heads
        Qm = f32(Q).reshape(nkv, grp, hd, -1).mean(1).reshape(nkv * hd, -1)
        res.setdefault('K|Qmean', []).append(code(K, Qm))
print(path.split('/')[-2], 'layers', layers)
for tag, v in res.items():
    v = np.array(v).mean(0)
    print(f"  {tag:8s} scale-only {v[0]:.4f}  +parent {v[1]:.4f} ({v[1]-v[0]:+.4f})  +het {v[2]:.4f} ({v[2]-v[0]:+.4f})")
