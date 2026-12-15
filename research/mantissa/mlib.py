# Shared helpers for the BF16 mantissa study.
# BF16 = s:1 | e:8 | m:7.  All analysis works on raw uint16 words.
import json, os, re, struct
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(ROOT, "..", ".."))
MODELS = {
    "Qwen3-0.6B": os.path.join(REPO, "models/qwen3-0.6b/model.safetensors"),
    "Qwen3.5-0.8B": os.path.join(REPO, "models/qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"),
}
NM = 128  # mantissa alphabet


def open_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    return hdr, mm, 8 + n


def tensors(model, min_numel=0, only_bf16=True):
    """Yield (name, shape, uint16 array [rows, cols]) in file order."""
    hdr, mm, base = open_st(MODELS[model])
    for name, v in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        if only_bf16 and v["dtype"] != "BF16":
            continue
        shape = v["shape"]
        numel = int(np.prod(shape)) if shape else 1
        if numel < min_numel:
            continue
        a, b = v["data_offsets"]
        w = mm[base + a: base + b].view(np.uint16)
        cols = shape[-1] if len(shape) >= 1 else 1
        if len(shape) == 3 and shape[1] == 1:  # conv1d [C,1,K]
            cols = shape[-1]
        yield name, shape, w.reshape(-1, cols)


def category(name):
    n = name
    if "visual" in n:
        return "visual"
    if "embed_tokens" in n:
        return "embed"
    if "lm_head" in n:
        return "lm_head"
    if n.startswith("mtp."):
        return "mtp"
    for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if k in n:
            return "attn_" + k[0]
    for k in ("gate_proj", "up_proj", "down_proj"):
        if k in n:
            return "mlp_" + k.split("_")[0]
    if "linear_attn" in n:
        if "in_proj_qkv" in n:
            return "la_qkv"
        if "in_proj_z" in n:
            return "la_z"
        if "out_proj" in n:
            return "la_out"
        return "la_other"
    return "other"


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def split(w):
    w = np.asarray(w)
    return (w >> 15).astype(np.uint8), ((w >> 7) & 0xFF).astype(np.uint8), (w & 0x7F).astype(np.uint8)


def to_f32(w):
    return (np.asarray(w).astype(np.uint32) << 16).view(np.float32)


def from_f32_rne(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


# ---------- entropy estimators ----------

def H(counts):
    c = np.asarray(counts, np.float64).ravel()
    s = c.sum()
    if s == 0:
        return 0.0
    p = c[c > 0] / s
    return float(-(p * np.log2(p)).sum())


def joint(ctx, sym, nctx, nsym=NM):
    return np.bincount(ctx.astype(np.int64) * nsym + sym.astype(np.int64),
                       minlength=nctx * nsym).reshape(nctx, nsym).astype(np.float64)


def h_plugin(ctx, sym, nctx, nsym=NM):
    """In-sample H(sym|ctx) (biased low for big contexts)."""
    j = joint(ctx, sym, nctx, nsym)
    s = j.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(j > 0, np.log2(j / s), 0.0)
    return float(-(j * lp).sum() / j.sum())


def h_heldout(ctx, sym, nctx, fold, nsym=NM, alpha=0.5):
    """2-fold cross-entropy: counts from one fold (KT-smoothed) score the other."""
    tot = 0.0
    n = 0
    for f in (0, 1):
        tr = fold == f
        te = ~tr
        j = joint(ctx[tr], sym[tr], nctx, nsym) + alpha
        lp = np.log2(j / j.sum(1, keepdims=True))
        tot += -lp[ctx[te].astype(np.int64), sym[te].astype(np.int64)].sum()
        n += int(te.sum())
    return float(tot / n)


def h_adaptive(ctx, sym, nctx, nsym=NM, alpha=0.5):
    """Prequential (sequential KT) code length per symbol = what an adaptive
    arithmetic coder pays, model cost included. Exact, order = array order."""
    from mstat import kt_sequential
    return kt_sequential(ctx.astype(np.int64), sym.astype(np.int64), nctx, nsym, alpha)
