# Exp 7: two structural hypotheses beyond local context.
#  A) low-rank prediction: W ~ U_k S_k V_k^T (k components stored as bf16 metadata);
#     code the residual in the order-preserving integer domain. Does removing global
#     linear structure make the remaining bits (exponent + mantissa) cheaper?
#  B) related model: Qwen3-0.6B (instruct) given Qwen3-0.6B-Base, same positions.
#     Real bit-exact adaptive coding of instruct mantissas with base mantissa as context.
import json, os, sys, time
import numpy as np
from mlib import tensors, split, category, layer_of, h_heldout, to_f32, from_f32_rne, MODELS, REPO
from exp3_predictors import ord16, cost
from exp4_realcode import code

MODELS["Qwen3-0.6B-Base"] = os.path.join(REPO, "models/qwen3-0.6b-base/model.safetensors")


def lowrank(model, f):
    for name, shape, w in tensors(model, 65536):
        cat = category(name)
        L = layer_of(name)
        if L < 0 or L % 6 != 0 or cat in ("embed", "lm_head", "visual", "mtp"):
            continue
        w = np.asarray(w)
        R, C = w.shape
        x = to_f32(w)
        U, S, Vt = np.linalg.svd(x, full_matrices=False)
        fold = np.broadcast_to((np.arange(R) % 2)[:, None], (R, C)).ravel()
        row = {"model": model, "tensor": name, "cat": cat, "n": int(R * C),
               "energy_top": {str(k): float((S[:k] ** 2).sum() / (S ** 2).sum()) for k in (1, 4, 16, 64, 256)}}
        s_, e_, m_ = split(w)
        se = (w.ravel() >> 7).astype(np.int64)
        ei = e_.ravel().astype(np.int64); mi = m_.ravel().astype(np.int64)
        sig = float(x.std())
        for k in (0, 1, 4, 16, 64, 256):
            if k == 0:
                pf = np.zeros(R * C, np.float32)
            else:
                Uk = to_f32(from_f32_rne(U[:, :k] * S[:k]))  # metadata stored as bf16
                Vk = to_f32(from_f32_rne(Vt[:k]))
                pf = (Uk @ Vk).ravel()
            # prediction used as CONTEXT (lossless): bucketed value -> sign+exponent,
            # then mantissa | (exponent, where the prediction falls relative to this binade)
            pq = (np.clip(np.round(pf / sig * 4), -24, 23) + 24).astype(np.int64)
            pb = from_f32_rne(pf)
            pe = ((pb >> 7) & 0xFF).astype(np.int64)
            pm = np.where(pe == ei, (pb & 0x7F).astype(np.int64) >> 4, np.where(pe < ei, 8, 9))
            h_se = h_heldout(pq, se, 48, fold, nsym=512)
            h_m = h_heldout(ei * 10 + pm, mi, 2560, fold)
            meta = k * (R + C) * 16 / (R * C)
            row[f"k{k}"] = {"se_bits": h_se, "m_bits": h_m, "meta_bits": meta, "total": h_se + h_m + meta,
                            "resid_std_ratio": float(np.std(x.ravel() - pf) / sig)}
        f.write(json.dumps(row) + "\n"); f.flush()
        print(name, {k: (round(v["total"], 3), round(v["m_bits"], 4)) for k, v in row.items() if k.startswith("k")}, flush=True)


def delta(f):
    base = {n: w for n, s, w in tensors("Qwen3-0.6B-Base", 1)}
    tot = {"n": 0, "raw": 0, "adE": 0, "adE_base": 0}
    for name, shape, w in tensors("Qwen3-0.6B", 1):
        if name not in base or category(name) == "lm_head":
            continue
        a = np.asarray(base[name]).ravel(); b = np.asarray(w).ravel()
        if b.size > 8 << 20:  # embeddings: middle 8M weights (memory)
            o = b.size // 2 - (4 << 20)
            a = np.ascontiguousarray(a[o:o + (8 << 20)]); b = np.ascontiguousarray(b[o:o + (8 << 20)])
        n = b.size
        sa, ea, ma = split(a); sb, eb, mb = split(b)
        same_se = (a >> 7) == (b >> 7)
        row = {"tensor": name, "cat": category(name), "n": int(n),
               "identical_words": float((a == b).mean()),
               "same_sign_exp": float(same_se.mean()),
               "same_mant_given_same_se": float((ma == mb)[same_se].mean()) if same_se.any() else 0.0,
               "corr_val": float(np.corrcoef(to_f32(a), to_f32(b))[0, 1]) if n > 1 else 1.0}
        if n >= 4096:
            mbi = mb.astype(np.int64); ebi = eb.astype(np.int64)
            ctx_b = np.where(same_se, ma.astype(np.int64), 128 + ebi)  # base mantissa if same (s,e)
            bits_e, ok1 = code(ebi, mbi, 256)
            bits_b, ok2 = code(ctx_b, mbi, 384)
            row.update({"adE": bits_e / n, "adE_base": bits_b / n, "ok": ok1 and ok2,
                        "absdiff_ord_le1": float((np.abs(ord16(a) - ord16(b)) <= 1).mean())})
            tot["adE"] += bits_e; tot["adE_base"] += bits_b
        else:
            tot["adE"] += 7 * n; tot["adE_base"] += 7 * n
        tot["n"] += n; tot["raw"] += 7 * n
        f.write(json.dumps(row) + "\n"); f.flush()
    tot["bpw"] = {k: tot[k] / tot["n"] for k in ("raw", "adE", "adE_base")}
    f.write(json.dumps({"TOTAL": tot}) + "\n")
    print(tot["bpw"])


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "lowrank":
        lowrank(sys.argv[2], open(sys.argv[3], "w"))
    else:
        delta(open(sys.argv[2], "w"))
