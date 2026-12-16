#!/usr/bin/env python3
"""
Phase 21 cross-model transfer encoder (AM21) for dense Qwen2/Qwen3 checkpoints.

Reuses the AM20 machinery unchanged (p18/p19/p20 cores, AM20 embed record rec_type=12,
search_unified_irls_gpu, write_cdf_matrix_v20) with FIXED AM20 settings and a generic
architecture mapping driven by config.json:

  - embed_tokens: AM20 rec 12 (dedup + B_emb=512 K_max=12 adaptive OLS-OMP + SortedGaps
    + causal ColChol bc=16 + superblock streaming 64-bit range coder).
  - per layer (MLP first, then attention), sliding bank W=6 of decoded matrices of previous
    layers + current layer, embed_even bank for deep layers (AM20: L>=14 of 24 -> depth frac),
    4 EMA ColChol covariances (decay 0.35, rows>=1024), IRLS for G / D.T / O.T (pen 23),
    L2-OLS for the rest (pen 18.5), K_max=10.
  - MLP DAG (fixed, most common AM20 per-layer plan): G -> D.T(G) -> U(D.T, G).
  - Full attention (AM20 full-attn mapping, GQA generalised): K, V, Q(K#GQA), O.T(V#GQA, Q).
  - LN chain (rec 7 / rec 0), small group (rec 10), exact-duplicate alias (rec 22, new).

The archive is self-contained: header carries config.json, tensor list, settings and LUTs.
Layer boundaries (rec 20) and per-node bank/cov flags (rec 21) are explicit, so the decoder
does not parse tensor names.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import math
import os
import resource
import struct
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS_DIR, bf16_u16_to_float, bf16_ulp_residual, cleanup, zigzag_encode  # noqa: E402
from p18_codec_core import build_emp_lut_f32, encode_rans_u8_bytes, sinkhorn_l1, write_joint_u16_rans  # noqa: E402
from p19_codec_core import write_small_group  # noqa: E402
from p20_codec_core import build_block_chol, update_running_cov, write_cdf_matrix_v20  # noqa: E402

enc20 = importlib.import_module("20_encode_archive")
search_unified_irls_gpu = enc20.search_unified_irls_gpu
write_tensor_record_header = enc20.write_tensor_record_header
write_parent_refs = enc20.write_parent_refs

AM20_EMBED_KEY = "model.language_model.embed_tokens.weight"
COV_KINDS = ("mlp_in", "mlp_out", "attn_in", "attn_out")

AM20_SETTINGS: Dict[str, Any] = {
    "window": 6,
    "cov_decay": 0.35,
    "cov_min_rows": 1024,
    "chol_bc": 16,
    "chol_reg": 5e-3,
    "emb_depth_frac": 14.0 / 24.0,
    "root_attn_emb": True,
    "k_max": 10,
    "pen_ht": 23.0,
    "pen_ols": 18.5,
    "ht_nodes": ["G", "D.T", "O.T"],
    "mlp_dag": [["G", []], ["D.T", ["G"]], ["U", ["D.T", "G"]]],
    "attn_dag": [["K", []], ["V", []], ["Q", ["K#GQA"]], ["O.T", ["V#GQA", "Q"]]],
    "ln_chain": ["input_layernorm.weight", "post_attention_layernorm.weight"],
}


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sha256_u16(u16: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(u16, dtype=np.uint16).tobytes()).hexdigest()


class _EmbedKeyAlias:
    """Lets the unchanged AM20 embed encoder read this model's embed_tokens."""

    def __init__(self, sf: Any, real_key: str):
        self.sf = sf
        self.real_key = real_key

    def get_slice(self, k: str):
        assert k == AM20_EMBED_KEY
        return self.sf.get_slice(self.real_key)


def gqa_repeat(f32: np.ndarray, n_kv: int, hd: int, rep: int) -> np.ndarray:
    D = f32.shape[1]
    return np.repeat(f32.reshape(n_kv, hd, D), rep, axis=0).reshape(n_kv * rep * hd, D)


def family_of(name: str) -> str:
    if name.endswith("embed_tokens.weight"):
        return "embed"
    if name == "lm_head.weight":
        return "lm_head"
    for t, fam in (("mlp.gate_proj.weight", "mlp_gate"), ("mlp.up_proj.weight", "mlp_up"), ("mlp.down_proj.weight", "mlp_down"),
                   ("q_proj.weight", "attn_q"), ("k_proj.weight", "attn_k"), ("v_proj.weight", "attn_v"), ("o_proj.weight", "attn_o")):
        if name.endswith(t):
            return fam
    if "layernorm" in name or name.endswith("norm.weight"):
        return "norms"
    if name.endswith(".bias"):
        return "bias"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "phase21")
    ap.add_argument("--tag", type=str, default=None, help="archive basename (default: model dir name)")
    ap.add_argument("--settings", type=str, default="{}", help="JSON overrides of AM20_SETTINGS (variants)")
    args = ap.parse_args()

    settings = dict(AM20_SETTINGS)
    settings.update(json.loads(args.settings))
    tag = args.tag or args.model_dir.name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arch_path = args.out_dir / f"{tag}.am21.bin"
    body_path = args.out_dir / f"{tag}.am21.body.tmp"
    stats_path = args.out_dir / f"{tag}.am21.enc_stats.json"
    assert not arch_path.exists(), f"refusing to overwrite {arch_path}"

    cfg = json.loads((args.model_dir / "config.json").read_text())
    st_path = args.model_dir / "model.safetensors"
    H = int(cfg["hidden_size"])
    L = int(cfg["num_hidden_layers"])
    n_h = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg.get("head_dim") or H // n_h)
    rep = n_h // n_kv
    emb_start = int(math.ceil(L * float(settings["emb_depth_frac"]) - 1e-9))
    W = int(settings["window"])
    ht_nodes = set(settings["ht_nodes"])

    t0 = time.time()
    device = "cuda"
    print(f"AM21 encode {tag}: H={H} L={L} heads={n_h}/{n_kv} hd={hd} emb_start={emb_start} settings={settings}", flush=True)

    ref_hashes: Dict[str, Any] = {}
    fam_tot: Dict[str, Dict[str, int]] = {}
    node_log: List[Dict[str, Any]] = []
    n_records = 0

    def add_fam(fam: str, n: int, b: int) -> None:
        d = fam_tot.setdefault(fam, {"count": 0, "n": 0, "enc_bytes": 0})
        d["count"] += 1
        d["n"] += n
        d["enc_bytes"] += b

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        all_keys = list(sf.keys())
        tensor_list = []
        for k in all_keys:
            s = sf.get_slice(k)
            assert str(s.get_dtype()) == "BF16", f"non-BF16 tensor {k}"
            tensor_list.append([k, list(s.get_shape())])

        def U(key: str) -> np.ndarray:
            return sf.get_tensor(key).view(torch.uint16).numpy().copy()

        def lp(l: int) -> str:
            return f"model.layers.{l}"

        # ---- LUTs (AM20 build_family_luts mapped to dense Qwen: mid layer) ----
        mid = L // 2

        def lut_from(res: np.ndarray) -> np.ndarray:
            sr, sc = sinkhorn_l1(np.maximum(np.abs(res), 1e-12), iters=4)
            return build_emp_lut_f32((res / (sr[:, None] * sc[None, :])).ravel()[::16])

        fd = bf16_u16_to_float(U(f"{lp(mid)}.mlp.down_proj.weight")).T.copy()
        fg = bf16_u16_to_float(U(f"{lp(mid)}.mlp.gate_proj.weight"))
        fu = bf16_u16_to_float(U(f"{lp(mid)}.mlp.up_proj.weight"))
        lut0 = lut_from(fd)
        X = np.stack([fd, fg], axis=-1)
        c = np.linalg.solve(np.einsum("rci,rcj->rij", X, X) + 1e-4 * np.eye(2)[None], np.einsum("rci,rc->ri", X, fu)[..., None])[..., 0]
        lut1 = lut_from(fu - np.einsum("rcs,rs->rc", X, c))
        fq = bf16_u16_to_float(U(f"{lp(mid)}.self_attn.q_proj.weight"))
        fk = gqa_repeat(bf16_u16_to_float(U(f"{lp(mid)}.self_attn.k_proj.weight")), n_kv, hd, rep)
        c2 = (fq * fk).sum(axis=1) / ((fk * fk).sum(axis=1) + 1e-4)
        lut2 = lut_from(fq - c2[:, None] * fk)
        luts = [lut0, lut1, lut2]
        del fd, fg, fu, X, fq, fk
        print(f"  LUTs built ({time.time()-t0:.1f}s)", flush=True)

        done = set()
        with open(body_path, "wb") as bf:
            # ---- 1. embed_tokens (unchanged AM20 rec 12) ----
            emb_key = "model.embed_tokens.weight"
            te = time.time()
            ref_tmp: Dict[str, Any] = {}
            eb, en, embed_even_u16 = enc20.encode_embed_omp_record_p20(bf, _EmbedKeyAlias(sf, emb_key), ref_tmp, device)
            # The unchanged AM20 record header carries the AM20 key name; meta["embed_key"] maps it to the real name.
            ref_hashes[emb_key] = ref_tmp[AM20_EMBED_KEY]
            n_records += 1
            add_fam("embed", en, eb)
            done.add(emb_key)
            node_log.append({"name": emb_key, "bytes": eb, "n": en, "bpw": eb * 8 / en, "sec": time.time() - te})
            print(f"  [embed] {eb*8/en:.5f} bpw ({eb:,} B) {time.time()-te:.0f}s RSS_peak={peak_rss_mb():.0f}MB", flush=True)
            emb_hash = ref_hashes[emb_key]["sha256"]

            # ---- 2. layers ----
            window: deque = deque(maxlen=W)
            covs = {k: np.zeros((H, H), dtype=np.float64) for k in COV_KINDS}
            cov_rows = {k: 0 for k in COV_KINDS}

            def chol_A(kind: str) -> Optional[np.ndarray]:
                thr, bc, reg = int(settings["cov_min_rows"]), int(settings["chol_bc"]), float(settings["chol_reg"])
                if kind == "attn_out":
                    if cov_rows["attn_out"] + cov_rows["mlp_out"] < thr:
                        return None
                    return build_block_chol(covs["attn_out"] + covs["mlp_out"], bc=bc, reg_mult=reg)
                if cov_rows[kind] < thr:
                    return None
                return build_block_chol(covs[kind], bc=bc, reg_mult=reg)

            for l in range(L):
                bf_pos = bf.tell()
                write_tensor_record_header(bf, "__layer__", (l,))
                bf.write(struct.pack("<B", 20))
                n_records += 1
                if l >= 1:
                    for k in COV_KINDS:
                        covs[k] *= float(settings["cov_decay"])
                win_mats = [m for lst in window for m in lst]
                cur_bank: List[np.ndarray] = []
                use_emb_layer = l >= emb_start
                layer_overhead = bf.tell() - bf_pos

                def emit(vname: str, real_name: str, node: str, u16: np.ndarray, pnames: List[str], pf32: List[np.ndarray],
                         lut_id: int, trans: bool, cov_kind: str, use_emb: bool, virtual: bool) -> np.ndarray:
                    nonlocal n_records
                    tn = time.time()
                    is_ht = node in ht_nodes
                    mats = ([embed_even_u16] if use_emb else []) + win_mats + cur_bank
                    ext = np.vstack(mats) if mats else None
                    A = chol_A(cov_kind)
                    bs = 32 if u16.shape[0] > 2048 else 16
                    k_arr, w_par, c_idx, c_pos, c_slots, c_coef = search_unified_irls_gpu(
                        u16, pf32, ext, block_size=bs, K_max=int(settings["k_max"]),
                        pen_bits=float(settings["pen_ht"] if is_ht else settings["pen_ols"]), use_whiten_irls=is_ht)
                    buf = io.BytesIO()
                    write_tensor_record_header(buf, vname, u16.shape)
                    flags = (1 if trans else 0) | (2 if use_emb else 0) | 4 | (16 if virtual else 0)
                    buf.write(struct.pack("<BBB", 21, flags, COV_KINDS.index(cov_kind)))
                    write_parent_refs(buf, pnames)
                    write_cdf_matrix_v20(buf, u16, pf32, ext, lut_id, luts[lut_id], bs, int(settings["k_max"]), k_arr, w_par,
                                         c_idx, c_pos, c_slots, c_coef, col_chol_A=A, bc=int(settings["chol_bc"]),
                                         use_het=True, fit_even_bias=False)
                    b = buf.getvalue()
                    bf.write(b)
                    n_records += 1
                    del ext, mats
                    f = bf16_u16_to_float(u16)
                    cur_bank.append(u16)
                    update_running_cov(covs[cov_kind], f, normalize_rows=True)
                    cov_rows[cov_kind] += u16.shape[0]
                    add_fam(family_of(real_name), u16.size, len(b))
                    node_log.append({"name": vname, "layer": l, "bytes": len(b), "n": int(u16.size), "bpw": len(b) * 8 / u16.size,
                                     "edges": int(len(c_idx)), "mean_k": float(np.mean(k_arr)), "chol": A is not None,
                                     "emb": use_emb, "sec": round(time.time() - tn, 2)})
                    return f

                # 2A. MLP (G, D.T, U)
                pm = f"{lp(l)}.mlp"
                m_names = {"G": f"{pm}.gate_proj.weight", "U": f"{pm}.up_proj.weight", "D.T": f"{pm}.down_proj.weight"}
                m_u = {"G": U(m_names["G"]), "U": U(m_names["U"]), "D.T": U(m_names["D.T"]).T.copy()}
                dec_f: Dict[str, np.ndarray] = {}
                for node, parents in settings["mlp_dag"]:
                    trans = node == "D.T"
                    real = m_u[node].T if trans else m_u[node]
                    ref_hashes[m_names[node]] = {"shape": list(real.shape), "sha256": sha256_u16(real)}
                    dec_f[node] = emit(m_names[node], m_names[node], node, m_u[node], [m_names[p] for p in parents],
                                       [dec_f[p] for p in parents], 1 if parents else 0, trans,
                                       "mlp_out" if node == "D.T" else "mlp_in", use_emb_layer, False)
                    done.add(m_names[node])
                del m_u, dec_f

                # 2B. Full attention (K, V, Q, O.T)
                pa = f"{lp(l)}.self_attn"
                a_names = {"K": f"{pa}.k_proj.weight", "V": f"{pa}.v_proj.weight", "Q": f"{pa}.q_proj.weight", "O.T": f"{pa}.o_proj.weight"}
                a_u = {"K": U(a_names["K"]), "V": U(a_names["V"]), "Q": U(a_names["Q"]), "O.T": U(a_names["O.T"]).T.copy()}
                dec_a: Dict[str, np.ndarray] = {}
                root = (l == 0) and bool(settings["root_attn_emb"])
                for node, parents in settings["attn_dag"]:
                    trans = node == "O.T"
                    real = a_u[node].T if trans else a_u[node]
                    ref_hashes[a_names[node]] = {"shape": list(real.shape), "sha256": sha256_u16(real)}
                    pnames, pf = [], []
                    for p in parents:
                        if p.endswith("#GQA"):
                            pnames.append(a_names[p[:-4]] + "#GQA")
                            pf.append(gqa_repeat(dec_a[p[:-4]], n_kv, hd, rep))
                        else:
                            pnames.append(a_names[p])
                            pf.append(dec_a[p])
                    use_emb = (use_emb_layer and node == "O.T") or (root and node in ("K", "V", "Q"))
                    dec_a[node] = emit(a_names[node], a_names[node], node, a_u[node], pnames, pf, 2 if parents else 0, trans,
                                       "attn_out" if node == "O.T" else "attn_in", use_emb, False)
                    done.add(a_names[node])
                del a_u, dec_a
                window.append(cur_bank)
                lb = sum(x["bytes"] for x in node_log if x.get("layer") == l)
                ln = sum(x["n"] for x in node_log if x.get("layer") == l)
                print(f"  [layer {l}] {lb*8/ln:.5f} bpw  {time.time()-t0:.0f}s  RSS_peak={peak_rss_mb():.0f}MB", flush=True)
                fam_tot.setdefault("layer_markers", {"count": 0, "n": 0, "enc_bytes": 0})["enc_bytes"] += layer_overhead

            del window, covs, embed_even_u16
            cleanup()

            # ---- 3. remaining tensors: alias / LN chain / generic large / small group ----
            prev_ln: Dict[str, Tuple[str, np.ndarray]] = {}
            small_items: List[Tuple[str, np.ndarray]] = []
            alias_sources: List[str] = []
            for k in all_keys:
                if k in done:
                    continue
                u = U(k)
                h = sha256_u16(u)
                ref_hashes[k] = {"shape": list(u.shape), "sha256": h}
                fam = family_of(k)
                if h == emb_hash and list(u.shape) == ref_hashes[emb_key]["shape"]:
                    p0 = bf.tell()
                    write_tensor_record_header(bf, k, u.shape)
                    bf.write(struct.pack("<B", 22))
                    write_parent_refs(bf, [emb_key])
                    n_records += 1
                    alias_sources.append(emb_key)
                    add_fam(fam + "_alias", u.size, bf.tell() - p0)
                    continue
                ln_type = next((t for t in settings["ln_chain"] if k.endswith(t)), None)
                if ln_type is not None and ln_type in prev_ln and prev_ln[ln_type][1].shape == u.shape:
                    zz = zigzag_encode(bf16_ulp_residual(u, prev_ln[ln_type][1]).ravel())
                    if zz.max() < 256:
                        p0 = bf.tell()
                        write_tensor_record_header(bf, k, u.shape)
                        bf.write(struct.pack("<B", 7))
                        write_parent_refs(bf, [prev_ln[ln_type][0]])
                        bf.write(encode_rans_u8_bytes(zz.astype(np.uint8)))
                        n_records += 1
                        add_fam(fam, u.size, bf.tell() - p0)
                        prev_ln[ln_type] = (k, u)
                        continue
                if u.ndim == 2 and u.size >= 131_072:
                    raise NotImplementedError(f"unmapped large tensor {k} {u.shape}")
                if ln_type is not None:
                    p0 = bf.tell()
                    write_tensor_record_header(bf, k, u.shape)
                    bf.write(struct.pack("<B", 0))
                    write_joint_u16_rans(bf, u)
                    n_records += 1
                    add_fam(fam, u.size, bf.tell() - p0)
                    prev_ln[ln_type] = (k, u)
                else:
                    small_items.append((k, u))
            if small_items:
                p0 = bf.tell()
                write_tensor_record_header(bf, "__small_group__", (0,))
                bf.write(struct.pack("<B", 10))
                write_small_group(bf, small_items)
                n_records += 1
                gb = bf.tell() - p0
                tot = sum(u.size for _, u in small_items)
                for k, u in small_items:
                    add_fam(family_of(k), u.size, round(gb * u.size / tot))

    meta = {
        "format": "AM21",
        "source_model": tag,
        "config": cfg,
        "tensors": tensor_list,
        "settings": settings,
        "derived": {"hidden": H, "layers": L, "n_heads": n_h, "n_kv": n_kv, "head_dim": hd, "gqa_rep": rep, "emb_start": emb_start},
        "alias_sources": sorted(set(alias_sources)),
        "embed_key": "model.embed_tokens.weight",
    }
    meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    with open(arch_path, "wb") as out:
        out.write(b"AM21")
        out.write(struct.pack("<I", len(meta_b)))
        out.write(meta_b)
        out.write(struct.pack("<IB", n_records, len(luts)))
        for ly in luts:
            out.write(ly.astype(np.float32).tobytes())
        hdr_bytes = out.tell()
        with open(body_path, "rb") as bfr:
            while True:
                ch = bfr.read(1 << 20)
                if not ch:
                    break
                out.write(ch)
    os.remove(body_path)

    arch_bytes = os.path.getsize(arch_path)
    tot_w = sum(int(np.prod(s)) for _, s in tensor_list)
    enc_s = time.time() - t0
    assert len(ref_hashes) == len(tensor_list)
    with open(args.out_dir / f"{tag}.am21.enc_ref_sha256.json", "w") as fp:
        json.dump(ref_hashes, fp, indent=1)
    out = {
        "tag": tag,
        "archive": str(arch_path),
        "archive_bytes": arch_bytes,
        "header_bytes_incl_meta_luts": hdr_bytes,
        "raw_bytes": tot_w * 2,
        "total_weights": tot_w,
        "n_tensors": len(tensor_list),
        "bpw": arch_bytes * 8 / tot_w,
        "savings_pct": (1 - arch_bytes / (2 * tot_w)) * 100,
        "encode_time_s": round(enc_s, 1),
        "encode_peak_rss_mb": round(peak_rss_mb(), 1),
        "encode_peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "settings": settings,
        "families": {k: dict(v, bpw=(v["enc_bytes"] * 8 / v["n"] if v["n"] else None)) for k, v in fam_tot.items()},
        "nodes": node_log,
    }
    with open(stats_path, "w") as fp:
        json.dump(out, fp, indent=1)
    print(f"\nAM21 {tag}: {arch_bytes:,} B, {out['bpw']:.5f} bpw, {out['savings_pct']:.3f}% saved, "
          f"{n_records} records, encode {enc_s:.0f}s, peak RSS {out['encode_peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
