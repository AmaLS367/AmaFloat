#!/usr/bin/env python3
"""
Phase 21b: AM21 encoder generalised to non-Qwen layouts (same archive format, same decoder).

Identical AM20 coding tools and fixed settings as 21_encode_archive.py; adds layout discovery:
  - layer prefix: model.layers.N / model.language_model.layers.N
  - MLP: mlp.{gate,up,down}_proj | feed_forward.{w1,w3,w2}   (G -> D.T(G) -> U(D.T,G))
  - operator: self_attn.{q,k,v,o}_proj (GQA params per layer from shapes, stored in the parent ref)
              | conv.{in_proj,out_proj} (LFM short-conv block: CI, CO.T, no parents)
  - extra embedding-like tensors (untied lm_head) -> AM20 embed record (rec 12)
  - exact duplicates of embed -> alias (rec 22)
  - other large 2D tensors -> standalone AM20 rec-21 node without bank / cov (self-dictionary OMP)
  - GPU-memory-safe row-batched copy of search_unified_irls_gpu (search only; does not change format)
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
from common import bf16_u16_to_float, bf16_ulp_residual, cleanup, zigzag_encode  # noqa: E402
from p18_codec_core import build_emp_lut_f32, encode_rans_u8_bytes, sinkhorn_l1, write_joint_u16_rans  # noqa: E402
from p19_codec_core import write_small_group  # noqa: E402
from p20_codec_core import build_block_chol, update_running_cov, write_cdf_matrix_v20  # noqa: E402

enc20 = importlib.import_module("20_encode_archive")
enc21 = importlib.import_module("21_encode_archive")
write_tensor_record_header = enc20.write_tensor_record_header
write_parent_refs = enc20.write_parent_refs
AM20_SETTINGS = dict(enc21.AM20_SETTINGS)
AM20_SETTINGS["conv_dag"] = [["CI", []], ["CO.T", []]]
AM20_SETTINGS["ht_nodes"] = ["G", "D.T", "O.T", "CO.T"]
AM20_SETTINGS["search_row_batch"] = 1024
AM20_SETTINGS["search_pool_chunk"] = 8192
COV_KINDS = enc21.COV_KINDS
AM20_EMBED_KEY = enc21.AM20_EMBED_KEY


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def sha256_u16(u16: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(u16, dtype=np.uint16).tobytes()).hexdigest()


def search_batched(target_u16, parent_f32s, ext_bank_u16, block_size=32, K_max=10, pen_bits=25.0,
                   use_whiten_irls=True, row_batch=1024, pool_chunk=8192):
    """Row-batched copy of AM20 search_unified_irls_gpu (same per-row math, bounded GPU memory)."""
    from p18_codec_core import sinkhorn_l1 as _sk
    N, D = target_u16.shape
    S = len(parent_f32s)
    M = 0 if ext_bank_u16 is None else ext_bank_u16.shape[0]
    pool_u16 = np.vstack([ext_bank_u16, target_u16]) if ext_bank_u16 is not None else target_u16
    P = M + N
    dev = "cuda"
    tgt_f32 = bf16_u16_to_float(target_u16)
    if use_whiten_irls:
        _, col_s = _sk(np.maximum(np.abs(tgt_f32), 1e-12), iters=3)
        inv_c = torch.from_numpy((1.0 / np.maximum(col_s, 1e-6)).astype(np.float32)).to(dev)
    else:
        inv_c = torch.ones(D, dtype=torch.float32, device=dev)
    xn = torch.empty((P, D), dtype=torch.float16, device=dev)
    for c0 in range(0, P, 8192):
        c1 = min(c0 + 8192, P)
        xc = torch.from_numpy(bf16_u16_to_float(pool_u16[c0:c1])).to(dev) * inv_c
        xn[c0:c1] = (xc / torch.clamp(torch.linalg.norm(xc, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
        del xc
    k_all = np.zeros(N, dtype=np.uint8)
    w_par_raw = np.zeros((N, S), dtype=np.float32) if S > 0 else None
    per_row: List[Tuple[np.ndarray, np.ndarray]] = [None] * N  # type: ignore
    mult = D if use_whiten_irls else 0.5 * D
    eye = lambda k: 1e-4 * torch.eye(k, device=dev)[None]  # noqa: E731
    for r0 in range(0, N, row_batch):
        r1 = min(r0 + row_batch, N)
        nb = r1 - r0
        tgt = torch.from_numpy(tgt_f32[r0:r1]).to(dev) * inv_c
        Xc = torch.stack([torch.from_numpy(p[r0:r1]).to(dev) * inv_c for p in parent_f32s], dim=-1) if S > 0 else None
        if S > 0:
            w0 = torch.linalg.solve(torch.einsum("rci,rcj->rij", Xc, Xc) + eye(S), torch.einsum("rci,rc->ri", Xc, tgt).unsqueeze(-1)).squeeze(-1)
            res = tgt - torch.einsum("rcs,rs->rc", Xc, w0)
            w_hist = [np.clip(np.nan_to_num(w0.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)]
        else:
            res = tgt.clone()
            w_hist = [np.zeros((nb, 0), dtype=np.float32)]
        err = [res.abs().mean(dim=1).cpu().numpy() if use_whiten_irls else (res * res).sum(dim=1).cpu().numpy()]
        chosen: List[torch.Tensor] = []
        rows_g = np.arange(r0, r1)
        blk = torch.from_numpy(M + (rows_g // block_size) * block_size).to(dev)
        first = torch.from_numpy(rows_g < block_size).to(dev) if M == 0 else None
        for k in range(1, K_max + 1):
            if use_whiten_irls:
                rs = torch.clamp(res.abs().mean(dim=1, keepdim=True), min=1e-6)
                rr = torch.clamp(res / rs, -4.0, 4.0)
                rn = (rr / torch.clamp(torch.linalg.norm(rr, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
            else:
                rn = (res / torch.clamp(torch.linalg.norm(res, dim=1, keepdim=True), min=1e-8)).to(torch.float16)
            bv = torch.full((nb,), -2.0, device=dev)
            bi = torch.zeros((nb,), dtype=torch.long, device=dev)
            for p0 in range(0, P, pool_chunk):
                p1 = min(p0 + pool_chunk, P)
                sim = (rn @ xn[p0:p1].T).abs().float()
                cid = torch.arange(p0, p1, device=dev).unsqueeze(0)
                sim.masked_fill_(cid >= blk.unsqueeze(1), -1.0)
                for prev in chosen:
                    m = (prev >= p0) & (prev < p1)
                    if m.any():
                        sim[m, prev[m] - p0] = -1.0
                v, idx = sim.max(dim=1)
                bt = v > bv
                bv = torch.where(bt, v, bv)
                bi = torch.where(bt, idx + p0, bi)
                del sim, cid
            chosen.append(bi)
            parts = [Xc] if S > 0 else []
            for it in chosen:
                parts.append((torch.from_numpy(bf16_u16_to_float(pool_u16[it.cpu().numpy()])).to(dev) * inv_c).unsqueeze(-1))
            Xw = torch.cat(parts, dim=-1)
            Kt = S + k
            w = torch.linalg.solve(torch.einsum("nci,ncj->nij", Xw, Xw) + eye(Kt), torch.einsum("nci,nc->ni", Xw, tgt).unsqueeze(-1)).squeeze(-1)
            res = tgt - torch.einsum("ncs,ns->nc", Xw, w)
            if use_whiten_irls:
                for _ in range(2):
                    rs = torch.clamp(res.abs().mean(dim=1, keepdim=True), min=1e-6)
                    wt = 1.0 / (res.abs() / rs + 0.5)
                    Xwt = Xw * wt.unsqueeze(-1)
                    w = torch.linalg.solve(torch.einsum("nci,ncj->nij", Xwt, Xw) + eye(Kt), torch.einsum("nci,nc->ni", Xwt, tgt).unsqueeze(-1)).squeeze(-1)
                    res = tgt - torch.einsum("ncs,ns->nc", Xw, w)
                    del Xwt, wt
            if first is not None and bool(first.any()):
                base = tgt if S == 0 else tgt - torch.einsum("rcs,rs->rc", Xc, w0)
                res[first] = base[first]
            err.append(res.abs().mean(dim=1).cpu().numpy() if use_whiten_irls else (res * res).sum(dim=1).cpu().numpy())
            w_hist.append(np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0))
            del Xw, parts
        idx_all = np.stack([c.cpu().numpy() for c in chosen], axis=1).astype(np.int32)
        scores = np.stack([mult * np.log2(np.maximum(err[k], 1e-12)) + k * pen_bits for k in range(K_max + 1)], axis=1)
        if M == 0:
            scores[rows_g < block_size, 1:] = 1e18
        kb = np.argmin(scores, axis=1).astype(np.uint8)
        k_all[r0:r1] = kb
        for j in range(nb):
            kr = int(kb[j])
            if S > 0:
                w_par_raw[r0 + j] = w_hist[kr][j, :S]
            if kr > 0:
                per_row[r0 + j] = (idx_all[j, :kr], w_hist[kr][j, S:S + kr])
        del tgt, Xc, res, chosen
    del xn, pool_u16
    torch.cuda.empty_cache()
    ai, ap, as_, ac = [], [], [], []
    for r in range(N):
        kr = int(k_all[r])
        if kr > 0:
            ai.append(per_row[r][0]); ap.append(np.full(kr, M + r, dtype=np.int32))
            as_.append(np.arange(kr, dtype=np.uint8)); ac.append(per_row[r][1])
    cat = lambda L_, dt: np.concatenate(L_) if L_ else np.zeros(0, dtype=dt)  # noqa: E731
    return k_all, w_par_raw, cat(ai, np.int32), cat(ap, np.int32), cat(as_, np.uint8), cat(ac, np.float32)


def family_of(name: str) -> str:
    f = enc21.family_of(name)
    if f != "other":
        return f
    for t, fam in (("feed_forward.w1.weight", "mlp_gate"), ("feed_forward.w3.weight", "mlp_up"), ("feed_forward.w2.weight", "mlp_down"),
                   ("conv.in_proj.weight", "conv_in"), ("conv.out_proj.weight", "conv_out")):
        if name.endswith(t):
            return fam
    if name.endswith("norm.weight"):
        return "norms"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--settings", type=str, default="{}")
    args = ap.parse_args()
    settings = dict(AM20_SETTINGS)
    settings.update(json.loads(args.settings))
    tag = args.tag or args.model_dir.name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arch_path = args.out_dir / f"{tag}.am21.bin"
    body_path = args.out_dir / f"{tag}.am21.body.tmp"
    assert not arch_path.exists(), f"refusing to overwrite {arch_path}"
    cfg = json.loads((args.model_dir / "config.json").read_text())
    tcfg = cfg.get("text_config", cfg)
    st_path = args.model_dir / "model.safetensors"
    W = int(settings["window"])
    ht_nodes = set(settings["ht_nodes"])
    t0 = time.time()
    device = "cuda"
    ref_hashes: Dict[str, Any] = {}
    fam_tot: Dict[str, Dict[str, int]] = {}
    node_log: List[Dict[str, Any]] = []
    n_records = 0
    rec12_names: List[str] = []

    def add_fam(fam, n, b):
        d = fam_tot.setdefault(fam, {"count": 0, "n": 0, "enc_bytes": 0})
        d["count"] += 1; d["n"] += n; d["enc_bytes"] += b

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        all_keys = list(sf.keys())
        kset = set(all_keys)
        shapes = {}
        tensor_list = []
        for k in all_keys:
            s = sf.get_slice(k)
            assert str(s.get_dtype()) == "BF16", f"non-BF16 tensor {k}"
            shapes[k] = list(s.get_shape())
            tensor_list.append([k, shapes[k]])

        def U(key):
            return sf.get_tensor(key).view(torch.uint16).numpy().copy()

        # ---- layout discovery ----
        lpre = next(p for p in ("model.layers.", "model.language_model.layers.") if any(k.startswith(p) for k in all_keys))
        emb_key = next(k for k in all_keys if k.endswith("embed_tokens.weight") and len(shapes[k]) == 2)
        H = shapes[emb_key][1]
        L = 1 + max(int(k[len(lpre):].split(".")[0]) for k in all_keys if k.startswith(lpre))
        hd_cfg = tcfg.get("head_dim")

        def layer_plan(l):
            p = f"{lpre}{l}."
            mlp = None
            for g, u, d in (("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"), ("feed_forward.w1", "feed_forward.w3", "feed_forward.w2")):
                if p + g + ".weight" in kset:
                    mlp = {"G": p + g + ".weight", "U": p + u + ".weight", "D.T": p + d + ".weight"}
            op, kind = None, None
            if p + "self_attn.q_proj.weight" in kset:
                kind = "attn"
                op = {n: p + f"self_attn.{x}_proj.weight" for n, x in (("Q", "q"), ("K", "k"), ("V", "v"), ("O.T", "o"))}
            elif p + "conv.in_proj.weight" in kset:
                kind = "conv"
                op = {"CI": p + "conv.in_proj.weight", "CO.T": p + "conv.out_proj.weight"}
            return mlp, kind, op

        plans = [layer_plan(l) for l in range(L)]
        emb_start = int(math.ceil(L * float(settings["emb_depth_frac"]) - 1e-9))
        print(f"AM21b encode {tag}: H={H} L={L} prefix={lpre} kinds={[p[1] for p in plans]} emb_start={emb_start}", flush=True)

        def gqa(l):
            op = plans[l][2]
            qr, kr = shapes[op["Q"]][0], shapes[op["K"]][0]
            hd = int(hd_cfg) if hd_cfg and qr % int(hd_cfg) == 0 and kr % int(hd_cfg) == 0 else qr // int(tcfg["num_attention_heads"])
            return kr // hd, hd, qr // kr

        def gqa_rep(f32, n_kv, hd, rep):
            return np.repeat(f32.reshape(n_kv, hd, f32.shape[1]), rep, axis=0).reshape(n_kv * rep * hd, f32.shape[1])

        # ---- LUTs ----
        def lut_from(res):
            sr, sc = sinkhorn_l1(np.maximum(np.abs(res), 1e-12), iters=4)
            return build_emp_lut_f32((res / (sr[:, None] * sc[None, :])).ravel()[::16])

        mid = L // 2
        mm = plans[mid][0]
        fd = bf16_u16_to_float(U(mm["D.T"])).T.copy(); fg = bf16_u16_to_float(U(mm["G"])); fu = bf16_u16_to_float(U(mm["U"]))
        lut0 = lut_from(fd)
        X = np.stack([fd, fg], axis=-1)
        c = np.linalg.solve(np.einsum("rci,rcj->rij", X, X) + 1e-4 * np.eye(2)[None], np.einsum("rci,rc->ri", X, fu)[..., None])[..., 0]
        lut1 = lut_from(fu - np.einsum("rcs,rs->rc", X, c))
        del fd, fg, fu, X
        att_layers = [l for l in range(L) if plans[l][1] == "attn"]
        if att_layers:
            la = min(att_layers, key=lambda l: abs(l - mid))
            n_kv, hd, rep = gqa(la)
            fq = bf16_u16_to_float(U(plans[la][2]["Q"])); fk = gqa_rep(bf16_u16_to_float(U(plans[la][2]["K"])), n_kv, hd, rep)
            c2 = (fq * fk).sum(axis=1) / ((fk * fk).sum(axis=1) + 1e-4)
            lut2 = lut_from(fq - c2[:, None] * fk)
            del fq, fk
        else:
            lut2 = lut0
        luts = [lut0, lut1, lut2]

        done = set()
        with open(body_path, "wb") as bf:
            # ---- embed ----
            te = time.time()
            rt: Dict[str, Any] = {}
            eb, en, embed_even = enc20.encode_embed_omp_record_p20(bf, enc21._EmbedKeyAlias(sf, emb_key), rt, device)
            ref_hashes[emb_key] = rt[AM20_EMBED_KEY]; rec12_names.append(emb_key)
            n_records += 1; add_fam("embed", en, eb); done.add(emb_key)
            node_log.append({"name": emb_key, "bytes": eb, "n": en, "bpw": eb * 8 / en, "sec": round(time.time() - te, 1)})
            print(f"  [embed] {eb*8/en:.5f} bpw ({eb:,} B) {time.time()-te:.0f}s RSS_peak={peak_rss_mb():.0f}MB", flush=True)
            emb_hash = ref_hashes[emb_key]["sha256"]

            window: deque = deque(maxlen=W)
            covs = {k: np.zeros((H, H), dtype=np.float64) for k in COV_KINDS}
            cov_rows = {k: 0 for k in COV_KINDS}

            def chol_A(kind):
                thr, bc, reg = int(settings["cov_min_rows"]), int(settings["chol_bc"]), float(settings["chol_reg"])
                if kind == "attn_out":
                    if cov_rows["attn_out"] + cov_rows["mlp_out"] < thr:
                        return None
                    return build_block_chol(covs["attn_out"] + covs["mlp_out"], bc=bc, reg_mult=reg)
                if cov_rows[kind] < thr:
                    return None
                return build_block_chol(covs[kind], bc=bc, reg_mult=reg)

            def emit(vname, node, u16, pnames, pf32, lut_id, trans, cov_kind, use_emb, bank_mats, layer, real_shape=None):
                nonlocal n_records
                tn = time.time()
                is_ht = node in ht_nodes
                use_bank = bank_mats is not None
                mats = ([embed_even] if use_emb else []) + (bank_mats or [])
                ext = np.vstack(mats) if mats else None
                A = chol_A(cov_kind) if cov_kind else None
                bs = 32 if u16.shape[0] > 2048 else 16
                res = search_batched(u16, pf32, ext, block_size=bs, K_max=int(settings["k_max"]),
                                     pen_bits=float(settings["pen_ht"] if is_ht else settings["pen_ols"]), use_whiten_irls=is_ht,
                                     row_batch=int(settings["search_row_batch"]), pool_chunk=int(settings["search_pool_chunk"]))
                k_arr, w_par, c_idx, c_pos, c_slots, c_coef = res
                buf = io.BytesIO()
                write_tensor_record_header(buf, vname, u16.shape)
                flags = (1 if trans else 0) | (2 if use_emb else 0) | (4 if use_bank else 0) | (8 if not cov_kind else 0) | (32 if real_shape else 0)
                buf.write(struct.pack("<BBB", 21, flags, COV_KINDS.index(cov_kind) if cov_kind else 0))
                write_parent_refs(buf, pnames)
                write_cdf_matrix_v20(buf, u16, pf32, ext, lut_id, luts[lut_id], bs, int(settings["k_max"]), k_arr, w_par,
                                     c_idx, c_pos, c_slots, c_coef, col_chol_A=A, bc=int(settings["chol_bc"]), use_het=True, fit_even_bias=False)
                b = buf.getvalue()
                bf.write(b); n_records += 1
                del ext, mats
                f = bf16_u16_to_float(u16)
                if cov_kind:
                    update_running_cov(covs[cov_kind], f, normalize_rows=True)
                    cov_rows[cov_kind] += u16.shape[0]
                add_fam(family_of(vname), u16.size, len(b))
                node_log.append({"name": vname, "layer": layer, "bytes": len(b), "n": int(u16.size), "bpw": len(b) * 8 / u16.size,
                                 "edges": int(len(c_idx)), "mean_k": float(np.mean(k_arr)), "chol": A is not None, "emb": use_emb,
                                 "sec": round(time.time() - tn, 2)})
                return f

            for l in range(L):
                write_tensor_record_header(bf, "__layer__", (l,)); bf.write(struct.pack("<B", 20)); n_records += 1
                if l >= 1:
                    for k in COV_KINDS:
                        covs[k] *= float(settings["cov_decay"])
                win = [m for lst in window for m in lst]
                cur: List[np.ndarray] = []
                use_emb_layer = l >= emb_start
                mlp, kind, op = plans[l]

                def run_dag(dag, names, cov_of, emb_rule, gqa_p=None):
                    u = {n: (U(names[n]).T.copy() if n.endswith(".T") else U(names[n])) for n, _ in dag}
                    dec: Dict[str, np.ndarray] = {}
                    for node, parents in dag:
                        trans = node.endswith(".T")
                        real = u[node].T if trans else u[node]
                        ref_hashes[names[node]] = {"shape": list(real.shape), "sha256": sha256_u16(real)}
                        pn, pf = [], []
                        for p in parents:
                            if p.endswith("#GQA"):
                                n_kv, hd, rep = gqa_p
                                pn.append(names[p[:-4]] + f"#GQA:{n_kv}:{hd}:{rep}")
                                pf.append(gqa_rep(dec[p[:-4]], n_kv, hd, rep))
                            else:
                                pn.append(names[p]); pf.append(dec[p])
                        lut_id = (1 if dag is settings["mlp_dag"] else 2) if parents else 0
                        dec[node] = emit(names[node], node, u[node], pn, pf, lut_id, trans, cov_of(node), emb_rule(node), win + cur, l)
                        cur.append(u[node])
                        done.add(names[node])

                if mlp:
                    run_dag(settings["mlp_dag"], mlp, lambda n: "mlp_out" if n == "D.T" else "mlp_in", lambda n: use_emb_layer)
                root = l == min([i for i in range(L) if plans[i][1] is not None] or [0]) and bool(settings["root_attn_emb"])
                if kind == "attn":
                    run_dag(settings["attn_dag"], op, lambda n: "attn_out" if n == "O.T" else "attn_in",
                            lambda n: (use_emb_layer and n == "O.T") or (root and n in ("K", "V", "Q")), gqa(l))
                elif kind == "conv":
                    run_dag(settings["conv_dag"], op, lambda n: "attn_out" if n == "CO.T" else "attn_in",
                            lambda n: (use_emb_layer and n == "CO.T") or (root and n == "CI"))
                window.append(cur)
                lb = sum(x["bytes"] for x in node_log if x.get("layer") == l); ln_ = sum(x["n"] for x in node_log if x.get("layer") == l)
                print(f"  [layer {l}] {kind} {lb*8/max(ln_,1):.5f} bpw  {time.time()-t0:.0f}s  RSS_peak={peak_rss_mb():.0f}MB", flush=True)
            del window, covs
            cleanup()

            # ---- remaining tensors ----
            prev_ln: Dict[str, Tuple[str, np.ndarray]] = {}
            small: List[Tuple[str, np.ndarray]] = []
            alias_sources: List[str] = []
            for k in all_keys:
                if k in done:
                    continue
                u = U(k)
                h = sha256_u16(u)
                ref_hashes[k] = {"shape": list(u.shape), "sha256": h}
                if h == emb_hash and list(u.shape) == shapes[emb_key]:
                    p0 = bf.tell()
                    write_tensor_record_header(bf, k, u.shape); bf.write(struct.pack("<B", 22)); write_parent_refs(bf, [emb_key])
                    n_records += 1; alias_sources.append(emb_key); add_fam(family_of(k) + "_alias", u.size, bf.tell() - p0)
                    continue
                if u.ndim == 2 and u.shape[1] == H and u.shape[0] >= 32768:
                    te = time.time()
                    rt = {}
                    eb, en, _ = enc20.encode_embed_omp_record_p20(bf, enc21._EmbedKeyAlias(sf, k), rt, device)
                    ref_hashes[k] = rt[AM20_EMBED_KEY]; rec12_names.append(k); n_records += 1; add_fam(family_of(k), en, eb)
                    node_log.append({"name": k, "bytes": eb, "n": en, "bpw": eb * 8 / en, "sec": round(time.time() - te, 1)})
                    print(f"  [embed-like {k}] {eb*8/en:.5f} bpw ({eb:,} B) {time.time()-te:.0f}s", flush=True)
                    continue
                ln_type = next((t for t in settings["ln_chain"] if k.endswith(t)), None)
                if ln_type is not None and ln_type in prev_ln and prev_ln[ln_type][1].shape == u.shape:
                    zz = zigzag_encode(bf16_ulp_residual(u, prev_ln[ln_type][1]).ravel())
                    if zz.max() < 256:
                        p0 = bf.tell()
                        write_tensor_record_header(bf, k, u.shape); bf.write(struct.pack("<B", 7)); write_parent_refs(bf, [prev_ln[ln_type][0]])
                        bf.write(encode_rans_u8_bytes(zz.astype(np.uint8)))
                        n_records += 1; add_fam(family_of(k), u.size, bf.tell() - p0); prev_ln[ln_type] = (k, u)
                        continue
                if u.size >= 131_072 and u.ndim >= 2:
                    u2 = u.reshape(u.shape[0], -1)
                    if u2.shape[1] > 8192 or u2.shape[0] > 65536:
                        raise NotImplementedError(f"unmapped huge tensor {k} {u.shape}")
                    emit(k, "X", u2, [], [], 0, False, None, False, None, None, real_shape=(u.ndim != 2))
                    continue
                if ln_type is not None:
                    p0 = bf.tell()
                    write_tensor_record_header(bf, k, u.shape); bf.write(struct.pack("<B", 0)); write_joint_u16_rans(bf, u)
                    n_records += 1; add_fam(family_of(k), u.size, bf.tell() - p0); prev_ln[ln_type] = (k, u)
                else:
                    small.append((k, u))
            if small:
                p0 = bf.tell()
                write_tensor_record_header(bf, "__small_group__", (0,)); bf.write(struct.pack("<B", 10)); write_small_group(bf, small)
                n_records += 1
                gb = bf.tell() - p0; tot = sum(u.size for _, u in small)
                for k, u in small:
                    add_fam(family_of(k), u.size, round(gb * u.size / tot))

    meta = {"format": "AM21", "source_model": tag, "config": cfg, "tensors": tensor_list, "settings": settings,
            "derived": {"hidden": H, "layers": L, "emb_start": emb_start, "layer_prefix": lpre, "kinds": [p[1] for p in plans]},
            "alias_sources": sorted(set(alias_sources)), "embed_key": emb_key, "rec12_names": rec12_names}
    meta_b = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    with open(arch_path, "wb") as out:
        out.write(b"AM21"); out.write(struct.pack("<I", len(meta_b))); out.write(meta_b)
        out.write(struct.pack("<IB", n_records, len(luts)))
        for ly in luts:
            out.write(ly.astype(np.float32).tobytes())
        hdr = out.tell()
        with open(body_path, "rb") as bfr:
            while True:
                ch = bfr.read(1 << 20)
                if not ch:
                    break
                out.write(ch)
    os.remove(body_path)
    ab = os.path.getsize(arch_path)
    tot_w = sum(int(np.prod(s)) for _, s in tensor_list)
    assert len(ref_hashes) == len(tensor_list)
    (args.out_dir / f"{tag}.am21.enc_ref_sha256.json").write_text(json.dumps(ref_hashes, indent=1))
    out = {"tag": tag, "archive": str(arch_path), "archive_bytes": ab, "header_bytes_incl_meta_luts": hdr, "raw_bytes": 2 * tot_w,
           "total_weights": tot_w, "n_tensors": len(tensor_list), "bpw": ab * 8 / tot_w, "savings_pct": (1 - ab / (2 * tot_w)) * 100,
           "encode_time_s": round(time.time() - t0, 1), "encode_peak_rss_mb": round(peak_rss_mb(), 1),
           "encode_peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1), "settings": settings,
           "families": {k: dict(v, bpw=(v["enc_bytes"] * 8 / v["n"] if v["n"] else None)) for k, v in fam_tot.items()}, "nodes": node_log}
    (args.out_dir / f"{tag}.am21.enc_stats.json").write_text(json.dumps(out, indent=1))
    print(f"\nAM21 {tag}: {ab:,} B, {out['bpw']:.5f} bpw, {out['savings_pct']:.3f}% saved, {n_records} records, "
          f"encode {out['encode_time_s']:.0f}s, peak RSS {out['encode_peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
