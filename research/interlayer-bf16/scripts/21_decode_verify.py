#!/usr/bin/env python3
"""
Phase 21 standalone AM21 decoder + verifier.

Reconstructs every BF16 tensor solely from the .am21.bin archive (config, tensor list, settings
and LUTs come from the archive header). Never opens the model file: run it under bwrap with the
models directory masked. Compares each tensor with an independent reference hash file computed
from the raw .safetensors bytes, checks the tensor set against the archive's own tensor list and
checks exact EOF.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import os
import resource
import struct
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bf16_from_ulp_residual, bf16_u16_to_float, zigzag_decode  # noqa: E402
from p18_codec_core import N_LUT, decode_rans_u8_bytes, read_joint_u16_rans  # noqa: E402
from p19_codec_core import read_small_group  # noqa: E402
from p20_codec_core import build_block_chol, read_cdf_matrix_v20, update_running_cov  # noqa: E402

dec20 = importlib.import_module("20_decode_verify")
read_tensor_header = dec20.read_tensor_header
read_parent_refs = dec20.read_parent_refs
decode_embed = dec20.decode_embed_omp_record_p20

COV_KINDS = ("mlp_in", "mlp_out", "attn_in", "attn_out")


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--ref-sha", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    arch_size = os.path.getsize(args.archive)
    ref = json.loads(args.ref_sha.read_text())
    decoded: Dict[str, str] = {}

    def record(name: str, u16: np.ndarray) -> None:
        h = hashlib.sha256(np.ascontiguousarray(u16, dtype=np.uint16).tobytes()).hexdigest()
        assert name in ref, f"unexpected tensor {name}"
        assert name not in decoded, f"duplicate tensor {name}"
        assert list(u16.shape) == list(ref[name]["shape"]), f"shape mismatch {name}"
        assert h == ref[name]["sha256"], f"SHA-256 MISMATCH {name}"
        decoded[name] = h

    with open(args.archive, "rb") as f:
        assert f.read(4) == b"AM21"
        meta = json.loads(f.read(struct.unpack("<I", f.read(4))[0]))
        n_records, n_luts = struct.unpack("<IB", f.read(5))
        luts = [np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64) for _ in range(n_luts)]
        s = meta["settings"]
        dv = meta["derived"]
        H = dv["hidden"]
        n_kv, hd, rep = dv.get("n_kv"), dv.get("head_dim"), dv.get("gqa_rep")
        rec12_names = list(meta.get("rec12_names") or [meta["embed_key"]])
        meta_shapes = {n: sh for n, sh in meta["tensors"]}
        alias_sources = set(meta["alias_sources"])
        print(f"AM21 decode {args.archive.name}: {arch_size:,} B, {n_records} records, model={meta['source_model']}", flush=True)

        window: deque = deque(maxlen=int(s["window"]))
        cur_bank: List[np.ndarray] = []
        cur_layer: Optional[int] = None
        covs = {k: np.zeros((H, H), dtype=np.float64) for k in COV_KINDS}
        cov_rows = {k: 0 for k in COV_KINDS}
        store: Dict[str, np.ndarray] = {}
        ln_store: Dict[str, np.ndarray] = {}
        alias_store: Dict[str, np.ndarray] = {}
        embed_even: Optional[np.ndarray] = None

        def chol_A(kind: str) -> Optional[np.ndarray]:
            thr, bc, reg = int(s["cov_min_rows"]), int(s["chol_bc"]), float(s["chol_reg"])
            if kind == "attn_out":
                if cov_rows["attn_out"] + cov_rows["mlp_out"] < thr:
                    return None
                return build_block_chol(covs["attn_out"] + covs["mlp_out"], bc=bc, reg_mult=reg)
            if cov_rows[kind] < thr:
                return None
            return build_block_chol(covs[kind], bc=bc, reg_mult=reg)

        def parent_f32(pn: str) -> np.ndarray:
            if "#GQA" in pn:
                base, tail = pn.split("#GQA", 1)
                g_kv, g_hd, g_rep = (int(t) for t in tail[1:].split(":")) if tail else (n_kv, hd, rep)
                x = bf16_u16_to_float(store[base])
                return np.repeat(x.reshape(g_kv, g_hd, x.shape[1]), g_rep, axis=0).reshape(g_kv * g_rep * g_hd, x.shape[1])
            return bf16_u16_to_float(store[pn])

        for _ in range(n_records):
            name, shape = read_tensor_header(f)
            rt = struct.unpack("<B", f.read(1))[0]
            if rt == 12:
                emb, ev = decode_embed(f, (shape[0], shape[1]))
                if embed_even is None:
                    embed_even = ev
                del ev
                real = rec12_names.pop(0)
                record(real, emb)
                if real in alias_sources:
                    alias_store[real] = emb
                del emb
            elif rt == 20:
                if cur_layer is not None:
                    window.append(cur_bank)
                    cur_bank = []
                    store.clear()
                    for k in COV_KINDS:
                        covs[k] *= float(s["cov_decay"])
                cur_layer = shape[0]
            elif rt == 21:
                flags, ck = struct.unpack("<BB", f.read(2))
                trans, use_emb, use_bank, virtual = bool(flags & 1), bool(flags & 2), bool(flags & 4), bool(flags & 16)
                no_cov, reshape = bool(flags & 8), bool(flags & 32)
                kind = None if no_cov else COV_KINDS[ck]
                pnames = read_parent_refs(f)
                srcs = [parent_f32(pn) for pn in pnames]
                mats: List[np.ndarray] = []
                if use_emb:
                    assert embed_even is not None
                    mats.append(embed_even)
                if use_bank:
                    mats.extend([m for lst in window for m in lst] + cur_bank)
                ext = np.vstack(mats) if mats else None
                u = read_cdf_matrix_v20(f, srcs, ext, luts, col_chol_A=chol_A(kind) if kind else None)
                del ext, mats, srcs
                if use_bank:
                    cur_bank.append(u)
                if kind is not None:
                    update_running_cov(covs[kind], bf16_u16_to_float(u), normalize_rows=True)
                    cov_rows[kind] += u.shape[0]
                store[name] = u
                if not virtual:
                    if reshape:
                        record(name, u.reshape(meta_shapes[name]))
                    else:
                        record(name, u.T.copy() if trans else u)
            elif rt == 22:
                (src,) = read_parent_refs(f)
                record(name, alias_store[src].copy())
            elif rt == 7:
                (pn,) = read_parent_refs(f)
                zz = decode_rans_u8_bytes(f, int(np.prod(shape)))
                u = bf16_from_ulp_residual(ln_store[pn], zigzag_decode(zz).reshape(shape))
                record(name, u)
                ln_store[name] = u
            elif rt == 0:
                u = read_joint_u16_rans(f, shape)
                record(name, u)
                ln_store[name] = u
            elif rt == 10:
                for sn, su in read_small_group(f):
                    record(sn, su)
            else:
                raise ValueError(f"unknown rec_type {rt} ({name})")
            if rt == 21 and shape and len(decoded) % 40 == 0:
                print(f"  {len(decoded)} tensors, {time.time()-t0:.0f}s, RSS_peak={peak_rss_mb():.0f}MB", flush=True)
        eof = f.tell()
        assert eof == arch_size, f"EOF mismatch {eof} != {arch_size}"
        assert f.read(1) == b""

    meta_names = [n for n, _ in meta["tensors"]]
    assert set(decoded) == set(meta_names) == set(ref), "tensor set mismatch"
    tot_w = sum(int(np.prod(sh)) for _, sh in meta["tensors"])
    el = time.time() - t0
    out = {
        "archive": str(args.archive),
        "archive_bytes": arch_size,
        "total_weights": tot_w,
        "raw_bytes": 2 * tot_w,
        "bpw": arch_size * 8 / tot_w,
        "savings_pct": (1 - arch_size / (2 * tot_w)) * 100,
        "tensors_verified": len(decoded),
        "sha256_match": f"{len(decoded)}/{len(ref)}",
        "eof_exact": True,
        "decode_time_s": round(el, 1),
        "decode_peak_rss_mb": round(peak_rss_mb(), 1),
    }
    args.out_json.write_text(json.dumps(out, indent=1))
    print(f"\n[VERIFIED {len(decoded)}/{len(ref)} SHA-256] {arch_size:,} B {out['bpw']:.5f} bpw {out['savings_pct']:.3f}% "
          f"EOF={eof}  decode {el:.0f}s  peak RSS {out['decode_peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
