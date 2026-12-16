#!/usr/bin/env python3
"""
Phase 20 Standalone Independent Archive Decoder & 452/452 SHA-256 Bit-Exact Verifier.
NEVER imports safetensors or accesses the original model file.
Reconstructs all 452 BF16 tensors solely from results/qwen3.5-0.8B.p20.bin.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import struct
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    RESULTS_DIR,
    bf16_from_ulp_residual,
    bf16_u16_to_float,
    cleanup,
    log_experiment,
    zigzag_decode,
)
from p18_codec_core import (
    N_LUT,
    cdf_decode_u16,
    decode_rans_u8_bytes,
    read_cdf_matrix,
    read_joint_u16_rans,
    read_quant_1d,
    unpack_bits,
)
from p19_codec_core import read_omp_indices_v2, read_small_group
from p20_codec_core import (
    StreamCdfDecoder,
    build_block_chol,
    read_cdf_matrix_v20,
    read_sorted_omp_edges,
    update_running_cov,
)


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def read_tensor_header(f: BinaryIO) -> Tuple[str, Tuple[int, ...]]:
    nlen = struct.unpack("<H", f.read(2))[0]
    name = f.read(nlen).decode("utf-8")
    ndim = struct.unpack("<B", f.read(1))[0]
    shape = tuple(struct.unpack("<I", f.read(4))[0] for _ in range(ndim))
    return name, shape


def read_parent_refs(f: BinaryIO) -> List[str]:
    cnt = struct.unpack("<B", f.read(1))[0]
    names = []
    for _ in range(cnt):
        plen = struct.unpack("<H", f.read(2))[0]
        names.append(f.read(plen).decode("utf-8"))
    return names


def resolve_parent_f32(pname: str, store_u16: Dict[str, np.ndarray]) -> np.ndarray:
    if pname.endswith("#GQA"):
        base = pname[:-4]
        u = store_u16[base]
        return np.repeat(bf16_u16_to_float(u).reshape(2, 256, 1024), 4, axis=0).reshape(2048, 1024)
    if pname not in store_u16 and ("#Qh" in pname or "#Qg" in pname):
        base, tag = pname.split("#", 1)
        u_q = store_u16[base].reshape(8, 2, 256, 1024)
        sl = u_q[:, 0] if tag == "Qh" else u_q[:, 1]
        return bf16_u16_to_float(sl.reshape(2048, 1024))
    return bf16_u16_to_float(store_u16[pname])


def decode_embed_omp_record_p20(f: BinaryIO, shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    n_rows, n_cols = shape
    B_emb, K_max, S_blk, bc, shift = struct.unpack("<HBHBI", f.read(10))
    n_dups = struct.unpack("<I", f.read(4))[0]
    dup_bytes = (n_rows + 7) // 8
    is_dup = np.unpackbits(np.frombuffer(f.read(dup_bytes), dtype=np.uint8))[:n_rows].astype(bool)
    dup_src = np.zeros(n_rows, dtype=np.int32)
    if n_dups > 0:
        dup_src[is_dup] = unpack_bits(f.read((n_dups * 18 + 7) // 8), n_dups, 18)

    uniq_ids = np.where(~is_dup)[0]
    rn_uniq_q = read_quant_1d(f, uniq_ids.size, is_log2=True)
    row_mult_all = np.ones(n_rows, dtype=np.float32)
    row_mult_all[uniq_ids] = rn_uniq_q

    lut_y = np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64)
    dec_u16_all = np.empty((n_rows, n_cols), dtype=np.uint16)
    cov_emb = np.zeros((n_cols, n_cols), dtype=np.float64)

    for sb0 in range(0, n_rows, S_blk):
        sb1 = min(sb0 + S_blk, n_rows)
        bi_start = sb0 // B_emb
        bi_end = (sb1 + B_emb - 1) // B_emb
        A_emb = build_block_chol(cov_emb, bc=bc, reg_mult=2e-3) if sb0 >= S_blk else None
        cov_emb *= 0.50

        col_sig_q = read_quant_1d(f, n_cols, is_log2=True)

        # Read block OMP headers for this superblock
        sb_omp = []
        for bi in range(bi_start, bi_end):
            b0 = bi * B_emb
            b1 = min(b0 + B_emb, n_rows)
            m_u = ~is_dup[b0:b1]
            n_u = int(m_u.sum())
            if bi > 0 and n_u > 0:
                len_k = struct.unpack("<I", f.read(4))[0]
                k_u = decode_rans_u8_bytes(io.BytesIO(f.read(len_k)), n_u)
                u_locs = np.where(m_u)[0]
                cat_i, cat_cq = read_sorted_omp_edges(f, k_u, M=0, row_offsets=b0 + u_locs)
                sb_omp.append((bi, b0, b1, m_u, n_u, k_u, cat_i, cat_cq))
            else:
                sb_omp.append((bi, b0, b1, m_u, n_u, None, None, None))

        gamma_f16 = np.frombuffer(f.read(2), dtype=np.float16)[0] if sb0 >= 8192 else np.float16(0.0)
        g_val = float(gamma_f16)
        plen = struct.unpack("<I", f.read(4))[0]
        dec = StreamCdfDecoder(f.read(plen))

        for bi, b0, b1, m_u, n_u, k_u, cat_i, cat_cq in sb_omp:
            if n_u > 0:
                if bi > 0:
                    mu_u = np.zeros((n_u, n_cols), dtype=np.float32)
                    ptr = 0
                    for ri in range(n_u):
                        kr = int(k_u[ri])
                        if kr > 0:
                            mu_u[ri] = (cat_cq[ptr : ptr + kr, None] * bf16_u16_to_float(dec_u16_all[cat_i[ptr : ptr + kr]])).sum(axis=0)
                            ptr += kr
                else:
                    mu_u = np.zeros((n_u, n_cols), dtype=np.float32)

                sig_u = (row_mult_all[b0:b1][m_u, None] * col_sig_q[None, :]).astype(np.float32)
                if g_val == 0.0 or A_emb is None:
                    dec_u = dec.pull((n_u, n_cols), mu_u, sig_u, lut_y)
                else:
                    dec_u = np.empty((n_u, n_cols), dtype=np.uint16)
                    res_u = np.empty((n_u, n_cols), dtype=np.float32)
                    for c0 in range(0, n_cols, bc):
                        c1 = min(c0 + bc, n_cols)
                        mu_bc = mu_u[:, c0:c1] if c0 == 0 else (mu_u[:, c0:c1] + g_val * (res_u[:, :c0] @ A_emb[c0:c1, :c0].T))
                        u_bc = dec.pull((n_u, c1 - c0), mu_bc, sig_u[:, c0:c1], lut_y)
                        dec_u[:, c0:c1] = u_bc
                        res_u[:, c0:c1] = bf16_u16_to_float(u_bc) - mu_u[:, c0:c1]

                res_u_omp = bf16_u16_to_float(dec_u) - mu_u
                update_running_cov(cov_emb, res_u_omp, normalize_rows=False)

            ptr = 0
            for i in range(b1 - b0):
                gi = b0 + i
                if not is_dup[gi]:
                    dec_u16_all[gi] = dec_u[ptr]
                    ptr += 1
                else:
                    dec_u16_all[gi] = dec_u16_all[int(dup_src[gi])]

    if shift > 0:
        split_pt = n_rows - shift
        dec_orig = np.concatenate([dec_u16_all[split_pt:], dec_u16_all[:split_pt]], axis=0)
        del dec_u16_all
        return dec_orig, dec_orig[0:n_rows:2].copy()
    return dec_u16_all, dec_u16_all[0:n_rows:2].copy()


def parse_layer_tag(name: str) -> Optional[Tuple[str, Any]]:
    m = re.match(r"^model\.language_model\.layers\.(\d+)\.", name)
    if m:
        return ("lm", int(m.group(1)))
    if name.startswith("mtp.layers.0."):
        return ("lm", "mtp")
    m2 = re.match(r"^model\.visual\.blocks\.(\d+)\.", name)
    if m2:
        return ("vit", int(m2.group(1)))
    return None


def classify_lm_cov_kind(name: str) -> str:
    if "mlp.down_proj" in name:
        return "mlp_out"
    if "mlp.gate_proj" in name or "mlp.up_proj" in name:
        return "mlp_in"
    if "out_proj" in name or "o_proj" in name:
        return "attn_out"
    return "attn_in"


def get_lm_col_chol_A(
    covs: Dict[str, np.ndarray], cov_rows: Dict[str, int], cov_kind: str
) -> Optional[np.ndarray]:
    if cov_kind == "attn_out":
        if cov_rows["attn_out"] + cov_rows["mlp_out"] < 1024:
            return None
        return build_block_chol(covs["attn_out"] + covs["mlp_out"], bc=16, reg_mult=5e-3)
    if cov_rows[cov_kind] < 1024:
        return None
    return build_block_chol(covs[cov_kind], bc=16, reg_mult=5e-3)


def classify_vit_cov_kind(name: str) -> str:
    if "attn.proj.weight" in name or "mlp.linear_fc2.weight" in name:
        return "out"
    return "in"


def get_vit_col_chol_A(
    vit_covs: Dict[str, np.ndarray], vit_cov_rows: Dict[str, int], vkind: str
) -> Optional[np.ndarray]:
    if vit_cov_rows[vkind] < 768:
        return None
    return build_block_chol(vit_covs[vkind], bc=16, reg_mult=1e-2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=RESULTS_DIR / "qwen3.5-0.8B.p20.bin")
    parser.add_argument("--ref-sha", type=Path, default=RESULTS_DIR / "ref_sha256_452_p20.json")
    args = parser.parse_args()

    t0 = time.time()
    arch_size = os.path.getsize(args.archive)
    with open(args.ref_sha, "r", encoding="utf-8") as fp:
        ref_hashes: Dict[str, Any] = json.load(fp)

    print(f"Standalone AM20 Decoder verifying {args.archive} ({arch_size:,} B, RSS={rss_mb():.0f}MB)...", flush=True)

    decoded_hashes: Dict[str, Dict[str, Any]] = {}
    store_u16: Dict[str, np.ndarray] = {}
    embed_even_u16: Optional[np.ndarray] = None

    lm_window: deque[List[np.ndarray]] = deque(maxlen=6)
    cur_lm_tag: Any = None
    lm_layer_idx: int = -1
    cur_lm_bank: List[np.ndarray] = []

    covs = {
        "mlp_in": np.zeros((1024, 1024), dtype=np.float64),
        "mlp_out": np.zeros((1024, 1024), dtype=np.float64),
        "attn_in": np.zeros((1024, 1024), dtype=np.float64),
        "attn_out": np.zeros((1024, 1024), dtype=np.float64),
    }
    cov_rows = {k: 0 for k in covs}

    vit_window: deque[List[np.ndarray]] = deque(maxlen=6)
    cur_vit_tag: Any = None
    cur_vit_bank: List[np.ndarray] = []
    vit_covs = {
        "in": np.zeros((768, 768), dtype=np.float64),
        "out": np.zeros((768, 768), dtype=np.float64),
    }
    vit_cov_rows = {"in": 0, "out": 0}

    def record_decoded(name: str, u16: np.ndarray) -> None:
        h = hashlib.sha256(np.ascontiguousarray(u16, dtype=np.uint16).tobytes()).hexdigest()
        assert name in ref_hashes, f"Unexpected tensor {name} not in ref_hashes!"
        ref = ref_hashes[name]
        assert list(u16.shape) == ref["shape"], f"Shape mismatch for {name}: {list(u16.shape)} != {ref['shape']}"
        assert h == ref["sha256"], f"SHA-256 MISMATCH for {name}: {h} != {ref['sha256']}"
        decoded_hashes[name] = {"shape": list(u16.shape), "sha256": h}

    def sync_layer_window(name: str, rec_type: int) -> None:
        nonlocal cur_lm_tag, lm_layer_idx, cur_lm_bank, cur_vit_tag, cur_vit_bank, embed_even_u16
        if rec_type not in (1, 3, 11):
            return
        tag = parse_layer_tag(name)
        if tag is None:
            return
        kind, idx = tag
        if kind == "lm":
            if idx != cur_lm_tag:
                if cur_lm_tag is not None:
                    lm_window.append(cur_lm_bank)
                    cur_lm_bank = []
                    for sk in [k for k in list(store_u16.keys()) if "layernorm" not in k]:
                        del store_u16[sk]
                    for ck in covs:
                        covs[ck] *= 0.35
                cur_lm_tag = idx
                lm_layer_idx += 1
        elif kind == "vit":
            if embed_even_u16 is not None:
                embed_even_u16 = None
                cleanup()
            if idx != cur_vit_tag:
                if cur_vit_tag is not None:
                    vit_window.append(cur_vit_bank)
                    cur_vit_bank = []
                    for sk in [k for k in list(store_u16.keys()) if "layernorm" not in k]:
                        del store_u16[sk]
                    vit_covs["in"] *= 0.40
                    vit_covs["out"] *= 0.40
                cur_vit_tag = idx

    with open(args.archive, "rb") as f:
        magic = f.read(4)
        assert magic == b"AM20", f"Invalid archive magic: {magic!r}"
        n_records, n_luts = struct.unpack("<HB", f.read(3))
        luts = [np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64) for _ in range(n_luts)]

        for _ in range(n_records):
            name, shape = read_tensor_header(f)
            rec_type = struct.unpack("<B", f.read(1))[0]
            sync_layer_window(name, rec_type)

            if rec_type == 0:
                u16 = read_joint_u16_rans(f, shape)
                record_decoded(name, u16)
                if "input_layernorm.weight" in name or "post_attention_layernorm.weight" in name:
                    store_u16[name] = u16

            elif rec_type == 1:
                trans_b, use_ext_b = struct.unpack("<BB", f.read(2))
                transposed = trans_b == 1
                use_ext = use_ext_b == 1
                pnames = read_parent_refs(f)
                srcs = [resolve_parent_f32(pn, store_u16) for pn in pnames]
                if use_ext:
                    assert embed_even_u16 is not None
                    emb_f32 = bf16_u16_to_float(embed_even_u16)
                    ep = np.concatenate([emb_f32] + srcs, axis=0) if len(srcs) > 0 else emb_f32
                    del emb_f32
                elif len(srcs) > 0:
                    ep = np.concatenate(srcs, axis=0)
                else:
                    ep = None
                u_dec = read_cdf_matrix(f, (shape[0], shape[1]), srcs, luts, extra_pool_f32=ep)
                del srcs, ep

                tag = parse_layer_tag(name)
                if tag is not None:
                    if tag[0] == "lm" and u_dec.shape[1] == 1024:
                        cur_lm_bank.append(u_dec)
                    elif tag[0] == "vit" and u_dec.shape[1] == 768:
                        cur_vit_bank.append(u_dec)
                        vkind = classify_vit_cov_kind(name)
                        update_running_cov(vit_covs[vkind], bf16_u16_to_float(u_dec), normalize_rows=True)
                        vit_cov_rows[vkind] += u_dec.shape[0]

                if "#" in name:
                    store_u16[name] = u_dec
                else:
                    u_real = u_dec.T.copy() if transposed else u_dec
                    record_decoded(name, u_real)
                    store_u16[name] = u_dec

            elif rec_type == 11:
                bank_flags = struct.unpack("<B", f.read(1))[0]
                transposed = (bank_flags & 1) != 0
                use_emb_even = (bank_flags & 2) != 0
                pnames = read_parent_refs(f)
                srcs = [resolve_parent_f32(pn, store_u16) for pn in pnames]
                tag = parse_layer_tag(name)
                mats: List[np.ndarray] = []
                if use_emb_even:
                    assert embed_even_u16 is not None
                    mats.append(embed_even_u16)
                A_use = None
                cov_kind = None
                vkind = None
                if tag is not None:
                    if tag[0] == "lm":
                        mats.extend([m for lst in lm_window for m in lst] + cur_lm_bank)
                        cov_kind = classify_lm_cov_kind(name)
                        A_use = get_lm_col_chol_A(covs, cov_rows, cov_kind)
                    elif tag[0] == "vit":
                        mats.extend([m for lst in vit_window for m in lst] + cur_vit_bank)
                        vkind = classify_vit_cov_kind(name)
                        A_use = get_vit_col_chol_A(vit_covs, vit_cov_rows, vkind)
                ext_bank_u16 = np.vstack(mats) if mats else None
                u_dec = read_cdf_matrix_v20(f, srcs, ext_bank_u16, luts, col_chol_A=A_use)
                del ext_bank_u16, mats, srcs

                if tag is not None:
                    if tag[0] == "lm" and u_dec.shape[1] == 1024:
                        cur_lm_bank.append(u_dec)
                        assert cov_kind is not None
                        update_running_cov(covs[cov_kind], bf16_u16_to_float(u_dec), normalize_rows=True)
                        cov_rows[cov_kind] += u_dec.shape[0]
                    elif tag[0] == "vit" and u_dec.shape[1] == 768:
                        cur_vit_bank.append(u_dec)
                        assert vkind is not None
                        update_running_cov(vit_covs[vkind], bf16_u16_to_float(u_dec), normalize_rows=True)
                        vit_cov_rows[vkind] += u_dec.shape[0]

                if "#" in name:
                    store_u16[name] = u_dec
                else:
                    u_real = u_dec.T.copy() if transposed else u_dec
                    record_decoded(name, u_real)
                    store_u16[name] = u_dec

            elif rec_type == 3:
                sub_mode = struct.unpack("<B", f.read(1))[0]
                pnames = read_parent_refs(f)
                parts = [store_u16.pop(pn) for pn in pnames]
                if sub_mode == 0:
                    u_real = np.concatenate(parts, axis=0)
                elif sub_mode == 1:
                    uQh, uQg = parts
                    u_real = np.stack([uQh.reshape(8, 256, 1024), uQg.reshape(8, 256, 1024)], axis=1).reshape(4096, 1024)
                elif sub_mode == 2:
                    u_real = np.stack(parts, axis=0).transpose(2, 0, 1).reshape(3072, 3072).copy()
                else:
                    raise ValueError(f"Unknown assemble sub_mode {sub_mode}")
                record_decoded(name, u_real)
                store_u16[name] = u_real

            elif rec_type == 12:
                dec_emb, embed_even_u16 = decode_embed_omp_record_p20(f, (shape[0], shape[1]))
                record_decoded(name, dec_emb)
                del dec_emb

            elif rec_type == 5:
                upos3 = np.zeros((48, 48, 768), dtype=np.uint16)
                upos3[:, 0, :] = read_joint_u16_rans(f, (48, 768))
                upos3[0, 1:, :] = read_joint_u16_rans(f, (47, 768))
                sig_pos = struct.unpack("<f", f.read(4))[0]
                lut_pos = np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64)
                dec_pos = np.zeros((48, 48, 768), dtype=np.float32)
                dec_pos[:, 0, :] = bf16_u16_to_float(upos3[:, 0, :])
                dec_pos[0, 1:, :] = bf16_u16_to_float(upos3[0, 1:, :])
                for d in range(2, 95):
                    coords = [(r, d - r) for r in range(1, 48) if 1 <= d - r < 48]
                    if not coords:
                        continue
                    rs = np.array([c[0] for c in coords])
                    cs = np.array([c[1] for c in coords])
                    mu_d = (0.8141 * dec_pos[rs, cs - 1, :] + 0.7770 * dec_pos[rs - 1, cs, :] - 0.5934 * dec_pos[rs - 1, cs - 1, :]).astype(np.float32)
                    blen = struct.unpack("<I", f.read(4))[0]
                    dec_u_d = cdf_decode_u16(f.read(blen), (len(coords), 768), mu_d, np.full_like(mu_d, sig_pos), lut_pos)
                    upos3[rs, cs, :] = dec_u_d
                    dec_pos[rs, cs, :] = bf16_u16_to_float(dec_u_d)
                record_decoded(name, upos3.reshape(shape))
                del upos3, dec_pos

            elif rec_type == 6:
                up = np.zeros(shape, dtype=np.uint16)
                up[:, :, 0, :, :] = read_joint_u16_rans(f, (shape[0], shape[1], shape[3], shape[4]))
                alpha_t = float(np.frombuffer(f.read(2), dtype=np.float16)[0])
                sig_t1 = struct.unpack("<f", f.read(4))[0]
                lut_t1 = np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64)
                mu_t1 = (alpha_t * bf16_u16_to_float(up[:, :, 0, :, :])).astype(np.float32)
                blen = struct.unpack("<I", f.read(4))[0]
                up[:, :, 1, :, :] = cdf_decode_u16(f.read(blen), mu_t1.shape, mu_t1, np.full_like(mu_t1, sig_t1), lut_t1)
                record_decoded(name, up)
                del up, mu_t1

            elif rec_type == 7:
                pnames = read_parent_refs(f)
                assert len(pnames) == 1
                pu = store_u16[pnames[0]]
                n_elem = int(np.prod(shape))
                zz = decode_rans_u8_bytes(f, n_elem)
                res_ulp = zigzag_decode(zz).reshape(shape)
                u16 = bf16_from_ulp_residual(pu, res_ulp)
                record_decoded(name, u16)
                store_u16[name] = u16

            elif rec_type == 10:
                items = read_small_group(f)
                for sname, su16 in items:
                    record_decoded(sname, su16)

            else:
                raise ValueError(f"Unknown rec_type {rec_type} for {name}")

        eof_pos = f.tell()
        assert eof_pos == arch_size, f"EOF mismatch: {eof_pos} != {arch_size}"

    assert len(decoded_hashes) == len(ref_hashes) == 452, f"Count mismatch: {len(decoded_hashes)} vs {len(ref_hashes)}"

    tot_w = sum(int(np.prod(v["shape"])) for v in ref_hashes.values())
    bpw = arch_size * 8.0 / tot_w
    sav = (1.0 - arch_size / (tot_w * 2)) * 100.0
    elapsed = time.time() - t0

    enc_stats_path = RESULTS_DIR / "phase20_archive_stats_enc.json"
    fam_breakdown = {}
    mode_counts = {}
    if enc_stats_path.exists():
        with open(enc_stats_path, "r", encoding="utf-8") as fp:
            es = json.load(fp)
            fam_breakdown = es.get("family_breakdown", {})
            mode_counts = es.get("mode_counts", {})

    out = {
        "phase": 20,
        "archive_path": str(args.archive),
        "archive_bytes": arch_size,
        "raw_bytes": tot_w * 2,
        "total_weights": tot_w,
        "bpw": round(bpw, 5),
        "savings_pct": round(sav, 3),
        "tensors_verified": len(decoded_hashes),
        "sha256_match": "452/452",
        "eof_exact": True,
        "decode_time_s": round(elapsed, 2),
        "peak_rss_mb": round(rss_mb(), 1),
        "mode_counts": mode_counts,
        "family_breakdown": fam_breakdown,
    }
    out_path = RESULTS_DIR / "phase20_archive_verified.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)

    log_experiment(
        exp_id="p20_standalone_archive",
        phase="20",
        hypothesis="2D Row-OMP x Column-Cholesky + W=6 + Whitened-IRLS + Streaming 64-bit CDF + embed B=512 K=12",
        scope="full_model_452_tensors",
        split="standalone_separate_process_sha256",
        n_weights=tot_w,
        baseline_bpw=10.23430,
        metric_in_sample=bpw,
        metric_heldout=bpw,
        overhead_bpw=0.0,
        net_gain_bpw=10.23430 - bpw,
        status="PASS" if sav >= 36.2 else "PARTIAL",
        details={"archive_bytes": arch_size, "savings_pct": round(sav, 3), "decode_time_s": round(elapsed, 2), "mode_counts": mode_counts},
    )

    print(
        f"\n[VERIFIED 452/452 SHA-256 MATCH] {args.archive}: {arch_size:,} B, {bpw:.5f} bpw, "
        f"{sav:.3f}% savings, EOF={eof_pos}=={arch_size}, time={elapsed:.1f}s, RSS={rss_mb():.0f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
