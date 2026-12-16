"""Phase 18 Standalone Independent Archive Decoder & 452/452 SHA-256 Bit-Exact Verifier.
NEVER imports safetensors or accesses the original model file.
Reconstructs all 452 BF16 tensors solely from results/qwen3.5-0.8B.p18.bin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import numpy as np

from common import RESULTS_DIR, bf16_from_ulp_residual, bf16_u16_to_float, cleanup, log_experiment, zigzag_decode
from p18_codec_core import (
    N_LUT,
    cdf_decode_u16,
    decode_rans_u8_bytes,
    read_cdf_matrix,
    read_joint_u16_rans,
    read_omp_indices,
    read_quant_1d,
    unpack_bits,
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


def decode_embed_omp_record(f: BinaryIO, shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    n_rows, n_cols = shape
    B_emb, k_omp = struct.unpack("<HB", f.read(3))
    n_dups = struct.unpack("<I", f.read(4))[0]
    dup_bytes = (n_rows + 7) // 8
    is_dup = np.unpackbits(np.frombuffer(f.read(dup_bytes), dtype=np.uint8))[:n_rows].astype(bool)
    dup_src = np.zeros(n_rows, dtype=np.int32)
    if n_dups > 0:
        dup_src[is_dup] = unpack_bits(f.read((n_dups * 18 + 7) // 8), n_dups, 18)

    col_sig_q = read_quant_1d(f, n_cols, is_log2=True)
    uniq_ids = np.where(~is_dup)[0]
    rn_uniq_q = read_quant_1d(f, uniq_ids.size, is_log2=True)
    row_mult_all = np.ones(n_rows, dtype=np.float32)
    row_mult_all[uniq_ids] = rn_uniq_q

    lut_y = np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64)
    dec_u16_all = np.empty((n_rows, n_cols), dtype=np.uint16)

    for bi, b0 in enumerate(range(0, n_rows, B_emb)):
        b1 = min(b0 + B_emb, n_rows)
        m_u = ~is_dup[b0:b1]
        n_u = int(m_u.sum())
        if bi > 0 and n_u > 0:
            wq_u = np.empty((n_u, k_omp), dtype=np.float32)
            for j in range(k_omp):
                wq_u[:, j] = read_quant_1d(f, n_u, is_log2=False)
            u_idx = read_omp_indices(f, n_u, k_omp, b0)
            mu_u = np.zeros((n_u, n_cols), dtype=np.float32)
            for j in range(k_omp):
                mu_u += wq_u[:, j : j + 1] * bf16_u16_to_float(dec_u16_all[u_idx[:, j]])
        elif n_u > 0:
            mu_u = np.zeros((n_u, n_cols), dtype=np.float32)

        if n_u > 0:
            sig_u = (row_mult_all[b0:b1][m_u, None] * col_sig_q[None, :]).astype(np.float32)
            blen = struct.unpack("<I", f.read(4))[0]
            dec_u = cdf_decode_u16(f.read(blen), (n_u, n_cols), mu_u, sig_u, lut_y)

        ptr = 0
        for i in range(b1 - b0):
            gi = b0 + i
            if not is_dup[gi]:
                dec_u16_all[gi] = dec_u[ptr]
                ptr += 1
            else:
                dec_u16_all[gi] = dec_u16_all[int(dup_src[gi])]

    return dec_u16_all, dec_u16_all[0:n_rows:2].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=RESULTS_DIR / "qwen3.5-0.8B.p18.bin")
    parser.add_argument("--ref-sha", type=Path, default=RESULTS_DIR / "ref_sha256_452.json")
    args = parser.parse_args()

    t0 = time.time()
    arch_size = os.path.getsize(args.archive)
    with open(args.ref_sha, "r", encoding="utf-8") as fp:
        ref_hashes: Dict[str, Any] = json.load(fp)

    print(f"Standalone Decoder verifying {args.archive} ({arch_size:,} B, RSS={rss_mb():.0f}MB)...", flush=True)

    decoded_hashes: Dict[str, Dict[str, Any]] = {}
    store_u16: Dict[str, np.ndarray] = {}
    embed_even_f32: Optional[np.ndarray] = None

    def record_decoded(name: str, u16: np.ndarray) -> None:
        h = hashlib.sha256(np.ascontiguousarray(u16, dtype=np.uint16).tobytes()).hexdigest()
        assert name in ref_hashes, f"Unexpected tensor {name} not in ref_hashes!"
        ref = ref_hashes[name]
        assert list(u16.shape) == ref["shape"], f"Shape mismatch for {name}: {list(u16.shape)} != {ref['shape']}"
        assert h == ref["sha256"], f"SHA-256 MISMATCH for {name}: {h} != {ref['sha256']}"
        decoded_hashes[name] = {"shape": list(u16.shape), "sha256": h}

    with open(args.archive, "rb") as f:
        magic = f.read(4)
        assert magic == b"AM18", f"Invalid archive magic: {magic!r}"
        n_records, n_luts = struct.unpack("<HB", f.read(3))
        luts = [np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64) for _ in range(n_luts)]

        for rec_i in range(n_records):
            name, shape = read_tensor_header(f)
            rec_type = struct.unpack("<B", f.read(1))[0]

            if rec_type == 0:
                u16 = read_joint_u16_rans(f, shape)
                record_decoded(name, u16)
                if "input_layernorm.weight" in name or "post_attention_layernorm.weight" in name:
                    store_u16[name] = u16

            elif rec_type == 1:
                trans_b, use_ext_b = struct.unpack("<BB", f.read(2))
                transposed = trans_b == 1
                use_ext = use_ext_b == 1
                if not use_ext and embed_even_f32 is not None and "linear_attn" in name:
                    embed_even_f32 = None
                    cleanup()
                pnames = read_parent_refs(f)
                srcs = [resolve_parent_f32(pn, store_u16) for pn in pnames]
                if use_ext:
                    assert embed_even_f32 is not None
                    ep = np.concatenate([embed_even_f32] + srcs, axis=0) if len(srcs) > 0 else embed_even_f32
                elif len(srcs) > 0:
                    ep = np.concatenate(srcs, axis=0)
                else:
                    ep = None
                u_dec = read_cdf_matrix(f, (shape[0], shape[1]), srcs, luts, extra_pool_f32=ep)
                del srcs, ep
                if "#" in name:
                    # Virtual part stored temporarily until assembled
                    store_u16[name] = u_dec
                else:
                    u_real = u_dec.T.copy() if transposed else u_dec
                    record_decoded(name, u_real)
                    # Keep in store_u16 for potential sibling nodes in same layer (stored in oriented form u_dec!)
                    store_u16[name] = u_dec

            elif rec_type == 3:
                sub_mode = struct.unpack("<B", f.read(1))[0]
                pnames = read_parent_refs(f)
                parts = [store_u16.pop(pn) for pn in pnames]
                if sub_mode == 0:
                    u_full = np.concatenate(parts, axis=0)
                elif sub_mode == 1:
                    # GQA interleave Qh, Qg -> [8, 2, 256, 1024] -> [4096, 1024]
                    u_full = np.stack([parts[0].reshape(8, 256, 1024), parts[1].reshape(8, 256, 1024)], axis=1).reshape(4096, 1024)
                elif sub_mode == 2:
                    # 2x2 Patch-Phase [4, 768, 3072] -> [3072, 3072]
                    u_full = np.stack(parts, axis=0).transpose(2, 0, 1).reshape(3072, 3072).copy()
                else:
                    raise ValueError(f"Unknown assemble sub_mode: {sub_mode}")
                record_decoded(name, u_full)
                store_u16[name] = u_full
                del parts

                # Periodically free finished layer tensors from store_u16 (keep only layernorms and current layer FullAttn q_proj/v_proj)
                if len(store_u16) > 24:
                    cur_layer_pref = name.rsplit(".", 2)[0]
                    to_del = [
                        k for k in list(store_u16.keys())
                        if "#" not in k and "layernorm" not in k and not k.startswith(cur_layer_pref)
                    ]
                    for k in to_del:
                        del store_u16[k]
                    cleanup()

            elif rec_type == 4:
                u16, emb_ev_u16 = decode_embed_omp_record(f, (shape[0], shape[1]))
                record_decoded(name, u16)
                embed_even_f32 = bf16_u16_to_float(emb_ev_u16)
                del u16, emb_ev_u16
                cleanup()
                print(f"  [DECODED+SHA256 OK] embed_tokens ({time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB)", flush=True)

            elif rec_type == 5:
                u3 = np.empty((48, 48, 768), dtype=np.uint16)
                u3[:, 0, :] = read_joint_u16_rans(f, (48, 768))
                u3[0, 1:, :] = read_joint_u16_rans(f, (47, 768))
                sig_pos = struct.unpack("<f", f.read(4))[0]
                lut_pos = np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64)
                dec_pos = np.zeros((48, 48, 768), dtype=np.float32)
                dec_pos[:, 0, :] = bf16_u16_to_float(u3[:, 0, :])
                dec_pos[0, 1:, :] = bf16_u16_to_float(u3[0, 1:, :])
                for d in range(2, 95):
                    coords = [(r, d - r) for r in range(1, 48) if 1 <= d - r < 48]
                    if not coords:
                        continue
                    rs = np.array([c[0] for c in coords])
                    cs = np.array([c[1] for c in coords])
                    mu_d = (0.8141 * dec_pos[rs, cs - 1, :] + 0.7770 * dec_pos[rs - 1, cs, :] - 0.5934 * dec_pos[rs - 1, cs - 1, :]).astype(np.float32)
                    blen = struct.unpack("<I", f.read(4))[0]
                    dec_u_d = cdf_decode_u16(f.read(blen), (len(coords), 768), mu_d, np.full_like(mu_d, sig_pos), lut_pos)
                    u3[rs, cs, :] = dec_u_d
                    dec_pos[rs, cs, :] = bf16_u16_to_float(dec_u_d)
                record_decoded(name, u3.reshape(shape))
                del u3, dec_pos

            elif rec_type == 6:
                u5 = np.empty(shape, dtype=np.uint16)
                u5[:, :, 0, :, :] = read_joint_u16_rans(f, (shape[0], shape[1], shape[3], shape[4]))
                alpha_t = float(np.frombuffer(f.read(2), dtype=np.float16)[0])
                sig_t1 = struct.unpack("<f", f.read(4))[0]
                lut_t1 = np.frombuffer(f.read(N_LUT * 4), dtype=np.float32).astype(np.float64)
                blen = struct.unpack("<I", f.read(4))[0]
                mu_t1 = (alpha_t * bf16_u16_to_float(u5[:, :, 0, :, :])).astype(np.float32)
                u5[:, :, 1, :, :] = cdf_decode_u16(f.read(blen), mu_t1.shape, mu_t1, np.full_like(mu_t1, sig_t1), lut_t1)
                record_decoded(name, u5)

            elif rec_type == 7:
                pnames = read_parent_refs(f)
                pu = store_u16[pnames[0]]
                n_el = int(np.prod(shape))
                zz = decode_rans_u8_bytes(f, n_el).astype(np.uint32)
                res_ulp = zigzag_decode(zz).reshape(shape)
                u16 = bf16_from_ulp_residual(pu, res_ulp)
                record_decoded(name, u16)
                store_u16[name] = u16

            else:
                raise ValueError(f"Unknown rec_type: {rec_type}")

        assert f.tell() == arch_size, f"Trailing bytes in archive: {f.tell()} != {arch_size}"

    assert len(decoded_hashes) == 452, f"Expected 452 tensors, got {len(decoded_hashes)}"
    tot_w = 873_436_192
    bpw = arch_size * 8.0 / tot_w
    sav = (1.0 - arch_size / (tot_w * 2)) * 100.0
    print(f"\n=== STANDALONE DECODE VERIFIED: {len(decoded_hashes)}/452 TENSORS 100% SHA-256 BIT-EXACT ===")
    print(f"Archive size: {arch_size:,} B | Bitrate: {bpw:.5f} bpw | Savings: {sav:.3f}% ({time.time()-t0:.1f}s)")

    with open(RESULTS_DIR / "phase18_archive_stats_enc.json", "r", encoding="utf-8") as fp:
        enc_stats = json.load(fp)
    enc_stats["standalone_verified_tensors"] = len(decoded_hashes)
    enc_stats["all_sha256_bit_exact"] = True
    enc_stats["decode_sec"] = round(time.time() - t0, 2)
    with open(RESULTS_DIR / "phase18_archive_verified.json", "w", encoding="utf-8") as fp:
        json.dump(enc_stats, fp, indent=2)

    log_experiment(
        exp_id="P18_standalone_archive_verified",
        phase="18",
        hypothesis="Standalone archive with embed OMP + per-layer DeltaNet/ViT/MLP/FullAttn DAG+OMP + 2x2 merger DAG surpasses 35.7% with 100% separate-process SHA-256 verification",
        scope="all_452_bf16_tensors",
        split="standalone_separate_process_sha256",
        n_weights=tot_w,
        baseline_bpw=10.39805,
        metric_in_sample=round(bpw, 5),
        metric_heldout=round(bpw, 5),
        overhead_bpw=0.0,
        net_gain_bpw=round(10.39805 - bpw, 6),
        status="positive",
        details={"archive_bytes": arch_size, "savings_pct": round(sav, 3), "saved_vs_phase17_bytes": 1135253657 - arch_size},
    )


if __name__ == "__main__":
    main()
