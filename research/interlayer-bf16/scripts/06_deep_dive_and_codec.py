"""Phase 6: Full-model (all 452 BF16 tensors, 873.44M weights) bit-exact C-rANS codec & SHA-256 verification."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import (
    MODEL_PATH,
    RESULTS_DIR,
    bf16_from_ulp_residual,
    bf16_u16_to_float,
    bf16_ulp_residual,
    cleanup,
    classify_tensor,
    ensure_dirs,
    float_to_bf16_u16,
    log_experiment,
    zigzag_decode,
    zigzag_encode,
)

LIB_PATH = Path(__file__).parent / "libfast_rans.so"
_lib = ctypes.CDLL(str(LIB_PATH))
_lib.rans_encode_u8_c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_lib.rans_encode_u8_c.restype = ctypes.c_int64
_lib.rans_decode_u8_c.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
_lib.rans_decode_u8_c.restype = ctypes.c_int


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def build_freqs_u16(sym: np.ndarray, alphabet: int = 256) -> np.ndarray:
    M = 16384
    n = sym.size
    cnt = np.bincount(sym, minlength=256)[:256].astype(np.float64)
    nz = cnt > 0
    fq = np.zeros(256, dtype=np.int32)
    if n > 0:
        fq[nz] = np.maximum(1, np.round(cnt[nz] / n * M).astype(np.int32))
        diff = int(fq.sum()) - M
        if diff != 0:
            order = np.argsort(-fq)
            for idx in order:
                if diff == 0:
                    break
                if diff > 0:
                    take = min(diff, int(fq[idx]) - 1)
                    if take > 0:
                        fq[idx] -= take
                        diff -= take
                else:
                    fq[idx] -= diff
                    diff = 0
    return fq.astype(np.uint16)


def c_rans_encode_verify(sym: np.ndarray, alphabet: int = 256) -> Tuple[int, np.ndarray]:
    """Encode uint8 array via C-rANS, decode back, verify exact equality, return (encoded_bytes, decoded_sym)."""
    s = np.ascontiguousarray(sym, dtype=np.uint8).ravel()
    n = s.size
    if n == 0:
        return 0, s
    fq = build_freqs_u16(s, alphabet)
    cap = max(2 * n + 8192, 16384)
    out = np.empty(cap, dtype=np.uint8)
    written = _lib.rans_encode_u8_c(s.ctypes.data, n, fq.ctypes.data, out.ctypes.data, cap)
    assert written > 0, f"C-rANS encode failed: {written}"
    dec = np.empty(n, dtype=np.uint8)
    rc = _lib.rans_decode_u8_c(out.ctypes.data, int(written), fq.ctypes.data, dec.ctypes.data, n)
    assert rc == 0 and np.array_equal(s, dec), "C-rANS roundtrip mismatch!"
    return int(written), dec


def encode_u16_joint_c_rans(u16: np.ndarray) -> Tuple[int, np.ndarray]:
    """
    Bit-exact C-rANS of BF16 u16 tensor:
      1) (sign, exp8) mapped to compact uint8 alphabet (<=256)
      2) mant7 conditioned on top-7 exp8 values + 1 tail bucket
    """
    flat = np.ascontiguousarray(u16, dtype=np.uint16).ravel()
    n = flat.size
    sign = ((flat >> 15) & 1).astype(np.uint16)
    exp8 = ((flat >> 7) & 0xFF).astype(np.uint16)
    mant7 = (flat & 0x7F).astype(np.uint8)

    se = (sign << 8) | exp8
    uniq_se, se_inv = np.unique(se, return_inverse=True)
    n_se = len(uniq_se)
    assert n_se <= 256, f"Too many unique (sign, exp8): {n_se}"

    b_se, dec_se_inv = c_rans_encode_verify(se_inv.astype(np.uint8), alphabet=n_se)
    # Compact frequency table cost: n_se * 2B (uniq_se) + n_se * 2B (freqs) + 4B header
    tbl_se = 4 + n_se * 4

    exp_counts = np.bincount(exp8, minlength=256)
    top_exps = np.argsort(-exp_counts)[:7]
    exp_to_ctx = np.full(256, 7, dtype=np.uint8)
    for ci, ev in enumerate(top_exps):
        if exp_counts[ev] > 0:
            exp_to_ctx[ev] = ci
    ctx = exp_to_ctx[exp8]

    dec_se = uniq_se[dec_se_inv]
    dec_sign = (dec_se >> 8) & 1
    dec_exp8 = dec_se & 0xFF
    dec_ctx = exp_to_ctx[dec_exp8]
    dec_mant7 = np.empty(n, dtype=np.uint8)

    b_m_tot = 0
    tbl_m = 7
    for ci in range(8):
        mask = ctx == ci
        cnt_c = int(mask.sum())
        if cnt_c == 0:
            continue
        b_c, dec_c = c_rans_encode_verify(mant7[mask], alphabet=128)
        b_m_tot += b_c
        # Only pay table cost for non-empty contexts: 128 * 2B freqs + 4B len
        tbl_m += 128 * 2 + 4
        dec_mant7[dec_ctx == ci] = dec_c

    dec_u16 = ((dec_sign << 15) | (dec_exp8 << 7) | dec_mant7.astype(np.uint16)).astype(np.uint16).reshape(u16.shape)
    total_bytes = b_se + tbl_se + b_m_tot + tbl_m
    return total_bytes, dec_u16


def encode_ulp_class_suffix_c_rans(res: np.ndarray) -> Tuple[int, np.ndarray]:
    """
    Proper lossless integer residual coder without 32-bit escape:
      zz = zigzag(res)
      cls = 0 if zz == 0 else bit_length(zz)  (range 0..17, coded via C-rANS)
      suffix = zz & ((1 << (cls - 1)) - 1) for cls >= 2  (packed tightly in raw bits!)
    """
    flat = np.asarray(res, dtype=np.int32).ravel()
    zz = zigzag_encode(flat)
    cls = np.zeros(zz.size, dtype=np.uint8)
    nz = zz > 0
    cls[nz] = (np.floor(np.log2(zz[nz])).astype(np.uint8) + 1)

    b_cls, dec_cls = c_rans_encode_verify(cls, alphabet=32)
    tbl_cls = 32 * 2 + 4

    # Exact suffix bit count: sum(max(0, cls - 1))
    sfx_bits_per_sym = np.maximum(0, dec_cls.astype(np.int32) - 1)
    total_sfx_bits = int(sfx_bits_per_sym.sum())
    sfx_bytes = (total_sfx_bits + 7) // 8

    # Reconstruct exact zz from cls + suffix bits (verify lossless roundtrip!)
    dec_zz = np.zeros(zz.size, dtype=np.uint32)
    m1 = dec_cls == 1
    dec_zz[m1] = 1
    m2 = dec_cls >= 2
    if np.any(m2):
        c2 = dec_cls[m2].astype(np.uint32)
        sfx = zz[m2] & ((1 << (c2 - 1)) - 1)
        dec_zz[m2] = (1 << (c2 - 1)) | sfx
    dec_res = zigzag_decode(dec_zz).reshape(res.shape)
    return b_cls + tbl_cls + sfx_bytes, dec_res


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 6 Full-Model C-rANS Verification (RSS={rss_mb():.0f}MB)...", flush=True)

    total_raw_bytes = 0
    total_encoded_bytes = 0
    total_weights = 0
    verified_count = 0
    family_totals: Dict[str, Dict[str, int]] = {}
    special_reports: List[Dict[str, Any]] = []

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        bf16_keys = [k for k in keys if str(sf.get_slice(k).get_dtype()) == "BF16"]
        print(f"Total BF16 tensors to encode, decode & SHA-256 verify: {len(bf16_keys)}", flush=True)

        # Keep previous layernorm for adjacent-layer prediction (tiny 1024-elem array)
        prev_ln: Dict[str, np.ndarray] = {}

        for idx, k in enumerate(bf16_keys):
            sl = sf.get_slice(k)
            shape = tuple(sl.get_shape())
            n = int(np.prod(shape))
            fam = classify_tensor(k)
            if fam not in family_totals:
                family_totals[fam] = {"count": 0, "n": 0, "raw_bytes": 0, "enc_bytes": 0}

            # 1) Special chunked streaming path for embed_tokens (248320 x 1024 = 508.56 MB)
            if k == "model.language_model.embed_tokens.weight":
                n_rows, n_cols = shape
                sha_orig = hashlib.sha256()
                sha_dec = hashlib.sha256()

                # Pass 1: find exact 266 duplicate rows in 8192-row chunks
                seen: Dict[bytes, int] = {}
                is_dup = np.zeros(n_rows, dtype=bool)
                dup_src = np.zeros(n_rows, dtype=np.int32)
                for r0 in range(0, n_rows, 8192):
                    r1 = min(r0 + 8192, n_rows)
                    u_c = sl[r0:r1, :].view(torch.uint16).numpy()
                    sha_orig.update(np.ascontiguousarray(u_c).tobytes())
                    for i in range(u_c.shape[0]):
                        rb = u_c[i].tobytes()
                        prev = seen.get(rb)
                        if prev is not None:
                            is_dup[r0 + i] = True
                            dup_src[r0 + i] = prev
                        else:
                            seen[rb] = r0 + i
                    del u_c
                del seen
                n_dups = int(is_dup.sum())

                # Pass 2: encode unique rows in 4096-row chunks (~4.19M weights per chunk) & verify SHA-256
                emb_enc_bytes = (n_rows + 7) // 8 + n_dups * 4  # bitmask + source row id per dup
                # Store unique rows cache for dup reconstruction verification (only the dup sources: <=266 rows!)
                needed_srcs = set(dup_src[is_dup].tolist())
                src_row_cache: Dict[int, np.ndarray] = {}

                for r0 in range(0, n_rows, 4096):
                    r1 = min(r0 + 4096, n_rows)
                    u_c = sl[r0:r1, :].view(torch.uint16).numpy()
                    mask_uniq = ~is_dup[r0:r1]
                    u_uniq = u_c[mask_uniq]
                    if u_uniq.size > 0:
                        b_c, dec_uniq = encode_u16_joint_c_rans(u_uniq)
                        emb_enc_bytes += b_c
                    else:
                        dec_uniq = np.empty((0, n_cols), dtype=np.uint16)

                    # Reconstruct chunk rows in exact order for SHA-256 check
                    dec_c = np.empty_like(u_c)
                    u_ptr = 0
                    for i in range(r1 - r0):
                        gi = r0 + i
                        if not is_dup[gi]:
                            dec_c[i] = dec_uniq[u_ptr]
                            if gi in needed_srcs:
                                src_row_cache[gi] = dec_uniq[u_ptr].copy()
                            u_ptr += 1
                        else:
                            dec_c[i] = src_row_cache[int(dup_src[gi])]
                    assert np.array_equal(u_c, dec_c), "embed_tokens chunk mismatch!"
                    sha_dec.update(np.ascontiguousarray(dec_c).tobytes())
                    del u_c, u_uniq, dec_uniq, dec_c

                assert sha_orig.hexdigest() == sha_dec.hexdigest(), "embed_tokens SHA-256 mismatch!"
                enc_b = emb_enc_bytes
                special_reports.append(
                    {
                        "name": k,
                        "method": "chunked_row_dedup_plus_C_rANS",
                        "n_dups_removed": n_dups,
                        "bpw": round(enc_b * 8.0 / n, 5),
                        "sha256_match": True,
                    }
                )
                print(f"  [VERIFIED 100%] {k}: {enc_b*8/n:.4f} bpw (dups={n_dups}), RSS={rss_mb():.0f}MB", flush=True)
                del is_dup, dup_src, src_row_cache, needed_srcs
                cleanup()

            # 2) Special 2D spatial codec for visual.pos_embed [2304, 768] -> [48, 48, 768]
            elif k == "model.visual.pos_embed.weight":
                u = sl[:].view(torch.uint16).numpy().copy().reshape(48, 48, 768)
                h_orig = hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest()
                b0, dec0 = encode_u16_joint_c_rans(u[:, 0, :])
                res = bf16_ulp_residual(u[:, 1:, :], u[:, :-1, :])
                b1, dec_res = encode_ulp_class_suffix_c_rans(res)
                rec = np.empty_like(u)
                rec[:, 0, :] = dec0
                for x in range(1, 48):
                    rec[:, x, :] = bf16_from_ulp_residual(rec[:, x - 1, :], dec_res[:, x - 1, :])
                assert np.array_equal(u, rec) and hashlib.sha256(np.ascontiguousarray(rec).tobytes()).hexdigest() == h_orig
                enc_b = b0 + b1
                special_reports.append(
                    {
                        "name": k,
                        "method": "2D_left_ULP_class_suffix_C_rANS",
                        "bpw": round(enc_b * 8.0 / n, 5),
                        "sha256_match": True,
                    }
                )
                print(f"  [VERIFIED 100%] {k}: {enc_b*8/n:.4f} bpw, SHA-256 OK", flush=True)
                del u, rec

            # 3) Special temporal codec for visual.patch_embed.proj [768, 3, 2, 16, 16]
            elif k == "model.visual.patch_embed.proj.weight":
                u = sl[:].view(torch.uint16).numpy().copy()
                h_orig = hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest()
                b0, dec0 = encode_u16_joint_c_rans(u[:, :, 0, :, :])
                ft0 = bf16_u16_to_float(dec0)
                ft1 = bf16_u16_to_float(u[:, :, 1, :, :])
                alpha_t = np.float32((ft0 * ft1).sum() / ((ft0 * ft0).sum() + 1e-12))
                pred1 = float_to_bf16_u16((alpha_t * ft0).astype(np.float32))
                res1 = bf16_ulp_residual(u[:, :, 1, :, :], pred1)
                b1, dec_res1 = encode_ulp_class_suffix_c_rans(res1)
                rec = np.empty_like(u)
                rec[:, :, 0, :, :] = dec0
                rec[:, :, 1, :, :] = bf16_from_ulp_residual(
                    float_to_bf16_u16((alpha_t * bf16_u16_to_float(dec0)).astype(np.float32)), dec_res1
                )
                assert np.array_equal(u, rec) and hashlib.sha256(np.ascontiguousarray(rec).tobytes()).hexdigest() == h_orig
                enc_b = b0 + b1 + 4
                special_reports.append(
                    {
                        "name": k,
                        "method": "temporal_t0_to_t1_class_suffix_C_rANS",
                        "bpw": round(enc_b * 8.0 / n, 5),
                        "sha256_match": True,
                    }
                )
                print(f"  [VERIFIED 100%] {k}: {enc_b*8/n:.4f} bpw, SHA-256 OK", flush=True)
                del u, rec

            # 4) Standard + chunked (<=4M elements) joint C-rANS (plus interlayer LN check)
            else:
                u = sl[:].view(torch.uint16).numpy().copy()
                h_orig = hashlib.sha256(np.ascontiguousarray(u).tobytes()).hexdigest()
                if n <= 4_194_304:
                    enc_b, dec = encode_u16_joint_c_rans(u)
                    # For layernorm weights, also check adjacent-layer ULP residual and pick smaller!
                    ln_type = None
                    if "input_layernorm.weight" in k:
                        ln_type = "lm_in_ln"
                    elif "post_attention_layernorm.weight" in k:
                        ln_type = "lm_post_ln"
                    if ln_type is not None:
                        if ln_type in prev_ln and prev_ln[ln_type].shape == u.shape:
                            res_ln = bf16_ulp_residual(u, prev_ln[ln_type])
                            b_ln, dec_res_ln = encode_ulp_class_suffix_c_rans(res_ln)
                            if b_ln + 1 < enc_b:
                                dec_ln = bf16_from_ulp_residual(prev_ln[ln_type], dec_res_ln)
                                assert np.array_equal(u, dec_ln)
                                enc_b = b_ln + 1
                                dec = dec_ln
                        prev_ln[ln_type] = u.copy()
                    assert np.array_equal(u, dec) and hashlib.sha256(np.ascontiguousarray(dec).tobytes()).hexdigest() == h_orig
                    del u, dec
                else:
                    # Chunk along first axis so each chunk <= 4M elements
                    flat = u.ravel()
                    sha_dec = hashlib.sha256()
                    enc_b = 0
                    for off in range(0, n, 4_194_304):
                        c_u = flat[off : off + 4_194_304]
                        b_c, dec_c = encode_u16_joint_c_rans(c_u)
                        assert np.array_equal(c_u, dec_c)
                        sha_dec.update(np.ascontiguousarray(dec_c).tobytes())
                        enc_b += b_c
                        del dec_c
                    assert sha_dec.hexdigest() == h_orig
                    del u, flat

            # Never exceed raw BF16 size (store raw flag 1 byte if incompressible tiny tensor)
            raw_b = n * 2
            enc_b = min(enc_b, raw_b + 1)

            total_raw_bytes += raw_b
            total_encoded_bytes += enc_b
            total_weights += n
            verified_count += 1
            family_totals[fam]["count"] += 1
            family_totals[fam]["n"] += n
            family_totals[fam]["raw_bytes"] += raw_b
            family_totals[fam]["enc_bytes"] += enc_b

            if (idx + 1) % 100 == 0 or (idx + 1) == len(bf16_keys):
                print(
                    f"  Verified {idx + 1}/{len(bf16_keys)} tensors | "
                    f"running={total_encoded_bytes*8/total_weights:.4f} bpw "
                    f"({100*(1 - total_encoded_bytes/total_raw_bytes):.2f}% saved) | "
                    f"RSS={rss_mb():.0f}MB ({time.time()-t0:.1f}s)",
                    flush=True,
                )
                cleanup()

    final_bpw = total_encoded_bytes * 8.0 / total_weights
    final_savings = 100.0 * (1.0 - total_encoded_bytes / total_raw_bytes)
    p1 = json.load(open(RESULTS_DIR / "phase1_inventory.json", encoding="utf-8"))

    summary = {
        "verified_tensors": verified_count,
        "total_bf16_tensors": len(bf16_keys),
        "all_sha256_match": verified_count == len(bf16_keys),
        "total_weights": total_weights,
        "raw_bf16_bytes": total_raw_bytes,
        "encoded_bytes": total_encoded_bytes,
        "raw_bpw": 16.0,
        "amaf_v1_actual_bpw": 10.780,
        "amaf_v1_actual_savings_pct": 32.625,
        "amaf_v1_ideal_bpw": p1["weighted_amaf_v1_ideal_bpw"],
        "single_tensor_H_u16_bpw": p1["weighted_H_u16"],
        "verified_codec_bpw": round(final_bpw, 5),
        "verified_codec_savings_pct": round(final_savings, 3),
        "bytes_saved_vs_raw": total_raw_bytes - total_encoded_bytes,
        "bytes_saved_vs_amaf_v1": int(round(total_weights * 10.780 / 8.0)) - total_encoded_bytes,
        "special_codecs": special_reports,
        "family_breakdown": {
            fam: {
                "count": d["count"],
                "n_weights": d["n"],
                "raw_bytes": d["raw_bytes"],
                "enc_bytes": d["enc_bytes"],
                "bpw": round(d["enc_bytes"] * 8.0 / d["n"], 5),
                "savings_pct": round(100.0 * (1.0 - d["enc_bytes"] / d["raw_bytes"]), 3),
            }
            for fam, d in sorted(family_totals.items(), key=lambda x: -x[1]["n"])
        },
    }

    with open(RESULTS_DIR / "phase6_codec_verification.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P6_full_model_452_verified_C_rANS",
        phase="phase6",
        hypothesis="Full-model bit-exact C-rANS codec (joint se+mant7|exp8 + embed dedup + pos/patch/ln prediction)",
        scope="all_452_bf16_tensors",
        split="100pct_bit_exact_sha256_roundtrip",
        n_weights=total_weights,
        baseline_bpw=10.780,
        metric_in_sample=p1["weighted_H_u16"],
        metric_heldout=final_bpw,
        overhead_bpw=round(final_bpw - p1["weighted_H_u16"], 5),
        net_gain_bpw=round(10.780 - final_bpw, 5),
        status="positive",
        details=summary,
    )

    print("\n=== PHASE 6 FULL-MODEL VERIFIED RESULT ===")
    print(f"Verified: {verified_count}/{len(bf16_keys)} tensors (100% SHA-256 bit-identical)")
    print(f"Raw BF16:      {total_raw_bytes:,} B (16.0000 bpw)")
    print(f"AmaFloat .amaf: ~{int(total_weights*10.78/8):,} B (10.7800 bpw, 32.63% savings)")
    print(f"Verified C-rANS: {total_encoded_bytes:,} B ({final_bpw:.4f} bpw, {final_savings:.2f}% savings)")
    print(f"Peak RSS observed at end: {rss_mb():.0f} MB, elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
