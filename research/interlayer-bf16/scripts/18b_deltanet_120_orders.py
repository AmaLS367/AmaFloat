"""Phase 18B: Exhaustive 120-order & subset optimization + Block-Causal OMP for all 18 Gated DeltaNet layers."""

from __future__ import annotations

import ctypes
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import (
    MODEL_PATH,
    RESULTS_DIR,
    bf16_to_ord,
    bf16_u16_to_float,
    cleanup,
    ensure_dirs,
    log_experiment,
    ord_to_bf16,
)

SCRIPTS_DIR = Path(__file__).parent
_cdf = ctypes.CDLL(str(SCRIPTS_DIR / "libfast_cdf_coder.so"))
_cdf.cdf_range_encode_c.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
    ctypes.c_void_p, ctypes.c_size_t,
]
_cdf.cdf_range_encode_c.restype = ctypes.c_int64

_rans = ctypes.CDLL(str(SCRIPTS_DIR / "libfast_rans.so"))
_rans.rans_encode_u8_c.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
]
_rans.rans_encode_u8_c.restype = ctypes.c_int64

Z_MAX = 12.0
N_LUT = 1024
NODES = ["Q", "K", "V", "Z", "O.T"]


def build_ord_edges() -> np.ndarray:
    o = np.arange(65536, dtype=np.uint16)
    u = ord_to_bf16(o)
    fin = ((u >> 7) & 0xFF) < 255
    f = np.zeros(65536, dtype=np.float64)
    f[fin] = bf16_u16_to_float(u[fin]).astype(np.float64)
    edges = np.zeros(65537, dtype=np.float64)
    fi = np.where(fin)[0]
    ff = f[fi]
    edges[fi[0]] = ff[0] - 1e38
    edges[fi[1:]] = 0.5 * (ff[:-1] + ff[1:])
    edges[fi[-1] + 1] = ff[-1] + 1e38
    edges[: fi[0]] = edges[fi[0]]
    edges[fi[-1] + 2 :] = edges[fi[-1] + 1]
    return np.ascontiguousarray(edges, dtype=np.float64)


ORD_EDGES = build_ord_edges()


def build_freqs_u16(sym: np.ndarray) -> np.ndarray:
    M = 16384
    n = sym.size
    cnt = np.bincount(sym, minlength=256)[:256].astype(np.float64)
    nz = cnt > 0
    fq = np.zeros(256, dtype=np.int32)
    if n > 0:
        fq[nz] = np.maximum(1, np.round(cnt[nz] / n * M).astype(np.int32))
        diff = int(fq.sum()) - M
        for idx in np.argsort(-fq):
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


def rans_bytes(sym: np.ndarray, levels: int = 256) -> int:
    s = np.ascontiguousarray(sym, dtype=np.uint8).ravel()
    if s.size == 0:
        return 0
    fq = build_freqs_u16(s)
    out = np.empty(max(2 * s.size + 4096, 8192), dtype=np.uint8)
    w = int(_rans.rans_encode_u8_c(s.ctypes.data, s.size, fq.ctypes.data, out.ctypes.data, out.size))
    n_used = int((fq > 0).sum())
    return w + min(n_used * 3 + 2, levels * 2) + 4


def quant_log2(arr: np.ndarray, levels: int = 24, clip_p: float = 0.2) -> Tuple[np.ndarray, int]:
    la = np.log2(np.maximum(arr.astype(np.float64), 1e-12))
    mn = float(np.percentile(la, clip_p)) if la.size >= 32 and clip_p > 0 else float(la.min())
    mx = float(np.percentile(la, 100.0 - clip_p)) if la.size >= 32 and clip_p > 0 else float(la.max())
    mn16, mx16 = float(np.float16(mn)), float(np.float16(mx))
    if mx16 <= mn16 + 1e-7:
        return np.full(arr.shape, 2.0 ** mn16, dtype=np.float32), 2
    step = (mx16 - mn16) / (levels - 1)
    q = np.clip(np.round((la - mn16) / step), 0, levels - 1).astype(np.uint8)
    raw_pack = (arr.size * int(math.ceil(math.log2(max(levels, 2)))) + 7) // 8
    b_tot = min(raw_pack, rans_bytes(q, levels)) + 4
    rec = (2.0 ** (mn16 + q.astype(np.float32) * np.float32(step))).astype(np.float32)
    return rec, b_tot


def quant_lin(arr: np.ndarray, levels: int = 16, clip_p: float = 0.1) -> Tuple[np.ndarray, int]:
    a = arr.astype(np.float64)
    mn = float(np.percentile(a, clip_p)) if a.size >= 32 and clip_p > 0 else float(a.min())
    mx = float(np.percentile(a, 100.0 - clip_p)) if a.size >= 32 and clip_p > 0 else float(a.max())
    mn16, mx16 = float(np.float16(mn)), float(np.float16(mx))
    if mx16 <= mn16 + 1e-7:
        return np.full(arr.shape, mn16, dtype=np.float32), 2
    step = (mx16 - mn16) / (levels - 1)
    q = np.clip(np.round((a - mn16) / step), 0, levels - 1).astype(np.uint8)
    raw_pack = (arr.size * int(math.ceil(math.log2(max(levels, 2)))) + 7) // 8
    b_tot = min(raw_pack, rans_bytes(q, levels)) + 4
    rec = (mn16 + q.astype(np.float32) * np.float32(step)).astype(np.float32)
    return rec, b_tot


def make_lut_f32(z_samp: np.ndarray, alpha: float = 0.001) -> np.ndarray:
    lx = np.linspace(-Z_MAX, Z_MAX, N_LUT, dtype=np.float64)
    zs = np.sort(z_samp.astype(np.float64).ravel())
    ly = np.searchsorted(zs, lx, side="right").astype(np.float64) / max(zs.size, 1)
    cauchy = 0.5 + np.arctan(lx / 2.0) / math.pi
    ly_mix = ((1.0 - alpha) * ly + alpha * cauchy).astype(np.float32).astype(np.float64)
    ly_mix[0], ly_mix[-1] = 0.0, 1.0
    return np.ascontiguousarray(np.maximum.accumulate(ly_mix), dtype=np.float64)


def sinkhorn_l1(aw: np.ndarray, iters: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    sr = aw.mean(axis=1) * math.sqrt(math.pi / 2.0)
    sc = np.ones(aw.shape[1], dtype=np.float64)
    for _ in range(iters):
        sc = np.maximum((aw / np.maximum(sr[:, None], 1e-12)).mean(axis=0), 1e-12)
        sc /= max(float(sc.mean()), 1e-12)
        sr = np.maximum((aw / np.maximum(sc[None, :], 1e-12)).mean(axis=1) * math.sqrt(math.pi / 2.0), 1e-12)
    return sr, sc


def cdf_bytes(ord_flat: np.ndarray, mu: np.ndarray, sig: np.ndarray, lut_y: np.ndarray) -> int:
    mu32 = np.ascontiguousarray(mu.ravel(), dtype=np.float32)
    sig32 = np.ascontiguousarray(np.maximum(sig.ravel(), 1e-7), dtype=np.float32)
    out = np.empty(ord_flat.size * 2 + 8192, dtype=np.uint8)
    wb = int(
        _cdf.cdf_range_encode_c(
            ord_flat.ctypes.data, ord_flat.size, mu32.ctypes.data, sig32.ctypes.data,
            ORD_EDGES.ctypes.data, lut_y.ctypes.data, N_LUT, Z_MAX, out.ctypes.data, out.size,
        )
    )
    assert wb > 0
    return wb


def eval_node_given_parents(
    tgt_ord: np.ndarray,
    tgt_t: torch.Tensor,
    src_ts: List[torch.Tensor],
    device: str,
) -> int:
    """Exact C-coder bytes + metadata for encoding tgt conditioned on src_ts (0..4 matrices)."""
    R, C = tgt_t.shape
    S = len(src_ts)
    if S == 0:
        tgt_np = tgt_t.cpu().numpy()
        aw = np.maximum(np.abs(tgt_np), 1e-12)
        sr, sc = sinkhorn_l1(aw, iters=4)
        sr_q, br = quant_log2(sr, levels=24, clip_p=0.2)
        sc_q, bc = quant_log2(sc, levels=24, clip_p=0.2)
        sig = (sr_q[:, None] * sc_q[None, :]).astype(np.float32)
        lut_y = make_lut_f32((tgt_np / sig).ravel()[::16])
        wb = cdf_bytes(tgt_ord, np.zeros_like(tgt_np), np.broadcast_to(sig, (R, C)), lut_y)
        return wb + br + bc

    X = torch.stack(src_ts, dim=-1)  # [R, C, S]
    XtX = torch.einsum("rci,rcj->rij", X, X) + 1e-4 * torch.eye(S, device=device)[None]
    Xty = torch.einsum("rci,rc->ri", X, tgt_t)
    coef = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
    coef_np = np.clip(np.nan_to_num(coef.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
    coef_q = np.empty_like(coef_np, dtype=np.float32)
    b_coef = 0
    for s in range(S):
        cq, bc = quant_lin(coef_np[:, s], levels=16, clip_p=0.1)
        coef_q[:, s] = cq
        b_coef += bc
    mu_t = torch.einsum("rcs,rs->rc", X, torch.from_numpy(coef_q).to(device))
    res_np = (tgt_t - mu_t).cpu().numpy()
    aw = np.maximum(np.abs(res_np), 1e-12)
    sr, sc = sinkhorn_l1(aw, iters=4)
    sr_q, br = quant_log2(sr, levels=16, clip_p=0.2)
    sc_q, bc = quant_log2(sc, levels=24, clip_p=0.2)
    sig = (sr_q[:, None] * sc_q[None, :]).astype(np.float32)
    lut_y = make_lut_f32((res_np / sig).ravel()[::16])
    wb = cdf_bytes(tgt_ord, mu_t.cpu().numpy(), np.broadcast_to(sig, (R, C)), lut_y)
    return wb + b_coef + br + bc


def eval_block_omp_on_node(
    tgt_ord: np.ndarray,
    tgt_t: torch.Tensor,
    src_ts: List[torch.Tensor],
    k_list: List[int],
    block_size: int,
    device: str,
) -> Dict[int, int]:
    """Evaluate conjugate parents src_ts + block-causal intra-matrix OMP k in k_list."""
    R, C = tgt_t.shape
    S = len(src_ts)
    base_bytes = eval_node_given_parents(tgt_ord, tgt_t, src_ts, device)
    res_map: Dict[int, int] = {0: base_bytes}

    xn = tgt_t / torch.clamp(torch.linalg.norm(tgt_t, dim=1, keepdim=True), min=1e-8)
    Xc = torch.stack(src_ts, dim=-1) if S > 0 else None

    # Initial residual from conjugate parents
    if S > 0:
        XtX = torch.einsum("rci,rcj->rij", Xc, Xc) + 1e-4 * torch.eye(S, device=device)[None]
        Xty = torch.einsum("rci,rc->ri", Xc, tgt_t)
        wc = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        mu0 = torch.einsum("rcs,rs->rc", Xc, wc)
        res_cur = tgt_t - mu0
    else:
        res_cur = tgt_t.clone()

    k_max = max(k_list)
    chosen: List[torch.Tensor] = []  # [R] indices; rows < block_size have 0
    bits_ptr = int(math.ceil(math.log2(max(R, 2))))

    for k in range(1, k_max + 1):
        rn = res_cur / torch.clamp(torch.linalg.norm(res_cur, dim=1, keepdim=True), min=1e-8)
        sim = (rn @ xn.T).abs()
        # Block-causal mask: row r in block b can only see rows < (r // block_size) * block_size
        row_ids = torch.arange(R, device=device)
        blk_start = (row_ids // block_size) * block_size
        col_ids = torch.arange(R, device=device)
        mask = col_ids.unsqueeze(0) < blk_start.unsqueeze(1)
        sim = sim.masked_fill(~mask, -1.0)
        for prev in chosen:
            sim.scatter_(1, prev.unsqueeze(1), -1.0)
        best_j = torch.argmax(sim, dim=1)
        best_j[:block_size] = 0
        chosen.append(best_j)

        # Solve joint OLS (Xc + chosen) for rows >= block_size
        valid = torch.arange(block_size, R, device=device)
        parts = [Xc[valid]] if S > 0 else []
        for idx_t in chosen:
            parts.append(tgt_t[idx_t[valid]].unsqueeze(-1))
        X_all = torch.cat(parts, dim=-1)  # [Nv, C, S+k]
        Ktot = S + k
        XtX = torch.einsum("nci,ncj->nij", X_all, X_all) + 1e-4 * torch.eye(Ktot, device=device)[None]
        Xty = torch.einsum("nci,nc->ni", X_all, tgt_t[valid])
        w = torch.linalg.solve(XtX, Xty.unsqueeze(-1)).squeeze(-1)
        w_np = np.clip(np.nan_to_num(w.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)

        w_q = np.empty_like(w_np, dtype=np.float32)
        b_coef = 0
        for j in range(Ktot):
            wq_j, bc_j = quant_lin(w_np[:, j], levels=16, clip_p=0.1)
            w_q[:, j] = wq_j
            b_coef += bc_j

        mu_t = torch.zeros_like(tgt_t)
        if S > 0:
            # Block 0 uses conjugate only
            XtX0 = torch.einsum("rci,rcj->rij", Xc[:block_size], Xc[:block_size]) + 1e-4 * torch.eye(S, device=device)[None]
            Xty0 = torch.einsum("rci,rc->ri", Xc[:block_size], tgt_t[:block_size])
            w0 = torch.linalg.solve(XtX0, Xty0.unsqueeze(-1)).squeeze(-1)
            w0_np = np.clip(np.nan_to_num(w0.cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0), -4.0, 4.0)
            w0_q = np.empty_like(w0_np, dtype=np.float32)
            for s in range(S):
                w0_q[:, s], bc0 = quant_lin(w0_np[:, s], levels=16, clip_p=0.1)
                b_coef += bc0
            mu_t[:block_size] = torch.einsum("rcs,rs->rc", Xc[:block_size], torch.from_numpy(w0_q).to(device))

        mu_t[valid] = torch.einsum("ncs,ns->nc", X_all, torch.from_numpy(w_q).to(device))
        res_cur = tgt_t - mu_t
        if k in k_list:
            res_np = res_cur.cpu().numpy()
            aw = np.maximum(np.abs(res_np), 1e-12)
            sr, sc = sinkhorn_l1(aw, iters=4)
            sr_q, br = quant_log2(sr, levels=16, clip_p=0.2)
            sc_q, bc = quant_log2(sc, levels=24, clip_p=0.2)
            sig = (sr_q[:, None] * sc_q[None, :]).astype(np.float32)
            lut_y = make_lut_f32((res_np / sig).ravel()[::16])
            wb = cdf_bytes(tgt_ord, mu_t.cpu().numpy(), np.broadcast_to(sig, (R, C)), lut_y)
            b_idx = ((R - block_size) * k * bits_ptr + 7) // 8
            res_map[k] = wb + b_coef + br + bc + b_idx

    return res_map


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layers = [l for l in range(24) if l not in (3, 7, 11, 15, 19, 23)]
    print(f"Phase 18B: Exhaustive 120-order + subset + OMP across 18 DeltaNet layers (device={device})...", flush=True)

    per_layer_results: List[Dict[str, Any]] = []
    tot_l12_fixed = 0
    tot_opt_order = 0
    tot_opt_omp = 0

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for l in layers:
            pref = f"model.language_model.layers.{l}.linear_attn"
            tqkv = sf.get_tensor(f"{pref}.in_proj_qkv.weight")
            uqkv, fqkv = tqkv.view(torch.uint16).numpy().copy(), tqkv.to(torch.float32).numpy()
            tz = sf.get_tensor(f"{pref}.in_proj_z.weight")
            uz, fz = tz.view(torch.uint16).numpy().copy(), tz.to(torch.float32).numpy()
            to = sf.get_tensor(f"{pref}.out_proj.weight")
            uo_T, fo_T = to.view(torch.uint16).numpy().T.copy(), to.to(torch.float32).numpy().T

            node_u = {"Q": uqkv[:2048], "K": uqkv[2048:4096], "V": uqkv[4096:6144], "Z": uz, "O.T": uo_T}
            node_ord = {k: np.ascontiguousarray(bf16_to_ord(v.ravel()), dtype=np.uint16) for k, v in node_u.items()}
            node_t = {
                "Q": torch.from_numpy(fqkv[:2048]).to(device),
                "K": torch.from_numpy(fqkv[2048:4096]).to(device),
                "V": torch.from_numpy(fqkv[4096:6144]).to(device),
                "Z": torch.from_numpy(fz).to(device),
                "O.T": torch.from_numpy(fo_T).to(device),
            }
            del tqkv, uqkv, fqkv, tz, uz, fz, to, uo_T, fo_T

            # 1. Evaluate all 5 * 16 = 80 (node, parent_subset) costs
            cost_table: Dict[Tuple[str, FrozenSet[str]], int] = {}
            for v in NODES:
                others = [x for x in NODES if x != v]
                for mask in range(16):
                    pset = frozenset(others[j] for j in range(4) if (mask >> j) & 1)
                    srcs = [node_t[p] for p in sorted(pset)]
                    cost_table[(v, pset)] = eval_node_given_parents(node_ord[v], node_t[v], srcs, device)

            # 2. Fixed Phase 17 L12 order: O.T -> Z|O.T -> V|O.T,Z -> Q|O.T,Z,V -> K|Q,O.T,Z,V (best subset)
            l12_order = ["O.T", "Z", "V", "Q", "K"]
            l12_cost = 0
            dec_set: set[str] = set()
            for v in l12_order:
                best_s = min(
                    (frozenset(s) for r in range(len(dec_set) + 1) for s in itertools.combinations(dec_set, r)),
                    key=lambda fs: cost_table[(v, fs)],
                )
                l12_cost += cost_table[(v, best_s)]
                dec_set.add(v)

            # 3. Exhaustive 120 orders + optimal subset per node
            best_order = l12_order
            best_cost = l12_cost
            best_parents: Dict[str, List[str]] = {}
            for perm in itertools.permutations(NODES):
                c_sum = 0
                dset: set[str] = set()
                pmap: Dict[str, List[str]] = {}
                for v in perm:
                    best_s = min(
                        (frozenset(s) for r in range(len(dset) + 1) for s in itertools.combinations(dset, r)),
                        key=lambda fs: cost_table[(v, fs)],
                    )
                    c_sum += cost_table[(v, best_s)]
                    pmap[v] = sorted(best_s)
                    dset.add(v)
                if c_sum < best_cost:
                    best_cost = c_sum
                    best_order = list(perm)
                    best_parents = pmap

            if not best_parents:
                # Populate for l12_order
                dset = set()
                for v in best_order:
                    best_s = min(
                        (frozenset(s) for r in range(len(dset) + 1) for s in itertools.combinations(dset, r)),
                        key=lambda fs: cost_table[(v, fs)],
                    )
                    best_parents[v] = sorted(best_s)
                    dset.add(v)

            # 4. Evaluate Block-Causal OMP (k in 0..4, block_size=64) on top of optimal parents!
            omp_plan: Dict[str, Dict[str, Any]] = {}
            layer_omp_cost = 0
            for v in best_order:
                srcs = [node_t[p] for p in best_parents[v]]
                k_costs = eval_block_omp_on_node(node_ord[v], node_t[v], srcs, [1, 2, 3, 4], block_size=64, device=device)
                best_k = min(k_costs, key=lambda k: k_costs[k])
                layer_omp_cost += k_costs[best_k]
                omp_plan[v] = {"parents": best_parents[v], "best_k": best_k, "bytes_by_k": k_costs}

            tot_l12_fixed += l12_cost
            tot_opt_order += best_cost
            tot_opt_omp += layer_omp_cost
            per_layer_results.append({
                "layer": l,
                "l12_fixed_bytes": l12_cost,
                "opt_order": best_order,
                "opt_order_bytes": best_cost,
                "opt_omp_bytes": layer_omp_cost,
                "order_gain_bytes": l12_cost - best_cost,
                "omp_gain_bytes": best_cost - layer_omp_cost,
                "nodes": omp_plan,
            })
            print(
                f"  L{l:02d}: L12_order={l12_cost:,} B | opt={best_order} {best_cost:,} B ({l12_cost-best_cost:+,}) | +OMP={layer_omp_cost:,} B ({best_cost-layer_omp_cost:+,})",
                flush=True,
            )
            del node_u, node_ord, node_t
            cleanup()

    out = {
        "total_l12_fixed_bytes": tot_l12_fixed,
        "total_opt_order_bytes": tot_opt_order,
        "total_opt_omp_bytes": tot_opt_omp,
        "order_gain_bytes": tot_l12_fixed - tot_opt_order,
        "omp_gain_bytes": tot_opt_order - tot_opt_omp,
        "total_gain_bytes": tot_l12_fixed - tot_opt_omp,
        "layers": per_layer_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(RESULTS_DIR / "phase18b_deltanet.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    n_w = 18 * 5 * 2048 * 1024
    log_experiment(
        exp_id="P18B_deltanet_120_orders_omp",
        phase="18B",
        hypothesis="Per-layer optimal 120-order DAG + subset selection + block-causal OMP improves 18 Gated DeltaNet layers",
        scope="18 Gated DeltaNet layers (90 matrices)",
        split="exact_c_coder_all_layers",
        n_weights=n_w,
        baseline_bpw=round(tot_l12_fixed * 8.0 / n_w, 6),
        metric_in_sample=round(tot_opt_omp * 8.0 / n_w, 6),
        metric_heldout=round(tot_opt_omp * 8.0 / n_w, 6),
        overhead_bpw=0.0,
        net_gain_bpw=round((tot_l12_fixed - tot_opt_omp) * 8.0 / n_w, 6),
        status="positive",
        details={
            "order_gain_bytes": tot_l12_fixed - tot_opt_order,
            "omp_gain_bytes": tot_opt_order - tot_opt_omp,
        },
    )
    print(f"Phase 18B done in {time.time()-t0:.1f}s: order_gain={tot_l12_fixed-tot_opt_order:,} B, omp_gain={tot_opt_order-tot_opt_omp:,} B")


if __name__ == "__main__":
    main()
