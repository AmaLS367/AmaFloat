#!/usr/bin/env python3
"""
Phase 19A (Low-RAM Streaming): Compare Global MST/BFS, Clustered MST (K=64),
and Natural Sequential ordering for embed_tokens [248320, 1024] with
Adaptive k_i in {0..12}, delta_class_sfx pointers, and per-slot coef_q.
Never materializes full [N, D] float32 arrays on CPU (peak VmRSS < 2.0 GiB).
"""
import gc
import io
import json
import os
import sys
import time
from collections import deque

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LazyModel, RESULTS_DIR, ensure_dirs, log_experiment
from p18_codec_core import (
    build_emp_lut_f32,
    cdf_encode_bytes,
    encode_rans_u8_bytes,
    write_quant_1d,
)


def get_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def rans_len_u8(arr: np.ndarray) -> int:
    return len(encode_rans_u8_bytes(np.ascontiguousarray(arr, dtype=np.uint8)))


def quant_1d_len_and_rec(arr: np.ndarray, levels: int, clip_p: float, is_log2: bool):
    buf = io.BytesIO()
    rec = write_quant_1d(buf, arr.astype(np.float32), levels, clip_p, is_log2)
    return buf.tell(), rec


def encode_delta_class_sfx_len(idx: np.ndarray, pos: np.ndarray) -> int:
    delta = (pos - idx).astype(np.int64)
    assert np.all(delta >= 1)
    cls = np.floor(np.log2(delta)).astype(np.uint8)
    return rans_len_u8(cls) + (int(cls.sum()) + 7) // 8


def compute_norms_and_xn_gpu(u16_raw: np.ndarray, order: np.ndarray | None = None, chunk: int = 8192):
    """Compute CPU float32[N] L2 norms and fill GPU float16[N, D] unit-normalized matrix in chunks."""
    N, D = u16_raw.shape
    norms_f32 = np.empty(N, dtype=np.float32)
    xn_gpu = torch.empty((N, D), dtype=torch.float16, device="cuda")
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        rows = u16_raw[c0:c1] if order is None else u16_raw[order[c0:c1]]
        x_c = bf16_u16_to_f32(rows)
        n_c = np.maximum(np.linalg.norm(x_c, axis=1), 1e-8).astype(np.float32)
        norms_f32[c0:c1] = n_c
        xn_gpu[c0:c1] = torch.from_numpy((x_c / n_c[:, None]).astype(np.float16)).cuda()
    return norms_f32, xn_gpu


def build_top16_graph_gpu(xn_gpu: torch.Tensor, topk: int = 16, q_chunk: int = 4096, k_chunk: int = 16384):
    N = xn_gpu.shape[0]
    device = xn_gpu.device
    all_idx = torch.empty((N, topk), dtype=torch.int32, device="cpu")
    all_val = torch.empty((N, topk), dtype=torch.float16, device="cpu")
    t0 = time.time()
    for q0 in range(0, N, q_chunk):
        q1 = min(q0 + q_chunk, N)
        Q = xn_gpu[q0:q1]
        best_val = torch.full((q1 - q0, topk), -1.0, dtype=torch.float16, device=device)
        best_idx = torch.full((q1 - q0, topk), -1, dtype=torch.int32, device=device)
        for k0 in range(0, N, k_chunk):
            k1 = min(k0 + k_chunk, N)
            sim = torch.matmul(Q, xn_gpu[k0:k1].T).abs_()
            if not (k1 <= q0 or k0 >= q1):
                lo, hi = max(q0, k0), min(q1, k1)
                sim[torch.arange(lo - q0, hi - q0, device=device), torch.arange(lo - k0, hi - k0, device=device)] = -1.0
            cur_val, cur_loc = torch.topk(sim, k=topk, dim=1, largest=True, sorted=False)
            cur_idx = cur_loc.to(torch.int32) + k0
            comb_val = torch.cat([best_val, cur_val], dim=1)
            comb_idx = torch.cat([best_idx, cur_idx], dim=1)
            new_val, top_pos = torch.topk(comb_val, k=topk, dim=1, largest=True, sorted=False)
            best_val = new_val
            best_idx = torch.gather(comb_idx, 1, top_pos)
        all_val[q0:q1] = best_val.cpu()
        all_idx[q0:q1] = best_idx.cpu()
        if (q0 // q_chunk) % 20 == 0:
            print(f"  top-{topk} graph: {q1}/{N} ({time.time()-t0:.1f}s)", flush=True)

    u = np.repeat(np.arange(N, dtype=np.int32), topk)
    v = all_idx.numpy().reshape(-1)
    w = all_val.numpy().reshape(-1).astype(np.float32)
    valid = (v >= 0) & (u != v)
    u, v, w = u[valid], v[valid], w[valid]
    order = np.argsort(-w, kind="mergesort")
    return u[order], v[order]


def kruskal_mst_bfs(N: int, u_sorted: np.ndarray, v_sorted: np.ndarray) -> np.ndarray:
    parent = np.arange(N, dtype=np.int32)
    rank = np.zeros(N, dtype=np.int8)
    adj = [[] for _ in range(N)]
    edges_used = 0

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for i in range(len(u_sorted)):
        a, b = int(u_sorted[i]), int(v_sorted[i])
        ra, rb = find(a), find(b)
        if ra != rb:
            if rank[ra] < rank[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            if rank[ra] == rank[rb]:
                rank[ra] += 1
            adj[a].append(b)
            adj[b].append(a)
            edges_used += 1
            if edges_used == N - 1:
                break

    deg = np.array([len(adj[i]) for i in range(N)], dtype=np.int32)
    roots = np.argsort(-deg, kind="mergesort")
    visited = np.zeros(N, dtype=bool)
    order = np.empty(N, dtype=np.int32)
    ptr = 0
    for r in roots:
        r = int(r)
        if visited[r]:
            continue
        q = deque([r])
        visited[r] = True
        while q:
            cur = q.popleft()
            order[ptr] = cur
            ptr += 1
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    q.append(nxt)
    assert ptr == N
    return order


def build_clustered_mst_order(xn_gpu: torch.Tensor, K_cl: int = 64) -> np.ndarray:
    N, D = xn_gpu.shape
    rng = np.random.default_rng(42)
    init_ids = rng.choice(N, size=K_cl, replace=False)
    centroids = xn_gpu[torch.from_numpy(init_ids).cuda()].clone()
    assign = torch.empty(N, dtype=torch.int32, device="cpu")
    for _ in range(8):
        for q0 in range(0, N, 16384):
            q1 = min(q0 + 16384, N)
            sim = torch.matmul(xn_gpu[q0:q1], centroids.T).abs_()
            assign[q0:q1] = torch.argmax(sim, dim=1).to(torch.int32).cpu()
        new_c = torch.zeros_like(centroids, dtype=torch.float32)
        assign_np = assign.numpy()
        for c in range(K_cl):
            mask = np.where(assign_np == c)[0]
            if len(mask) > 0:
                sub = xn_gpu[torch.from_numpy(mask).cuda()].float()
                ref = sub[0:1]
                sgn = torch.where((sub * ref).sum(dim=1, keepdim=True) >= 0, 1.0, -1.0)
                m = (sub * sgn).mean(dim=0)
                new_c[c] = m / (m.norm() + 1e-8)
            else:
                new_c[c] = centroids[c].float()
        centroids = new_c.half()

    assign_np = assign.numpy()
    final_order = []
    for c in range(K_cl):
        idx_c = np.where(assign_np == c)[0].astype(np.int32)
        if len(idx_c) <= 2:
            final_order.append(idx_c)
            continue
        sub_xn = xn_gpu[torch.from_numpy(idx_c).cuda()]
        u_c, v_c = build_top16_graph_gpu(sub_xn, topk=min(16, len(idx_c) - 1), q_chunk=4096, k_chunk=16384)
        local_ord = kruskal_mst_bfs(len(idx_c), u_c, v_c)
        final_order.append(idx_c[local_ord])
    return np.concatenate(final_order)


def quantize_coef_slot(coef_f32: np.ndarray, slot: int):
    levels = 24 if slot < 2 else (16 if slot < 6 else 12)
    lo, hi = np.percentile(coef_f32, [0.2, 99.8])
    if hi <= lo:
        hi = lo + 1e-6
    step = (hi - lo) / (levels - 1)
    q = np.clip(np.round((coef_f32 - lo) / step), 0, levels - 1).astype(np.uint8)
    rec = (lo + q.astype(np.float32) * step).astype(np.float32)
    return q, rec


def evaluate_order_adaptive_omp(
    name: str,
    u16_raw: np.ndarray,
    order: np.ndarray | None,
    block_size: int = 256,
    K_max: int = 12,
    perm_overhead_bytes: int = 0,
):
    t0 = time.time()
    N, D = u16_raw.shape
    norms_f32, xn_gpu = compute_norms_and_xn_gpu(u16_raw, order=order, chunk=8192)
    print(f"  [{name}] GPU pool ready, RSS={get_rss_mb():.0f} MiB", flush=True)

    k_arr = np.zeros(N, dtype=np.uint8)
    all_idx, all_pos, all_slots, all_coef = [], [], [], []
    gain_ratio_thresh = 0.975

    for b0 in range(0, N, block_size):
        b1 = min(b0 + block_size, N)
        bs = b1 - b0
        if b0 == 0:
            continue

        orig_b = np.arange(b0, b1) if order is None else order[b0:b1]
        res = torch.from_numpy(bf16_u16_to_f32(u16_raw[orig_b])).cuda()
        chosen_idx = torch.full((bs, K_max), -1, dtype=torch.int32, device="cpu")
        chosen_coef = torch.zeros((bs, K_max), dtype=torch.float32, device="cpu")
        active = torch.ones(bs, dtype=torch.bool, device="cuda")
        e_prev = (res * res).sum(dim=1)
        pool_size = b0

        for s in range(K_max):
            if not active.any():
                break
            act_rows = torch.where(active)[0]
            act_rows_cpu = act_rows.cpu()
            R_act = res[act_rows].half()
            best_abs = torch.full((len(act_rows),), -1.0, dtype=torch.float16, device="cuda")
            best_i = torch.zeros((len(act_rows),), dtype=torch.int32, device="cuda")

            for p0 in range(0, pool_size, 16384):
                p1 = min(p0 + 16384, pool_size)
                dots = torch.matmul(R_act, xn_gpu[p0:p1].T).abs_()
                for prev_s in range(s):
                    prev_i = chosen_idx[act_rows_cpu, prev_s]
                    m = (prev_i >= p0) & (prev_i < p1)
                    if m.any():
                        dots[torch.where(m)[0].cuda(), (prev_i[m] - p0).long().cuda()] = -1.0
                v, loc = torch.max(dots, dim=1)
                upd = v > best_abs
                best_abs[upd] = v[upd]
                best_i[upd] = loc[upd].to(torch.int32) + p0

            best_i_cpu = best_i.cpu()
            # xn_gpu already holds unit-normalized vectors in fp16! Use them or fetch exact f32 from u16_raw:
            orig_best = best_i_cpu.numpy() if order is None else order[best_i_cpu.numpy()]
            dict_f32 = bf16_u16_to_f32(u16_raw[orig_best])
            dict_u = torch.from_numpy(dict_f32 / norms_f32[best_i_cpu.numpy()][:, None]).cuda()
            coef = (res[act_rows] * dict_u).sum(dim=1)
            new_res = res[act_rows] - coef.unsqueeze(1) * dict_u
            e_new = (new_res * new_res).sum(dim=1)

            keep = (e_new <= e_prev[act_rows] * gain_ratio_thresh) & (e_prev[act_rows] > 1e-9)
            kept_rows = act_rows[keep]
            if len(kept_rows) > 0:
                keep_cpu = keep.cpu()
                kept_rows_cpu = kept_rows.cpu()
                chosen_idx[kept_rows_cpu, s] = best_i_cpu[keep_cpu]
                chosen_coef[kept_rows_cpu, s] = coef[keep].cpu()
                res[kept_rows] = new_res[keep]
                e_prev[kept_rows] = e_new[keep]
                k_arr[b0 + kept_rows_cpu.numpy()] = s + 1
            drop_rows = act_rows[~keep]
            if len(drop_rows) > 0:
                active[drop_rows] = False

        for r in range(bs):
            kr = int(k_arr[b0 + r])
            if kr > 0:
                all_idx.append(chosen_idx[r, :kr].numpy())
                all_pos.append(np.full(kr, b0 + r, dtype=np.int32))
                all_slots.append(np.arange(kr, dtype=np.uint8))
                all_coef.append(chosen_coef[r, :kr].numpy())

        if (b0 // block_size) % 250 == 0:
            print(f"  [{name}] block {b1}/{N}, avg_k={k_arr[:b1].mean():.2f}, {time.time()-t0:.1f}s", flush=True)

    del xn_gpu
    torch.cuda.empty_cache()
    gc.collect()

    cat_idx = np.concatenate(all_idx) if all_idx else np.zeros(0, dtype=np.int32)
    cat_pos = np.concatenate(all_pos) if all_pos else np.zeros(0, dtype=np.int32)
    cat_slots = np.concatenate(all_slots) if all_slots else np.zeros(0, dtype=np.uint8)
    cat_coef = np.concatenate(all_coef) if all_coef else np.zeros(0, dtype=np.float32)
    del all_idx, all_pos, all_slots, all_coef

    # Per-slot coef quantization
    cat_coef_rec = np.zeros_like(cat_coef)
    coef_bytes = 0
    for s in range(K_max):
        m = cat_slots == s
        if not np.any(m):
            continue
        q, rec = quantize_coef_slot(cat_coef[m], s)
        cat_coef_rec[m] = rec
        coef_bytes += rans_len_u8(q) + 8
    del cat_coef, cat_slots

    row_edge_start = np.zeros(N, dtype=np.int64)
    cur = 0
    for i in range(N):
        row_edge_start[i] = cur
        cur += int(k_arr[i])

    def reconstruct_chunk_mu_and_u16(c0: int, c1: int):
        orig_c = np.arange(c0, c1) if order is None else order[c0:c1]
        u16_c = u16_raw[orig_c]
        x_c = bf16_u16_to_f32(u16_c)
        mu_c = np.zeros((c1 - c0, D), dtype=np.float32)
        s_start = int(row_edge_start[c0])
        s_end = int(row_edge_start[c1 - 1] + k_arr[c1 - 1])
        if s_end > s_start:
            sub_idx = cat_idx[s_start:s_end]
            uniq_idx, inv = np.unique(sub_idx, return_inverse=True)
            orig_u = uniq_idx if order is None else order[uniq_idx]
            u_vecs = bf16_u16_to_f32(u16_raw[orig_u]) / norms_f32[uniq_idx][:, None]
            for r, i in enumerate(range(c0, c1)):
                ki = int(k_arr[i])
                if ki > 0:
                    off0 = int(row_edge_start[i]) - s_start
                    u_pos = inv[off0 : off0 + ki]
                    coefs = cat_coef_rec[row_edge_start[i] : row_edge_start[i] + ki]
                    mu_c[r] = (coefs[:, None] * u_vecs[u_pos]).sum(axis=0)
        return u16_c, x_c, mu_c

    # 4 streaming passes (< 32 MiB peak temp RAM)
    chunk = 4096
    row_s = np.empty(N, dtype=np.float32)
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        _, x_c, mu_c = reconstruct_chunk_mu_and_u16(c0, c1)
        row_s[c0:c1] = np.mean(np.abs(x_c - mu_c), axis=1)
    row_s_bytes, row_s_rec = quant_1d_len_and_rec(row_s, 255, 0.0, True)

    col_sum = np.zeros(D, dtype=np.float64)
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        _, x_c, mu_c = reconstruct_chunk_mu_and_u16(c0, c1)
        rs = np.maximum(row_s_rec[c0:c1, None], 1e-8)
        col_sum += np.sum(np.abs(x_c - mu_c) / rs, axis=0)
    col_s = (col_sum / N).astype(np.float32)
    col_s_bytes, col_s_rec = quant_1d_len_and_rec(col_s, 255, 0.0, True)

    z_parts = []
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        _, x_c, mu_c = reconstruct_chunk_mu_and_u16(c0, c1)
        sig_c = np.maximum(row_s_rec[c0:c1, None] * col_s_rec[None, :], 1e-8).astype(np.float32)
        z_parts.append(((x_c - mu_c) / sig_c).ravel()[::160])
    z_sample = np.concatenate(z_parts)
    lut_f32 = build_emp_lut_f32(z_sample, alpha=0.001).astype(np.float32)
    lut_bytes = len(lut_f32) * 4
    lut_y = np.ascontiguousarray(lut_f32.astype(np.float64), dtype=np.float64)
    del z_parts, z_sample

    payload_bytes = 0
    for b0 in range(0, N, block_size):
        b1 = min(b0 + block_size, N)
        u16_b, _, mu_b = reconstruct_chunk_mu_and_u16(b0, b1)
        sig_b = np.maximum(row_s_rec[b0:b1, None] * col_s_rec[None, :], 1e-8).astype(np.float32)
        payload_bytes += 4 + len(cdf_encode_bytes(u16_b, mu_b, sig_b, lut_y))

    k_bytes = rans_len_u8(k_arr)
    ptr_bytes = encode_delta_class_sfx_len(cat_idx, cat_pos) if len(cat_idx) > 0 else 0
    total_bytes = payload_bytes + k_bytes + ptr_bytes + coef_bytes + row_s_bytes + col_s_bytes + lut_bytes + perm_overhead_bytes
    bpw = total_bytes * 8.0 / (N * D)
    elapsed = time.time() - t0
    res_dict = {
        "name": name,
        "N": int(N),
        "D": int(D),
        "block_size": int(block_size),
        "K_max": int(K_max),
        "avg_k": round(float(k_arr.mean()), 4),
        "total_edges": int(len(cat_idx)),
        "payload_bytes": int(payload_bytes),
        "k_bytes": int(k_bytes),
        "ptr_bytes": int(ptr_bytes),
        "ptr_bits_per_idx": round(float(ptr_bytes * 8.0 / max(1, len(cat_idx))), 3),
        "coef_bytes": int(coef_bytes),
        "scale_bytes": int(row_s_bytes + col_s_bytes + lut_bytes),
        "perm_overhead_bytes": int(perm_overhead_bytes),
        "total_bytes": int(total_bytes),
        "bpw": round(bpw, 6),
        "rss_mb": round(get_rss_mb(), 1),
        "elapsed_s": round(elapsed, 2),
    }
    print(
        f"  => [{name}] total={total_bytes:,} B ({bpw:.5f} bpw), avg_k={k_arr.mean():.3f}, "
        f"ptr={ptr_bytes:,} B ({res_dict['ptr_bits_per_idx']:.2f} b/idx), RSS={res_dict['rss_mb']:.0f} MiB, {elapsed:.1f}s",
        flush=True,
    )
    gc.collect()
    return res_dict


def main():
    ensure_dirs()
    lm = LazyModel()
    emb_key = [k for k in lm.keys if "embed_tokens" in k][0]
    u16_embed = lm.get_bf16_u16(emb_key)
    lm.close()
    N, D = u16_embed.shape
    print(f"Loaded embed_tokens: {u16_embed.shape}, RSS={get_rss_mb():.0f} MiB", flush=True)

    _, xn_gpu = compute_norms_and_xn_gpu(u16_embed, order=None, chunk=8192)
    print("1) Building top-16 neighbor graph for Global MST/BFS...", flush=True)
    u_g, v_g = build_top16_graph_gpu(xn_gpu, topk=16, q_chunk=4096, k_chunk=16384)
    mst_order = kruskal_mst_bfs(N, u_g, v_g)
    del u_g, v_g
    gc.collect()

    print("2) Building Clustered MST (K=64)...", flush=True)
    cl_order = build_clustered_mst_order(xn_gpu, K_cl=64)
    del xn_gpu
    torch.cuda.empty_cache()
    gc.collect()
    print(f"Orders built, RSS={get_rss_mb():.0f} MiB", flush=True)

    perm_bytes_raw = (N * 18 + 7) // 8
    results = []

    r_nat = evaluate_order_adaptive_omp("natural_seq_B256", u16_embed, None, block_size=256, K_max=12, perm_overhead_bytes=0)
    results.append(r_nat)

    r_mst = evaluate_order_adaptive_omp("global_mst_bfs_B256", u16_embed, mst_order, block_size=256, K_max=12, perm_overhead_bytes=0)
    r_mst["total_bytes_with_perm18"] = r_mst["total_bytes"] + perm_bytes_raw
    r_mst["bpw_with_perm18"] = round((r_mst["total_bytes"] + perm_bytes_raw) * 8.0 / (N * D), 6)
    results.append(r_mst)

    r_cl = evaluate_order_adaptive_omp("clustered_mst_K64_B256", u16_embed, cl_order, block_size=256, K_max=12, perm_overhead_bytes=0)
    r_cl["total_bytes_with_perm18"] = r_cl["total_bytes"] + perm_bytes_raw
    r_cl["bpw_with_perm18"] = round((r_cl["total_bytes"] + perm_bytes_raw) * 8.0 / (N * D), 6)
    results.append(r_cl)

    out_path = os.path.join(RESULTS_DIR, "phase19a_embed.json")
    with open(out_path, "w") as f:
        json.dump(
            {
                "phase": "19A",
                "baseline_p18_bytes": 318014079,
                "baseline_p18_bpw": 10.00517,
                "perm_bytes_18bit": perm_bytes_raw,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Saved {out_path}", flush=True)

    for r in results:
        overhead_b = r["k_bytes"] + r["ptr_bytes"] + r["coef_bytes"] + r["scale_bytes"] + r["perm_overhead_bytes"]
        n_w = r["N"] * r["D"]
        log_experiment(
            exp_id=f"p19a_{r['name']}",
            phase="19A",
            hypothesis="Compare ordering + adaptive OMP k_i in {0..12} + delta_class_sfx on embed_tokens",
            scope="model.embed_tokens",
            split="full_causal",
            n_weights=n_w,
            baseline_bpw=10.00517,
            metric_in_sample=r["bpw"],
            metric_heldout=r["bpw"],
            overhead_bpw=overhead_b * 8.0 / n_w,
            net_gain_bpw=10.00517 - r["bpw"],
            status="PASS" if r["bpw"] < 10.00517 else "FAIL",
            details=r,
        )


if __name__ == "__main__":
    main()
