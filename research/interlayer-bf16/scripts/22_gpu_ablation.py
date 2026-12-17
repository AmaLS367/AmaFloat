#!/usr/bin/env python3
"""Phase 22: how much of AM21's gain survives GPU-resident (per-token) decoding constraints.

Per tensor, ideal code lengths (bits/weight) under the AM20 probability model
(empirical z-CDF LUT over BF16 bin edges, the same p(o) the range coder uses):

  v1        hi-byte Huffman L8 + 8 raw low bits (what --hz stores); v1L12 = .amaf file (L12)
  static    mu = 0, one sigma per tensor
  scale     mu = 0, sigma = sr_i * sc_j (Sinkhorn L1 on |w|)
  anc_F_kK  depth-1 prediction: a random 1/F of rows are anchors (mu = 0), every other row is
            predicted from <= K anchors (greedy OMP, fp16 coefs), sigma = Sinkhorn on |w - mu|
  chain_kK  same, pool = all previous rows (causal chain, AM20-style intra-matrix OMP: NOT GPU-decodable)

Both orientations (W and W.T) are measured; side info (edge indices, fp16 coefs, sr/sc bytes) is
counted.  Output: one JSON line per (tensor, orientation, variant) in results/phase22/<tag>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
from common import bf16_to_ord  # noqa: E402
from p18_codec_core import N_LUT, ORD_EDGES, Z_MAX, build_emp_lut_f32, sinkhorn_l1  # noqa: E402

TOT = float(1 << 28)
NON_MIN = TOT - 65536.0
LX = np.linspace(-Z_MAX, Z_MAX, N_LUT)
DEV = "cuda"


def bits_model(u16: np.ndarray, mu: np.ndarray, sig: np.ndarray, chunk: int = 2048) -> float:
    """Total ideal bits for u16 given per-element (mu, sigma); LUT fitted on the tensor's own z."""
    o = bf16_to_ord(u16).astype(np.int64)
    w = (u16.astype(np.uint32) << 16).view(np.float32)
    z = ((w - mu) / sig).ravel()
    lut = build_emp_lut_f32(z[:: max(1, z.size // 2_000_000)])
    total = 0.0
    n = u16.shape[0]
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        oo = o[r0:r1]
        m = mu[r0:r1].astype(np.float64)
        s = sig[r0:r1].astype(np.float64)
        flo = np.interp(np.clip((ORD_EDGES[oo] - m) / s, -Z_MAX, Z_MAX), LX, lut)
        fhi = np.interp(np.clip((ORD_EDGES[oo + 1] - m) / s, -Z_MAX, Z_MAX), LX, lut)
        p = (1.0 + (fhi - flo) * NON_MIN) / TOT
        total += float(-np.log2(p).sum())
    return total


def package_merge(cnt: np.ndarray, L: int) -> np.ndarray:
    """Optimal length-limited Huffman code lengths (package-merge)."""
    sym = [i for i in range(len(cnt)) if cnt[i] > 0]
    lens = np.zeros(len(cnt), dtype=np.int64)
    if len(sym) == 1:
        lens[sym[0]] = 1
        return lens
    leaves = sorted((int(cnt[i]), (i,)) for i in sym)
    cur = list(leaves)
    for _ in range(L - 1):
        pk = [(cur[j][0] + cur[j + 1][0], cur[j][1] + cur[j + 1][1]) for j in range(0, len(cur) - 1, 2)]
        cur = sorted(leaves + pk, key=lambda t: t[0])
    for _, items in cur[: 2 * len(sym) - 2]:
        for i in items:
            lens[i] += 1
    return lens


def bits_v1(u16: np.ndarray, L: int = 8) -> float:
    hi = (u16 >> 8).astype(np.int64).ravel()
    cnt = np.bincount(hi, minlength=256)
    lens = package_merge(cnt, L)
    return float((cnt * lens).sum()) + 8.0 * u16.size


def scale_sigma(absval: np.ndarray):
    sr, sc = sinkhorn_l1(np.maximum(absval.astype(np.float64), 1e-12), iters=4)
    # side info: 8-bit log-quantised scales
    q = lambda v: np.exp2(np.round(np.log2(np.maximum(v, 1e-30)) * 8) / 8)  # noqa: E731
    sr, sc = q(sr), q(sc)
    sig = np.maximum(sr[:, None] * sc[None, :], 1e-7).astype(np.float32)
    return sig, 8.0 * (sr.size + sc.size)


def omp_predict(x: torch.Tensor, pool_idx: torch.Tensor, rows: torch.Tensor, kmax: int,
                causal: bool, ncand: int = 32, batch: int = 1024):
    """Greedy OMP of x[rows] onto x[pool]. Returns mu (len(rows), D) fp32 and per-row chosen k.

    Per row the k (0..kmax) minimising D/2*log2(res_energy) + k*edge_bits is kept.
    """
    N, D = x.shape
    pool = x if len(pool_idx) == N else x[pool_idx]
    pn16 = torch.empty(pool.shape, dtype=torch.float16, device=DEV)
    for c0 in range(0, pool.shape[0], 8192):
        pc = pool[c0:c0 + 8192]
        pn16[c0:c0 + 8192] = (pc / pc.norm(dim=1, keepdim=True).clamp_min(1e-8)).half()
    edge_bits = 16.0 + math.log2(max(len(pool_idx), 2))
    mu_all = np.zeros((len(rows), D), dtype=np.float32)
    k_all = torch.zeros(len(rows), dtype=torch.int64, device=DEV)
    batch = max(64, min(batch, int(1.2e8 // max(len(pool_idx), 1))))
    for b0 in range(0, len(rows), batch):
        rb = rows[b0:b0 + batch]
        y = x[rb]
        B = y.shape[0]
        sc = (y / y.norm(dim=1, keepdim=True).clamp_min(1e-8)).half() @ pn16.T
        if causal:  # pool = previous rows: pool_idx sorted, forbid pool rows >= own row
            sc = sc.masked_fill(pool_idx[None, :] >= rb[:, None], 0)
        else:
            sc = sc.masked_fill(pool_idx[None, :] == rb[:, None], 0)
        cand = sc.abs().float().topk(min(ncand, sc.shape[1]), dim=1).indices  # (B, C)
        cvec = pool[cand]  # (B, C, D)
        chosen = torch.full((B, kmax), -1, dtype=torch.int64, device=DEV)
        res = y.clone()
        best_cost = 0.5 * D * torch.log2((y * y).sum(1).clamp_min(1e-30))
        best_mu = torch.zeros_like(y)
        best_k = torch.zeros(B, dtype=torch.int64, device=DEV)
        valid = torch.gather(sc.abs(), 1, cand) > 0
        for t in range(kmax):
            score = torch.einsum("bcd,bd->bc", cvec, res).abs() / cvec.norm(dim=2).clamp_min(1e-8)
            score = score.masked_fill(~valid, -1)
            for j in range(t):
                score.scatter_(1, chosen[:, j:j + 1], -1)
            pick = score.argmax(1)
            chosen[:, t] = pick
            A = torch.gather(cvec, 1, chosen[:, :t + 1, None].expand(B, t + 1, D))  # (B, t+1, D)
            coef = torch.linalg.lstsq(A.transpose(1, 2), y[:, :, None]).solution[:, :, 0]
            coef = coef.half().float()
            mu = torch.einsum("bt,btd->bd", coef, A)
            res = y - mu
            cost = 0.5 * D * torch.log2((res * res).sum(1).clamp_min(1e-30)) + (t + 1) * edge_bits
            ok = (cost < best_cost) & torch.isfinite(coef).all(1)
            best_cost = torch.where(ok, cost, best_cost)
            best_mu[ok] = mu[ok]
            best_k[ok] = t + 1
        mu_all[b0:b0 + B] = best_mu.cpu().numpy()
        k_all[b0:b0 + B] = best_k
    return mu_all, k_all, edge_bits


def variant_pred(u16: np.ndarray, frac: int | None, kmax: int, seed: int = 0):
    """frac=None -> causal chain over previous rows; else random 1/frac anchors."""
    N, D = u16.shape
    x = torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32)).to(DEV)
    if frac is None:
        pool_idx = torch.arange(N, device=DEV)
        rows = torch.arange(1, N, device=DEV)
        causal = True
    else:
        g = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(N, generator=g)
        na = max(1, N // frac)
        pool_idx = perm[:na].sort().values.to(DEV)
        rows = perm[na:].sort().values.to(DEV)
        causal = False
    mu_r, k_r, edge_bits = omp_predict(x, pool_idx, rows, kmax, causal)
    w = x.cpu().numpy()
    del x
    torch.cuda.empty_cache()
    mu = np.zeros((N, D), dtype=np.float32)
    mu[rows.cpu().numpy()] = mu_r
    sig, side = scale_sigma(np.abs(w - mu))
    edges = int(k_r.sum())
    bits = bits_model(u16, mu, sig) + side + edges * edge_bits + 2.0 * N  # + k per row (~2 b)
    return bits, {"edges": edges, "mean_k": edges / max(len(rows), 1)}


def measure(u16: np.ndarray, variants: list[str]) -> dict:
    out = {}
    w = (u16.astype(np.uint32) << 16).view(np.float32)
    for v in variants:
        t0 = time.time()
        extra = {}
        if v == "v1":
            b = bits_v1(u16, 8)
        elif v == "v1L12":
            b = bits_v1(u16, 12)
        elif v == "static":
            s = float(np.mean(np.abs(w))) * math.sqrt(math.pi / 2)
            b = bits_model(u16, np.zeros_like(w), np.full_like(w, s))
        elif v == "scale":
            sig, side = scale_sigma(np.abs(w))
            b = bits_model(u16, np.zeros_like(w), sig) + side
        elif v.startswith("anc_"):
            _, f, k = re.match(r"anc_(\d+)_k(\d+)", v).group(0, 1, 2)
            b, extra = variant_pred(u16, int(f), int(k))
        elif v.startswith("chain_"):
            k = int(v.split("_k")[1])
            b, extra = variant_pred(u16, None, k)
        else:
            raise ValueError(v)
        out[v] = {"bpw": b / u16.size, **extra, "sec": round(time.time() - t0, 1)}
    return out


def pick_tensors(names: list[str], n_layers: int, which: list[int]) -> list[str]:
    sel = []
    for nm in names:
        if "visual" in nm or "mtp" in nm:
            continue
        if re.search(r"embed_tokens\.weight$", nm):
            sel.append(nm)
            continue
        m = re.search(r"layers\.(\d+)\.", nm)
        if m and int(m.group(1)) in which:
            sel.append(nm)
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="safetensors file")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", default="q", help="'q' = 0,L/4,L/2,3L/4,L-1 or comma list")
    ap.add_argument("--variants", default="v1,v1L12,static,scale,anc_2_k1,anc_2_k2,anc_4_k2,anc_4_k4,anc_8_k4,chain_k4")
    ap.add_argument("--orient", default="row,col")
    ap.add_argument("--embed-variants", default=None, help="override variants for embed (big)")
    ap.add_argument("--only", default=None, help="regex filter on tensor names")
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results", "phase22")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.tag}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for ln in open(out_path):
            r = json.loads(ln)
            done.add((r["name"], r["orient"]))
    f = safe_open(args.model, "pt")
    names = list(f.keys())
    lay = sorted({int(m.group(1)) for nm in names if (m := re.search(r"layers\.(\d+)\.", nm)) and "visual" not in nm})
    L = max(lay) + 1
    which = sorted({0, L // 4, L // 2, 3 * L // 4, L - 1}) if args.layers == "q" else [int(v) for v in args.layers.split(",")]
    sel = pick_tensors(names, L, which)
    if args.only:
        sel = [s for s in sel if re.search(args.only, s)]
    print(f"{args.tag}: L={L} layers={which} tensors={len(sel)}", flush=True)
    for nm in sel:
        t = f.get_tensor(nm)
        if t.dtype != torch.bfloat16 or t.dim() != 2 or t.numel() < 65536:
            continue
        u = t.view(torch.int16).numpy().view(np.uint16)
        variants = args.variants.split(",")
        if "embed" in nm and args.embed_variants:
            variants = args.embed_variants.split(",")
        orients = ["row"] if "embed" in nm else args.orient.split(",")
        for orient in orients:
            if (nm, orient) in done:
                continue
            uu = np.ascontiguousarray(u if orient == "row" else u.T)
            t0 = time.time()
            res = measure(uu, variants)
            rec = {"name": nm, "orient": orient, "shape": list(uu.shape), "n": int(uu.size), "res": res}
            with open(out_path, "a") as fo:
                fo.write(json.dumps(rec) + "\n")
            summ = " ".join(f"{k}={v['bpw']:.4f}" for k, v in res.items())
            print(f"{nm} [{orient}] {uu.shape} {time.time() - t0:.0f}s  {summ}", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
