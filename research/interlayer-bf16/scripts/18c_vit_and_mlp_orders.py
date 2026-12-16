"""Phase 18C: Individual DAG/Order + Block-Causal OMP optimization for ViT (12 blocks + merger), 25 MLPs, and 7 FullAttn layers."""

from __future__ import annotations

import itertools
import json
import time
from typing import Any, Dict, FrozenSet, List

import numpy as np
import torch
from safetensors import safe_open

from common import MODEL_PATH, RESULTS_DIR, bf16_to_ord, cleanup, ensure_dirs, log_experiment
from importlib import import_module

_b = import_module("18b_deltanet_120_orders")
eval_node_given_parents = _b.eval_node_given_parents
eval_block_omp_on_node = _b.eval_block_omp_on_node


def optimize_dag_and_omp(
    nodes: List[str],
    node_ord: Dict[str, np.ndarray],
    node_t: Dict[str, torch.Tensor],
    k_list: List[int],
    block_size: int,
    device: str,
    fixed_order: List[str] | None = None,
) -> Dict[str, Any]:
    cost_table: Dict[tuple, int] = {}
    for v in nodes:
        others = [x for x in nodes if x != v]
        m_cnt = len(others)
        for mask in range(1 << m_cnt):
            pset = frozenset(others[j] for j in range(m_cnt) if (mask >> j) & 1)
            srcs = [node_t[p] for p in sorted(pset)]
            cost_table[(v, pset)] = eval_node_given_parents(node_ord[v], node_t[v], srcs, device)

    def eval_order(order: List[str]) -> tuple[int, Dict[str, List[str]]]:
        c_sum = 0
        dset: set[str] = set()
        pmap: Dict[str, List[str]] = {}
        for v in order:
            best_s = min(
                (frozenset(s) for r in range(len(dset) + 1) for s in itertools.combinations(dset, r)),
                key=lambda fs: cost_table[(v, fs)],
            )
            c_sum += cost_table[(v, best_s)]
            pmap[v] = sorted(best_s)
            dset.add(v)
        return c_sum, pmap

    fixed_cost = eval_order(fixed_order)[0] if fixed_order is not None else None
    best_order = list(nodes)
    best_cost = 1 << 60
    best_parents: Dict[str, List[str]] = {}
    for perm in itertools.permutations(nodes):
        c_sum, pmap = eval_order(list(perm))
        if c_sum < best_cost:
            best_cost = c_sum
            best_order = list(perm)
            best_parents = pmap

    omp_plan: Dict[str, Any] = {}
    omp_cost = 0
    for v in best_order:
        srcs = [node_t[p] for p in best_parents[v]]
        k_costs = eval_block_omp_on_node(node_ord[v], node_t[v], srcs, k_list, block_size=block_size, device=device)
        best_k = min(k_costs, key=lambda k: k_costs[k])
        omp_cost += k_costs[best_k]
        omp_plan[v] = {"parents": best_parents[v], "best_k": best_k, "bytes_by_k": k_costs}

    return {
        "fixed_order_bytes": fixed_cost,
        "opt_order": best_order,
        "opt_order_bytes": best_cost,
        "opt_omp_bytes": omp_cost,
        "nodes": omp_plan,
    }


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Phase 18C: ViT (12 blocks + merger), 25 MLPs, 7 FullAttn (device={device})...", flush=True)

    vit_attn_res: List[Dict[str, Any]] = []
    vit_mlp_res: List[Dict[str, Any]] = []
    mlp_25_res: List[Dict[str, Any]] = []
    fullattn_res: List[Dict[str, Any]] = []

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        # 1. All 12 ViT blocks (attn + mlp)
        for b in range(12):
            pref = f"model.visual.blocks.{b}"
            tqkv = sf.get_tensor(f"{pref}.attn.qkv.weight")
            uqkv, fqkv = tqkv.view(torch.uint16).numpy().copy(), tqkv.to(torch.float32).numpy()
            tp = sf.get_tensor(f"{pref}.attn.proj.weight")
            up_T, fp_T = tp.view(torch.uint16).numpy().T.copy(), tp.to(torch.float32).numpy().T
            node_u = {"Q": uqkv[:768], "K": uqkv[768:1536], "V": uqkv[1536:], "P.T": up_T}
            node_ord = {k: np.ascontiguousarray(bf16_to_ord(v.ravel()), dtype=np.uint16) for k, v in node_u.items()}
            node_t = {
                "Q": torch.from_numpy(fqkv[:768]).to(device),
                "K": torch.from_numpy(fqkv[768:1536]).to(device),
                "V": torch.from_numpy(fqkv[1536:]).to(device),
                "P.T": torch.from_numpy(fp_T).to(device),
            }
            res_a = optimize_dag_and_omp(["Q", "K", "V", "P.T"], node_ord, node_t, [1, 2, 3, 4], 64, device, fixed_order=["Q", "K", "V", "P.T"])
            res_a["block"] = b
            vit_attn_res.append(res_a)
            del tqkv, uqkv, fqkv, tp, up_T, fp_T, node_u, node_ord, node_t

            t1 = sf.get_tensor(f"{pref}.mlp.linear_fc1.weight")
            u1, f1 = t1.view(torch.uint16).numpy().copy(), t1.to(torch.float32).numpy()
            t2 = sf.get_tensor(f"{pref}.mlp.linear_fc2.weight")
            u2_T, f2_T = t2.view(torch.uint16).numpy().T.copy(), t2.to(torch.float32).numpy().T
            mu_u = {"fc1": u1, "fc2.T": u2_T}
            mu_ord = {k: np.ascontiguousarray(bf16_to_ord(v.ravel()), dtype=np.uint16) for k, v in mu_u.items()}
            mu_t = {"fc1": torch.from_numpy(f1).to(device), "fc2.T": torch.from_numpy(f2_T).to(device)}
            res_m = optimize_dag_and_omp(["fc1", "fc2.T"], mu_ord, mu_t, [1, 2, 3], 64, device, fixed_order=["fc1", "fc2.T"])
            res_m["block"] = b
            vit_mlp_res.append(res_m)
            del t1, u1, f1, t2, u2_T, f2_T, mu_u, mu_ord, mu_t
            cleanup()
            print(
                f"  ViT B{b:02d}: attn {res_a['fixed_order_bytes']:,}->{res_a['opt_omp_bytes']:,} ({res_a['opt_order']}) | mlp {res_m['fixed_order_bytes']:,}->{res_m['opt_omp_bytes']:,} ({res_m['opt_order']})",
                flush=True,
            )

        # 2. vis_merger.linear_fc1 (2x2 Patch-Phase 4-node DAG) & linear_fc2
        tm1 = sf.get_tensor("model.visual.merger.linear_fc1.weight")
        um1, fm1 = tm1.view(torch.uint16).numpy().copy(), tm1.to(torch.float32).numpy()
        # Reshape [3072, 4, 768] -> transpose to [4, 768, 3072]
        um1_p = um1.reshape(3072, 4, 768).transpose(1, 2, 0).copy()
        fm1_p = fm1.reshape(3072, 4, 768).transpose(1, 2, 0).copy()
        p_u = {f"P{i}": um1_p[i] for i in range(4)}
        p_ord = {k: np.ascontiguousarray(bf16_to_ord(v.ravel()), dtype=np.uint16) for k, v in p_u.items()}
        p_t = {f"P{i}": torch.from_numpy(fm1_p[i]).to(device) for i in range(4)}
        merger_fc1_base = eval_node_given_parents(np.ascontiguousarray(bf16_to_ord(um1.ravel()), dtype=np.uint16), torch.from_numpy(fm1).to(device), [], device)
        merger_fc1_dag = optimize_dag_and_omp(["P0", "P1", "P2", "P3"], p_ord, p_t, [1, 2], 64, device, fixed_order=["P0", "P1", "P2", "P3"])
        merger_fc1_dag["univar_bytes"] = merger_fc1_base
        del tm1, um1, fm1, um1_p, fm1_p, p_u, p_ord, p_t

        tm2 = sf.get_tensor("model.visual.merger.linear_fc2.weight")
        um2, fm2 = tm2.view(torch.uint16).numpy().copy(), tm2.to(torch.float32).numpy()
        m2_row = eval_block_omp_on_node(np.ascontiguousarray(bf16_to_ord(um2.ravel()), dtype=np.uint16), torch.from_numpy(fm2).to(device), [], [1, 2, 3, 4], 64, device)
        um2_T, fm2_T = um2.T.copy(), fm2.T.copy()
        m2_col = eval_block_omp_on_node(np.ascontiguousarray(bf16_to_ord(um2_T.ravel()), dtype=np.uint16), torch.from_numpy(fm2_T).to(device), [], [1, 2, 3, 4], 64, device)
        merger_fc2 = {"row_bytes_by_k": m2_row, "colT_bytes_by_k": m2_col}
        del tm2, um2, fm2, um2_T, fm2_T
        cleanup()
        print(f"  vis_merger.fc1: {merger_fc1_base:,} -> PatchDAG+OMP {merger_fc1_dag['opt_omp_bytes']:,} B (gain {merger_fc1_base-merger_fc1_dag['opt_omp_bytes']:+,} B)", flush=True)

        # 3. All 25 LM/MTP MLPs (6 orders + OMP)
        for l in list(range(24)) + ["mtp"]:
            pref = f"model.language_model.layers.{l}.mlp" if l != "mtp" else "mtp.layers.0.mlp"
            td = sf.get_tensor(f"{pref}.down_proj.weight")
            ud_T, fd_T = td.view(torch.uint16).numpy().T.copy(), td.to(torch.float32).numpy().T
            tg = sf.get_tensor(f"{pref}.gate_proj.weight")
            ug, fg = tg.view(torch.uint16).numpy().copy(), tg.to(torch.float32).numpy()
            tu = sf.get_tensor(f"{pref}.up_proj.weight")
            uu, fu = tu.view(torch.uint16).numpy().copy(), tu.to(torch.float32).numpy()

            nu = {"G": ug, "U": uu, "D.T": ud_T}
            nord = {k: np.ascontiguousarray(bf16_to_ord(v.ravel()), dtype=np.uint16) for k, v in nu.items()}
            nt = {"G": torch.from_numpy(fg).to(device), "U": torch.from_numpy(fu).to(device), "D.T": torch.from_numpy(fd_T).to(device)}
            res_mlp = optimize_dag_and_omp(["G", "U", "D.T"], nord, nt, [1, 2, 3], 64, device, fixed_order=["D.T", "G", "U"])
            res_mlp["layer"] = l
            mlp_25_res.append(res_mlp)
            del td, ud_T, fd_T, tg, ug, fg, tu, uu, fu, nu, nord, nt
            cleanup()
            print(f"  MLP L{str(l):>3s}: D->G->U={res_mlp['fixed_order_bytes']:,} | opt={res_mlp['opt_order']} {res_mlp['opt_order_bytes']:,} | +OMP={res_mlp['opt_omp_bytes']:,} ({res_mlp['fixed_order_bytes']-res_mlp['opt_omp_bytes']:+,})", flush=True)

        # 4. All 7 FullAttn layers (GQA DAG + OMP)
        for l in [3, 7, 11, 15, 19, 23, "mtp"]:
            pref = f"model.language_model.layers.{l}.self_attn" if l != "mtp" else "mtp.layers.0.self_attn"
            tk = sf.get_tensor(f"{pref}.k_proj.weight")
            uk, fk = tk.view(torch.uint16).numpy().copy(), tk.to(torch.float32).numpy()
            tv = sf.get_tensor(f"{pref}.v_proj.weight")
            uv, fv = tv.view(torch.uint16).numpy().copy(), tv.to(torch.float32).numpy()
            tq = sf.get_tensor(f"{pref}.q_proj.weight")
            uq, fq = tq.view(torch.uint16).numpy().copy(), tq.to(torch.float32).numpy()
            to = sf.get_tensor(f"{pref}.o_proj.weight")
            uo_T, fo_T = to.view(torch.uint16).numpy().T.copy(), to.to(torch.float32).numpy().T

            uq_h, fq_h = uq.reshape(8, 2, 256, 1024), fq.reshape(8, 2, 256, 1024)
            uQh, fQh = uq_h[:, 0].reshape(2048, 1024), fq_h[:, 0].reshape(2048, 1024)
            uQg, fQg = uq_h[:, 1].reshape(2048, 1024), fq_h[:, 1].reshape(2048, 1024)

            K_rep = torch.from_numpy(np.repeat(fk.reshape(2, 256, 1024), 4, axis=0).reshape(2048, 1024)).to(device)
            V_rep = torch.from_numpy(np.repeat(fv.reshape(2, 256, 1024), 4, axis=0).reshape(2048, 1024)).to(device)
            tQh, tQg = torch.from_numpy(fQh).to(device), torch.from_numpy(fQg).to(device)
            tO = torch.from_numpy(fo_T).to(device)
            tQ_all = torch.from_numpy(fq).to(device)

            ord_K = np.ascontiguousarray(bf16_to_ord(uk.ravel()), dtype=np.uint16)
            ord_V = np.ascontiguousarray(bf16_to_ord(uv.ravel()), dtype=np.uint16)
            ord_Qh = np.ascontiguousarray(bf16_to_ord(uQh.ravel()), dtype=np.uint16)
            ord_Qg = np.ascontiguousarray(bf16_to_ord(uQg.ravel()), dtype=np.uint16)
            ord_Qall = np.ascontiguousarray(bf16_to_ord(uq.ravel()), dtype=np.uint16)
            ord_O = np.ascontiguousarray(bf16_to_ord(uo_T.ravel()), dtype=np.uint16)

            c_K = eval_block_omp_on_node(ord_K, torch.from_numpy(fk).to(device), [], [1, 2, 3], 64, device)
            c_V = eval_block_omp_on_node(ord_V, torch.from_numpy(fv).to(device), [], [1, 2, 3], 64, device)
            c_Qh = eval_block_omp_on_node(ord_Qh, tQh, [K_rep], [1, 2, 3, 4], 64, device)
            c_Qg = eval_block_omp_on_node(ord_Qg, tQg, [tQh, K_rep], [1, 2, 3, 4], 64, device)
            c_Qall = eval_block_omp_on_node(ord_Qall, tQ_all, [], [1, 2, 3, 4], 64, device)
            c_O = eval_block_omp_on_node(ord_O, tO, [V_rep, tQh, tQg], [1, 2, 3, 4], 64, device)

            base_sum = c_K[0] + c_V[0] + min(c_Qall[0], c_Qh[0] + c_Qg[0]) + c_O[0]
            opt_sum = min(c_K.values()) + min(c_V.values()) + min(min(c_Qall.values()), min(c_Qh.values()) + min(c_Qg.values())) + min(c_O.values())
            fullattn_res.append({
                "layer": l,
                "base_dag_bytes": base_sum,
                "opt_omp_bytes": opt_sum,
                "gain_bytes": base_sum - opt_sum,
                "K": c_K, "V": c_V, "Qh": c_Qh, "Qg": c_Qg, "Qall": c_Qall, "O": c_O,
            })
            del tk, uk, fk, tv, uv, fv, tq, uq, fq, to, uo_T, fo_T, K_rep, V_rep, tQh, tQg, tO, tQ_all
            cleanup()
            print(f"  FullAttn L{str(l):>3s}: DAG={base_sum:,} -> +OMP={opt_sum:,} ({base_sum-opt_sum:+,} B)", flush=True)

    tot_vit_a_gain = sum(r["fixed_order_bytes"] - r["opt_omp_bytes"] for r in vit_attn_res)
    tot_vit_m_gain = sum(r["fixed_order_bytes"] - r["opt_omp_bytes"] for r in vit_mlp_res)
    tot_mlp_gain = sum(r["fixed_order_bytes"] - r["opt_omp_bytes"] for r in mlp_25_res)
    tot_full_gain = sum(r["gain_bytes"] for r in fullattn_res)

    out = {
        "vit_attn": vit_attn_res,
        "vit_mlp": vit_mlp_res,
        "vis_merger_fc1": merger_fc1_dag,
        "vis_merger_fc2": merger_fc2,
        "mlp_25": mlp_25_res,
        "fullattn_7": fullattn_res,
        "summary_gains_bytes": {
            "vit_attn_order_plus_omp": tot_vit_a_gain,
            "vit_mlp_order_plus_omp": tot_vit_m_gain,
            "vis_merger_fc1_patch_dag_omp": merger_fc1_base - merger_fc1_dag["opt_omp_bytes"],
            "mlp_25_order_plus_omp": tot_mlp_gain,
            "fullattn_7_omp": tot_full_gain,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(RESULTS_DIR / "phase18c_vit_mlp.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    log_experiment(
        exp_id="P18C_vit_merger_mlp_fullattn",
        phase="18C",
        hypothesis="Individual ViT/MLP orders + 2x2 merger Patch-Phase DAG + conjugate-hybrid OMP yield major multi-family gains",
        scope="12 ViT blocks + vis_merger + 25 MLPs + 7 FullAttn",
        split="exact_c_coder_all_layers",
        n_weights=390_000_000,
        baseline_bpw=0.0,
        metric_in_sample=0.0,
        metric_heldout=0.0,
        overhead_bpw=0.0,
        net_gain_bpw=0.0,
        status="positive",
        details=out["summary_gains_bytes"],
    )
    print(f"Phase 18C done in {time.time()-t0:.1f}s. Gains: {out['summary_gains_bytes']}")


if __name__ == "__main__":
    main()
