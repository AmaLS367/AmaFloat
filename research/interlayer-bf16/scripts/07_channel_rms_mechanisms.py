"""Step 1 (Phase 7): Mechanistic origin of cross-layer channel RMS correlation (r=0.98-0.996) & exact Jensen scale ceilings."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

from common import (
    MODEL_PATH,
    RESULTS_DIR,
    bf16_u16_to_float,
    cleanup,
    ensure_dirs,
    log_experiment,
)

FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23]
LIN_ATTN_LAYERS = [l for l in range(24) if l not in FULL_ATTN_LAYERS]


def rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def jensen_ceiling(rms: np.ndarray) -> float:
    r2 = (rms.astype(np.float64) ** 2).mean()
    l2 = np.log2(np.maximum(rms.astype(np.float64), 1e-12)).mean()
    return float(0.5 * np.log2(max(r2, 1e-24)) - l2)


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    print(f"Starting Phase 7: Channel RMS Mechanisms (RSS={rss_mb():.0f}MB)...", flush=True)

    writers: Dict[str, np.ndarray] = {}
    readers: Dict[str, np.ndarray] = {}
    norms: Dict[str, np.ndarray] = {}
    fam_ceilings: Dict[str, List[Tuple[int, float, float, float]]] = defaultdict(list)

    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        # 1. embed_tokens column RMS (chunked, low RAM)
        sl = sf.get_slice("model.language_model.embed_tokens.weight")
        nr, nc = sl.get_shape()
        sq = np.zeros(nc, dtype=np.float64)
        for r0 in range(0, nr, 16384):
            r1 = min(r0 + 16384, nr)
            c = sl[r0:r1, :].to(torch.float32).numpy().astype(np.float64)
            sq += (c * c).sum(axis=0)
            del c
        emb_rms = np.sqrt(sq / nr)
        writers["embed_tokens"] = emb_rms
        fam_ceilings["lm_embed"].append((nr * nc, jensen_ceiling(emb_rms), float(emb_rms.std() / emb_rms.mean()), float(emb_rms.max() / emb_rms.min())))
        cleanup()

        # 2. All 24 LM layers
        for l in range(24):
            # MLP
            for proj, ax, fam, store in [
                ("down_proj", 1, "lm_mlp_down", writers),
                ("gate_proj", 0, "lm_mlp_gate", readers),
                ("up_proj", 0, "lm_mlp_up", readers),
            ]:
                key = f"model.language_model.layers.{l}.mlp.{proj}.weight"
                t = sf.get_tensor(key).to(torch.float32).numpy()
                rms = np.sqrt((t * t).mean(axis=ax))
                store[f"L{l}.{proj}"] = rms
                fam_ceilings[fam].append((t.size, jensen_ceiling(rms), float(rms.std() / rms.mean()), float(rms.max() / rms.min())))
                del t

            # Attention
            if l in LIN_ATTN_LAYERS:
                for part, ax, fam, store in [
                    ("out_proj", 1, "lm_linattn_out_proj", writers),
                    ("in_proj_qkv", 0, "lm_linattn_in_proj_qkv", readers),
                    ("in_proj_z", 0, "lm_linattn_in_proj_z", readers),
                ]:
                    key = f"model.language_model.layers.{l}.linear_attn.{part}.weight"
                    t = sf.get_tensor(key).to(torch.float32).numpy()
                    rms = np.sqrt((t * t).mean(axis=ax))
                    store[f"L{l}.{part}"] = rms
                    fam_ceilings[fam].append((t.size, jensen_ceiling(rms), float(rms.std() / rms.mean()), float(rms.max() / rms.min())))
                    del t
            else:
                for part, ax, fam, store in [
                    ("o_proj", 1, "lm_fullattn_o_proj", writers),
                    ("q_proj", 0, "lm_fullattn_q_proj", readers),
                    ("k_proj", 0, "lm_fullattn_k_proj", readers),
                    ("v_proj", 0, "lm_fullattn_v_proj", readers),
                ]:
                    key = f"model.language_model.layers.{l}.self_attn.{part}.weight"
                    t = sf.get_tensor(key).to(torch.float32).numpy()
                    rms = np.sqrt((t * t).mean(axis=ax))
                    store[f"L{l}.{part}"] = rms
                    fam_ceilings[fam].append((t.size, jensen_ceiling(rms), float(rms.std() / rms.mean()), float(rms.max() / rms.min())))
                    del t

            # LayerNorms
            for nm in ["input_layernorm", "post_attention_layernorm"]:
                t = sf.get_tensor(f"model.language_model.layers.{l}.{nm}.weight").to(torch.float32).numpy()
                norms[f"L{l}.{nm}"] = np.abs(t)

        norms["lm_final_norm"] = np.abs(sf.get_tensor("model.language_model.norm.weight").to(torch.float32).numpy())

        # 3. MTP
        for part, ax, fam, store in [
            ("mlp.down_proj", 1, "mtp_mlp_down", writers),
            ("mlp.gate_proj", 0, "mtp_mlp_gate", readers),
            ("mlp.up_proj", 0, "mtp_mlp_up", readers),
            ("self_attn.o_proj", 1, "mtp_attn_o", writers),
            ("self_attn.q_proj", 0, "mtp_attn_q", readers),
        ]:
            t = sf.get_tensor(f"mtp.layers.0.{part}.weight").to(torch.float32).numpy()
            rms = np.sqrt((t * t).mean(axis=ax))
            store[f"mtp.{part}"] = rms
            fam_ceilings[fam].append((t.size, jensen_ceiling(rms), float(rms.std() / rms.mean()), float(rms.max() / rms.min())))
            del t
        norms["mtp.norm"] = np.abs(sf.get_tensor("mtp.norm.weight").to(torch.float32).numpy())
        norms["mtp.pre_fc_norm_emb"] = np.abs(sf.get_tensor("mtp.pre_fc_norm_embedding.weight").to(torch.float32).numpy())
        norms["mtp.pre_fc_norm_hid"] = np.abs(sf.get_tensor("mtp.pre_fc_norm_hidden.weight").to(torch.float32).numpy())

        # 4. ViT 768-dim channels
        vit_writers: Dict[str, np.ndarray] = {}
        vit_readers: Dict[str, np.ndarray] = {}
        vit_norms: Dict[str, np.ndarray] = {}
        for l in range(12):
            for part, ax, fam, store in [
                ("mlp.linear_fc2", 1, "vis_mlp_fc2", vit_writers),
                ("mlp.linear_fc1", 0, "vis_mlp_fc1", vit_readers),
                ("attn.proj", 1, "vis_attn_proj", vit_writers),
                ("attn.qkv", 0, "vis_attn_qkv", vit_readers),
            ]:
                t = sf.get_tensor(f"model.visual.blocks.{l}.{part}.weight").to(torch.float32).numpy()
                rms = np.sqrt((t * t).mean(axis=ax))
                store[f"vis{l}.{part}"] = rms
                fam_ceilings[fam].append((t.size, jensen_ceiling(rms), float(rms.std() / rms.mean()), float(rms.max() / rms.min())))
                del t
            vit_norms[f"vis{l}.norm1"] = np.abs(sf.get_tensor(f"model.visual.blocks.{l}.norm1.weight").to(torch.float32).numpy())
            vit_norms[f"vis{l}.norm2"] = np.abs(sf.get_tensor(f"model.visual.blocks.{l}.norm2.weight").to(torch.float32).numpy())

    cleanup()

    # Analyze Pre-Norm Scale-Symmetry vs Massive-Activation Mechanism
    # Compute log2(rms) correlations across roles at each layer
    def corr_log(a: np.ndarray, b: np.ndarray) -> float:
        la = np.log2(np.maximum(a, 1e-12))
        lb = np.log2(np.maximum(b, 1e-12))
        return float(np.corrcoef(la, lb)[0, 1])

    writer_to_writer = []
    writer_to_post_ln = []
    writer_to_next_in_ln = []
    writer_to_reader_same = []
    writer_to_next_down = []
    for l in range(24):
        down_l = writers[f"L{l}.down_proj"]
        attn_w_l = writers[f"L{l}.out_proj"] if l in LIN_ATTN_LAYERS else writers[f"L{l}.o_proj"]
        writer_to_writer.append(round(corr_log(down_l, attn_w_l), 4))
        writer_to_post_ln.append(round(corr_log(down_l, norms[f"L{l}.post_attention_layernorm"]), 4))
        writer_to_reader_same.append(round(corr_log(down_l, readers[f"L{l}.gate_proj"]), 4))
        if l < 23:
            writer_to_next_in_ln.append(round(corr_log(down_l, norms[f"L{l+1}.input_layernorm"]), 4))
            writer_to_next_down.append(round(corr_log(down_l, writers[f"L{l+1}.down_proj"]), 4))

    # Check embed_tokens vs L0, L12, L23 writers & readers & final_norm
    emb_links = {
        "emb_vs_L0.in_proj_qkv": round(corr_log(emb_rms, readers["L0.in_proj_qkv"]), 4),
        "emb_vs_L0.gate_proj": round(corr_log(emb_rms, readers["L0.gate_proj"]), 4),
        "emb_vs_L0.down_proj": round(corr_log(emb_rms, writers["L0.down_proj"]), 4),
        "emb_vs_L12.down_proj": round(corr_log(emb_rms, writers["L12.down_proj"]), 4),
        "emb_vs_L23.down_proj": round(corr_log(emb_rms, writers["L23.down_proj"]), 4),
        "emb_vs_L23.o_proj": round(corr_log(emb_rms, writers["L23.o_proj"]), 4),
        "emb_vs_final_norm": round(corr_log(emb_rms, norms["lm_final_norm"]), 4),
    }

    # Global SVD of log2(rms) matrix across all LM writers+readers+norms (d=1024)
    all_vecs = []
    all_names = []
    for k, v in list(writers.items()) + list(readers.items()) + list(norms.items()):
        all_vecs.append(np.log2(np.maximum(v, 1e-12)))
        all_names.append(k)
    M_log = np.stack(all_vecs, axis=0)  # [N_vecs, 1024]
    M_centered = M_log - M_log.mean(axis=1, keepdims=True)
    _, S_log, Vh_log = np.linalg.svd(M_centered, full_matrices=False)
    ev_ratio = (S_log ** 2) / (S_log ** 2).sum()
    cum_var = np.cumsum(ev_ratio)
    modes_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    modes_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    modes_99 = int(np.searchsorted(cum_var, 0.99) + 1)

    # Top-10 and bottom-10 persistent channels (by mean log2_rms across down_proj L0..23)
    down_mat = np.stack([np.log2(writers[f"L{l}.down_proj"]) for l in range(24)], axis=0)  # [24, 1024]
    mean_down_log2 = down_mat.mean(axis=0)
    top10_ch = np.argsort(-mean_down_log2)[:10].tolist()
    bot10_ch = np.argsort(mean_down_log2)[:10].tolist()

    # Check if top/bot channels in L0 stay top/bot in L23 and embed_tokens
    top_ch_trajectory = {
        int(c): {
            "L0_down": round(float(writers["L0.down_proj"][c]), 5),
            "L12_down": round(float(writers["L12.down_proj"][c]), 5),
            "L23_down": round(float(writers["L23.down_proj"][c]), 5),
            "L12_out_or_o": round(float(writers["L12.out_proj"][c]), 5),
            "L23_o_proj": round(float(writers["L23.o_proj"][c]), 5),
            "embed_rms": round(float(emb_rms[c]), 5),
            "L12_post_ln": round(float(norms["L12.post_attention_layernorm"][c]), 5),
        }
        for c in top10_ch[:5] + bot10_ch[:5]
    }

    # Whole-model Jensen ceiling summary
    tot_model_bf16 = 873_436_192
    fam_summary = {}
    sum_weighted_jensen_bits = 0.0
    covered_weights = 0
    for fam, items in sorted(fam_ceilings.items(), key=lambda x: -sum(i[0] for i in x[1])):
        nw = sum(i[0] for i in items)
        wj = sum(i[0] * i[1] for i in items) / nw
        wcv = sum(i[0] * i[2] for i in items) / nw
        wrat = sum(i[0] * i[3] for i in items) / nw
        sum_weighted_jensen_bits += nw * wj
        covered_weights += nw
        fam_summary[fam] = {
            "n_tensors": len(items),
            "n_weights": nw,
            "pct_model": round(100.0 * nw / tot_model_bf16, 2),
            "jensen_ceil_bpw": round(wj, 5),
            "mean_CV": round(wcv, 4),
            "mean_max_min_ratio": round(wrat, 2),
            "total_mbit_potential": round(nw * wj / 1e6, 3),
        }

    whole_model_jensen_bpw = sum_weighted_jensen_bits / tot_model_bf16

    # Also check ViT cross-layer channel RMS correlation
    vit_fc2_adj = [round(corr_log(vit_writers[f"vis{l}.mlp.linear_fc2"], vit_writers[f"vis{l+1}.mlp.linear_fc2"]), 4) for l in range(11)]
    vit_proj_adj = [round(corr_log(vit_writers[f"vis{l}.attn.proj"], vit_writers[f"vis{l+1}.attn.proj"]), 4) for l in range(11)]

    out = {
        "mechanisms": {
            "writer_to_writer_same_layer_log_r": writer_to_writer,
            "writer_to_post_ln_same_layer_log_r": writer_to_post_ln,
            "writer_to_next_in_ln_log_r": writer_to_next_in_ln,
            "writer_to_reader_gate_same_layer_log_r": writer_to_reader_same,
            "down_proj_adj_log_r": writer_to_next_down,
            "embed_links": emb_links,
            "global_log_rms_svd": {
                "n_vectors": len(all_vecs),
                "top10_var_ratio": [round(float(x), 4) for x in ev_ratio[:10]],
                "modes_for_90pct_var": modes_90,
                "modes_for_95pct_var": modes_95,
                "modes_for_99pct_var": modes_99,
            },
            "top5_and_bot5_channels": top_ch_trajectory,
            "vit_fc2_adj_log_r": vit_fc2_adj,
            "vit_proj_adj_log_r": vit_proj_adj,
        },
        "jensen_ceilings": {
            "covered_weights": covered_weights,
            "total_model_bf16_weights": tot_model_bf16,
            "whole_model_pure_channel_jensen_bpw": round(whole_model_jensen_bpw, 5),
            "by_family": fam_summary,
        },
    }

    with open(RESULTS_DIR / "phase7_channel_mechanisms.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    log_experiment(
        exp_id="P7_channel_rms_mechanisms_and_jensen",
        phase="phase7",
        hypothesis="Origin of r=0.98-0.996 channel RMS correlation & exact whole-model Jensen scale ceiling",
        scope="all_lm_mtp_vit_channel_projections",
        split="full_model_exact",
        n_weights=covered_weights,
        baseline_bpw=10.5617,
        metric_in_sample=whole_model_jensen_bpw,
        metric_heldout=whole_model_jensen_bpw,
        overhead_bpw=0.0,
        net_gain_bpw=whole_model_jensen_bpw,
        status="diagnostic",
        details={"modes_90": modes_90, "whole_model_jensen_bpw": whole_model_jensen_bpw},
    )

    print("\n=== PHASE 7 SUMMARY ===")
    print(f"SVD of {len(all_vecs)} log2-RMS vectors: modes for 90%/95%/99% var = {modes_90}/{modes_95}/{modes_99}")
    print(f"Writer(down_proj) vs Writer(attn_out) same-layer log_r mean: {np.mean(writer_to_writer):.4f}")
    print(f"Writer(down_proj) vs post_attention_layernorm log_r mean: {np.mean(writer_to_post_ln):.4f}")
    print(f"Writer(down_proj) vs next input_layernorm log_r mean: {np.mean(writer_to_next_in_ln):.4f}")
    print(f"Writer(down_proj) vs Reader(gate_proj) same-layer log_r mean: {np.mean(writer_to_reader_same):.4f}")
    print(f"Embed links: {emb_links}")
    print(f"ViT fc2 adj log_r mean: {np.mean(vit_fc2_adj):.4f} | proj adj log_r mean: {np.mean(vit_proj_adj):.4f}")
    print(f"WHOLE-MODEL PURE CHANNEL-RMS JENSEN CEILING: {whole_model_jensen_bpw:.5f} bpw")
    for fam, d in fam_summary.items():
        print(f"  {fam:24s} ({d['pct_model']:5.2f}%) | CV={d['mean_CV']:.3f} | ratio={d['mean_max_min_ratio']:5.1f}x | jensen={d['jensen_ceil_bpw']:.4f} bpw | {d['total_mbit_potential']:.2f} Mbit")
    print(f"Done in {time.time()-t0:.1f}s, RSS={rss_mb():.0f}MB")


if __name__ == "__main__":
    main()
