#!/usr/bin/env python3
"""Write a tiny random `qwen4_moe` checkpoint (all op types of the Qwen4 engines: Gated
DeltaNet, QSA indexed attention, hyper-connections, routed MoE + shared expert, n-gram PLE)
for tests without the 35B model. Weights are random bf16, scaled so activations stay O(1).

    python3 scripts/make_tiny_qwen4.py models/qwen4-tiny [--tokenizer models/qwen3-0.6b]
"""
import argparse, json, os, shutil, struct
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tokenizer", default="models/qwen3-0.6b", help="dir with tokenizer.json / tokenizer_config.json")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

H, NS, LR = 256, 2, 256
NH, NKV, HD = 2, 1, 256
NK, NV, DK, DV = 2, 2, 128, 128
NE, TOPK, IM = 8, 2, 256
NI, DI = 2, 128
HPN = 1
VOCAB = 151936
LAYERS = ["linear_attention", "linear_attention", "linear_attention", "indexed_attention",
          "linear_attention", "indexed_attention"]
PLE_LAYERS = [2, 5]  # 1-based
cfg = {
    "architectures": ["Qwen4MoeForCausalLM"],
    "model_type": "qwen4_moe",
    "text_config": {
        "model_type": "qwen4_moe_text",
        "hidden_size": H, "num_hidden_layers": len(LAYERS), "num_attention_heads": NH,
        "num_key_value_heads": NKV, "head_dim": HD, "rms_norm_eps": 1e-6, "vocab_size": VOCAB,
        "layer_types": LAYERS, "linear_conv_kernel_dim": 4, "linear_key_head_dim": DK,
        "linear_num_key_heads": NK, "linear_num_value_heads": NV, "linear_value_head_dim": DV,
        "rope_parameters": {"rope_theta": 1e6, "partial_rotary_factor": 0.25},
        "eos_token_id": 151645, "num_experts": NE, "num_experts_per_tok": TOPK,
        "moe_intermediate_size": IM, "shared_expert_intermediate_size": IM, "norm_topk_prob": True,
        "hc_count": NS, "hc_lowrank": LR, "ple_layer_ids": PLE_LAYERS, "ple_conv_kernel_size": 4,
        "ngram_size": 3, "heads_per_ngram": HPN, "indexer_n_heads": NI, "indexer_kv_heads": 1,
        "indexer_head_dim": DI, "indexer_budget": 16, "indexer_compress_ratio": 4,
        "output_gate_type": "sigmoid", "hidden_act": "silu", "tie_word_embeddings": False,
    },
}

T = {}
def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def mat(n, k, scale=1.0):
    return ("BF16", [n, k], bf16(rng.standard_normal((n, k)) * scale / np.sqrt(k)))
def vec(n, scale=0.1, dtype="F32", mean=0.0):
    v = rng.standard_normal(n) * scale + mean
    return (dtype, [n], np.asarray(v, np.float32) if dtype == "F32" else bf16(v))

p = "model.language_model"
NSH = NS * H
def hc(pre, inject=True):
    T[f"{pre}.hc_norm.weight"] = vec(NSH)
    T[f"{pre}.input_mix_weight_down.weight"] = mat(LR, NSH)
    T[f"{pre}.input_mix_weight_up.weight"] = mat(NSH, LR)
    if inject:
        T[f"{pre}.block_inject_weight.weight"] = mat(NS, NSH)

for i, ty in enumerate(LAYERS):
    l = f"{p}.layers.{i}"
    hc(f"{l}.attn_hyper_connection")
    hc(f"{l}.mlp_hyper_connection")
    if ty == "linear_attention":
        x = f"{l}.linear_attn"
        cd = 2 * NK * DK + NV * DV
        T[f"{x}.in_proj_qkv.weight"] = mat(cd, H)
        T[f"{x}.in_proj_z.weight"] = mat(NV * DV, H)
        T[f"{x}.in_proj_b.weight"] = mat(NV, H)
        T[f"{x}.in_proj_a.weight"] = mat(NV, H)
        T[f"{x}.out_proj.weight"] = mat(H, NV * DV)
        T[f"{x}.conv1d.weight"] = ("F32", [cd, 1, 4], np.asarray(rng.standard_normal(cd * 4) * 0.5, np.float32))
        T[f"{x}.A_log"] = vec(NV, 0.5)
        T[f"{x}.dt_bias"] = vec(NV, 0.5)
        T[f"{x}.norm.weight"] = vec(DV, 0.1, mean=1.0)
    else:
        x = f"{l}.self_attn"
        T[f"{x}.q_proj.weight"] = mat(NH * 2 * HD, H)
        T[f"{x}.k_proj.weight"] = mat(NKV * HD, H)
        T[f"{x}.v_proj.weight"] = mat(NKV * HD, H)
        T[f"{x}.o_proj.weight"] = mat(H, NH * HD)
        T[f"{x}.q_norm.weight"] = vec(HD)
        T[f"{x}.k_norm.weight"] = vec(HD)
        T[f"{x}.indexer.index_qk_proj.weight"] = mat(NI * DI + DI, H)
        T[f"{x}.indexer.q_layernorm.weight"] = vec(DI)
        T[f"{x}.indexer.k_layernorm.weight"] = vec(DI)
    m = f"{l}.mlp"
    T[f"{m}.gate.weight"] = mat(NE, H, 4.0)
    T[f"{m}.experts.gate_up_proj"] = ("BF16", [NE, 2 * IM, H], bf16(rng.standard_normal((NE, 2 * IM, H)) / np.sqrt(H)))
    T[f"{m}.experts.down_proj"] = ("BF16", [NE, H, IM], bf16(rng.standard_normal((NE, H, IM)) / np.sqrt(IM)))
    T[f"{m}.shared_expert.gate_proj.weight"] = mat(IM, H)
    T[f"{m}.shared_expert.up_proj.weight"] = mat(IM, H)
    T[f"{m}.shared_expert.down_proj.weight"] = mat(H, IM)
    T[f"{m}.shared_expert_gate.weight"] = mat(1, H)
    if i + 1 in PLE_LAYERS:
        q = f"{l}.ple"
        sizes = [1009, 1013][: 2 * HPN] if HPN == 1 else [1009 + 2 * j for j in range(2 * HPN)]
        offs = np.cumsum([0] + sizes[:-1])
        T[f"{q}.ple_embedding.ngram_embedding.weight"] = ("BF16", [sum(sizes), 128], bf16(rng.standard_normal((sum(sizes), 128))))
        T[f"{q}.ple_embedding.layer_multipliers"] = ("I64", [3], np.array([1000003, 999983, 998111], np.int64))
        T[f"{q}.ple_embedding.ngram_heads_vocab_sizes"] = ("I64", [2 * HPN], np.array(sizes, np.int64))
        T[f"{q}.ple_embedding.ngram_heads_offsets"] = ("I64", [2 * HPN], np.array(offs, np.int64))
        K = 2 * HPN * 128
        T[f"{q}.key_proj.weight"] = mat(NSH, K)
        T[f"{q}.value_proj.weight"] = mat(H, K)
        T[f"{q}.norm_key.weight"] = vec(NSH)
        T[f"{q}.norm_query.weight"] = vec(NSH)
        T[f"{q}.norm_conv.weight"] = vec(NSH)
        T[f"{q}.conv1d.weight"] = ("F32", [NSH, 1, 4], np.asarray(rng.standard_normal(NSH * 4) * 0.5, np.float32))

T[f"{p}.embed_tokens.weight"] = ("BF16", [VOCAB, H], bf16(rng.standard_normal((VOCAB, H))))
T["lm_head.weight"] = mat(VOCAB, H, 4.0)
hc(f"{p}.hyper_connection_mixer", inject=False)

os.makedirs(a.out, exist_ok=True)
hdr, blobs, off = {}, [], 0
for name in sorted(T):
    dt, shape, arr = T[name]
    b = np.ascontiguousarray(arr).tobytes()
    hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(b)]}
    blobs.append(b)
    off += len(b)
h = json.dumps(hdr).encode()
h += b" " * (-len(h) % 8)
with open(os.path.join(a.out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(h)))
    f.write(h)
    for b in blobs:
        f.write(b)
with open(os.path.join(a.out, "config.json"), "w") as f:
    json.dump(cfg, f, indent=1)
for n in ["tokenizer.json", "tokenizer_config.json"]:
    shutil.copy(os.path.join(a.tokenizer, n), a.out)
print(f"{a.out}: {len(T)} tensors, {off / 2**20:.1f} MiB")
