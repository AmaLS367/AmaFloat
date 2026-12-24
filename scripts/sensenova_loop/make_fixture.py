"""Reference fixture for SenseNova-Loop (crates/amafloat-engine/tests/sensenova_loop.rs).

A tiny model with random weights, run by the checkpoint's own `modeling_sensenova_loop.py`
(download it from huggingface.co/sensenova/SenseNova-Loop-9B and read it: it is executed) in
fp32: the logits after a prompt, then token by token on the cache.

    python scripts/sensenova_loop/make_fixture.py modeling_sensenova_loop.py \
        crates/amafloat-engine/tests/fixtures/sensenova_loop

Needs torch, transformers 5.18 and safetensors.
"""

import importlib.util
import json
import os
import sys

import torch
from safetensors.torch import save_file

H, INTER, VOCAB, NH, NKV, HD, NKH, NVH, DK = 64, 96, 64, 2, 1, 32, 2, 4, 16
TYPES = ["linear_attention", "full_attention", "linear_attention", "full_attention", "linear_attention"]
START, END = 1, 4
PROMPT, STEPS = 9, 5

CONFIG = {
    "model_type": "sensenova_loop",
    "tie_word_embeddings": False,
    "loop_settings": {"counts": [2], "eval_count": 2, "start": START, "end": END},
    "mhc": {"start": START, "end": END, "streams": 2, "iterations": 20, "fixed_identity": False, "pre_scale": 1.0},
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": H,
        "intermediate_size": INTER,
        "num_hidden_layers": len(TYPES),
        "layer_types": TYPES,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": DK,
        "linear_value_head_dim": DK,
        "linear_num_key_heads": NKH,
        "linear_num_value_heads": NVH,
        "tie_word_embeddings": False,
        # A small original context: the YaRN ramp covers some of the few frequencies.
        "max_position_embeddings": 512,
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "factor": 2.0,
            "original_max_position_embeddings": 256,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
    },
    "vision_config": {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 16,
        "num_heads": 2,
        "out_hidden_size": H,
        "num_position_embeddings": 16,
        "deepstack_visual_indexes": [],
    },
}


def main() -> None:
    src, out = sys.argv[1:3]
    spec = importlib.util.spec_from_file_location("modeling_sensenova_loop", src)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

    torch.manual_seed(1)
    cfg = ref.SenseNovaLoopConfig(**CONFIG)
    cfg._attn_implementation = "eager"
    model = ref.SenseNovaLoopForConditionalGeneration(cfg).float().eval()
    weights = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".visual." in name:
                continue
            if "mhc_" in name:
                p.normal_(0.0, 1.0 if name.endswith("bias") else 0.1)
            elif p.dim() > 1:
                p.normal_(0.0, 1.0 / p.shape[-1] ** 0.5)
            else:
                p.add_(torch.randn_like(p) * 0.1)
            weights[name] = p.detach().clone().contiguous()
        ids = torch.randint(0, VOCAB, (1, PROMPT + STEPS))
        o = model(input_ids=ids[:, :PROMPT], use_cache=True)
        rows = [o.logits[0]]
        for i in range(PROMPT, PROMPT + STEPS):
            o = model(input_ids=ids[:, i : i + 1], past_key_values=o.past_key_values, use_cache=True)
            rows.append(o.logits[0])
    os.makedirs(out, exist_ok=True)
    save_file(weights, os.path.join(out, "model.safetensors"))
    save_file({"ids": ids[0].to(torch.int64), "logits": torch.cat(rows).contiguous()}, os.path.join(out, "expected.safetensors"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({k: v for k, v in CONFIG.items() if k != "vision_config"}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
