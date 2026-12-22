"""Reference fixture for the engine's DFlash 2 drafter (crates/amafloat-engine/tests/dflash_cuda.rs).

A tiny DFlash2DraftModel with random weights (z-lab reference, ref_model.py) drafts for a
synthetic context: prefill features, then cycles that append a few feature rows and propose
block - 1 tokens. Weights are stored BF16; the expected values are computed in fp32 from them,
and the same model run in BF16 gives the error a correct BF16 implementation has.

    .venv/bin/python -I scripts/dflash2/make_fixture.py crates/amafloat-engine/tests/fixtures/dflash2
"""

import copy
import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_model import DFlash2DraftModel, _crop_to, _make_cache  # noqa: E402
from transformers import Qwen3Config  # noqa: E402

H, LAYERS, NH, NKV, HD, INTER, VOCAB = 256, 2, 4, 2, 64, 256, 512
BLOCK, MASK, IDS, NTL, RANK, TOPK = 8, 511, [0, 2, 3], 4, 32, 16
N0, APPENDS = 37, [3, 1, 4, 2]
# `sliding`: causal sliding-window layers (Qwen4) with softcapped, scaled logits (Muse).
SLIDING = "--sliding" in sys.argv
WINDOW, SOFTCAP, MULT = 16, 20.0, 0.2


def config() -> dict:
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": H,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "intermediate_size": INTER,
        "vocab_size": VOCAB,
        "draft_vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
        "hidden_act": "silu",
        "attention_bias": False,
        "max_position_embeddings": 4096,
        "num_target_layers": NTL,
        "layer_types": ["full_attention"] * LAYERS,
        "sliding_window": None,
        "block_size": BLOCK,
        "tie_word_embeddings": False,
        "dflash_config": {
            "attention_mode": "gqa",
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": MASK,
            "selector_rank": RANK,
            "selector_top_k": TOPK,
            "target_layer_ids": IDS,
        },
    }
    if SLIDING:
        cfg.update(layer_types=["sliding_attention"] * LAYERS, sliding_window=WINDOW, use_sliding_window=True, max_window_layers=LAYERS, is_causal=True)
        cfg["dflash_config"].update(output_multiplier=MULT, final_logit_softcapping=SOFTCAP)
    return cfg


def bf(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).to(torch.float32)


def main(out: str) -> None:
    torch.manual_seed(0)
    cfg_d = config()
    cfg = Qwen3Config(**cfg_d)
    cfg._attn_implementation = "sdpa"
    model = DFlash2DraftModel(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith("base_kernel"):
                p.copy_(0.3 * torch.randn_like(p))
            elif "codebook" in name:
                p.copy_(torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
            p.copy_(bf(p))
    embed = bf(torch.randn(VOCAB, H))
    head = bf(torch.randn(VOCAB, H) / H**0.5 * 4)
    lm_head = torch.nn.Linear(H, VOCAB, bias=False)
    lm_head.weight.data = head

    feats = bf(torch.randn(N0, len(IDS) * H))
    appends = [bf(torch.randn(n, len(IDS) * H)) for n in APPENDS]
    anchors = torch.randint(0, VOCAB - 1, (len(APPENDS) + 1,)).tolist()

    def run(dtype: torch.dtype) -> list:
        m = copy.deepcopy(model).to(dtype)
        head_m = copy.deepcopy(lm_head).to(dtype)
        cache = _make_cache(m.config, BLOCK)
        positions = torch.arange(N0 + sum(APPENDS) + BLOCK + 1)[None]
        out = []
        start, ctx = N0, feats
        with torch.no_grad():
            for c in range(len(APPENDS) + 1):
                if c > 0:
                    ctx = appends[c - 1]
                    start += ctx.shape[0]
                ids = torch.tensor([[anchors[c]] + [MASK] * (BLOCK - 1)])
                hidden = m(
                    target_hidden=ctx[None].to(dtype),
                    noise_embedding=torch.nn.functional.embedding(ids, embed).to(dtype),
                    position_ids=positions[:, start - ctx.shape[0] : start + BLOCK],
                    past_key_values=cache,
                    use_cache=True,
                )[:, 1 - BLOCK :, :]
                _crop_to(cache, start)
                drafts, _, _ = m.propose(hidden, ids[:, 0], head_m, 0.0)
                out.append((start, ctx, hidden[0].float(), drafts[0].tolist()))
        return out

    # Expected: fp32 from the BF16 weights. The same model run in BF16 shows how far a correct
    # BF16 implementation lands from it (bf16_err, bf16_same): the engine's tolerance.
    cycles = []
    for c, ((start, ctx, h32, d32), (_, _, h16, d16)) in enumerate(zip(run(torch.float32), run(torch.bfloat16))):
        cycles.append(
            {
                "append": [] if c == 0 else ctx.tolist(),
                "pos": start,
                "anchor": anchors[c],
                "draft_hidden": h32.tolist(),
                "drafts": d32,
                "bf16_err": (h16 - h32).abs().max().item(),
                "bf16_same": sum(a == b for a, b in zip(d16, d32)),
                **({"bf16_drafts": d16} if SLIDING else {}),
            }
        )
        print(f"cycle {c}: pos {start} anchor {anchors[c]} drafts {d32} (BF16 run: {d16})")

    os.makedirs(os.path.join(out, "draft"), exist_ok=True)
    with open(os.path.join(out, "draft", "config.json"), "w") as f:
        json.dump(cfg_d | ({"num_target_layers": None} if SLIDING else {}), f, indent=1)  # null in some conversions
    sd = {}
    for k, v in model.state_dict().items():
        if k.endswith("_codebook.weight"):
            k = k[: -len(".weight")]
        sd[k] = v.to(torch.bfloat16).contiguous()
    save_file(sd, os.path.join(out, "draft", "model.safetensors"), metadata={"format": "pt"})
    save_file(
        {"model.embed_tokens.weight": embed.to(torch.bfloat16), "lm_head.weight": head.to(torch.bfloat16)},
        os.path.join(out, "target.safetensors"),
        metadata={"format": "pt"},
    )
    with open(os.path.join(out, "cycles.json"), "w") as f:
        json.dump({"feats": feats.tolist(), "cycles": cycles}, f, separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1])
