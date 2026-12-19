#!/usr/bin/env python3
"""Write a tiny random `muse_glimmer` checkpoint (Muse Glimmer 1.5 layout: sandwich (1 + w)
norms, normed embeddings, weightless q / k norms, per-channel attention gate, sliding-window
RoPE layers and NoPE global layers, logit multiplier + softcap) with `transformers`, and the
reference logits of a prompt's last position (f32 LE) for `amafloat-run --ref-logits`.

    python3 scripts/make_tiny_muse.py OUT --tokenizer DIR [--prompt TEXT]

DIR holds the real model's tokenizer.json, tokenizer_config.json, chat_template.jinja and
generation_config.json (copied). Needs torch and a `transformers` with muse_glimmer.
"""
import argparse, json, os, shutil

import torch
from tokenizers import Tokenizer
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--prompt", default="The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is")
ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--window", type=int, default=8, help="sliding window (small, so a short prompt crosses it)")
ap.add_argument("--inter", type=int, default=0, help="MLP width (default 2 * hidden)")
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--vocab", type=int, default=0, help="vocab size of another tokenizer in --tokenizer (default: the real one)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)

real = json.load(open(os.path.join(a.tokenizer, "config.json")))
tc = dict(real["text_config"])
L = a.layers
if a.vocab:
    tc.update(vocab_size=a.vocab, bos_token_id=0, eos_token_id=0, pad_token_id=0)
tc.update(
    hidden_size=a.hidden,
    intermediate_size=a.inter or 2 * a.hidden,
    num_hidden_layers=L,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=128,
    sliding_window=a.window,
    layer_types=tc["layer_types"][:L],
    layer_rope_theta=tc["layer_rope_theta"][:L],
)
vc = dict(real["vision_config"])
vc.update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2, layer_types=["window_attention", "full_attention"])
cfg = dict(real)
cfg.update(text_config=tc, vision_config=vc, out_hidden_size=a.hidden, projector_hidden_size=128)
config = MuseGlimmerConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "transformers_version")})
model = MuseGlimmerForConditionalGeneration(config).eval()

with torch.no_grad():
    for name, p in model.named_parameters():
        if p.dim() == 1:
            # Norm weights (centred ones init to 0): random, so (1 + w) vs w matters.
            p.copy_(torch.randn_like(p) * 0.3 + (1.0 if name.endswith("language_model.norm.weight") else 0.0))
        elif "embed_tokens" in name:
            p.copy_(torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5 * (4.0 if name == "lm_head.weight" else 1.0))
model = model.to(torch.bfloat16)
model.config._attn_implementation = "eager"
os.makedirs(a.out, exist_ok=True)
model.save_pretrained(a.out, safe_serialization=True)
for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"]:
    if os.path.exists(os.path.join(a.tokenizer, f)):
        shutil.copy(os.path.join(a.tokenizer, f), a.out)

# Reference: the prompt as amafloat-run tokenizes it (tokenizer.json, special tokens on).
ids = Tokenizer.from_file(os.path.join(a.out, "tokenizer.json")).encode(a.prompt, add_special_tokens=True).ids
with torch.no_grad():
    assert max(ids) < tc["vocab_size"], "prompt token outside the vocab"
    out = model(input_ids=torch.tensor([ids]), use_cache=True)
    logits = out.logits[0, -1].float().numpy()
    # Greedy continuation (decode steps through the cache), for --dump-trace comparisons.
    cache, nxt, gen = out.cache, int(logits.argmax()), []
    for _ in range(16):
        gen.append(nxt)
        o = model(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
        cache, nxt = o.cache, int(o.logits[0, -1].float().argmax())
logits.astype("<f4").tofile(os.path.join(a.out, "ref_logits.f32"))
json.dump({"prompt": a.prompt, "ids": ids, "greedy": gen}, open(os.path.join(a.out, "ref.json"), "w"))
print(f"{a.out}: {len(ids)} prompt tokens, argmax {int(logits.argmax())}, greedy {gen}")
