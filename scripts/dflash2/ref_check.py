"""Check the engine's DFlash 2 drafts against the z-lab reference drafter on a real model.

    python ref_check.py TARGET_DIR DRAFT_DIR DUMP.jsonl

DUMP is what `AMAF_DFLASH_DUMP=DUMP amafloat-run --dflash DRAFT_DIR ...` wrote: a line per
verify ({"pos", "anchor", "drafts", "accepted"}) and a last one with the whole sequence
({"tokens"}). The target (transformers, trust_remote_code) runs once over that sequence with
forward hooks on its decoder layer calls, which gives the residual stream after every unrolled
layer (Nanbeige 4.3 loops its 22 layers twice: 44 calls). For every cycle the reference
drafter (ref_model.DFlash2DraftModel) sees the same context features (positions < pos) and
anchor, and drafts with the target's lm_head. Prints the share of draft positions where the
engine and the reference agree, and for both the mean accepted length against the committed
greedy tokens (up to block - 1 = 7, unlike the engine's verify width).
"""

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_model import DFlash2DraftModel, _make_cache  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402


def accepted(drafts: list[int], truth: list[int]) -> int:
    n = 0
    while n < len(drafts) and n < len(truth) and drafts[n] == truth[n]:
        n += 1
    return n


def main(target_dir: str, draft_dir: str, dump: str) -> None:
    lines = [json.loads(x) for x in open(dump)]
    tokens = next(x["tokens"] for x in reversed(lines) if "tokens" in x)
    cycles = [x for x in lines if "drafts" in x]
    dev = "cuda"
    target = AutoModelForCausalLM.from_pretrained(target_dir, trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
    layers = target.model.layers
    outs: list[torch.Tensor] = []
    hooks = [m.register_forward_hook(lambda _m, _i, o: outs.append(o[0] if isinstance(o, tuple) else o)) for m in layers]
    with torch.no_grad():
        target(torch.tensor([tokens], device=dev), use_cache=False)
    for h in hooks:
        h.remove()
    cfg = AutoConfig.from_pretrained(draft_dir)
    ids = cfg.dflash_config["target_layer_ids"]
    assert len(outs) >= max(ids) + 1, f"{len(outs)} decoder layer calls, the drafter reads layer {max(ids)}"
    feats = torch.cat([outs[i] for i in ids], dim=-1)  # [1, n, len(ids) * hidden]
    del outs
    cfg._attn_implementation = "sdpa"
    draft = DFlash2DraftModel.from_pretrained(draft_dir, config=cfg, dtype=torch.bfloat16).to(dev).eval()
    embed = target.get_input_embeddings()
    head = target.get_output_embeddings()
    block, mask = cfg.block_size, cfg.dflash_config["mask_token_id"]
    agree = total = acc_e = acc_r = 0
    for c in cycles:
        p, a = c["pos"], c["anchor"]
        assert tokens[p] == a, f"cycle at {p}: anchor {a}, sequence has {tokens[p]}"
        with torch.no_grad():
            bid = torch.tensor([[a] + [mask] * (block - 1)], device=dev)
            hidden = draft(
                target_hidden=feats[:, :p],
                noise_embedding=embed(bid),
                position_ids=torch.arange(p + block, device=dev)[None],
                past_key_values=_make_cache(cfg, block),
                use_cache=True,
            )[:, 1 - block :, :]
            ref = draft.propose(hidden, bid[:, 0], head, 0.0)[0][0].tolist()
        eng = c["drafts"]
        truth = tokens[p + 1 : p + block]
        agree += sum(x == y for x, y in zip(eng, ref))
        total += min(len(eng), len(ref))
        acc_e += accepted(eng, truth)
        acc_r += accepted(ref, truth)
        print(f"pos {p}: engine {eng} reference {ref} truth {truth}")
    n = max(len(cycles), 1)
    print(f"cycles {len(cycles)}: drafts agree on {agree}/{total} = {100 * agree / max(total, 1):.1f} % of positions")
    print(f"mean accepted (of {block - 1}): engine {acc_e / n:.3f}, reference {acc_r / n:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
