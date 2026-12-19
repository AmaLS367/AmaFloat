"""Baseline vs amafloat.compress on F32 / FP16 / BF16 models: bit-identical outputs, peak VRAM,
forward time. Each model runs in a fresh process (clean peak-memory numbers).

    python scripts/bench_torch_wide.py whisper models/whisper-tiny
    python scripts/bench_torch_wide.py clip models/clip-vit-large-patch14
    python scripts/bench_torch_wide.py taesd models/taesd
    python scripts/bench_torch_wide.py unet <diffusers unet dir>
    python scripts/bench_torch_wide.py lm models/qwen3-0.6b
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import torch


def build(kind, path):
    if kind == "whisper":
        from transformers import WhisperForConditionalGeneration

        m = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype="auto")
        g = torch.Generator().manual_seed(0)
        feats = torch.randn(1, m.config.num_mel_bins, 3000, generator=g)
        dec = torch.tensor([[m.config.decoder_start_token_id] + list(range(100, 163))])
        args = lambda dt: dict(input_features=feats.to("cuda", dt), decoder_input_ids=dec.cuda())
        out = lambda o: o.logits
    elif kind == "clip":
        from transformers import CLIPModel

        m = CLIPModel.from_pretrained(path, torch_dtype="auto")
        g = torch.Generator().manual_seed(0)
        px = torch.randn(4, 3, 224, 224, generator=g)
        ids = torch.randint(0, 49000, (4, 77), generator=g)
        args = lambda dt: dict(pixel_values=px.to("cuda", dt), input_ids=ids.cuda())
        out = lambda o: torch.cat([o.image_embeds.flatten(), o.text_embeds.flatten()])
    elif kind == "taesd":
        from diffusers import AutoencoderTiny

        m = AutoencoderTiny.from_pretrained(path, torch_dtype=torch.float32)
        z = torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(0))
        m.forward = lambda latents: m.decode(latents).sample
        args = lambda dt: dict(latents=z.to("cuda", dt))
        out = lambda o: o
    elif kind == "unet":
        from diffusers import UNet2DConditionModel

        m = UNet2DConditionModel.from_pretrained(path, torch_dtype="auto")
        g = torch.Generator().manual_seed(0)
        z = torch.randn(1, 4, 64, 64, generator=g)
        ctx = torch.randn(1, 77, m.config.cross_attention_dim, generator=g)
        args = lambda dt: dict(sample=z.to("cuda", dt), timestep=torch.tensor([999], device="cuda"), encoder_hidden_states=ctx.to("cuda", dt))
        out = lambda o: o.sample
    elif kind == "lm":
        from transformers import AutoModelForCausalLM

        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto")
        ids = torch.randint(0, m.config.vocab_size, (1, 256), generator=torch.Generator().manual_seed(0))
        args = lambda dt: dict(input_ids=ids.cuda())
        out = lambda o: o.logits
    else:
        raise SystemExit(f"unknown kind {kind}")
    return m.eval(), args, out


def one(kind, path, mode, reps):
    import amafloat

    m, args, out = build(kind, path)
    dt = next(p.dtype for p in m.parameters() if p.is_floating_point())
    info = {"mode": mode, "dtype": str(dt).removeprefix("torch.")}
    if mode == "amafloat":
        try:
            cm = amafloat.compress(m)
        except ValueError as e:
            info["skipped"] = str(e)
            cm = None
    m.cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    info["weights_mib"] = torch.cuda.memory_allocated() / 2**20
    a = args(dt)
    with torch.no_grad():
        y = out(m(**a))  # warm-up (and the profiling pass of amafloat)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            y2 = out(m(**a))
        torch.cuda.synchronize()
    info["ms"] = (time.perf_counter() - t) / reps * 1e3
    info["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    info["repeat_equal"] = bool(torch.equal(y, y2))
    if mode == "amafloat" and cm is not None:
        st = cm.stats()
        info.update(layers=st["layers"], sources=st["sources"], exceptions=st["exceptions"], ratio=round(st["ratio"], 4))
    torch.save(y.cpu(), os.path.join(tempfile.gettempdir(), f"bench_wide_{mode}.pt"))
    print(json.dumps(info))


def main():
    kind, path = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    if len(sys.argv) > 4:
        return one(kind, path, sys.argv[4], reps)
    res = {}
    for mode in ["baseline", "amafloat"]:
        r = subprocess.run([sys.executable, __file__, kind, path, str(reps), mode], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stderr[-3000:])
        res[mode] = json.loads(r.stdout.strip().splitlines()[-1])
    a, b = (torch.load(os.path.join(tempfile.gettempdir(), f"bench_wide_{m}.pt")) for m in ("baseline", "amafloat"))
    res["outputs_bit_identical"] = bool(torch.equal(a, b))
    res["max_abs_diff"] = float((a.float() - b.float()).abs().max())
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
