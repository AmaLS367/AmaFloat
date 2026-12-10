"""BF16 vs AmaFloat (lossless compressed weights) on a diffusers pipeline.

    python scripts/diffusion_bench.py embed  --model models/sana-600m-1024 --out out/diff
    python scripts/diffusion_bench.py run    --model models/sana-600m-1024 --out out/diff --mode bf16
    python scripts/diffusion_bench.py run    --model models/sana-600m-1024 --out out/diff --mode amaf
    python scripts/diffusion_bench.py compare --out out/diff

`embed` runs the text encoder once (CPU) and saves the prompt embeddings, so `run` keeps only
the denoiser (+ VAE) on the GPU. `run` times the denoising loop (CUDA events), saves the
final latents and the decoded image; `compare` checks that both modes give identical latents.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

PROMPT = "a cyberpunk cat with a neon sign that says 'AmaFloat', highly detailed, 8k"
NEG = ""


def variant(model, part):
    return "fp16" if any((Path(model) / part).glob("*.fp16*.safetensors")) else None


def pipe_cls(model):
    idx = json.loads((Path(model) / "model_index.json").read_text())
    import diffusers

    return getattr(diffusers, idx["_class_name"])


def embed(a):
    cls = pipe_cls(a.model)
    pipe = cls.from_pretrained(a.model, torch_dtype=torch.bfloat16, transformer=None, vae=None,
                               variant=variant(a.model, "text_encoder"))
    t = time.time()
    with torch.no_grad():
        pe, pm, ne, nm = pipe.encode_prompt(PROMPT, negative_prompt=NEG, do_classifier_free_guidance=True, device="cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"pe": pe, "pm": pm, "ne": ne, "nm": nm}, out / "embeds.pt")
    print(f"embeddings {tuple(pe.shape)} in {time.time() - t:.1f} s")


def run(a):
    import amafloat

    cls = pipe_cls(a.model)
    out = Path(a.out)
    emb = torch.load(out / "embeds.pt")
    load_t = time.time()
    pipe = cls.from_pretrained(a.model, torch_dtype=torch.bfloat16, text_encoder=None, tokenizer=None,
                               variant=variant(a.model, "transformer"))
    stats = None
    if a.mode == "amaf":
        cm = amafloat.compress(pipe.transformer, unit_elems=a.unit_elems)
        stats = cm.stats()
    pipe.to("cuda")
    if a.mode == "amaf" and a.budget:
        amafloat.set_budget(pipe.transformer, None if a.budget == "auto" else int(float(a.budget) * 2**20))
    load_t = time.time() - load_t
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    kw = dict(
        prompt_embeds=emb["pe"].cuda(), prompt_attention_mask=emb["pm"].cuda(),
        negative_prompt=None, negative_prompt_embeds=emb["ne"].cuda(), negative_prompt_attention_mask=emb["nm"].cuda(),
        num_inference_steps=a.steps, height=a.size, width=a.size, output_type="latent",
    )
    times, lat = [], None
    for i in range(a.runs + 1):  # first run = warm-up (cuBLAS heuristics, prefetch order)
        g = torch.Generator("cuda").manual_seed(a.seed)
        torch.cuda.reset_peak_memory_stats()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        with torch.no_grad():
            lat = pipe(generator=g, **kw).images
        e.record()
        torch.cuda.synchronize()
        if i:
            times.append(s.elapsed_time(e))
        elif a.mode == "amaf":
            stats = pipe.transformer._amafloat.stats()  # resident weights are chosen after pass 1
    peak = torch.cuda.max_memory_allocated()
    torch.save(lat.cpu(), out / f"latents_{a.mode}.pt")
    with torch.no_grad():
        img = pipe.vae.decode((lat / pipe.vae.config.scaling_factor).to(pipe.vae.dtype)).sample if hasattr(pipe.vae.config, "scaling_factor") else None
    if img is not None:
        from PIL import Image

        x = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(x).save(out / f"image_{a.mode}.png")
    r = {
        "mode": a.mode, "gpu": torch.cuda.get_device_name(), "steps": a.steps, "size": a.size,
        "ms_per_image": sorted(times), "ms_median": sorted(times)[len(times) // 2],
        "weights_alloc_mib": base_alloc / 2**20, "peak_alloc_mib": peak / 2**20, "load_s": load_t,
        "latents_sha256": hashlib.sha256(lat.cpu().view(torch.int16).numpy().tobytes()).hexdigest()[:16],
        "amafloat": stats,
    }
    print(json.dumps(r))
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(r) + "\n")


def compare(a):
    out = Path(a.out)
    x, y = torch.load(out / "latents_bf16.pt"), torch.load(out / "latents_amaf.pt")
    print("latents identical:", torch.equal(x, y), "max abs diff:", (x.float() - y.float()).abs().max().item())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["embed", "run", "compare"])
    p.add_argument("--model")
    p.add_argument("--out", default="out/diff")
    p.add_argument("--mode", choices=["bf16", "amaf"], default="amaf")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget", help="extra VRAM (MiB) for BF16-resident weights, or 'auto'")
    p.add_argument("--unit-elems", type=int, default=1 << 24)
    a = p.parse_args()
    {"embed": embed, "run": run, "compare": compare}[a.cmd](a)
