"""Step time and memory of several LoRAs on the compressed SANA 600M transformer (1024 px).

    python scripts/bench_lora.py models/sana-600m-1024/transformer [rounds]

The LoRAs are random, rank 32, on every attention projection. The settings take turns, so that
a GPU that slows down as it warms up slows all of them."""
import glob
import sys
import time

import torch
from diffusers import SanaTransformer2DModel

import amafloat

RANK, STEPS = 32, 3


def lora(model, seed):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and n.rsplit(".", 2)[-1 if not n.endswith(".0") else -2] in ("to_q", "to_k", "to_v", "to_out"):
            sd[n + ".lora_A.weight"] = (torch.randn(RANK, m.in_features, generator=g) * 0.02).bfloat16()
            sd[n + ".lora_B.weight"] = (torch.randn(m.out_features, RANK, generator=g) * 0.002).bfloat16()
    return sd


@torch.inference_mode()
def main(path, rounds=6):
    m = SanaTransformer2DModel.from_pretrained(path, torch_dtype=torch.bfloat16, variant="fp16" if glob.glob(path + "/*.fp16.safetensors") else None)
    files = {f"l{i}": lora(m, i) for i in range(3)}
    raw = sum(t.numel() * 2 for t in files["l0"].values())
    amafloat.compress(m)
    m.cuda()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 32, 32, 32, generator=g).to("cuda", torch.bfloat16)
    ctx = torch.randn(2, 300, 2304, generator=g).to("cuda", torch.bfloat16)
    t = torch.tensor([500, 500], device="cuda")
    step = lambda: m(x, encoder_hidden_states=ctx, timestep=t, return_dict=False)[0]
    base = step()
    step()
    t0 = time.perf_counter()
    for n, sd in files.items():
        amafloat.load_lora(m, sd, n)
    print(f"load and compress: {(time.perf_counter() - t0) / 3:.2f} s per LoRA, {len(files['l0']) // 2} layers")
    times, vram, switch = {}, {}, []
    for budget in (0, 1 << 30):
        amafloat.set_budget(m, budget)
        for r in range(rounds):
            for k in (0, 1, 3) if r % 2 else (3, 1, 0):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                amafloat.set_loras(m, {f"l{i}": 0.8 for i in range(k)})
                switch.append(time.perf_counter() - t0)
                step(), step()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(STEPS):
                    step()
                torch.cuda.synchronize()
                times.setdefault((budget, k), []).append((time.perf_counter() - t0) / STEPS)
                vram[budget, k] = torch.cuda.memory_allocated()
    amafloat.set_loras(m, {})
    assert torch.equal(step(), base)
    med = lambda v: sorted(v)[len(v) // 2]
    for (budget, k), v in times.items():
        b = [a / c for a, c in zip(v, times[budget, 0])]
        print(f"{'all resident' if budget else 'streamed':12} {k} LoRA: {med(v) * 1e3:6.1f} ms/step, x{med(b):.3f}, VRAM +{(vram[budget, k] - vram[budget, 0]) / 2**20:.0f} MiB")
    info = amafloat.loras(m)["l0"]
    print(f"one LoRA: {raw / 2**20:.1f} MiB in the file, {info['ram_bytes'] / 2**20:.1f} MiB in RAM; changing the set: {med(switch) * 1e3:.0f} ms")


main(sys.argv[1], *map(int, sys.argv[2:]))
