#!/usr/bin/env python3
"""`amafloat mod merge` against PEFT's own merge_and_unload, on small random models.

    python scripts/verify_mods.py [--amafloat target/release/amafloat] [--device cpu|cuda]

Needs torch, transformers, peft, safetensors. Every case saves a model and an adapter as PEFT
writes them, merges both ways (PEFT in float32) and compares: float32 models to a relative
error, BF16 models by the share of equal weights and the largest distance in representable
values. The tensors no adapter touches must be the same bits.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import torch
from peft import IA3Config, LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from torch import nn
from transformers.pytorch_utils import Conv1D


class Experts(nn.Module):
    def __init__(self, n=6, d=32, h=24):
        super().__init__()
        self.down_proj = nn.Parameter(torch.randn(n, d, h) * 0.02)
        self.gate_up_proj = nn.Parameter(torch.randn(n, 2 * h, d) * 0.02)

    def forward(self, x):
        g, u = (self.gate_up_proj @ x.transpose(-1, -2)).chunk(2, 1)
        return (self.down_proj @ (g * u)).sum(0).transpose(-1, -2)


class Layer(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.q_proj = nn.Linear(d, 48)
        self.o_proj = nn.Linear(48, d, bias=False)
        self.c_fc = Conv1D(40, d)
        self.experts = Experts(d=d)

    def forward(self, x):
        return self.o_proj(self.q_proj(x)) + self.c_fc(x)[..., :32] + self.experts(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(64, 32)
        self.layers = nn.ModuleList([Layer(), Layer()])
        self.conv = nn.Conv2d(4, 6, 3)
        self.head = nn.Linear(32, 10)

    def forward(self, i):
        x = self.embed(i)
        for l in self.layers:
            x = l(x)
        return self.head(x)


LINEAR = ["q_proj", "o_proj"]
CASES = {
    "lora": LoraConfig(r=4, lora_alpha=7, target_modules=LINEAR),
    "lora-patterns": LoraConfig(r=4, lora_alpha=7, target_modules=LINEAR, rank_pattern={"layers.1.q_proj": 2}, alpha_pattern={"o_proj": 3}),
    "rslora": LoraConfig(r=6, lora_alpha=5, target_modules=LINEAR, use_rslora=True),
    "lora-bias": LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], lora_bias=True),
    "lora-conv": LoraConfig(r=3, lora_alpha=6, target_modules=["conv"]),
    "lora-embedding": LoraConfig(r=3, lora_alpha=6, target_modules=["embed"]),
    "lora-conv1d": LoraConfig(r=3, lora_alpha=6, target_modules=["c_fc"], fan_in_fan_out=True),
    "lora-saved": LoraConfig(r=4, lora_alpha=7, target_modules=LINEAR, modules_to_save=["head"]),
    "lora-experts": LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], target_parameters=["experts.down_proj"]),
    "lora-experts-gate": LoraConfig(r=2, lora_alpha=8, target_modules=[], target_parameters=["experts.gate_up_proj"]),
    "dora": LoraConfig(r=4, lora_alpha=7, target_modules=LINEAR, use_dora=True),
    "dora-rslora": LoraConfig(r=4, lora_alpha=7, target_modules=LINEAR, use_dora=True, use_rslora=True),
    "dora-conv": LoraConfig(r=3, lora_alpha=6, target_modules=["conv"], use_dora=True),
    "dora-embedding": LoraConfig(r=3, lora_alpha=6, target_modules=["embed"], use_dora=True),
    "dora-conv1d": LoraConfig(r=3, lora_alpha=6, target_modules=["c_fc"], fan_in_fan_out=True, use_dora=True),
    "ia3": IA3Config(target_modules=["q_proj", "o_proj"], feedforward_modules=["o_proj"]),
    "ia3-conv": IA3Config(target_modules=["conv"], feedforward_modules=[]),
    "ia3-conv-ff": IA3Config(target_modules=["conv"], feedforward_modules=["conv"]),
    "ia3-conv1d": IA3Config(target_modules=["c_fc"], feedforward_modules=[], fan_in_fan_out=True),
}


def order(bits):
    """BF16 / F16 bits as integers in the order of their values."""
    b = bits.to(torch.int32) & 0xFFFF
    return torch.where(b >= 0x8000, 0x8000 - b, b)


def run(*cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{cmd}\n{r.stdout}{r.stderr}")
    return r.stdout


def case(name, config, dtype, a, tmp):
    torch.manual_seed(len(name))
    base = Net()
    base.load_state_dict({k: v.to(dtype).float() for k, v in base.state_dict().items()})
    before = {k: v.clone() for k, v in base.state_dict().items()}
    model = get_peft_model(base, config)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n and "magnitude" not in n:
                p.normal_(0, 0.1)
            elif "ia3_" in n or "magnitude" in n:
                p.mul_(1 + 0.2 * torch.randn_like(p))
            elif "modules_to_save" in n:
                p.add_(0.01 * torch.randn_like(p))
    d = tmp / f"{name}-{dtype}".replace("torch.", "")
    d.mkdir()
    model.save_pretrained(d / "adapter")
    save_file({k: v.to(dtype).contiguous() for k, v in before.items()}, d / "m.safetensors")
    want = model.merge_and_unload().state_dict()
    run(a.amafloat, "compress", d / "m.safetensors", d / "m.amaf")
    run(a.amafloat, "mod", "merge", d / "m.amaf", d / "out.amaf", "-m", d / "adapter", "--device", a.device)
    run(a.amafloat, "decompress", d / "out.amaf", d / "out.safetensors")
    got = load_file(d / "out.safetensors")
    changed, equal, total, worst, error = 0, 0, 0, 0, 0.0
    for k, w in want.items():
        g = got[k]
        assert g.dtype == dtype and g.shape == w.shape, k
        if torch.equal(w, before[k]):
            assert torch.equal(g.float(), w), f"{name}: {k} should not change"
            continue
        changed += 1
        if dtype == torch.float32:
            error = max(error, ((g - w).norm() / w.norm()).item())
        else:
            x, y = order(g.view(torch.int16)), order(w.to(dtype).view(torch.int16))
            equal += (x == y).sum().item()
            total += x.numel()
            worst = max(worst, (x - y).abs().max().item())
    assert changed, f"{name}: PEFT changed nothing"
    if dtype == torch.float32:
        ok, text = error < 1e-6, f"relative error {error:.1e}"
    else:
        ok, text = equal / total > 0.999 and worst <= 1, f"{100 * equal / total:.3f} % equal, at most {worst} apart"
    print(f"{'ok  ' if ok else 'FAIL'} {name:<18} {str(dtype)[6:]:<9} {changed} tensors, {text}")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--amafloat", default="target/release/amafloat")
    p.add_argument("--device", default="auto")
    p.add_argument("--case")
    a = p.parse_args()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, config in CASES.items():
            if a.case in (None, name):
                for dtype in (torch.float32, torch.bfloat16, torch.float16):
                    ok &= case(name, config, dtype, a, Path(tmp))
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
