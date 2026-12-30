"""Modifications of `.amaf` files from Python (CPU only; needs the `amafloat` CLI in PATH or AMAFLOAT_CLI)."""
import os
import shutil
import subprocess

import pytest
import torch
from safetensors.torch import save_file

import amafloat

CLI = os.environ.get("AMAFLOAT_CLI") or shutil.which("amafloat")
pytestmark = pytest.mark.skipif(CLI is None, reason="no amafloat CLI")


@pytest.fixture
def model(tmp_path):
    g = torch.Generator().manual_seed(1)
    w = {f"blocks.{i}.attn.to_q.weight": (torch.randn(48, 32, generator=g) * 0.02).bfloat16() for i in range(3)}
    w["conv_in.weight"] = (torch.randn(16, 4, 3, 3, generator=g) * 0.1).half()
    w["norm.scale"] = torch.randn(32, generator=g)
    # Shards, as large models come.
    d = tmp_path / "m"
    d.mkdir()
    names = list(w)
    for i, part in enumerate((names[:2], names[2:])):
        st = tmp_path / f"{i}.safetensors"
        save_file({k: w[k] for k in part}, st)
        subprocess.run([CLI, "compress", st, d / f"model-0000{i + 1}-of-00002.amaf"], check=True, stdout=subprocess.DEVNULL)
    return d, w


def read(d, **kw):
    out = {}
    for p in sorted(d.glob("*.amaf")):
        f = amafloat.AmafFile(p, model=d, device="cpu", **kw) if kw else amafloat.AmafFile(p)
        out.update({k: f.tensor(k) for k in f.keys()})
    return out


@pytest.mark.parametrize("style", ["diffusers", "kohya", "comfy"])
def test_diffusion_lora_names(model, tmp_path, style):
    d, w = model
    down, up = torch.randn(4, 32) * 0.1, torch.randn(48, 4) * 0.1
    cd, cu = torch.randn(2, 4, 3, 3) * 0.1, torch.randn(16, 2, 1, 1) * 0.1
    lora = tmp_path / "l.safetensors"
    q = "blocks.1.attn.to_q"
    if style == "diffusers":
        scale = 1.0
        t = {f"transformer.{q}.lora_A.weight": down, f"transformer.{q}.lora_B.weight": up,
             "transformer.conv_in.lora_A.weight": cd, "transformer.conv_in.lora_B.weight": cu}
        s_conv = 1.0
    else:
        pre = (lambda m: "lora_unet_" + m.replace(".", "_")) if style == "kohya" else (lambda m: "diffusion_model." + m)
        scale, s_conv = 0.5, 1.0
        t = {f"{pre(q)}.lora_down.weight": down, f"{pre(q)}.lora_up.weight": up, f"{pre(q)}.alpha": torch.tensor(2.0),
             f"{pre('conv_in')}.lora_down.weight": cd, f"{pre('conv_in')}.lora_up.weight": cu, f"{pre('conv_in')}.alpha": torch.tensor(2.0)}
    save_file(t, lora)
    want = dict(w)
    want[f"{q}.weight"] = (w[f"{q}.weight"].float() + 0.7 * scale * (up @ down)).bfloat16()
    delta = (cu.flatten(1) @ cd.flatten(1)).reshape(16, 4, 3, 3)
    want["conv_in.weight"] = (w["conv_in.weight"].float() + 0.7 * s_conv * delta).half()

    r = amafloat.merge(d, tmp_path / "out", [(lora, 0.7)], device="cpu")
    assert (r["changed"], r["kept"]) == (2, 3)
    amafloat.create_overlay(d, tmp_path / "ov", [(lora, 0.7)])
    merged = read(tmp_path / "out")
    for got in (read(d, overlay=tmp_path / "ov"), read(d, mods=[f"{lora}@0.7"])):
        assert all(torch.equal(got[k], merged[k]) for k in w)
    for k in w:
        if k in ("conv_in.weight", f"{q}.weight"):
            assert not torch.equal(merged[k], w[k])
            torch.testing.assert_close(merged[k].float(), want[k].float(), rtol=1e-2 if merged[k].dtype == torch.bfloat16 else 2e-3, atol=1e-6)
        else:
            assert torch.equal(merged[k], w[k])
    assert all(torch.equal(a, w[k]) for k, a in read(d).items())


def test_errors(model, tmp_path):
    d, _ = model
    save_file({"transformer.blocks.9.attn.to_q.lora_A.weight": torch.ones(4, 32), "transformer.blocks.9.attn.to_q.lora_B.weight": torch.ones(48, 4)}, tmp_path / "l.safetensors")
    with pytest.raises(RuntimeError, match="blocks.9"):
        amafloat.merge(d, tmp_path / "out", tmp_path / "l.safetensors")
    assert not (tmp_path / "out").exists()
    with pytest.raises(RuntimeError, match="blocks.9"):
        amafloat.create_overlay(d, tmp_path / "ov", [tmp_path / "l.safetensors"])
    save_file({"norm.scale": torch.ones(32)}, tmp_path / "d.safetensors")
    with pytest.raises(RuntimeError, match="expected auto"):
        amafloat.merge(d, tmp_path / "out", f"delta:{tmp_path / 'd.safetensors'}", device="tpu")
