"""The public loader/adapter API, including GPU lifecycle and saved metadata."""

from dataclasses import FrozenInstanceError

import pytest
import torch
from torch import nn

import amafloat
from amafloat.integration import (
    CompressedCheckpoint, LoraBranch, LoraFactor, add_lora_branches, weight_transform,
)


def test_public_lora_factors_without_gpu():
    down = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    up = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    a, b = LoraFactor(down), LoraFactor(up)
    a.view, b.view = a.raw, b.raw
    branch = LoraBranch(a, b, scale=0.5)
    x = torch.ones(2, 4)
    out = torch.zeros(2, 3)
    actual = add_lora_branches(nn.Linear(4, 3), x, out, [(branch, 0.2)])
    torch.testing.assert_close(actual, (x @ down.T @ up.T) * 0.1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_weight_metadata_checkpoint_and_reset(tmp_path):
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(256, 256), nn.Linear(256, 256)).to(torch.bfloat16)
    model[1].weight = model[0].weight
    cm = amafloat.compress(model, offloaded=True, grid=False, pin_large=False)
    info, = cm.weights()
    assert info.name == "0" and info.shape == (256, 256)
    assert info.numel == 256 * 256 and info.source_dtype == torch.bfloat16
    assert info.modules() == (model[0], model[1])
    assert not hasattr(info, "blob") and not hasattr(info, "unit")
    with pytest.raises(FrozenInstanceError):
        info.dtype = torch.float16

    # A loader can temporarily initialize a layer, then return ownership to AmaFloat.
    model[0].__dict__.pop("weight", None)
    model[0].register_parameter("weight", nn.Parameter(torch.zeros(info.shape)))
    cm.reset_weight(info.name)
    assert "weight" not in model[0]._parameters
    assert model[0].weight.device.type == "meta"
    assert model[1].weight.device.type == "meta"
    path = tmp_path / "model.safetensors"
    amafloat.save(model, path)
    checkpoint = CompressedCheckpoint(path)
    state = checkpoint.empty_state()
    assert set(state) == {"0.weight", "1.weight", "0.bias", "1.bias"}
    assert all(t.device.type == "meta" for t in state.values())
    assert state["1.weight"].shape == info.shape
    assert state["1.weight"].dtype == info.source_dtype
    rest = checkpoint.state()
    assert set(rest) == {"0.bias", "1.bias"}
    assert torch.equal(rest["0.bias"], model[0].bias)
    cm.onload()
    with pytest.raises(RuntimeError, match="offloaded"):
        cm.reset_weight(info.name)
    cm.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_adapter_transform_and_budget_reprofiling():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256)).to(torch.bfloat16)
    x = torch.ones(2, 256, dtype=torch.bfloat16, device="cuda")
    cm = amafloat.compress(model, grid=False, pin_large=False)
    model.cuda()
    seen = []

    @weight_transform
    def transform(weight, value):
        seen.append(weight)
        assert not hasattr(weight, "blob")
        value.zero_()

    cm.set_weight_transform(transform)
    calls = []
    cm.profile_budget(lambda: calls.append("first") or 1 << 30)
    assert calls == []
    model(x)
    assert calls == ["first"]
    assert seen and cm.resident_bytes() > 0
    first = model(x).clone()
    def meter():
        assert cm.resident_bytes() == 0, "capture the memory baseline after releasing residents"
        return lambda: calls.append("second") or 0

    cm.profile_budget(budget_factory=meter)
    assert cm.resident_bytes() == 0 and calls == ["first"]
    second = model(x)
    assert calls == ["first", "second"]
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    cm.remove()
